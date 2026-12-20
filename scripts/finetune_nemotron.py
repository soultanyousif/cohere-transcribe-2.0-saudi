r"""Fine-tune NVIDIA Nemotron 3.5 ASR streaming (0.6B) on SADA, the published recipe.

Every setting comes from a source, named where it is set:
  [blog]   NVIDIA, "Fine-tuning NVIDIA Nemotron for Saudi Arabic dialects" (2026-09-30):
           SADA WER 58.84 -> 35.61 (full test), all 24 encoder layers, 12,000 steps,
           Noam schedule, 100 warm-up steps, 30 buckets, mix 90 % SADA / 7 % FLEURS
           English / 3 % FLEURS Arabic declared as input_cfg weights, greedy at [56,3].
  [model]  the model's own training config, shipped inside its .nemo (model_config.yaml):
           everything not overridden here (AdamW, betas, weight decay 0.001, batch_duration
           200, quadratic_duration 15, the language prompt dictionary, SpecAugment).
  [nemo]   NeMo v3.0.0 examples/asr/speech_to_text_finetune.py, the official fine-tune
           script, and the trainer / exp_manager section of its streaming prompt config.

One reading is ours: [blog] gives "learning rate 1e-4" with the Noam schedule, and in
NeMo's Noam the lr is a scale (lr x 1024^-0.5 x warm-up factor); 1e-4 as that scale would
peak at 3e-7, too small to move the model. It is read as the peak: lr 0.032 peaks at 1e-4
after 100 steps, then decays as Noam does. The first 1,000 steps' validation WER shows
whether that holds.

Our differences from [blog], and why:
  - SADA train has phone copies (telephone.py: band, codec, noise; 60 % of clips): the
    model is for phone calls (the SADA share of the mix includes them);
  - all SADA dialects, not Najdi + Hijazi only: the full SADA test is the benchmark;
  - one A6000 instead of two GPUs: accumulate_grad_batches 2 keeps the same batch.

  python finetune_nemotron.py prepare --data ~/asr-data --nemo-src NeMo --run RUN
  python NeMo/examples/asr/speech_to_text_finetune.py --config-path RUN \
      --config-name finetune.yaml            # the command `prepare` prints
"""

import argparse
import json
import tarfile
from pathlib import Path

MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
NEMO_FILE = "nemotron-3.5-asr-streaming-0.6b.nemo"
# [blog] mix, as sampling weights (not concatenated: the shuffle window would reach the
# appended rows late). Source manifest -> (weight, language tag of the model's prompt).
MIX = {
    "sada_train.json": (0.90, "ar-AR"),
    "fleurs_en_train.json": (0.07, "en-US"),
    "fleurs_train.json": (0.03, "ar-AR"),
}


def tagged(source: Path, target: Path, lang: str) -> int:
    """source manifest with the language the model is prompted with ([model]: lang_field
    target_lang). Returns the number of lines."""
    rows = 0
    with source.open(encoding="utf-8") as lines, target.open("w", encoding="utf-8") as out:
        for line in lines:
            row = json.loads(line)
            if str(row["text"]).strip().lower() in ("", "nan"):
                continue
            row["target_lang"] = lang
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    return rows


def prepare(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf

    run: Path = args.run
    run.mkdir(parents=True, exist_ok=True)
    nemo = Path(hf_hub_download(MODEL, NEMO_FILE))
    with tarfile.open(nemo) as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith("model_config.yaml"))
        shipped = archive.extractfile(member)
        if shipped is None:
            raise SystemExit(f"no model_config.yaml in {nemo}")
        (run / "model_config.yaml").write_bytes(shipped.read())
    model = OmegaConf.load(run / "model_config.yaml")

    inputs = []
    for name, (weight, lang) in MIX.items():
        count = tagged(args.data / name, run / name, lang)
        print(f"{name}: {count} clips, weight {weight}, {lang}")
        inputs.append({"type": "nemo", "manifest_filepath": str(run / name), "weight": weight})
    OmegaConf.save(OmegaConf.create(inputs), run / "input_cfg.yaml")
    dev = tagged(args.data / "sada_dev.json", run / "dev.json", "ar-AR")
    print(f"dev.json: {dev} clips (SADA validation, unfiltered)")

    official = OmegaConf.load(
        args.nemo_src
        / "examples/asr/conf/fastconformer/cache_aware_streaming"
        / "fastconformer_transducer_bpe_streaming_prompt.yaml"
    )
    train_ds = model.train_ds
    train_ds.manifest_filepath = None
    train_ds.input_cfg = str(run / "input_cfg.yaml")  # [blog] weights
    train_ds.use_bucketing = True  # [blog]: num_buckets alone is a silent no-op
    train_ds.num_buckets = 30  # [blog], [model]
    train_ds.is_tarred = False  # [blog] table 1
    train_ds.shuffle = True
    model.validation_ds.manifest_filepath = str(run / "dev.json")
    model.validation_ds.batch_size = 16
    # [nemo] the official config reads the language from target_lang for validation too;
    # the shipped config leaves it out there (the smoke test failed: "prompt key None").
    model.validation_ds.lang_field = "target_lang"
    model.optim.lr = 0.032  # see the docstring: a peak of 1e-4
    model.optim.sched.warmup_steps = 100  # [blog]
    model.optim.sched.pop("max_steps", None)

    trainer = official.trainer
    trainer.devices = 1
    trainer.strategy = "auto"
    trainer.max_steps = 12000  # [blog]
    trainer.accumulate_grad_batches = 2  # two GPUs in [blog], one here
    trainer.precision = "bf16"  # [model], [nemo]
    trainer.limit_train_batches = 1000  # [nemo]: an "epoch" of 1,000 batches = 500 steps
    trainer.val_check_interval = 1.0  # validation every 500 steps
    trainer.log_every_n_steps = 10
    exp = official.exp_manager
    exp.exp_dir = str(run / "exp")
    exp.name = "nemotron-saudi"
    # [blog] keeps the best three; one checkpoint is ~7.7 GB with the optimiser state, so a
    # small disk keeps fewer (--keep). Training is the same either way.
    exp.checkpoint_callback_params.save_top_k = args.keep
    exp.resume_if_exists = True  # a stopped run carries on
    exp.resume_ignore_no_checkpoint = True

    config = OmegaConf.create(
        {
            "name": "nemotron-saudi",
            "init_from_nemo_model": str(nemo),
            "model": model,
            "trainer": trainer,
            "exp_manager": exp,
        }
    )
    OmegaConf.save(config, run / "finetune.yaml")
    script = args.nemo_src / "examples/asr/speech_to_text_finetune.py"
    print(f"\nwrote {run / 'finetune.yaml'}\n")
    print(f"python {script} --config-path {run} --config-name finetune.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("step", choices=["prepare"])
    parser.add_argument("--data", type=Path, required=True, help="prepare_data.py --out")
    parser.add_argument("--nemo-src", type=Path, required=True, help="NeMo v3.0.0 checkout")
    parser.add_argument("--run", type=Path, required=True, help="where this run's files go")
    parser.add_argument("--keep", type=int, default=3, help="best checkpoints kept ([blog]: 3)")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
