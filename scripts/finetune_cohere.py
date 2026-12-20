r"""Fine-tune Cohere Transcribe 2.0 (Apache-2.0, 2.15B) on Saudi Arabic: SADA with phone-line
copies, FLEURS Arabic and English kept in the mix so the model does not forget them.

Every setting has a source (keys used below):
  [docs]  transformers model_doc cohere_asr_v2, "Training": the transcript goes in the assistant
          turn of the chat template, processor_kwargs output_labels=True; labels cover the
          transcript and its end-of-text token; training audio must be 30 s or less.
  [card]  huggingface.co/CohereLabs/cohere-transcribe-2.0: languages incl. ar; 16 kHz mono;
          transcript_mode verbatim (default) keeps what was said.
  [cli]   github.com/wa3dbk/cohere-transcribe-ara-cli (Apache-2.0), train.py / cli.py defaults
          for fine-tuning Cohere Transcribe on Arabic: full fine-tuning, AdamW betas 0.9/0.98,
          eps 1e-8, weight decay 0.01 (not on norms, biases, 1-D), peak lr 1e-5 (README: 1e-5
          to 3e-5), cosine schedule, 5 % warm-up, grad-norm clip 1.0, bf16 autocast, gradient
          checkpointing, batches of up to 240 s of audio, min 0.3 s / max 30 s per clip, max 30
          tokens per second, transcripts not normalised for training, validation by WER on 500
          decoded dev clips with an Arabic normaliser. spec_augment() below is its specaug.py.
  [nadi]  NADI 2026 overview (arXiv 2609.27086), Abjad AI (full fine-tune of Cohere Transcribe
          Arabic, rank 1 in subtask 1.3): "FP32 master weights under bfloat16 autocasting
          because pure bfloat16 rounded small AdamW updates to zero".
  [mixat] KhaledAlMarri/cohere-transcribe-arabic-mixat-emirati: lr 1e-5 on Emirati Arabic,
          WER 21.63 -> 15.27.
  [nv]    NVIDIA's SADA fine-tune blog (our Nemotron recipe): mix weights 0.90
          SADA, 0.07 FLEURS English, 0.03 FLEURS Arabic.
  [lb]    Open Universal Arabic ASR Leaderboard eval.py: normalize_arabic_text for scoring.
Phone-line copies (band, codec, room/babble/line noise, packet loss) are made by
prepare_data.py with telephone.py; their sources are in that file.

Run (transformers with Cohere ASR 2.0 support):
  python finetune_cohere.py --data ~/asr-data --lb lb --run runs/cohere-saudi
Progress: tail -f RUN/train.log
"""

import argparse
import importlib.util
import json
import math
import random
import sys
import time
import types
from pathlib import Path

import torch
from torch.utils.data import IterableDataset

MODEL = "CohereLabs/cohere-transcribe-2.0"
MIX = (("sada_train.json", "ar", 0.90), ("fleurs_en_train.json", "en", 0.07),
       ("fleurs_train.json", "ar", 0.03))  # [nv]  # fmt: skip


def spec_augment(feats, mask, num_freq_masks=2, freq_width=27, num_time_masks=10,
                 time_width_ratio=0.05, max_time_width=40):  # fmt: skip
    """[cli] specaug.py: zero random frequency bands and time spans of (B, T, F) features
    (0 is the per-utterance mean after normalisation); time masks stay in the valid frames."""

    b, t, f = feats.shape
    device = feats.device
    out = feats
    w = torch.randint(0, freq_width + 1, (b, num_freq_masks), device=device)
    f0 = (torch.rand(b, num_freq_masks, device=device) * (f - w).clamp(min=1)).long()
    ar = torch.arange(f, device=device)[None, None, :]
    fm = ((ar >= f0[..., None]) & (ar < (f0 + w)[..., None])).any(dim=1)
    out = out.masked_fill(fm[:, None, :], 0.0)
    lengths = mask.sum(dim=1).long()
    maxw = (lengths.float() * time_width_ratio).clamp(max=max_time_width).long()
    w = (torch.rand(b, num_time_masks, device=device) * (maxw[:, None] + 1).float()).long()
    room = (lengths[:, None] - w).clamp(min=1).float()
    t0 = (torch.rand(b, num_time_masks, device=device) * room).long()
    ar = torch.arange(t, device=device)[None, None, :]
    tm = ((ar >= t0[..., None]) & (ar < (t0 + w)[..., None])).any(dim=1)
    return out.masked_fill(tm[:, :, None], 0.0)


def leaderboard_normaliser(lb: Path):
    """[lb] normalize_arabic_text, imported from the leaderboard's eval.py. That file imports
    NeMo only for word_error_rate, which this environment lacks: a stand-in module gives it
    the standard word-level edit distance, used here for the validation WER."""

    def word_error_rate(hypotheses, references):
        errors = words = 0
        for hyp, ref in zip(hypotheses, references, strict=True):
            h, r = hyp.split(), ref.split()
            row = list(range(len(h) + 1))
            for i, rw in enumerate(r, 1):
                prev, row[0] = row[0], i
                for j, hw in enumerate(h, 1):
                    prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
            errors += row[-1]
            words += len(r)
        return errors / max(words, 1)

    stub = types.ModuleType("nemo.collections.asr.metrics.wer")
    stub.word_error_rate = word_error_rate
    for name in (
        "nemo",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.metrics",
    ):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["nemo.collections.asr.metrics.wer"] = stub
    spec = importlib.util.spec_from_file_location("lb_eval", lb / "eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_arabic_text, word_error_rate


def load_rows(path: Path, lang: str, tokenizer, log) -> list[dict]:
    """[cli] filters: text present, 0.3-30 s ([docs]: 30 s or less), at most 30 tokens/s."""
    rows, dropped = [], 0
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        text = str(row.get("text", "")).strip()
        seconds = float(row["duration"])
        if not text or text.lower() == "nan" or not 0.3 <= seconds <= 30.0:
            dropped += 1
            continue
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) / seconds > 30:
            dropped += 1
            continue
        rows.append(
            {"audio": row["audio_filepath"], "text": text, "seconds": seconds, "lang": lang}
        )
    hours = sum(r["seconds"] for r in rows) / 3600
    log(f"{path.name}: {len(rows)} clips ({hours:.1f} h), {dropped} dropped")
    return rows


def batches(pools, weights, max_seconds, rng):
    """Endless batches of up to max_seconds of audio ([cli] 240): clips drawn by the mix
    weights, 1,000 at a time, sorted by length so a batch pads little, batches shuffled."""
    while True:
        drawn = [rng.choice(pools[rng.choices(range(len(pools)), weights)[0]]) for _ in range(1000)]
        drawn.sort(key=lambda r: r["seconds"])
        out, current, total = [], [], 0.0
        for row in drawn:
            if current and total + row["seconds"] > max_seconds:
                out.append(current)
                current, total = [], 0.0
            current.append(row)
            total += row["seconds"]
        if current:
            out.append(current)
        rng.shuffle(out)
        yield from out


def encode(processor, rows):
    conversations = [
        [
            {"role": "user", "content": [
                {"type": "audio", "path": r["audio"]},
                {"type": "text", "language": r["lang"], "transcript_mode": "verbatim"}]},
            {"role": "assistant", "content": r["text"]},
        ]
        for r in rows
    ]  # fmt: skip
    return processor.apply_chat_template(
        conversations, tokenize=True, return_dict=True, processor_kwargs={"output_labels": True}
    )  # [docs]


class Encoded(IterableDataset):
    """Batches encoded by DataLoader workers (audio decoding and features on the CPU). Each
    worker draws its own batches (seed + worker id); the training loop stops at --steps."""

    def __init__(self, processor, pools, weights, max_seconds, seed):
        super().__init__()
        self.processor, self.pools, self.weights = processor, pools, weights
        self.max_seconds, self.seed = max_seconds, seed

    def __iter__(self):

        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info is not None else 0))
        for rows in batches(self.pools, self.weights, self.max_seconds, rng):
            data = encode(self.processor, rows)
            data = {k: v for k, v in data.items() if hasattr(v, "shape")}
            data["seconds"] = sum(r["seconds"] for r in rows)
            yield data


def validate(model, processor, dev, normalise, wer, batch=16):

    model.eval()
    hyps, refs = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(dev), batch):
            part = dev[start : start + batch]
            inputs = processor.apply_transcription_request(
                [r["audio"] for r in part] if len(part) > 1 else part[0]["audio"], language="ar"
            ).to(model.device)
            inputs["input_features"] = inputs["input_features"].to(torch.float32)
            out = model.generate(**inputs, max_new_tokens=160)
            heard = processor.decode(
                out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            )
            hyps += [normalise(t) for t in ([heard] if isinstance(heard, str) else heard)]
            refs += [normalise(r["text"]) for r in part]
    model.train()
    return wer(hyps, refs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lb", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8000, help="optimizer steps")
    parser.add_argument("--lr", type=float, default=1e-5)  # [cli] [mixat]
    parser.add_argument("--batch-seconds", type=float, default=240.0)  # [cli]
    parser.add_argument("--valid-every", type=int, default=1000)  # [cli]
    parser.add_argument("--valid-clips", type=int, default=500)  # [cli]
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--freeze-encoder", action="store_true", help="train the decoder only ([mixat])"
    )
    parser.add_argument("--no-phone", action="store_true", help="leave out the phone copies")
    parser.add_argument("--no-specaug", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    args.run.mkdir(parents=True, exist_ok=True)
    log_file = (args.run / "train.log").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"settings: {vars(args)}")
    processor = AutoProcessor.from_pretrained(MODEL)
    pools = [load_rows(args.data / name, lang, processor.tokenizer, log) for name, lang, _ in MIX]
    if args.no_phone:
        pools = [[r for r in pool if "_phone" not in r["audio"]] for pool in pools]
        log(f"no phone copies: {len(pools[0])} SADA clips")
    weights = [w for _, _, w in MIX]
    dev_all = load_rows(args.data / "sada_dev.json", "ar", processor.tokenizer, log)
    dev = random.Random(0).sample(dev_all, args.valid_clips)
    normalise, wer = leaderboard_normaliser(args.lb)

    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float32).cuda()  # [nadi]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if args.freeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad_(False)
        model.model.encoder.eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable parameters: {trainable / 1e6:.0f} M")
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (
            no_decay if p.ndim < 2 or "norm" in name.lower() or name.endswith(".bias") else decay
        ).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-8, fused=True,
    )  # [cli]  # fmt: skip
    warmup = int(0.05 * args.steps)  # [cli]

    def lr_at(step: int) -> float:  # [cli] cosine after linear warm-up
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return (
            args.lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        )

    base_wer = validate(model, processor, dev, normalise, wer)
    log(f"VAL step 0 wer {base_wer * 100:.2f} (base model, {len(dev)} SADA dev clips)")
    best = base_wer

    loader = torch.utils.data.DataLoader(
        Encoded(processor, pools, weights, args.batch_seconds, seed=1),
        batch_size=None, num_workers=args.workers,
        prefetch_factor=4, persistent_workers=False,
    )  # fmt: skip
    model.train()
    started, seen, losses = time.time(), 0.0, []
    for step, batch in enumerate(loader):
        if step >= args.steps:
            break
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        seen += batch.pop("seconds")
        batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
        if not args.no_specaug:
            batch["input_features"] = spec_augment(batch["input_features"], batch["attention_mask"])
        with torch.autocast("cuda", dtype=torch.bfloat16):  # [cli] [nadi]
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # [cli]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        done = step + 1
        if done % 10 == 0:
            per = (time.time() - started) / done
            left = (args.steps - done) * per / 3600
            log(
                f"step {done}/{args.steps} loss {sum(losses) / len(losses):.4f} "
                f"lr {lr_at(step):.2e} {per:.2f} s/step audio {seen / 3600:.1f} h left {left:.1f} h"
            )
            losses = []
        if done % args.valid_every == 0 or done == args.steps:
            score = validate(model, processor, dev, normalise, wer)
            mark = ""
            if score < best:
                best, mark = score, " best, saved"
                state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
                model.save_pretrained(args.run / "best", state_dict=state)
                processor.save_pretrained(args.run / "best")
            log(f"VAL step {done} wer {score * 100:.2f}{mark}")
    log(f"done: best dev wer {best * 100:.2f}")


if __name__ == "__main__":
    main()
