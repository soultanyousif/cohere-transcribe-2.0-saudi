r"""Score a speech recognition model the way the Open Universal Arabic ASR Leaderboard does.

Scoring is the leaderboard's own code, imported from its repository (not copied):
eval.py normalize_arabic_text (punctuation, diacritics, hamza forms, digits, the و
conjunction) and NeMo's word_error_rate on the normalised text, WER and CER, as its
calculate_wer does. Repository: github.com/Natural-Language-Processing-Elm/
open_universal_arabic_asr_leaderboard (checked out at --lb; its commit is printed).

Test sets:
  sada        the leaderboard's datasets/sada_test.json: all 6,189 SADA test segments
              (10.75 h) with SDAIA's ProcessedText; audio cut by prepare_data.py
              (--splits dev,test cuts every segment, no training filters).
  fleurs_ar   FLEURS Arabic test (google/fleurs ar_eg, its "transcription" field).
  fleurs_en   FLEURS English test, lower-cased on both sides (the model writes
              capitals; FLEURS' normalised text has none).
  sada_phone  the same SADA segments through the phone line our calls use: 300-3400 Hz
              band, G.711 mu-law at 8 kHz, back to 16 kHz (telephone.py through_phone,
              no added noise). Made once into sada/test_phone.
Each set is written as an output manifest (text, pred_text), the leaderboard's format, so
anyone can re-score it with the leaderboard's calculate_wer.

Decoding: greedy, att_context_size [56,3] (320 ms), the setting of NVIDIA's SADA table;
--att 56,13 for the 1.12 s one. The language is fixed per clip (lang + prompt_mode langID
in the manifest): NeMo's default "unified" mode picks the language or "auto" at random.

  python evaluate.py --model RUN/exp/.../nemotron-saudi.nemo --data ~/asr-data \
      --lb lb --out RUN/eval
  python evaluate.py --model nvidia/nemotron-3.5-asr-streaming-0.6b ...   # the base model
"""

import argparse
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import ModuleType


def leaderboard(lb: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("lb_eval", lb / "eval.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"no eval.py in {lb}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sada_rows(lb: Path, data: Path) -> list[dict[str, object]]:
    """The leaderboard's SADA test list, with our cut of each segment."""
    folder = data / "sada" / "test"
    rows = []
    missing = 0
    for line in (lb / "datasets" / "sada_test.json").read_text("utf-8").splitlines():
        row = json.loads(line)
        segment = str(row["id"])
        key = re.sub(r"\W", "_", f"{segment.split('-seg')[0]}_{segment}")
        audio = folder / f"{key}.flac"
        if not audio.exists():
            missing += 1
            continue
        rows.append(
            {"audio_filepath": str(audio), "text": row["text"], "id": segment,
             "duration": row["duration"]}
        )  # fmt: skip
    if missing:
        raise SystemExit(f"sada: {missing} test segments not cut yet (prepare_data --splits)")
    return rows


def phone_copy(job: tuple[str, str]) -> None:
    from telephone import through_phone

    source, target = job
    through_phone(Path(source), Path(target), "mulaw")


def sada_phone_rows(lb: Path, data: Path) -> list[dict[str, object]]:
    """The SADA test segments through the phone line (made once, 8 processes)."""
    from multiprocessing import Pool

    folder = data / "sada" / "test_phone"
    folder.mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for row in sada_rows(lb, data):
        target = folder / (Path(str(row["audio_filepath"])).stem + ".wav")
        if not target.exists():
            jobs.append((str(row["audio_filepath"]), str(target)))
        rows.append({**row, "audio_filepath": str(target)})
    if jobs:
        with Pool(8) as pool:
            for n, _ in enumerate(pool.imap_unordered(phone_copy, jobs, chunksize=16), 1):
                if n % 500 == 0:
                    print(f"sada_phone: {n}/{len(jobs)} phone copies", flush=True)
    return rows


def manifest_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--model", required=True, help=".nemo file or Hugging Face name")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lb", type=Path, required=True, help="leaderboard checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--att", default="56,3", help="att_context_size, left,right")
    parser.add_argument("--sets", default="sada,fleurs_ar,fleurs_en")
    args = parser.parse_args()

    import nemo.collections.asr as nemo_asr

    lb = leaderboard(args.lb)
    commit = subprocess.run(
        ["git", "-C", str(args.lb), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    model = (
        nemo_asr.models.ASRModel.restore_from(args.model)
        if args.model.endswith(".nemo")
        else nemo_asr.models.ASRModel.from_pretrained(args.model)
    )
    model.eval()
    att = [int(x) for x in args.att.split(",")]
    model.encoder.set_default_att_context_size(att)

    sets = {
        "sada": (lambda: sada_rows(args.lb, args.data), "ar-AR", False),
        "fleurs_ar": (lambda: manifest_rows(args.data / "fleurs_test.json"), "ar-AR", False),
        "fleurs_en": (lambda: manifest_rows(args.data / "fleurs_en_test.json"), "en-US", True),
        "sada_phone": (lambda: sada_phone_rows(args.lb, args.data), "ar-AR", False),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    lines = [
        f"model: {args.model}",
        f"decoding: greedy, att_context_size {att}",
        f"scoring: leaderboard eval.py at {commit}",
        "",
        "| set | clips | WER % | CER % |",
        "|---|---|---|---|",
    ]
    for name in args.sets.split(","):
        load, lang, lower = sets[name]
        rows = load()
        given = args.out / f"{name}_in.json"
        with given.open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(
                    json.dumps({**row, "lang": lang, "prompt_mode": "langID"}, ensure_ascii=False)
                    + "\n"
                )
        heard = model.transcribe([str(given)], batch_size=16, target_lang=lang)
        texts = [h.text if hasattr(h, "text") else str(h) for h in heard]
        output = args.out / f"{name}.json"
        with output.open("w", encoding="utf-8") as file:
            for row, text in zip(rows, texts, strict=True):
                reference = str(row["text"])
                file.write(
                    json.dumps(
                        {**row, "text": reference.lower() if lower else reference,
                         "pred_text": text.lower() if lower else text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )  # fmt: skip
        wer, cer = lb.calculate_wer(str(output))
        lines.append(f"| {name} | {len(rows)} | {wer * 100:.2f} | {cer * 100:.2f} |")
        print(lines[-1], flush=True)
    (args.out / "results.md").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
