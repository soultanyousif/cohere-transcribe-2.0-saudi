r"""Cohere Transcribe 2.0 (our live speech recognition) on the same test manifests as
evaluate.py, for a like-for-like comparison with the Nemotron models.

Reads the *_in.json manifests evaluate.py writes (one clip per line, reference in "text"),
transcribes in batches with fixed settings
(language "ar", float16, max_new_tokens 160), and writes <set>.json in the leaderboard's
output format (text, pred_text). Scored afterwards with the leaderboard's own code, in the
NeMo environment (its eval.py needs NeMo):

  python transcribe_cohere.py --sets RUN/eval --out RUN/eval-cohere
  python -c "import sys; sys.path.insert(0, 'lb'); import eval as e; \
      print(e.calculate_wer('RUN/eval-cohere/sada.json'))"
"""

import argparse
import json
from pathlib import Path

MODEL = "CohereLabs/cohere-transcribe-2.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", type=Path, required=True, help="folder with <set>_in.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--names", default="sada,sada_phone")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default=MODEL, help="hub id or a fine-tuned folder")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.audio_utils import load_audio

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, device_map="cuda", dtype=torch.float16
    ).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names.split(","):
        rows = [
            json.loads(line)
            for line in (args.sets / f"{name}_in.json").read_text("utf-8").splitlines()
        ]
        with (args.out / f"{name}.json").open("w", encoding="utf-8") as file:
            for start in range(0, len(rows), args.batch):
                batch = rows[start : start + args.batch]
                audios = [load_audio(r["audio_filepath"], sampling_rate=16000) for r in batch]
                inputs = processor.apply_transcription_request(
                    audios if len(audios) > 1 else audios[0], language="ar"
                ).to(model.device, dtype=model.dtype)
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=160)
                heard = processor.decode(
                    output,
                    skip_special_tokens=True,
                    audio_chunk_index=inputs["audio_chunk_index"],
                )
                texts = [heard] if isinstance(heard, str) else list(heard)
                for row, text in zip(batch, texts, strict=True):
                    out = {"audio_filepath": row["audio_filepath"], "text": row["text"]}
                    file.write(json.dumps({**out, "pred_text": text.strip()}, ensure_ascii=False))
                    file.write("\n")
                if start // args.batch % 50 == 0:
                    print(f"{name}: {start + len(batch)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
