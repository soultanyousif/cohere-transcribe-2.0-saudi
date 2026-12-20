r"""Training and test lists (NeMo manifests) for the Saudi speech recognition fine-tune.

Sources (public, and cleared in writing for this use: SADA, MASC, Common Voice, FLEURS;
no other corpus, no customer audio):
  sada      SADA (SDAIA): Saudi TV, ~418 h train. The three CSVs (train.csv / valid.csv /
            test.csv) in --root; the recordings come from Kaggle one at a time.
  masc      MASC (CC BY 4.0): pre-cut 16 kHz clips in ~10 GB tar shards on the Hub
            (pain/MASC), streamed (--shards of the 8 train shards; nothing stored).
  cv        Common Voice Arabic (CC0), FLEURS Arabic and English (CC BY): loaded with
  fleurs    Hugging Face `datasets` (names and columns below); FLEURS-English keeps the
  fleurs_en model's English for code-switching ("أرسل لي الـ link").

Every clip becomes 16 kHz mono FLAC (lossless; NeMo reads it). A share of the wideband
clips (--phone, default 0.6) also goes through the simulated phone line (telephone.py),
as a separate copy. Filters, as in NVIDIA's SADA recipe: 0.5-30 s, 1.5-35 characters a
second, no "غير واضح" (inaudible), no Latin-only text.

Transcripts keep their letters (ة, أ...): the agent's rules read those spellings. Only
vowel marks, tatweel and extra spaces are removed. The scoring rules (voice/asr_text.py)
are stricter, on both sides.

Each manifest line: {"audio_filepath", "duration", "text", "source", "dialect"}.

  python prepare_data.py sada --root /data/sada --out /data/asr --noise ...
  python prepare_data.py masc --out /data/asr     # also: cv, fleurs, fleurs_en
  python prepare_data.py mix --out /data/asr      # train.json from all of them

Heavy work, on the GPU machine's disk (not the laptop). SADA is 77 GB of WAV on Kaggle:
it is fetched one recording at a time and each is deleted once cut (~35 GB of FLAC left).

  python telephone.py --make-noise /data/line_noise   # then --noise for both
"""

import argparse
import csv
import json
import random
import re
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from telephone import RATE, noise_files, pick_codec, pick_loss, through_phone

MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
ARABIC = re.compile(r"[؀-ۿ]")
INAUDIBLE = re.compile(r"غير\s*واضح|\[.*?\]|<.*?>|\(\(.*?\)\)")
# Hugging Face sources: dataset name, configuration, splits, audio column, text column.
HF_SOURCES = {
    "cv": (
        "mozilla-foundation/common_voice_17_0", "ar",
        {"train": "train", "dev": "validation", "test": "test"}, "audio", "sentence",
    ),
    "fleurs": (
        "google/fleurs", "ar_eg", {"train": "train", "test": "test"}, "audio", "transcription"
    ),
    "fleurs_en": (
        "google/fleurs", "en_us", {"train": "train", "test": "test"}, "audio", "transcription"
    ),
}  # fmt: skip
# The training mix, as shares of the hours (NVIDIA: 90/7/3 SADA/FLEURS-en/FLEURS-ar kept
# the model's other skills; MASC and Common Voice added for dialect and speaker breadth).
# The phone line comes from the simulated phone copies (telephone.py).
MIX = {"sada": 0.75, "masc": 0.12, "cv": 0.03, "fleurs": 0.03, "fleurs_en": 0.07}


@dataclass
class Clip:
    key: str
    text: str
    dialect: str = ""


def clean(text: str) -> str:
    return " ".join(MARKS.sub("", text).split())


def keep(text: str, seconds: float) -> bool:
    if text.strip().lower() in ("", "nan"):  # 214 SADA rows are "nan" (NVIDIA drops them)
        return False
    if not 0.5 <= seconds <= 30 or (not ARABIC.search(text) and not text.isascii()):
        return False
    if INAUDIBLE.search(text):
        return False
    return 1.5 <= len(text) / seconds <= 35


def duration(path: Path) -> float:
    with wave.open(str(path), "rb") as file:
        return file.getnframes() / file.getframerate()


def to_wav(source: str, target: Path, start: float | None = None, end: float | None = None) -> None:
    """Any audio (or a stretch of it) as 16 kHz mono 16-bit WAV."""
    cut = (
        ["-ss", f"{start:.3f}", "-to", f"{end:.3f}"]
        if start is not None and end is not None
        else []
    )
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *cut, "-i", source,
         "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(target)],
        check=True,
    )  # fmt: skip


class Writer:
    """Writes clips and manifest lines; a stopped run carries on where it was."""

    def __init__(self, out: Path, source: str, split: str, phone: float, noise: Path | None):
        self.folder = out / source / split
        self.folder.mkdir(parents=True, exist_ok=True)
        self.manifest = out / f"{source}_{split}.json"
        self.done = set()
        if self.manifest.exists():
            for line in self.manifest.read_text("utf-8").splitlines():
                self.done.add(Path(json.loads(line)["audio_filepath"]).stem.removesuffix("_phone"))
        self.lines = self.manifest.open("a", encoding="utf-8")
        self.source, self.split = source, split
        self.phone = phone if split == "train" else 0.0  # test sets: phone copies made apart
        self.noises = noise_files(noise)
        self.rng = random.Random(f"{source}-{split}")
        self.kept = self.dropped = 0

    def add(self, clip: Clip, make: Callable[[Path], None]) -> None:
        if clip.key in self.done:
            return
        text = clean(clip.text)
        wav = self.folder / f"{clip.key}.wav"
        if not wav.exists():
            make(wav)
        seconds = duration(wav)
        if not keep(text, seconds):
            wav.unlink(missing_ok=True)
            self.dropped += 1
            return
        if self.rng.random() < self.phone:
            copy = wav.with_name(f"{clip.key}_phone.wav")
            noise = (
                self.rng.choice(self.noises) if self.noises and self.rng.random() < 0.5 else None
            )
            try:
                through_phone(wav, copy, pick_codec(self.rng), noise, pick_loss(self.rng))
            except subprocess.CalledProcessError:  # one copy fails: the clip stays, no copy
                copy.unlink(missing_ok=True)
            else:
                self._line(as_flac(copy), seconds, text, clip.dialect)
        self._line(as_flac(wav), seconds, text, clip.dialect)
        self.kept += 1

    def _line(self, audio: Path, seconds: float, text: str, dialect: str) -> None:
        self.lines.write(manifest_line(audio, seconds, text, self.source, dialect) + "\n")

    def close(self) -> None:
        self.lines.close()
        print(
            f"{self.source}/{self.split}: {self.kept} kept, {self.dropped} dropped"
            f" -> {self.manifest}"
        )


# ---------------------------------------------------------------- SADA


SADA_KAGGLE = "sdaiancai/sada2022"  # the official copy (CC BY-NC-SA 4.0)
SADA_SPLITS = (("train", "train.csv"), ("dev", "valid.csv"), ("test", "test.csv"))


def sada(
    root: Path,
    out: Path,
    phone: float,
    noise: Path | None,
    splits: frozenset[str] = frozenset({"train", "dev", "test"}),
    workers: int = 4,  # more trips Kaggle's rate limit (HTTP 429)
) -> None:
    """SADA, one long recording at a time: fetched from Kaggle when not under root, cut
    into its segments (FLAC), phone copies for a share of the train segments, then the
    recording deleted again (77 GB of WAV never sits on the disk at once). CSV columns
    used: FileName, SegmentStart, SegmentEnd, ProcessedText, SpeakerDialect.

    Only train is filtered (NVIDIA's rules). Dev and test keep every segment with text, as
    the published SADA test (6,189 segments, the leaderboard's) does: a score must count
    the hard clips too. `--splits dev,test` makes them again, apart from the train run."""
    from multiprocessing import Pool

    by_file: dict[str, list[tuple[str, dict[str, str]]]] = {}
    for split, name in SADA_SPLITS:
        if split not in splits:
            continue
        listing = root / name
        if not listing.exists():
            raise SystemExit(f"sada: {listing} missing (download the three CSVs first)")
        with listing.open(encoding="utf-8-sig", newline="") as file:
            rows = csv.DictReader(file)
            need = {"FileName", "SegmentStart", "SegmentEnd", "ProcessedText"}
            if not need <= set(rows.fieldnames or ()):
                raise SystemExit(f"sada: {listing} has columns {rows.fieldnames}, need {need}")
            for row in rows:
                by_file.setdefault(row["FileName"], []).append((split, row))
    suffix = "" if len(splits) == 3 else "_" + "_".join(sorted(splits))
    done_list = out / f"sada_done{suffix}.txt"
    done = set(done_list.read_text("utf-8").split()) if done_list.exists() else set()
    todo = [(name, rows, root, out, phone, noise) for name, rows in by_file.items()
            if name not in done]  # fmt: skip
    print(f"sada: {len(by_file)} recordings, {len(todo)} to do", flush=True)
    manifests = {split: (out / f"sada_{split}.json").open("a", encoding="utf-8")
                 for split, _ in SADA_SPLITS if split in splits}  # fmt: skip
    kept = dropped = 0
    with Pool(workers) as pool, done_list.open("a", encoding="utf-8") as finished:
        for n, (name, lines, lost) in enumerate(pool.imap_unordered(sada_recording, todo), 1):
            for split, line in lines:
                manifests[split].write(line + "\n")
            for manifest in manifests.values():
                manifest.flush()
            finished.write(name + "\n")
            finished.flush()
            kept, dropped = kept + len(lines), dropped + lost
            print(f"sada: {n}/{len(todo)} recordings, {kept} clips, {dropped} dropped", flush=True)
    for manifest in manifests.values():
        manifest.close()


def sada_recording(
    job: tuple[str, list[tuple[str, dict[str, str]]], Path, Path, float, Path | None],
) -> tuple[str, list[tuple[str, str]], int]:
    """One SADA recording: its segments as FLAC, the manifest lines and how many dropped."""
    import numpy as np
    import soundfile as sf

    name, rows, root, out, phone, noise = job
    rng = random.Random(name)
    noises = noise_files(noise)
    source = root / name
    fetched = not source.exists()
    if fetched:
        source = fetch_sada(name, root)
    audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:  # SADA is 16 kHz; anything else through ffmpeg once
        resampled = source.with_name(source.stem + "_16k.wav")
        to_wav(str(source), resampled)
        audio, rate = sf.read(str(resampled), dtype="float32")
        resampled.unlink()
    lines: list[tuple[str, str]] = []
    lost = 0
    for split, row in rows:
        text = clean(row["ProcessedText"])
        start, end = float(row["SegmentStart"]), float(row["SegmentEnd"])
        seconds = end - start
        if text.lower() in ("", "nan") or (split == "train" and not keep(text, seconds)):
            lost += 1
            continue
        piece = audio[int(start * RATE) : int(end * RATE)]
        if not len(piece) or (split == "train" and float(np.abs(piece).max()) == 0.0):
            lost += 1
            continue
        key = re.sub(r"\W", "_", f"{Path(name).stem}_{row.get('SegmentID') or start}")
        folder = out / "sada" / split
        folder.mkdir(parents=True, exist_ok=True)
        flac = folder / f"{key}.flac"
        sf.write(str(flac), piece, RATE, format="FLAC")
        dialect = row.get("SpeakerDialect", "")
        lines.append((split, manifest_line(flac, seconds, text, "sada", dialect)))
        if split == "train" and rng.random() < phone:
            wav = folder / f"{key}.wav"
            copy = folder / f"{key}_phone.wav"
            sf.write(str(wav), piece, RATE, subtype="PCM_16")
            hiss = rng.choice(noises) if noises and rng.random() < 0.5 else None
            try:
                through_phone(wav, copy, pick_codec(rng), hiss, pick_loss(rng))
            except subprocess.CalledProcessError:  # one copy fails: the clip stays, no copy
                copy.unlink(missing_ok=True)
            else:
                lines.append((split, manifest_line(as_flac(copy), seconds, text, "sada", dialect)))
            wav.unlink()
    if fetched:
        source.unlink()
    return name, lines, lost


def fetch_sada(name: str, root: Path) -> Path:
    """One recording from the official Kaggle copy (needs ~/.kaggle/kaggle.json)."""
    import zipfile

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    folder = root / "audio"  # Kaggle keeps the dataset's own folders below this
    for attempt in range(8):
        try:
            api.dataset_download_file(SADA_KAGGLE, name, path=str(folder), quiet=True)
            break
        except Exception:  # Kaggle's rate limit (HTTP 429) or a dropped connection
            if attempt == 7:
                raise
            time.sleep(30 * 2 ** min(attempt, 4) * random.uniform(0.8, 1.2))
    target = folder / name
    packed = target.with_name(target.name + ".zip")
    if packed.exists():  # Kaggle sends single files zipped
        with zipfile.ZipFile(packed) as archive:
            member = archive.namelist()[0]
            archive.extract(member, target.parent)
        packed.unlink()
        extracted = target.parent / member
        if extracted != target:
            extracted.rename(target)
    return target


def manifest_line(audio: Path, seconds: float, text: str, source: str, dialect: str) -> str:
    row = {"audio_filepath": str(audio), "duration": round(seconds, 3), "text": text,
           "source": source, "dialect": dialect}  # fmt: skip
    return json.dumps(row, ensure_ascii=False)


def as_flac(wav: Path) -> Path:
    """wav as FLAC (lossless, about half the size); the WAV removed."""
    import soundfile as sf

    flac = wav.with_suffix(".flac")
    data, rate = sf.read(str(wav), dtype="int16")
    sf.write(str(flac), data, rate, format="FLAC")
    wav.unlink()
    return flac


# ---------------------------------------------------------------- Hugging Face sources


def from_hub(source: str, out: Path, phone: float, noise: Path | None) -> None:
    from datasets import Audio, load_dataset

    name, config, splits, audio_column, text_column = HF_SOURCES[source]
    for split, hub_split in splits.items():
        data = load_dataset(name, config, split=hub_split)
        # The raw file bytes, decoded by ffmpeg (datasets' own decoder needs torchcodec).
        data = data.cast_column(audio_column, Audio(decode=False))
        writer = Writer(out, source, split, 0.0 if source == "fleurs_en" else phone, noise)
        for n, row in enumerate(data):
            writer.add(
                Clip(f"{source}_{split}_{n:07d}", row[text_column] or ""),
                lambda wav, a=row[audio_column]: from_bytes(a, wav),
            )
        writer.close()


def from_bytes(audio: dict[str, object], target: Path) -> None:
    """An audio file given as bytes (or a path), as 16 kHz mono WAV."""
    data = audio.get("bytes")
    if not data:
        to_wav(str(audio["path"]), target)
        return
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0",
         "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(target)],
        input=data, check=True,
    )  # fmt: skip


MASC_URL = "https://huggingface.co/datasets/pain/MASC/resolve/main/"
MASC_SHARDS = {"train": "audio/train/train_{:02d}.tar.xz", "test": "audio/test/test_01.tar.gz"}


def masc(out: Path, phone: float, noise: Path | None, shards: int) -> None:
    """MASC streamed from the Hub: the transcript CSV, then each tar shard read as it
    downloads (a shard is ~10 GB; only the kept clips are written)."""
    import tarfile
    import urllib.request

    for split, pattern in MASC_SHARDS.items():
        csv_url = f"{MASC_URL}transcript/{split}/{split}.csv"
        with urllib.request.urlopen(csv_url) as response:  # noqa: S310 (a fixed https URL)
            rows = csv.DictReader(response.read().decode("utf-8").splitlines())
            texts = {row["file_path"]: (row["text"], row["type"]) for row in rows}
        writer = Writer(out, "masc", split, phone, noise)
        for shard in range(1, (shards if split == "train" else 1) + 1):
            url = MASC_URL + pattern.format(shard)
            with (
                urllib.request.urlopen(url) as response,  # noqa: S310 (a fixed https URL)
                tarfile.open(fileobj=response, mode="r|*") as tar,
            ):
                for member in tar:
                    name = Path(member.name).name
                    if not member.isfile() or name not in texts:
                        continue
                    text, kind = texts[name]
                    if split == "test" and kind != "c":
                        continue  # the clean test set, as published results use
                    stream = tar.extractfile(member)
                    if stream is None:
                        continue
                    data = stream.read()
                    writer.add(
                        Clip(f"masc_{split}_{Path(name).stem}", text),
                        lambda wav, d=data: from_bytes({"bytes": d}, wav),
                    )
        writer.close()


# ---------------------------------------------------------------- the mix


def mix(out: Path, hours: float | None, seed: int = 7) -> None:
    """train.json: each source's training clips sampled to its share of the hours (MIX),
    and dev.json / test_<source>.json kept apart. With no --hours, the size is set by the
    source that runs out first."""
    rng = random.Random(seed)
    pools: dict[str, list[dict[str, object]]] = {}
    for source in MIX:
        path = out / f"{source}_train.json"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
            pools[source] = [r for r in rows if keep(str(r["text"]), float(r["duration"]))]
    if not pools:
        raise SystemExit(f"no *_train.json under {out}: prepare the sources first")
    share = {s: MIX[s] / sum(MIX[s] for s in pools) for s in pools}
    have = {s: sum(float(r["duration"]) for r in rows) / 3600 for s, rows in pools.items()}
    total = hours or min(have[s] / share[s] for s in pools)
    chosen: list[dict[str, object]] = []
    for source, rows in pools.items():
        want, got = total * share[source] * 3600, 0.0
        rng.shuffle(rows)
        for row in rows:
            if got >= want:
                break
            chosen.append(row)
            got += float(row["duration"])
        print(f"{source}: {got / 3600:.1f} h of {have[source]:.1f} h")
    rng.shuffle(chosen)
    (out / "train.json").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chosen), "utf-8"
    )
    dev = [p for p in (out / "sada_dev.json", out / "cv_dev.json") if p.exists()]
    (out / "dev.json").write_text("".join(p.read_text("utf-8") for p in dev), "utf-8")
    print(
        f"train.json: {len(chosen)} clips, {sum(float(r['duration']) for r in chosen) / 3600:.1f} h"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("source", choices=["sada", "masc", *HF_SOURCES, "mix"])
    parser.add_argument("--root", type=Path, help="where the downloaded SADA is")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phone", type=float, default=0.6, help="share given a phone copy")
    parser.add_argument("--noise", type=Path, default=None, help="16 kHz noise WAVs (MUSAN)")
    parser.add_argument("--hours", type=float, default=None, help="size of train.json (mix)")
    parser.add_argument("--shards", type=int, default=1, help="MASC train shards (~120 h each)")
    parser.add_argument("--splits", default="train,dev,test", help="SADA splits to make")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source == "sada" and args.root is None:
        parser.error(f"{args.source} needs --root")
    if args.source == "sada":
        sada(args.root, args.out, args.phone, args.noise, frozenset(args.splits.split(",")))
    elif args.source == "masc":
        masc(args.out, args.phone, args.noise, args.shards)
    elif args.source == "mix":
        mix(args.out, args.hours)
    else:
        from_hub(args.source, args.out, args.phone, args.noise)


if __name__ == "__main__":
    main()
