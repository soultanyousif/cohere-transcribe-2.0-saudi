"""The phone line, simulated: what a wideband recording sounds like after a mobile call.

Used the same way for the bake-off's test copies and for the training data, so the model
is trained on what it will hear (ASR plan 2026-12-16, after the research report "Saudi
ASR local models and training"):

  1. down to 8 kHz, 300-3400 Hz band-pass (the phone band)
  2. through a phone codec, picked at random: G.711 mu-law or A-law (fixed lines and most
     SIP trunks), GSM-FR and AMR-NB (mobile legs; they hurt recognition far more), or
     low-bitrate Opus (VoIP)
  3. optionally noise at 0-20 dB SNR, made by make_noise(): background noise and babble
     before the codec, line hiss / hum after it; and on some copies 1-5 % of
     the 20 ms frames dropped (VoIP packet loss)
  4. back up to 16 kHz, the rate the models take; live calls are upsampled the same way

Needs ffmpeg on the PATH. A codec ffmpeg was not built with (AMR-NB needs
libopencore-amrnb) is skipped with a note, never a failure.

  python telephone.py in.wav out.wav [--codec mulaw] [--noise DIR] [--seed 1]
  python telephone.py --make-noise DIR [--babble-from TRAIN_CLIPS_DIR]
"""

import argparse
import functools
import random
import subprocess
import sys
import tempfile
from pathlib import Path

RATE, PHONE = 16000, 8000
# codec name: (ffmpeg encoder, container, extra encoder options), with how often each is
# picked: mostly G.711 (our SIP trunk), mobile codecs often enough to learn them.
CODECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "mulaw": ("pcm_mulaw", "wav", ()),
    "alaw": ("pcm_alaw", "wav", ()),
    "gsm": ("libgsm", "gsm", ()),
    "amr": ("libopencore_amrnb", "amr", ("-b:a", "7.95k")),
    "opus": ("libopus", "ogg", ("-b:a", "12k")),
}
WEIGHTS = {"mulaw": 0.35, "alaw": 0.15, "gsm": 0.2, "amr": 0.2, "opus": 0.1}
BAND = "highpass=f=300,lowpass=f=3400"


@functools.cache
def available() -> frozenset[str]:
    """The codecs this ffmpeg can encode."""
    found = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
    ).stdout
    usable = frozenset(name for name, (encoder, _, _) in CODECS.items() if f" {encoder} " in found)
    missing = sorted(set(CODECS) - usable)
    if missing:
        print(f"telephone: ffmpeg cannot encode {', '.join(missing)}; skipped", file=sys.stderr)
    return usable


def pick_codec(rng: random.Random) -> str:
    names = [name for name in WEIGHTS if name in available()]
    return rng.choices(names, weights=[WEIGHTS[name] for name in names])[0]


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def through_phone(
    source: Path, target: Path, codec: str, noise: Path | None = None, loss: float = 0.0
) -> None:
    """source (any rate) -> phone band -> codec -> 16 kHz mono 16-bit WAV at target.

    Noise where it happens on a real call: background noise and babble ("room_", "babble_"
    files) at the caller's end, so it goes through the band and the codec too; line noise
    ("line_": hiss, hum) on the line, after the codec. loss: the share of 20 ms
    frames dropped to silence (VoIP packet loss with no concealment)."""
    encoder, container, options = CODECS[codec]
    with tempfile.TemporaryDirectory() as folder:
        start = source
        if noise is not None and not noise.name.startswith("line_"):
            start = Path(folder) / "noisy.wav"
            _ffmpeg(
                "-i", str(source), "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(start)
            )
            add_noise(start, noise)
        coded = Path(folder) / f"coded.{container}"
        _ffmpeg(
            "-i", str(start), "-ac", "1", "-af", BAND, "-ar", str(PHONE),
            "-c:a", encoder, *options, str(coded),
        )  # fmt: skip
        # Raw GSM has no header: short files are not recognised unless named.
        named = ("-f", "gsm") if container == "gsm" else ()
        _ffmpeg(
            *named, "-i", str(coded), "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(target)
        )
    if noise is not None and noise.name.startswith("line_"):
        add_noise(target, noise)
    if loss > 0:
        drop_frames(target, loss)


def pick_loss(rng: random.Random) -> float:
    """Packet loss on about a third of the copies, 1-5 % of the frames."""
    return rng.uniform(0.01, 0.05) if rng.random() < 0.3 else 0.0


def drop_frames(path: Path, share: float, frame_ms: int = 20) -> None:
    import numpy as np
    import soundfile as sf

    voice, rate = sf.read(str(path), dtype="float32")
    frame = rate * frame_ms // 1000
    frames = len(voice) // frame
    for index in random.sample(range(frames), int(frames * share)) if frames else ():
        voice[index * frame : (index + 1) * frame] = 0.0
    sf.write(str(path), np.asarray(voice), rate, subtype="PCM_16")


def add_noise(path: Path, noise: Path, low_db: float = 0.0, high_db: float = 20.0) -> None:
    """Mix a random stretch of noise into path at a random signal-to-noise ratio."""
    import numpy as np
    import soundfile as sf

    hiss, rate = sf.read(str(noise), dtype="float32")
    voice, voice_rate = sf.read(str(path), dtype="float32")
    if rate != RATE or voice_rate != RATE or hiss.ndim != 1 or voice.ndim != 1:
        raise ValueError(f"{noise} / {path}: both must be 16 kHz mono")
    if not len(hiss) or not len(voice):
        return
    repeats = len(voice) // len(hiss) + 2
    start = random.randrange(max(len(hiss) * repeats - len(voice) - len(hiss), 1))
    stretch = np.tile(hiss, repeats)[start : start + len(voice)]
    power_voice = float(np.mean(voice**2)) or 1e-9
    power_noise = float(np.mean(stretch**2)) or 1e-9
    snr = random.uniform(low_db, high_db)
    scale = (power_voice / (power_noise * 10 ** (snr / 10))) ** 0.5
    sf.write(str(path), np.clip(voice + stretch * scale, -1, 1), RATE, subtype="PCM_16")


# Noise made here, not recorded (no noise corpus is used): ffmpeg's noise and tone
# sources, 60 s each, 16 kHz mono. "line_" goes in after the codec, "room_" before it.
LINE_NOISES = {
    "line_hiss_white": "anoisesrc=color=white:amplitude=0.3",
    "line_hiss_pink": "anoisesrc=color=pink:amplitude=0.4",
    "line_hum_50": "sine=f=50,volume=0.5[a];sine=f=150,volume=0.2[b];sine=f=250,volume=0.1[c];"
    "anoisesrc=color=pink:amplitude=0.05[d];[a][b][c][d]amix=inputs=4",
    "room_rumble": "anoisesrc=color=brown:amplitude=0.5",
    "room_street": "anoisesrc=color=brown:amplitude=0.4[a];anoisesrc=color=pink:amplitude=0.2[b];"
    "[a][b]amix=inputs=2,lowpass=f=1200,tremolo=f=0.3:d=0.6",
}


def make_noise(folder: Path, speech: Path | None = None, babbles: int = 12) -> None:
    """The noises above as WAV files in folder (for --noise), and, from a folder of
    speech clips, babble: 4-8 other people talking at once (as in a café or a car with
    the radio on). The speech clips must not be test clips."""
    import numpy as np
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    for name, graph in LINE_NOISES.items():
        _ffmpeg(
            "-f", "lavfi", "-i", f"{graph},aformat=sample_rates={RATE}:channel_layouts=mono",
            "-t", "60", "-c:a", "pcm_s16le", str(folder / f"{name}.wav"),
        )  # fmt: skip
    clips = sorted([*speech.rglob("*.wav"), *speech.rglob("*.flac")]) if speech else []
    clips = [clip for clip in clips if "_phone" not in clip.stem]
    rng = random.Random(7)
    length = 60 * RATE
    for n in range(babbles if clips else 0):
        mix = np.zeros(length, dtype="float32")
        for _ in range(rng.randint(4, 8)):  # each voice: clips one after another
            voice = np.zeros(length, dtype="float32")
            at = rng.randrange(RATE)
            while at < length:
                sound, rate = sf.read(str(rng.choice(clips)), dtype="float32")
                if rate != RATE or sound.ndim != 1:
                    continue
                sound = sound[: length - at]
                voice[at : at + len(sound)] = sound / (np.abs(sound).max() or 1.0)
                at += len(sound) + rng.randrange(RATE // 2)
            mix += voice * rng.uniform(0.5, 1.0)
        mix /= np.abs(mix).max() or 1.0
        sf.write(str(folder / f"babble_{n:02d}.wav"), mix * 0.8, RATE, subtype="PCM_16")


def noise_files(folder: Path | None) -> list[Path]:
    return sorted(folder.rglob("*.wav")) if folder else []


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("target", type=Path, nargs="?")
    parser.add_argument("--make-noise", type=Path, default=None, help="write the noises there")
    parser.add_argument("--babble-from", type=Path, default=None, help="training speech clips")
    parser.add_argument("--codec", choices=sorted(CODECS), default=None, help="random if not given")
    parser.add_argument("--noise", type=Path, default=None, help="a folder of 16 kHz noise WAVs")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.make_noise:
        make_noise(args.make_noise, args.babble_from)
        return
    if args.source is None or args.target is None:
        parser.error("source and target are needed")
    rng = random.Random(args.seed)
    codec = args.codec or pick_codec(rng)
    noises = noise_files(args.noise)
    noise = rng.choice(noises) if noises else None
    through_phone(args.source, args.target, codec, noise, pick_loss(rng))
    print(f"{args.target}: {codec}")


if __name__ == "__main__":
    main()
