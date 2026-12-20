# Cohere Transcribe 2.0 — Saudi Arabic

Fine-tuning [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(2.15B parameters) for Saudi Arabic speech, including telephone-quality audio. This repo
holds the code: data preparation, a phone-line simulator, training, and evaluation with the
Open Universal Arabic ASR Leaderboard's scoring.

**Model:** [huggingface.co/soultanyousif/cohere-transcribe-2.0-saudi](https://huggingface.co/soultanyousif/cohere-transcribe-2.0-saudi)

## Results

The test set is all 6,189 segments (10.75 h) of the [SADA](https://www.kaggle.com/datasets/sdaiancai/sada2022)
test split. Every model below ran through the same pipeline: the same audio cuts, greedy
decoding, and scoring with the leaderboard's `eval.py` (Arabic normalisation, then NeMo's
WER). "Phone" is the same audio passed through a simulated phone line: 300–3400 Hz band,
G.711 μ-law at 8 kHz, then back to 16 kHz.

| Model | Params | WER | CER | WER (phone) | CER (phone) |
|---|---|---|---|---|---|
| NVIDIA Nemotron 3.5 ASR streaming | 0.6B | 56.99% | 33.26% | 57.28% | 32.88% |
| Nemotron 3.5, fine-tuned with this repo | 0.6B | 41.53% | 18.44% | 43.87% | 19.82% |
| Cohere Transcribe 2.0 | 2.15B | 30.89% | 17.03% | 31.70% | 17.51% |
| **Cohere Transcribe 2.0, fine-tuned (this model)** | 2.15B | **27.65%** | **14.05%** | **28.02%** | **14.22%** |

**Against its base model**, the fine-tune makes 10.5% fewer word errors and 17.5% fewer
character errors. On phone audio the reductions are 11.6% and 18.8%. The phone line costs it
only 0.4 WER points, against 0.8 for the base model.

**Nemotron** gains the most from fine-tuning (57.0% → 41.5% WER), but even fine-tuned it
stays well behind Cohere. NVIDIA's own SADA fine-tune reports 35.61% on the full test set,
with a longer schedule (12,000 steps).

### About leaderboard numbers

The [Open Universal Arabic ASR Leaderboard](https://huggingface.co/spaces/elmresearchcenter/open_universal_arabic_asr_leaderboard)
lists the base Cohere Transcribe 2.0 at **26.89%** SADA WER. The same base model scores
**30.89%** in this pipeline. The scoring code is the same, so the gap comes from the setup:
audio segmentation, precision, and batching. The table above therefore compares like with
like, but its numbers can't be set side by side with the leaderboard's. The model has been
submitted to the leaderboard for evaluation in its own setup.

## Training recipe

| | |
|---|---|
| Base model | `CohereLabs/cohere-transcribe-2.0` (Apache-2.0) |
| Data | SADA train, 561 h with telephone copies; FLEURS Arabic 9.6 h; FLEURS English 7.2 h |
| Mix | 90% SADA, 7% FLEURS English, 3% FLEURS Arabic (after NVIDIA's SADA recipe) |
| Phone copies | 300–3400 Hz band; codec μ-law 35%, GSM 20%, AMR 20%, A-law 15%, Opus 10%; line noise on half; 1–5% packet loss on about a third |
| Fine-tune | full, no frozen layers; SpecAugment; bf16 autocast with fp32 master weights; gradient checkpointing |
| Optimiser | AdamW, betas 0.9/0.98, eps 1e-8, weight decay 0.01 (none on norms and biases) |
| Schedule | peak learning rate 2e-6, 5% linear warm-up, cosine decay; batches of up to 240 s of audio |
| Clips | 0.3–30 s; at most 30 tokens per second |
| Hardware | one NVIDIA RTX A6000 (48 GB), about 1.3 s per step |
| Checkpoint | step 2,500 of 8,000: the best of the validations every 500 steps on 500 SADA dev clips |

Validation WER on 500 SADA dev clips:

| Step | 0 (base) | 500 | 1,000 | 1,500 | 2,000 | **2,500** | 3,000 | 4,000 | 5,000 | 5,500 |
|---|---|---|---|---|---|---|---|---|---|---|
| WER | 24.88 | 21.90 | 21.60 | 21.93 | 21.54 | **20.49** | 20.82 | 20.84 | 22.46 | 22.47 |

The best checkpoint came early. After step 4,500, dev WER rose, so the run stopped at step
5,560.

## Repository

```
scripts/
  telephone.py          phone-line simulator: band limit, codecs, line noise, packet loss (ffmpeg)
  prepare_data.py       cuts SADA (and MASC, Common Voice, FLEURS) into training clips and manifests
  finetune_cohere.py    full fine-tune of Cohere Transcribe 2.0 (plain PyTorch)
  transcribe_cohere.py  transcribes the test sets with a Cohere model (base or fine-tuned)
  finetune_nemotron.py  NVIDIA's SADA recipe for Nemotron 3.5 streaming (NeMo)
  evaluate.py           Nemotron transcription and scoring with the leaderboard's eval.py
results/
  sada.md               the results above, with the exact settings
```

Every hyperparameter in the scripts names its source: model card, official docs, or a
published recipe.

## Reproducing

Requirements: Python 3.12, an NVIDIA GPU with 48 GB, ffmpeg, and about 150 GB of disk for
SADA and its phone copies.

```bash
pip install -r requirements.txt
git clone https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard lb

# 1. Data: SADA from Kaggle (accept its licence first), FLEURS from the Hugging Face Hub
python scripts/telephone.py --make-noise data/line_noise
python scripts/prepare_data.py sada --root /path/to/sada --out data/asr --noise data/line_noise
python scripts/prepare_data.py fleurs --out data/asr
python scripts/prepare_data.py fleurs_en --out data/asr

# 2. Fine-tune (about 1.3 s a step on an A6000)
python scripts/finetune_cohere.py --data data/asr --lb lb --run runs/cohere-saudi --lr 2e-6 --valid-every 500

# 3. Transcribe the test sets and score them with the leaderboard's code
python scripts/transcribe_cohere.py --sets runs/eval --out runs/eval-ft --model runs/cohere-saudi/best
python -c "import sys; sys.path.insert(0, 'lb'); import eval as e; print(e.calculate_wer('runs/eval-ft/sada.json'))"
```

`evaluate.py` writes the test manifests (`runs/eval/*_in.json`) when it scores a Nemotron
model. The leaderboard's `eval.py` needs NeMo for its WER function (`requirements-nemo.txt`).

## Licence

- **Code** (this repository): Apache-2.0, like the base model.
- **Model weights:** CC BY-NC-SA 4.0. They are trained on SADA, which is CC BY-NC-SA 4.0:
  attribution, non-commercial use, and derivatives shared under the same terms.

## Acknowledgements

- **SADA**, the Saudi Audio Dataset for Arabic, from the Saudi Data and AI Authority (SDAIA)
  and its National Center for AI.
- **Cohere Labs**, for Cohere Transcribe 2.0.
- **Google**, for FLEURS.
- The **Open Universal Arabic ASR Leaderboard** team, for the evaluation code.
- **NVIDIA**, for the Nemotron SADA fine-tuning recipe.

## Citation

```bibtex
@misc{yousif2026cohere_saudi,
  author = {Soultan Yousif},
  title  = {Cohere Transcribe 2.0 fine-tuned for Saudi Arabic},
  year   = {2026},
  url    = {https://huggingface.co/soultanyousif/cohere-transcribe-2.0-saudi}
}
```
