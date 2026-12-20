# SADA test results

- Test set: all 6,189 segments of the SADA test split (10.75 h), the leaderboard's
  `datasets/sada_test.json`, audio cut by `scripts/prepare_data.py --splits test`.
- Scoring: `eval.py` of the Open Universal Arabic ASR Leaderboard, commit `070341f`
  (`normalize_arabic_text`, then NeMo `word_error_rate`, as its `calculate_wer` does).
- Phone: each segment through `scripts/telephone.py` (300–3400 Hz, G.711 μ-law, 8 kHz, back
  to 16 kHz, no added noise).
- Cohere models: `scripts/transcribe_cohere.py`, language "ar", float16, batch 16, greedy,
  max_new_tokens 160.
- Nemotron models: `scripts/evaluate.py`, greedy, att_context_size [56, 3], language fixed
  per clip.

| Model | WER | CER | WER phone | CER phone |
|---|---|---|---|---|
| nvidia/nemotron-3.5-asr-streaming-0.6b | 56.99 | 33.26 | 57.28 | 32.88 |
| Nemotron 3.5, fine-tuned (step 3,000) | 41.53 | 18.44 | 43.87 | 19.82 |
| CohereLabs/cohere-transcribe-2.0 | 30.89 | 17.03 | 31.70 | 17.51 |
| soultanyousif/cohere-transcribe-2.0-saudi | 27.65 | 14.05 | 28.02 | 14.22 |

Notes:
- The base Cohere model left 50 of the 6,189 segments empty; the fine-tune left none.
  Without the empty ones, base WER is 30.82.
- Segments of 20 words or fewer: base 34.81 → fine-tuned 29.73 WER. Longer segments:
  28.24 → 26.25.
