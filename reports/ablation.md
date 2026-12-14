# Whisper-small LoRA Ablation & Benchmark Report

> **Note:** Every value below is populated programmatically from `outputs/*.json` generated on Kaggle T4. Any unexecuted section displays `[PENDING_KAGGLE_RUN]`.

## 1. 3-Way Clean Test Ablation & S/D/I Error Breakdown

| Model | WER | CER | Substitutions (S) | Deletions (D) | Insertions (I) | Hallucinations Filtered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot `openai/whisper-small` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| LoRA (no SpecAugment) | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| LoRA + SpecAugment | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |

## 2. Calibrated SNR Stress Test (Clean vs. 20 dB / 10 dB / 5 dB)

| Model | Clean WER | 20 dB SNR WER | 10 dB SNR WER | 5 dB SNR WER |
| --- | ---: | ---: | ---: | ---: |
| Zero-Shot | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| LoRA | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| LoRA + SpecAugment | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |

![SNR Robustness Curve](snr_curve.png)

## 3. Merged LoRA Inference Benchmark: FP16 vs. INT8

| Backend | WER | CER | Real-Time Factor (RTF) | Peak GPU VRAM (MB) |
| --- | ---: | ---: | ---: | ---: |
| `pytorch_fp16` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| `bnb_int8` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
| `faster_whisper_int8` | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] | [PENDING_KAGGLE_RUN] |
