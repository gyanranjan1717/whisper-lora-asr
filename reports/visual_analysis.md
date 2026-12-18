# Whisper-small LoRA Visual Analysis & Epoch-by-Epoch Breakdown

> **Notebook:** [gyanvats/whisper-lora](https://www.kaggle.com/code/gyanvats/whisper-lora) | **Dataset:** `google/fleurs` (`hi_in`: `2,120` train / `239` val / `418` test)

---

## 1. Model & LoRA Parameter Math

| Parameter | Value | Calculation |
| --- | --- | --- |
| Base Model | `openai/whisper-small` | `243,504,384` total parameters (`d_model=768`, `12` enc + `12` dec layers) |
| LoRA Config | `r=16`, `lora_alpha=32`, `dropout=0.05` | Targets `["q_proj", "v_proj"]` (`scale = alpha / r = 2.0`) |
| Trainable Parameters | **`1,769,472` (`0.7267%`)** | `36` attention blocks × `2` (`q, v`) = `72` adapters × `24,576` (`16×768 + 768×16`) |
| Effective Batch Size | `32` (`67` steps/epoch, `201` total) | `8` batch × `2` GPUs (T4 x2) × `2` grad_accum; `2120 / 32 = 67` steps/epoch |

---

## 2. Epoch-by-Epoch Training & Validation Loss (LoRA vs. LoRA + SpecAugment)

| Epoch | Step | Learning Rate | LoRA Train Loss | LoRA Eval Loss | LoRA+SpecAug Train Loss | LoRA+SpecAug Eval Loss |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `0.38` | `25` | `4.80e-05` | `9.800` | — | `9.895` | — |
| `0.75` | `50` | `9.80e-05` | `5.938` | — | `6.240` | — |
| **`1.00`** | **`67`** | — | — | **`1.698`** | — | **`1.707`** |
| `1.12` | `75` | `8.41e-05` | `3.582` | — | `3.879` | — |
| `1.50` | `100` | `6.76e-05` | `2.938` | — | `3.235` | — |
| `1.87` | `125` | `5.10e-05` | `2.694` | — | `2.993` | — |
| **`2.00`** | **`134`** | — | — | **`1.249`** | — | **`1.268`** |
| `2.24` | `150` | `3.44e-05` | `2.426` | — | `2.729` | — |
| `2.62` | `175` | `1.79e-05` | `2.355` | — | `2.648` | — |
| `2.99` | `200` | `1.33e-06` | `2.296` | — | `2.581` | — |
| **`3.00`** | **`201`** | — | *(avg `3.988`)* | **`1.165`** | *(avg `4.259`)* | **`1.185`** |

![Training & Validation Loss Curves](training_curves.png)

---

## 3. 3-Way Clean Test Evaluation & S/D/I Error Math (`418` Clips, `14,908` Words)

$$\text{WER} = \frac{S + D + I}{N}, \quad N = \text{Hits} + S + D = 14,908$$

| Model | WER | CER | Hits | Substitutions (S) | Deletions (D) | Insertions (I) | WER Math |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Zero-shot `whisper-small` | 50.39% | 30.13% | 8,843 | 4,692 | 1,373 | 1,447 | `(4692+1373+1447)/14908 = 0.5039` |
| **LoRA (no SpecAugment)** | **43.32%** | **18.79%** | **9,550** | **4,504** | **854** | **1,100** | `(4504+854+1100)/14908 = 0.4332` |
| LoRA + SpecAugment | 44.56% | 19.15% | 9,441 | 4,576 | 891 | 1,176 | `(4576+891+1176)/14908 = 0.4456` |

- **CER vs. WER Insight:** CER dropped **-37.6% relative** (`30.13% → 18.79%`) compared to WER (**-14.0% relative**, `50.39% → 43.32%`), showing strong Hindi phonetic adaptation while remaining Substitutions stem largely from Devanagari matra/suffix endings.

![3-Way Clean WER/CER and S/D/I Breakdown](sdi_breakdown.png)

---

## 4. Calibrated SNR Noise Stress Test (`Clean → 20 dB → 10 dB → 5 dB`)

$$\text{SNR}_{\text{dB}} = 10 \log_{10}\left(\frac{P_{\text{signal}}}{P_{\text{noise}}}\right)$$

| Model | Clean WER | 20 dB SNR | 10 dB SNR | 5 dB SNR | Clean → 5 dB Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot | 50.39% | 56.94% | 73.23% | 85.71% | +35.32 pp |
| LoRA (no SpecAugment) | **43.32%** | **47.65%** | 58.84% | 69.13% | +25.81 pp |
| **LoRA + SpecAugment** | 44.56% | 47.93% | **57.14%** | **68.84%** | **+24.28 pp** |

![SNR Robustness Curve](snr_crossover.png)
