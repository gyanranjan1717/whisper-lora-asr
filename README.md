# whisper-lora-asr

Reproducible PyTorch + PEFT LoRA fine-tuning, SpecAugment ablation, calibrated SNR stress testing, and FP16 vs. INT8 quantization benchmarking for `openai/whisper-small` on a single **Kaggle T4 GPU (16 GB VRAM)**.

- **Kaggle Notebook:** [gyanvats/whisper-lora-asr](https://www.kaggle.com/code/gyanvats/whisper-lora-asr)

## Repository Layout

```text
whisper-lora-asr/
├── .github/workflows/ci.yml          # Offline Python 3.11 pytest + CLI smoke checks
├── notebooks/
│   └── whisper_lora_pipeline.ipynb   # End-to-end Kaggle T4 notebook
├── reports/
│   └── ablation.md                   # Auto-generated from measured outputs/*.json
├── src/
│   ├── __init__.py
│   ├── data.py                       # google/fleurs loading, 16 kHz resampling, normalization
│   ├── train.py                      # PEFT LoRA (r=16, alpha=32) + SpecAugment Seq2SeqTrainer
│   ├── evaluate.py                   # Held-out test WER/CER/S-D-I + no_speech_prob filtering
│   ├── noise_eval.py                 # 20/10/5 dB SNR noise injection + robustness curve
│   ├── quantize_bench.py             # merge_and_unload() + FP16 vs. INT8 RTF/VRAM benchmark
│   └── report_gen.py                 # Renders reports/ablation.md from measured JSONs
├── tests/
│   └── test_pipeline.py              # Offline unit tests (no GPU or network)
├── app.py                            # Gradio mic/WAV demo with latency & RTF readout
└── requirements.txt
```

## Quickstart

### 1. Local Offline Verification
```bash
pip install pytest numpy scipy jiwer matplotlib
pytest -v tests/
python -m src.train --help
```

### 2. Kaggle T4 End-to-End Run
Open [notebooks/whisper_lora_pipeline.ipynb](notebooks/whisper_lora_pipeline.ipynb) on Kaggle (GPU T4 x1) or run the CLI pipeline:
```bash
pip install -r requirements.txt

# 1) Zero-shot baseline
python -m src.evaluate --lang hi_in --split test --out_json outputs/eval_zeroshot.json

# 2) LoRA (no SpecAugment)
python -m src.train --lang hi_in --output_dir outputs/lora-no-specaug --epochs 3 --batch_size 8
python -m src.evaluate --lang hi_in --adapter_dir outputs/lora-no-specaug --split test --out_json outputs/eval_lora.json

# 3) LoRA + SpecAugment
python -m src.train --lang hi_in --output_dir outputs/lora-specaug --epochs 3 --batch_size 8 --use_spec_augment
python -m src.evaluate --lang hi_in --adapter_dir outputs/lora-specaug --split test --out_json outputs/eval_specaug.json

# 4) SNR stress test + Quantization benchmark + Report
python -m src.noise_eval --lang hi_in --lora_dir outputs/lora-no-specaug --specaug_dir outputs/lora-specaug
python -m src.quantize_bench --lang hi_in --adapter_dir outputs/lora-specaug
python -m src.report_gen --outputs_dir outputs --report_path reports/ablation.md
```

### 3. Gradio Demo
```bash
python app.py
```

## Results & Benchmarks

See [reports/ablation.md](reports/ablation.md) for the full 3-way ablation, S/D/I error analysis, SNR curve, and FP16 vs. INT8 RTF/VRAM benchmarks (populated directly from Kaggle T4 run outputs; currently `[PENDING_KAGGLE_RUN]` until executed on GPU).

- **Hugging Face Hub Model Card:** `[PENDING_KAGGLE_RUN]`
