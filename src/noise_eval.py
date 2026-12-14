"""Calibrated SNR noise injection and 3-way robustness evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data import (
    DEFAULT_LANG,
    DEFAULT_MODEL_NAME,
    SEED,
    TARGET_SAMPLE_RATE,
    load_fleurs_splits,
    resample_audio,
)
from src.evaluate import evaluate_audio_samples, load_whisper_for_eval


def add_noise_at_snr(
    audio: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Inject zero-mean Gaussian noise calibrated to an exact ``snr_db`` level.

    Uses exact empirical power normalization so:
        SNR_dB = 10 * log10(mean(signal^2) / mean(noise^2))
    """
    signal = np.asarray(audio, dtype=np.float32)
    if signal.size == 0:
        return signal.copy()

    signal_power = float(np.mean(signal.astype(np.float64) ** 2))
    if signal_power <= 1e-12:
        return signal.copy()

    if rng is None:
        rng = np.random.default_rng(SEED)

    raw_noise = rng.standard_normal(size=signal.shape).astype(np.float64)
    raw_noise_rms = float(np.sqrt(np.mean(raw_noise ** 2)))
    if raw_noise_rms <= 1e-12:
        return signal.copy()

    target_noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power)) / raw_noise_rms
    noisy = signal.astype(np.float64) + raw_noise * scale
    return noisy.astype(np.float32)


def plot_snr_curves(results: dict[str, Any], plot_path: str | Path) -> Path:
    """Plot WER vs. SNR (Clean, 20 dB, 10 dB, 5 dB) across all evaluated models."""
    import matplotlib.pyplot as plt

    out_path = Path(plot_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conditions = results["conditions"]
    x_labels = ["Clean" if c == "clean" else f"{c} dB" for c in conditions]
    x_pos = list(range(len(conditions)))

    plt.figure(figsize=(8, 5))
    for model_label, cond_metrics in results["models"].items():
        wers = [cond_metrics[str(c)]["wer"] * 100.0 for c in conditions]
        plt.plot(x_pos, wers, marker="o", linewidth=2, label=model_label)

    plt.xticks(x_pos, x_labels)
    plt.xlabel("Acoustic Condition (SNR)")
    plt.ylabel("Word Error Rate (%)")
    plt.title("Whisper-small LoRA Robustness Under Calibrated Noise")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Clean vs. 20/10/5 dB SNR robustness.")
    parser.add_argument("--lang", type=str, default=DEFAULT_LANG, help="FLEURS language config.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME, help="Base Whisper model ID.")
    parser.add_argument("--lora_dir", type=str, default=None, help="LoRA (no SpecAugment) adapter directory.")
    parser.add_argument("--specaug_dir", type=str, default=None, help="LoRA + SpecAugment adapter directory.")
    parser.add_argument(
        "--snr_levels",
        type=float,
        nargs="+",
        default=[20.0, 10.0, 5.0],
        help="SNR levels in dB to evaluate.",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on test samples.")
    parser.add_argument("--seed", type=int, default=SEED, help="RNG seed for noise injection.")
    parser.add_argument("--out_json", type=str, default="outputs/noise_eval.json", help="Output JSON path.")
    parser.add_argument("--plot_path", type=str, default="reports/snr_curve.png", help="Output PNG chart path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_fleurs_splits(lang=args.lang, seed=args.seed, max_test_samples=args.max_samples)
    test_ds = dataset["test"]

    clean_audio = [
        resample_audio(ex["audio"]["array"], orig_sr=ex["audio"]["sampling_rate"], target_sr=TARGET_SAMPLE_RATE)
        for ex in test_ds
    ]
    raw_refs = [ex.get("transcription", ex.get("raw_transcription", "")) for ex in test_ds]

    conditions: list[str] = ["clean"] + [str(int(s) if float(s).is_integer() else s) for s in args.snr_levels]
    noisy_audio_by_cond: dict[str, list[np.ndarray]] = {"clean": clean_audio}
    for snr_db, cond_key in zip(args.snr_levels, conditions[1:]):
        rng = np.random.default_rng(args.seed + int(abs(snr_db) * 100))
        noisy_audio_by_cond[cond_key] = [add_noise_at_snr(arr, snr_db=snr_db, rng=rng) for arr in clean_audio]

    model_specs: list[tuple[str, str | None]] = [("Zero-Shot", None)]
    if args.lora_dir:
        model_specs.append(("LoRA", args.lora_dir))
    if args.specaug_dir:
        model_specs.append(("LoRA + SpecAugment", args.specaug_dir))

    summary: dict[str, Any] = {
        "lang": args.lang,
        "model_name": args.model_name,
        "num_utterances": len(raw_refs),
        "conditions": conditions,
        "models": {},
    }

    for label, adapter_dir in model_specs:
        model, processor, device, dtype = load_whisper_for_eval(
            model_name=args.model_name,
            lang=args.lang,
            adapter_dir=adapter_dir,
        )
        summary["models"][label] = {}
        for cond_key in conditions:
            res = evaluate_audio_samples(
                model=model,
                processor=processor,
                audio_arrays=noisy_audio_by_cond[cond_key],
                raw_references=raw_refs,
                device=device,
                dtype=dtype,
                batch_size=args.batch_size,
            )
            summary["models"][label][cond_key] = res["metrics_unfiltered"]
            m = res["metrics_unfiltered"]
            print(f"[{label} | {cond_key}] WER={m['wer']:.4f} (S={m['substitutions']}, D={m['deletions']}, I={m['insertions']})")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_snr_curves(summary, args.plot_path)
    print(f"Saved noise evaluation to {out_path} and plot to {args.plot_path}")


if __name__ == "__main__":
    main()
