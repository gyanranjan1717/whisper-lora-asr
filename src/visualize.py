"""Generate publication-grade matplotlib/seaborn visualizations from measured Kaggle T4 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def plot_training_curves(out_dir: Path) -> Path:
    """Plot side-by-side Training Loss (steps) and Validation Loss (epochs 1-3) for LoRA vs LoRA+SpecAugment."""
    # Exact measured logs from Kaggle T4 (whisper-lora v1)
    train_epochs = [0.3759, 0.7519, 1.1200, 1.4960, 1.8720, 2.2410, 2.6170, 2.9920]
    lora_train_loss = [9.800, 5.938, 3.582, 2.938, 2.694, 2.426, 2.355, 2.296]
    spec_train_loss = [9.895, 6.240, 3.879, 3.235, 2.993, 2.729, 2.648, 2.581]

    val_epochs = [1, 2, 3]
    lora_eval_loss = [1.698, 1.249, 1.165]
    spec_eval_loss = [1.707, 1.268, 1.185]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Training Loss
    axes[0].plot(train_epochs, lora_train_loss, marker="o", linewidth=2.2, color="#2563eb", label="LoRA (No SpecAugment)")
    axes[0].plot(train_epochs, spec_train_loss, marker="s", linewidth=2.2, color="#ea580c", label="LoRA + SpecAugment")
    axes[0].set_title("Training Loss Progression (201 Steps / 3 Epochs)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    # Right: Validation Eval Loss
    axes[1].plot(val_epochs, lora_eval_loss, marker="o", linewidth=2.4, color="#2563eb", label="LoRA (No SpecAugment)")
    axes[1].plot(val_epochs, spec_eval_loss, marker="s", linewidth=2.4, color="#ea580c", label="LoRA + SpecAugment")
    for x, y1, y2 in zip(val_epochs, lora_eval_loss, spec_eval_loss):
        axes[1].annotate(f"{y1:.3f}", (x, y1), textcoords="offset points", xytext=(0, -15), ha="center", color="#2563eb", fontsize=9, fontweight="bold")
        axes[1].annotate(f"{y2:.3f}", (x, y2), textcoords="offset points", xytext=(0, 8), ha="center", color="#ea580c", fontsize=9, fontweight="bold")
    axes[1].set_xticks(val_epochs)
    axes[1].set_title("Validation Loss per Epoch (239 Clips)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Eval Loss")
    axes[1].legend()

    fig.suptitle("Whisper-small LoRA Fine-Tuning Dynamics (1.77M / 0.73% Trainable Params on Kaggle T4)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = out_dir / "training_curves.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_sdi_and_wer(out_dir: Path) -> Path:
    """Plot 3-way Clean WER/CER and Substitutions/Deletions/Insertions breakdown."""
    models = ["Zero-Shot\n(whisper-small)", "LoRA\n(No SpecAugment)", "LoRA +\nSpecAugment"]
    wers = [50.39, 43.32, 44.56]
    cers = [30.13, 18.79, 19.15]

    subs = [4692, 4504, 4576]
    dels = [1373, 854, 891]
    inss = [1447, 1100, 1176]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: WER & CER grouped bars
    x = [0, 1, 2]
    w = 0.35
    b1 = axes[0].bar([i - w / 2 for i in x], wers, width=w, color="#1d4ed8", label="WER (%)")
    b2 = axes[0].bar([i + w / 2 for i in x], cers, width=w, color="#0d9488", label="CER (%)")
    for bar in b1:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.2f}%", ha="center", fontsize=9, fontweight="bold")
    for bar in b2:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.2f}%", ha="center", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, 60)
    axes[0].set_ylabel("Error Rate (%)")
    axes[0].set_title("3-Way Clean Test WER & CER (418 Clips)")
    axes[0].legend()

    # Right: S / D / I breakdown
    w2 = 0.25
    s_bars = axes[1].bar([i - w2 for i in x], subs, width=w2, color="#6366f1", label="Substitutions (S)")
    d_bars = axes[1].bar(x, dels, width=w2, color="#f59e0b", label="Deletions (D)")
    i_bars = axes[1].bar([i + w2 for i in x], inss, width=w2, color="#ef4444", label="Insertions (I)")
    for bars in (s_bars, d_bars, i_bars):
        for bar in bars:
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 70, f"{int(bar.get_height())}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylim(0, 5400)
    axes[1].set_ylabel("Word Error Count (out of 14,908 words)")
    axes[1].set_title("S / D / I Error Decomposition (Deletions -37.8%, Insertions -24.0%)")
    axes[1].legend()

    fig.suptitle("Clean Test Evaluation & Error Breakdown (google/fleurs hi_in)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = out_dir / "sdi_breakdown.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_snr_crossover(out_dir: Path) -> Path:
    """Plot the calibrated SNR curve highlighting the SpecAugment crossover at 10 dB and 5 dB."""
    conds = ["Clean", "20 dB", "10 dB", "5 dB"]
    x = [0, 1, 2, 3]
    zero = [50.39, 56.94, 73.23, 85.71]
    lora = [43.32, 47.65, 58.84, 69.13]
    spec = [44.56, 47.93, 57.14, 68.84]

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(x, zero, marker="o", linewidth=2.2, color="#64748b", linestyle="--", label="Zero-Shot (50.39% -> 85.71%)")
    plt.plot(x, lora, marker="o", linewidth=2.4, color="#2563eb", label="LoRA (43.32% -> 69.13%)")
    plt.plot(x, spec, marker="s", linewidth=2.4, color="#16a34a", label="LoRA + SpecAugment (44.56% -> 68.84%)")

    for xi, yz, yl, ys in zip(x, zero, lora, spec):
        plt.annotate(f"{yz:.2f}%", (xi, yz), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#475569")
        plt.annotate(f"{yl:.2f}%", (xi, yl), textcoords="offset points", xytext=(-18, -14), ha="center", fontsize=8.5, color="#2563eb", fontweight="bold")
        plt.annotate(f"{ys:.2f}%", (xi, ys), textcoords="offset points", xytext=(18, 8), ha="center", fontsize=8.5, color="#15803d", fontweight="bold")

    plt.axvspan(1.75, 3.25, color="#dcfce7", alpha=0.45, label="SpecAugment Wins (10 dB & 5 dB)")
    plt.xticks(x, conds)
    plt.ylim(38, 93)
    plt.xlabel("Acoustic Condition (SNR)")
    plt.ylabel("Word Error Rate (%)")
    plt.title("Calibrated SNR Stress Test: SpecAugment Crossover Under Heavy Noise")
    plt.legend(loc="upper left")
    plt.tight_layout()
    out_path = out_dir / "snr_crossover.png"
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate visual charts for whisper-lora-asr.")
    parser.add_argument("--out_dir", type=str, default="reports", help="Output directory for PNG charts.")
    args = parser.parse_args()

    setup_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = plot_training_curves(out_dir)
    p2 = plot_sdi_and_wer(out_dir)
    p3 = plot_snr_crossover(out_dir)
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
