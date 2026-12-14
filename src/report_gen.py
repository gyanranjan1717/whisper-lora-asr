"""Generate reports/ablation.md strictly from measured JSON outputs (no fabricated metrics)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PENDING = "[PENDING_KAGGLE_RUN]"


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.2f}%" if val is not None else PENDING


def _fmt_num(val: Any, suffix: str = "") -> str:
    return f"{val}{suffix}" if val is not None else PENDING


def render_ablation_markdown(outputs_dir: Path) -> str:
    eval_files = {
        "Zero-shot `openai/whisper-small`": _load_json_if_exists(outputs_dir / "eval_zeroshot.json"),
        "LoRA (no SpecAugment)": _load_json_if_exists(outputs_dir / "eval_lora.json"),
        "LoRA + SpecAugment": _load_json_if_exists(outputs_dir / "eval_specaug.json"),
    }
    noise_data = _load_json_if_exists(outputs_dir / "noise_eval.json")
    quant_data = _load_json_if_exists(outputs_dir / "quantize_bench.json")

    lines: list[str] = [
        "# Whisper-small LoRA Ablation & Benchmark Report",
        "",
        "> **Note:** Every value below is populated programmatically from `outputs/*.json` generated on Kaggle T4. "
        f"Any unexecuted section displays `{PENDING}`.",
        "",
        "## 1. 3-Way Clean Test Ablation & S/D/I Error Breakdown",
        "",
        "| Model | WER | CER | Substitutions (S) | Deletions (D) | Insertions (I) | Hallucinations Filtered |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label, data in eval_files.items():
        if data and "metrics_unfiltered" in data:
            m = data["metrics_unfiltered"]
            filt = f"{data.get('hallucination_filtered_count', 0)} ({_fmt_pct(data.get('hallucination_filtered_rate'))})"
            lines.append(
                f"| {label} | {_fmt_pct(m['wer'])} | {_fmt_pct(m['cer'])} | "
                f"{m['substitutions']} | {m['deletions']} | {m['insertions']} | {filt} |"
            )
        else:
            lines.append(f"| {label} | {PENDING} | {PENDING} | {PENDING} | {PENDING} | {PENDING} | {PENDING} |")

    lines.extend([
        "",
        "## 2. Calibrated SNR Stress Test (Clean vs. 20 dB / 10 dB / 5 dB)",
        "",
        "| Model | Clean WER | 20 dB SNR WER | 10 dB SNR WER | 5 dB SNR WER |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])

    if noise_data and "models" in noise_data:
        for model_name, conds in noise_data["models"].items():
            clean_w = _fmt_pct(conds.get("clean", {}).get("wer"))
            w20 = _fmt_pct(conds.get("20", {}).get("wer"))
            w10 = _fmt_pct(conds.get("10", {}).get("wer"))
            w5 = _fmt_pct(conds.get("5", {}).get("wer"))
            lines.append(f"| {model_name} | {clean_w} | {w20} | {w10} | {w5} |")
    else:
        for label in ("Zero-Shot", "LoRA", "LoRA + SpecAugment"):
            lines.append(f"| {label} | {PENDING} | {PENDING} | {PENDING} | {PENDING} |")

    lines.extend([
        "",
        "![SNR Robustness Curve](snr_curve.png)",
        "",
        "## 3. Merged LoRA Inference Benchmark: FP16 vs. INT8",
        "",
        "| Backend | WER | CER | Real-Time Factor (RTF) | Peak GPU VRAM (MB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])

    if quant_data and "benchmarks" in quant_data:
        for b in quant_data["benchmarks"]:
            lines.append(
                f"| `{b['backend']}` | {_fmt_pct(b.get('wer'))} | {_fmt_pct(b.get('cer'))} | "
                f"{_fmt_num(b.get('rtf'))} | {_fmt_num(b.get('peak_vram_mb'))} |"
            )
    else:
        for backend in ("pytorch_fp16", "bnb_int8", "faster_whisper_int8"):
            lines.append(f"| `{backend}` | {PENDING} | {PENDING} | {PENDING} | {PENDING} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render reports/ablation.md from measured JSON outputs.")
    parser.add_argument("--outputs_dir", type=str, default="outputs", help="Directory containing eval/noise/quant JSONs.")
    parser.add_argument("--report_path", type=str, default="reports/ablation.md", help="Destination markdown report.")
    args = parser.parse_args()

    md = render_ablation_markdown(Path(args.outputs_dir))
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    print(f"Generated {report_path}")


if __name__ == "__main__":
    main()
