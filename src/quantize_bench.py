"""Merge LoRA adapters and benchmark FP16 vs. INT8 (bitsandbytes / CTranslate2) RTF, WER, and VRAM."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.data import (
    DEFAULT_LANG,
    DEFAULT_MODEL_NAME,
    SEED,
    TARGET_SAMPLE_RATE,
    get_whisper_language,
    load_fleurs_splits,
    load_processor,
    normalize_text,
    resample_audio,
)
from src.evaluate import compute_asr_metrics


def merge_lora_adapter(
    model_name: str,
    adapter_dir: str,
    merged_dir: str | Path,
    lang: str = DEFAULT_LANG,
) -> Path:
    """Merge PEFT LoRA weights into base Whisper model via ``merge_and_unload()`` and save."""
    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration

    out_dir = Path(merged_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(model_name, lang)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base_model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = peft_model.merge_and_unload()

    merged_model.config.forced_decoder_ids = None
    merged_model.config.suppress_tokens = []
    merged_model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    return out_dir


def _benchmark_hf_model(
    model_dir: str | Path,
    lang: str,
    audio_arrays: list[Any],
    raw_refs: list[str],
    load_in_8bit: bool = False,
) -> dict[str, Any]:
    """Benchmark a Hugging Face Whisper model (FP16 or bitsandbytes INT8)."""
    import torch
    from transformers import BitsAndBytesConfig, WhisperForConditionalGeneration

    processor = load_processor(str(model_dir), lang)
    whisper_lang = get_whisper_language(lang)
    has_cuda = torch.cuda.is_available()

    if has_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if load_in_8bit:
        if not has_cuda:
            raise RuntimeError("bitsandbytes INT8 benchmarking requires a CUDA GPU.")
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir),
            quantization_config=bnb_config,
            device_map="auto",
        )
        dtype = torch.float16
    else:
        dtype = torch.float16 if has_cuda else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), torch_dtype=dtype)
        model.to("cuda" if has_cuda else "cpu")

    model.config.forced_decoder_ids = None
    model.generation_config.language = whisper_lang
    model.generation_config.task = "transcribe"
    model.eval()

    device = "cuda" if has_cuda else "cpu"
    total_audio_s = sum(len(a) / TARGET_SAMPLE_RATE for a in audio_arrays)
    preds: list[str] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for arr in audio_arrays:
            inputs = processor.feature_extractor(arr, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
            feats = inputs.input_features.to(device=device, dtype=dtype)
            gen_ids = model.generate(input_features=feats, max_new_tokens=225)
            preds.append(processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0])
    if has_cuda:
        torch.cuda.synchronize()
    inference_s = time.perf_counter() - t0

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if has_cuda else 0.0
    refs_norm = [normalize_text(r, processor) for r in raw_refs]
    hyps_norm = [normalize_text(p, processor) for p in preds]
    metrics = compute_asr_metrics(refs_norm, hyps_norm)

    return {
        "backend": "bnb_int8" if load_in_8bit else ("pytorch_fp16" if has_cuda else "pytorch_fp32"),
        "num_utterances": len(audio_arrays),
        "total_audio_s": round(total_audio_s, 3),
        "inference_s": round(inference_s, 3),
        "rtf": round(inference_s / max(total_audio_s, 1e-6), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "wer": metrics["wer"],
        "cer": metrics["cer"],
    }


def _benchmark_faster_whisper(
    merged_dir: str | Path,
    ct2_dir: str | Path,
    lang: str,
    audio_arrays: list[Any],
    raw_refs: list[str],
    compute_type: str = "int8",
) -> dict[str, Any]:
    """Convert merged model to CTranslate2 and benchmark with faster-whisper."""
    import subprocess

    import torch
    from faster_whisper import WhisperModel

    ct2_path = Path(ct2_dir)
    if not ct2_path.exists():
        cmd = [
            "ct2-transformers-converter",
            "--model",
            str(merged_dir),
            "--output_dir",
            str(ct2_path),
            "--quantization",
            compute_type,
            "--force",
        ]
        subprocess.run(cmd, check=True)

    processor = load_processor(str(merged_dir), lang)
    whisper_lang = get_whisper_language(lang)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    fw_model = WhisperModel(str(ct2_path), device=device, compute_type=compute_type)
    total_audio_s = sum(len(a) / TARGET_SAMPLE_RATE for a in audio_arrays)
    preds: list[str] = []

    t0 = time.perf_counter()
    for arr in audio_arrays:
        segments, _ = fw_model.transcribe(arr, language=whisper_lang, beam_size=1)
        preds.append(" ".join(seg.text for seg in segments).strip())
    inference_s = time.perf_counter() - t0

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    refs_norm = [normalize_text(r, processor) for r in raw_refs]
    hyps_norm = [normalize_text(p, processor) for p in preds]
    metrics = compute_asr_metrics(refs_norm, hyps_norm)

    return {
        "backend": f"faster_whisper_{compute_type}",
        "num_utterances": len(audio_arrays),
        "total_audio_s": round(total_audio_s, 3),
        "inference_s": round(inference_s, 3),
        "rtf": round(inference_s / max(total_audio_s, 1e-6), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "wer": metrics["wer"],
        "cer": metrics["cer"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and benchmark FP16 vs. INT8 RTF/WER/VRAM.")
    parser.add_argument("--lang", type=str, default=DEFAULT_LANG, help="FLEURS language config.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME, help="Base Whisper model ID.")
    parser.add_argument("--adapter_dir", type=str, required=True, help="Trained LoRA adapter directory.")
    parser.add_argument("--merged_dir", type=str, default="outputs/merged-whisper-small", help="Merged model output dir.")
    parser.add_argument("--ct2_dir", type=str, default="outputs/ct2-int8-whisper-small", help="CTranslate2 INT8 dir.")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["all", "bnb_int8", "ct2_int8"],
        default="all",
        help="Quantization backend to benchmark alongside FP16.",
    )
    parser.add_argument("--max_samples", type=int, default=50, help="Number of test samples for latency benchmark.")
    parser.add_argument("--out_json", type=str, default="outputs/quantize_bench.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged_path = merge_lora_adapter(
        model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        merged_dir=args.merged_dir,
        lang=args.lang,
    )

    dataset = load_fleurs_splits(lang=args.lang, seed=SEED, max_test_samples=args.max_samples)
    test_ds = dataset["test"]
    audio_arrays = [
        resample_audio(ex["audio"]["array"], orig_sr=ex["audio"]["sampling_rate"], target_sr=TARGET_SAMPLE_RATE)
        for ex in test_ds
    ]
    raw_refs = [ex.get("transcription", ex.get("raw_transcription", "")) for ex in test_ds]

    benchmarks: list[dict[str, Any]] = [
        _benchmark_hf_model(merged_path, args.lang, audio_arrays, raw_refs, load_in_8bit=False)
    ]
    if args.backend in ("all", "bnb_int8"):
        benchmarks.append(_benchmark_hf_model(merged_path, args.lang, audio_arrays, raw_refs, load_in_8bit=True))
    if args.backend in ("all", "ct2_int8"):
        benchmarks.append(
            _benchmark_faster_whisper(merged_path, args.ct2_dir, args.lang, audio_arrays, raw_refs, compute_type="int8")
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"lang": args.lang, "benchmarks": benchmarks}, indent=2), encoding="utf-8")
    for b in benchmarks:
        print(f"[{b['backend']}] WER={b['wer']:.4f} RTF={b['rtf']:.4f} PeakVRAM={b['peak_vram_mb']} MB")


if __name__ == "__main__":
    main()
