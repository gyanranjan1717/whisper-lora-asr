"""Held-out test evaluation with WER, CER, S/D/I breakdown, and no_speech_prob filtering."""

from __future__ import annotations

import argparse
import json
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


def _levenshtein_sdi(ref_tokens: list[str], hyp_tokens: list[str]) -> tuple[int, int, int, int]:
    """Compute (substitutions, deletions, insertions, hits) via standard Wagner-Fischer DP."""
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)  # (cost, S, D, I)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                candidates = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                ]
                dp[i][j] = min(candidates, key=lambda x: x[0])

    _, s, d, ins_cnt = dp[n][m]
    hits = n - s - d
    return s, d, ins_cnt, hits


def compute_asr_metrics(references: list[str], hypotheses: list[str]) -> dict[str, Any]:
    """Compute WER, CER, and Substitutions / Deletions / Insertions.

    Uses ``jiwer.process_words`` and ``jiwer.cer`` when installed, with an exact
    pure-Python Levenshtein fallback for offline environments.
    """
    if len(references) != len(hypotheses):
        raise ValueError(f"Mismatched lengths: {len(references)} references vs {len(hypotheses)} hypotheses")

    try:
        import jiwer

        word_out = jiwer.process_words(references, hypotheses)
        cer_val = jiwer.cer(references, hypotheses)
        return {
            "wer": float(word_out.wer),
            "cer": float(cer_val),
            "substitutions": int(word_out.substitutions),
            "deletions": int(word_out.deletions),
            "insertions": int(word_out.insertions),
            "hits": int(word_out.hits),
            "num_words": int(word_out.hits + word_out.substitutions + word_out.deletions),
        }
    except ImportError:
        total_s = total_d = total_i = total_hits = total_words = 0
        char_edits = total_chars = 0
        for ref, hyp in zip(references, hypotheses):
            ref_w = ref.split()
            hyp_w = hyp.split()
            s, d, ins_cnt, hits = _levenshtein_sdi(ref_w, hyp_w)
            total_s += s
            total_d += d
            total_i += ins_cnt
            total_hits += hits
            total_words += len(ref_w)

            cs, cd, ci, _ = _levenshtein_sdi(list(ref), list(hyp))
            char_edits += cs + cd + ci
            total_chars += len(ref)

        wer_val = (total_s + total_d + total_i) / max(total_words, 1)
        cer_val = char_edits / max(total_chars, 1)
        return {
            "wer": float(wer_val),
            "cer": float(cer_val),
            "substitutions": int(total_s),
            "deletions": int(total_d),
            "insertions": int(total_i),
            "hits": int(total_hits),
            "num_words": int(total_words),
        }


def load_whisper_for_eval(
    model_name: str = DEFAULT_MODEL_NAME,
    lang: str = DEFAULT_LANG,
    adapter_dir: str | None = None,
):
    """Load Whisper base or PEFT LoRA model in eval mode."""
    import torch
    from transformers import WhisperForConditionalGeneration

    processor = load_processor(model_name, lang)
    whisper_lang = get_whisper_language(lang)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = whisper_lang
    model.generation_config.task = "transcribe"
    model.to(device)
    model.eval()
    return model, processor, device, dtype


def transcribe_batch(
    model: Any,
    processor: Any,
    audio_arrays: list[Any],
    device: str,
    dtype: Any,
) -> tuple[list[str], list[float]]:
    """Transcribe a batch of 16 kHz audio arrays and return (texts, no_speech_probs)."""
    import torch

    inputs = processor.feature_extractor(
        audio_arrays,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)

    no_speech_id = processor.tokenizer.convert_tokens_to_ids("<|nospeech|>")
    with torch.no_grad():
        outputs = model.generate(
            input_features=input_features,
            max_new_tokens=225,
            return_dict_in_generate=True,
            output_scores=True,
        )

    texts = processor.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)

    no_speech_probs: list[float] = []
    if outputs.scores and no_speech_id is not None and no_speech_id >= 0:
        first_step_logits = outputs.scores[0].float()
        probs = torch.softmax(first_step_logits, dim=-1)
        no_speech_probs = probs[:, no_speech_id].detach().cpu().tolist()
    else:
        no_speech_probs = [0.0] * len(texts)

    return texts, no_speech_probs


def evaluate_audio_samples(
    model: Any,
    processor: Any,
    audio_arrays: list[Any],
    raw_references: list[str],
    device: str,
    dtype: Any,
    batch_size: int = 8,
    no_speech_threshold: float = 0.6,
) -> dict[str, Any]:
    """Run batched evaluation and return raw/filtered metrics, S/D/I, and top-10 worst utterances."""
    raw_preds: list[str] = []
    no_speech_probs: list[float] = []

    for start in range(0, len(audio_arrays), batch_size):
        end = start + batch_size
        batch_texts, batch_probs = transcribe_batch(
            model, processor, audio_arrays[start:end], device=device, dtype=dtype
        )
        raw_preds.extend(batch_texts)
        no_speech_probs.extend(batch_probs)

    refs_norm = [normalize_text(r, processor) for r in raw_references]
    hyps_norm = [normalize_text(p, processor) for p in raw_preds]

    filtered_hyps = [
        "" if prob >= no_speech_threshold else hyp
        for hyp, prob in zip(hyps_norm, no_speech_probs)
    ]
    filtered_count = sum(1 for prob in no_speech_probs if prob >= no_speech_threshold)

    metrics_unfiltered = compute_asr_metrics(refs_norm, hyps_norm)
    metrics_filtered = compute_asr_metrics(refs_norm, filtered_hyps)

    per_utterance = []
    for idx, (ref, hyp, prob) in enumerate(zip(refs_norm, hyps_norm, no_speech_probs)):
        utt_m = compute_asr_metrics([ref], [hyp])
        per_utterance.append(
            {
                "index": idx,
                "wer": utt_m["wer"],
                "substitutions": utt_m["substitutions"],
                "deletions": utt_m["deletions"],
                "insertions": utt_m["insertions"],
                "no_speech_prob": round(float(prob), 4),
                "reference": ref,
                "hypothesis": hyp,
            }
        )

    worst_10 = sorted(per_utterance, key=lambda x: x["wer"], reverse=True)[:10]

    return {
        "num_utterances": len(refs_norm),
        "no_speech_threshold": no_speech_threshold,
        "hallucination_filtered_count": filtered_count,
        "hallucination_filtered_rate": round(filtered_count / max(len(refs_norm), 1), 4),
        "metrics_unfiltered": metrics_unfiltered,
        "metrics_filtered": metrics_filtered,
        "top_10_worst": worst_10,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Whisper zero-shot or LoRA on held-out FLEURS test split.")
    parser.add_argument("--lang", type=str, default=DEFAULT_LANG, help="FLEURS language config.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME, help="Base Whisper model ID.")
    parser.add_argument("--adapter_dir", type=str, default=None, help="Path to LoRA adapter; omit for zero-shot.")
    parser.add_argument("--split", type=str, default="test", help="Must be 'test' to prevent data leakage.")
    parser.add_argument("--no_speech_threshold", type=float, default=0.6, help="no_speech_prob threshold.")
    parser.add_argument("--batch_size", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on test samples.")
    parser.add_argument("--out_json", type=str, default="outputs/eval_results.json", help="Output JSON path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.split != "test":
        raise ValueError(f"Strict rule violation: evaluation is only permitted on 'test', got '{args.split}'.")

    dataset = load_fleurs_splits(lang=args.lang, seed=SEED, max_test_samples=args.max_samples)
    test_ds = dataset["test"]

    audio_arrays = [
        resample_audio(ex["audio"]["array"], orig_sr=ex["audio"]["sampling_rate"], target_sr=TARGET_SAMPLE_RATE)
        for ex in test_ds
    ]
    raw_refs = [ex.get("transcription", ex.get("raw_transcription", "")) for ex in test_ds]

    model, processor, device, dtype = load_whisper_for_eval(
        model_name=args.model_name,
        lang=args.lang,
        adapter_dir=args.adapter_dir,
    )
    results = evaluate_audio_samples(
        model=model,
        processor=processor,
        audio_arrays=audio_arrays,
        raw_references=raw_refs,
        device=device,
        dtype=dtype,
        batch_size=args.batch_size,
        no_speech_threshold=args.no_speech_threshold,
    )
    results["lang"] = args.lang
    results["model_name"] = args.model_name
    results["adapter_dir"] = args.adapter_dir or "zero-shot"

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    m = results["metrics_unfiltered"]
    print(
        f"[{results['adapter_dir']}] WER={m['wer']:.4f} CER={m['cer']:.4f} "
        f"(S={m['substitutions']}, D={m['deletions']}, I={m['insertions']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
