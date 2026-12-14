"""Dataset loading, 16 kHz audio resampling, feature extraction, and text normalization."""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import numpy as np

TARGET_SAMPLE_RATE = 16000
DEFAULT_MODEL_NAME = "openai/whisper-small"
DEFAULT_LANG = "hi_in"
SEED = 42

FLEURS_LANG_TO_WHISPER = {
    "hi_in": "hindi",
    "en_us": "english",
    "bn_in": "bengali",
    "ta_in": "tamil",
    "te_in": "telugu",
    "mr_in": "marathi",
    "es_419": "spanish",
    "fr_fr": "french",
    "de_de": "german",
}


def get_whisper_language(fleurs_lang: str) -> str:
    """Map a FLEURS language code (e.g., 'en_in', 'hi_in') to Whisper's language name."""
    return FLEURS_LANG_TO_WHISPER.get(fleurs_lang, "english")


def resample_audio(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample a 1D or 2D audio array to ``target_sr`` Hz as float32 mono.

    Uses ``librosa.resample`` when available and falls back to ``scipy.signal.resample_poly``
    so offline tests work without optional audio dependencies.
    """
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got orig_sr={orig_sr}, target_sr={target_sr}")

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Convert (channels, samples) or (samples, channels) to mono
        axis = 0 if arr.shape[0] <= arr.shape[1] else 1
        arr = np.mean(arr, axis=axis, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    if orig_sr == target_sr or arr.size == 0:
        return arr

    try:
        import librosa

        return librosa.resample(arr, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        from scipy.signal import resample_poly

        divisor = math.gcd(orig_sr, target_sr)
        up = target_sr // divisor
        down = orig_sr // divisor
        return resample_poly(arr, up, down).astype(np.float32)


def normalize_text(text: str, processor: Any = None) -> str:
    """Deterministically normalize transcript text identically across all runs.

    Uses ``processor.tokenizer.normalize`` when a WhisperProcessor is provided;
    otherwise applies a deterministic Whisper-compatible Unicode/punctuation normalization.
    """
    if text is None:
        return ""
    if processor is not None and hasattr(processor, "tokenizer") and hasattr(processor.tokenizer, "normalize"):
        return processor.tokenizer.normalize(text).strip()

    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    # Remove punctuation while preserving letters, digits, and whitespace
    normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
    normalized = re.sub(r"_+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def load_processor(model_name: str = DEFAULT_MODEL_NAME, lang: str = DEFAULT_LANG):
    """Load WhisperProcessor configured for transcription in the target language."""
    from transformers import WhisperProcessor

    whisper_lang = get_whisper_language(lang)
    return WhisperProcessor.from_pretrained(model_name, language=whisper_lang, task="transcribe")


def load_fleurs_splits(
    lang: str = DEFAULT_LANG,
    seed: int = SEED,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
):
    """Load google/fleurs with strict train / validation / test isolation."""
    from datasets import Audio, load_dataset

    dataset = load_dataset("google/fleurs", lang)
    for split_name in ("train", "validation", "test"):
        dataset[split_name] = dataset[split_name].cast_column(
            "audio", Audio(sampling_rate=TARGET_SAMPLE_RATE)
        )

    limits = {
        "train": max_train_samples,
        "validation": max_val_samples,
        "test": max_test_samples,
    }
    for split_name, limit in limits.items():
        if limit is not None and limit < len(dataset[split_name]):
            dataset[split_name] = dataset[split_name].shuffle(seed=seed).select(range(limit))

    return dataset


def prepare_fleurs_features(batch: dict[str, Any], processor: Any) -> dict[str, Any]:
    """Compute 80-channel log-Mel input features and normalized token labels."""
    audio = batch["audio"]
    arr = resample_audio(audio["array"], orig_sr=audio["sampling_rate"], target_sr=TARGET_SAMPLE_RATE)
    features = processor.feature_extractor(arr, sampling_rate=TARGET_SAMPLE_RATE).input_features[0]
    text = normalize_text(batch.get("transcription", batch.get("raw_transcription", "")), processor)
    labels = processor.tokenizer(text).input_ids
    return {"input_features": features, "labels": labels}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Data collator that pads Whisper log-Mel features and masks padding labels with -100."""

    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
