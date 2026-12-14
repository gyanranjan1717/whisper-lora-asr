"""Offline pytest suite for whisper-lora-asr (no GPU or network required)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import TARGET_SAMPLE_RATE, normalize_text, resample_audio
from src.evaluate import compute_asr_metrics
from src.noise_eval import add_noise_at_snr
from src.report_gen import PENDING, render_ablation_markdown


def test_resample_audio_48k_stereo_to_16k_mono():
    orig_sr = 48000
    duration_s = 1.0
    t = np.linspace(0, duration_s, int(orig_sr * duration_s), endpoint=False, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.cos(2 * np.pi * 440 * t)], axis=0)

    out = resample_audio(stereo, orig_sr=orig_sr, target_sr=TARGET_SAMPLE_RATE)
    assert out.ndim == 1
    assert out.dtype == np.float32
    assert out.shape[0] == TARGET_SAMPLE_RATE


def test_resample_audio_identity_and_validation():
    arr = np.ones(1600, dtype=np.float32)
    out = resample_audio(arr, orig_sr=16000, target_sr=16000)
    assert np.allclose(out, arr)

    with pytest.raises(ValueError):
        resample_audio(arr, orig_sr=0, target_sr=16000)


def test_normalize_text_deterministic():
    raw = "Hello, World!  It's 2026 — testing_ASR."
    norm = normalize_text(raw)
    assert norm == "hello world it s 2026 testing asr"
    assert normalize_text(None) == ""

    fake_processor = SimpleNamespace(
        tokenizer=SimpleNamespace(normalize=lambda s: f"custom:{s.lower()}")
    )
    assert normalize_text("ABC", processor=fake_processor) == "custom:abc"


@pytest.mark.parametrize("snr_db", [20.0, 10.0, 5.0])
def test_add_noise_at_snr_exact_math(snr_db: float):
    t = np.linspace(0, 1.0, TARGET_SAMPLE_RATE, endpoint=False, dtype=np.float32)
    clean = 0.5 * np.sin(2 * np.pi * 220 * t).astype(np.float32)

    rng = np.random.default_rng(42)
    noisy = add_noise_at_snr(clean, snr_db=snr_db, rng=rng)
    assert noisy.shape == clean.shape
    assert noisy.dtype == np.float32

    noise = noisy.astype(np.float64) - clean.astype(np.float64)
    p_signal = float(np.mean(clean.astype(np.float64) ** 2))
    p_noise = float(np.mean(noise ** 2))
    measured_snr = 10.0 * math.log10(p_signal / p_noise)
    assert abs(measured_snr - snr_db) < 1e-3


def test_add_noise_silent_audio():
    silent = np.zeros(1600, dtype=np.float32)
    noisy = add_noise_at_snr(silent, snr_db=10.0)
    assert np.allclose(noisy, silent)


def test_compute_asr_metrics_wer_and_sdi():
    refs = ["alpha beta gamma", "one two three", "hello world"]
    # Utt 1: 1 substitution (beta->x); Utt 2: 1 deletion (two); Utt 3: 1 insertion (big)
    # Total: 8 ref words, S=1, D=1, I=1, hits=6 -> WER = 3/8 = 0.375
    hyps = ["alpha x gamma", "one three", "hello big world"]

    m = compute_asr_metrics(refs, hyps)
    assert m["substitutions"] == 1
    assert m["deletions"] == 1
    assert m["insertions"] == 1
    assert m["hits"] == 6
    assert m["num_words"] == 8
    assert abs(m["wer"] - 0.375) < 1e-6
    assert m["cer"] > 0.0


def test_report_gen_pending_and_populated(tmp_path):
    empty_md = render_ablation_markdown(tmp_path)
    assert PENDING in empty_md

    (tmp_path / "eval_zeroshot.json").write_text(
        json.dumps(
            {
                "hallucination_filtered_count": 2,
                "hallucination_filtered_rate": 0.02,
                "metrics_unfiltered": {
                    "wer": 0.15,
                    "cer": 0.07,
                    "substitutions": 10,
                    "deletions": 3,
                    "insertions": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    populated_md = render_ablation_markdown(tmp_path)
    assert "15.00%" in populated_md
    assert "7.00%" in populated_md
