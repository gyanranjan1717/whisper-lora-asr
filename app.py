"""Lightweight Gradio inference demo with latency and Real-Time Factor (RTF) readout."""

from __future__ import annotations

import os
import time
from typing import Any

from src.data import DEFAULT_LANG, DEFAULT_MODEL_NAME, TARGET_SAMPLE_RATE, resample_audio
from src.evaluate import load_whisper_for_eval, transcribe_batch

_MODEL_CACHE: dict[str, tuple[Any, Any, str, Any]] = {}


def _get_model(lang: str) -> tuple[Any, Any, str, Any]:
    model_name = os.environ.get("WHISPER_MODEL_DIR", DEFAULT_MODEL_NAME)
    adapter_dir = os.environ.get("WHISPER_ADAPTER_DIR") or None
    cache_key = f"{model_name}::{adapter_dir}::{lang}"
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = load_whisper_for_eval(
            model_name=model_name,
            lang=lang,
            adapter_dir=adapter_dir,
        )
    return _MODEL_CACHE[cache_key]


def transcribe_audio(audio: tuple[int, Any] | None, lang: str = DEFAULT_LANG) -> tuple[str, str, str]:
    """Transcribe mic or WAV upload and return (text, latency_str, rtf_str)."""
    if audio is None:
        return "", "0.000 s", "0.0000"

    sr, data = audio
    import numpy as np

    arr = np.asarray(data, dtype=np.float32)
    if np.issubdtype(np.asarray(data).dtype, np.integer):
        max_val = float(np.iinfo(np.asarray(data).dtype).max)
        arr = arr / max(max_val, 1.0)

    audio_16k = resample_audio(arr, orig_sr=int(sr), target_sr=TARGET_SAMPLE_RATE)
    audio_duration_s = len(audio_16k) / TARGET_SAMPLE_RATE

    model, processor, device, dtype = _get_model(lang)
    t0 = time.perf_counter()
    texts, _ = transcribe_batch(model, processor, [audio_16k], device=device, dtype=dtype)
    inference_s = time.perf_counter() - t0

    rtf = inference_s / max(audio_duration_s, 1e-6)
    return texts[0], f"{inference_s:.3f} s", f"{rtf:.4f} (audio: {audio_duration_s:.2f} s)"


def build_demo():
    """Construct the Gradio Blocks interface."""
    import gradio as gr

    with gr.Blocks(title="Whisper-small LoRA ASR Demo") as demo:
        gr.Markdown("# Whisper-small LoRA ASR Demo\nUpload a WAV file or record from your microphone.")
        with gr.Row():
            audio_in = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Input Audio")
            lang_in = gr.Dropdown(choices=["hi_in", "en_us", "bn_in", "ta_in", "te_in", "mr_in"], value=DEFAULT_LANG, label="Language")
        btn = gr.Button("Transcribe", variant="primary")
        text_out = gr.Textbox(label="Transcription", lines=3)
        with gr.Row():
            lat_out = gr.Textbox(label="Inference Latency")
            rtf_out = gr.Textbox(label="Real-Time Factor (RTF)")

        btn.click(fn=transcribe_audio, inputs=[audio_in, lang_in], outputs=[text_out, lat_out, rtf_out])
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
