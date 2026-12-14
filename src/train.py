"""PEFT LoRA fine-tuning script for openai/whisper-small with optional SpecAugment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import (
    DEFAULT_LANG,
    DEFAULT_MODEL_NAME,
    SEED,
    DataCollatorSpeechSeq2SeqWithPadding,
    get_whisper_language,
    load_fleurs_splits,
    load_processor,
    prepare_fleurs_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune openai/whisper-small with PEFT LoRA.")
    parser.add_argument("--lang", type=str, default=DEFAULT_LANG, help="FLEURS language config (e.g., en_in, hi_in).")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME, help="Base Whisper model ID.")
    parser.add_argument("--output_dir", type=str, default="outputs/whisper-small-lora", help="Directory to save adapters.")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-device train/eval batch size.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--use_spec_augment", action="store_true", help="Enable SpecAugment during training.")
    parser.add_argument("--mask_time_prob", type=float, default=0.05, help="SpecAugment time masking probability.")
    parser.add_argument("--mask_feature_prob", type=float, default=0.04, help="SpecAugment frequency masking probability.")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA scaling alpha.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Optional cap on train samples.")
    parser.add_argument("--max_val_samples", type=int, default=None, help="Optional cap on validation samples.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed.")
    return parser.parse_args()


def train(args: argparse.Namespace) -> Path:
    """Run LoRA fine-tuning and persist adapter weights + training history."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        set_seed,
    )

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = load_processor(args.model_name, args.lang)
    whisper_lang = get_whisper_language(args.lang)

    dataset = load_fleurs_splits(
        lang=args.lang,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    train_ds = dataset["train"].map(
        lambda b: prepare_fleurs_features(b, processor),
        remove_columns=dataset["train"].column_names,
    )
    val_ds = dataset["validation"].map(
        lambda b: prepare_fleurs_features(b, processor),
        remove_columns=dataset["validation"].column_names,
    )

    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = whisper_lang
    model.generation_config.task = "transcribe"

    if args.use_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = args.mask_time_prob
        model.config.mask_feature_prob = args.mask_feature_prob
    else:
        model.config.apply_spec_augment = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    use_fp16 = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        num_train_epochs=args.epochs,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,
    )

    trainer.train()

    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))

    history = {
        "lang": args.lang,
        "model_name": args.model_name,
        "use_spec_augment": args.use_spec_augment,
        "mask_time_prob": args.mask_time_prob if args.use_spec_augment else 0.0,
        "mask_feature_prob": args.mask_feature_prob if args.use_spec_augment else 0.0,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "log_history": trainer.state.log_history,
    }
    history_path = out_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved LoRA adapter and training history to {out_dir}")
    return out_dir


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
