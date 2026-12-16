"""Script de fine-tuning LoRA / QLoRA pour ArStemLLM (Qwen2.5-1.5B-Instruct).

Entraîne un adaptateur LoRA sur les paires chat (système + mot -> JSON) en
calculant la loss uniquement sur la réponse de l'assistant. Utilise QLoRA 4 bits
lorsqu'un GPU CUDA est disponible.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class AssistantOnlyDataCollator:
    """Data collator qui padde input_ids, attention_mask et labels (-100)."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feat in features:
            pad_len = max_len - len(feat["input_ids"])
            batch_input_ids.append(feat["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(feat["attention_mask"] + [0] * pad_len)
            batch_labels.append(feat["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def tokenize_assistant_only(
    example: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Tokenize un exemple chat et masque tout sauf la réponse de l'assistant.

    Args:
        example: Exemple contenant la clé ``messages``.
        tokenizer: Tokenizer HuggingFace compatible chat template Qwen.
        max_seq_len: Longueur maximale de séquence.

    Returns:
        Dictionnaire ``input_ids``, ``attention_mask``, ``labels``.
    """
    messages: list[dict[str, str]] = example["messages"]
    prompt_messages = messages[:-1]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )["input_ids"]
    full_encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_len,
    )

    input_ids: list[int] = full_encoded["input_ids"]
    attention_mask: list[int] = full_encoded["attention_mask"]

    # Masquer la partie système + utilisateur avec -100 pour ne calculer la loss
    # que sur la réponse JSON de l'assistant (et son token de fin).
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI pour l'entraînement LoRA."""
    parser = argparse.ArgumentParser(
        description="Fine-tuning QLoRA de Qwen2.5-1.5B-Instruct pour ArStemLLM."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Nom ou chemin du modèle de base HuggingFace.",
    )
    parser.add_argument(
        "--train_file",
        type=Path,
        default=Path("data/train.jsonl"),
        help="Fichier JSONL d'entraînement.",
    )
    parser.add_argument(
        "--val_file",
        type=Path,
        default=Path("data/val.jsonl"),
        help="Fichier JSONL de validation.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/jidhai-lora"),
        help="Dossier de sauvegarde de l'adaptateur LoRA.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=60000,
        help="Nombre maximal d'exemples d'entraînement (défaut 60000).",
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=2000,
        help="Nombre maximal d'exemples de validation.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Nombre d'époques d'entraînement.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Taux d'apprentissage initial.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Taille de batch par GPU.",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=2,
        help="Nombre d'étapes d'accumulation de gradient.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=96,
        help="Longueur maximale de séquence.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
        help="Proportion d'étapes de warmup (défaut 0.03 = 3%%).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire.",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=50,
        help="Fréquence de journalisation de la loss.",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Fréquence de sauvegarde des checkpoints.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Force le lancement sur CPU (non recommandé, lent, sans QLoRA 4 bits).",
    )
    return parser.parse_args()


def _check_dependencies() -> tuple[Any, ...]:
    """Vérifie la présence des bibliothèques d'entraînement requises."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from peft import LoraConfig, prepare_model_for_kbit_training  # type: ignore[import-not-found]
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        logger.error(
            "Dépendance manquante pour l'entraînement : %s. "
            "Installez les dépendances avec : pip install -r requirements.txt",
            exc,
        )
        sys.exit(1)

    return (
        load_dataset,
        LoraConfig,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        SFTConfig,
        SFTTrainer,
    )


def main() -> None:
    """Exécute le pipeline complet de fine-tuning QLoRA."""
    args = parse_args()

    has_cuda = torch.cuda.is_available()
    if not has_cuda:
        logger.warning(
            "Aucun GPU CUDA détecté ! Un GPU CUDA est fortement recommandé pour "
            "le fine-tuning QLoRA 4 bits de Qwen2.5-1.5B-Instruct."
        )
        if not args.allow_cpu:
            logger.error(
                "Arrêt de l'entraînement : aucun GPU CUDA disponible. "
                "Exécutez sur une machine avec GPU (Colab / CUDA) ou passez --allow_cpu "
                "pour un test minimal, ou utilisez --use_cpu dans app.py / evaluate.py."
            )
            sys.exit(1)

    if not args.train_file.exists():
        raise FileNotFoundError(
            f"Fichier d'entraînement introuvable : {args.train_file}. "
            "Exécutez d'abord : python src/prepare_data.py"
        )

    (
        load_dataset,
        LoraConfig,
        prepare_model_for_kbit_training,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        SFTConfig,
        SFTTrainer,
    ) = _check_dependencies()

    torch.manual_seed(args.seed)

    # Charger les datasets JSONL
    data_files: dict[str, str] = {"train": str(args.train_file)}
    if args.val_file.exists():
        data_files["validation"] = str(args.val_file)
    raw_datasets = load_dataset("json", data_files=data_files)

    train_ds = raw_datasets["train"]
    if args.max_train_samples > 0 and len(train_ds) > args.max_train_samples:
        train_ds = train_ds.select(range(args.max_train_samples))
    logger.info("Exemples d'entraînement sélectionnés : %d", len(train_ds))

    val_ds = raw_datasets.get("validation")
    if val_ds is not None and args.max_val_samples > 0 and len(val_ds) > args.max_val_samples:
        val_ds = val_ds.select(range(args.max_val_samples))

    # Charger le tokenizer
    logger.info("Chargement du tokenizer : %s", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Prétraiter avec masquage assistant-only
    logger.info("Tokenisation avec calcul de loss uniquement sur la réponse assistant...")
    tokenized_train = train_ds.map(
        lambda ex: tokenize_assistant_only(ex, tokenizer, args.max_seq_len),
        remove_columns=train_ds.column_names,
        desc="Tokenisation train",
    )
    tokenized_val = None
    if val_ds is not None:
        tokenized_val = val_ds.map(
            lambda ex: tokenize_assistant_only(ex, tokenizer, args.max_seq_len),
            remove_columns=val_ds.column_names,
            desc="Tokenisation val",
        )

    # Précision et quantification QLoRA 4 bits si GPU CUDA
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = has_cuda and not use_bf16
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

    model_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if has_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    logger.info("Chargement du modèle %s (bf16=%s, fp16=%s)...", args.model_name, use_bf16, use_fp16)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False

    if has_cuda:
        model = prepare_model_for_kbit_training(model)

    # Configuration LoRA conforme aux spécifications
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Construction compatible de SFTConfig selon la version de trl installée
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": args.warmup_ratio,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "seed": args.seed,
        "report_to": "none",
        "optim": "paged_adamw_8bit" if has_cuda else "adamw_torch",
    }
    if tokenized_val is not None:
        if "eval_strategy" in sft_sig:
            sft_kwargs["eval_strategy"] = "steps"
        elif "evaluation_strategy" in sft_sig:
            sft_kwargs["evaluation_strategy"] = "steps"
        sft_kwargs["eval_steps"] = args.save_steps
    if "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = args.max_seq_len
    elif "max_length" in sft_sig:
        sft_kwargs["max_length"] = args.max_seq_len
    if "dataset_kwargs" in sft_sig:
        sft_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "remove_unused_columns" in sft_sig:
        sft_kwargs["remove_unused_columns"] = False

    training_args = SFTConfig(**sft_kwargs)
    collator = AssistantOnlyDataCollator(pad_token_id=tokenizer.pad_token_id)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_train,
        "eval_dataset": tokenized_val,
        "peft_config": lora_config,
        "data_collator": collator,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    logger.info("Démarrage du fine-tuning LoRA...")
    train_result = trainer.train()
    logger.info("Entraînement terminé. Loss finale : %s", train_result.training_loss)

    # Sauvegarder l'adaptateur LoRA et le tokenizer
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    logger.info("Adaptateur LoRA sauvegardé dans %s.", args.output_dir)

    # Sauvegarder l'historique de loss
    log_history_path = args.output_dir / "training_logs.json"
    with log_history_path.open("w", encoding="utf-8") as fh:
        json.dump(trainer.state.log_history, fh, ensure_ascii=False, indent=2)
    logger.info("Logs d'entraînement enregistrés dans %s.", log_history_path)


if __name__ == "__main__":
    main()
