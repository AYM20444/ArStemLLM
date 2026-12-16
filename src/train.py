"""Script de fine-tuning LoRA / QLoRA pour ArStemLLM (Qwen2.5-1.5B-Instruct).

Optimisé pour GPU local 8 Go VRAM (ex. RTX 4060) sur plusieurs époques :
- Détection automatique de la précision GPU : bf16 si compute capability >= 8, sinon fp16.
- QLoRA 4 bits (NF4 + double quantification) avec gradient checkpointing.
- Loss calculée uniquement sur la réponse JSON de l'assistant.
- Évaluation et sauvegarde périodiques, EarlyStopping, reprise via --resume_from_checkpoint.
- Export de outputs/training_log.csv et génération de outputs/loss_curve.png.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

_CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")


class AssistantOnlyDataCollator:
    """Data collator qui padde input_ids, attention_mask et labels (-100)."""

    def __init__(self, pad_token_id: int) -> None:
        """Initialise le collator avec l'identifiant du token de padding."""
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Aligne un lot d'exemples par padding à droite (labels masqués à -100)."""
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        # Padding à droite pour aligner toutes les séquences du batch à max_len.
        # Les positions de padding dans labels reçoivent -100 pour être ignorées par la CrossEntropyLoss.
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

    # Calcul de la longueur du prompt (system + user) afin de savoir où commence
    # la réponse JSON de l'assistant dans la séquence complète.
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


def detect_gpu_precision() -> tuple[bool, bool, bool, str]:
    """Détecte CUDA et sélectionne bf16 si compute capability >= 8, sinon fp16.

    Returns:
        Tuple ``(has_cuda, use_bf16, use_fp16, gpu_info)``.
    """
    if not torch.cuda.is_available():
        return False, False, False, "CPU (aucun GPU CUDA détecté)"

    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = major >= 8
    use_fp16 = not use_bf16
    gpu_info = f"{gpu_name} (compute capability {major}.{minor})"
    return True, use_bf16, use_fp16, gpu_info


def find_latest_checkpoint(
    output_dir: Path,
    outputs_root: Path = Path("outputs"),
) -> str | None:
    """Recherche le checkpoint le plus récent dans output_dir ou outputs/."""
    candidates: list[tuple[int, float, Path]] = []
    search_dirs: list[Path] = []
    if output_dir.exists():
        search_dirs.append(output_dir)
    if outputs_root.exists():
        search_dirs.append(outputs_root)
        for sub in outputs_root.iterdir():
            if sub.is_dir() and sub != output_dir:
                search_dirs.append(sub)

    seen: set[Path] = set()
    for base_dir in search_dirs:
        if not base_dir.is_dir():
            continue
        for entry in base_dir.iterdir():
            if not entry.is_dir() or entry in seen:
                continue
            seen.add(entry)
            match = _CHECKPOINT_RE.match(entry.name)
            if match:
                step = int(match.group(1))
                candidates.append((step, entry.stat().st_mtime, entry))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return str(candidates[0][2])


def build_sft_config(sft_cls: Any, candidate_kwargs: dict[str, Any]) -> Any:
    """Instancie SFTConfig de manière robuste aux variations de trl/transformers."""
    sig = inspect.signature(sft_cls.__init__).parameters
    accepts_var_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values()
    )

    filtered: dict[str, Any] = {}
    for key, value in candidate_kwargs.items():
        if value is None:
            continue
        if accepts_var_kwargs or key in sig:
            filtered[key] = value

    # Essai itératif en retirant toute clé éventuellement rejetée par **kwargs
    for _ in range(10):
        try:
            return sft_cls(**filtered)
        except TypeError as exc:
            msg = str(exc)
            bad_key_match = re.search(
                r"unexpected keyword argument ['\"]([^'\"]+)['\"]", msg
            )
            if bad_key_match:
                bad_key = bad_key_match.group(1)
                if bad_key in filtered:
                    logger.warning(
                        "Paramètre SFTConfig ignoré pour compatibilité : %s", bad_key
                    )
                    filtered.pop(bad_key)
                    continue
            raise
    return sft_cls(**filtered)


def export_training_logs_and_plot(
    log_history: list[dict[str, Any]],
    log_csv_path: Path,
    loss_plot_path: Path,
) -> None:
    """Exporte la loss train/validation dans un CSV et trace la courbe de loss."""
    rows: list[dict[str, Any]] = []
    train_steps: list[int] = []
    train_losses: list[float] = []
    eval_steps: list[int] = []
    eval_losses: list[float] = []

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        has_train = "loss" in entry
        has_eval = "eval_loss" in entry
        if not has_train and not has_eval:
            continue

        row = {
            "step": int(step),
            "epoch": round(float(entry["epoch"]), 4) if "epoch" in entry else "",
            "train_loss": round(float(entry["loss"]), 6) if has_train else "",
            "eval_loss": round(float(entry["eval_loss"]), 6) if has_eval else "",
            "learning_rate": (
                f"{float(entry['learning_rate']):.8e}"
                if "learning_rate" in entry
                else ""
            ),
        }
        rows.append(row)

        if has_train:
            train_steps.append(int(step))
            train_losses.append(float(entry["loss"]))
        if has_eval:
            eval_steps.append(int(step))
            eval_losses.append(float(entry["eval_loss"]))

    log_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with log_csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["step", "epoch", "train_loss", "eval_loss", "learning_rate"],
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Historique de loss enregistré dans %s (%d lignes).", log_csv_path, len(rows))

    if not train_steps and not eval_steps:
        logger.warning("Aucune métrique de loss disponible pour tracer %s.", loss_plot_path)
        return

    plt.rcParams.update(
        {
            "figure.facecolor": "#0E1117",
            "axes.facecolor": "#161B22",
            "axes.edgecolor": "#30363D",
            "axes.labelcolor": "#E6EDF3",
            "text.color": "#E6EDF3",
            "xtick.color": "#C9D1D9",
            "ytick.color": "#C9D1D9",
            "grid.color": "#30363D",
            "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        }
    )

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=180)
    if train_steps:
        ax.plot(
            train_steps,
            train_losses,
            label="Loss entraînement",
            color="#38BDF8",
            linewidth=2.0,
            alpha=0.92,
        )
    if eval_steps:
        ax.plot(
            eval_steps,
            eval_losses,
            label="Loss validation",
            color="#A855F7",
            linewidth=2.2,
            marker="o",
            markersize=5,
        )

    ax.set_xlabel("Étapes (steps)", fontsize=10.5)
    ax.set_ylabel("Loss", fontsize=10.5)
    ax.set_title(
        "ArStemLLM — Courbe d'apprentissage (Train vs Validation)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=9.5)

    loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(loss_plot_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Courbe de loss sauvegardée dans %s.", loss_plot_path)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI pour l'entraînement LoRA."""
    parser = argparse.ArgumentParser(
        description="Fine-tuning QLoRA de Qwen2.5-1.5B-Instruct pour ArStemLLM (RTX 4060 8 Go)."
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
        default=Path("outputs/arstemllm-lora"),
        help="Dossier de sauvegarde de l'adaptateur LoRA.",
    )
    parser.add_argument(
        "--log_csv",
        type=Path,
        default=Path("outputs/training_log.csv"),
        help="Chemin du CSV des pertes d'entraînement et de validation.",
    )
    parser.add_argument(
        "--loss_plot",
        type=Path,
        default=Path("outputs/loss_curve.png"),
        help="Chemin de sauvegarde de la courbe de loss.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=0,
        help="Nombre maximal d'exemples d'entraînement (0 = tout le train par défaut).",
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=2000,
        help="Nombre maximal d'exemples de validation (0 = tout le val).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Nombre d'époques d'entraînement (défaut : 3).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Taux d'apprentissage initial (défaut : 1e-4).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Taille de batch par GPU (défaut : 4 pour 8 Go VRAM).",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=8,
        help="Nombre d'étapes d'accumulation de gradient (défaut : 8).",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=64,
        help="Longueur maximale de séquence (défaut : 64).",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=32,
        help="Rang LoRA r (défaut : 32).",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=64,
        help="Facteur d'échelle LoRA alpha (défaut : 64).",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.05,
        help="Dropout LoRA (défaut : 0.05).",
    )
    parser.add_argument(
        "--warmup_fraction",
        type=float,
        default=0.03,
        help="Fraction d'étapes convertie en warmup_steps (défaut : 0.03).",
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
        "--eval_steps",
        type=int,
        default=1000,
        help="Fréquence d'évaluation sur la validation (défaut : 1000).",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=1000,
        help="Fréquence de sauvegarde des checkpoints (défaut : 1000).",
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=3,
        help="Patience de l'EarlyStopping sur eval_loss (défaut : 3).",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        nargs="?",
        const="auto",
        default=None,
        help="Reprend depuis le dernier checkpoint dans outputs/ (ou un chemin explicite).",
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
            EarlyStoppingCallback,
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
        EarlyStoppingCallback,
        SFTConfig,
        SFTTrainer,
    )


def main() -> None:
    """Exécute le pipeline complet de fine-tuning QLoRA."""
    args = parse_args()

    has_cuda, use_bf16, use_fp16, gpu_info = detect_gpu_precision()
    logger.info("Matériel détecté : %s", gpu_info)

    if not has_cuda:
        logger.warning(
            "Aucun GPU CUDA détecté ! Un GPU CUDA est fortement recommandé pour "
            "le fine-tuning QLoRA 4 bits de Qwen2.5-1.5B-Instruct."
        )
        if not args.allow_cpu:
            logger.error(
                "Arrêt de l'entraînement : aucun GPU CUDA disponible. "
                "Exécutez sur une machine avec GPU CUDA ou passez --allow_cpu "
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
        EarlyStoppingCallback,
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
    if val_ds is not None:
        logger.info("Exemples de validation sélectionnés : %d", len(val_ds))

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

    # Chargement du modèle de base en 4 bits (NF4) sur GPU pour tenir dans 8 Go de VRAM
    compute_dtype = (
        torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    )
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

    logger.info(
        "Chargement du modèle %s (bf16=%s, fp16=%s)...",
        args.model_name,
        use_bf16,
        use_fp16,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    # use_cache=False est requis lors de l'activation du gradient checkpointing
    model.config.use_cache = False

    if has_cuda:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    # Construction de la configuration LoRA : on adapte toutes les projections linéaires
    # de l'attention (q/k/v/o) et du MLP (gate/up/down) pour bien capturer la morphologie arabe.
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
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

    # Calcul explicite de warmup_steps (évite warmup_ratio déprécié/supprimé)
    steps_per_epoch = max(
        1, math.ceil(len(tokenized_train) / max(1, args.batch_size * args.grad_accum))
    )
    total_steps = max(1, steps_per_epoch * max(1, args.epochs))
    warmup_steps = max(1, int(round(args.warmup_fraction * total_steps)))
    logger.info(
        "Planification : %d pas/époque, ~%d pas totaux, warmup_steps=%d (%.1f%%).",
        steps_per_epoch,
        total_steps,
        warmup_steps,
        100.0 * args.warmup_fraction,
    )

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    candidate_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": warmup_steps,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": args.logging_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "seed": args.seed,
        "report_to": "none",
        "optim": "paged_adamw_8bit" if has_cuda else "adamw_torch",
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "remove_unused_columns": False,
    }

    if "max_seq_length" in sft_sig:
        candidate_kwargs["max_seq_length"] = args.max_seq_len
    elif "max_length" in sft_sig:
        candidate_kwargs["max_length"] = args.max_seq_len

    callbacks: list[Any] = []
    if tokenized_val is not None:
        eval_key = "eval_strategy" if "eval_strategy" in sft_sig else "evaluation_strategy"
        candidate_kwargs[eval_key] = "steps"
        candidate_kwargs["eval_steps"] = args.eval_steps
        # S'assurer que save_steps est un multiple de eval_steps si load_best_model_at_end=True
        if args.save_steps % args.eval_steps == 0:
            candidate_kwargs["load_best_model_at_end"] = True
            candidate_kwargs["metric_for_best_model"] = "eval_loss"
            candidate_kwargs["greater_is_better"] = False
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience
                )
            )
        else:
            logger.warning(
                "save_steps (%d) n'est pas un multiple de eval_steps (%d) : "
                "load_best_model_at_end désactivé.",
                args.save_steps,
                args.eval_steps,
            )

    training_args = build_sft_config(SFTConfig, candidate_kwargs)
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
    if callbacks and "callbacks" in trainer_sig:
        trainer_kwargs["callbacks"] = callbacks
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    # Reprise éventuelle depuis un checkpoint
    resume_ckpt: str | None = None
    if args.resume_from_checkpoint is not None:
        if args.resume_from_checkpoint == "auto":
            resume_ckpt = find_latest_checkpoint(args.output_dir, Path("outputs"))
            if resume_ckpt:
                logger.info("Reprise depuis le checkpoint détecté : %s", resume_ckpt)
            else:
                logger.warning(
                    "Aucun checkpoint trouvé dans %s ou outputs/. "
                    "Démarrage d'un nouvel entraînement.",
                    args.output_dir,
                )
        else:
            resume_ckpt = args.resume_from_checkpoint
            logger.info("Reprise depuis le checkpoint fourni : %s", resume_ckpt)

    logger.info("Démarrage du fine-tuning QLoRA...")
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    logger.info("Entraînement terminé. Loss finale : %s", train_result.training_loss)

    # Sauvegarder l'adaptateur LoRA (meilleur modèle si load_best_model_at_end=True) et le tokenizer
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    logger.info("Adaptateur LoRA sauvegardé dans %s.", args.output_dir)

    # Sauvegarder les logs JSON + CSV + courbe PNG
    log_history_path = args.output_dir / "training_logs.json"
    with log_history_path.open("w", encoding="utf-8") as fh:
        json.dump(trainer.state.log_history, fh, ensure_ascii=False, indent=2)
    export_training_logs_and_plot(
        trainer.state.log_history,
        log_csv_path=args.log_csv,
        loss_plot_path=args.loss_plot,
    )


if __name__ == "__main__":
    main()
