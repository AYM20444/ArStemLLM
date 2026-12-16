"""Calibration automatique du seuil probabiliste pour ArStemLLM.

Évalue le modèle sur le jeu de validation (``data/val.jsonl``), teste une grille
de seuils de confiance, sélectionne celui qui maximise l'accuracy des prédictions
acceptées tout en maintenant une couverture minimale (défaut : 90 %), met à jour
``config/filter.json`` et sauvegarde ``outputs/threshold_curve.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (
    DEFAULT_AFFIXES_PATH,
    DEFAULT_FILTER_CONFIG_PATH,
    FilterConfig,
    load_filter_settings,
    save_filter_settings,
)
from src.inference import ArStemEngine, DEFAULT_ADAPTER_DIR, DEFAULT_BASE_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_val_samples(val_file: Path, max_samples: int = 0) -> list[dict[str, str]]:
    """Charge les exemples gold du fichier JSONL de validation."""
    if not val_file.exists():
        raise FileNotFoundError(
            f"Fichier validation introuvable : {val_file}. "
            "Exécutez d'abord : python src/prepare_data.py"
        )
    samples: list[dict[str, str]] = []
    with val_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            samples.append(
                {
                    "mot": row["mot"],
                    "prefixe": row["prefixe"],
                    "stem": row["stem"],
                    "suffixe": row["suffixe"],
                }
            )
            if max_samples > 0 and len(samples) >= max_samples:
                break
    return samples


def calibrate_threshold(
    records: list[dict[str, Any]],
    min_coverage: float = 0.90,
) -> tuple[float, pd.DataFrame]:
    """Teste une grille de seuils et choisit le meilleur sous contrainte de couverture."""
    if not records:
        raise ValueError("Aucun échantillon de validation disponible pour la calibration.")

    thresholds = [round(i * 0.02, 2) for i in range(0, 50)]
    rows: list[dict[str, float]] = []
    n_total = len(records)

    for thresh in thresholds:
        accepted = [r for r in records if r["confidence"] >= thresh]
        n_acc = len(accepted)
        coverage = n_acc / n_total
        if n_acc > 0:
            acc_stem = sum(1 for r in accepted if r["stem_ok"]) / n_acc
            acc_seg = sum(1 for r in accepted if r["seg_ok"]) / n_acc
        else:
            acc_stem = 0.0
            acc_seg = 0.0
        rows.append(
            {
                "threshold": thresh,
                "coverage_pct": round(100.0 * coverage, 2),
                "accuracy_stem_pct": round(100.0 * acc_stem, 2),
                "accuracy_seg_pct": round(100.0 * acc_seg, 2),
                "accepted_count": n_acc,
            }
        )

    df = pd.DataFrame(rows)
    eligible = df[df["coverage_pct"] >= 100.0 * min_coverage - 1e-9]
    if eligible.empty:
        best_row = df.sort_values(
            by=["coverage_pct", "accuracy_stem_pct"], ascending=[False, False]
        ).iloc[0]
        logger.warning(
            "Aucun seuil n'atteint la couverture minimale de %.1f%% ; sélection du plus proche.",
            100.0 * min_coverage,
        )
    else:
        best_row = eligible.sort_values(
            by=["accuracy_stem_pct", "coverage_pct", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]

    best_threshold = float(best_row["threshold"])
    return best_threshold, df


def plot_threshold_curve(
    curve_df: pd.DataFrame,
    best_threshold: float,
    min_coverage: float,
    output_path: Path,
) -> None:
    """Trace la courbe couverture / accuracy en fonction du seuil de confiance."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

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

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)
    ax.plot(
        curve_df["threshold"],
        curve_df["accuracy_stem_pct"],
        label="Accuracy stem acceptée (%)",
        color="#38BDF8",
        linewidth=2.3,
    )
    ax.plot(
        curve_df["threshold"],
        curve_df["coverage_pct"],
        label="Couverture (%)",
        color="#A855F7",
        linewidth=2.3,
    )

    ax.axhline(
        100.0 * min_coverage,
        color="#94A3B8",
        linestyle=":",
        linewidth=1.3,
        label=f"Couverture min ({100.0 * min_coverage:.0f}%)",
    )
    ax.axvline(
        best_threshold,
        color="#4ADE80",
        linestyle="--",
        linewidth=1.8,
        label=f"Seuil optimal = {best_threshold:.2f}",
    )

    best_match = curve_df[curve_df["threshold"] == best_threshold].iloc[0]
    ax.scatter(
        [best_threshold, best_threshold],
        [best_match["accuracy_stem_pct"], best_match["coverage_pct"]],
        color="#4ADE80",
        zorder=5,
        s=45,
    )

    ax.set_xlabel("Seuil de confiance", fontsize=10.5)
    ax.set_ylabel("Pourcentage (%)", fontsize=10.5)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        "ArStemLLM — Calibration du seuil probabiliste (Couverture vs Accuracy)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="#0E1117", edgecolor="#30363D", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Courbe de calibration sauvegardée dans %s.", output_path)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI de calibration."""
    parser = argparse.ArgumentParser(
        description="Calibration du seuil de confiance ArStemLLM sur le jeu de validation."
    )
    parser.add_argument(
        "--val_file",
        type=Path,
        default=Path("data/val.jsonl"),
        help="Chemin vers le jeu de validation JSONL.",
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=1000,
        help="Nombre maximal de mots de validation à utiliser (0 = tout).",
    )
    parser.add_argument(
        "--min_coverage",
        type=float,
        default=0.90,
        help="Couverture minimale requise (défaut : 0.90 = 90%%).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help="Modèle de base HuggingFace.",
    )
    parser.add_argument(
        "--adapter_dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help="Chemin vers l'adaptateur LoRA.",
    )
    parser.add_argument(
        "--affixes",
        type=Path,
        default=DEFAULT_AFFIXES_PATH,
        help="Chemin vers config/affixes.json.",
    )
    parser.add_argument(
        "--filter_config",
        type=Path,
        default=DEFAULT_FILTER_CONFIG_PATH,
        help="Chemin vers config/filter.json à mettre à jour.",
    )
    parser.add_argument(
        "--output_plot",
        type=Path,
        default=Path("outputs/threshold_curve.png"),
        help="Chemin du graphique couverture/accuracy.",
    )
    parser.add_argument(
        "--upstream",
        action="store_true",
        help="Active également le filtrage en amont pendant la calibration.",
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Active le mode démo légère sans GPU (mock).",
    )
    parser.add_argument(
        "--real_cpu",
        action="store_true",
        help="Force le chargement des poids réels sur CPU (lent).",
    )
    return parser.parse_args()


def main() -> None:
    """Exécute la calibration du seuil et sauvegarde config + courbe."""
    args = parse_args()
    samples = load_val_samples(args.val_file, max_samples=args.max_val_samples)

    engine = ArStemEngine(
        model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        affixes_path=args.affixes,
        filter_config_path=args.filter_config,
        use_cpu=args.use_cpu or args.real_cpu,
        use_mock=args.use_cpu and not args.real_cpu,
    )
    if engine.warning_message:
        logger.warning(engine.warning_message)

    cfg = FilterConfig(
        upstream=args.upstream,
        downstream=True,
        probabilistic=False,
    )
    records: list[dict[str, Any]] = []
    total = len(samples)
    for idx, gold in enumerate(samples, start=1):
        res = engine.segment_word(gold["mot"], filter_config=cfg)
        conf = 0.0 if res.used_fallback else float(res.confidence_score)
        records.append(
            {
                "mot": gold["mot"],
                "confidence": conf,
                "stem_ok": res.stem == gold["stem"],
                "seg_ok": (
                    res.prefixe == gold["prefixe"]
                    and res.stem == gold["stem"]
                    and res.suffixe == gold["suffixe"]
                ),
            }
        )
        if idx % 250 == 0 or idx == total:
            logger.info("Calibration : %d / %d mots évalués", idx, total)

    best_threshold, curve_df = calibrate_threshold(
        records, min_coverage=args.min_coverage
    )
    best_row = curve_df[curve_df["threshold"] == best_threshold].iloc[0]

    settings = load_filter_settings(args.filter_config)
    settings["confidence_threshold"] = round(best_threshold, 4)
    settings["min_coverage"] = round(float(args.min_coverage), 4)
    settings["calibrated_on"] = (
        f"{args.val_file.as_posix()} ({total} mots, {'mock' if engine.use_mock else 'llm'})"
    )
    settings["val_accuracy_stem_pct"] = float(best_row["accuracy_stem_pct"])
    settings["val_coverage_pct"] = float(best_row["coverage_pct"])
    save_filter_settings(settings, args.filter_config)

    logger.info(
        "Seuil optimal retenu : %.2f (accuracy stem = %.2f%%, couverture = %.2f%%) -> %s",
        best_threshold,
        best_row["accuracy_stem_pct"],
        best_row["coverage_pct"],
        args.filter_config,
    )

    plot_threshold_curve(
        curve_df=curve_df,
        best_threshold=best_threshold,
        min_coverage=args.min_coverage,
        output_path=args.output_plot,
    )


if __name__ == "__main__":
    main()
