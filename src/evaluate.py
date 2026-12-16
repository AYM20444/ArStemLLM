"""Évaluation comparative des 3 systèmes ArStemLLM sur le jeu de test.

Compare :
  (a) Baseline à règles seule (retrait des affixes autorisés les plus longs)
  (b) LLM seul sans filtre (sortie brute greedy)
  (c) LLM + couche de filtrage (validation, relances T=0.3, fallback)

Calcule les métriques demandées, sauvegarde ``outputs/results.csv`` et génère
le graphique comparatif ``outputs/comparison.png`` avec matplotlib.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Permet l'exécution directe via `python src/evaluate.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (
    DEFAULT_AFFIXES_PATH,
    load_affixes,
    parse_segmentation_json,
    rule_based_segment,
    validate,
)
from src.inference import ArStemEngine, DEFAULT_ADAPTER_DIR, DEFAULT_BASE_MODEL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class SystemMetrics:
    """Agrégat des métriques d'évaluation pour un système donné."""

    systeme: str
    n_samples: int
    accuracy_stem: float
    accuracy_segmentation: float
    taux_invalides: float
    taux_fallback: float
    sur_stemming: float
    sous_stemming: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "systeme": self.systeme,
            "n_samples": self.n_samples,
            "accuracy_stem": round(self.accuracy_stem, 2),
            "accuracy_segmentation": round(self.accuracy_segmentation, 2),
            "taux_invalides": round(self.taux_invalides, 2),
            "taux_fallback": round(self.taux_fallback, 2),
            "sur_stemming": round(self.sur_stemming, 2),
            "sous_stemming": round(self.sous_stemming, 2),
        }


def load_test_samples(test_file: Path, max_samples: int = 0) -> list[dict[str, str]]:
    """Charge les exemples gold du fichier JSONL de test."""
    if not test_file.exists():
        raise FileNotFoundError(
            f"Fichier test introuvable : {test_file}. "
            "Exécutez d'abord : python src/prepare_data.py"
        )

    samples: list[dict[str, str]] = []
    with test_file.open("r", encoding="utf-8") as fh:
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


def _compute_metrics_from_predictions(
    system_name: str,
    samples: list[dict[str, str]],
    predictions: list[dict[str, Any]],
) -> SystemMetrics:
    """Calcule toutes les métriques à partir d'une liste de prédictions alignées."""
    n = len(samples)
    if n == 0:
        return SystemMetrics(system_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    stem_ok = 0
    seg_ok = 0
    invalid_count = 0
    fallback_count = 0
    over_stem = 0
    under_stem = 0

    for gold, pred in zip(samples, predictions):
        is_valid = bool(pred["is_valid"])
        used_fallback = bool(pred["used_fallback"])
        pred_pref = pred.get("prefixe")
        pred_stem = pred.get("stem")
        pred_suff = pred.get("suffixe")

        if not is_valid:
            invalid_count += 1
        if used_fallback:
            fallback_count += 1

        if pred_stem is not None:
            if pred_stem == gold["stem"]:
                stem_ok += 1
            elif len(pred_stem) < len(gold["stem"]):
                over_stem += 1
            elif len(pred_stem) > len(gold["stem"]):
                under_stem += 1

            if (
                pred_pref == gold["prefixe"]
                and pred_stem == gold["stem"]
                and pred_suff == gold["suffixe"]
            ):
                seg_ok += 1

    return SystemMetrics(
        systeme=system_name,
        n_samples=n,
        accuracy_stem=100.0 * stem_ok / n,
        accuracy_segmentation=100.0 * seg_ok / n,
        taux_invalides=100.0 * invalid_count / n,
        taux_fallback=100.0 * fallback_count / n,
        sur_stemming=100.0 * over_stem / n,
        sous_stemming=100.0 * under_stem / n,
    )


def evaluate_systems(
    samples: list[dict[str, str]],
    engine: ArStemEngine,
    affixes: dict[str, Any],
    max_retries: int = 2,
    temperature: float = 0.3,
) -> pd.DataFrame:
    """Évalue les 3 systèmes (a), (b), (c) sur le même échantillon de test."""
    preds_rule: list[dict[str, Any]] = []
    preds_raw_llm: list[dict[str, Any]] = []
    preds_filtered_llm: list[dict[str, Any]] = []

    total = len(samples)
    for idx, gold in enumerate(samples, start=1):
        word = gold["mot"]

        # (a) Baseline à règles seule
        r_pref, r_stem, r_suff = rule_based_segment(word, affixes)
        r_json = json.dumps(
            {"prefixe": r_pref, "stem": r_stem, "suffixe": r_suff},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        r_valid, _, _ = validate(word, r_json, affixes)
        preds_rule.append(
            {
                "prefixe": r_pref,
                "stem": r_stem,
                "suffixe": r_suff,
                "is_valid": r_valid,
                "used_fallback": False,
            }
        )

        # (b) LLM seul sans filtre
        raw_res = engine.segment_word(word, use_filter=False)
        parsed_raw = parse_segmentation_json(raw_res.raw_output)
        if parsed_raw is not None:
            preds_raw_llm.append(
                {
                    "prefixe": parsed_raw["prefixe"],
                    "stem": parsed_raw["stem"],
                    "suffixe": parsed_raw["suffixe"],
                    "is_valid": raw_res.is_valid,
                    "used_fallback": False,
                }
            )
        else:
            preds_raw_llm.append(
                {
                    "prefixe": None,
                    "stem": None,
                    "suffixe": None,
                    "is_valid": False,
                    "used_fallback": False,
                }
            )

        # (c) LLM + couche de filtrage
        filt_res = engine.segment_word(
            word,
            use_filter=True,
            max_retries=max_retries,
            temperature=temperature,
        )
        filt_json = json.dumps(
            {
                "prefixe": filt_res.prefixe,
                "stem": filt_res.stem,
                "suffixe": filt_res.suffixe,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        filt_valid, _, _ = validate(word, filt_json, affixes)
        preds_filtered_llm.append(
            {
                "prefixe": filt_res.prefixe,
                "stem": filt_res.stem,
                "suffixe": filt_res.suffixe,
                "is_valid": filt_valid,
                "used_fallback": filt_res.used_fallback,
            }
        )

        if idx % 250 == 0 or idx == total:
            logger.info("Progression évaluation : %d / %d mots", idx, total)

    metrics_list = [
        _compute_metrics_from_predictions(
            "(a) Baseline à règles seule", samples, preds_rule
        ).to_dict(),
        _compute_metrics_from_predictions(
            "(b) LLM seul sans filtre", samples, preds_raw_llm
        ).to_dict(),
        _compute_metrics_from_predictions(
            "(c) LLM + filtrage", samples, preds_filtered_llm
        ).to_dict(),
    ]
    return pd.DataFrame(metrics_list)


def plot_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Génère le graphique en barres comparatif avec matplotlib (thème sombre)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = [
        ("accuracy_stem", "Accuracy\nStem (%)"),
        ("accuracy_segmentation", "Segmentation\nComplète (%)"),
        ("taux_invalides", "Sorties\nInvalides (%)"),
        ("taux_fallback", "Taux\nFallback (%)"),
        ("sur_stemming", "Sur-\nstemming (%)"),
        ("sous_stemming", "Sous-\nstemming (%)"),
    ]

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

    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=180)
    x_positions = list(range(len(metric_cols)))
    bar_width = 0.25
    colors = ["#38BDF8", "#818CF8", "#A855F7"]

    for sys_idx, (_, row) in enumerate(df.iterrows()):
        offsets = [x + (sys_idx - 1) * bar_width for x in x_positions]
        values = [float(row[col]) for col, _ in metric_cols]
        bars = ax.bar(
            offsets,
            values,
            width=bar_width,
            label=str(row["systeme"]),
            color=colors[sys_idx % len(colors)],
            edgecolor="#0E1117",
            linewidth=0.6,
            zorder=3,
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#E6EDF3",
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([label for _, label in metric_cols], fontsize=9.5)
    ax.set_ylabel("Pourcentage (%)", fontsize=10.5)
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    n_samples = int(df["n_samples"].iloc[0]) if not df.empty else 0
    ax.set_title(
        f"ArStemLLM / JidhAI — Comparaison des 3 systèmes (N = {n_samples} mots test)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        frameon=True,
        facecolor="#0E1117",
        edgecolor="#30363D",
        loc="upper right",
        fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Graphique comparatif sauvegardé dans %s.", output_path)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI d'évaluation."""
    parser = argparse.ArgumentParser(
        description="Évaluation des 3 systèmes ArStemLLM sur le jeu de test."
    )
    parser.add_argument(
        "--test_file",
        type=Path,
        default=Path("data/test.jsonl"),
        help="Chemin vers le jeu de test JSONL.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=1000,
        help="Nombre maximal de mots à évaluer (0 = tout le jeu de test).",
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
        "--output_csv",
        type=Path,
        default=Path("outputs/results.csv"),
        help="Chemin du CSV de résultats.",
    )
    parser.add_argument(
        "--output_plot",
        type=Path,
        default=Path("outputs/comparison.png"),
        help="Chemin du graphique PNG comparatif.",
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Utilise le mode démo légère sans GPU (mock du modèle).",
    )
    parser.add_argument(
        "--real_cpu",
        action="store_true",
        help="Force le chargement du vrai modèle sur CPU (très lent).",
    )
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal du script d'évaluation."""
    args = parse_args()
    samples = load_test_samples(args.test_file, max_samples=args.max_samples)
    affixes = load_affixes(args.affixes)

    engine = ArStemEngine(
        model_name=args.model_name,
        adapter_dir=args.adapter_dir,
        affixes_path=args.affixes,
        use_cpu=args.use_cpu or args.real_cpu,
        use_mock=args.use_cpu and not args.real_cpu,
    )
    if engine.warning_message:
        logger.warning(engine.warning_message)

    results_df = evaluate_systems(samples, engine, affixes)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    logger.info("Résultats sauvegardés dans %s.", args.output_csv)
    print("\n" + results_df.to_string(index=False) + "\n")

    plot_comparison(results_df, args.output_plot)


if __name__ == "__main__":
    main()
