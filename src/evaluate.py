"""Évaluation comparative avec ablation des 5 configurations ArStemLLM.

Compare sur ``data/test.jsonl`` :
  (1) Baseline à règles
  (2) LLM seul (sans filtre)
  (3) LLM + aval
  (4) LLM + aval + probabiliste
  (5) LLM + amont + aval + probabiliste

Calcule les métriques demandées, sauvegarde ``outputs/results.csv``,
``outputs/errors_sample.csv`` (100 erreurs) et génère ``outputs/comparison.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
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
    STATUS_FALLBACK,
    STATUS_REJECTED_CONFIDENCE,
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
    """Agrégat des métriques d'évaluation pour une configuration donnée."""

    systeme: str
    n_samples: int
    accuracy_stem: float
    accuracy_segmentation: float
    taux_invalides: float
    taux_fallback: float
    taux_rejet_confiance: float
    couverture: float
    sur_stemming: float
    sous_stemming: float
    temps_moyen_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "systeme": self.systeme,
            "n_samples": self.n_samples,
            "accuracy_stem": round(self.accuracy_stem, 2),
            "accuracy_segmentation": round(self.accuracy_segmentation, 2),
            "taux_invalides": round(self.taux_invalides, 2),
            "taux_fallback": round(self.taux_fallback, 2),
            "taux_rejet_confiance": round(self.taux_rejet_confiance, 2),
            "couverture": round(self.couverture, 2),
            "sur_stemming": round(self.sur_stemming, 2),
            "sous_stemming": round(self.sous_stemming, 2),
            "temps_moyen_ms": round(self.temps_moyen_ms, 3),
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
    total_elapsed_s: float,
) -> SystemMetrics:
    """Calcule toutes les métriques d'ablation à partir des prédictions alignées."""
    n = len(samples)
    if n == 0:
        return SystemMetrics(
            system_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

    stem_ok = 0
    seg_ok = 0
    invalid_count = 0
    fallback_count = 0
    rejected_count = 0
    accepted_count = 0
    over_stem = 0
    under_stem = 0

    for gold, pred in zip(samples, predictions):
        is_valid = bool(pred["is_valid"])
        used_fallback = bool(pred["used_fallback"])
        rejected = bool(pred.get("rejected_by_confidence", False))
        pred_pref = pred.get("prefixe")
        pred_stem = pred.get("stem")
        pred_suff = pred.get("suffixe")

        if not is_valid and not used_fallback:
            invalid_count += 1
        elif not is_valid and used_fallback:
            # Le fallback garantit une segmentation valide, mais la sortie LLM initiale était invalide
            pass
        if used_fallback:
            fallback_count += 1
        if rejected:
            rejected_count += 1
            continue

        accepted_count += 1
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

    acc_stem = (100.0 * stem_ok / accepted_count) if accepted_count > 0 else 0.0
    acc_seg = (100.0 * seg_ok / accepted_count) if accepted_count > 0 else 0.0
    over_pct = (100.0 * over_stem / accepted_count) if accepted_count > 0 else 0.0
    under_pct = (100.0 * under_stem / accepted_count) if accepted_count > 0 else 0.0

    return SystemMetrics(
        systeme=system_name,
        n_samples=n,
        accuracy_stem=acc_stem,
        accuracy_segmentation=acc_seg,
        taux_invalides=100.0 * invalid_count / n,
        taux_fallback=100.0 * fallback_count / n,
        taux_rejet_confiance=100.0 * rejected_count / n,
        couverture=100.0 * accepted_count / n,
        sur_stemming=over_pct,
        sous_stemming=under_pct,
        temps_moyen_ms=1000.0 * total_elapsed_s / n,
    )


def _classify_error(gold: dict[str, str], pred: dict[str, Any]) -> str:
    """Catégorise une erreur de prédiction pour errors_sample.csv."""
    if not pred.get("is_valid", False) and not pred.get("used_fallback", False):
        return "sortie_invalide"
    if pred.get("rejected_by_confidence", False):
        return "rejet_confiance"
    pred_stem = pred.get("stem")
    if pred_stem is None:
        return "json_invalide"
    if pred_stem != gold["stem"]:
        if len(pred_stem) < len(gold["stem"]):
            return "sur_stemming"
        if len(pred_stem) > len(gold["stem"]):
            return "sous_stemming"
        return "substitution_stem"
    return "erreur_affixes"


def evaluate_systems(
    samples: list[dict[str, str]],
    engine: ArStemEngine,
    affixes: dict[str, Any],
    max_retries: int = 2,
    temperature: float = 0.3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Évalue les 5 configurations en ablation et collecte jusqu'à 100 erreurs."""
    configs: list[tuple[str, FilterConfig | None]] = [
        ("(1) Baseline à règles", None),
        (
            "(2) LLM seul",
            FilterConfig(upstream=False, downstream=False, probabilistic=False),
        ),
        (
            "(3) LLM + aval",
            FilterConfig(
                upstream=False,
                downstream=True,
                probabilistic=False,
                max_retries=max_retries,
                retry_temperature=temperature,
            ),
        ),
        (
            "(4) LLM + aval + probabiliste",
            FilterConfig(
                upstream=False,
                downstream=True,
                probabilistic=True,
                max_retries=max_retries,
                retry_temperature=temperature,
            ),
        ),
        (
            "(5) LLM + amont + aval + probabiliste",
            FilterConfig(
                upstream=True,
                downstream=True,
                probabilistic=True,
                max_retries=max_retries,
                retry_temperature=temperature,
            ),
        ),
    ]

    metrics_rows: list[dict[str, Any]] = []
    all_predictions: dict[str, list[dict[str, Any]]] = {}
    total = len(samples)

    for sys_name, f_cfg in configs:
        logger.info("Évaluation de %s sur %d mots...", sys_name, total)
        preds: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for idx, gold in enumerate(samples, start=1):
            word = gold["mot"]
            if f_cfg is None:
                # (1) Baseline à règles
                r_pref, r_stem, r_suff = rule_based_segment(word, affixes)
                r_json = json.dumps(
                    {"prefixe": r_pref, "stem": r_stem, "suffixe": r_suff},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                r_valid, _, raisons = validate(word, r_json, affixes)
                preds.append(
                    {
                        "prefixe": r_pref,
                        "stem": r_stem,
                        "suffixe": r_suff,
                        "is_valid": r_valid,
                        "used_fallback": False,
                        "rejected_by_confidence": False,
                        "status": "valide" if r_valid else "invalide",
                        "confidence_score": 1.0,
                        "failed_rules": raisons,
                    }
                )
            else:
                res = engine.segment_word(word, filter_config=f_cfg)
                if not f_cfg.downstream and not f_cfg.probabilistic and not f_cfg.upstream:
                    parsed_raw = parse_segmentation_json(res.raw_output)
                    if parsed_raw is not None:
                        preds.append(
                            {
                                "prefixe": parsed_raw["prefixe"],
                                "stem": parsed_raw["stem"],
                                "suffixe": parsed_raw["suffixe"],
                                "is_valid": res.is_valid,
                                "used_fallback": False,
                                "rejected_by_confidence": False,
                                "status": res.status,
                                "confidence_score": res.confidence_score,
                                "failed_rules": res.failed_rules,
                            }
                        )
                    else:
                        preds.append(
                            {
                                "prefixe": None,
                                "stem": None,
                                "suffixe": None,
                                "is_valid": False,
                                "used_fallback": False,
                                "rejected_by_confidence": False,
                                "status": res.status,
                                "confidence_score": res.confidence_score,
                                "failed_rules": res.failed_rules,
                            }
                        )
                else:
                    filt_json = json.dumps(
                        {
                            "prefixe": res.prefixe,
                            "stem": res.stem,
                            "suffixe": res.suffixe,
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    morph_valid, _, _ = validate(word, filt_json, affixes)
                    preds.append(
                        {
                            "prefixe": res.prefixe,
                            "stem": res.stem,
                            "suffixe": res.suffixe,
                            "is_valid": morph_valid,
                            "used_fallback": res.status == STATUS_FALLBACK or res.used_fallback,
                            "rejected_by_confidence": res.status == STATUS_REJECTED_CONFIDENCE
                            or res.rejected_by_confidence,
                            "status": res.status,
                            "confidence_score": res.confidence_score,
                            "failed_rules": res.failed_rules,
                        }
                    )

            if idx % 250 == 0 or idx == total:
                logger.info("  %s : %d / %d mots", sys_name, idx, total)

        elapsed = time.perf_counter() - t0
        all_predictions[sys_name] = preds
        metrics_rows.append(
            _compute_metrics_from_predictions(sys_name, samples, preds, elapsed).to_dict()
        )

    # Collecter 100 erreurs représentatives (en priorisant le système complet puis aval)
    error_rows: list[dict[str, Any]] = []
    priority_systems = [
        "(5) LLM + amont + aval + probabiliste",
        "(4) LLM + aval + probabiliste",
        "(3) LLM + aval",
        "(2) LLM seul",
    ]
    for sys_name in priority_systems:
        preds = all_predictions.get(sys_name, [])
        for gold, pred in zip(samples, preds):
            is_exact = (
                pred.get("prefixe") == gold["prefixe"]
                and pred.get("stem") == gold["stem"]
                and pred.get("suffixe") == gold["suffixe"]
                and not pred.get("rejected_by_confidence", False)
            )
            if not is_exact:
                error_rows.append(
                    {
                        "systeme": sys_name,
                        "mot": gold["mot"],
                        "gold_prefixe": gold["prefixe"],
                        "gold_stem": gold["stem"],
                        "gold_suffixe": gold["suffixe"],
                        "pred_prefixe": pred.get("prefixe") or "",
                        "pred_stem": pred.get("stem") or "",
                        "pred_suffixe": pred.get("suffixe") or "",
                        "status": pred.get("status", ""),
                        "confidence_score": round(float(pred.get("confidence_score", 0.0)), 4),
                        "error_type": _classify_error(gold, pred),
                        "failed_rules": " | ".join(pred.get("failed_rules", [])),
                    }
                )
            if len(error_rows) >= 100:
                break
        if len(error_rows) >= 100:
            break

    return pd.DataFrame(metrics_rows), pd.DataFrame(error_rows[:100])


def plot_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Génère le graphique comparatif en barres groupées (thème sombre)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = [
        ("accuracy_stem", "Accuracy\nStem (%)"),
        ("accuracy_segmentation", "Segmentation\nExacte (%)"),
        ("couverture", "Couverture\n(%)"),
        ("taux_invalides", "Sorties\nInvalides (%)"),
        ("taux_fallback", "Taux\nFallback (%)"),
        ("taux_rejet_confiance", "Rejet\nConfiance (%)"),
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

    fig, ax = plt.subplots(figsize=(14, 6.4), dpi=180)
    n_sys = len(df)
    x_positions = list(range(len(metric_cols)))
    bar_width = min(0.15, 0.80 / max(1, n_sys))
    colors = ["#64748B", "#38BDF8", "#818CF8", "#A855F7", "#4ADE80"]

    for sys_idx, (_, row) in enumerate(df.iterrows()):
        center_offset = (sys_idx - (n_sys - 1) / 2.0) * bar_width
        offsets = [x + center_offset for x in x_positions]
        values = [float(row[col]) for col, _ in metric_cols]
        bars = ax.bar(
            offsets,
            values,
            width=bar_width,
            label=str(row["systeme"]),
            color=colors[sys_idx % len(colors)],
            edgecolor="#0E1117",
            linewidth=0.5,
            zorder=3,
        )
        for bar, val in zip(bars, values):
            if val >= 1.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 1.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#E6EDF3",
                    rotation=90 if n_sys >= 5 else 0,
                )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([label for _, label in metric_cols], fontsize=9.5)
    ax.set_ylabel("Pourcentage (%)", fontsize=10.5)
    ax.set_ylim(0, 118)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    n_samples = int(df["n_samples"].iloc[0]) if not df.empty else 0
    ax.set_title(
        f"ArStemLLM — Étude d'ablation des 5 configurations (N = {n_samples} mots test)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        frameon=True,
        facecolor="#0E1117",
        edgecolor="#30363D",
        loc="upper right",
        fontsize=8.5,
        ncol=2,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Graphique comparatif sauvegardé dans %s.", output_path)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI d'évaluation."""
    parser = argparse.ArgumentParser(
        description="Évaluation par ablation des 5 configurations ArStemLLM sur le jeu de test."
    )
    parser.add_argument(
        "--test_file",
        type=Path,
        default=Path("data/test.jsonl"),
        help="Chemin vers le jeu de test JSONL.",
    )
    parser.add_argument(
        "--max_test_samples",
        "--max_samples",
        dest="max_test_samples",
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
        "--filter_config",
        type=Path,
        default=DEFAULT_FILTER_CONFIG_PATH,
        help="Chemin vers config/filter.json.",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("outputs/results.csv"),
        help="Chemin du CSV de résultats.",
    )
    parser.add_argument(
        "--output_errors",
        type=Path,
        default=Path("outputs/errors_sample.csv"),
        help="Chemin du CSV contenant 100 erreurs d'analyse.",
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
    samples = load_test_samples(args.test_file, max_samples=args.max_test_samples)
    affixes = load_affixes(args.affixes)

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

    results_df, errors_df = evaluate_systems(samples, engine, affixes)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    logger.info("Résultats sauvegardés dans %s.", args.output_csv)

    args.output_errors.parent.mkdir(parents=True, exist_ok=True)
    errors_df.to_csv(args.output_errors, index=False, encoding="utf-8-sig")
    logger.info(
        "Échantillon de %d erreurs sauvegardé dans %s.", len(errors_df), args.output_errors
    )

    print("\n" + results_df.to_string(index=False) + "\n")
    plot_comparison(results_df, args.output_plot)


if __name__ == "__main__":
    main()
