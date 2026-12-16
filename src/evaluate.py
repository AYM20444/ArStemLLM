"""Évaluation comparative des 3 configurations ArStemLLM.

Compare sur ``data/test.jsonl`` :
  (1) Baseline à règles
  (2) LLM seul (sans filtre)
  (3) LLM + filtre vocabulaire (validation en aval : reconstruction + vocabulaire)

Les prédictions du LLM sont générées UNE seule fois par mot, par lots (batch
generation de 16 à 32 mots), puis le filtre en aval est appliqué hors ligne sur
ces mêmes sorties pour obtenir la configuration (3).

Sauvegarde ``outputs/results.csv`` (avec intervalles de confiance à 95 % de
Wilson sur l'accuracy du stem), ``outputs/errors_sample.csv`` (avec la raison
du rejet) et ``outputs/comparison.png``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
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
    DEFAULT_VOCAB_PATH,
    STATUS_VALID,
    load_affixes,
    parse_segmentation_json,
    rule_based_segment,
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
    ic95_inf: float
    ic95_sup: float
    accuracy_segmentation: float
    taux_invalides: float
    taux_fallback: float
    couverture: float
    sur_stemming: float
    sous_stemming: float
    temps_moyen_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Sérialise les métriques arrondies pour l'export CSV."""
        return {
            "systeme": self.systeme,
            "n_samples": self.n_samples,
            "accuracy_stem": round(self.accuracy_stem, 2),
            "ic95_inf": round(self.ic95_inf, 2),
            "ic95_sup": round(self.ic95_sup, 2),
            "accuracy_segmentation": round(self.accuracy_segmentation, 2),
            "taux_invalides": round(self.taux_invalides, 2),
            "taux_fallback": round(self.taux_fallback, 2),
            "couverture": round(self.couverture, 2),
            "sur_stemming": round(self.sur_stemming, 2),
            "sous_stemming": round(self.sous_stemming, 2),
            "temps_moyen_ms": round(self.temps_moyen_ms, 3),
        }


def wilson_ci_95(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Calcule l'intervalle de confiance à 95 % (méthode de Wilson) en pourcentage."""
    # L'intervalle de Wilson reste bien calibré même lorsque p est proche de 0 ou 1,
    # contrairement à l'approximation normale symétrique classique.
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (
        z * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    ) / denom
    return 100.0 * max(0.0, center - margin), 100.0 * min(1.0, center + margin)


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
    """Calcule toutes les métriques comparatives à partir des prédictions alignées."""
    n = len(samples)
    if n == 0:
        return SystemMetrics(
            system_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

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

        # Une sortie est comptée comme invalide uniquement si elle échoue sans fallback
        # (cas du mode LLM seul lorsqu'il produit un JSON cassé ou une mauvaise reconstruction).
        if not is_valid and not used_fallback:
            invalid_count += 1
        if used_fallback:
            fallback_count += 1

        if pred_stem is not None:
            if pred_stem == gold["stem"]:
                stem_ok += 1
            elif len(pred_stem) < len(gold["stem"]):
                # Sur-stemming : le stem prédit a été trop tronqué par rapport à la référence
                over_stem += 1
            elif len(pred_stem) > len(gold["stem"]):
                # Sous-stemming : des affixes n'ont pas été retirés (stem trop long)
                under_stem += 1

            # La segmentation complète exige l'égalité exacte des 3 morphèmes
            if (
                pred_pref == gold["prefixe"]
                and pred_stem == gold["stem"]
                and pred_suff == gold["suffixe"]
            ):
                seg_ok += 1

    acc_stem = 100.0 * stem_ok / n
    ci_low, ci_high = wilson_ci_95(stem_ok, n)
    acc_seg = 100.0 * seg_ok / n
    over_pct = 100.0 * over_stem / n
    under_pct = 100.0 * under_stem / n

    return SystemMetrics(
        systeme=system_name,
        n_samples=n,
        accuracy_stem=acc_stem,
        ic95_inf=ci_low,
        ic95_sup=ci_high,
        accuracy_segmentation=acc_seg,
        taux_invalides=100.0 * invalid_count / n,
        taux_fallback=100.0 * fallback_count / n,
        couverture=100.0,
        sur_stemming=over_pct,
        sous_stemming=under_pct,
        temps_moyen_ms=1000.0 * total_elapsed_s / n,
    )


def _classify_error(gold: dict[str, str], pred: dict[str, Any]) -> str:
    """Catégorise une erreur de prédiction pour errors_sample.csv."""
    if not pred.get("is_valid", False) and not pred.get("used_fallback", False):
        return "sortie_invalide"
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
    batch_size: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Évalue les 3 configurations avec une seule passe de génération par lots."""
    total = len(samples)
    words = [row["mot"] for row in samples]

    # --- (1) Baseline à règles : retrait déterministe d'affixes sans LLM ---
    logger.info("Évaluation de (1) Baseline à règles sur %d mots...", total)
    t0 = time.perf_counter()
    baseline_preds: list[dict[str, Any]] = []
    for word in words:
        r_pref, r_stem, r_suff = rule_based_segment(word, affixes)
        baseline_preds.append(
            {
                "prefixe": r_pref,
                "stem": r_stem,
                "suffixe": r_suff,
                "is_valid": True,
                "used_fallback": False,
                "status": STATUS_VALID,
                "reason": "",
            }
        )
    baseline_elapsed = time.perf_counter() - t0

    # --- Génération LLM en une seule passe par lots (16 à 32 mots par lot) ---
    # On génère les sorties brutes une seule fois, puis on les réutilise hors ligne
    # pour comparer équitablement (2) LLM seul et (3) LLM + filtre vocabulaire.
    logger.info(
        "Génération LLM par lots (batch_size=%d) sur %d mots...",
        batch_size,
        total,
    )
    t_gen_start = time.perf_counter()
    raw_outputs = engine.generate_batch(words, batch_size=batch_size)
    gen_elapsed = time.perf_counter() - t_gen_start

    # --- (2) LLM seul : évaluation directe des sorties brutes sans filtre ---
    logger.info("Évaluation de (2) LLM seul...")
    t_llm_start = time.perf_counter()
    llm_only_preds: list[dict[str, Any]] = []
    for word, raw_out in zip(words, raw_outputs):
        parsed_raw = parse_segmentation_json(raw_out)
        res = engine.apply_prediction(word, raw_out, use_filter=False)
        if parsed_raw is not None:
            llm_only_preds.append(
                {
                    "prefixe": res.prefixe,
                    "stem": res.stem,
                    "suffixe": res.suffixe,
                    "is_valid": res.is_valid,
                    "used_fallback": False,
                    "status": res.status,
                    "reason": res.reason,
                }
            )
        else:
            llm_only_preds.append(
                {
                    "prefixe": None,
                    "stem": None,
                    "suffixe": None,
                    "is_valid": False,
                    "used_fallback": False,
                    "status": res.status,
                    "reason": res.reason,
                }
            )
    llm_only_elapsed = gen_elapsed + (time.perf_counter() - t_llm_start)

    # --- (3) LLM + filtre vocabulaire : validation en aval sur ces mêmes sorties ---
    logger.info("Évaluation de (3) LLM + filtre vocabulaire...")
    t_filt_start = time.perf_counter()
    llm_filtered_preds: list[dict[str, Any]] = []
    for word, raw_out in zip(words, raw_outputs):
        res = engine.apply_prediction(word, raw_out, use_filter=True)
        llm_filtered_preds.append(
            {
                "prefixe": res.prefixe,
                "stem": res.stem,
                "suffixe": res.suffixe,
                "is_valid": res.is_valid,
                "used_fallback": res.used_fallback,
                "status": res.status,
                "reason": res.reason,
            }
        )
    llm_filtered_elapsed = gen_elapsed + (time.perf_counter() - t_filt_start)

    systems_data = [
        ("(1) Baseline à règles", baseline_preds, baseline_elapsed),
        ("(2) LLM seul", llm_only_preds, llm_only_elapsed),
        ("(3) LLM + filtre vocabulaire", llm_filtered_preds, llm_filtered_elapsed),
    ]

    metrics_rows = [
        _compute_metrics_from_predictions(name, samples, preds, elapsed).to_dict()
        for name, preds, elapsed in systems_data
    ]
    all_predictions = {name: preds for name, preds, _ in systems_data}

    # Collecter jusqu'à 100 erreurs représentatives avec la raison du rejet.
    # On inspecte en priorité la configuration complète (3), puis (2) si besoin.
    error_rows: list[dict[str, Any]] = []
    for sys_name in ["(3) LLM + filtre vocabulaire", "(2) LLM seul"]:
        preds = all_predictions.get(sys_name, [])
        for gold, pred in zip(samples, preds):
            # Une prédiction est considérée exacte si les trois morphèmes correspondent au gold
            is_exact = (
                pred.get("prefixe") == gold["prefixe"]
                and pred.get("stem") == gold["stem"]
                and pred.get("suffixe") == gold["suffixe"]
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
                        "raison_rejet": pred.get("reason", ""),
                        "error_type": _classify_error(gold, pred),
                    }
                )
            if len(error_rows) >= 100:
                break
        if len(error_rows) >= 100:
            break

    return pd.DataFrame(metrics_rows), pd.DataFrame(error_rows[:100])


def plot_comparison(df: pd.DataFrame, output_path: Path) -> None:
    """Génère le graphique comparatif en barres groupées (3 configurations)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_cols = [
        ("accuracy_stem", "Accuracy\nStem (%)"),
        ("accuracy_segmentation", "Segmentation\nExacte (%)"),
        ("couverture", "Couverture\n(%)"),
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

    # Barres groupées : 3 séries (Baseline, LLM seul, LLM + filtre vocabulaire)
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=180)
    n_sys = len(df)
    x_positions = list(range(len(metric_cols)))
    bar_width = min(0.24, 0.78 / max(1, n_sys))
    colors = ["#64748B", "#38BDF8", "#4ADE80"]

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
            linewidth=0.6,
            zorder=3,
        )

        # Barre d'erreur affichant l'intervalle de confiance à 95 % de Wilson sur Accuracy Stem
        if "ic95_inf" in row and "ic95_sup" in row:
            acc_val = float(row["accuracy_stem"])
            err_low = max(0.0, acc_val - float(row["ic95_inf"]))
            err_high = max(0.0, float(row["ic95_sup"]) - acc_val)
            ax.errorbar(
                [offsets[0]],
                [acc_val],
                yerr=[[err_low], [err_high]],
                fmt="none",
                ecolor="#F8FAFC",
                elinewidth=1.4,
                capsize=4,
                zorder=4,
            )

        for idx_m, (bar, val) in enumerate(zip(bars, values)):
            if val >= 0.5:
                y_text = bar.get_height() + (
                    max(1.2, float(row["ic95_sup"]) - float(row["accuracy_stem"]) + 1.2)
                    if idx_m == 0 and "ic95_sup" in row
                    else 1.2
                )
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_text,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#E6EDF3",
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
        f"ArStemLLM — Comparaison des 3 configurations (N = {n_samples} mots test, IC 95 % Wilson)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(
        frameon=True,
        facecolor="#0E1117",
        edgecolor="#30363D",
        loc="upper right",
        fontsize=9.0,
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Graphique comparatif sauvegardé dans %s.", output_path)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI d'évaluation."""
    parser = argparse.ArgumentParser(
        description="Évaluation des 3 configurations ArStemLLM sur le jeu de test."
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
        "--batch_size",
        type=int,
        default=24,
        help="Taille de lot pour la génération par lots du LLM (recommandé : 16 à 32).",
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
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Chemin vers config/vocab_stems.txt.",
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
        vocab_path=args.vocab,
        use_cpu=args.use_cpu or args.real_cpu,
        use_mock=args.use_cpu and not args.real_cpu,
    )
    if engine.warning_message:
        logger.warning(engine.warning_message)

    results_df, errors_df = evaluate_systems(
        samples=samples,
        engine=engine,
        affixes=affixes,
        batch_size=args.batch_size,
    )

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
