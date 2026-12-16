"""Construction du vocabulaire des stems pour le filtre en aval d'ArStemLLM.

Lit l'intégralité de ``data/train.jsonl`` (tous les exemples disponibles, pas
seulement le sous-ensemble éventuellement utilisé pour l'entraînement du LLM),
extrait l'ensemble des stems distincts et les enregistre dans
``config/vocab_stems.txt`` (un stem par ligne, UTF-8).

Calcule également et affiche le taux de couverture des stems de
``data/val.jsonl`` dans ce vocabulaire.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_TRAIN_FILE = Path("data/train.jsonl")
DEFAULT_VAL_FILE = Path("data/val.jsonl")
DEFAULT_VOCAB_OUTPUT = Path("config/vocab_stems.txt")


def extract_stems_from_jsonl(jsonl_path: Path) -> list[str]:
    """Lit tous les stems d'un fichier JSONL (champ ``stem``)."""
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {jsonl_path}. "
            "Exécutez d'abord : python src/prepare_data.py"
        )

    stems: list[str] = []
    # Lecture ligne par ligne en streaming pour ne pas saturer la RAM sur 180 000 lignes
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            # Récupération du stem gold nettoyé (sans espaces parasites)
            stem = str(row.get("stem", "")).strip()
            if stem:
                stems.append(stem)
            else:
                logger.debug("Ligne %d ignorée (stem vide) dans %s.", line_num, jsonl_path)
    return stems


def build_vocab(
    train_file: Path = DEFAULT_TRAIN_FILE,
    val_file: Path = DEFAULT_VAL_FILE,
    output_file: Path = DEFAULT_VOCAB_OUTPUT,
) -> dict[str, float | int]:
    """Extrait les stems distincts du train complet, sauvegarde et évalue la couverture sur val."""
    # 1. Lire l'intégralité du split train (180k exemples) pour maximiser la couverture lexicale
    train_stems_all = extract_stems_from_jsonl(train_file)
    # 2. Dédupliquer et trier par ordre alphabétique pour un fichier reproductible
    vocab = sorted(set(train_stems_all))
    vocab_set = set(vocab)

    # 3. Écrire un stem par ligne en UTF-8 (chargé ensuite en O(1) dans un set Python)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as fh:
        for stem in vocab:
            fh.write(stem + "\n")

    stats: dict[str, float | int] = {
        "train_examples": len(train_stems_all),
        "vocab_size": len(vocab),
        "val_examples": 0,
        "val_covered_examples": 0,
        "val_coverage_pct": 0.0,
        "val_unique_stems": 0,
        "val_covered_unique_stems": 0,
        "val_unique_coverage_pct": 0.0,
    }

    print(f"Train lu en entier ({train_file}) : {len(train_stems_all)} exemples")
    print(f"Vocabulaire sauvegardé dans {output_file} : {len(vocab)} stems distincts")

    # 4. Mesurer la couverture sur validation pour estimer le taux de mots hors vocabulaire
    if val_file.exists():
        val_stems_all = extract_stems_from_jsonl(val_file)
        n_val = len(val_stems_all)
        # Couverture par occurrences (proportion des mots de val dont le stem est connu)
        covered_examples = sum(1 for s in val_stems_all if s in vocab_set)
        cov_pct = (100.0 * covered_examples / n_val) if n_val > 0 else 0.0

        # Couverture par types (proportion des stems distincts de val présents dans vocab)
        val_unique = set(val_stems_all)
        covered_unique = sum(1 for s in val_unique if s in vocab_set)
        unique_cov_pct = (
            100.0 * covered_unique / len(val_unique) if val_unique else 0.0
        )

        stats.update(
            {
                "val_examples": n_val,
                "val_covered_examples": covered_examples,
                "val_coverage_pct": cov_pct,
                "val_unique_stems": len(val_unique),
                "val_covered_unique_stems": covered_unique,
                "val_unique_coverage_pct": unique_cov_pct,
            }
        )

        print(
            f"Couverture sur {val_file} (exemples) : "
            f"{covered_examples}/{n_val} ({cov_pct:.2f}%)"
        )
        print(
            f"Couverture sur {val_file} (stems distincts) : "
            f"{covered_unique}/{len(val_unique)} ({unique_cov_pct:.2f}%)"
        )
    else:
        logger.warning("Fichier de validation introuvable (%s) : couverture non calculée.", val_file)

    return stats


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI."""
    parser = argparse.ArgumentParser(
        description="Construit le vocabulaire des stems depuis tout data/train.jsonl."
    )
    parser.add_argument(
        "--train_file",
        type=Path,
        default=DEFAULT_TRAIN_FILE,
        help="Chemin vers data/train.jsonl.",
    )
    parser.add_argument(
        "--val_file",
        type=Path,
        default=DEFAULT_VAL_FILE,
        help="Chemin vers data/val.jsonl pour calculer le taux de couverture.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_VOCAB_OUTPUT,
        help="Chemin du fichier texte de sortie (un stem par ligne, UTF-8).",
    )
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal."""
    args = parse_args()
    build_vocab(
        train_file=args.train_file,
        val_file=args.val_file,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
