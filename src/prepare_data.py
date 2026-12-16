"""Préparation du dataset ArStemLLM : nettoyage, split 90/5/5, export JSONL et affixes.

Ce script lit le fichier TSV brut, vérifie la propriété de reconstruction exacte,
sépare les données en train / validation / test (90/5/5 avec seed=42), génère
le fichier JSONL au format chat Qwen et extrait automatiquement les affixes
fréquents du jeu d'entraînement vers ``config/affixes.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Tu es un stemmer arabe. Donne la segmentation du mot sous forme JSON."
ARABIC_STEM_RE = re.compile(r"^[\u0621-\u064A]+$")


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie le DataFrame et vérifie les invariants du dataset.

    Args:
        df: DataFrame brut contenant les colonnes mot, prefixe, stem, suffixe.

    Returns:
        DataFrame nettoyé et validé.

    Raises:
        ValueError: Si des colonnes attendues sont absentes.
    """
    expected_cols = {"mot", "prefixe", "stem", "suffixe"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le TSV : {sorted(missing)}")

    initial_count = len(df)
    cleaned = df[["mot", "prefixe", "stem", "suffixe"]].copy()
    for col in ["mot", "prefixe", "stem", "suffixe"]:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # 1. Supprimer les lignes incomplètes (mot ou stem manquant)
    cleaned = cleaned[(cleaned["mot"] != "") & (cleaned["stem"] != "")]

    # 2. Dédupliquer sur le mot pour éviter toute fuite entre train / val / test
    cleaned = cleaned.drop_duplicates(subset=["mot"], keep="first")

    # 3. Vérifier que le stem ne contient que des lettres arabes (U+0621–U+064A)
    valid_arabic = cleaned["stem"].map(lambda s: bool(ARABIC_STEM_RE.match(s)))
    cleaned = cleaned[valid_arabic]

    # 4. Vérifier l'invariant fondamental de reconstruction exacte du dataset :
    # prefixe (sans '+') + stem + suffixe (sans '+') == mot
    reconstructed = (
        cleaned["prefixe"].str.replace("+", "", regex=False)
        + cleaned["stem"]
        + cleaned["suffixe"].str.replace("+", "", regex=False)
    )
    cleaned = cleaned[reconstructed == cleaned["mot"]].reset_index(drop=True)

    dropped = initial_count - len(cleaned)
    logger.info(
        "Nettoyage terminé : %d lignes conservées sur %d (%d supprimées).",
        len(cleaned),
        initial_count,
        dropped,
    )
    return cleaned


def split_dataset(
    df: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe le DataFrame de manière reproductible en train / val / test.

    Args:
        df: DataFrame nettoyé.
        seed: Graine aléatoire pour le mélange.
        train_ratio: Proportion du jeu d'entraînement.
        val_ratio: Proportion du jeu de validation.

    Returns:
        Tuple (train_df, val_df, test_df).
    """
    # Mélange reproductible (random_state=seed) avant découpage séquentiel 90 % / 5 % / 5 %
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_df = shuffled.iloc[:n_train].reset_index(drop=True)
    val_df = shuffled.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = shuffled.iloc[n_train + n_val :].reset_index(drop=True)

    logger.info(
        "Split effectué (seed=%d) : train=%d, val=%d, test=%d.",
        seed,
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df


def build_chat_record(row: dict[str, str]) -> dict[str, object]:
    """Construit un exemple JSONL au format chat Qwen.

    Args:
        row: Dictionnaire contenant mot, prefixe, stem, suffixe.

    Returns:
        Dictionnaire prêt à être sérialisé en JSONL.
    """
    # Réponse cible sérialisée en JSON compact (sans espaces superflus) pour minimiser
    # le nombre de tokens générés par le LLM lors de l'entraînement et de l'inférence.
    target_json = json.dumps(
        {
            "prefixe": row["prefixe"],
            "stem": row["stem"],
            "suffixe": row["suffixe"],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    # Format conversationnel Qwen (messages) + colonnes brutes conservées pour l'évaluation
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["mot"]},
            {"role": "assistant", "content": target_json},
        ],
        "mot": row["mot"],
        "prefixe": row["prefixe"],
        "stem": row["stem"],
        "suffixe": row["suffixe"],
    }


def export_jsonl(df: pd.DataFrame, output_path: Path) -> None:
    """Exporte un DataFrame au format JSONL chat.

    Args:
        df: DataFrame source.
        output_path: Chemin du fichier JSONL de sortie.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = df[["mot", "prefixe", "stem", "suffixe"]].to_dict(orient="records")
    with output_path.open("w", encoding="utf-8") as fh:
        for row in records:
            record = build_chat_record(row)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("Exporté %d exemples vers %s.", len(records), output_path)


def extract_affixes(train_df: pd.DataFrame, min_freq: int = 10) -> dict[str, object]:
    """Extrait les préfixes et suffixes autorisés depuis le jeu d'entraînement.

    Args:
        train_df: Jeu d'entraînement uniquement (évite toute fuite de données).
        min_freq: Seuil minimal de fréquence pour conserver un affixe.

    Returns:
        Dictionnaire structuré pour config/affixes.json.
    """
    prefix_counter: Counter[str] = Counter()
    suffix_counter: Counter[str] = Counter()
    prefix_clitic_counter: Counter[str] = Counter()
    suffix_clitic_counter: Counter[str] = Counter()

    # Extraction effectuée EXCLUSIVEMENT sur train_df afin d'éviter toute fuite
    # d'information depuis les jeux de validation ou de test.
    for pref in train_df["prefixe"]:
        if pref:
            prefix_counter[pref] += 1
            # Décompose aussi les affixes composés (ex. "و+ب") en clitiques élémentaires
            for clitic in pref.split("+"):
                if clitic:
                    prefix_clitic_counter[clitic] += 1

    for suff in train_df["suffixe"]:
        if suff:
            suffix_counter[suff] += 1
            for clitic in suff.split("+"):
                if clitic:
                    suffix_clitic_counter[clitic] += 1

    # Filtrage par fréquence minimale (min_freq) pour écarter les cas bruités/rares
    prefixes_freq = {
        k: v for k, v in prefix_counter.most_common() if v >= min_freq
    }
    suffixes_freq = {
        k: v for k, v in suffix_counter.most_common() if v >= min_freq
    }
    prefix_clitics = [
        k for k, v in prefix_clitic_counter.most_common() if v >= min_freq
    ]
    suffix_clitics = [
        k for k, v in suffix_clitic_counter.most_common() if v >= min_freq
    ]

    affixes_config = {
        "min_freq": min_freq,
        "prefixes": list(prefixes_freq.keys()),
        "suffixes": list(suffixes_freq.keys()),
        "prefix_clitics": prefix_clitics,
        "suffix_clitics": suffix_clitics,
        "prefix_freq": prefixes_freq,
        "suffix_freq": suffixes_freq,
    }
    logger.info(
        "Affixes extraits (seuil=%d) : %d préfixes (%d clitiques), %d suffixes (%d clitiques).",
        min_freq,
        len(prefixes_freq),
        len(prefix_clitics),
        len(suffixes_freq),
        len(suffix_clitics),
    )
    return affixes_config


def parse_args() -> argparse.Namespace:
    """Analyse les arguments de ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Préparation des données ArStemLLM (nettoyage, split 90/5/5, JSONL, affixes)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/dataset_200k_mots.tsv"),
        help="Chemin vers le fichier TSV d'entrée.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data"),
        help="Dossier de sortie pour train.jsonl, val.jsonl et test.jsonl.",
    )
    parser.add_argument(
        "--affixes_out",
        type=Path,
        default=Path("config/affixes.json"),
        help="Chemin de sortie pour la liste des affixes autorisés.",
    )
    parser.add_argument(
        "--min_affix_freq",
        type=int,
        default=10,
        help="Seuil de fréquence minimal dans le train pour inclure un affixe.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire pour le split 90/5/5.",
    )
    return parser.parse_args()


def main() -> None:
    """Point d'entrée principal du script de préparation."""
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Fichier dataset introuvable : {args.input}. "
            "Assurez-vous que data/dataset_200k_mots.tsv existe."
        )

    logger.info("Lecture de %s (encoding='utf-8-sig')...", args.input)
    df = pd.read_csv(
        args.input,
        sep="\t",
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    cleaned_df = clean_dataset(df)
    train_df, val_df, test_df = split_dataset(cleaned_df, seed=args.seed)

    export_jsonl(train_df, args.output_dir / "train.jsonl")
    export_jsonl(val_df, args.output_dir / "val.jsonl")
    export_jsonl(test_df, args.output_dir / "test.jsonl")

    affixes = extract_affixes(train_df, min_freq=args.min_affix_freq)
    args.affixes_out.parent.mkdir(parents=True, exist_ok=True)
    with args.affixes_out.open("w", encoding="utf-8") as fh:
        json.dump(affixes, fh, ensure_ascii=False, indent=2)
    logger.info("Fichier d'affixes sauvegardé dans %s.", args.affixes_out)


if __name__ == "__main__":
    main()
