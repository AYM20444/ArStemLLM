"""Couche de validation en aval par vocabulaire pour ArStemLLM.

Implémente une validation déterministe simple et explicable en 2 règles :
  a) Reconstruction : prefixe (sans "+") + stem + suffixe (sans "+") == mot.
  b) Vocabulaire : le stem prédit appartient à l'ensemble ``vocab`` (chargé
     depuis ``config/vocab_stems.txt``).

Si une règle échoue, le système bascule sur le fallback déterministe à base de
règles (``rule_based_segment``) avec ``status="fallback"`` et la raison
(``"reconstruction"`` ou ``"hors_vocabulaire"``). Sinon ``status="valide"``.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Expression régulière vérifiant que le stem ne contient que des lettres arabes (bloc U+0621–U+064A)
ARABIC_STEM_RE = re.compile(r"^[\u0621-\u064A]+$")
DEFAULT_AFFIXES_PATH = Path("config/affixes.json")
DEFAULT_VOCAB_PATH = Path("config/vocab_stems.txt")

# Statuts et raisons standardisés retournés par validate() et propagés jusqu'à l'UI et l'évaluation
STATUS_VALID = "valide"
STATUS_FALLBACK = "fallback"
STATUS_INVALID = "invalide"

# Motifs exacts d'échec de la validation en aval
REASON_RECONSTRUCTION = "reconstruction"
REASON_OUT_OF_VOCAB = "hors_vocabulaire"

# Listes minimales de secours si config/affixes.json n'a pas encore été généré
FALLBACK_DEFAULT_AFFIXES: dict[str, Any] = {
    "min_freq": 10,
    "prefixes": [
        "و", "ف", "ال", "ل", "ب", "و+ب", "ف+ب", "ك", "و+ل", "و+ال",
        "ب+ال", "لل", "ف+ال", "ك+ال", "و+ب+ال", "ل+ل", "س", "ل+ال",
        "أ", "و+س", "ف+ل", "ي", "أ+ف", "ف+س", "و+لل", "ت", "ن",
    ],
    "suffixes": [
        "ه", "ها", "ة", "هم", "نا", "كم", "ك", "هن", "ي", "هما", "كما",
        "وا", "ون", "ات", "ت", "ا", "تم", "ن", "ين", "ى", "ني", "ان",
        "ت+ها", "ت+ه", "ت+هم", "ت+كم", "ت+نا", "ت+هما", "ت+كما", "ت+ك", "ت+ي", "ت+هن",
    ],
    "prefix_clitics": ["و", "ف", "ب", "ك", "ل", "ال", "لل", "س", "أ", "ي", "ت", "ن", "ء", "ه"],
    "suffix_clitics": ["ون", "ين", "ان", "ات", "ة", "ه", "ها", "هم", "هن", "هما", "كما", "كم", "ك", "ني", "نى", "نا", "ي", "ت", "وا", "تم", "ن", "ا", "ى", "و"],
    "prefix_freq": {},
    "suffix_freq": {},
}


@dataclass
class ValidationResult:
    """Résultat de la validation en aval d'une prédiction LLM."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str  # "valide" | "fallback" | "invalide"
    reason: str  # "" | "reconstruction" | "hors_vocabulaire"
    used_fallback: bool
    is_valid: bool
    prediction: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Construit automatiquement le dictionnaire ``prediction`` s'il est vide."""
        if not self.prediction:
            self.prediction = {
                "prefixe": self.prefixe,
                "stem": self.stem,
                "suffixe": self.suffixe,
            }


def load_affixes(affixes_path: Path | str = DEFAULT_AFFIXES_PATH) -> dict[str, Any]:
    """Charge la configuration des affixes autorisés depuis un fichier JSON."""
    path = Path(affixes_path)
    # Si config/affixes.json n'a pas encore été généré par prepare_data.py,
    # on utilise la liste minimale intégrée pour éviter tout blocage.
    if not path.exists():
        return dict(FALLBACK_DEFAULT_AFFIXES)

    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)

    # Normalise les clés optionnelles pour garantir une structure homogène
    data.setdefault("prefixes", [])
    data.setdefault("suffixes", [])
    data.setdefault("prefix_clitics", data["prefixes"])
    data.setdefault("suffix_clitics", data["suffixes"])
    data.setdefault("prefix_freq", {})
    data.setdefault("suffix_freq", {})
    return data


def load_vocab(vocab_path: Path | str = DEFAULT_VOCAB_PATH) -> set[str]:
    """Charge le vocabulaire des stems depuis ``config/vocab_stems.txt`` (UTF-8)."""
    path = Path(vocab_path)
    if not path.exists():
        logger.warning(
            "Fichier vocabulaire introuvable : %s. Exécutez `python src/build_vocab.py`.",
            path,
        )
        return set()

    # Chargement dans un set Python pour une recherche O(1) lors de la validation
    with path.open("r", encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def parse_segmentation_json(raw_output: str) -> dict[str, str] | None:
    """Parse une sortie brute en JSON de segmentation si le format est exact."""
    try:
        parsed = json.loads(raw_output.strip())
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None

    if not isinstance(parsed, dict):
        return None

    # On exige exactement les trois clés attendues (ni plus, ni moins) avec valeurs texte
    expected_keys = {"prefixe", "stem", "suffixe"}
    if set(parsed.keys()) != expected_keys:
        return None

    if not all(isinstance(parsed[k], str) for k in expected_keys):
        return None

    return {
        "prefixe": parsed["prefixe"],
        "stem": parsed["stem"],
        "suffixe": parsed["suffixe"],
    }


def _coerce_prediction(prediction: dict[str, Any] | str | None) -> dict[str, str] | None:
    """Normalise une prédiction (dict ou chaîne JSON) en dictionnaire {prefixe, stem, suffixe}."""
    if prediction is None:
        return None
    if isinstance(prediction, str):
        return parse_segmentation_json(prediction)
    if isinstance(prediction, dict):
        expected_keys = ("prefixe", "stem", "suffixe")
        if all(k in prediction and isinstance(prediction[k], str) for k in expected_keys):
            return {
                "prefixe": prediction["prefixe"],
                "stem": prediction["stem"],
                "suffixe": prediction["suffixe"],
            }
    return None


def _build_affix_candidates(
    affix_list: list[str],
    freq_map: dict[str, int],
) -> list[tuple[str, str, int]]:
    """Prépare les candidats (forme_collée, forme_avec_plus, fréquence) triés par longueur."""
    best_by_surface: dict[str, tuple[str, int]] = {}
    for canonical in affix_list:
        if not canonical:
            continue
        surface = canonical.replace("+", "")
        if not surface:
            continue
        freq = int(freq_map.get(canonical, 1))
        prev = best_by_surface.get(surface)
        if prev is None or freq > prev[1]:
            best_by_surface[surface] = (canonical, freq)

    candidates = [
        (surface, canonical, freq)
        for surface, (canonical, freq) in best_by_surface.items()
    ]
    candidates.append(("", "", 0))
    # On trie les affixes par longueur décroissante, puis par fréquence décroissante,
    # afin de retirer en priorité les préfixes/suffixes composés les plus informatifs.
    candidates.sort(key=lambda item: (-len(item[0]), -item[2], item[0]))
    return candidates


def rule_based_segment(
    word: str,
    affixes: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Fallback déterministe à base de règles (retrait des affixes les plus longs)."""
    affix_cfg = affixes if affixes is not None else load_affixes()
    # Un mot d'au moins 3 lettres doit conserver un stem d'au moins 2 caractères
    min_stem_len = 2 if len(word) >= 3 else 1

    prefix_candidates = _build_affix_candidates(
        list(affix_cfg.get("prefixes", [])) + list(affix_cfg.get("prefix_clitics", [])),
        affix_cfg.get("prefix_freq", {}),
    )
    suffix_candidates = _build_affix_candidates(
        list(affix_cfg.get("suffixes", [])) + list(affix_cfg.get("suffix_clitics", [])),
        affix_cfg.get("suffix_freq", {}),
    )

    # Valeur par défaut (aucun affixe retiré) si aucune découpe valide n'est trouvée
    best_score: tuple[int, int] | None = None
    best_seg = ("", word, "")

    # Filtrage préalable des préfixes et suffixes compatibles avec les bords du mot
    matching_prefixes = [
        item for item in prefix_candidates if word.startswith(item[0])
    ]
    matching_suffixes = [
        item for item in suffix_candidates if word.endswith(item[0])
    ]

    # Recherche de la paire (préfixe, suffixe) maximisant d'abord la longueur retirée,
    # puis la fréquence observée dans le corpus d'entraînement.
    # Parcourt toutes les paires (préfixe compatible, suffixe compatible) sans chevauchement
    for p_surf, p_canon, p_freq in matching_prefixes:
        p_len = len(p_surf)
        for s_surf, s_canon, s_freq in matching_suffixes:
            s_len = len(s_surf)
            # Le préfixe et le suffixe ne doivent pas consommer tout le mot
            if p_len + s_len >= len(word):
                continue
            stem = word[p_len : len(word) - s_len if s_len > 0 else len(word)]
            # Rejette les stems trop courts ou contenant des caractères non arabes
            if len(stem) < min_stem_len:
                continue
            if not ARABIC_STEM_RE.match(stem):
                continue

            # Critère de sélection : longueur totale d'affixes retirée, puis fréquence combinée
            score = (p_len + s_len, p_freq + s_freq)
            if best_score is None or score > best_score:
                best_score = score
                best_seg = (p_canon, stem, s_canon)

    return best_seg


def validate(
    word: str,
    prediction: dict[str, Any] | str | None,
    vocab: set[str] | frozenset[str],
    affixes: dict[str, Any] | None = None,
) -> ValidationResult:
    """Valide une prédiction LLM en aval selon deux règles déterministes.

    Règles :
      a) Reconstruction : ``prefixe (sans '+') + stem + suffixe (sans '+') == word``.
      b) Vocabulaire : ``stem`` appartient à ``vocab``.

    Si une règle échoue, applique ``rule_based_segment`` et retourne
    ``status="fallback"`` avec ``reason`` égal à ``"reconstruction"`` ou
    ``"hors_vocabulaire"``. Sinon retourne ``status="valide"`` et ``reason=""``.
    """
    # Étape 1 : Parser la sortie du LLM (chaîne JSON ou dict) vers {prefixe, stem, suffixe}.
    # Un JSON mal formé équivaut à un échec de reconstruction -> fallback à règles.
    parsed = _coerce_prediction(prediction)
    if parsed is None:
        p_fb, s_fb, suf_fb = rule_based_segment(word, affixes)
        return ValidationResult(
            mot=word,
            prefixe=p_fb,
            stem=s_fb,
            suffixe=suf_fb,
            status=STATUS_FALLBACK,
            reason=REASON_RECONSTRUCTION,
            used_fallback=True,
            is_valid=False,
        )

    prefixe = parsed["prefixe"]
    stem = parsed["stem"]
    suffixe = parsed["suffixe"]

    # Règle a) Reconstruction exacte : la concaténation des morphèmes (sans le séparateur '+')
    # doit restituer le mot arabe d'origine caractère pour caractère (évite les hallucinations).
    reconstructed = prefixe.replace("+", "") + stem + suffixe.replace("+", "")
    if reconstructed != word:
        p_fb, s_fb, suf_fb = rule_based_segment(word, affixes)
        return ValidationResult(
            mot=word,
            prefixe=p_fb,
            stem=s_fb,
            suffixe=suf_fb,
            status=STATUS_FALLBACK,
            reason=REASON_RECONSTRUCTION,
            used_fallback=True,
            is_valid=False,
        )

    # Règle b) Appartenance du stem au vocabulaire : vérifie que le radical prédit existe
    # dans le lexique de référence extrait du jeu d'entraînement complet (config/vocab_stems.txt).
    if stem not in vocab:
        p_fb, s_fb, suf_fb = rule_based_segment(word, affixes)
        return ValidationResult(
            mot=word,
            prefixe=p_fb,
            stem=s_fb,
            suffixe=suf_fb,
            status=STATUS_FALLBACK,
            reason=REASON_OUT_OF_VOCAB,
            used_fallback=True,
            is_valid=False,
        )

    # Les deux règles sont satisfaites : la prédiction du LLM est acceptée telle quelle.
    return ValidationResult(
        mot=word,
        prefixe=prefixe,
        stem=stem,
        suffixe=suffixe,
        status=STATUS_VALID,
        reason="",
        used_fallback=False,
        is_valid=True,
    )
