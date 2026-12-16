"""Couche de filtrage et de validation pour ArStemLLM / JidhAI.

Implémente les 6 règles de validation post-LLM :
1. JSON valide avec les clés exactes ``prefixe``, ``stem``, ``suffixe``.
2. Reconstruction exacte : ``prefixe(sans "+") + stem + suffixe(sans "+") == mot``.
3. Caractères arabes uniquement dans ``stem`` (U+0621–U+064A).
4. Longueur du stem >= 2 (sauf si le mot fait moins de 3 lettres).
5. Appartenance des préfixes et suffixes aux listes autorisées (``config/affixes.json``).
6. Relance (max 2 fois avec sampling, temperature=0.3) puis fallback à base de règles.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ARABIC_STEM_RE = re.compile(r"^[\u0621-\u064A]+$")
DEFAULT_AFFIXES_PATH = Path("config/affixes.json")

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
class AttemptRecord:
    """Trace d'une tentative de génération LLM et de sa validation."""

    attempt_index: int
    temperature: float
    do_sample: bool
    raw_output: str
    is_valid: bool
    raisons: list[str]


@dataclass
class FilterOutcome:
    """Résultat complet de la couche de filtrage (après relances/fallback éventuels)."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str  # "Valide" | "Corrigé après relance" | "Fallback"
    is_valid: bool
    used_fallback: bool
    raw_output: str
    failed_rules: list[str] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)


def load_affixes(affixes_path: Path | str = DEFAULT_AFFIXES_PATH) -> dict[str, Any]:
    """Charge la configuration des affixes autorisés depuis un fichier JSON.

    Args:
        affixes_path: Chemin vers ``config/affixes.json``.

    Returns:
        Dictionnaire des préfixes/suffixes autorisés et leurs fréquences.
    """
    path = Path(affixes_path)
    if not path.exists():
        return dict(FALLBACK_DEFAULT_AFFIXES)

    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)

    # Normaliser les clés optionnelles si le fichier a été édité manuellement
    data.setdefault("prefixes", [])
    data.setdefault("suffixes", [])
    data.setdefault("prefix_clitics", data["prefixes"])
    data.setdefault("suffix_clitics", data["suffixes"])
    data.setdefault("prefix_freq", {})
    data.setdefault("suffix_freq", {})
    return data


def parse_segmentation_json(raw_output: str) -> dict[str, str] | None:
    """Parse une sortie brute en JSON de segmentation si le format est exact.

    Args:
        raw_output: Chaîne brute produite par le modèle.

    Returns:
        Dictionnaire ``{prefixe, stem, suffixe}`` ou ``None`` si invalide.
    """
    try:
        parsed = json.loads(raw_output.strip())
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None

    if not isinstance(parsed, dict):
        return None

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


def _is_affix_allowed(
    affix: str,
    allowed_full: set[str],
    allowed_clitics: set[str],
) -> bool:
    """Vérifie si un affixe (vide, simple ou composé avec '+') est autorisé."""
    if affix == "":
        return True
    parts = affix.split("+")
    if any(part == "" for part in parts):
        return False
    if affix in allowed_full:
        return True
    return all(part in allowed_clitics for part in parts)


def validate(
    word: str,
    raw_output: str,
    affixes: dict[str, Any] | None = None,
) -> tuple[bool, str, list[str]]:
    """Valide la sortie brute du LLM selon les règles 1 à 5.

    Args:
        word: Mot arabe d'entrée.
        raw_output: Sortie brute JSON générée par le LLM.
        affixes: Configuration des affixes (chargée par défaut si ``None``).

    Returns:
        Tuple ``(is_valid, stem_final, raisons)`` où ``raisons`` liste chaque
        règle ayant échoué.
    """
    raisons: list[str] = []
    parsed = parse_segmentation_json(raw_output)

    # Règle 1 : JSON valide avec les clés prefixe, stem, suffixe
    if parsed is None:
        raisons.append(
            "Règle 1 : La sortie doit être un JSON valide avec les clés 'prefixe', 'stem', 'suffixe'."
        )
        return False, "", raisons

    prefixe = parsed["prefixe"]
    stem = parsed["stem"]
    suffixe = parsed["suffixe"]

    # Règle 2 : Reconstruction exacte
    reconstructed = prefixe.replace("+", "") + stem + suffixe.replace("+", "")
    if reconstructed != word:
        raisons.append(
            f"Règle 2 : Reconstruction incorrecte ('{reconstructed}' != '{word}')."
        )

    # Règle 3 : Stem composé uniquement de lettres arabes (U+0621–U+064A)
    if not stem or not ARABIC_STEM_RE.match(stem):
        raisons.append(
            "Règle 3 : Le stem doit contenir uniquement des lettres arabes (U+0621–U+064A)."
        )

    # Règle 4 : Longueur du stem >= 2 (sauf si le mot fait moins de 3 lettres)
    if len(word) >= 3 and len(stem) < 2:
        raisons.append(
            f"Règle 4 : Longueur du stem ({len(stem)}) < 2 pour un mot de {len(word)} lettres."
        )

    # Règle 5 : Préfixes et suffixes dans les listes autorisées
    affix_cfg = affixes if affixes is not None else load_affixes()
    allowed_prefixes = set(affix_cfg.get("prefixes", []))
    allowed_suffixes = set(affix_cfg.get("suffixes", []))
    allowed_prefix_clitics = set(affix_cfg.get("prefix_clitics", [])) | allowed_prefixes
    allowed_suffix_clitics = set(affix_cfg.get("suffix_clitics", [])) | allowed_suffixes

    if not _is_affix_allowed(prefixe, allowed_prefixes, allowed_prefix_clitics):
        raisons.append(f"Règle 5 : Préfixe non autorisé ('{prefixe}').")

    if not _is_affix_allowed(suffixe, allowed_suffixes, allowed_suffix_clitics):
        raisons.append(f"Règle 5 : Suffixe non autorisé ('{suffixe}').")

    return len(raisons) == 0, stem, raisons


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
    # Inclure l'affixe vide comme option neutre
    candidates.append(("", "", 0))
    candidates.sort(key=lambda item: (-len(item[0]), -item[2], item[0]))
    return candidates


def rule_based_segment(
    word: str,
    affixes: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Fallback déterministe à base de règles (retrait des affixes les plus longs).

    Args:
        word: Mot arabe à segmenter.
        affixes: Configuration des affixes autorisés.

    Returns:
        Tuple ``(prefixe, stem, suffixe)`` garantissant la reconstruction du mot.
    """
    affix_cfg = affixes if affixes is not None else load_affixes()
    min_stem_len = 2 if len(word) >= 3 else 1

    prefix_candidates = _build_affix_candidates(
        list(affix_cfg.get("prefixes", [])) + list(affix_cfg.get("prefix_clitics", [])),
        affix_cfg.get("prefix_freq", {}),
    )
    suffix_candidates = _build_affix_candidates(
        list(affix_cfg.get("suffixes", [])) + list(affix_cfg.get("suffix_clitics", [])),
        affix_cfg.get("suffix_freq", {}),
    )

    best_score: tuple[int, int] | None = None
    best_seg = ("", word, "")

    matching_prefixes = [
        item for item in prefix_candidates if word.startswith(item[0])
    ]
    matching_suffixes = [
        item for item in suffix_candidates if word.endswith(item[0])
    ]

    for p_surf, p_canon, p_freq in matching_prefixes:
        p_len = len(p_surf)
        for s_surf, s_canon, s_freq in matching_suffixes:
            s_len = len(s_surf)
            if p_len + s_len >= len(word):
                continue
            stem = word[p_len : len(word) - s_len if s_len > 0 else len(word)]
            if len(stem) < min_stem_len:
                continue
            if not ARABIC_STEM_RE.match(stem):
                continue

            # Maximiser la longueur totale des affixes retirés, puis leur fréquence
            score = (p_len + s_len, p_freq + s_freq)
            if best_score is None or score > best_score:
                best_score = score
                best_seg = (p_canon, stem, s_canon)

    return best_seg


def filter_and_retry(
    word: str,
    generate_fn: Callable[[str, float, bool], str],
    affixes: dict[str, Any] | None = None,
    max_retries: int = 2,
    retry_temperature: float = 0.3,
) -> FilterOutcome:
    """Applique la couche de filtrage complète (Règles 1 à 6) avec relance et fallback.

    Args:
        word: Mot arabe à segmenter.
        generate_fn: Fonction ``(word, temperature, do_sample) -> raw_output``.
        affixes: Configuration des affixes autorisés.
        max_retries: Nombre maximal de relances en cas d'échec (défaut 2).
        retry_temperature: Température utilisée lors des relances (défaut 0.3).

    Returns:
        ``FilterOutcome`` contenant la segmentation finale, le statut et l'historique.
    """
    affix_cfg = affixes if affixes is not None else load_affixes()
    attempts: list[AttemptRecord] = []
    initial_failed_rules: list[str] = []

    # Tentative 0 : génération déterministe (greedy)
    raw_0 = generate_fn(word, 0.0, False)
    is_valid_0, _, raisons_0 = validate(word, raw_0, affix_cfg)
    attempts.append(
        AttemptRecord(
            attempt_index=0,
            temperature=0.0,
            do_sample=False,
            raw_output=raw_0,
            is_valid=is_valid_0,
            raisons=raisons_0,
        )
    )

    if is_valid_0:
        parsed_0 = parse_segmentation_json(raw_0)
        assert parsed_0 is not None
        return FilterOutcome(
            mot=word,
            prefixe=parsed_0["prefixe"],
            stem=parsed_0["stem"],
            suffixe=parsed_0["suffixe"],
            status="Valide",
            is_valid=True,
            used_fallback=False,
            raw_output=raw_0,
            failed_rules=[],
            attempts=attempts,
        )

    initial_failed_rules = list(raisons_0)

    # Règle 6 : relancer au maximum max_retries fois avec sampling
    for retry_idx in range(1, max_retries + 1):
        raw_retry = generate_fn(word, retry_temperature, True)
        is_valid_r, _, raisons_r = validate(word, raw_retry, affix_cfg)
        attempts.append(
            AttemptRecord(
                attempt_index=retry_idx,
                temperature=retry_temperature,
                do_sample=True,
                raw_output=raw_retry,
                is_valid=is_valid_r,
                raisons=raisons_r,
            )
        )
        if is_valid_r:
            parsed_r = parse_segmentation_json(raw_retry)
            assert parsed_r is not None
            return FilterOutcome(
                mot=word,
                prefixe=parsed_r["prefixe"],
                stem=parsed_r["stem"],
                suffixe=parsed_r["suffixe"],
                status="Corrigé après relance",
                is_valid=True,
                used_fallback=False,
                raw_output=raw_retry,
                failed_rules=initial_failed_rules,
                attempts=attempts,
            )

    # Dernier recours : fallback à base de règles simples
    p_fb, s_fb, suf_fb = rule_based_segment(word, affix_cfg)
    last_attempt = attempts[-1]
    return FilterOutcome(
        mot=word,
        prefixe=p_fb,
        stem=s_fb,
        suffixe=suf_fb,
        status="Fallback",
        is_valid=False,
        used_fallback=True,
        raw_output=last_attempt.raw_output,
        failed_rules=last_attempt.raisons,
        attempts=attempts,
    )
