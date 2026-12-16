"""Couche de filtrage morphologique et probabiliste à 3 niveaux pour ArStemLLM.

Implémente les trois méthodes complémentaires :
- Niveau C (En amont) : génération contrainte des découpes compatibles du mot
  (préfixe autorisé + stem >= 2 + suffixe autorisé) et scoring par le LLM.
- Niveau A (En aval) : post-validation déterministe en 6 règles (JSON valide,
  reconstruction exacte, lettres arabes, longueur stem >= 2, affixes autorisés,
  relance max 2 fois à T=0.3 puis fallback à base de règles).
- Niveau B (Probabiliste) : calcul du score de confiance à partir des
  log-probabilités des tokens du stem (moyenne et minimum) et rejet/réorientation
  sous un seuil calibré dans ``config/filter.json``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ARABIC_STEM_RE = re.compile(r"^[\u0621-\u064A]+$")
STEM_JSON_VALUE_RE = re.compile(r'"stem"\s*:\s*"([^"]*)"')
DEFAULT_AFFIXES_PATH = Path("config/affixes.json")
DEFAULT_FILTER_CONFIG_PATH = Path("config/filter.json")

# Statuts standardisés de la couche de filtrage
STATUS_VALID = "valide"
STATUS_RETRIED = "relancé"
STATUS_FALLBACK = "fallback"
STATUS_REJECTED_CONFIDENCE = "rejeté_confiance"
STATUS_INVALID = "invalide"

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

DEFAULT_FILTER_SETTINGS: dict[str, Any] = {
    "confidence_threshold": 0.65,
    "min_coverage": 0.90,
    "metric": "confidence_score",
    "max_retries": 2,
    "retry_temperature": 0.3,
    "max_candidates": 20,
    "calibrated_on": "default",
}


@dataclass
class FilterConfig:
    """Configuration activable par niveau pour la couche de filtrage ArStemLLM."""

    upstream: bool = False
    downstream: bool = True
    probabilistic: bool = True
    confidence_threshold: float | None = None
    max_retries: int = 2
    retry_temperature: float = 0.3
    max_candidates: int = 20

    def active_methods(self) -> list[str]:
        """Retourne la liste ordonnée des méthodes activées."""
        methods: list[str] = []
        if self.upstream:
            methods.append("amont")
        if self.downstream:
            methods.append("aval")
        if self.probabilistic:
            methods.append("probabiliste")
        return methods


@dataclass
class GenerationOutput:
    """Sortie brute du LLM accompagnée de ses métriques probabilistes."""

    raw_output: str
    confidence_score: float = 1.0
    stem_mean_prob: float = 1.0
    stem_min_prob: float = 1.0
    candidate_log_likelihood: float | None = None


@dataclass
class AttemptRecord:
    """Trace d'une tentative de génération LLM et de sa validation."""

    attempt_index: int
    temperature: float
    do_sample: bool
    raw_output: str
    is_valid: bool
    raisons: list[str]
    confidence_score: float = 1.0


@dataclass
class FilterOutcome:
    """Résultat complet de la couche de filtrage à 3 niveaux."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str  # "valide" | "relancé" | "fallback" | "rejeté_confiance" | "invalide"
    is_valid: bool
    used_fallback: bool
    raw_output: str
    prediction: dict[str, str] = field(default_factory=dict)
    confidence_score: float = 1.0
    stem_mean_prob: float = 1.0
    stem_min_prob: float = 1.0
    applied_methods: list[str] = field(default_factory=list)
    failed_rules: list[str] = field(default_factory=list)
    rejected_by_confidence: bool = False
    attempts: list[AttemptRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.prediction:
            self.prediction = {
                "prefixe": self.prefixe,
                "stem": self.stem,
                "suffixe": self.suffixe,
            }


def load_affixes(affixes_path: Path | str = DEFAULT_AFFIXES_PATH) -> dict[str, Any]:
    """Charge la configuration des affixes autorisés depuis un fichier JSON."""
    path = Path(affixes_path)
    if not path.exists():
        return dict(FALLBACK_DEFAULT_AFFIXES)

    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)

    data.setdefault("prefixes", [])
    data.setdefault("suffixes", [])
    data.setdefault("prefix_clitics", data["prefixes"])
    data.setdefault("suffix_clitics", data["suffixes"])
    data.setdefault("prefix_freq", {})
    data.setdefault("suffix_freq", {})
    return data


def load_filter_settings(
    filter_path: Path | str = DEFAULT_FILTER_CONFIG_PATH,
) -> dict[str, Any]:
    """Charge les paramètres (dont confidence_threshold) depuis config/filter.json."""
    path = Path(filter_path)
    settings = dict(DEFAULT_FILTER_SETTINGS)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        if isinstance(loaded, dict):
            settings.update(loaded)
    return settings


def save_filter_settings(
    settings: dict[str, Any],
    filter_path: Path | str = DEFAULT_FILTER_CONFIG_PATH,
) -> None:
    """Sauvegarde les paramètres de filtrage dans config/filter.json."""
    path = Path(filter_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(settings, fh, ensure_ascii=False, indent=2)


def parse_segmentation_json(raw_output: str) -> dict[str, str] | None:
    """Parse une sortie brute en JSON de segmentation si le format est exact."""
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
    """Valide la sortie brute du LLM selon les règles 1 à 5."""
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
    candidates.append(("", "", 0))
    candidates.sort(key=lambda item: (-len(item[0]), -item[2], item[0]))
    return candidates


def rule_based_segment(
    word: str,
    affixes: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    """Fallback déterministe à base de règles (retrait des affixes les plus longs)."""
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

            score = (p_len + s_len, p_freq + s_freq)
            if best_score is None or score > best_score:
                best_score = score
                best_seg = (p_canon, stem, s_canon)

    return best_seg


def generate_compatible_candidates(
    word: str,
    affixes: dict[str, Any] | None = None,
    max_candidates: int = 20,
) -> list[dict[str, str]]:
    """Niveau C (En amont) : génère toutes les découpes compatibles du mot.

    Chaque candidat respecte :
    - ``prefixe`` dans les préfixes autorisés (ou vide)
    - ``suffixe`` dans les suffixes autorisés (ou vide)
    - ``prefixe(sans '+') + stem + suffixe(sans '+') == word``
    - ``len(stem) >= 2`` (ou 1 si le mot a moins de 2 lettres)
    """
    affix_cfg = affixes if affixes is not None else load_affixes()
    min_stem_len = 2 if len(word) >= 2 else 1

    primary_prefixes = list(affix_cfg.get("prefixes", []))
    primary_suffixes = list(affix_cfg.get("suffixes", []))
    all_prefixes = [""] + list(
        dict.fromkeys(primary_prefixes + list(affix_cfg.get("prefix_clitics", [])))
    )
    all_suffixes = [""] + list(
        dict.fromkeys(primary_suffixes + list(affix_cfg.get("suffix_clitics", [])))
    )

    primary_p_set = set(primary_prefixes) | {""}
    primary_s_set = set(primary_suffixes) | {""}
    p_freq = affix_cfg.get("prefix_freq", {})
    s_freq = affix_cfg.get("suffix_freq", {})

    matching_p = [
        (p.replace("+", ""), p) for p in all_prefixes if word.startswith(p.replace("+", ""))
    ]
    matching_s = [
        (s.replace("+", ""), s) for s in all_suffixes if word.endswith(s.replace("+", ""))
    ]

    rb_pref, rb_stem, rb_suff = rule_based_segment(word, affix_cfg)
    scored_candidates: list[tuple[tuple[int, int, int], dict[str, str]]] = []
    seen: set[tuple[str, str, str]] = set()

    for p_surf, p_canon in matching_p:
        p_len = len(p_surf)
        for s_surf, s_canon in matching_s:
            s_len = len(s_surf)
            if p_len + s_len >= len(word):
                continue
            stem = word[p_len : len(word) - s_len if s_len > 0 else len(word)]
            if len(stem) < min_stem_len:
                continue
            if not ARABIC_STEM_RE.match(stem):
                continue
            key = (p_canon, stem, s_canon)
            if key in seen:
                continue
            seen.add(key)

            is_identity_or_rb = 1 if (key == ("", word, "") or key == (rb_pref, rb_stem, rb_suff)) else 0
            in_primary = (1 if p_canon in primary_p_set else 0) + (
                1 if s_canon in primary_s_set else 0
            )
            freq_score = int(p_freq.get(p_canon, 1 if p_canon == "" else 0)) + int(
                s_freq.get(s_canon, 1 if s_canon == "" else 0)
            )
            scored_candidates.append(
                (
                    (is_identity_or_rb, in_primary, freq_score),
                    {"prefixe": p_canon, "stem": stem, "suffixe": s_canon},
                )
            )

    if not scored_candidates:
        return [{"prefixe": "", "stem": word, "suffixe": ""}]

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    limited = [cand for _, cand in scored_candidates[: max(1, max_candidates)]]
    return limited


def compute_stem_confidence(
    full_text: str,
    token_spans: list[tuple[int, int]],
    token_logprobs: list[float],
) -> tuple[float, float, float]:
    """Calcule (confidence_score, mean_prob, min_prob) sur les tokens du stem.

    Args:
        full_text: Texte JSON complet généré par le modèle.
        token_spans: Intervalles de caractères ``(start, end)`` de chaque token généré.
        token_logprobs: Log-probabilité de chaque token généré.

    Returns:
        Tuple ``(confidence_score, stem_mean_prob, stem_min_prob)`` dans ``[0, 1]``.
    """
    if not token_logprobs:
        return 0.0, 0.0, 0.0

    selected_probs: list[float] = []
    match = STEM_JSON_VALUE_RE.search(full_text)
    if match and match.group(1):
        stem_start, stem_end = match.start(1), match.end(1)
        for (c_start, c_end), lp in zip(token_spans, token_logprobs):
            if c_end > c_start and c_start < stem_end and c_end > stem_start:
                prob = min(1.0, max(0.0, math.exp(lp)))
                selected_probs.append(prob)

    if not selected_probs:
        selected_probs = [
            min(1.0, max(0.0, math.exp(lp)))
            for (c_start, c_end), lp in zip(token_spans, token_logprobs)
            if c_end > c_start
        ]

    if not selected_probs:
        selected_probs = [min(1.0, max(0.0, math.exp(lp))) for lp in token_logprobs]

    mean_prob = sum(selected_probs) / len(selected_probs)
    min_prob = min(selected_probs)
    confidence_score = 0.5 * mean_prob + 0.5 * min_prob
    return confidence_score, mean_prob, min_prob


def _coerce_generation_output(result: str | GenerationOutput) -> GenerationOutput:
    """Normalise une sortie de génération brute ou structurée en GenerationOutput."""
    if isinstance(result, GenerationOutput):
        return result
    return GenerationOutput(raw_output=str(result))


def apply_filter_pipeline(
    word: str,
    generate_fn: Callable[[str, float, bool], str | GenerationOutput],
    score_candidates_fn: Callable[[str, list[dict[str, str]]], GenerationOutput] | None = None,
    config: FilterConfig | None = None,
    affixes: dict[str, Any] | None = None,
    filter_settings: dict[str, Any] | None = None,
) -> FilterOutcome:
    """Applique la couche de filtrage en 3 niveaux selon ``FilterConfig``.

    Niveaux :
      - ``upstream=True`` : restreint aux découpes compatibles puis score via le LLM.
      - ``downstream=True`` : post-validation morphologique (règles 1-5) + relances + fallback.
      - ``probabilistic=True`` : vérifie ``confidence_score >= threshold``, relance ou rejette.
    """
    cfg = config or FilterConfig()
    affix_cfg = affixes if affixes is not None else load_affixes()
    settings = filter_settings if filter_settings is not None else load_filter_settings()
    threshold = (
        float(cfg.confidence_threshold)
        if cfg.confidence_threshold is not None
        else float(settings.get("confidence_threshold", 0.65))
    )
    applied_methods = cfg.active_methods()
    attempts: list[AttemptRecord] = []

    def _run_attempt(temp: float, do_sample: bool) -> GenerationOutput:
        if cfg.upstream and score_candidates_fn is not None:
            cands = generate_compatible_candidates(
                word,
                affix_cfg,
                max_candidates=cfg.max_candidates,
            )
            return score_candidates_fn(word, cands)
        return _coerce_generation_output(generate_fn(word, temp, do_sample))

    def _evaluate_attempt(gen_out: GenerationOutput) -> tuple[bool, bool, list[str], dict[str, str] | None]:
        morph_ok, _, morph_reasons = validate(word, gen_out.raw_output, affix_cfg)
        parsed = parse_segmentation_json(gen_out.raw_output)
        reasons: list[str] = []
        if cfg.downstream:
            ok_morph = morph_ok
            reasons.extend(morph_reasons)
        else:
            ok_morph = parsed is not None
            if parsed is None:
                reasons.append(
                    "Règle 1 : La sortie doit être un JSON valide avec les clés 'prefixe', 'stem', 'suffixe'."
                )

        ok_prob = True
        if cfg.probabilistic and gen_out.confidence_score < threshold:
            ok_prob = False
            reasons.append(
                f"Seuil probabiliste : confiance {gen_out.confidence_score:.2f} < {threshold:.2f}."
            )
        return ok_morph, ok_prob, reasons, parsed

    # Cas sans aucun filtre actif (LLM seul)
    if not cfg.upstream and not cfg.downstream and not cfg.probabilistic:
        gen_0 = _run_attempt(0.0, False)
        is_valid_0, _, raisons_0 = validate(word, gen_0.raw_output, affix_cfg)
        parsed_0 = parse_segmentation_json(gen_0.raw_output)
        attempts.append(
            AttemptRecord(
                attempt_index=0,
                temperature=0.0,
                do_sample=False,
                raw_output=gen_0.raw_output,
                is_valid=is_valid_0,
                raisons=raisons_0,
                confidence_score=gen_0.confidence_score,
            )
        )
        if parsed_0 is not None:
            return FilterOutcome(
                mot=word,
                prefixe=parsed_0["prefixe"],
                stem=parsed_0["stem"],
                suffixe=parsed_0["suffixe"],
                status=STATUS_VALID if is_valid_0 else STATUS_INVALID,
                is_valid=is_valid_0,
                used_fallback=False,
                raw_output=gen_0.raw_output,
                confidence_score=gen_0.confidence_score,
                stem_mean_prob=gen_0.stem_mean_prob,
                stem_min_prob=gen_0.stem_min_prob,
                applied_methods=applied_methods,
                failed_rules=raisons_0,
                attempts=attempts,
            )
        return FilterOutcome(
            mot=word,
            prefixe="",
            stem=gen_0.raw_output,
            suffixe="",
            status=STATUS_INVALID,
            is_valid=False,
            used_fallback=False,
            raw_output=gen_0.raw_output,
            confidence_score=gen_0.confidence_score,
            stem_mean_prob=gen_0.stem_mean_prob,
            stem_min_prob=gen_0.stem_min_prob,
            applied_methods=applied_methods,
            failed_rules=raisons_0,
            attempts=attempts,
        )

    # Tentative 0 (greedy ou scoring en amont)
    gen_0 = _run_attempt(0.0, False)
    ok_morph_0, ok_prob_0, raisons_0, parsed_0 = _evaluate_attempt(gen_0)
    attempts.append(
        AttemptRecord(
            attempt_index=0,
            temperature=0.0,
            do_sample=False,
            raw_output=gen_0.raw_output,
            is_valid=ok_morph_0 and ok_prob_0,
            raisons=raisons_0,
            confidence_score=gen_0.confidence_score,
        )
    )

    if ok_morph_0 and ok_prob_0 and parsed_0 is not None:
        return FilterOutcome(
            mot=word,
            prefixe=parsed_0["prefixe"],
            stem=parsed_0["stem"],
            suffixe=parsed_0["suffixe"],
            status=STATUS_VALID,
            is_valid=True,
            used_fallback=False,
            raw_output=gen_0.raw_output,
            confidence_score=gen_0.confidence_score,
            stem_mean_prob=gen_0.stem_mean_prob,
            stem_min_prob=gen_0.stem_min_prob,
            applied_methods=applied_methods,
            failed_rules=[],
            attempts=attempts,
        )

    initial_failed_rules = list(raisons_0)
    best_morph_gen: GenerationOutput | None = gen_0 if ok_morph_0 and parsed_0 is not None else None
    best_morph_parsed: dict[str, str] | None = parsed_0 if ok_morph_0 else None
    best_morph_reasons: list[str] = list(raisons_0)

    # Relances avec sampling (uniquement utile si génération non-contrainte en amont)
    n_retries = 0 if (cfg.upstream and score_candidates_fn is not None) else max(0, cfg.max_retries)
    for retry_idx in range(1, n_retries + 1):
        gen_r = _run_attempt(cfg.retry_temperature, True)
        ok_morph_r, ok_prob_r, raisons_r, parsed_r = _evaluate_attempt(gen_r)
        attempts.append(
            AttemptRecord(
                attempt_index=retry_idx,
                temperature=cfg.retry_temperature,
                do_sample=True,
                raw_output=gen_r.raw_output,
                is_valid=ok_morph_r and ok_prob_r,
                raisons=raisons_r,
                confidence_score=gen_r.confidence_score,
            )
        )
        if ok_morph_r and parsed_r is not None:
            if best_morph_gen is None or gen_r.confidence_score > best_morph_gen.confidence_score:
                best_morph_gen = gen_r
                best_morph_parsed = parsed_r
                best_morph_reasons = list(raisons_r)

        if ok_morph_r and ok_prob_r and parsed_r is not None:
            return FilterOutcome(
                mot=word,
                prefixe=parsed_r["prefixe"],
                stem=parsed_r["stem"],
                suffixe=parsed_r["suffixe"],
                status=STATUS_RETRIED,
                is_valid=True,
                used_fallback=False,
                raw_output=gen_r.raw_output,
                confidence_score=gen_r.confidence_score,
                stem_mean_prob=gen_r.stem_mean_prob,
                stem_min_prob=gen_r.stem_min_prob,
                applied_methods=applied_methods,
                failed_rules=initial_failed_rules,
                attempts=attempts,
            )

    # Si une segmentation morphologiquement valide existe mais sous le seuil de confiance
    if best_morph_gen is not None and best_morph_parsed is not None and cfg.probabilistic:
        return FilterOutcome(
            mot=word,
            prefixe=best_morph_parsed["prefixe"],
            stem=best_morph_parsed["stem"],
            suffixe=best_morph_parsed["suffixe"],
            status=STATUS_REJECTED_CONFIDENCE,
            is_valid=True,
            used_fallback=False,
            raw_output=best_morph_gen.raw_output,
            confidence_score=best_morph_gen.confidence_score,
            stem_mean_prob=best_morph_gen.stem_mean_prob,
            stem_min_prob=best_morph_gen.stem_min_prob,
            applied_methods=applied_methods,
            failed_rules=best_morph_reasons,
            rejected_by_confidence=True,
            attempts=attempts,
        )

    # Dernier recours : fallback à base de règles (si filtre aval actif)
    last_attempt = attempts[-1]
    if cfg.downstream:
        p_fb, s_fb, suf_fb = rule_based_segment(word, affix_cfg)
        return FilterOutcome(
            mot=word,
            prefixe=p_fb,
            stem=s_fb,
            suffixe=suf_fb,
            status=STATUS_FALLBACK,
            is_valid=False,
            used_fallback=True,
            raw_output=last_attempt.raw_output,
            confidence_score=last_attempt.confidence_score,
            stem_mean_prob=last_attempt.confidence_score,
            stem_min_prob=last_attempt.confidence_score,
            applied_methods=applied_methods,
            failed_rules=last_attempt.raisons,
            attempts=attempts,
        )

    # Sinon (aval désactivé et JSON invalide)
    return FilterOutcome(
        mot=word,
        prefixe="",
        stem=last_attempt.raw_output,
        suffixe="",
        status=STATUS_REJECTED_CONFIDENCE if cfg.probabilistic else STATUS_INVALID,
        is_valid=False,
        used_fallback=False,
        raw_output=last_attempt.raw_output,
        confidence_score=last_attempt.confidence_score,
        stem_mean_prob=last_attempt.confidence_score,
        stem_min_prob=last_attempt.confidence_score,
        applied_methods=applied_methods,
        failed_rules=last_attempt.raisons,
        rejected_by_confidence=cfg.probabilistic,
        attempts=attempts,
    )


def filter_and_retry(
    word: str,
    generate_fn: Callable[[str, float, bool], str | GenerationOutput],
    affixes: dict[str, Any] | None = None,
    max_retries: int = 2,
    retry_temperature: float = 0.3,
) -> FilterOutcome:
    """Point d'entrée rétrocompatible pour le filtrage en aval seul."""
    return apply_filter_pipeline(
        word=word,
        generate_fn=generate_fn,
        config=FilterConfig(
            upstream=False,
            downstream=True,
            probabilistic=False,
            max_retries=max_retries,
            retry_temperature=retry_temperature,
        ),
        affixes=affixes,
    )
