"""Module d'inférence ArStemLLM : chargement du modèle, génération, scoring et filtrage.

Supporte :
- Le modèle Qwen/Qwen2.5-1.5B-Instruct avec adaptateur LoRA (QLoRA 4 bits sur GPU
  CUDA, bf16 si compute capability >= 8 sinon fp16, ou float32 sur CPU).
- La couche de filtrage en 3 niveaux via ``FilterConfig(upstream, downstream, probabilistic)`` :
  - En amont (candidats compatibles + scoring par log-vraisemblance)
  - En aval (6 règles morphologiques + relances + fallback)
  - Probabiliste (score de confiance sur les tokens du stem via compute_transition_scores)
- Un mode démo légère sans GPU (``use_mock=True`` / ``--use_cpu``) pour tester tout
  le pipeline sans GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Permet l'exécution directe via `python src/inference.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (
    AttemptRecord,
    DEFAULT_AFFIXES_PATH,
    DEFAULT_FILTER_CONFIG_PATH,
    FilterConfig,
    GenerationOutput,
    apply_filter_pipeline,
    compute_stem_confidence,
    load_affixes,
    load_filter_settings,
    rule_based_segment,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Tu es un stemmer arabe. Donne la segmentation du mot sous forme JSON."
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = Path("outputs/arstemllm-lora")

_PUNCT_STRIP_RE = re.compile(
    r"^[\s\.,;:!?؟،؛«»\"'()\[\]{}]+|[\s\.,;:!?؟،؛«»\"'()\[\]{}]+$"
)


@dataclass
class SegmentationResult:
    """Résultat complet de la segmentation d'un mot avec traçabilité du filtrage."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str
    raw_output: str
    is_valid: bool
    used_fallback: bool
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


def discover_lora_adapters(outputs_dir: Path | str = Path("outputs")) -> list[Path]:
    """Détecte les adaptateurs LoRA disponibles (contenant adapter_config.json)."""
    root = Path(outputs_dir)
    adapters: list[Path] = []
    if root.exists() and root.is_dir():
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and (entry / "adapter_config.json").exists():
                adapters.append(entry)
    return adapters


def tokenize_arabic_words(text: str) -> list[str]:
    """Découpe un texte ou une phrase en mots nettoyés de la ponctuation."""
    words: list[str] = []
    for raw_tok in text.strip().split():
        cleaned = _PUNCT_STRIP_RE.sub("", raw_tok)
        if cleaned:
            words.append(cleaned)
    return words


class MockStemmerLLM:
    """Simulateur léger de LLM stemmer pour tests et démo sans GPU."""

    def __init__(self, affixes: dict[str, Any]) -> None:
        self.affixes = affixes
        self._call_counter: dict[str, int] = {}

    @staticmethod
    def _word_hash(word: str) -> int:
        return int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:8], 16)

    def generate_with_scores(
        self,
        word: str,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> GenerationOutput:
        """Génère une sortie JSON simulée et un score de confiance réaliste."""
        if not do_sample:
            self._call_counter[word] = 0
        else:
            self._call_counter[word] = self._call_counter.get(word, 0) + 1

        attempt_idx = self._call_counter.get(word, 0)
        digest = self._word_hash(word)
        bucket = digest % 25
        base_conf = 0.84 + (digest % 13) * 0.01  # [0.84, 0.96]

        pref, stem, suff = rule_based_segment(word, self.affixes)

        iconic_examples = {
            "ولينصرن": ("و+ل", "ينصر", "ن", 0.96),
            "التايوانية": ("ال", "تايواني", "ة", 0.94),
            "شراكة": ("", "شراكة", "", 0.95),
            "للطاقة": ("لل", "طاقة", "", 0.93),
            "فنهى": ("ف", "نهى", "", 0.91),
            "تزيد": ("", "تزيد", "", 0.92),
        }
        if word in iconic_examples:
            p_ex, s_ex, suf_ex, conf = iconic_examples[word]
            raw = json.dumps(
                {"prefixe": p_ex, "stem": s_ex, "suffixe": suf_ex},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(
                raw_output=raw,
                confidence_score=conf,
                stem_mean_prob=min(0.99, conf + 0.02),
                stem_min_prob=max(0.0, conf - 0.04),
            )

        # bucket == 1 : JSON invalide à la tentative 0, corrigé à la relance 1
        if bucket == 1 and attempt_idx == 0:
            return GenerationOutput(
                raw_output=f"prefixe={pref}, stem={stem}, suffixe={suff}",
                confidence_score=0.25,
                stem_mean_prob=0.30,
                stem_min_prob=0.20,
            )

        # bucket == 2 : Erreur de reconstruction à la tentative 0, corrigée à la relance 1
        if bucket == 2 and attempt_idx == 0 and len(stem) >= 2:
            corrupted_stem = stem[:-1]
            raw = json.dumps(
                {"prefixe": pref, "stem": corrupted_stem, "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(
                raw_output=raw,
                confidence_score=0.35,
                stem_mean_prob=0.40,
                stem_min_prob=0.30,
            )

        # bucket == 3 : Affixe non autorisé sur toutes les tentatives -> Fallback
        if bucket == 3:
            raw = json.dumps(
                {"prefixe": "xyz", "stem": stem, "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(
                raw_output=raw,
                confidence_score=0.28,
                stem_mean_prob=0.34,
                stem_min_prob=0.22,
            )

        # bucket == 4 : Sur-stemming avec confiance faible -> rejeté_confiance possible
        if bucket == 4 and len(stem) >= 4 and suff == "":
            raw = json.dumps(
                {"prefixe": pref, "stem": stem[:-1], "suffixe": stem[-1]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(
                raw_output=raw,
                confidence_score=0.41,
                stem_mean_prob=0.48,
                stem_min_prob=0.34,
            )

        # bucket == 5 : Prédiction ambiguë à confiance modérée/faible
        if bucket == 5:
            raw = json.dumps(
                {"prefixe": pref, "stem": stem, "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(
                raw_output=raw,
                confidence_score=0.53,
                stem_mean_prob=0.58,
                stem_min_prob=0.48,
            )

        raw = json.dumps(
            {"prefixe": pref, "stem": stem, "suffixe": suff},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return GenerationOutput(
            raw_output=raw,
            confidence_score=round(base_conf, 4),
            stem_mean_prob=round(min(0.99, base_conf + 0.03), 4),
            stem_min_prob=round(max(0.0, base_conf - 0.05), 4),
        )

    def generate(self, word: str, temperature: float = 0.0, do_sample: bool = False) -> str:
        """Compatibilité avec l'interface texte simple."""
        return self.generate_with_scores(word, temperature=temperature, do_sample=do_sample).raw_output

    def score_candidates(
        self,
        word: str,
        candidates: list[dict[str, str]],
    ) -> GenerationOutput:
        """Simule le scoring en amont (log-vraisemblance) sur les candidats compatibles."""
        if not candidates:
            raw = json.dumps(
                {"prefixe": "", "stem": word, "suffixe": ""},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return GenerationOutput(raw_output=raw, confidence_score=0.5, stem_mean_prob=0.5, stem_min_prob=0.5)

        iconic_examples = {
            "ولينصرن": ("و+ل", "ينصر", "ن"),
            "التايوانية": ("ال", "تايواني", "ة"),
            "شراكة": ("", "شراكة", ""),
            "للطاقة": ("لل", "طاقة", ""),
            "فنهى": ("ف", "نهى", ""),
            "تزيد": ("", "تزيد", ""),
        }
        rb = rule_based_segment(word, self.affixes)
        target = iconic_examples.get(word, rb)

        best_cand = candidates[0]
        for cand in candidates:
            if (cand["prefixe"], cand["stem"], cand["suffixe"]) == target:
                best_cand = cand
                break

        digest = self._word_hash(word)
        bucket = digest % 25
        conf = 0.56 if bucket in (4, 5) else round(0.87 + (digest % 11) * 0.01, 4)
        raw = json.dumps(best_cand, ensure_ascii=False, separators=(",", ":"))
        return GenerationOutput(
            raw_output=raw,
            confidence_score=conf,
            stem_mean_prob=min(0.99, conf + 0.02),
            stem_min_prob=max(0.0, conf - 0.04),
            candidate_log_likelihood=-1.25 if bucket not in (4, 5) else -4.8,
        )


class ArStemEngine:
    """Moteur d'inférence ArStemLLM combinant Qwen2.5 + LoRA et la couche de filtrage 3 niveaux."""

    def __init__(
        self,
        model_name: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | str | None = DEFAULT_ADAPTER_DIR,
        affixes_path: Path | str = DEFAULT_AFFIXES_PATH,
        filter_config_path: Path | str = DEFAULT_FILTER_CONFIG_PATH,
        use_cpu: bool = False,
        use_mock: bool = False,
    ) -> None:
        self.model_name = model_name
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.affixes_path = Path(affixes_path)
        self.filter_config_path = Path(filter_config_path)
        self.affixes = load_affixes(self.affixes_path)
        self.filter_settings = load_filter_settings(self.filter_config_path)
        self.use_cpu = use_cpu
        self.use_mock = use_mock

        self.adapter_loaded = False
        self.warning_message: str | None = None
        self.tokenizer: Any = None
        self.model: Any = None
        self.mock_llm: MockStemmerLLM | None = None

        self._initialize_backend()

    def _initialize_backend(self) -> None:
        """Initialise soit le mode démo mock, soit le modèle HuggingFace + LoRA."""
        adapter_exists = (
            self.adapter_dir is not None
            and self.adapter_dir.exists()
            and (self.adapter_dir / "adapter_config.json").exists()
        )

        if self.use_mock:
            self.mock_llm = MockStemmerLLM(self.affixes)
            self.adapter_loaded = adapter_exists
            if not adapter_exists:
                self.warning_message = (
                    f"Adaptateur LoRA introuvable dans '{self.adapter_dir}'. "
                    "Mode démo légère actif (simulation du modèle sans GPU)."
                )
            logger.info("Moteur ArStemLLM initialisé en mode démo légère (mock CPU).")
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = torch.cuda.is_available() and not self.use_cpu
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}

        if has_cuda:
            major, _minor = torch.cuda.get_device_capability(0)
            compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                model_kwargs["device_map"] = "auto"
            except Exception as exc:
                logger.warning("bitsandbytes indisponible (%s), chargement standard.", exc)
                model_kwargs["torch_dtype"] = compute_dtype
                model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        tokenizer_source = (
            str(self.adapter_dir)
            if adapter_exists
            and self.adapter_dir is not None
            and (self.adapter_dir / "tokenizer_config.json").exists()
            else self.model_name
        )
        logger.info("Chargement du tokenizer depuis %s...", tokenizer_source)
        tokenizer: Any = AutoTokenizer.from_pretrained(
            tokenizer_source, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        self.tokenizer = tokenizer

        logger.info("Chargement du modèle de base %s...", self.model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **model_kwargs
        )

        if adapter_exists and self.adapter_dir is not None:
            try:
                from peft import PeftModel  # type: ignore[import-not-found]

                logger.info("Chargement de l'adaptateur LoRA depuis %s...", self.adapter_dir)
                self.model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
                self.adapter_loaded = True
            except Exception as exc:
                self.model = base_model
                self.adapter_loaded = False
                self.warning_message = (
                    f"Impossible de charger l'adaptateur LoRA ({exc}). "
                    "Utilisation du modèle de base."
                )
                logger.warning(self.warning_message)
        else:
            self.model = base_model
            self.adapter_loaded = False
            self.warning_message = (
                f"Adaptateur LoRA introuvable dans '{self.adapter_dir}'. "
                "Utilisation du modèle de base sans fine-tuning."
            )
            logger.warning(self.warning_message)

        if not has_cuda:
            self.model.to("cpu")
        self.model.eval()

    def _build_prompt(self, word: str) -> str:
        """Construit le prompt chat Qwen pour un mot donné."""
        assert self.tokenizer is not None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": word},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_with_scores(
        self,
        word: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        max_new_tokens: int = 64,
    ) -> GenerationOutput:
        """Génère la sortie JSON et calcule le score de confiance probabiliste sur le stem."""
        if self.mock_llm is not None:
            return self.mock_llm.generate_with_scores(
                word, temperature=temperature, do_sample=do_sample
            )

        assert self.model is not None and self.tokenizer is not None
        prompt = self._build_prompt(word)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if do_sample and temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        gen_ids = outputs.sequences[0][prompt_len:]
        full_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Calcul des log-probabilités par token via compute_transition_scores
        token_logprobs: list[float] = []
        if outputs.scores:
            try:
                trans_scores = self.model.compute_transition_scores(
                    outputs.sequences,
                    outputs.scores,
                    normalize_logits=True,
                )
                raw_scores = trans_scores[0].tolist()
                token_logprobs = [
                    float(lp) if math.isfinite(float(lp)) else -20.0
                    for lp in raw_scores[: len(gen_ids)]
                ]
            except Exception as exc:
                logger.debug("Fallback calcul transition_scores (%s).", exc)

        # Aligner chaque token généré avec son intervalle de caractères dans full_text
        raw_decoded_full = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        leading_ws = len(raw_decoded_full) - len(raw_decoded_full.lstrip())
        token_spans: list[tuple[int, int]] = []
        prev_len = 0
        for idx in range(len(gen_ids)):
            cum_text = self.tokenizer.decode(gen_ids[: idx + 1], skip_special_tokens=True)
            curr_len = len(cum_text)
            c_start = max(0, prev_len - leading_ws)
            c_end = max(c_start, curr_len - leading_ws)
            token_spans.append((c_start, min(c_end, len(full_text))))
            prev_len = curr_len

        conf, mean_p, min_p = compute_stem_confidence(
            full_text=full_text,
            token_spans=token_spans,
            token_logprobs=token_logprobs,
        )
        return GenerationOutput(
            raw_output=full_text,
            confidence_score=conf,
            stem_mean_prob=mean_p,
            stem_min_prob=min_p,
        )

    def generate_raw(
        self,
        word: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        max_new_tokens: int = 64,
    ) -> str:
        """Génère uniquement la chaîne JSON brute du modèle."""
        return self.generate_with_scores(
            word,
            temperature=temperature,
            do_sample=do_sample,
            max_new_tokens=max_new_tokens,
        ).raw_output

    def score_candidates(
        self,
        word: str,
        candidates: list[dict[str, str]],
    ) -> GenerationOutput:
        """Niveau C (En amont) : score chaque candidat compatible par log-vraisemblance."""
        if self.mock_llm is not None:
            return self.mock_llm.score_candidates(word, candidates)

        assert self.model is not None and self.tokenizer is not None
        if not candidates:
            return self.generate_with_scores(word, temperature=0.0, do_sample=False)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": word},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        prompt_len = len(prompt_ids)

        cand_jsons: list[str] = []
        cand_token_lists: list[list[int]] = []
        for cand in candidates:
            c_json = json.dumps(cand, ensure_ascii=False, separators=(",", ":"))
            cand_jsons.append(c_json)
            full_text = self.tokenizer.apply_chat_template(
                messages + [{"role": "assistant", "content": c_json}],
                tokenize=False,
                add_generation_prompt=False,
            )
            full_ids = self.tokenizer(full_text, add_special_tokens=False)["input_ids"]
            cand_token_lists.append(full_ids)

        pad_id = int(self.tokenizer.pad_token_id)
        max_len = max(len(seq) for seq in cand_token_lists)
        batch_ids: list[list[int]] = []
        batch_mask: list[list[int]] = []
        for seq in cand_token_lists:
            pad_len = max_len - len(seq)
            batch_ids.append(seq + [pad_id] * pad_len)
            batch_mask.append([1] * len(seq) + [0] * pad_len)

        input_tensor = torch.tensor(batch_ids, dtype=torch.long, device=self.model.device)
        mask_tensor = torch.tensor(batch_mask, dtype=torch.long, device=self.model.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_tensor, attention_mask=mask_tensor).logits

        # Log-probabilités décalées : logit t prédit token t+1
        shift_logits = logits[:, :-1, :].float()
        shift_labels = input_tensor[:, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_lps = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

        best_idx = 0
        best_ll = float("-inf")
        all_cand_lps: list[list[float]] = []

        for idx, seq in enumerate(cand_token_lists):
            # Tokens assistant : de prompt_len à len(seq) - 1 (dans shift_labels : prompt_len - 1 .. len(seq) - 2)
            start_pos = max(0, prompt_len - 1)
            end_pos = max(start_pos, len(seq) - 1)
            resp_lps = token_lps[idx, start_pos:end_pos].tolist()
            all_cand_lps.append(resp_lps)
            total_ll = sum(resp_lps)
            if total_ll > best_ll:
                best_ll = total_ll
                best_idx = idx

        best_json = cand_jsons[best_idx]
        best_full_ids = cand_token_lists[best_idx]
        best_resp_ids = best_full_ids[prompt_len:]
        best_resp_lps = all_cand_lps[best_idx]

        # Aligner les tokens de la réponse JSON du candidat retenu
        spans: list[tuple[int, int]] = []
        prev_len = 0
        for tok_idx in range(len(best_resp_ids)):
            cum = self.tokenizer.decode(best_resp_ids[: tok_idx + 1], skip_special_tokens=True)
            curr_len = len(cum)
            spans.append((min(prev_len, len(best_json)), min(curr_len, len(best_json))))
            prev_len = curr_len

        conf, mean_p, min_p = compute_stem_confidence(
            full_text=best_json,
            token_spans=spans,
            token_logprobs=best_resp_lps[: len(spans)],
        )
        return GenerationOutput(
            raw_output=best_json,
            confidence_score=conf,
            stem_mean_prob=mean_p,
            stem_min_prob=min_p,
            candidate_log_likelihood=best_ll,
        )

    def segment_word(
        self,
        word: str,
        filter_config: FilterConfig | None = None,
        use_filter: bool = True,
        max_retries: int = 2,
        temperature: float = 0.3,
    ) -> SegmentationResult:
        """Segmente un mot arabe selon la configuration de filtrage en 3 niveaux."""
        if filter_config is None:
            if use_filter:
                cfg = FilterConfig(
                    upstream=False,
                    downstream=True,
                    probabilistic=True,
                    max_retries=max_retries,
                    retry_temperature=temperature,
                )
            else:
                cfg = FilterConfig(upstream=False, downstream=False, probabilistic=False)
        else:
            cfg = filter_config

        outcome = apply_filter_pipeline(
            word=word,
            generate_fn=lambda w, temp, samp: self.generate_with_scores(
                w, temperature=temp, do_sample=samp
            ),
            score_candidates_fn=lambda w, cands: self.score_candidates(w, cands),
            config=cfg,
            affixes=self.affixes,
            filter_settings=self.filter_settings,
        )
        return SegmentationResult(
            mot=outcome.mot,
            prefixe=outcome.prefixe,
            stem=outcome.stem,
            suffixe=outcome.suffixe,
            prediction=outcome.prediction,
            status=outcome.status,
            raw_output=outcome.raw_output,
            is_valid=outcome.is_valid,
            used_fallback=outcome.used_fallback,
            confidence_score=outcome.confidence_score,
            stem_mean_prob=outcome.stem_mean_prob,
            stem_min_prob=outcome.stem_min_prob,
            applied_methods=outcome.applied_methods,
            failed_rules=outcome.failed_rules,
            rejected_by_confidence=outcome.rejected_by_confidence,
            attempts=outcome.attempts,
        )

    def segment_text(
        self,
        text: str,
        filter_config: FilterConfig | None = None,
        use_filter: bool = True,
        max_retries: int = 2,
        temperature: float = 0.3,
    ) -> list[SegmentationResult]:
        """Segmente tous les mots d'une phrase séparément."""
        words = tokenize_arabic_words(text)
        return [
            self.segment_word(
                word,
                filter_config=filter_config,
                use_filter=use_filter,
                max_retries=max_retries,
                temperature=temperature,
            )
            for word in words
        ]


def baseline_segment_word(
    word: str,
    affixes_path: Path | str = DEFAULT_AFFIXES_PATH,
) -> tuple[str, str, str]:
    """Point d'entrée utilitaire pour la baseline déterministe à base de règles."""
    affixes = load_affixes(affixes_path)
    return rule_based_segment(word, affixes)


def parse_args() -> argparse.Namespace:
    """Analyse les arguments CLI pour l'inférence en ligne de commande."""
    parser = argparse.ArgumentParser(description="Inférence ArStemLLM.")
    parser.add_argument(
        "--text",
        type=str,
        default="ولينصرن التايوانية شراكة",
        help="Mot ou phrase arabe à segmenter.",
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
        "--upstream",
        action="store_true",
        help="Active le filtre en amont (génération contrainte de candidats).",
    )
    parser.add_argument(
        "--no_downstream",
        action="store_true",
        help="Désactive le filtre en aval.",
    )
    parser.add_argument(
        "--no_probabilistic",
        action="store_true",
        help="Désactive le filtre probabiliste.",
    )
    parser.add_argument(
        "--no_filter",
        action="store_true",
        help="Désactive tous les filtres.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Surcharge du seuil de confiance probabiliste.",
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Active le mode démo légère sans GPU (mock du modèle).",
    )
    parser.add_argument(
        "--real_cpu",
        action="store_true",
        help="Force le chargement des poids réels sur CPU (lent).",
    )
    return parser.parse_args()


def main() -> None:
    """Exécute l'inférence CLI sur un mot ou une phrase."""
    args = parse_args()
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

    if args.no_filter:
        cfg = FilterConfig(upstream=False, downstream=False, probabilistic=False)
    else:
        cfg = FilterConfig(
            upstream=args.upstream,
            downstream=not args.no_downstream,
            probabilistic=not args.no_probabilistic,
            confidence_threshold=args.threshold,
        )

    results = engine.segment_text(args.text, filter_config=cfg)
    for res in results:
        print(
            json.dumps(
                {
                    "mot": res.mot,
                    "prediction": res.prediction,
                    "status": res.status,
                    "confidence_score": round(res.confidence_score, 4),
                    "applied_methods": res.applied_methods,
                    "failed_rules": res.failed_rules,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
