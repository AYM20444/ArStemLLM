"""Module d'inférence ArStemLLM / JidhAI : chargement du modèle, génération et filtrage.

Supporte :
- Le modèle réel Qwen/Qwen2.5-1.5B-Instruct avec adaptateur LoRA (QLoRA 4 bits sur GPU
  CUDA ou float32/float16 sur CPU).
- Un mode démo légère sans GPU (``use_mock=True`` / ``--use_cpu``) simulant un LLM
  fine-tuné afin de tester le pipeline de filtrage et l'interface Streamlit sans GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

# Permet l'exécution directe via `python src/inference.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (
    AttemptRecord,
    DEFAULT_AFFIXES_PATH,
    filter_and_retry,
    load_affixes,
    parse_segmentation_json,
    rule_based_segment,
    validate,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = "Tu es un stemmer arabe. Donne la segmentation du mot sous forme JSON."
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_DIR = Path("outputs/jidhai-lora")

_PUNCT_STRIP_RE = re.compile(r"^[\s\.,;:!?؟،؛«»\"'()\[\]{}]+|[\s\.,;:!?؟،؛«»\"'()\[\]{}]+$")


@dataclass
class SegmentationResult:
    """Résultat complet de la segmentation d'un mot."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str
    raw_output: str
    is_valid: bool
    used_fallback: bool
    failed_rules: list[str] = field(default_factory=list)
    attempts: list[AttemptRecord] = field(default_factory=list)


def tokenize_arabic_words(text: str) -> list[str]:
    """Découpe un texte ou une phrase en mots nettoyés de la ponctuation."""
    words: list[str] = []
    for raw_tok in text.strip().split():
        cleaned = _PUNCT_STRIP_RE.sub("", raw_tok)
        if cleaned:
            words.append(cleaned)
    return words


class MockStemmerLLM:
    """Simulateur léger de LLM stemmer pour tests et démo sans GPU.

    Produit des segmentations JSON réalistes tout en simulant de manière
    déterministe quelques erreurs typiques de LLM (JSON malformé, erreur de
    reconstruction, affixe non autorisé) pour démontrer le rôle de la couche
    de filtrage (relance à temperature=0.3 et fallback à base de règles).
    """

    def __init__(self, affixes: dict[str, Any]) -> None:
        self.affixes = affixes
        self._call_counter: dict[str, int] = {}

    def generate(self, word: str, temperature: float = 0.0, do_sample: bool = False) -> str:
        """Génère une sortie JSON simulée pour un mot arabe."""
        if not do_sample:
            self._call_counter[word] = 0
        else:
            self._call_counter[word] = self._call_counter.get(word, 0) + 1

        attempt_idx = self._call_counter.get(word, 0)
        digest = int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:8], 16)
        bucket = digest % 25

        pref, stem, suff = rule_based_segment(word, self.affixes)

        # Conserver des exemples emblématiques propres
        iconic_examples = {
            "ولينصرن": ("و+ل", "ينصر", "ن"),
            "التايوانية": ("ال", "تايواني", "ة"),
            "شراكة": ("", "شراكة", ""),
            "للطاقة": ("لل", "طاقة", ""),
            "فنهى": ("ف", "نهى", ""),
            "تزيد": ("", "تزيد", ""),
        }
        if word in iconic_examples:
            p_ex, s_ex, suf_ex = iconic_examples[word]
            return json.dumps(
                {"prefixe": p_ex, "stem": s_ex, "suffixe": suf_ex},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # Simuler des erreurs réalistes sur un petit pourcentage de mots :
        # bucket == 1 : JSON invalide à la tentative 0, corrigé à la relance 1
        if bucket == 1 and attempt_idx == 0:
            return f"prefixe={pref}, stem={stem}, suffixe={suff}"

        # bucket == 2 : Erreur de reconstruction à la tentative 0, corrigée à la relance 1
        if bucket == 2 and attempt_idx == 0 and len(stem) >= 2:
            corrupted_stem = stem[:-1]
            return json.dumps(
                {"prefixe": pref, "stem": corrupted_stem, "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # bucket == 3 : Affixe inventé ou caractères non-arabes sur toutes les tentatives -> Fallback
        if bucket == 3:
            return json.dumps(
                {"prefixe": "xyz", "stem": stem, "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # bucket == 4 : Sur-stemming léger (valide si len>=2 mais différent du gold)
        if bucket == 4 and len(stem) >= 4 and suff == "":
            return json.dumps(
                {"prefixe": pref, "stem": stem[:-1], "suffixe": stem[-1]},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        return json.dumps(
            {"prefixe": pref, "stem": stem, "suffixe": suff},
            ensure_ascii=False,
            separators=(",", ":"),
        )


class ArStemEngine:
    """Moteur d'inférence ArStemLLM combinant Qwen2.5 + LoRA et la couche de filtrage."""

    def __init__(
        self,
        model_name: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | str = DEFAULT_ADAPTER_DIR,
        affixes_path: Path | str = DEFAULT_AFFIXES_PATH,
        use_cpu: bool = False,
        use_mock: bool = False,
    ) -> None:
        self.model_name = model_name
        self.adapter_dir = Path(adapter_dir)
        self.affixes_path = Path(affixes_path)
        self.affixes = load_affixes(self.affixes_path)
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
            self.adapter_dir.exists()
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
            try:
                from transformers import BitsAndBytesConfig

                compute_dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                )
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                model_kwargs["device_map"] = "auto"
            except Exception as exc:
                logger.warning("bitsandbytes indisponible (%s), chargement FP16.", exc)
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        tokenizer_source = (
            str(self.adapter_dir)
            if adapter_exists and (self.adapter_dir / "tokenizer_config.json").exists()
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

        if adapter_exists:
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

    def generate_raw(
        self,
        word: str,
        temperature: float = 0.0,
        do_sample: bool = False,
        max_new_tokens: int = 64,
    ) -> str:
        """Génère la sortie JSON brute du modèle pour un mot donné."""
        if self.mock_llm is not None:
            return self.mock_llm.generate(
                word, temperature=temperature, do_sample=do_sample
            )

        assert self.model is not None and self.tokenizer is not None
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": word},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample and temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def segment_word(
        self,
        word: str,
        use_filter: bool = True,
        max_retries: int = 2,
        temperature: float = 0.3,
    ) -> SegmentationResult:
        """Segmente un mot arabe avec ou sans la couche de filtrage.

        Args:
            word: Mot arabe à analyser.
            use_filter: Active la couche de filtrage (Règles 1–6).
            max_retries: Nombre max de relances si le filtre échoue.
            temperature: Température lors des relances.

        Returns:
            ``SegmentationResult`` prêt pour l'affichage ou l'évaluation.
        """
        if not use_filter:
            raw = self.generate_raw(word, temperature=0.0, do_sample=False)
            is_valid, _, raisons = validate(word, raw, self.affixes)
            parsed = parse_segmentation_json(raw)
            if parsed is not None:
                return SegmentationResult(
                    mot=word,
                    prefixe=parsed["prefixe"],
                    stem=parsed["stem"],
                    suffixe=parsed["suffixe"],
                    status="Sans filtre (valide)" if is_valid else "Sans filtre (invalide)",
                    raw_output=raw,
                    is_valid=is_valid,
                    used_fallback=False,
                    failed_rules=raisons,
                )
            return SegmentationResult(
                mot=word,
                prefixe="",
                stem=raw,
                suffixe="",
                status="Sans filtre (JSON invalide)",
                raw_output=raw,
                is_valid=False,
                used_fallback=False,
                failed_rules=raisons,
            )

        outcome = filter_and_retry(
            word=word,
            generate_fn=lambda w, temp, samp: self.generate_raw(
                w, temperature=temp, do_sample=samp
            ),
            affixes=self.affixes,
            max_retries=max_retries,
            retry_temperature=temperature,
        )
        return SegmentationResult(
            mot=outcome.mot,
            prefixe=outcome.prefixe,
            stem=outcome.stem,
            suffixe=outcome.suffixe,
            status=outcome.status,
            raw_output=outcome.raw_output,
            is_valid=outcome.is_valid,
            used_fallback=outcome.used_fallback,
            failed_rules=outcome.failed_rules,
            attempts=outcome.attempts,
        )

    def segment_text(
        self,
        text: str,
        use_filter: bool = True,
        max_retries: int = 2,
        temperature: float = 0.3,
    ) -> list[SegmentationResult]:
        """Segmente tous les mots d'une phrase séparément."""
        words = tokenize_arabic_words(text)
        return [
            self.segment_word(
                word,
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
    parser = argparse.ArgumentParser(description="Inférence ArStemLLM / JidhAI.")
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
        "--no_filter",
        action="store_true",
        help="Désactive la couche de filtrage.",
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
        use_cpu=args.use_cpu or args.real_cpu,
        use_mock=args.use_cpu and not args.real_cpu,
    )
    if engine.warning_message:
        logger.warning(engine.warning_message)

    results = engine.segment_text(args.text, use_filter=not args.no_filter)
    for res in results:
        print(
            json.dumps(
                {
                    "mot": res.mot,
                    "prefixe": res.prefixe,
                    "stem": res.stem,
                    "suffixe": res.suffixe,
                    "status": res.status,
                    "failed_rules": res.failed_rules,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
