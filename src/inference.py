"""Module d'inférence ArStemLLM : chargement du modèle, génération et validation par vocabulaire.

Supporte :
- Le modèle Qwen/Qwen2.5-1.5B-Instruct avec adaptateur LoRA (QLoRA 4 bits sur GPU
  CUDA, bf16 si compute capability >= 8 sinon fp16, ou float32 sur CPU).
- La génération unitaire ou par lots (batch generation).
- Le chargement du vocabulaire ``config/vocab_stems.txt`` au démarrage et la
  validation en aval via ``validate(word, prediction, vocab)``.
- Un mode démo légère sans GPU (``use_mock=True`` / ``--use_cpu``) pour tester le
  pipeline sans GPU.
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
    DEFAULT_AFFIXES_PATH,
    DEFAULT_VOCAB_PATH,
    REASON_RECONSTRUCTION,
    STATUS_INVALID,
    STATUS_VALID,
    load_affixes,
    load_vocab,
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
DEFAULT_ADAPTER_DIR = Path("outputs/arstemllm-lora")

_PUNCT_STRIP_RE = re.compile(
    r"^[\s\.,;:!?؟،؛«»\"'()\[\]{}]+|[\s\.,;:!?؟،؛«»\"'()\[\]{}]+$"
)


@dataclass
class SegmentationResult:
    """Résultat de la segmentation d'un mot avec statut et raison éventuelle."""

    mot: str
    prefixe: str
    stem: str
    suffixe: str
    status: str  # "valide" | "fallback" | "invalide"
    reason: str  # "" | "reconstruction" | "hors_vocabulaire"
    raw_output: str
    is_valid: bool
    used_fallback: bool
    prediction: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Construit automatiquement le dictionnaire ``prediction`` s'il est vide."""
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

    def __init__(self, affixes: dict[str, Any], vocab: set[str]) -> None:
        """Initialise le simulateur avec les affixes et le vocabulaire de référence."""
        self.affixes = affixes
        self.vocab = vocab

    @staticmethod
    def _word_hash(word: str) -> int:
        """Calcule un hash déterministe pour simuler différents cas de validation."""
        return int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:8], 16)

    def generate(self, word: str) -> str:
        """Génère une sortie JSON brute simulée pour un mot arabe."""
        # Exemples emblématiques utilisés dans les démonstrations de l'interface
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

        # Pour les autres mots, on simule des erreurs réalistes selon le hash du mot
        # afin de pouvoir tester les deux branches de fallback sur CPU sans GPU.
        pref, stem, suff = rule_based_segment(word, self.affixes)
        bucket = self._word_hash(word) % 25

        # bucket == 1 : JSON invalide -> déclenche fallback "reconstruction"
        if bucket == 1:
            return f"prefixe={pref}, stem={stem}, suffixe={suff}"

        # bucket == 2 : erreur de reconstruction -> déclenche fallback "reconstruction"
        if bucket == 2 and len(stem) >= 2:
            return json.dumps(
                {"prefixe": pref, "stem": stem[:-1], "suffixe": suff},
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # bucket == 3 : reconstruction OK mais stem hors vocabulaire -> "hors_vocabulaire"
        if bucket == 3 and len(word) >= 4:
            oov_stem = word[1:]
            if oov_stem not in self.vocab:
                return json.dumps(
                    {"prefixe": word[:1], "stem": oov_stem, "suffixe": ""},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )

        return json.dumps(
            {"prefixe": pref, "stem": stem, "suffixe": suff},
            ensure_ascii=False,
            separators=(",", ":"),
        )


class ArStemEngine:
    """Moteur d'inférence ArStemLLM avec génération Qwen2.5 + LoRA et filtre vocabulaire."""

    def __init__(
        self,
        model_name: str = DEFAULT_BASE_MODEL,
        adapter_dir: Path | str | None = DEFAULT_ADAPTER_DIR,
        affixes_path: Path | str = DEFAULT_AFFIXES_PATH,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        use_cpu: bool = False,
        use_mock: bool = False,
    ) -> None:
        """Charge les ressources (affixes, vocabulaire) et initialise le modèle LLM."""
        self.model_name = model_name
        self.adapter_dir = Path(adapter_dir) if adapter_dir else None
        self.affixes_path = Path(affixes_path)
        self.vocab_path = Path(vocab_path)
        self.affixes = load_affixes(self.affixes_path)
        self.vocab = load_vocab(self.vocab_path)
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
        # Vérifie la présence de l'adaptateur LoRA (adapter_config.json + poids)
        adapter_exists = (
            self.adapter_dir is not None
            and self.adapter_dir.exists()
            and (self.adapter_dir / "adapter_config.json").exists()
        )

        # Cas 1 : Mode démo légère CPU (simulateur déterministe, aucun poids téléchargé)
        if self.use_mock:
            self.mock_llm = MockStemmerLLM(self.affixes, self.vocab)
            self.adapter_loaded = adapter_exists
            if not adapter_exists:
                self.warning_message = (
                    f"Adaptateur LoRA introuvable dans '{self.adapter_dir}'. "
                    "Mode démo légère actif (simulation du modèle sans GPU)."
                )
            logger.info(
                "Moteur ArStemLLM initialisé en mode démo légère (vocabulaire : %d stems).",
                len(self.vocab),
            )
            return

        # Cas 2 : Chargement réel de Qwen2.5-1.5B-Instruct (+ adaptateur LoRA PEFT)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = torch.cuda.is_available() and not self.use_cpu
        model_kwargs: dict[str, Any] = {"trust_remote_code": True}

        if has_cuda:
            # Sélection automatique de la précision selon l'architecture GPU :
            # Ampere/Ada (compute capability >= 8, ex. RTX 4060) -> bfloat16 ; sinon float16.
            major, _minor = torch.cuda.get_device_capability(0)
            compute_dtype = torch.bfloat16 if major >= 8 else torch.float16
            try:
                from transformers import BitsAndBytesConfig

                # Quantification QLoRA 4 bits NF4 pour tenir confortablement dans 8 Go de VRAM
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
            # Sur CPU, float32 reste le format le plus compatible
            model_kwargs["torch_dtype"] = torch.float32

        # On privilégie le tokenizer sauvegardé avec l'adaptateur LoRA s'il existe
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

        # Attache l'adaptateur LoRA fine-tuné par-dessus le modèle de base gelé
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

        # Désactive les paramètres de sampling hérités (temperature/top_p/top_k)
        # afin d'éviter les avertissements lors du décodage glouton (do_sample=False).
        if hasattr(self.model, "generation_config") and self.model.generation_config is not None:
            self.model.generation_config.do_sample = False
            self.model.generation_config.temperature = None
            self.model.generation_config.top_p = None
            self.model.generation_config.top_k = None

        logger.info("Vocabulaire chargé : %d stems distincts.", len(self.vocab))

    def _build_prompt(self, word: str) -> str:
        """Construit le prompt chat Qwen pour un mot donné."""
        assert self.tokenizer is not None
        # Construction du prompt au format chat Qwen2.5 (identique à celui utilisé en entraînement)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": word},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_raw(self, word: str, max_new_tokens: int = 64) -> str:
        """Génère la sortie JSON brute du LLM pour un seul mot."""
        return self.generate_batch([word], batch_size=1, max_new_tokens=max_new_tokens)[0]

    def generate_batch(
        self,
        words: list[str],
        batch_size: int = 24,
        max_new_tokens: int = 64,
    ) -> list[str]:
        """Génère les sorties brutes du LLM par lots (batch generation)."""
        if not words:
            return []

        if self.mock_llm is not None:
            return [self.mock_llm.generate(w) for w in words]

        assert self.model is not None and self.tokenizer is not None
        eff_batch_size = max(1, batch_size)
        raw_outputs: list[str] = []

        # Pour un modèle décodeur causal (auto-régressif), le padding en génération
        # par lots doit être placé à GAUCHE afin que la génération commence au même
        # indice (prompt_len) pour tous les mots du lot.
        orig_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        try:
            for start in range(0, len(words), eff_batch_size):
                batch_words = words[start : start + eff_batch_size]
                prompts = [self._build_prompt(w) for w in batch_words]
                inputs = self.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                ).to(self.model.device)
                prompt_len = int(inputs["input_ids"].shape[1])

                # Décodage glouton déterministe (do_sample=False) sans calcul de gradient
                with torch.no_grad():
                    sequences = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                # Ne décoder que les nouveaux tokens générés après le prompt
                gen_tokens = sequences[:, prompt_len:]
                decoded = self.tokenizer.batch_decode(
                    gen_tokens, skip_special_tokens=True
                )
                raw_outputs.extend(text.strip() for text in decoded)
        finally:
            self.tokenizer.padding_side = orig_padding_side

        return raw_outputs

    def apply_prediction(
        self,
        word: str,
        raw_output: str,
        use_filter: bool = True,
    ) -> SegmentationResult:
        """Applique ou non le filtre vocabulaire sur une sortie brute du LLM."""
        # Mode filtré (configuration 3) : validation en aval (reconstruction + vocabulaire)
        # et bascule sur le segmenteur à règles en cas d'échec.
        if use_filter:
            res = validate(word, raw_output, self.vocab, affixes=self.affixes)
            return SegmentationResult(
                mot=word,
                prefixe=res.prefixe,
                stem=res.stem,
                suffixe=res.suffixe,
                status=res.status,
                reason=res.reason,
                raw_output=raw_output,
                is_valid=res.is_valid,
                used_fallback=res.used_fallback,
            )

        # Mode sans filtre (configuration 2 : LLM seul) : on conserve la sortie brute
        # du modèle telle quelle, même si la reconstruction ou le JSON échoue.
        parsed = parse_segmentation_json(raw_output)
        if parsed is not None:
            reconstructed = (
                parsed["prefixe"].replace("+", "")
                + parsed["stem"]
                + parsed["suffixe"].replace("+", "")
            )
            is_ok = reconstructed == word
            return SegmentationResult(
                mot=word,
                prefixe=parsed["prefixe"],
                stem=parsed["stem"],
                suffixe=parsed["suffixe"],
                status=STATUS_VALID if is_ok else STATUS_INVALID,
                reason="" if is_ok else REASON_RECONSTRUCTION,
                raw_output=raw_output,
                is_valid=is_ok,
                used_fallback=False,
            )

        return SegmentationResult(
            mot=word,
            prefixe="",
            stem=raw_output,
            suffixe="",
            status=STATUS_INVALID,
            reason=REASON_RECONSTRUCTION,
            raw_output=raw_output,
            is_valid=False,
            used_fallback=False,
        )

    def segment_word(self, word: str, use_filter: bool = True) -> SegmentationResult:
        """Segmente un mot arabe avec ou sans le filtre vocabulaire en aval."""
        raw_output = self.generate_raw(word)
        return self.apply_prediction(word, raw_output, use_filter=use_filter)

    def segment_text(
        self,
        text: str,
        use_filter: bool = True,
        batch_size: int = 24,
    ) -> list[SegmentationResult]:
        """Segmente tous les mots d'un texte par lots."""
        words = tokenize_arabic_words(text)
        if not words:
            return []
        raw_outputs = self.generate_batch(words, batch_size=batch_size)
        return [
            self.apply_prediction(word, raw_out, use_filter=use_filter)
            for word, raw_out in zip(words, raw_outputs)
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
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Chemin vers config/vocab_stems.txt.",
    )
    parser.add_argument(
        "--no_filter",
        action="store_true",
        help="Désactive le filtre vocabulaire en aval.",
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
        vocab_path=args.vocab,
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
                    "prediction": res.prediction,
                    "status": res.status,
                    "reason": res.reason,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
