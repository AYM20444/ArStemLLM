"""Interface Web Streamlit pour ArStemLLM.

Style minimaliste sombre (cartes #161B22, accent dégradé bleu/violet, texte
arabe RTL en Cairo / Noto Naskh Arabic). Permet d'activer ou désactiver le
filtre vocabulaire en aval, d'inspecter la segmentation (préfixe, stem, suffixe),
le statut (valide ou fallback) et sa raison, ainsi que l'onglet Évaluation.
"""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

# Chemin racine du projet ajouté au PYTHONPATH pour permettre `streamlit run app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (  # noqa: E402
    REASON_OUT_OF_VOCAB,
    REASON_RECONSTRUCTION,
    STATUS_FALLBACK,
    STATUS_INVALID,
    STATUS_VALID,
)
from src.inference import (  # noqa: E402
    ArStemEngine,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BASE_MODEL,
    SegmentationResult,
    discover_lora_adapters,
)

st.set_page_config(
    page_title="ArStemLLM — Stemmer Arabe LLM",
    page_icon=":material/neurology:",
    layout="centered",
)

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cairo:wght@500;700;800&family=Inter:wght@400;500;600;700&family=Noto+Naskh+Arabic:wght@500;700&display=swap" rel="stylesheet">
<style>
    .stApp {
        background-color: #0B0F17;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .arstem-hero {
        text-align: center;
        padding: 1.2rem 0 1.6rem 0;
    }

    .arstem-title {
        font-size: 2.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #A855F7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }

    .arstem-subtitle {
        color: #94A3B8;
        font-size: 1.0rem;
        margin-top: 0.45rem;
        font-weight: 400;
    }

    .word-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    .word-card:hover {
        border-color: #6366F1;
        box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.22);
    }

    .word-card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        flex-wrap: wrap;
        margin-bottom: 0.9rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid #21262D;
    }

    .arabic-word {
        font-family: 'Cairo', 'Noto Naskh Arabic', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        direction: rtl;
        unicode-bidi: isolate;
        line-height: 1.3;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        letter-spacing: 0.01em;
    }

    .status-valid {
        background-color: rgba(34, 197, 94, 0.14);
        color: #4ADE80;
        border: 1px solid rgba(74, 222, 128, 0.35);
    }

    .status-fallback {
        background-color: rgba(244, 63, 94, 0.14);
        color: #FB7185;
        border: 1px solid rgba(251, 113, 133, 0.38);
    }

    .status-unfiltered {
        background-color: rgba(148, 163, 184, 0.14);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }

    .morpheme-row {
        display: flex;
        flex-direction: row;
        flex-wrap: wrap;
        gap: 0.75rem;
        align-items: stretch;
        direction: rtl;
    }

    .morpheme-badge {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        min-width: 88px;
        padding: 0.55rem 0.95rem;
        border-radius: 10px;
        direction: rtl;
    }

    .morpheme-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.2rem;
        direction: ltr;
    }

    .morpheme-value {
        font-family: 'Cairo', 'Noto Naskh Arabic', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        line-height: 1.35;
    }

    .badge-prefix {
        background-color: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #BAE6FD;
    }
    .badge-prefix .morpheme-label { color: #38BDF8; }

    .badge-stem {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.32), rgba(168, 85, 247, 0.28));
        border: 1.5px solid #818CF8;
        color: #FFFFFF;
        box-shadow: 0 0 18px rgba(129, 140, 248, 0.18);
    }
    .badge-stem .morpheme-label { color: #C7D2FE; font-weight: 700; }

    .badge-suffix {
        background-color: rgba(168, 85, 247, 0.11);
        border: 1px solid rgba(192, 132, 252, 0.35);
        color: #F3E8FF;
    }
    .badge-suffix .morpheme-label { color: #C084FC; }

    .badge-empty {
        opacity: 0.55;
        border-style: dashed;
    }

    .reason-box {
        margin-top: 0.85rem;
        padding: 0.6rem 0.85rem;
        border-radius: 8px;
        background-color: rgba(244, 63, 94, 0.08);
        border: 1px solid rgba(244, 63, 94, 0.28);
        color: #FDA4AF;
        font-size: 0.84rem;
        line-height: 1.45;
    }

    .reason-box-ok {
        margin-top: 0.85rem;
        padding: 0.55rem 0.85rem;
        border-radius: 8px;
        background-color: rgba(34, 197, 94, 0.07);
        border: 1px solid rgba(74, 222, 128, 0.25);
        color: #86EFAC;
        font-size: 0.82rem;
        line-height: 1.4;
    }

    .raw-box {
        margin-top: 0.75rem;
        padding: 0.6rem 0.85rem;
        border-radius: 8px;
        background-color: #0D1117;
        border: 1px solid #21262D;
        color: #94A3B8;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.82rem;
        word-break: break-word;
        direction: ltr;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement du modèle ArStemLLM...")
def load_stemmer_engine(adapter_dir: str | None, use_mock: bool) -> ArStemEngine:
    """Charge et met en cache le moteur d'inférence ArStemLLM."""
    # cache_resource conserve le modèle et le vocabulaire en mémoire entre les interactions
    # Streamlit afin d'éviter un rechargement GPU/CPU à chaque clic utilisateur.
    return ArStemEngine(
        model_name=DEFAULT_BASE_MODEL,
        adapter_dir=adapter_dir,
        use_cpu=use_mock or not torch.cuda.is_available(),
        use_mock=use_mock,
    )


@st.cache_data(ttl=30)
def load_csv_cached(csv_path: Path, mtime: float = 0.0) -> pd.DataFrame | None:
    """Charge un fichier CSV si disponible (invalidé automatiquement si le fichier change)."""
    _ = mtime
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path, encoding="utf-8-sig")


@st.cache_data(ttl=30)
def load_image_b64_cached(img_path: Path, mtime: float = 0.0) -> str | None:
    """Encode une image PNG en base64 pour un affichage fiable sans dépendre de /media/."""
    _ = mtime
    if not img_path.exists():
        return None
    return base64.b64encode(img_path.read_bytes()).decode("ascii")


def render_png_image(img_path: Path, alt_text: str) -> None:
    """Affiche une image PNG encodée en base64 dans un conteneur stylisé."""
    if not img_path.exists():
        return
    # Encodage inline en base64 (data URI) pour garantir l'affichage dans tous les navigateurs
    # sans dépendre du cache média temporaire (/media/...) de Streamlit.
    b64 = load_image_b64_cached(img_path, img_path.stat().st_mtime)
    if not b64:
        return
    st.markdown(
        f"""
        <div style="margin: 0.4rem 0 1.2rem 0; border: 1px solid #30363D; border-radius: 12px; overflow: hidden; background-color: #0E1117;">
            <img src="data:image/png;base64,{b64}" alt="{html.escape(alt_text)}" style="display: block; width: 100%; height: auto;" />
        </div>
        """,
        unsafe_allow_html=True,
    )


def _status_badge_class_and_icon(status: str) -> tuple[str, str, str]:
    """Associe classe CSS, icône et libellé au statut."""
    normalized = status.lower()
    if normalized == STATUS_VALID:
        return "status-valid", "✓", STATUS_VALID
    if normalized in (STATUS_FALLBACK, STATUS_INVALID):
        return "status-fallback", "!", normalized
    return "status-unfiltered", "•", status


def _format_reason_text(reason: str, status: str) -> str:
    """Produit une explication lisible de la raison du statut."""
    if reason == REASON_RECONSTRUCTION:
        return "Raison : <code>reconstruction</code> (préfixe + stem + suffixe ≠ mot)."
    if reason == REASON_OUT_OF_VOCAB:
        return "Raison : <code>hors_vocabulaire</code> (stem absent de <code>config/vocab_stems.txt</code>)."
    if status == STATUS_VALID:
        return "Raison : aucune — reconstruction exacte et stem présent dans le vocabulaire."
    return f"Raison : <code>{html.escape(reason)}</code>"


def render_word_card(res: SegmentationResult, use_filter: bool, show_raw: bool) -> None:
    """Affiche la carte HTML stylisée pour un mot segmenté."""
    status_cls, status_icon, status_label = _status_badge_class_and_icon(res.status)

    # Échappement HTML des chaînes arabes pour un rendu sûr dans st.markdown
    prefix_disp = html.escape(res.prefixe) if res.prefixe else "—"
    stem_disp = html.escape(res.stem) if res.stem else "—"
    suffix_disp = html.escape(res.suffixe) if res.suffixe else "—"

    prefix_empty_cls = "" if res.prefixe else " badge-empty"
    suffix_empty_cls = "" if res.suffixe else " badge-empty"

    # Affiche la raison du fallback (ou confirmation de validation si filtre actif)
    if res.reason:
        reason_html = (
            "<div class='reason-box'>"
            f"{_format_reason_text(res.reason, res.status)}"
            "</div>"
        )
    elif use_filter:
        reason_html = (
            "<div class='reason-box-ok'>"
            f"{_format_reason_text('', res.status)}"
            "</div>"
        )
    else:
        reason_html = ""

    raw_html = ""
    if show_raw:
        raw_html = (
            "<div class='raw-box'>"
            f"<strong>Sortie brute LLM :</strong> {html.escape(res.raw_output)}"
            "</div>"
        )

    card_html = f"""
    <div class="word-card">
        <div class="word-card-header">
            <span class="arabic-word" lang="ar" dir="rtl">{html.escape(res.mot)}</span>
            <span class="status-pill {status_cls}">
                <span>{status_icon}</span>
                <span>{html.escape(status_label)}</span>
            </span>
        </div>
        <div class="morpheme-row">
            <div class="morpheme-badge badge-prefix{prefix_empty_cls}">
                <span class="morpheme-label">Préfixe</span>
                <span class="morpheme-value" lang="ar" dir="rtl">{prefix_disp}</span>
            </div>
            <div class="morpheme-badge badge-stem">
                <span class="morpheme-label">Stem</span>
                <span class="morpheme-value" lang="ar" dir="rtl">{stem_disp}</span>
            </div>
            <div class="morpheme-badge badge-suffix{suffix_empty_cls}">
                <span class="morpheme-label">Suffixe</span>
                <span class="morpheme-value" lang="ar" dir="rtl">{suffix_disp}</span>
            </div>
        </div>
        {reason_html}
        {raw_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# --- Initialisation de la session ---
# Active automatiquement le mode démo CPU si --use_cpu est passé ou sans GPU CUDA.
cli_use_cpu = "--use_cpu" in sys.argv
default_demo_mode = cli_use_cpu or not torch.cuda.is_available()

st.session_state.setdefault("arabic_input", "ولينصرن التايوانية شراكة")

# --- Barre latérale : choix du modèle LoRA et du filtre vocabulaire ---
with st.sidebar:
    st.subheader("Modèle & Adaptateur LoRA")
    # Découvre automatiquement les adaptateurs LoRA disponibles dans outputs/
    discovered = [p.as_posix() for p in discover_lora_adapters(_PROJECT_ROOT / "outputs")]
    adapter_options: list[str] = []
    for candidate in [DEFAULT_ADAPTER_DIR.as_posix(), *discovered]:
        if candidate not in adapter_options:
            adapter_options.append(candidate)
    adapter_options.append("Modèle de base (sans LoRA)")
    adapter_options.append("Chemin personnalisé...")

    selected_adapter_opt = st.selectbox(
        "Adaptateur LoRA",
        options=adapter_options,
        index=0,
        key="adapter_selector",
    )
    if selected_adapter_opt == "Chemin personnalisé...":
        adapter_path: str | None = st.text_input(
            "Chemin personnalisé de l'adaptateur",
            value=DEFAULT_ADAPTER_DIR.as_posix(),
            key="adapter_custom_path",
        )
    elif selected_adapter_opt == "Modèle de base (sans LoRA)":
        adapter_path = None
    else:
        adapter_path = selected_adapter_opt

    use_demo_mode = st.toggle(
        "Mode démo légère (sans GPU)",
        value=default_demo_mode,
        key="demo_mode_toggle",
        help="Active un simulateur léger pour tester l'interface sur CPU sans charger Qwen2.5-1.5B.",
    )

    # Unique interrupteur du filtre en aval : vérifie reconstruction + vocabulaire
    st.subheader("Validation en aval")
    use_vocab_filter = st.toggle(
        "Filtre vocabulaire",
        value=True,
        key="toggle_vocab_filter",
        help="Vérifie la reconstruction exacte et la présence du stem dans config/vocab_stems.txt, sinon applique le fallback à base de règles.",
    )

# --- Chargement du moteur (caché) ---
engine = load_stemmer_engine(adapter_path, use_demo_mode)

with st.sidebar:
    st.caption(f"Vocabulaire : {len(engine.vocab):,} stems".replace(",", " "))
    st.caption(f"Base : {DEFAULT_BASE_MODEL}")

# --- En-tête ArStemLLM ---
st.markdown(
    """
    <div class="arstem-hero">
        <h1 class="arstem-title">ArStemLLM</h1>
        <p class="arstem-subtitle">Stemmer arabe Qwen2.5-1.5B-Instruct (LoRA) avec filtre vocabulaire en aval</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if engine.warning_message:
    st.warning(engine.warning_message, icon=":material/warning:")

# --- Onglets principaux : Analyse interactive et Tableau d'évaluation ---
tab_analyze, tab_eval = st.tabs(
    [":material/psychology: Analyse", ":material/bar_chart: Évaluation"]
)

with tab_analyze:
    # Exemples pré-remplis pour tester rapidement les cas emblématiques du rapport
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Exemples rapides :")
        if st.button("ولينصرن التايوانية شراكة", key="ex_1"):
            st.session_state["arabic_input"] = "ولينصرن التايوانية شراكة"
        if st.button("للطاقة فنهى تزيد", key="ex_2"):
            st.session_state["arabic_input"] = "للطاقة فنهى تزيد"

    user_text = st.text_area(
        "Mot ou phrase en arabe",
        key="arabic_input",
        height=96,
        placeholder="Entrez un mot ou une phrase arabe (ex : ولينصرن التايوانية شراكة)...",
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        show_raw_output = st.toggle(
            "Afficher la sortie brute du LLM",
            value=False,
            key="toggle_raw",
        )
        analyze_clicked = st.button(
            "Analyser",
            type="primary",
            icon=":material/play_arrow:",
            key="analyze_btn",
        )

    # Segmentation par lots du texte saisi puis rendu en cartes RTL (préfixe | stem | suffixe)
    if analyze_clicked or user_text.strip():
        results = engine.segment_text(user_text, use_filter=use_vocab_filter)
        if not results:
            st.info("Saisissez au moins un mot arabe puis cliquez sur Analyser.")
        else:
            st.caption(f"{len(results)} mot(s) analysé(s)")
            for res in results:
                render_word_card(
                    res,
                    use_filter=use_vocab_filter,
                    show_raw=show_raw_output,
                )

with tab_eval:
    # Lecture des artefacts générés par src/evaluate.py et src/train.py
    outputs_dir = _PROJECT_ROOT / "outputs"
    results_csv = outputs_dir / "results.csv"
    errors_csv = outputs_dir / "errors_sample.csv"
    comparison_png = outputs_dir / "comparison.png"
    loss_curve_png = outputs_dir / "loss_curve.png"

    eval_df = load_csv_cached(
        results_csv, results_csv.stat().st_mtime if results_csv.exists() else 0.0
    )
    if eval_df is None or eval_df.empty:
        st.info(
            "Aucun résultat d'évaluation trouvé dans `outputs/results.csv`. "
            "Exécutez `python src/evaluate.py --use_cpu` (ou sur GPU) pour générer les métriques."
        )
    else:
        st.subheader("Métriques comparatives (3 configurations)")

        kpi_row = eval_df.iloc[-1]
        col1, col2, col3, col4 = st.columns(4)
        ci_help = None
        if "ic95_inf" in eval_df.columns and "ic95_sup" in eval_df.columns:
            ci_help = f"IC 95 % Wilson : [{kpi_row['ic95_inf']:.2f}%, {kpi_row['ic95_sup']:.2f}%]"
        col1.metric(
            "Accuracy stem",
            f"{kpi_row['accuracy_stem']:.1f}%",
            help=ci_help,
            border=True,
            height="stretch",
        )
        col2.metric(
            "Segmentation exacte",
            f"{kpi_row['accuracy_segmentation']:.1f}%",
            border=True,
            height="stretch",
        )
        cov_val = kpi_row["couverture"] if "couverture" in eval_df.columns else 100.0
        col3.metric(
            "Couverture",
            f"{cov_val:.1f}%",
            border=True,
            height="stretch",
        )
        col4.metric(
            "Taux de fallback",
            f"{kpi_row['taux_fallback']:.1f}%",
            border=True,
            height="stretch",
        )

        col_cfg: dict[str, object] = {
            "systeme": st.column_config.TextColumn("Configuration"),
            "n_samples": st.column_config.NumberColumn("Échantillons", format="%d"),
            "accuracy_stem": st.column_config.NumberColumn("Accuracy stem", format="%.2f%%"),
            "ic95_inf": st.column_config.NumberColumn("IC 95% inf", format="%.2f%%"),
            "ic95_sup": st.column_config.NumberColumn("IC 95% sup", format="%.2f%%"),
            "accuracy_segmentation": st.column_config.NumberColumn("Segmentation exacte", format="%.2f%%"),
            "taux_invalides": st.column_config.NumberColumn("Invalides", format="%.2f%%"),
            "taux_fallback": st.column_config.NumberColumn("Fallback", format="%.2f%%"),
            "couverture": st.column_config.NumberColumn("Couverture", format="%.2f%%"),
            "sur_stemming": st.column_config.NumberColumn("Sur-stemming", format="%.2f%%"),
            "sous_stemming": st.column_config.NumberColumn("Sous-stemming", format="%.2f%%"),
            "temps_moyen_ms": st.column_config.NumberColumn("Temps / mot", format="%.3f ms"),
        }
        active_col_cfg = {k: v for k, v in col_cfg.items() if k in eval_df.columns}
        st.dataframe(
            eval_df,
            hide_index=True,
            column_config=active_col_cfg,
        )

    if comparison_png.exists():
        st.subheader("Comparaison des 3 configurations")
        render_png_image(comparison_png, "Comparaison des 3 configurations ArStemLLM")

    if loss_curve_png.exists():
        st.subheader("Courbe d'entraînement (Train / Validation)")
        render_png_image(loss_curve_png, "Courbe d'entraînement Train vs Validation")

    errors_df = load_csv_cached(
        errors_csv, errors_csv.stat().st_mtime if errors_csv.exists() else 0.0
    )
    if errors_df is not None and not errors_df.empty:
        with st.expander(f"Échantillon d'erreurs ({len(errors_df)} exemples)", expanded=False):
            st.dataframe(errors_df, hide_index=True)
