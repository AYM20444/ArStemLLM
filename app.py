"""Interface Web Streamlit pour ArStemLLM / JidhAI.

Style minimaliste inspiré d'Antigravity (thème sombre, cartes #161B22, accent
dégradé bleu/violet, texte arabe RTL en Cairo / Noto Naskh Arabic).
Permet d'analyser un mot ou une phrase arabe mot par mot, de comparer avec et
sans la couche de filtrage, d'inspecter les règles échouées et de consulter
les résultats d'évaluation.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

# Garantir l'import de `src.*` quelle que soit la façon de lancer Streamlit
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.inference import (  # noqa: E402
    ArStemEngine,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BASE_MODEL,
    SegmentationResult,
)

st.set_page_config(
    page_title="JidhAI — Stemmer Arabe LLM",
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

    .jidhai-hero {
        text-align: center;
        padding: 1.2rem 0 1.6rem 0;
    }

    .jidhai-title {
        font-size: 2.85rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        background: linear-gradient(135deg, #38BDF8 0%, #818CF8 50%, #A855F7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }

    .jidhai-subtitle {
        color: #94A3B8;
        font-size: 1.02rem;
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

    .status-retried {
        background-color: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.38);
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

    .rules-box {
        margin-top: 0.85rem;
        padding: 0.65rem 0.85rem;
        border-radius: 8px;
        background-color: rgba(244, 63, 94, 0.08);
        border: 1px solid rgba(244, 63, 94, 0.28);
        color: #FDA4AF;
        font-size: 0.84rem;
        line-height: 1.45;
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
def load_stemmer_engine(adapter_dir: str, use_mock: bool) -> ArStemEngine:
    """Charge et met en cache le moteur d'inférence ArStemLLM."""
    return ArStemEngine(
        model_name=DEFAULT_BASE_MODEL,
        adapter_dir=adapter_dir,
        use_cpu=use_mock or not torch.cuda.is_available(),
        use_mock=use_mock,
    )


@st.cache_data(ttl=60)
def load_evaluation_results(csv_path: Path) -> pd.DataFrame | None:
    """Charge les métriques sauvegardées dans outputs/results.csv."""
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def _status_badge_class_and_icon(status: str) -> tuple[str, str]:
    """Associe classe CSS et icône textuelle au statut de filtrage."""
    if status == "Valide":
        return "status-valid", "✓"
    if status == "Corrigé après relance":
        return "status-retried", "↻"
    if status == "Fallback":
        return "status-fallback", "!"
    return "status-unfiltered", "•"


def render_word_card(res: SegmentationResult, show_raw: bool) -> None:
    """Affiche la carte HTML stylisée pour un mot segmenté."""
    status_cls, status_icon = _status_badge_class_and_icon(res.status)

    prefix_disp = html.escape(res.prefixe) if res.prefixe else "—"
    stem_disp = html.escape(res.stem) if res.stem else "—"
    suffix_disp = html.escape(res.suffixe) if res.suffixe else "—"

    prefix_empty_cls = "" if res.prefixe else " badge-empty"
    suffix_empty_cls = "" if res.suffixe else " badge-empty"

    rules_html = ""
    if res.failed_rules:
        items = "".join(
            f"<li>{html.escape(rule)}</li>" for rule in res.failed_rules
        )
        rules_html = (
            "<div class='rules-box'>"
            "<strong>Règles échouées :</strong>"
            f"<ul style='margin:0.35rem 0 0 1.1rem; padding:0;'>{items}</ul>"
            "</div>"
        )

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
                <span>{html.escape(res.status)}</span>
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
        {rules_html}
        {raw_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# --- Initialisation de la session ---
cli_use_cpu = "--use_cpu" in sys.argv
default_demo_mode = cli_use_cpu or not torch.cuda.is_available()
st.session_state.setdefault(
    "arabic_input",
    "ولينصرن التايوانية شراكة",
)

# --- Barre latérale ---
with st.sidebar:
    st.subheader("Configuration", icon=":material/tune:")
    adapter_path = st.text_input(
        "Chemin de l'adaptateur LoRA",
        value=str(DEFAULT_ADAPTER_DIR),
        key="adapter_path_input",
    )
    use_demo_mode = st.toggle(
        "Mode démo légère (sans GPU)",
        value=default_demo_mode,
        key="demo_mode_toggle",
        help="Active un simulateur léger pour tester l'interface sur CPU sans télécharger Qwen2.5-1.5B.",
    )

    st.subheader("Paramètres du filtre", icon=":material/filter_alt:")
    max_retries = st.slider(
        "Nombre max de relances",
        min_value=0,
        max_value=5,
        value=2,
        key="max_retries_slider",
    )
    retry_temperature = st.slider(
        "Température de relance",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        key="retry_temp_slider",
    )

    st.caption("Modèle cible : Qwen/Qwen2.5-1.5B-Instruct (QLoRA)")

# --- Chargement du moteur (caché) ---
engine = load_stemmer_engine(adapter_path, use_demo_mode)

# --- En-tête Antigravity ---
st.markdown(
    """
    <div class="jidhai-hero">
        <h1 class="jidhai-title">JidhAI</h1>
        <p class="jidhai-subtitle">Stemmer arabe basé sur un LLM avec couche de filtrage</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if engine.warning_message:
    st.warning(engine.warning_message, icon=":material/warning:")

tab_analyze, tab_eval = st.tabs(
    [":material/psychology: Analyse", ":material/bar_chart: Évaluation"]
)

with tab_analyze:
    # Exemples rapides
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
        disable_filter = st.toggle(
            "Désactiver le filtrage",
            value=False,
            key="toggle_no_filter",
        )
        analyze_clicked = st.button(
            "Analyser",
            type="primary",
            icon=":material/play_arrow:",
            key="analyze_btn",
        )

    # Lancer automatiquement sur le texte courant au clic ou au premier affichage
    if analyze_clicked or user_text.strip():
        results = engine.segment_text(
            user_text,
            use_filter=not disable_filter,
            max_retries=max_retries,
            temperature=retry_temperature,
        )
        if not results:
            st.info("Saisissez au moins un mot arabe puis cliquez sur Analyser.")
        else:
            st.caption(f"{len(results)} mot(s) analysé(s)")
            for res in results:
                render_word_card(res, show_raw=show_raw_output)

with tab_eval:
    results_csv = Path("outputs/results.csv")
    comparison_png = Path("outputs/comparison.png")

    eval_df = load_evaluation_results(results_csv)
    if eval_df is None or eval_df.empty:
        st.info(
            "Aucun résultat d'évaluation trouvé dans `outputs/results.csv`. "
            "Exécutez `python src/evaluate.py --use_cpu` (ou sur GPU) pour générer les métriques."
        )
    else:
        st.subheader("Métriques comparatives", icon=":material/analytics:")

        # Mettre en avant les KPIs du système (c) LLM + filtrage
        filtered_row = eval_df[eval_df["systeme"].str.contains("filtrage", case=False)]
        kpi_row = filtered_row.iloc[0] if not filtered_row.empty else eval_df.iloc[-1]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Accuracy stem",
            f"{kpi_row['accuracy_stem']:.1f}%",
            border=True,
            height="stretch",
        )
        col2.metric(
            "Segmentation exacte",
            f"{kpi_row['accuracy_segmentation']:.1f}%",
            border=True,
            height="stretch",
        )
        col3.metric(
            "Sorties invalides",
            f"{kpi_row['taux_invalides']:.1f}%",
            border=True,
            height="stretch",
        )
        col4.metric(
            "Taux de fallback",
            f"{kpi_row['taux_fallback']:.1f}%",
            border=True,
            height="stretch",
        )

        st.dataframe(
            eval_df,
            alt="Tableau comparatif des métriques entre baseline à règles, LLM sans filtre et LLM avec filtrage",
            hide_index=True,
            column_config={
                "systeme": st.column_config.TextColumn("Système"),
                "n_samples": st.column_config.NumberColumn("Échantillons", format="%d"),
                "accuracy_stem": st.column_config.NumberColumn("Accuracy stem", format="%.2f%%"),
                "accuracy_segmentation": st.column_config.NumberColumn("Segmentation exacte", format="%.2f%%"),
                "taux_invalides": st.column_config.NumberColumn("Taux invalides", format="%.2f%%"),
                "taux_fallback": st.column_config.NumberColumn("Taux fallback", format="%.2f%%"),
                "sur_stemming": st.column_config.NumberColumn("Sur-stemming", format="%.2f%%"),
                "sous_stemming": st.column_config.NumberColumn("Sous-stemming", format="%.2f%%"),
            },
        )

    if comparison_png.exists():
        st.subheader("Graphique comparatif", icon=":material/bar_chart:")
        st.image(
            str(comparison_png),
            alt="Graphique en barres comparant baseline à règles, LLM sans filtre et LLM avec filtrage sur 6 métriques",
            width="stretch",
        )
