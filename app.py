"""Interface Web Streamlit pour ArStemLLM.

Style minimaliste sombre (cartes #161B22, accent dégradé bleu/violet, texte
arabe RTL en Cairo / Noto Naskh Arabic). Permet de configurer les 3 niveaux de
filtrage (amont, aval, probabiliste), le seuil de confiance et l'adaptateur LoRA,
d'inspecter les prédictions et de consulter les courbes et métriques d'évaluation.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.filter_layer import (  # noqa: E402
    DEFAULT_FILTER_CONFIG_PATH,
    FilterConfig,
    STATUS_FALLBACK,
    STATUS_INVALID,
    STATUS_REJECTED_CONFIDENCE,
    STATUS_RETRIED,
    STATUS_VALID,
    load_filter_settings,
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

    .status-retried {
        background-color: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.38);
    }

    .status-rejected {
        background-color: rgba(249, 115, 22, 0.14);
        color: #FB923C;
        border: 1px solid rgba(251, 146, 60, 0.38);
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

    .confidence-container {
        margin-top: 0.9rem;
        padding-top: 0.75rem;
        border-top: 1px solid #21262D;
    }

    .confidence-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.82rem;
        color: #CBD5E1;
        margin-bottom: 0.35rem;
        gap: 0.5rem;
        flex-wrap: wrap;
    }

    .confidence-track {
        width: 100%;
        height: 8px;
        border-radius: 999px;
        background-color: #0D1117;
        border: 1px solid #21262D;
        overflow: hidden;
    }

    .confidence-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.25s ease;
    }

    .method-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.55rem;
    }

    .method-chip {
        font-size: 0.72rem;
        padding: 0.15rem 0.55rem;
        border-radius: 6px;
        background-color: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(129, 140, 248, 0.28);
        color: #C7D2FE;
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
def load_stemmer_engine(adapter_dir: str | None, use_mock: bool) -> ArStemEngine:
    """Charge et met en cache le moteur d'inférence ArStemLLM."""
    return ArStemEngine(
        model_name=DEFAULT_BASE_MODEL,
        adapter_dir=adapter_dir,
        use_cpu=use_mock or not torch.cuda.is_available(),
        use_mock=use_mock,
    )


@st.cache_data(ttl=30)
def load_csv_cached(csv_path: Path) -> pd.DataFrame | None:
    """Charge un fichier CSV si disponible."""
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path, encoding="utf-8-sig")


def _status_badge_class_and_icon(status: str) -> tuple[str, str, str]:
    """Associe classe CSS, icône et libellé lisible au statut de filtrage."""
    normalized = status.lower()
    if normalized == STATUS_VALID:
        return "status-valid", "✓", "valide"
    if normalized == STATUS_RETRIED:
        return "status-retried", "↻", "relancé"
    if normalized == STATUS_REJECTED_CONFIDENCE:
        return "status-rejected", "⚠", "rejeté_confiance"
    if normalized in (STATUS_FALLBACK, STATUS_INVALID):
        return "status-fallback", "!", normalized
    return "status-unfiltered", "•", status


def render_word_card(
    res: SegmentationResult,
    threshold: float,
    show_raw: bool,
) -> None:
    """Affiche la carte HTML stylisée pour un mot segmenté."""
    status_cls, status_icon, status_label = _status_badge_class_and_icon(res.status)

    prefix_disp = html.escape(res.prefixe) if res.prefixe else "—"
    stem_disp = html.escape(res.stem) if res.stem else "—"
    suffix_disp = html.escape(res.suffixe) if res.suffixe else "—"

    prefix_empty_cls = "" if res.prefixe else " badge-empty"
    suffix_empty_cls = "" if res.suffixe else " badge-empty"

    conf_pct = max(0.0, min(100.0, float(res.confidence_score) * 100.0))
    if res.confidence_score >= threshold:
        bar_color = "linear-gradient(90deg, #38BDF8 0%, #4ADE80 100%)"
    elif res.confidence_score >= threshold * 0.75:
        bar_color = "linear-gradient(90deg, #F59E0B 0%, #FBBF24 100%)"
    else:
        bar_color = "linear-gradient(90deg, #F43F5E 0%, #FB7185 100%)"

    methods = res.applied_methods if res.applied_methods else ["aucun filtre"]
    method_chips_html = "".join(
        f"<span class='method-chip'>{html.escape(m)}</span>" for m in methods
    )

    rules_html = ""
    if res.failed_rules:
        items = "".join(f"<li>{html.escape(rule)}</li>" for rule in res.failed_rules)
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
        <div class="confidence-container">
            <div class="confidence-header">
                <span>Score de confiance : <strong>{res.confidence_score:.2f}</strong> ({conf_pct:.1f}%)</span>
                <span style="color:#94A3B8;">moy. stem {res.stem_mean_prob:.2f} · min {res.stem_min_prob:.2f}</span>
            </div>
            <div class="confidence-track">
                <div class="confidence-fill" style="width:{conf_pct:.1f}%; background:{bar_color};"></div>
            </div>
            <div class="method-chips">{method_chips_html}</div>
        </div>
        {rules_html}
        {raw_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


# --- Initialisation de la session ---
cli_use_cpu = "--use_cpu" in sys.argv
default_demo_mode = cli_use_cpu or not torch.cuda.is_available()
filter_settings = load_filter_settings(DEFAULT_FILTER_CONFIG_PATH)
default_threshold = float(filter_settings.get("confidence_threshold", 0.65))

st.session_state.setdefault("arabic_input", "ولينصرن التايوانية شراكة")

# --- Barre latérale ---
with st.sidebar:
    st.subheader("Modèle & Adaptateur LoRA", icon=":material/tune:")
    discovered = [p.as_posix() for p in discover_lora_adapters(Path("outputs"))]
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
        help="Active un simulateur léger pour tester l'interface sur CPU sans télécharger Qwen2.5-1.5B.",
    )

    st.subheader("Couche de filtrage (3 niveaux)", icon=":material/filter_alt:")
    use_upstream = st.toggle(
        "Filtre en amont",
        value=False,
        key="toggle_upstream",
        help="Génère les découpes morphologiques compatibles (<=20) puis les score via le LLM.",
    )
    use_downstream = st.toggle(
        "Filtre en aval",
        value=True,
        key="toggle_downstream",
        help="Post-validation en 6 règles (JSON, reconstruction, lettres arabes, len>=2, affixes, relance + fallback).",
    )
    use_probabilistic = st.toggle(
        "Filtre probabiliste",
        value=True,
        key="toggle_probabilistic",
        help="Calcule la confiance sur les tokens du stem et rejette ou relance sous le seuil.",
    )
    confidence_threshold = st.slider(
        "Seuil de confiance",
        min_value=0.0,
        max_value=1.0,
        value=default_threshold,
        step=0.01,
        key="confidence_threshold_slider",
    )
    max_retries = st.slider(
        "Nombre max de relances",
        min_value=0,
        max_value=5,
        value=int(filter_settings.get("max_retries", 2)),
        key="max_retries_slider",
    )
    retry_temperature = st.slider(
        "Température de relance",
        min_value=0.0,
        max_value=1.0,
        value=float(filter_settings.get("retry_temperature", 0.3)),
        step=0.05,
        key="retry_temp_slider",
    )

    st.caption(f"Base : {DEFAULT_BASE_MODEL}")

# --- Chargement du moteur (caché) ---
engine = load_stemmer_engine(adapter_path, use_demo_mode)

# --- En-tête ArStemLLM ---
st.markdown(
    """
    <div class="arstem-hero">
        <h1 class="arstem-title">ArStemLLM</h1>
        <p class="arstem-subtitle">Stemmer arabe Qwen2.5-1.5B-Instruct (LoRA) avec filtrage morphologique & probabiliste</p>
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

    active_filter_cfg = FilterConfig(
        upstream=use_upstream,
        downstream=use_downstream,
        probabilistic=use_probabilistic,
        confidence_threshold=confidence_threshold,
        max_retries=max_retries,
        retry_temperature=retry_temperature,
    )

    if analyze_clicked or user_text.strip():
        results = engine.segment_text(user_text, filter_config=active_filter_cfg)
        if not results:
            st.info("Saisissez au moins un mot arabe puis cliquez sur Analyser.")
        else:
            st.caption(f"{len(results)} mot(s) analysé(s)")
            for res in results:
                render_word_card(
                    res,
                    threshold=confidence_threshold,
                    show_raw=show_raw_output,
                )

with tab_eval:
    results_csv = Path("outputs/results.csv")
    errors_csv = Path("outputs/errors_sample.csv")
    comparison_png = Path("outputs/comparison.png")
    loss_curve_png = Path("outputs/loss_curve.png")
    threshold_curve_png = Path("outputs/threshold_curve.png")

    eval_df = load_csv_cached(results_csv)
    if eval_df is None or eval_df.empty:
        st.info(
            "Aucun résultat d'évaluation trouvé dans `outputs/results.csv`. "
            "Exécutez `python src/evaluate.py --use_cpu` (ou sur GPU) pour générer les métriques."
        )
    else:
        st.subheader("Métriques comparatives (ablation)", icon=":material/analytics:")

        kpi_row = eval_df.iloc[-1]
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
            "accuracy_segmentation": st.column_config.NumberColumn("Segmentation exacte", format="%.2f%%"),
            "taux_invalides": st.column_config.NumberColumn("Invalides", format="%.2f%%"),
            "taux_fallback": st.column_config.NumberColumn("Fallback", format="%.2f%%"),
            "taux_rejet_confiance": st.column_config.NumberColumn("Rejet conf.", format="%.2f%%"),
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
        st.subheader("Comparaison des 5 configurations", icon=":material/bar_chart:")
        st.image(str(comparison_png), width="stretch")

    if loss_curve_png.exists():
        st.subheader("Courbe d'entraînement (Train / Validation)", icon=":material/show_chart:")
        st.image(str(loss_curve_png), width="stretch")

    if threshold_curve_png.exists():
        st.subheader("Calibration du seuil probabiliste", icon=":material/tune:")
        st.image(str(threshold_curve_png), width="stretch")

    errors_df = load_csv_cached(errors_csv)
    if errors_df is not None and not errors_df.empty:
        with st.expander(f"Échantillon d'erreurs ({len(errors_df)} exemples)", expanded=False):
            st.dataframe(errors_df, hide_index=True)
