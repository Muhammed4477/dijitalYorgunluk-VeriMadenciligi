"""Interactive Digital Fatigue & Social Media Habit Analyzer (Editorial Clinical UI)."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DAILY_USAGE_ORDER, FIGURES_DIR
from src.data_loader import KNOWN_PLATFORMS
from src.predictor import DigitalFatigueEngine, UserProfileInput

# ---------------------------------------------------------------------------
# Page Setup & Refined Editorial Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Dijital Yorgunluk Analizi",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #181A1B;
}

/* Clean warm-paper canvas & remove default Streamlit chrome noise */
.stApp {
    background-color: #F7F6F2;
}
header[data-testid="stHeader"] {
    background: transparent;
}
#MainMenu, footer, div[data-testid="stToolbar"], div[data-testid="stDecoration"] {
    visibility: hidden;
    display: none;
}
.block-container {
    max-width: 1240px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}

/* Editorial Header */
.ed-kicker {
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    color: #1D4D4F;
    margin-bottom: 0.35rem;
}
.ed-title {
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #181A1B;
    line-height: 1.2;
    margin: 0 0 0.45rem 0;
}
.ed-subtitle {
    font-size: 0.96rem;
    color: #5A6065;
    line-height: 1.55;
    margin: 0 0 1.4rem 0;
    max-width: 780px;
}
.ed-divider {
    height: 1px;
    background-color: #E2DFD7;
    margin: 0.4rem 0 1.5rem 0;
}

/* Clean Paper Cards */
.card {
    background: #FFFFFF;
    border: 1px solid #E4E2DA;
    border-radius: 10px;
    padding: 1.25rem 1.35rem;
    margin-bottom: 1rem;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E4E2DA;
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
    min-height: 176px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.card-subtle {
    background: #FCFCFA;
    border: 1px solid #E4E2DA;
    border-radius: 10px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.85rem;
}
.kpi-label {
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #646B70;
    margin-bottom: 0.4rem;
}
.kpi-value {
    font-size: 2.05rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.1;
    color: #181A1B;
}
.kpi-meta {
    font-size: 0.82rem;
    color: #5A6065;
    margin-top: 0.45rem;
    line-height: 1.4;
}
.pill-badge {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    letter-spacing: 0.02em;
    vertical-align: middle;
    margin-left: 0.45rem;
}

/* Section Labels */
.section-heading {
    font-size: 0.79rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #495057;
    margin: 0.2rem 0 0.75rem 0;
}

/* Progress bar */
.bar-track {
    width: 100%;
    height: 7px;
    background: #ECEAE3;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.6rem;
}
.bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Action & Rule Rows */
.action-row {
    background: #FFFFFF;
    border: 1px solid #E4E2DA;
    border-left: 3px solid #1D4D4F;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.65rem;
}
.action-title {
    font-size: 0.94rem;
    font-weight: 600;
    color: #181A1B;
    margin-bottom: 0.25rem;
}
.action-detail {
    font-size: 0.84rem;
    color: #5A6065;
    line-height: 1.45;
}
.action-delta {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #1D4D4F;
    background: #EAF4F2;
    padding: 0.16rem 0.55rem;
    border-radius: 6px;
    margin-top: 0.45rem;
    font-variant-numeric: tabular-nums;
}

.rule-row {
    background: #FCFCFA;
    border: 1px solid #E4E2DA;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.55rem;
    font-size: 0.86rem;
    line-height: 1.45;
}
.rule-metrics {
    font-size: 0.78rem;
    color: #5A6065;
    margin-top: 0.25rem;
    font-variant-numeric: tabular-nums;
}

/* Tabs refinement */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.6rem;
    border-bottom: 1px solid #E2DFD7;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    font-size: 0.92rem;
    font-weight: 600;
    color: #646B70;
    padding: 0.6rem 0.2rem;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    color: #1D4D4F !important;
    border-bottom: 2px solid #1D4D4F !important;
}

/* Form container polish */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E4E2DA !important;
    border-radius: 10px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Labels & Presets
# ---------------------------------------------------------------------------
USAGE_LABELS_TR = {
    "Less than an Hour": "1 saatten az",
    "Between 1 and 2 hours": "1 – 2 saat",
    "Between 2 and 3 hours": "2 – 3 saat",
    "Between 3 and 4 hours": "3 – 4 saat",
    "Between 4 and 5 hours": "4 – 5 saat",
    "More than 5 hours": "5 saatten fazla",
}
USAGE_TR_TO_EN = {v: k for k, v in USAGE_LABELS_TR.items()}

GENDER_LABELS_TR = {
    "Female": "Kadın",
    "Male": "Erkek",
    "Other / Non-binary": "Diğer / Belirtmek istemiyorum",
}
GENDER_TR_TO_EN = {v: k for k, v in GENDER_LABELS_TR.items()}

OCC_LABELS_TR = {
    "University Student": "Üniversite Öğrencisi",
    "Salaried Worker": "Maaşlı Çalışan",
    "School Student": "Lise / Okul Öğrencisi",
    "Retired": "Emekli",
}
OCC_TR_TO_EN = {v: k for k, v in OCC_LABELS_TR.items()}

REL_LABELS_TR = {
    "Single": "Bekar",
    "In a relationship": "İlişkisi Var",
    "Married": "Evli",
    "Divorced": "Boşanmış",
}
REL_TR_TO_EN = {v: k for k, v in REL_LABELS_TR.items()}

PRESETS = {
    "Ortalama Üniversite Öğrencisi": {
        "age": 22,
        "gender": "Kadın",
        "occupation": "Üniversite Öğrencisi",
        "relationship": "Bekar",
        "usage": "3 – 4 saat",
        "platforms": ["YouTube", "Instagram", "TikTok", "Discord"],
        "purposeless": 4,
        "distracted": 4,
        "restless": 3,
        "comp_freq": 3,
        "comp_feel": 2,
        "validation": 3,
    },
    "Dengeli Çalışan Profili": {
        "age": 31,
        "gender": "Erkek",
        "occupation": "Maaşlı Çalışan",
        "relationship": "Evli",
        "usage": "1 – 2 saat",
        "platforms": ["YouTube", "Twitter"],
        "purposeless": 2,
        "distracted": 2,
        "restless": 1,
        "comp_freq": 1,
        "comp_feel": 3,
        "validation": 1,
    },
    "Yoğun Ekran & Kıyaslama Profili": {
        "age": 20,
        "gender": "Kadın",
        "occupation": "Üniversite Öğrencisi",
        "relationship": "Bekar",
        "usage": "5 saatten fazla",
        "platforms": ["Instagram", "TikTok", "Snapchat", "YouTube", "Twitter"],
        "purposeless": 5,
        "distracted": 5,
        "restless": 4,
        "comp_freq": 5,
        "comp_feel": 1,
        "validation": 4,
    },
}


@st.cache_resource(show_spinner=False)
def load_engine() -> DigitalFatigueEngine:
    return DigitalFatigueEngine()


def build_benchmark_chart(user_habits: dict[str, float], balanced_habits: dict[str, float]) -> go.Figure:
    """Build a crisp horizontal dumbbell comparison chart (User vs Balanced Cluster)."""
    keys = [
        ("purposeless_use", "Amaçsız Gezinme"),
        ("distracted_while_busy", "Meşgulken Dikkat Dağılması"),
        ("restless_without_sm", "Kullanmayınca Huzursuzluk"),
        ("social_comparison_freq", "Sosyal Kıyaslama Sıklığı"),
        ("validation_seeking", "Onay Arayışı"),
    ]
    labels = [lbl for _, lbl in keys][::-1]
    u_vals = [user_habits[k] for k, _ in keys][::-1]
    b_vals = [balanced_habits[k] for k, _ in keys][::-1]

    fig = go.Figure()

    # Connecting segments
    for lbl, b_val, u_val in zip(labels, b_vals, u_vals):
        line_color = "#C85A53" if u_val > b_val + 0.6 else "#9AA3A8"
        fig.add_trace(
            go.Scatter(
                x=[b_val, u_val],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color=line_color, width=2.4),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=b_vals,
            y=labels,
            mode="markers",
            name="Dengeli Grup Ortalaması",
            marker=dict(color="#8FA8A3", size=11, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="%{y}: %{x:.2f} / 5<extra>Dengeli Grup</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=u_vals,
            y=labels,
            mode="markers",
            name="Sizin Profiliniz",
            marker=dict(color="#1D4D4F", size=12, line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="%{y}: %{x:.1f} / 5<extra>Sizin Puanınız</extra>",
        )
    )

    fig.update_layout(
        height=275,
        margin=dict(l=10, r=18, t=12, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#181A1B"),
        xaxis=dict(
            range=[0.7, 5.3],
            tickvals=[1, 2, 3, 4, 5],
            title=dict(text="Likert Ölçeği (1: Hiç — 5: Her Zaman)", font=dict(size=11, color="#5A6065")),
            gridcolor="#EFECE5",
            zeroline=False,
        ),
        yaxis=dict(gridcolor="#F5F3EE"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            font=dict(size=11.5),
        ),
    )
    return fig


def build_simulator_chart(current_pct: float, target_pct: float) -> go.Figure:
    """Minimal horizontal bar chart comparing baseline vs simulated risk probability."""
    fig = go.Figure(
        data=[
            go.Bar(
                y=["Hedef Senaryo", "Mevcut Durum"],
                x=[target_pct, current_pct],
                orientation="h",
                marker_color=["#2A7B6F", "#5F6C72"],
                text=[f"%{target_pct:.1f}", f"%{current_pct:.1f}"],
                textposition="outside",
                width=0.46,
            )
        ]
    )
    fig.add_vline(
        x=50,
        line_dash="dot",
        line_color="#B84038",
        annotation_text="Karar Eşiği (%50)",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#B84038"),
    )
    fig.update_layout(
        height=200,
        margin=dict(l=10, r=42, t=24, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#181A1B"),
        xaxis=dict(range=[0, 108], title="Yüksek Dijital Yorgunluk Olasılığı (%)", gridcolor="#EFECE5"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )
    return fig


def main() -> None:
    engine = load_engine()

    # Editorial Header
    st.markdown('<div class="ed-kicker">CRISP-DM VERİ MADENCİLİĞİ UYGULAMASI · GERÇEK ANKET VERİSİ (n = 481)</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="ed-title">Dijital Yorgunluk ve Sosyal Medya Alışkanlık Analizörü</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="ed-subtitle">'
        'Günlük sosyal medya alışkanlıklarınıza göre bilişsel yorgunluk riskinizi, K-Means davranış profilinizi '
        've gerçek veriden çıkarılmış öncelikli iyileştirme adımlarını anlık olarak analiz eder.'
        '</p><div class="ed-divider"></div>',
        unsafe_allow_html=True,
    )

    tab_assess, tab_sim, tab_research = st.tabs(
        ["Kişisel Değerlendirme", "Alışkanlık Simülatörü", "Veri ve Model Şeffaflığı"]
    )

    # ===================================================================
    # TAB 1: PERSONAL ASSESSMENT (CLEAN 2-COLUMN LAYOUT)
    # ===================================================================
    with tab_assess:
        col_form, col_report = st.columns([1.12, 1.58], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown('<div class="section-heading">1. PROFİL VE KULLANIM BİLGİLERİ</div>', unsafe_allow_html=True)

                preset_choice = st.selectbox(
                    "Hızlı başlangıç profili (isteğe bağlı)",
                    options=list(PRESETS.keys()),
                    index=0,
                    help="Dilerseniz bir hazır profil seçip ardından kendi değerlerinize göre düzenleyebilirsiniz.",
                )
                p = PRESETS[preset_choice]

                c1, c2 = st.columns(2)
                age = c1.number_input("Yaş", min_value=13, max_value=75, value=p["age"], step=1)
                gender_tr = c2.selectbox(
                    "Cinsiyet",
                    options=list(GENDER_LABELS_TR.values()),
                    index=list(GENDER_LABELS_TR.values()).index(p["gender"]),
                )

                occ_tr = st.selectbox(
                    "Meslek / Öğrenim Durumu",
                    options=list(OCC_LABELS_TR.values()),
                    index=list(OCC_LABELS_TR.values()).index(p["occupation"]),
                )
                rel_tr = st.selectbox(
                    "İlişki Durumu",
                    options=list(REL_LABELS_TR.values()),
                    index=list(REL_LABELS_TR.values()).index(p["relationship"]),
                )

                usage_options_tr = [USAGE_LABELS_TR[k] for k in DAILY_USAGE_ORDER]
                usage_tr = st.select_slider(
                    "Günlük ortalama sosyal medya süresi",
                    options=usage_options_tr,
                    value=p["usage"],
                )

                selected_platforms = st.multiselect(
                    "Düzenli kullandığınız platformlar",
                    options=KNOWN_PLATFORMS,
                    default=p["platforms"],
                    placeholder="En az bir platform seçin",
                )
                if not selected_platforms:
                    selected_platforms = ["YouTube"]

                st.markdown('<div class="ed-divider"></div>', unsafe_allow_html=True)
                st.markdown('<div class="section-heading">2. GÜNLÜK ALIŞKANLIK ÖLÇEĞİ (1 = HİÇ, 5 = HER ZAMAN)</div>', unsafe_allow_html=True)

                purposeless = st.slider(
                    "Belirli bir amaç olmadan gezinme sıklığı",
                    1, 5, p["purposeless"],
                )
                distracted = st.slider(
                    "Meşgulken sosyal medyadan dikkat dağılması",
                    1, 5, p["distracted"],
                )
                restless = st.slider(
                    "Bir süre kullanmayınca huzursuzluk hissetme",
                    1, 5, p["restless"],
                )
                comp_freq = st.slider(
                    "Başkalarıyla kendini kıyaslama sıklığı",
                    1, 5, p["comp_freq"],
                )
                comp_feel = st.slider(
                    "Bu kıyaslamaların genel hissettirdiği (1: Olumsuz, 3: Nötr, 5: Olumlu)",
                    1, 5, p["comp_feel"],
                )
                validation = st.slider(
                    "Beğeni veya etkileşimle onay arama sıklığı",
                    1, 5, p["validation"],
                )

        user_input = UserProfileInput(
            age=int(age),
            gender=GENDER_TR_TO_EN[gender_tr],
            relationship_status=REL_TR_TO_EN[rel_tr],
            occupation_status=OCC_TR_TO_EN[occ_tr],
            daily_usage_band=USAGE_TR_TO_EN[usage_tr],
            platforms=selected_platforms,
            purposeless_use=purposeless,
            distracted_while_busy=distracted,
            restless_without_sm=restless,
            social_comparison_freq=comp_freq,
            social_comparison_feeling=comp_feel,
            validation_seeking=validation,
        )
        res = engine.predict(user_input)
        rb = res["risk_band"]
        persona = res["persona"]

        with col_report:
            # Top 3 KPI Summary Cards
            k1, k2, k3 = st.columns(3, gap="medium")

            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div>
                            <div class="kpi-label">YÜKSEK RİSK OLASILIĞI</div>
                            <div class="kpi-value" style="color:{rb['color']};">%{res['risk_probability_pct']:.1f}</div>
                            <div style="margin-top:0.5rem;">
                                <span class="pill-badge" style="margin-left:0; background:{rb['bg']}; color:{rb['color']};">{rb['label']}</span>
                            </div>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill" style="width:{min(max(res['risk_probability_pct'], 3), 100)}%; background:{rb['color']};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k2:
                score_pct = (res["predicted_fatigue_score"] - 1.0) / 4.0 * 100.0
                score_diff = res["predicted_fatigue_score"] - 3.50
                diff_txt = f"Eşiğin {abs(score_diff):.2f} puan {'üzerinde' if score_diff >= 0 else 'altında'}"
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div>
                            <div class="kpi-label">TAHMİNİ YORGUNLUK SKORU</div>
                            <div class="kpi-value">{res['predicted_fatigue_score']:.2f}<span style="font-size:1.05rem; color:#7A8288; font-weight:500;"> / 5.0</span></div>
                            <div class="kpi-meta">{diff_txt} (Eşik: 3.50)</div>
                        </div>
                        <div class="bar-track">
                            <div class="bar-fill" style="width:{min(max(score_pct, 4), 100)}%; background:#1D4D4F;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with k3:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div>
                            <div class="kpi-label">K-MEANS KULLANICI PROFİLİ</div>
                            <div style="font-size:1.04rem; font-weight:700; color:#181A1B; line-height:1.25; margin-top:0.15rem;">
                                {persona['persona_name']}
                            </div>
                        </div>
                        <div class="kpi-meta">
                            Küme yüksek risk oranı: <strong>%{persona['external_high_fatigue_pct']:.1f}</strong> · Ort. uyku sorunu: <strong>{persona['external_mean_sleep_issues']:.2f}/5</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Clinical Interpretation Summary Banner
            st.markdown(
                f"""
                <div class="card-subtle" style="border-left: 3px solid {rb['color']};">
                    <div style="font-size:0.88rem; color:#181A1B; line-height:1.55;">
                        <strong>Özet Değerlendirme:</strong> {rb['note']} {persona['summary']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Dumbbell Benchmark Chart
            with st.container(border=True):
                st.markdown('<div class="section-heading">ALIŞKANLIK PROFİLİNİZ VS. DENGELİ KULLANICI ORTALAMASI</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    build_benchmark_chart(res["user_habits"], res["balanced_benchmark"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

            # Counterfactual Model-Backed Action Plan
            st.markdown('<div class="section-heading" style="margin-top:0.6rem;">ÖNCELİKLİ EYLEM PLANI (MODEL TABANLI ETKİ TAHMİNİ)</div>', unsafe_allow_html=True)
            if res["recommended_actions"]:
                for idx, act in enumerate(res["recommended_actions"], start=1):
                    st.markdown(
                        f"""
                        <div class="action-row">
                            <div class="action-title">{idx}. {act['title']}</div>
                            <div class="action-detail">{act['detail']}</div>
                            <div class="action-delta">
                                Tahmini risk düşüşü: −{act['proba_drop_pct']:.1f} puan (Yeni risk: %{act['new_proba_pct']:.1f}) · Skor değişimi: −{act['score_drop']:.2f}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f"""
                    <div class="action-row" style="border-left-color:#2A7B6F;">
                        <div class="action-title">Mevcut dengeli alışkanlıklarınızı koruyun</div>
                        <div class="action-detail">{persona['advice']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Matched FP-Growth Association Rules
            st.markdown('<div class="section-heading" style="margin-top:0.9rem;">PROFİLİNİZLE EŞLEŞEN GERÇEK VERİ BİRLİKTELİK KURALLARI (FP-GROWTH)</div>', unsafe_allow_html=True)
            if res["matched_rules"]:
                for r in res["matched_rules"]:
                    ant_clean = " + ".join(
                        a.replace("Platform: ", "").replace(" (4-5)", "") for a in r["antecedents"]
                    )
                    st.markdown(
                        f"""
                        <div class="rule-row">
                            <div><strong>{ant_clean}</strong> &rarr; <span style="color:#B84038; font-weight:600;">{r['consequent']}</span></div>
                            <div class="rule-metrics">
                                Güven (Confidence): <strong>%{r['confidence']*100:.1f}</strong> · Risk Artış Katı (Lift): <strong>{r['lift']:.2f}x</strong> · Örneklem Desteği: %{r['support']*100:.1f}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    """
                    <div class="card-subtle">
                        <div style="font-size:0.86rem; color:#2A7B6F; font-weight:500;">
                            Mevcut profiliniz, veri setinde yüksek dijital yorgunluk veya odaklanma zorluğu üreten (Lift ≥ 1.25, Güven ≥ %65) hiçbir risk kombinasyonuyla eşleşmiyor.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ===================================================================
    # TAB 2: INTERACTIVE WHAT-IF HABIT SIMULATOR
    # ===================================================================
    with tab_sim:
        st.markdown(
            '<p style="font-size:0.93rem; color:#5A6065; margin-bottom:1.1rem;">'
            'Kişisel Değerlendirme sekmesindeki mevcut profiliniz sabit tutulur; aşağıda yalnızca değiştirmek istediğiniz '
            'alışkanlıkları ayarlayarak tahmini dijital yorgunluk riskinizdeki net değişimi anlık görebilirsiniz.'
            '</p>',
            unsafe_allow_html=True,
        )

        sim_left, sim_right = st.columns([1.0, 1.35], gap="large")
        with sim_left:
            with st.container(border=True):
                st.markdown('<div class="section-heading">HEDEF ALIŞKANLIK AYARLARI</div>', unsafe_allow_html=True)
                sim_usage_tr = st.select_slider(
                    "Hedef günlük süre",
                    options=[USAGE_LABELS_TR[k] for k in DAILY_USAGE_ORDER],
                    value=usage_tr,
                    key="sim_usage",
                )
                sim_distracted = st.slider(
                    "Hedef meşgulken dikkat dağılması",
                    1, 5, max(1, distracted - 1),
                    key="sim_distracted",
                )
                sim_purposeless = st.slider(
                    "Hedef amaçsız gezinme",
                    1, 5, max(1, purposeless - 1),
                    key="sim_purposeless",
                )
                sim_comp = st.slider(
                    "Hedef sosyal kıyaslama sıklığı",
                    1, 5, max(1, comp_freq - 1),
                    key="sim_comp",
                )
                sim_restless = st.slider(
                    "Hedef kullanmayınca huzursuzluk",
                    1, 5, max(1, restless - 1),
                    key="sim_restless",
                )
                sim_platforms = st.multiselect(
                    "Hedef platform listesi",
                    options=KNOWN_PLATFORMS,
                    default=selected_platforms,
                    key="sim_platforms",
                )
                if not sim_platforms:
                    sim_platforms = ["YouTube"]

        sim_input = UserProfileInput(
            age=int(age),
            gender=GENDER_TR_TO_EN[gender_tr],
            relationship_status=REL_TR_TO_EN[rel_tr],
            occupation_status=OCC_TR_TO_EN[occ_tr],
            daily_usage_band=USAGE_TR_TO_EN[sim_usage_tr],
            platforms=sim_platforms,
            purposeless_use=sim_purposeless,
            distracted_while_busy=sim_distracted,
            restless_without_sm=sim_restless,
            social_comparison_freq=sim_comp,
            social_comparison_feeling=comp_feel,
            validation_seeking=validation,
        )
        sim_res = engine.predict(sim_input)
        delta_prob = sim_res["risk_probability_pct"] - res["risk_probability_pct"]
        delta_score = sim_res["predicted_fatigue_score"] - res["predicted_fatigue_score"]

        with sim_right:
            s1, s2 = st.columns(2, gap="medium")
            s1.markdown(
                f"""
                <div class="card">
                    <div class="kpi-label">SİMÜLE EDİLEN RİSK OLASILIĞI</div>
                    <div class="kpi-value" style="color:{sim_res['risk_band']['color']};">%{sim_res['risk_probability_pct']:.1f}</div>
                    <div class="kpi-meta">Mevcut duruma göre değişim: <strong>{delta_prob:+.1f} puan</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            s2.markdown(
                f"""
                <div class="card">
                    <div class="kpi-label">SİMÜLE EDİLEN YORGUNLUK SKORU</div>
                    <div class="kpi-value">{sim_res['predicted_fatigue_score']:.2f}<span style="font-size:1.05rem; color:#7A8288;"> / 5.0</span></div>
                    <div class="kpi-meta">Mevcut duruma göre değişim: <strong>{delta_score:+.2f} puan</strong> · Yeni profil: <strong>{sim_res['persona']['short_name']}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(border=True):
                st.markdown('<div class="section-heading">MEVCUT DURUM VS. HEDEF SENARYO KARŞILAŞTIRMASI</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    build_simulator_chart(res["risk_probability_pct"], sim_res["risk_probability_pct"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

    # ===================================================================
    # TAB 3: RESEARCH, DATA & MODEL TRANSPARENCY
    # ===================================================================
    with tab_research:
        m = engine.model_metrics
        c_sum = engine.clustering_summary
        a_sum = engine.association_data

        r1, r2, r3, r4 = st.columns(4)
        r1.markdown('<div class="kpi-card"><div><div class="kpi-label">GERÇEK ÖRNEKLEM</div><div class="kpi-value">481</div></div><div class="kpi-meta">Kaggle SMMH Anketi (%80/%20 ayrım)</div></div>', unsafe_allow_html=True)
        r2.markdown('<div class="kpi-card"><div><div class="kpi-label">ÖLÇEK GÜVENİRLİĞİ</div><div class="kpi-value">0.827</div></div><div class="kpi-meta">Cronbach α (6 bilişsel/uyku göstergesi)</div></div>', unsafe_allow_html=True)
        best_cls_name = m["classification"]["best_model"]
        best_cls = m["classification"]["models"][best_cls_name]
        r3.markdown(f'<div class="kpi-card"><div><div class="kpi-label">KAZANAN SINIFLANDIRICI</div><div class="kpi-value">{best_cls["test_roc_auc"]:.3f}</div></div><div class="kpi-meta">{best_cls_name} · Test ROC-AUC (CV: {best_cls["cv_roc_auc_mean"]:.3f})</div></div>', unsafe_allow_html=True)
        best_reg_name = m["regression"]["best_model"]
        best_reg = m["regression"]["models"][best_reg_name]
        r4.markdown(f'<div class="kpi-card"><div><div class="kpi-label">KAZANAN REGRESYON</div><div class="kpi-value">{best_reg["test_rmse"]:.3f}</div></div><div class="kpi-meta">{best_reg_name} · Test RMSE (R²: {best_reg["test_r2"]:.3f})</div></div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<div class="section-heading">SINIFLANDIRMA ALGORİTMALARI KARŞILAŞTIRMASI (5-FOLD STRATIFIED CV & HOLDOUT TEST)</div>', unsafe_allow_html=True)
            cls_rows = []
            for model_name, vals in m["classification"]["models"].items():
                cls_rows.append(
                    {
                        "Algoritma": model_name,
                        "CV ROC-AUC": f"{vals['cv_roc_auc_mean']:.4f} ± {vals['cv_roc_auc_std']:.4f}",
                        "Test ROC-AUC": vals["test_roc_auc"],
                        "Test PR-AUC": vals["test_pr_auc"],
                        "Test F1": vals["test_f1"],
                        "Test Doğruluk": f"%{vals['test_accuracy']*100:.1f}",
                        "Brier Skoru": vals["test_brier"],
                    }
                )
            st.dataframe(pd.DataFrame(cls_rows), use_container_width=True, hide_index=True)

        col_cl, col_ar = st.columns(2, gap="medium")
        with col_cl:
            with st.container(border=True):
                st.markdown('<div class="section-heading">K-MEANS KULLANICI PROFİLLERİ (k = 3)</div>', unsafe_allow_html=True)
                cl_rows = [
                    {
                        "Persona": c["persona_name"],
                        "Kişi (%)": f"{c['count']} (%{c['pct']})",
                        "Ort. Süre (s)": c["mean_habits"]["daily_usage_hours"],
                        "Ort. Yorgunluk": c["external_mean_fatigue_score"],
                        "Yüksek Risk": f"%{c['external_high_fatigue_pct']}",
                    }
                    for c in c_sum["clusters"]
                ]
                st.dataframe(pd.DataFrame(cl_rows), use_container_width=True, hide_index=True)
                st.caption(
                    f"Dışsal Doğrulama (Kruskal-Wallis): H = {c_sum['external_validation']['fatigue_kruskal_H']:.2f}, "
                    f"p = {c_sum['external_validation']['fatigue_kruskal_p']:.2e}"
                )

        with col_ar:
            with st.container(border=True):
                st.markdown('<div class="section-heading">EN GÜÇLÜ BİRLİKTELİK KURALLARI (FP-GROWTH, TOP 6)</div>', unsafe_allow_html=True)
                ar_rows = [
                    {
                        "Öncül (Alışkanlık / Platform)": " + ".join(
                            a.replace("Platform: ", "").replace(" (4-5)", "") for a in r["antecedents"]
                        ),
                        "Sonuç": r["consequent"],
                        "Güven": f"%{r['confidence']*100:.1f}",
                        "Lift": f"{r['lift']:.2f}x",
                    }
                    for r in a_sum["top_rules"][:6]
                ]
                st.dataframe(pd.DataFrame(ar_rows), use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown('<div class="section-heading">ANALİZ VE MODELLEME GÖRSELLERİ</div>', unsafe_allow_html=True)
            figure_catalog = {
                "Korelasyon Matrisi (Alışkanlıklar vs. Yorgunluk)": "03_correlation_heatmap.png",
                "Platform Bazlı Yorgunluk Farkları (Mann-Whitney U)": "06_platform_fatigue_comparison.png",
                "Günlük Süre ve Dikkat Dağılması Kutu Grafikleri": "05_habits_vs_fatigue_boxplots.png",
                "6 Algoritma ROC / PR / F1 Karşılaştırması": "07_model_comparison_roc_pr.png",
                "Kazanan Model Karmaşıklık Matrisi ve Özellik Önemi": "08_best_model_diagnostics.png",
                "K-Means Kümeleme ve Dışsal Yorgunluk Doğrulaması": "09_kmeans_clustering_analysis.png",
                "FP-Growth Birliktelik Kuralları Analizi": "10_association_rules_analysis.png",
            }
            chosen_fig = st.selectbox("İncelemek istediğiniz grafiği seçin", list(figure_catalog.keys()))
            fig_path = FIGURES_DIR / figure_catalog[chosen_fig]
            if fig_path.exists():
                st.image(str(fig_path), use_container_width=True)

    st.markdown(
        '<div style="margin-top:2rem; padding-top:1rem; border-top:1px solid #E2DFD7; font-size:0.78rem; color:#7A8288;">'
        'Not: Bu uygulama istatistiksel veri madenciliği modelleriyle bilgilendirme amaçlı davranışsal risk tahmini üretir; '
        'tıbbi veya psikolojik tanı yerine geçmez. Kaynak veri: Souvik Ahmed — Social Media and Mental Health Survey (Kaggle, n = 481).'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
