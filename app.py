"""
🏥 Análise de Internações Hospitalares — DATASUS
Portfólio · Engenharia de Dados + Machine Learning
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from etl.pipeline import run_pipeline, ESTADOS_UF, CIDS_ESPECIFICOS  # noqa
from models.ml_models import (  # noqa
    train_regression,
    predict_dias,
    cluster_pacientes,
)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="DATASUS · Internações Hospitalares",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "datasus_dw.db")

# ─────────────────────────────────────────────
# CSS — Tema clínico: fundo quase preto, verde-água + vermelho
# ─────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap'); # noqa

* { font-family:
 'IBM Plex Sans', sans-serif; }


code, .mono { font-family: 'IBM Plex Mono', monospace; }

[data-testid="stAppViewContainer"] { background: #060a0f; color: #d4e4ee; }
[data-testid="stSidebar"] { 
background: #080d13 !important;
border-right: 1px solid #0d2233; }

/* ── HEADER ── */
.main-header {
    background: linear-gradient(160deg, #040d17 0%, #071522 60%, #050f1a 100%);
    border: 1px solid #0e3352;
    border-left: 4px solid #00b4d8;
    border-radius: 4px 12px 12px 4px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.main-header::after {
    content: '+ + + + + + + + + + + + + + + + + + + + + + + + + + + + + + + +';
    position: absolute; right: 2rem; top: 1rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem; color: rgba(0,180,216,0.08);
    letter-spacing: 0.4em; line-height: 1.8;
    white-space: pre-wrap; width: 200px;
}
.main-header h1 {
    font-size: 2.2rem; font-weight: 700; margin: 0;
    color: #e8f4f8; letter-spacing: -0.02em;
}
.main-header h1 span { color: #00b4d8; }
.main-header .sub {
    color: #4a7a94; font-size: 0.85rem; margin-top: 0.5rem;
    font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.05em;
}
.main-header .tag {
    display: inline-block; background: rgba(0,180,216,0.1);
    border: 1px solid rgba(0,180,216,0.25); border-radius: 3px;
    padding: 0.15rem 0.5rem; font-size: 0.7rem; color: #00b4d8;
    font-family: 'IBM Plex Mono', monospace; margin-right: 0.4rem; margin-top: 0.6rem;
}

/* ── KPIs ── */
.kpi-card {
    background: #080d13;
    border: 1px solid #0d2233;
    border-radius: 6px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}
.kpi-card:hover { border-color: #00b4d8; }
.kpi-card::before {
    content: '';
    position: absolute; top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--accent, #00b4d8);
}
.kpi-val {
    font-size: 1.9rem; font-weight: 700;
    color: var(--accent, #00b4d8);
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1; margin: 0.2rem 0;
}
.kpi-lbl { font-size: 0.72rem;
 color: #4a7a94; text-transform: uppercase;
 letter-spacing: 0.12em; font-weight: 500; }
.kpi-sub { font-size: 0.78rem; color: #2a4a5e; margin-top: 0.2rem; font-family: 'IBM Plex Mono'; }

/* ── SECTION TITLES ── */
.sec-title {
    font-size: 0.72rem; font-weight: 600; color: #00b4d8;
    text-transform: uppercase; letter-spacing: 0.18em;
    border-bottom: 1px solid #0d2233;
    padding-bottom: 0.5rem; margin: 1.4rem 0 0.8rem;
    font-family: 'IBM Plex Mono', monospace;
}

/* ── ALERT CARD ── */
.alert-card {
    background: rgba(239,68,68,0.06);
    border: 1px solid rgba(239,68,68,0.25);
    border-left: 3px solid #ef4444;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    margin: 0.4rem 0;
}
.alert-card .alert-title { color: #ef4444; font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; }
.alert-card .alert-val { color: #e8f4f8; font-size: 1.4rem; font-weight: 700; font-family: 'IBM Plex Mono'; }

/* ── PREDICT BOX ── */
.predict-box {
    background: #040d17;
    border: 1px solid #00b4d8;
    border-radius: 8px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}
.predict-box .dias { 
    font-size: 4rem; font-weight: 700; color: #00b4d8;
    font-family: 'IBM Plex Mono'; line-height: 1;
}
.predict-box .dias-lbl { color: #4a7a94; font-size: 0.85rem; margin-top: 0.4rem; }
.predict-box .custo-est { 
    margin-top: 0.8rem; font-size: 1.1rem; color: #a0c4d4;
    font-family: 'IBM Plex Mono';
}

/* ── PERFIL BADGE ── */
.perfil-badge {
    display: inline-block; border-radius: 3px;
    padding: 0.2rem 0.6rem; font-size: 0.7rem;
    font-weight: 600; font-family: 'IBM Plex Mono';
    letter-spacing: 0.05em;
}

/* ── PIPELINE STEP ── */
.pipe-step {
    background: #080d13;
    border: 1px solid #0d2233;
    border-radius: 6px;
    padding: 0.9rem 1.2rem;
    margin: 0.3rem 0;
    display: flex; align-items: flex-start; gap: 1rem;
}
.pipe-step .pipe-tag {
    background: rgba(0,180,216,0.12);
    border: 1px solid rgba(0,180,216,0.3);
    border-radius: 3px;
    color: #00b4d8; font-size: 0.65rem; font-weight: 700;
    font-family: 'IBM Plex Mono'; padding: 0.15rem 0.45rem;
    white-space: nowrap; margin-top: 0.1rem;
    letter-spacing: 0.08em;
}
.pipe-step .pipe-desc { color: #7aa8bf; font-size: 0.85rem; line-height: 1.5; }

/* ── BUTTONS ── */
.stButton > button {
    background: #00b4d8 !important;
    color: #040d17 !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: 700 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.55rem 1.5rem !important;
    width: 100% !important;
    transition: all 0.15s !important;
}
.stButton > button:hover { background: #0096b4 !important; }

/* Tabs */
div[data-testid="stTabs"] button { color: #4a7a94 !important; font-family: 'IBM Plex Mono' !important; font-size: 0.8rem !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #00b4d8 !important; border-bottom-color: #00b4d8 !important; }

[data-testid="stMetric"] { background: #080d13; border: 1px solid #0d2233; border-radius: 6px; padding: 0.8rem; }
.stDataFrame { border: 1px solid #0d2233 !important; border-radius: 6px !important; }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# PLOTLY BASE LAYOUT
# ─────────────────────────────────────────────
PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(8,13,19,0.9)",
    font=dict(family="IBM Plex Mono", color="#7aa8bf", size=11),
    xaxis=dict(
        gridcolor="#0d2233", linecolor="#0d2233", tickfont=dict(color="#4a7a94")
    ),
    yaxis=dict(
        gridcolor="#0d2233", linecolor="#0d2233", tickfont=dict(color="#4a7a94")
    ),
    margin=dict(t=36, b=36, l=36, r=16),
)
TEAL = "#00b4d8"
RED = "#ef4444"
AMBER = "#f59e0b"
PURPLE = "#a78bfa"
GREEN = "#34d399"
COLORS = [TEAL, RED, AMBER, PURPLE, GREEN, "#60a5fa", "#fb7185"]

PERFIL_COLORS = {
    "Jovem Agudo": GREEN,
    "Crônico Adulto": TEAL,
    "Idoso Grave": RED,
    "Obstétrico": PURPLE,
    "Oncológico": AMBER,
}


def fmt_brl(v):
    return f"R$ {v:,.0f}".replace(",", ".")


def fmt_d(v):
    return f"{v:.1f} dias"


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
    <div style='padding: 1rem 0 1.5rem; border-bottom: 1px solid #0d2233;'>
        <div style='font-family: IBM Plex Mono; font-size: 1.1rem; font-weight: 700;
        color: #00b4d8;'>DATASUS/SIH</div>
        <div style='font-size: 0.72rem;
        color: #4a7a94; margin-top: 0.2rem; font-family: IBM Plex Mono;'>
            Sistema de Informações Hospitalares<br>Portfólio · Engenharia de Dados
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    page = st.radio(
        "",
        [
            "🏥 Dashboard",
            "📊 Regressão",
            "👥 Perfis de Pacientes",
            "🗺️ Análise por UF",
            "⚙️ Pipeline ETL",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.7rem; color:#4a7a94; font-family:IBM Plex Mono; '
        'text-transform:uppercase; letter-spacing:0.1em;">Configurações</div>',
        unsafe_allow_html=True,
    )
    n_samples = st.slider("Registros ETL", 500, 5000, 2000, 250)
    n_clusters = st.slider("Perfis de Pacientes", 2, 7, 5)

    if st.button("↻ REPROCESSAR ETL"):
        st.cache_data.clear()
        with st.spinner("Executando pipeline..."):
            run_pipeline(n_samples=n_samples)
        st.success("Pipeline concluído.")

    st.markdown(
        """
    <div style='margin-top: 2rem; padding-top: 1rem;
    border-top: 1px solid #0d2233;
         font-size: 0.72rem; color: #2a4a5e;
         font-family: IBM Plex Mono; line-height: 2;'>
    Python · Pandas · Scikit-learn<br>
    Ridge Regression · K-Means<br>
    SQLite DW · Plotly · Streamlit<br>
    <span style='color:#0d2233;'>──────────────</span><br>
    Fonte: DATASUS/SIH (simulado)<br>
    CID-10 · Competência 2023
    </div>
    """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# LOAD DATA & MODELS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def get_data():
    if not os.path.exists(DB_PATH):
        run_pipeline()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM fato_internacoes", conn)
    dim_uf = pd.read_sql("SELECT * FROM dim_uf", conn)
    dim_dg = pd.read_sql("SELECT * FROM dim_diagnostico", conn)
    conn.close()
    return df, dim_uf, dim_dg


@st.cache_data(show_spinner=False)
def get_models(_n):
    df, _, _ = get_data()
    reg = train_regression(df)
    clust = cluster_pacientes(df, n_clusters=n_clusters)
    return reg, clust


if not os.path.exists(DB_PATH):
    with st.spinner("Executando ETL inicial..."):
        run_pipeline(n_samples=n_samples)

df, dim_uf, dim_dg = get_data()
reg_result, clust_result = get_models(len(df))
df_cl = clust_result["df_clustered"]


# ══════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════
if page == "🏥 Dashboard":

    st.markdown(
        """
    <div class="main-header">
        <h1>🏥 Análise de <span>Internações Hospitalares</span></h1>
        <div class="sub">DATASUS · Sistema de Informações
        Hospitalares (SIH) · Competência 2023</div>
        <div style="margin-top: 0.8rem;">
            <span class="tag">ETL</span>
            <span class="tag">DW SQLite</span>
            <span class="tag">CID-10</span><span class="tag">
            Ridge Regression</span><span class="tag">K-Means</span>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # KPIs linha 1
    total = len(df)
    dias_med = df["dias_internacao"].mean()
    custo_tot = df["custo_aih"].sum()
    custo_med = df["custo_aih"].mean()
    obitos = df["obito"].sum()
    tx_obito = df["obito"].mean() * 100
    r2 = reg_result["metrics"]["r2_test"]

    kpis = [
        ("#00b4d8", f"{total:,}", "INTERNAÇÕES", "Total 2023"),
        ("#00b4d8", f"{dias_med:.1f}", "DIAS MÉDIOS", "Tempo de permanência"),
        ("#ef4444", f"{tx_obito:.2f}%", "TAXA DE ÓBITO", f"{obitos:,} casos"),
        ("#f59e0b", fmt_brl(custo_med), "CUSTO MÉDIO/AIH", "Por internação"),
        ("#34d399", f"{r2:.3f}", "R² REGRESSÃO", "Acurácia do modelo"),
    ]

    cols = st.columns(5)
    for col, (accent, val, lbl, sub) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
            <div class="kpi-card" style="--accent:{accent};">
                <div class="kpi-lbl">{lbl}</div>
                <div class="kpi-val" style="color:{accent};">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Gráficos linha 1
    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.markdown(
            '<div class="sec-title">Dias de Internação por Grupo Diagnóstico</div>',
            unsafe_allow_html=True,
        )
        order = (
            df.groupby("grupo_diagnostico")["dias_internacao"]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        fig = px.box(
            df,
            x="grupo_diagnostico",
            y="dias_internacao",
            category_orders={"grupo_diagnostico": order},
            color_discrete_sequence=[TEAL],
        )
        fig.update_traces(
            marker_color=TEAL, line_color=TEAL, fillcolor="rgba(0,180,216,0.12)"
        )
        fig.update_layout(**PL, height=340, xaxis_title="", yaxis_title="Dias")
        fig.update_xaxes(tickangle=-35, tickfont_size=9)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown(
            '<div class="sec-title">Distribuição por Caráter</div>',
            unsafe_allow_html=True,
        )
        car = df["carater_internacao"].value_counts().reset_index()
        car.columns = ["carater", "n"]
        fig2 = px.pie(
            car, values="n", names="carater", color_discrete_sequence=COLORS, hole=0.6
        )
        fig2.update_traces(
            textinfo="label+percent", textfont_size=10, textfont_family="IBM Plex Mono"
        )
        fig2.update_layout(**PL, height=340, showlegend=False)
        # margin=dict(t=20,b=20,l=20,r=20))
        st.plotly_chart(fig2, use_container_width=True)

    # Gráficos linha 2
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown(
            '<div class="sec-title">Custo Médio × Dias de InternaçãoS</div>',
            unsafe_allow_html=True,
        )
        fig3 = px.scatter(
            dim_dg,
            x="dias_medio",
            y="custo_medio",
            size="total_internacoes",
            text="grupo_diagnostico",
            color="taxa_obito",
            color_continuous_scale=[[0, "#0d2233"], [0.5, TEAL], [1.0, RED]],
            labels={
                "dias_medio": "Dias Médios",
                "custo_medio": "Custo Médio (R$)",
                "taxa_obito": "Óbito (%)",
            },
            size_max=40,
        )
        fig3.update_traces(
            textposition="top center",
            textfont_size=8,
            textfont_family="IBM Plex Mono",
            textfont_color="#4a7a94",
        )
        fig3.update_layout(**PL, height=340)
        fig3.update_yaxes(tickformat=",.0f", tickprefix="R$ ")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.markdown(
            '<div class="sec-title">Internações por Faixa Etária e Sexo</div>',
            unsafe_allow_html=True,
        )
        ordem_fx = [
            "< 1 ano",
            "1-4 anos",
            "5-14 anos",
            "15-29 anos",
            "30-44 anos",
            "45-59 anos",
            "60-74 anos",
            "75+ anos",
        ]
        fx = df.groupby(["faixa_etaria", "sexo"]).size().reset_index(name="n")
        fig4 = px.bar(
            fx,
            x="faixa_etaria",
            y="n",
            color="sexo",
            barmode="group",
            category_orders={"faixa_etaria": ordem_fx},
            color_discrete_map={"M": TEAL, "F": PURPLE},
            labels={"n": "Internações", "faixa_etaria": "", "sexo": "Sexo"},
        )
        fig4.update_layout(**PL, height=340, legend=dict(bgcolor="rgba(0,0,0,0)"))
        fig4.update_xaxes(tickangle=-30, tickfont_size=9)
        st.plotly_chart(fig4, use_container_width=True)

    # Top 10 CIDs
    st.markdown(
        '<div class="sec-title">Top 10 CIDs por Volume de Internações</div>',
        unsafe_allow_html=True,
    )
    top_cid = dim_dg.sort_values("total_internacoes", ascending=False).head(10)
    fig5 = go.Figure()
    fig5.add_trace(
        go.Bar(
            x=top_cid["total_internacoes"],
            y=top_cid["desc_cid"],
            orientation="h",
            marker=dict(
                color=top_cid["taxa_obito"],
                colorscale=[[0, "#0d2233"], [0.5, TEAL], [1.0, RED]],
                showscale=True,
                colorbar=dict(
                    title="Óbito %",
                    tickfont=dict(color="#4a7a94", family="IBM Plex Mono"),
                ),
            ),
            text=top_cid["total_internacoes"],
            textposition="outside",
            textfont=dict(family="IBM Plex Mono", size=10, color="#7aa8bf"),
        )
    )
    fig5.update_layout(
        **PL,
        height=340,
        xaxis_title="Internações",
        yaxis_title="",
        yaxis_categoryorder="total ascending",
    )
    st.plotly_chart(fig5, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: REGRESSÃO
# ══════════════════════════════════════════════
elif page == "📊 Regressão":

    st.markdown(
        """
    <div class="main-header">
        <h1>📊 <span>Regressão</span> — Tempo de Internação</h1>
        <div class="sub">Ridge Regression ·
         Previsão de dias internado com base em diagnóstico e perfil do paciente</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["PERFORMANCE", "SIMULADOR", "RESÍDUOS"])

    with tab1:
        m = reg_result["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        for col, (accent, val, lbl) in zip(
            [c1, c2, c3, c4],
            [
                (GREEN, f"{m['r2_test']:.4f}", "R² (Teste)"),
                (TEAL, f"{m['rmse_test']:.2f} d", "RMSE"),
                (AMBER, f"{m['mae_test']:.2f} d", "MAE"),
                (
                    RED if m["mape_test"] > 30 else GREEN,
                    f"{m['mape_test']:.1f}%",
                    "MAPE",
                ),
            ],
        ):
            with col:
                st.markdown(
                    f"""
                <div class="kpi-card" style="--accent:{accent};">
                    <div class="kpi-lbl">{lbl}</div>
                    <div class="kpi-val" style="color:{accent};">{val}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        st.markdown("")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown(
                '<div class="sec-title">Importância das Features</div>',
                unsafe_allow_html=True,
            )
            coef = reg_result["coef_df"]
            colors_coef = [RED if c < 0 else TEAL for c in coef["coeficiente"]]
            fig = go.Figure(
                go.Bar(
                    x=coef["abs_coef"],
                    y=coef["feature"],
                    orientation="h",
                    marker_color=colors_coef,
                    opacity=0.85,
                )
            )
            fig.update_layout(
                **PL,
                height=360,
                xaxis_title="|Coeficiente|",
                yaxis_categoryorder="total ascending",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown(
                '<div class="sec-title">Real vs. Previsto (dias)</div>',
                unsafe_allow_html=True,
            )
            res = reg_result["results_df"]
            sample = res.sample(min(500, len(res)), random_state=42)
            fig2 = go.Figure()
            fig2.add_trace(
                go.Scatter(
                    x=sample["dias_real"],
                    y=sample["dias_previsto"],
                    mode="markers",
                    marker=dict(color=TEAL, opacity=0.35, size=4),
                    name="Internações",
                )
            )
            lim = max(sample["dias_real"].max(), sample["dias_previsto"].max())
            fig2.add_trace(
                go.Scatter(
                    x=[0, lim],
                    y=[0, lim],
                    mode="lines",
                    line=dict(color=GREEN, dash="dash", width=1.5),
                    name="Ideal",
                )
            )
            fig2.update_layout(
                **PL,
                height=360,
                xaxis_title="Real (dias)",
                yaxis_title="Previsto (dias)",
                legend=dict(bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.markdown(
            '<div class="sec-title">Configure o Paciente</div>', unsafe_allow_html=True
        )

        grupos = sorted(df["grupo_diagnostico"].unique())
        ufs = sorted(df["uf"].unique())
        caraters = sorted(df["carater_internacao"].unique())
        naturezas = sorted(df["natureza_juridica"].unique())

        FAIXAS_MAPA = {
            "< 1 ano": 0,
            "1-4 anos": 1,
            "5-14 anos": 2,
            "15-29 anos": 3,
            "30-44 anos": 4,
            "45-59 anos": 5,
            "60-74 anos": 6,
            "75+ anos": 7,
        }

        c1, c2, c3 = st.columns(3)
        with c1:
            sim_idade = st.slider("Idade", 0, 100, 55)
            sim_faixa = st.selectbox("Faixa Etária", list(FAIXAS_MAPA.keys()), index=5)
            sim_sexo = st.radio("Sexo", ["M", "F"], horizontal=True)
        with c2:
            sim_grupo = st.selectbox("Grupo Diagnóstico", grupos)
            sim_carater = st.selectbox("Caráter", caraters)
            sim_nat = st.selectbox("Natureza Jurídica", naturezas)
        with c3:
            sim_uf = st.selectbox("UF", ufs)
            sim_grav = st.slider("Gravidade Estimada (0–1)", 0.0, 1.0, 0.45, 0.01)
            uf_info = ESTADOS_UF.get(sim_uf, {})
            sim_pib = uf_info.get("pib_pc", 30000)
            st.markdown(
                f"""<div class="kpi-sub" style="margin-top:1rem;">
                PIB pc {sim_uf}: {fmt_brl(sim_pib)}
                </div>""",
                unsafe_allow_html=True,
            )

        if st.button("▶ PREVER INTERNAÇÃO"):
            pred_dias = predict_dias(
                idade=sim_idade,
                faixa_ord=FAIXAS_MAPA[sim_faixa],
                sexo=sim_sexo,
                grupo=sim_grupo,
                carater=sim_carater,
                natureza=sim_nat,
                uf=sim_uf,
                gravidade=sim_grav,
                pib_pc=sim_pib,
                reg_result=reg_result,
            )
            custo_est = pred_dias * np.random.uniform(400, 750)

            # Comparativo com grupo
            med_grupo = df[df["grupo_diagnostico"] == sim_grupo][
                "dias_internacao"
            ].median()
            diff_pct = ((pred_dias - med_grupo) / med_grupo) * 100

            st.markdown(
                f"""
            <div class="predict-box">
                <div style="font-size:0.72rem;
                color:#4a7a94; font-family:'IBM Plex Mono';
                     text-transform:uppercase;
                       letter-spacing:0.15em; margin-bottom:0.5rem;">
                    Tempo de Internação Estimado
                </div>
                <div class="dias">{pred_dias:.0f}</div>
                <div class="dias-lbl">dias de internação</div>
                <div class="custo-est">Custo estimado: {fmt_brl(custo_est)}</div>
                <hr style="border-color:#0d2233; margin: 1rem 0;">
                <div style="font-size:0.8rem; color:#4a7a94;
                font-family:'IBM Plex Mono';">
                    Mediana do grupo
                    <strong style="color:#e8f4f8;">{sim_grupo}</strong>:
                      {med_grupo:.1f} dias &nbsp;|&nbsp;
                    <span style="color:{'#ef4444' if diff_pct > 20 else '#34d399'};">
                        {'+' if diff_pct >= 0 else ''}{diff_pct:.1f}%
                         em relação à mediana
                    </span>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    with tab3:
        res = reg_result["results_df"]
        ca, cb = st.columns(2)
        with ca:
            st.markdown(
                '<div class="sec-title">Distribuição dos Resíduos</div>',
                unsafe_allow_html=True,
            )
            fig = px.histogram(
                res, x="residuo", nbins=50, color_discrete_sequence=[TEAL], opacity=0.75
            )
            fig.add_vline(x=0, line_dash="dash", line_color=RED, line_width=1.5)
            fig.update_layout(
                **PL, height=300, xaxis_title="Resíduo (dias)", yaxis_title="Freq."
            )
            st.plotly_chart(fig, use_container_width=True)
        with cb:
            st.markdown(
                '<div class="sec-title">Erro Médio por Grupo Diagnóstico</div>',
                unsafe_allow_html=True,
            )
            err = (
                res.groupby("grupo")["erro_pct"]
                .apply(lambda x: x.abs().mean())
                .sort_values()
            )
            colors_err = [
                RED if v > 40 else (AMBER if v > 25 else GREEN) for v in err.values
            ]
            fig2 = go.Figure(
                go.Bar(
                    x=err.values, y=err.index, orientation="h", marker_color=colors_err
                )
            )
            fig2.update_layout(**PL, height=300, xaxis_title="MAPE (%)")
            st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: PERFIS DE PACIENTES
# ══════════════════════════════════════════════
elif page == "👥 Perfis de Pacientes":

    st.markdown(
        """
    <div class="main-header">
        <h1>👥 <span>Perfis de Pacientes</span> — Clusterização K-Means</h1>
        <div class="sub">Agrupamento por idade, diagnóstico,
          tempo de internação e gravidade · Alocação de recursos</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    cs = clust_result["cluster_stats"]

    # Elbow + scatter
    col_a, col_b = st.columns([2, 3])
    with col_a:
        st.markdown(
            '<div class="sec-title">Método do Cotovelo</div>', unsafe_allow_html=True
        )
        fig_elbow = go.Figure(
            go.Scatter(
                x=clust_result["k_range"],
                y=clust_result["inertias"],
                mode="lines+markers",
                line=dict(color=TEAL, width=2),
                marker=dict(size=7, color=TEAL, symbol="square"),
            )
        )
        fig_elbow.add_vline(
            x=n_clusters,
            line_dash="dot",
            line_color=GREEN,
            annotation_text=f"k={n_clusters}",
            annotation_font_color=GREEN,
        )
        fig_elbow.update_layout(
            **PL, height=260, xaxis_title="k", yaxis_title="Inércia"
        )
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col_b:
        st.markdown(
            '<div class="sec-title">Perfis: Idade × Dias Internação</div>',
            unsafe_allow_html=True,
        )
        sample_cl = df_cl.sample(min(800, len(df_cl)), random_state=42)
        fig_sc = px.scatter(
            sample_cl,
            x="idade",
            y="dias_internacao",
            color="perfil",
            color_discrete_map=PERFIL_COLORS,
            opacity=0.5,
            size_max=6,
            labels={"idade": "Idade", "dias_internacao": "Dias", "perfil": "Perfil"},
        )
        fig_sc.update_traces(marker_size=4)
        fig_sc.update_layout(
            **PL, height=260, legend=dict(bgcolor="rgba(0,0,0,0)", font_size=10)
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    # Cards por perfil
    st.markdown(
        '<div class="sec-title">Descrição dos Perfis</div>', unsafe_allow_html=True
    )
    perfis_order = [
        "Jovem Agudo",
        "Crônico Adulto",
        "Idoso Grave",
        "Obstétrico",
        "Oncológico",
    ]
    cs_ord = cs[cs["perfil"].isin(perfis_order)].copy()
    cs_ord["_ord"] = cs_ord["perfil"].map({p: i for i, p in enumerate(perfis_order)})
    cs_ord = cs_ord.sort_values("_ord")

    cols_p = st.columns(min(5, len(cs_ord)))
    for col_p, (_, row) in zip(cols_p, cs_ord.iterrows()):
        perfil = row["perfil"]
        cor = PERFIL_COLORS.get(perfil, TEAL)
        with col_p:
            st.markdown(
                f"""
            <div class="kpi-card" style="--accent:{cor}; text-align:left;">
                <span class="perfil-badge" style="background:rgba(0,0,0,0.3);
                      color:{cor}; border:1px solid {cor}40;">{perfil}</span>
                <div style="margin-top:0.8rem; font-family:'IBM Plex Mono';
                     font-size:0.78rem; color:#7aa8bf; line-height:2;">
                    <span style="color:#4a7a94;">Pacientes:
                    </span> {int(row['n_pacientes'])}<br>
                    <span style="color:#4a7a94;">Idade média:
                    </span> {row['idade_media']:.0f} anos<br>
                    <span style="color:#4a7a94;">Dias médios:
                    </span> {row['dias_medio']:.1f}<br>
                    <span style="color:#4a7a94;">Custo médio:
                    </span> {fmt_brl(row['custo_medio'])}<br>
                    <span style="color:#4a7a94;">Taxa óbito:</span>
                    <span style="color:
                    {'#ef4444' if row['taxa_obito']>5 else '#34d399'};">
                        {row['taxa_obito']:.1f}%
                    </span><br>
                    <span style="color:#4a7a94;">Gravidade:
                    </span> {row['gravidade_media']:.2f}<br>
                    <span style="color:#4a7a94;">Diag. top:</span> {row['grupo_top']}
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    # Radar
    st.markdown(
        '<div class="sec-title">Radar Comparativo de Perfis</div>',
        unsafe_allow_html=True,
    )
    radar_vars = [
        "idade_media",
        "dias_medio",
        "custo_medio",
        "taxa_obito",
        "gravidade_media",
    ]
    radar_labels = ["Idade", "Dias", "Custo", "Óbito %", "Gravidade"]
    fig_radar = go.Figure()
    for _, row in cs_ord.iterrows():
        vals = [row[v] for v in radar_vars]
        # normalizar 0-1
        maxes = cs_ord[radar_vars].max()
        vals_n = [vals[i] / (maxes.iloc[i] + 1e-9) for i in range(len(vals))]
        cor = PERFIL_COLORS.get(row["perfil"], TEAL)
        fig_radar.add_trace(
            go.Scatterpolar(
                r=vals_n + [vals_n[0]],
                theta=radar_labels + [radar_labels[0]],
                name=row["perfil"],
                line=dict(color=cor, width=2),
                fill="toself",
                fillcolor=f"{cor}18",
            )
        )
    fig_radar.update_layout(
        **{k: v for k, v in PL.items() if k not in ("xaxis", "yaxis")},
        height=380,
        polar=dict(
            bgcolor="#080d13",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickfont=dict(color="#4a7a94", size=9),
                gridcolor="#0d2233",
                linecolor="#0d2233",
            ),
            angularaxis=dict(
                tickfont=dict(color="#7aa8bf", size=10, family="IBM Plex Mono"),
                gridcolor="#0d2233",
                linecolor="#0d2233",
            ),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)", font=dict(family="IBM Plex Mono", size=10)
        ),
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ══════════════════════════════════════════════
# PAGE: ANÁLISE POR UF
# ══════════════════════════════════════════════
elif page == "🗺️ Análise por UF":

    st.markdown(
        """
    <div class="main-header">
        <h1>🗺️ Análise por <span>Unidade Federativa</span></h1>
        <div class="sub">Comparativo regional ·
          Custo, tempo de internação e mortalidade por UF</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Choropleth-like: barras por UF
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            '<div class="sec-title">Dias Médios por UF</div>', unsafe_allow_html=True
        )
        uf_ord = dim_uf.sort_values("dias_medio", ascending=False)
        fig = go.Figure(
            go.Bar(
                x=uf_ord["uf"],
                y=uf_ord["dias_medio"],
                marker=dict(
                    color=uf_ord["dias_medio"],
                    colorscale=[[0, "#0d2233"], [0.5, TEAL], [1.0, RED]],
                    showscale=False,
                ),
                text=uf_ord["dias_medio"].round(1),
                textposition="outside",
                textfont=dict(family="IBM Plex Mono", size=9, color="#7aa8bf"),
            )
        )
        fig.update_layout(**PL, height=320, xaxis_title="UF", yaxis_title="Dias")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown(
            '<div class="sec-title">Taxa de Óbito por UF (%)</div>',
            unsafe_allow_html=True,
        )
        uf_ob = dim_uf.sort_values("taxa_obito", ascending=False)
        fig2 = go.Figure(
            go.Bar(
                x=uf_ob["uf"],
                y=uf_ob["taxa_obito"],
                marker=dict(
                    color=uf_ob["taxa_obito"],
                    colorscale=[[0, "#0d2233"], [0.5, AMBER], [1.0, RED]],
                    showscale=False,
                ),
                text=uf_ob["taxa_obito"].round(2),
                textposition="outside",
                textfont=dict(family="IBM Plex Mono", size=9, color="#7aa8bf"),
            )
        )
        fig2.update_layout(**PL, height=320, xaxis_title="UF", yaxis_title="Óbito (%)")
        st.plotly_chart(fig2, use_container_width=True)

    # PIB vs Custo
    st.markdown(
        '<div class="sec-title">PIB per Capita × Custo Médio de Internação</div>',
        unsafe_allow_html=True,
    )
    fig3 = px.scatter(
        dim_uf,
        x="pib_pc",
        y="custo_medio",
        color="regiao",
        size="total_internacoes",
        text="uf",
        size_max=35,
        color_discrete_sequence=COLORS,
        labels={
            "pib_pc": "PIB per Capita (R$)",
            "custo_medio": "Custo Médio AIH (R$)",
            "regiao": "Região",
        },
    )
    fig3.update_traces(
        textposition="top center",
        textfont_size=9,
        textfont_family="IBM Plex Mono",
        textfont_color="#4a7a94",
    )
    # trendline
    x_fit = np.linspace(dim_uf["pib_pc"].min(), dim_uf["pib_pc"].max(), 100)
    m_fit, b_fit = np.polyfit(dim_uf["pib_pc"], dim_uf["custo_medio"], 1)
    fig3.add_trace(
        go.Scatter(
            x=x_fit,
            y=m_fit * x_fit + b_fit,
            mode="lines",
            line=dict(color=GREEN, dash="dot", width=1.5),
            name="Tendência",
        )
    )
    fig3.update_layout(**PL, height=380, legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig3.update_xaxes(tickformat=",.0f", tickprefix="R$ ")
    fig3.update_yaxes(tickformat=",.0f", tickprefix="R$ ")
    st.plotly_chart(fig3, use_container_width=True)

    # Tabela
    st.markdown(
        '<div class="sec-title">Tabela Completa por UF</div>', unsafe_allow_html=True
    )
    show = dim_uf.copy()
    show["custo_medio"] = show["custo_medio"].apply(fmt_brl)
    show["custo_total"] = show["custo_total"].apply(fmt_brl)
    show["dias_medio"] = show["dias_medio"].round(2)
    show.columns = [
        "UF",
        "Região",
        "Internações",
        "Dias Médios",
        "Custo Total",
        "Custo Médio",
        "Óbito %",
        "PIB pc",
    ]
    st.dataframe(show, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
# PAGE: PIPELINE ETL
# ══════════════════════════════════════════════
elif page == "⚙️ Pipeline ETL":

    st.markdown(
        """
    <div class="main-header">
        <h1>⚙️ <span>Pipeline ETL</span></h1>
        <div class="sub">DATASUS/SIH · CID-10 ·
          Schema Estrela · SQLite Data Warehouse</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Arquitetura
    st.markdown(
        '<div class="sec-title">Arquitetura do Pipeline</div>', unsafe_allow_html=True
    )
    steps = [
        (
            "EXTRACT",
            "FTP DATASUS",
            "Acesso via ftp.datasus.gov.br/dissemin/publicos/SIHSUS/ (ou pysus). "
            "Arquivos RD*.DBC comprimidos por UF e competência. "
            "Simulação com 2000 AIHs, 20 CIDs, 15 UFs.",
        ),
        (
            "TRANSFORM",
            "CID-10 + Faixas",
            "Padronização de CIDs para capítulo e grupo."
            " Classificação em faixas etárias "
            "DATASUS (< 1 ano … 75+). Normalização Z-Score de dias,"
            " custo e idade. Feature engineering: "
            "custo_por_dia, log_dias, faixa_ord, gravidade_estimada.",
        ),
        (
            "LOAD",
            "DW SQLite",
            "Schema estrela: fato_internacoes (core) + "
            "dim_diagnostico + dim_uf + dim_tempo. "
            "Índices em cid_principal e uf para consultas analíticas.",
        ),
        (
            "REGRESS",
            "Ridge ML",
            "Ridge Regression (α=1.0) para prever dias de internação."
            " Features: idade, faixa, "
            "sexo, grupo CID, caráter, natureza jurídica, UF, gravidade, PIB pc.",
        ),
        (
            "CLUSTER",
            "K-Means",
            "Clusterização de pacientes em perfis "
            "(Jovem Agudo / Crônico / Idoso Grave / "
            "Obstétrico / Oncológico). Elbow method para escolha de k."
            " Auto-rotulação por score composto.",
        ),
        (
            "SERVE",
            "Streamlit",
            "Dashboard interativo: KPIs, boxplots,"
            " scatter, radar, simulador de internação, "
            "análise regional e perfis de pacientes para alocação de recursos.",
        ),
    ]
    for i, (tag, title, desc) in enumerate(steps):
        st.markdown(
            f"""
        <div class="pipe-step">
            <div>
                <span class="pipe-tag">{tag}</span>
            </div>
            <div>
                <div style="color:#e8f4f8; font-size:0.85rem; font-weight:600;
                     margin-bottom:0.2rem;">{title}</div>
                <div class="pipe-desc">{desc}</div>
            </div>
        </div>
        {'<div style="text-align:center;color:#0d2233;'
         'font-size:0.9rem;margin:0.1rem 0;">│</div>'
         if i < len(steps)-1 else ""}
        """,
            unsafe_allow_html=True,
        )

    # DW stats
    st.markdown(
        '<div class="sec-title">Data Warehouse — Tabelas</div>', unsafe_allow_html=True
    )
    conn = sqlite3.connect(DB_PATH)
    tables = ["fato_internacoes", "dim_diagnostico", "dim_uf", "dim_tempo"]
    tcols = st.columns(4)
    for col, table in zip(tcols, tables):
        try:
            n = pd.read_sql(f"SELECT COUNT(*) as n FROM {table}", conn)["n"][0]
            nc = len(pd.read_sql(f"SELECT * FROM {table} LIMIT 1", conn).columns)
            with col:
                st.markdown(
                    f"""
                <div class="kpi-card" style="--accent:{TEAL};">
                    <div class="kpi-lbl">{table}</div>
                    <div class="kpi-val" style="font-size:1.4rem;">{n}</div>
                    <div class="kpi-sub">{nc} colunas</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
        except Exception:
            pass
    conn.close()

    # Tabela de CIDs usados
    st.markdown(
        '<div class="sec-title">CIDs Mapeados no Sistema</div>', unsafe_allow_html=True
    )
    cid_df = pd.DataFrame(
        [
            {
                "CID": k,
                "Descrição": v["desc"],
                "Capítulo": v["capitulo"],
                "Dias Base": v["dias_base"],
            }
            for k, v in CIDS_ESPECIFICOS.items()
        ]
    )
    st.dataframe(cid_df, use_container_width=True, hide_index=True)

    # Sample
    st.markdown(
        '<div class="sec-title">Amostra — fato_internacoes</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)

    # Stack
    st.markdown('<div class="sec-title">Stack Técnico</div>', unsafe_allow_html=True)
    stack = [
        ["Linguagem", "Python 3.11"],
        ["ETL", "Pandas · NumPy"],
        ["DW", "SQLite (schema estrela — fato + 3 dims)"],
        ["ML — Regressão", "Scikit-learn Ridge (α=1.0) · StandardScaler"],
        ["ML — Cluster", "K-Means · Elbow Method · Auto-rotulação"],
        ["Codificação", "CID-10 (capítulos I–XIX) · Faixas DATASUS"],
        ["Visualização", "Plotly · Streamlit"],
        ["Fonte Real", "DATASUS FTP · pysus lib · Arquivos RD*.DBC"],
    ]
    st.table(pd.DataFrame(stack, columns=["Componente", "Tecnologia"]))
