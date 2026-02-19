"""
ETL Pipeline - Análise de Internações Hospitalares (DATASUS)
Extrai → Transforma (padroniza CIDs,
 faixas etárias, tempo internação) →
Carrega DW SQLite
"""

import pandas as pd
import numpy as np
import sqlite3
import os
import logging
from datetime import datetime, timedelta

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(_ROOT, "data", "datasus_dw.db")
DATA_PATH = os.path.join(_ROOT, "data")


# ─────────────────────────────────────────────
# TABELAS DE REFERÊNCIA (baseadas no DATASUS/CID-10)
# ─────────────────────────────────────────────

CAPITULOS_CID = {
    "I": {
        "desc": "Doenças Infecciosas e Parasitárias",
        "grupo": "Infecciosas",
        "gravidade_base": 0.35,
    },
    "II": {
        "desc": "Neoplasias (Tumores)",
        "grupo": "Neoplasias",
        "gravidade_base": 0.72,
    },
    "III": {
        "desc": "Doenças do Sangue",
        "grupo": "Hematológicas",
        "gravidade_base": 0.45,
    },
    "IV": {
        "desc": "Doenças Endócrinas e Metabólicas",
        "grupo": "Endócrinas",
        "gravidade_base": 0.40,
    },
    "V": {"desc": "Transtornos Mentais", "grupo": "Mentais", "gravidade_base": 0.30},
    "VI": {
        "desc": "Doenças do Sistema Nervoso",
        "grupo": "Neurológicas",
        "gravidade_base": 0.60,
    },
    "IX": {
        "desc": "Doenças do Aparelho Circulatório",
        "grupo": "Circulatório",
        "gravidade_base": 0.68,
    },
    "X": {
        "desc": "Doenças do Aparelho Respiratório",
        "grupo": "Respiratório",
        "gravidade_base": 0.50,
    },
    "XI": {
        "desc": "Doenças do Aparelho Digestivo",
        "grupo": "Digestivo",
        "gravidade_base": 0.42,
    },
    "XIII": {
        "desc": "Doenças Osteomusculares",
        "grupo": "Osteomusculares",
        "gravidade_base": 0.38,
    },
    "XIV": {
        "desc": "Doenças do Aparelho Geniturinário",
        "grupo": "Geniturinário",
        "gravidade_base": 0.43,
    },
    "XIX": {
        "desc": "Lesões e Causas Externas",
        "grupo": "Trauma",
        "gravidade_base": 0.55,
    },
    "XV": {
        "desc": "Gravidez, Parto e Puerpério",
        "grupo": "Obstétrico",
        "gravidade_base": 0.20,
    },
    "XVI": {
        "desc": "Afecções Perinatais",
        "grupo": "Perinatal",
        "gravidade_base": 0.65,
    },
    "XVIII": {
        "desc": "Sintomas e Sinais Mal Definidos",
        "grupo": "Indefinidos",
        "gravidade_base": 0.25,
    },
}

CIDS_ESPECIFICOS = {
    "J18": {"desc": "Pneumonia", "capitulo": "X", "dias_base": 7},
    "I21": {"desc": "Infarto Agudo do Miocárdio", "capitulo": "IX", "dias_base": 10},
    "I64": {"desc": "Acidente Vascular Cerebral", "capitulo": "IX", "dias_base": 14},
    "C34": {"desc": "Neoplasia Maligna do Pulmão", "capitulo": "II", "dias_base": 18},
    "C50": {"desc": "Neoplasia Maligna da Mama", "capitulo": "II", "dias_base": 8},
    "K35": {"desc": "Apendicite Aguda", "capitulo": "XI", "dias_base": 3},
    "S72": {"desc": "Fratura do Fêmur", "capitulo": "XIX", "dias_base": 12},
    "A09": {"desc": "Diarreia e Gastroenterite", "capitulo": "I", "dias_base": 4},
    "E11": {"desc": "Diabetes Mellitus tipo 2", "capitulo": "IV", "dias_base": 6},
    "N18": {"desc": "Doença Renal Crônica", "capitulo": "XIV", "dias_base": 9},
    "J44": {"desc": "DPOC", "capitulo": "X", "dias_base": 8},
    "F20": {"desc": "Esquizofrenia", "capitulo": "V", "dias_base": 25},
    "G40": {"desc": "Epilepsia", "capitulo": "VI", "dias_base": 5},
    "O80": {"desc": "Parto Normal", "capitulo": "XV", "dias_base": 2},
    "O82": {"desc": "Parto por Cesárea", "capitulo": "XV", "dias_base": 3},
    "P07": {"desc": "Prematuridade", "capitulo": "XVI", "dias_base": 21},
    "I50": {"desc": "Insuficiência Cardíaca", "capitulo": "IX", "dias_base": 9},
    "A41": {"desc": "Septicemia", "capitulo": "I", "dias_base": 15},
    "M16": {"desc": "Coxartrose (Quadril)", "capitulo": "XIII", "dias_base": 7},
    "R55": {"desc": "Síncope e Colapso", "capitulo": "XVIII", "dias_base": 3},
}

ESTADOS_UF = {
    "SP": {"regiao": "Sudeste", "pop": 46649132, "pib_pc": 58293},
    "RJ": {"regiao": "Sudeste", "pop": 17463349, "pib_pc": 43798},
    "MG": {"regiao": "Sudeste", "pop": 21411923, "pib_pc": 32912},
    "RS": {"regiao": "Sul", "pop": 11466630, "pib_pc": 45718},
    "PR": {"regiao": "Sul", "pop": 11597484, "pib_pc": 42345},
    "SC": {"regiao": "Sul", "pop": 7762154, "pib_pc": 48329},
    "BA": {"regiao": "Nordeste", "pop": 14985284, "pib_pc": 18234},
    "CE": {"regiao": "Nordeste", "pop": 9187103, "pib_pc": 16891},
    "PE": {"regiao": "Nordeste", "pop": 9674793, "pib_pc": 19234},
    "AM": {"regiao": "Norte", "pop": 4269995, "pib_pc": 21345},
    "PA": {"regiao": "Norte", "pop": 8777124, "pib_pc": 15234},
    "GO": {"regiao": "Centro-Oeste", "pop": 7206589, "pib_pc": 35789},
    "DF": {"regiao": "Centro-Oeste", "pop": 3094325, "pib_pc": 85234},
    "MT": {"regiao": "Centro-Oeste", "pop": 3784239, "pib_pc": 56782},
    "MS": {"regiao": "Centro-Oeste", "pop": 2839188, "pib_pc": 43210},
}

TIPOS_HOSPITAL = [
    "Hospital Geral",
    "Hospital Especializado",
    "UPA",
    "Hospital Universitário",
    "Santa Casa",
]
NATUREZA = [
    "Público Federal",
    "Público Estadual",
    "Público Municipal",
    "Privado Conveniado",
    "Privado Puro",
]
CARATER = ["Eletivo", "Urgência", "Acidente", "Outros"]


# ─────────────────────────────────────────────
# EXTRACT
# ─────────────────────────────────────────────
def extract_datasus(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Simula extração de dados do DATASUS (SIH - Sistema de Informações Hospitalares).
    Em produção: acessar via FTP ftp.datasus.gov.br/dissemin/publicos/SIHSUS/
    ou pysus: pip install pysus
    """
    logger.info(f"Extraindo dados DATASUS (simulado) — {n_samples} internações...")
    np.random.seed(seed)

    cids = list(CIDS_ESPECIFICOS.keys())
    ufs = list(ESTADOS_UF.keys())
    uf_pesos = [
        0.18,
        0.12,
        0.10,
        0.07,
        0.07,
        0.05,
        0.07,
        0.05,
        0.05,
        0.03,
        0.04,
        0.04,
        0.04,
        0.05,
        0.04,
    ]

    registros = []
    data_inicio_base = datetime(2023, 1, 1)

    for i in range(n_samples):
        cid = np.random.choice(cids)
        cid_info = CIDS_ESPECIFICOS[cid]
        capitulo = CAPITULOS_CID[cid_info["capitulo"]]

        uf = np.random.choice(ufs, p=uf_pesos)
        uf_info = ESTADOS_UF[uf]

        # Perfil do paciente
        idade = int(np.clip(np.random.exponential(45), 0, 100))
        sexo = np.random.choice(["M", "F"], p=[0.48, 0.52])

        # Ajuste para CIDs obstétricos
        if cid_info["capitulo"] == "XV":
            idade = int(np.clip(np.random.normal(28, 7), 15, 50))
            sexo = "F"
        if cid_info["capitulo"] == "XVI":
            idade = 0

        faixa_etaria = _faixa_etaria(idade)

        # Tempo de internação (modelado)
        dias_base = cid_info["dias_base"]
        fator_idade = 1 + max(0, (idade - 50) / 100)
        fator_gravidade = capitulo["gravidade_base"]
        fator_uf = (
            1 - (uf_info["pib_pc"] - 15000) / 200000
        )  # regiões mais ricas têm menor tempo
        fator_uf = np.clip(fator_uf, 0.85, 1.20)

        dias_internacao = max(
            1,
            int(
                np.random.gamma(
                    shape=2.0,
                    scale=dias_base
                    * fator_idade
                    * (1 + fator_gravidade * 0.5)
                    * fator_uf
                    / 2,
                )
            ),
        )

        # Custo AIH
        custo_base = dias_internacao * np.random.uniform(350, 850)
        custo_base *= 1 + fator_gravidade * 0.8
        custo_base *= np.random.uniform(0.85, 1.20)
        custo_aih = round(custo_base, 2)

        # Outros campos
        tipo_hospital = np.random.choice(
            TIPOS_HOSPITAL, p=[0.45, 0.20, 0.12, 0.13, 0.10]
        )
        natureza = np.random.choice(NATUREZA, p=[0.12, 0.28, 0.20, 0.25, 0.15])
        carater = np.random.choice(CARATER, p=[0.35, 0.50, 0.10, 0.05])
        obito = 1 if np.random.random() < (fator_gravidade * 0.12 * fator_idade) else 0

        data_inter = data_inicio_base + timedelta(days=np.random.randint(0, 365))
        mes = data_inter.month
        trimestre = f"Q{(mes - 1) // 3 + 1}"

        registros.append(
            {
                "id_aih": f"AIH{2023000000 + i}",
                "uf": uf,
                "regiao": uf_info["regiao"],
                "tipo_hospital": tipo_hospital,
                "natureza_juridica": natureza,
                "carater_internacao": carater,
                "cid_principal": cid,
                "desc_cid": cid_info["desc"],
                "capitulo_cid": cid_info["capitulo"],
                "grupo_diagnostico": capitulo["grupo"],
                "idade": idade,
                "faixa_etaria": faixa_etaria,
                "sexo": sexo,
                "dias_internacao": dias_internacao,
                "custo_aih": custo_aih,
                "obito": obito,
                "mes": mes,
                "trimestre": trimestre,
                "ano": 2023,
                "gravidade_estimada": round(fator_gravidade, 3),
                "pib_pc_uf": uf_info["pib_pc"],
                "data_internacao": data_inter.strftime("%Y-%m-%d"),
                "fonte": "DATASUS/SIH (simulado)",
            }
        )

    df = pd.DataFrame(registros)
    logger.info(f"Extração concluída: {len(df)} registros")
    return df


def _faixa_etaria(idade: int) -> str:
    if idade < 1:
        return "< 1 ano"
    if idade < 5:
        return "1-4 anos"
    if idade < 15:
        return "5-14 anos"
    if idade < 30:
        return "15-29 anos"
    if idade < 45:
        return "30-44 anos"
    if idade < 60:
        return "45-59 anos"
    if idade < 75:
        return "60-74 anos"
    return "75+ anos"


# ─────────────────────────────────────────────
# TRANSFORM
# ─────────────────────────────────────────────
def transform(df: pd.DataFrame) -> dict:
    logger.info("Transformando dados...")
    df = df.copy()

    # Normalização numérica
    for col in ["dias_internacao", "custo_aih", "idade"]:
        mu, sigma = df[col].mean(), df[col].std()
        df[f"{col}_norm"] = (df[col] - mu) / (sigma + 1e-9)

    # Feature: custo por dia
    df["custo_por_dia"] = df["custo_aih"] / df["dias_internacao"]

    # Log transform (para regressão)
    df["log_dias"] = np.log1p(df["dias_internacao"])
    df["log_custo"] = np.log1p(df["custo_aih"])

    # Encoding ordinal de faixa etária
    ordem_faixas = [
        "< 1 ano",
        "1-4 anos",
        "5-14 anos",
        "15-29 anos",
        "30-44 anos",
        "45-59 anos",
        "60-74 anos",
        "75+ anos",
    ]
    df["faixa_ord"] = df["faixa_etaria"].map({f: i for i, f in enumerate(ordem_faixas)})

    # ── Dimensão Diagnóstico ──
    dim_diag = (
        df.groupby(["cid_principal", "desc_cid", "grupo_diagnostico", "capitulo_cid"])
        .agg(
            total_internacoes=("id_aih", "count"),
            dias_medio=("dias_internacao", "mean"),
            custo_medio=("custo_aih", "mean"),
            taxa_obito=("obito", "mean"),
            idade_media=("idade", "mean"),
        )
        .reset_index()
    )
    dim_diag["dias_medio"] = dim_diag["dias_medio"].round(2)
    dim_diag["custo_medio"] = dim_diag["custo_medio"].round(2)
    dim_diag["taxa_obito"] = (dim_diag["taxa_obito"] * 100).round(2)

    # ── Dimensão UF ──
    dim_uf = (
        df.groupby(["uf", "regiao"])
        .agg(
            total_internacoes=("id_aih", "count"),
            dias_medio=("dias_internacao", "mean"),
            custo_total=("custo_aih", "sum"),
            custo_medio=("custo_aih", "mean"),
            taxa_obito=("obito", "mean"),
            pib_pc=("pib_pc_uf", "first"),
        )
        .reset_index()
    )
    dim_uf["taxa_obito"] = (dim_uf["taxa_obito"] * 100).round(2)

    # ── Dimensão Tempo ──
    dim_tempo = (
        df.groupby(["ano", "mes", "trimestre"])
        .agg(
            total=("id_aih", "count"),
            dias_medio=("dias_internacao", "mean"),
            custo_medio=("custo_aih", "mean"),
            obitos=("obito", "sum"),
        )
        .reset_index()
    )

    # ── Fato Principal ──
    fato_cols = [
        "id_aih",
        "uf",
        "regiao",
        "tipo_hospital",
        "natureza_juridica",
        "carater_internacao",
        "cid_principal",
        "desc_cid",
        "grupo_diagnostico",
        "capitulo_cid",
        "idade",
        "faixa_etaria",
        "faixa_ord",
        "sexo",
        "dias_internacao",
        "log_dias",
        "custo_aih",
        "log_custo",
        "custo_por_dia",
        "dias_internacao_norm",
        "custo_aih_norm",
        "idade_norm",
        "obito",
        "gravidade_estimada",
        "pib_pc_uf",
        "mes",
        "trimestre",
        "ano",
        "data_internacao",
        "fonte",
    ]
    fato = df[fato_cols]

    logger.info("Transformação concluída.")
    return {
        "fato_internacoes": fato,
        "dim_diagnostico": dim_diag,
        "dim_uf": dim_uf,
        "dim_tempo": dim_tempo,
    }


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
def load(transformed: dict) -> None:
    logger.info("Carregando no DW SQLite...")
    os.makedirs(DATA_PATH, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    for table, df in transformed.items():
        df.to_sql(table, conn, if_exists="replace", index=False)
    conn.close()
    logger.info(f"DW salvo em: {DB_PATH}")


# ─────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────
def run_pipeline(n_samples: int = 2000) -> dict:
    raw = extract_datasus(n_samples=n_samples)
    transformed = transform(raw)
    load(transformed)
    logger.info("Pipeline ETL finalizado!")
    return transformed


if __name__ == "__main__":
    run_pipeline()
