"""
ML Models - Regressão Linear (tempo internação) + K-Means (perfis de pacientes)
"""

import pandas as pd
import numpy as np
import sqlite3
import os
import joblib
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings("ignore")

_ROOT = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(_ROOT, "data", "datasus_dw.db")
MODEL_PATH = os.path.join(_ROOT, "data")

PERFIL_LABELS = {
    0: ("Jovem Agudo", "#3fb950", "Internações breves, baixo custo, pouco óbito"),
    1: ("Crônico Adulto", "#58a6ff", "Doenças crônicas, internação moderada"),
    2: (
        "Idoso Grave",
        "#f85149",
        "Alta gravidade, longa internação, maior mortalidade",
    ),
    3: ("Obstétrico", "#d2a8ff", "Parto e complicações gestacionais"),
    4: ("Oncológico", "#ffa657", "Neoplasias, internação prolongada e alto custo"),
}


def load_from_dw() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM fato_internacoes", conn)
    conn.close()
    return df


# ─────────────────────────────────────────────
# REGRESSÃO: tempo de internação
# ─────────────────────────────────────────────
def train_regression(df: pd.DataFrame) -> dict:
    df = df.copy()

    le_grupo = LabelEncoder()
    le_carater = LabelEncoder()
    le_sexo = LabelEncoder()
    le_uf = LabelEncoder()
    le_natureza = LabelEncoder()

    df["grupo_enc"] = le_grupo.fit_transform(df["grupo_diagnostico"])
    df["carater_enc"] = le_carater.fit_transform(df["carater_internacao"])
    df["sexo_enc"] = le_sexo.fit_transform(df["sexo"])
    df["uf_enc"] = le_uf.fit_transform(df["uf"])
    df["natureza_enc"] = le_natureza.fit_transform(df["natureza_juridica"])

    features = [
        "idade",
        "faixa_ord",
        "sexo_enc",
        "grupo_enc",
        "carater_enc",
        "natureza_enc",
        "uf_enc",
        "gravidade_estimada",
        "pib_pc_uf",
    ]

    X = df[features]
    y_raw = df["dias_internacao"]
    y = np.log1p(y_raw)  # log-transform: melhora ajuste em dados assimétricos

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    y_test_raw = np.expm1(y_test)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_tr_s, y_train)

    y_pred_train_log = model.predict(X_tr_s)
    y_pred_test_log = model.predict(X_te_s)

    # Reverter para escala original
    y_pred_train = np.clip(np.expm1(y_pred_train_log), 1, None)  # noqa
    y_pred_test = np.clip(np.expm1(y_pred_test_log), 1, None)

    metrics = {
        "r2_train": round(r2_score(y_train, y_pred_train_log), 4),  # R² no espaço log
        "r2_test": round(r2_score(y_test, y_pred_test_log), 4),
        "rmse_test": round(np.sqrt(mean_squared_error(y_test_raw, y_pred_test)), 2),
        "mae_test": round(mean_absolute_error(y_test_raw, y_pred_test), 2),
        "mape_test": round(
            np.mean(np.abs((y_test_raw - y_pred_test) / (y_test_raw + 1))) * 100, 2
        ),
    }

    coef_df = pd.DataFrame(
        {
            "feature": features,
            "coeficiente": model.coef_,
            "abs_coef": np.abs(model.coef_),
        }
    ).sort_values("abs_coef", ascending=False)

    results_df = pd.DataFrame(
        {
            "grupo": df.iloc[y_test.index]["grupo_diagnostico"].values,
            "uf": df.iloc[y_test.index]["uf"].values,
            "faixa_etaria": df.iloc[y_test.index]["faixa_etaria"].values,
            "dias_real": y_test_raw.values,
            "dias_previsto": np.round(y_pred_test, 1),
            "residuo": y_test_raw.values - y_pred_test,
            "erro_pct": ((y_test_raw.values - y_pred_test) / (y_test_raw.values + 1))
            * 100,
        }
    )

    artifacts = {
        "model": model,
        "scaler": scaler,
        "le_grupo": le_grupo,
        "le_carater": le_carater,
        "le_sexo": le_sexo,
        "le_uf": le_uf,
        "le_natureza": le_natureza,
    }
    os.makedirs(MODEL_PATH, exist_ok=True)
    joblib.dump(artifacts, os.path.join(MODEL_PATH, "reg_model.pkl"))

    return {
        **artifacts,
        "metrics": metrics,
        "coef_df": coef_df,
        "results_df": results_df,
        "features": features,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
    }


def predict_dias(
    idade, faixa_ord, sexo, grupo, carater, natureza, uf, gravidade, pib_pc, reg_result
) -> float:
    try:
        grupo_enc = reg_result["le_grupo"].transform([grupo])[0]
        carater_enc = reg_result["le_carater"].transform([carater])[0]
        sexo_enc = reg_result["le_sexo"].transform([sexo])[0]
        uf_enc = reg_result["le_uf"].transform([uf])[0]
        natureza_enc = reg_result["le_natureza"].transform([natureza])[0]
    except ValueError:
        grupo_enc = carater_enc = sexo_enc = uf_enc = natureza_enc = 0

    X = np.array(
        [
            [
                idade,
                faixa_ord,
                sexo_enc,
                grupo_enc,
                carater_enc,
                natureza_enc,
                uf_enc,
                gravidade,
                pib_pc,
            ]
        ]
    )
    X_s = reg_result["scaler"].transform(X)
    pred_log = float(reg_result["model"].predict(X_s)[0])
    return max(1.0, round(np.expm1(pred_log), 1))


# ─────────────────────────────────────────────
# CLUSTERIZAÇÃO: perfis de pacientes
# ─────────────────────────────────────────────
def cluster_pacientes(df: pd.DataFrame, n_clusters: int = 5) -> dict:
    df = df.copy()

    # Encoding
    df["sexo_enc"] = (df["sexo"] == "M").astype(int)
    df["obito_enc"] = df["obito"].astype(int)

    grupos_uniq = df["grupo_diagnostico"].unique()
    grupo_map = {g: i for i, g in enumerate(sorted(grupos_uniq))}
    df["grupo_enc"] = df["grupo_diagnostico"].map(grupo_map)

    features = [
        "idade",
        "dias_internacao",
        "custo_aih",
        "gravidade_estimada",
        "faixa_ord",
        "sexo_enc",
        "obito_enc",
        "grupo_enc",
    ]

    X = df[features].fillna(0)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    # Elbow
    inertias = []
    k_range = range(2, min(9, len(df)))
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_s)
        inertias.append(km.inertia_)

    km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km_final.fit(X_s)
    df["cluster"] = km_final.labels_

    # Stats por cluster
    cluster_stats = (
        df.groupby("cluster")
        .agg(
            n_pacientes=("id_aih", "count"),
            idade_media=("idade", "mean"),
            dias_medio=("dias_internacao", "mean"),
            custo_medio=("custo_aih", "mean"),
            taxa_obito=("obito", "mean"),
            gravidade_media=("gravidade_estimada", "mean"),
            grupo_top=("grupo_diagnostico", lambda x: x.value_counts().index[0]),
        )
        .reset_index()
    )
    cluster_stats["taxa_obito"] = (cluster_stats["taxa_obito"] * 100).round(2)

    # Auto-rotulação por gravidade + dias
    score = (
        cluster_stats["dias_medio"] * 0.5
        + cluster_stats["gravidade_media"] * 20
        + cluster_stats["taxa_obito"] * 0.3
    )
    rank = score.rank(method="first").astype(int) - 1
    label_keys = {
        0: "Jovem Agudo",
        1: "Crônico Adulto",
        2: "Idoso Grave",
        3: "Obstétrico",
        4: "Oncológico",
    }
    cluster_stats["perfil"] = rank.map(label_keys)
    cluster_stats["perfil"] = cluster_stats["perfil"].fillna(
        cluster_stats["cluster"].apply(lambda x: f"Perfil {x+1}")
    )

    df = df.merge(cluster_stats[["cluster", "perfil"]], on="cluster", how="left")

    return {
        "df_clustered": df,
        "cluster_stats": cluster_stats,
        "inertias": list(inertias),
        "k_range": list(k_range),
        "n_clusters": n_clusters,
        "features": features,
        "X_scaled": X_s,
    }


if __name__ == "__main__":
    df = load_from_dw()
    reg = train_regression(df)
    print("Métricas:", reg["metrics"])
    clust = cluster_pacientes(df)
    print(clust["cluster_stats"][["perfil", "n_pacientes", "dias_medio", "taxa_obito"]])
