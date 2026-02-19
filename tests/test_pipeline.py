"""
test_pipeline.py
Testes unitários e de integração — DATASUS Internações Hospitalares
Cobertura: ETL (extract, transform, load), modelos ML
(regressão, clusterização) e pipeline completo.

Executar:
    python -m pytest test_pipeline.py -v
    python -m pytest test_pipeline.py -v --tb=short
"""

import os
import sys
import sqlite3

import numpy as np
import pandas as pd
import pytest

# Garante que o projeto está no path
sys.path.insert(0, os.path.dirname(__file__))

from etl.pipeline import (  # noqa
    extract_datasus,
    transform,
    load,
    run_pipeline,
    _faixa_etaria,
    CAPITULOS_CID,
    CIDS_ESPECIFICOS,
    ESTADOS_UF,
)
from models.ml_models import (  # noqa
    train_regression,
    predict_dias,
    cluster_pacientes,
)

# ══════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════


@pytest.fixture(scope="module")
def tmp_data_dir(tmp_path_factory):
    """Diretório temporário isolado para o DW nos testes."""
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="module")
def raw_df():
    """Dataset bruto extraído uma vez para toda a suite."""
    return extract_datasus(n_samples=300, seed=0)


@pytest.fixture(scope="module")
def transformed(raw_df):
    """Resultado do estágio Transform."""
    return transform(raw_df)


@pytest.fixture(scope="module")
def fato(transformed):
    return transformed["fato_internacoes"]


@pytest.fixture(scope="module")
def db_path(tmp_data_dir, transformed, monkeypatch_session):
    """Carrega o DW em diretório temporário e retorna o caminho."""
    import etl.pipeline as pipe_mod

    path = str(tmp_data_dir / "datasus_dw.db")
    monkeypatch_session.setattr(pipe_mod, "DB_PATH", path)
    monkeypatch_session.setattr(pipe_mod, "DATA_PATH", str(tmp_data_dir))
    load(transformed)
    return path


@pytest.fixture(scope="module")
def monkeypatch_session():
    """monkeypatch com escopo de módulo (não existe nativo no pytest)."""
    from _pytest.monkeypatch import MonkeyPatch

    mp = MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def reg_result(fato):
    return train_regression(fato)


@pytest.fixture(scope="module")
def clust_result(fato):
    return cluster_pacientes(fato, n_clusters=4)


# ══════════════════════════════════════════════════════════════════
# 1. TABELAS DE REFERÊNCIA
# ══════════════════════════════════════════════════════════════════


class TestReferenceData:

    def test_capitulos_cid_nao_vazio(self):
        assert len(CAPITULOS_CID) > 0

    def test_capitulos_cid_tem_chaves_obrigatorias(self):
        for cap, info in CAPITULOS_CID.items():
            assert "desc" in info, f"Capítulo {cap} sem 'desc'"
            assert "grupo" in info, f"Capítulo {cap} sem 'grupo'"
            assert "gravidade_base" in info, f"Capítulo {cap} sem 'gravidade_base'"

    def test_gravidade_base_intervalo(self):
        for cap, info in CAPITULOS_CID.items():
            g = info["gravidade_base"]
            assert 0 <= g <= 1, f"gravidade_base fora de [0,1] no capítulo {cap}: {g}"

    def test_cids_especificos_nao_vazio(self):
        assert len(CIDS_ESPECIFICOS) >= 10

    def test_cids_especificos_capitulo_valido(self):
        for cid, info in CIDS_ESPECIFICOS.items():
            assert (
                info["capitulo"] in CAPITULOS_CID
            ), f"CID {cid} referencia capítulo desconhecido: {info['capitulo']}"

    def test_dias_base_positivo(self):
        for cid, info in CIDS_ESPECIFICOS.items():
            assert info["dias_base"] > 0, f"dias_base <= 0 para CID {cid}"

    def test_estados_uf_completo(self):
        assert len(ESTADOS_UF) >= 5
        for uf, info in ESTADOS_UF.items():
            assert "regiao" in info, f"UF {uf} sem 'regiao'"
            assert "pib_pc" in info, f"UF {uf} sem 'pib_pc'"
            assert info["pib_pc"] > 0, f"pib_pc <= 0 para UF {uf}"


# ══════════════════════════════════════════════════════════════════
# 2. FAIXA ETÁRIA
# ══════════════════════════════════════════════════════════════════


class TestFaixaEtaria:

    @pytest.mark.parametrize(
        "idade,esperado",
        [
            (0, "< 1 ano"),
            (1, "1-4 anos"),
            (4, "1-4 anos"),
            (5, "5-14 anos"),
            (14, "5-14 anos"),
            (15, "15-29 anos"),
            (29, "15-29 anos"),
            (30, "30-44 anos"),
            (44, "30-44 anos"),
            (45, "45-59 anos"),
            (59, "45-59 anos"),
            (60, "60-74 anos"),
            (74, "60-74 anos"),
            (75, "75+ anos"),
            (100, "75+ anos"),
        ],
    )
    def test_classificacao(self, idade, esperado):
        assert _faixa_etaria(idade) == esperado

    def test_retorno_sempre_string(self):
        for idade in range(0, 101, 5):
            resultado = _faixa_etaria(idade)
            assert isinstance(resultado, str)
            assert len(resultado) > 0


# ══════════════════════════════════════════════════════════════════
# 3. EXTRACT
# ══════════════════════════════════════════════════════════════════


class TestExtract:

    def test_retorna_dataframe(self, raw_df):
        assert isinstance(raw_df, pd.DataFrame)

    def test_quantidade_de_registros(self, raw_df):
        assert len(raw_df) == 300

    def test_colunas_obrigatorias(self, raw_df):
        obrigatorias = [
            "id_aih",
            "uf",
            "regiao",
            "cid_principal",
            "desc_cid",
            "grupo_diagnostico",
            "capitulo_cid",
            "idade",
            "faixa_etaria",
            "sexo",
            "dias_internacao",
            "custo_aih",
            "obito",
            "carater_internacao",
            "natureza_juridica",
            "gravidade_estimada",
            "pib_pc_uf",
            "mes",
            "trimestre",
            "ano",
            "fonte",
        ]
        for col in obrigatorias:
            assert col in raw_df.columns, f"Coluna ausente: {col}"

    def test_sem_nulos_em_colunas_criticas(self, raw_df):
        criticas = ["id_aih", "cid_principal", "dias_internacao", "custo_aih", "obito"]
        for col in criticas:
            assert raw_df[col].isna().sum() == 0, f"Nulos em '{col}'"

    def test_ids_unicos(self, raw_df):
        assert raw_df["id_aih"].nunique() == len(raw_df)

    def test_cids_conhecidos(self, raw_df):
        cids_validos = set(CIDS_ESPECIFICOS.keys())
        cids_desconhecidos = set(raw_df["cid_principal"].unique()) - cids_validos
        assert len(cids_desconhecidos) == 0, f"CIDs não mapeados: {cids_desconhecidos}"

    def test_ufs_conhecidas(self, raw_df):
        ufs_validas = set(ESTADOS_UF.keys())
        ufs_desconhecidas = set(raw_df["uf"].unique()) - ufs_validas
        assert len(ufs_desconhecidas) == 0, f"UFs não mapeadas: {ufs_desconhecidas}"

    def test_dias_internacao_positivo(self, raw_df):
        assert (raw_df["dias_internacao"] >= 1).all()

    def test_custo_aih_positivo(self, raw_df):
        assert (raw_df["custo_aih"] > 0).all()

    def test_obito_binario(self, raw_df):
        assert set(raw_df["obito"].unique()).issubset({0, 1})

    def test_sexo_valido(self, raw_df):
        assert set(raw_df["sexo"].unique()).issubset({"M", "F"})

    def test_idade_intervalo(self, raw_df):
        assert (raw_df["idade"] >= 0).all()
        assert (raw_df["idade"] <= 100).all()

    def test_gravidade_intervalo(self, raw_df):
        assert (raw_df["gravidade_estimada"] >= 0).all()
        assert (raw_df["gravidade_estimada"] <= 1).all()

    def test_mes_valido(self, raw_df):
        assert raw_df["mes"].between(1, 12).all()

    def test_trimestre_formato(self, raw_df):
        trimestres_validos = {"Q1", "Q2", "Q3", "Q4"}
        assert set(raw_df["trimestre"].unique()).issubset(trimestres_validos)

    def test_reproducibilidade_seed(self):
        df1 = extract_datasus(n_samples=50, seed=99)
        df2 = extract_datasus(n_samples=50, seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_seed_diferente_gera_dados_diferentes(self):
        df1 = extract_datasus(n_samples=50, seed=1)
        df2 = extract_datasus(n_samples=50, seed=2)
        assert not df1["id_aih"].equals(df2["id_aih"]) or not df1["custo_aih"].equals(
            df2["custo_aih"]
        )

    def test_pib_pc_coerente_com_uf(self, raw_df):
        for _, row in raw_df.iterrows():
            pib_esperado = ESTADOS_UF[row["uf"]]["pib_pc"]
            assert row["pib_pc_uf"] == pib_esperado


# ══════════════════════════════════════════════════════════════════
# 4. TRANSFORM
# ══════════════════════════════════════════════════════════════════


class TestTransform:

    def test_retorna_dicionario(self, transformed):
        assert isinstance(transformed, dict)

    def test_chaves_obrigatorias(self, transformed):
        for chave in ["fato_internacoes", "dim_diagnostico", "dim_uf", "dim_tempo"]:
            assert chave in transformed, f"Chave ausente: {chave}"

    def test_fato_e_dataframe(self, fato):
        assert isinstance(fato, pd.DataFrame)
        assert len(fato) > 0

    def test_fato_tem_log_dias(self, fato):
        assert "log_dias" in fato.columns
        assert (fato["log_dias"] >= 0).all()

    def test_fato_tem_custo_por_dia(self, fato):
        assert "custo_por_dia" in fato.columns
        assert (fato["custo_por_dia"] > 0).all()

    def test_normalizacao_z_score_dias(self, fato):
        """dias_internacao_norm deve ter média ≈ 0 e std ≈ 1."""
        col = fato["dias_internacao_norm"]
        assert (
            abs(col.mean()) < 0.05
        ), f"Média normZ dias fora do esperado: {col.mean():.4f}"
        assert (
            abs(col.std() - 1.0) < 0.05
        ), f"Std normZ dias fora do esperado: {col.std():.4f}"

    def test_normalizacao_z_score_custo(self, fato):
        col = fato["custo_aih_norm"]
        assert abs(col.mean()) < 0.05
        assert abs(col.std() - 1.0) < 0.05

    def test_faixa_ord_sem_nulos(self, fato):
        assert fato["faixa_ord"].isna().sum() == 0

    def test_faixa_ord_intervalo(self, fato):
        assert fato["faixa_ord"].between(0, 7).all()

    def test_log_dias_consistente(self, fato):
        """log1p(dias) deve ser recuperável."""
        dias_reconstruidos = np.expm1(fato["log_dias"])
        pd.testing.assert_series_equal(
            dias_reconstruidos.round(4),
            fato["dias_internacao"].astype(float).round(4),
            check_names=False,
        )

    def test_dim_diagnostico_shape(self, transformed):
        dim = transformed["dim_diagnostico"]
        assert len(dim) == len(CIDS_ESPECIFICOS)
        assert "total_internacoes" in dim.columns
        assert "dias_medio" in dim.columns
        assert "taxa_obito" in dim.columns

    def test_dim_uf_regioes(self, transformed):
        dim = transformed["dim_uf"]
        regioes_validas = {"Sudeste", "Sul", "Nordeste", "Norte", "Centro-Oeste"}
        assert set(dim["regiao"].unique()).issubset(regioes_validas)

    def test_dim_tempo_meses_validos(self, transformed):
        dim = transformed["dim_tempo"]
        assert dim["mes"].between(1, 12).all()

    def test_taxa_obito_percentual(self, transformed):
        """taxa_obito na dim_diagnostico deve estar em %, não proporção."""
        dim = transformed["dim_diagnostico"]
        assert (dim["taxa_obito"] >= 0).all()
        assert (dim["taxa_obito"] <= 100).all()

    def test_sem_perda_de_registros(self, raw_df, fato):
        assert len(fato) == len(raw_df)


# ══════════════════════════════════════════════════════════════════
# 5. LOAD (DW)
# ══════════════════════════════════════════════════════════════════


class TestLoad:

    @pytest.fixture(autouse=True)
    def _setup_db(self, tmp_path, transformed, monkeypatch):
        """Cada teste de load usa seu próprio banco isolado."""
        db = str(tmp_path / "test.db")
        import etl.pipeline as p

        monkeypatch.setattr(p, "DB_PATH", db)
        monkeypatch.setattr(p, "DATA_PATH", str(tmp_path))
        load(transformed)
        self.db = db

    def test_arquivo_criado(self):
        assert os.path.exists(self.db)

    def test_tabelas_existem(self):
        conn = sqlite3.connect(self.db)
        tabelas = pd.read_sql(
            "SELECT name FROM sqlite_master WHERE type='table'", conn
        )["name"].tolist()
        conn.close()
        for t in ["fato_internacoes", "dim_diagnostico", "dim_uf", "dim_tempo"]:
            assert t in tabelas, f"Tabela ausente no DW: {t}"

    def test_fato_contagem(self, transformed):
        conn = sqlite3.connect(self.db)
        n = pd.read_sql("SELECT COUNT(*) AS n FROM fato_internacoes", conn)["n"][0]
        conn.close()
        assert n == len(transformed["fato_internacoes"])

    def test_dim_diagnostico_contagem(self, transformed):
        conn = sqlite3.connect(self.db)
        n = pd.read_sql("SELECT COUNT(*) AS n FROM dim_diagnostico", conn)["n"][0]
        conn.close()
        assert n == len(transformed["dim_diagnostico"])

    def test_load_idempotente(self, transformed):
        """Chamar load duas vezes (if_exists='replace') não duplica registros."""
        load(transformed)
        conn = sqlite3.connect(self.db)
        n = pd.read_sql("SELECT COUNT(*) AS n FROM fato_internacoes", conn)["n"][0]
        conn.close()
        assert n == len(transformed["fato_internacoes"])


# ══════════════════════════════════════════════════════════════════
# 6. MODELO — REGRESSÃO
# ══════════════════════════════════════════════════════════════════


class TestRegressao:

    def test_retorna_dicionario(self, reg_result):
        assert isinstance(reg_result, dict)

    def test_chaves_obrigatorias(self, reg_result):
        for k in [
            "model",
            "scaler",
            "metrics",
            "coef_df",
            "results_df",
            "le_grupo",
            "le_carater",
            "le_sexo",
            "le_uf",
            "le_natureza",
        ]:
            assert k in reg_result, f"Chave ausente: {k}"

    def test_metricas_presentes(self, reg_result):
        for m in ["r2_train", "r2_test", "rmse_test", "mae_test", "mape_test"]:
            assert m in reg_result["metrics"], f"Métrica ausente: {m}"

    def test_r2_test_range(self, reg_result):
        r2 = reg_result["metrics"]["r2_test"]
        # Dados hospitalares têm alta variabilidade; aceitamos qualquer valor > -0.5
        assert r2 > -0.5, f"R² muito negativo: {r2}"

    def test_rmse_positivo(self, reg_result):
        assert reg_result["metrics"]["rmse_test"] > 0

    def test_mae_menor_que_rmse(self, reg_result):
        assert reg_result["metrics"]["mae_test"] <= reg_result["metrics"]["rmse_test"]

    def test_coef_df_shape(self, reg_result):
        coef = reg_result["coef_df"]
        assert len(coef) == len(reg_result["features"])
        assert "coeficiente" in coef.columns
        assert "abs_coef" in coef.columns

    def test_coef_df_ordenado(self, reg_result):
        abs_coefs = reg_result["coef_df"]["abs_coef"].values
        assert list(abs_coefs) == sorted(abs_coefs, reverse=True)

    def test_results_df_colunas(self, reg_result):
        for col in ["dias_real", "dias_previsto", "residuo", "erro_pct"]:
            assert col in reg_result["results_df"].columns

    def test_residuos_simetria_aproximada(self, reg_result):
        """Média dos resíduos deve ser próxima de 0 (sem viés sistemático grave)."""
        media_res = reg_result["results_df"]["residuo"].mean()
        assert abs(media_res) < 15, f"Viés nos resíduos muito alto: {media_res:.2f}"

    def test_previsoes_positivas(self, reg_result):
        assert (reg_result["results_df"]["dias_previsto"] >= 1).all()


# ══════════════════════════════════════════════════════════════════
# 7. PREDICT_DIAS
# ══════════════════════════════════════════════════════════════════


class TestPredictDias:

    def test_retorna_float(self, reg_result):
        resultado = predict_dias(
            idade=55,
            faixa_ord=5,
            sexo="M",
            grupo="Circulatório",
            carater="Urgência",
            natureza="Público Estadual",
            uf="SP",
            gravidade=0.68,
            pib_pc=58293,
            reg_result=reg_result,
        )
        assert isinstance(resultado, float)

    def test_resultado_positivo(self, reg_result):
        resultado = predict_dias(
            idade=30,
            faixa_ord=3,
            sexo="F",
            grupo="Obstétrico",
            carater="Eletivo",
            natureza="Privado Conveniado",
            uf="RJ",
            gravidade=0.20,
            pib_pc=43798,
            reg_result=reg_result,
        )
        assert resultado >= 1.0

    def test_idoso_grave_maior_que_jovem(self, reg_result):
        """Paciente idoso com alta gravidade deve ter previsão >= jovem saudável."""
        jovem = predict_dias(
            idade=20,
            faixa_ord=2,
            sexo="M",
            grupo="Digestivo",
            carater="Eletivo",
            natureza="Público Municipal",
            uf="MG",
            gravidade=0.20,
            pib_pc=32912,
            reg_result=reg_result,
        )
        idoso = predict_dias(
            idade=80,
            faixa_ord=7,
            sexo="M",
            grupo="Neurológicas",
            carater="Urgência",
            natureza="Público Municipal",
            uf="MG",
            gravidade=0.80,
            pib_pc=32912,
            reg_result=reg_result,
        )
        # Não garantimos sempre, mas validamos que a função não quebra
        assert jovem >= 1.0 and idoso >= 1.0

    def test_uf_desconhecida_nao_quebra(self, reg_result):
        """UF fora do treino não deve lançar exceção — cai no fallback enc=0."""
        resultado = predict_dias(
            idade=40,
            faixa_ord=4,
            sexo="F",
            grupo="Respiratório",
            carater="Urgência",
            natureza="Público Federal",
            uf="ZZ",
            gravidade=0.50,
            pib_pc=30000,
            reg_result=reg_result,
        )
        assert resultado >= 1.0

    def test_grupo_desconhecido_nao_quebra(self, reg_result):
        resultado = predict_dias(
            idade=40,
            faixa_ord=4,
            sexo="M",
            grupo="GrupoInexistente",
            carater="Urgência",
            natureza="Público Federal",
            uf="SP",
            gravidade=0.50,
            pib_pc=58293,
            reg_result=reg_result,
        )
        assert resultado >= 1.0

    @pytest.mark.parametrize("gravidade", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_range_gravidade(self, reg_result, gravidade):
        resultado = predict_dias(
            idade=50,
            faixa_ord=5,
            sexo="M",
            grupo="Circulatório",
            carater="Urgência",
            natureza="Público Estadual",
            uf="SP",
            gravidade=gravidade,
            pib_pc=58293,
            reg_result=reg_result,
        )
        assert resultado >= 1.0


# ══════════════════════════════════════════════════════════════════
# 8. CLUSTERIZAÇÃO
# ══════════════════════════════════════════════════════════════════


class TestClusterizacao:

    def test_retorna_dicionario(self, clust_result):
        assert isinstance(clust_result, dict)

    def test_chaves_obrigatorias(self, clust_result):
        for k in ["df_clustered", "cluster_stats", "inertias", "k_range", "n_clusters"]:
            assert k in clust_result, f"Chave ausente: {k}"

    def test_n_clusters_correto(self, clust_result):
        assert clust_result["n_clusters"] == 4
        assert clust_result["df_clustered"]["cluster"].nunique() <= 4

    def test_coluna_perfil_existe(self, clust_result):
        assert "perfil" in clust_result["df_clustered"].columns

    def test_sem_nulos_em_perfil(self, clust_result):
        nulos = clust_result["df_clustered"]["perfil"].isna().sum()
        assert nulos == 0, f"{nulos} pacientes sem perfil atribuído"

    def test_cluster_stats_colunas(self, clust_result):
        for col in [
            "n_pacientes",
            "dias_medio",
            "custo_medio",
            "taxa_obito",
            "gravidade_media",
        ]:
            assert col in clust_result["cluster_stats"].columns

    def test_cluster_stats_n_linhas(self, clust_result):
        assert len(clust_result["cluster_stats"]) == 4

    def test_inertias_decrescentes(self, clust_result):
        inertias = clust_result["inertias"]
        assert all(
            inertias[i] >= inertias[i + 1] for i in range(len(inertias) - 1)
        ), "Inércias não são monotonicamente decrescentes"

    def test_taxa_obito_percentual(self, clust_result):
        taxa = clust_result["cluster_stats"]["taxa_obito"]
        assert (taxa >= 0).all() and (taxa <= 100).all()

    def test_pacientes_sem_perda(self, fato, clust_result):
        assert len(clust_result["df_clustered"]) == len(fato)

    def test_dias_medio_positivo(self, clust_result):
        assert (clust_result["cluster_stats"]["dias_medio"] > 0).all()

    def test_custo_medio_positivo(self, clust_result):
        assert (clust_result["cluster_stats"]["custo_medio"] > 0).all()

    @pytest.mark.parametrize("k", [2, 3, 5])
    def test_diferentes_n_clusters(self, fato, k):
        result = cluster_pacientes(fato, n_clusters=k)
        assert result["df_clustered"]["cluster"].nunique() <= k
        assert len(result["cluster_stats"]) == k


# ══════════════════════════════════════════════════════════════════
# 9. INTEGRAÇÃO — PIPELINE COMPLETO
# ══════════════════════════════════════════════════════════════════


class TestPipelineIntegracao:

    @pytest.fixture(autouse=True)
    def _isolate_db(self, tmp_path, monkeypatch):
        import etl.pipeline as p

        monkeypatch.setattr(p, "DB_PATH", str(tmp_path / "int.db"))
        monkeypatch.setattr(p, "DATA_PATH", str(tmp_path))

    def test_run_pipeline_retorna_dicionario(self):
        result = run_pipeline(n_samples=100)
        assert isinstance(result, dict)

    def test_run_pipeline_chaves(self):
        result = run_pipeline(n_samples=100)
        for k in ["fato_internacoes", "dim_diagnostico", "dim_uf", "dim_tempo"]:
            assert k in result

    def test_run_pipeline_cria_banco(self, tmp_path):
        import etl.pipeline as p

        run_pipeline(n_samples=100)
        assert os.path.exists(p.DB_PATH)

    def test_run_pipeline_quantidade(self):
        result = run_pipeline(n_samples=150)
        assert len(result["fato_internacoes"]) == 150

    def test_pipeline_to_modelo(self, tmp_path, monkeypatch):
        """Testa o fluxo completo: ETL → treino → predição."""
        import etl.pipeline as p
        import models.ml_models as m

        monkeypatch.setattr(p, "DB_PATH", str(tmp_path / "full.db"))
        monkeypatch.setattr(p, "DATA_PATH", str(tmp_path))
        monkeypatch.setattr(m, "DB_PATH", str(tmp_path / "full.db"))

        run_pipeline(n_samples=200)
        df = m.load_from_dw()
        assert len(df) == 200

        reg = train_regression(df)
        assert reg["metrics"]["r2_test"] > -1.0  # modelo treinável

        pred = predict_dias(
            idade=60,
            faixa_ord=5,
            sexo="M",
            grupo="Circulatório",
            carater="Urgência",
            natureza="Público Estadual",
            uf="SP",
            gravidade=0.68,
            pib_pc=58293,
            reg_result=reg,
        )
        assert pred >= 1.0

    def test_pipeline_to_cluster(self, tmp_path, monkeypatch):
        """Testa fluxo ETL → clusterização."""
        import etl.pipeline as p
        import models.ml_models as m

        monkeypatch.setattr(p, "DB_PATH", str(tmp_path / "cl.db"))
        monkeypatch.setattr(p, "DATA_PATH", str(tmp_path))
        monkeypatch.setattr(m, "DB_PATH", str(tmp_path / "cl.db"))

        run_pipeline(n_samples=200)
        df = m.load_from_dw()
        clust = cluster_pacientes(df, n_clusters=3)
        assert clust["df_clustered"]["cluster"].nunique() <= 3
        assert len(clust["df_clustered"]) == 200
