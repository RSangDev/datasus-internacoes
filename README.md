# 🏥 Análise de Internações Hospitalares — DATASUS

> Pipeline ETL + Regressão Linear + Clusterização de Perfis de Pacientes  
> Portfólio de Engenharia de Dados · Dados do SIH/DATASUS · CID-10

---

## 📋 Sobre o Projeto

Sistema completo de **Data Engineering + Machine Learning** para análise de internações hospitalares com dados do **DATASUS/SIH** (Sistema de Informações Hospitalares). O pipeline extrai dados via FTP do DATASUS, padroniza CIDs, faixas etárias e tempo de internação, carrega em um **Data Warehouse SQLite** em schema estrela, e aplica **Ridge Regression** para prever tempo de internação e **K-Means** para identificar perfis de pacientes.

---

## 🏗️ Arquitetura

```
📡 EXTRACT     → FTP DATASUS (ftp.datasus.gov.br/SIHSUS) · Arquivos RD*.DBC
      ↓
🔧 TRANSFORM   → Padronização CID-10 · Faixas etárias DATASUS · Normalização · Feature Engineering
      ↓
💾 LOAD (DW)   → SQLite schema estrela: fato_internacoes + dim_diagnostico + dim_uf + dim_tempo
      ↓
🤖 ML          → Ridge Regression (dias internação) + K-Means (perfis de pacientes)
      ↓
🎯 SERVE       → Dashboard Streamlit interativo
```

---

## 🛠️ Stack Técnico

| Componente | Tecnologia |
|---|---|
| Linguagem | Python 3.11 |
| ETL | Pandas · NumPy |
| Data Warehouse | SQLite (schema estrela, 4 tabelas) |
| Codificação | CID-10 (Capítulos I–XIX) · Faixas DATASUS |
| ML — Regressão | Scikit-learn Ridge (α=1.0) · StandardScaler |
| ML — Cluster | K-Means · Elbow Method · Auto-rotulação |
| Visualização | Plotly · Streamlit |
| Fonte real | DATASUS FTP · pysus lib |

---

## 🚀 Como Executar

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Integração real com DATASUS (produção)

```python
# Instalar pysus
pip install pysus

# Baixar dados SIH reais
from pysus.ftp.databases.sih import SIH
sih = SIH().load()
files = sih.get_files('RD', uf='SP', year=2023, month=1)
df = sih.download(files).to_dataframe()
```

---

## 📊 Páginas do Dashboard

### 🏥 Dashboard
- KPIs: total internações, dias médios, taxa de óbito, custo médio/AIH, R² do modelo
- Boxplot: dias de internação por grupo diagnóstico
- Distribuição por caráter (Urgência / Eletivo / Acidente)
- Scatter: custo médio × dias médios com taxa de óbito como cor
- Internações por faixa etária e sexo
- Top 10 CIDs por volume

### 📊 Regressão
- Métricas: R², RMSE, MAE, MAPE
- Importância das features (coeficientes Ridge)
- Real vs. Previsto (scatter)
- **Simulador interativo**: configure paciente e obtenha previsão de dias
- Análise de resíduos por grupo diagnóstico

### 👥 Perfis de Pacientes
- K-Means em 5 perfis: **Jovem Agudo · Crônico Adulto · Idoso Grave · Obstétrico · Oncológico**
- Método do cotovelo
- Scatter: Idade × Dias por perfil
- Cards com perfil detalhado (gravidade, óbito, custo, diagnóstico top)
- **Radar comparativo** de todos os perfis

### 🗺️ Análise por UF
- Dias médios por UF
- Taxa de óbito por UF
- Scatter: PIB per Capita × Custo médio de internação (com linha de tendência)
- Tabela completa comparativa

### ⚙️ Pipeline ETL
- Diagrama de arquitetura passo a passo
- Stats das tabelas do DW
- Tabela de CIDs mapeados (20 CIDs, 15 capítulos)
- Stack técnico completo

---

## 📁 Estrutura

```
datasus_internacoes/
├── app.py                  # Streamlit app (5 páginas)
├── requirements.txt
├── README.md
├── etl/
│   └── pipeline.py         # Extract → Transform → Load
├── models/
│   └── ml_models.py        # Ridge Regression + K-Means
└── data/
    └── datasus_dw.db       # SQLite DW (gerado automaticamente)
```

---

## 💡 Extensões Sugeridas

- Integrar `pysus` para dados reais do DATASUS
- Substituir SQLite por PostgreSQL / BigQuery
- Adicionar modelo de XGBoost para regressão
- Séries temporais de internações por competência
- Mapa geográfico com choropleth por UF
- Deploy em Streamlit Community Cloud
- Orquestração com Apache Airflow
