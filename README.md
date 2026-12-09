<div align="center">

# Portfólio de IA — Aprendizado de Máquina

**Supervisionado · Não Supervisionado · Por Reforço · Deep Learning**

[![UnB](https://img.shields.io/badge/UnB-FGA0221%20Intelig%C3%AAncia%20Artificial-A4133C?style=flat-square)](https://fga.unb.br)
[![Python](https://img.shields.io/badge/Python-3.12-FB6F92?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-scikit--learn-FFB3C6?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

## Visão Geral dos Projetos

| # | Paradigma | Problema | Algoritmos Implementados | Pasta |
|:-:|:----------|:---------|:-------------------------|:------|
| **1** | **Supervisionado** | Tipo de câncer pela expressão gênica (TCGA) | KNN, Random Forest, *gradient boosting*, SVM linear, *elastic net* e predição conformal | [`projeto1_supervisionado`](projeto1_supervisionado/) |
| **2** | **Não Supervisionado** | Cores de *Magic: The Gathering* no texto das cartas | TF-IDF + LSA, *k-means*, NMF, GMM, UMAP + HDBSCAN e Sentence-BERT | [`projeto2_nao_supervisionado`](projeto2_nao_supervisionado/) |
| **3** | **Por Reforço** | Rato virtual no labirinto aquático de Morris | Ator-crítico, representação sucessora e *replay* | [`projeto3_reforco`](projeto3_reforco/) |
| **4** | **Deep Learning** | Segmentação de garimpo em imagens Sentinel-2 | U-Net, limiar espectral e Random Forest | [`projeto4_deep_learning`](projeto4_deep_learning/) |

---

## Estrutura do Repositório

```text
.
├── projeto1_supervisionado/       # p1_supervisionado_tcga.py, p1_metastases_conformal.py
├── projeto2_nao_supervisionado/   # p2_magic_nao_supervisionado.py, p2_embeddings.py
├── projeto3_reforco/              # p3_rato_labirinto_aquatico.py
├── projeto4_deep_learning/        # baixar_recortes.py, p4_unet_garimpo.py, p4_controle_rotulo.py
└── relatorio/                     # Relatório em LaTeX
```

Cada projeto guarda as figuras em `figs/` e os resultados em `results/`.

---

## Como Executar

**1. Instale as dependências:**

```bash
pip install -r requirements.txt
```

**2. Execute os projetos** (de dentro da pasta de cada um):

```bash
python p1_supervisionado_tcga.py --expr dados/expressao.xena.gz --fen dados/fenotipos.tsv.gz
python p2_magic_nao_supervisionado.py
python p3_rato_labirinto_aquatico.py
python p4_unet_garimpo.py
```

> Dados: [UCSC Xena](https://xenabrowser.net/datapages/?cohort=TCGA%20Pan-Cancer%20(PANCAN)) (Projeto 1), [Scryfall](https://scryfall.com/docs/api/bulk-data) (Projeto 2) e [Amazon Mining Watch](https://source.coop/earthgenome/amazon-mining-watch) (Projeto 4), salvos em `dados/` de cada projeto.

---

<div align="center">
<sub>
<b>Danielle Rodrigues Silva</b> · Matrícula 211061574<br>
FGA0221 — Inteligência Artificial · Prof. Fabiano Araujo Soares, Dr.<br>
Universidade de Brasília — Faculdade de Ciências e Tecnologias em Engenharia (UnB/FGA) · 2026
</sub>
</div>
