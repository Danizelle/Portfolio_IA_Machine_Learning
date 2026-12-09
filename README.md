<div align="center">

# Portfólio de IA — Aprendizado de Máquina

**Supervisionado · Não Supervisionado · Por Reforço · Deep Learning**

[![UnB](https://img.shields.io/badge/UnB-FGA0221%20Intelig%C3%AAncia%20Artificial-A4133C?style=flat-square)](https://fga.unb.br)
[![Python](https://img.shields.io/badge/Python-3.12-FB6F92?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-FF8FAB?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-C9184A?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Matplotlib%20%7C%20SciPy-FFB3C6?style=flat-square)](https://numpy.org/)

*Quatro projetos com dados reais ou simulação fiel a protocolos experimentais, cada um com uma referência simples para comparação, validação que imita o uso real do modelo e testes de controle para checar as conclusões.*

</div>

---

## Visão Geral dos Projetos

| # | Paradigma | Problema | Algoritmos Implementados | Scripts |
|:-:|:----------|:---------|:-------------------------|:--------|
| **1** | **Aprendizado Supervisionado** | Tipo de câncer a partir da expressão de 3.000 genes (TCGA Pan-Cancer, 29 tipos) | KNN, Random Forest, *gradient boosting*, SVM linear e regressão logística *elastic net*, com validação cruzada aninhada; predição conformal | [`p1_supervisionado_tcga.py`](projeto1_supervisionado/p1_supervisionado_tcga.py) · [`p1_metastases_conformal.py`](projeto1_supervisionado/p1_metastases_conformal.py) |
| **2** | **Aprendizado Não Supervisionado** | A "filosofia das cores" de *Magic: The Gathering* aparece só no texto das 32 mil cartas? | TF-IDF + LSA, *k-means*, NMF, GMM, UMAP + HDBSCAN; *embeddings* Sentence-BERT (MiniLM, MPNet) e sondagem linear | [`p2_magic_nao_supervisionado.py`](projeto2_nao_supervisionado/p2_magic_nao_supervisionado.py) · [`p2_embeddings.py`](projeto2_nao_supervisionado/p2_embeddings.py) |
| **3** | **Aprendizado por Reforço** | Rato virtual no labirinto aquático de Morris, em espaço contínuo com células de lugar | Ator-crítico (TD), representação sucessora (SR), *replay* reverso e sinal de erro de predição tipo dopamina | [`p3_rato_labirinto_aquatico.py`](projeto3_reforco/p3_rato_labirinto_aquatico.py) |
| **4** | **Deep Learning** | Segmentação de garimpo na Amazônia em imagens Sentinel-2 (Tapajós, Kayapó e Yanomami) | U-Net com perda focal + Dice, comparada a limiar espectral e Random Forest; validação aleatória, espacial e temporal | [`baixar_recortes.py`](projeto4_deep_learning/baixar_recortes.py) · [`p4_unet_garimpo.py`](projeto4_deep_learning/p4_unet_garimpo.py) · [`p4_controle_rotulo.py`](projeto4_deep_learning/p4_controle_rotulo.py) |

---

## Principais Resultados

| # | Resultado | Teste de controle |
|:-:|:----------|:------------------|
| **1** | SVM linear com **94,1 %** de acurácia (piso: 3,6 %); 93 % de acerto em metástases de melanoma nunca vistas no treino | Rótulos embaralhados mostram o vazamento ao escolher genes antes da validação; a garantia conformal de 95 % cai para 78–91 % fora da distribuição |
| **2** | Os grupos se organizam por **mecânica**, não por cor (NMI com a cor ≈ 0,07) | A sondagem acerta a cor com 0,54 de acurácia balanceada (acaso: 0,14): a cor está no texto, mas não domina |
| **3** | Só a SR aprende a plataforma nova **em uma tentativa** (ganho de 43 s; ator-crítico ≈ 0 s) | A SR com passo 4× maior piora igual à SR com *replay*: o problema é o passo efetivo, não o *replay* |
| **4** | U-Net com IoU de **0,54 a 0,71** contra no máximo 0,36 da Random Forest, em três sementes | Random Forest com contexto espacial fecha boa parte da distância, mas a U-Net ainda generaliza melhor para regiões novas |

> As análises completas estão no relatório em [`relatorio/`](relatorio/) (LaTeX, modelo abnTeX2).

---

## Estrutura do Repositório

```text
.
├── projeto1_supervisionado/
│   ├── p1_supervisionado_tcga.py      # Comparação de 6 modelos, regularização, vazamento e genes marcadores
│   ├── p1_metastases_conformal.py     # Teste em metástases e tecido normal + predição conformal
│   ├── dados/                         # Matriz de expressão e fenótipos do UCSC Xena (não versionados)
│   ├── figs/                          # Figuras (.png)
│   └── results/                       # Métricas (.json) e saídas de terminal (.txt)
│
├── projeto2_nao_supervisionado/
│   ├── p2_magic_nao_supervisionado.py # TF-IDF + LSA, seis agrupamentos, anatomia dos grupos e vazamento
│   ├── p2_embeddings.py               # Sentence-BERT (MiniLM, MPNet) e teste de sondagem
│   ├── dados/                         # Arquivo Oracle Cards do Scryfall (não versionado)
│   ├── figs/
│   └── results/
│
├── projeto3_reforco/
│   ├── p3_rato_labirinto_aquatico.py  # Ator-crítico x SR, com e sem replay (dados simulados)
│   ├── figs/
│   └── results/
│
├── projeto4_deep_learning/
│   ├── baixar_recortes.py             # Seleção dos locais e download dos recortes Sentinel-2 (AWS Earth Search)
│   ├── p4_unet_garimpo.py             # U-Net x limiar espectral x Random Forest em três cenários
│   ├── p4_controle_rotulo.py          # Controle: Random Forest com pós-processamento e contexto espacial
│   ├── locais.csv                     # Locais sorteados (fixa a amostra)
│   ├── metadados.csv                  # Cena, data e nuvem de cada recorte baixado
│   ├── dados/                         # Rótulos do Amazon Mining Watch (não versionados)
│   ├── recortes/                      # 1.038 recortes .npz (não versionados)
│   ├── modelos/                       # Pesos das U-Nets treinadas (não versionados)
│   ├── figs/
│   └── results/                       # Semente 42 na raiz; sementes 43 e 44 em results/sementes/
│
├── relatorio/                         # Relatório em LaTeX (main.tex, capítulos e referências)
├── requirements.txt
└── README.md
```

---

## Como Executar

**1. Instale as dependências** (Python 3.12):

```bash
pip install -r requirements.txt
```

> Para o Projeto 4, instale o PyTorch com suporte a CUDA seguindo [pytorch.org](https://pytorch.org/get-started/locally/); em CPU o treino funciona, mas é bem mais lento.

**2. Obtenha os dados** (os arquivos grandes não ficam no repositório):

| Projeto | Fonte | Onde colocar |
|:-:|:------|:-------------|
| 1 | [UCSC Xena — TCGA Pan-Cancer](https://xenabrowser.net/datapages/?cohort=TCGA%20Pan-Cancer%20(PANCAN)): matriz *EB++ AdjustPANCAN* e tabela de fenótipos | `projeto1_supervisionado/dados/` |
| 2 | [Scryfall — Bulk Data](https://scryfall.com/docs/api/bulk-data): *Oracle Cards* (o script baixa sozinho se a pasta estiver vazia) | `projeto2_nao_supervisionado/dados/` |
| 3 | — (ambiente simulado) | — |
| 4 | [Amazon Mining Watch](https://source.coop/earthgenome/amazon-mining-watch): `amazon_basin_mining_scar_masks.tif` e `amazon_basin_detections.geojson` | `projeto4_deep_learning/dados/` |

**3. Execute os projetos** (cada script roda de dentro da pasta do seu projeto):

```bash
# Projeto 1 — Supervisionado
cd projeto1_supervisionado
python p1_supervisionado_tcga.py --expr dados/expressao.xena.gz --fen dados/fenotipos.tsv.gz
python p1_metastases_conformal.py --expr dados/expressao.xena.gz --fen dados/fenotipos.tsv.gz

# Projeto 2 — Não supervisionado
cd ../projeto2_nao_supervisionado
python p2_magic_nao_supervisionado.py
python p2_embeddings.py --json dados/oracle-cards-AAAAMMDDhhmmss.jsonl.gz

# Projeto 3 — Por reforço
cd ../projeto3_reforco
python p3_rato_labirinto_aquatico.py

# Projeto 4 — Deep learning
cd ../projeto4_deep_learning
python baixar_recortes.py --n 60          # download dos recortes (retomável)
python p4_unet_garimpo.py --seed 42       # repetido com --seed 43 e 44
python p4_controle_rotulo.py
```

> Cada script grava as figuras em `figs/` e os números em `results/`. Para um teste rápido do código, use `--demo` nos scripts principais dos Projetos 1 e 2 (dados sintéticos), `--ratos 4` no Projeto 3 e `--rapido` no Projeto 4 (3 épocas). Todos usam semente fixa para garantir a reprodutibilidade.

---

<div align="center">
<sub>
<b>Danielle Rodrigues Silva</b> · Matrícula 211061574<br>
FGA0221 — Inteligência Artificial · Prof. Fabiano Araujo Soares, Dr.<br>
Universidade de Brasília — Faculdade de Ciências e Tecnologias em Engenharia (UnB/FGA) · 2026
</sub>
</div>
