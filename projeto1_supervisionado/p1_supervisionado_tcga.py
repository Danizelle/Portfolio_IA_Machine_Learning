# -*- coding: utf-8 -*-
"""
Projeto 1 - Aprendizado Supervisionado: de qual órgão veio o tumor?
Classificação do tipo de câncer pela expressão gênica (RNA-seq, TCGA Pan-Cancer).

Problema
--------
Cada amostra é um tumor descrito por milhares de genes (aqui 3.000) e há só
centenas de amostras por tipo: o regime "p >> n". O desafio não é o algoritmo,
é a REGULARIZAÇÃO e a SELEÇÃO DE ATRIBUTOS: com muito mais genes que amostras,
qualquer modelo decora o treino, e escolher genes olhando todos os dados
antes de validar infla a acurácia (vazamento de seleção).

O que este script faz
  1. Compara seis modelos com validação cruzada ANINHADA (a escolha dos
     hiperparâmetros usa só o treino de cada dobra):
       piso (classe mais frequente), KNN (referência vista em aula),
       Random Forest, Gradient Boosting, SVM linear e regressão logística
       com penalidade elastic net.
  2. Mostra o caminho de regularização do elastic net: quantos genes o modelo
     usa x acurácia (esparsidade x desempenho), para três valores de l1_ratio.
  3. Demonstra o vazamento de seleção (Ambroise e McLachlan, 2002):
     com rótulos EMBARALHADOS (sem nenhuma informação), escolher os genes
     antes da validação "descobre" um sinal que não existe.
  4. Analisa os erros (quais tipos se confundem) e confere se os genes
     escolhidos pelo elastic net são marcadores conhecidos de cada tecido.

Dados (baixe uma vez; veja o README): matriz de expressão TCGA Pan-Cancer
(EB++ AdjustPANCAN, log2(RSEM+1)) e a tabela de fenótipos, do UCSC Xena.

Uso:
    py p1_supervisionado_tcga.py --expr dados/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz ^
                                 --fen dados/TCGA_phenotype_denseDataOnlyDownload.tsv.gz
    py p1_supervisionado_tcga.py --demo      # dados sintéticos (teste do código)
Saídas: figs/fig_p1_*.png, results/p1_resultados.json, results/p1_saida_terminal.txt
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")      # avisos de convergência do saga poluem o terminal

# Paleta do portfólio (mesma família rosa dos relatórios anteriores)
BLUSH, PASTEL, BLOSSOM, CANDY, ROUGE = "#FFE5EC", "#FFC2D1", "#FFB3C6", "#FF8FAB", "#FB6F92"
CARMIM, VINHO, TINTA, NEUTRO = "#C9184A", "#A4133C", "#590D22", "#9C8389"
CMAP_ROSA = LinearSegmentedColormap.from_list("rosa", [BLUSH, CANDY, TINTA])

# Códigos TCGA dos nomes de doença do Xena (para rótulos curtos nas figuras)
CODIGOS = {
    "adrenocortical cancer": "ACC", "bladder urothelial carcinoma": "BLCA",
    "breast invasive carcinoma": "BRCA", "cervical & endocervical cancer": "CESC",
    "cholangiocarcinoma": "CHOL", "colon adenocarcinoma": "COAD",
    "diffuse large b-cell lymphoma": "DLBC", "esophageal carcinoma": "ESCA",
    "glioblastoma multiforme": "GBM", "head & neck squamous cell carcinoma": "HNSC",
    "kidney chromophobe": "KICH", "kidney clear cell carcinoma": "KIRC",
    "kidney papillary cell carcinoma": "KIRP", "acute myeloid leukemia": "LAML",
    "brain lower grade glioma": "LGG", "liver hepatocellular carcinoma": "LIHC",
    "lung adenocarcinoma": "LUAD", "lung squamous cell carcinoma": "LUSC",
    "mesothelioma": "MESO", "ovarian serous cystadenocarcinoma": "OV",
    "pancreatic adenocarcinoma": "PAAD", "pheochromocytoma & paraganglioma": "PCPG",
    "prostate adenocarcinoma": "PRAD", "rectum adenocarcinoma": "READ", "sarcoma": "SARC",
    "skin cutaneous melanoma": "SKCM", "stomach adenocarcinoma": "STAD",
    "testicular germ cell tumor": "TGCT", "thyroid carcinoma": "THCA", "thymoma": "THYM",
    "uterine corpus endometrioid carcinoma": "UCEC", "uterine carcinosarcoma": "UCS",
    "uveal melanoma": "UVM",
}
# Marcadores de tecido consagrados na literatura (usados só para conferir o modelo,
# nunca para treiná-lo).
MARCADORES = {
    "BRCA": ["GATA3", "ESR1"], "LUAD": ["NAPSA", "NKX2-1"], "LUSC": ["TP63", "SOX2"],
    "LIHC": ["ALB", "APOA1"], "PRAD": ["KLK3", "NKX3-1"], "THCA": ["TG", "TPO"],
    "SKCM": ["MLANA", "PMEL"], "KIRC": ["CA9"], "COAD": ["CDX2"], "GBM": ["GFAP", "OLIG2"],
}


def estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.edgecolor": TINTA, "axes.labelcolor": TINTA,
        "text.color": TINTA, "xtick.color": TINTA, "ytick.color": TINTA,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "legend.frameon": False, "axes.grid": True, "grid.color": "#F6E3E8",
        "axes.axisbelow": True,
    })


class Registro:
    """Imprime e guarda a saída de terminal (ela entra no relatório)."""

    def __init__(self):
        self.linhas = []

    def __call__(self, *t):
        s = " ".join(str(x) for x in t)
        print(s, flush=True)
        self.linhas.append(s)


# ----------------------------------------------------------------------------
# 1. Dados
# ----------------------------------------------------------------------------
# A matriz EB++ do Xena identifica os genes só pelo ID Entrez; mapeamos os marcadores conhecidos.
ENTREZ_MARCADOR = {"2625": "GATA3", "2099": "ESR1", "9476": "NAPSA", "7080": "NKX2-1",
                   "8626": "TP63", "6657": "SOX2", "213": "ALB", "335": "APOA1",
                   "354": "KLK3", "4824": "NKX3-1", "7038": "TG", "7173": "TPO",
                   "2315": "MLANA", "6490": "PMEL", "768": "CA9", "1045": "CDX2",
                   "2670": "GFAP", "10215": "OLIG2"}


def carregar_xena(expr, fen, n_genes, por_classe, min_amostras, seed, log):
    """Lê a matriz (genes x amostras), filtra tumores primários e monta X, y."""
    cab = pd.read_csv(expr, sep="\t", nrows=0).columns
    tipos = {c: np.float32 for c in cab[1:]}                 # float32: metade da memória
    df = pd.read_csv(expr, sep="\t", index_col=0, dtype=tipos)
    log(f"[dados] matriz bruta: {df.shape[0]} genes x {df.shape[1]} amostras")
    fe = pd.read_csv(fen, sep="\t")
    col_id = "sample" if "sample" in fe.columns else fe.columns[0]
    fe = fe.set_index(col_id)
    # tumor primário (código de amostra 01) e tipo de doença conhecido
    col_tipo = "_sample_type" if "_sample_type" in fe.columns else "sample_type"
    if col_tipo in fe.columns:
        fe = fe[fe[col_tipo] == "Primary Tumor"]
    fe = fe[fe["_primary_disease"].notna()]
    comuns = [a for a in df.columns if a in fe.index]
    df, doenca = df[comuns], fe.loc[comuns, "_primary_disease"].astype(str)
    log(f"[dados] tumores primários com tipo conhecido: {len(comuns)} amostras")
    # nome do gene: "SIMBOLO|entrez"; descarta "?" e duplicatas
    simb = pd.Index([g.split("|")[0] for g in df.index])
    ok = np.asarray((simb != "?") & ~simb.duplicated())
    df = df[ok].dropna(axis=0)                       # sem genes com valor faltante
    simb = pd.Index([g.split("|")[0] for g in df.index])
    # filtro NÃO supervisionado: os genes de maior variância (não usa rótulos)
    var = df.var(axis=1).values
    top = np.argsort(var)[::-1][:n_genes]
    X = df.values[top].T.astype(np.float32)
    genes = [ENTREZ_MARCADOR.get(g, g) for g in simb[top]]   # IDs numéricos -> símbolo (marcadores)
    y = doenca.values
    # classes com amostras suficientes, e no máximo `por_classe` por classe
    rng = np.random.default_rng(seed)
    idx = []
    for c in sorted(set(y)):
        i = np.flatnonzero(y == c)
        if len(i) >= min_amostras:
            idx.extend(rng.choice(i, min(len(i), por_classe), replace=False))
    idx = np.array(sorted(idx))
    return X[idx], y[idx], genes


def gerar_demo(n_genes, por_classe, seed, log, n_classes=12):
    """Dados sintéticos do mesmo formato (só para testar o código)."""
    rng = np.random.default_rng(seed)
    nomes = list(CODIGOS.keys())[:n_classes]
    genes = [f"GENE{i}" for i in range(n_genes)]
    genes[:4] = ["GATA3", "ESR1", "NAPSA", "NKX2-1"]
    X, y = [], []
    base = rng.normal(5, 1.5, n_genes)
    for k, nome in enumerate(nomes):
        assinatura = rng.choice(n_genes, 25, replace=False)
        efeito = np.zeros(n_genes)
        efeito[assinatura] = rng.normal(0, 1.2, 25)
        if k < 4:
            efeito[k] += 3
        X.append(base + efeito + rng.normal(0, 1.5, (por_classe, n_genes)))
        y += [nome] * por_classe
    log("[demo] dados sintéticos (não são TCGA)")
    return np.vstack(X).astype(np.float32), np.array(y), genes


# ----------------------------------------------------------------------------
# 2. Modelos
# ----------------------------------------------------------------------------
def montar_modelos(seed, n_jobs):
    """Cada modelo é um Pipeline: seleção/padronização ficam DENTRO da validação."""
    return {
        "Piso (mais frequente)": Pipeline([("m", DummyClassifier(strategy="most_frequent"))]),
        "KNN (k=5)": Pipeline([("p", StandardScaler()), ("s", SelectKBest(f_classif, k=1000)),
                               ("m", KNeighborsClassifier(5))]),
        "Random Forest": Pipeline([("s", SelectKBest(f_classif, k=500)),
                                   ("m", RandomForestClassifier(300, n_jobs=n_jobs,
                                                                random_state=seed))]),
        "Gradient Boosting": Pipeline([("s", SelectKBest(f_classif, k=200)),
                                       ("m", HistGradientBoostingClassifier(
                                           max_iter=40, learning_rate=0.15, max_leaf_nodes=8,
                                           early_stopping=False, random_state=seed))]),
        "SVM linear": GridSearchCV(
            Pipeline([("p", StandardScaler()), ("m", LinearSVC(max_iter=3000, random_state=seed))]),
            {"m__C": [1e-4, 1e-3, 1e-2, 1e-1]}, cv=3, n_jobs=n_jobs),
        "Elastic net": GridSearchCV(
            Pipeline([("p", StandardScaler()),
                      ("m", LogisticRegression(penalty="elasticnet", solver="saga",
                                               max_iter=200, tol=1e-3, random_state=seed))]),
            {"m__C": [0.01, 0.1], "m__l1_ratio": [0.3, 0.9]}, cv=3, n_jobs=n_jobs),
    }


def validacao_aninhada(X, y, modelos, seed, log):
    """5 dobras externas; hiperparâmetros escolhidos só dentro do treino (3 dobras)."""
    ext = StratifiedKFold(5, shuffle=True, random_state=seed)
    res, previsoes = {}, {}
    for nome, mod in modelos.items():
        t0 = time.time()
        acc, f1, pred = [], [], np.empty(len(y), dtype=object)
        for tr, te in ext.split(X, y):
            mod.fit(X[tr], y[tr])
            p = mod.predict(X[te])
            pred[te] = p
            acc.append(accuracy_score(y[te], p))
            f1.append(f1_score(y[te], p, average="macro"))
        res[nome] = dict(acc=float(np.mean(acc)), acc_dp=float(np.std(acc)),
                         f1=float(np.mean(f1)), f1_dp=float(np.std(f1)),
                         tempo_s=float(time.time() - t0))
        previsoes[nome] = pred
        log(f"   {nome:22s} acurácia={np.mean(acc):.3f} ± {np.std(acc):.3f} | "
            f"F1 macro={np.mean(f1):.3f} ± {np.std(f1):.3f} | {time.time() - t0:5.0f}s")
    return res, previsoes


def caminho_regularizacao(X, y, seed, log, n_jobs=-1):
    """Elastic net com C crescente: genes usados x acurácia no teste."""
    from joblib import Parallel, delayed
    tr, te = next(StratifiedKFold(4, shuffle=True, random_state=seed).split(X, y))
    esc = StandardScaler().fit(X[tr])
    Xtr, Xte = esc.transform(X[tr]), esc.transform(X[te])
    Cs = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.03, 0.1, 0.5]
    l1s = (0.1, 0.5, 0.95)

    def ajustar(l1, C):
        m = LogisticRegression(penalty="elasticnet", solver="saga", C=C, l1_ratio=l1,
                               max_iter=200, tol=1e-3, random_state=seed).fit(Xtr, y[tr])
        return dict(C=C, genes=int((np.abs(m.coef_).max(axis=0) > 1e-8).sum()),
                    acc=float(m.score(Xte, y[te])))

    todos = Parallel(n_jobs=n_jobs)(delayed(ajustar)(l1, C) for l1 in l1s for C in Cs)
    out = {l1: todos[i * len(Cs):(i + 1) * len(Cs)] for i, l1 in enumerate(l1s)}
    for l1, linha in out.items():
        log(f"   l1_ratio={l1}: " + " ".join(f"[C={d['C']}: {d['genes']} genes, {d['acc']:.2f}]"
                                           for d in linha))
    return out


def experimento_vazamento(X, y, seed, log, repeticoes=3):
    """Rótulos embaralhados: seleção feita ANTES da validação x DENTRO dela."""
    ext = StratifiedKFold(5, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    ks = [10, 50, 200, 1000]
    chance = 1.0 / len(set(y))
    res = {"vazado": {k: [] for k in ks}, "correto": {k: [] for k in ks}}
    for rep in range(repeticoes):
        yp = rng.permutation(y)                        # rótulos sem relação com X
        for k in ks:
            # (a) ERRADO: escolhe os k genes olhando TODAS as amostras e rótulos
            Xk = StandardScaler().fit_transform(
                SelectKBest(f_classif, k=k).fit_transform(X, yp))
            a = cross_val_predict(LinearSVC(C=1e-2, max_iter=3000), Xk, yp, cv=ext)
            res["vazado"][k].append(accuracy_score(yp, a))
            # (b) CERTO: a seleção acontece dentro de cada dobra de treino
            pipe = Pipeline([("s", SelectKBest(f_classif, k=k)), ("p", StandardScaler()),
                             ("m", LinearSVC(C=1e-2, max_iter=3000))])
            b = cross_val_predict(pipe, X, yp, cv=ext)
            res["correto"][k].append(accuracy_score(yp, b))
    # rótulos verdadeiros, k=200, para comparar
    yv = {}
    Xk = StandardScaler().fit_transform(SelectKBest(f_classif, k=200).fit_transform(X, y))
    yv["vazado"] = accuracy_score(y, cross_val_predict(LinearSVC(C=1e-2, max_iter=3000), Xk, y, cv=ext))
    pipe = Pipeline([("s", SelectKBest(f_classif, k=200)), ("p", StandardScaler()),
                     ("m", LinearSVC(C=1e-2, max_iter=3000))])
    yv["correto"] = accuracy_score(y, cross_val_predict(pipe, X, y, cv=ext))
    log(f"   chance = {chance:.3f}")
    for k in ks:
        log(f"   k={k:5d}: rótulos embaralhados -> vazado={np.mean(res['vazado'][k]):.3f}"
            f"  correto={np.mean(res['correto'][k]):.3f}")
    log(f"   rótulos verdadeiros (k=200): vazado={yv['vazado']:.3f}  correto={yv['correto']:.3f}")
    return dict(ks=ks, chance=chance, embaralhado=res, verdadeiro=yv)


def analisar_genes(X, y, genes, seed, log):
    """Elastic net final (todos os dados) e genes mais fortes de cada tipo."""
    esc = StandardScaler().fit(X)
    m = LogisticRegression(penalty="elasticnet", solver="saga", C=0.05, l1_ratio=0.9,
                           max_iter=300, tol=1e-3, random_state=seed).fit(esc.transform(X), y)
    usados = int((np.abs(m.coef_).max(axis=0) > 1e-8).sum())
    log(f"   elastic net final (C=0,05; l1_ratio=0,9): {usados} de {X.shape[1]} genes com coeficiente != 0")
    top = {}
    for k, classe in enumerate(m.classes_):
        ordem = np.argsort(m.coef_[k])[::-1][:20]
        top[classe] = [(genes[i], float(m.coef_[k][i])) for i in ordem]
    achados = {}
    for classe, lista in top.items():
        cod = CODIGOS.get(classe.lower(), classe[:4].upper())
        if cod in MARCADORES:
            nomes = [g for g, _ in lista]
            achou = {g: (nomes.index(g) + 1 if g in nomes else None) for g in MARCADORES[cod]}
            achados[cod] = achou
            log(f"   {cod:5s} marcadores nos 20 genes mais fortes: {achou} | top-5: {nomes[:5]}")
    return m.classes_, top, achados, usados


# ----------------------------------------------------------------------------
# 3. Figuras
# ----------------------------------------------------------------------------
def cod(c):
    return CODIGOS.get(c.lower(), c[:5].upper())


def fig_modelos(res, figs):
    nomes = list(res.keys())
    x = np.arange(len(nomes))
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    w = 0.38
    b1 = ax.bar(x - w / 2, [res[n]["acc"] for n in nomes], w, yerr=[res[n]["acc_dp"] for n in nomes],
                color=CANDY, edgecolor=TINTA, linewidth=0.5, label="acurácia",
                error_kw=dict(ecolor=TINTA, lw=0.8, capsize=2))
    b2 = ax.bar(x + w / 2, [res[n]["f1"] for n in nomes], w, yerr=[res[n]["f1_dp"] for n in nomes],
                color=VINHO, edgecolor=TINTA, linewidth=0.5, label="F1 macro",
                error_kw=dict(ecolor=TINTA, lw=0.8, capsize=2))
    ax.bar_label(b1, fmt="%.2f", fontsize=6.5, padding=2)
    ax.bar_label(b2, fmt="%.2f", fontsize=6.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" (", "\n(") for n in nomes], fontsize=7.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("validação cruzada aninhada (5 dobras)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_p1_modelos.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_caminho(cam, figs):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
    cores = {0.1: PASTEL, 0.5: CANDY, 0.95: VINHO}
    for l1, linha in cam.items():
        g = [d["genes"] for d in linha]
        a = [d["acc"] for d in linha]
        ax[0].plot(g, a, "-o", color=cores[l1], ms=3.5, lw=1.6, label=f"l1_ratio = {l1}")
        ax[1].plot([d["C"] for d in linha], g, "-o", color=cores[l1], ms=3.5, lw=1.6)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("genes com coeficiente ≠ 0")
    ax[0].set_ylabel("acurácia no teste")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("C (menor = mais regularização)")
    ax[1].set_ylabel("genes com coeficiente ≠ 0")
    fig.tight_layout()
    fig.savefig(figs / "fig_p1_caminho.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_vazamento(vz, figs):
    ks = vz["ks"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for chave, cor, rot in (("vazado", CARMIM, "seleção antes da validação (errado)"),
                            ("correto", TINTA, "seleção dentro da dobra (certo)")):
        m = [np.mean(vz["embaralhado"][chave][k]) for k in ks]
        e = [np.std(vz["embaralhado"][chave][k]) for k in ks]
        ax[0].errorbar(ks, m, yerr=e, fmt="-o", color=cor, ms=4, lw=1.8, capsize=2, label=rot)
    ax[0].axhline(vz["chance"], color=NEUTRO, ls="--", lw=1)
    ax[0].text(ks[-1], vz["chance"] + 0.012, "acaso", ha="right", color=NEUTRO, fontsize=8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("genes selecionados (k)")
    ax[0].set_ylabel("acurácia com rótulos embaralhados")
    ax[0].legend(fontsize=7.5, loc="upper right")
    ax[0].set_title("(a) sem nenhuma informação nos rótulos", fontsize=8.5)
    v = vz["verdadeiro"]
    b = ax[1].bar([0, 1], [v["vazado"], v["correto"]], color=[CARMIM, TINTA], edgecolor=TINTA,
                  linewidth=0.5, width=0.55)
    ax[1].bar_label(b, fmt="%.3f", fontsize=8, padding=2)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["errado", "certo"])
    ax[1].set_ylim(0, 1.08)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_title("(b) rótulos verdadeiros (k = 200)", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(figs / "fig_p1_vazamento.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_confusao(y, pred, nome_modelo, figs, log):
    classes = sorted(set(y))
    cm = confusion_matrix(y, pred, labels=classes).astype(float)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.3, 5.6))
    im = ax.imshow(cmn, cmap=CMAP_ROSA, vmin=0, vmax=1)
    rot = [cod(c) for c in classes]
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(rot, rotation=90, fontsize=6.5)
    ax.set_yticklabels(rot, fontsize=6.5)
    ax.grid(False)
    ax.set_xlabel("previsto")
    ax.set_ylabel("verdadeiro")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("fração da classe verdadeira", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_p1_confusao.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # pares mais confundidos
    pares = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pares.append((cm[i, j], rot[i], rot[j], cmn[i, j]))
    pares.sort(reverse=True)
    log(f"   confusões mais frequentes ({nome_modelo}): " +
        "; ".join(f"{a}→{b} ({int(n)} amostras, {f:.0%})" for n, a, b, f in pares[:6]))
    return [(a, b, int(n)) for n, a, b, f in pares[:10]]


def fig_genes(classes, top, achados, figs):
    escolhidas = [c for c in classes if cod(c) in achados][:6]
    if not escolhidas:
        return
    fig, ax = plt.subplots(2, 3, figsize=(9, 4.6))
    for a, classe in zip(ax.ravel(), escolhidas):
        lista = top[classe][:8][::-1]
        cores = [CARMIM if g in MARCADORES.get(cod(classe), []) else PASTEL for g, _ in lista]
        a.barh([g for g, _ in lista], [v for _, v in lista], color=cores, edgecolor=TINTA, linewidth=0.4)
        a.set_title(cod(classe), fontsize=9)
        a.tick_params(axis="y", labelsize=7)
        a.grid(axis="y", visible=False)
    for a in ax.ravel()[len(escolhidas):]:
        a.axis("off")
    fig.supxlabel("coeficiente do elastic net (escala padronizada); marcador conhecido em carmim", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_p1_genes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expr", help="matriz de expressão do Xena (.gz)")
    ap.add_argument("--fen", help="tabela de fenótipos do Xena (.gz)")
    ap.add_argument("--demo", action="store_true", help="dados sintéticos")
    ap.add_argument("--genes", type=int, default=3000, help="genes de maior variância mantidos")
    ap.add_argument("--por-classe", type=int, default=100, help="máx. de amostras por tipo")
    ap.add_argument("--min-amostras", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    figs, resd = Path("figs"), Path("results")
    figs.mkdir(exist_ok=True)
    resd.mkdir(exist_ok=True)
    estilo()
    log = Registro()
    t0 = time.time()
    np.random.seed(args.seed)

    if args.demo:
        X, y, genes = gerar_demo(min(args.genes, 1500), min(args.por_classe, 60), args.seed, log)
    else:
        if not (args.expr and args.fen):
            raise SystemExit("Informe --expr e --fen (ou use --demo). Veja o README.")
        X, y, genes = carregar_xena(args.expr, args.fen, args.genes, args.por_classe,
                                    args.min_amostras, args.seed, log)
    classes, cont = np.unique(y, return_counts=True)
    log(f"[dados] {X.shape[0]} amostras x {X.shape[1]} genes | {len(classes)} tipos de tumor "
        f"({cont.min()} a {cont.max()} amostras por tipo) | acaso = {1 / len(classes):.3f}")

    log("\n=== E1: modelos com validação cruzada aninhada ===")
    res, prev = validacao_aninhada(X, y, montar_modelos(args.seed, args.jobs), args.seed, log)
    fig_modelos(res, figs)
    melhor = max((n for n in res if n != "Piso (mais frequente)"), key=lambda n: res[n]["f1"])
    log(f"   melhor modelo (F1 macro): {melhor}")
    pares = fig_confusao(y, prev[melhor], melhor, figs, log)

    log("\n=== E2: caminho de regularização do elastic net ===")
    cam = caminho_regularizacao(X, y, args.seed, log, args.jobs)
    fig_caminho(cam, figs)

    log("\n=== E3: vazamento de seleção de atributos ===")
    vz = experimento_vazamento(X, y, args.seed, log)
    fig_vazamento(vz, figs)

    log("\n=== E4: genes escolhidos pelo elastic net x marcadores conhecidos ===")
    classes_m, top, achados, usados = analisar_genes(X, y, genes, args.seed, log)
    fig_genes(classes_m, top, achados, figs)

    with open(resd / "p1_resultados.json", "w", encoding="utf-8") as f:
        json.dump(dict(modelos=res, melhor=melhor, caminho={str(k): v for k, v in cam.items()},
                       vazamento=dict(ks=vz["ks"], chance=vz["chance"], verdadeiro=vz["verdadeiro"],
                                      embaralhado={t: {str(k): float(np.mean(v)) for k, v in d.items()}
                                                   for t, d in vz["embaralhado"].items()}),
                       genes_usados_elastic_net=usados, marcadores=achados, confusoes=pares,
                       n_amostras=int(X.shape[0]), n_genes=int(X.shape[1]),
                       n_classes=int(len(classes))), f, ensure_ascii=False, indent=2, default=str)
    log(f"\n[fim] {time.time() - t0:.0f}s | figuras em figs/, números em results/p1_resultados.json")
    (resd / "p1_saida_terminal.txt").write_text("\n".join(log.linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
