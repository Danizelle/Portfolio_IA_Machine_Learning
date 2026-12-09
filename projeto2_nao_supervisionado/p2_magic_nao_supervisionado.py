#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projeto 2 (Aprendizado NÃO supervisionado): o texto das cartas de Magic: The Gathering
redescobre as cores do jogo?
=====================================================================================

Pergunta: se um algoritmo lê apenas o TEXTO DE REGRAS das cartas, sem saber a cor, o
tipo ou o custo de nenhuma delas, os grupos que ele encontra coincidem com as cinco
cores do jogo (branco, azul, preto, vermelho, verde)? Cada cor tem uma "filosofia" de
mecânicas (azul: contra-mágicas e compra de cartas; preto: destruição e cemitério;
vermelho: dano direto; verde: criaturas grandes e mana; branco: proteção e ordem), e a
hipótese é que ela aparece nas palavras das cartas.

Os rótulos (cor, tipo) NUNCA entram no treino. Servem só para conferir, no final, se o
que o algoritmo achou faz sentido (validação externa), como em Hoadley et al. (2018)
para tumores.

Experimentos
  E1  Seis formas de agrupar (aleatório, k-means em TF-IDF, k-means em LSA, NMF, GMM,
      UMAP+HDBSCAN), comparadas com a cor e o tipo das cartas (ARI, NMI, silhueta).
  E2  Anatomia dos grupos: termos característicos, pureza de cor e cartas típicas.
  E3  Vazamento: o que acontece se as palavras "blue/black/..." e os símbolos de mana
      ficarem no texto? (o algoritmo "descobre" a cor porque ela está escrita)
  E4  Vizinhança e atipicidade: cartas parecidas (substitutas) e as mais incomuns.

Dados: Scryfall "Oracle Cards" (uma linha por carta única, ~150 MB, JSON). O script baixa
sozinho; se a rede bloquear, baixe o arquivo pelo navegador (ver README) e use --json.

Uso:
    py -3.12 p2_magic_nao_supervisionado.py                 # baixa e roda tudo
    py -3.12 p2_magic_nao_supervisionado.py --json oracle-cards.json
    py -3.12 p2_magic_nao_supervisionado.py --demo          # dados sintéticos, só teste
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
import time
import urllib.request
import warnings
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import Normalizer

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Estilo (mesma família rosa dos outros projetos) e cores do jogo
# ----------------------------------------------------------------------------
BLUSH, PASTEL, BLOSSOM, CANDY, ROUGE = "#FFE5EC", "#FFC2D1", "#FFB3C6", "#FF8FAB", "#FB6F92"
CARMIM, VINHO, TINTA, NEUTRO = "#C9184A", "#A4133C", "#590D22", "#9C8389"
CMAP_ROSA = LinearSegmentedColormap.from_list("rosa", [BLUSH, CANDY, TINTA])

COR_MTG = {"W": "#E9DFA7", "U": "#4C8BC9", "B": "#3B3B3B", "R": "#D1442F", "G": "#3E8F4F",
           "Multi": "#D4AF37", "Incolor": "#B9B0B3"}
ORDEM_COR = ["W", "U", "B", "R", "G", "Multi", "Incolor"]
NOME_COR = {"W": "Branco", "U": "Azul", "B": "Preto", "R": "Vermelho", "G": "Verde",
            "Multi": "Multicolor", "Incolor": "Incolor"}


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
URL_BULK = "https://api.scryfall.com/bulk-data"
CABECALHOS = {"User-Agent": "PortfolioIA-UnB/1.0 (trabalho academico)",
              "Accept": "application/json;q=0.9,*/*;q=0.8"}
LAYOUTS_FORA = {"token", "double_faced_token", "emblem", "art_series", "vanguard",
                "scheme", "planar", "reversible_card"}
PRIORIDADE_TIPO = ["Planeswalker", "Battle", "Land", "Creature", "Artifact",
                   "Enchantment", "Instant", "Sorcery"]


def baixar_oracle(destino, log, verificar_ssl=True):
    """Pergunta ao Scryfall onde está o arquivo de hoje e o baixa (~150 MB)."""
    import ssl
    ctx = None if verificar_ssl else ssl._create_unverified_context()
    req = urllib.request.Request(URL_BULK, headers=CABECALHOS)
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        lista = json.load(r)
    item = next(d for d in lista["data"] if d["type"] == "oracle_cards")
    log(f"[dados] baixando {item['name']} ({item['size'] / 1e6:.0f} MB, "
        f"atualizado em {item['updated_at'][:10]})")
    req = urllib.request.Request(item["download_uri"], headers=CABECALHOS)
    destino = os.path.join(os.path.dirname(destino) or ".", os.path.basename(item["download_uri"].split("?")[0]))
    os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
    with urllib.request.urlopen(req, timeout=300, context=ctx) as r, open(destino, "wb") as f:
        while True:
            bloco = r.read(1 << 20)
            if not bloco:
                break
            f.write(bloco)
    return destino


def tipo_principal(tipo):
    for t in PRIORIDADE_TIPO:
        if t in tipo:
            return t
    return "Outro"


def classe_cor(identidade):
    if len(identidade) == 0:
        return "Incolor"
    if len(identidade) == 1:
        return identidade[0]
    return "Multi"


def ler_arquivo(caminho):
    """Lê .json, .jsonl (um objeto por linha) ou qualquer um deles compactado em .gz.

    O formato é detectado pelo conteúdo, não pelo nome: o Scryfall já mudou a extensão
    do arquivo de download mais de uma vez.
    """
    with open(caminho, "rb") as f:
        compactado = f.read(2) == b"\x1f\x8b"
    abrir = gzip.open if compactado else open
    with abrir(caminho, "rt", encoding="utf-8") as f:
        texto = f.read()
    ini = texto.lstrip()[:1]
    if ini == "[":
        return json.loads(texto)
    return [json.loads(linha) for linha in texto.splitlines() if linha.strip()]


def carregar_cartas(caminho, log):
    """Lê o JSON e mantém só cartas de jogo em papel, com texto de regras."""
    bruto = ler_arquivo(caminho)
    cartas, fora = [], Counter()
    for c in bruto:
        if c.get("layout") in LAYOUTS_FORA:
            fora["layout"] += 1
            continue
        leg = c.get("legalities", {})
        # carta de torneio/Commander (descarta bordas prateadas e cartas só digitais)
        if all(leg.get(f, "not_legal") == "not_legal" for f in ("vintage", "legacy", "commander")):
            fora["não legal"] += 1
            continue
        tipo = c.get("type_line", "")
        if "Basic Land" in tipo:
            fora["terreno básico"] += 1
            continue
        faces = c.get("card_faces") or []
        texto = c.get("oracle_text") or " // ".join(f.get("oracle_text", "") for f in faces)
        if len(texto.split()) < 3:
            fora["sem texto"] += 1
            continue
        cartas.append(dict(nome=c["name"], tipo=tipo, texto=texto, cmc=float(c.get("cmc", 0)),
                           identidade=c.get("color_identity", [])))
    for c in cartas:
        c["cor"] = classe_cor(c["identidade"])
        c["tipo_principal"] = tipo_principal(c["tipo"])
    log(f"[dados] {len(bruto)} cartas no arquivo -> {len(cartas)} usadas "
        f"(descartadas: {dict(fora)})")
    return cartas


def gerar_demo(log, n=3000, seed=0):
    """Cartas sintéticas: vocabulário por cor + por tipo + ruído (só para testar o código)."""
    rng = np.random.default_rng(seed)
    voc = {
        "W": "protection lifelink exile attacking creature tapped prevent damage vigilance soldier",
        "U": "counter target spell draw cards library return hand flying copy scry",
        "B": "destroy target creature graveyard sacrifice lose life return deathtouch drain",
        "R": "damage haste target creature or player sacrifice first strike goblin burn",
        "G": "mana land counters trample reach search library creature power toughness fight",
    }
    comum = "when enters battlefield you may each opponent turn end beginning control until".split()
    tipos = {"Creature": "attack block creature", "Instant": "cast any time",
             "Sorcery": "cast only main phase", "Enchantment": "as long as aura",
             "Artifact": "equipped tap add"}
    cartas = []
    for _ in range(n):
        p = rng.random()
        ids = [rng.choice(list(voc))] if p < 0.7 else (
            list(rng.choice(list(voc), 2, replace=False)) if p < 0.85 else [])
        t = rng.choice(list(tipos))
        palavras = list(rng.choice(comum, 6)) + tipos[t].split()
        for i in ids:
            palavras += list(rng.choice(voc[i].split(), 7))
        if not ids:
            palavras += list(rng.choice(sum([v.split() for v in voc.values()], []), 6))
        texto = " ".join(palavras)
        cartas.append(dict(nome=f"Carta {len(cartas)}", tipo=t, texto=texto,
                           cmc=float(rng.integers(0, 8)), identidade=ids))
    for c in cartas:
        c["cor"] = classe_cor(c["identidade"])
        c["tipo_principal"] = c["tipo"]
    log(f"[demo] {len(cartas)} cartas sintéticas")
    return cartas


# ----------------------------------------------------------------------------
# 2. Texto -> números
# ----------------------------------------------------------------------------
PALAVRAS_COR = r"\b(white|blue|black|red|green)\b"
TERRENOS = r"\b(plains|island|swamp|mountain|forest)s?\b"


def limpar_texto(texto, nome, sem_cor=True):
    """Normaliza o texto de regras.

    sem_cor=True remove tudo o que "entrega" a cor: símbolos de mana coloridos, as
    palavras white/blue/black/red/green e os nomes dos terrenos básicos. Isso impede que
    o algoritmo acerte a cor apenas porque ela está escrita no texto (ver E3).
    """
    t = texto.lower()
    nome = nome.lower()
    for n in {nome, nome.split(",")[0], nome.split(" // ")[0]}:
        if len(n) > 2:
            t = t.replace(n, "~")
    t = re.sub(r"\([^)]*\)", " ", t)                      # texto de lembrete

    def simbolo(m):
        s = m.group(1)
        if s == "t":
            return " simtap "
        if s.isdigit():
            return " simgen "
        if s == "x":
            return " simx "
        if sem_cor:
            return " simcor " if re.search(r"[wubrg]", s) else " simout "
        return " sim" + "".join(sorted(set(re.findall(r"[wubrgc]", s)))) + " "

    t = re.sub(r"\{([^}]+)\}", simbolo, t)
    if sem_cor:
        t = re.sub(PALAVRAS_COR, " corpal ", t)
        t = re.sub(TERRENOS, " tipoterreno ", t)
    t = re.sub(r"\d+", " n ", t)
    return t


def vetorizar(cartas, sem_cor, semente):
    """TF-IDF (1-2 palavras) + custo de mana convertido, depois LSA (SVD) para 100 dim."""
    docs = [limpar_texto(c["texto"], c["nome"], sem_cor) for c in cartas]
    tfidf = TfidfVectorizer(token_pattern=r"[a-z~][a-z~']*", ngram_range=(1, 2),
                            min_df=5, max_df=0.4, max_features=8000, sublinear_tf=True)
    X = tfidf.fit_transform(docs)
    svd = TruncatedSVD(min(100, X.shape[1] - 1), random_state=semente)
    Z = Normalizer().fit_transform(svd.fit_transform(X))
    return X, Z, np.array(tfidf.get_feature_names_out())


# ----------------------------------------------------------------------------
# 3. Algoritmos de agrupamento
# ----------------------------------------------------------------------------
def tentar_umap(Z, n_comp, semente):
    try:
        import umap
    except ImportError:
        return None
    return umap.UMAP(n_components=n_comp, n_neighbors=30, min_dist=0.0, metric="cosine",
                     random_state=semente).fit_transform(Z)


def hdbscan_rotulos(E, tamanho):
    try:
        from sklearn.cluster import HDBSCAN
    except ImportError:
        import hdbscan
        return hdbscan.HDBSCAN(min_cluster_size=tamanho).fit_predict(E)
    return HDBSCAN(min_cluster_size=tamanho).fit_predict(E)


def escolher_k(Z, semente, log, candidatos=(8, 12, 16, 20, 24, 30, 40)):
    """Silhueta (cosseno) de k-means em LSA, em amostra de 5.000 cartas."""
    rng = np.random.default_rng(semente)
    amostra = rng.choice(len(Z), min(5000, len(Z)), replace=False)
    curva = {}
    for k in candidatos:
        r = MiniBatchKMeans(k, n_init=3, random_state=semente, batch_size=2048).fit_predict(Z)
        curva[k] = float(silhouette_score(Z[amostra], r[amostra], metric="cosine"))
    melhor = max(curva, key=curva.get)
    log("   silhueta por k: " + " ".join(f"[k={k}: {v:.3f}]" for k, v in curva.items()))
    return melhor, curva


def agrupar(X, Z, k, semente, log):
    """Devolve {método: rótulos}. Todos usam k grupos, exceto HDBSCAN (acha o seu k)."""
    rng = np.random.default_rng(semente)
    res = {}
    res["Aleatório (piso)"] = rng.integers(0, k, len(Z))
    t = time.time()
    res["k-means (TF-IDF)"] = MiniBatchKMeans(k, n_init=3, random_state=semente,
                                              batch_size=2048).fit_predict(X)
    res["k-means (LSA)"] = MiniBatchKMeans(k, n_init=5, random_state=semente,
                                           batch_size=2048).fit_predict(Z)
    log(f"   k-means: {time.time() - t:.0f}s")
    t = time.time()
    W = NMF(k, init="nndsvda", max_iter=300, random_state=semente).fit_transform(X)
    res["NMF (tópico dominante)"] = W.argmax(axis=1)
    log(f"   NMF: {time.time() - t:.0f}s")
    t = time.time()
    res["GMM (LSA, 30 dim.)"] = GaussianMixture(k, covariance_type="diag", n_init=1,
                                                random_state=semente).fit_predict(Z[:, :30])
    log(f"   GMM: {time.time() - t:.0f}s")
    t = time.time()
    E = tentar_umap(Z, 10, semente)
    if E is None:
        log("   (umap-learn não instalado: HDBSCAN será aplicado direto à LSA)")
        E = Z[:, :20]
    res["UMAP + HDBSCAN"] = hdbscan_rotulos(E, max(30, len(Z) // 400))
    log(f"   UMAP+HDBSCAN: {time.time() - t:.0f}s")
    return res


def avaliar(rotulos, cartas, Z, semente):
    """Validação EXTERNA (cor e tipo) + silhueta interna. Ruído do HDBSCAN = grupo próprio."""
    cor = [c["cor"] for c in cartas]
    tipo = [c["tipo_principal"] for c in cartas]
    rng = np.random.default_rng(semente)
    amostra = rng.choice(len(Z), min(5000, len(Z)), replace=False)
    out = dict(
        k=int(len(set(rotulos)) - (1 if -1 in rotulos else 0)),
        ruido=float(np.mean(rotulos == -1)),
        ari_cor=float(adjusted_rand_score(cor, rotulos)),
        nmi_cor=float(normalized_mutual_info_score(cor, rotulos)),
        nmi_tipo=float(normalized_mutual_info_score(tipo, rotulos)),
    )
    r = rotulos[amostra]
    out["silhueta"] = float(silhouette_score(Z[amostra], r, metric="cosine")) if len(set(r)) > 1 else float("nan")
    return out


# ----------------------------------------------------------------------------
# 4. Análises
# ----------------------------------------------------------------------------
def anatomia(rotulos, cartas, X, Z, termos, log, topo=8):
    """Para cada grupo: tamanho, cor dominante e pureza, termos típicos e cartas centrais."""
    cor = np.array([c["cor"] for c in cartas])
    media_global = np.asarray(X.mean(axis=0)).ravel()
    X = X.tocsr()
    grupos = []
    for g in sorted(set(rotulos) - {-1}):
        idx = np.where(rotulos == g)[0]
        cnt = Counter(cor[idx])
        dominante, n_dom = cnt.most_common(1)[0]
        escore = np.asarray(X[idx].mean(axis=0)).ravel() - media_global
        top = [str(termos[i]) for i in np.argsort(escore)[::-1][:topo]]
        centro = Z[idx].mean(axis=0)
        centro /= np.linalg.norm(centro) + 1e-9
        proximas = idx[np.argsort(Z[idx] @ centro)[::-1][:3]]
        grupos.append(dict(grupo=int(g), n=int(len(idx)), cor_dominante=dominante,
                           pureza=float(n_dom / len(idx)), termos=top,
                           cartas=[cartas[i]["nome"] for i in proximas]))
    grupos.sort(key=lambda d: -d["n"])
    log("   grupo   n   cor dominante (pureza) | termos típicos | cartas centrais")
    for d in grupos:
        log(f"   {d['grupo']:3d} {d['n']:5d}   {NOME_COR[d['cor_dominante']]:10s} "
            f"({d['pureza']:.0%}) | {', '.join(d['termos'][:6])} | {'; '.join(d['cartas'])}")
    return grupos


def vizinhos(Z, cartas, nomes, log, n=8):
    """Cartas mais parecidas (cosseno em LSA): úteis como substitutas num baralho."""
    idx_nome = {}
    for i, c in enumerate(cartas):
        idx_nome.setdefault(c["nome"].lower(), i)
    saida = {}
    for nome in nomes:
        i = idx_nome.get(nome.lower())
        if i is None:
            log(f"   '{nome}' não encontrada")
            continue
        sim = Z @ Z[i]
        ordem = [j for j in np.argsort(sim)[::-1] if j != i][:n]
        saida[nome] = [(cartas[j]["nome"], float(sim[j])) for j in ordem]
        log(f"   {cartas[i]['nome']}: " + "; ".join(f"{cartas[j]['nome']} ({sim[j]:.2f})" for j in ordem))
    return saida


def atipicas(Z, cartas, log, n=15):
    """Cartas mais isoladas em relação às vizinhas (fator de outlier local)."""
    lof = LocalOutlierFactor(n_neighbors=30, metric="cosine", n_jobs=-1).fit(Z)
    esc = -lof.negative_outlier_factor_
    ordem = np.argsort(esc)[::-1][:n]
    saida = [(cartas[i]["nome"], float(esc[i])) for i in ordem]
    log("   mais atípicas: " + "; ".join(f"{a} ({b:.1f})" for a, b in saida))
    return saida


# ----------------------------------------------------------------------------
# 5. Figuras
# ----------------------------------------------------------------------------
def fig_metodos(av, curva, k_esc, caminho):
    import textwrap
    ks = sorted(curva)
    com_curva = len(ks) > 1
    fig, ax = plt.subplots(1, 3 if com_curva else 2, figsize=(13 if com_curva else 9, 3.9),
                           gridspec_kw={"width_ratios": [1, 1.7, 1.7] if com_curva else [1, 1]})
    if com_curva:
        ax[0].plot(ks, [curva[k] for k in ks], "-o", color=VINHO)
        ax[0].axvline(k_esc, color=NEUTRO, ls="--", lw=1)
        ax[0].set_xlabel("número de grupos k")
        ax[0].set_ylabel("silhueta (k-means em LSA)")
        ax = ax[1:]
    nomes = list(av)
    x = np.arange(len(nomes))
    cores = [PASTEL, BLOSSOM, CANDY, ROUGE, CARMIM, VINHO]
    for a, chave, titulo in ((ax[0], "nmi_cor", "NMI com a cor"), (ax[1], "nmi_tipo", "NMI com o tipo")):
        a.bar(x, [av[n][chave] for n in nomes], color=cores[:len(nomes)], edgecolor=TINTA, lw=0.5)
        topo = max(av[n][chave] for n in nomes)
        for xi, n in zip(x, nomes):
            a.text(xi, av[n][chave] + 0.015 * topo, f"{av[n][chave]:.3f}", ha="center",
                   va="bottom", fontsize=7)
        a.set_ylim(0, topo * 1.15)
        a.set_xticks(x)
        a.set_xticklabels([textwrap.fill(n, 11) for n in nomes], fontsize=7)
        a.set_ylabel(titulo)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def fig_cluster_cor(rotulos, cartas, caminho):
    cor = np.array([c["cor"] for c in cartas])
    grupos = sorted(set(rotulos) - {-1}, key=lambda g: -np.sum(rotulos == g))
    M = np.array([[np.mean(cor[rotulos == g] == c) for c in ORDEM_COR] for g in grupos])
    fig, ax = plt.subplots(figsize=(6.2, 0.28 * len(grupos) + 1.6))
    im = ax.imshow(M, cmap=CMAP_ROSA, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ORDEM_COR)))
    ax.set_xticklabels([NOME_COR[c] for c in ORDEM_COR], rotation=45, ha="right")
    ax.set_yticks(range(len(grupos)))
    ax.set_yticklabels([f"grupo {g} (n={np.sum(rotulos == g)})" for g in grupos], fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="fração do grupo")
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def fig_mapa(Z, cartas, rotulos, semente, caminho, n_max=9000):
    rng = np.random.default_rng(semente)
    idx = rng.choice(len(Z), min(n_max, len(Z)), replace=False)
    E = tentar_umap(Z[idx], 2, semente)
    if E is None:
        from sklearn.manifold import TSNE
        E = TSNE(2, perplexity=30, init="pca", random_state=semente).fit_transform(Z[idx])
    cor = np.array([c["cor"] for c in cartas])[idx]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    for c in ORDEM_COR:
        m = cor == c
        ax[0].scatter(E[m, 0], E[m, 1], s=3, color=COR_MTG[c], label=NOME_COR[c], alpha=0.7, lw=0)
    ax[0].legend(markerscale=4, fontsize=7, loc="best")
    ax[0].set_title("colorido pela cor da carta (rótulo, nunca usado no treino)")
    r = rotulos[idx]
    ax[1].scatter(E[:, 0], E[:, 1], s=3, c=r, cmap="tab20", alpha=0.7, lw=0)
    ax[1].set_title("colorido pelos grupos encontrados (k-means em LSA)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def fig_vazamento(res, caminho):
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    rot = ["sem cor no texto\n(correto)", "com palavras e\nsímbolos de cor"]
    v = [res["limpo"]["nmi_cor"], res["vazado"]["nmi_cor"]]
    ax.bar(rot, v, color=[VINHO, CANDY], edgecolor=TINTA, lw=0.5)
    for i, y in enumerate(v):
        ax.text(i, y + 0.015 * max(v), f"{y:.3f}", ha="center", va="bottom")
    ax.set_ylabel("NMI com a cor (k-means em LSA)")
    ax.set_ylim(0, max(v) * 1.2)
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Principal
# ----------------------------------------------------------------------------
def principal():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None, help="arquivo oracle-cards*.json já baixado")
    ap.add_argument("--dados", default="dados", help="pasta onde o arquivo é guardado")
    ap.add_argument("--demo", action="store_true", help="dados sintéticos (só teste)")
    ap.add_argument("--k", type=int, default=None, help="número de grupos (padrão: escolhido pela silhueta)")
    ap.add_argument("--cartas", default="Counterspell;Lightning Bolt;Swords to Plowshares;Sol Ring",
                    help="cartas para o experimento de vizinhança, separadas por ;")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--sem-verificar-ssl", action="store_true",
                    help="só se o antivírus bloquear o download (erro de certificado)")
    args = ap.parse_args()

    estilo()
    log = Registro()
    t0 = time.time()
    os.makedirs("figs", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    if args.demo:
        cartas = gerar_demo(log, seed=args.semente)
    else:
        achados = sorted(glob.glob(os.path.join(args.dados, "oracle-cards*")))
        caminho = args.json or (achados[-1] if achados else os.path.join(args.dados, "oracle-cards.json"))
        if not os.path.exists(caminho):
            try:
                caminho = baixar_oracle(caminho, log, verificar_ssl=not args.sem_verificar_ssl)
            except Exception as e:                      # rede, certificado, bloqueio
                sys.exit(f"Não consegui baixar ({e}).\nBaixe 'Oracle Cards' em "
                         "https://scryfall.com/docs/api/bulk-data pelo navegador e rode com "
                         "--json caminho\\do\\arquivo.json")
        cartas = carregar_cartas(caminho, log)

    cont = Counter(c["cor"] for c in cartas)
    log("[dados] cartas por cor: " + ", ".join(f"{NOME_COR[c]}={cont[c]}" for c in ORDEM_COR))

    # --- texto -> números (sem pistas de cor) ----------------------------------
    t = time.time()
    X, Z, termos = vetorizar(cartas, sem_cor=True, semente=args.semente)
    log(f"[texto] TF-IDF {X.shape[0]} x {X.shape[1]} termos -> LSA {Z.shape[1]} dimensões "
        f"({time.time() - t:.0f}s)")

    log("\n=== escolha do número de grupos ===")
    if args.k:
        k, curva = args.k, {}
        log(f"   k fixado em {k}")
    else:
        k, curva = escolher_k(Z, args.semente, log)
        log(f"   k escolhido pela silhueta: {k}")
    if not curva:
        curva = {k: float("nan")}

    log("\n=== E1: seis formas de agrupar, avaliadas com a cor e o tipo (rótulos só no fim) ===")
    rot = agrupar(X, Z, k, args.semente, log)
    av = {n: avaliar(r, cartas, Z, args.semente) for n, r in rot.items()}
    for n, a in av.items():
        log(f"   {n:24s} k={a['k']:3d} ruído={a['ruido']:.0%} | ARI(cor)={a['ari_cor']:.3f} "
            f"NMI(cor)={a['nmi_cor']:.3f} NMI(tipo)={a['nmi_tipo']:.3f} silhueta={a['silhueta']:.3f}")

    log("\n=== E2: anatomia dos grupos do k-means em LSA ===")
    grupos = anatomia(rot["k-means (LSA)"], cartas, X, Z, termos, log)

    log("\n=== E3: vazamento de cor no texto ===")
    _, Zv, _ = vetorizar(cartas, sem_cor=False, semente=args.semente)
    rv = MiniBatchKMeans(k, n_init=5, random_state=args.semente, batch_size=2048).fit_predict(Zv)
    vaz = {"limpo": av["k-means (LSA)"], "vazado": avaliar(rv, cartas, Zv, args.semente)}
    log(f"   NMI(cor): sem pistas={vaz['limpo']['nmi_cor']:.3f} | com palavras/símbolos de cor="
        f"{vaz['vazado']['nmi_cor']:.3f}  (ARI: {vaz['limpo']['ari_cor']:.3f} -> {vaz['vazado']['ari_cor']:.3f})")

    log("\n=== E4: vizinhança e atipicidade ===")
    viz = vizinhos(Z, cartas, [s.strip() for s in args.cartas.split(";") if s.strip()], log)
    atip = atipicas(Z, cartas, log)

    log("\n[figuras]")
    fig_metodos({n: av[n] for n in av}, curva, k, "figs/fig_p2_metodos.png")
    fig_cluster_cor(rot["k-means (LSA)"], cartas, "figs/fig_p2_grupos_cor.png")
    fig_mapa(Z, cartas, rot["k-means (LSA)"], args.semente, "figs/fig_p2_mapa.png")
    fig_vazamento(vaz, "figs/fig_p2_vazamento.png")

    with open("results/p2_resultados.json", "w", encoding="utf-8") as f:
        json.dump(dict(n_cartas=len(cartas), k=k, silhueta_k=curva, metodos=av, grupos=grupos,
                       vazamento=vaz, vizinhos=viz, atipicas=atip,
                       cartas_por_cor={c: cont[c] for c in ORDEM_COR}),
                  f, ensure_ascii=False, indent=2)
    log(f"\n[fim] {time.time() - t0:.0f}s | figuras em figs/, números em results/p2_resultados.json")
    with open("results/p2_saida_terminal.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log.linhas))


if __name__ == "__main__":
    principal()
