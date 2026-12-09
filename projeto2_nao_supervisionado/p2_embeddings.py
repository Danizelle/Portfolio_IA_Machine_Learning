# -*- coding: utf-8 -*-
"""
Projeto 2 - extensão: a cor aparece com representações de linguagem modernas?

O script principal (p2_magic_nao_supervisionado.py) mostrou que, com TF-IDF + LSA,
os grupos de cartas quase não coincidem com a cor (NMI ~0,07). Ficam duas perguntas:

  P1. O resultado fraco vem da representação? TF-IDF conta palavras e ignora o
      sentido. Aqui o texto é representado por modelos de linguagem pré-treinados
      (sentence-transformers), que colocam frases de sentido parecido perto uma
      da outra, mesmo com palavras diferentes.

  P2. A cor não está no texto, ou está e o agrupamento não a encontra? Para
      separar as duas coisas usamos um "teste de sondagem" (probe): uma regressão
      logística tenta PREVER a cor a partir de cada representação, com validação
      cruzada. Isso não faz parte do agrupamento (que continua sem rótulos): é só
      uma régua para medir quanta informação de cor a representação carrega.
      Se a sondagem acerta bem e o agrupamento não, a cor está no texto, mas não
      é o que mais organiza as cartas.

As mesmas pistas diretas de cor são neutralizadas (palavras de cor, terrenos
básicos e símbolos de mana coloridos). O E-vazamento repete tudo sem neutralizar.

Uso (na pasta do Projeto 2, com o arquivo já baixado):
    py -3.12 p2_embeddings.py --json "dados/oracle-cards-AAAAMMDD.jsonl.gz"
Requer: pip install sentence-transformers  (usa a GPU se houver)
Saídas: figs/fig_p2_embeddings.png, results/p2_embeddings.json,
        results/p2_embeddings_terminal.txt
"""

import argparse
import json
import os
import re
import time
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import Normalizer

import p2_magic_nao_supervisionado as base     # carregamento, limpeza, LSA e avaliação

MODELOS = {                                     # nome curto -> modelo do Hugging Face
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",     # 384 dim., rápido
    "MPNet": "sentence-transformers/all-mpnet-base-v2",     # 768 dim., mais preciso
}
CORES_LEG = {"TF-IDF + LSA": "#FFB3C6", "MiniLM": "#FB6F92", "MPNet": "#A4133C"}
TINTA = "#590D22"


class Registro:
    def __init__(self):
        self.linhas = []

    def __call__(self, *t):
        s = " ".join(str(x) for x in t)
        print(s, flush=True)
        self.linhas.append(s)


# ----------------------------------------------------------------------------
# 1. Texto em linguagem natural (para o modelo de linguagem)
# ----------------------------------------------------------------------------
PAL_COR = re.compile(r"\b(white|blue|black|red|green)\b", re.I)
TERRENOS = re.compile(r"\b(plains|islands?|swamps?|mountains?|forests?)\b", re.I)


def texto_natural(texto, nome, sem_cor=True):
    """Mesma neutralização do script principal, mas mantendo frases legíveis.

    O TF-IDF recebe tokens como 'simcor'; um modelo de linguagem entende melhor
    frases normais. Por isso: o nome vira 'this card', o lembrete entre parênteses
    sai, símbolos de mana coloridos viram '{M}', palavras de cor viram 'chosen-color'
    e terrenos básicos viram 'basic-land'."""
    t = texto
    for n in {nome, nome.split(",")[0], nome.split(" // ")[0]}:
        if len(n) > 2:
            t = t.replace(n, "this card")
    t = re.sub(r"\([^)]*\)", " ", t)
    if sem_cor:
        t = re.sub(r"\{([^}]+)\}",
                   lambda m: "{M}" if re.search(r"[WUBRG]", m.group(1)) else m.group(0), t)
        t = PAL_COR.sub("chosen-color", t)
        t = TERRENOS.sub("basic-land", t)
    return re.sub(r"\s+", " ", t).strip()


def embutir(docs, modelo, log, lote=128):
    from sentence_transformers import SentenceTransformer
    import torch
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    t = time.time()
    m = SentenceTransformer(modelo, device=disp)
    E = m.encode(docs, batch_size=lote, show_progress_bar=False,
                 normalize_embeddings=True, convert_to_numpy=True)
    log(f"   {modelo.split('/')[-1]}: {E.shape[0]} x {E.shape[1]} em {time.time() - t:.0f}s ({disp})")
    return E.astype(np.float32)


# ----------------------------------------------------------------------------
# 2. Avaliações
# ----------------------------------------------------------------------------
def sondagem(Z, y, semente):
    """Regressão logística (5 dobras estratificadas) prevendo y a partir de Z.
    Devolve acurácia balanceada, F1 macro e as predições (para a matriz de confusão)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=semente)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    prob = cross_val_predict(clf, Z, y, cv=cv, n_jobs=-1, method="predict_proba")
    classes = np.unique(y)                       # ordem usada pelo sklearn
    pred = classes[prob.argmax(axis=1)]
    return dict(acc_bal=float(balanced_accuracy_score(y, pred)),
                f1_macro=float(f1_score(y, pred, average="macro"))), (pred, prob, classes)


def agrupar_avaliar(Z, cartas, k, semente):
    r = MiniBatchKMeans(k, n_init=5, random_state=semente, batch_size=2048).fit_predict(Z)
    return base.avaliar(r, cartas, Z, semente)


# ----------------------------------------------------------------------------
# 3. Figura
# ----------------------------------------------------------------------------
def figura(res, cm, rotulos_cm, caminho):
    base.estilo()
    nomes = list(res)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    x = np.arange(len(nomes))
    for j, (chave, tit, piso) in enumerate((
            ("nmi_cor", "(a) Agrupamento: NMI com a cor", 0.0),
            ("acc_bal", "(b) Sondagem: acurácia balanceada da cor", 1 / 7))):
        limpo = [res[n]["limpo"][chave] for n in nomes]
        vaz = [res[n]["vazado"][chave] for n in nomes]
        ax[j].bar(x - 0.2, limpo, 0.38, color=[CORES_LEG[n] for n in nomes], label="pistas de cor removidas")
        ax[j].bar(x + 0.2, vaz, 0.38, color=[CORES_LEG[n] for n in nomes], alpha=0.45,
                  hatch="//", edgecolor=TINTA, label="pistas mantidas")
        fmt = "{:.3f}" if chave == "nmi_cor" else "{:.2f}"
        for xi, v in zip(x - 0.2, limpo):
            ax[j].text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
        for xi, v in zip(x + 0.2, vaz):
            ax[j].text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
        ax[j].set_ylim(0, max(limpo + vaz) * 1.15)
        if piso:
            ax[j].axhline(piso, color=TINTA, ls=":", lw=1)
            ax[j].text(len(nomes) - 0.5, piso, "acaso", fontsize=7, va="bottom", ha="right")
        ax[j].set_xticks(x, nomes)
        ax[j].set_title(tit, fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#C9A0AC", label="pistas de cor removidas"),
                        Patch(facecolor="white", hatch="//", edgecolor=TINTA, label="pistas de cor mantidas")],
               loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.36, -0.06), frameon=False)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax[2].imshow(cmn, cmap=base.CMAP_ROSA if hasattr(base, "CMAP_ROSA") else "RdPu", vmin=0, vmax=1)
    ax[2].set_xticks(range(len(rotulos_cm)), rotulos_cm, rotation=45, ha="right", fontsize=7)
    ax[2].set_yticks(range(len(rotulos_cm)), rotulos_cm, fontsize=7)
    for i in range(len(rotulos_cm)):
        for j in range(len(rotulos_cm)):
            ax[2].text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=6,
                       color="white" if cmn[i, j] > 0.5 else TINTA)
    ax[2].set_xlabel("cor prevista")
    ax[2].set_ylabel("cor real")
    ax[2].set_title("(c) Sondagem com o melhor modelo", fontsize=9)
    ax[2].grid(False)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Principal
# ----------------------------------------------------------------------------
def principal():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", required=True, help="arquivo oracle-cards já baixado (.json ou .jsonl.gz)")
    ap.add_argument("--k", type=int, default=30, help="grupos do k-means (30 = escolhido no script principal)")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--modelos", default="MiniLM,MPNet")
    args = ap.parse_args()

    log = Registro()
    t0 = time.time()
    os.makedirs("figs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    cartas = base.carregar_cartas(args.json, log)
    y = np.array([c["cor"] for c in cartas])
    yt = np.array([c["tipo_principal"] for c in cartas])
    log("[dados] cartas por cor: " + str(dict(Counter(y))))

    res, preds = {}, {}
    log("\n=== representações ===")
    reps = {}
    for sem_cor, chave in ((True, "limpo"), (False, "vazado")):
        _, Z, _ = base.vetorizar(cartas, sem_cor=sem_cor, semente=args.semente)
        reps[("TF-IDF + LSA", chave)] = Z
        docs = [texto_natural(c["texto"], c["nome"], sem_cor) for c in cartas]
        nomes = [c["nome"] for c in cartas]
        if sem_cor and "Lightning Bolt" in nomes:
            log("   exemplo de texto neutralizado: " + docs[nomes.index("Lightning Bolt")])
        for nome in args.modelos.split(","):
            reps[(nome, chave)] = embutir(docs, MODELOS[nome], log)

    log("\n=== E5: agrupamento (k-means, k=%d) e sondagem linear (5 dobras) ===" % args.k)
    for (nome, chave), Z in reps.items():
        t = time.time()
        a = agrupar_avaliar(Z, cartas, args.k, args.semente)
        s, p = sondagem(Z, y, args.semente)
        st, _ = sondagem(Z, yt, args.semente)
        a.update(s)
        a["tipo_acc_bal"] = st["acc_bal"]
        res.setdefault(nome, {})[chave] = a
        preds[(nome, chave)] = p
        log(f"   {nome:13s} {chave:6s} | NMI(cor)={a['nmi_cor']:.3f} ARI(cor)={a['ari_cor']:.3f} "
            f"NMI(tipo)={a['nmi_tipo']:.3f} silhueta={a['silhueta']:.3f} | sondagem cor: "
            f"acc.bal={a['acc_bal']:.3f} F1={a['f1_macro']:.3f} | sondagem tipo: acc.bal={a['tipo_acc_bal']:.3f}"
            f"  ({time.time() - t:.0f}s)")

    melhor = max(res, key=lambda n: res[n]["limpo"]["acc_bal"])
    ordem = list(base.ORDEM_COR) if hasattr(base, "ORDEM_COR") else sorted(set(y))
    rot = [base.NOME_COR.get(c, c) if hasattr(base, "NOME_COR") else c for c in ordem]
    pred, prob, classes = preds[(melhor, "limpo")]
    cm = confusion_matrix(y, pred, labels=ordem)
    log(f"\n   melhor sondagem (sem pistas): {melhor}")
    log("   acerto por cor: " + ", ".join(f"{r}={cm[i, i] / cm[i].sum():.0%}" for i, r in enumerate(rot)))

    # cartas mais "típicas" e mais "fora da cor" segundo a sondagem do melhor modelo
    # (probabilidades da validação cruzada: cada carta foi prevista sem ser vista no treino)
    idx_cor = {c: i for i, c in enumerate(classes)}
    p_real = prob[np.arange(len(y)), [idx_cor[c] for c in y]]
    mono = np.array([len(c["identidade"]) == 1 for c in cartas])
    outra = np.array([pred[i] != y[i] and pred[i] in "WUBRG" for i in range(len(y))])
    fora = [int(i) for i in np.argsort(p_real) if mono[i] and outra[i]][:10]
    log("   cartas monocoloridas cujo texto 'parece' de outra cor (menor prob. da cor real):")
    exemplos = []
    for i in fora:
        prev = pred[i]
        exemplos.append(dict(nome=cartas[i]["nome"], cor=y[i], parece=str(prev), p_real=float(p_real[i])))
        log(f"      {cartas[i]['nome']:35s} cor={y[i]:8s} parece={prev:8s} p={p_real[i]:.2f}")

    figura(res, cm, rot, "figs/fig_p2_embeddings.png")
    with open("results/p2_embeddings.json", "w", encoding="utf-8") as f:
        json.dump(dict(k=args.k, resultados=res, melhor=melhor, matriz_confusao=cm.tolist(),
                       ordem_cor=ordem, fora_da_cor=exemplos,
                       modelos={n: MODELOS[n] for n in args.modelos.split(",")}),
                  f, ensure_ascii=False, indent=2)
    log(f"\n[fim] {time.time() - t0:.0f}s | figs/fig_p2_embeddings.png, results/p2_embeddings.json")
    with open("results/p2_embeddings_terminal.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log.linhas))


if __name__ == "__main__":
    principal()
