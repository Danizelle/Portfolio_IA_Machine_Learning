# -*- coding: utf-8 -*-
"""
Projeto 1 - extensão: o classificador funciona onde ele seria usado de verdade?

O uso clínico que motiva o projeto é o "câncer de sítio primário desconhecido":
o paciente tem uma METÁSTASE e não se sabe de qual órgão o tumor saiu. O script
principal treinou e testou só em tumores PRIMÁRIOS. Aqui o modelo é treinado em
primários e testado em amostras que ele nunca viu e que são diferentes delas:

  E5. Metástases do TCGA (369 de melanoma + 27 de outros tipos): o modelo ainda
      reconhece a origem quando o tumor está em outro órgão?
  E6. Tecido normal (1.475 amostras): o modelo aprendeu "câncer de mama" ou
      "tecido de mama"? Se acertar o órgão em tecido sem câncer, aprendeu o tecido.
  E7. Predição conformal (Vovk et al., 2005; Angelopoulos e Bates, 2023): em vez de
      um único palpite, o modelo devolve um CONJUNTO de tipos com garantia de
      conter o tipo correto em 95% dos casos, desde que os casos novos se pareçam
      com os de calibração. Medimos se a garantia vale em primários e se ela
      quebra em metástases (mudança de distribuição).

Cuidado contra vazamento: amostras do mesmo paciente nunca ficam em lados
diferentes. Pacientes que têm metástase ou tecido normal no teste não entram
no treino nem na calibração.

Uso (na pasta do Projeto 1):
    py -3.12 p1_metastases_conformal.py --expr dados/expressao.xena.gz --fen dados/fenotipos.tsv.gz
    py -3.12 p1_metastases_conformal.py --demo
Saídas: figs/fig_p1_metastases.png, results/p1_metastases.json, results/p1_metastases_terminal.txt
"""

import argparse
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import p1_supervisionado_tcga as base          # paleta, códigos TCGA e estilo das figuras

warnings.filterwarnings("ignore")

# Órgão de cada tipo (tipos do mesmo órgão contam como acerto de órgão no tecido normal)
ORGAO = {"KIRC": "rim", "KIRP": "rim", "KICH": "rim", "LUAD": "pulmão", "LUSC": "pulmão",
         "COAD": "intestino", "READ": "intestino", "LGG": "cérebro", "GBM": "cérebro",
         "UCEC": "útero", "UCS": "útero", "SKCM": "pele", "UVM": "olho"}
ALFAS = (0.01, 0.05, 0.10, 0.20)


class Registro:
    def __init__(self):
        self.linhas = []

    def __call__(self, *t):
        s = " ".join(str(x) for x in t)
        print(s, flush=True)
        self.linhas.append(s)


def orgao(c):
    return ORGAO.get(c, c)


# ----------------------------------------------------------------------------
# 1. Dados
# ----------------------------------------------------------------------------
def carregar(expr, fen, min_amostras, log):
    fe = pd.read_csv(fen, sep="\t")
    col_id = "sample" if "sample" in fe.columns else fe.columns[0]
    col_tipo = "_sample_type" if "_sample_type" in fe.columns else "sample_type"
    fe = fe.set_index(col_id)
    fe = fe[fe["_primary_disease"].notna()]
    cab = pd.read_csv(expr, sep="\t", nrows=0).columns
    df = pd.read_csv(expr, sep="\t", index_col=0, dtype={c: np.float32 for c in cab[1:]})
    simb = pd.Index([g.split("|")[0] for g in df.index])
    ok = (simb != "?") & ~simb.duplicated()
    df = df[ok].dropna(axis=0)
    comuns = [a for a in df.columns if a in fe.index]
    df, fe = df[comuns], fe.loc[comuns]
    cod = fe["_primary_disease"].map(lambda d: base.CODIGOS.get(d, d)).values
    tipo = fe[col_tipo].values
    paciente = np.array([s[:12] for s in comuns])
    log(f"[dados] {df.shape[0]} genes x {df.shape[1]} amostras | " +
        ", ".join(f"{k}={v}" for k, v in Counter(tipo).most_common()))
    return df, cod, tipo, paciente, np.array([g.split("|")[0] for g in df.index])


def gerar_demo(log, seed=0, n_genes=800):
    """Dados sintéticos com a mesma estrutura (para testar o código)."""
    rng = np.random.default_rng(seed)
    classes = ["BRCA", "LUAD", "LUSC", "KIRC", "KIRP", "SKCM", "THCA", "PRAD", "COAD", "READ"]
    tecido = {c: rng.normal(0, 1.4, n_genes) * (rng.random(n_genes) < 0.05) for c in classes}
    for a, b in (("LUAD", "LUSC"), ("KIRC", "KIRP"), ("COAD", "READ")):
        tecido[b] = tecido[a] + rng.normal(0, 0.8, n_genes) * (rng.random(n_genes) < 0.02)
    cancer = rng.normal(0, 1.0, n_genes) * (rng.random(n_genes) < 0.05)
    linhas, cod, tipo, pac = [], [], [], []
    k = 0
    for c in classes:
        for t, n in (("Primary Tumor", 150), ("Solid Tissue Normal", 20),
                     ("Metastatic", 60 if c == "SKCM" else 2)):
            for _ in range(n):
                v = 5 + tecido[c] + rng.normal(0, 1, n_genes)
                if t != "Solid Tissue Normal":
                    v += cancer
                if t == "Metastatic":
                    v += 0.6 * tecido[rng.choice(classes)]        # mistura com o órgão hospedeiro
                linhas.append(v)
                cod.append(c)
                tipo.append(t)
                pac.append(f"TCGA-{k:07d}")
                k += 1
    df = pd.DataFrame(np.array(linhas).T.astype(np.float32),
                      index=[f"G{i}" for i in range(n_genes)])
    log(f"[demo] {df.shape[1]} amostras sintéticas")
    return df, np.array(cod), np.array(tipo), np.array(pac), np.array(df.index)


# ----------------------------------------------------------------------------
# 2. Predição conformal (split conformal, escore LAC: 1 - prob. da classe certa)
# ----------------------------------------------------------------------------
def limiar_conformal(p_cal, y_cal, classes, alfa):
    idx = {c: i for i, c in enumerate(classes)}
    esc = 1 - p_cal[np.arange(len(y_cal)), [idx[c] for c in y_cal]]
    n = len(esc)
    nivel = min(1.0, np.ceil((n + 1) * (1 - alfa)) / n)
    return float(np.quantile(esc, nivel, method="higher"))


def conjuntos(p, q):
    return p >= 1 - q - 1e-12                       # matriz booleana amostra x classe


def avaliar_conjuntos(S, y, classes, nivel_orgao=False):
    if nivel_orgao:
        org = np.array([orgao(c) for c in classes])
        cobre = np.array([orgao(yi) in set(org[S[i]]) for i, yi in enumerate(y)])
    else:
        idx = {c: i for i, c in enumerate(classes)}
        cobre = np.array([S[i, idx[yi]] if yi in idx else False for i, yi in enumerate(y)])
    tam = S.sum(axis=1)
    return dict(cobertura=float(cobre.mean()), tamanho_medio=float(tam.mean()),
                tamanho_mediano=float(np.median(tam)), vazio=float(np.mean(tam == 0)),
                um=float(np.mean(tam == 1))), cobre


# ----------------------------------------------------------------------------
# 3. Figura
# ----------------------------------------------------------------------------
def figura(acc, conf, caminho):
    base.estilo()
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    nomes = list(acc)
    v = [acc[n] for n in nomes]
    cores = [base.VINHO, base.CARMIM, base.ROUGE, base.CANDY, base.BLOSSOM][:len(nomes)]
    b = ax[0].barh(range(len(nomes)), v, color=cores)
    for i, x in enumerate(v):
        ax[0].text(x + 0.01, i, f"{x:.0%}", va="center", fontsize=8)
    ax[0].set_yticks(range(len(nomes)), nomes, fontsize=8)
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, 1.12)
    ax[0].set_xlabel("acerto do tipo (1º palpite)")
    ax[0].set_title("(a) Treino em primários, teste em amostras diferentes", fontsize=9)

    marc = {"primários (teste)": "o", "metástases de melanoma": "s",
            "outras metástases": "^", "tecido normal (órgão)": "D"}
    for (g, d), cor in zip(conf.items(), (base.VINHO, base.CARMIM, base.CANDY, base.NEUTRO)):
        al = sorted(d, key=float)
        cob = [d[a]["cobertura"] for a in al]
        tam = [d[a]["tamanho_medio"] for a in al]
        ax[1].plot(tam, cob, marker=marc.get(g, "o"), color=cor, label=g, lw=1.2)
    for a in ALFAS:
        ax[1].axhline(1 - a, color=base.TINTA, ls=":", lw=0.6)
        ax[1].text(0.02, 1 - a, f"meta {1 - a:.0%}",
                   fontsize=6.5, va="bottom", transform=ax[1].get_yaxis_transform())
    ax[1].set_xlabel("tamanho médio do conjunto (nº de tipos)")
    ax[1].set_ylabel("cobertura (tipo certo no conjunto)")
    ax[1].set_title("(b) Predição conformal: cobertura x tamanho", fontsize=9)
    ax[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 4. Principal
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expr")
    ap.add_argument("--fen")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--genes", type=int, default=3000)
    ap.add_argument("--min-amostras", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    figs, resd = Path("figs"), Path("results")
    figs.mkdir(exist_ok=True)
    resd.mkdir(exist_ok=True)
    log = Registro()
    t0 = time.time()

    if args.demo:
        df, cod, tipo, pac, simb = gerar_demo(log, args.seed)
    else:
        df, cod, tipo, pac, simb = carregar(args.expr, args.fen, args.min_amostras, log)

    prim = tipo == "Primary Tumor"
    cont = Counter(cod[prim])
    classes_ok = sorted(c for c, n in cont.items() if n >= args.min_amostras)
    # pacientes que aparecem no teste "fora da distribuição" (metástase ou normal)
    fora = np.isin(tipo, ["Metastatic", "Solid Tissue Normal"]) & np.isin(cod, classes_ok)
    pac_fora = set(pac[fora])
    usar = prim & np.isin(cod, classes_ok) & ~np.isin(pac, list(pac_fora))
    log(f"[dados] {len(classes_ok)} tipos | primários usáveis: {usar.sum()} "
        f"(retirados {np.sum(prim & np.isin(pac, list(pac_fora)))} primários de pacientes "
        f"com metástase/normal no teste)")

    idx = np.flatnonzero(usar)
    i_tr, i_resto = train_test_split(idx, test_size=0.4, stratify=cod[idx], random_state=args.seed)
    i_cal, i_te = train_test_split(i_resto, test_size=0.5, stratify=cod[i_resto], random_state=args.seed)

    # filtro de genes NÃO supervisionado, calculado só no treino
    V = df.values
    var = V[:, i_tr].var(axis=1)
    top = np.argsort(var)[::-1][:args.genes]
    X = V[top].T
    log(f"[dados] treino={len(i_tr)} calibração={len(i_cal)} teste primário={len(i_te)} | "
        f"{len(top)} genes de maior variância (no treino)")

    log("\n=== modelo: regressão logística L2 (C escolhido por validação no treino) ===")
    t = time.time()
    modelo = GridSearchCV(
        Pipeline([("p", StandardScaler()),
                  ("m", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
        {"m__C": [1e-3, 1e-2, 1e-1]}, cv=StratifiedKFold(3, shuffle=True, random_state=args.seed),
        scoring="f1_macro", n_jobs=-1)
    modelo.fit(X[i_tr], cod[i_tr])
    classes = modelo.classes_
    log(f"   C escolhido = {modelo.best_params_['m__C']} ({time.time() - t:.0f}s)")

    def prever(ii):
        p = modelo.predict_proba(X[ii])
        return p, classes[p.argmax(axis=1)]

    grupos = {}
    p_te, y_te = prever(i_te)
    grupos["primários (teste)"] = (p_te, cod[i_te], False)
    met = np.flatnonzero((tipo == "Metastatic") & np.isin(cod, classes_ok))
    mel = met[cod[met] == "SKCM"]
    out = met[cod[met] != "SKCM"]
    nor = np.flatnonzero((tipo == "Solid Tissue Normal") & np.isin(cod, classes_ok))
    for nome, ii in (("metástases de melanoma", mel), ("outras metástases", out),
                     ("tecido normal (órgão)", nor)):
        if len(ii):
            p, _ = prever(ii)
            grupos[nome] = (p, cod[ii], nome.startswith("tecido"))

    log("\n=== E5/E6: acerto do 1º palpite ===")
    acc, detalhes = {}, {}
    for nome, (p, y, por_orgao) in grupos.items():
        pred = classes[p.argmax(axis=1)]
        a_tipo = float(np.mean(pred == y))
        a_org = float(np.mean([orgao(a) == orgao(b) for a, b in zip(pred, y)]))
        top3 = np.argsort(-p, axis=1)[:, :3]
        a_top3 = float(np.mean([y[i] in classes[top3[i]] for i in range(len(y))]))
        detalhes[nome] = dict(n=int(len(y)), acerto_tipo=a_tipo, acerto_orgao=a_org, acerto_top3=a_top3)
        log(f"   {nome:24s} n={len(y):5d} | tipo={a_tipo:.3f} órgão={a_org:.3f} top-3={a_top3:.3f}")
        if nome == "primários (teste)":
            acc["primários (teste)"] = a_tipo
            detalhes[nome]["f1_macro"] = float(f1_score(y, pred, average="macro"))
        elif nome == "tecido normal (órgão)":
            acc["tecido normal: tipo exato"] = a_tipo
            acc["tecido normal: órgão certo"] = a_org
        else:
            acc[nome] = a_tipo
        if nome == "outras metástases":
            detalhes[nome]["casos"] = [dict(real=str(y[i]), previsto=str(pred[i]),
                                            top3=[str(c) for c in classes[top3[i]]])
                                       for i in range(len(y))]
            for c in detalhes[nome]["casos"]:
                log(f"      real={c['real']:5s} previsto={c['previsto']:5s} top-3={c['top3']}")
        if nome == "tecido normal (órgão)":
            erros = Counter((str(a), str(b)) for a, b in zip(y, pred) if orgao(a) != orgao(b))
            detalhes[nome]["erros_orgao_mais_comuns"] = [[a, b, n] for (a, b), n in erros.most_common(8)]
            log("      erros de órgão mais comuns (real -> previsto): " +
                ", ".join(f"{a}->{b} ({n})" for (a, b), n in erros.most_common(6)))
            por_tipo = {}
            for c in sorted(set(y)):
                m = y == c
                por_tipo[str(c)] = dict(n=int(m.sum()), orgao=float(np.mean([orgao(x) == orgao(c) for x in pred[m]])))
            detalhes[nome]["por_tipo"] = por_tipo

    log("\n=== E7: predição conformal (calibrada em primários) ===")
    p_cal, _ = prever(i_cal)
    conf, limiares = {}, {}
    for alfa in ALFAS:
        q = limiar_conformal(p_cal, cod[i_cal], classes, alfa)
        limiares[str(alfa)] = q
        for nome, (p, y, por_orgao) in grupos.items():
            r, cobre = avaliar_conjuntos(conjuntos(p, q), y, classes, nivel_orgao=por_orgao)
            conf.setdefault(nome, {})[str(alfa)] = r
        log(f"   alfa={alfa:.2f} (meta {1 - alfa:.0%}) | " + " | ".join(
            f"{n.split(' ')[0]} {n.split(' ')[-1] if 'metást' in n else ''}: cob={conf[n][str(alfa)]['cobertura']:.3f} "
            f"tam={conf[n][str(alfa)]['tamanho_medio']:.2f}" for n in grupos))
    # cobertura por tipo nos primários (a garantia é média, não por classe)
    q05 = limiares["0.05"]
    S = conjuntos(grupos["primários (teste)"][0], q05)
    _, cobre = avaliar_conjuntos(S, cod[i_te], classes)
    por_classe = {str(c): float(cobre[cod[i_te] == c].mean()) for c in classes}
    pior = sorted(por_classe.items(), key=lambda kv: kv[1])[:5]
    log("   alfa=0,05: cobertura por tipo nos primários, os 5 piores: " +
        ", ".join(f"{c}={v:.2f}" for c, v in pior))

    figura(acc, conf, figs / "fig_p1_metastases.png")
    with open(resd / "p1_metastases.json", "w", encoding="utf-8") as f:
        json.dump(dict(classes=[str(c) for c in classes], C=modelo.best_params_["m__C"],
                       n=dict(treino=len(i_tr), calibracao=len(i_cal), teste=len(i_te)),
                       acerto=acc, detalhes=detalhes, conformal=conf, limiares=limiares,
                       cobertura_por_tipo_alfa05=por_classe), f, ensure_ascii=False, indent=2)
    log(f"\n[fim] {time.time() - t0:.0f}s | figs/fig_p1_metastases.png, results/p1_metastases.json")
    (resd / "p1_metastases_terminal.txt").write_text("\n".join(log.linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
