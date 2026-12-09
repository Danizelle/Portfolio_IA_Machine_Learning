# -*- coding: utf-8 -*-
"""
Projeto 4 - teste de controle: a vantagem da U-Net vem só do estilo do rótulo?

Os rótulos do Amazon Mining Watch são manchas suavizadas. A U-Net também produz
manchas, enquanto a Random Forest do script principal classifica cada pixel
isolado e gera pontos soltos. Isso poderia inflar a vantagem da U-Net sem que
ela "entenda" melhor o garimpo. Este script dá à Random Forest duas ajudas e
mede quanto da diferença sobra:

  RF + pós-processamento: filtro de maioria (janela k x k) e remoção de manchas
      menores que A pixels. Produz regiões contínuas, como o rótulo.
  RF + contexto: além dos 9 canais do pixel, a média e o desvio de cada canal
      em janelas de 5 x 5 e 15 x 15 pixels (50 m e 150 m), a forma clássica de
      dar contexto espacial a um classificador por pixel.
  RF + contexto + pós-processamento.

Partições, semente e escolha de limiar são as MESMAS do script principal
(importadas dele). Os parâmetros k e A são escolhidos na validação, nunca no teste.

Uso (na pasta do Projeto 4):
    py -3.12 p4_controle_rotulo.py --dados recortes
Saídas: results/p4_controle_rotulo.json, results/p4_controle_terminal.txt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

import p4_unet_garimpo as base


def contexto(x):
    """Um recorte (9, H, W) -> (45, H, W): canal, média e desvio em 5x5 e 15x15.
    Calculado recorte a recorte, para não guardar 6 GB de atributos na memória."""
    x = x.astype(np.float32)
    out = [x]
    for w in (5, 15):
        m = ndimage.uniform_filter(x, size=(1, w, w), mode="reflect")
        m2 = ndimage.uniform_filter(x * x, size=(1, w, w), mode="reflect")
        out += [m, np.sqrt(np.maximum(m2 - m * m, 0))]
    return np.concatenate(out, axis=0)


def rf_contexto(X, Y, V, tr, va, alvo, seed, n_px=300_000, n_val=800_000):
    """Mesma Random Forest do script principal (amostra balanceada, 80 árvores,
    profundidade 18, limiar escolhido na validação), mas com atributos de contexto."""
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(seed)
    por_rec = max(1, n_px // len(tr))
    Xs, ys = [], []
    for i in tr:                                   # amostra balanceada, recorte a recorte
        f = contexto(X[i]).reshape(45, -1).T
        y, v = Y[i].reshape(-1), V[i].reshape(-1)
        pos, neg = np.flatnonzero(v & (y == 1)), np.flatnonzero(v & (y == 0))
        k = min(len(pos), por_rec // 2)
        sel = np.concatenate([rng.choice(pos, k, replace=False) if k else np.array([], int),
                              rng.choice(neg, min(len(neg), por_rec - k), replace=False)])
        Xs.append(f[sel])
        ys.append(y[sel])
    Xs, ys = np.concatenate(Xs), np.concatenate(ys)
    # rebalanceia para 50% garimpo, como no script principal
    pos, neg = np.flatnonzero(ys == 1), np.flatnonzero(ys == 0)
    n_pos = min(len(pos), n_px // 2)
    sel = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, min(len(neg), n_px - n_pos), replace=False)])
    rf = RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=5,
                                n_jobs=-1, random_state=seed)
    rf.fit(Xs[sel], ys[sel])
    del Xs
    por_val = max(1, n_val // len(va))
    pv, yv = [], []
    for i in va:
        ok = np.flatnonzero(V[i].reshape(-1))
        ok = rng.choice(ok, min(len(ok), por_val), replace=False)
        pv.append(rf.predict_proba(contexto(X[i]).reshape(45, -1).T[ok])[:, 1])
        yv.append(Y[i].reshape(-1)[ok])
    pv, yv = np.concatenate(pv), np.concatenate(yv)
    limiares = np.arange(0.1, 0.96, 0.05)
    ious = [base.metricas(pv > t, yv, np.ones(len(yv), bool))["iou"] for t in limiares]
    lim = float(limiares[int(np.argmax(ious))])
    pred = np.zeros((len(alvo),) + X.shape[2:], np.uint8)
    for k, i in enumerate(alvo):
        pred[k] = (rf.predict_proba(contexto(X[i]).reshape(45, -1).T)[:, 1] > lim).reshape(X.shape[2:])
    return pred, lim


def pos_processar(pred, k, area):
    """Filtro de maioria k x k e remoção de manchas com menos de `area` pixels."""
    out = np.empty_like(pred)
    for i, p in enumerate(pred):
        q = p.astype(bool)
        if k > 1:
            q = ndimage.uniform_filter(q.astype(np.float32), size=k) > 0.5
        if area > 0:
            lab, n = ndimage.label(q)
            if n:
                tam = ndimage.sum(q, lab, index=np.arange(1, n + 1))
                q = np.isin(lab, np.flatnonzero(tam >= area) + 1)
        out[i] = q
    return out


def escolher_pos(pred_va, Y, V, va):
    melhor = (-1, 1, 0)
    for k in (1, 3, 5, 7, 9, 11):
        for area in (0, 25, 50, 100, 200, 400):
            iou = base.metricas(pos_processar(pred_va, k, area), Y[va], V[va])["iou"]
            if iou > melhor[0]:
                melhor = (iou, k, area)
    return melhor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", default="recortes")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    log = base.Registro(res_dir / "p4_controle_terminal.txt")
    t0 = time.time()
    X, Y, V, metas = base.carregar(args.dados, log)
    log("[contexto] 9 -> 45 atributos por pixel (média e desvio em 5x5 e 15x15)")

    saida = {}
    for nome, (tr, va, te) in base.cenarios(metas, np.random.default_rng(args.seed), args.rapido).items():
        log(f"\n=== {nome}: treino={len(tr)} validação={len(va)} teste={len(te)} ===")
        res = {}
        for rot, fn in (("RF", base.random_forest), ("RF + contexto", rf_contexto)):
            t = time.time()
            p, lim = fn(X, Y, V, tr, va, list(va) + list(te), args.seed)
            p_va, p_te = p[:len(va)], p[len(va):]
            res[rot] = base.avaliar(p_te, Y, V, metas, te)
            iou_va, k, area = escolher_pos(p_va, Y, V, va)
            res[rot + " + pós-proc."] = base.avaliar(pos_processar(p_te, k, area), Y, V, metas, te)
            res[rot + " + pós-proc."]["parametros"] = dict(k=k, area=area)
            for r in (rot, rot + " + pós-proc."):
                m = res[r]
                log(f"   {r:28s} IoU={m['iou']:.3f} F1={m['f1']:.3f} P={m['precisao']:.3f} "
                    f"R={m['revocacao']:.3f} alarme(fácil)={m.get('falso_alarme_negativo_facil', float('nan')):.2f} "
                    f"alarme(difícil)={m.get('falso_alarme_negativo_dificil', float('nan')):.2f}")
            log(f"      (pós-processamento escolhido na validação: k={k}, área mínima={area} px; {time.time() - t:.0f}s)")
        saida[nome] = res
    with open(res_dir / "p4_controle_rotulo.json", "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=2)
    log(f"\n[fim] {time.time() - t0:.0f}s | results/p4_controle_rotulo.json")
    log.salvar()


if __name__ == "__main__":
    main()
