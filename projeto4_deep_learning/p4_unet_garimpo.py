# -*- coding: utf-8 -*-
"""
Projeto 4 - Deep Learning: segmentação de garimpo na Amazônia com U-Net.

Entrada: recortes Sentinel-2 (256 x 256 px, 10 m) gerados por
baixar_recortes.py, com 6 bandas (B02, B03, B04, B08, B11, B12), a máscara de
nuvem SCL e a máscara de garimpo do Amazon Mining Watch.

O script compara três abordagens para marcar, pixel a pixel, o que é garimpo:
  1. Limiar de índice espectral (referência física: solo exposto/sem vegetação);
  2. Random Forest por pixel (aprendizado clássico, sem contexto espacial);
  3. U-Net (rede convolucional codificador-decodificador com conexões de
     atalho), treinada com perda Dice + focal.

E em três cenários de validação:
  A. aleatório   - locais sorteados entre treino/validação/teste;
  B. espacial    - treina em duas regiões e testa na terceira
                   (Tapajós, Kayapó e Yanomami, uma de cada vez);
  C. temporal    - treina só com imagens de 2022 e testa em 2024, medindo à
                   parte os pixels de garimpo que surgiram depois de 2022.

Uso (Windows, dentro da pasta Projeto 4):
    py -3.12 p4_unet_garimpo.py              # execução completa
    py -3.12 p4_unet_garimpo.py --rapido     # teste curto (poucas épocas)
Saídas: figs/*.png, results/p4_resultados.json, results/p4_saida_terminal.txt,
        modelos/*.pt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ----------------------------------------------------------------------------
# Constantes
# ----------------------------------------------------------------------------
REGIOES = ("tapajos", "kayapo", "yanomami")
NOMES_REG = {"tapajos": "Tapajós", "kayapo": "Kayapó", "yanomami": "Yanomami"}
CANAIS = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "MNDWI", "BSI"]
SCL_INVALIDO = (0, 3, 8, 9, 10)     # sem dado, sombra de nuvem, nuvens, cirros
IGNORAR = 255                       # rótulo dos pixels fora da avaliação
LIMIAR_RECORTE_PX = 50              # >= 50 px (0,5 ha) => recorte "com garimpo"

# Paleta do portfólio (mesma família rosa dos relatórios anteriores)
ROUGE, CANDY, PASTEL, BLUSH = "#FB6F92", "#FF8FAB", "#FFC2D1", "#FFE5EC"
CARMIM, VINHO, TINTA, NEUTRO = "#C9184A", "#A4133C", "#590D22", "#9C8389"
COR_METODO = {"Limiar espectral": PASTEL, "Random Forest": CANDY, "U-Net": VINHO}


def estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.edgecolor": TINTA,
        "axes.labelcolor": TINTA, "text.color": TINTA, "xtick.color": TINTA,
        "ytick.color": TINTA, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
        "axes.grid": True, "grid.color": "#F6E3E8", "axes.axisbelow": True,
    })


class Registro:
    """Imprime no terminal e guarda a mesma saída em arquivo (vai ao relatório)."""

    def __init__(self, caminho):
        self.linhas, self.caminho = [], caminho

    def __call__(self, *txt):
        s = " ".join(str(t) for t in txt)
        print(s, flush=True)
        self.linhas.append(s)

    def salvar(self):
        self.caminho.write_text("\n".join(self.linhas), encoding="utf-8")


# ----------------------------------------------------------------------------
# 1. Dados
# ----------------------------------------------------------------------------
def ano_do_valor(v):
    """Converte o código da máscara em ano: 2024 -> 2024; 20251 (1º tri) -> 2025."""
    v = v.astype(np.int64)
    return np.where(v >= 10000, v // 10, v)


def rotulo_no_ano(mascara, ano):
    """Garimpo presente na imagem do ano `ano`: código > 0 e período <= ano.

    A máscara guarda o período de detecção de cada pixel; garimpo detectado
    depois da data da imagem ainda não existia nela e vira 0 (não garimpo).
    """
    return ((mascara > 0) & (ano_do_valor(mascara) <= ano)).astype(np.uint8)


def para_refletancia(dn, meta):
    """DN bruto -> refletância de superfície (0-1).

    O Earth Search já subtraiu o offset de 1000 das cenas recentes (campo
    boa_offset_aplicado); só aplica o offset do STAC quando ele não foi aplicado.
    """
    escala = np.array([e[0] for e in meta["escala_offset"]], np.float32)[:, None, None]
    offset = np.array([e[1] for e in meta["escala_offset"]], np.float32)[:, None, None]
    if meta.get("boa_offset_aplicado") in (True, "true", "True"):
        offset = offset * 0
    refl = dn.astype(np.float32) * escala + offset
    return np.clip(refl, 0, 1.5)


def indices(r):
    """Índices espectrais: vegetação (NDVI), água (MNDWI) e solo exposto (BSI)."""
    b, g, red, nir, sw1 = r[0], r[1], r[2], r[3], r[4]
    eps = 1e-6
    ndvi = (nir - red) / (nir + red + eps)
    mndwi = (g - sw1) / (g + sw1 + eps)
    bsi = ((sw1 + red) - (nir + b)) / ((sw1 + red) + (nir + b) + eps)
    return np.stack([ndvi, mndwi, bsi])


def carregar(pasta, log):
    arqs = sorted(Path(pasta).glob("*.npz"))
    if not arqs:
        sys.exit(f"Nenhum recorte em {pasta}. Rode baixar_recortes.py antes.")
    X, Y, V, metas = [], [], [], []
    for f in arqs:
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            refl = para_refletancia(z["imagem"], meta)
            valido = ~np.isin(z["scl"], SCL_INVALIDO)
            y = rotulo_no_ano(z["mascara"], int(meta["ano"]))
            y_qualquer = (z["mascara"] > 0)
        X.append(np.concatenate([refl, indices(refl)]).astype(np.float16))
        Y.append(y)
        V.append(valido)
        meta["px_garimpo_no_ano"] = int(y[valido].sum())
        meta["px_garimpo_futuro"] = int((y_qualquer & (y == 0))[valido].sum())
        metas.append(meta)
    X, Y, V = np.stack(X), np.stack(Y), np.stack(V)
    log(f"[dados] {len(arqs)} recortes | {X.shape[1]} canais {CANAIS}")
    for reg in REGIOES:
        for ano in (2022, 2024):
            n = sum(m["regiao"] == reg and int(m["ano"]) == ano for m in metas)
            log(f"   {NOMES_REG[reg]:9s} {ano}: {n} recortes")
    floresta = [i for i, m in enumerate(metas) if m["tipo"] == "negativo_facil"]
    if floresta:
        nir = np.median(np.concatenate([X[i, 3][V[i]] for i in floresta[:30]]).astype(np.float32))
        red = np.median(np.concatenate([X[i, 2][V[i]] for i in floresta[:30]]).astype(np.float32))
        log(f"[checagem] refletância mediana da floresta: vermelho={red:.3f} "
            f"NIR={nir:.3f} (esperado ~0,02-0,05 e ~0,20-0,40)")
    frac = Y[V.astype(bool)].mean()
    log(f"[dados] fração de pixels de garimpo: {frac:.2%} (desbalanceamento)")
    return X, Y, V, metas


def sortear_locais(metas, idx, frac, rng):
    """Sorteia uma fração dos LOCAIS, estratificada por tipo de recorte.

    Estratificar garante garimpo, negativos fáceis e difíceis em todo conjunto;
    sortear por local (e não por recorte) mantém os dois anos de um mesmo
    lugar do mesmo lado da divisão, evitando vazamento entre treino e teste.
    """
    escolhidos = set()
    for tipo in ("positivo", "negativo_facil", "negativo_dificil"):
        locais = sorted({metas[i]["id"] for i in idx if metas[i]["tipo"] == tipo})
        rng.shuffle(locais)
        if locais:
            escolhidos |= set(locais[:max(1, int(round(frac * len(locais))))])
    return escolhidos


def separar_por_local(metas, idx, frac_val, rng):
    """Divide índices em treino/validação SEM separar os dois anos de um mesmo local."""
    val_loc = sortear_locais(metas, idx, frac_val, rng)
    tr = [i for i in idx if metas[i]["id"] not in val_loc]
    va = [i for i in idx if metas[i]["id"] in val_loc]
    return tr, va


def cenarios(metas, rng, rapido):
    """Monta as partições (treino, validação, teste) de cada experimento."""
    todos = list(range(len(metas)))
    out = {}

    # A - aleatório por local: 70% treino, 15% validação, 15% teste
    te_loc = sortear_locais(metas, todos, 0.15, rng)
    resto = [i for i in todos if metas[i]["id"] not in te_loc]
    tr, va = separar_por_local(metas, resto, 0.18, rng)
    out["A_aleatorio"] = (tr, va, [i for i in todos if metas[i]["id"] in te_loc])

    # B - espacial: deixa uma região inteira de fora
    for reg in REGIOES:
        te = [i for i in todos if metas[i]["regiao"] == reg]
        resto = [i for i in todos if metas[i]["regiao"] != reg]
        if not te or not resto:
            continue
        tr, va = separar_por_local(metas, resto, 0.15, rng)
        out[f"B_espacial_{reg}"] = (tr, va, te)
        if rapido:
            break

    # C - temporal: treina em 2022 e testa em 2024 (mesmos locais monitorados)
    i22 = [i for i in todos if int(metas[i]["ano"]) == 2022]
    ids22 = {metas[i]["id"] for i in i22}
    # só locais que têm AS DUAS datas: assim o teste muda apenas o tempo, não o
    # lugar (Yanomami quase não tem imagem limpa de 2022 e fica de fora)
    i24 = [i for i in todos if int(metas[i]["ano"]) == 2024 and metas[i]["id"] in ids22]
    if i22 and i24:
        tr, va = separar_por_local(metas, i22, 0.15, rng)
        out["C_temporal"] = (tr, va, i24)
    return out


# ----------------------------------------------------------------------------
# 2. U-Net
# ----------------------------------------------------------------------------
class BlocoConv(nn.Module):
    """(Conv 3x3 -> BatchNorm -> ReLU) x 2: o bloco básico da U-Net."""

    def __init__(self, cin, cout, drop=0.0):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True), nn.Dropout2d(drop),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))

    def forward(self, x):
        return self.f(x)


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015) com 4 níveis.

    O codificador reduz a resolução (256 -> 16 px) e aumenta os canais
    (32 -> 512), capturando contexto: rios, estradas, cicatrizes vizinhas.
    O decodificador volta à resolução original; as conexões de atalho
    (concatenação) devolvem os detalhes finos que se perdem no codificador.
    """

    def __init__(self, cin, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([BlocoConv(cin, c[0]), BlocoConv(c[0], c[1]),
                                  BlocoConv(c[1], c[2]), BlocoConv(c[2], c[3])])
        self.fundo = BlocoConv(c[3], c[4], drop=0.3)
        self.sobe = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2)
                                   for i in reversed(range(4))])
        self.dec = nn.ModuleList([BlocoConv(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.saida = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        atalhos = []
        for bloco in self.enc:
            x = bloco(x)
            atalhos.append(x)
            x = F.max_pool2d(x, 2)
        x = self.fundo(x)
        for sobe, bloco, at in zip(self.sobe, self.dec, reversed(atalhos)):
            x = bloco(torch.cat([sobe(x), at], dim=1))
        return self.saida(x)          # logits (antes da sigmoide)


def perda_dice_focal(logits, alvo, valido, gamma=2.0, alfa=0.75):
    """Perda Dice + focal, só sobre pixels válidos.

    - Focal (Lin et al., 2017): entropia cruzada que reduz o peso dos pixels
      fáceis (floresta óbvia) por (1 - p_t)^gamma; alfa dá mais peso ao
      garimpo, que é a classe rara.
    - Dice (Milletari et al., 2016): 1 - 2|P∩G|/(|P|+|G|), otimiza a
      sobreposição diretamente e não se deixa dominar pelo fundo.
    """
    p = torch.sigmoid(logits)
    alvo, valido = alvo.float(), valido.float()
    ce = F.binary_cross_entropy_with_logits(logits, alvo, reduction="none")
    p_t = p * alvo + (1 - p) * (1 - alvo)
    a_t = alfa * alvo + (1 - alfa) * (1 - alvo)
    focal = (a_t * (1 - p_t) ** gamma * ce * valido).sum() / valido.sum().clamp(min=1)
    inter = (p * alvo * valido).sum()
    dice = 1 - (2 * inter + 1) / ((p * valido).sum() + (alvo * valido).sum() + 1)
    return focal * 10 + dice


def aumentar(x, y, v):
    """Aumento de dados: rotações de 90° e espelhamentos (imagem vista de cima)."""
    k = int(torch.randint(0, 4, (1,)))
    x, y, v = (torch.rot90(t, k, dims=(-2, -1)) for t in (x, y, v))
    if torch.rand(1) < 0.5:
        x, y, v = (torch.flip(t, dims=(-1,)) for t in (x, y, v))
    return x, y, v


def metricas(pred, alvo, valido):
    """IoU, F1, precisão e revocação da classe garimpo nos pixels válidos."""
    p, a = pred[valido].astype(bool), alvo[valido].astype(bool)
    vp = np.sum(p & a)
    fp = np.sum(p & ~a)
    fn = np.sum(~p & a)
    return dict(iou=vp / max(vp + fp + fn, 1), f1=2 * vp / max(2 * vp + fp + fn, 1),
                precisao=vp / max(vp + fp, 1), revocacao=vp / max(vp + fn, 1))


def treinar_unet(X, Y, V, tr, va, args, disp, log, nome):
    torch.manual_seed(args.seed)
    # média/desvio por canal estimados no treino (amostra de 1 a cada 4 recortes)
    xs = torch.from_numpy(X[tr[::4]].astype(np.float32))
    media = xs.mean(dim=(0, 2, 3), keepdim=True)
    desvio = xs.std(dim=(0, 2, 3), keepdim=True) + 1e-6
    del xs

    def lote(idx, aug):
        x = (torch.from_numpy(X[idx].astype(np.float32)) - media) / desvio
        y = torch.from_numpy(Y[idx]).unsqueeze(1)
        v = torch.from_numpy(V[idx]).unsqueeze(1)
        if aug:
            x, y, v = aumentar(x, y, v)
        return x.to(disp), y.to(disp), v.to(disp)

    modelo = UNet(X.shape[1], base=args.base).to(disp)
    otim = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=1e-4)
    passos = args.epocas * int(np.ceil(len(tr) / args.lote))
    sched = torch.optim.lr_scheduler.OneCycleLR(otim, max_lr=args.lr, total_steps=passos)
    amp = disp.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    hist = dict(perda=[], iou_val=[])
    melhor, estado = -1.0, None
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for ep in range(args.epocas):
        modelo.train()
        ordem = rng.permutation(tr)
        perdas = []
        for k in range(0, len(ordem), args.lote):
            x, y, v = lote(ordem[k:k + args.lote], aug=True)
            with torch.autocast(disp.type, enabled=amp):
                logits = modelo(x)
            perda = perda_dice_focal(logits.float(), y, v)
            otim.zero_grad(set_to_none=True)
            scaler.scale(perda).backward()
            scaler.step(otim)
            scaler.update()
            sched.step()
            perdas.append(perda.item())
        prob = prever_unet(modelo, X, va, media, desvio, disp, args.lote)
        iou = metricas(prob > 0.5, Y[va], V[va])["iou"]
        hist["perda"].append(float(np.mean(perdas)))
        hist["iou_val"].append(float(iou))
        if iou > melhor:                       # guarda o melhor modelo na validação
            melhor = iou
            estado = {k: t.detach().cpu().clone() for k, t in modelo.state_dict().items()}
        if ep % max(1, args.epocas // 8) == 0 or ep == args.epocas - 1:
            log(f"   [{nome}] época {ep + 1:3d}/{args.epocas}  perda={np.mean(perdas):.4f}"
                f"  IoU_val={iou:.3f}  ({time.time() - t0:.0f}s)")
    modelo.load_state_dict(estado)
    # limiar de decisão escolhido na validação (não no teste)
    prob = prever_unet(modelo, X, va, media, desvio, disp, args.lote)
    limiares = np.arange(0.2, 0.81, 0.05)
    ious = [metricas(prob > t, Y[va], V[va])["iou"] for t in limiares]
    lim = float(limiares[int(np.argmax(ious))])
    return modelo, media, desvio, lim, hist, time.time() - t0


@torch.no_grad()
def prever_unet(modelo, X, idx, media, desvio, disp, lote):
    modelo.eval()
    out = []
    for k in range(0, len(idx), lote):
        x = (torch.from_numpy(X[idx[k:k + lote]].astype(np.float32)) - media) / desvio
        with torch.autocast(disp.type, enabled=disp.type == "cuda"):
            out.append(torch.sigmoid(modelo(x.to(disp)).float()).cpu().numpy()[:, 0])
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# 3. Métodos de referência
# ----------------------------------------------------------------------------
def limiar_espectral(X, Y, V, tr, te):
    """Escolhe, no treino, o melhor índice (NDVI baixo ou BSI alto) e seu limiar."""
    melhor = (-1, None, None)
    amostra = tr[:: max(1, len(tr) // 150)]
    for nome, canal, sinal in (("NDVI <", 6, -1), ("BSI >", 8, +1)):
        for t in np.linspace(-0.6, 0.8, 57):
            pred = (sinal * X[amostra, canal].astype(np.float32)) > sinal * t
            iou = metricas(pred, Y[amostra], V[amostra])["iou"]
            if iou > melhor[0]:
                melhor = (iou, (nome, canal, sinal), t)
    _, (nome, canal, sinal), t = melhor
    pred = (sinal * X[te, canal].astype(np.float32)) > sinal * t
    return pred, f"{nome} {t:.2f}"


def random_forest(X, Y, V, tr, va, te, seed, n_px=300_000, n_val=800_000):
    """Random Forest por pixel: os 9 canais de cada pixel, isolado dos vizinhos.

    Treina com amostra balanceada (50% garimpo), o que distorce a probabilidade
    para cima; por isso o limiar de decisão é escolhido na VALIDAÇÃO (maximiza
    o IoU), exatamente como na U-Net, para a comparação ser justa.
    """
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(seed)
    C = X.shape[1]
    Xp = X[tr].transpose(0, 2, 3, 1).reshape(-1, C)
    yp, vp = Y[tr].reshape(-1), V[tr].reshape(-1)
    pos, neg = np.flatnonzero(vp & (yp == 1)), np.flatnonzero(vp & (yp == 0))
    n_pos = min(len(pos), n_px // 2)
    sel = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, min(len(neg), n_px - n_pos), replace=False)])
    rf = RandomForestClassifier(n_estimators=80, max_depth=18, min_samples_leaf=5,
                                n_jobs=-1, random_state=seed)
    rf.fit(Xp[sel].astype(np.float32), yp[sel])
    del Xp

    # limiar na validação (amostra aleatória de pixels válidos, prevalência real)
    Xv = X[va].transpose(0, 2, 3, 1).reshape(-1, C)
    yv, vv = Y[va].reshape(-1), V[va].reshape(-1)
    ok = np.flatnonzero(vv)
    ok = rng.choice(ok, min(len(ok), n_val), replace=False)
    pv = rf.predict_proba(Xv[ok].astype(np.float32))[:, 1]
    del Xv
    limiares = np.arange(0.1, 0.96, 0.05)
    ious = [metricas(pv > t, yv[ok], np.ones(len(ok), bool))["iou"] for t in limiares]
    lim = float(limiares[int(np.argmax(ious))])

    pred = np.zeros((len(te),) + X.shape[2:], np.uint8)
    for k, i in enumerate(te):
        px = X[i].reshape(C, -1).T.astype(np.float32)
        pred[k] = (rf.predict_proba(px)[:, 1] > lim).reshape(X.shape[2:])
    return pred, lim


# ----------------------------------------------------------------------------
# 4. Avaliação
# ----------------------------------------------------------------------------
def avaliar(pred, Y, V, metas, te):
    m = metricas(pred, Y[te], V[te])
    # nível de recorte: falso alarme em recortes sem garimpo
    for tipo in ("negativo_facil", "negativo_dificil"):
        ks = [k for k, i in enumerate(te) if metas[i]["tipo"] == tipo]
        if ks:
            alarmes = [(pred[k] & V[te[k]]).sum() >= LIMIAR_RECORTE_PX for k in ks]
            m[f"falso_alarme_{tipo}"] = float(np.mean(alarmes))
    return {k: float(v) for k, v in m.items()}


def avaliar_novos(pred, Y, V, te, metas, idx22):
    """Revocação só nos pixels de garimpo que NÃO existiam em 2022."""
    acertos, total = 0, 0
    for k, i in enumerate(te):
        id_ = metas[i]["id"]
        if id_ not in idx22:
            continue
        novo = (Y[i] == 1) & (Y[idx22[id_]] == 0) & V[i]
        total += novo.sum()
        acertos += (pred[k].astype(bool) & novo).sum()
    return float(acertos / max(total, 1)), int(total)


# ----------------------------------------------------------------------------
# 5. Figuras
# ----------------------------------------------------------------------------
def rgb(x):
    img = x[[2, 1, 0]].astype(np.float32).transpose(1, 2, 0)
    lo, hi = np.percentile(img, (2, 98))
    return np.clip((img - lo) / max(hi - lo, 1e-3), 0, 1) ** 0.85


def fig_dados(X, Y, metas, figs):
    escolha = []
    for reg in REGIOES:
        for tipo in ("positivo", "negativo_dificil"):
            ids = [i for i, m in enumerate(metas) if m["regiao"] == reg
                   and m["tipo"] == tipo and int(m["ano"]) == 2024]
            if ids:
                escolha.append(ids[0] if tipo != "positivo" else
                               max(ids, key=lambda i: Y[i].sum()))
    if not escolha:
        return
    fig, ax = plt.subplots(2, len(escolha), figsize=(2.3 * len(escolha), 4.8))
    ax = np.atleast_2d(ax).reshape(2, -1)
    for j, i in enumerate(escolha):
        ax[0, j].imshow(rgb(X[i]))
        ax[0, j].set_title(f"{NOMES_REG[metas[i]['regiao']]}\n"
                           f"{metas[i]['tipo'].replace('_', ' ')}", fontsize=8)
        ax[1, j].imshow(rgb(X[i]))
        ax[1, j].imshow(np.ma.masked_where(Y[i] == 0, Y[i]),
                        cmap=ListedColormap([ROUGE]), alpha=0.65)
        for a in ax[:, j]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    ax[0, 0].set_ylabel("Sentinel-2 (RGB)")
    ax[1, 0].set_ylabel("rótulo (garimpo)")
    fig.tight_layout()
    fig.savefig(figs / "fig_p4_dados.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_curvas(historicos, figs):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.0))
    cores = [VINHO, ROUGE, CANDY, CARMIM, NEUTRO]
    for (nome, h), c in zip(historicos.items(), cores):
        ep = np.arange(1, len(h["perda"]) + 1)
        ax[0].plot(ep, h["perda"], color=c, lw=1.6, label=nome)
        ax[1].plot(ep, h["iou_val"], color=c, lw=1.6, label=nome)
    ax[0].set(xlabel="época", ylabel="perda de treino (focal + Dice)")
    ax[1].set(xlabel="época", ylabel="IoU na validação")
    ax[1].legend(fontsize=7)
    for a in ax:                                   # épocas são números inteiros
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(figs / "fig_p4_curvas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_metricas(res, figs):
    exps = list(res.keys())
    metodos = list(COR_METODO.keys())
    fig, ax = plt.subplots(figsize=(9, 3.2))
    w = 0.26
    for k, met in enumerate(metodos):
        vals = [res[e][met]["iou"] for e in exps]
        b = ax.bar(np.arange(len(exps)) + (k - 1) * w, vals, w, color=COR_METODO[met],
                   edgecolor=TINTA, linewidth=0.5, label=met)
        ax.bar_label(b, fmt="%.2f", fontsize=6.5, padding=1)
    ax.set_xticks(np.arange(len(exps)))
    ax.set_xticklabels([rotulo_exp(e) for e in exps], fontsize=8)
    ax.set_ylabel("IoU da classe garimpo (teste)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_p4_metricas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def rotulo_exp(e):
    if e.startswith("B_espacial_"):
        return f"Espacial\n(teste {NOMES_REG[e.split('_')[-1]]})"
    return {"A_aleatorio": "Aleatório\n(por local)",
            "C_temporal": "Temporal\n(2022 → 2024)"}.get(e, e)


def fig_exemplos(X, Y, V, te, preds, metas, figs, nome_arq, n=4):
    """Comparação lado a lado: imagem, rótulo e as três previsões."""
    pos = [k for k, i in enumerate(te) if metas[te[k]]["tipo"] == "positivo"]
    dif = [k for k, i in enumerate(te) if metas[te[k]]["tipo"] == "negativo_dificil"]
    pos = sorted(pos, key=lambda k: -int(Y[te[k]].sum()))
    ks = pos[: n - 1] + dif[:1]
    if not ks:
        return
    colunas = ["Sentinel-2", "Rótulo"] + list(preds.keys())
    fig, ax = plt.subplots(len(ks), len(colunas), figsize=(2.0 * len(colunas), 2.0 * len(ks)))
    ax = np.atleast_2d(ax)
    cmap = ListedColormap([ROUGE])
    for r, k in enumerate(ks):
        i = te[k]
        img = rgb(X[i])
        ax[r, 0].imshow(img)
        camadas = [Y[i]] + [preds[m][k] for m in preds]
        for c, cam in enumerate(camadas, start=1):
            ax[r, c].imshow(img)
            ax[r, c].imshow(np.ma.masked_where(cam == 0, cam), cmap=cmap, alpha=0.7)
        ax[r, 0].set_ylabel(f"{NOMES_REG[metas[i]['regiao']]}\n"
                            f"{metas[i]['tipo'].replace('_', ' ')}", fontsize=7)
        for c in range(len(colunas)):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            ax[r, c].grid(False)
            if r == 0:
                ax[r, c].set_title(colunas[c], fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / nome_arq, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_temporal(X, Y, V, te, pred, metas, idx22, figs):
    """2022, 2024 e o que a U-Net (treinada só em 2022) marcou como novo."""
    cands = []
    for k, i in enumerate(te):
        j = idx22.get(metas[i]["id"])
        if j is not None:
            novo = ((Y[i] == 1) & (Y[j] == 0)).sum()
            cands.append((novo, k, i, j))
    cands = sorted(cands, reverse=True)[:3]
    if not cands or cands[0][0] == 0:
        return
    fig, ax = plt.subplots(len(cands), 3, figsize=(7, 2.3 * len(cands)))
    ax = np.atleast_2d(ax)
    for r, (_, k, i, j) in enumerate(cands):
        ax[r, 0].imshow(rgb(X[j]))
        ax[r, 1].imshow(rgb(X[i]))
        ax[r, 2].imshow(rgb(X[i]))
        novo = (Y[i] == 1) & (Y[j] == 0)
        antigo = (Y[i] == 1) & (Y[j] == 1)
        sobre = np.zeros(Y[i].shape + (4,))
        sobre[antigo] = matplotlib.colors.to_rgba(PASTEL, 0.55)
        sobre[novo] = matplotlib.colors.to_rgba(ROUGE, 0.75)
        ax[r, 2].imshow(sobre)
        ax[r, 2].contour(pred[k], levels=[0.5], colors=[TINTA], linewidths=0.7)
        for c, t in enumerate(("2022", "2024", "rótulo novo × U-Net")):
            ax[r, c].set_xticks([])
            ax[r, c].set_yticks([])
            ax[r, c].grid(False)
            if r == 0:
                ax[r, c].set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig_p4_temporal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=int, default=32, help="canais do 1º nível da U-Net")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dados", default="recortes")
    ap.add_argument("--rapido", action="store_true", help="teste curto (3 épocas)")
    args = ap.parse_args()
    if args.rapido:
        args.epocas = 3

    figs, res_dir, mod_dir = Path("figs"), Path("results"), Path("modelos")
    for p in (figs, res_dir, mod_dir):
        p.mkdir(exist_ok=True)
    log = Registro(res_dir / "p4_saida_terminal.txt")
    estilo()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    disp = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[ambiente] PyTorch {torch.__version__} | dispositivo: "
        f"{torch.cuda.get_device_name(0) if disp.type == 'cuda' else 'CPU'}")

    X, Y, V, metas = carregar(args.dados, log)
    fig_dados(X, Y, metas, figs)
    idx22 = {m["id"]: i for i, m in enumerate(metas) if int(m["ano"]) == 2022}
    n_param = sum(p.numel() for p in UNet(X.shape[1], args.base).parameters())
    log(f"[U-Net] {n_param / 1e6:.1f} milhões de parâmetros (base={args.base})")

    resultados, historicos, tempos = {}, {}, {}
    for nome, (tr, va, te) in cenarios(metas, np.random.default_rng(args.seed),
                                       args.rapido).items():
        log(f"\n=== {nome}: treino={len(tr)} validação={len(va)} teste={len(te)} ===")
        res = {}
        pred_lim, desc = limiar_espectral(X, Y, V, tr, te)
        res["Limiar espectral"] = avaliar(pred_lim, Y, V, metas, te)
        res["Limiar espectral"]["regra"] = desc

        t0 = time.time()
        pred_rf, lim_rf = random_forest(X, Y, V, tr, va, te, args.seed)
        res["Random Forest"] = avaliar(pred_rf, Y, V, metas, te)
        res["Random Forest"]["limiar_prob"] = lim_rf
        tempos[f"{nome}_rf"] = time.time() - t0

        modelo, media, desvio, lim, hist, dt = treinar_unet(X, Y, V, tr, va, args,
                                                            disp, log, nome)
        prob = prever_unet(modelo, X, te, media, desvio, disp, args.lote)
        pred_un = (prob > lim).astype(np.uint8)
        res["U-Net"] = avaliar(pred_un, Y, V, metas, te)
        res["U-Net"]["limiar_prob"] = lim
        historicos[rotulo_exp(nome).replace("\n", " ")] = hist
        tempos[f"{nome}_unet"] = dt
        torch.save({"estado": modelo.state_dict(), "media": media, "desvio": desvio,
                    "limiar": lim, "canais": CANAIS}, mod_dir / f"unet_{nome}.pt")

        if nome == "C_temporal":
            for met, pr in (("Limiar espectral", pred_lim), ("Random Forest", pred_rf),
                            ("U-Net", pred_un)):
                rev, tot = avaliar_novos(pr, Y, V, te, metas, idx22)
                res[met]["revocacao_garimpo_novo"] = rev
            res["px_garimpo_novo"] = tot
            fig_temporal(X, Y, V, te, pred_un, metas, idx22, figs)

        for met in COR_METODO:
            r = res[met]
            extra = (f" novo={r['revocacao_garimpo_novo']:.3f}"
                     if "revocacao_garimpo_novo" in r else "")
            log(f"   {met:17s} IoU={r['iou']:.3f} F1={r['f1']:.3f} "
                f"P={r['precisao']:.3f} R={r['revocacao']:.3f} "
                f"alarme(fácil)={r.get('falso_alarme_negativo_facil', float('nan')):.2f} "
                f"alarme(difícil)={r.get('falso_alarme_negativo_dificil', float('nan')):.2f}"
                + extra)
        resultados[nome] = res
        if nome == "A_aleatorio":
            fig_exemplos(X, Y, V, te, {"Limiar espectral": pred_lim, "Random Forest": pred_rf,
                                       "U-Net": pred_un}, metas, figs, "fig_p4_exemplos.png")
        if nome.startswith("B_espacial_yanomami"):
            fig_exemplos(X, Y, V, te, {"Limiar espectral": pred_lim, "Random Forest": pred_rf,
                                       "U-Net": pred_un}, metas, figs,
                         "fig_p4_exemplos_yanomami.png", n=3)

    fig_curvas(historicos, figs)
    fig_metricas(resultados, figs)
    with open(res_dir / "p4_resultados.json", "w", encoding="utf-8") as f:
        json.dump(dict(resultados=resultados, tempos_s=tempos, parametros=vars(args),
                       n_parametros_unet=n_param), f, ensure_ascii=False, indent=2,
                  default=str)
    log("\n[fim] figuras em figs/, números em results/p4_resultados.json")
    log.salvar()


if __name__ == "__main__":
    main()
