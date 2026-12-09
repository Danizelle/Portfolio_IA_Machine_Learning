# -*- coding: utf-8 -*-
"""
Projeto 3 - Aprendizado por Reforço: um rato virtual no labirinto aquático de Morris.

Problema
--------
No labirinto aquático de Morris (Morris, 1981), um rato nada numa piscina
redonda de água turva até achar uma plataforma escondida logo abaixo da
superfície. Ele não vê a plataforma: precisa lembrar onde ela está usando as
pistas da sala. É um dos testes mais usados da neurociência para estudar
memória espacial e o hipocampo.

Aqui o espaço é CONTÍNUO (não uma grade) e o rato percebe a própria posição
por meio de CÉLULAS DE LUGAR (O'Keefe e Dostrovsky, 1971): neurônios do
hipocampo que disparam quando o animal está numa região da piscina. O valor de
cada lugar e a escolha da direção de nado são aprendidos a partir da atividade
dessas células (aproximação linear de funções).

Agentes comparados (todos usam as mesmas células de lugar):
  1. Ator-crítico (Foster, Morris e Dayan, 2000): o crítico aprende o valor de
     cada lugar por diferença temporal (TD) e o ator aprende a preferência por
     cada direção. É o modelo clássico do labirinto aquático.
  2. Ator-crítico + replay reverso: ao chegar na plataforma, o rato "revive" o
     trajeto de trás para frente, como observado em ratos (Foster e Wilson, 2006).
  3. Representação sucessora (SR) com células de lugar (Dayan, 1993;
     Stachenfeld, Botvinick e Gershman, 2017): o rato aprende para onde costuma
     ir a partir de cada lugar (mapa preditivo) separado de onde está a
     recompensa. O valor é o produto dos dois, e a direção é escolhida olhando
     um passo à frente (o rato sabe para onde cada braçada o leva).
  4. SR + replay reverso.

Experimentos (cada um reproduz um protocolo usado com ratos):
  E1 - Aprendizagem de referência: plataforma fixa, 4 tentativas por dia,
       saindo dos quatro pontos cardeais, por 8 dias. Mede a latência de fuga.
  E2 - Teste de sonda: a plataforma é retirada e o rato nada 60 s. Mede o
       tempo no quadrante onde ela estava (acaso = 25%).
  E3 - Plataforma que muda todo dia (DMP, Steele e Morris, 1999): ratos reais
       aprendem o novo lugar em UMA tentativa. Foster et al. (2000) mostraram
       que o ator-crítico não consegue. A SR consegue?
  E4 - Erro de predição de recompensa (dopamina; Schultz, Dayan e Montague,
       1997): o sinal de TD migra da chegada à plataforma para o início da
       tentativa ao longo do treino.

Uso:  python p3_rato_labirinto_aquatico.py            (20 ratos por agente)
      python p3_rato_labirinto_aquatico.py --ratos 4  (teste rápido)
Saídas: figs/fig_p3_*.png, results/p3_resultados.json, results/p3_saida_terminal.txt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

# ----------------------------------------------------------------------------
# Paleta do portfólio
# ----------------------------------------------------------------------------
BLUSH, PASTEL, BLOSSOM, CANDY, ROUGE = "#FFE5EC", "#FFC2D1", "#FFB3C6", "#FF8FAB", "#FB6F92"
CARMIM, VINHO, TINTA, NEUTRO = "#C9184A", "#A4133C", "#590D22", "#9C8389"
CMAP_ROSA = LinearSegmentedColormap.from_list("rosa", [BLUSH, CANDY, TINTA])
COR_AG = {"Ator-crítico": NEUTRO, "Ator-crítico + replay": CANDY,
          "SR": CARMIM, "SR + replay": TINTA}


def estilo():
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TINTA, "axes.labelcolor": TINTA,
        "xtick.color": TINTA, "ytick.color": TINTA, "text.color": TINTA,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": BLUSH, "grid.linewidth": 0.8, "axes.titleweight": "normal",
        "legend.frameon": False, "savefig.facecolor": "white",
    })


# ----------------------------------------------------------------------------
# 1. A piscina (escala aproximada de um labirinto real: 2 m de diâmetro)
# ----------------------------------------------------------------------------
RAIO = 1.0            # m
R_PLAT = 0.10         # raio da plataforma (m)
VEL = 0.30            # velocidade de nado (m/s), como em Foster et al. (2000)
DT = 0.2              # s por passo
PASSO = VEL * DT      # 6 cm por passo
T_MAX = 60.0          # s: depois disso o rato é guiado até a plataforma
N_PASSOS = int(T_MAX / DT)
GAMA = 0.975          # desconto por passo (0,9875 a cada 0,1 s, como em Foster)
DIRS = np.array([[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])
INICIOS = {"N": (0.0, 0.95), "S": (0.0, -0.95), "L": (0.95, 0.0), "O": (-0.95, 0.0)}
PLAT_FIXA = np.array([0.5, 0.5])       # centro do quadrante nordeste

# Células de lugar: centros numa grade de 10 cm cobrindo a piscina, campo gaussiano
ESPAC, SIGMA = 0.10, 0.16
_g = np.arange(-RAIO, RAIO + 1e-9, ESPAC)
CENTROS = np.array([(x, y) for x in _g for y in _g if x * x + y * y <= (RAIO + 0.05) ** 2])
N_CEL = len(CENTROS)


def celulas(p):
    """Atividade das células de lugar na posição p (vetor de norma 1)."""
    d2 = ((CENTROS - p) ** 2).sum(axis=1)
    f = np.exp(-d2 / (2 * SIGMA ** 2))
    return f / np.linalg.norm(f)


def mover(p, u):
    """Nada um passo na direção u; a parede devolve o rato para dentro."""
    q = p + PASSO * u
    r = np.linalg.norm(q)
    if r > RAIO:
        q = q / r * (RAIO - 1e-3)
    return q


def na_plataforma(p, plat):
    return plat is not None and np.linalg.norm(p - plat) <= R_PLAT


def quadrante(p, plat):
    """True se p está no mesmo quadrante (90°) que o centro da plataforma."""
    a = np.arctan2(p[1], p[0]) - np.arctan2(plat[1], plat[0])
    return abs((a + np.pi) % (2 * np.pi) - np.pi) <= np.pi / 4


# ----------------------------------------------------------------------------
# 2. Agentes
# ----------------------------------------------------------------------------
class AtorCritico:
    """Foster, Morris e Dayan (2000): crítico V = w.phi e ator com 8 direções."""

    def __init__(self, rng, replay=False, a_c=0.30, a_a=0.30, beta=4.0):
        self.rng, self.replay = rng, replay
        self.w = np.zeros(N_CEL)
        self.z = np.zeros((8, N_CEL))
        self.a_c, self.a_a, self.beta = a_c, a_a, beta

    def valor(self, f):
        return float(self.w @ f)

    def escolher(self, p, f):
        pref = self.z @ f
        pr = np.exp(self.beta * (pref - pref.max()))
        return int(self.rng.choice(8, p=pr / pr.sum()))

    def aprender(self, f, a, r, f2, fim):
        delta = r + (0.0 if fim else GAMA * self.valor(f2)) - self.valor(f)
        self.w += self.a_c * delta * f
        self.z[a] += self.a_a * delta * f
        return delta

    def colocado_na_plataforma(self, fp):
        """Rato posto na plataforma pelo experimentador: não houve trajeto até ela,
        então o ator-crítico (que só aprende com transições) não tem o que aprender."""
        return []


class SR:
    """Representação sucessora com células de lugar (successor features).

    psi(p) = M phi(p): ocupação futura descontada de cada célula de lugar.
    r(p)   = w . phi(p): onde está a recompensa (aprendido à parte).
    V(p)   = w . psi(p).
    A direção é escolhida olhando um passo à frente: V da posição para onde a
    braçada leva (o rato conhece o efeito do próprio movimento)."""

    def __init__(self, rng, replay=False, a_m=0.10, a_w=0.50, beta=40.0):
        self.rng, self.replay = rng, replay
        self.M = np.eye(N_CEL)
        self.w = np.zeros(N_CEL)
        self.a_m, self.a_w, self.beta = a_m, a_w, beta

    def valor(self, f):
        return float(self.w @ (self.M @ f))

    def escolher(self, p, f):
        # softmax com temperatura FIXA: onde o valor é plano (longe do que já foi
        # aprendido) as probabilidades ficam quase iguais e o rato explora; perto
        # da plataforma as diferenças de valor são grandes e ele segue o gradiente.
        # (Com escolha gulosa, diferenças minúsculas prendiam o rato na parede.)
        v = np.array([self.valor(celulas(mover(p, u))) for u in DIRS])
        pr = np.exp(self.beta * (v - v.max()))
        return int(self.rng.choice(8, p=pr / pr.sum()))

    def aprender(self, f, a, r, f2, fim):
        delta = r + (0.0 if fim else GAMA * self.valor(f2)) - self.valor(f)
        alvo = f + (0.0 if fim else GAMA * (self.M @ f2))
        self.M += self.a_m * np.outer(alvo - self.M @ f, f)
        # recompensa: só a chegada à plataforma rende 1; nadar sem achar rende 0.
        # Os pesos ficam >= 0 (na tarefa não há punição). Sem isso, como as células
        # de lugar (16 cm) são mais largas que a plataforma (10 cm), nadar PERTO
        # dela sem subir criava uma "vala" de valor negativo em volta do alvo.
        self.w += self.a_w * (r - self.w @ f2) * f2
        np.maximum(self.w, 0.0, out=self.w)
        return delta

    def colocado_na_plataforma(self, fp):
        """Rato posto na plataforma: a SR aprende ONDE está a recompensa (w)
        mesmo sem ter nadado até lá, porque recompensa e mapa são separados."""
        self.w += self.a_w * (1.0 - self.w @ fp) * fp
        return []


def criar(nome, rng):
    return {"Ator-crítico": lambda: AtorCritico(rng),
            "Ator-crítico + replay": lambda: AtorCritico(rng, replay=True),
            "SR": lambda: SR(rng),
            "SR + replay": lambda: SR(rng, replay=True),
            # controle: SR SEM replay, mas com passo do mapa 4x maior (o replay faz
            # 3 passagens extras, ou seja, ~4x mais atualizações do mesmo trajeto)
            "SR, passo x4 (controle)": lambda: SR(rng, a_m=0.40)}[nome]()


# ----------------------------------------------------------------------------
# 3. Uma tentativa
# ----------------------------------------------------------------------------
REPLAYS = 3            # passagens de replay reverso por tentativa
MOMENTO = 0.5          # inércia do nado (o rato não vira 180° de uma vez)


def tentativa(ag, plat, inicio, rng, aprender=True, sonda=False):
    p = np.array(inicio, float)
    f = celulas(p)
    u_ant = -p / np.linalg.norm(p)            # entra na água virado para o centro
    trans, caminho = [], [p.copy()]
    d_ini = GAMA * ag.valor(f)                # "sinal de início": valor previsto ao ser solto
    d_fim, t_quad = float("nan"), 0          # erro na plataforma (só se chegou nadando)
    for k in range(N_PASSOS):
        a = ag.escolher(p, f)
        u = MOMENTO * u_ant + DIRS[a]
        u /= np.linalg.norm(u)
        p2 = mover(p, u)
        f2 = celulas(p2)
        chegou = (not sonda) and na_plataforma(p2, plat)
        r = 1.0 if chegou else 0.0
        if aprender:
            d = ag.aprender(f, a, r, f2, chegou)
            if chegou:
                d_fim = d
        trans.append((f, a, r, f2, chegou))
        caminho.append(p2.copy())
        if sonda and quadrante(p2, plat):
            t_quad += 1
        p, f, u_ant = p2, f2, u
        if chegou:
            break
    lat = (k + 1) * DT
    if aprender and not chegou and not sonda:
        # protocolo real: o rato que não acha em 60 s é colocado na plataforma
        ag.colocado_na_plataforma(celulas(plat))
    if aprender and ag.replay and not sonda:
        for _ in range(REPLAYS):                 # replay reverso (Foster e Wilson, 2006)
            for (fa, aa, ra, fb, fim) in reversed(trans):
                ag.aprender(fa, aa, ra, fb, fim)
    return dict(lat=lat, achou=bool(chegou), caminho=np.array(caminho),
                d_ini=float(d_ini), d_fim=float(d_fim), t_quad=t_quad * DT)


# ----------------------------------------------------------------------------
# 4. Experimentos
# ----------------------------------------------------------------------------
def e1_e2_e4(nome, seed, dias=8):
    """Plataforma fixa (E1), sonda no fim (E2) e erro de TD (E4)."""
    rng = np.random.default_rng(seed)
    ag = criar(nome, rng)
    lat, d_ini, d_fim, caminhos = [], [], [], {}
    for dia in range(dias):
        for i, c in enumerate(rng.permutation(list(INICIOS))):
            r = tentativa(ag, PLAT_FIXA, INICIOS[c], rng)
            lat.append(r["lat"])
            d_ini.append(r["d_ini"])
            d_fim.append(r["d_fim"])
            if dia in (0, dias - 1) and i == 0:
                caminhos[f"dia{dia + 1}"] = r["caminho"].tolist()
    s = tentativa(ag, PLAT_FIXA, INICIOS["S"], rng, aprender=False, sonda=True)
    return dict(lat=lat, d_ini=d_ini, d_fim=d_fim, sonda_quad=s["t_quad"] / T_MAX,
                caminhos=caminhos, sonda_caminho=s["caminho"].tolist(),
                mapa_valor=mapa_valor(ag))


def plataformas_dmp(rng, n):
    """Lugares novos a cada dia, longe da parede e longe do lugar do dia anterior."""
    out, ant = [], None
    while len(out) < n:
        r, a = rng.uniform(0.25, 0.70), rng.uniform(0, 2 * np.pi)
        q = np.array([r * np.cos(a), r * np.sin(a)])
        if ant is None or np.linalg.norm(q - ant) > 0.6:
            out.append(q)
            ant = q
    return out


def e3_dmp(nome, seed, dias=9):
    """Plataforma muda todo dia; 4 tentativas por dia (Steele e Morris, 1999)."""
    rng = np.random.default_rng(seed + 1000)
    ag = criar(nome, rng)
    lat = np.zeros((dias, 4))
    for d, plat in enumerate(plataformas_dmp(rng, dias)):
        for t, c in enumerate(rng.permutation(list(INICIOS))):
            lat[d, t] = tentativa(ag, plat, INICIOS[c], rng)["lat"]
    return dict(lat=lat.tolist())


def mapa_valor(ag, n=41):
    g = np.linspace(-RAIO, RAIO, n)
    V = np.full((n, n), np.nan)
    for i, y in enumerate(g):
        for j, x in enumerate(g):
            if x * x + y * y <= RAIO ** 2:
                V[i, j] = ag.valor(celulas(np.array([x, y])))
    return V.tolist()


def acaso_latencia(seed, n=200):
    """Referência: nado ao acaso (sem aprender), mesma física e mesmo protocolo."""
    rng = np.random.default_rng(seed)

    class Acaso:
        replay = False

        def valor(self, f):
            return 0.0

        def escolher(self, p, f):
            return int(rng.integers(8))

    lats = [tentativa(Acaso(), PLAT_FIXA, INICIOS[rng.choice(list(INICIOS))], rng,
                      aprender=False)["lat"] for _ in range(n)]
    s = [tentativa(Acaso(), PLAT_FIXA, INICIOS["S"], rng, aprender=False, sonda=True)["t_quad"] / T_MAX
         for _ in range(50)]
    return float(np.mean(lats)), float(np.mean(s))


# ----------------------------------------------------------------------------
# 5. Figuras
# ----------------------------------------------------------------------------
def media_ic(a):
    a = np.asarray(a, float)
    m = a.mean(axis=0)
    ic = 1.96 * a.std(axis=0, ddof=1) / np.sqrt(len(a))
    return m, ic


def fig_aprendizagem(res, acaso, caminho):
    estilo()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1.3, 0.8, 1]))
    for nome, r in res.items():
        L = np.array([x["lat"] for x in r["E1"]]).reshape(len(r["E1"]), -1, 4).mean(axis=2)
        m, ic = media_ic(L)
        dias = np.arange(1, len(m) + 1)
        ax[0].plot(dias, m, marker="o", ms=3, color=COR_AG[nome], label=nome)
        ax[0].fill_between(dias, m - ic, m + ic, color=COR_AG[nome], alpha=0.15, lw=0)
    ax[0].axhline(acaso[0], color=TINTA, ls=":", lw=1)
    ax[0].text(8, acaso[0], "nado ao acaso", fontsize=7, ha="right", va="bottom")
    ax[0].set_xlabel("dia (4 tentativas por dia)")
    ax[0].set_ylabel("latência de fuga (s)")
    ax[0].set_title("(a) E1: plataforma fixa", fontsize=9)
    ax[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    nomes = list(res)
    v = [np.mean([x["sonda_quad"] for x in res[n]["E1"]]) for n in nomes]
    e = [1.96 * np.std([x["sonda_quad"] for x in res[n]["E1"]], ddof=1) / np.sqrt(len(res[n]["E1"]))
         for n in nomes]
    ax[1].bar(range(len(nomes)), v, yerr=e, color=[COR_AG[n] for n in nomes], capsize=2)
    ax[1].axhline(0.25, color=TINTA, ls=":", lw=1)
    ax[1].text(-0.45, 0.26, "acaso (25%)", fontsize=7, ha="left", va="bottom")
    ax[1].set_xticks(range(len(nomes)), [n.replace(" + ", "\n+ ") for n in nomes], fontsize=6.5)
    ax[1].set_ylabel("tempo no quadrante-alvo")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("(b) E2: teste de sonda", fontsize=9)

    for nome, r in res.items():
        di = np.array([x["d_ini"] for x in r["E1"]]).mean(axis=0)
        df = np.nanmean(np.array([x["d_fim"] for x in r["E1"]]), axis=0)
        if nome == "Ator-crítico":
            t = np.arange(1, len(di) + 1)
            ax[2].plot(t, df, color=CARMIM, label="na plataforma")
            ax[2].plot(t, di, color=TINTA, ls="--", label="ao ser solto na água")
    ax[2].set_xlabel("tentativa")
    ax[2].set_ylabel("erro de predição (TD)")
    ax[2].set_title("(c) E4: sinal tipo dopamina (ator-crítico)", fontsize=9)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_dmp(res, caminho):
    estilo()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1), gridspec_kw=dict(width_ratios=[1.4, 1]))
    for nome, r in res.items():
        L = np.array([x["lat"] for x in r["E3"]])          # ratos x dias x tentativas
        m1, ic1 = media_ic(L[:, :, 0])
        m2, ic2 = media_ic(L[:, :, 1])
        dias = np.arange(1, L.shape[1] + 1)
        ax[0].plot(dias, m1, color=COR_AG[nome], ls="--", lw=1)
        ax[0].plot(dias, m2, color=COR_AG[nome], marker="o", ms=3, lw=1.4, label=nome)
    ax[0].set_xlabel("dia (plataforma em lugar novo a cada dia)")
    ax[0].set_ylabel("latência (s)")
    ax[0].set_title("(a) E3: tentativa 1 (tracejado) e tentativa 2 (cheio)", fontsize=9)
    ax[0].legend(fontsize=7)
    nomes = list(res)
    eco = []
    for n in nomes:
        L = np.array([x["lat"] for x in res[n]["E3"]])[:, 3:, :]   # dias 4 em diante
        eco.append((L[:, :, 0] - L[:, :, 1]).mean(axis=1))          # economia por rato
    m = [e.mean() for e in eco]
    ic = [1.96 * e.std(ddof=1) / np.sqrt(len(e)) for e in eco]
    ax[1].bar(range(len(nomes)), m, yerr=ic, color=[COR_AG[n] for n in nomes], capsize=2)
    ax[1].axhline(0, color=TINTA, lw=0.8)
    ax[1].set_xticks(range(len(nomes)), [n.replace(" + ", "\n+ ") for n in nomes], fontsize=6.5)
    ax[1].set_ylabel("latência T1 − T2 (s)")
    ax[1].set_title("(b) Ganho em uma tentativa (dias 4–9)", fontsize=9)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_piscina(res, caminho):
    """Trajetórias no dia 1 e no dia 8, sonda e mapa de valor (SR + replay e ator-crítico)."""
    estilo()
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.9))
    r_sr = res["SR"]["E1"][0]
    itens = [(r_sr["caminhos"]["dia1"], "(a) dia 1"),
             (r_sr["caminhos"]["dia8"], "(b) dia 8"),
             (r_sr["sonda_caminho"], "(c) sonda: sem plataforma")]
    for k, (c, tit) in enumerate(itens):
        c = np.array(c)
        ax[k].add_patch(Circle((0, 0), RAIO, fill=False, color=TINTA, lw=1))
        ax[k].add_patch(Circle(PLAT_FIXA, R_PLAT, fill=k < 2, color=CARMIM, ls="--" if k == 2 else "-"))
        ax[k].plot(c[:, 0], c[:, 1], color=VINHO, lw=0.8)
        ax[k].plot(*c[0], "o", color=TINTA, ms=3)
        if k == 2:
            ax[k].plot([-RAIO, RAIO], [0, 0], color=NEUTRO, lw=0.4)
            ax[k].plot([0, 0], [-RAIO, RAIO], color=NEUTRO, lw=0.4)
        ax[k].set_title(tit, fontsize=8.5)
    V = np.array(res["SR"]["E1"][0]["mapa_valor"])
    ax[3].imshow(V, origin="lower", extent=(-RAIO, RAIO, -RAIO, RAIO), cmap=CMAP_ROSA)
    ax[3].add_patch(Circle(PLAT_FIXA, R_PLAT, fill=False, color="white", lw=1))
    ax[3].set_title("(d) valor aprendido", fontsize=8.5)
    for a in ax:
        a.set_aspect("equal")
        a.set_xlim(-1.05, 1.05)
        a.set_ylim(-1.05, 1.05)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Principal
# ----------------------------------------------------------------------------
class Registro:
    def __init__(self):
        self.linhas = []

    def __call__(self, *t):
        s = " ".join(str(x) for x in t)
        print(s, flush=True)
        self.linhas.append(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratos", type=int, default=20, help="ratos (sementes) por agente")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    figs, resd = Path("figs"), Path("results")
    figs.mkdir(exist_ok=True)
    resd.mkdir(exist_ok=True)
    log = Registro()
    t0 = time.time()
    log(f"[piscina] raio {RAIO} m, plataforma {R_PLAT * 100:.0f} cm de raio, {N_CEL} células de lugar "
        f"(sigma = {SIGMA * 100:.0f} cm), passo {PASSO * 100:.0f} cm, limite {T_MAX:.0f} s")
    acaso = acaso_latencia(args.seed)
    log(f"[referência] nado ao acaso: latência média {acaso[0]:.1f} s | sonda {acaso[1]:.0%} no quadrante")

    nomes = ["Ator-crítico", "Ator-crítico + replay", "SR", "SR + replay"]
    res = {}
    for nome in nomes:
        t = time.time()
        res[nome] = dict(E1=[e1_e2_e4(nome, args.seed + s) for s in range(args.ratos)],
                         E3=[e3_dmp(nome, args.seed + s) for s in range(args.ratos)])
        L = np.array([x["lat"] for x in res[nome]["E1"]]).reshape(args.ratos, -1, 4).mean(axis=2)
        q = [x["sonda_quad"] for x in res[nome]["E1"]]
        D = np.array([x["lat"] for x in res[nome]["E3"]])
        eco = (D[:, 3:, 0] - D[:, 3:, 1]).mean(axis=1)
        log(f"\n=== {nome} ({time.time() - t:.0f}s) ===")
        log("   E1 latência por dia (s): " + " ".join(f"{v:5.1f}" for v in L.mean(axis=0)))
        log(f"   E2 sonda: {np.mean(q):.0%} do tempo no quadrante-alvo (IC95 ± "
            f"{1.96 * np.std(q, ddof=1) / np.sqrt(len(q)):.0%})")
        log(f"   E3 DMP, dias 4-9: tentativa 1 = {D[:, 3:, 0].mean():.1f} s, tentativa 2 = "
            f"{D[:, 3:, 1].mean():.1f} s, ganho = {eco.mean():.1f} s (IC95 ± "
            f"{1.96 * eco.std(ddof=1) / np.sqrt(len(eco)):.1f})")
        di = np.array([x["d_ini"] for x in res[nome]["E1"]]).mean(axis=0)
        df = np.nanmean(np.array([x["d_fim"] for x in res[nome]["E1"]]), axis=0)
        log(f"   E4 erro de TD na plataforma: tentativas 1-4 = {df[:4].mean():.2f} -> últimas 4 = "
            f"{df[-4:].mean():.2f} | ao ser solto: {di[:4].mean():.2f} -> {di[-4:].mean():.2f}")

    # controle do replay (só E1): o efeito do replay na SR é o de um passo maior?
    t = time.time()
    ctrl = [e1_e2_e4("SR, passo x4 (controle)", args.seed + s) for s in range(args.ratos)]
    Lc = np.array([x["lat"] for x in ctrl]).reshape(args.ratos, -1, 4).mean(axis=2)
    log(f"\n=== controle: SR sem replay, passo do mapa x4 ({time.time() - t:.0f}s) ===")
    log("   E1 latência por dia (s): " + " ".join(f"{v:5.1f}" for v in Lc.mean(axis=0)))
    for nome in ("SR", "SR + replay"):
        L = np.array([x["lat"] for x in res[nome]["E1"]]).reshape(args.ratos, -1, 4).mean(axis=2)
        log(f"   dias 5-8: {nome} = {L[:, 4:].mean():.1f} s")
    log(f"   dias 5-8: SR passo x4 = {Lc[:, 4:].mean():.1f} s")

    fig_aprendizagem(res, acaso, figs / "fig_p3_aprendizagem.png")
    fig_dmp(res, figs / "fig_p3_dmp.png")
    fig_piscina(res, figs / "fig_p3_piscina.png")

    resumo = {}
    for nome in nomes:
        L = np.array([x["lat"] for x in res[nome]["E1"]]).reshape(args.ratos, -1, 4).mean(axis=2)
        D = np.array([x["lat"] for x in res[nome]["E3"]])
        eco = (D[:, 3:, 0] - D[:, 3:, 1]).mean(axis=1)
        q = np.array([x["sonda_quad"] for x in res[nome]["E1"]])
        di = np.array([x["d_ini"] for x in res[nome]["E1"]]).mean(axis=0)
        df = np.nanmean(np.array([x["d_fim"] for x in res[nome]["E1"]]), axis=0)
        resumo[nome] = dict(
            e1_latencia_dia=L.mean(axis=0).tolist(), e1_latencia_dia_ic=(1.96 * L.std(axis=0, ddof=1) / np.sqrt(args.ratos)).tolist(),
            e2_sonda=float(q.mean()), e2_sonda_ic=float(1.96 * q.std(ddof=1) / np.sqrt(args.ratos)),
            e3_t1=float(D[:, 3:, 0].mean()), e3_t2=float(D[:, 3:, 1].mean()),
            e3_ganho=float(eco.mean()), e3_ganho_ic=float(1.96 * eco.std(ddof=1) / np.sqrt(args.ratos)),
            e3_t1_por_dia=D[:, :, 0].mean(axis=0).tolist(), e3_t2_por_dia=D[:, :, 1].mean(axis=0).tolist(),
            e4_td_plataforma=df.tolist(), e4_td_inicio=di.tolist())
    resumo["controle_SR_passo_x4"] = dict(e1_latencia_dia=Lc.mean(axis=0).tolist(),
                                          e1_dias5a8=float(Lc[:, 4:].mean()))
    for nome in ("SR", "SR + replay", "Ator-crítico", "Ator-crítico + replay"):
        L = np.array([x["lat"] for x in res[nome]["E1"]]).reshape(args.ratos, -1, 4).mean(axis=2)
        resumo[nome]["e1_dias5a8"] = float(L[:, 4:].mean())
        resumo[nome]["e1_dias5a8_ic"] = float(1.96 * L[:, 4:].mean(axis=1).std(ddof=1) / np.sqrt(args.ratos))
    with open(resd / "p3_resultados.json", "w", encoding="utf-8") as f:
        json.dump(dict(parametros=dict(raio=RAIO, r_plat=R_PLAT, n_celulas=N_CEL, sigma=SIGMA,
                                       passo=PASSO, t_max=T_MAX, gama=GAMA, ratos=args.ratos,
                                       replays=REPLAYS),
                       acaso=dict(latencia=acaso[0], sonda=acaso[1]), resumo=resumo),
                  f, ensure_ascii=False, indent=2)
    log(f"\n[fim] {time.time() - t0:.0f}s | figuras em figs/, números em results/p3_resultados.json")
    (resd / "p3_saida_terminal.txt").write_text("\n".join(log.linhas), encoding="utf-8")


if __name__ == "__main__":
    main()
