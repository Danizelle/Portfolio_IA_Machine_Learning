# -*- coding: utf-8 -*-
"""
Projeto 4 - Deep Learning (U-Net): download dos recortes Sentinel-2 + rótulos.

O que este script faz
---------------------
1. Lê os rótulos de garimpo (Amazon Mining Watch, máscaras de 10 m) e os
   centroides das detecções (GeoJSON).
2. Sorteia LOCAIS de recorte (256 x 256 pixels = 2,56 km) em três regiões da
   Amazônia: Tapajós, Kayapó e Yanomami (regiões diferentes permitem a
   validação espacial: treinar em duas e testar na terceira):
      - positivos: recortes que contêm garimpo;
      - negativos "fáceis": pontos sorteados longe de qualquer detecção;
      - negativos "difíceis": pontos de 2 a 5 km de um garimpo (rio turvo,
        pasto, solo exposto), que são o que mais confunde o modelo.
3. Para cada local e para cada ano (2022 e 2024: o par serve ao teste
   temporal) busca no acervo público da AWS (Earth Search, sem login) a cena
   Sentinel-2 L2A com menos nuvem, e baixa SÓ o recorte (leitura parcial dos
   arquivos COG), nunca a cena inteira.
4. Salva um .npz por recorte/ano com: imagem (6 bandas), SCL (máscara de
   nuvem do Sentinel-2) e máscara de garimpo (valores originais do arquivo).

É retomável: se a execução cair, rode de novo e ele pula o que já existe.

Uso (Windows, dentro da pasta projeto4):
    py -m pip install numpy rasterio pyproj pystac-client matplotlib
    py baixar_recortes.py --n 3          # TESTE rápido (poucos recortes)
    py baixar_recortes.py --n 60         # download completo (padrão)
    py baixar_recortes.py --previa       # gera previa.png para conferir

Pastas esperadas:
    dados/amazon_basin_mining_scar_masks.tif
    dados/amazon_basin_detections.geojson
Saídas:
    recortes/*.npz, locais.csv, metadados.csv, previa.png
"""

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

# ----------------------------------------------------------------------------
# Configuração
# ----------------------------------------------------------------------------
TAM = 256                 # lado do recorte, em pixels
RES = 10                  # metros por pixel (Sentinel-2, bandas de 10 m)
STAC_URL = "https://earth-search.aws.element84.com/v1"
COLECAO = "sentinel-2-l2a"

# Chave do ativo no Earth Search -> nome da banda Sentinel-2 (ordem do .npz)
BANDAS = [("blue", "B02"), ("green", "B03"), ("red", "B04"),
          ("nir", "B08"), ("swir16", "B11"), ("swir22", "B12")]

ANOS = (2022, 2024)

# Caixas aproximadas (lon_min, lat_min, lon_max, lat_max). Ajuste se quiser.
# A janela de imagens é a estação menos nublada de cada região.
REGIOES = {
    "tapajos": dict(bbox=(-58.0, -7.0, -55.5, -4.0),
                    janela=lambda a: (f"{a}-06-01", f"{a}-10-31")),
    "kayapo": dict(bbox=(-52.8, -8.8, -50.3, -6.3),
                   janela=lambda a: (f"{a}-06-01", f"{a}-10-31")),
    "yanomami": dict(bbox=(-65.0, 0.5, -62.0, 4.0),
                     janela=lambda a: (f"{a - 1}-12-01", f"{a}-03-31")),
}

MIN_PX_GARIMPO = 300      # um recorte positivo precisa de >= 300 px de garimpo
SEPARACAO_M = 1500        # distância mínima entre dois recortes da mesma classe
NUVEM_MAX = 0.20          # descarta a cena se >20% do recorte for nuvem/sombra
SEM_DADO_MAX = 0.05       # ... ou se >5% estiver fora da faixa da cena
GDAL_OPCOES = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2",
    AWS_NO_SIGN_REQUEST="YES",
)


# ----------------------------------------------------------------------------
# Geometria e grade do recorte
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _transformador(epsg):
    return Transformer.from_crs(4326, epsg, always_xy=True)


def grade(lon, lat):
    """Grade UTM de 10 m (256 x 256) centrada em (lon, lat)."""
    zona = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zona
    x, y = _transformador(epsg).transform(lon, lat)
    x0 = round(x / RES) * RES - TAM * RES / 2
    y0 = round(y / RES) * RES + TAM * RES / 2
    return epsg, from_origin(x0, y0, RES, RES)


def dist_m(lon, lat, lons, lats):
    """Distância aproximada (m) de um ponto a vários pontos."""
    dx = (lons - lon) * 111320.0 * np.cos(np.radians(lat))
    dy = (lats - lat) * 110540.0
    return np.hypot(dx, dy)


def desloca(lon, lat, dx_m, dy_m):
    return (lon + dx_m / (111320.0 * np.cos(np.radians(lat))),
            lat + dy_m / 110540.0)


def ler_raster(src, epsg, transform, reamostragem, dtype, src_nodata=None,
               dst_nodata=None):
    """Lê de `src` somente a janela do recorte, já reprojetada para a grade.

    ATENÇÃO: com dst_nodata=0 o GDAL troca os pixels válidos de valor 0 por 1.
    Por isso máscara e SCL (onde 0 é um valor real) usam dst_nodata=None.
    """
    dst = np.zeros((TAM, TAM), dtype=dtype)
    reproject(source=rasterio.band(src, 1), destination=dst,
              dst_transform=transform, dst_crs=f"EPSG:{epsg}",
              resampling=reamostragem, src_nodata=src_nodata, dst_nodata=dst_nodata)
    return dst


# ----------------------------------------------------------------------------
# Passo 1: escolha dos locais
# ----------------------------------------------------------------------------
def _coords(c):
    """Achata as coordenadas aninhadas de uma geometria GeoJSON."""
    if c and isinstance(c[0], (int, float)):
        return [c]
    out = []
    for item in c:
        out.extend(_coords(item))
    return out


def carregar_centroides(caminho):
    with open(caminho, encoding="utf-8") as f:
        gj = json.load(f)
    feats = gj["features"]
    print(f"[geojson] {len(feats)} detecções; propriedades de exemplo: "
          f"{list(feats[0].get('properties', {}).keys())}")
    pts = np.array([np.array(_coords(ft["geometry"]["coordinates"]))[:, :2].mean(0)
                    for ft in feats])
    props = [ft.get("properties", {}) for ft in feats]
    return pts[:, 0], pts[:, 1], props


def _mascara_local(ds_mascara, lon, lat):
    epsg, tr = grade(lon, lat)
    return ler_raster(ds_mascara, epsg, tr, Resampling.nearest, np.uint32,
                      src_nodata=ds_mascara.nodata)


def gerar_locais(args, rng):
    lons, lats, props = carregar_centroides(args.dados / "amazon_basin_detections.geojson")
    locais = []
    with rasterio.open(args.dados / "amazon_basin_mining_scar_masks.tif") as ds:
        print(f"[máscara] CRS={ds.crs}, tamanho={ds.width}x{ds.height}, "
              f"dtype={ds.dtypes[0]}, nodata={ds.nodata}")
        for regiao, cfg in REGIOES.items():
            x0, y0, x1, y1 = cfg["bbox"]
            dentro = (lons >= x0) & (lons <= x1) & (lats >= y0) & (lats <= y1)
            plon, plat = lons[dentro], lats[dentro]
            pprops = [props[k] for k in np.flatnonzero(dentro)]
            print(f"[{regiao}] {dentro.sum()} detecções dentro da caixa")
            if dentro.sum() == 0:
                print(f"   AVISO: nenhuma detecção em {regiao}; ajuste a caixa.")
                continue
            aceitos = {"positivo": [], "negativo_facil": [], "negativo_dificil": []}

            def separado(tipo, lon, lat):
                return all(dist_m(lon, lat, np.array([a]), np.array([b]))[0]
                           > SEPARACAO_M for a, b, _ in aceitos[tipo])

            # positivos: perto de detecções, com deslocamento aleatório
            for i in rng.permutation(len(plon)):
                if len(aceitos["positivo"]) >= args.n:
                    break
                lon, lat = desloca(plon[i], plat[i], *rng.uniform(-700, 700, 2))
                if not separado("positivo", lon, lat):
                    continue
                m = _mascara_local(ds, lon, lat)
                if (m > 0).sum() >= MIN_PX_GARIMPO:
                    aceitos["positivo"].append((lon, lat, pprops[i]))

            # negativos: máscara vazia; fáceis (longe) e difíceis (2-5 km)
            tentativas = 0
            while (min(len(aceitos["negativo_facil"]), len(aceitos["negativo_dificil"]))
                   < args.n and tentativas < 60 * args.n):
                tentativas += 1
                if len(aceitos["negativo_facil"]) < args.n and tentativas % 2:
                    lon, lat = rng.uniform(x0, x1), rng.uniform(y0, y1)
                    if dist_m(lon, lat, lons, lats).min() < 5000:
                        continue
                    tipo = "negativo_facil"
                elif len(aceitos["negativo_dificil"]) < args.n:
                    j = rng.integers(len(plon))
                    ang, d = rng.uniform(0, 2 * np.pi), rng.uniform(2000, 5000)
                    lon, lat = desloca(plon[j], plat[j], d * np.cos(ang), d * np.sin(ang))
                    if not (x0 <= lon <= x1 and y0 <= lat <= y1):
                        continue
                    tipo = "negativo_dificil"
                else:
                    continue
                if not separado(tipo, lon, lat):
                    continue
                if (_mascara_local(ds, lon, lat) > 0).any():
                    continue
                aceitos[tipo].append((lon, lat, {}))

            for tipo, pts in aceitos.items():
                print(f"   {tipo}: {len(pts)} locais")
                for k, (lon, lat, pr) in enumerate(pts):
                    locais.append(dict(id=f"{regiao}_{tipo}_{k:03d}", regiao=regiao,
                                       tipo=tipo, lon=round(float(lon), 6),
                                       lat=round(float(lat), 6),
                                       onset_year=pr.get("onset_year", ""),
                                       confidence=pr.get("confidence", ""),
                                       status=pr.get("status", "")))
    return locais


# ----------------------------------------------------------------------------
# Passo 2: download do recorte Sentinel-2
# ----------------------------------------------------------------------------
def _escala_offset(item, chave):
    """Escala e offset de refletância declarados no STAC (muda após 2022-01-25)."""
    rb = item.assets[chave].extra_fields.get("raster:bands", [{}])[0]
    return rb.get("scale", 1e-4), rb.get("offset", 0.0)


def baixar_recorte(loc, ano, args):
    arq = args.saida / f"{loc['id']}_{ano}.npz"
    if arq.exists():
        return loc["id"], ano, "existe"
    from pystac_client import Client   # import tardio: só quem baixa precisa

    ini, fim = REGIOES[loc["regiao"]]["janela"](ano)
    catalogo = Client.open(STAC_URL)
    busca = catalogo.search(
        collections=[COLECAO],
        intersects={"type": "Point", "coordinates": [loc["lon"], loc["lat"]]},
        datetime=f"{ini}/{fim}", query={"eo:cloud_cover": {"lt": 50}}, max_items=60)
    itens = sorted(busca.items(), key=lambda it: it.properties.get("eo:cloud_cover", 100))
    if not itens:
        return loc["id"], ano, "sem cena no período"

    epsg, tr = grade(loc["lon"], loc["lat"])
    motivo = "todas as cenas com nuvem"
    with rasterio.Env(**GDAL_OPCOES):
        for it in itens[:args.tentativas]:
            try:
                with rasterio.open(it.assets["scl"].href) as s:
                    scl = ler_raster(s, epsg, tr, Resampling.nearest, np.uint8)
                sem_dado = (scl == 0).mean()
                nuvem = np.isin(scl, (3, 8, 9, 10)).mean()
                if sem_dado > SEM_DADO_MAX or nuvem > NUVEM_MAX:
                    motivo = f"nuvem {nuvem:.0%} / sem dado {sem_dado:.0%}"
                    continue
                # Guarda o número digital (DN) BRUTO, sem escala/offset: a primeira
                # versão aplicava o offset de -0,1 declarado no STAC e zerava a
                # floresta (offset já aplicado pelo Earth Search). A conversão
                # para refletância é feita no treino, com os valores do `meta`.
                bandas, escalas = [], []
                for chave, _ in BANDAS:
                    escalas.append(_escala_offset(it, chave))
                    with rasterio.open(it.assets[chave].href) as s:
                        dn = ler_raster(s, epsg, tr, Resampling.bilinear,
                                        np.float32, src_nodata=0, dst_nodata=0)
                    bandas.append(np.clip(np.round(dn), 0, 65535).astype(np.uint16))
                with rasterio.open(args.dados / "amazon_basin_mining_scar_masks.tif") as m:
                    mascara = ler_raster(m, epsg, tr, Resampling.nearest,
                                         np.uint32, src_nodata=m.nodata)
                meta = dict(loc, ano=ano, cena=it.id,
                            data=it.properties.get("datetime", "")[:10],
                            nuvem_cena=it.properties.get("eo:cloud_cover"),
                            nuvem_recorte=round(float(nuvem), 4),
                            px_garimpo_qualquer_ano=int((mascara > 0).sum()),
                            epsg=epsg, bandas=[b for _, b in BANDAS],
                            escala_offset=escalas,
                            boa_offset_aplicado=it.properties.get("earthsearch:boa_offset_applied"),
                            baseline=it.properties.get("s2:processing_baseline"))
                np.savez_compressed(arq, imagem=np.stack(bandas), scl=scl,
                                    mascara=mascara, meta=np.array(json.dumps(meta)))
                return loc["id"], ano, "ok"
            except Exception as e:                      # rede instável, cena corrompida...
                motivo = f"erro: {type(e).__name__}: {e}"
                continue
    return loc["id"], ano, f"falhou ({motivo})"


# ----------------------------------------------------------------------------
# Passo 3: metadados e prévia
# ----------------------------------------------------------------------------
def escrever_metadados(args):
    linhas = []
    for f in sorted(args.saida.glob("*.npz")):
        with np.load(f) as z:
            linhas.append(json.loads(str(z["meta"])))
    if not linhas:
        return
    campos = ["id", "regiao", "tipo", "lon", "lat", "ano", "cena", "data",
              "onset_year", "confidence", "status", "nuvem_cena", "nuvem_recorte",
              "px_garimpo_qualquer_ano", "epsg"]
    with open(args.base / "metadados.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)
    print(f"[metadados] {len(linhas)} recortes em metadados.csv")


def previa(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arqs = sorted(args.saida.glob("*_2024.npz"))
    if not arqs:
        sys.exit("Nenhum recorte de 2024 encontrado em recortes/.")
    passo = max(1, len(arqs) // 12)
    arqs = arqs[::passo][:12]
    fig, eixos = plt.subplots(3, 4, figsize=(14, 10.5))
    print("[estatísticas] mediana do DN bruto: B04(verm) B08(NIR) B12(SWIR2) | baseline | offset_aplicado | escala/offset STAC")
    for ax, f in zip(eixos.ravel(), arqs):
        with np.load(f) as z:
            img = z["imagem"][[2, 1, 0]].astype(np.float32).transpose(1, 2, 0)
            valido = z["scl"] != 0
            msk = z["mascara"] > 0
            meta = json.loads(str(z["meta"]))
            med = np.median(z["imagem"][:, valido], axis=1) if valido.any() else [0] * 6
        print(f"   {meta['regiao']:9s} {meta['tipo']:17s} {med[2]:6.0f} {med[3]:6.0f} {med[5]:6.0f}"
              f" | {meta.get('baseline')} | {meta.get('boa_offset_aplicado')}"
              f" | {meta.get('escala_offset', [None])[0]}")
        # contraste automático: percentis 2-98 sobre os pixels válidos
        lo, hi = np.percentile(img[valido], (2, 98)) if valido.any() else (0, 1)
        img = np.clip((img - lo) / max(hi - lo, 1.0), 0, 1) ** 0.8
        ax.imshow(img)
        ax.contour(msk, levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"{meta['regiao']} | {meta['tipo']}\n{meta['data']}", fontsize=8)
        ax.axis("off")
    for ax in eixos.ravel()[len(arqs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.base / "previa.png", dpi=130)
    print("[prévia] previa.png gerado (contorno vermelho = máscara de garimpo)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path("."), help="pasta do projeto4")
    ap.add_argument("--n", type=int, default=60,
                    help="locais por classe e por região (use 3 para testar)")
    ap.add_argument("--threads", type=int, default=4, help="downloads em paralelo")
    ap.add_argument("--tentativas", type=int, default=4,
                    help="quantas cenas candidatas tentar por recorte")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--previa", action="store_true", help="só gera previa.png")
    args = ap.parse_args()
    args.dados = args.base / "dados"
    args.saida = args.base / "recortes"
    args.saida.mkdir(parents=True, exist_ok=True)

    if args.previa:
        previa(args)
        return

    for nome in ("amazon_basin_mining_scar_masks.tif", "amazon_basin_detections.geojson"):
        if not (args.dados / nome).exists():
            sys.exit(f"Falta {args.dados / nome} (veja os links de download).")

    # locais.csv fixa os locais: rodar de novo reaproveita os mesmos
    arq_locais = args.base / "locais.csv"
    if arq_locais.exists():
        with open(arq_locais, encoding="utf-8") as f:
            locais = [dict(r, lon=float(r["lon"]), lat=float(r["lat"]))
                      for r in csv.DictReader(f)]
        print(f"[locais] {len(locais)} locais lidos de locais.csv")
    else:
        locais = gerar_locais(args, np.random.default_rng(args.seed))
        with open(arq_locais, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "regiao", "tipo", "lon", "lat",
                                                "onset_year", "confidence", "status"])
            w.writeheader()
            w.writerows(locais)
        print(f"[locais] {len(locais)} locais gravados em locais.csv")

    tarefas = [(loc, ano) for loc in locais for ano in ANOS]
    print(f"[download] {len(tarefas)} recortes ({len(locais)} locais x {len(ANOS)} anos), "
          f"{args.threads} em paralelo")
    t0, ok, falhas = time.time(), 0, []
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = [ex.submit(baixar_recorte, loc, ano, args) for loc, ano in tarefas]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                id_, ano, st = fu.result()
            except Exception as e:
                id_, ano, st = "?", 0, f"falhou ({type(e).__name__}: {e})"
            if st in ("ok", "existe"):
                ok += 1
            else:
                falhas.append((id_, ano, st))
            if i % 10 == 0 or i == len(tarefas):
                print(f"   {i}/{len(tarefas)}  ok={ok}  falhas={len(falhas)}  "
                      f"{time.time() - t0:.0f}s")
    for id_, ano, st in falhas[:30]:
        print(f"   FALHA {id_} {ano}: {st}")
    escrever_metadados(args)
    print("Concluído. Rode de novo para tentar as falhas; depois: --previa")


if __name__ == "__main__":
    main()
