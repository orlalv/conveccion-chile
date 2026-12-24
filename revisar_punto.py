"""Revisión de un punto con GOES-19 a resolución completa (sin la grilla del visor).

Bandas: 13 (IR limpio, tope), 7 (3,9 µm), 13−7 (nube baja/niebla de noche), 8, 9 y 10 (vapor de agua alto, medio y bajo).
Además baja el radiosondeo indicado (Universidad de Wyoming) en texto.
Uso: python revisar_punto.py NOMBRE LAT LON INICIO FIN [paso_min=10] [paso_vapor_min=30] [sondeo=85442]
     INICIO/FIN en AAAA-MM-DDTHH:MM (UTC). Deja todo en revision/.
"""
import io
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from PIL import Image, ImageDraw

import procesar as P

OUT = "revision"
R = 6371.0


def leer(contenido, lat, lon):
    import netCDF4
    ds = netCDF4.Dataset("x.nc", memory=contenido)
    pr = ds.variables["goes_imager_projection"]
    geo = P.Geo(pr.perspective_point_height + pr.semi_major_axis, pr.semi_major_axis, pr.semi_minor_axis,
                pr.longitude_of_projection_origin)
    xs = ds.variables["x"][:].astype("f8"); ys = ds.variables["y"][:].astype("f8")
    sx, sy = geo.scan(lat, lon)
    ix = np.rint((sx - xs[0]) / (xs[1] - xs[0])); iy = np.rint((sy - ys[0]) / (ys[1] - ys[0]))
    i0, i1 = int(np.nanmin(ix)), int(np.nanmax(ix)) + 1; j0, j1 = int(np.nanmin(iy)), int(np.nanmax(iy)) + 1
    v = np.ma.filled(ds.variables["CMI"][j0:j1, i0:i1].astype("f4"), np.nan)
    ds.close()
    return v[(iy - j0).astype(int), (ix - i0).astype(int)] - 273.15


def archivo(banda, t0):
    lista = P.archivos("ABI-L2-CMIPF", f"M6C{banda:02d}_G19", t0 - timedelta(minutes=6), t0 + timedelta(minutes=6))
    if not lista:
        return None, None
    t, k = min(lista, key=lambda x: abs((x[0] - t0).total_seconds()))
    return t, k


def color(T, vmin, vmax, inv=True):
    x = np.clip((T - vmin) / (vmax - vmin), 0, 1)
    if inv:
        x = 1 - x
    g = (x * 255).astype("u1")
    return np.stack([g, g, g], -1)


def main():
    nom, plat, plon = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    ini = datetime.strptime(sys.argv[4], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    fin = datetime.strptime(sys.argv[5], "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
    paso = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    paso_v = int(sys.argv[7]) if len(sys.argv) > 7 else 30
    sondeo = sys.argv[8] if len(sys.argv) > 8 else "85442"
    os.makedirs(OUT, exist_ok=True)
    # grilla de 0,01° (~1 km) de ±0,9° alrededor del punto
    la = np.arange(plat + 0.9, plat - 0.9, -0.01); lo = np.arange(plon - 1.0, plon + 1.0, 0.01)
    LO, LA = np.meshgrid(lo, la)
    d = 2 * R * np.arcsin(np.sqrt(np.sin(np.radians(LA - plat) / 2) ** 2 +
                                  np.cos(np.radians(plat)) * np.cos(np.radians(LA)) * np.sin(np.radians(LO - plon) / 2) ** 2))
    fi, co = int(np.argmin(np.abs(la - plat))), int(np.argmin(np.abs(lo - plon)))
    filas = []
    t = ini
    while t <= fin:
        fila = {"t": t.strftime("%H:%M")}
        bandas = [13, 7] + ([8, 9, 10] if ((t - ini).total_seconds() / 60) % paso_v == 0 else [])
        campos = {}
        for b in bandas:
            tt, k = archivo(b, t)
            if not k:
                continue
            try:
                campos[b] = leer(P.bajar(k), LA, LO)
            except Exception as ex:
                print("aviso", b, t, ex); continue
        for b, T in campos.items():
            fila[f"b{b}_punto"] = round(float(T[fi, co]), 1)
            for rk in (5, 15, 30):
                fila[f"b{b}_min{rk}"] = round(float(np.nanmin(T[d <= rk])), 1)
            fila[f"b{b}_med30"] = round(float(np.nanmedian(T[d <= 30])), 1)
        if 13 in campos and 7 in campos:
            D = campos[13] - campos[7]
            fila["d13_7_punto"] = round(float(D[fi, co]), 1)
            fila["d13_7_med15"] = round(float(np.nanmedian(D[d <= 15])), 1)
        filas.append(fila)
        print(fila, flush=True)
        # imágenes: 13 | 13−7 | (vapor 8 y 10 si hay)
        paneles = []
        if 13 in campos:
            paneles.append(("Banda 13 (tope, °C)", color(campos[13], -30, 25)))
        if 13 in campos and 7 in campos:
            x = np.clip((campos[13] - campos[7] + 6) / 12, 0, 1)    # nube baja de noche: 13−7 positivo (más claro)
            g = (x * 255).astype("u1"); paneles.append(("13 − 7 (claro = nube baja/niebla)", np.stack([g, g, g], -1)))
        for b, (vmin, vmax) in ((8, (-60, -20)), (10, (-40, 0))):
            if b in campos:
                paneles.append((f"Banda {b} (vapor, °C)", color(campos[b], vmin, vmax)))
        if paneles:
            k = 3
            ims = []
            for tit, a in paneles:
                im = Image.fromarray(a).resize((a.shape[1] * k, a.shape[0] * k), Image.NEAREST)
                dr = ImageDraw.Draw(im)
                X, Y = co * k, fi * k
                for rk in (5, 15, 30):
                    rr = rk / 111.0 / 0.01 * k
                    dr.ellipse([X - rr / math.cos(math.radians(plat)), Y - rr, X + rr / math.cos(math.radians(plat)), Y + rr],
                               outline=(255, 220, 0), width=2)
                dr.text((8, 8), f"{tit} · {t:%Y-%m-%d %H:%M} UTC", fill=(255, 80, 80))
                dr.text((X + 8, Y - 8), nom, fill=(255, 220, 0))
                ims.append(im)
            W = sum(i.width for i in ims); H = max(i.height for i in ims)
            lam = Image.new("RGB", (W, H)); x = 0
            for i in ims:
                lam.paste(i, (x, 0)); x += i.width
            lam.save(os.path.join(OUT, f"p_{t:%H%M}.png"))
        t += timedelta(minutes=paso)
    json.dump(filas, open(os.path.join(OUT, "tabla.json"), "w"), ensure_ascii=False, indent=1)
    # radiosondeo (00 y 12 UTC del día de inicio y 00 del siguiente)
    for st in (ini.replace(hour=0, minute=0), ini.replace(hour=12, minute=0), ini.replace(hour=0, minute=0) + timedelta(days=1),
               ini.replace(hour=0, minute=0) - timedelta(hours=12)):
        for url in (f"https://weather.uwyo.edu/wsgi/sounding?datetime={st:%Y-%m-%d %H}:00:00&id={sondeo}&type=TEXT:LIST",
                    f"https://weather.uwyo.edu/cgi-bin/sounding?region=samer&TYPE=TEXT%3ALIST&YEAR={st:%Y}&MONTH={st:%m}"
                    f"&FROM={st:%d%H}&TO={st:%d%H}&STNM={sondeo}"):
            try:
                r = requests.get(url, headers=P.UA, timeout=60)
                txt = r.text
                if r.ok and ("PRES" in txt or "pressure" in txt.lower()):
                    open(os.path.join(OUT, f"sondeo_{sondeo}_{st:%d%H}.html"), "w").write(txt)
                    print("sondeo ok", st, url); break
                print("sondeo sin datos", r.status_code, url)
            except Exception as ex:
                print("sondeo falló", url, ex)


if __name__ == "__main__":
    main()
