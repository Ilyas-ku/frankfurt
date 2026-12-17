"""Monthly cloud-free median composites of Sentinel-2 L2A true colour (TCI) over Germany.

For every year-month: search scenes, mask clouds with SCL, reproject to a 500 m
EPSG:3035 grid, take per-pixel median of clear observations. Saves one npz per month.
"""
import os, sys, time, json, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from pystac_client import Client
import planetary_computer as pcm

warnings.filterwarnings("ignore")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "months")
os.makedirs(OUT, exist_ok=True)

RES = 500.0
X0, Y1 = 4030000.0, 3552000.0
NX, NY = int((4674000 - X0) / RES), int((Y1 - 2684000) / RES)
DST_T = from_origin(X0, Y1, RES, RES)
CLEAR = np.array([4, 5, 6])  # vegetation, bare soil, water (snow excluded: sen2cor confuses it with cloud)
KMAX = 48
BBOX = [5.87, 47.27, 15.04, 55.06]
ES_FROM = "9999"  # months >= this use Earth Search (AWS), earlier: Planetary Computer


def de_mask():
    d = gpd.read_file(os.path.join(W, "nuts3.geojson"))
    d = d[(d.CNTR_CODE == "DE") & (d.NUTS_ID != "DEZZZ")].reset_index(drop=True)
    ids = rasterize(((g, i + 1) for i, g in enumerate(d.geometry)), out_shape=(NY, NX),
                    transform=DST_T, dtype="int16", all_touched=False)
    return d, ids


def search(month):
    y, m = map(int, month.split("-"))
    if month >= ES_FROM:
        cl = Client.open("https://earth-search.aws.element84.com/v1")
        col, src = "sentinel-2-l2a", "es"
    else:
        cl = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
        col, src = "sentinel-2-l2a", "pc"
    for attempt in range(5):
        try:
            its = list(cl.search(collections=[col], bbox=BBOX, datetime=month,
                                 query={"eo:cloud_cover": {"lt": 90}}, limit=500).items())
            break
        except Exception as e:
            print("search retry", month, e, flush=True); time.sleep(10)
    else:
        raise RuntimeError("search failed " + month)
    if src == "es":  # deduplicate reprocessed items: keep highest processing index
        best = {}
        for it in its:
            sat, tile, date, n, _ = it.id.split("_")
            k = (sat, tile, date)
            if k not in best or int(n) > int(best[k].id.split("_")[3]):
                best[k] = it
        its = list(best.values())
    return its, src


def read_scene(it, src, sign):
    try:
        if src == "es":
            v, s = it.assets["visual"].href, it.assets["scl"].href
        else:
            v, s = sign(it.assets["visual"].href), sign(it.assets["SCL"].href)
        with rasterio.open(v) as d:
            rgb = d.read(out_shape=(3, 686, 686), resampling=Resampling.average)
            crs = d.crs
            t = d.transform * d.transform.scale(d.width / 686, d.height / 686)
        with rasterio.open(s) as d:
            if src == "es":  # overviews built with nearest
                scl = d.read(1, out_shape=(686, 686), resampling=Resampling.nearest)
            else:  # PC overviews are averaged -> read full and decimate
                scl = d.read(1)[4::8, 4::8]
        ok = np.isin(scl, CLEAR) & (rgb.max(0) > 0)
        if ok.sum() < 50:
            return None
        src_arr = rgb.astype("float32")
        src_arr[:, ~ok] = np.nan
        dst = np.full((3, NY, NX), np.nan, "float32")
        reproject(src_arr, dst, src_transform=t, src_crs=crs, dst_transform=DST_T,
                  dst_crs="EPSG:3035", src_nodata=np.nan, dst_nodata=np.nan,
                  resampling=Resampling.average)
        good = np.isfinite(dst[0])
        if not good.any():
            return None
        yy, xx = np.nonzero(good)
        return yy, xx, np.clip(np.round(dst[:, yy, xx]), 0, 255).astype("uint8")
    except Exception as e:
        print("  fail", it.id, repr(e)[:120], flush=True)
        return None


def do_month(month, demask):
    fn = os.path.join(OUT, f"{month}.npz")
    if os.path.exists(fn):
        return
    t0 = time.time()
    its, src = search(month)
    sign = pcm.sign if src == "pc" else None
    obs = np.zeros((KMAX, 3, NY, NX), "uint8")
    cnt = np.zeros((NY, NX), "int16")
    nscene = 0
    with ThreadPoolExecutor(24 if src == "es" else 16) as ex:
        for r in ex.map(lambda it: read_scene(it, src, sign), its):
            if r is None:
                continue
            nscene += 1
            yy, xx, v = r
            k = cnt[yy, xx]
            sel = k < KMAX
            yy, xx, k, v = yy[sel], xx[sel], k[sel], v[:, sel]
            for c in range(3):
                obs[k, c, yy, xx] = v[c]
            cnt[yy, xx] += 1
    cnt = np.minimum(cnt, KMAX)
    # per-pixel median of valid observations
    med = np.full((3, NY, NX), np.nan, "float32")
    has = cnt > 0
    idx = np.arange(KMAX)[:, None]
    c_has = cnt[has]
    for c in range(3):
        a = obs[:, c][:, has].astype("int16")
        a[idx >= c_has[None, :]] = 999
        a.sort(axis=0)
        lo = np.take_along_axis(a, ((c_has - 1) // 2)[None, :], 0)[0]
        hi = np.take_along_axis(a, (c_has // 2)[None, :], 0)[0]
        med[c][has] = (lo + hi) / 2.0
    med[:, ~demask] = np.nan
    cnt[~demask] = 0
    np.savez_compressed(fn, med=np.nan_to_num(med, nan=-1).astype("int16"), cnt=cnt,
                        meta=json.dumps({"src": src, "items": len(its), "used": nscene}))
    cov = (cnt[demask] > 0).mean()
    print(f"{month} src={src} items={len(its)} used={nscene} coverage={cov:.3f} "
          f"{time.time()-t0:.0f}s", flush=True)


def months(a, b):
    y, m = map(int, a.split("-"))
    out = []
    while f"{y}-{m:02d}" <= b:
        out.append(f"{y}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


if __name__ == "__main__":
    d, ids = de_mask()
    demask = ids > 0
    ms = months(sys.argv[1], sys.argv[2])
    for mo in ms:
        try:
            do_month(mo, demask)
        except Exception as e:
            print("MONTH FAILED", mo, repr(e), flush=True)
