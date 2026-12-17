"""Aggregate monthly composites to districts / country and render outputs."""
import os, glob, json, sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import de_mask, OUT, NX, NY

OUTDIR = sys.argv[1]
os.makedirs(OUTDIR, exist_ok=True)
BG, INK, MUTED = "#FBF8EF", "#3b2a1e", "#8a7f72"
plt.rcParams["font.family"] = "Liberation Serif"
MON_RU = ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль", "Август",
          "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"]
MON_SHORT = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен", "Окт", "Ноя", "Дек"]
MIN_COV_DISTRICT = 0.25   # min share of district pixels with clear data
MIN_COV_COUNTRY = 0.30    # min share of Germany with clear data for a year-month cell

d, ids = de_mask()
demask = ids > 0
ndist = len(d)
flat_ids = ids[demask] - 1
dist_npix = np.bincount(flat_ids, minlength=ndist)

files = sorted(glob.glob(os.path.join(OUT, "*.npz")))
months = [os.path.basename(f)[:7] for f in files]


def hexc(rgb):
    if rgb is None or not np.all(np.isfinite(rgb)):
        return ""
    r, g, b = [int(round(float(x))) for x in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def district_means(med):  # med: (3, Npx) for German pixels, NaN where missing
    ok = np.isfinite(med[0])
    n = np.bincount(flat_ids[ok], minlength=ndist)
    out = np.full((ndist, 3), np.nan)
    for c in range(3):
        s = np.bincount(flat_ids[ok], weights=med[c][ok], minlength=ndist)
        out[:, c] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    cov = n / dist_npix
    out[cov < MIN_COV_DISTRICT] = np.nan
    return out, cov


# ---------- per year-month ----------
nat_rows, dist_rows, meta_rows = [], [], []
per_month_px = {m: [] for m in range(1, 13)}
for f, ym in zip(files, months):
    z = np.load(f)
    med = z["med"].astype("float32")
    med[med < 0] = np.nan
    meta = json.loads(str(z["meta"]))
    px = med[:, demask]
    per_month_px[int(ym[5:])].append(px)
    ok = np.isfinite(px[0])
    cov = ok.mean()
    nat = px[:, ok].mean(1) if ok.any() else np.full(3, np.nan)
    nat_rows.append(dict(year=int(ym[:4]), month=int(ym[5:]), hex=hexc(nat), R=nat[0], G=nat[1], B=nat[2],
                         coverage=round(float(cov), 3), scenes_used=meta["used"], source=meta["src"]))
    dm, dcov = district_means(px)
    for i in range(ndist):
        dist_rows.append(dict(NUTS_ID=d.NUTS_ID[i], name=d.NAME_LATN[i], year_month=ym,
                              hex=hexc(dm[i]), coverage=round(float(dcov[i]), 3)))

nat = pd.DataFrame(nat_rows)
nat.to_csv(os.path.join(OUTDIR, "germany_year_month_colors.csv"), index=False)
pd.DataFrame(dist_rows).to_csv(os.path.join(OUTDIR, "districts_year_month_colors.csv"), index=False)

# ---------- climatology per calendar month ----------
clim_px, clim_dist = {}, {}
for m in range(1, 13):
    st = np.stack(per_month_px[m])  # (years, 3, Npx)
    clim_px[m] = np.nanmedian(st, axis=0)
    clim_dist[m], _ = district_means(clim_px[m])
allpx = np.nanmedian(np.stack([clim_px[m] for m in range(1, 13)]), axis=0)
annual_dist, _ = district_means(allpx)

clim_nat = {m: np.nanmean(clim_px[m], axis=1) for m in range(1, 13)}
rows = []
for i in range(ndist):
    r = dict(NUTS_ID=d.NUTS_ID[i], name=d.NAME_LATN[i])
    for m in range(1, 13):
        r[MON_SHORT[m - 1]] = hexc(clim_dist[m][i])
    r["Год"] = hexc(annual_dist[i])
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(OUTDIR, "districts_monthly_climatology.csv"), index=False)

# ---------- maps ----------
states = gpd.read_file(os.path.join(os.path.dirname(OUT), "nuts0.geojson"))
states = states[states.CNTR_CODE == "DE"]
y0, y1 = int(nat.year.min()), int(nat.year.max())


def draw(ax, cols, lw=0.15):
    has = np.array([bool(c) for c in cols])
    if has.any():
        fc = [c for c in cols if c]
        d[has].plot(ax=ax, color=fc, edgecolor=fc, linewidth=0.3)
    if (~has).any():
        d[~has].plot(ax=ax, facecolor=BG, edgecolor="#bdb5a3", hatch="////", linewidth=0.3)
    states.boundary.plot(ax=ax, color=(1, 1, 1, 0.35), linewidth=lw * 2.5)
    ax.set_axis_off(); ax.set_aspect("equal")


# big single map: annual average
fig, ax = plt.subplots(figsize=(8, 10.5), facecolor=BG)
draw(ax, [hexc(c) for c in annual_dist], lw=0.3)
fig.text(0.5, 0.955, "Средний цвет Германии", ha="center", fontsize=30, color=INK)
fig.text(0.5, 0.92, "по спутниковым снимкам Sentinel-2, районы (NUTS-3)", ha="center",
         fontsize=15, style="italic", color=INK)
fig.text(0.5, 0.893, f"медиана всех месяцев {y0}–{y1}, без облаков и снега", ha="center", fontsize=14,
         style="italic", color=MUTED)
fig.text(0.97, 0.02, "данные: Copernicus Sentinel-2 L2A via Microsoft Planetary Computer\n"
         "границы: Eurostat GISCO NUTS 2021", ha="right", fontsize=8.5, style="italic", color=MUTED)
plt.subplots_adjust(top=0.88, bottom=0.05, left=0.03, right=0.97)
fig.savefig(os.path.join(OUTDIR, "germany_average_color_annual.png"), dpi=160, facecolor=BG)
plt.close(fig)

# 12 months small multiples
fig, axs = plt.subplots(3, 4, figsize=(16, 15.5), facecolor=BG)
for m in range(1, 13):
    ax = axs[(m - 1) // 4, (m - 1) % 4]
    draw(ax, [hexc(c) for c in clim_dist[m]])
    ax.set_title(MON_RU[m - 1], fontsize=19, color=INK, pad=4)
    sw = ax.inset_axes([0.0, 0.0, 0.16, 0.07])
    sw.add_patch(Rectangle((0, 0), 1, 1, color=hexc(clim_nat[m]))); sw.set_axis_off()
    ax.text(0.18, 0.035, hexc(clim_nat[m]), transform=ax.transAxes, fontsize=10, color=MUTED,
            va="center", family="Liberation Mono")
fig.text(0.5, 0.965, "Средние цвета Германии по месяцам", ha="center", fontsize=34, color=INK)
fig.text(0.5, 0.94, f"Sentinel-2, без облаков и снега, медиана по {y0}–{y1}; квадрат — средний цвет всей страны",
         ha="center", fontsize=15, style="italic", color=MUTED)
fig.text(0.98, 0.008, "данные: Copernicus Sentinel-2 L2A via Microsoft Planetary Computer · границы: Eurostat GISCO",
         ha="right", fontsize=9, style="italic", color=MUTED)
plt.subplots_adjust(top=0.92, bottom=0.02, left=0.01, right=0.99, hspace=0.06, wspace=0.02)
fig.savefig(os.path.join(OUTDIR, "germany_average_color_by_month.png"), dpi=130, facecolor=BG)
plt.close(fig)

# ---------- table: years x months ----------
years = sorted(nat.year.unique())
fig_h = 1.6 + 0.62 * (len(years) + 1)
fig, ax = plt.subplots(figsize=(15, fig_h), facecolor=BG)
ax.set_xlim(0, 13.2); ax.set_ylim(len(years) + 1.4, -1.2); ax.set_axis_off()
for j in range(12):
    ax.text(j + 1.7, -0.25, MON_SHORT[j], ha="center", va="center", fontsize=14, color=INK)


def cell(x, y, row, faded):
    col = row["hex"]
    if not col:
        ax.add_patch(Rectangle((x + 0.05, y + 0.05), 0.9, 0.9, fill=False, ec="#cfc8b8", lw=0.8, ls=":"))
        ax.text(x + 0.5, y + 0.5, "нет\nданных", ha="center", va="center", fontsize=7.5, color=MUTED)
        return
    ax.add_patch(Rectangle((x + 0.05, y + 0.05), 0.9, 0.9, color=col, alpha=0.45 if faded else 1))
    lum = 0.299 * row["R"] + 0.587 * row["G"] + 0.114 * row["B"]
    ax.text(x + 0.5, y + 0.5, col, ha="center", va="center", fontsize=8.3, family="Liberation Mono",
            color="white" if lum < 120 else INK)


for i, yv in enumerate(years):
    ax.text(0.95, i + 0.5, str(yv), ha="right", va="center", fontsize=14, color=INK)
    for j in range(12):
        r = nat[(nat.year == yv) & (nat.month == j + 1)]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        rr = dict(r)
        if r.coverage < MIN_COV_COUNTRY:
            rr["hex"] = ""
        cell(j + 1.2, i, rr, False)
i = len(years) + 0.25
ax.text(0.95, i + 0.5, "Медиана\nвсех лет", ha="right", va="center", fontsize=11.5, color=INK)
for j in range(12):
    c = clim_nat[j + 1]
    cell(j + 1.2, i, dict(hex=hexc(c), R=c[0], G=c[1], B=c[2]), False)
fig.text(0.5, 1 - 0.55 / fig_h, "Средний цвет Германии по месяцам и годам", ha="center", fontsize=24, color=INK)
fig.text(0.5, 1 - 0.95 / fig_h, "Sentinel-2 L2A true colour, без облаков и снега (маска SCL), среднее по площади страны",
         ha="center", fontsize=12, style="italic", color=MUTED)
plt.subplots_adjust(top=1 - 1.15 / fig_h, bottom=0.01, left=0.01, right=0.99)
fig.savefig(os.path.join(OUTDIR, "germany_color_table_years_x_months.png"), dpi=140, facecolor=BG)
plt.close(fig)

# wide hex table csv + xlsx
wide = nat.copy()
wide.loc[wide.coverage < MIN_COV_COUNTRY, "hex"] = ""
wide = wide.pivot(index="year", columns="month", values="hex").reindex(columns=range(1, 13))
wide.columns = MON_SHORT
wide.loc["Медиана всех лет"] = [hexc(clim_nat[m]) for m in range(1, 13)]
wide.to_csv(os.path.join(OUTDIR, "germany_color_table_years_x_months.csv"))
print(wide.to_string())
print(nat[["year", "month", "coverage", "scenes_used", "source"]].to_string())
