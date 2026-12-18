"""Static maps: air quality 2025 (HLNUG) and PKS 2025 crime mentions by Stadtteil."""
import json, csv, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from shapely.geometry import shape, Point
from shapely.ops import transform as shp_tr
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = lambda *p: os.path.join(ROOT, 'data', *p)
tr = Transformer.from_crs(4326, 25832, always_xy=True).transform
INK, MUTED, EDGE, BASE = '#1f1f1f', '#5c5c5c', '#ffffff', '#e8e8e8'
HALO = [pe.withStroke(linewidth=3, foreground='white')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})

stt = {f['properties']['STT_NAME']: shp_tr(tr, shape(f['geometry']))
       for f in json.load(open(D('boundaries', 'stadtteile.geojson')))['features']}
main = [shp_tr(tr, shape(f['geometry'])) for f in json.load(open(D('boundaries', 'main_river.geojson')))['features']]

def draw_poly(ax, g, fc, ec=EDGE, lw=0.8, z=1):
    for p in getattr(g, 'geoms', [g]):
        if p.geom_type != 'Polygon': continue
        x, y = p.exterior.xy
        ax.fill(x, y, fc=fc, ec=ec, lw=lw, zorder=z)

def base(title, sub):
    fig, ax = plt.subplots(figsize=(9, 8.6))
    for g in stt.values(): draw_poly(ax, g, BASE)
    for g in main:
        for p in getattr(g, 'geoms', [g]):
            if p.geom_type == 'Polygon':
                x, y = p.exterior.xy; ax.fill(x, y, fc='#cfd8e3', ec='none', zorder=2)
            elif 'LineString' in p.geom_type:
                x, y = p.xy; ax.plot(x, y, c='#cfd8e3', lw=2, zorder=2)
    ax.set_aspect('equal'); ax.axis('off')
    fig.text(0.04, 0.965, title, fontsize=14, weight='bold', color=INK)
    fig.text(0.04, 0.935, sub, fontsize=9.5, color=MUTED, va='top')
    return fig, ax

def label(ax, x, y, t, dx=0, dy=0, ha='left', **k):
    ax.text(x + dx, y + dy, t, ha=ha, va='center', color=INK, path_effects=HALO, zorder=6, **k)

# ---------- Air quality ----------
BINS = [(20, '#84b9f3', '< 20'), (25, '#338ced', '20–25'), (30, '#1b64be', '25–30'), (99, '#0e3d7e', '≥ 30')]
col = lambda v: next(c for lim, c, _ in BINS if v < lim)
rows = list(csv.DictReader(open(D('environment', 'air_quality_stations_2025.csv'))))
fig, ax = base('Франкфурт: NO₂, среднее за 2025 год, µg/m³',
               'Источник: HLNUG, таблица предельных значений 2025. Сплошного покрытия нет — только точки измерения.\n'
               'Предел ЕС сейчас 40, с 2030 года 20 µg/m³; превышений 40 нет нигде. Станция Riederwald (15,9) без координат, на карте не показана.')
OFF = {'Frankfurt Am Erlenbruch I': (-150, 0), 'Frankfurt Am Erlenbruch II': (150, 0)}
LAB = {  # name -> (text, dx, dy, ha)
 'Frankfurt Hochstraße': ('Hochstraße', -350, 250, 'right'),
 'Frankfurt Battonnstraße': ('Battonnstraße', 300, 280, 'left'),
 'Frankfurt Mainkai': ('Mainkai', -300, -500, 'right'),
 'Frankfurt Friedberger Landstraße': ('Friedberger Landstr.', -300, 300, 'right'),
 'Frankfurt Am Erlenbruch I': ('Am Erlenbruch I / II', 0, 750, 'center'),
 'Frankfurt Ost': ('Ost', 300, -400, 'left'),
 'Frankfurt-Höchst': ('Höchst', -300, 250, 'right'),
 'Frankfurt Kasinostraße': ('Kasinostraße', 300, 250, 'left'),
 'Frankfurt-Schwanheim': ('Schwanheim', 300, -200, 'left'),
 'Frankfurt-Lerchesberg': ('Lerchesberg*', 300, 0, 'left'),
}
v_of = {r['station']: float(r['no2_jahresmittel_ugm3']) for r in rows}
for r in rows:
    if r['station'] == 'Frankfurt-Riederwald': continue  # no coordinates; listed in note
    v = v_of[r['station']]
    if r['lon']:
        x, y = tr(float(r['lon']), float(r['lat']))
        ox, oy = OFF.get(r['station'], (0, 0)); x += ox; y += oy; hollow = False
    else:
        p = stt[r['stadtteil']].representative_point(); x, y = p.x, p.y; hollow = True
    m = 's' if 'Passiv' in r['typ'] else 'o'
    ax.scatter(x, y, s=150, marker=m, c='white' if hollow else col(v), edgecolors=col(v) if hollow else 'white',
               linewidths=2.2 if hollow else 1.5, zorder=5)
    if r['station'] in LAB:
        t, dx, dy, ha = LAB[r['station']]
        val = '28,7 / 31,6' if 'Erlenbruch' in r['station'] else f'{v:.1f}'.replace('.', ',')
        label(ax, x - (OFF.get(r['station'], (0, 0))[0]), y, f'{t}\n{val}', dx, dy, ha, fontsize=8.5)
h = [Patch(fc=c, ec='none', label=l) for _, c, l in BINS]
h += [Line2D([], [], ls='', marker='o', mfc=MUTED, mec='white', ms=10, label='автоматическая станция (+ PM10, PM2,5)'),
      Line2D([], [], ls='', marker='s', mfc=MUTED, mec='white', ms=10, label='пробоотборник у дороги (только NO₂)'),
      Line2D([], [], ls='', marker='o', mfc='white', mec=MUTED, mew=2, ms=10, label='* координат нет, точка в центре района')]
ax.legend(handles=h, loc='lower left', frameon=False, fontsize=8.5, title='NO₂, µg/m³', title_fontsize=9)
fig.savefig(os.path.join(ROOT, 'maps', 'air_no2_2025.png'), dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------- PM2.5: official stations + citizen sensors ----------
PB = [(5, '#84b9f3', '< 5 (рекомендация ВОЗ)'), (7.5, '#338ced', '5–7,5'), (10, '#1b64be', '7,5–10'), (99, '#0e3d7e', '≥ 10 (предел ЕС с 2030)')]
pcol = lambda v: next(c for lim, c, _ in PB if v < lim)
fig, ax = base('Франкфурт: PM2,5, среднее за 2025 год, µg/m³',
               'Круги — официальные станции HLNUG (4). Треугольники — народные датчики Sensor.Community (19 из 28 прошли проверку).\n'
               'Рядом с официальными станциями народные датчики (SDS011) показали на 27–32% меньше (2 пары): сравнивать значения напрямую нельзя.')
cs = list(csv.DictReader(open(D('environment', 'pm_citizen_sensors_2025.csv'))))
for r in cs:
    if r['qualitaet'] != 'ok': continue
    x, y = tr(float(r['lon']), float(r['lat'])); v = float(r['pm25_mittel'])
    ax.scatter(x, y, s=70, marker='^', c=pcol(v), edgecolors='white', linewidths=1.2, zorder=5)
for r in rows:
    if not r['pm25_jahresmittel_ugm3']: continue
    x, y = tr(float(r['lon']), float(r['lat'])); v = float(r['pm25_jahresmittel_ugm3'])
    ax.scatter(x, y, s=190, marker='o', c=pcol(v), edgecolors='white', linewidths=1.8, zorder=6)
    nm = r['station'].replace('Frankfurt', '').strip(' -').replace('Friedberger Landstraße', 'Friedberger Landstr.')
    dx, ha = (-350, 'right') if 'Friedberger' in nm else (350, 'left')
    label(ax, x, y, nm + '\n' + f'{v:.1f}'.replace('.', ','), dx, 300, ha, fontsize=8.5, weight='bold')
h = [Patch(fc=c, ec='none', label=l) for _, c, l in PB]
h += [Line2D([], [], ls='', marker='o', mfc=MUTED, mec='white', ms=11, label='официальная станция HLNUG'),
      Line2D([], [], ls='', marker='^', mfc=MUTED, mec='white', ms=9, label='народный датчик (≥ 75% дней, значения правдоподобны)')]
ax.legend(handles=h, loc='lower left', frameon=False, fontsize=8.5, title='PM2,5, µg/m³', title_fontsize=9)
fig.text(0.04, 0.03, 'Источники: HLNUG 2025; archive.sensor.community (дневные файлы 2025, среднее по дням). Значения датчиков не калиброваны, '
         'влажность не учтена.', fontsize=7.5, color=MUTED)
fig.savefig(os.path.join(ROOT, 'maps', 'air_pm25_2025.png'), dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------- Crime (PKS 2025) ----------
fig, ax = base('Франкфурт: преступность 2025 — что есть в открытых данных',
               'Полиция не публикует число преступлений по Stadtteile. Всего в городе 113 603 случая (14 624 на 100 тыс. жителей).\n'
               'Цветом отмечены только районы, которые ежегодник PKS 2025 называет очагами. Это не сравнение уровней.')
HOT, MENT = '#1b64be', '#9dc8f7'
draw_poly(ax, stt['Bahnhofsviertel'], HOT, z=3)
NOTE = {
 'Bahnhofsviertel': ('Bahnhofsgebiet: 10 129 случаев (8,9% города)\nочаг: Trickdiebstahl, кражи из авто\nзона запрета оружия', -2600, -7000, 'center'),
 'Innenstadt': ('Innenstadt\nочаг: Trickdiebstahl', 300, 1900, 'center'),
 'Sachsenhausen-Nord': ('Sachsenhausen\nочаг: Trickdiebstahl;\nзона запрета оружия\nAlt-Sachsenhausen', 3800, -900, 'left'),
 'Höchst': ('Höchst\nкражи из авто ↑, Trickdiebstahl ↑,\nсерия разбоев', -300, -2100, 'center'),
 'Zeilsheim': ('Zeilsheim\nсерия разбоев', -400, 1400, 'center'),
 'Gallus': ('Gallus\nсерия разбоев', -1400, 1900, 'center'),
 'Bornheim': ('Bornheim\nTrickdiebstahl ↑', 1700, 900, 'left'),
}
for n in NOTE:
    if n != 'Bahnhofsviertel': draw_poly(ax, stt[n], MENT, z=3)
draw_poly(ax, stt['Sachsenhausen-Süd'], MENT, z=3)
for n, (t, dx, dy, ha) in NOTE.items():
    p = stt[n].representative_point()
    ax.annotate(t, (p.x, p.y), (p.x + dx, p.y + dy), ha=ha, va='center', fontsize=8.3, color=INK,
                path_effects=HALO, zorder=6, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
h = [Patch(fc=HOT, label='Bahnhofsviertel ≈ Bahnhofsgebiet полиции (границы могут не совпадать)'),
     Patch(fc=MENT, label='район назван в ежегоднике очагом отдельных видов преступлений'),
     Patch(fc=BASE, label='данных по району нет')]
ax.legend(handles=h, loc='lower left', frameon=False, fontsize=8.5)
fig.text(0.04, 0.03, 'Источник: Polizeipräsidium Frankfurt, PKS 2025 Jahrbuch (разделы о Trickdiebstahl, кражах из/с авто, '
         'разбое, Bahnhofsgebiet) и презентация PKS 2025. ↑ — «рост» по тексту ежегодника.', fontsize=7.5, color=MUTED)
fig.savefig(os.path.join(ROOT, 'maps', 'crime_pks_2025.png'), dpi=200, bbox_inches='tight', facecolor='white'); plt.close(fig)
print('ok')
