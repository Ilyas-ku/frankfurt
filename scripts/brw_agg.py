import geopandas as gpd, pandas as pd, numpy as np, shapely
OUT='/home/user/frankfurt/data/region/'
g=gpd.read_file('brw2024_puffer.gpkg'); print('invalid',(~g.is_valid).sum()); g['geometry']=shapely.make_valid(g.geometry.values); g=g[g.geom_type.isin(['Polygon','MultiPolygon','GeometryCollection'])]
buf=gpd.read_file('buffer15.geojson').to_crs(25832).geometry.iloc[0]
g['geometry']=g.geometry.intersection(buf); g=g[~g.is_empty]
WOHN={'W','WA','WR','WS','WB','M','MI','MD','MK','MU'}
g['wohn_misch']=(g.entwicklungszustand=='B')&g.nutzung.isin(WOHN)
o=g.to_crs(4326).copy(); o['geometry']=shapely.set_precision(o.geometry.values,1e-6)
o.to_file(OUT+'bodenrichtwerte_2024_puffer.geojson',driver='GeoJSON')
# population-weighted per unit
z=pd.read_csv(OUT+'zensus2022_100m_puffer.csv.gz',usecols=['x','y','einwohner','einheit_id','name','typ'])
z=z[z.einwohner>0]
pts=gpd.GeoDataFrame(z,geometry=gpd.points_from_xy(z.x,z.y),crs=3035).to_crs(25832)
r=g[g.wohn_misch][['brw_eur_m2','nutzung','geometry']]
j=gpd.sjoin(pts,r,how='left',predicate='within')
j['w_first']=j.nutzung.fillna('').str.startswith('W')
j=j.sort_values('w_first',ascending=False).groupby(level=0).first()   # one zone per cell, residential (W*) preferred
def wmed(v,w):
    o=np.argsort(v); v,w=v[o],w[o]; c=np.cumsum(w); return v[np.searchsorted(c,c[-1]/2)]
rows=[]
for (uid,name,typ),d in j.groupby(['einheit_id','name','typ']):
    ok=d.brw_eur_m2.notna()
    v,w=d.brw_eur_m2[ok].values,d.einwohner[ok].values
    rows.append(dict(einheit_id=uid,name=name,typ=typ,einwohner=int(d.einwohner.sum()),
        anteil_ew_mit_brw_pct=round(100*w.sum()/d.einwohner.sum(),1),
        brw_wohn_ew_median=float(wmed(v,w)) if len(v) else np.nan,
        brw_wohn_ew_mittel=round(float(np.average(v,weights=w)),0) if len(v) else np.nan,
        brw_wohn_p10=float(np.percentile(np.repeat(v,np.maximum(w.astype(int),1)),10)) if len(v) else np.nan,
        brw_wohn_p90=float(np.percentile(np.repeat(v,np.maximum(w.astype(int),1)),90)) if len(v) else np.nan))
U=pd.DataFrame(rows)
# commercial land per unit (area-weighted median)
u=gpd.read_file(OUT+'einheiten.geojson').to_crs(25832)[['einheit_id','geometry']]
gw=g[(g.entwicklungszustand=='B')&g.nutzung.isin({'G','GE','GI','GB'})][['brw_eur_m2','geometry']]
x=gpd.overlay(gw,u,how='intersection'); x['a']=x.area
gm=x.groupby('einheit_id').apply(lambda d: wmed(d.brw_eur_m2.values,d.a.values),include_groups=False).rename('brw_gewerbe_flaeche_median')
U=U.merge(gm,on='einheit_id',how='left')
U.to_csv(OUT+'bodenrichtwerte_einheiten.csv',index=False)
U['ffm']=U.typ.str.startswith('Stadt')
print('pop matched', round(100*(j.brw_eur_m2.notna()*j.einwohner).sum()/j.einwohner.sum(),1))
print(U.sort_values('brw_wohn_ew_median').iloc[np.r_[0:5,-8:0]][['name','brw_wohn_ew_median','brw_wohn_p10','brw_wohn_p90','anteil_ew_mit_brw_pct','brw_gewerbe_flaeche_median']].to_string())
for k,d in [('ffm',U[U.ffm]),('um',U[~U.ffm])]: print(k, wmed(d.brw_wohn_ew_median.values, d.einwohner.values))
print(U[U.anteil_ew_mit_brw_pct<80][['name','anteil_ew_mit_brw_pct']].to_string())
