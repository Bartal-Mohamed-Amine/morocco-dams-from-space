"""Look around each dam to choose its box: map names from OpenStreetMap, and one clear image."""
import json, math
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, requests, rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_bounds
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
out=Path('results'); out.mkdir(exist_ok=True)
G={'Ahmed El Hansali':(32.52,-5.93),'Al Wahda':(34.62,-5.13),'Bin El Ouidane':(32.08,-6.38),'Dar Khrofa':(35.05,-5.72),'Hassan II':(32.75,-4.9),
'Idriss Ier':(34.13,-4.63),'Mansour Eddahbi':(30.92,-6.83),'Oued El Makhazine':(34.93,-5.78),'Sidi Mohammed Ben Abdellah':(33.87,-6.73)}
H={'User-Agent':'morocco-dams-from-space (student project)'}
q='''[out:json][timeout:120];area["ISO3166-1"="MA"][admin_level=2]->.a;
(way["natural"="water"]["name"](area.a);relation["natural"="water"]["name"](area.a);way["waterway"="dam"]["name"](area.a););out tags bb;'''
for u in ['https://overpass-api.de/api/interpreter','https://overpass.kumi.systems/api/interpreter']:
    try:
        r=requests.post(u,data={'data':q},headers=H,timeout=180); r.raise_for_status()
        rows=[]
        for e in r.json()['elements']:
            b=e.get('bounds') or {}; t=e['tags']
            if b: rows.append({'n':t.get('name:fr') or t.get('name:en') or t['name'],'k':t.get('waterway') or 'water','b':[b['minlon'],b['minlat'],b['maxlon'],b['maxlat']]})
        rows=[r for r in rows if r['k']=='dam' or (r['b'][2]-r['b'][0])>.02]
        (out/'osm.json').write_text(json.dumps(rows,ensure_ascii=False)); print(len(rows)); break
    except Exception as e: print(u,e)
S='https://earth-search.aws.element84.com/v1/search'
def one(k):
    la,lo=G[k]; box=(lo-.3,la-.25,lo+.3,la+.25)
    f=requests.post(S,json={'collections':['sentinel-2-l2a'],'bbox':box,'datetime':'2026-04-15T00:00:00Z/2026-07-15T00:00:00Z','limit':200,'query':{'eo:cloud_cover':{'lt':10}}},timeout=60).json()['features']
    best={}
    for i in f:
        c=i['properties']['grid:code']
        if c not in best or i['properties']['eo:cloud_cover']<best[c]['properties']['eo:cloud_cover']: best[c]=i
    n=900; tr=from_bounds(*box,n,n); acc=np.zeros((n,n),'float32'); bnd={}
    layers={a:np.zeros((n,n),'float32') for a in('green','swir16')}
    for c,i in best.items():
        got={}
        for a in layers:
            with rasterio.open(i['assets'][a]['href']) as s, WarpedVRT(s,crs='EPSG:4326',transform=tr,width=n,height=n,resampling=Resampling.average,nodata=0) as v: got[a]=v.read(1).astype('float32')
        ok=(got['green']>0)
        for a in layers: layers[a]=np.where((layers[a]==0)&ok,got[a],layers[a])
        ys,xs=np.where(ok); bnd[c]=[round(float(x),3) for x in (box[0]+xs.min()*.6/n,box[3]-ys.max()*.5/n,box[0]+xs.max()*.6/n,box[3]-ys.min()*.5/n)] if ok.any() else None
    g,s=layers['green'],layers['swir16']; m=(g-s)/(g+s+1)>0
    lab,c=ndimage.label(m,np.ones((3,3))); sz=np.bincount(lab.ravel()); sz[0]=0
    comps=[]
    for j in np.argsort(-sz)[:5]:
        ys,xs=np.where(lab==j); comps.append([int(sz[j]),*[round(float(x),3) for x in (box[0]+xs.min()*.6/n,box[3]-ys.max()*.5/n,box[0]+xs.max()*.6/n,box[3]-ys.min()*.5/n)]])
    return k,box,m,bnd,comps
rep={}
fig,ax=plt.subplots(3,3,figsize=(15,14))
with ThreadPoolExecutor(3) as p:
    for a,(k,box,m,bnd,comps) in zip(ax.flat,p.map(one,G)):
        a.imshow(m,extent=(box[0],box[2],box[1],box[3]),cmap='Blues',aspect=1/math.cos(math.radians(box[1]))); a.set_title(k); a.grid(alpha=.4)
        rep[k]={'tiles':bnd,'comps':comps}
fig.tight_layout(); fig.savefig(out/'scout.png',dpi=80); (out/'scout.json').write_text(json.dumps(rep))
