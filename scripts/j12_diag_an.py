import pandas as pd, numpy as np, sys
D=pd.read_pickle(sys.argv[1])
D['ae']=D.err.abs()
print(D.groupby('rot').ae.agg(['count','mean','median']))
print("z quantiles",D.z.quantile([.1,.25,.5,.75,.9,.95]).round(2).tolist())
print("tol_i", D.tol_i.describe().round(1).to_dict())
for th in (0.3,0.5,0.7,1.0,1.5):
    a=D[D.z<=th]; r=D[D.z>th]
    print(th,"acc",len(a),a.groupby(['clip','t']).ngroups,"MAE acc",round(a.ae.mean(),1),"MAE rej",round(r.ae.mean(),1) if len(r) else None)
print(np.corrcoef(D.z,D.ae)[0,1], np.corrcoef(D.zi,D.ae)[0,1], np.corrcoef(D.zh,D.ae)[0,1])
print(D.gt_trunk.describe().round(1).to_dict())
g=D.groupby(['clip','t'])
print("best-z err",g.apply(lambda d:d.loc[d.z.idxmin(),'ae']).mean(), "oracle",g.ae.min().mean(), "mean over cands", g.ae.mean().mean())
