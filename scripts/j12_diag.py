import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'scripts')
from types import SimpleNamespace
from ergocheck.bench import runner
from ergocheck import seeded_retry as SR, retry as R
import j12_eval as E
spec=sys.argv[1].split(':')
rows=[]
for c in E.clips_of(*spec):
    df0,meta0=runner.landmarks_for(c,'default')
    from pathlib import Path
    from ergocheck.bench.clip import file_key
    key=f"{Path(c.video).stem}.{file_key(c.video)}.seeded.m{runner.pose_model_key()}"
    cands,cst=pickle.load(open(runner.cache_dir()/f"{key}.cands.pkl","rb"))
    diag=[]
    frames,ts,img,world=R.arrays_from_df(df0)
    out,st=SR.apply_selection(df0,cands,SimpleNamespace(aspect=meta0['aspect']),diag=diag,tol_scale=1.0)
    gt=c.gt.set_index('frame_idx')
    for d in diag:
        fi=int(frames[d['t']])
        if fi in gt.index:
            d['gt_trunk']=float(gt.loc[fi,'trunk']); d['clip']=c.id; d['frame']=fi
            rows.append(d)
D=pd.DataFrame(rows); D['err']=D.incl-D.gt_trunk; D['z']=D[['zi','zh']].max(axis=1)
D.to_pickle(sys.argv[2])
print(len(D), D.t.nunique())
print(D[['err']].abs().describe())
