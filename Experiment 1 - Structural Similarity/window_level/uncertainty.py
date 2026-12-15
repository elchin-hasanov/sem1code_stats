"""Paired circular block bootstrap over forecast months, fixed five seeds."""
import numpy as np
import pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parent/'results'
rows=[]
for t in ['CPIAUCSL','UNRATE','FEDFUNDS']:
    frames=[pd.read_csv(out/t/str(s)/'predictions.csv',index_col=0,parse_dates=True) for s in range(5)]
    dates=frames[0].index
    n=len(dates)
    mse={k:np.stack([(p[k]-p.actual).to_numpy()**2 for p in frames],axis=1) for k in frames[0]}
    rng=np.random.default_rng(187)
    starts=rng.integers(n,size=(5000,(n+11)//12))
    idx=((starts[:,:,None]+np.arange(12))%n).reshape(5000,-1)[:,:n]
    weights=np.stack([np.bincount(i,minlength=n) for i in idx])/n
    draws={k:np.sqrt(weights@v) for k,v in mse.items()}
    for k in mse:
        if not k.startswith(('pct_','shape_')): continue
        ctrl='random_subset' if k.endswith('subset') else 'random_order'
        for base in [ctrl,'mean12']:
            gain=(100*(1-draws[k]/draws[base])).mean(axis=1)
            def value(mask):
                return (100*(1-np.sqrt(mse[k][mask].mean(0)/mse[base][mask].mean(0)))).mean()
            rows.append([t,k,base,value(dates.year>0),*np.percentile(gain,[2.5,97.5]),value(dates.year<2020),value(dates.year>=2020)])
pd.DataFrame(rows,columns=['target','method','reference','gain_pct','low95','high95','before2020','since2020']).to_csv(out/'uncertainty.csv',index=False)
