from base import *
lag=x.shift()
floor=.01*x.loc[train].abs().median().clip(lower=1e-8)
changes=100*x.diff()/lag.where(lag.abs()>=floor)
# Only the 95 changes internal to each raw window enter percentage distance.
def pairwise(a,b):
    centered=a-a.mean(1,keepdims=True)
    norms=np.linalg.norm(centered,axis=1,keepdims=True)
    unit=centered/np.maximum(norms,1e-12)
    shape=np.maximum(2-2*(unit@unit.T),0)
    shape[(norms<1e-12).ravel(),:]=np.nan
    shape[:,(norms<1e-12).ravel()]=np.nan
    mask=np.isfinite(b).astype(float)
    u=np.nan_to_num(b)
    n=mask@mask.T
    q=(u*u)@mask.T
    pct=np.maximum(q+q.T-2*(u@u.T),0)/np.where(n>=60,n,np.nan)
    for d in (shape,pct): np.fill_diagonal(d,np.nan)
    return shape,pct
def build():
    data={t:[] for t in targets}
    a=z[eligible].to_numpy()
    b=changes[eligible].to_numpy()
    for i in range(96,train.sum()+valid.sum()):
        ok=np.isfinite(a[i-96:i+1]).all(0)
        names=np.array(eligible)[ok]
        if not set(targets).issubset(names): continue
        shape,pct=pairwise(a[i-96:i,ok].T,b[i-95:i,ok].T)
        for t in targets:
            j=list(names).index(t)
            src=names!=t
            vals=[]
            for d in (shape,pct):
                vals.extend([np.nanmean(d[src][:,src],axis=1),d[src,j]])
            data[t].append(pd.DataFrame(dict(series=names[src],forecast=x.index[i],idx=i,
                                            **dict(zip(metrics,vals)))))
    for t in targets:
        frame=pd.concat(data[t],ignore_index=True)
        scored=frame.dropna()
        print(t,len(frame),len(scored),flush=True)
        tr=scored[scored.idx<train.sum()]
        assert tr.series.nunique()==124
        tr.to_csv(out/(t+'.csv'),index=False)
        v=scored[scored.idx>=train.sum()].copy()
        ii=v.idx.to_numpy()
        jj=z.columns.get_indexer(v.series)
        v['scaled_error']=abs((z-z.shift().rolling(12).mean()).to_numpy()[ii,jj])/scale.loc[v.series].to_numpy()
        v.to_csv(out/(t+'_validation.csv'),index=False)
if __name__=='__main__': build()
