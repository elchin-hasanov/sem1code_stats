import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys, math, copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanr

root=Path(__file__).resolve().parent
out=root/'results'
out.mkdir(exist_ok=True)
targets=['CPIAUCSL','UNRATE','FEDFUNDS']
raw=pd.read_csv(root/'2026-rev-08-MD.csv',index_col=0)
codes=raw.iloc[0].astype(int)
x=raw.iloc[1:].astype(float)
x.index=pd.to_datetime(x.index,format='%m/%d/%Y')
assert x.index.equals(pd.date_range(x.index[0],periods=len(x),freq='MS'))
train=x.index<'2006-01-01'
valid=(~train)&(x.index<'2016-01-01')
test=~(train|valid)
# Model monthly log growth for index/quantity series, differences for rates,
# and levels for variables designated stationary.
z=x.copy()
for col,c in codes.items():
    if c in (4,5,6): z[col]=100*np.log(x[col].where(x[col]>0)).diff()
    elif c in (2,7): z[col]=x[col].diff()
assert z.loc[train|valid,targets].iloc[1:].notna().all().all()
t=x.loc[train]
lag=t.shift()
pct=100*t.diff()/lag.where(lag.abs()>=0.01*t.abs().median().clip(lower=1e-8))
def distances(frame,shape):
    if shape: return 2*(1-frame.corr(min_periods=120)).clip(lower=0)
    a=frame.fillna(0).to_numpy()
    m=frame.notna().to_numpy(dtype=float)
    n=m.T@m
    s=(a*a).T@m
    return pd.DataFrame(np.maximum(s+s.T-2*a.T@a,0)/np.where(n>=120,n,np.nan),
                        index=frame.columns,columns=frame.columns)
D={'shape':distances(z.loc[train],True),'pct':distances(pct,False)}
windows=torch.tensor(z.to_numpy().T.copy(),dtype=torch.float32).unfold(1,97,1)
pools={c:w[torch.isfinite(w).all(1)&torch.tensor(train[96:])] for c,w in zip(x,windows)}
eligible=[c for c,w in pools.items() if len(w)>=120]
scale=z.loc[train].diff().abs().mean()
err=(z-z.shift().rolling(12).mean()).abs().loc[valid].mean()/scale
def ranking(target):
    src=[c for c in eligible if c!=target]
    scores=pd.DataFrame(index=src)
    for k,d in D.items():
        sub=d.loc[src,src].copy()
        for c in src: sub.loc[c,c]=np.nan
        scores[k+'_within']=sub.mean(axis=1)
        scores[k+'_target']=d.loc[src,target]
    assert scores.notna().all().all()
    return scores

class PatchTST(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=nn.Linear(16,64)
        self.pos=nn.Parameter(torch.randn(1,11,64)*.02)
        self.enc=nn.Sequential(*[nn.TransformerEncoderLayer(64,4,128,.1,'gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Flatten(),nn.Linear(704,1))
    def forward(self,a):
        mu=a.mean(1,keepdim=True)
        sd=(a.var(1,unbiased=False,keepdim=True)+1e-5).sqrt()
        h=self.proj(((a-mu)/sd).unfold(1,16,8))+self.pos
        return self.head(self.enc(h))*sd+mu

def schedules(scores,seed):
    random=np.random.default_rng(seed).permutation(scores.index).tolist()
    yield 'only',[],False
    yield 'pooled',random,False
    yield 'random20',random[:20],False
    yield 'random_order',random,True
    for name in scores:
        order=scores[name].sort_values().index.tolist()
        yield name+'_20',order[:20],False
        yield name+'_first',order,True
        yield name+'_last',order[::-1],True

def fit(target,seed,folder):
    scores=ranking(target)
    val,hold=[windows[x.columns.get_loc(target),mask[96:].copy()] for mask in (valid,test)]
    keep=torch.isfinite(hold[:,-1])
    hold=hold[keep].clone()
    for j in range(12,96):
        missing=~torch.isfinite(hold[:,j])
        hold[missing,j]=hold[missing,j-12:j].mean(1)
    assert torch.isfinite(val).all() and torch.isfinite(hold).all()
    preds=pd.DataFrame({'actual':hold[:,-1].numpy(),'persistence':hold[:,-2].numpy(),
                        'mean12':hold[:,-13:-1].mean(1).numpy()},index=x.index[test][keep.numpy()])
    logs=[]
    for name,order,grow in schedules(scores,seed):
        torch.manual_seed(seed)
        model=PatchTST()
        best=float('inf')
        for phase,steps,lr in [('pre',100 if order else 0,.0005),('fine',50,.00025)]:
            torch.manual_seed(seed+100*(phase=='fine'))
            rng=np.random.default_rng(seed+100*(phase=='fine'))
            opt=torch.optim.AdamW(model.parameters(),lr=lr)
            for i in range(steps):
                model.train()
                if phase=='pre':
                    n=math.ceil(len(order)*(1+i//20)/5) if grow else len(order)
                    sources=[order[j] for j in rng.integers(n,size=32)]
                else: sources=[target]*32
                batch=torch.stack([pools[c][int(r*len(pools[c]))] for c,r in zip(sources,rng.random(32))])
                a=batch[:,:-1]
                residual=model(a).flatten()-batch[:,-1]
                loss=(residual.square()/(a.var(1,unbiased=False)+1e-5)).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                if (i+1)%10==0:
                    model.eval()
                    with torch.no_grad():
                        v=(model(val[:,:-1]).flatten()-val[:,-1]).square().mean().item()
                    logs.append([name,phase,i+1,loss.item(),v])
                    if phase=='fine' and v<best:
                        best=v
                        state=copy.deepcopy(model.state_dict())
        model.load_state_dict(state)
        torch.save(state,folder/(name+'.pt'))
        with torch.no_grad(): preds[name]=model(hold[:,:-1]).flatten().numpy()
    preds.to_csv(folder/'predictions.csv')
    pd.DataFrame(logs,columns=['method','phase','step','batch_loss','validation_mse']).to_csv(folder/'history.csv',index=False)
    print(target,seed,'complete',flush=True)

if __name__=='__main__':
    seed=int(sys.argv[1])
    if seed==0:
        pd.DataFrame({'code':codes,'train_missing':t.isna().sum(),'windows':{c:len(w) for c,w in pools.items()},'scale':scale,'validation_MASE':err,'pct_missing':pct.isna().sum()}).to_csv(out/'coverage.csv')
        for k,d in D.items(): d.to_csv(out/(k+'.csv'))
        for target in targets: ranking(target).to_csv(out/(target+'.csv'))
        print(len(eligible),set(x)-set(eligible),flush=True)
    for target in targets:
        folder=out/target/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        fit(target,seed,folder)
