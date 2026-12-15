from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
out=Path(__file__).resolve().parent/'results'
targets=['CPIAUCSL','UNRATE','FEDFUNDS']
coverage=pd.read_csv(out/'coverage.csv',index_col=0)
rows=[]
corr=[]
logs=[]
for target in targets:
    d=pd.read_csv(out/(target+'.csv'),index_col=0)
    for k in d:
        pair=pd.concat([d[k],coverage.validation_MASE],axis=1).dropna()
        corr.append([target,k,len(pair),spearmanr(*pair.values.T).statistic])
    for seed in range(5):
        folder=out/target/str(seed)
        p=pd.read_csv(folder/'predictions.csv',index_col=0)
        h=pd.read_csv(folder/'history.csv')
        assert p.shape[1]==19 and np.isfinite(p.values).all()
        logs.append(h.assign(seed=seed,target=target))
        e=p.iloc[:,1:].sub(p.actual,axis=0)
        rmse=(e**2).mean()**.5
        for name in e:
            control=('random20' if name.endswith('_20') else 'random_order' if name.endswith(('_first','_last')) else 'only')
            mae=e[name].abs().mean()
            v=h.loc[(h.method==name)&(h.phase=='fine'),'validation_mse']
            rows.append([target,seed,name,len(e),mae,mae/coverage.loc[target,'scale'],rmse[name]**2,rmse[name],v.min()**.5,control,100*(1-rmse[name]/rmse[control])])
pd.concat(logs).to_csv(out/'learning.csv',index=False)
a=pd.DataFrame(rows,columns='target seed method months MAE MASE MSE RMSE val_RMSE control gain_pct'.split())
a.to_csv(out/'metrics.csv',index=False)
s=a.groupby(['target','method','control'],sort=False).agg(MAE=('MAE','mean'),MASE=('MASE','mean'),MSE=('MSE','mean'),RMSE=('RMSE','mean'),sd=('RMSE','std'),val=('val_RMSE','mean'),gain_pct=('gain_pct','mean'),wins=('gain_pct',lambda x:(x>0).sum())).reset_index()
s.to_csv(out/'summary.csv',index=False)
r=pd.DataFrame(corr,columns=['target','distance','n','rho'])
r.to_csv(out/'difficulty.csv',index=False)
print(r.round(3).to_string(index=False))
print(s.loc[s.target=='CPIAUCSL'].round(5).to_string(index=False))
for t in targets:
    b=s.loc[s.target==t]
    print(t,b.loc[b.val.idxmin(),['method','RMSE','gain_pct','wins']].to_dict(),b.loc[b.method=='only','RMSE'].item())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac7cf','text.color':'#17344a'})
fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True)
names=s.loc[(s.target==targets[0])&s.control.ne('only'),'method'].tolist()
for ax,t,title in zip(axes,targets,['CPI inflation','Unemployment change','Fed funds rate change']):
    sub=a[a.target==t]
    for j,k in enumerate(names):
        v=sub.loc[sub.method==k,'gain_pct']
        ax.scatter(v,[j]*5,s=22,color='#9aafbe',alpha=.75)
        ax.scatter(v.mean(),j,color='#008579' if v.mean()>0 else '#bf4e30',marker='D',zorder=5)
    ax.axvline(0,c='#587184',lw=1)
    ax.set_title(title,pad=14)
    ax.set_yticks(range(len(names)),[k.replace('_',' ').replace('20','top 20') for k in names])
    for y in [2.5,5.5,8.5]: ax.axhline(y,color='#e7edf0')
    ax.set_xlabel('RMSE reduction (%)')
axes[0].invert_yaxis()
fig.suptitle('Does similarity beat a matched random curriculum?',fontsize=17,fontweight='bold',y=.98)
fig.text(.5,.055,'Each dot represents one seed. Diamonds show the mean. Positive values favor similarity. Each panel has its own scale.',ha='center')
fig.tight_layout(rect=(0,.09,1,.94))
fig.savefig(out/'comparisons.png',dpi=160)
