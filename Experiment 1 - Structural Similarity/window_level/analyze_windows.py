from base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[]
logs=[]
for target in targets:
    for seed in range(5):
        folder=out/target/str(seed)
        p=pd.read_csv(folder/'predictions.csv',index_col=0)
        h=pd.read_csv(folder/'history.csv')
        assert p.shape[1]==19 and np.isfinite(p.values).all()
        logs.append(h.assign(seed=seed,target=target))
        e=p.iloc[:,1:].sub(p.actual,axis=0)
        rmse=(e**2).mean()**.5
        for name in e:
            control=('random_subset' if name.endswith('_subset') and name!='random_subset' else 'random_order' if name.endswith(('_first','_last')) else 'only')
            mae=e[name].abs().mean()
            v=h.loc[(h.method==name)&(h.phase=='fine'),'validation_mse']
            rows.append([target,seed,name,len(e),mae,mae/scale[target],rmse[name]**2,rmse[name],v.min()**.5,control,100*(1-rmse[name]/rmse[control])])
pd.concat(logs).to_csv(out/'learning.csv',index=False)
a=pd.DataFrame(rows,columns='target seed method months MAE MASE MSE RMSE val_RMSE control gain_pct'.split())
a.to_csv(out/'metrics.csv',index=False)
s=a.groupby(['target','method','control'],sort=False).agg(MAE=('MAE','mean'),MASE=('MASE','mean'),MSE=('MSE','mean'),RMSE=('RMSE','mean'),sd=('RMSE','std'),val=('val_RMSE','mean'),gain_pct=('gain_pct','mean'),wins=('gain_pct',lambda x:(x>0).sum())).reset_index()
s.to_csv(out/'summary.csv',index=False)

prior=pd.read_csv(root.parent/'results'/'summary.csv')
prior.method=prior.method.str.replace('_20','_subset').replace({'random20':'random_subset'})
joined=s.merge(prior[['target','method','RMSE','gain_pct']],on=['target','method'],suffixes=('','_series'),validate='1:1')
assert len(joined)==54
assert np.allclose(joined.query("method=='only'").RMSE,joined.query("method=='only'").RMSE_series)
joined['reduction_vs_series_pct']=100*(1-joined.RMSE/joined.RMSE_series)
joined.to_csv(out/'comparison.csv',index=False)
comp=joined[joined.control!='only']
print(comp.groupby('target').agg(random_wins=('gain_pct',lambda x:sum(x>0)),series_wins=('reduction_vs_series_pct',lambda x:sum(x>0))).to_string())
for t in targets:
    b=s.loc[s.target==t]
    print(t,b.loc[b.val.idxmin(),['method','RMSE','gain_pct','wins']].to_dict())
    print(b.loc[b.control!='only',['method','RMSE','gain_pct','wins']].round(5).to_string(index=False))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bccad2','text.color':'#17344a'})
fig,axes=plt.subplots(1,3,figsize=(12,6),sharey=True,sharex=True)
labels=['Shape · peers','Shape · target','% change · peers','% change · target']
positions=np.arange(12)
for ax,t,title in zip(axes,targets,['CPI inflation','Unemployment change','Fed funds rate change']):
    b=comp[comp.target==t]
    ax.axvline(0,color='#7c91a0',lw=1)
    for y in [2.5,5.5,8.5]: ax.axhline(y,color='#d6e0e7')
    for j,(_,v) in enumerate(b.iterrows()):
        ax.plot([v.gain_pct_series,v.gain_pct],[j,j],c='#becdd5',lw=2)
    ax.scatter(b.gain_pct_series,positions,s=38,facecolor='white',edgecolor='#738899',label='Entire series',zorder=3)
    ax.scatter(b.gain_pct,positions,s=36,marker='D',color='#007d76',label='96-month window',zorder=4)
    ax.set_title(title,pad=12)
    ax.set_yticks(positions,[k+'   /   '+m for k in labels for m in ['subset','similar first','similar last']])
    ax.set_xlabel('RMSE reduction (%)')
axes[0].invert_yaxis()
fig.suptitle('How often does similarity improve on random training?',fontsize=16,weight='bold',y=.97)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.text(.5,.895,'Right of zero favors similarity. Each point averages five paired comparisons against its own random control.',ha='center')
fig.tight_layout(rect=(0,.065,1,.89))
fig.savefig(out/'comparison.png',dpi=150)
