from train_windows import *
from prepare import changes
count=0
for target in targets:
    score=ranking(target)
    assert target not in score.series.values and score.series.nunique()==124
    assert not score.duplicated(['series','idx']).any()
    assert (x.index[score.idx]==score.forecast).all() and score.idx.max()<train.sum()
    assert np.isfinite(score[metrics]).all().all()
    # Independently recompute a sample of scores with explicit pair comparisons.
    for row in score.sample(12,random_state=1).itertuples():
        i=row.idx
        cols=z[eligible].iloc[i-96:i+1].dropna(axis=1).columns
        a=z[cols].iloc[i-96:i]
        b=changes[cols].iloc[i-95:i]
        shape=2-2*a.corrwith(a[row.series])
        sq=b.sub(b[row.series],axis=0).pow(2)
        pct=sq.mean().where(sq.count()>=60)
        peers=cols.drop([target,row.series])
        assert np.allclose([shape[peers].mean(),shape[target],pct[peers].mean(),pct[target]],
                           [getattr(row,k) for k in metrics],atol=1e-7)
    for seed in range(5):
        folder=out/target/str(seed)
        preds=pd.read_csv(folder/'predictions.csv',index_col=0,parse_dates=True)
        assert preds.index.equals(z.loc[test,target].dropna().index)
        assert np.allclose(preds.actual,z.loc[preds.index,target],atol=1e-6)
        contexts=[]
        for day in preds.index:
            a=z.loc[z.index<day,target].tail(96).to_numpy(copy=True)
            for j in np.where(~np.isfinite(a))[0]: a[j]=a[j-12:j].mean()
            contexts.append(a)
        histories=torch.tensor(np.stack(contexts),dtype=torch.float32)
        model=PatchTST().eval()
        for name,order,grow in schedules(score,seed):
            assert not order or (min(order)>=0 and max(order)<len(score))
            model.load_state_dict(torch.load(folder/(name+'.pt'),weights_only=True))
            with torch.no_grad(): pred=model(histories).flatten().numpy()
            assert np.allclose(pred,preds[name],atol=2e-5), (target,seed,name)
            count+=1
assert count==240
print(count,'checkpoints reproduced on strictly prior inputs')
