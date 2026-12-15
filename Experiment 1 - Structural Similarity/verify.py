from run import *
count=0
for target in targets:
    score=ranking(target)
    assert target not in score.index and len(score)==124
    assert np.allclose(score,pd.read_csv(out/(target+'.csv'),index_col=0))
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
            assert target not in order
            model.load_state_dict(torch.load(folder/(name+'.pt'),weights_only=True))
            with torch.no_grad(): pred=model(histories).flatten().numpy()
            assert np.allclose(pred,preds[name],atol=2e-5), (target,seed,name)
            count+=1
assert count==240
print(count,'checkpoints reproduced on strictly prior inputs')
