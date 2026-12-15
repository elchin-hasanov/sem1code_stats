from base import *
def schedules(scores,seed):
    size=round(len(scores)*20/124)
    rand=np.random.default_rng(seed).permutation(len(scores)).tolist()
    yield 'only',[],False
    yield 'pooled',rand,False
    yield 'random_subset',rand[:size],False
    yield 'random_order',rand,True
    for k in metrics:
        order=scores[k].sort_values(kind='stable').index.tolist()
        yield k+'_subset',order[:size],False
        yield k+'_first',order,True
        yield k+'_last',order[::-1],True
def fit(target,seed,folder):
    scores=ranking(target)
    bank=windows[torch.tensor(x.columns.get_indexer(scores.series)),torch.tensor(scores.idx.to_numpy()-96)]
    assert torch.isfinite(bank).all() and scores.idx.max()<train.sum() and target not in scores.series.values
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
                    batch=bank[[order[j] for j in rng.integers(n,size=32)]]
                else:
                    batch=torch.stack([pools[target][int(r*len(pools[target]))] for r in rng.random(32)])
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
    for target in targets:
        folder=out/target/str(seed)
        folder.mkdir(parents=True,exist_ok=True)
        fit(target,seed,folder)
