from base import *
from scipy.stats import spearmanr
rows=[]
for target in targets:
    d=pd.read_csv(out/(target+'_validation.csv'))
    assert d.idx.min()>=train.sum() and d.idx.max()<(train|valid).sum()
    assert np.isfinite(d.scaled_error).all()
    # Rank separately within each source to distinguish time variation from
    # cross-sectional differences in error scale.
    ranks=d.groupby('series')[metrics+['scaled_error']].rank(pct=True)
    month=d.groupby('idx')[metrics+['scaled_error']].rank(pct=True)
    # Remove common date effects and persistent source effects in the ranks.
    def residual(frame):
        for _ in range(4):
            for group in (d.series,d.idx):
                frame=frame-frame.groupby(group).transform('mean')
        return frame
    residuals=residual(d[metrics+['scaled_error']].rank())
    for k in metrics:
        rho=spearmanr(d[k],d.scaled_error).statistic
        within=ranks[k].corr(ranks.scaled_error)
        q=pd.qcut(d[k],5,labels=False)
        means=d.groupby(q).scaled_error.mean()
        rows.append([target,k,len(d),rho,within,month[k].corr(month.scaled_error),residuals[k].corr(residuals.scaled_error),*means])
result=pd.DataFrame(rows,columns=['target','distance','n','rho','within_series_rho','within_month_rho','adjusted_rank_corr','nearest','q2','q3','q4','farthest'])
result.to_csv(out/'difficulty.csv',index=False)
print(result.round(4).to_string(index=False))
