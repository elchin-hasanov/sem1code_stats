import nbformat as nb
from nbclient import NotebookClient
from pathlib import Path
from textwrap import dedent
book=nb.v4.new_notebook()
def md(s): book.cells.append(nb.v4.new_markdown_cell(s))
def code(s): book.cells.append(nb.v4.new_code_cell(dedent(s).strip()))
md("""# Can similarity predict forecasting difficulty?
This notebook reads the saved five-seed PatchTST experiment. Run it from the structural_similarity directory. The training script and README give the exact protocol. All training distances use data through December 2005. Smaller distances indicate more similarity.""")
code("""
from run import x,z,train,out,targets,ranking,schedules
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image
coverage=pd.read_csv(out/'coverage.csv',index_col=0)
display(coverage.describe().round(2))
display(coverage.query('windows < 120'))
print(x[targets].isna().sum())
z[targets].plot(subplots=True,figsize=(11,5),title='Monthly inflation and changes in rates',color='#006d76')
plt.tight_layout()
plt.show()
""")
md("""## Which series look alike?
Shape compares transformed series using twice one minus Pearson correlation. Percentage distance compares raw monthly percentage changes. Rate spreads crossing zero can dominate percentage distances. Each matrix retains the original FRED-MD column order. White cells indicate insufficient overlap.""")
code("""
target='CPIAUCSL'
scores=ranking(target)
display(scores.apply(lambda col: col.nsmallest(10).index.tolist()))
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,key in zip(axs,['shape','pct']):
    d=pd.read_csv(out/(key+'.csv'),index_col=0)
    im=ax.imshow(d if key=='shape' else np.log1p(d),cmap='viridis_r')
    ax.set_title('Shape distance' if key=='shape' else 'log(1 + percentage distance)')
    fig.colorbar(im,ax=ax)
plt.tight_layout()
plt.show()
""")
code("""
fig,axs=plt.subplots(2,1,figsize=(11,5),sharex=True)
for ax,c in zip(axs,[scores.shape_target.idxmin(),scores.shape_target.idxmax()]):
    v=z.loc[train,[target,c]]
    ((v-v.mean())/v.std()).tail(120).plot(ax=ax,alpha=.8,color=['#007e79','#c15b25'])
    ax.set_ylabel('Training SDs')
plt.tight_layout()
plt.show()
scores.hist(bins=22,figsize=(10,4),color='#28617e')
plt.tight_layout()
plt.show()
""")
md("""## Difficulty on the validation period
The baseline predicts each series from its last 12 observations. A positive Spearman coefficient means larger distances tend to accompany higher scaled errors. MASE compares against the historical average absolute one-step change, so its interpretation depends on persistence. The series share economic shocks.""")
code("""
display(pd.read_csv(out/'difficulty.csv').round(3))
fig,axs=plt.subplots(1,2,figsize=(10,3))
for ax,k in zip(axs,['shape_within','shape_target']):
    ax.scatter(scores[k],coverage.loc[scores.index,'validation_MASE'],s=12,color='#007e79')
    ax.set(xlabel=k,ylabel='Validation MASE')
plt.tight_layout()
plt.show()
""")
md("""## Held-out forecasts
The top 20 runs use a random subset of 20 as their control. The order experiments use a random cumulative curriculum. All other rows compare with target-only training. Wins count paired seeds. These five seeds share a single economic history.""")
code("""
display(Image(filename=str(out/'comparisons.png'),width=1000))
summary=pd.read_csv(out/'summary.csv')
for t in targets:
    display(summary[summary.target==t].sort_values('val').round(5))
""")
md("""## Inspect the validation-selected model
The curve shows validation performance every ten updates, averaged across seeds. The forecast line averages predictions for display. The tables above average individual model errors.""")
code("""
h=pd.read_csv(out/'learning.csv')
winner=summary.loc[summary[summary.target==target].val.idxmin(),'method']
fig,axs=plt.subplots(2,1,figsize=(11,6))
q=h[(h.target==target)&(h.phase=='fine')&h.method.isin(['only','random_order','pooled',winner])]
q.groupby(['step','method']).validation_mse.mean().unstack().pow(.5).plot(ax=axs[0],ylabel='Validation RMSE')
p=[pd.read_csv(out/target/str(i)/'predictions.csv',index_col=0,parse_dates=True) for i in range(5)]
(sum(p)/5)[['actual',winner]].plot(ax=axs[1],ylabel='Monthly log change × 100')
plt.tight_layout()
plt.show()
""")
path=Path('analysis.ipynb')
nb.write(book,path)
NotebookClient(book,timeout=150,kernel_name='python3').execute()
nb.write(book,path)
