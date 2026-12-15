import nbformat as nb
from nbclient import NotebookClient
book=nb.v4.new_notebook()
def md(s): book.cells.append(nb.v4.new_markdown_cell(s))
def code(s): book.cells.append(nb.v4.new_code_cell(s.strip()))
md("""# Structural similarity in 96-month windows
Each window forecasts the following month. Distances use the historical inputs only and compare the same calendar period. The source pool excludes the target. Start here to inspect the saved results. Set target to CPIAUCSL, UNRATE or FEDFUNDS.""")
code("""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display,Image
out=Path('results')
target='CPIAUCSL'
scores=pd.read_csv(out/(target+'.csv'),parse_dates=['forecast'])
size=round(len(scores)*20/124)
print(len(scores),'windows from',scores.series.nunique(),'series. Subset size',size)
display(scores.nsmallest(5,'shape_target'))
""")
md("""## What does a target-matched subset contain?
The top panel counts windows from each source. The second shows the proportion selected at each forecast date. Consecutive windows share 95 observations.""")
code("""
sub=scores.nsmallest(size,'shape_target')
fig,ax=plt.subplots(1,2,figsize=(12,4))
sub.series.value_counts().head(12).sort_values().plot.barh(ax=ax[0],color='#007d76',xlabel='Selected windows')
scores.index.to_series().isin(sub.index).groupby(scores.forecast).mean().plot(ax=ax[1],color='#194263',ylabel='Share selected',xlabel='Forecast month')
plt.tight_layout()
plt.show()
""")
md("""## Is distance informative about difficulty?
Validation difficulty is the next absolute error of a trailing 12-month forecast scaled by the source's training change. Positive rho means larger distances accompany larger errors. Compare pooled rank correlations with ranks computed separately by month or series. The adjusted column removes both source and month effects from pooled ranks.""")
code("""
d=pd.read_csv(out/'difficulty.csv')
display(d[d.target==target].round(4))
""")
md("""## Do selected windows or ordered windows improve PatchTST?
Each subset uses its own matched random subset. Growing curricula use random order. Entire-series results use the original experiment's controls, which sampled series uniformly first.""")
code("""
display(Image(filename=str(out/'comparison.png'),width=1050))
s=pd.read_csv(out/'comparison.csv')
focus=s[s.target==target].sort_values('val')
display(focus[['method','val','RMSE','control','gain_pct','wins','RMSE_series','reduction_vs_series_pct']].round(5))
print('Lowest mean validation RMSE among neural models:',focus.iloc[0].method)
""")
md("""## Uncertainty in the held-out comparison
These intervals resample 12-month blocks of forecast errors jointly across the five seeds. They describe variation over forecast months conditional on these fits. Comparing many strategies makes the best observed test result exploratory.""")
code("""
u=pd.read_csv(out/'uncertainty.csv')
display(u[(u.target==target)&(u.reference!='mean12')].sort_values('gain_pct',ascending=False).round(3))
display(u[(u.target==target)&(u.reference=='mean12')].nlargest(3,'gain_pct').round(3))
""")
path='window_analysis.ipynb'
nb.write(book,path)
NotebookClient(book,timeout=120,kernel_name='python3').execute()
nb.write(book,path)
