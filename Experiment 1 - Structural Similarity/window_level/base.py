from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from run import (x,z,train,valid,test,targets,eligible,pools,windows,scale,torch,
                 nn,math,copy,np,pd,PatchTST)
out=root/'results'
out.mkdir(exist_ok=True)
metrics=['shape_within','shape_target','pct_within','pct_target']
def ranking(target):
    return pd.read_csv(out/(target+'.csv'),parse_dates=['forecast'])
