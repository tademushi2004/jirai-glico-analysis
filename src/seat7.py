import numpy as np, hidden7
from hidden7 import run
for i,j in [(0,1),(1,0)]:
    r=run(i,j,600,seed=11); print((i,j),{k:round(v,3) for k,v in r.items()},flush=True)
