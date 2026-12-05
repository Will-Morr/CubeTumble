import numpy as np
from sim2d import *
from concurrent.futures import ProcessPoolExecutor
def one(args):
    mu,th=args
    xs,pts=run(th,mu=mu,rad=0.3,T=4,n_arch=14)
    t,x,y=xs.T; r=np.radians(th)
    hgt=(y-pts[0][1])*np.cos(r)+(x-pts[0][0])*np.sin(r)-a*np.sqrt(2)
    arch=((x-pts[0][0])*np.cos(r)-(y-pts[0][1])*np.sin(r))/P
    idx=[np.argmax(arch>k) for k in range(1,int(arch.max()))]
    dts=np.diff(t[idx]) if len(idx)>1 else []
    return mu,th,arch.max(),hgt.max(),np.round(dts[:8],3)
jobs=[(mu,th) for mu in [0.25,0.35,0.5,0.7,1.0] for th in [5,10,15,20,25,30,35]]
with ProcessPoolExecutor(2) as ex:
    for mu,th,n,hmax,dts in ex.map(one,jobs):
        print(f"mu={mu:4} th={th:2d} arches={n:5.1f} hop={hmax:5.2f}mm  dt/arch={dts}",flush=True)
