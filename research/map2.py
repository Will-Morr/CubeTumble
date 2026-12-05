import numpy as np
from sim2d import *
from concurrent.futures import ProcessPoolExecutor
def one(args):
    kind,mu,th,v0,dth=args
    thetas=None
    if kind=="dth":  # 3 arches at th, then 8 arches at th+dth
        thetas=[np.radians(th)]*3+[np.radians(th+dth)]*8
    xs,pts=run(th,mu=mu,rad=0.3,T=3,n_arch=10,v0=v0,thetas=thetas)
    t,x,y=xs.T
    # progress in arch count along polyline x
    n=np.searchsorted(pts[:,0],x.max())/59
    r=np.radians(th)
    hgt=(y-pts[0][1])*np.cos(r)+(x-pts[0][0])*np.sin(r)-a*np.sqrt(2)
    return args, n, hgt[:len(hgt)//3].max()
jobs=[("v0",mu,th,v0,0) for mu in [0.3,0.5] for th in [3,5,8,12] for v0 in [100,250]]
jobs+=[("dth",0.6,5,150,d) for d in [-10,-6,-3,3,6,10,15,20]]
with ProcessPoolExecutor(2) as ex:
    for args,n,h in ex.map(one,jobs):
        print(args, f"arches={n:4.1f}  early_hop={h:5.2f}mm",flush=True)
