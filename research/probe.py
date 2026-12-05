import numpy as np, sim2d
from sim2d import *
for mu,th,rad,v0 in [(1.2,5,0.3,0),(1.2,5,0.01,0),(0.3,5,0.01,0),(0.3,5,0.01,200),(1.2,8,0.01,0)]:
    xs,pts=run(th,mu=mu,rad=rad,v0=v0,T=6,n_arch=20)
    t,x,y=xs.T; th_r=np.radians(th)
    # height above valley chord line minus nominal a*sqrt2
    hgt=(y-pts[0][1])*np.cos(th_r)+(x-pts[0][0])*np.sin(th_r)-a*np.sqrt(2)
    arch=((x-pts[0][0])*np.cos(th_r)-(y-pts[0][1])*np.sin(th_r))/P
    print(f"mu={mu} th={th} rad={rad} v0={v0}: arches={arch[-1]:.1f} t={t[-1]:.2f} dh min/max={hgt.min():.2f}/{hgt.max():.2f}mm")
    # times per arch crossing
    idx=[np.argmax(arch>k) for k in range(1,int(arch[-1]))]
    print("   arch times:",np.round(np.diff(t[idx]),3)[:15])
