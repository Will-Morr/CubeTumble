# 2D pymunk sim: square (side s, mm) on chained tilted catenary arches.
import numpy as np, pymunk, sys
s=25.0; a=s/2; x0=a*np.arcsinh(1); P=2*x0; G=9810.0
def track(thetas, n=60):
    pts=[np.zeros(2)]; 
    for th in thetas:
        x=np.linspace(-x0,x0,n); z=-a*np.cosh(x/a)+a*np.sqrt(2)
        c,sn=np.cos(-th),np.sin(-th)
        loc=np.stack([x+x0,z],1)@np.array([[c,sn],[-sn,c]])
        pts+= list(pts[-1]+loc[1:])
    return np.array(pts)
def run(theta_deg, mu=0.3, e=0.0, n_arch=40, rad=0.3, v0=0.0, thetas=None, T=20.0):
    th=np.radians(theta_deg)
    thetas = thetas if thetas is not None else [th]*n_arch
    pts=track(thetas)
    sp=pymunk.Space(); sp.gravity=(0,-G); sp.collision_slop=0.005; sp.iterations=60
    for p,q in zip(pts[:-1],pts[1:]):
        seg=pymunk.Segment(sp.static_body,tuple(p),tuple(q),0.0); seg.friction=mu; seg.elasticity=e; sp.add(seg)
    m=1.0; h=a-rad
    body=pymunk.Body(m,pymunk.moment_for_box(m,(s,s)))
    box=pymunk.Poly.create_box(body,(s-2*rad,s-2*rad),rad); box.friction=mu; box.elasticity=e
    # start on first arch top, face flat
    t0=thetas[0]; mid=pts[0]+np.array([x0*np.cos(t0), -x0*np.sin(t0)])
    nrm=np.array([np.sin(t0),np.cos(t0)])
    body.position=tuple(mid+nrm*(a+0.01)); body.angle=-t0
    body.velocity=tuple(v0*np.array([np.cos(t0),-np.sin(t0)]))
    sp.add(body,box)
    dt=1/20000; t=0; xs=[]; hops=0.0
    end=pts[-1][0]-2*P
    while t<T:
        sp.step(dt); t+=dt
        if int(t/dt)%20==0: xs.append((t,body.position.x,body.position.y))
        if body.position.x>end or body.position.y<pts[-1][1]-100: break
    xs=np.array(xs)
    return xs, pts
if __name__=="__main__":
    for mu in [0.3,0.6,1.2]:
        for th in [0,1,2,3,5,8,12]:
            xs,pts=run(th,mu=mu)
            t,x,y=xs.T
            dist=x[-1]-x[0]; arches=dist/(P*np.cos(np.radians(th)))
            # speed over last half of path
            half=x>x[0]+dist/2
            v=(np.hypot(np.diff(x[half]),np.diff(y[half])).sum()/(t[half][-1]-t[half][0])) if half.sum()>10 else 0
            print(f"mu={mu} th={th:2d}  arches={arches:5.1f} t={t[-1]:5.2f}s  v_late={v:7.1f} mm/s  steps/s={v/P:5.2f}",flush=True)
