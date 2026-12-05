import numpy as np
from scipy.integrate import solve_ivp
g=9.81; s=0.025; a=s/2; k2=s*s/6; P=2*a*np.arcsinh(1)
def face(theta, v_valley):
    # start at phi=-45deg with center speed v_valley (v = a sec(phi) w)
    w0=v_valley/(a*np.sqrt(2))
    def f(t,y):
        p,w=y; M=a*a/np.cos(p)**2+k2; Mp=2*a*a*np.tan(p)/np.cos(p)**2
        al=(g*np.sin(theta)*a/np.cos(p)-0.5*Mp*w*w)/M
        return [w,al]
    ev=lambda t,y:y[0]-np.pi/4; ev.terminal=True
    sol=solve_ivp(f,[0,5],[-np.pi/4,w0],events=ev,max_step=1e-4,rtol=1e-9)
    p,w=sol.y; al=np.array([f(0,yy)[1] for yy in sol.y.T])
    xdd=a/np.cos(p)*al+a/np.cos(p)*np.tan(p)*w*w
    Fx=xdd-g*np.sin(theta); Fy=g*np.cos(theta)
    N=Fx*np.sin(p)+Fy*np.cos(p); T=Fx*np.cos(p)-Fy*np.sin(p)
    return sol.t[-1], w[-1]*a*np.sqrt(2), (np.abs(T)/N).max(), N.min()/g
print("s=%.0fmm P=%.2fmm"%(s*1e3,P*1e3))
print("theta  v_slip(mu=.3)  v_lift_pivot  steps/s@vslip")
for th in [0,2,4,6,8,10,15]:
    t=np.radians(th)
    lo,hi=0.0,2.0
    for _ in range(40):
        m=(lo+hi)/2; _,_,mu,N=face(t,m)
        (lo,hi)=(m,hi) if (mu<0.3 and N>0) else (lo,m)
    print(f"{th:4d}  {lo:8.3f} m/s   {np.sqrt(g*a*np.sqrt(2)*np.cos(t)):.3f}   {lo/P:5.1f}")
# from rest, how many steps until mu>0.3 (lossless)
for th in [1,3,5,8]:
    t=np.radians(th); v=1e-3; n=0
    while True:
        T,v2,mu,N=face(t,v)
        if mu>0.3 or N<0: break
        v=v2; n+=1
    print(f"lossless from rest theta={th}: slips after {n} arches, v={v:.3f}")
# start from rest at valley: time for first arch
for th in [1,2,3,5,8]:
    print(th,"deg first-arch time from v=0.001:",round(face(np.radians(th),1e-3)[0],3),"s")
