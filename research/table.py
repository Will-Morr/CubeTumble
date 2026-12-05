import numpy as np
exec(open('tumble.py').read().split('print("s=')[0])
print("th drop/arch dv2/arch  N_to_0.42  N_to_0.65  t_first  mu_start")
for th in [1,2,3,5,8,10,15,20]:
    r=np.radians(th); dv2=1.5*g*P*np.sin(r)
    print(f"{th:3d} {P*np.sin(r)*1e3:5.2f}mm {dv2:.4f}  {0.42**2/dv2:5.1f}  {0.65**2/dv2:5.1f}  {face(r,1e-3)[0]:.2f}s  {np.tan(np.radians(45-th)):.2f}")
