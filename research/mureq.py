import numpy as np
exec(open('tumble.py').read().split('print("s=')[0])
print("theta v_valley -> max mu required over face (no-slip), min N/g")
for th in [0,5,10,20]:
    print(th, [(v, round(face(np.radians(th),v)[2],2)) for v in [0.01,0.1,0.2,0.3,0.4,0.6]])
print("quasi-static start-from-valley mu >= tan(45-theta):",[(t,round(np.tan(np.radians(45-t)),2)) for t in [0,3,5,8,10,15,20,30]])
