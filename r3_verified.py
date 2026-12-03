import numpy as np, json
from scipy.optimize import brentq
T=2.0; N=201; t=np.linspace(0,T,N)
sig=0.05; tau=0.05; w1=1.05; phi=0.3
def J_of(d,rho1=0.8,rho2=0.75):
    cols=[]
    for rho,w in [(rho1,w1),(rho2,w1+d)]:
        e=np.stack([-np.sin(w*t+phi),np.cos(w*t+phi)],axis=1)
        cols+=[((rho*t)[:,None]*e).reshape(-1),(rho*e).reshape(-1)]
    return np.stack(cols,axis=1)
D=np.diag([tau]*4)
def stat(d):
    J=J_of(d); F=J.T@J/sig**2
    s=np.linalg.svd(J,compute_uv=False)
    condJ=s[0]/s[-1]; condF_eig=np.linalg.cond(F); lminT=np.linalg.eigvalsh(D@F@D)[0]
    return condJ, condJ**2, condF_eig, lminT

# R2 临界：lam_min(Ft)=1
f=lambda d: np.linalg.eigvalsh(D@(J_of(d).T@J_of(d)/sig**2)@D)[0]-1
print('f(0.01)=',f(0.01),'f(1)=',f(1))
dR2=brentq(f,0.01,1.0)
cJ,cJ2,cFe,lT=stat(dR2)
print(f'R2 临界：Δω*={dR2:.4f} rad/s, sep={dR2*T*0.8/sig:.2f}, cond(J)²={cJ2:.3e}, 本征值比 cond(F)={cFe:.3e}')

# R3 临界：cond(J)²=1e16（稳定路径）
g=lambda d: np.linalg.svd(J_of(d),compute_uv=False)[0]/np.linalg.svd(J_of(d),compute_uv=False)[-1]-1e8
lo,hi=1e-12,1e-2
print('g(lo),g(hi)=',g(lo),g(hi))
dR3=brentq(g,lo,hi)
cJ,cJ2,cFe,lT=stat(dR3)
print(f'R3 临界（cond(J)²=1e16）：Δω*={dR3:.3e}, sep={dR3*T*0.8/sig:.3e}, 本征值比 cond(F)={cFe:.3e}, λmin(F̃)={lT:.3e}')

print('\n扫描（SVD 路径）')
print('d, cond(J)^2, cond(F)本征值比, λmin(F̃)')
for d in [1e-1,1e-2,1e-3,1e-6,1e-7,1e-8,1e-9,1e-10]:
    print(d, *[f'{v:.3e}' for v in stat(d)[1:]])
