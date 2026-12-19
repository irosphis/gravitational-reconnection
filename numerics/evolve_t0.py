"""Short-time ADM numerical experiment for a Killing-symmetric vacuum initial geometry.

It solves the nonlinear 2D Hamiltonian constraint and then evolves 3+1 ADM in
geodesic slicing (lapse=1, shift=0) with z-independent fields.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.fft import dstn, idstn
from scipy.special import expit

ROOT=Path(__file__).parent
ROOT.mkdir(exist_ok=True)
# [N,N] spatial grid on square
N = 241  # paper grid for imported step() and the movie
if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 241
R=1.5
x=np.linspace(-R,R,N); y=x.copy()
dx=x[1]-x[0]
xx,yy=np.meshgrid(x,y,indexing='ij')
KAPPA=1.0; EPS=0.10; A0=0.8; H=0.16
phi=.5*KAPPA*(xx**2-yy**2)
ell0=np.exp(phi)
sigma0=-.5*phi**2

s=(xx**2+yy**2)/A0**2
chi=np.zeros_like(s)
chi_prime=np.zeros_like(s)
chi[s<=.25]=1
mid=(s>.25)&(s<1)
u=(s[mid]-.25)/.75
v=(1/u - 1/(1-u))
cm=expit(v)
chi[mid]=cm
chip=cm*(1-cm)*(-1/u**2-1/(1-u)**2)/.75
chi_prime[mid]=chip
# A = epsilon*a(x,y) dy
a=xx*chi
ax=chi+xx*chi_prime*2*xx/A0**2
# solve discrete Δ w = -C exp(-2w), zero Dirichlet boundary
C=(EPS**2/4)*np.exp(2*phi+phi**2)*ax**2
n=N-2
freq=np.arange(1,n+1)
lambda1=(-4/dx**2)*np.sin(np.pi*freq/(2*(n+1)))**2
LAP_EIG=lambda1[:,None]+lambda1[None,:]

def poisson(F):
    Fhat=dstn(F[1:-1,1:-1],type=1,norm='ortho')
    ans=idstn(Fhat/LAP_EIG,type=1,norm='ortho')
    out=np.zeros_like(F);out[1:-1,1:-1]=ans
    return out
w=np.zeros_like(xx)
for it in range(500):
    nextw=poisson(-C*np.exp(-2*w))
    error=np.max(np.abs(nextw-w))
    w=nextw
    if error<1e-12: break
sigma=sigma0+w
if __name__ == '__main__':
    print('grid',N,'h=',dx,'w_solver_iterations=',it+1,'wmax=',np.max(w),'error=',error,flush=True)

# initialize metric and k in 3 spatial coordinates x, y, z
qxy=np.exp(2*sigma)
Ay=EPS*a
metric=np.zeros((N,N,3,3)); extr=np.zeros_like(metric)
metric[...,0,0]=qxy
metric[...,1,1]=qxy+ell0**2*Ay**2
metric[...,2,2]=ell0**2
metric[...,1,2]=metric[...,2,1]=ell0**2*Ay
# k_ij = H/ell theta_i theta_j with theta_z=ell, theta_y=ell*Ay
extr[...,2,2]=H*ell0
extr[...,1,2]=extr[...,2,1]=H*ell0*Ay
extr[...,1,1]=H*ell0*Ay**2

# spatial derivatives of 3d tensors with K-symmetry (z-deriv=0)
def derivatives(arr):
    d1=np.gradient(arr, dx, axis=0, edge_order=2)
    d2=np.gradient(arr, dx, axis=1, edge_order=2)
    return np.stack([d1,d2,np.zeros_like(arr)],axis=2)

def ricci(g):
    gi=np.linalg.inv(g)
    dg=derivatives(g)  # [N,N,deriv,i,j]
    S=np.empty_like(dg)
    for ll in range(3):
        for i in range(3):
            for j in range(3):
                S[...,ll,i,j]=dg[...,i,ll,j]+dg[...,j,ll,i]-dg[...,ll,i,j]
    G=.5*np.einsum('...kl,...lij->...kij',gi,S,optimize=True)
    dG=derivatives(G)  # [N,N,deriv,k,i,j]
    Ric=np.zeros_like(g)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                Ric[...,i,j]+=dG[...,k,k,i,j]-dG[...,j,k,i,k]
                Ric[...,i,j]+=G[...,k,i,j]*np.trace(G[..., :,k,:],axis1=-2,axis2=-1)
                for ll in range(3):
                    Ric[...,i,j]-=G[...,k,i,ll]*G[...,ll,j,k]
    Ric=.5*(Ric+Ric.swapaxes(-1,-2))
    return Ric,gi

def rhs(g,k):
    R,gi=ricci(g)
    tr=np.einsum('...ij,...ij->...',gi,k)
    kig=np.einsum('...ik,...kl,...lj->...ij',k,gi,k)
    kdot=-R+2*kig-tr[...,None,None]*k
    return 2*k,kdot

def constraints(g,k):
    R,gi=ricci(g)
    tr=np.einsum('...ij,...ij->...',gi,k)
    kk=np.einsum('...ij,...jk,...kl,...li->...',gi,k,gi,k)
    ham=np.einsum('...ij,...ij->...',gi,R)+tr**2-kk
    return ham, np.max(np.abs(ham[5:-5,5:-5]))

metric0=metric.copy();extr0=extr.copy()
if __name__ == '__main__':
    ham0,herr0=constraints(metric,extr)
    print('initial Hamiltonian residual max inner:',herr0,'L2 inner:',np.sqrt(np.mean(ham0[10:-10,10:-10]**2)),flush=True)
    for rad in [.25,.4,.55,.7,.9,1.2]:
     mask=(xx**2+yy**2)<rad**2
     print(' radius',rad, 'constraint rms', np.sqrt(np.mean(ham0[mask]**2)), 'max',np.max(np.abs(ham0[mask])), flush=True)
    ixerr=np.unravel_index(np.argmax(np.abs(ham0[5:-5,5:-5])),ham0[5:-5,5:-5].shape);print('peak max location',x[ixerr[0]+5],y[ixerr[1]+5], flush=True)

# RK2 with fixed outer grid layers.
initials=(metric0.copy(),extr0.copy())
LAYER=4

def set_boundary(g,k):
    # Hold the outer four layers at their initial values.
    for obj,ref in [(g,metric0),(k,extr0)]:
      obj[:LAYER]=ref[:LAYER];obj[-LAYER:]=ref[-LAYER:]
      obj[:,:LAYER]=ref[:,:LAYER];obj[:,-LAYER:]=ref[:,-LAYER:]
    return g,k

def step(g,k,dt):
    f1,g1=rhs(g,k)
    gm,km=set_boundary(g+dt/2*f1,k+dt/2*g1)
    f2,g2=rhs(gm,km)
    return set_boundary(g+dt*f2,k+dt*g2)

def evolve_steps(times):
    """Yield fresh RK2 solutions at consecutive requested times, starting at t=0."""
    g, k = metric0.copy(), extr0.copy()
    prev = 0.
    yield prev, g, k
    for t in times:
        if not (prev < t <= prev + .003000000001):
            raise ValueError("Expected increasing times with step at most 0.003")
        g, k = step(g, k, t - prev)
        yield t, g, k
        prev = t


if __name__ == '__main__':
    T=.09
    DT=.003
    num=int(round(T/DT));DT=T/num
    saved={0:(metric0,extr0)}
    SELECTION=set(range(1,num+1))
    t_start=time.time()
    for sign in [1]:
       g,k=metric0.copy(),extr0.copy()
       for stepno in range(num):
           g,k=step(g,k,sign*DT)
           if stepno+1 in SELECTION:
               saved[round(sign*(stepno+1)*DT,6)]=(g.copy(),k.copy())
       saved[sign*T]=(g.copy(),k.copy())
       ham,herr=constraints(g,k)
       print('t=',sign*T,'min det',np.linalg.det(g[5:-5,5:-5]).min(),'ham max center',np.max(np.abs(ham[(xx**2+yy**2)<.9**2])),'ham rms center',np.sqrt(np.mean(ham[(xx**2+yy**2)<.9**2]**2)),flush=True)
    print('elapsed',time.time()-t_start,flush=True)

    # store full final slices and diagnostic physical quantities
    OUTDIR=ROOT/f'N{N}'
    OUTDIR.mkdir(exist_ok=True)
    out={'initial_sigma_model':'-phi**2/2+w','N':N,'R':R,'dx':dx,'eps':EPS,'H':H,'kappa':KAPPA,'a0':A0,'T':T,'w_max':float(w.max()),'Hamiltonian_max_inner_initial':float(herr0)}
    for tval in sorted(k for k in saved if isinstance(k,(float,int))):
        g,k=saved[tval]
        ell=np.sqrt(g[...,2,2])
        Amx=g[...,0,2]/g[...,2,2]
        Amy=g[...,1,2]/g[...,2,2]
        ellx=np.gradient(ell,dx,axis=0,edge_order=2)
        elly=np.gradient(ell,dx,axis=1,edge_order=2)
        bz=np.gradient(Amy*ell,dx,axis=0,edge_order=2)-np.gradient(Amx*ell,dx,axis=1,edge_order=2)
        p=OUTDIR/f'slice_{tval:+.3f}.npz'
        np.savez_compressed(p, x=x,y=y,ell=ell,ellx=ellx,elly=elly,bz=bz,metric=g,k=k,Amx=Amx,Amy=Amy)
        ix=N//2
        out[f'ell_center_{tval:+.3f}']=float(ell[ix,ix])
        out[f'bz_center_{tval:+.3f}']=float(bz[ix,ix])
        if abs(tval)>1e-10:
            ham,_=constraints(g,k)
            out[f'ham_rms_r09_{tval:+.3f}']=float(np.sqrt(np.mean(ham[(xx**2+yy**2)<.9**2]**2)))
    print('center ell values', {k:v for k,v in out.items() if k.startswith('ell_center')},flush=True)
    (OUTDIR/'diagnostics.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
    print('saved',ROOT,flush=True)
