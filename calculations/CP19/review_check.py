import numpy as np, json
from scipy.special import j0
from scipy.integrate import simpson
from scipy.fft import fft2,fftshift,fftfreq
from pathlib import Path
# Independent evaluation of the published response formula; reuse only archived source definitions.
R,L,n,W,lam=10.,300.,1.49,32.,.00065
b,core,gamma,soft,hx,hy,m=.95,.08,.09,.065,.97,.24,.003
params=[[(1,.05,.035,.105,.078,.4),(.38,-.065,.09,.034,.028,-.6),(.23,.15,-.055,.032,.042,.2)],[(1,-.035,.08,.08,.13,-.35),(.5,.075,.12,.04,.032,.6),(.3,-.1,-.04,.028,.045,.1)],[(1,.015,-.08,.14,.07,.65),(.42,.13,.025,.03,.033,-.2),(.33,-.075,-.02,.038,.03,.7)]]
def src(x,y,j):
    a=np.zeros_like(x+y)
    for A,cx,cy,sx,sy,t in params[j]:
        u=np.cos(t)*(x-cx)+np.sin(t)*(y-cy);v=-np.sin(t)*(x-cx)+np.cos(t)*(y-cy)
        a+=A*np.exp(-.5*((u/sx)**2+(v/sy)**2))
    return a

def mac(x,y):
    r=np.sqrt(x*x+y*y+core*core)
    return b*r+.5*gamma*(x*x-y*y),b*x/r+gamma*x,b*y/r-gamma*y

def sub(x,y):
    d=(x-hx)**2+(y-hy)**2+soft*soft
    return .5*m*np.log(d),m*(x-hx)/d,m*(y-hy)/d


w=.24; qmax=3/(2*np.pi*w); K=2*np.pi*R**2/(lam*L)
q=np.linspace(0,qmax,1001); P=np.exp(-2*np.pi**2*w*w*q*q)
def calc(M,H,dx):
 t=(np.arange(H)-H/2+.5)*dx; u,v=np.meshgrid(t,t); rr,ind=np.unique(np.hypot(u,v),return_inverse=True); av=np.concatenate([2*np.pi*simpson(j0(2*np.pi*rr[i:i+256,None]*q)*(q*P)[None,:],x=q,axis=1) for i in range(0,len(rr),256)]); A=av[ind].reshape(H,H)
 f=fftshift(fftfreq(H,dx))*lam*L/R; fx,fy=np.meshgrid(f,f)
 det=(np.arange(M)+.5)*24/M-12; X,Y=np.meshgrid(det/R,det/R); out=[]
 for x0,y0 in zip(X.ravel(),Y.ravel()):
  x=x0+u/R; y=y0+v/R; p,a,b=mac(x0,y0); phi=np.pi*(u*u+v*v)/(lam*L)-K*(mac(x,y)[0]-p-a*u/R-b*v/R); ph=sub(x,y)[0]; cx=(np.floor((x*R+16)/.5)*.5+.25-16)/R; cy=(np.floor((y*R+16)/.5)*.5+.25-16)/R; pc,ax,ay=sub(cx,cy); rel=[np.zeros_like(x),ph,pc+ax*(x-cx)+ay*(y-cy),pc,ax*(x-cx)+ay*(y-cy)]
  S=np.stack([src(x0-a+fx,y0-b+fy,j) for j in range(3)])
  vals=[]
  for z in rel:
   F=fftshift(fft2(A*np.exp(1j*(phi-K*z)))); I=abs(F)**2; vals.append(np.sum(S*I,axis=(1,2))/I.sum())
  out.append(vals)
 arr=np.array(out); base,ref,tan,cons,slope=arr.transpose(1,0,2); den=np.linalg.norm(ref-base,axis=0); errors={name:(100*np.linalg.norm(val-ref,axis=0)/den).tolist() for name,val in [('tangent',tan),('constant',cons),('slope',slope)]}; return dict(M=M,H=H,dx_mm=dx,window_mm=H*dx,probe_power_fraction=float(np.sum(A*A)*dx*dx/((1-np.exp(-9))/(4*np.pi*w*w))),errors_pct=errors),arr

rows=[]; arrays=[]
for M,H,dx in [(18,64,.04),(18,128,.02),(18,192,.02),(26,104,.025),(26,208,.0125)]:
    r,a=calc(M,H,dx); rows.append(r); arrays.append(a); print(r,flush=True)
for i,base in [(1,0),(2,0),(4,3)]:
    ref=arrays[base][:,1,:]-arrays[base][:,0,:]
    rows[i]['reference_difference_change_pct_of_original']=(100*np.linalg.norm((arrays[i][:,1,:]-arrays[i][:,0,:])-ref,axis=0)/np.linalg.norm(ref,axis=0)).tolist()
from pathlib import Path
import zipfile
out=Path('ASTRO_PIX_CP19_review_results'); out.mkdir(exist_ok=True)
(out/'review_check.json').write_text(json.dumps(rows,indent=2))
with zipfile.ZipFile('ASTRO_PIX_CP19_review_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    z.write(out/'review_check.json','review_check.json')
print('Results: ASTRO_PIX_CP19_review_results.zip')
