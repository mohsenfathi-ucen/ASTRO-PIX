import numpy as np, json
from scipy.special import j0
from scipy.integrate import simpson
from scipy.fft import fft2,fftshift,fftfreq
from pathlib import Path
# Independent evaluation of the published response formula; reuse only archived source definitions.
srcfile=Path(__file__).parent/'historical/cp13/cp13.py'
exec(srcfile.read_text().split('from scipy.special import j0')[0].split('out=Path')[1].split('\n',1)[1])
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
if __name__=='__main__':
 rows=[]; arrays=[]
 for M,H,dx in [(18,64,.04),(18,128,.02),(18,192,.02)]:
  r,a=calc(M,H,dx); rows.append(r); arrays.append(a); print(r,flush=True)
 for i in [1,2]:
  den=np.linalg.norm(arrays[0][:,1,:]-arrays[0][:,0,:],axis=0); rows[i]['reference_difference_change_pct_of_original']= (100*np.linalg.norm((arrays[i][:,1,:]-arrays[i][:,0,:])-(arrays[0][:,1,:]-arrays[0][:,0,:]),axis=0)/den).tolist()
 Path(__file__).with_name('review_check.json').write_text(json.dumps(rows,indent=2))
