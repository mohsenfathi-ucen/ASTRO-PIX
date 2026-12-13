from pathlib import Path
import numpy as np, json, platform, scipy, zipfile
from scipy.special import j0,j1
from scipy.integrate import simpson
from scipy.fft import fft2,fftshift,fftfreq
R,L,n,lam=10.,300.,1.49,.00065
b,c,g,s,m,hx,hy=.95,.08,.09,.065,.003,.97,.24
w=.24; Q=3/(2*np.pi*w); K=2*np.pi*R**2/(lam*L); k=2*np.pi/lam
params=[[(1,.05,.035,.105,.078,.4),(.38,-.065,.09,.034,.028,-.6),(.23,.15,-.055,.032,.042,.2)],[(1,-.035,.08,.08,.13,-.35),(.5,.075,.12,.04,.032,.6),(.3,-.1,-.04,.028,.045,.1)],[(1,.015,-.08,.14,.07,.65),(.42,.13,.025,.03,.033,-.2),(.33,-.075,-.02,.038,.03,.7)]]
def src(x,y):
 result=[]
 for pp in params:
  a=np.zeros_like(x+y)
  for A,cx,cy,sx,sy,t in pp:
   u=np.cos(t)*(x-cx)+np.sin(t)*(y-cy);v=-np.sin(t)*(x-cx)+np.cos(t)*(y-cy);a+=A*np.exp(-.5*((u/sx)**2+(v/sy)**2))
  result.append(a)
 return np.stack(result,axis=-1)
def mac(x,y):
 r=np.sqrt(x*x+y*y+c*c);return b*r+.5*g*(x*x-y*y),b*x/r+g*x,b*y/r-g*y
def pot(x,y):
 d=(x-hx)**2+(y-hy)**2+s*s;return .5*m*np.log(d),m*(x-hx)/d,m*(y-hy)/d
def rel(x,y,p=.5):
 cx=(np.floor((R*x+16)/p)*p+p/2-16)/R;cy=(np.floor((R*y+16)/p)*p+p/2-16)/R
 z,a,b=pot(cx,cy); return z+a*(x-cx)+b*(y-cy)
def probe(H,dx,kind):
 t=(np.arange(H)-H/2+.5)*dx;u,v=np.meshgrid(t,t);rr=np.hypot(u,v)
 if kind=='hard':
  A=Q*j1(2*np.pi*Q*rr)/np.maximum(rr,1e-30);A[rr==0]=np.pi*Q**2;power=np.pi*Q**2
 else:
  q=np.linspace(0,Q,1001);P=np.exp(-2*np.pi**2*w*w*q*q);r,inv=np.unique(rr,return_inverse=True)
  A=np.concatenate([2*np.pi*simpson(j0(2*np.pi*r[i:i+256,None]*q)*(q*P)[None,:],x=q,axis=1) for i in range(0,len(r),256)])[inv].reshape(H,H);power=(1-np.exp(-9))/(4*np.pi*w*w)
 return u,v,A,float(np.sum(A*A)*dx*dx/power)
def fft_test(M,H,dx,kind):
 u,v,A,frac=probe(H,dx,kind); f=fftshift(fftfreq(H,dx))*lam*L/R;fx,fy=np.meshgrid(f,f);d=(np.arange(M)+.5)*24/M/R-1.2;out=[]; geo=[]
 for x0 in d:
  for y0 in d:
   x=x0+u/R;y=y0+v/R;z,a,b=mac(x0,y0); phase=np.pi*(u*u+v*v)/(lam*L)-K*(mac(x,y)[0]-z-a*u/R-b*v/R); S=src(x0-a+fx,y0-b+fy); vals=[]
   for p in (np.zeros_like(x),pot(x,y)[0],rel(x,y)):
    I=abs(fftshift(fft2(A*np.exp(1j*(phase-K*p)))))**2;vals.append(np.sum(I[:,:,None]*S,axis=(0,1))/I.sum())
   out.append(vals);_,ah,bh=pot(x0,y0);geo.append([src(x0-a,y0-b),src(x0-a-ah,y0-b-bh)])
 arr=np.array(out);B,C,T=arr.transpose(1,0,2);G=np.array(geo);D=G[:,1,:]-G[:,0,:];den=np.linalg.norm(C-B,axis=0);dg=np.linalg.norm(D,axis=0)
 return dict(M=M,H=H,dx_mm=dx,kind=kind,probe_power_fraction=frac,facet_error_pct=(100*np.linalg.norm(T-C,axis=0)/den).tolist(),continuous_vs_geometric_diff_error_pct=(100*np.linalg.norm(C-B-D,axis=0)/dg).tolist()),arr

def rs_test(H=64,dx=.04):
 # Independent direct quadrature at selected probes. Same thin screens and ideal relay; source quadrature at native Fourier frequencies.
 u,v,A,frac=probe(H,dx,'gaussian');u=u.ravel();v=v.ravel();A=A.ravel();power=np.sum(A*A)*dx*dx
 points=[(.97,.24),(.9,.24),(1.04,.24),(.97,.17),(.97,.31),(-.95,0),(0,.95),(0,-.95),(.5,.5)]
 out=[];df=1/(H*dx);f=fftshift(fftfreq(H,dx))
 for x0,y0 in points:
  x=x0+u/R;y=y0+v/R;z,a,b=mac(x0,y0);bx=x0-a;by=y0-b;fx,fy=np.meshgrid(f,f);S=src(bx+lam*L/R*fx,by+lam*L/R*fy).reshape(-1,3); mask=np.max(S,axis=1)>1e-10;qx=fx.ravel()[mask];qy=fy.ravel()[mask];S=S[mask]
  ph=np.array([np.zeros_like(x),pot(x,y)[0],rel(x,y)]); E=A[:,None]*np.exp(-1j*K*(mac(x,y)[0]-z)[:,None]-1j*K*ph.T);acc=np.zeros((2,3,3))
  for i in range(0,len(qx),64):
   sl=slice(i,i+64);dx0=R*(x0-bx)-lam*L*qx[sl];dy0=R*(y0-by)-lam*L*qy[sl];r0=np.sqrt(L*L+dx0**2+dy0**2);delta=2*dx0[:,None]*u+2*dy0[:,None]*v+u*u+v*v;r=np.sqrt(r0[:,None]**2+delta);dr=delta/(r+r0[:,None]);
   exact=np.exp(1j*k*dr)*(L/r)**2*(1+1j/(k*r));fres=np.exp(1j*k*delta/(2*L))
   for j,kernel in enumerate((fres,exact)):
    F=kernel@E*dx*dx;acc[j]+=np.einsum('qd,qs->ds',abs(F)**2,S[sl])*df**2/power
  out.append(acc)
 arr=np.array(out);D=arr[:,:,1,:]-arr[:,:,0,:];den=np.linalg.norm(D[:,0,:],axis=0)
 return dict(H=H,dx_mm=dx,points=points,relative_RS_vs_Fresnel_continuous_delta_pct=(100*np.linalg.norm(D[:,1,:]-D[:,0,:],axis=0)/den).tolist(),fresnel_facet_error_pct=(100*np.linalg.norm(arr[:,0,2,:]-arr[:,0,1,:],axis=0)/den).tolist(),RS_facet_error_pct=(100*np.linalg.norm(arr[:,1,2,:]-arr[:,1,1,:],axis=0)/np.linalg.norm(D[:,1,:],axis=0)).tolist(),note='Same thin screens and ideal relay; nine selected probes. Not full-device or sidewall validation.'),arr

def geometry():
 p=.5; centers=np.arange(-16+p/2,16,p);X,Y=np.meshgrid(centers,centers);z,a,b=pot(X/R,Y/R);f=-R**2/(L*(n-1));h=f*z;gx=f*a/R;gy=f*b/R;corners=np.stack([h+gx*dx+gy*dy for dx in (-p/2,p/2) for dy in (-p/2,p/2)]);jumps=[]
 for dy in (-p/2,p/2):jumps.append(abs((h[:,:-1]+gx[:,:-1]*p/2+gy[:,:-1]*dy)-(h[:,1:]-gx[:,1:]*p/2+gy[:,1:]*dy)).ravel())
 for dx in (-p/2,p/2):jumps.append(abs((h[:-1,:]+gy[:-1,:]*p/2+gx[:-1,:]*dx)-(h[1:,:]-gy[1:,:]*p/2+gx[1:,:]*dx)).ravel())
 j=np.concatenate(jumps);maxs=float(np.max(np.hypot(gx,gy)));return dict(facets=4096,sag_range_um=float(np.ptp(corners)*1000),max_slope_rad_approx=maxs,max_exact_slope_angle_rad=float(np.arctan(maxs)),max_paraxial_subhalo_deflection_rad=(n-1)*maxs,pupil_NA=lam*Q,max_boundary_jump_nm=float(j.max()*1e6),median_boundary_endpoint_jump_nm=float(np.median(j)*1e6),facet_Fresnel_number=(p/2)**2/(lam*L))

def main():
 out=Path('CP21_results');out.mkdir(exist_ok=True);report={'geometry':geometry(),'fft':[],'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__};print(report['geometry'],flush=True)
 for M,H,dx,kind in [(18,128,.02,'gaussian'),(18,128,.02,'hard'),(18,256,.02,'hard')]:
  row,arr=fft_test(M,H,dx,kind);report['fft'].append(row);np.save(out/('fft_'+kind+'_'+str(H)+'.npy'),arr);(out/'summary.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
 row,arr=rs_test();report['rs']=row;np.save(out/'rs.npy',arr);(out/'summary.json').write_text(json.dumps(report,indent=2));print(row,flush=True)
 with zipfile.ZipFile('ASTRO_PIX_CP21_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(out.iterdir()):z.write(f,f.name)
if __name__=='__main__':main()
