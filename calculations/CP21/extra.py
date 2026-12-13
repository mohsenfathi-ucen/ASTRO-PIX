from test import *

def alternative_test(M=18,H=128,dx=.02):
 u,v,A,frac=probe(H,dx,'gaussian');f=fftshift(fftfreq(H,dx))*lam*L/R;fx,fy=np.meshgrid(f,f);d=(np.arange(M)+.5)*24/M/R-1.2;out=[]
 for x0 in d:
  for y0 in d:
   x=x0+u/R;y=y0+v/R;z,a,b=mac(x0,y0);phase=np.pi*(u*u+v*v)/(lam*L)-K*(mac(x,y)[0]-z-a*u/R-b*v/R);S=src(x0-a+fx,y0-b+fy);smooth=pot(x,y)[0];p=.5;cx=(np.floor((R*x+16)/p)*p+p/2-16)/R;cy=(np.floor((R*y+16)/p)*p+p/2-16)/R;z,a,b=pot(cx,cy);tx=x-cx;ty=y-cy;d2=(cx-hx)**2+(cy-hy)**2+s*s;tan=z+a*tx+b*ty;quad=tan+.5*m*((tx*tx+ty*ty)/d2-2*((cx-hx)*tx+(cy-hy)*ty)**2/d2**2);fac=-R**2/(L*(n-1)); vals=[]
   for surf in (np.zeros_like(x),smooth,tan,quad,np.round(fac*smooth/.00001)*.00001/fac,np.round(fac*smooth/.00002)*.00002/fac,np.round(fac*smooth/.00005)*.00005/fac):
    I=abs(fftshift(fft2(A*np.exp(1j*(phase-K*surf)))))**2;vals.append(np.sum(I[:,:,None]*S,axis=(0,1))/I.sum())
   out.append(vals)
 arr=np.array(out);B,C=arr.transpose(1,0,2)[:2];den=np.linalg.norm(C-B,axis=0)
 return dict(M=M,H=H,dx_mm=dx,results_pct={name:(100*np.linalg.norm(arr[:,i,:]-C,axis=0)/den).tolist() for i,name in enumerate(['tangent','quadratic','continuous_10nm','continuous_20nm','continuous_50nm'],2)},note='Ideal quadratic Taylor facets; 3 vs 6 polynomial coefficients, no fabrication comparison. Quantized continuous height sampled at screen step, zero-reference quantization, no lateral fabrication blur.'),arr

def direct_fft_check():
 H=64;dx=.04;u,v,A,frac=probe(H,dx,'gaussian');f=fftshift(fftfreq(H,dx))*lam*L/R;fx,fy=np.meshgrid(f,f);arr=np.load('CP21_results/rs.npy');points=json.loads(Path('CP21_results/summary.json').read_text())['rs']['points'];out=[]
 for x0,y0 in points:
  x=x0+u/R;y=y0+v/R;z,a,b=mac(x0,y0);phase=np.pi*(u*u+v*v)/(lam*L)-K*(mac(x,y)[0]-z-a*u/R-b*v/R); S=src(x0-a+fx,y0-b+fy);vals=[]
  for surf in (np.zeros_like(x),pot(x,y)[0],rel(x,y)):
   I=abs(fftshift(fft2(A*np.exp(1j*(phase-K*surf)))))**2;vals.append(np.sum(I[:,:,None]*S,axis=(0,1))/I.sum())
  out.append(vals)
 out=np.array(out);return dict(max_absolute_brightness_difference=float(abs(out-arr[:,0]).max()),max_relative_to_peak=float(abs(out-arr[:,0]).max()/abs(out).max()))

def extra_main():
 out=Path('CP21_results'); report=json.loads((out/'summary.json').read_text()); row,arr=alternative_test();report['alternatives']=row;np.save(out/'alternatives.npy',arr);print(row,flush=True)
 row,arr=fft_test(18,384,.02,'hard');report['fft'].append(row);np.save(out/'fft_hard_384.npy',arr);print(row,flush=True)
 row,arr=fft_test(18,256,.01,'hard');report['fft'].append(row);np.save(out/'fft_hard_256_finer.npy',arr);print(row,flush=True)
 report['direct_fft_check']=direct_fft_check();print(report['direct_fft_check'],flush=True);(out/'summary.json').write_text(json.dumps(report,indent=2));
 with zipfile.ZipFile('ASTRO_PIX_CP21_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(out.iterdir()):z.write(f,f.name)
if __name__=='__main__':extra_main()
