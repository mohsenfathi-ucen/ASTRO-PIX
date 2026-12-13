from pathlib import Path
import numpy as np, json, csv, zipfile, platform
from scipy.fft import fft2, fftshift, fftfreq
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('CP10_results');out.mkdir(exist_ok=True)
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

def err(a,d):return float(np.linalg.norm(a-d)/np.linalg.norm(d))

def calculate(M,dx,H,waists,grids,offset=0.,errors=False):
    # Reciprocal Gaussian relay probe on the plate. Demodulate the macro linear carrier exactly.
    q=(np.arange(M)+.5+offset)*29/M-14.5
    X,Y=np.meshgrid(q,q);xf=X.ravel();yf=Y.ravel();size=len(xf)
    t=(np.arange(H)-H//2)*dx;u,v=np.meshgrid(t,t);K=2*H
    f=fftshift(fftfreq(K,dx))*lam*L;fx,fy=np.meshgrid(f,f)
    phase=-2*np.pi*R*R/(lam*L);chirp=np.pi*(u*u+v*v)/(lam*L)
    weights={w:np.exp(-.5*(u*u+v*v)/w**2) for w in waists}
    _,ax0,ay0=mac(xf/R,yf/R);_,ax1,ay1=sub(xf/R,yf/R)
    bx=xf/R-ax0;by=yf/R-ay0
    ray=np.stack([src(bx-ax1,by-ay1,j)-src(bx,by,j) for j in range(3)],axis=1)
    keys=['base','smooth']+['%s%d'%(kind,N) for N in grids for kind in ['tangent','reset','constant']]
    if errors:
        keys+=['h%d_%d'%(s,r) for s in [20,50,100] for r in range(3)]
        rng=np.random.default_rng(7239);height=[rng.standard_normal((64,64)) for _ in range(3)]
    outputs={w:{key:np.zeros((size,3)) for key in keys} for w in waists};maxparse=0.
    for start in range(0,size,48):
        sl=slice(start,min(start+48,size))
        x=(xf[sl,None,None]+u)/R;y=(yf[sl,None,None]+v)/R
        a0,_,_=mac(x,y);pc,acx,acy=mac(xf[sl,None,None]/R,yf[sl,None,None]/R)
        pm=phase*(a0-pc-acx*u/R-acy*v/R)+chirp
        psub,_,_=sub(x,y);psub0=sub(xf[sl,None,None]/R,yf[sl,None,None]/R)[0]
        ph={'base':pm,'smooth':pm+phase*(psub-psub0)}
        for N in grids:
            pitch=W/N;ix=np.clip(np.floor((x*R+W/2)/pitch).astype(int),0,N-1);iy=np.clip(np.floor((y*R+W/2)/pitch).astype(int),0,N-1)
            cx=((ix+.5)*pitch-W/2)/R;cy=((iy+.5)*pitch-W/2)/R
            p0,ax,ay=sub(cx,cy);tilt=ax*(x-cx)+ay*(y-cy)
            ph['tangent%d'%N]=pm+phase*(p0+tilt-psub0);ph['reset%d'%N]=pm+phase*tilt;ph['constant%d'%N]=pm+phase*(p0-psub0)
            if errors and N==64:
                for s in [20,50,100]:
                    for r in range(3):ph['h%d_%d'%(s,r)]=ph['tangent64']+2*np.pi*(n-1)/lam*(s*1e-6)*height[r][iy,ix]
        S=[src(bx[sl,None,None]+fx/R,by[sl,None,None]+fy/R,j) for j in range(3)]
        for w,A in weights.items():
            norm=float(np.sum(A*A)*K*K)
            for key,p in ph.items():
                F=fftshift(fft2(A*np.exp(1j*p),s=(K,K),axes=(-2,-1),workers=2),axes=(-2,-1));I=abs(F)**2/norm
                maxparse=max(maxparse,float(np.max(abs(I.sum(axis=(-2,-1))-1))))
                for j in range(3):outputs[w][key][sl,j]=np.sum(I*S[j],axis=(-2,-1))
    return outputs,ray,q,maxparse

def metrics(outputs,ray):
    rows=[]
    for w,vals in outputs.items():
        ref=vals['smooth']-vals['base']
        for key,v in vals.items():
            if key=='base':continue
            d=v-vals['base']
            for j in range(3):rows.append(dict(waist_mm=w,design=key,source=j+1,error_wave=err(d[:,j],ref[:,j]),error_ray=err(d[:,j],ray[:,j]),amplitude=float(np.dot(d[:,j],ref[:,j])/np.dot(ref[:,j],ref[:,j]))))
    return rows

def gaussian_control(w):
    dx=.0125;H=192;K=2*H;t=(np.arange(H)-H//2)*dx;u,v=np.meshgrid(t,t);f=fftshift(fftfreq(K,dx))*lam*L
    A=np.exp(-.5*(u*u+v*v)/w**2+1j*np.pi*(u*u+v*v)/(lam*L));F=fftshift(fft2(A,s=(K,K)));P=abs(F)**2/(np.sum(abs(A)**2)*K*K)
    measured=np.sqrt(np.sum(P*f[None,:]**2));expected=np.sqrt((w*w+(lam*L/(2*np.pi*w))**2)/2)
    return float(measured),float(expected),float(abs(measured/expected-1))

def save(name,data):
    with (out/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
# Save each completed stage independently.
coarse,ray,q,pc=calculate(40,.04,50,[.08,.16,.24],[64]);rows=metrics(coarse,ray);save('coarse',rows)
score={w:max(max(r['error_wave']/.20,r['error_ray']/.25) for r in rows if r['waist_mm']==w and r['design']=='tangent64') for w in coarse}
w=min(score,key=score.get);print('coarse',score,'selected',w,flush=True)
fine,rf,qf,pf=calculate(64,.025,80,[w],[64]);fr=metrics(fine,rf);save('refinement',fr);print('fine',fr,flush=True)
np.savez_compressed(out/'refined_images.npz',q_mm=qf,ray=rf,**fine[w])
extra,re,qe,pe=calculate(40,.04,50,[w],[32,64,128],offset=.21,errors=True);er=metrics(extra,re);save('sensitivity',er);print('extra done',flush=True)
gc=[gaussian_control(v) for v in [.08,.16,.24]];assert max(x[2] for x in gc)<1e-4
assert max(pc,pf,pe)<1e-10
assert np.array_equal(fine[w]['base']-fine[w]['base'],np.zeros_like(rf))
lookup={(r['waist_mm'],r['design'],r['source']):r for r in rows}
refdiff=max(abs(r[k]-lookup[(r['waist_mm'],r['design'],r['source'])][k]) for r in fr for k in ['error_wave','error_ray'] if r['design']=='tangent64')
q64=(np.arange(64)+.5)*W/64-W/2;x,y=np.meshgrid(q64,q64);p,ax,ay=sub(x/R,y/R);h=-R*R/L*p/(n-1)*1000;h-=h.min();sx=-R/L*ax/(n-1);sy=-R/L*ay/(n-1)
np.savetxt(out/'nominal_tangent_facets.csv',np.stack([x.ravel(),y.ravel(),h.ravel(),sx.ravel(),sy.ravel()],axis=1),delimiter=',',header='x_mm,y_mm,center_sag_um,dh_dx,dh_dy',comments='')
summary=dict(model='scalar reciprocal Fresnel screen with ideal Gaussian-apodized relay; co-located thin phase plates; no reflection, vector fields, physical relay prescription or wall scattering',chosen_waist_mm=w,coarse_score=score,refinement_max_abs_delta=refdiff,gaussian_control=gc,parseval_max_error=max(pc,pf,pe),height_range_um=float(h.max()),max_slope_deg=float(np.degrees(np.arctan(np.hypot(sx,sy))).max()),gate_pass=bool(max(r['error_wave'] for r in fr if r['design']=='tangent64')<=.2 and max(r['error_ray'] for r in fr if r['design']=='tangent64')<=.25 and refdiff<=.03),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
plt.rcParams.update({'font.family':'serif','font.size':11})
ref=fine[w]['smooth']-fine[w]['base'];a=fine[w]['tangent64']-fine[w]['base'];reset=fine[w]['reset64']-fine[w]['base'];lim=np.max(np.abs(ref[:,0]));extent=[qf[0],qf[-1],qf[0],qf[-1]]
fig,axes=plt.subplots(1,4,figsize=(13,3.7),constrained_layout=True)
for i,(ax,z,title) in enumerate(zip(axes,[rf[:,0],ref[:,0],a[:,0],reset[:,0]],['Geometric target','Continuous wave','Tangent facets','Reset-piston facets'])):
    im=ax.imshow(z.reshape(len(qf),len(qf)),origin='lower',extent=extent,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(title,fontsize=10);ax.set_xlabel('x (mm)');ax.set_ylabel('y (mm)' if i==0 else '')
fig.colorbar(im,ax=axes,shrink=.76,label='Differential brightness (arb. units)');fig.savefig(out/'residuals.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for k,lab in [('smooth','Continuous'),('tangent64','Tangent facets'),('reset64','Reset piston'),('constant64','Constant phase')]:
    v=[max(r['error_ray'] for r in rows if r['waist_mm']==w0 and r['design']==k) for w0 in sorted(coarse)];axes[0].plot(sorted(coarse),v,marker='o',label=lab)
axes[0].set(xlabel='Relay amplitude waist (mm)',ylabel='Worst residual error vs geometric');axes[0].legend(fontsize=8)
for j in range(1,4):
    v=[max(r['error_wave'] for r in er if r['source']==j and r['design'].startswith('h%d_'%s)) for s in [20,50,100]];axes[1].plot([20,50,100],v,marker='o',label='Source %d'%j)
axes[1].set(xlabel='Facet height error RMS (nm)',ylabel='Worst of 3 seeds vs continuous wave');axes[1].legend(fontsize=8)
fig.savefig(out/'tradeoff.png',dpi=180);plt.close(fig)
with zipfile.ZipFile('CP10_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):z.write(f,str(f))
