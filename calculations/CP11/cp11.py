from pathlib import Path
import numpy as np, json, csv, zipfile, platform
from scipy.fft import fft2, fftshift, fftfreq
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('CP11_results');out.mkdir(exist_ok=True)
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

from scipy.special import j0
from scipy.integrate import simpson
w=.24; qmax=3/(2*np.pi*w); NA=lam*qmax; scale=2*np.pi*R*R/(lam*L)
qr=np.linspace(0,qmax,501); P=np.exp(-2*np.pi**2*w*w*qr**2); power=2*np.pi*simpson(qr*P**2,x=qr)
def pot(x,y,p=(0,0,0)):
    mm=m*(1+p[0]); xx=x-hx-.05*p[1]; yy=y-hy-.05*p[2]; d=xx**2+yy**2+soft**2
    return .5*mm*np.log(d),mm*xx/d,mm*yy/d
def deriv(x,y):
    p,ax,ay=pot(x,y); return [p,-.05*ax,-.05*ay]
def solve(M,dx,H,stress=False,slmonly=False):
    t=(np.arange(H)-H//2+.5)*dx;u,v=np.meshgrid(t,t);rr,idx=np.unique(np.hypot(u,v),return_inverse=True);av=np.empty(len(rr))
    for i in range(0,len(rr),1000):av[i:i+1000]=2*np.pi*simpson(j0(2*np.pi*rr[i:i+1000,None]*qr)*(qr*P)[None,:],x=qr,axis=1)
    A=av[idx].reshape(u.shape);frac=float(np.sum(A*A)*dx*dx/power);norm=np.sum(A*A)*H*H
    f=fftshift(fftfreq(H,dx))*lam*L;fx,fy=np.meshgrid(f,f)
    q=(np.arange(M)+.5)*24/M-12;X,Y=np.meshgrid(q,q);xx=X.ravel();yy=Y.ravel();size=len(xx)
    keys=['base','smooth','slm'] if slmonly else ['base','smooth','slm','tangent']+['d%d'%k for k in range(3)]+['fd%d'%k for k in range(3)]
    if stress:keys+=['h%d_%d'%(s,r) for s in [10,20,50] for r in range(3)]
    vals={k:np.zeros((size,3)) for k in keys};maxparse=0.
    rng=np.random.default_rng(1107);he=rng.standard_normal((3,64,64));he-=he.mean(axis=(1,2),keepdims=True);he/=he.std(axis=(1,2),keepdims=True)
    for i in range(0,size,12):
        sl=slice(i,min(i+12,size));X0=xx[sl,None,None]/R;Y0=yy[sl,None,None]/R;x=X0+u/R;y=Y0+v/R
        a0,_,_=mac(x,y);pc,acx,acy=mac(X0,Y0);pm=-scale*(a0-pc-acx*u/R-acy*v/R)+np.pi*(u*u+v*v)/(lam*L)
        psub=pot(x,y)[0];p0=pot(X0,Y0)[0];bx=X0-acx;by=Y0-acy
        S=np.stack([src(bx+fx/R,by+fy/R,j) for j in range(3)],axis=-1)
        def ft(z):return fftshift(fft2(z,axes=(-2,-1),workers=2),axes=(-2,-1))
        def intensity(F):return abs(F)**2/norm
        def integ(I):return np.einsum('bxy,bxyj->bj',I,S,optimize=True)
        def emit(k,p):
            nonlocal maxparse
            I=intensity(ft(A*np.exp(1j*p)));maxparse=max(maxparse,float(np.max(abs(I.sum(axis=(-2,-1))-1))));vals[k][sl]=integ(I)
        emit('base',pm);phase=pm-scale*(psub-p0);E=A*np.exp(1j*phase);F=ft(E);vals['smooth'][sl]=integ(intensity(F))
        pitch=.032;sx=(np.floor((x*R+16)/pitch)+.5)*pitch-16;sy=(np.floor((y*R+16)/pitch)+.5)*pitch-16;step=2*np.pi/256
        emit('slm',pm+np.round(-scale*pot(sx/R,sy/R)[0]/step)*step+scale*p0)
        if slmonly:continue
        pitch=.5;ix=np.floor((x*R+16)/pitch).astype(int);iy=np.floor((y*R+16)/pitch).astype(int);cx=((ix+.5)*pitch-16)/R;cy=((iy+.5)*pitch-16)/R
        pp,ax,ay=pot(cx,cy);pt=pm-scale*(pp+ax*(x-cx)+ay*(y-cy)-p0);emit('tangent',pt)
        if stress:
            for s in [10,20,50]:
                for r in range(3):emit('h%d_%d'%(s,r),pt+2*np.pi*(n-1)/lam*(s*1e-6)*he[r][iy,ix])
        d=deriv(x,y);dc=deriv(X0,Y0)
        for k in range(3):
            Fp=ft(E*(-1j*scale*(d[k]-dc[k])));vals['d%d'%k][sl]=integ(2*np.real(np.conj(F)*Fp)/norm)
            h=.002;pa=np.zeros(3);pa[k]=h
            plus=intensity(ft(A*np.exp(1j*(pm-scale*(pot(x,y,pa)[0]-p0)))))
            minus=intensity(ft(A*np.exp(1j*(pm-scale*(pot(x,y,-pa)[0]-p0)))))
            vals['fd%d'%k][sl]=integ((plus-minus)/(2*h))
    print('grid',M,dx,H,'fraction',frac,'parseval',maxparse,flush=True)
    return q,vals,frac,maxparse

def fit(q,vals,photons=1e7,mc=True):
    M=len(q);rows=[];details={};rng=np.random.default_rng(811)
    for j in range(3):
        base=vals['base'][:,j];ref=vals['smooth'][:,j]-base;unit=photons/base.sum();bg=.01*base.max()
        d=np.column_stack([vals['d%d'%k][:,j] for k in range(3)]);dy,dx=np.gradient(base.reshape(M,M),q[1]-q[0]);D=np.column_stack([d,base,np.ones(len(base)),dx.ravel(),dy.ravel()])
        var=(2*base+ref+2*bg)/unit+18/unit**2;Dw=D/np.sqrt(var[:,None]);pinv=np.linalg.pinv(Dw)/np.sqrt(var)[None,:];cov=(pinv*var[None,:])@pinv.T
        dererr=max(np.linalg.norm(vals['d%d'%k][:,j]-vals['fd%d'%k][:,j])/np.linalg.norm(vals['d%d'%k][:,j]) for k in range(3))
        for key,v in vals.items():
            if key=='base' or key.startswith(('d','fd')):continue
            sig=v[:,j]-base;delta=pinv@(sig-ref);rel=np.linalg.norm(sig-ref)/np.linalg.norm(ref);post=np.linalg.norm(sig-ref-D@delta)/np.linalg.norm(ref)
            rows.append(dict(source=j+1,design=key,photons=photons,mass_bias_percent=100*delta[0],position_error_mm=.05*R*np.linalg.norm(delta[1:3]),dx_mm=.05*R*delta[1],dy_mm=.05*R*delta[2],residual_error=rel,fit_residual=post,mass_sigma_percent=100*np.sqrt(cov[0,0]),derivative_error=dererr,condition_number=np.linalg.cond(Dw/np.linalg.norm(Dw,axis=0))))
        if not mc:continue
        sig=vals['tangent'][:,j]-base;target=pinv@(sig-ref);av=(vals['tangent'][:,j]+base+2*bg)/unit+18/unit**2;acov=(pinv*av[None,:])@pinv.T;est=[]
        for k in range(20):
            c1=rng.poisson((vals['tangent'][:,j]+bg)*unit,size=(100,len(base)));c0=rng.poisson((base+bg)*unit,size=(100,len(base)));noise=rng.normal(0,np.sqrt(18),size=c1.shape);est.append(((c1-c0+noise)/unit-ref)@pinv.T)
        e=np.concatenate(est);details[str(j+1)]=dict(n=len(e),mass_bias=100*target[0],mc_mass_bias=100*float(e[:,0].mean()),mass_sigma=100*float(np.sqrt(acov[0,0])),mc_mass_sigma=100*float(e[:,0].std(ddof=1)),mean_z=float((e[:,0].mean()-target[0])/np.sqrt(acov[0,0]/len(e))),mass_sigma_rel_error=float(abs(e[:,0].std(ddof=1)/np.sqrt(acov[0,0])-1)),position_sigma_mm=(.05*R*np.sqrt(np.diag(acov)[1:3])).tolist())
    return rows,details

def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
q,c,fc,pc=solve(28,.032,80,True);rc,mc=fit(q,c,mc=False);save('coarse',rc);np.savez_compressed(out/'coarse.npz',q=q,**c)
qf,f,ff,pf=solve(40,.016,160);rf,mf=fit(qf,f);rf1,mf1=fit(qf,f,1e6);save('refined',rf+rf1);np.savez_compressed(out/'refined.npz',q=qf,**f)
qs,s1,fs1,ps1=solve(12,.016,160,slmonly=True);_,s2,fs2,ps2=solve(12,.008,320,slmonly=True)
slmcheck=[]
for j in range(3):
    r1=s1['slm'][:,j]-s1['base'][:,j];r2=s2['slm'][:,j]-s2['base'][:,j];ref=s2['smooth'][:,j]-s2['base'][:,j];slmcheck.append(dict(source=j+1,slm_refinement=float(np.linalg.norm(r1-r2)/np.linalg.norm(ref)),error_fine=float(np.linalg.norm(r2-ref)/np.linalg.norm(ref))))
save('slm_sampling',slmcheck)
nom=[r for r in rf if r['design']=='tangent'];nc=[r for r in rc if r['design']=='tangent'];refine=max(abs(a['mass_bias_percent']-b['mass_bias_percent']) for a,b in zip(nom,nc))
summary=dict(pupil_radius_mm=100*NA,NA=NA,probe_power_fraction=[fc,ff,fs1,fs2],parseval_max=max(pc,pf,ps1,ps2),mass_bias_refinement_pp=refine,derivative_max=max(r['derivative_error'] for r in rf),gate_pass=bool(max(abs(r['mass_bias_percent']) for r in nom)<=5 and max(r['position_error_mm'] for r in nom)<=.2 and max(r['residual_error'] for r in nom)<=.15 and refine<=2),MC_1e7=mf,MC_1e6=mf1,slm_sampling=slmcheck,model='finite Gaussian apodized circular pupil; scalar co-located screens; matched blank; local linear recovery; synthetic source and macro known',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
plt.rcParams.update({'font.family':'serif','font.size':11})
fig,axs=plt.subplots(1,3,figsize=(10,3.5),constrained_layout=True);j=0;ref=f['smooth'][:,j]-f['base'][:,j];t=f['tangent'][:,j]-f['base'][:,j];lim=np.max(abs(ref));ext=[qf[0],qf[-1],qf[0],qf[-1]]
for ax,z,label in zip(axs,[ref,t,t-ref],['Continuous reference','Faceted insert','Difference']):
    im=ax.imshow(z.reshape(len(qf),len(qf)),origin='lower',extent=ext,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(label);ax.set_xlabel('x (mm)')
axs[0].set_ylabel('y (mm)');fig.colorbar(im,ax=axs,label='Differential brightness (arb. units)',shrink=.8);fig.savefig(out/'recovery_maps.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,4.2),constrained_layout=True)
for j in range(1,4):
    val=[max(abs(r['mass_bias_percent']) for r in rc if r['source']==j and r['design'].startswith('h%d_'%s)) for s in [10,20,50]];ax.plot([10,20,50],val,marker='o',label='Source %d'%j)
ax.axhline(5,ls='--',color='.45',label='5% nominal criterion');ax.set(xlabel='Facet height RMS (nm)',ylabel='Largest |amplitude bias| (%)\n(three error fields)');ax.legend();fig.savefig(out/'bias.png',dpi=180);plt.close(fig)
with zipfile.ZipFile('CP11_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(out.iterdir()):z.write(path,str(path))
