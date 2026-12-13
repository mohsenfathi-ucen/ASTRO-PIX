from pathlib import Path
import numpy as np, json, csv, zipfile, platform
from scipy.fft import fft2, fftshift, fftfreq
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('CP12_results');out.mkdir(exist_ok=True)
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
from scipy.optimize import least_squares
from scipy.ndimage import shift
from scipy.linalg import qr as lqr
w=.24; qmax=3/(2*np.pi*w); scale=2*np.pi*R*R/(lam*L)
qr=np.linspace(0,qmax,501); P=np.exp(-2*np.pi**2*w*w*qr**2); power=(1-np.exp(-9))/(4*np.pi*w*w)
truths=np.array([[.0018,.94,.20],[.003,.97,.24],[.0045,1.01,.29]])
nom=np.array([.003,.97,.24]); scales=np.array([.003,.05,.05])
def pot(x,y,p):
    mm,xx,yy=p; X=x-xx;Y=y-yy; d=X*X+Y*Y+soft*soft
    return .5*mm*np.log(d),mm*X/d,mm*Y/d

def height(x,y):return 40e-6*np.sin(2*np.pi*x/8)*np.cos(2*np.pi*y/8)

class Model:
    def __init__(self,M,dx,H):
        self.M=M;self.H=H;self.dx=dx
        t=(np.arange(H)-H//2+.5)*dx;u,v=np.meshgrid(t,t)
        rr,idx=np.unique(np.hypot(u,v),return_inverse=True);av=np.empty(len(rr))
        for i in range(0,len(rr),1000):av[i:i+1000]=2*np.pi*simpson(j0(2*np.pi*rr[i:i+1000,None]*qr)*(qr*P)[None,:],x=qr,axis=1)
        self.A=av[idx].reshape(u.shape);self.norm=np.sum(self.A**2)*H*H;self.frac=float(np.sum(self.A**2)*dx*dx/power)
        f=fftshift(fftfreq(H,dx))*lam*L;fx,fy=np.meshgrid(f,f)
        self.q=(np.arange(M)+.5)*24/M-12;X,Y=np.meshgrid(self.q,self.q);self.X=X;self.Y=Y
        self.x0=X.ravel()[:,None,None]/R;self.y0=Y.ravel()[:,None,None]/R
        self.x=self.x0+u/R;self.y=self.y0+v/R
        a0,_,_=mac(self.x,self.y);pc,acx,acy=mac(self.x0,self.y0)
        pm=-scale*(a0-pc-acx*u/R-acy*v/R)+np.pi*(u*u+v*v)/(lam*L)
        self.E=self.A*np.exp(1j*pm);self.S=np.stack([src(self.x0-acx+fx/R,self.y0-acy+fy/R,j) for j in range(3)],axis=-1)
        pitch=.5;self.cx=((np.floor((self.x*R+16)/pitch)+.5)*pitch-16)/R;self.cy=((np.floor((self.y*R+16)/pitch)+.5)*pitch-16)/R
        self.maxparse=0.;self.base=self.emit(np.zeros_like(self.x))
    def ft(self,z):return fftshift(fft2(z,axes=(-2,-1),workers=2),axes=(-2,-1))
    def emit(self,phase,jac=None):
        a=np.empty((len(self.x),3));d=np.empty((len(self.x),3,3)) if jac is not None else None
        for i in range(0,len(self.x),24):
            sl=slice(i,min(i+24,len(self.x))); E=self.E[sl]*np.exp(1j*phase[sl]);F=self.ft(E);I=abs(F)**2/self.norm
            self.maxparse=max(self.maxparse,float(np.max(abs(I.sum(axis=(-2,-1))-1))))
            a[sl]=np.einsum('bxy,bxyj->bj',I,self.S[sl],optimize=True)
            if jac is not None:
                for k in range(3):
                    J=self.ft(1j*E*jac[k][sl]);d[sl,:,k]=np.einsum('bxy,bxyj->bj',2*np.real(np.conj(F)*J)/self.norm,self.S[sl],optimize=True)
        return a if d is None else (a,d)
    def template(self,p,der=False):
        z,ax,ay=pot(self.x,self.y,p);z0,ax0,ay0=pot(self.x0,self.y0,p)
        phase=-scale*(z-z0)
        if not der:return self.emit(phase)
        J=[phase*scales[0]/p[0],scale*(ax-ax0)*scales[1],scale*(ay-ay0)*scales[2]]
        return self.emit(phase,J)
    def inject(self,p,design):
        z0=pot(self.x0,self.y0,p)[0]
        if design.startswith('tangent'):
            pp,ax,ay=pot(self.cx,self.cy,p);z=pp+ax*(self.x-self.cx)+ay*(self.y-self.cy);xx,yy=self.cx,self.cy
        else:z=pot(self.x,self.y,p)[0];xx,yy=self.x,self.y
        phase=-scale*(z-z0)
        if 'error' in design:phase+=2*np.pi*(n-1)/lam*height(xx*R,yy*R)
        return self.emit(phase)
    def fit(self,ptrue,data,grad=False):
        M=self.M;base=self.base;unit=1e7/base.sum(axis=0);bg=.01*base.max(axis=0)
        W=1/np.sqrt((base+np.maximum(data,0)+2*bg)/unit+18/unit**2)
        Q=[]
        for j in range(3):
            dy,dx=np.gradient(base[:,j].reshape(M,M),self.q[1]-self.q[0]);cols=[base[:,j],np.ones(M*M),dx.ravel(),dy.ravel()]
            if grad:cols.extend([self.X.ravel()/12,self.Y.ravel()/12])
            Q.append(lqr(W[:,j,None]*np.column_stack(cols),mode='economic')[0])
        def project(a):
            z=a.copy()
            for j in range(3):z[:,j]=a[:,j]-Q[j]@(Q[j].T@a[:,j])
            return z
        last=[None,None,None]
        def evaluate(t):
            if last[0] is not None and np.array_equal(last[0],t):return last[1],last[2]
            model,jac=self.template(nom+scales*t,True)
            r=project(W*(model-data)).ravel();J=np.column_stack([project(W*jac[:,:,k]).ravel() for k in range(3)])
            last[:]=[t.copy(),r,J];return r,J
        res=least_squares(lambda t:evaluate(t)[0],np.zeros(3),jac=lambda t:evaluate(t)[1],bounds=([-0.8,-3,-3],[2,3,3]),xtol=1e-8,ftol=1e-8,gtol=1e-7,max_nfev=25)
        p=nom+scales*res.x;cov=np.linalg.inv(res.jac.T@res.jac);sig=np.sqrt(np.diag(cov))*scales
        return dict(mhat=p[0],xhat=p[1],yhat=p[2],mass_bias_pct=100*(p[0]/ptrue[0]-1),pos_error_mm=R*np.linalg.norm(p[1:]-ptrue[1:]),mass_sigma_pct=100*sig[0]/ptrue[0],nfev=res.nfev,success=bool(res.success),chi2=float(np.sum(res.fun**2)))
    def mismatch(self,data):
        b=self.base;shifted=np.stack([shift(b[:,j].reshape(self.M,self.M),(0,.02/(self.q[1]-self.q[0])),order=3,mode='nearest').ravel() for j in range(3)],axis=-1)
        return data+b-1.002*shifted+.001*b.max(axis=0)*self.X.ravel()[:,None]/12

def run(M,dx,H,indices):
    mod=Model(M,dx,H);rows=[];arrays={};print('grid',M,dx,H,'power',mod.frac,flush=True)
    for k in indices:
        p=truths[k];smooth=mod.inject(p,'smooth');ref=smooth-mod.base
        for design in ['smooth','tangent','smooth_error','tangent_error']:
            data=mod.inject(p,design);arrays[f'{k}_{design}']=data
            r=mod.fit(p,data);r.update(case=int(k+1),m=float(p[0]),x=float(p[1]),y=float(p[2]),design=design,calibration='matched',relative_residual=float(np.linalg.norm(data-smooth)/np.linalg.norm(ref)))
            rows.append(r);print(M,k,design,r['mass_bias_pct'],r['pos_error_mm'],r['nfev'],flush=True)
        bad=mod.mismatch(arrays[f'{k}_tangent_error'])
        for grad in [False,True]:
            r=mod.fit(p,bad,grad);r.update(case=int(k+1),m=float(p[0]),x=float(p[1]),y=float(p[2]),design='tangent_error',calibration='mismatch_gradient_fit' if grad else 'mismatch_standard_fit',relative_residual=float(np.linalg.norm(bad-smooth)/np.linalg.norm(ref)));rows.append(r);print(M,k,r['calibration'],r['mass_bias_pct'],r['pos_error_mm'],flush=True)
    p=truths[-1];_,jac=mod.template(p,True);err=[]
    for k in range(3):
        e=np.zeros(3);e[k]=1e-4*scales[k];fd=(mod.template(p+e)-mod.template(p-e))/(2e-4);err.append(float(np.linalg.norm(fd-jac[:,:,k])/np.linalg.norm(fd)))
    np.savez_compressed(out/f'grid{M}.npz',q=mod.q,base=mod.base,**arrays)
    return rows,dict(grid=M,probe_fraction=mod.frac,parseval=mod.maxparse,derivative_error=err)
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
a,va=run(18,.04,64,[0,1,2]);save('coarse.csv',a)
b,vb=run(26,.025,104,[2]);save('refined.csv',b)
key=lambda r:(r['case'],r['design'],r['calibration']);lookup={key(r):r for r in a}
ref=max(abs(r['mass_bias_pct']-lookup[key(r)]['mass_bias_pct']) for r in b)
selected=[r for r in a+b if (r['design']=='tangent' and r['calibration']=='matched') or r['calibration']=='mismatch_gradient_fit']
summary=dict(max_mass_bias_pct=max(abs(r['mass_bias_pct']) for r in selected),max_pos_error_mm=max(r['pos_error_mm'] for r in selected),max_grid_change_pp=ref,all_fits_success=all(r['success'] for r in a+b),smooth_control_max_bias_pct=max(abs(r['mass_bias_pct']) for r in a+b if r['design']=='smooth'),validation=[va,vb],python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
summary['gate_pass']=bool(summary['max_mass_bias_pct']<=5 and summary['max_pos_error_mm']<=.2 and ref<=2 and summary['all_fits_success'])
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
plt.rcParams.update({'font.family':'serif','font.size':11})
fig,ax=plt.subplots(figsize=(7,4.3),constrained_layout=True)
for design,cal,label,marker in [('smooth','matched','Smooth reference','o'),('tangent','matched','Faceted','s'),('smooth_error','matched','Smooth + height error','^'),('tangent_error','matched','Faceted + height error','D'),('tangent_error','mismatch_gradient_fit','Faceted + calibration mismatch','v')]:
    rows=[r for r in a if r['design']==design and r['calibration']==cal];ax.scatter([r['m']/.003 for r in rows],[r['mass_bias_pct'] for r in rows],label=label,marker=marker)
ax.axhline(0,color='.5',lw=.8);ax.axhline(5,color='.6',ls=':');ax.axhline(-5,color='.6',ls=':');ax.set(xlabel='Injected amplitude / nominal amplitude',ylabel='Recovered amplitude bias (%)');ax.legend(fontsize=8);fig.savefig(out/'bias.png',dpi=180);plt.close(fig)
with zipfile.ZipFile('CP12_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.iterdir()):z.write(p,p.as_posix())
