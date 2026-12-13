from pathlib import Path
import numpy as np, json, csv, zipfile, platform
from scipy.fft import fft2, fftshift, fftfreq
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('CP13_results');out.mkdir(exist_ok=True)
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


# CP13: nominal finite-pupil comparison of piecewise-constant and tangent phase relief.
# Test plan: compare pitches 1, 0.5, 0.25 mm, no fitting or parameter optimization.
# Check relative image errors, analytic Taylor bound, and 0.5 mm refinement.
rows=[]; checks=[]
for M,dx,H in [(18,.04,64),(26,.025,104)]:
    mod=Model(M,dx,H); z=pot(mod.x,mod.y,nom)[0]; z0=pot(mod.x0,mod.y0,nom)[0]; smooth=mod.emit(-scale*(z-z0)); ref=smooth-mod.base
    for pitch in ([1.,.5,.25] if M==18 else [.5]):
        cx=((np.floor((mod.x*R+16)/pitch)+.5)*pitch-16)/R;cy=((np.floor((mod.y*R+16)/pitch)+.5)*pitch-16)/R
        pc,ax,ay=pot(cx,cy,nom); slope=ax*(mod.x-cx)+ay*(mod.y-cy)
        bound=scale*nom[0]*pitch**2/(4*soft**2*R**2)
        # Absolute unwrapped phase difference; additive common constant cancels.
        assert np.max(np.abs(scale*(pc+slope-z))) <= bound*(1+1e-12)
        for name,relief in [('constant',pc),('reset',slope),('tangent',pc+slope)]:
            data=mod.emit(-scale*(relief-z0))
            eps=np.linalg.norm(data-smooth,axis=0)/np.linalg.norm(ref,axis=0)
            rows.extend(dict(grid=M,pitch_mm=pitch,design=name,source=j+1,error_pct=float(100*e),phase_bound_rad=float(bound),sampled_max_phase_error_rad=float(np.max(abs(scale*(relief-z))))) for j,e in enumerate(eps))
    checks.append(dict(grid=M,probe_power=mod.frac,parseval=mod.maxparse))
    del mod,z,z0,smooth,ref,cx,cy,pc,ax,ay,slope,relief,data
with (out/'facet_comparison.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
lookup={(r['grid'],r['pitch_mm'],r['design'],r['source']):r['error_pct'] for r in rows}
max_change=max(abs(lookup[26,.5,'tangent',j]-lookup[18,.5,'tangent',j]) for j in range(1,4))
# The nominal design must outperform equal-pitch controls on both grids.
passed=all(lookup[g,.5,'tangent',j]<lookup[g,.5,d,j] for g in [18,26] for j in range(1,4) for d in ['reset','constant']) and max_change<3
summary=dict(checks=checks,tangent_refinement_change_pp=max_change,gate_pass=passed,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'font.size':11})
fig,ax=plt.subplots(figsize=(6.6,3.6),constrained_layout=True)
for d,label,marker in [('constant','Constant height','o'),('reset','Slopes only','^'),('tangent','Height and slope','s')]:
    for pitch in [.25,.5,1.]:
        vals=[lookup[18,pitch,d,j] for j in range(1,4)]
        ax.errorbar(pitch,np.mean(vals),yerr=[[np.mean(vals)-min(vals)],[max(vals)-np.mean(vals)]],fmt=marker,color={'constant':'#777777','reset':'#B55B36','tangent':'#245F85'}[d],capsize=3,label=label if pitch==.25 else None)
ax.set(xlabel='Facet pitch (mm)',ylabel='Relative differential-image error (%)',yscale='log',xticks=[.25,.5,1.]);ax.legend();fig.savefig(out/'facet_comparison.pdf');fig.savefig(out/'facet_comparison.png',dpi=200);plt.close(fig)
# Diagram of the effective bench and calculated relief section.
from matplotlib.patches import Rectangle
fig, (a,bax)=plt.subplots(1,2,figsize=(8.2,2.8),gridspec_kw={'width_ratios':[1.2,1]},constrained_layout=True)
a.set(xlim=(0,10),ylim=(0,4));a.axis('off')
for x,y,w0,h0,fc in [(0.45,1.35,.38,1.3,'#B55B36'),(3.28,1.15,.25,1.7,'#8FB8D0'),(3.56,1.15,.25,1.7,'#4585A8'),(8.85,1.35,.28,1.3,'#777777')]:
    a.add_patch(Rectangle((x,y),w0,h0,fc=fc,ec='.3',lw=.8))
for x in [5.12,7.62]:
    a.plot([x,x],[1.1,2.9],color='#4585A8',lw=3,solid_capstyle='round')
a.plot([6.37,6.37],[1.1,1.9],color='.2',lw=2);a.plot([6.37,6.37],[2.1,2.9],color='.2',lw=2)
a.annotate('',xy=(9.65,2),xytext=(.9,2),arrowprops=dict(arrowstyle='->',lw=.8,color='.45'))
a.text(.64,.94,'Source',ha='center',fontsize=9);a.text(3.52,.72,'Main lens + insert\n(effective plane)',ha='center',fontsize=9);a.text(6.37,3.2,'1:1 relay',ha='center',fontsize=9);a.text(6.37,.94,'Pupil',ha='center',fontsize=9);a.text(8.99,.94,'Detector',ha='center',fontsize=9)
a.annotate('',xy=(3.4,3.45),xytext=(.64,3.45),arrowprops=dict(arrowstyle='<->',lw=.8));a.text(2.02,3.58,'L = 300 mm',ha='center',fontsize=9)
a.text(.05,3.9,'(a)',weight='bold',va='top')
xx=np.linspace(8.15,11.25,1600); yy=np.full_like(xx,nom[2]*R); z=pot(xx/R,yy/R,nom)[0]; pitch=.5;cx=((np.floor((xx+16)/pitch)+.5)*pitch-16)/R;cy=((np.floor((yy+16)/pitch)+.5)*pitch-16)/R;pc,ax,ay=pot(cx,cy,nom);tan=pc+ax*(xx/R-cx)+ay*(yy/R-cy); factor=-R*R/(L*(n-1))*1e3;offset=z[0]
bax.plot(xx,factor*(z-offset),color='.25',lw=1.3,label='Continuous');
for k in np.unique(cx):
    take=cx==k;bax.plot(xx[take],factor*(tan[take]-offset),color='#245F85',lw=1.4,label='Tangent facets' if k==np.unique(cx)[0] else None)
bax.set(xlabel='$X$ (mm)',ylabel='Relative relief ($\\mu$m)');bax.legend(fontsize=8,loc='lower center');bax.text(.02,.96,'(b)',transform=bax.transAxes,va='top',weight='bold');fig.savefig(out/'relief_layout.pdf');plt.close(fig)
with zipfile.ZipFile('CP13_results.zip','w',zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(out.iterdir()):zf.write(path,path.as_posix())
