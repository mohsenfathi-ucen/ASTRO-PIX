from pathlib import Path
import numpy as np, csv, json, zipfile, platform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.polynomial.legendre import leggauss
out=Path('CP09_results'); out.mkdir(exist_ok=True)
R=10.; L=300.; n=1.49; W=3.2; b=.95; core=.08; gamma=.09; soft=.065; hx,hy=.97,.24
strengths=[.001,.003,.01]; ns=[16,32,64,128]; offsets=[0.,.01,.05,.1]
# Coordinates are dimensionless (physical transverse coordinates divided by R).
def alpha(x,y,m):
    r=np.sqrt(x*x+y*y+core*core); dx=x-hx; dy=y-hy; d=dx*dx+dy*dy+soft*soft
    return b*x/r+gamma*x+m*dx/d,b*y/r-gamma*y+m*dy/d

def smooth(x,y,m):
    ax,ay=alpha(x,y,m); return x-ax,y-ay

def facet(x,y,m,N,shift=0.):
    p=W/N; s=shift*p
    # physical translation of the second plate in x; centers sampled in its own frame.
    cx=(np.floor((x-s+W/2)/p)+.5)*p-W/2
    cy=(np.floor((y+W/2)/p)+.5)*p-W/2
    ax,ay=alpha(cx,cy,m); tx,ty=-R/L*ax,-R/L*ay
    kz=1/np.sqrt(1+tx*tx+ty*ty); kx=tx*kz; ky=ty*kz
    norm=np.sqrt(kx*kx+ky*ky+(n-kz)**2)
    nx,ny,nz=-kx/norm,-ky/norm,(n-kz)/norm
    # refraction from PMMA to air, positive surface normal
    ct=np.sqrt(1-n*n*(1-nz*nz)); factor=ct-n*nz
    ox,oy,oz=factor*nx,factor*ny,n+factor*nz
    # planar facet, reset relief at center; neglect sidewalls
    z=-R*(nx*(x-s-cx)+ny*(y-cy))/nz
    bx=x+(L-z)/R*ox/oz; by=y+(L-z)/R*oy/oz
    return bx,by, np.arctan2(np.hypot(nx,ny),nz), np.max(np.abs(ox-kx)+np.abs(oy-ky)+np.abs(oz-kz))

def src(x,y,k):
    # Three fixed synthetic smooth extended brightness distributions; no noise.
    params=[[(1,.05,.035,.105,.078,.4),(.38,-.065,.09,.034,.028,-.6),(.23,.15,-.055,.032,.042,.2)],[(1,-.035,.08,.08,.13,-.35),(.5,.075,.12,.04,.032,.6),(.3,-.1,-.04,.028,.045,.1)],[(1,.015,-.08,.14,.07,.65),(.42,.13,.025,.03,.033,-.2),(.33,-.075,-.02,.038,.03,.7)]]
    a=np.zeros_like(x)
    for A,cx,cy,sx,sy,t in params[k]:
        u=np.cos(t)*(x-cx)+np.sin(t)*(y-cy); v=-np.sin(t)*(x-cx)+np.cos(t)*(y-cy)
        a+=A*np.exp(-.5*((u/sx)**2+(v/sy)**2))
    return a

def norm(x):return np.sqrt(np.sum(x*x))
def run(M,full=True):
    q=(np.arange(M)+.5)*W/M-W/2; x,y=np.meshgrid(q,q); mask=(np.abs(x)<1.45)&(np.abs(y)<1.45)
    bx,by=smooth(x,y,0); base=[src(bx,by,k) for k in range(3)]
    rows=[]; errsnell=0.; maxangle=0.; example=None
    for N in ns:
        bx,by,ang,e=facet(x,y,0,N); f0=[src(bx,by,k) for k in range(3)]; errsnell=max(errsnell,e); maxangle=max(maxangle,float(ang.max()))
        for m in strengths:
            bx,by=smooth(x,y,m); truth=[src(bx,by,k)-base[k] for k in range(3)]
            for sh in offsets if full else [0.]:
                bx,by,ang,e=facet(x,y,m,N,sh); errsnell=max(errsnell,e); maxangle=max(maxangle,float(ang.max()))
                for k in range(3):
                    d=truth[k][mask]; f1=src(bx,by,k); a=(f1-f0[k])[mask]; den=norm(d)
                    v=norm(a-d)/den; single=norm((f0[k]-base[k])[mask])/den
                    corr=np.dot(a,d)/(norm(a)*den); amp=np.dot(a,d)/np.dot(d,d)
                    rows.append(dict(M=M,N=N,m=m,shift_pitch=sh,source=k,relative_residual_error=v,macro_error_over_signal=single,correlation=corr,amplitude_ratio=amp))
                    if full and N==128 and m==.003 and sh==0 and k==0:example=(base[k],f1,truth[k],f1-f0[k])
    return rows,errsnell,maxangle,example

rows,e,angle,ex=run(512); fine,ef,af,_=run(1024,False)
# convergence comparisons for zero registration shift. Error is a relative norm.
coarse={(r['N'],r['m'],r['source']):r for r in rows if r['shift_pitch']==0}
diff=max(abs(r['relative_residual_error']-coarse[(r['N'],r['m'],r['source'])]['relative_residual_error']) for r in fine)
for name,data in [('sweep',rows),('refinement',fine)]:
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
# Independent scalar Snell: tan(tilt)=sin(delta)/(n-cos(delta)); delta=asin(n sin tilt)-tilt.
a=np.linspace(0,.09,1001); tilt=np.arctan2(np.sin(a),n-np.cos(a)); scalar=float(np.max(np.abs(np.arcsin(n*np.sin(tilt))-tilt-a)))
assert scalar<1e-12 and max(e,ef)<1e-12
# Circular no-shear analytic Einstein radius of softened isothermal lens.
r=np.sqrt(b*b-core*core); assert abs(r-b*r/np.sqrt(r*r+core*core))<1e-12
q=np.linspace(-1.4,1.4,129); xx,yy=np.meshgrid(q,q); f=facet(xx,yy,0,32); g=facet(xx,yy,0,32); assert np.array_equal(f[0],g[0]) and np.array_equal(f[1],g[1])
selected=[]
for N in ns:
    a=[r for r in fine if r['N']==N and r['m']==.003]; selected.append(dict(N=N,errors=[r['relative_residual_error'] for r in a],macro_errors=[r['macro_error_over_signal'] for r in a],minimum_improvement=min(r['macro_error_over_signal']/r['relative_residual_error'] for r in a)))
passing=[r['N'] for r in selected if max(r['errors'])<.2 and r['minimum_improvement']>=2]
summary=dict(selected=selected,passing_N=passing,max_absolute_convergence_delta=diff,vector_snell_max_error=max(e,ef),scalar_snell_max_error=scalar,max_surface_tilt_deg=float(np.degrees(max(angle,af))),critical_angle_deg=float(np.degrees(np.arcsin(1/n))),max_incidence_margin_deg=float(np.degrees(np.arcsin(1/n)-max(angle,af))),registration_N64=[dict(shift_pitch=s,errors=[r['relative_residual_error'] for r in rows if r['N']==64 and r['m']==.003 and r['shift_pitch']==s]) for s in offsets],diffraction_scale_mm={str(N):.00065*L/(W*R/N) for N in ns},python=platform.python_version(),numpy=np.__version__,model='Geometric thin segmented exit surface; no diffraction or fabricated optics')
# Registration must integrate across the union of both plate grids; fixed raster aliases tiny offsets.
def axis_rule(N,shift,order):
    p=W/N; lo,hi=-1.45,1.45; edges=np.arange(N+1)*p-W/2
    cuts=np.unique(np.r_[lo,hi,edges[(edges>lo)&(edges<hi)],(edges+shift*p)[((edges+shift*p)>lo)&((edges+shift*p)<hi)]])
    t,w=leggauss(order); mid=(cuts[:-1]+cuts[1:])/2; half=np.diff(cuts)/2
    return (mid[:,None]+half[:,None]*t).ravel(),(half[:,None]*w).ravel()
def registration(N,shift,order):
    x,wx=axis_rule(N,shift,order);y,wy=axis_rule(N,0,order);x,y=np.meshgrid(x,y); w=wy[:,None]*wx[None,:]
    b0=smooth(x,y,0); b1=smooth(x,y,.003); f0=facet(x,y,0,N); f1=facet(x,y,.003,N,shift)
    return [float(np.sqrt(np.sum(w*(src(f1[0],f1[1],k)-src(f0[0],f0[1],k)-src(*b1,k)+src(*b0,k))**2)/np.sum(w*(src(*b1,k)-src(*b0,k))**2))) for k in range(3)]
reg=[]; reg_delta=0.
for N in (64,128):
    for shift in offsets:
        a=registration(N,shift,4); c=registration(N,shift,8)
        reg_delta=max(reg_delta,max(abs(i-j) for i,j in zip(a,c)))
        reg.append(dict(N=N,shift_pitch=shift,translation_um=shift*W*R/N*1000,errors=c))
summary['registration_boundary_quadrature']=reg;summary['registration_order4_to8_max_delta']=reg_delta
summary['registration_N64_raster_warning']='Raster results for shifted facets alias small translations. Use boundary quadrature instead.'
# Exploratory two-element, co-located ideal thin-deflection limit: smooth common macro plus discretized subhalo only.
# This is not an exact two-surface Snell implementation and not a new gate.
q=(np.arange(1024)+.5)*W/1024-W/2;x,y=np.meshgrid(q,q);mask=(np.abs(x)<1.45)&(np.abs(y)<1.45)
b0=smooth(x,y,0);b1=smooth(x,y,.003);hybrid=[]
for N in ns:
    p=W/N;cx=(np.floor((x+W/2)/p)+.5)*p-W/2;cy=(np.floor((y+W/2)/p)+.5)*p-W/2
    ax,ay=alpha(cx,cy,.003);a0x,a0y=alpha(cx,cy,0);bh=(b0[0]-(ax-a0x),b0[1]-(ay-a0y))
    hybrid.append(dict(N=N,errors=[float(norm((src(*bh,k)-src(*b1,k))[mask])/norm((src(*b1,k)-src(*b0,k))[mask])) for k in range(3)]))
summary['exploratory_colocated_macro_plus_insert']=hybrid
# Exploratory registration of only the insert, with macro map fixed (co-located thin approximation).
res=[]
for shift in offsets:
    vals=[]
    for order in (2,4):
        X,wx=axis_rule(64,shift,order);Y,wy=axis_rule(64,0,order);x,y=np.meshgrid(X,Y);w=wy[:,None]*wx[None,:];p0=W/64
        cx=(np.floor((x-shift*p0+W/2)/p0)+.5)*p0-W/2;cy=(np.floor((y+W/2)/p0)+.5)*p0-W/2
        b0=smooth(x,y,0);b1=smooth(x,y,.003);a=alpha(cx,cy,.003);a0=alpha(cx,cy,0);bh=(b0[0]-a[0]+a0[0],b0[1]-a[1]+a0[1])
        vals.append([float(np.sqrt(np.sum(w*(src(*bh,k)-src(*b1,k))**2)/np.sum(w*(src(*b1,k)-src(*b0,k))**2))) for k in range(3)])
    res.append(dict(N=64,shift_pitch=shift,translation_um=shift*500,errors=vals[1],order2_to4_max_delta=max(abs(a-b) for a,b in zip(*vals))))
summary['exploratory_hybrid_registration']=res
# Standalone isolated insert's target normal directions, not a manufacturing drawing.
N=64; p=W/N; q=(np.arange(N)+.5)*p-W/2; x,y=np.meshgrid(q,q); a=alpha(x,y,.003); a0=alpha(x,y,0);tx=-R/L*(a[0]-a0[0]);ty=-R/L*(a[1]-a0[1]);kz=1/np.sqrt(1+tx*tx+ty*ty);kx,ky=tx*kz,ty*kz;d=np.sqrt(kx*kx+ky*ky+(n-kz)**2);nx,ny,nz=-kx/d,-ky/d,(n-kz)/d
with (out/'insert_target_normals.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['x_mm','y_mm','pitch_mm','nx','ny','nz','tilt_deg','peak_to_peak_relief_um']);wr.writerows(zip((R*x).ravel(),(R*y).ravel(),np.full(N*N,R*p),nx.ravel(),ny.ravel(),nz.ravel(),np.degrees(np.arctan2(np.hypot(nx,ny),nz)).ravel(),(1000*R*p*(np.abs(nx)+np.abs(ny))/nz).ravel()))
summary['insert_isolated_normal_incidence_target_max_tilt_deg']=float(np.degrees(np.arctan2(np.hypot(nx,ny),nz)).max())
summary['insert_isolated_target_max_relief_um']=float((1000*R*p*(np.abs(nx)+np.abs(ny))/nz).max())
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
plt.rcParams.update({'font.family':'serif','font.size':11})
fig,ax=plt.subplots(1,4,figsize=(13,3.5),constrained_layout=True); lim=max(np.max(np.abs(ex[2])),np.max(np.abs(ex[3]))); extent=(-1.6,1.6,-1.6,1.6)
for i,(a,im,t) in enumerate(zip(ax,ex,['Smooth macro lens','Faceted macro + subhalo','Reference residual','Matched plate residual'])):
    a.imshow(im,origin='lower',extent=extent,cmap='magma' if i<2 else 'RdBu_r',vmin=0 if i<2 else -lim,vmax=None if i<2 else lim);a.set_title(t,fontsize=10);a.set_xlabel('x / R');a.set_ylabel('y / R' if i==0 else '')
fig.savefig(out/'images.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
for k in range(3):
    a=[r for r in fine if r['m']==.003 and r['source']==k];ax.plot([r['N'] for r in a],[r['relative_residual_error'] for r in a],marker='o',label=f'Source {k+1}')
ax.axhline(.2,color='gray',ls=':',label='Test threshold');ax.set(xscale='log',yscale='log',xlabel='Facets per side',ylabel='Relative residual L2 error');ax.set_xticks(ns,labels=list(map(str,ns)));ax.legend();fig.savefig(out/'convergence.png',dpi=180);plt.close(fig)
with zipfile.ZipFile('CP09_results.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):z.write(f,str(f))
