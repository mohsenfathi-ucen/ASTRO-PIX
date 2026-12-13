"""Independent algebra and archived-array audit, no forward simulation or new fitting.
Run: python checks/verify_results.py
"""
from pathlib import Path
import sys,re,json,hashlib,csv
import numpy as np
import sympy as sp
D=Path(__file__).resolve().parents[1]/'calculations/CP22/CP22_results'; out={}
x,y,m,s=sp.symbols('x y m s',positive=True,real=True)
r2=x*x+y*y;psi=m*sp.log(r2+s*s)/2
H=sp.hessian(psi,(x,y));t=sp.Matrix([x,y]);v=sp.Matrix([-y,x]);
kr=m*(s*s-r2)/(r2+s*s)**2;kt=m/(r2+s*s)
assert all(sp.simplify(k)==0 for k in H*t-kr*t)
assert all(sp.simplify(k)==0 for k in H*v-kt*v)
assert sp.simplify(sp.trace(H)/2-m*s*s/(r2+s*s)**2)==0
r=sp.symbols('r',nonnegative=True); integral=sp.integrate(2*sp.pi*r*m*s*s/(r*r+s*s)**2,(r,0,sp.oo));assert sp.simplify(integral-sp.pi*m)==0
lam=.00065;L=300.;p=.5;nm=.003;ss=.065;w=.24
out['analytic']={'hessian_eigenvalues':'radial and tangential checked by eigenvector equations','convergence':'verified','integral':str(integral),'phase_bound_rad':np.pi*nm*p*p/(2*lam*L*ss*ss),'NA':lam*3/(2*np.pi*w),'stop_diameter_mm':200*lam*3/(2*np.pi*w),'facet_Fresnel_number':(p/2)**2/(lam*L),'facet_count':int((32/p)**2),'gaussian_pupil_power':'(1-exp(-9))/(4*pi*w^2)'}
# Recalculate all four metrics for all saved sweep/targeted image arrays.
errs=[];total=0;nominal=[]
for name in ['sweep','targeted']:
 rows=list(csv.DictReader((D/(name+'.csv')).open()));total+=len(rows);cases={}
 for row in rows:
  case=row['case'];z=cases.get(case)
  if z is None:z=np.load(D/(case+'.npz'));cases[case]=z
  j=np.argmin(abs(z['pitches']-float(row['pitch'])));k=int(row['source'])-1
  B,C,T,G0,G=z['B'][:,k],z['C'][:,k],z['T'][j,:,k],z['G0'][:,k],z['G'][:,k]
  norm=np.linalg.norm;den=norm(C-B);geo=norm(G-G0)
  vals=[100*norm(T-C)/den,100*norm(T-C)/norm(B),100*norm(C-B-G+G0)/geo,100*norm(T-B-G+G0)/geo]
  cols=['facet_error_pct','facet_residual_over_blank_pct','continuous_vs_geo_pct','facet_vs_geo_pct']
  errs.extend(abs(a-float(row[b])) for a,b in zip(vals,cols))
  if case=='nominal':nominal.append((float(row['pitch']),*vals))
 for z in cases.values():z.close()
assert max(errs)<1e-9
out['archived_image_audit']={'rows':total,'metric_values':len(errs),'max_absolute_difference_percentage_points':max(errs)}
for q in [.4,.5]:
 a=np.array([r[1:] for r in nominal if np.isclose(r[0],q)]);out[f'nominal_pitch_{q}']={'n_sources':len(a),'min':a[:,0].min(),'median':np.median(a[:,0]),'max':a[:,0].max(),'smooth_geo_minmax':[a[:,2].min(),a[:,2].max()],'facet_geo_minmax':[a[:,3].min(),a[:,3].max()]}
rows=list(csv.DictReader((D/'tolerance.csv').open())); assert len(rows)==1500
out['tolerance']={}
for case in sorted({r['case'] for r in rows}):
 a=np.array([float(r['mass_bias_pct']) for r in rows if r['case']==case]); trials={r['trial'] for r in rows if r['case']==case};assert len(trials)==100 and len(a)==300
 out['tolerance'][case]={'fields':len(trials),'p95_abs':np.percentile(abs(a),95),'max_abs':abs(a).max()}
rows=list(csv.DictReader((D/'noisy_fits.csv').open()));assert len(rows)==36;out['noisy']={}
for inj in [1,2]:
 for count in [10**6,10**7]:
  a=[r for r in rows if int(r['injection'])==inj and int(r['counts'])==count and r['start']=='nominal']; assert len(a)==8
  v=np.array([100*(float(r['m_fit'])/float(r['m_true'])-1) for r in a]);pos=np.array([10000*np.hypot(float(r['hx_fit'])-float(r['hx_true']),float(r['hy_fit'])-float(r['hy_true'])) for r in a]); assert np.allclose(v,[float(r['mass_bias_pct']) for r in a]);assert np.allclose(pos,[float(r['pos_error_um']) for r in a]);
  out['noisy'][f'{inj}_{count}']={'n':len(a),'mean':v.mean(),'rmse':np.sqrt(np.mean(v*v)),'max_abs':abs(v).max(),'pos_max_um':pos.max(),'mean_chi2':np.mean([float(r['chi2']) for r in a])}
assert np.load(D/'noisy_frames.npz')['frames'].shape==(32,2,324)
print(json.dumps(out,indent=2,default=float))
