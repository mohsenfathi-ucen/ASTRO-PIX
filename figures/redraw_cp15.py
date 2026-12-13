from pathlib import Path
import io, zipfile, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter
root=Path.cwd(); out=root/'generated_figures'; out.mkdir(exist_ok=True)
# Source data are immutable nested CP archives. No new physical simulations.
data=Path(__file__).resolve().parents[1]/'calculations'
facet=list(csv.DictReader((data/'CP13/CP13_results/facet_comparison.csv').open()))
cp12=list(csv.DictReader((data/'CP12/CP12_results/coarse.csv').open()))
cp11=list(csv.DictReader((data/'CP11/CP11_results/coarse.csv').open()))
with np.load(data/'CP11/CP11_results/refined.npz') as f:
    q=f['q'].copy(); base=f['base'][:,0].copy(); ref=f['smooth'][:,0].copy()-base; fac=f['tangent'][:,0].copy()-base
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Tinos','STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'legend.fontsize':8.4,'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'pdf.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
blue='#22577e'; orange='#bc643d'; teal='#267d70'; purple='#71569a'; gray='#727b83'; dark='#223241'
def save(fig,name):
    fig.savefig(out/name, bbox_inches='tight', pad_inches=.045); plt.close(fig)
def panel(ax,label): ax.text(.015,1.025,label,transform=ax.transAxes,ha='left',va='bottom',weight='bold',color=dark)
# Overview: actual archived image maps, contour interpolation for display only.
fig,axs=plt.subplots(1,4,figsize=(7.25,2.35),gridspec_kw={'wspace':.42})
fig.subplots_adjust(left=.075,right=.975,bottom=.19,top=.87,wspace=.44)
lim=max(np.max(abs(ref)),np.max(abs(fac))); diff=fac-ref; dl=np.max(abs(diff));
for i,(a,arr,title,v) in enumerate(zip(axs,[base,ref,fac,diff],['Main lens','Continuous perturbation','Faceted perturbation','Difference'],[base.max(),lim,lim,dl])):
    levels=np.linspace(0,v,65) if i==0 else np.linspace(-v,v,65)
    im=a.contourf(q,q,arr.reshape(len(q),len(q)),levels=levels,cmap='cividis' if i==0 else 'RdBu_r',extend='neither')
    a.set_aspect('equal');a.set(xlabel='$X$ (mm)',xticks=[-10,0,10],yticks=[-10,0,10]);a.set_title(title,fontsize=9,pad=6);a.text(.03,.97,'('+chr(97+i)+')',transform=a.transAxes,va='top',color='white' if i==0 else dark,weight='bold',fontsize=9)
    if i==0:a.set_ylabel('$Y$ (mm)')
    else:a.tick_params(labelleft=False)
    cb=fig.colorbar(im,ax=a,orientation='horizontal',fraction=.07,pad=.25,ticks=[0,v] if i==0 else [-v,0,v]);cb.ax.tick_params(labelsize=7);cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.3f'))
    if i==0: cb.set_label('Brightness',size=8,labelpad=1)
    else: cb.set_label('Brightness change',size=8,labelpad=1)
save(fig,'recovery_maps.pdf')
# Bench schematic + true analytic relief, with discrete facets shown faithfully.
fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.45),gridspec_kw={'width_ratios':[1.22,1],'wspace':.34});fig.subplots_adjust(left=.035,right=.98,top=.86,bottom=.2)
a.set(xlim=(0,10),ylim=(0,4));a.axis('off');panel(a,'(a)')
a.plot([.65,9.5],[2.05,2.05],color=gray,lw=.8,ls=':')
for x0,y0,ww,hh,c in [(0.55,1.35,.27,1.4,orange),(3.20,1.05,.19,2.0,'#a9d3e2'),(3.47,1.05,.21,2.0,blue),(9.15,1.32,.22,1.46,gray)]:a.add_patch(Rectangle((x0,y0),ww,hh,fc=c,ec=dark,lw=.65))
for k in np.linspace(1.15,2.95,9):a.plot([3.47,3.68],[k,k],color='white',lw=.5)
for x0 in [5.25,7.75]:
    t=np.linspace(-1,1,100);a.fill_betweenx(2.05+t,x0-.10*np.sqrt(1-t*t),x0+.10*np.sqrt(1-t*t),color='#a9d3e2',edgecolor=blue,lw=.7)
for seg in [(1.04,1.82),(2.28,3.06)]:a.plot([6.5,6.5],seg,color=dark,lw=2)
for y0 in [1.7,2.4]:a.add_patch(FancyArrowPatch((.83,y0),(9.03,y0),arrowstyle='->',mutation_scale=8,lw=.65,color=orange,alpha=.75))
a.text(.7,.85,'Source',ha='center',fontsize=9);a.text(3.45,.58,'Main lens + insert\n(same effective plane)',ha='center',fontsize=9);a.text(6.5,.85,'Pupil',ha='center',fontsize=9);a.text(9.24,.85,'Camera',ha='center',fontsize=9);a.text(6.5,3.36,'1:1 imaging relay',ha='center',fontsize=9)
a.annotate('',(.68,3.44),(3.30,3.44),arrowprops={'arrowstyle':'<->','lw':.7,'color':gray});a.text(1.99,3.56,'$L=300$ mm',ha='center',fontsize=9)
R,L,n,s,m,hx,hy=10.,300.,1.49,.065,.003,.97,.24
xx=np.linspace(8.15,11.25,2200);yy=np.full_like(xx,hy*R)
def pot(x,y):
    d=(x-hx)**2+(y-hy)**2+s*s;return .5*m*np.log(d),m*(x-hx)/d,m*(y-hy)/d
z=pot(xx/R,yy/R)[0]; cx=((np.floor((xx+16)/.5)+.5)*.5-16)/R;cy=((np.floor((yy+16)/.5)+.5)*.5-16)/R;pc,px,py=pot(cx,cy);tan=pc+px*(xx/R-cx)+py*(yy/R-cy);factor=-R*R/(L*(n-1))*1e3
b.plot(xx,factor*(z-z[0]),color=gray,lw=1.6,label='Continuous');
for i,k in enumerate(np.unique(cx)):
    t=cx==k;b.plot(xx[t],factor*(tan[t]-z[0]),color=blue,lw=1.55,label='Tangent facets' if i==0 else None)
for v in np.arange(8.5,11.1,.5):b.axvline(v,color='#d7dfe4',lw=.5,zorder=0)
b.set(xlabel='$X$ (mm)',ylabel='Relative height ($\mu$m)');b.legend(loc='lower center',frameon=False);panel(b,'(b)');save(fig,'relief_layout.pdf')
# Equal-pitch comparisons: range across sources, no interpolated trends. Analytical phase bound continuous.
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.7),gridspec_kw={'wspace':.38});fig.subplots_adjust(left=.105,right=.98,bottom=.19,top=.88)
for d,label,marker,c,offset in [('constant','Constant height','o',gray,-.018),('reset','Slope only','^',orange,0),('tangent','Height + slope','s',blue,.018)]:
    for p in [.25,.5,1.]:
        vals=[float(r['error_pct']) for r in facet if r['grid']=='18' and float(r['pitch_mm'])==p and r['design']==d];v=np.mean(vals)
        a.errorbar(p+offset,v,yerr=[[v-min(vals)],[max(vals)-v]],fmt=marker,ms=4.7,color=c,capsize=2.8,lw=1.1,label=label if p==.25 else None)
a.set(xlabel='Facet pitch (mm)',ylabel='Relative image error (%)',yscale='log',xticks=[.25,.5,1.],ylim=(.15,230));a.grid(axis='y',alpha=.15);a.legend(loc='lower right',frameon=False);panel(a,'(a)')
p=np.linspace(.15,1.04,500); bound=np.pi*m*p*p/(2*.00065*L*s*s);b.plot(p,bound,color=blue,lw=2,label='Analytical upper bound');b.fill_between(p,0,bound,color=blue,alpha=.075)
for pitch in [.25,.5,1.]:
    v=max(float(r['sampled_max_phase_error_rad']) for r in facet if r['grid']=='18' and float(r['pitch_mm'])==pitch and r['design']=='tangent');b.scatter(pitch,v,color=orange,s=26,zorder=3,label='Sampled maximum' if pitch==.25 else None)
b.set(xlabel='Facet pitch (mm)',ylabel='Unwrapped phase error (rad)',xticks=[.25,.5,1.],ylim=(0,6.5));b.legend(loc='upper left',frameon=False);b.grid(axis='y',alpha=.15);panel(b,'(b)');save(fig,'facet_comparison.pdf')
# Independent tests: no fabricated continuous interpolation.
fig,a=plt.subplots(figsize=(3.42,2.45));fig.subplots_adjust(left=.19,bottom=.19,right=.97,top=.95)
for j,marker,c,off in [(1,'o',blue,-.6),(2,'s',orange,0),(3,'^',teal,.6)]:
    v=[max(abs(float(r['mass_bias_percent'])) for r in cp11 if int(r['source'])==j and r['design'].startswith(f'h{h}_')) for h in (10,20,50)]
    a.scatter(np.array([10,20,50])+off,v,marker=marker,color=c,s=32,label=f'Source {j}')
a.axhline(5,ls='--',lw=.9,color=gray,label='5% criterion');a.set(xlabel='Facet height RMS (nm)',ylabel='Largest amplitude bias (%)',xticks=[10,20,50],ylim=(0,5.6),xlim=(5,55));a.legend(loc='upper left',bbox_to_anchor=(.015,.84),frameon=False,ncol=2);a.grid(axis='y',alpha=.15);save(fig,'piston_bias.pdf')
fig,a=plt.subplots(figsize=(3.42,2.65));fig.subplots_adjust(left=.19,bottom=.19,right=.97,top=.95)
for design,cal,label,marker,c,off in [('smooth','matched','Continuous','o',gray,-.024),('tangent','matched','Faceted','s',blue,-.012),('smooth_error','matched','Continuous + error','^',orange,0),('tangent_error','matched','Faceted + error','D',teal,.012),('tangent_error','mismatch_standard_fit','Reference mismatch','x','#9d4545',.024),('tangent_error','mismatch_gradient_fit','Expanded calibration','v',purple,.036)]:
    rr=[r for r in cp12 if r['design']==design and r['calibration']==cal];a.scatter([float(r['m'])/.003+off for r in rr],[float(r['mass_bias_pct']) for r in rr],label=label,marker=marker,color=c,s=25)
a.axhline(0,color=gray,lw=.7);a.set(xlabel='Injected amplitude / nominal amplitude',ylabel='Signed amplitude bias (%)',xticks=[.6,1,1.5],ylim=(-2.5,5.8),xlim=(.49,1.63));a.legend(loc='upper right',frameon=False,fontsize=7.1,ncol=2);a.grid(axis='y',alpha=.15);save(fig,'nonlinear_bias.pdf')
# reproducible rendering outputs zip
with zipfile.ZipFile(root/'CP15_figures.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ('recovery_maps.pdf','relief_layout.pdf','facet_comparison.pdf','piston_bias.pdf','nonlinear_bias.pdf'):z.write(out/name,name)
print('Five figures generated from archived data and analytic expressions.')
