from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse

# Consistent manuscript-style font
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
})

# Physical parameters carried over from archived source
R, L, n = 10.0, 300.0, 1.49
soft = 0.065
nom = np.array([0.003, 0.97, 0.24])

def pot(x, y, p):
    mm, xx, yy = p
    X = x - xx
    Y = y - yy
    d = X * X + Y * Y + soft * soft
    return 0.5 * mm * np.log(d), mm * X / d, mm * Y / d

fig, (axa, axb) = plt.subplots(
    1, 2, figsize=(8.6, 3.0), gridspec_kw={'width_ratios': [1.32, 1.0]}, constrained_layout=True
)

# ---------------- Panel (a): cleaned schematic ----------------
axa.set_xlim(0, 11)
axa.set_ylim(0, 4.8)
axa.axis('off')

# optical axis and rays
axis_y = 2.35
ray_top, ray_bot = 2.54, 2.16
axa.plot([0.5, 10.2], [axis_y, axis_y], ls=(0, (1.2, 2.2)), lw=1.0, color='0.25', zorder=1)
for yy in [ray_top, ray_bot]:
    axa.annotate('', xy=(9.95, yy), xytext=(0.92, yy), arrowprops=dict(arrowstyle='->', lw=1.0, color='#B55B36'))

# source
axa.add_patch(Rectangle((0.55, 1.55), 0.28, 1.5, facecolor='#B55B36', edgecolor='0.25', lw=0.8))
axa.text(0.69, 0.95, 'Source', ha='center', va='center', fontsize=10.5)

# main lens and removable insert at shared plane
lens_x = 3.45
for x0, fc in [(3.35, '#8FB8D0'), (3.58, '#4585A8')]:
    axa.add_patch(Rectangle((x0, 1.25), 0.16, 1.95, facecolor=fc, edgecolor='0.25', lw=0.7))
# simple facet marks in insert
for yy in np.linspace(1.45, 3.0, 6):
    axa.plot([3.60, 3.74], [yy, yy], color='white', lw=0.7)

axa.text(lens_x, 0.92, 'Main lens + insert', ha='center', va='center', fontsize=10.2)
axa.text(lens_x, 0.48, '(same effective plane)', ha='center', va='center', fontsize=9.6, color='0.25')

# relay lenses as ellipses
for cx in [5.55, 8.08]:
    axa.add_patch(Ellipse((cx, 2.35), 0.22, 2.2, facecolor='#BFD5E6', edgecolor='#2E6E9E', lw=1.0))

# pupil stop
axa.add_patch(Rectangle((6.95, 2.68), 0.10, 0.77, facecolor='0.25', edgecolor='0.15', lw=0.7))
axa.add_patch(Rectangle((6.95, 1.25), 0.10, 0.77, facecolor='0.25', edgecolor='0.15', lw=0.7))

# detector / camera
axa.add_patch(Rectangle((9.05, 1.55), 0.22, 1.5, facecolor='#6B7A86', edgecolor='0.25', lw=0.8))
axa.text(9.16, 0.95, 'Camera', ha='center', va='center', fontsize=10.5)

# labels placed away from drawing
axa.text(6.82, 3.85, '1:1 imaging relay', ha='center', va='center', fontsize=10.8)
axa.text(7.00, 0.95, 'Pupil', ha='center', va='center', fontsize=10.5)

# distance bracket
axa.annotate('', xy=(3.52, 4.15), xytext=(0.69, 4.15), arrowprops=dict(arrowstyle='<->', lw=0.9, color='0.35'))
axa.text(2.10, 4.35, r'$L = 300\ \mathrm{mm}$', ha='center', va='center', fontsize=11.5)

axa.text(0.03, 4.58, '(a)', fontsize=13, fontweight='bold', ha='left', va='top')

# ---------------- Panel (b): relief section ----------------
xx = np.linspace(8.15, 11.25, 1600)
yy = np.full_like(xx, nom[2] * R)
z = pot(xx / R, yy / R, nom)[0]
pitch = 0.5
cx = ((np.floor((xx + 16) / pitch) + 0.5) * pitch - 16) / R
cy = ((np.floor((yy + 16) / pitch) + 0.5) * pitch - 16) / R
pc, ax, ay = pot(cx, cy, nom)
tan = pc + ax * (xx / R - cx) + ay * (yy / R - cy)
factor = -R * R / (L * (n - 1)) * 1e3
offset = z[0]

axb.plot(xx, factor * (z - offset), color='0.35', lw=1.8, label='Continuous')
for i, k in enumerate(np.unique(cx)):
    take = cx == k
    axb.plot(xx[take], factor * (tan[take] - offset), color='#245F85', lw=2.0,
             label='Tangent facets' if i == 0 else None)
for xv in np.unique(np.round(xx * 2) / 2):
    axb.axvline(xv, color='0.85', lw=0.8, zorder=0)
axb.set_xlim(8.0, 11.3)
axb.set_xlabel(r'$X$ (mm)')
axb.set_ylabel(r'Relative height ($\mu$m)')
axb.legend(frameon=False, fontsize=8.8, loc='lower center')
axb.spines['top'].set_visible(False)
axb.spines['right'].set_visible(False)
axb.text(0.01, 0.98, '(b)', transform=axb.transAxes, fontsize=13, fontweight='bold', ha='left', va='top')

out = Path(__file__).resolve().parent / 'relief_layout.pdf'
fig.savefig(out)
fig.savefig(str(out.with_name('relief_layout_fixed_preview.png')), dpi=220)
print(f'Wrote {out}')
