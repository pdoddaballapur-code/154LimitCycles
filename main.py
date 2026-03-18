import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ODEs:
#   dX/dt = 1 / (1 + Z^n)  -  alpha * X        [mRNA, repressed by nuclear protein Z]
#   dY/dt = alpha * X       -  alpha * Y       [cytoplasmic protein, produced from mRNA]
#   dZ/dt = alpha * Y       -  alpha * Z       [nuclear protein, produced from cytoplasmic]
#
#   X = mRNA (IκBα)
#   Y = cytoplasmic protein P1
#   Z = nuclear protein P2 (the repressor)
#   n = Hill coefficient (n=10 required for 3-variable system to oscillate)
#   alpha = 0.1 (equal degradation/transfer rates for all species)


def system(t, y):
    X, Y, Z = y
    n     = 10    # Hill coefficient
    alpha = 0.1   # shared degradation/transfer rate
    vs    = 0.9   # max transcription rate

    dX = vs / (1.0 + Z**n) - alpha * X   # mRNA
    dY = alpha * X          - alpha * Y   # cytoplasmic protein
    dZ = alpha * Y          - alpha * Z   # nuclear protein (repressor)
    return [dX, dY, dZ]

# Initial condition
y0 = [0, 0, 0]

t_span = (0, 400)
t_eval = np.linspace(0, 400, 12000)

sol = solve_ivp(system, t_span, y0, t_eval=t_eval,
                method='RK45', rtol=1e-10, atol=1e-12)

t, X, Y, Z = sol.t, sol.y[0], sol.y[1], sol.y[2]

X_um = X * 2.0
Y_um = Y * 2.0
Z_um = Z * 2.0


n  = 10
vs = 1.0
NFkB_activity = vs / (1.0 + Z**n)
#normalize for graph
NFkB_norm     = NFkB_activity / NFkB_activity.max()

# Plots
fig = plt.figure(figsize=(12, 10), facecolor='#0d1117')
gs  = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.35,
                       left=0.08, right=0.97, top=0.91, bottom=0.06)

ax1 = fig.add_subplot(gs[0, :])
ax2 = fig.add_subplot(gs[1, :])
ax3 = fig.add_subplot(gs[2, 0])
ax4 = fig.add_subplot(gs[2, 1])

fig.suptitle('Oscillatory NF-κB Three-Step Transcription–Translation Model\n'
             'mRNA → Cytoplasmic IκBα → Nuclear IκBα–NF-κB (negative feedback)',
             color='white', fontsize=13, fontweight='bold')

COLORS = {'mrna': '#58a6ff', 'cyto': '#3fb950', 'nuc': '#f78166', 'nfkb': '#e3b341'}
BG, GRID = '#161b22', '#21262d'

for ax in [ax1, ax2, ax3, ax4]:
    ax.set_facecolor(BG)
    ax.tick_params(colors='white', labelsize=9)
    for sp in ax.spines.values():
        sp.set_color('#30363d')
    ax.grid(True, color=GRID, linewidth=0.7)

ax1.plot(t, X_um, label='IκBα mRNA (X)',              color=COLORS['mrna'], lw=1.8)
ax1.plot(t, Y_um, label='IκBα cytoplasmic (Y)',        color=COLORS['cyto'], lw=1.8)
ax1.plot(t, Z_um, label='IκBα–NF-κB nuclear (Z)',     color=COLORS['nuc'],  lw=1.8)
ax1.set_ylabel('Concentration (µM)', color='white', fontsize=10)
ax1.set_title('IκBα Species — Sustained Oscillations', color='#8b949e', fontsize=10)
ax1.legend(facecolor='#21262d', edgecolor='#30363d', labelcolor='white', fontsize=9)


ax2_twin = ax2.twinx()
ax2_twin.set_facecolor(BG)
ax2_twin.tick_params(colors=COLORS['nfkb'], labelsize=9)
ax2_twin.spines['right'].set_color(COLORS['nfkb'])

ax2.plot(t, Z_um,       label='IκBα–NF-κB nuclear (Z)',  color=COLORS['nuc'],  lw=1.8)
ax2_twin.plot(t, NFkB_norm, label='Free NF-κB activity',  color=COLORS['nfkb'], lw=1.8, linestyle='--')

ax2.set_ylabel('IκBα–NF-κB (µM)',      color='white',          fontsize=10)
ax2_twin.set_ylabel('NF-κB activity\n(normalised)', color=COLORS['nfkb'], fontsize=10)
ax2.set_title('NF-κB Activity is Anti-Phase to Nuclear IκBα', color='#8b949e', fontsize=10)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2,
           facecolor='#21262d', edgecolor='#30363d', labelcolor='white', fontsize=9)

mask = (t >= 100) & (t <= 250)
ax3.plot(t[mask], X_um[mask],   color=COLORS['mrna'], lw=2, label='IκBα mRNA')
ax3.plot(t[mask], Y_um[mask],   color=COLORS['cyto'], lw=2, label='IκBα cytoplasmic')
ax3.plot(t[mask], Z_um[mask],   color=COLORS['nuc'],  lw=2, label='IκBα nuclear')
ax3_twin = ax3.twinx()
ax3_twin.set_facecolor(BG)
ax3_twin.tick_params(colors=COLORS['nfkb'], labelsize=9)
ax3_twin.spines['right'].set_color(COLORS['nfkb'])
ax3_twin.plot(t[mask], NFkB_norm[mask], color=COLORS['nfkb'], lw=2,
              linestyle='--', label='NF-κB activity')
ax3.set_xlabel('Time (hours)', color='white', fontsize=10)
ax3.set_ylabel('Concentration (µM)', color='white', fontsize=10)
ax3_twin.set_ylabel('NF-κB (norm.)', color=COLORS['nfkb'], fontsize=9)
ax3.set_title('Zoom: 100–250 h', color='#8b949e', fontsize=10)

sc = ax4.scatter(Y_um[::2], Z_um[::2], c=t[::2], cmap='plasma', s=1.2, alpha=0.7)
cbar = fig.colorbar(sc, ax=ax4, pad=0.02)
cbar.set_label('Time (h)', color='white', fontsize=9)
cbar.ax.yaxis.set_tick_params(color='white', labelsize=8)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')
ax4.set_xlabel('IκBα cytoplasmic (µM)', color='white', fontsize=10)
ax4.set_ylabel('IκBα–NF-κB nuclear (µM)', color='white', fontsize=10)
ax4.set_title('Phase Portrait — Limit Cycle', color='#8b949e', fontsize=10)

plt.savefig('oscillatory_nfkb.png', dpi=160, bbox_inches='tight', facecolor='#0d1117')
plt.show()