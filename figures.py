"""Figures for the paper on analytic phases of mixed rank two."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm", "axes.linewidth": 0.6, "pdf.fonttype": 42})
KW = dict(bbox_inches="tight", metadata={"CreationDate": None})

a = lambda v: np.minimum(3 * v, 1 + v)
x = np.linspace(0, 1, 1001)
S, T = np.meshgrid(x, x)
hi, lo = np.maximum(S, T), np.minimum(S, T)
decay = a(S) + a(T) > 2
fail = (hi + 3 * lo <= 1) | (2 * hi + lo <= 1)
assert not (decay & fail).any()
z = np.where(decay, 1.0, np.where(fail, 0.55, 0.85))
fig, ax = plt.subplots(figsize=(3.4, 3.3))
ax.imshow(z, origin="lower", extent=(0, 1, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
ax.plot([0, 1], [1, 0], "k:", lw=1)
ax.plot([1 / 3], [1 / 3], "ko", ms=3); ax.text(.345, .36, r"$(\frac{1}{3},\frac{1}{3})$", fontsize=8)
ax.text(.62, .62, "decay"); ax.text(.08, .12, "no decay")
ax.set_xlabel("$s$"); ax.set_ylabel("$t$")
fig.savefig("fig_region.pdf", **KW); plt.close(fig)

L, N = 199, 5
M, R = N * L, N ** 3 * L
k = np.arange(M, 2 * M); j = np.arange(N, 2 * N)
frac = np.array([(int(q) ** 2) % L for q in k]) / L
h = np.floor(24 * N * frac).astype(int)
best = None
for c in np.unique(h):
    K = k[h == c]
    arcs = np.floor(12 * ((j * c / (24 * N)) % 1)).astype(int)
    for b in np.unique(arcs):
        J = j[arcs == b]
        if best is None or len(K) * len(J) > best[0]:
            best = (len(K) * len(J), K, J, b)
_, K, J, b = best
ph = np.array([[(int(q) * int(q) * int(r) % L) / L for r in J] for q in K]).ravel()   # j^2 k is an integer
rng = np.random.default_rng(20261230)
zr, wr = 1 + rng.random(len(K)), 1 + rng.random(max(len(J), 1))
rnd = (R * (zr[:, None] ** 2 * wr[None, :] + zr[:, None] * wr[None, :] ** 2)).ravel() % 1
assert ((ph - b / 12) % 1).max() < 1 / 6
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.6))
c = np.linspace(0, 2 * np.pi, 400)
for p, q in zip(ax, (ph, rnd)):
    p.plot(np.cos(c), np.sin(c), "k-", lw=.5)
    p.plot(np.cos(2 * np.pi * q), np.sin(2 * np.pi * q), "ko", ms=2.5, mfc="none", mew=.6)
    p.set_aspect("equal"); p.axis("off")
t = 2 * np.pi * (b / 12 + np.linspace(0, 1 / 6, 50))
ax[0].plot(1.1 * np.cos(t), 1.1 * np.sin(t), "k-", lw=1.5)
fig.savefig("fig_phases.pdf", **KW); plt.close(fig)
print("points", len(K), len(J), "mean modulus", abs(np.exp(2j * np.pi * ph).mean()), abs(np.exp(2j * np.pi * rnd).mean()))

# A cusp (p^2, p^3), pieces at three dyadic scales, normalized: second derivative of the graph minus one.
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4))
p = np.linspace(-1, 1, 500)
ax[0].plot(p ** 2, p ** 3, "k-", lw=.8)
for d, col in ((.5, "0.7"), (.25, "0.45"), (.125, "0")):
    for s in (1, -1):
        q = s * np.linspace(d, 2 * d, 40); ax[0].plot(q ** 2, q ** 3, color=col, lw=3, solid_capstyle="butt")
ax[0].set_title("$C(p)=(p^2,p^3)$", fontsize=9); ax[0].set_xlim(-.05, 1.05)
X0 = -0.9
q = np.linspace(-1, 1, 100)
xs, hs = [-1.0, X0], [1.0, 1.0]
for d, w in ((.5, .5), (.35, .3), (.25, .18), (.18, .11), (.125, .07)):
    for s in (1, -1):
        X = X0 + w * (q + 1) / 2
        xs += list(X); hs += list(1 + s * .35 * d * (q ** 2 - 1) * (1 + .5 * q)); X0 += w + .12 * w
        xs.append(X0); hs.append(1.0)
ax[1].plot(xs + [1.7], hs + [1.0], "k-", lw=.9); ax[1].axhline(1, color="k", ls=":", lw=.5)
ax[1].set_ylim(.6, 1.4); ax[1].set_xticks([]); ax[1].set_title("$G''$, schematic", fontsize=9)
fig.tight_layout(); fig.savefig("fig_packing.pdf", **KW); plt.close(fig)
