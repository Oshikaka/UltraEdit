"""Coupling of the source and target copies on one trajectory for speech (mel canvases (1, N, 100), masks (1, N, 1)).

The canvas is one mel sequence [reference speech | source speech]: the reference (another sentence of the same
speaker) is F5's in-context condition shared by both copies. It stays on the source for the whole trajectory (exit
time 0), and on its frames x0 is the known content.

Inside the region (pm = 1) the target copy is synchronously coupled to the source's forward path and is free from
s = 1; outside it uses fresh noise with the ODE (Euler) step and stays on the source until the start time t0. At t_r
the frames of the region where the two x0 estimates agree are scaled back towards the source; the agreement gate c
sets the coupling strength kappa = c, and the last step uses kappa = c (1 - M).
"""
import torch
import torch.nn.functional as F


def forward_sde_path(x, sigmas, generator):
    """Forward SDE dY = -Y/(1-s) ds + sqrt(2s/(1-s)) dW from Y_0 = x, sampled exactly on the grid:
    Y_s = k Y_r + sqrt(s^2 - k^2 r^2) N with k = (1-s)/(1-r). Marginals Y_s ~ (1-s) x + s N. Returns path(sigma)."""
    states, y, r = {0.0: x.float().clone()}, x.float().clone(), 0.0
    for s in sorted(float(v) for v in sigmas if v > 0):
        k = (1 - s) / (1 - r)
        n = torch.randn(x.shape, generator=generator, device=x.device)
        y = k * y + max(s * s - (k * r) ** 2, 0.0) ** 0.5 * n
        states[round(s, 9)], r = y.clone(), s
    return lambda sigma: states[round(float(sigma), 9)]


def ddpm_coeffs(s, sn):
    """Posterior of the forward SDE: q(z_sn | z_s, x0) = N(c1 x0 + c2 z_s, sig^2). Returns (c1, c2, sig)."""
    k = (1 - s) / (1 - sn)
    s2 = max(s * s - (k * sn) ** 2, 0.0)
    return (1 - sn) * s2 / (s * s), k * sn * sn / (s * s), (s2 ** 0.5) * sn / s


def chan_rms(x):
    return x.float().pow(2).mean(-1, keepdim=True).sqrt()


def pool_t(x, k=3):
    return F.avg_pool1d(x.transpose(1, 2), k, 1, k // 2, count_include_pad=False).transpose(1, 2)


@torch.no_grad()
def coupled_edit(v_pair, X, sigmas, pm, M, seed, held, t0=0.919 + 1e-6, t_r=0.7, agree=(2.0, 4.0), cap=0.15,
                 gate=(2.0, 4.0), pool=9):
    """One trajectory. Returns the edited canvas (1, N, 100).

    X:      (1, N, 100) source canvas.
    pm:     (1, N, 1) {0, 1}: region (synchronous coupling, start time 1).
    M:      (1, N, 1) in [0, 1]: moving support; last step kappa = c (1 - M).
    held:   (1, N, 1) {0, 1}: condition frames (the reference); they stay on the source for the whole trajectory.
    t0:     outside the region the state stays on the source (D = 0) while s > t0.
    t_r, agree, cap: scaling back at the first grid time <= t_r: d = channel RMS of x0_tar - x0_src, floor = median
            of d on generated frames outside the region (at most cap), w = clip((k2 - d / floor) / (k2 - k1), 0, 1)
            averaged over `pool` frames and restricted to the region; Z <- w X + (1 - w) Z, then the step is
            recomputed with the same noise. Skipped when the region covers every generated frame (no floor).
    gate:   (k1, k2) of the agreement gate c (floor on generated frames with M < 0.5, c = max(c, 1 - M), minimum over
            time); kappa = 1 while there is no such frame.
    Noise: at every step the fresh noise is drawn first, then the target's own Brownian increment eps (generator
    `seed`); the source path uses seed + 999 (callers pass seed = run seed * 1000).
    """
    dev = X.device
    X = X.float()
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = forward_sde_path(X, sigmas, torch.Generator(device=dev).manual_seed(seed + 999))
    held, pm = held.to(X), pm.to(X)
    Mx = M.to(X)
    genf = 1 - held                                    # generated frames (for the floors)
    z = X.clone()
    T = len(sigmas) - 1
    scaled_back = False
    c_gate = None

    def step_eval(z, s, noise):
        z_src = pm * path(s) + (1 - pm) * ((1 - s) * X + s * noise)
        z_tar = held * z_src + (1 - held) * (z_src + (z - X))         # condition frames: the noised known content
        v_s, v_t = v_pair(z_src, z_tar, s)
        x0_s = held * X + (1 - held) * (z_src - s * v_s)
        x0_t = held * X + (1 - held) * (z_tar - s * v_t)
        return dict(z_src=z_src, z_tar=z_tar, x0_s=x0_s, x0_t=x0_t)

    def med(d, m):
        sel = m > 0.5
        return float(d[sel].median()) if bool(sel.any()) else None

    for i in range(T):
        s, sn = sigmas[i], sigmas[i + 1]
        h = s - sn
        noise = torch.randn(X.shape, generator=gen, device=dev)
        eps = torch.randn(X.shape, generator=gen, device=dev)
        ev = step_eval(z, s, noise)
        if not scaled_back and s <= t_r + 1e-6:
            scaled_back = True
            d = chan_rms(ev["x0_t"] - ev["x0_s"])
            floor_raw = med(d, (1 - pm) * genf * (1 - held))
            if floor_raw is not None:
                floor = min(floor_raw, cap)
                k1, k2 = agree
                w = ((k2 - d / (floor + 1e-6)) / (k2 - k1)).clamp(0, 1)
                w = pool_t(w, pool) * pm * (1 - held)
                z = w * X + (1 - w) * z
                ev = step_eval(z, s, noise)
        dx0 = ev["x0_t"] - ev["x0_s"]
        z_fe = z + (h / s) * (dx0 - (z - X))                      # outside the region: fresh noise + ODE step
        c1, c2, sig = ddpm_coeffs(s, sn)
        r = path(sn) - (c1 * ev["x0_s"] + c2 * ev["z_src"])
        d = chan_rms(dx0)
        fl = med(d, (Mx < 0.5).to(X) * genf * (1 - held))
        if fl is not None:
            c = pool_t(((gate[1] - d / (fl + 1e-6)) / (gate[1] - gate[0])).clamp(0, 1), pool)
            c = torch.maximum(c, 1 - Mx)
            c_gate = c if c_gate is None else torch.minimum(c, c_gate)
        cg = c_gate if c_gate is not None else torch.ones_like(X[..., :1])
        kappa = cg * (1 - Mx) if sn == 0.0 else cg
        z_sy = X + c1 * dx0 + c2 * (ev["z_tar"] - ev["z_src"]) + (kappa - 1) * r \
            + (1 - kappa * kappa).clamp_min(0).sqrt() * sig * eps
        z_new = pm * z_sy + (1 - pm) * z_fe
        if s > t0:
            z_new = pm * z_new + (1 - pm) * X                      # outside the region: still on the source
        z_new = held * X + (1 - held) * z_new                      # the reference stays on the source
        z = z_new
    return held * X + (1 - held) * z
