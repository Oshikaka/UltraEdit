"""Coupling of the source and target copies on one trajectory (sound latents (1, N, 64), masks (1, N, 1)).

Inside the region (pm = 1) the target copy is synchronously coupled to the source's forward path (the source path
uses its own noise, with no inversion and no network call) and is free from t = 1. Outside the region the copies use
fresh noise with the ODE (Euler) step (independent coupling) and stay on the source until the start time t0. Frames
beyond the clip's duration (zero padding) stay on the source for the whole trajectory. During the layout steps the
region grows with the target copy's attention (step_hook); at t_r the frames of the region where the two x0
estimates agree are scaled back towards the source; the agreement gate c sets the coupling strength kappa = c; the
last step keeps kappa = c (1 - M), so the source's detail residual is kept outside the moving support M.
"""
import torch
import torch.nn.functional as F


def forward_sde_path(x, sigmas, generator):
    """Forward SDE dY = -Y/(1-t) dt + sqrt(2t/(1-t)) dW from Y_0 = x, sampled exactly on the grid:
    Y_t = k Y_s + sqrt(t^2 - k^2 s^2) N with k = (1-t)/(1-s). Marginals Y_t ~ (1-t) x + t N; Y_1 is pure noise.
    Returns path(sigma) -> state."""
    states, y, s = {0.0: x.float().clone()}, x.float().clone(), 0.0
    for t in sorted(float(v) for v in sigmas if v > 0):
        k = (1 - t) / (1 - s)
        n = torch.randn(x.shape, generator=generator, device=x.device)
        y = k * y + max(t * t - (k * s) ** 2, 0.0) ** 0.5 * n
        states[round(t, 9)], s = y.clone(), t
    return lambda sigma: states[round(float(sigma), 9)]


def ddpm_coeffs(t, tn):
    """Posterior of the forward SDE: q(z_tn | z_t, x0) = N(c1 x0 + c2 z_t, sig^2). Returns (c1, c2, sig)."""
    k = (1 - t) / (1 - tn)
    s2 = max(t * t - (k * tn) ** 2, 0.0)
    return (1 - tn) * s2 / (t * t), k * tn * tn / (t * t), (s2 ** 0.5) * tn / t


def chan_rms(x):
    """(1, N, C) -> (1, N, 1)."""
    return x.float().pow(2).mean(-1, keepdim=True).sqrt()


def pool_t(x, k=3):
    """k-frame average over time: (1, N, 1)."""
    return F.avg_pool1d(x.transpose(1, 2), k, 1, k // 2, count_include_pad=False).transpose(1, 2)


@torch.no_grad()
def coupled_edit(v_pair, x_src, sigmas, pm, M, seed, valid, t0=0.919 + 1e-6, t_r=0.7, agree=(2.0, 4.0), cap=0.25,
                 gate=(2.0, 4.0), step_hook=None, tr_hook=None):
    """One trajectory. Returns the edited latent (1, N, 64).

    pm:     (1, N, 1) hard {0, 1} region (synchronous coupling, start time 1); step_hook may grow it in place.
    M:      (1, N, 1) soft moving support in [0, 1]; tr_hook may enlarge it in place. Last step: kappa = c (1 - M).
    valid:  (1, N, 1) {0, 1}: frames within the clip's duration; the others stay on the source.
    t0:     outside the region the state stays on the source (D = 0) while t > t0.
    t_r, agree, cap: scaling back at the first grid time <= t_r: d = channel RMS of x0_tar - x0_src, floor = median
            of d on valid frames outside the region (at most cap), w = clip((k2 - d / floor) / (k2 - k1), 0, 1)
            averaged over 3 frames and restricted to the region; Z <- w X + (1 - w) Z, then the step is recomputed
            with the same noise.
    gate:   (k1, k2) of the agreement gate c (floor = median of d on valid frames with M < 0.5, c = max(c, 1 - M),
            minimum over time).
    Noise: at every step the fresh noise of the independent coupling is drawn first, then the target's own Brownian
    increment, both from a generator seeded with `seed`; the source path uses seed + 999 (callers pass
    seed = run seed * 1000).
    """
    dev = x_src.device
    X = x_src.float()
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = forward_sde_path(X, sigmas, torch.Generator(device=dev).manual_seed(seed + 999))
    vmask = valid.to(X)
    z = X.clone()
    T = len(sigmas) - 1
    scaled_back = False
    c_gate = None

    def step_eval(z, t, noise):
        pmf = pm.to(X)
        z_src = pmf * path(t) + (1 - pmf) * ((1 - t) * X + t * noise)
        z_tar = z_src + (z - X)              # difference form: at zero edit z_tar equals z_src bit for bit
        v_s, v_t = v_pair(z_src, z_tar, t)
        return dict(z_src=z_src, z_tar=z_tar, x0_s=z_src - t * v_s, x0_t=z_tar - t * v_t, v_t=v_t)

    for i in range(T):
        t, tn = sigmas[i], sigmas[i + 1]
        h = t - tn
        noise = torch.randn(X.shape, generator=gen, device=dev)
        eps = torch.randn(X.shape, generator=gen, device=dev)
        ev = step_eval(z, t, noise)
        if not scaled_back and t <= t_r + 1e-6:
            scaled_back = True
            if tr_hook is not None:
                tr_hook(t, ev)
            d = chan_rms(ev["x0_t"] - ev["x0_s"])
            out = (pm < 0.5) & (vmask > 0.5)
            floor_raw = float(d[out].median()) if bool(out.any()) else float(d[vmask > 0.5].median())
            floor = min(floor_raw, cap)
            k1, k2 = agree
            w = ((k2 - d / (floor + 1e-6)) / (k2 - k1)).clamp(0, 1)
            w = pool_t(w) * pm.to(w)
            z = w * X + (1 - w) * z
            ev = step_eval(z, t, noise)
        # outside the region: fresh noise + ODE step, Z + (h/t)(dx0 - D) (= Z + (tn - t)(v_t - v_s))
        z_fe = z + (h / t) * ((ev["x0_t"] - ev["x0_s"]) - (z - X))
        # inside the region: synchronous coupling to the source's forward path (difference form)
        c1, c2, sig = ddpm_coeffs(t, tn)
        r = path(tn) - (c1 * ev["x0_s"] + c2 * ev["z_src"])
        d = chan_rms(ev["x0_t"] - ev["x0_s"])
        Mx = M.to(d)
        st = (Mx < 0.5) & (vmask > 0.5)
        floor = d[st].median() if bool(st.any()) else d.median()
        c = pool_t(((gate[1] - d / (floor + 1e-6)) / (gate[1] - gate[0])).clamp(0, 1))
        c = torch.maximum(c, 1 - Mx)
        c_gate = c if c_gate is None else torch.minimum(c, c_gate)
        kappa = c_gate * (1 - M.to(X)) if tn == 0.0 else c_gate
        z_sy = X + c1 * (ev["x0_t"] - ev["x0_s"]) + c2 * (ev["z_tar"] - ev["z_src"]) + (kappa - 1) * r \
            + (1 - kappa * kappa).clamp_min(0).sqrt() * sig * eps
        pmf = pm.to(X)
        z_new = pmf * z_sy + (1 - pmf) * z_fe
        if t > t0:                           # outside the region: still on the source
            z_new = pmf * z_new + (1 - pmf) * X
        z_new = vmask * z_new + (1 - vmask) * X       # zero-padded frames beyond the duration stay on the source
        z = z_new
        if step_hook is not None:
            step_hook(i, t, tn, ev)
    return z
