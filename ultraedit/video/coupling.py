"""One editing trajectory of the video editor (the coupling field of the image editor, applied to Wan2.1 latents).

Displacement form: the state is Z = X + D (X the source latent, D the displacement), the source copy is
    Z_src = mu * Y_t + (1 - mu) * ((1 - t) X + t N_t)
(Y the forward path of X inside the region mu, fresh noise N_t outside), and the target copy is Z_tar = Z_src + D.

  * Outside mu (independent coupling): the ODE (Euler) step on the displacement, held at the source until the start
    time t0 = 0.919 (exit time of the background).
  * Inside mu (synchronous coupling): the posterior step of the forward SDE, driven by the source path's own residual,
    from t = 1. With the agreement gate c the target takes the share kappa = c of that residual and fresh noise for
    the rest (exact per-step noise variance for kappa in [0, 1]).
  * Scaling back at t_r = 0.7: tokens of mu where the two clean estimates agree are moved back toward the source, and the
    step is evaluated again with the same noise. Optionally also at earlier grid steps (`scale_back_times`).
  * Last step: kappa = c (1 - M), i.e. the source detail residual is kept only outside the moving support M.
"""
import torch
import torch.nn.functional as F


def forward_sde_path(x, sigmas, generator):
    """Forward SDE dY = -Y / (1 - t) dt + sqrt(2 t / (1 - t)) dW from Y_0 = x, sampled exactly on the grid:
    Y_t = k Y_s + sqrt(t^2 - k^2 s^2) N with k = (1 - t) / (1 - s), so that Y_t ~ (1 - t) x + t N and Y_1 is pure noise.
    No network call and no inversion. Returns path(sigma) -> latent."""
    states, y, s = {0.0: x.float().clone()}, x.float().clone(), 0.0
    for t in sorted(float(v) for v in sigmas if v > 0):
        k = (1 - t) / (1 - s)
        n = torch.randn(x.shape, generator=generator, device=x.device)
        y = k * y + max(t * t - (k * s) ** 2, 0.0) ** 0.5 * n
        states[round(t, 9)], s = y.clone(), t
    return lambda sigma: states[round(float(sigma), 9)]


def posterior_coeffs(t, tn):
    """Posterior of the forward SDE, q(z_tn | z_t, x0) = N(b x0 + a z_t, sig^2). Returns (b, a, sig)."""
    k = (1 - t) / (1 - tn)
    s2 = max(t * t - (k * tn) ** 2, 0.0)
    return (1 - tn) * s2 / (t * t), k * tn * tn / (t * t), (s2 ** 0.5) * tn / t


def chan_rms(x):
    """Root mean square over the latent channels: (1, C, F', H, W) -> (1, 1, F', H, W)."""
    return x.float().pow(2).mean(1, keepdim=True).sqrt()


def pool3(x):
    """3 x 3 average within each frame (no temporal smoothing): (1, 1, F', H, W)."""
    B, C, Fr, H, W = x.shape
    y = x.permute(0, 2, 1, 3, 4).reshape(B * Fr, C, H, W)
    y = F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
    return y.reshape(B, Fr, C, H, W).permute(0, 2, 1, 3, 4)


@torch.no_grad()
def coupled_edit(v_pair, x_src, sigmas, pm, M, seed, t0=0.919 + 1e-6, t_r=0.7, agree=(2.0, 4.0), cap=0.25,
                 gate=(2.0, 4.0), scale_back_times=(), step_hook=None, t_r_hook=None, info=None):
    """Run one trajectory and return the edited latent.

    v_pair(z_src, z_tar, t) -> (v_src, v_tar): guided velocities of the two copies.
    pm:    (1, 1, F', H, W) hard {0, 1} region mu (grown in place by `step_hook` during the layout phase).
    M:     soft moving support in [0, 1] inside mu (grown in place by `t_r_hook`).
    t0:    outside mu the displacement is held at 0 while t > t0 (first step after 0.919 is t = 0.900 on the grid).
    t_r, agree, cap: scaling back with agree = (k1, k2). d = channel RMS of x0_tar - x0_src, reference level = median
           of d outside mu (at most `cap`), w = clip((k2 - d / ref) / (k2 - k1), 0, 1), 3 x 3 average within each frame, times mu;
           Z <- w X + (1 - w) Z, then the step is evaluated again with the same noise.
    gate:  (k1, k2) of the agreement gate c: the same rule with the reference level = median of d where M < 0.5,
           c = max(pool(clip(...)), 1 - M) (released only inside M), running minimum over time. kappa = c inside mu.
    scale_back_times: earlier times at which the scaling back is repeated (each at the first grid step t <= tau), with
           the same rule; `t_r_hook` is not called there. Empty = once at t_r.
    step_hook(i, t, tn, ev): called after each update (region growth); t_r_hook(t, ev): called before the scaling back
           at t_r (moving-support growth).
    Seeds: each step draws the fresh noise, then the target's own Brownian increment, from a generator seeded with
    `seed`; the forward path uses seed * 1000 + 999.
    """
    dev = x_src.device
    X = x_src.float()
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = forward_sde_path(X, sigmas, torch.Generator(device=dev).manual_seed(seed * 1000 + 999))
    z = X.clone()
    T = len(sigmas) - 1
    done_t_r = False
    c_gate = None
    info = info if info is not None else {}
    extra = sorted((float(v) for v in scale_back_times if float(v) > t_r + 1e-6), reverse=True)

    def evaluate(z, t, noise):
        pmf = pm.to(X)
        z_src = pmf * path(t) + (1 - pmf) * ((1 - t) * X + t * noise)
        z_tar = z_src + (z - X)              # displacement form: identical copies for a zero edit
        v_s, v_t = v_pair(z_src, z_tar, t)
        return dict(z_src=z_src, z_tar=z_tar, x0_s=z_src - t * v_s, x0_t=z_tar - t * v_t)

    def agreement_weight(ev):
        d = chan_rms(ev["x0_t"] - ev["x0_s"])
        out = pm < 0.5
        ref = float(d[out].median()) if bool(out.any()) else float(d.median())
        ref = min(ref, cap)
        k1, k2 = agree
        w = ((k2 - d / (ref + 1e-6)) / (k2 - k1)).clamp(0, 1)
        return pool3(w) * pm.to(w), ref

    for i in range(T):
        t, tn = sigmas[i], sigmas[i + 1]
        h = t - tn
        noise = torch.randn(X.shape, generator=gen, device=dev)
        eps = torch.randn(X.shape, generator=gen, device=dev)
        ev = evaluate(z, t, noise)
        at_t_r = not done_t_r and t <= t_r + 1e-6
        if extra and not at_t_r and t <= extra[0] + 1e-6:          # repeated scaling back before t_r
            extra = [v for v in extra if t > v + 1e-6]
            w, ref = agreement_weight(ev)
            z = w * X + (1 - w) * z
            info.setdefault("scale_back_early", []).append(dict(t=round(t, 4), ref=round(ref, 4)))
            ev = evaluate(z, t, noise)
        if at_t_r:                                                  # scaling back at t_r
            done_t_r = True
            extra = []
            if t_r_hook is not None:
                t_r_hook(t, ev)
            w, ref = agreement_weight(ev)
            z = w * X + (1 - w) * z
            info["scale_back_t_r"] = dict(t=round(t, 4), ref=round(ref, 4))
            ev = evaluate(z, t, noise)
        # outside mu: ODE (Euler) step on the displacement, Z + (h / t)(dx0 - D) = Z + (tn - t)(v_t - v_s)
        z_ode = z + (h / t) * ((ev["x0_t"] - ev["x0_s"]) - (z - X))
        # inside mu: posterior step driven by the forward path's residual r
        b, a, sig = posterior_coeffs(t, tn)
        r = path(tn) - (b * ev["x0_s"] + a * ev["z_src"])
        d = chan_rms(ev["x0_t"] - ev["x0_s"])
        Mx = M.to(d)
        st = Mx < 0.5
        ref = d[st].median() if bool(st.any()) else d.median()
        c = pool3(((gate[1] - d / (ref + 1e-6)) / (gate[1] - gate[0])).clamp(0, 1))
        c = torch.maximum(c, 1 - Mx)
        c_gate = c if c_gate is None else torch.minimum(c, c_gate)
        kappa = c_gate * (1 - M.to(X)) if tn == 0.0 else c_gate
        z_post = X + b * (ev["x0_t"] - ev["x0_s"]) + a * (ev["z_tar"] - ev["z_src"]) + (kappa - 1) * r \
            + (1 - kappa * kappa).clamp_min(0).sqrt() * sig * eps
        pmf = pm.to(X)
        z_new = pmf * z_post + (1 - pmf) * z_ode
        if t > t0:                                                  # background held at the source until t0
            z_new = pmf * z_new + (1 - pmf) * X
        z = z_new
        if step_hook is not None:
            step_hook(i, t, tn, ev)
    return z
