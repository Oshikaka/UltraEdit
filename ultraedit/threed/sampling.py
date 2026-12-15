"""Sampling and coupled editing on the two rectified-flow stages of TRELLIS-text.

Notation as in the image editor: ``Z_t = (1 - t) X + t N`` (TRELLIS's ``sigma_min = 1e-5`` is ignored),
``v ~ E[N - X | Z_t]``, clean estimate ``x0 = z - t v``.

* Structure stage: dense latent (1, 8, 16, 16, 16), decoded to 64^3 occupancy logits. The flow model is a 28-block DiT
  with cross-attention to the 77 CLIP text tokens.
* Latent stage: features (N, 8) (normalized) on the active voxels (N, 4), decoded to Gaussians (or a mesh).

An edit runs one coupled trajectory per stage with the same update: inside the region ``mu`` the source copy follows the
forward path (synchronous coupling) and the target copy takes the posterior step weighted by the agreement gate ``c``;
outside ``mu`` the copies share fresh noise with the ODE (Euler) step from the start time ``t0``; the edit is scaled back
once at ``t_r``. With ``mu`` empty the update reduces to the independent coupling with the ODE step.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .voxels import match_coords, sparse_pool3

ABS_FLOOR = 0.01    # absolute floor of the no-change level (structure latents: object tokens RMS 0.5-0.9, empty 0.005-0.04)


# ------------------------------------------------------------------ time grid and velocities
def tgrid(steps=25, rescale=3.0):
    """TRELLIS's grid: linspace(1, 0) mapped by t' = r t / (1 + (r - 1) t). Python floats, ending at 0."""
    t = np.linspace(1, 0, steps + 1)
    t = rescale * t / (1 + (rescale - 1) * t)
    return [float(x) for x in t]


class AttentionCapture:
    """Accumulates the cross-attention maps of the structure flow model (only while ``on``; conditional rows only):
    ``acc[(copy, layer)]`` is a sum of (4096, 77) maps. ``maps()`` averages over the layers and the calls."""

    def __init__(self, layers=range(28)):
        self.layers = set(layers)
        self.on = False
        self.rows = None          # {copy: row of the conditional input in the batch}
        self.acc = {}
        self.n = {}

    def reset(self):
        self.acc, self.n = {}, {}

    def maps(self, layers=None):
        out = {}
        for (br, l), v in self.acc.items():
            if layers is None or l in layers:
                s, n = out.get(br, (0, 0))
                out[br] = (s + v / self.n[(br, l)], n + 1)
        return {br: s / n for br, (s, n) in out.items()}


def install_capture(model, cap):
    """Wraps each block's ``cross_attn.forward``: while ``cap.on``, recomputes softmax(q k^T / sqrt(d)) (mean over
    heads) and adds it to ``cap.acc``. The block output itself is unchanged."""
    for bi, blk in enumerate(model.blocks):
        ca = blk.cross_attn
        orig = ca.forward

        def fwd(x, context=None, indices=None, _orig=orig, _ca=ca, _bi=bi):
            out = _orig(x, context, indices)
            if cap.on and _bi in cap.layers and cap.rows:
                B, L, _ = x.shape
                q = _ca.to_q(x).reshape(B, L, _ca.num_heads, -1)
                k = _ca.to_kv(context).reshape(B, context.shape[1], 2, _ca.num_heads, -1)[:, :, 0]
                if _ca.qk_rms_norm:
                    q, k = _ca.q_rms_norm(q), _ca.k_rms_norm(k)
                for br, r in cap.rows.items():
                    a = torch.einsum("lhc,mhc->hlm", q[r].float(), k[r].float()) / math.sqrt(q.shape[-1])
                    a = a.softmax(-1).mean(0)                      # (L, 77)
                    cap.acc[(br, _bi)] = cap.acc.get((br, _bi), 0) + a
                    cap.n[(br, _bi)] = cap.n.get((br, _bi), 0) + 1
            return out
        ca.forward = fwd


class StructureVelocity:
    """Structure-stage velocity of the two copies (source / target prompt), with classifier-free guidance inside
    TRELLIS's guidance interval only. The copies are evaluated in separate calls of the same shape (each batches its
    conditional and unconditional input), so equal inputs give bitwise equal outputs; batched rows of different
    copies are not bitwise equal on every GPU, and the agreement gate would amplify that noise."""

    def __init__(self, T, c_src, c_tar, cfg_src=7.5, cfg_tar=7.5, interval=(0.5, 0.95), cap=None):
        self.T, self.c_src, self.c_tar = T, c_src, c_tar
        self.w = (cfg_src, cfg_tar)
        self.interval = interval
        self.cap = cap

    def one(self, z, t, cond, w):
        """One copy (generation)."""
        m = self.T.ss_flow
        lo, hi = self.interval
        tt = torch.full((1,), 1000.0 * t, device=z.device)
        if lo <= t <= hi and w != 0:
            out = m(torch.cat([z, z]), tt.repeat(2), torch.cat([cond, self.T.null_cond])).float()
            return (1 + w) * out[:1] - w * out[1:]
        return m(z, tt, cond).float()

    def __call__(self, z_src, z_tar, t):
        m = self.T.ss_flow
        lo, hi = self.interval
        use = lo <= t <= hi
        out = []
        for br, z, c, w in (("src", z_src, self.c_src, self.w[0]), ("tar", z_tar, self.c_tar, self.w[1])):
            if self.cap is not None:
                self.cap.rows = {br: 0}
            if use and w != 0:
                tt = torch.full((2,), 1000.0 * t, device=z.device)
                o = m(torch.cat([z, z]), tt, torch.cat([c, self.T.null_cond])).float()
                out.append((1 + w) * o[:1] - w * o[1:])
            else:
                tt = torch.full((1,), 1000.0 * t, device=z.device)
                out.append(m(z, tt, c).float())
        return out[0], out[1]


class LatentVelocity:
    """Latent-stage velocity of one copy (the copies live on different voxel sets). feats (N, 8), coords (N, 4)."""

    def __init__(self, T, interval=(0.5, 0.95)):
        self.T, self.interval = T, interval

    def __call__(self, feats, coords, t, cond, w):
        m = self.T.slat_flow
        lo, hi = self.interval
        tt = torch.full((1,), 1000.0 * t, device=feats.device)
        x = self.T.sparse_tensor(feats=feats.float(), coords=coords)
        if lo <= t <= hi and w != 0:
            vc = m(x, tt, cond).feats.float()
            vu = m(x, tt, self.T.null_cond).feats.float()
            return (1 + w) * vc - w * vu
        return m(x, tt, cond).feats.float()


# ------------------------------------------------------------------ generation (source assets)
@torch.no_grad()
def generate(T, prompt, seed, steps=25, cfg=7.5, interval=(0.5, 0.95), rescale=3.0):
    """TRELLIS-text generation with the official sampler settings (Euler, 25 steps, guidance 7.5 in [0.5, 0.95],
    rescale 3) and a generator seeded with ``seed``. Returns dict(z_ss, occ_logits, coords, slat)."""
    dev = T.device
    g = torch.Generator(device=dev).manual_seed(seed)
    cond = T.encode_text([prompt])
    vel = StructureVelocity(T, cond, cond, cfg, cfg, interval)
    ts = tgrid(steps, rescale)
    z = torch.randn(1, 8, 16, 16, 16, generator=g, device=dev)
    for t, tn in zip(ts[:-1], ts[1:]):
        z = z - (t - tn) * vel.one(z, t, cond, cfg)
    logits = T.decode_occupancy(z)
    coords = occ_to_coords(logits)
    sv = LatentVelocity(T, interval)
    f = torch.randn(coords.shape[0], 8, generator=g, device=dev)
    for t, tn in zip(ts[:-1], ts[1:]):
        f = f - (t - tn) * sv(f, coords, t, cond, cfg)
    return dict(z_ss=z, occ_logits=logits, coords=coords, slat=f)


def occ_to_coords(logits, thr=0.0):
    """(64, 64, 64) logits -> (N, 4) int32 [0, x, y, z] (same order as the official pipeline's argwhere)."""
    c = torch.argwhere(logits > thr).int()
    return torch.cat([torch.zeros_like(c[:, :1]), c], 1).contiguous()


# ------------------------------------------------------------------ coupling helpers
def forward_sde_path(x, sigmas, generator):
    """Forward SDE path of X for rectified flow (exact Ornstein-Uhlenbeck transitions) on the grid ``sigmas``."""
    states, y, s = {0.0: x.float().clone()}, x.float().clone(), 0.0
    for t in sorted(float(v) for v in sigmas if v > 0):
        k = (1 - t) / (1 - s)
        n = torch.randn(x.shape, generator=generator, device=x.device)
        y = k * y + max(t * t - (k * s) ** 2, 0.0) ** 0.5 * n
        states[round(t, 9)], s = y.clone(), t
    return lambda sigma: states[round(float(sigma), 9)]


def posterior_coeffs(t, tn):
    """Posterior step Z_tn = c1 x0 + c2 Z_t + sig eps of the forward path."""
    k = (1 - t) / (1 - tn)
    s2 = max(t * t - (k * tn) ** 2, 0.0)
    return (1 - tn) * s2 / (t * t), k * tn * tn / (t * t), (s2 ** 0.5) * tn / t


def chan_rms(x, dim=1):
    return x.float().pow(2).mean(dim, keepdim=True).sqrt()


def pool3_dense(x):
    return F.avg_pool3d(x, 3, 1, 1, count_include_pad=False)


def last_weight(d, R, pool, k1=2.0, k2=4.0, cap=0.25):
    """Agreement weight omega of the last step (rule of scaling back: no-change level = median of d outside the region,
    at most ``cap``, at least ABS_FLOOR). 1 where the copies agree (the source's residual is kept), 0 where the
    target has left the source."""
    out = R < 0.5
    floor = float(d[out.expand_as(d)].median()) if bool(out.any()) else float(d.median())
    floor = max(min(floor, cap), ABS_FLOOR)
    return pool(((k2 - d / floor) / (k2 - k1)).clamp(0, 1))


def agree_weight(d, R, pool, k1=2.0, k2=4.0, cap=0.25):
    """Weight of scaling back at t_r (rule of the image editor): no-change level = median of d outside the region."""
    out = R < 0.5
    floor_raw = float(d[out.expand_as(d)].median()) if bool(out.any()) else float(d.median())
    floor = min(floor_raw, cap)
    w = ((k2 - d / (floor + 1e-6)) / (k2 - k1)).clamp(0, 1)
    return pool(w) * R


# ------------------------------------------------------------------ structure stage: dense coupling
@torch.no_grad()
def coupled_structure(v_pair, x_src, sigmas, R, M, seed, t0, t_r=0.7, agree=(2.0, 4.0), gate=(2.0, 4.0), cap=0.25,
                      step_hook=None):
    """One coupled trajectory of the structure stage.

    x_src (1, 8, 16, 16, 16); R (1, 1, 16, 16, 16) in {0, 1} is the region mu (``step_hook`` may grow it in place);
    M is the moving support. Inside R: forward path for the source copy, exit at t = 1, posterior step with
    kappa = c (agreement gate, running minimum, released only inside M); at the last step
    kappa = c (1 - M (1 - omega)). Outside R: held at the source until ``t0``, then fresh noise with the Euler step.
    Scaling back once at ``t_r``. Noise: each step draws the fresh noise, then eps, from a generator seeded with
    ``seed``; the forward path uses ``seed + 999``.
    """
    dev = x_src.device
    X = x_src.float()
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = forward_sde_path(X, sigmas, torch.Generator(device=dev).manual_seed(seed + 999))
    z = X.clone()
    fired = False                       # scaling back happens once, at the first grid point <= t_r
    c_gate = None

    def ev_at(z, t, noise):
        pm = R.to(X)
        xi = (path(t) - (1 - t) * X) / t
        z_src = (1 - t) * X + t * (pm * xi + (1 - pm) * noise)
        z_tar = z_src + (z - X)
        v_s, v_t = v_pair(z_src, z_tar, t)
        return dict(z_src=z_src, z_tar=z_tar, x0_s=z_src - t * v_s, x0_t=z_tar - t * v_t)

    for i in range(len(sigmas) - 1):
        t, tn = sigmas[i], sigmas[i + 1]
        h = t - tn
        noise = torch.randn(X.shape, generator=gen, device=dev)
        eps = torch.randn(X.shape, generator=gen, device=dev)
        tmax = 1.0 if bool((R > 0).any()) else t0
        if t > tmax and step_hook is None:     # every token is still held at the source: no network call
            continue
        ev = ev_at(z, t, noise)
        if not fired and t <= t_r + 1e-6:       # scaling back, then the step is evaluated again with the same noise
            fired = True
            d = chan_rms(ev["x0_t"] - ev["x0_s"])
            w = agree_weight(d, R.to(d), pool3_dense, *agree, cap=cap)
            z = w * X + (1 - w) * z
            ev = ev_at(z, t, noise)
        z_ode = z + (h / t) * ((ev["x0_t"] - ev["x0_s"]) - (z - X))
        c1, c2, sig = posterior_coeffs(t, tn)
        r = path(tn) - (c1 * ev["x0_s"] + c2 * ev["z_src"])
        d = chan_rms(ev["x0_t"] - ev["x0_s"])
        st = M < 0.5
        floor = d[st.expand_as(d)].median() if bool(st.any()) else d.median()
        floor = floor.clamp_min(ABS_FLOOR)
        c = pool3_dense(((gate[1] - d / (floor + 1e-6)) / (gate[1] - gate[0])).clamp(0, 1))
        c = torch.maximum(c, 1 - M)
        c_gate = c if c_gate is None else torch.minimum(c, c_gate)
        if tn == 0.0:
            wT = last_weight(chan_rms(ev["x0_t"] - ev["x0_s"]), R.to(X), pool3_dense)
            kappa = c_gate * (1 - M * (1 - wT))
        else:
            kappa = c_gate
        z_sy = X + c1 * (ev["x0_t"] - ev["x0_s"]) + c2 * (ev["z_tar"] - ev["z_src"]) + (kappa - 1) * r \
            + (1 - kappa * kappa).clamp_min(0).sqrt() * sig * eps
        pm = R.to(X)
        z_new = pm * z_sy + (1 - pm) * z_ode
        if t > t0:
            z_new = pm * z_new + (1 - pm) * X
        z = z_new
        if step_hook is not None:
            step_hook(i, t, tn, ev)
    return z


# ------------------------------------------------------------------ latent stage: coupling on two voxel sets
@torch.no_grad()
def coupled_latent(vel, X_src, c_src, c_tar, sigmas, cond_src, cond_tar, cfg, R_src, R_tar, M_tar, seed, t0,
                   t_r=0.7, agree=(2.0, 4.0), cap=0.25):
    """One coupled trajectory of the latent stage. The source copy lives on the source voxels ``c_src`` (source
    prompt), the target copy on the edited voxels ``c_tar`` (target prompt).

    Voxels in both sets: the update of :func:`coupled_structure` with kappa = 1 inside the region (forward path, exit
    at t = 1), at the last step kappa = 1 - M (1 - omega); outside the region held at the source until ``t0``, then
    fresh noise with the Euler step; scaling back at ``t_r``. New voxels (target only) have no source: they start at
    t = 1 from pure noise and follow the target's own posterior step.
    R_src / R_tar: (N_s, 1) / (N_t, 1) region lifted from the structure stage; cfg = (w_src, w_tar).
    Noise: generator ``seed`` (each step the fresh noise on the source voxels, then eps on the target voxels), forward
    path ``seed + 999``, initial noise of the new voxels ``seed + 500``.
    """
    dev = X_src.device
    X = X_src.float()
    idx = match_coords(c_tar, c_src)
    I = idx >= 0
    n_t = c_tar.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    path = forward_sde_path(X, sigmas, torch.Generator(device=dev).manual_seed(seed + 999))
    Xt = torch.zeros(n_t, X.shape[1], device=dev)
    Xt[I] = X[idx[I]]                                   # source anchor on the target voxels (unused on new voxels)
    Ri = R_tar.float() * I.float()[:, None]             # region (shared voxels only)
    Mi = M_tar.float() * I.float()[:, None]
    g0 = torch.Generator(device=dev).manual_seed(seed + 500)
    y_new = torch.randn(n_t, X.shape[1], generator=g0, device=dev)
    D = torch.zeros(n_t, X.shape[1], device=dev)       # edit displacement on the shared voxels
    pool_t = sparse_pool3(c_tar)
    fired = False                       # scaling back happens once, at the first grid point <= t_r
    Rs = R_src.float()

    def ev_at(D, y_new, t, noise_s):
        xi = (path(t) - (1 - t) * X) / t
        z_src = (1 - t) * X + t * (Rs * xi + (1 - Rs) * noise_s)
        z_tar = torch.where(I[:, None], z_src[idx.clamp(min=0)] + D, y_new)
        v_s = vel(z_src, c_src, t, cond_src, cfg[0])
        v_t = vel(z_tar, c_tar, t, cond_tar, cfg[1])
        x0_s = z_src - t * v_s
        x0_t = z_tar - t * v_t
        x0_s_t = x0_s[idx.clamp(min=0)]
        return dict(z_src=z_src, z_tar=z_tar, x0_s=x0_s, x0_t=x0_t, x0_s_t=x0_s_t, z_src_t=z_src[idx.clamp(min=0)])

    for i in range(len(sigmas) - 1):
        t, tn = sigmas[i], sigmas[i + 1]
        h = t - tn
        noise_s = torch.randn(X.shape, generator=gen, device=dev)
        eps = torch.randn(n_t, X.shape[1], generator=gen, device=dev)
        ev = ev_at(D, y_new, t, noise_s)
        if not fired and t <= t_r + 1e-6:
            fired = True
            d = chan_rms(ev["x0_t"] - ev["x0_s_t"]) * I.float()[:, None]
            out = (Ri < 0.5) & I[:, None]
            floor_raw = float(d[out].median()) if bool(out.any()) else float(d[I].median())
            floor = min(floor_raw, cap)
            w = ((agree[1] - d / (floor + 1e-6)) / (agree[1] - agree[0])).clamp(0, 1)
            w = pool_t(w) * Ri
            D = (1 - w) * D
            ev = ev_at(D, y_new, t, noise_s)
        dx = ev["x0_t"] - ev["x0_s_t"]
        D_ode = D + (h / t) * (dx - D)
        c1, c2, sig = posterior_coeffs(t, tn)
        r = path(tn)[idx.clamp(min=0)] - (c1 * ev["x0_s_t"] + c2 * ev["z_src_t"])
        if tn == 0.0:      # as in coupled_structure: shared voxels that agree with the source keep its residual
            dT = chan_rms(dx)
            outT = (Ri < 0.5) & I[:, None]
            fT = float(dT[outT].median()) if bool(outT.any()) else float(dT[I].median()) if bool(I.any()) else 0.0
            fT = max(min(fT, cap), ABS_FLOOR)
            wT = pool_t(((agree[1] - dT / fT) / (agree[1] - agree[0])).clamp(0, 1))
            kappa = 1 - Mi * (1 - wT)
        else:
            kappa = torch.ones_like(Mi)
        D_sy = c1 * dx + c2 * D + (kappa - 1) * r + (1 - kappa * kappa).clamp_min(0).sqrt() * sig * eps
        D_new = Ri * D_sy + (1 - Ri) * D_ode
        if t > t0:
            D_new = Ri * D_new
        D = D_new * I.float()[:, None]
        # new voxels: the target's own posterior step (no source to couple with)
        y_new = c1 * ev["x0_t"] + c2 * ev["z_tar"] + sig * eps if tn > 0 else ev["x0_t"]
    return torch.where(I[:, None], Xt + D, y_new)
