"""One edit trajectory with spatially adaptive coupling: synchronous coupling inside the region mu, independent
coupling outside.

Notation: the editing state is Z = a + D (a = anchor, X_src in the method; D = edit offset); the target copy's input
is Z_tar = Z_src + D.
  * Inside mu (sync["pm"]), the source copy Z_src follows a forward SDE path Y_t of X_src (forward_sde_path; no network
    calls, no inversion), and Z follows _sync_step:
    Z_tar' = c1 x0_tar + c2 Z_tar + kappa r + sqrt(1 - kappa^2) sig eps, where r is the source path's own increment
    (synchronous coupling; with kappa = 1 a zero edit keeps X_src exactly);
  * Outside mu, independent coupling: Z_src = (1 - t) a + t N_t with fresh noise N_t at every step, followed by the
    ODE (Euler) step of the offset;
  * Start (exit) times, `hold`: a list of (mask, sigma); while t > sigma the tokens in mask stay on the source (D = 0).
    sigma is a scalar or a (1, 1, H, W) per-token start time tau(x);
  * An Event fires at the first step with t <= event.sigma and may change (anchor, Z); if it does, the step is
    recomputed with the same noise (scaling back at t_r works this way, so the t_r step costs 2 extra NFE);
  * stop_sigma / resume split a trajectory into a prefix (up to t_r) and a continuation; the noise stream continues
    from the saved generator state, so prefix + continuation == one uninterrupted run.

Numerical notes (do not change): at every step the fresh noise of the independent coupling is drawn first, then the
synchronous eps, from the same generator; the order of operations in each expression is fixed for reproducibility.
Masks that are identically 1 are omitted (1 * x == x).
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class EventContext:
    t: float
    x_src: torch.Tensor
    anchor: torch.Tensor
    z_edit: torch.Tensor      # editing state Z = anchor + D
    x0_tar: torch.Tensor      # target copy's clean estimate at this step
    x0_src: torch.Tensor      # source copy's clean estimate at this step
    z_tar: Optional[torch.Tensor] = None
    step: Optional[int] = None


@dataclass
class Event:
    """Fires once at the first step with sigma_i <= sigma: fn(ctx) -> (new_anchor, new_z_edit). If both returned
    tensors are the original objects in ctx, the event is a no-op and the step is not recomputed."""
    sigma: float
    fn: Callable[[EventContext], tuple]


@dataclass
class SampleResult:
    out: torch.Tensor
    events: list = field(default_factory=list)
    state: Optional[dict] = None      # state at stop_sigma; pass it back as resume to continue


def forward_sde_path(x, sigmas, generator=None):
    """A rectified-flow forward SDE path of x, dY = -Y/(1-t) dt + sqrt(2t/(1-t)) dW with Y_0 = x, sampled on the grid
    with the exact transition Y_t = k Y_s + sqrt(t^2 - k^2 s^2) N, k = (1-t)/(1-s); its marginal is
    Y_t ~ (1-t) x + t N and Y_1 is pure noise. Returns path(sigma) -> latent (defined on the grid points and 0)."""
    states, y, s = {0.0: x.float().clone()}, x.float().clone(), 0.0
    for t in sorted(float(v) for v in sigmas if v > 0):
        k = (1 - t) / (1 - s)
        n = torch.randn(x.shape, generator=generator, device=x.device)
        y = k * y + max(t * t - (k * s) ** 2, 0.0) ** 0.5 * n
        states[round(t, 9)], s = y.clone(), t
    return lambda sigma: states[round(float(sigma), 9)]


def posterior_coeffs(t, tn):
    """Posterior q(z_tn | z_t, x0) of the rectified-flow forward SDE: mean c1 x0 + c2 z_t, std sig (exact for any
    step size). At t = 1, c2 = 0; at tn = 0 the mean is x0 and sig = 0."""
    k = (1 - t) / (1 - tn)
    s2 = max(t * t - (k * tn) ** 2, 0.0)
    return (1 - tn) * s2 / (t * t), k * tn * tn / (t * t), (s2 ** 0.5) * tn / t


ddpm_coeffs = posterior_coeffs   # alias


def _step_eval(v_pair, anchor, z_edit, t, noise, sync):
    a = anchor
    pm = sync["pm"].to(a)
    xi = (sync["path"](t).to(a) - (1 - t) * a) / t            # effective noise of the source path at this step
    z_src = (1 - t) * a + t * (pm.sqrt() * xi + (1 - pm).sqrt() * noise)
    z_tar = z_src + (z_edit - a)                               # bitwise equal to Z_src when D = 0
    v_s, v_t = v_pair(z_src, z_tar, t)
    x0_s = z_src - t * v_s
    x0_t = z_tar - t * v_t
    return dict(anchor=a, z_src=z_src, z_tar=z_tar, x0_src=x0_s, x0_tar=x0_t, v_tar=v_t)


def _sync_step(ev, t, tn, sync, eps):
    """Z after one synchronous SDE step on coupled tokens, written in D form (exactly X_src, with no rounding, when
    the two copies agree). kappa = sync["kappa"](t, tn) in [0, 1] is the degree of synchronization; at the last step
    (sig = 0) it weights the source detail residual X_src - x0_src."""
    c1, c2, sig = posterior_coeffs(t, tn)
    y_n = sync["path"](tn).to(ev["anchor"])
    r = y_n - (c1 * ev["x0_src"] + c2 * ev["z_src"])
    kappa = sync["kappa"](t, tn) if sync.get("kappa") is not None else 1.0
    kappa = torch.as_tensor(kappa, dtype=ev["anchor"].dtype, device=ev["anchor"].device).clamp(0, 1)
    return ev["anchor"] + c1 * (ev["x0_tar"] - ev["x0_src"]) + c2 * (ev["z_tar"] - ev["z_src"]) + (kappa - 1) * r \
        + (1 - kappa * kappa).sqrt() * sig * eps


@torch.no_grad()
def sample(x_src, v_pair, sigmas, sync, seed=0, events=None, stop_sigma=None, resume=None, hold=None,
           step_hook=None):
    """One edit trajectory from t = 1 (sigmas[0]) to 0.

    sync: dict(pm (1, 1, H, W) {0, 1} region mu, path(sigma) source path, kappa(t, tn) or None).
    hold: [(mask, sigma or per-token tau tensor), ...], see the module docstring.
    step_hook(i, t, tn, ev) is called after Z is updated and before the next step, with ev["z_new"] the updated Z;
    the hook may change the sync["pm"] / hold tensors in place (effective from the next step) or set ev["z_set"] to
    replace the state."""
    sigmas = [float(s) for s in sigmas]
    T = len(sigmas) - 1
    assert sigmas[-1] == 0.0, "sigmas must end with 0"
    x_src = x_src.float()
    gen = torch.Generator(device=x_src.device)
    if events is None:
        events = []
    elif isinstance(events, Event):
        events = [events]
    else:
        events = list(events)
    events = sorted(events, key=lambda e: -e.sigma)

    if resume is None:
        start = 0
        gen.manual_seed(seed)
        z_edit = x_src.clone()
        anchor = x_src.clone()
        x0_t_last = None
    else:
        start = resume["i"]
        gen.set_state(resume["gen_state"])
        z_edit, anchor = resume["z_edit"].clone(), resume["anchor"].clone()
        x0_t_last = resume.get("x0_tar")
    res = SampleResult(out=None)

    for i in range(start, T):
        t, tn = sigmas[i], sigmas[i + 1]
        if stop_sigma is not None and t <= stop_sigma:
            res.state = dict(i=i, gen_state=gen.get_state(), z_edit=z_edit.clone(), anchor=anchor.clone(),
                             x0_tar=None if x0_t_last is None else x0_t_last.clone())
            res.out = z_edit
            return res
        h = t - tn
        noise = torch.randn(x_src.shape, generator=gen, device=x_src.device)
        eps = torch.randn(x_src.shape, generator=gen, device=x_src.device)   # target's own Brownian noise, same stream
        ev = _step_eval(v_pair, anchor, z_edit, t, noise, sync)

        while events and t <= events[0].sigma:
            event = events.pop(0)
            ctx = EventContext(t=t, x_src=x_src, anchor=anchor, z_edit=z_edit, x0_tar=ev["x0_tar"],
                               x0_src=ev["x0_src"], z_tar=ev["z_tar"], step=i)
            out = event.fn(ctx)
            if out[0] is anchor and out[1] is z_edit:
                res.events.append(dict(t=t, step=i, noop=True))   # no change: no recompute
                continue
            anchor, z_edit = out[0].float(), out[1].float()
            res.events.append(dict(t=t, step=i))
            ev = _step_eval(v_pair, anchor, z_edit, t, noise, sync)

        x0_t_last = ev["x0_tar"]
        delta_hat = ev["x0_tar"] - ev["x0_src"]
        z_new = z_edit + (h / t) * (ev["anchor"] + delta_hat - z_edit)   # fresh noise + ODE step (independent coupling)
        pm = sync["pm"].to(z_new)
        z_new = pm * _sync_step(ev, t, tn, sync, eps) + (1 - pm) * z_new
        for h_mask, h_sigma in (hold or []):
            if torch.is_tensor(h_sigma):   # per-token start time tau(x): stay on the source while t > tau(x)
                hm = h_mask.to(z_new) * (h_sigma.to(z_new) < t).to(z_new)
                z_new = hm * x_src + (1 - hm) * z_new
            elif t > h_sigma:
                hm = h_mask.to(z_new)
                z_new = hm * x_src + (1 - hm) * z_new
        z_edit = z_new
        if step_hook is not None:
            ev["z_new"] = z_edit
            step_hook(i, t, tn, ev)
            if ev.get("z_set") is not None:
                z_edit = ev.pop("z_set").to(z_edit)
    res.out = z_edit
    return res


def scale_back_event(t_r, mu, X, k1=2.0, k2=4.0, cap=0.25, log=None, exempt=None):
    """Scaling back at t_r: d = channel RMS of x0_tar - x0_src, relative to its median outside mu (the no-change
    level, capped at cap); w = 1 (d below k1 times that level) .. 0 (above k2 times), 3 x 3 average, times mu;
    D <- (1 - w) D, i.e. Z <- w X + (1 - w) Z: unchanged content returns to the source, while new content and the area
    left by the old subject stay free. Tokens in `exempt` (1, 1, H, W) keep their state."""
    def fn(c):
        d = (c.x0_tar - c.x0_src).float().pow(2).mean(1, keepdim=True).sqrt()
        Rr = mu.to(d)
        out = (Rr < 0.5).expand_as(d)
        floor = d[out].median() if bool(out.any()) else d.median()
        floor_raw = float(floor)
        floor = floor.clamp(max=cap) if cap is not None else floor
        w = ((k2 - d / (floor + 1e-6)) / (k2 - k1)).clamp(0, 1)
        w = F.avg_pool2d(w, 3, 1, 1, count_include_pad=False) * Rr
        if log is not None:
            log.update(w=w.detach(), floor=float(floor), floor_raw=floor_raw, t=float(c.t))
        z = w * X.to(d) + (1 - w) * c.z_edit
        if exempt is not None:
            n = exempt.to(z)
            z = n * c.z_edit + (1 - n) * z
        return c.anchor, z
    return Event(t_r + 1e-6, fn)
