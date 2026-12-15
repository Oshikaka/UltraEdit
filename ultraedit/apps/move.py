"""Move a subject to a point, move + pose, horizontal flip and scale, on the FLUX image editor.

A move is the editor's own trajectory with another source for the forward path (three hooks, no change to the
editor):
  coupling map T   a map T moves the subject; the forward path is drawn from the moved source X_w = T#X_src
                   (source_path hook), and the subject's part of the region mu moves with it (region hook). A shift is
                   an exact permutation of latent tokens; a flip or a scale is done in pixels, pasted on the filled
                   background and encoded again (no extra NFE);
  no-source area N tokens without a preimage under T (the place the subject leaves, a seam ring, old and new shadow
                   bands): they stay on the path of X_w (the hole is a smooth fill F) while t > tau_N = 0.76 and are
                   then sampled by the target alone: in the synchronous step the source estimate x0_src is replaced
                   by X_w (on_step hook, exact correction); scaling back does not act on N.
Pure move / flip / scale (target prompt = source prompt): the last step keeps X_w's detail residual outside N (the
moved subject keeps its own detail). Move + pose (the target prompt changes the pose): the moving support moves
with the subject and the last step follows the editor; the seam ring around the new place is an ordinary coupled
region (free from t = 1), so new limbs can grow into it, and only the old place is without source.
With T the identity and N empty the result is bit for bit the editor's.

Case fields (pixel coordinates of the source image):
  name, image, subject, source_prompt, target_prompt
  kind          move (to a point) | flip | scale: the target prompt equals the source prompt;
                move_pose: the target prompt also changes the pose (with any of move_to / flip / scale)
  box           [x0, y0, x1, y1] source subject box (default: the bounding box of the CLIPSeg subject mask)
  move_to       [x, y] target point of the handle (required for kind move)
  handle        [x, y] point of the subject that goes to move_to (default: the box center, or its bottom center with
                point: bottom)
  flip          mirror about the box's vertical center line (default true for kind flip, false otherwise)
  scale         scale factor > 0 about scale_anchor (center | bottom: bottom center of the box); not 1 for kind scale
  shadow        also erase the subject's cast shadow found by CLIPSeg; noun: the noun of that query (default: the last
                word of subject)
check_case(case) validates a case without loading a model.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..image import editor as E
from ..image import region as RG
from ..image.coupling import forward_sde_path, posterior_coeffs

PX = 8                 # one latent pixel = 8 image pixels
SUBJ_DIL_PX = 8        # subject support P: CLIPSeg mask dilated by 8 px
BOX_PAD_PX = 24        # the CLIPSeg mask is kept only within the source box enlarged by 24 px (other objects of the
                       # same class are not the subject)
RING_LAT = 2           # width of the seam ring (latent pixels = 1 token)
TAU_N = 0.76           # start time of the no-source area N
TAU_UP = 0.5           # scale-up (> 1.2x): the moved subject is also sampled without source after this time
SHADOW_RHO = 0.15      # shadow band below a box: 0.15 x box height
CLIPSEG_ID = "CIDAS/clipseg-rd64-refined"


# ------------------------------------------------------------------------------------------------------- CLIPSeg
_CLIPSEG = {}   # device -> dict(seg=model, segp=processor)


def _clipseg(dev):
    key = str(torch.device(dev))
    if key not in _CLIPSEG:
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        _CLIPSEG[key] = dict(seg=CLIPSegForImageSegmentation.from_pretrained(CLIPSEG_ID).to(dev).eval(),
                             segp=CLIPSegProcessor.from_pretrained(CLIPSEG_ID))
    return _CLIPSEG[key]


@torch.no_grad()
def seg_prob(img, text, dev):
    """CLIPSeg probability map (h, w) of `text` on a PIL image."""
    m = _clipseg(dev)
    inp = m["segp"](text=[text], images=[img], return_tensors="pt").to(dev)
    logits = m["seg"](**inp, interpolate_pos_encoding=True).logits.float()   # input 352 px (model default 224)
    prob = torch.sigmoid(logits).reshape(1, 1, *logits.shape[-2:])
    return F.interpolate(prob, size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0]


def subject_mask(img, text, dev, rel_thr=0.5):
    """CLIPSeg subject mask (h, w), float: probability > rel_thr times the maximum."""
    p = seg_prob(img, text, dev)
    return (p > rel_thr * p.max()).float()


def subject_box(img, text, dev):
    """Bounding box [x0, y0, x1, y1] (pixels) of the CLIPSeg subject mask; used when a case gives no box."""
    ys, xs = subject_mask(img, text, dev).nonzero(as_tuple=True)
    if len(xs) == 0:
        raise ValueError(f"CLIPSeg finds no {text!r} in the image; give the subject box explicitly")
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# ---------------------------------------------------------------------------------------------------------- cases
KINDS = ("move", "move_pose", "flip", "scale")


def _point(v, name, n):
    ok = isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) for x in v)
    if not ok:
        raise ValueError(f"{name} must be a list of {n} numbers, got {v!r}")
    return [float(x) for x in v]


def check_case(case):
    """Validate a move case (no model needed) and return a copy with `kind` and `flip` filled in. Raises ValueError
    for missing fields and for combinations that would silently do something else than asked."""
    name = case.get("name", "case")
    missing = [k for k in ("subject", "source_prompt", "target_prompt") if not case.get(k)]
    if missing:
        raise ValueError(f"{name}: missing {', '.join(missing)}")
    c = dict(case)
    kind = c.setdefault("kind", "move")
    if kind not in KINDS:
        raise ValueError(f"{name}: kind must be one of {KINDS}, got {kind!r}")
    if kind == "flip" and c.get("flip") is False:
        raise ValueError(f"{name}: kind flip with flip: false")
    c["flip"] = bool(c.get("flip", kind == "flip"))
    scale = float(c.get("scale", 1.0))
    if not scale > 0:
        raise ValueError(f"{name}: scale must be > 0, got {scale}")
    if c.get("box") is not None:
        b = _point(c["box"], f"{name}: box", 4)
        if not (b[0] < b[2] and b[1] < b[3]):
            raise ValueError(f"{name}: box must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1, got {b}")
    for k in ("move_to", "handle"):
        if c.get(k) is not None:
            _point(c[k], f"{name}: {k}", 2)
    for k in ("scale_anchor", "point"):
        if c.get(k, "center") not in ("center", "bottom"):
            raise ValueError(f"{name}: {k} must be center or bottom, got {c[k]!r}")
    if kind == "move" and c.get("move_to") is None:
        raise ValueError(f"{name}: kind move needs move_to")
    if kind == "scale" and scale == 1.0:
        raise ValueError(f"{name}: kind scale needs a scale other than 1")
    if kind == "move_pose" and c.get("move_to") is None and not c["flip"] and scale == 1.0:
        raise ValueError(f"{name}: kind move_pose needs move_to, flip or scale (for a pose change in place use the "
                         f"editor, ultraedit.edit)")
    if kind != "move_pose" and c["target_prompt"] != c["source_prompt"]:
        raise ValueError(f"{name}: kind {kind} keeps the source prompt (target_prompt must equal source_prompt); "
                         f"to change the pose as well, use kind: move_pose")
    return c


# ------------------------------------------------------------------------------------------------------ geometry
def quant(v, q=16):
    """Round a shift to whole FLUX tokens (16 px = 2 latent pixels)."""
    return int(round(v / q)) * q


def warp_params(case):
    """Parameters of T from the case: dict(shift=(dx, dy) pixels rounded to tokens, scale, flip, anchor=(ax, ay)).
      move / move_pose: handle (the box center, or the bottom center with point: bottom) -> move_to;
      scale: scale by `scale` about scale_anchor (center | bottom: bottom center of the box), optionally with move_to;
      flip: mirror about the vertical center line of the box (default: true for kind flip)."""
    b = case["box"]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hx, hy = case.get("handle") or ((cx, b[3]) if case.get("point") == "bottom" else (cx, cy))
    s = float(case.get("scale", 1.0))
    anchor = (cx, b[3]) if case.get("scale_anchor", "center") == "bottom" else (cx, cy)
    dx = dy = 0
    if case.get("move_to") is not None:
        tx, ty = case["move_to"]
        # handle after the scale: anchor + s (handle - anchor); the shift takes it to move_to
        hx2, hy2 = anchor[0] + s * (hx - anchor[0]), anchor[1] + s * (hy - anchor[1])
        dx, dy = quant(tx - hx2), quant(ty - hy2)
    return dict(shift=(dx, dy), scale=s, flip=bool(case.get("flip", case.get("kind") == "flip")), anchor=anchor)


def lat_box(m):
    """Bounding box (x0, y0, x1, y1) of a (1, 1, H, W) mask in latent pixels, half-open; None if empty."""
    ys, xs = torch.nonzero(m[0, 0] > 0.5, as_tuple=True)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def dilate_lat(m, r):
    return F.max_pool2d(m, 2 * r + 1, 1, r) if r > 0 else m


def below_box(like, box, rho):
    """Rectangle below a box, rho x box height tall and as wide as the box (latent pixels)."""
    out = torch.zeros_like(like)
    if box is None or rho <= 0:
        return out
    x0, y0, x1, y1 = box
    h = max(1, int(round(rho * (y1 - y0))))
    out[..., y1:min(y1 + h, like.shape[-2]), x0:x1] = 1
    return out


def fill_holes(x, hole, smooth_iters=300):
    """Smooth fill of a latent hole: neighborhood means grown inward from the border, then Jacobi smoothing inside.
    The fill only serves as the color prior of N before its start time; it does not reach the output directly."""
    valid = (1 - hole).clamp(0, 1)
    y = x * valid
    for _ in range(max(x.shape[-2:])):
        if bool((valid > 0).all()):
            break
        s = F.avg_pool2d(y * valid, 3, 1, 1, count_include_pad=False)
        w = F.avg_pool2d(valid, 3, 1, 1, count_include_pad=False)
        new = (w > 0) & (valid == 0)
        y = torch.where(new, s / w.clamp_min(1e-8), y)
        valid = torch.where(new, torch.ones_like(valid), valid)
    y = torch.where(hole > 0, y, x)
    for _ in range(smooth_iters):
        y = torch.where(hole > 0, F.avg_pool2d(y, 3, 1, 1, count_include_pad=False), y)
    return y


class Warp:
    """T: x -> a + s R(x - a) + delta (R = horizontal mirror or identity), on the latent grid (unit = PX) or the pixel
    grid (unit = 1). inverse_index gives the source cell of every output cell (the cell containing the preimage of the
    cell center). Shifts and the mirror axis fall on cell borders, so a shift or a flip is an exact permutation (the
    identity is bitwise the identity)."""

    def __init__(self, wp, unit):
        self.s, self.flip = float(wp["scale"]), bool(wp["flip"])
        self.ax, self.ay = wp["anchor"][0] / unit, wp["anchor"][1] / unit
        if self.flip:   # mirror axis on the nearest latent-pixel border (the same axis on both grids)
            self.ax = round(wp["anchor"][0] / PX) * PX / unit
        self.dx, self.dy = wp["shift"][0] / unit, wp["shift"][1] / unit

    @property
    def permutation(self):
        return abs(self.s - 1) < 1e-9 and float(self.dx).is_integer() and float(self.dy).is_integer()

    def inverse_index(self, H, W, device):
        yc = torch.arange(H, device=device, dtype=torch.float64) + 0.5
        xc = torch.arange(W, device=device, dtype=torch.float64) + 0.5
        qy = self.ay + (yc - self.dy - self.ay) / self.s
        qx = (xc - self.dx - self.ax) / self.s
        qx = self.ax + (-qx if self.flip else qx)
        iy, ix = torch.floor(qy).long(), torch.floor(qx).long()
        valid = (iy[:, None] >= 0) & (iy[:, None] < H) & (ix[None, :] >= 0) & (ix[None, :] < W)
        return iy.clamp(0, H - 1), ix.clamp(0, W - 1), valid

    def apply(self, x):
        """Push-forward T#x (nearest): out(p) = x(T^-1 p), zero where the preimage is outside. x: (B, C, H, W)."""
        H, W = x.shape[-2:]
        iy, ix, valid = self.inverse_index(H, W, x.device)
        out = x[..., iy[:, None], ix[None, :]]
        return out * valid.to(x.dtype)

    def apply_smooth(self, x):
        """Push-forward with bicubic grid_sample, for pixel content under a scale. x: (B, C, H, W), zero outside."""
        H, W = x.shape[-2:]
        yc = torch.arange(H, device=x.device, dtype=torch.float32) + 0.5
        xc = torch.arange(W, device=x.device, dtype=torch.float32) + 0.5
        qy = self.ay + (yc - self.dy - self.ay) / self.s
        qx = (xc - self.dx - self.ax) / self.s
        qx = self.ax + (-qx if self.flip else qx)
        gy, gx = torch.meshgrid(qy / H * 2 - 1, qx / W * 2 - 1, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None].expand(x.shape[0], -1, -1, -1)
        return F.grid_sample(x, grid, mode="bicubic", padding_mode="zeros", align_corners=False)


class Geometry:
    """T, the masks (latent grid (1, 1, H, W), {0, 1}) and the moved source latent X_w of one case.

    P   subject support: CLIPSeg(subject) mask on the source, inside the enlarged box, dilated by 8 px
    TP  T(P): the moved subject
    H   P minus TP: the place the subject leaves; Fh = (P dilated by 1 latent pixel | old shadow) minus TP: filled
    N   no-source area = N_hole | N_ring, both minus TP:
          N_hole = H dilated by 1 | old shadow band            (the old place: to be erased)
          N_ring = seam ring around TP | new shadow band       (around the new place: the seam)
    use_N=False: N empty and no fill (with T the identity the move is then bit for bit the editor's)."""

    def __init__(self, ed, case, x_src, src_img, use_N=True, shadow_rho=SHADOW_RHO):
        dev = x_src.device
        H, W = x_src.shape[-2:]
        self.case, self.use_N = case, use_N
        if case.get("box") is None:
            case = dict(case, box=subject_box(src_img, case["subject"], dev))
            self.case = case
        self.wp = warp_params(case)
        self.T_lat, self.T_px = Warp(self.wp, PX), Warp(self.wp, 1)
        # subject mask (pixels): CLIPSeg on the decoded source image, only near the source box
        m = subject_mask(src_img, case["subject"], dev)
        b = case["box"]
        box = torch.zeros_like(m)
        box[max(0, int(b[1]) - BOX_PAD_PX):int(b[3]) + BOX_PAD_PX, max(0, int(b[0]) - BOX_PAD_PX):int(b[2]) + BOX_PAD_PX] = 1
        self.m_px = m * box
        if not bool(self.m_px.any()):
            raise ValueError(f"CLIPSeg finds no {case['subject']!r} inside the box {list(b)} (enlarged by {BOX_PAD_PX} "
                             f"px); check the subject phrase or the box")
        support_px = RG.dilate(self.m_px, SUBJ_DIL_PX)
        self.support_px = support_px
        P = (F.interpolate(support_px[None, None], size=(H, W), mode="area") > 0.5).float()
        TP = self.T_lat.apply(P)
        self.P, self.TP = P, TP
        notTP = 1 - TP
        self.H = P * notTP
        old_shadow = below_box(P, lat_box(P), shadow_rho)
        if case.get("shadow") and use_N:   # visible cast shadow: also erase the CLIPSeg shadow of the subject
            sh_px = self.shadow_mask(src_img, case, dev)
            if sh_px is not None:
                old_shadow = torch.maximum(old_shadow, (F.interpolate(sh_px[None, None], size=(H, W), mode="area") > 0.3).float())
        old_shadow = old_shadow * (1 - P)
        new_shadow = torch.maximum(below_box(P, lat_box(TP), shadow_rho), self.T_lat.apply(old_shadow))
        if use_N:
            N_hole = torch.maximum(dilate_lat(self.H, 1), old_shadow) * notTP
            N_ring = torch.maximum(dilate_lat(TP, RING_LAT), new_shadow) * notTP * (1 - N_hole)
            Fh = torch.maximum(dilate_lat(P, 1), old_shadow) * notTP
        else:
            N_hole, N_ring, Fh = torch.zeros_like(P), torch.zeros_like(P), torch.zeros_like(P)
        self.N_hole, self.N_ring, self.Fh = N_hole, N_ring, Fh
        self.N = torch.maximum(N_hole, N_ring)
        # X_w: fill the old subject (and its shadow), then put the moved subject on top
        x_fill = fill_holes(x_src, torch.maximum(dilate_lat(P, 1), old_shadow)) if use_N else x_src
        x_base = Fh * x_fill + (1 - Fh) * x_src
        content = "latent" if (self.T_lat.permutation and not self.wp["flip"]) else "pixel"
        self.content = content
        if content == "latent":     # shift: exact permutation of latent tokens
            moved = self.T_lat.apply(x_src)
        else:                       # flip / scale: move in pixels, paste on the filled background, encode again
            base_img = ed.flux.decode(x_base)
            tb = lambda im: torch.from_numpy(np.asarray(im, np.float32) / 255.).permute(2, 0, 1)[None].to(dev)
            src_t, base_t = tb(src_img), tb(base_img)
            moved_t = self.T_px.apply_smooth(src_t).clamp(0, 1)
            alpha = (self.T_px.apply_smooth(support_px[None, None]) > 0.5).float()
            comp = alpha * moved_t + (1 - alpha) * base_t
            comp_img = Image.fromarray((comp[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
            moved = ed.flux.encode_image(comp_img)
        self.x_w = TP * moved + (1 - TP) * x_base
        self.info = dict(shift_px=list(self.wp["shift"]), scale=self.wp["scale"], flip=self.wp["flip"], content=content,
                         support_frac=round(float(P.mean()), 4), moved_frac=round(float(TP.mean()), 4),
                         N_frac=round(float(self.N.mean()), 4), N_hole_frac=round(float(N_hole.mean()), 4))

    def shadow_mask(self, src_img, case, dev, rel_thr=0.5, win=0.75):
        """CLIPSeg("the shadow of the <noun>") inside a window around the source box (enlarged by win x the box
        size), minus the subject, dilated by 8 px; None when it is larger than twice the subject or tiny."""
        noun = case.get("noun") or case["subject"].split()[-1]
        p = seg_prob(src_img, f"the shadow of the {noun}", dev)
        b = case["box"]
        bw, bh = b[2] - b[0], b[3] - b[1]
        wmask = torch.zeros_like(p)
        wmask[max(0, int(b[1] - win * bh)):int(b[3] + win * bh), max(0, int(b[0] - win * bw)):int(b[2] + win * bw)] = 1
        pw = p * wmask
        sh = (pw > rel_thr * pw.max()).float() * (1 - self.m_px)
        if float(sh.sum()) > 2 * float(self.m_px.sum()) or float(sh.sum()) < 16:
            return None
        return RG.dilate(sh, SUBJ_DIL_PX)

    def warp_px(self, m):
        """Push-forward of a pixel mask (h, w) (nearest)."""
        return self.T_px.apply(m[None, None].float())[0, 0]

    def overlay(self, image):
        """Masks on an image (e.g. the decoded X_w): white = moved subject T(P), red = no-source area N, blue = old
        subject P."""
        a = np.asarray(image.convert("RGB"), np.float32)
        up = lambda m: F.interpolate(m.float(), size=a.shape[:2], mode="nearest")[0, 0].cpu().numpy()[..., None]
        tp, n, r = up(self.TP), up(self.N), up(self.P)
        a = a * (1 - 0.35 * r) + np.array([60, 120, 255]) * 0.35 * r
        a = a * (1 - 0.55 * n) + np.array([255, 40, 40]) * 0.55 * n
        a = a * (1 - 0.35 * tp) + 255 * 0.35 * tp
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))


# --------------------------------------------------------------------------------------------------------- hooks
class MoveHooks(E.EditHooks):
    """mode "move" (pure move / flip / scale: empty moving support, the last step keeps X_w's detail residual outside
    N) or "pose" (move + pose: the moving support moves with the subject and the last step follows the editor; the
    seam ring N_ring is an ordinary coupled region free from t = 1, and only the old place N_hole has no source).
    tau_up: for a scale-up, the moved subject (inside mu) is also sampled without source after this time."""

    def __init__(self, geo, mode="move", tau_n=TAU_N, tau_up=None):
        assert mode in ("move", "pose")
        self.geo, self.mode = geo, mode
        self.tau_n = float(tau_n)
        self.N = geo.N_hole if mode == "pose" else geo.N                            # no-source area
        self.ring_R = geo.N_ring if mode == "pose" else torch.zeros_like(geo.N)     # pose: ordinary coupled region
        self.tau_up = tau_up
        self.path = None

    def region(self, info):
        base = info["default"]()                        # the editor's own region (probes on the original source)
        g = self.geo
        R0 = base["mu"]
        # the part of mu on the old subject moves with it, the rest stays; N must lie in mu (the no-source correction
        # acts on the synchronous step)
        R = torch.maximum(g.T_lat.apply(R0 * g.P), R0 * (1 - g.P) * (1 - g.N))
        R = torch.maximum(torch.maximum(R, self.N), self.ring_R)
        m_src = g.warp_px(base["subject_mask"]) if self.mode == "pose" else torch.zeros_like(base["subject_mask"])
        tau = torch.full_like(R, info["t0"])
        tau[R > 0.5] = 1.0
        tau[self.N > 0.5] = self.tau_n + 1e-6            # on the path of X_w while t > tau_N
        self.R0 = R.clone()
        return dict(mu=R, subject_mask=m_src, exit_time=tau, no_scale_back=self.N)

    def source_path(self, info):
        """Forward SDE path of X_w, with the editor's seed convention."""
        x_w = self.geo.x_w.to(info["x_src"].device).float()
        gen = torch.Generator(device=x_w.device).manual_seed(info["seed"] * 1000 + 999)
        self.path = forward_sde_path(x_w, info["sigmas"], gen)
        return dict(x=x_w, path=self.path)

    def no_source_mask(self, t):
        g = self.geo
        Nf = self.N * float(t <= self.tau_n + 1e-6)       # started (no longer held) no-source tokens
        if self.tau_up is not None and t <= self.tau_up + 1e-9:
            Nf = torch.maximum(Nf, g.TP * self.R0)         # scale-up: TP is sampled by the target alone after tau_up
        return Nf

    def on_step(self, i, t, tn, ev):
        """On coupled tokens the editor's step is z_new = a + c1 (x0_tar - x0_src) + c2 D + (kappa - 1) r, with
        r = path(tn) - c1 x0_src - c2 z_src and kappa = 1 - M at the last step, 1 before. On no-source tokens x0_src is
        replaced by a (= X_w) and the residual term dropped, which gives
            z = a + c1 (x0_tar - a) + c2 D  <=>  Z_tar' = c1 x0_tar + c2 Z_tar + (Y' - c1 X_w - c2 Y),
        the target's own posterior step. Correction = c1 (x0_src - a) + (1 - kappa) r. For a pure move the last step
        also drops (kappa - 1) r outside N, i.e. kappa = 1: the moved subject keeps its own detail residual."""
        Nf = self.no_source_mask(t)
        last = tn == 0.0
        restore = last and self.mode == "move"
        if not bool(Nf.any()) and not restore:
            return
        c1, c2, _ = posterior_coeffs(t, tn)
        r = self.path(tn).to(ev["anchor"]) - (c1 * ev["x0_src"] + c2 * ev["z_src"])
        one_minus_kappa = ev["M"].to(r) if last else torch.zeros_like(r[:, :1])
        Nf = Nf.to(r)
        corr = Nf * (c1 * (ev["x0_src"] - ev["anchor"]) + one_minus_kappa * r)
        if restore:
            corr = corr + (1 - Nf) * one_minus_kappa * r
        ev["z_set"] = ev["z_new"] + corr


# ----------------------------------------------------------------------------------------------------------- run
@torch.inference_mode()
def edit_move(ed, case, seed=0, src=None, geo=None, validate=True):
    """One move edit -> (EditResult, Geometry). case["kind"]: move_pose -> pose mode, others (default move) -> move
    mode. src: result of ultraedit.prepare_source (computed from case["image"] if omitted); geo: a Geometry of the same
    case and source (seed-independent, reusable across seeds). validate: check the case first (check_case)."""
    if validate:
        case = check_case(case)
    src = src if src is not None else E.prepare_source(ed, case["image"])
    x_src, src_img = src
    geo = geo or Geometry(ed, case, x_src, src_img)
    mode = "pose" if case.get("kind", "move") == "move_pose" else "move"
    tau_up = TAU_UP if geo.wp["scale"] > 1.2 else None
    hooks = MoveHooks(geo, mode=mode, tau_up=tau_up)
    ecase = dict(name=case.get("name"), source_prompt=case["source_prompt"], target_prompt=case["target_prompt"],
                 subject=case["subject"])
    res = E.edit(ed, ecase, seed=seed, src=src, hooks=hooks)
    res.info["move"] = dict(geo.info, mode=mode, tau_n=hooks.tau_n, tau_up=tau_up)
    return res, geo



edit = edit_move   # the common name of the edit call across ultraedit subpackages
