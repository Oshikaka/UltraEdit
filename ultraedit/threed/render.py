"""Point renders of TRELLIS Gaussians (no rasterizer needed): the views of the paper's 3D figures.

Each Gaussian with opacity > 0.1 becomes a point with its DC color; points are projected with a pinhole camera that
looks at the origin, drawn as 3 x 3 pixel squares, and the nearest point wins (z-buffer; among points at equal depth
the last one, on any device and whatever torch's deterministic-algorithms flag). TRELLIS's object lies in
[-0.5, 0.5]^3 with z up; the camera orbits the z axis (yaw) at a pitch of 20 degrees, 2 units away, 40-degree field of
view, white background. Points are stored compactly (xyz float16, color uint8) before rendering, as for the paper.
"""
import numpy as np
import torch
from PIL import Image

SH_C0 = 0.28209479177387814
VIEW_YAWS = (-60.0, 30.0, 120.0, 210.0)    # four sides, 90 degrees apart; the first is the view of the teaser
RESOLUTION = 384


def point_cloud(gs, min_opacity=0.1):
    """TRELLIS ``Gaussian`` -> (xyz (P, 3) float16, rgb (P, 3) uint8) of the Gaussians with opacity > ``min_opacity``."""
    xyz = gs.get_xyz.float().cpu().numpy()
    dc = gs.get_features.float().reshape(xyz.shape[0], -1)[:, :3].cpu().numpy()
    op = gs.get_opacity.float().reshape(-1).cpu().numpy()
    rgb = np.clip(0.5 + SH_C0 * dc, 0, 1)
    keep = op > min_opacity
    return xyz[keep].astype(np.float16), (rgb[keep] * 255).astype(np.uint8)


def render_points(xyz, rgb, yaw=0.0, pitch=np.deg2rad(20), res=512, fov=40.0, radius=2.0, splat=1, bg=255, device=None):
    """z-buffer render of points. xyz (P, 3), rgb (P, 3) in [0, 1] (numpy). Each point covers a
    (2 splat + 1)^2 square; the nearest point wins. Returns (res, res, 3) uint8."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    xyz = torch.as_tensor(np.asarray(xyz), dtype=torch.float64, device=dev)
    rgb = torch.as_tensor(np.asarray(rgb), dtype=torch.float64, device=dev)
    eye = radius * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    fwd = -eye / np.linalg.norm(eye)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    cup = np.cross(right, fwd)
    Rm = torch.tensor(np.stack([right, cup, fwd])).to(dev)
    p = (xyz - torch.tensor(eye, device=dev)) @ Rm.T             # camera frame (x right, y up, z forward)
    f = 1.0 / np.tan(np.deg2rad(fov) / 2)
    z = p[:, 2]
    u = ((p[:, 0] / z * f + 1) / 2 * res).floor().long()
    v = ((1 - p[:, 1] / z * f) / 2 * res).floor().long()
    img = torch.full((res * res, 3), float(bg), device=dev)
    best = torch.full((res * res,), float("inf"), dtype=torch.float64, device=dev)
    cand = []
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            uu, vv = u + du, v + dv
            ok = (uu >= 0) & (uu < res) & (vv >= 0) & (vv < res) & (z > 0)
            cand.append((vv[ok] * res + uu[ok], z[ok], ok.nonzero()[:, 0]))
    pix = torch.cat([c[0] for c in cand])
    dep = torch.cat([c[1] for c in cand])
    idx = torch.cat([c[2] for c in cand])
    best.scatter_reduce_(0, pix, dep, reduce="amin")
    win = (dep <= best[pix] + 1e-12).nonzero()[:, 0]
    # a pixel with several nearest candidates (equal depth) takes the last one, independent of torch's
    # deterministic-algorithms flag (the result of its deterministic index_put)
    last = torch.full((res * res,), -1, dtype=torch.long, device=dev).scatter_reduce_(0, pix[win], win, reduce="amax")
    hit = (last >= 0).nonzero()[:, 0]
    img[hit] = (rgb[idx[last[hit]]] * 255).clamp(0, 255).float()
    return img.view(res, res, 3).cpu().numpy().astype(np.uint8)


def render_views(xyz, rgb, yaws=VIEW_YAWS, res=RESOLUTION, pitch=20.0, device=None):
    """Views of a point cloud from :func:`point_cloud` (xyz float16, rgb uint8) at the given yaws (degrees)."""
    xyz = np.asarray(xyz).astype(np.float32)
    rgb = np.asarray(rgb).astype(np.float32) / 255
    return [render_points(xyz, rgb, yaw=np.deg2rad(y), pitch=np.deg2rad(pitch), res=res, device=device) for y in yaws]


def grid(images, cols=2, size=None):
    """Tile (H, W, 3) uint8 images into a PIL image, ``cols`` per row, optionally resized to ``size`` pixels each."""
    ims = [Image.fromarray(im) if isinstance(im, np.ndarray) else im for im in images]
    if size:
        ims = [im.resize((size, size), Image.LANCZOS) for im in ims]
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for k, im in enumerate(ims):
        canvas.paste(im, ((k % cols) * w, (k // cols) * h))
    return canvas


def crop_box(images, margin=0.06, bg=250):
    """Square box (x0, y0, x1, y1) around the non-white pixels of all ``images`` (same size), with a margin."""
    mask = np.zeros(np.asarray(images[0]).shape[:2], bool)
    for im in images:
        mask |= (np.asarray(im)[..., :3] < bg).any(-1)
    H, W = mask.shape
    if not mask.any():
        return 0, 0, W, H
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    half = max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * (0.5 + margin)
    half = min(half, W / 2, H / 2)
    cx, cy = min(max(cx, half), W - half), min(max(cy, half), H - half)
    return int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
