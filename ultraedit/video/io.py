"""Video files and frame strips. Frames are uint8 arrays (F, H, W, 3).

Example clips are stored losslessly (`*.mkv`, FFV1) so that every run reads exactly the same frames;
`write_mp4` writes ordinary (lossy) H.264 files for viewing.
"""
import os
import subprocess

import numpy as np


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _probe_size(path):
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24")
    meta = next(reader)
    reader.close()
    return meta["size"]


def read_frames(path):
    """Read a video (`.npy` array, or any video file ffmpeg can decode) as uint8 (F, H, W, 3) RGB frames."""
    if path.endswith(".npy"):
        return np.load(path)
    W, H = _probe_size(path)
    r = subprocess.run([_ffmpeg(), "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8).reshape(-1, H, W, 3).copy()


def video_fps(path, default=16):
    """Frame rate of a video file (`default` for .npy arrays)."""
    if path.endswith(".npy"):
        return default
    import imageio_ffmpeg
    reader = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24")
    meta = next(reader)
    reader.close()
    return meta.get("fps") or default


def write_lossless(path, frames, fps=16):
    """Write frames losslessly (FFV1 in Matroska, RGB; `read_frames` returns the same uint8 frames)."""
    frames = np.ascontiguousarray(frames, dtype=np.uint8)
    F_, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
           "-i", "-", "-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-pix_fmt", "bgr0", path]
    subprocess.run(cmd, input=frames.tobytes(), check=True)


def write_mp4(path, frames, fps=16):
    """Write an H.264 MP4 for viewing (lossy)."""
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    imageio.mimwrite(path, list(frames), fps=fps, codec="libx264", quality=8, macro_block_size=8)


def pick(n, k=5):
    """k evenly spaced frame indices including the first and the last."""
    return [int(round(v)) for v in np.linspace(0, n - 1, k)]


def label_font(size=14):
    """DejaVuSans (shipped with matplotlib) for drawn labels; PIL's default font if matplotlib is missing."""
    from PIL import ImageFont
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)
    except (ImportError, OSError):
        return ImageFont.load_default()


def frame_strip(rows, labels=None, frames=None, k=5, width=320, gap=4, label_w=0, font_size=18):
    """A grid image: one row per video (uint8 (F, H, W, 3) arrays), `frames` (or k evenly spaced indices) per row,
    optional row labels on the left (label_w > 0). Returns a PIL image."""
    from PIL import Image, ImageDraw
    idx = list(frames) if frames is not None else pick(len(rows[0]), k)
    H, W = rows[0].shape[1:3]
    h = int(round(width * H / W))
    n = len(idx)
    out = Image.new("RGB", (label_w + n * width + (n - 1) * gap, len(rows) * h + (len(rows) - 1) * gap), "white")
    font = label_font(font_size)
    d = ImageDraw.Draw(out)
    for r, fr in enumerate(rows):
        y = r * (h + gap)
        if labels and label_w:
            d.text((6, y + h // 2 - font_size // 2), labels[r], fill="black", font=font)
        for c, i in enumerate(idx):
            i = min(i, len(fr) - 1)
            out.paste(Image.fromarray(np.asarray(fr[i])).resize((width, h), Image.BICUBIC), (label_w + c * (width + gap), y))
    return out


def overlay(frames, mask, color=(255, 60, 60), alpha=0.45):
    """Tint `mask` (F, H, W) in [0, 1] over the frames (for showing the edit region)."""
    m = mask[..., None].astype(np.float32) * alpha
    return (frames.astype(np.float32) * (1 - m) + np.array(color, np.float32) * m).round().astype(np.uint8)
