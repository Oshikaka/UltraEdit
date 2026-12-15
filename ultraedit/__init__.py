"""UltraEdit: text-guided editing with adaptive coupling.

    import ultraedit as ue                    # import before torch: sets CUBLAS_WORKSPACE_CONFIG (deterministic BLAS)
    ed = ue.load_editor()                     # FLUX.1-dev float16 + coupled attention
    res = ue.edit(ed, dict(image="photo.png", source_prompt="...", target_prompt="...", subject="a dog"), seed=0)
    res.image.save("out.png")

The image API (FLUX.1-dev, `ultraedit.image`) is re-exported here and imported on first use, so `import ultraedit`
stays light and other modalities (ultraedit.video, ultraedit.audio, ...) do not load the image editor. In an
environment without the image dependencies these names are absent (AttributeError).
"""
import importlib
import os

# deterministic BLAS workspace; must be set before torch creates its first BLAS handle
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_IMAGE_API = ("load_editor", "prepare_source", "edit", "read_cases", "EditHooks", "EditResult", "Editor",
              "ImageSource", "forward_sde_path", "NUM_STEPS", "T_R", "T0", "GUIDANCE")

__all__ = []   # the image names are resolved lazily (see __getattr__), so `from ultraedit import *` imports nothing


def __getattr__(name):
    if name in _IMAGE_API:
        try:
            module = importlib.import_module(".image", __name__)
        except ImportError as e:   # e.g. a video / audio / 3D environment without the image dependencies
            raise AttributeError(f"ultraedit.{name} needs the image dependencies: {e}") from e
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_IMAGE_API))
