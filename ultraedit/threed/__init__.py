"""UltraEdit for 3D assets on TRELLIS-text-xlarge (two coupled rectified-flow stages). See ``editor.py``.

    from ultraedit import threed
    ed = threed.load_editor()                                   # needs TRELLIS_ROOT (env/requirements/threed.md)
    src = threed.generate_source(ed, "a red sports car with its doors closed", seed=0)
    res = threed.edit(ed, src, src.prompt, "a blue sports car with its doors closed", region="box", seed=0)
    threed.save_ply(ed, res.asset, "car_blue.ply")              # 3D Gaussian splatting file
"""
from .backbone import MODEL_ID, TRELLIS_COMMIT, TRELLIS_URL, TrellisText, import_trellis
from .editor import (GUIDANCE, REGIONS, T0, T_R, Asset, EditResult, Editor3D, decode_gaussians, edit,
                     generate_source, load_editor, read_cases, save_glb, save_ply, views)
from .render import VIEW_YAWS, crop_box, grid, point_cloud, render_views

__all__ = ["load_editor", "generate_source", "edit", "decode_gaussians", "save_ply", "save_glb", "views",
           "read_cases", "Asset", "EditResult", "Editor3D", "TrellisText", "import_trellis", "point_cloud",
           "render_views", "grid", "crop_box", "VIEW_YAWS", "REGIONS", "GUIDANCE", "T0", "T_R", "MODEL_ID",
           "TRELLIS_URL", "TRELLIS_COMMIT"]
