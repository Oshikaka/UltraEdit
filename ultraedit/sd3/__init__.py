"""UltraEdit on Stable Diffusion 3 Medium: the image editor's update with SD3's model calls.

    import ultraedit.sd3 as ue3
    ed = ue3.load_editor()                                   # SD3 Medium float16 + coupled attention (joint blocks 0-2)
    res = ue3.edit(ed, dict(image="photo.png", source_prompt="...", target_prompt="...", subject="a dog"), seed=0)
    res.image.save("out.png")

Settings: 16 steps on a shift-3 grid, classifier-free guidance 4.5 for both copies, start time 0.85 outside the
region; 72 NFE counted in transformer rows (each guided call evaluates 2 rows). The image is edited at its own size
(cropped to a multiple of 16); the paper's SD3 edits are 512 x 512. Case files are read with `read_cases`, which
resolves `image` paths relative to the YAML file.
"""
from ..image.editor import read_cases
from .editor import (GUIDANCE, NUM_STEPS, T0, T_R, Editor, EditResult, ImageSource, edit, load_editor,
                     prepare_source)

__all__ = ["load_editor", "prepare_source", "edit", "read_cases", "Editor", "EditResult", "ImageSource", "NUM_STEPS",
           "T_R", "T0", "GUIDANCE"]
