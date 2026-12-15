"""UltraEdit on video (Wan2.1-T2V-1.3B).

    from ultraedit.video import load_editor, fetch_clips, read_cases, edit_case, edit_video, write_mp4
    fetch_clips()                                        # example clips from the Hugging Face dataset (once)
    ed = load_editor()                                   # Wan2.1-T2V-1.3B, deterministic kernels
    res = edit_case(ed, read_cases()["cat_lie_down"])    # or edit(ed, frames, source_prompt, target_prompt, subject)
    write_mp4("cat_lie_down.mp4", res.frames)

Inside the edit region the target copy follows the source's forward path with the posterior step (synchronous coupling,
released by the agreement gate where the copies disagree), outside it fresh noise with the ODE step from t0 = 0.919;
scaling back at t_r = 0.7. See `edit_video` (alias `edit`) for the options.
"""
from .coupling import coupled_edit, forward_sde_path, posterior_coeffs
from .editor import (AGREE, CFG, GATE, SCALE_BACK_EARLY, SCALE_BACK_MODES, STEPS, T0_OUTSIDE, T_SCALE_BACK,
                     VideoEditResult, edit, edit_video)
from .examples import edit_case, fetch_clips, read_cases
from .io import frame_strip, label_font, overlay, read_frames, video_fps, write_lossless, write_mp4
from .model import MODEL_ID, WanEditor, load_editor, prompt_clean

__all__ = ["load_editor", "WanEditor", "edit", "edit_video", "edit_case", "read_cases", "fetch_clips",
           "VideoEditResult", "coupled_edit", "forward_sde_path", "posterior_coeffs", "read_frames", "video_fps",
           "write_mp4", "write_lossless", "frame_strip", "label_font", "overlay", "prompt_clean", "MODEL_ID", "STEPS",
           "CFG", "T0_OUTSIDE", "T_SCALE_BACK", "AGREE", "GATE", "SCALE_BACK_EARLY", "SCALE_BACK_MODES"]
