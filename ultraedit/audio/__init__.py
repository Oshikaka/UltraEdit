"""UltraEdit for sound (TangoFlux).

    from ultraedit.audio import edit, load_editor, prepare_source, save_audio
    ed = load_editor()                                   # TangoFlux, float32
    src = prepare_source(ed, "examples/audio/dog.flac")
    res = edit(ed, src, "A dog barks in a quiet backyard", "A cat meows in a quiet backyard", subject="dog", seed=1)
    save_audio("dog_to_cat.wav", res.wav)

`edit` is `edit_sound`. Heavy dependencies (diffusers, transformers) are imported when the editor is loaded.
"""
from .editor import (GATE, GUIDANCE, T0, T_R, T_STEPS, SoundEditResult, SoundSource, as_stereo, edit, edit_sound,
                   generate_source, load_editor, prepare_source, read_cases)
from .io import SR, load_audio, logmel, save_audio

__all__ = ["load_editor", "prepare_source", "edit", "edit_sound", "generate_source", "read_cases", "as_stereo",
           "SoundSource", "SoundEditResult", "load_audio", "save_audio", "logmel", "SR", "T_STEPS", "GUIDANCE", "T0",
           "T_R", "GATE"]
