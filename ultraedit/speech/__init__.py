"""UltraEdit for speech (F5-TTS v1 Base + Vocos, wav2vec2 forced alignment).

    import soundfile as sf
    from ultraedit.speech import SR, edit, load_editor, prepare_source
    ed = load_editor()
    src = prepare_source(ed, "examples/speech/polly.flac", "Polly sat up very straight, and whisked off the tears quickly.",
                         "examples/speech/polly_ref.flac", "Frank sat up until a late hour reading the Sunday newspapers.")
    res = edit(ed, src, "Polly sat up very straight, and whisked off the crumbs quickly.", seed=0)
    sf.write("crumbs.wav", res.wav, SR)

`edit` is `edit_speech`. On ROCm, loading the editor wraps torch's scaled_dot_product_attention so that q, k, v are
contiguous (see f5.py). Heavy dependencies (f5_tts, vocos, transformers) are imported when the editor is loaded.
"""
from .editor import (GATE, GUIDANCE, T0, T_R, T_STEPS, SpeechEditor, SpeechEditResult, SpeechSource, edit, edit_speech,
                   load_editor, load_wav, prepare_source, read_cases)
from .f5 import SR

__all__ = ["load_editor", "prepare_source", "edit", "edit_speech", "read_cases", "load_wav", "SpeechEditor",
           "SpeechSource", "SpeechEditResult", "SR", "T_STEPS", "GUIDANCE", "T0", "T_R", "GATE"]
