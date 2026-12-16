"""Audio input / output and log-mel spectrograms (CPU)."""
import io

import numpy as np
import soundfile as sf

SR = 44100


def load_audio(path, offset=0.0, duration=None, sr=SR):
    """Any format soundfile reads -> float32 (2, n) at `sr` (mono is copied to both channels, as in TangoFlux
    training). offset / duration in seconds."""
    x, r = sf.read(str(path), dtype="float32", always_2d=True)       # (n, ch)
    x = x.T
    if r != sr:
        import soxr
        x = soxr.resample(x.T, r, sr, quality="VHQ").T.astype(np.float32)
    if x.shape[0] == 1:
        x = np.repeat(x, 2, 0)
    x = x[:2]
    a = int(round(offset * sr))
    b = x.shape[1] if duration is None else a + int(round(duration * sr))
    return np.ascontiguousarray(x[:, a:b])


def save_audio(path, wav, sr=SR):
    """(channels, n) float -> 16-bit PCM file (format from the extension: .wav, .flac, ...)."""
    sf.write(str(path), np.asarray(wav, np.float32).T, sr, subtype="PCM_16")


def pcm16_roundtrip(wav, sr=SR):
    """Quantize to 16-bit PCM exactly as save_audio + load_audio would (in memory)."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, np.float32).T, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    x, _ = sf.read(buf, dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T)


def normalize_peak(wav, peak_db=-1.0):
    p = np.abs(wav).max()
    return wav if p < 1e-8 else wav * (10 ** (peak_db / 20) / p)


def fade(wav, sec=0.01, sr=SR):
    """Linear fade-in and fade-out (in place on a copy)."""
    x = np.array(wav, np.float32)
    n, f = x.shape[1], int(sec * sr)
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    x[:, :f] *= ramp
    x[:, n - f:] *= ramp[::-1]
    return x


def logmel(wav, sr=SR, n_mels=128, hop=512, n_fft=2048):
    """Mono (channel mean) log-mel power spectrogram in dB (reference 1.0, floor -100), (n_mels, frames)."""
    import librosa
    y = np.asarray(wav, np.float32)
    y = y.mean(0) if y.ndim == 2 else y
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=2.0)
    return librosa.power_to_db(S, ref=1.0, amin=1e-10, top_db=None).clip(-100, None)
