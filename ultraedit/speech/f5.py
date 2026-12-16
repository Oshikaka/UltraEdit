"""F5-TTS v1 Base backbone (SWivid/F5-TTS, a 336M diffusion transformer trained by flow matching on 24 kHz,
100-band log-mel features at 93.75 frames per second) with the Vocos vocoder.

Convention change: F5 uses the path x_t = (1 - t) noise + t data (t from 0 = noise to 1 = data) and the velocity
v_F5 = data - noise. Our convention is

    Z_s = (1 - s) X + s N,   v = N - X,   x0_hat = z - s v,

so s = 1 - t_F5, v = -v_F5 and x0_hat = z + s v_F5. F5's sway grid (coefficient -1) is t = 1 - cos(pi u / 2), i.e.
s = cos(pi u / 2).

ROCm note: scaled_dot_product_attention is silently wrong on some ROCm builds when k and v have different strides;
F5's attention processor triggers it (q and k are new tensors after the rotary embedding, v is a transposed view).
On ROCm, F5Editor and Aligner therefore wrap torch.nn.functional.scaled_dot_product_attention so that q, k and v are
made contiguous (install_rocm_sdpa_fix; process-wide, harmless for other models). Nothing changes on CUDA or CPU.
"""
import numpy as np
import torch
import torch.nn.functional as F

SR = 24000
HOP = 256
FPS = SR / HOP                 # 93.75 frames per second
N_MEL = 100
TARGET_RMS = 0.1               # F5 inference raises the RMS of quiet speech to 0.1
HF_REPO = "SWivid/F5-TTS"
CKPT = "F5TTS_v1_Base/model_1250000.safetensors"
VOCAB = "F5TTS_v1_Base/vocab.txt"
VOCOS = "charactr/vocos-mel-24khz"
ARCH = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, text_mask_padding=True, qk_norm=None, conv_layers=4,
            pe_attn_head=None, attn_backend="torch", attn_mask_enabled=False, checkpoint_activations=False)

_sdpa = F.scaled_dot_product_attention


def _sdpa_contiguous(q, k, v, *a, **kw):
    return _sdpa(q.contiguous(), k.contiguous(), v.contiguous(), *a, **kw)


def install_rocm_sdpa_fix():
    """On ROCm, make torch.nn.functional.scaled_dot_product_attention pass contiguous q, k, v (see the module
    docstring). Idempotent; returns whether the wrapper is active. A no-op on CUDA and CPU builds."""
    if torch.version.hip is None:
        return False
    if getattr(F.scaled_dot_product_attention, "__name__", "") != "_sdpa_contiguous":
        F.scaled_dot_product_attention = _sdpa_contiguous
    return True


def frames_of(sec):
    return int(round(sec * FPS))


def _hf_file(repo, fname):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fname)


class F5Editor:
    """F5-TTS v1 Base + Vocos. model_id: Hugging Face repository with F5TTS_v1_Base; dtype: compute precision of the
    transformer (float32 here; F5's default is float16)."""

    def __init__(self, model_id=HF_REPO, device="cuda", dtype=torch.float32):
        install_rocm_sdpa_fix()
        from f5_tts.model import CFM, DiT
        from f5_tts.model.utils import get_tokenizer
        from f5_tts.infer.utils_infer import load_checkpoint
        from vocos import Vocos
        self.vocab, vsize = get_tokenizer(_hf_file(model_id, VOCAB), "custom")
        model = CFM(transformer=DiT(**ARCH, text_num_embeds=vsize, mel_dim=N_MEL),
                    mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=N_MEL,
                                         target_sample_rate=SR, mel_spec_type="vocos"),
                    odeint_kwargs=dict(method="euler"), vocab_char_map=self.vocab)
        model = load_checkpoint(model.to(device), _hf_file(model_id, CKPT), device, dtype=dtype, use_ema=True)
        self.model = model.eval()
        self.tr = model.transformer
        voc = Vocos.from_hparams(_hf_file(VOCOS, "config.yaml"))
        voc.load_state_dict(torch.load(_hf_file(VOCOS, "pytorch_model.bin"), map_location="cpu", weights_only=True))
        self.vocoder = voc.eval().to(device)
        self.device, self.dtype = device, dtype

    # -- audio <-> mel
    @staticmethod
    def norm_rms(wav):
        """As F5 inference: raise the RMS to 0.1 when it is lower. wav: (n,) float32. Returns (wav, gain)."""
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)
        g = TARGET_RMS / rms if rms < TARGET_RMS else 1.0
        return (wav * g).astype(np.float32), g

    @torch.no_grad()
    def mel(self, wav):
        """(n,) float32 at 24 kHz -> (1, frames, 100) float32 log-mel (the F5 / Vocos features)."""
        x = torch.from_numpy(np.asarray(wav, np.float32))[None].to(self.device)
        return self.model.mel_spec(x).permute(0, 2, 1).float().contiguous()

    @torch.no_grad()
    def vocode(self, mel):
        """(1, frames, 100) -> (n,) float32."""
        return self.vocoder.decode(mel.permute(0, 2, 1).float()).squeeze(0).float().cpu().numpy()

    # -- text
    @staticmethod
    def ref_text_fix(t):
        """As F5's preprocess_ref_audio_text: the reference text ends with ". "."""
        t = t.strip()
        if not t.endswith(". ") and not t.endswith("\u3002"):     # CJK full stop, as in F5's preprocessing
            t = t + " " if t.endswith(".") else t + ". "
        return t

    def text_ids(self, text):
        from f5_tts.model.utils import convert_char_to_pinyin, list_str_to_idx
        return list_str_to_idx(convert_char_to_pinyin([text]), self.vocab).to(self.device)

    # -- schedule (F5 defaults: 32 steps, sway -1)
    @staticmethod
    def sigmas(T=32, sway=-1.0):
        u = np.linspace(0.0, 1.0, T + 1)
        t = u + sway * (np.cos(np.pi / 2 * u) - 1 + u)
        sig = [float(1.0 - x) for x in t]          # s: 1 -> 0
        sig[-1] = 0.0                               # cos(pi/2) = 6e-17: the last step must end exactly at 0
        return sig

    # -- velocity (our convention)
    @torch.no_grad()
    def velocity(self, z, s, cond, ids, cfg):
        """F5's guidance pred + (pred - null) cfg, where the null branch drops both the audio condition and the text
        (F5 v1 inference). Returns v = -v_F5."""
        t = torch.full((1,), 1.0 - float(s), device=self.device, dtype=self.dtype)
        out = self.tr(x=z.to(self.dtype), cond=cond.to(self.dtype), text=ids, time=t, mask=None, cfg_infer=True,
                      cache=False).float()
        pred, null = out.chunk(2, dim=0)
        return -(pred + (pred - null) * cfg)

    def make_v_pair(self, cond_s, ids_s, cfg_s, cond_t, ids_t, cfg_t):
        def v_pair(z_src, z_tar, s):
            return self.velocity(z_src, s, cond_s, ids_s, cfg_s), self.velocity(z_tar, s, cond_t, ids_t, cfg_t)
        return v_pair

