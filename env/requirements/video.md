# Video environment

- **Packages**: `video.txt` on top of torch 2.8.0 + torchvision 0.23.0 (diffusers 0.34.0, tested; `WanPipeline` needs
  at least 0.33, so this is a separate environment from the image one, which pins diffusers 0.30.1). Notebook and
  tests: `pip install -r env/requirements/notebook.txt`.
- **Weights**: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (about 29 GB with the umT5 text encoder) is downloaded from the
  Hugging Face Hub on first use; set `HF_HUB_OFFLINE=1` on machines without internet once it is cached.
- **Example clips**: the lossless source clips of the examples (`examples/video/clips/*.mkv`, 123 MB) are in the
  gated Hugging Face dataset `Oshikaka/SPRITE` (folder `ultraedit_examples/video/`, automatic approval). Accept its
  terms once on https://huggingface.co/datasets/Oshikaka/SPRITE, log in (`huggingface-cli login` or `HF_TOKEN`), and
  `ultraedit.video.fetch_clips()` (called by the notebook) downloads and checks them. Offline: copy the files to a
  folder and set `ULTRAEDIT_VIDEO_CLIPS` to it. Decoding uses the ffmpeg binary of `imageio-ffmpeg`.
- **Memory / time**: one edit at 832 x 480, 41 frames needs about 40 GB of GPU memory (peak 36.5 GiB allocated) and
  takes 2 to 3 minutes on one AMD MI250X GCD; the transformer runs in bfloat16 and the VAE in float32.
- **Determinism**: `load_editor()` turns on `torch.use_deterministic_algorithms(True, warn_only=True)` and
  `import ultraedit` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, so repeated runs on the same hardware and software give
  the same videos; other GPUs give slightly different ones.
- **ROCm**: on ROCm the VAE runs with MIOpen disabled (`torch.backends.cudnn.flags(enabled=False)`; cuDNN stays on
  with CUDA): MIOpen's conv3d algorithm search takes minutes per call under deterministic mode, the native path about
  10 s. torch 2.8 on ROCm
  computes `scaled_dot_product_attention` wrongly when k and v have different strides (Wan's processor produces this
  after the rotary embedding); the release's attention processor makes q, k, v contiguous (harmless on CUDA).
