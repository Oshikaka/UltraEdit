# Video evaluation environment

- **Packages**: install torch 2.8.0 + torchvision 0.23.0 from the platform's index, then `eval_video.txt`, then
  `pip install --no-deps pyiqa==0.1.16` (NIQE in FiVE-Bench's and NRVBench's evaluations). pyiqa 0.1.16 declares
  transformers >= 5.0, which conflicts with the 4.57.1 that Qwen3-VL, SAM 2 and VEFX-Reward are used with here, so it
  is installed without its dependencies (the packages NIQE needs are in the file). `av==18.1.0` is a yanked PyPI
  release (a double free when decoding audio); it is the version the evaluation was run with and only decodes video
  here.
- **Generation** (`evaluation/video/run_ultraedit.py`) runs in the video editor's environment (`video.txt`), not here.
- **Benchmark data**: `--download` fetches the benchmarks from Hugging Face (FiVE-Bench about 0.4 GB of zip
  files; NRVBench 4.1 GB in about 21,800 files: if the Hub's request limit stops the download, run it again, it resumes; the 59
  IVEBench videos about 0.7 GB, checked against their SHA-256).
- **Official evaluation code** (passed by path, not installed):
  - FiVE-Bench: `git clone https://github.com/MinghanLi/FiVE-Bench` at commit `dd675bd` (`--five-repo`);
  - NRVBench: its evaluation code (`evaluate_NR_V1.py`, `metrics_calculator_NR_V0.py`, `config_template.yaml`) in one
    folder (`--nrv-code`), from https://anonymous.4open.science/r/NRVBench-755D; its NIQE uses FiVE-Bench's
    `files/inference_iqa.py`;
  - VEFX-Bench: `git clone https://github.com/Visko-Platform/VEFX-Bench` at commit `a824377` (`--vefx-repo`);
  - CoTracker3 (motion fidelity): `python -c "import torch; torch.hub.load('facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d', 'cotracker3_offline')"`
    puts the code and `scaled_offline.pth` under `$TORCH_HOME/hub` (the default of `--cotracker-code` / `--cotracker-ckpt`).
  - The files of these repositories, CoTracker's checkpoint and the Hugging Face model revisions are pinned in
    `evaluation/video/pins.py`; the scripts stop on a different file unless `--allow-other-code` is given.
- **Weights** (Hugging Face, on first use; set `HF_HUB_OFFLINE=1` on machines without internet once cached):
  Qwen2.5-VL-7B / 32B / 72B-Instruct (about 16, 66 and 134 GB), Qwen3-VL-32B-Instruct (about 66 GB), VEFX-Reward-32B (about 66 GB),
  grounding-dino-base, sam2.1-hiera-large, clip-vit-large-patch14; torch.hub: DINO ViT-B/8 (structure distance),
  CoTracker3; LPIPS and pyiqa download small weights on first use.
- **GPU memory**: one 64 GB GPU for tracking / background PSNR, FiVE-Bench's evaluation and the Qwen2.5-VL-7B judge;
  two for Qwen2.5-VL-32B, Qwen3-VL-32B and VEFX-Reward-32B; four for Qwen2.5-VL-72B (the scripts spread the model over
  all visible GPUs).
- **ROCm**: torch 2.8 on ROCm computes `scaled_dot_product_attention` wrongly when k and v have different strides,
  which is the case in the Qwen-VL vision towers. The scripts therefore run the vision tower with eager attention
  (action success, VEFX-Reward, FiVE-Acc) or with SDPA on contiguous q / k / v (NRVBench, whose optical-flow images make
  eager attention run out of memory); the language models keep SDPA. flash-attn is not needed. On AMD GPUs, setting
  `MIOPEN_FIND_MODE=FAST` avoids long MIOpen searches in the convolutional metrics.
- **CPU threads**: with several metric processes on one node, limit each (`OMP_NUM_THREADS=7` on an 8-GPU node);
  the optical-flow and per-pixel metrics are otherwise several times slower.
- **API judges**: `requests` (OpenAI) and `anthropic` (Anthropic); keys only from the environment
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or AWS credentials with `--bedrock-region`).
