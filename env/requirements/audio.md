# Sound and speech environment

`bash env/install.sh audio` installs both into one environment (`ultraedit-audio`): torch and torchaudio, then
`speech.txt` and `audio.txt`, f5-tts with `--no-deps` (see speech.md), and `notebook.txt` for the notebook and the
tests.

By hand, in an environment with torch 2.8.0 + torchaudio 2.8.0 (the commands are in the headers of the .txt files):

    pip install -r env/requirements/speech.txt -r env/requirements/audio.txt
    pip install --no-deps f5-tts==1.1.22
    pip install -r env/requirements/notebook.txt          # notebooks/05_audio_and_speech.ipynb

Sound alone (`ultraedit.audio`) needs only `audio.txt` on top of torch; it does not use torchaudio (audio I/O uses
soundfile + soxr).

Weights are downloaded from the Hugging Face Hub on first use (none are gated): `declare-lab/TangoFlux`,
`google/flan-t5-large` (config and tokenizer; the T5 weights are inside the TangoFlux checkpoint), `SWivid/F5-TTS`
(`F5TTS_v1_Base`), `charactr/vocos-mel-24khz`, `facebook/wav2vec2-base-960h`. Set `HF_HUB_OFFLINE=1` on machines
without internet once they are cached.

Determinism: the scripts and `load_editor()` turn on `torch.use_deterministic_algorithms(True, warn_only=True)`, and
`import ultraedit` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (import it before torch), so repeated runs with the same
seed on one machine give the same output; other GPUs and library versions give slightly different samples.

ROCm: torch 2.8 on ROCm computes `scaled_dot_product_attention` wrongly when k and v have different strides. The
TangoFlux attention processor makes q, k, v contiguous. On ROCm, loading the speech editor (`ultraedit.speech`)
wraps `torch.nn.functional.scaled_dot_product_attention` the same way (process-wide, harmless for other models);
on CUDA nothing is changed.
