# Speech environment notes

`f5-tts==1.1.22` is installed with `--no-deps`: its dependency list includes packages that inference does not use
(gradio, bitsandbytes, torchcodec, transformers_stream_generator, ...), some of them CUDA-only. `speech.txt` lists
what inference imports, including `wandb` and `datasets`, which `f5_tts.model` imports through its trainer module.
pip reports the skipped f5-tts requirements as missing; that warning is expected. `pydub` warns that ffmpeg is not
found; F5's own audio loading is not used, so this warning is harmless too.
