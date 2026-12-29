# Speech recognition with ExecuTorch on NVIDIA GPUs

Qwen3-ASR 0.6B and 1.7B and MOSS-Transcribe-Diarize, each with its DFlash draft, quantized and compiled to ExecuTorch programs that run without SGLang. The number that matters is the final latency: how long the text takes once the user stops speaking. `replay.py` measures it.

Five smaller models are exported as well, without quantization and drafts: Whisper Large v3 Turbo, Parakeet TDT 0.6B v3, SenseVoice Small, Cohere Transcribe 03-2026 and Nemotron 3.5 ASR 0.6B. One program holds the whole model, from the samples to the tokens, so only [the servers](#the-servers-for-voxt) run them and the Python scripts below do not.

The scripts need their own environment, because ExecuTorch 1.7 pins another PyTorch than `sglang-omni` does.

## Time it on your GPU

You need an RTX 20, RTX 30, RTX 40, RTX 50, H100 or H200, an NVIDIA driver of version 580 or newer, a CPU with AVX2, and x86-64 Linux (glibc 2.34 or newer) or Windows. For another GPU or an ARM machine such as a DGX Spark, [export the programs](#export-the-programs) instead of downloading them. The commands are for Linux; [Windows](#windows) needs another to start with.

```bash
cd examples/executorch_asr
```

```bash
uv venv --python 3.12 && source .venv/bin/activate
```

```bash
uv pip install torch==2.16.0 torchao executorch==1.7.0 transformers soundfile rapidfuzz --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
hf download XXXXRT/executorch-asr-cuda --revision qwen3-asr-0.6b --local-dir programs/qwen3-asr-0.6b
```

```bash
hf download XXXXRT/executorch-asr-cuda --revision moss-transcribe-diarize --local-dir programs/moss-transcribe-diarize
```

```bash
python replay.py programs/qwen3-asr-0.6b
```

```bash
python replay.py programs/moss-transcribe-diarize
```

Close other programs that use the GPU first. Each run takes about two minutes and prints a table to paste into the pull request.

If importing or loading fails, check two things that testers ran into: the Python of a Conda environment brings its own, often older `libstdc++`, which the environment above avoids, and WSL2 must use the driver from Windows, not Ubuntu's `libnvidia-compute` package.

### What it measures

`replay.py` plays 56 English, Chinese and mixed clips of 2 to 77 seconds as if someone were dictating them, or all 448 with `--every 1`. After every second of new audio it transcribes everything heard so far, which is the preview that the user sees. When the clip ends, it asks for the final text.

- **Final latency** is the time from the end of the clip to the last token of the final text. If a preview is still running when the clip ends, it stops after the current decoding round, and that wait counts too.
- **The preview speeds up the final text.** Audio that has not changed keeps its encoder output and its rows in the decoder's cache, and the preview's tokens are checked all at once instead of being generated again. The final text is still what the model says about the whole clip.
- **Without previews** is the time for the whole clip from scratch, measured right after it.
- **The clips play 8 times faster than they were spoken**, to save time. Only the pauses between previews become shorter. A preview still takes as much of the clip as it would at normal speed, so a slow GPU does not fall behind more than it would in real use. `--speed 1` plays them at normal speed.

### Fixed lengths

A CUDA graph starts all kernels of a program at once, but only if the program always gets inputs of the same length. So the prefill and the encoder also exist for a few fixed lengths, and a shorter input is filled up to the next one. That saves about 1 ms per call on an H100 and costs the work on the filler, which a slow GPU feels more. Therefore the scripts time both kinds while they load and use a fixed length only where it is faster on your GPU. The Qwen3-ASR encoder for a single window needs no filler, so it always uses its graph. The last line that `replay.py` prints says how often that was the case. `--no-fixed-lengths` turns them off, so that you can compare.

### Times from scratch

`benchmark.py` takes the same folder. It times only transcription from scratch, three times for each of the 448 clips, and splits it into encoder, prefill and decoding.

### Windows

Install the latest [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), then use the commands above in PowerShell, but activate the environment with:

```powershell
uv venv --python 3.12; .venv\Scripts\activate
```

With ExecuTorch 1.6 the programs crashed on Windows while they loaded a CUDA graph. Version 1.7 fixed that, which testers confirmed on RTX 30, RTX 40 and RTX 50 cards. At the end it prints `Failed to remove temporary shared library`, which does no harm.

## The servers for Voxt

`sglang_omni_mlx/native/executorch` has servers that run the same programs in C++, without Python or PyTorch. They have the API of Voxt's MLX servers, whose code they share for everything but the models: realtime previews, dictionaries, long recordings and voice detection. On Linux, use a C++20 compiler, Git, ICU (`libicu-dev` on Ubuntu) and the following packages in the environment above. Keep nvcc and NVVM on the same CUDA release.

```bash
uv pip install cmake ninja "nvidia-cuda-crt==13.2.*" "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*" "nvidia-cuda-cccl==13.2.*"
```

```bash
SITE=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export CUDACXX="$SITE/nvidia/cu13/bin/nvcc"
```

```bash
cmake -G Ninja -S ../../sglang_omni_mlx/native/executorch -B build "-DCMAKE_PREFIX_PATH=$SITE/executorch;$SITE/nvidia/cu13" && cmake --build build
```

```bash
build/qwen3_asr_server --model-path programs/qwen3-asr-0.6b --port 8000
```

For Qwen3-ASR and MOSS, CMake fetches the pinned ExecuTorch 1.7.0 sources, applies the [external storage patch](../../sglang_omni_mlx/native/scripts/executorch-patches/external-storage.patch) and links the rebuilt CUDA delegate into the two servers. The wheel still supplies the runtime and the AOTI shims. The Python benchmarks and the other servers use the wheel's original delegate.

The published decoders keep stable CUDA graph addresses while the preview and final prefixes share GPU memory. The pool grows at 1024 and 3072 rows, up to 6144. A write can shorten the other cached prefix, which is recomputed on demand. MOSS releases the extra blocks after a non-preview transcription. A result computed during a pause can be used without a second call, so the extra blocks can stay until the next such transcription.

To test the KV mappings, exchange and graph replay on a GPU without downloading a model, run `cmake --build build --target kv_cache_test && build/kv_cache_test`.

Each model has its own server, and the name of its programs is also the name of their branch in [XXXXRT/executorch-asr-cuda](https://huggingface.co/XXXXRT/executorch-asr-cuda):

| Server | Programs |
| --- | --- |
| `qwen3_asr_server` | `qwen3-asr-0.6b`, `qwen3-asr-1.7b` |
| `moss_transcribe_diarize_server` | `moss-transcribe-diarize` |
| `whisper_server` | `whisper-large-v3-turbo` |
| `parakeet_server` | `parakeet-tdt-0.6b-v3` |
| `sensevoice_server` | `sensevoice-small` |
| `cohere_transcribe_server` | `cohere-transcribe-03-2026` |
| `nemotron_asr_server` | `nemotron-3.5-asr-0.6b` |

They listen on 127.0.0.1 only:

```bash
curl -F file=@recording.wav http://127.0.0.1:8000/v1/audio/transcriptions
```

For Windows there is `sglang_omni_mlx/native/scripts/build_executorch_windows.ps1`, which puts the libraries beside the servers. If you build them there with the commands above, add `executorch\lib`, `executorch\backends\cuda` and `nvidia\cu13\bin\x86_64` of the environment's `site-packages` to `PATH` before you start one.

### Compare them with MLX

The easiest way needs neither Python nor a compiler: [the ready-made package](https://github.com/XXXXRT666/sglang-omni/releases/tag/asr-compare) for Windows and Linux holds the servers of both engines and a program that downloads the models, starts one engine after the other, plays recordings through Voxt's own client and prints a table. The recordings play 8 times faster than they were spoken, two of them for 2 and 5 minutes of speech, so it takes about 15 minutes after the downloads. Unpack it and run `asr-compare.cmd` on Windows or `./asr-compare` on Linux.

`compare_servers.py` does the same for two servers that already run on the same GPU, without Voxt's client:

```bash
uv pip install websockets
```

```bash
python compare_servers.py --executorch 127.0.0.1:8000 --mlx 127.0.0.1:8001
```

Add `--moss` for MOSS-Transcribe-Diarize. It plays 28 clips, also 8 times faster. Both servers schedule part of their preview work by the clock, so some final texts take longer than at normal speed (`--speed 1`), more so with MOSS-Transcribe-Diarize. `--every 1 --no-previews` times all 448 clips from scratch in about two minutes. Without `--mlx` it measures only this server.

## Export the programs

The downloaded programs hold code for several architectures, all tuned by timing kernels on an H100 or H200. An export on your own GPU times them there, so comparing both shows how much that matters. It takes about ten minutes per model, runs on Linux only and also needs `g++`, a CUDA toolkit (12.8 was used here) and, with the system's Python, its headers (`libpython3.12-dev` on Ubuntu):

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/qwen3-asr-0.6b
```

```bash
python replay.py exported/qwen3-asr-0.6b
```

To export for a card that is not in the machine, add its architecture: `75` for RTX 20, `86` for RTX 30, `89` for RTX 40 or `120` for RTX 50. The kernels are then timed on the GPU that is there. For RTX 20 it runs that card's code, which computes products in fp16, as its tensor cores lack bf16.

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/rtx30 --architecture 86
```

With `--windows` the programs are compiled for Windows. That needs the MinGW cross compiler (`g++-mingw-w64-x86-64-posix` and `mingw-w64-tools` on Ubuntu) and, in the folder that `WINDOWS_CUDA_HOME` names, the Windows files of the CUDA 13.2 runtime. The [ExecuTorch guide](https://github.com/pytorch/executorch/blob/v1.7.0/docs/source/using-executorch-cpp.md#cuda-on-windows) shows how to get both.
