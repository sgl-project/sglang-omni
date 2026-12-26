# Speech recognition with ExecuTorch on NVIDIA GPUs

An experiment: Qwen3-ASR 0.6B and MOSS-Transcribe-Diarize, each with its DFlash draft, quantized and compiled to ExecuTorch programs that run without SGLang. The number that matters is the final latency: how long the text takes once the user stops speaking. `replay.py` measures it.

The scripts need their own environment, because ExecuTorch 1.7 pins another PyTorch than `sglang-omni` does.

## Time it on your GPU

You need an RTX 30, RTX 40, RTX 50, H100 or H200, an NVIDIA driver of version 580 or newer, a CPU with AVX2, and x86-64 Linux (glibc 2.34 or newer) or Windows. For another GPU or an ARM machine such as a DGX Spark, [export the programs](#export-the-programs) instead of downloading them. The commands are for Linux; [Windows](#windows) needs three others.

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
hf download XXXXRT/executorch-asr-cuda --exclude "windows/*" --local-dir programs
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

Install the latest [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), then use the commands above in PowerShell with these changes:

```powershell
uv venv --python 3.12; .venv\Scripts\activate
```

```powershell
hf download XXXXRT/executorch-asr-cuda --include "windows/*" --local-dir programs
```

```powershell
python replay.py programs/windows/qwen3-asr-0.6b
```

With ExecuTorch 1.6 the programs crashed on Windows while they loaded a CUDA graph. Version 1.7 fixed that, which testers confirmed on RTX 30, RTX 40 and RTX 50 cards. At the end it prints `Failed to remove temporary shared library`, which does no harm.

## Without Python

`native/` is the same recognizer in C++: one server program of 0.8 MB, which needs the exported programs and the ExecuTorch and CUDA libraries, but neither Python nor PyTorch. It writes the texts of `benchmark.py` except where a rounding difference in the spectrogram, which it computes on the CPU, tips a close decision. The pip packages from above bring the headers and libraries, so it needs only a C++20 compiler and three more packages:

```bash
uv pip install cmake ninja "nvidia-cuda-crt==13.2.*"
```

```bash
SITE=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
```

```bash
cmake -G Ninja -S native -B build "-DCMAKE_PREFIX_PATH=$SITE/executorch;$SITE/nvidia/cu13" && cmake --build build
```

```bash
build/executorch_asr_server programs/qwen3-asr-0.6b --port 8000
```

It listens on 127.0.0.1 only and takes 16 kHz mono WAV files of up to 115 seconds:

```bash
curl -F file=@recording.wav http://127.0.0.1:8000/v1/audio/transcriptions
```

The server is made for one user who dictates. It remembers the last recording, and if the next one starts with the same samples, it continues from there. So a client gets previews by sending the recording so far with the field `preview=true`, and the final text by sending the whole recording. A new request stops a preview that still runs. The models sometimes repeat a sentence until the token limit, mostly on silence. The server stops them once the text ends in three copies and has more than 12 tokens for each second of audio, which is faster than anyone speaks, and keeps one copy. It has not been built on Windows yet.

### Compare it with MLX

`compare_servers.py` sends the same clips to this server and to Voxt's MLX server (`sglang_omni_mlx/native`, built with MLX's CUDA backend) and measures both from outside, HTTP included. Each server gets its previews in its own fastest way: this one as above, the MLX one over its realtime socket, as Voxt does it. Start both on the same GPU, then:

```bash
uv pip install websockets
```

```bash
python compare_servers.py --executorch 127.0.0.1:8000 --mlx 127.0.0.1:8001
```

Add `--moss` for MOSS-Transcribe-Diarize. It plays 28 clips at normal speed, because the MLX server schedules part of its preview work by the clock and would lose by a faster playback, so a run takes about 15 minutes. `--every 1 --no-previews` times all 448 clips from scratch in about two minutes. Without `--mlx` it measures only this server.

## Export the programs

The downloaded programs hold code for several architectures, all tuned by timing kernels on an H100. An export on your own GPU times them there, so comparing both shows how much that matters. It takes about ten minutes, runs on Linux only and also needs `g++`, a CUDA toolkit (12.8 was used here) and, with the system's Python, its headers (`libpython3.12-dev` on Ubuntu):

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/qwen3-asr-0.6b
```

```bash
python replay.py exported/qwen3-asr-0.6b
```

To export for a card that is not in the machine, add its architecture: `86` for RTX 30, `89` for RTX 40 or `120` for RTX 50. The kernels are then timed on the GPU that is there.

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/rtx30 --architecture 86
```

With `--windows` the programs are compiled for Windows. That needs the MinGW cross compiler (`g++-mingw-w64-x86-64-posix` and `mingw-w64-tools` on Ubuntu) and, in the folder that `WINDOWS_CUDA_HOME` names, the Windows files of the CUDA 13.2 runtime. The [ExecuTorch guide](https://github.com/pytorch/executorch/blob/v1.7.0/docs/source/using-executorch-cpp.md#cuda-on-windows) shows how to get both.
