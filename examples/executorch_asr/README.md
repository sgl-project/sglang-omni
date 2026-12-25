# Speech recognition with ExecuTorch on NVIDIA GPUs

An experiment: Qwen3-ASR 0.6B and MOSS-Transcribe-Diarize, each with its DFlash draft, quantized and compiled to ExecuTorch programs that run without SGLang. So far they have been timed on an H200, an RTX A6000 and several RTX 40 and RTX 50 cards, all on Linux or WSL2. Numbers from an RTX 30 and from Windows would help most.

The scripts need their own environment, because ExecuTorch 1.6 pins another PyTorch than `sglang-omni` does.

## Time it on your GPU

You need an RTX 30, RTX 40, RTX 50, H100 or H200, an NVIDIA driver of version 580 or newer, a CPU with AVX2, and x86-64 Linux (glibc 2.34 or newer) or Windows. For another GPU, [export the programs](#export-the-programs) instead of downloading them. The commands are for Linux; [Windows](#windows) needs three others.

```bash
cd examples/executorch_asr
```

```bash
uv venv --python 3.12 && source .venv/bin/activate
```

```bash
uv pip install torch==2.15.0 torchao executorch==1.6.0 transformers soundfile rapidfuzz --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

```bash
hf download XXXXRT/executorch-asr-cuda --exclude "windows/*" --local-dir programs
```

```bash
python benchmark.py programs/qwen3-asr-0.6b
```

```bash
python benchmark.py programs/moss-transcribe-diarize
```

Each run transcribes 448 English, Chinese and mixed clips of 2 to 78 seconds three times, one request at a time, and prints a table to paste into the pull request. The time runs from samples in host memory to the last token. Close other programs that use the GPU first.

### Windows

The Windows programs have been compiled but not yet run on a GPU. Install the latest [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), then use the commands above in PowerShell with these changes:

```powershell
uv venv --python 3.12; .venv\Scripts\activate
```

```powershell
hf download XXXXRT/executorch-asr-cuda --include "windows/*" --local-dir programs
```

```powershell
python benchmark.py programs/windows/qwen3-asr-0.6b
```

## Export the programs

The downloaded programs hold code for several architectures, all tuned by timing kernels on an H100. An export on your own GPU times them there, so comparing both shows how much that matters. It takes about ten minutes, runs on Linux only and also needs `g++` and a CUDA toolkit (12.8 was used here):

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/qwen3-asr-0.6b
```

```bash
python benchmark.py exported/qwen3-asr-0.6b
```

To export for a card that is not in the machine, add its architecture: `86` for RTX 30, `89` for RTX 40 or `120` for RTX 50. The kernels are then timed on the GPU that is there.

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/rtx30 --architecture 86
```

With `--windows` the programs are compiled for Windows. That needs the MinGW cross compiler (`g++-mingw-w64-x86-64-posix` and `mingw-w64-tools` on Ubuntu) and, in the folder that `WINDOWS_CUDA_HOME` names, the Windows files of the CUDA 13.2 runtime. The [ExecuTorch guide](https://github.com/pytorch/executorch/blob/v1.6.0/docs/source/using-executorch-cpp.md#cuda-on-windows) shows how to get both.
