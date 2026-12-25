# Speech recognition with ExecuTorch on NVIDIA GPUs

An experiment: Qwen3-ASR 0.6B and MOSS-Transcribe-Diarize, each with its DFlash draft, quantized and compiled to ExecuTorch programs that run without SGLang. So far they have only been timed on one H200, so numbers from other GPUs are what this example is for.

The scripts need their own environment, because ExecuTorch 1.6 pins another PyTorch than `sglang-omni` does.

## Time it on your GPU

You need x86-64 Linux, an NVIDIA driver of version 580 or newer and an RTX 40, RTX 50, H100 or H200. For an RTX 30 or another GPU, [export the programs](#export-the-programs) instead of downloading them.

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
hf download XXXXRT/executorch-asr-cuda --local-dir programs
```

```bash
python benchmark.py programs/qwen3-asr-0.6b
```

```bash
python benchmark.py programs/moss-transcribe-diarize
```

Each run transcribes 448 English, Chinese and mixed clips of 2 to 78 seconds three times, one request at a time, and prints a table to paste into the pull request. The time runs from samples in host memory to the last token. Close other programs that use the GPU first.

## Export the programs

The downloaded programs hold code for three architectures, all tuned by timing kernels on an H200. An export on your own GPU times them there, so comparing both shows how much that matters. It takes about ten minutes and also needs `g++` and a CUDA toolkit (12.8 was used here):

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/qwen3-asr-0.6b
```

```bash
python benchmark.py exported/qwen3-asr-0.6b
```

To export for a card that is not in the machine, add its architecture: `86` for RTX 30, `89` for RTX 40 or `120` for RTX 50. The kernels are then timed on the GPU that is there. The RTX 30 export has not been tried yet.

```bash
CUDA_HOME=/usr/local/cuda python export.py qwen3-asr-0.6b exported/rtx30 --architecture 86
```
