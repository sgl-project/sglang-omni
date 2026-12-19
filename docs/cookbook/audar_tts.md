# Audar-TTS-V1 Turbo

[Audar-TTS-V1-Turbo](https://huggingface.co/audarai/Audar-TTS-V1-Turbo) (AudarAI,
AudarAI Community License v1.0) is an Arabic-first bilingual zero-shot
text-to-speech model. It casts synthesis as next-token prediction: a decoder-only
backbone emits discrete audar-codec acoustic tokens, and a neural codec decodes
them to 24 kHz audio. The weights ship as GGUF, so the backbone runs on
`llama.cpp`.

| Component | Spec |
|---|---|
| Backbone | Qwen2.5-1.5B-class decoder-only transformer, 1.64B parameters |
| Codec | audar-codec, a NeuCodec fine-tuned for Arabic, 50 Hz single codebook of 65,536 codes |
| Vocabulary | 217,225 (text + speech codes + control tokens) |
| Context length | 32,768 tokens |
| Weights | GGUF Q4_K_M, Q5_K_M, Q8_0 |
| Output | 24 kHz |
| Languages | Arabic (MSA and dialects) and English |

Install the optional GGUF and codec dependencies, then start the server with the
explicit config because the Hugging Face repo contains GGUF weights and no
Transformers `config.json`:

```bash
pip install -e '.[audar-tts]'

sgl-omni serve --config examples/configs/audar_tts_turbo.yaml \
  --allowed-local-media-path /path/to/references
```

Send one 5-15 second reference clip and its transcript:

```bash
curl http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "audarai/Audar-TTS-V1-Turbo",
    "input": "مرحبا، أهلا وسهلا بكم.",
    "ref_audio": "file:///path/to/references/voice.wav",
    "ref_text": "النص المطابق للمقطع المرجعي.",
    "response_format": "wav"
  }' \
  --output audar.wav
```

The backend infers the output language from `input`; the optional API `language`
field is accepted as metadata but is not consumed by this model. Eight inline
expression tags shape delivery: `[laughs]`, `[whispers]`, `[excited]`,
`[curious]`, `[sighs]`, `[exhales]`, `[mischievously]` and `[sarcastic]`.

## Ascend NPU

Follow the [NPU installation guide](../other_platforms/installation_npu.md) for the Ascend runtime, then build a CANN wheel of `llama-cpp-python`: the `audar-tts` extra installs the CPU wheel, which leaves the GGUF backbone on the host.

llama-cpp-python 0.3.34 and 0.3.38 name the CANN target `ggml-can` in their backend install list, so `libggml-cann.so` is not packaged and `import llama_cpp` fails after a successful build; add `llama_cpp_python_install_target(ggml-cann)` to the top-level `CMakeLists.txt` before building.

```bash
pip download --no-deps -d /tmp/llama-cpp-python llama-cpp-python==0.3.34
tar xzf /tmp/llama-cpp-python/llama_cpp_python-0.3.34.tar.gz -C /tmp/llama-cpp-python
# add llama_cpp_python_install_target(ggml-cann) to CMakeLists.txt
cd /tmp/llama-cpp-python/llama_cpp_python-0.3.34
CMAKE_ARGS="-DGGML_CANN=on -DSOC_TYPE=Ascend910 -DUSE_ACL_GRAPH=ON" \
  pip install --no-deps .
pip install --no-deps neucodec==0.0.6 torchao==0.13.0 torchtune \
  vector-quantize-pytorch==1.17.8 local-attention hyper-connections \
  omegaconf einx frozendict
```

`SOC_TYPE` is required because the CANN backend probes the SoC with `npu-smi`, which a container does not provide. `neuphonic/neucodec` is gated on Hugging Face, so accept its terms and export `HF_TOKEN` before the first start.

### Start the server

```bash
sgl-omni serve --config examples/configs/audar_tts_turbo_npu.yaml \
  --allowed-local-media-path /path/to/references --host 0.0.0.0 --port 8000
```

The configuration offloads the GGUF backbone to llama.cpp's CANN backend with the Q8_0 weights that backend covers, and keeps NeuCodec on the device. The default `audar_tts_turbo.yaml` stays on the Q4_K_M weights, which the CANN backend does not cover, so it leaves the backbone on the host CPU.

Validated on Ascend 910B / CANN 9.1.0 / torch 2.10 / torch_npu 2.10.0.post6 / SGLang 0.5.23.
