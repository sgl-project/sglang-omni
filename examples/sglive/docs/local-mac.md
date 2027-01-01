# Run SGLive on a Mac with local models

On an Apple M5 Max with 36 GB, speech recognition and the router work locally. Screen tasks do not: none of the local vision models we tried is good enough to operate the desktop.

| Setup | Memory | Result |
|---|---|---|
| ASR and router local, no vision model ([`local-mac.yaml`](../local-mac.yaml)) | about 8 GB | Opens apps, presses keys and takes dictation. A request that needs the screen ends with an error and touches nothing. |
| ASR and router local, vision model on another server | about 8 GB | The setup to use for screen tasks. This recipe did not measure it. Screenshots leave the Mac. |
| Everything local with `qwen2.5vl:7b` | about 15 GB | Fits, but do not use it on a real desktop. It finished 0 of 100 simulated tasks and often types the same text again and again. |
| Everything local with `qwen3-vl:30b` | 22 GB for the vision model alone | Does not fit in 36 GB next to the router. Alone it finished 4 of 7 simulated tasks, with 8 s to the first action, and the Mac swapped heavily. We did not test a Mac with more memory. |

## Start the models

Speech recognition uses the native MLX server from this repository. The build needs [uv](https://docs.astral.sh/uv/) and downloads the MLX source. From the repository root:

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime
uvx --from huggingface_hub hf download mlx-community/Qwen3-ASR-0.6B-4bit --local-dir ~/models/Qwen3-ASR-0.6B-4bit
~/omni-runtime/bin/qwen3_asr_server --model-path ~/models/Qwen3-ASR-0.6B-4bit \
  --model-name Qwen3-ASR-0.6B-4bit --host 127.0.0.1 --port 28902
```

Keep `Qwen3-ASR` in the model name. The gateway sends `--vocabulary` only to a recognizer whose name contains it.

The router runs in [Ollama](https://ollama.com):

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

## Start the gateway

Install the packages and grant the permissions listed in [Desktop setup](../README.md#desktop-setup). Then run this from `examples/sglive`:

```bash
python -m gateway --config local-mac.yaml
```

Try "打开文本编辑", "Press Enter." or "Save this document please." For longer text, say "Start dictation", speak, then say "Stop dictation".

## Add a vision model

Set `vision_model` in the file, and `vision_base_url` if the model is on another server. Then remove `speculate: false`.

- The gateway asks every model for coordinates from 0 to 1000, except `claude-*`, `deepseek*` and `kimi-k3*`, which give pixels. Qwen3-VL uses 0 to 1000. Qwen2.5-VL uses pixels, and no setting changes what the gateway asks for.
- `qwen3-vl:30b` in Ollama 0.40.25 keeps thinking with `vision_reasoning: none`. A one-word reply took 143 tokens, and some steps used all 6096 tokens without an action.
- If the router and the vision model do not fit in memory together, Ollama unloads one to load the other.

## Measurements

Measured on 23 December 2026 at commit `2199458ead`, on an Apple M5 Max with 36 GB and Ollama 0.40.25. Other work was running on the Mac, so the times are noisy. No test used the real desktop or a microphone.

**Speech recognition.** The input was 30 short sentences from macOS `say`, 0.7 to 4.1 s long. The text was right for 15 of 15 Chinese and 14 of 15 English sentences ("SGLang docs" became "SGLang Dogs"). A request took 44 ms at p50 and 61 ms at p90 over 90 requests on a warm server. The server was a build from 27 November. Synthetic speech is easier than a person at a microphone.

**Router.** `python tests/route_run.py macos browser` gave the same result in three runs: 16 of 29 cases right, 6 of 15 for the desktop and 10 of 14 for the browser. A request took 216 ms at p50 and 241 ms at p90, without the first cold one at 2.6 s. Plain commands such as "Launch Calculator." pass. The common mistakes are:

- Plain sentences to dictate, such as "明天见", go to the vision model instead of being typed. Use dictation mode.
- A request with two parts loses the second one. "Open Safari and search for SGLang docs." only opens Safari.
- "Thanks, that looks great." starts a screen task instead of being ignored.

`qwen3:30b-a3b-instruct-2507-q4_K_M` was not better, with 15 of 29, and needs 21 GB.

**Screen tasks.** Ten tasks ran on a simulated Mac desktop, such as saving a note, changing a setting and moving a slider.

| Model | Coordinates | Tasks right | First action, p50 and p90 | One model request, p50 and p90 | Drag ends on target |
|---|---|---|---|---|---|
| `qwen2.5vl:7b` | 0 to 1000, as the gateway asks | 0/100 | 1.5 s, 2.1 s | 0.6 s, 1.8 s | 0/184 |
| `qwen2.5vl:7b` | pixels, with a test patch | 0/100 | 1.5 s, 2.0 s | 0.6 s, 1.7 s | 100/230 |
| `qwen3-vl:30b` | 0 to 1000 | 4/7 | 8.4 s, 19.0 s | 6.2 s, 25.0 s | 6/6 |

Runs stopped after 12 steps. Pixel coordinates help `qwen2.5vl:7b` point, but its tasks still fail: it repeats finished actions, writes commands the gateway cannot read, and does not notice that a task is done. We stopped the `qwen3-vl:30b` run after one try at seven of the ten tasks because of the swapping, so 4/7 is only a rough figure. Two of its three failures ran into the 120 s limit.

**The whole chain.** Recorded speech went through the gateway with all three models loaded and a headless browser. `form_confirm` and `wiki` from `tests/voice_run.py` ran three times each with `qwen2.5vl:7b`. All six failed at the vision model. The first action of `form_confirm` came 0.9 to 1.0 s after the end of speech.
