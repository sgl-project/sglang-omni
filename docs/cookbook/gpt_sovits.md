# GPT-SoVITS

GPT-SoVITS clones a voice from one 3 to 10 second reference clip and its transcript, and speaks Chinese, English or mixed text through `/v1/audio/speech`. Two SoVITS families are served: v2, v2Pro and v2ProPlus decode with a VITS generator at 32 kHz, and V5 (v5dev and v5turbo) generates mels with a flow-matching model and turns them into 48 kHz audio with a vocoder. The pipeline has three stages on one GPU: `preprocessing` runs the text frontend, the Chinese BERT and the reference encoders (HuBERT, SoVITS quantizer, and speaker verification for v2Pro and v2ProPlus); `tts_engine` generates semantic tokens on SGLang; `vocoder` decodes them with the SoVITS model of the converted checkpoint.

## Install

To serve a [published checkpoint](#serve), install the `gpt-sovits` extra.

```bash
pip install -e ".[gpt-sovits]"
```

Converting an original release yourself also requires the `gpt-sovits-convert` extra and the NLTK English tagger data.

```bash
pip install -e ".[gpt-sovits,gpt-sovits-convert]"
python -m nltk.downloader averaged_perceptron_tagger_eng
```

For Intel GPUs, follow the [GPT-SoVITS XPU recipe](../other_platforms/installation_xpu.md#gpt-sovits-voice-cloning-tts-single-xpu).

## Convert a release

Serving reads one directory of safetensors and JSON. Convert the original release once:

```bash
python -m sglang_omni.models.gpt_sovits.convert \
  --gpt-sovits-directory /path/to/GPT-SoVITS/GPT_SoVITS \
  --text-to-semantic-checkpoint /path/to/GPT-SoVITS/GPT_SoVITS/pretrained_models/s1v3.ckpt \
  --sovits-checkpoint /path/to/GPT-SoVITS/GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth \
  --sovits-version v2ProPlus \
  --g2pw-directory /path/to/g2pw-chinese \
  --output-directory /path/to/gpt-sovits-v2ProPlus
```

V5 uses the same text-to-semantic checkpoint and takes its SoVITS checkpoint and the 48 kHz vocoder from `gsv-v5-pretrained/` of the `lj1995/GPT-SoVITS` Hugging Face repository:

```bash
python -m sglang_omni.models.gpt_sovits.convert \
  --gpt-sovits-directory /path/to/GPT-SoVITS/GPT_SoVITS \
  --text-to-semantic-checkpoint /path/to/GPT-SoVITS/GPT_SoVITS/pretrained_models/s1v3.ckpt \
  --sovits-checkpoint /path/to/gsv-v5-pretrained/s2Gv5dev.pth \
  --sovits-version v5dev \
  --vocoder-checkpoint /path/to/gsv-v5-pretrained/vocoder.pth \
  --g2pw-directory /path/to/g2pw-chinese \
  --output-directory /path/to/gpt-sovits-v5dev
```

Use `s2Gv5turbo.pth` with `--sovits-version v5turbo` for the 4-step variant. `--vocoder-checkpoint` is required for v5dev and v5turbo and rejected for the v2 family. The two V5 variants share one architecture, so the converter recognizes the two released files and refuses one passed under the other variant's name; it also refuses a checkpoint holding tensors a V5 model does not have, and V5 LoRA fine-tunes.

`--pretrained-directory` defaults to `<gpt-sovits-directory>/pretrained_models` and must hold `chinese-roberta-wwm-ext-large/`, `chinese-hubert-base/` and, for v2Pro and v2ProPlus, `sv/pretrained_eres2netv2w24s4ep4.ckpt`. `--g2pw-directory` is the PyTorch G2PW directory (`config.json`, `pytorch_model.bin`, `tokenizer.json` and the character tables). The command checks that every file the pipeline loads is present, that every JSON file parses and every safetensors file loads, and writes a `README.md` with the source checksums and the license of each part.

A V5 directory holds `vocoder/` and no `speaker_verification/`: V5 takes the speaker's timbre from the reference spectrogram alone.

## Licenses

| Part | Files | Source | License |
| --- | --- | --- | --- |
| GPT-SoVITS text-to-semantic model, SoVITS model, frontend tables | `config.json`, `model.safetensors`, `sovits/`, `frontend/chinese_*.json`, `frontend/english_names.json` | RVC-Boss/GPT-SoVITS | MIT |
| SoVITS V5 model (v5dev, v5turbo) | `sovits/` | RVC-Boss/GPT-SoVITS, weights from `lj1995/GPT-SoVITS` `gsv-v5-pretrained/` | MIT |
| SoVITS V5 48 kHz vocoder | `vocoder/` | RVC-Boss/GPT-SoVITS, weights from `lj1995/GPT-SoVITS` `gsv-v5-pretrained/` | MIT |
| chinese-roberta-wwm-ext-large | `bert/` | hfl/chinese-roberta-wwm-ext-large | Apache-2.0 |
| chinese-hubert-base | `hubert/` | [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) | MIT |
| ERes2NetV2 speaker verification (v2Pro, v2ProPlus) | `speaker_verification/` | 3D-Speaker | Apache-2.0 |
| G2PW polyphone model | `g2pw/` | g2pW | Apache-2.0 |
| CMU Pronouncing Dictionary | `frontend/english_cmudict.json` | CMUdict, through GPT-SoVITS | BSD-style |
| g2p_en homographs and out-of-vocabulary predictor | `frontend/english_homographs.json`, `frontend/english_phoneme_predictor.safetensors` | g2p_en | Apache-2.0 |
| wordsegment word counts | `frontend/english_word_unigrams.txt`, `frontend/english_word_bigrams.txt` | wordsegment | Apache-2.0 |
| NLTK averaged perceptron tagger | `frontend/english_part_of_speech_tagger.json` | [nltk_data averaged_perceptron_tagger_eng](https://github.com/nltk/nltk_data/blob/gh-pages/packages/taggers/averaged_perceptron_tagger_eng.xml) | MIT |

## Serve

Use one of the following Hugging Face entries as the model path. The first launch downloads the version-specific SoVITS weights and the six shared components listed in the entry.

| Entry | Output | Version-specific dependency |
| --- | --- | --- |
| [XXXXRT/GPT-SoVITS-v2Pro](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) | 32 kHz | ERes2NetV2 |
| [XXXXRT/GPT-SoVITS-v2ProPlus](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) | 32 kHz | ERes2NetV2 |
| [XXXXRT/GPT-SoVITS-v5turbo](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) | 48 kHz | V5 vocoder |
| [XXXXRT/GPT-SoVITS-v5dev](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) | 48 kHz | V5 vocoder |

```bash
sgl-omni serve --model-path XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

The entry's [config.json](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus/blob/main/config.json) maps each `gpt_sovits_components` key to `owner/repo@<40-character commit SHA>`. The five common keys are `text_to_semantic`, `bert`, `hubert`, `g2pw` and `frontend`. V2 Pro and V2 ProPlus add `speaker_verification`. V5 adds `vocoder`. The loader links the text-to-semantic configuration and weights at the root and the other snapshots under their component names. The three stages share this view without copying model files or modifying the Hub cache. The filesystem must support symbolic links.

Append `@<revision>` to the entry ID to pin the entire pipeline. A complete local conversion or a complete Hub repository also works directly, with no component manifest. To serve a local conversion, run `sgl-omni serve --model-path /path/to/gpt-sovits-v2ProPlus --port 8000`.

On NVIDIA GPUs the server uses the built-in readiness check to run a short request with a synthetic three-second reference tone. This initializes the reference encoder, AR decoder and vocoder without customer audio. The request stops after eight semantic tokens, so V2 also compiles the kernels for clips that are too short for its CUDA graphs. Use `--skip-server-warmup` to serve immediately after model setup and pay the first-use cost on the first request.

## Request

Every request needs one reference clip and its transcript; V5 has no transcript-free mode either:

```bash
curl -fS -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "今天天气很好, we are going to the park.",
    "ref_audio": "/path/to/reference.wav",
    "ref_text": "这是参考音频的文字内容。"
  }' \
  --output output.wav
```

The response is 32 kHz audio for v2, v2Pro and v2ProPlus and 48 kHz audio for v5dev and v5turbo; the `sample_rate` request field resamples it.

| Field | Default | Meaning |
| --- | --- | --- |
| `language` | `Chinese` | Language of `input`: `Chinese` reads English spans as English and the rest as Chinese; `English` reads everything as English; `Auto` is the same as `Chinese`. Other languages are rejected with HTTP 400. The speech API has no transcript language, so `ref_text` is always read in the `Chinese` mode, which reads an English transcript as English. |
| `top_k`, `top_p`, `temperature`, `repetition_penalty` | 15, 1.0, 1.0, 1.35 | Semantic token sampling, with the defaults of the original inference code. |
| `seed` | unset | Seeds semantic sampling and SoVITS noise. Different batch shapes or changes to sentence splitting can change the generated tokens even with the same seed. |
| `max_new_tokens` | 90,000 | Shared output budget of 1 to 90,000 semantic tokens (25 per second at speed 1). The default per-row limit is 768 with sentence splitting enabled and 1,500 with splitting disabled. |
| `stage_params.preprocessing.split_sentences` | `true` | Set to `false` to synthesize the entire input as one segment. |
| `speed` | 1.0 | Speaking rate, applied by SoVITS. |
| `stage_params.vocoder.noise_scale` | 0.5 | v2 family only: SoVITS prior noise; 0 decodes deterministically. V5 checkpoints reject it with HTTP 400. |
| `stage_params.vocoder.sample_steps` | 16 for v5dev with NVIDIA float16 graphs and on the [native Apple Silicon server](#apple-silicon), 32 for other v5dev configurations, 4 for v5turbo | V5 accepts 1 to 128 Euler steps. More steps take longer. The v2 family rejects this option with HTTP 400. |
| `stage_params.vocoder.cfg_rate` | 1.3 for v5dev, 0 for v5turbo | V5 only: classifier-free guidance strength, from 0; 0 runs no unguided pass. v2-family checkpoints reject it with HTTP 400. |

Every number must be finite: NaN or an infinity is rejected with HTTP 400, as is a value outside its range. For example, a v5dev request with 16 steps and no guidance adds `"stage_params": {"vocoder": {"sample_steps": 16, "cfg_rate": 0}}`.

### Stream and play PCM16

For a GPT-SoVITS binary stream, `"stream": true` defaults to headerless mono signed 16-bit little-endian PCM. Specify `"response_format": "wav"` for a streaming WAV with unknown-length fields. Without streaming, the default remains an ordinary WAV with its exact length. This example plays a V2 Pro or ProPlus response at its native 32 kHz. For V5, use `-ar 48000`.

```bash
curl --fail --silent --show-error --no-buffer http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "我们从海边出发，沿着小路穿过村庄。远处的山顶还留着一点积雪。河边的树已经长出新叶。过了桥就能看见车站。下一班车快要到了。",
    "ref_audio": "/path/to/reference.wav",
    "ref_text": "这是参考音频的文字内容。",
    "stream": true,
    "stream_format": "audio",
    "response_format": "pcm"
  }' | ffplay -nodisp -autoexit -f s16le -ar 32000 -i pipe:0
```

Read `X-Sample-Rate`, `X-Channels` and `X-Bit-Depth` before playback. HTTP reads can end in the middle of a sample. Keep any trailing byte for the next read. After receiving the complete binary body, query `GET /v1/audio/speech/{id}` using the `X-SGLang-Omni-Speech-Id` header to check `finish_reason` and usage. A truncated connection is not proof of completion. Clients that need in-band completion or errors can send `"stream_format": "sse"` with `"response_format": "pcm"`. Concatenate the Base64-decoded `speech.audio.delta` payloads in order and check `speech.audio.done`.

On the default single-process NVIDIA pipeline, up to four sentences start AR together. For longer documents one frontend worker prepares the first sentence and yields to other requests. Once the vocoder publishes its audio, the worker resumes the rest of the document with the same reference and the original sentence indexes. The remaining sentences use parallel AR rows and independent SoVITS batches. The stream delivers the retained samples once in text order. A single sentence or a request with splitting disabled waits for that whole sentence. Streaming and ordinary WAV can use different batch shapes, so seeded runs can differ slightly in samples or duration.

The reference encoder appends 10 ms of silence (160 samples at 16 kHz) only to the HuBERT input. The reference spectrogram, speaker embedding and V5 mel features use the supplied clip without that padding.

For both streaming and complete audio, the vocoder shortens excess silence only at the start of the document. It keeps about 50 ms before the first active frame of the first synthesized sentence. A short lead-in or an entirely silent first sentence is left intact. The detector checks 10 ms frames at the native sample rate, before any requested resampling. A quiet onset or brief peak can stop trimming early. Pauses between sentences, subsequent chunks and the ending are preserved.

Token usage counts the semantic tokens generated before trimming. For playback duration, use the returned sample count and sample rate. At normal speed the audio can be shorter than 40 ms times the completion token count.

### Parallel sentence synthesis

By default the server accepts up to 10,000 input characters per request and splits the input on sentence-ending punctuation and line breaks. Both autoregressive generation and SoVITS decoding run in parallel across sentences. No extra request fields are needed. The default scheduler shares up to 32 active AR rows across requests. Longer documents use successive batches and return one audio response. Allow sufficient client timeout and memory for the complete recording.

To keep a short text in one context, include this override alongside the reference clip and transcript. With splitting disabled the prepared text must fit in 510 characters. The combined prompt and generation budget must also fit the AR context.

```json
{
  "input": "清晨的阳光照了进来。楼下的小店开门了。街边有人在排队。我背上书包出发了。",
  "stage_params": {"preprocessing": {"split_sentences": false}}
}
```

A line break forces a new segment. Within a line the splitter prefers whole sentences. Each Chinese character or digit counts as one unit and each English word as 1.5 units. Fragments shorter than six units can merge with a neighbor if the result fits within 48 units and the segment length limit. For sentences over 48 units the splitter prefers the comma or semicolon nearest the midpoint that leaves at least six units on each side. If there is no suitable pause and the text exceeds 96 units, it splits near the middle between words or Chinese characters. The splitter also breaks up segments over 508 characters to leave room for punctuation added by the frontend. It repeats these steps as needed.

The splitter keeps decimal points, numeric grouping commas, paired quotations and common English titles such as `Dr.` together. The rules are heuristic. Sentence boundaries reset the model's context and can change pacing and pronunciation. The reference clip and transcript are encoded once per request. A supplied seed advances by one per segment, wrapping at 2⁶³.

The frontend batches Chinese pronunciation queries and BERT spans while preserving each span's context. It consults the pinyin dictionary for the whole phrase when a character needs a lookup. Within a batch it reuses syllable conversions and third-tone dictionary entries. Repeated clauses share the resulting phones only when both the text and every predicted reading match. It groups unusually uneven inputs by length to limit padding, then restores their order. Each sentence occupies an independent text-to-semantic row. SoVITS decodes sentences in batches with separate valid lengths. Only the cropped waveforms are joined, in input order, with no added silence. V5 also keeps each sentence's rolling mel context separate. On the default single-process NVIDIA pipeline, up to eight waiting requests share the pronunciation and BERT batches, for their texts and for the transcripts of new voices. Complete recordings and streams are batched separately. A stream of more than four sentences, and the requests that wait behind it, are encoded one at a time so that its first sentence is not held up. A resumed document also runs alone.

On NVIDIA GPUs the frontend finishes its CUDA stream before handing tensors to the AR engine. For a complete recording, the vocoder waits for all AR rows, applies the output budget in text order and groups the remaining sentences by semantic length to reduce padding. Each sentence keeps its own seed and position in the final audio. For PCM or WAV at the native sample rate, SoVITS applies the requested speed and the GPU converts each finished waveform to PCM16 before the host transfer. Large immutable PCM buffers travel alongside their MessagePack metadata in one multipart ZeroMQ message. Streaming clients receive each sample once without re-quantization. A requested resample keeps floating-point samples until the streaming resampler runs. The document limit applies in text order at the vocoder.

The NVIDIA vocoder starts with the oldest ready request without waiting for new arrivals. It fills the batch from the next two batches of compatible requests in the queue, choosing the sentences closest in length to reduce padding. In a single process, the text-to-semantic engine pauses while three full vocoder batches wait, it has free AR slots and none of its requests is streaming. It resumes when the vocoder takes a batch or a streaming request arrives. Requests with cached references can share a decode across voices when their speed, decoder settings and effective V5 prompt lengths agree and all the sentences fit. Each sentence carries its own reference, transcript, conditioning and generator through length sorting. V2 uses fixed-size timbre vectors. V5 aligns each voice's features and reference mel independently, keeping at most the last 500 common frames. The scheduler returns each group as soon as it finishes. A document that needs more waveform batches goes to the back of the queue after each batch so other ready requests get a turn. Each request retains its own output budget and finish reason. The V2 models cache up to 1 MiB of projected voice conditioning on the GPU. V5 caches up to 32 MiB. Setting `--preprocessing.factory.reference_cache false` disables this reuse and cross-request decoding while keeping sentence batching within a request.

- The output budget applies in input order. The server discards any excess tokens before SoVITS decoding and returns HTTP 200 with `X-Finish-Reason: length` if a sentence or document reaches its limit. An individual sentence can be cut while later sentences still play. At speed 1 the defaults allow 60 minutes per request and 30.72 seconds per row in split mode, even for a single sentence. Disabling splitting allows up to 60 seconds for the one row. Changing speed affects playback duration only.
- A row that immediately draws EOS contributes no audio. When every row is empty, a non-streaming request returns HTTP 200 with `X-Finish-Reason: stop` and a header-only WAV or an empty body for `pcm` and `flac`. A stream without any audio reports an error before sending audio headers.
- The HTTP limit counts all 10,000 Unicode code points in `input`, including punctuation, spaces and line breaks. Each prepared segment must fit in 510 characters. A single unbreakable word or number can exceed that limit. Normalized Chinese and the reference transcript must fit the frontend limits, including 512 Chinese BERT positions with special tokens. Invalid inputs return HTTP 400.

## Precision

Each stage takes a `dtype`. The following precision settings apply by default.

- Preprocessing: float16 for the BERT, HuBERT and speaker verification encoders (HuBERT codes matched float32 on 3962 of 3986 frames, against 3779 in bfloat16).
- Text-to-semantic engine: float16. Greedy decoding gave the float32 engine's tokens on 10 of 11 cases in float16 and on 2 of 11 in bfloat16.
- Vocoder, v2 family: a float16 SoVITS waveform generator (52 dB waveform SNR against float32, 35 dB in bfloat16) with the rest of SoVITS in float32.
- For V5, the flow model defaults to float16. The content encoders, mel projection and first waveform upsampling stage use float32. With float16 selected on NVIDIA GPUs of compute capability 8.0 or later, subsequent waveform stages and the output convolution use float16 in channels-last layout. Other configurations keep the waveform generator in float32. With the CuTe DSL kernels described below, the whole V5 waveform generator uses float16.

The stages leave PyTorch's TF32 settings as they are, so on GPUs with TF32 the float32 parts may run their convolutions in TF32. Override a stage from the command line, for example:

```bash
sgl-omni serve --model-path /path/to/gpt-sovits-v2ProPlus \
  --tts_engine.factory.dtype float32 \
  --vocoder.factory.dtype float32
```

## AR context and sentence batches

| Server option | Default | Effect |
| --- | --- | --- |
| `--tts_engine.factory.context_length` | 1536 | Maximum prompt plus output positions per AR row when sentence splitting is enabled, including inputs that produce just one row. |
| `--tts_engine.factory.unsplit_context_length` | 3072 | Maximum prompt plus output positions when the request explicitly disables splitting. Both context limits must fit the checkpoint's position table. |
| `--tts_engine.factory.max_sentence_tokens` | 768 | Generation cap per AR row in split mode, from 1 to 1,500. A smaller request budget still applies. |
| `--tts_engine.factory.max_running_requests` | 32 | Maximum active AR rows shared across requests. Further sentences wait for a free row. |
| `--tts_engine.engine.max_prefill_tokens` | 40,960 on NVIDIA GPUs | Total prompt token budget across all rows in one AR prefill batch. The per-row context and shared KV cache limits still apply. |
| `--vocoder.factory.max_batch_size` | Model dependent | Maximum independent sentence rows per SoVITS decode. NVIDIA defaults to 16 for v2Pro and v2ProPlus and 8 for v5turbo and v5dev. Other models and platforms default to 4. An explicit positive integer overrides this choice. |

Each prompt includes the reference transcript phones, target phones and reference semantic tokens. The server checks the full row output budget at admission. With the default budgets this leaves 768 prompt positions in split mode and 1,572 with splitting disabled. A request with any oversized row returns HTTP 400. For longer prompts, reduce the requested generation budget or increase the relevant context at startup. To apply a common limit, set both context options to the same value.

Both modes share one KV cache. Automatic sizing takes the larger of a full split batch and one unsplit row, adds CUDA graph padding and caps the result at 131,072 positions. With the default contexts, FP16 KV storage is about 2.25 GiB for 32 active rows, 4.5 GiB for 64 and 6 GiB for 128. The limit applies to positions in use at the same time. Completed rows release their slots, so a document can generate more tokens than the pool holds.

On NVIDIA GPUs, GPT-SoVITS defaults to `--mem-fraction-static 0.60` for the AR engine. This leaves room for the frontend and vocoder while avoiding the generic full-prefill memory estimate that prevents startup on 16 GiB cards. The token cap still limits the actual KV allocation.

Set `--tts_engine.engine.max_total_tokens` to override the pool size in positions or `--tts_engine.engine.kv_cache_bytes` to specify a memory budget. Choose only one. A smaller pool can limit active rows or force the scheduler to rerun prefill for some requests. The context limit and the document's `max_new_tokens` still apply independently.

To increase the split context and use four independent vocoder rows, start the service with these settings.

```bash
sgl-omni serve --model-path /path/to/gpt-sovits-v2ProPlus \
  --tts_engine.factory.context_length 4096 \
  --tts_engine.factory.max_sentence_tokens 1500 \
  --vocoder.factory.max_batch_size 4
```

On NVIDIA GPUs with compute capability 8.0 or later, the default single-worker float16 frontend replays the G2PW and Chinese BERT encoders for batches of up to eight contexts of at most 64 tokens each. The attention mask keeps every context separate. For V2 Pro and ProPlus the frontend also replays the ERes2NetV2 speaker encoder for references of up to 448, 512, 640, 768 or 1,000 filter-bank frames of 10 ms, and masks the padding before each time convolution. HuBERT's transformer and the semantic codec replay for one clip or for eight, at up to 256, 352 or 512 frames of 20 ms. HuBERT's convolutions run on each clip at its own length, and an attention mask hides the padding from the transformer. Eight waiting requests with eight different new clips share one replay. Smaller groups encode their clips one at a time, because the first of them then reaches the decoder sooner. Longer contexts or references, larger batches and multiple frontend workers use the regular encoder calls. This capacity does not change the text splitting rules.

With NVIDIA float16 model graphs, the default Triton attention backend and a standard float16 NHD KV cache with one token per slot, the text-to-semantic engine replays prefill for 1, 2, 4, 6, 8 or 12 rows of at most 384 tokens each, counting phones and reference semantic tokens together. The engine chooses a 320- or 384-token graph. Larger prompts use packed rows. In both cases the kernel writes only valid tokens to the cache and applies the attention mask within each tile. Each row attends to all of its own phones and to semantic tokens up to the query position.

With at least 32 AR slots and a backlog of at least eight sentences from the current document, the scheduler keeps decoding until at least eight slots are free before refilling. A different queued request or a shorter queue ends this hold. On CUDA with asynchronous decode, the scheduler also groups refills for a backlog of independent requests. With at least 32 AR slots, one to five of them free and at least six requests queued, it waits for six free slots if the first six queued requests are complete-WAV requests. A streaming request among them, a shorter queue or a split document in progress ends this hold. On the general prefill path, rows can use batched attention if the padded boolean mask fits in 9 MiB and its area is at most three times the sum of the per-row attention areas.

Decode graph warmup compiles residual addition and LayerNorm together. Decode also applies ReLU in the feed-forward up projection. Graph capture and compilation add startup work and rounding can change the sampled tokens even with a fixed seed. The compiled sampler uses a fused Triton draw for batches with the standard 1,025-token vocabulary, `top_p=1` and `top_k` up to 16. It keeps ties at the cutoff, checks the penalized EOS and uses each row's original token ids and position for seeded sampling. Other parameter combinations use the general sampler.

On the default NVIDIA float16 Triton backend with one token per KV slot, the runner stacks the scheduler's row indices, tokens, lengths and slots directly into one fixed graph input. One graph runs the 24 decoder layers and the top-k draw together. Up to 64 rows, each residual normalization feeds the next projection directly, including the next layer's QKV projection. One to four rows use FP16 matrix-vector products with FP32 accumulation. Each attention head writes its current KV pair to its own slot, synchronizes within the block and reads the sequence from the request table. At 64 or more graph rows a block shares the index loads between two adjacent heads. Each head still attends to the entire sequence and computes its own softmax. Padded rows do not write KV or sampling state. Nucleus sampling, larger top-k requests and deterministic attention use the standard SGLang decode path.

On NVIDIA GPUs with compute capability 8.0 or later, CuTe DSL kernels replace the Triton decode kernels for up to 128 rows. Each layer runs as two launches, attention and feed-forward, that include their residual additions and normalizations. From compute capability 9.0 on, each launch starts while the previous one finishes. On the A100 and the RTX 30 and 40 series, which cannot do that, each launch loads the start of the next one's weights into the L2 cache instead. There, and from about 32 rows on everywhere, attention reads the KV cache straight to registers instead of shared memory. The sampler is one more launch. A CUDA graph covers a whole burst of steps. Batches of four or more rows take 12 steps per host round and smaller ones take six. The Triton kernels take six steps from 12 rows on and three below that. With these kernels a prefill is also two launches. One kernel reads the new rows from pinned host memory and writes their sampling state and KV slots, and one graph runs from the phones and BERT features to the first drawn token. Requests that resume after a retraction, prompts over 384 tokens and batches over 12 rows use packed rows instead.

The standard Triton path can also replay decode metadata preparation for NVIDIA float16 decode graphs. Set `SGLANG_ENABLE_METADATA_GLUE_GRAPH=0` to disable only that replay. Setting `--tts_engine.factory.cuda_graph false` disables the AR model graphs and keeps the standard prefill and decode operations. The frontend and vocoder manage their own graphs independently.

For V2 Pro and ProPlus with NVIDIA float16 waveform graphs at speed 1, the float32 prior encoder and inverse flow replay at 1, 4, 8 or 16 rows with 192, 320, 448 or 544 frames. The smallest frame bucket accepts up to 64 phones and the others up to 128. Each row draws noise only for its own frames. Longer and faster or slower requests use the regular operations. Relative attention projects the learned offsets only and still attends to all valid keys.

On NVIDIA GPUs with compute capability 8.0 or later, the default waveform generator fuses the bias, residual, padding mask and activation. The final residual convolution in each additional branch accumulates into the running sum. For FP16 residual blocks with 16, 24, 32, 48 or 64 channels, a Triton kernel also computes the dilated or ordinary convolution. The 24- and 48-channel stages pack multiple filter taps into a tile. The other three widths use one tap per iteration. Wider stages use cuDNN. The first launch can take longer while Triton compiles these shapes. V2 Pro and ProPlus replay CUDA graphs for batches of one to eight sentences, up to the vocoder batch size, at 128, 192, 256, 320, 384, 448 or 544 latent frames at 50 Hz. Each row writes zeros past its own length, and the two Triton convolutions skip tiles that hold only padding. Other V2 models replay single sentences at the same frame counts. V5 replays single sentences at 384, 640 or 896 mel frames at 100 Hz. Each replay copies only the requested output length. Clips under 32 frames, longer clips and larger batches use the ordinary length buckets.

With the CuTe DSL kernels, V2 Pro and ProPlus also run the text encoder, inverse flow and waveform generator on them at the same frame counts, for batches of up to 16 sentences. A batch uses the next larger graph, and its unused rows end at once. The V5 waveform generator uses the same kernels at 384, 640, 896 or 1280 mel frames, for up to the vocoder batch size. Longer sentences and very short stream tails run the same waveform kernels without a graph.

V5's content encoder, bridge and WaveNet run on CuTe DSL kernels too, for content of up to 640 frames and 320 phones. [V5 flow model on CuTe DSL kernels](#v5-flow-model-on-cute-dsl-kernels) describes its flow model.

The first start on a machine compiles the CuTe DSL kernels, which took about a minute on an H200 host. Later starts load them from `gpt_sovits_cute` under `SGLANG_CACHE_DIR`. Each GPU architecture has its own files. Keep that directory on persistent storage when servers run in containers.

The kernels come in five variants:

| Compute capability | GPUs | What the kernels use |
| --- | --- | --- |
| 8.0 to 8.8 | A100, RTX 30 series | Multiplies within a warp, sums partly in FP16 |
| 8.9 | RTX 40 series | Multiplies within a warp, sums partly in FP16, FP8 projections for V5 |
| 9.x | H100, H200 | Multiplies across four warps, overlapping launches, FP8 projections for V5 |
| 10.x | B200 | Multiplies within a warp, overlapping launches, FP8 projections for V5 |
| 12.x | RTX 50 series | Multiplies within a warp, sums partly in FP16, overlapping launches, FP8 projections for V5 |

At startup the server reads the number of SMs of the GPU and the shared memory that a block may take, 227 KB on an H200 and 99 KB on a GeForce GPU. It cuts the decode step, the attention of the V2 Pro and V5 content encoders and the V5 flow model into blocks that fit both, so GPUs of the same capability can get different blocks. The cuts were measured on an H200 (132 SMs), an RTX 5090 (170 SMs), an RTX 5060 Ti (36 SMs), an RTX 4090 (128 SMs) and an RTX 4060 Ti (34 SMs). Other GPUs follow the same rules.

The 8.9 variant has run on an RTX 4090 and 4060 Ti, the 9.x variant on an H200, and the 12.x variant on an RTX 5090 and 5060 Ti. The 8.0 variant was only tested on a newer GPU. The 10.x variant was only tested on an H200 that ran its kernels without `wgmma`, so its speed on a B200 is not known yet.

## Host CPU idle states

On hosts that let idle cores enter deep C-states such as Intel C6, each wakeup of a stage thread can take about 150 µs, so the GPU waits between steps. Disabling those states in firmware or with `cpupower idle-set -D 10` is the preferred fix. Without root access, `--tts_engine.factory.keep_cpus_awake true` starts one lowest-priority (SCHED_IDLE) busy process for each CPU the stage may run on. Serving threads preempt them at once, and they exit when the stage process does. Those CPUs stay at full load, so pin the server to the CPUs it should use, ideally one logical CPU per physical core, for example with `taskset`. Do not combine it with a CPU quota such as Kubernetes `limits.cpu` or `docker --cpus`. The busy processes spend the same quota and get the serving threads throttled, so the server refuses to start when its cgroup or a parent has one. Limit CPUs with a cpuset or `taskset` instead. The option is Linux only and off by default.

## V5 flow model on CuTe DSL kernels

With float16 on NVIDIA GPUs with compute capability 8.0 or later, CuTe DSL kernels run the V5 flow model in place of the captured block graphs that the next section describes. The two paths share the default steps and guidance and the `--vocoder.factory.block_cache` settings. From compute capability 8.9 on, they also run the FP8 projections of the next section. The A100 and the RTX 30 series keep float16.

- Sentences of different lengths lie next to each other in tiles of 64 frames, so a batch computes no padding beyond each sentence's last tile. The graphs are captured by the total number of tiles instead of by rows and frames.
- One CUDA graph embeds the text and places the noise of a chunk. A second one covers all its steps, including the block cache's decisions, which stay on the GPU. The graphs are captured for the default steps and guidance. Other values run the same kernels without a graph.
- The reference's attention keys and values are computed once for a voice and reused by its later requests. They take 45 MiB for V5turbo and 352 MiB for V5dev. The server keeps up to 2 GiB of them, or a twelfth of the GPU's memory if that is less.
- Noise is drawn for the generated frames only, so a seed gives different audio than without these kernels.
- Guidance on V5turbo doubles its rows, and a full batch then takes two rounds.

## V5 block cache

This section describes the path without the CuTe DSL kernels, which GPUs with another major compute capability and environments without the `nvidia-cutlass-dsl` package take.

On NVIDIA GPUs with compute capability 8.0 or later, the default float16 V5 flow model captures CUDA graphs for 1, 2, 4, 8 and 16 rows at startup. A positive `cfg_rate` adds an unconditional row per sentence. The largest graph accommodates twice the configured sentence batch size, rounded up to a power of two. V5turbo also captures 3, 5, 6 and 7 rows for partially filled batches, plus 9 through 12 rows up to the configured sentence limit. V5dev adds 6, 10 and 12 rows when the batch limit allows them. These graphs also serve partial cache misses. Both variants rotate the leading query and key heads in place and reuse the default schedule's time modulation vectors across voices and chunks. Explicit step counts use their own schedule.

On NVIDIA GPUs with compute capability 8.9 or later, including the RTX 4090, H200 and RTX 5090, V5turbo and V5dev float16 graphs automatically use FP8 E4M3 weights and activations for QKV projections in blocks 3 through 20 of the 22-block transformer. Weights use one scale per fused projection. The preceding normalization writes the projection input directly in E4M3. The first and last two blocks, attention and feed-forward projections retain float16. The model files, default step counts and reference window are unchanged. Low-precision projection can change the generated waveform.

The model runs the position convolutions at the actual chunk length, then selects the smallest graph that fits the active rows and the longest row, including the reference. Frame capacities are 768, 896 and 1000. The 22 DiT blocks share one input and output buffer across serial replays. The front blocks of a split graph use a separate buffer to preserve their output during the second replay. Attention reads only valid keys and values in each row. All graph capacities use FlashAttention 3 where supported, so a change in the number of active rows keeps the same attention backend. The feed-forward projection fuses bias and GELU. The graph combines gated residual updates with the following modulated normalization, rounding the residual to float16 before normalization. These operations can change float16 rounding. The number of Euler steps and the chunk boundaries stay the same.

On NVIDIA GPUs with compute capability 8.0 or later, v5dev in float16 defaults to 16 Euler steps with guidance 1.3. In `auto` mode the first step of each chunk runs all 22 blocks. Later steps run the first block (`f1`) and reuse the remaining 21 blocks' residual when the relative change is below 0.05. A request that omits `sample_steps` can share a batch with one that explicitly selects the same step count.

Other v5dev configurations keep 32 steps. Without graph support, `auto` uses eight front blocks, a threshold of 0.02 and eight warmup steps. For v5turbo, `auto` captures only the full graph and the default is four steps without guidance. Runs shorter than 16 steps always evaluate every block.

With reuse enabled, the NVIDIA graph path also captures separate graphs for the front and remaining blocks. Each eligible step replays the front graph, then compares each row's residual with the last full computation for that row. Each sentence and guidance branch can reuse its own remaining residual independently. Up to 32 branches, two Triton kernels compute the sampled residuals and select the rows to recompute directly on the GPU. Only those rows enter the smallest available second graph that fits them. The model ignores padded frames and discards all cached residuals at each chunk boundary. The extra graphs cost startup time and memory. The cache check synchronizes the device once per decision step and can change the generated audio.

Use `--vocoder.factory.block_cache off` for full evaluation with CUDA graphs. This leaves the step count unchanged. For the previous NVIDIA float16 v5dev settings, include `"stage_params": {"vocoder": {"sample_steps": 32}}` in the request and start the server with these options. The threshold stays at 0.05. Reducing the step count or reusing residuals can change pronunciation and speaker similarity.

```bash
sgl-omni serve --model-path /path/to/gpt-sovits-v5dev \
  --vocoder.factory.block_cache f4 \
  --vocoder.factory.block_cache_warmup_steps 8
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `--vocoder.factory.block_cache` | `auto` | `off` disables reuse. `f1`, `f2`, `f4`, `f8` and `f16` specify how many front blocks run at every step. |
| `--vocoder.factory.block_cache_threshold` | 0.05 for v5dev with float16 NVIDIA graphs, 0.02 otherwise | Reuse requires a relative L1 change strictly below this value. Zero disables reuse. |
| `--vocoder.factory.block_cache_warmup_steps` | 1 for v5dev with float16 NVIDIA graphs, 8 otherwise | Initial steps per chunk that run every block. Zero and one both start with one full step to populate the cache. |
| `--vocoder.factory.block_cache_downsample` | 4 | Frame stride of the change measure. The CuTe DSL kernels treat values above 64 as 64. |

## Apple Silicon

`gpt_sovits_server` from the native MLX runtime (`sglang_omni_mlx/native`) serves the same `/v1/audio/speech` API on an Apple Silicon Mac, as one C++ process without PyTorch or Python. It reads the published Hugging Face repositories as they are: put an entry and the shared repositories it names side by side, or pass the entry's snapshot in the Hugging Face cache.

```bash
sglang_omni_mlx/native/scripts/build_runtime.sh ~/omni-runtime

for name in v2ProPlus s1v3 chinese-roberta-wwm-ext-large chinese-hubert-base G2PW frontend ERes2NetV2; do
  hf download "XXXXRT/GPT-SoVITS-$name" --local-dir "gpt-sovits/GPT-SoVITS-$name"
done

~/omni-runtime/bin/gpt_sovits_server --model-path gpt-sovits/GPT-SoVITS-v2ProPlus \
  --model-name XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --allowed-local-media-path "$PWD"
```

`v2Pro` takes the same shared repositories; `v5turbo` and `v5dev` take `v5-vocoder` in place of `ERes2NetV2`.

```bash
curl -s http://localhost:8000/v1/audio/speech -H "Content-Type: application/json" \
  -d "{\"input\": \"今天天气真好，我们去公园走走吧。\", \"ref_audio\": \"$PWD/reference.wav\",
       \"ref_text\": \"What the reference recording says.\", \"seed\": 1}" -o cloned.wav
```

The native server differs from the CUDA server in that:

- Reference audio is a WAV file of 3 to 10 seconds, sent as a base64 data URL (`ref_audio` or `references[0].data`), or as a path or `file://` URL inside `--allowed-local-media-path`; http(s) URLs and other containers return 400. Its transcript is at most 510 characters.
- `response_format` is `wav` or `pcm`, and a stream is binary PCM: `"stream_format": "sse"` returns 400, and there is no `GET /v1/audio/speech/{id}`. Audio keeps the model's own rate, so `sample_rate` returns 400, as does a setting the loaded version does not take, such as `sample_steps` on v2ProPlus.
- The noise comes from MLX's generator, so a seed repeats its speech here but does not give the CUDA server's.
- Once `max_new_tokens` is spent, the rest of the text is not generated, and `prompt_tokens` counts only the sentences read.
- Requests run one at a time, the sentences of one text in batches (`--max-semantic-batch` and `--max-decode-batch`). `--max-queued-requests` (default 2) more wait; the rest get 503. A request not finished `--request-timeout-s` (default 600) seconds after it arrives is cancelled with 504, or its stream ends early, and so is one whose client disconnects.
- The text-to-semantic layers' matrices are stored in 6 bits; `--semantic-bits 16` keeps them in float16, which takes about 0.7 ms more per token of one sentence. The text and reference encoders, V5's flow model and the waveform generator run in float16, and the rest of SoVITS in float32. `--full-precision` runs everything in float32.
- V5 computes the reference's attention states at the first flow step of each chunk and reuses them at the later steps, also with `--full-precision`.

Measured on an Apple M4 MacBook Air (32 GB) with a 6-second Chinese reference already encoded, cooling down before each run, as medians over four processes (two for v5dev and the long texts, one for v5dev's long text):

| Model | One 4 s sentence | First audio of a stream | 176 s of speech from 1,000 characters | Real-time factor, long text | Peak MLX memory |
| --- | --- | --- | --- | --- | --- |
| v2Pro | 0.26 s | 0.21 s | 6.1 s | 0.035 | 2.0 GiB |
| v2ProPlus | 0.31 s | 0.23 s | 8.7 s | 0.050 | 2.3 GiB |
| v5turbo | 0.66 s | 0.50 s | 24.3 s | 0.138 | 2.4 GiB |
| v5dev | 1.76 s | 1.47 s | 82.0 s | 0.467 | 2.4 GiB |

Loading takes about 0.3 s once macOS has the weights cached, and encoding a new reference about 0.15 s. The first run after installing a new build also compiles shaders, which adds about 2 s to its first request. A MacBook Air slows down after a few minutes of continuous synthesis: the v5dev long text took 103 s on a machine that was already hot.

Transcribed back with Whisper large-v3, 24 Chinese, English and mixed sentences give error rates of 3.2% (v2Pro), 3.0% (v2ProPlus), 3.7% (v5turbo) and 3.6% (v5dev). Speaker similarity with ERes2NetV2 is 0.735, 0.692, 0.741 and 0.759. The CUDA server's audio for the same sentences, scored the same way, gives 3.5%, 5.1% and 4.7% with similarities of 0.694, 0.749 and 0.762 for v2ProPlus, v5turbo and v5dev.
