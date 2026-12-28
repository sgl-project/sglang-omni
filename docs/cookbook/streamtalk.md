# StreamTalk

[StreamTalk](https://github.com/Xiangyue-Zhang/StreamTalk) (ECCV 2026) generates co-speech gestures one window at a time: a part-aware flow-matching transformer generates a 2 s window of SMPL-X motion from the speech and the motion before it, retrieves the speaker's nearest BEAT2 pose for one of the window's last frames, and refines the window toward it. In SGLang-Omni it runs in process as the `streamtalk` stage of a streaming cascade: the stage reads the agent's reply audio, with the user's audio as its clock, and publishes the agent's body, hand and face motion at 30 fps on the `smplx_motion` port.

```text
input:pcm16 -> turn_detection -> asr -> dialog -> llm (Qwen3-4B) -> tts (Qwen3-TTS) -> motion (StreamTalk) -> smplx_motion
input:pcm16 -------------------------------------------------------------------------> motion (StreamTalk, clock)
```

The [StreamTalk code](https://github.com/Xiangyue-Zhang/StreamTalk) and the [`X-Zhang/StreamTalk`](https://huggingface.co/X-Zhang/StreamTalk) checkpoints are released under the MIT license. The stage also reads:

- the speaker's training clips of [BEAT2](https://huggingface.co/datasets/haiyangliu0/BEAT2), whose dataset card names the Apache-2.0 license, for its key-pose library;
- WavLM Large features from [`patrickvonplaten/wavlm-libri-clean-100h-large`](https://huggingface.co/patrickvonplaten/wavlm-libri-clean-100h-large), whose model card names no license; Microsoft's [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) repository is MIT;
- the expression model, the prompt clip and the per-speaker SMPL-X rest joints from the StreamTalk repository, at a fixed commit.

The stage needs no SMPL-X model. The playground draws the motion on the SMPL-X body, which you download yourself under the [SMPL-X model license](https://smpl-x.is.tue.mpg.de/modellicense.html), for non-commercial use only.

If you use StreamTalk, please cite:

```bibtex
@inproceedings{zhang2026streamtalk,
  title={StreamTalk: Streaming Co-Speech Gesture Generation with Key-Pose Anchoring},
  author={Zhang, Xiangyue and Li, Jianfang and Zhang, Jiaxu and Yang, Kaixing and Hoi, Steven},
  booktitle={European Conference on Computer Vision},
  year={2026}
}
```

## Launch

Install SGLang-Omni by following [Installation](../get_started/installation.md). The bundled profile `qwen3-asr-qwen3-tts-base-clone-streamtalk` is the [ELLSA 2](ellsa2.md) profile with StreamTalk as its motion node, so it starts the same services and takes the same downloads for them. Download what the stage reads from the Hub, or let its first start do it:

```bash
hf download X-Zhang/StreamTalk streamtalk_speaker2_combined_e0946_cfg3.pt --revision f2e79718230c2e0fbc62ab44c978ce2c27769ee3
hf download patrickvonplaten/wavlm-libri-clean-100h-large --revision e70e3a062ec399c46008ee55d1fb52c7ba338d5c
hf download haiyangliu0/BEAT2 --repo-type dataset --revision 8689ecb43513ba31964fd60e0ca69be02d3b0872 --include "beat_english_v2.0.0/train_test_split.csv" --include "beat_english_v2.0.0/smplxflame_30/2_scott_0*.npz"
```

Start the forced-alignment worker as [ELLSA 2](ellsa2.md#launch) describes, then the cascade from the repository root:

```bash
sgl-omni serve --config examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone-streamtalk/launch.yaml --enable-realtime --port 8765
```

The stage downloads the files of the StreamTalk repository into torch's hub cache, builds the key-pose library and generates two blocks before it reports ready. The server is ready when `curl -fS http://127.0.0.1:8765/v1/realtime/capabilities` lists the `smplx_motion` port under `plugin_output_ports`.

## Talk to the agent

Start the cascade playground with `python playground/cascade/app.py --api-base http://127.0.0.1:8765 --port 8090` and open <http://localhost:8090>. When the first motion arrives the page poses the SMPL-X body from each `smplx_motion` frame, as it does for [ELLSA 2](ellsa2.md), and holds a reply's audio until the reply's first motion frame is due, at most `reply_media_wait_ms`; without the SMPL-X model in the playground's Hugging Face cache it draws a stick figure.

## Stage options

Set these under `stages.streamtalk` in `launch.yaml`, or on the command line as `--streamtalk.factory.<option>` and `--streamtalk.gpu`:

| Option | Default | Bundled profile | Effect |
|---|---|---|---|
| `checkpoint` | `streamtalk_speaker2_combined_e0946_cfg3.pt` | default | The generator checkpoint of `X-Zhang/StreamTalk`; `streamtalk_speaker_all_e0940_cfg3.pt` is the release's all-speaker selection. |
| `speaker` | `2_scott_0` | default | The BEAT2 speaker whose style embedding, rest joints and key poses the motion takes. |
| `prompt_motion` | the release's `2_scott_0_1_1.npz` | default | A BEAT2 SMPL-X clip whose first frames seed a Session's first window. |
| `retrieval_data` | `haiyangliu0/BEAT2` | default | The Hub dataset, or a local copy with `beat_english_v2.0.0/`, the key poses come from. |
| `cfg_scale` | `3` | default | Classifier-free guidance scale, 0 to 7; the released checkpoints were selected at 3. |
| `seed` | `0` | default | The seed of the noise of a Session that sets no `sglang.avatar.seed` of its own. |
| `block_frames` | `52` | default | Frames per block. At 52, the release's window stride, each window's first 8 frames are the previous window's last 8 averaged with them, and a block reads 8 frames of speech past its end. A smaller block seeds its window with the 60 minus `block_frames` frames before it, retrieves a key pose every 52 frames and publishes the window's newest frames, which start a reply sooner but move less like the speaker and jump where blocks meet. |
| `speech_sample_rate_hz` | required | `24000` | Sample rate of the `tts` node's `pcm_f32le` audio. |
| `max_open_sessions` | `1` | default | Sessions the stage holds; its one worker generates their blocks in turn. |
| `gpu` | `0` | `0` | GPU of the stage process. |
