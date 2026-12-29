# MiniCPM-o

MiniCPM-o is a family of omni models from OpenBMB that accept text, images, audio, and video, and can respond with text or speech. Pick the cookbook page for the checkpoint you serve:

| Model | Cookbook | Highlights |
|---|---|---|
| MiniCPM-o 4.5 | [MiniCPM-o 4.5](minicpm_o_4_5.md) | Chat, text to speech, native full duplex, Realtime-Venus checkpoints, speculative decoding |
| MiniCPM-o 5.5 | [MiniCPM-o 5.5](minicpm_o_5_5.md) | 35B-A3B hybrid backbone, full-duplex Agent (FC) tool calling |

Both models use the same `/v1/chat/completions`, `/v1/audio/speech` and `/v1/realtime` endpoints. For shared request examples, response formats, and limits, see [Omni Model Usage](../basic_usage/omni.md).
