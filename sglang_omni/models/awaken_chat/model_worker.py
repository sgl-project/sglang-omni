# SPDX-License-Identifier: Apache-2.0
"""Execute the released Awaken model for one duplex session at a time."""

import sys
from multiprocessing.connection import Connection

import numpy as np
import torch
from awaken_chat.codec.detokenizer import AudioDetokenizer
from awaken_chat.codec.streaming import StreamingDetokSession
from awaken_chat.frame import AUDIO, SAMPLES_PER_FRAME_IN, SR_IN, TEXT, system_prompt
from awaken_chat.inference.params import LIVE
from awaken_chat.inference.session import Decoders, DuplexSession
from awaken_chat.models.ear import MAX_SESSION_S, StreamingEar
from awaken_chat.models.loaders import LoadedModel, load_model

# note (wirybeaver): Match the reference live renderer's maximum voiced run before flushing HiFT.
MAX_VOCODER_TOKENS = 300
FrameOutput = tuple[str, bytes, bool]


def pcm16(samples: torch.Tensor) -> bytes:
    return (samples.numpy().clip(-1, 1) * 32767).astype("<i2").tobytes()


class AwakenConversation:
    def __init__(
        self,
        model: LoadedModel,
        decoders: Decoders,
        codec: AudioDetokenizer,
        instructions: str,
    ) -> None:
        prompt_ids = model.prompt_ids(system_prompt(instructions))
        if prompt_ids.shape[1] >= decoders.backbone.max_len:
            raise ValueError("context_exhausted: instructions fill the Awaken context")
        else:
            pass
        self.model = model
        self.codec = codec
        self.ear = StreamingEar(model.model.ear, model.feature_extractor)
        self.session = DuplexSession(model.model, decoders, prompt_ids, params=LIVE)
        self.vocoder: StreamingDetokSession | None = None

    def finish_audio(self) -> bytes:
        if self.vocoder is None:
            return b""
        else:
            samples = self.vocoder.flush()
            self.vocoder = None
            return pcm16(samples)

    @torch.inference_mode()
    def append(self, microphone_pcm: bytes, end_of_input: bool) -> list[FrameOutput]:
        microphone = (
            np.frombuffer(microphone_pcm, dtype="<i2").astype(np.float32) / 32768
        )
        total_samples = self.ear.n_track + microphone.size
        total_frames = (
            total_samples + SAMPLES_PER_FRAME_IN - 1
        ) // SAMPLES_PER_FRAME_IN
        if end_of_input and total_frames > self.ear.next_frame:
            # note (wirybeaver): Supply the ear's right context for the final frame; never decode a synthetic extra frame.
            microphone = np.pad(
                microphone,
                (0, (total_frames + 1) * SAMPLES_PER_FRAME_IN - total_samples),
            )
        else:
            pass
        if self.ear.n_track + microphone.size > MAX_SESSION_S * SR_IN:
            raise ValueError("context_exhausted: Awaken streaming ear is full")
        else:
            pass
        remaining_frames = total_frames - self.ear.next_frame
        features = self.ear.feed(microphone)[:remaining_frames]
        frames: list[FrameOutput] = []
        for user_features in features:
            if self.session.position >= self.session.dec.backbone.max_len:
                raise ValueError("context_exhausted: Awaken backbone cache is full")
            else:
                output = self.session.step(user_features)
            text = (
                self.model.tokenizer.decode([output.text_id])
                if TEXT.is_content(output.text_id)
                else ""
            )
            if all(AUDIO.is_code(token) for token in output.audio_ids):
                if self.vocoder is None:
                    self.vocoder = self.codec.stream_session()
                else:
                    pass
                audio = pcm16(self.vocoder.push(output.audio_ids))
                if len(self.vocoder.tokens) >= MAX_VOCODER_TOKENS:
                    audio += self.finish_audio()
                else:
                    pass
            else:
                audio = self.finish_audio()
            frames.append((text, audio, AUDIO.eos in output.audio_ids))
        if end_of_input:
            frames.append(("", self.finish_audio(), True))
        else:
            pass
        return frames


@torch.inference_mode()
def serve(connection: Connection, model_path: str, gpu_id: int) -> None:
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    model = load_model(model_path, device=device)
    decoders = Decoders(model.model)
    for decoder in (decoders.backbone, decoders.depth):
        decoder.step(torch.zeros_like(decoder.x), 0)
        decoder.reset()
    codec = AudioDetokenizer.load(device=device)
    conversation: AwakenConversation | None = None
    connection.send((None, []))
    while True:
        try:
            operation, argument = connection.recv()
        except EOFError:
            return
        frames: list[FrameOutput] = []
        try:
            if operation == "open":
                conversation = AwakenConversation(model, decoders, codec, argument)
            elif operation == "close":
                conversation = None
            else:
                assert operation == "append" and conversation is not None
                frames = conversation.append(*argument)
        except (ValueError, RuntimeError) as exc:
            conversation = None
            connection.send((str(exc), []))
        else:
            connection.send((None, frames))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as worker_connection:
        serve(worker_connection, sys.argv[2], int(sys.argv[3]))
else:
    pass
