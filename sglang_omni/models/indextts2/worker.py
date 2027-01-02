# SPDX-License-Identifier: Apache-2.0
"""Generate and align IndexTTS-2 speech codes in the GPT decoder environment."""

import json
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import torch
from indextts.gpt.model_v2 import UnifiedVoice
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.front import TextNormalizer, TextTokenizer
from omegaconf import OmegaConf
from safetensors.torch import load, save

MAX_SEGMENT_TOKENS = 120
MAX_SPEECH_TOKENS = 1500


class SpeechGenerator:
    def __init__(self, checkpoint: Path) -> None:
        config = OmegaConf.load(checkpoint / "config.yaml")
        self.stop_token = config.gpt.stop_mel_token
        self.model = UnifiedVoice(**config.gpt, use_accel=False)
        load_checkpoint(self.model, str(checkpoint / config.gpt_checkpoint))
        self.model.eval().cuda()
        self.model.post_init_gpt2_config(use_deepspeed=False, kv_cache=True, half=False)
        normalizer = TextNormalizer(enable_glossary=True)
        normalizer.load()
        self.tokenizer = TextTokenizer(
            str(checkpoint / config.dataset.bpe_model), normalizer
        )

    @torch.no_grad()
    def generate(
        self, text: str, speaker: torch.Tensor, affect: torch.Tensor, seed: int | None
    ) -> bytes:
        tokens = self.tokenizer.tokenize(text)
        if not tokens:
            raise ValueError("No text remains after tokenization")
        else:
            segments = self.tokenizer.split_segments(tokens, MAX_SEGMENT_TOKENS)
        torch.manual_seed(torch.seed() if seed is None else seed)
        condition_lengths = speaker.new_tensor([speaker.shape[-1]], dtype=torch.long)
        emotion = self.model.merge_emovec(
            speaker, affect, condition_lengths, condition_lengths, alpha=1.0
        )
        speech_codes = []
        hidden_states = []
        for segment in segments:
            text_ids = self.tokenizer.convert_tokens_to_ids(segment)
            text_tokens = speaker.new_tensor([text_ids], dtype=torch.int32)
            generated, conditioning = self.model.inference_speech(
                speaker,
                text_tokens,
                affect,
                cond_lengths=condition_lengths,
                emo_cond_lengths=condition_lengths,
                emo_vec=emotion,
                do_sample=True,
                top_p=0.8,
                top_k=30,
                temperature=0.8,
                num_return_sequences=1,
                length_penalty=0.0,
                num_beams=3,
                repetition_penalty=10.0,
                max_generate_length=MAX_SPEECH_TOKENS,
            )
            stop_positions = (generated[0] == self.stop_token).nonzero()
            if stop_positions.numel():
                codes = generated[:, : int(stop_positions[0, 0])]
            else:
                raise RuntimeError("Speech generation exhausted the segment budget")
            if not codes.numel():
                raise RuntimeError("Empty speech segment")
            else:
                latent = self.model(
                    conditioning,
                    text_tokens,
                    codes.new_tensor([len(text_ids)]),
                    codes,
                    codes.new_tensor([codes.shape[1]]),
                    affect,
                    cond_mel_lengths=condition_lengths,
                    emo_cond_mel_lengths=condition_lengths,
                    emo_vec=emotion,
                    use_speed=codes.new_zeros(1),
                )
            speech_codes.append(codes)
            hidden_states.append(latent)
        return save(
            {
                "rng": torch.cuda.get_rng_state(),
                "codes": torch.cat(speech_codes, dim=1).cpu(),
                "hidden": torch.cat(hidden_states, dim=1).cpu(),
                "lengths": torch.tensor([codes.shape[1] for codes in speech_codes]),
                "prompt_tokens": torch.tensor([len(tokens)]),
            }
        )


def serve(checkpoint: Path, channel: Connection) -> None:
    generator = SpeechGenerator(checkpoint)
    channel.send_bytes(b"ready")
    while True:
        try:
            text, seed = json.loads(channel.recv_bytes())
            inputs = load(channel.recv_bytes())
        except EOFError:
            return
        try:
            response = generator.generate(
                text, inputs["semantic"].cuda(), inputs["emotion"].cuda(), seed
            )
        except Exception:
            traceback.print_exc()
            response = b""
        channel.send_bytes(response)


if __name__ == "__main__":
    with Connection(int(sys.argv[2])) as connection:
        serve(Path(sys.argv[1]), connection)
else:
    pass
