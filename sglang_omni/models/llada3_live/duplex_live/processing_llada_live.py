"""ChatML text/audio conversation processor for LLaDA3 Live.

``messages`` is one complete conversation. Audio arrays map to user <audio>
placeholders in occurrence order. Default generation appends only the assistant
role header. The enable_thinking=True option opens a think block.
``prompt`` is a single user's content, not an already serialized chat template.
"""

import json

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from .duplex_protocol import CONVERSATION_FORMAT, ROLES, encode, role_header_ids, special_id

TOOLS_PREFIX = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"
TOOLS_SUFFIX = '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'


def content_text(content):
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if not isinstance(content, list):
        raise ValueError("Message content must be a string or list")
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        kind = block.get("type")
        if kind == "audio" or "audio" in block or "audio_url" in block:
            parts.append("<audio>")
        elif (
            kind == "image" or "image" in block or "image_url" in block or kind == "video" or "video" in block
        ):
            raise ValueError("Image/video features are not supported by this audio SFT pipeline")
        elif kind == "text":
            value = block.get("text", block.get("value", ""))
            if not isinstance(value, str):
                raise ValueError("Text content must be a string")
            parts.append(value)
        else:
            raise ValueError(f"Unsupported content block: {kind}")
    return "".join(parts)


def normalize_chat_messages(messages, tools=None):
    """Preserve real reasoning, serialize calls, and group tool responses as user context."""
    result = []
    for message in messages:
        role = message.get("role")
        if role not in ROLES:
            raise ValueError(f"Unsupported role: {role}")
        content = content_text(message.get("content"))
        reason = message.get("reasoning_content") or ""
        if not isinstance(reason, str):
            raise ValueError("reasoning_content must be a string")
        if role == "assistant":
            if "</think>" in content:
                before, content = content.split("</think>", 1)
                if not reason:
                    reason = before.split("<think>")[-1].strip("\n")
                content = content.lstrip("\n")
            for call in message.get("tool_calls") or []:
                function = call.get("function", call)
                arguments = function.get("arguments", {})
                arguments = (
                    arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
                )
                body = (
                    '{"name": '
                    + json.dumps(function["name"], ensure_ascii=False)
                    + ', "arguments": '
                    + arguments
                    + "}"
                )
                content += ("\n" if content else "") + "<tool_call>\n" + body + "\n</tool_call>"
        if role == "tool":
            wrapped = "<tool_response>\n" + content + "\n</tool_response>"
            if result and result[-1].get("_tool_group"):
                result[-1]["content"] += "\n" + wrapped
            else:
                result.append({"role": "user", "content": wrapped, "_tool_group": True})
        else:
            result.append(
                {"role": role, "content": content, **({"reasoning_content": reason} if reason else {})}
            )
    for msg in result:
        msg.pop("_tool_group", None)
    if tools:
        prefix = result[0]["content"] if result and result[0]["role"] == "system" else ""
        definitions = "".join("\n" + json.dumps(tool, ensure_ascii=False) for tool in tools)
        system = {"role": "system", "content": prefix + TOOLS_PREFIX + definitions + TOOLS_SUFFIX}
        if result and result[0]["role"] == "system":
            result[0] = system
        else:
            result.insert(0, system)
    return result


def _reasoning_prefix(message, tokenizer, enable_thinking=False):
    reason = message.get("reasoning_token_ids") or []
    if reason:
        return encode(tokenizer, "<think>\n") + list(reason) + encode(tokenizer, "\n</think>\n\n"), True
    return [], False


def serialize_conversation(
    messages,
    tokenizer,
    audio_token_counts=(),
    audio_token_id=None,
    add_generation_prompt=False,
    enable_thinking=False,
):
    """No extra BOS/final EOS. Each message ends in im_end, assistant ends are targets."""
    end = special_id(tokenizer, "<|im_end|>")
    audio_pad = special_id(tokenizer, "<|audio_pad|>")
    if audio_token_id is not None and audio_token_id != audio_pad:
        raise ValueError("audio_token_id must equal the registered <|audio_pad|> ID")
    if tokenizer.eos_token_id != end:
        raise ValueError("ChatML tokenizer EOS must be <|im_end|>")
    ids, labels, mask = [], [], []

    def append(tokens, supervised=False, audio=False):
        ids.extend(tokens)
        labels.extend(tokens if supervised else [-100] * len(tokens))
        mask.extend([audio] * len(tokens))

    audio_indices = []
    for message in messages:
        role = message["role"]
        append(role_header_ids(tokenizer, role))
        if role == "assistant":
            prefix, real_reason = _reasoning_prefix(message, tokenizer, enable_thinking)
            append(
                prefix,
                supervised=real_reason
                and any(b.get("learnable", True) for b in message["content"] if b["type"] == "text"),
            )
        last_learnable = False
        for block in message["content"]:
            if block["type"] == "audio":
                index = block["audio_index"]
                if index != len(audio_indices) or index >= len(audio_token_counts):
                    raise ValueError("Audio occurrence order mismatch")
                count = audio_token_counts[index]
                if count <= 0:
                    raise ValueError("Audio segment has no encoder tokens")
                audio_indices.append(index)
                append([special_id(tokenizer, "<|audio_start|>")])
                append([audio_pad] * count, audio=True)
                append([special_id(tokenizer, "<|audio_end|>")])
                last_learnable = False
            elif block["type"] == "text":
                last_learnable = role == "assistant" and block.get("learnable", True)
                append(block["token_ids"], supervised=last_learnable)
            else:
                raise ValueError(f"Unsupported block type: {block['type']}")
        append([end], supervised=last_learnable)
        append(encode(tokenizer, "\n"))
    if len(audio_indices) != len(audio_token_counts):
        raise ValueError("Unused audio features")
    if add_generation_prompt:
        append(role_header_ids(tokenizer, "assistant"))
        if enable_thinking:
            append(encode(tokenizer, "<think>\n"))
    return {"input_ids": ids, "labels": labels, "audio_input_mask": mask}


AUDIO_PLACEHOLDER = "<audio>"


class LLaDA3LiveProcessor(ProcessorMixin):
    attributes = ["feature_extractor", "tokenizer"]
    conversation_format = CONVERSATION_FORMAT

    def __init__(self, feature_extractor=None, tokenizer=None, audio_token_id=None, n_window=50, **kwargs):
        super().__init__(feature_extractor, tokenizer, **kwargs)
        self.audio_token_id = (
            special_id(tokenizer, "<|audio_pad|>") if audio_token_id is None else audio_token_id
        )
        self.n_window = n_window

    def __call__(
        self,
        text=None,
        audio=None,
        sampling_rate=None,
        prompt=None,
        instruction=None,
        padding=True,
        return_tensors="pt",
        messages=None,
        enable_thinking=False,
        tools=None,
        **kwargs,
    ):
        if return_tensors != "pt":
            raise ValueError("Conversation processing currently returns PyTorch tensors")
        if messages is not None and any(x is not None for x in (text, prompt, instruction)):
            raise ValueError("Use messages or the single-user text/prompt/instruction API")
        if messages is None and audio is None and isinstance(text, list):
            # Independent text conversations, left padded for causal generation.
            rows = [self(text=t, enable_thinking=enable_thinking, tools=tools)["input_ids"][0] for t in text]
            if not rows:
                raise ValueError("Empty text batch")
            if not padding and len({len(x) for x in rows}) > 1:
                raise ValueError("Unequal text lengths require padding")
            pad = self.tokenizer.pad_token_id
            if pad is None:
                pad = self.tokenizer.eos_token_id
            width = max(len(x) for x in rows)
            ids = torch.full((len(rows), width), pad, dtype=torch.long)
            attention = torch.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, -len(row) :] = row
                attention[i, -len(row) :] = 1
            return BatchFeature(
                {
                    "input_ids": ids,
                    "attention_mask": attention,
                    "audio_input_mask": torch.zeros_like(ids, dtype=torch.bool),
                }
            )
        if messages is None:
            if audio is not None:
                if prompt is None:
                    suffix = instruction if instruction is not None else text
                    if suffix is not None and not isinstance(suffix, str):
                        raise ValueError("Audio shorthand accepts one text instruction")
                    prompt = AUDIO_PLACEHOLDER + ("\n" + suffix if suffix else "")
                messages = [{"role": "user", "content": prompt}]
            elif isinstance(text, str):
                messages = [{"role": "user", "content": text}]
            else:
                raise ValueError("Provide messages, text, or audio")
        messages = normalize_chat_messages(messages, tools)
        if not messages:
            raise ValueError("Empty conversation")
        waveforms = []
        if audio is not None:
            if (
                isinstance(audio, (list, tuple))
                and audio
                and isinstance(audio[0], (np.ndarray, torch.Tensor))
            ):
                waveforms = list(audio)
            else:
                waveforms = [audio]
        features, frames, counts = [], [], []
        chunk_len = self.n_window * 2

        def cnn_count(n):
            for _ in range(3):
                n = (n + 1) // 2
            return n

        for waveform in waveforms:
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().cpu().numpy()
            waveform = np.asarray(waveform, dtype=np.float32)
            if waveform.ndim != 1 or not len(waveform):
                raise ValueError("Each audio segment must be a nonempty mono waveform")
            output = self.feature_extractor(
                waveform,
                sampling_rate=sampling_rate or self.feature_extractor.sampling_rate,
                return_tensors="pt",
                padding=False,
                truncation=False,
            )
            mel = torch.as_tensor(output.input_features[0]).float()
            n = mel.shape[1]
            features.append(mel)
            frames.append(n)
            counts.append((n // chunk_len) * cnn_count(chunk_len) + cnn_count(n % chunk_len))
        prepared = []
        cursor = 0
        for message in messages:
            role, content = message["role"], message["content"]
            if not isinstance(content, str):
                raise ValueError("Message content must be text with <audio> placeholders")
            parts = content.split(AUDIO_PLACEHOLDER) if role == "user" else [content]
            blocks = []
            for i, part in enumerate(parts):
                if part:
                    blocks.append(
                        {
                            "type": "text",
                            "token_ids": self.tokenizer.encode(part, add_special_tokens=False),
                            "learnable": role == "assistant",
                        }
                    )
                if i < len(parts) - 1:
                    blocks.append({"type": "audio", "audio_index": cursor, "learnable": False})
                    cursor += 1
            prepared.append(
                {
                    "role": role,
                    "content": blocks,
                    "reasoning_token_ids": self.tokenizer.encode(
                        message.get("reasoning_content", ""), add_special_tokens=False
                    ),
                }
            )
        if cursor != len(features):
            raise ValueError(f"Audio placeholders/features mismatch: {cursor} != {len(features)}")
        result = serialize_conversation(
            prepared,
            self.tokenizer,
            counts,
            self.audio_token_id,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        ids = torch.tensor([result["input_ids"]], dtype=torch.long)
        output = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "audio_input_mask": torch.tensor([result["audio_input_mask"]], dtype=torch.bool),
        }
        if features:
            width = ((max(frames) + chunk_len - 1) // chunk_len) * chunk_len
            output["audio_input_features"] = torch.stack(
                [torch.nn.functional.pad(m, (0, width - m.shape[1])) for m in features]
            )
            output["audio_input_feature_lengths"] = torch.tensor(frames, dtype=torch.long)
        return BatchFeature(output)

    def to_sglang(self, inputs):
        """Convert one processed conversation into the body of an SGLang /generate request."""
        ids = inputs["input_ids"]
        if ids.ndim != 2 or len(ids) != 1 or not inputs["attention_mask"].all():
            raise ValueError("SGLang requests require one unpadded conversation")
        request = {"input_ids": ids[0].tolist()}
        positions = inputs["audio_input_mask"][0].nonzero().flatten().tolist()
        if not positions and "audio_input_features" not in inputs:
            return request
        chunk = self.n_window * 2
        cursor, recordings = 0, []
        features = inputs["audio_input_features"]
        lengths = inputs["audio_input_feature_lengths"].tolist()
        if len(features) != len(lengths):
            raise ValueError("Inconsistent audio inputs")
        for mel, length in zip(features, lengths):
            count = (length // chunk) * ((chunk + 7) // 8) + (length % chunk + 7) // 8
            span = positions[cursor : cursor + count]
            padded = ((length + chunk - 1) // chunk) * chunk
            if (
                not span
                or span != list(range(span[0], span[0] + count))
                or not ids[0, span].eq(self.audio_token_id).all()
                or padded > mel.shape[-1]
                or not torch.isfinite(mel).all()
            ):
                raise ValueError("Invalid audio span or features")
            recordings.append(
                dict(
                    format="llada3_live_features_v1",
                    feature_length=length,
                    offset=span[0],
                    input_features=mel[:, :padded].float().tolist(),
                )
            )
            cursor += count
        if cursor != len(positions):
            raise ValueError("Unmatched audio tokens")
        request["audio_data"] = recordings
        return request
