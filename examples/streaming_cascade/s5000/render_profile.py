# SPDX-License-Identifier: Apache-2.0
"""Adapt the upstream cascade profiles to one lease-visible S5000."""

import argparse
import json
from pathlib import Path

import yaml

PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profiles"
PROFILES = {
    "speech": "qwen3-asr-qwen3-tts-base-clone",
    "tool": "qwen3-asr-qwen3.8-27b-vivian-tts-tool",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=PROFILES)
    for name in ("chat", "asr", "tts"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--chat-model-name")
    parser.add_argument("--chat-port", type=int)
    parser.add_argument("--chat-memory-fraction", type=float)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--smart-turn", type=Path)
    parser.add_argument("--alignment-url")
    parser.add_argument(
        "--prefill-history",
        action="store_true",
        help="Warm the chat prefix cache while the final transcript is pending",
    )
    parser.add_argument(
        "--timed-speech",
        action="store_true",
        help="Align each synthesized span before sending its audio (requires --alignment-url)",
    )
    parser.add_argument(
        "--incremental-alignment",
        action="store_true",
        help="Send stable word timing and PCM before synthesis finishes for each sentence",
    )
    parser.add_argument("--min-cjk-clause-chars", type=int, default=0)
    parser.add_argument("--first-cjk-clause-chars", type=int)
    parser.add_argument("--first-cjk-span-max-chars", type=int, default=0)
    parser.add_argument("--max-cjk-span-chars", type=int, default=0)
    parser.add_argument(
        "--whole-sentences",
        action="store_true",
        help="Send each complete sentence to TTS without splitting at clauses or lengths",
    )
    parser.add_argument(
        "--drop-quiet-start",
        action="store_true",
        help="Trim the low-amplitude start of each TTS request before alignment",
    )
    parser.add_argument(
        "--prefetch-next",
        action="store_true",
        help="Start preparing the next speech span after TTS returns the first PCM",
    )
    parser.add_argument(
        "--timing-startup-reserve-ms",
        type=int,
        default=0,
        help="For short timed openings, allow this long for the prefetched span to finish",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.thinking and (args.mode != "speech" or not args.chat_model_name):
        parser.error("--thinking requires speech mode and --chat-model-name")
    if args.timed_speech and not args.alignment_url:
        parser.error("--timed-speech requires --alignment-url")
    if args.incremental_alignment and not (
        args.mode == "speech" and args.timed_speech and args.whole_sentences
    ):
        parser.error(
            "--incremental-alignment requires speech mode, --timed-speech, and --whole-sentences"
        )

    profile_path = PROFILE_ROOT / PROFILES[args.mode] / "launch.yaml"
    config = yaml.safe_load(profile_path.read_text())
    for service in config["services"]:
        name = service["name"]
        model_path = getattr(args, name)
        if not (model_path / "config.json").is_file():
            parser.error(f"{name} config.json not found under {model_path}")
        command = service["command"]
        model_index = command.index("--model-path") + 1
        model_name = command[model_index]
        if name == "chat" and args.chat_model_name:
            model_name = args.chat_model_name
            config["session_nodes"]["llm"]["model"] = model_name
        command[model_index] = str(model_path)
        name_option = "--served-model-name" if name == "chat" else "--model-name"
        command.extend([name_option, model_name, "--host", "127.0.0.1"])
        service.pop("env", None)
        if name == "chat":
            architectures = json.loads((model_path / "config.json").read_text()).get(
                "architectures"
            )
            if (
                model_name.casefold() == "thinkingmachines/inkling-2-mini"
                or "Inkling2LoopForConditionalGeneration" in (architectures or [])
            ):
                parser.error(
                    "These S5000 profiles configure Qwen chat, not Inkling. "
                    "Use inkling_chat_service.sh with the S5000 README's MUSA settings."
                )
            command.extend(["--context-length", "4096", "--max-running-requests", "4"])
            llm = config["session_nodes"]["llm"]
            if args.chat_port:
                command[command.index("--port") + 1] = str(args.chat_port)
                service["port"] = args.chat_port
                llm["base_url"] = f"http://127.0.0.1:{args.chat_port}/v1"
            if args.thinking:
                command[command.index("--mem-fraction-static") + 1] = "0.18"
                command.extend(
                    ["--reasoning-parser", "qwen3", "--max-total-tokens", "8192"]
                )
                # Reasoning uses the same generation budget as the spoken reply.
                llm["max_tokens"] = 2048
            if args.mode == "tool":
                # Leave space for ASR and TTS on the same physical card.
                is_27b = model_name == "Qwen/Qwen3.8-27B"
                command[command.index("--mem-fraction-static") + 1] = (
                    "0.85" if is_27b else "0.30"
                )
                if not is_27b:
                    parser_index = command.index("--reasoning-parser")
                    del command[parser_index : parser_index + 2]
                # SGLang warms up the vision encoder even for this text-only route.
                command.extend(
                    ["--max-total-tokens", "8192", "--mm-attention-backend", "sdpa"]
                )

            if args.chat_memory_fraction is not None:
                command[command.index("--mem-fraction-static") + 1] = str(
                    args.chat_memory_fraction
                )

        if name == "asr":
            # Breakable prefill capture in the base image calls CUDA bindings.
            command[command.index("--mem-fraction-static") + 1] = (
                "0.35" if args.mode == "tool" else "0.20"
            )
            command.extend(
                [
                    "--asr.factory.mm_attention_backend",
                    "sdpa",
                    "--asr.factory.enable_encoder_cuda_graph",
                    "false",
                    "--asr.engine.max_total_tokens",
                    "8192",
                    "--asr.engine.cuda_graph_backend_prefill",
                    "disabled",
                    "--asr.engine.enable_torch_compile",
                    "false",
                    "--asr.engine.max_running_requests",
                    "4",
                    "--asr.engine.cuda_graph_max_bs",
                    "4",
                ]
            )

        if name == "tts":
            command[command.index("--mem-fraction-static") + 1] = (
                "0.45" if args.mode == "tool" else "0.24"
            )
            # Keep the stateful codec but skip optional startup captures/compilation.
            command.extend(
                [
                    "--vocoder.factory.initial_cuda_graph",
                    "false",
                    "--vocoder.factory.followup_cuda_graph",
                    "false",
                    "--vocoder.factory.incremental_codec_cuda_graph",
                    "false",
                    "--vocoder.factory.incremental_codec_compile",
                    "false",
                    "--tts_engine.engine.max_total_tokens",
                    "8192",
                    "--tts_engine.engine.max_running_requests",
                    "4",
                    "--tts_engine.engine.cuda_graph_backend_prefill",
                    "disabled",
                ]
            )

    if args.smart_turn:
        if args.mode != "speech":
            parser.error("--smart-turn is only supported by the speech profile")
        config["stages"]["turn_detection"]["factory"]["model_path"] = str(
            args.smart_turn
        )

    if args.mode == "speech":
        config["session_nodes"]["tts"].update(max_sentence_words=10, min_clause_words=5)

    if args.prefetch_next:
        config["session_nodes"]["tts"]["prefetch_next"] = True
    if args.drop_quiet_start:
        if args.mode != "speech":
            parser.error("--drop-quiet-start requires speech mode")
        config["session_nodes"]["tts"]["drop_quiet_start"] = True
    if args.whole_sentences:
        if args.mode != "speech":
            parser.error("--whole-sentences requires speech mode")
        config["session_nodes"]["tts"]["whole_sentences"] = True
        dialog = config["session_nodes"]["dialog"]
        dialog["system_prompt"] = (
            "You are a conversational voice assistant. Speak in the user's language, "
            "using plain prose and clear sentence-ending punctuation. Start directly "
            "with a complete sentence of at most 12 Chinese characters or 8 words. "
            "For example, a story may begin with 森林里住着一只小兔子。 "
            "For an explanation or a story, continue "
            "with as much detail as requested, in complete sentences. For stories, "
            "start the story immediately and develop it over successive sentences. "
            "Do not announce what you are going to say."
        )
    if args.timing_startup_reserve_ms:
        if args.timing_startup_reserve_ms < 0 or not (
            args.prefetch_next and args.timed_speech
        ):
            parser.error(
                "--timing-startup-reserve-ms requires timed speech and prefetch"
            )
        config["session_nodes"]["tts"][
            "timing_startup_reserve_ms"
        ] = args.timing_startup_reserve_ms

    if args.prefill_history:
        config["session_nodes"]["dialog"]["prefill_history"] = True

    if args.min_cjk_clause_chars < 0:
        parser.error("--min-cjk-clause-chars must be nonnegative")
    if args.min_cjk_clause_chars:
        config["session_nodes"]["tts"][
            "min_cjk_clause_chars"
        ] = args.min_cjk_clause_chars
    if args.first_cjk_clause_chars is not None:
        if args.first_cjk_clause_chars < 0:
            parser.error("--first-cjk-clause-chars must be nonnegative")
        config["session_nodes"]["tts"][
            "first_cjk_clause_chars"
        ] = args.first_cjk_clause_chars
    if args.first_cjk_span_max_chars < 0:
        parser.error("--first-cjk-span-max-chars must be nonnegative")
    if args.first_cjk_span_max_chars:
        config["session_nodes"]["tts"][
            "first_cjk_span_max_chars"
        ] = args.first_cjk_span_max_chars
    if args.max_cjk_span_chars < 0:
        parser.error("--max-cjk-span-chars must be nonnegative")
    if args.max_cjk_span_chars:
        config["session_nodes"]["tts"]["max_cjk_span_chars"] = args.max_cjk_span_chars

    aligner = config["session_nodes"]["aligner"]
    if args.timed_speech:
        config["session_nodes"]["tts"]["timing_alignment_url"] = args.alignment_url
    if args.incremental_alignment:
        config["session_nodes"]["tts"]["timing_incremental_alignment"] = True
    if args.alignment_url and not args.timed_speech:
        aligner["method"] = "forced"
        aligner["alignment_url"] = args.alignment_url
    else:
        aligner["method"] = "asr"
        aligner.pop("alignment_url", None)

    args.output.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
