from __future__ import annotations

import logging
from dataclasses import replace
from typing import Annotated, Literal, NoReturn

import click
import typer
import yaml
from typer.core import TyperCommand

from sglang_omni.config import PipelineConfig
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.patch import (
    ConfigPatch,
    ConfigPatchSet,
    ConfigSource,
    SourceKind,
    Specificity,
)
from sglang_omni.config.path import ConfigPathError
from sglang_omni.config.runtime import apply_engine_writes
from sglang_omni.config.schema import StageConfig, stage_process_name
from sglang_omni.config.sources import (
    dump_user_config,
    patches_from_dotted_cli,
    patches_from_model_path_flag,
)
from sglang_omni.models.auk.config import AuKPipelineConfig
from sglang_omni.models.llada2_uni.config import LLaDA2UniOmniPipelineConfig
from sglang_omni.models.minimax_music3.config import MiniMaxMusic3PipelineConfig
from sglang_omni.mps.control import SubprocessMpsControlClient
from sglang_omni.mps.devices import NvmlDeviceInfo
from sglang_omni.mps.replica_profiles import decide_replica_profile, placed_gpu_ids
from sglang_omni.platforms import cpu_numa, cpu_numa_memory, current_platform
from sglang_omni.preprocessing.resource_connector import (
    resolve_allowed_local_media_path,
)
from sglang_omni.serve.protocol import DEFAULT_TTS_BATCH_MAX_ITEMS
from sglang_omni.serve.realtime.types import RuntimeLimits
from sglang_omni.speculative.draft_registry import DRAFT_REGISTRY
from sglang_omni.utils.checkpoint import names_hub_repo
from sglang_omni.utils.device import resolve_device_spec
from sglang_omni.utils.gpu_compat import should_disable_custom_all_reduce_for_gpus
from sglang_omni.utils.gpu_memory import get_gpu_device_info
from sglang_omni.utils.logging import configure_dependency_loggers
from sglang_omni.utils.process import exit_without_teardown

logger = logging.getLogger(__name__)


_QWEN_COLOCATED_CONFIG_CLASS = "Qwen3OmniSpeechColocatedPipelineConfig"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class ServeCommand(TyperCommand):
    """Serve command that also takes the model path as its first argument."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        # note (Chenyang): sglang serve rewrites a leading positional the same
        # way, so both CLIs parse one command line identically.
        if args and not args[0].startswith("-"):
            args = ["--model-path", *args]
        else:
            pass
        return super().parse_args(ctx, args)


def launch_server(*args: object, **kwargs: object) -> NoReturn:
    from sglang_omni.serve.launcher import launch_server as _launch_server

    _launch_server(*args, **kwargs)
    # note (Richard Wang): the launcher has stopped the pipeline and joined
    # every stage by now. Tearing down the modules and objects the CLI
    # imported took about a second more, and the server's stop waited for it.
    exit_without_teardown(0)


def validate_colocate_cli_request(
    *,
    colocate: bool,
    config: str | None,
    text_only: bool,
) -> None:
    if not colocate:
        return
    else:
        pass
    if text_only:
        raise typer.BadParameter("--colocate cannot be combined with --text-only")
    else:
        pass
    if not config:
        raise typer.BadParameter("--colocate requires --config")
    else:
        pass


def resolve_variant(
    *, config: str | None, text_only: bool, variant: str | None
) -> str | None:
    if config and variant is not None:
        raise typer.BadParameter("--variant cannot be combined with --config")
    elif text_only and variant not in (None, "text"):
        raise typer.BadParameter(
            f"--text-only cannot be combined with --variant {variant}"
        )
    elif text_only:
        return "text"
    else:
        return variant


def validate_colocate_config(pipeline_config: PipelineConfig) -> None:
    if type(pipeline_config).__name__ != _QWEN_COLOCATED_CONFIG_CLASS:
        raise typer.BadParameter(
            f"--colocate requires a {_QWEN_COLOCATED_CONFIG_CLASS} config file"
        )
    else:
        pass


def should_print_merged_config(*, colocate: bool, log_level: str) -> bool:
    """Return whether to print the full resolved pipeline config."""

    return colocate or log_level.lower() == "debug"


def print_merged_config(pipeline_config: PipelineConfig) -> None:
    print("=" * 20, "Merged Configuration", "=" * 20)
    print(
        yaml.dump(
            dump_user_config(pipeline_config),
            sort_keys=False,
            default_flow_style=False,
            indent=2,
        )
    )
    print("=" * 50)


def validate_allowed_local_media_path(value: str | None) -> str | None:
    if value is None:
        return None
    else:
        pass
    try:
        return str(resolve_allowed_local_media_path(value))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


def normalize_allowed_media_domains(values: list[str] | None) -> list[str]:
    domains: list[str] = []
    for value in values or []:
        domains.extend(
            part.strip().lower() for part in value.split(",") if part.strip()
        )
    return domains


def validate_realtime_timeout(timeout_seconds: float | None) -> float | None:
    if timeout_seconds is None:
        return None
    else:
        try:
            RuntimeLimits(idle_timeout_s=timeout_seconds)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        return timeout_seconds


def validate_tts_batch_max_items(value: int) -> int:
    if value < 1:
        raise typer.BadParameter("tts batch max items must be greater than 0")
    else:
        pass
    return value


def engine_stage_names(pipeline_config: PipelineConfig) -> list[str]:
    config_cls = type(pipeline_config)
    return [
        stage.name
        for stage in pipeline_config.stages
        if config_cls.stage_config_cls(stage.name).engine_stage
    ]


def patches_from_broadcast_flags(
    pipeline_config: PipelineConfig,
    *,
    mem_fraction_static: float | None,
) -> ConfigPatchSet:
    """Translate --mem-fraction-static into CLI-layer patches.

    The one broadcast flag left: it fans a single value out to every SGLang
    engine stage, which a single dotted path cannot express. As patches the
    fan-out resolves together with the dotted overrides at declared
    precedence -- Specificity.BROADCAST, so an explicit dotted path for
    one stage still outranks it -- and sgl-omni config explain can name
    the flag that set a value.

    The value's range is the schema's rule (engine.mem_fraction_static
    refuses anything outside (0, 1) at resolution); only the broadcast's own
    precondition -- an engine stage to fan out to -- is checked here.
    """
    patches = ConfigPatchSet()

    if mem_fraction_static is None:
        return patches
    else:
        pass
    engine_stages = engine_stage_names(pipeline_config)
    if not engine_stages:
        raise typer.BadParameter(
            "--mem-fraction-static requires a pipeline with at least one "
            "SGLang engine stage"
        )
    else:
        pass
    for stage_name in engine_stages:
        patches.add(
            ConfigPatch.create(
                f"stages.{stage_name}.engine.mem_fraction_static",
                mem_fraction_static,
                ConfigSource(SourceKind.CLI_FLAG, "--mem-fraction-static"),
                root=type(pipeline_config),
                specificity=Specificity.BROADCAST,
            )
        )
    return patches


def stage_tp_gpu_ids(stage) -> list[int]:
    gpu = stage.gpu
    if gpu is None:
        return []
    else:
        pass
    if isinstance(gpu, int):
        return [gpu]
    else:
        pass
    return [int(g) for g in gpu]


def split_cpu_placement(
    config: PipelineConfig, cli_patches: ConfigPatchSet
) -> tuple[ConfigPatchSet, dict[str, int | list[int]]]:
    """Keep CLI NUMA ids out of the pipeline's logical GPU topology."""
    cli_patches.require_no_conflicts()
    winners = cli_patches.winners()
    topology_patches = ConfigPatchSet()
    stage_gpus: dict[str, int | list[int]] = {}
    for patch in cli_patches:
        parts = patch.key.split(".")
        if (
            len(parts) == 3
            and parts[0] == "stages"
            and parts[2] == "gpu"
            and patch.value is not None
        ):
            name = parts[1]
            try:
                stage = config.stage_named(name)
            except KeyError as exc:
                raise ValueError(f"Unknown stage {name!r} for --{name}.gpu") from exc
            stage_gpus[name] = patch.value
            nodes = patch.value if isinstance(patch.value, list) else [patch.value]
            tp_patch = winners.get(f"stages.{name}.tp_size")
            rank_count = tp_patch.value if tp_patch else stage.tp_size
            if len(nodes) not in (1, rank_count) or min(nodes) < 0:
                raise ValueError(
                    f"--{name}.gpu requires one non-negative NUMA node or one per TP rank (tp_size={rank_count})."
                )
            else:
                pass
            if rank_count != stage.tp_size:
                logical_ids = list(range(rank_count)) if rank_count > 1 else 0
                topology_patches.add(replace(patch, value=logical_ids))
            else:
                pass
        else:
            topology_patches.add(patch)
    for key, patch in winners.items():
        parts = key.split(".")
        if (
            len(parts) != 3
            or parts[0] != "stages"
            or parts[2] != "tp_size"
            or f"stages.{parts[1]}.gpu" in winners
        ):
            continue
        else:
            pass
        name = parts[1]
        stage = config.stage_named(name)
        rank_count = patch.value
        if rank_count == stage.tp_size:
            continue
        else:
            pass
        logical_ids = list(range(rank_count)) if rank_count > 1 else 0
        topology_patches.add(
            ConfigPatch.create(
                f"stages.{name}.gpu",
                logical_ids,
                patch.source,
                root=type(config),
                layer=patch.layer,
                specificity=patch.specificity,
            )
        )
    return topology_patches, stage_gpus


def mem_fraction_static_stages(user_patches: ConfigPatchSet) -> set[str]:
    """Stages whose engine.mem_fraction_static a user source sets, as opposed to a model or builder default."""
    stages: set[str] = set()
    for key, patch in user_patches.winners().items():
        parts = key.split(".")
        if (
            len(parts) == 4
            and parts[0] == "stages"
            and parts[2:] == ["engine", "mem_fraction_static"]
            and patch.value is not None
        ):
            stages.add(parts[1])
        else:
            pass
    return stages


def cpu_stage_env_writes(
    *,
    stage_gpus: dict[str, int | list[int]],
    mem_fraction_static_stages: set[str],
) -> dict[str, object]:
    """Stage env writes that carry what CPU placement and KV sizing need to know about the user's settings.

    A stage's --<stage>.gpu ids name its NUMA nodes, beneath any NUMA map the worker's env sets. A stage the user gave a static memory fraction keeps SGLang's own KV sizing.
    """
    writes: dict[str, object] = {
        f"stages.{stage}.env.{cpu_numa.STAGE_NODES_ENV}": "+".join(
            map(str, [gpus] if isinstance(gpus, int) else gpus)
        )
        for stage, gpus in stage_gpus.items()
    }
    for stage in mem_fraction_static_stages:
        writes[f"stages.{stage}.env.{cpu_numa_memory.MEM_FRACTION_STATIC_SET_ENV}"] = (
            "1"
        )
    return writes


def gate_custom_all_reduce_on_topology(
    stage: object,
    updates: dict[str, object],
    *,
    gpu_ids: tuple[int, ...],
    should_disable: bool,
) -> dict[str, object]:
    """Relax a TP disable_custom_all_reduce=True override on a P2P-capable topology.

    The config-level overrides disable custom all-reduce for every TP thinker.
    Custom (P2P/NVLink) all-reduce is faster than NCCL and safe when the TP GPUs
    form a P2P mesh, so re-enable it when the caller's topology probe confirms one
    (should_disable is False); otherwise keep it disabled. SGLang still performs
    its own communicator support checks during worker startup before using the
    custom all-reduce path.
    """
    if updates.get("disable_custom_all_reduce") is not True or should_disable:
        return updates
    else:
        pass
    refined = dict(updates)
    refined["disable_custom_all_reduce"] = False
    logger.info(
        "Enabling custom all-reduce for stage '%s': GPUs %s form a P2P mesh",
        stage.name,
        list(gpu_ids),
    )
    return refined


def tensor_parallel_engine_writes(
    pipeline_config: PipelineConfig,
) -> dict[str, object]:
    """The engine keys TP derivation would fill, as dotted-path writes.

    Only gaps are listed: a key the merged configuration already sets in the
    stage's engine block is not the derivation's to touch.
    """
    config_cls = type(pipeline_config)
    topology_gated_custom_ar_stages = (
        config_cls.topology_gated_custom_all_reduce_stages()
    )
    topology_gated_custom_ar_cache: dict[tuple[int, ...], bool] = {}
    writes: dict[str, object] = {}
    for stage in pipeline_config.stages:
        updates = config_cls.tensor_parallel_server_args_overrides(
            stage_name=stage.name,
            tp_size=stage.tp_size,
        )
        if not updates:
            continue
        else:
            pass
        if stage.name in topology_gated_custom_ar_stages:
            gpu_ids = tuple(stage_tp_gpu_ids(stage))
            if gpu_ids not in topology_gated_custom_ar_cache:
                topology_gated_custom_ar_cache[gpu_ids] = (
                    should_disable_custom_all_reduce_for_gpus(gpu_ids)
                )
            else:
                pass
            updates = gate_custom_all_reduce_on_topology(
                stage,
                updates,
                gpu_ids=gpu_ids,
                should_disable=topology_gated_custom_ar_cache[gpu_ids],
            )
        else:
            pass
        already_set = stage.engine.overrides() if stage.engine is not None else {}
        for key, value in updates.items():
            if key in already_set:
                continue
            else:
                pass
            writes[f"stages.{stage.name}.engine.{key}"] = value
    return writes


def apply_tensor_parallel_engine_overrides(
    pipeline_config: PipelineConfig,
) -> PipelineConfig:
    """Write engine overrides the resolved TP settings imply.

    Derived from the *resolved* configuration (TP size, GPU topology), so it
    cannot be a patch: the value does not exist until every source has been
    merged. Written through ConfigPath into a dump and re-validated, so
    the derivation goes through the same door as every other write.

    A derivation only fills gaps: a key the merged configuration already sets
    in the stage's engine block -- from the model default, the file, or a
    dotted flag -- is left exactly as it was set.
    """
    return apply_engine_writes(
        pipeline_config, tensor_parallel_engine_writes(pipeline_config)
    )


def stage_gpu_ids(pipeline_config: PipelineConfig, stage: StageConfig) -> list[int]:
    """Every GPU a stage runs on; its process's replica_devices override its own placement, as at launch."""
    process = pipeline_config.processes.get(stage_process_name(stage))
    if (
        stage.gpu is not None
        and process is not None
        and process.replica_devices is not None
    ):
        return list(process.replica_devices)
    else:
        return placed_gpu_ids(stage)


def gpus_have_memory(gpu_ids: list[int], min_gib: int) -> bool:
    """Whether there is a GPU and every one reports at least min_gib of total memory."""
    # note (wilsonzheng0327): a GPU whose memory is unknown counts as too small, so the stage keeps plain decoding.
    return bool(gpu_ids) and all(
        (get_gpu_device_info(gpu_id).total_memory_bytes or 0) >= min_gib * 2**30
        for gpu_id in gpu_ids
    )


def default_draft_engine_writes(
    pipeline_config: PipelineConfig,
) -> dict[str, object]:
    """The default-on registry drafts the launched model path and TP size get, as dotted-path writes.

    docs/developer_reference/config.md states the rules. The revision is left
    to EngineArgs.overrides, so a draft path a source sets does not inherit it.
    """
    if current_platform.is_cuda():
        platform_default_drafts = [
            draft for draft in DRAFT_REGISTRY if draft.is_default_on
        ]
    elif current_platform.is_xpu():
        platform_default_drafts = [
            draft for draft in DRAFT_REGISTRY if draft.is_default_on_xpu
        ]
    else:
        return {}
    default_drafts = {
        draft.stage: draft
        for draft in platform_default_drafts
        if names_hub_repo(pipeline_config.model_path, draft.model_path)
    }
    writes: dict[str, object] = {}
    for stage in pipeline_config.stages:
        draft = default_drafts.get(stage.name)
        if (
            draft is not None
            and stage.engine is not None
            and (
                stage.factory.device is None
                or resolve_device_spec(stage.factory.device) != "cpu"
            )
            and stage.tp_size <= draft.max_default_on_tp_size
            and (
                draft.max_default_on_running_requests is None
                or (
                    stage.engine.max_running_requests is not None
                    and stage.engine.max_running_requests
                    <= draft.max_default_on_running_requests
                )
            )
            and (
                draft.min_default_on_gpu_memory_gib is None
                or gpus_have_memory(
                    stage_gpu_ids(pipeline_config, stage),
                    draft.min_default_on_gpu_memory_gib,
                )
            )
            and not stage.engine.disable_speculative_decoding
            # note (wilsonzheng0327): a draft verifies whole blocks, so a stage that
            # turns on mixed-chunk prefill keeps plain decoding instead of failing to start.
            and not stage.engine.overrides().get("enable_mixed_chunk")
            and stage.engine.overrides().get("speculative_algorithm", draft.algorithm)
            == draft.algorithm
        ):
            already_set = stage.engine.overrides()
            for key, value in draft.engine_overrides().items():
                if key != "speculative_draft_model_revision" and key not in already_set:
                    writes[f"stages.{stage.name}.engine.{key}"] = value
                else:
                    pass
        else:
            pass
    return writes


def apply_default_draft_engine_overrides(
    pipeline_config: PipelineConfig,
) -> PipelineConfig:
    """Write the default-on draft settings the resolved configuration implies."""
    return apply_engine_writes(
        pipeline_config, default_draft_engine_writes(pipeline_config)
    )


def parse_stage_offload_components(value: str | None) -> frozenset[str]:
    if value is None:
        return frozenset()
    else:
        pass
    components = frozenset(
        part.strip().lower() for part in value.split(",") if part.strip()
    )
    if not components:
        raise typer.BadParameter("--stage-offload-components must not be empty")
    else:
        pass
    return components


def apply_stage_offload_cli_overrides(
    pipeline_config: PipelineConfig,
    *,
    stage_offload_components: str | None,
) -> PipelineConfig:
    components = parse_stage_offload_components(stage_offload_components)
    if not components:
        return pipeline_config
    else:
        pass

    if not isinstance(
        pipeline_config,
        (MiniMaxMusic3PipelineConfig, AuKPipelineConfig, LLaDA2UniOmniPipelineConfig),
    ):
        raise typer.BadParameter(
            "--stage-offload-components is not supported by this pipeline"
        )
    else:
        pass

    return pipeline_config.with_serial_offload(components)


def serve(
    ctx: typer.Context,
    model_path: Annotated[
        str | None,
        typer.Option(
            help=(
                "The Hugging Face model ID or the path to the model directory. "
                "May also be given as the first positional argument. "
                "Required unless --config provides model_path."
            )
        ),
    ] = None,
    config: Annotated[
        str | None, typer.Option(help="Path to a pipeline config file.")
    ] = None,
    text_only: Annotated[
        bool,
        typer.Option(
            "--text-only",
            help=(
                "Use the model's text output variant on 1 GPU, such as the "
                "Qwen3-Omni thinker without talker or the Cosmos3 Reasoner."
            ),
        ),
    ] = False,
    variant: Annotated[
        str | None,
        typer.Option(
            "--variant",
            help=(
                "Pipeline variant of the model, for example `session` for "
                "MiniCPM-o full duplex. --text-only is --variant text."
            ),
        ),
    ] = None,
    colocate: Annotated[
        bool,
        typer.Option(
            "--colocate",
            help="Run Qwen speech with GPU stages colocated on one GPU.",
        ),
    ] = False,
    host: Annotated[
        str, typer.Option(help="Server bind address (default: 0.0.0.0).")
    ] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Server bind port (default: 8000).")] = 8000,
    model_name: Annotated[
        str | None,
        typer.Option(help="Model name for /v1/models (default: pipeline name)."),
    ] = None,
    allowed_local_media_path: Annotated[
        str | None,
        typer.Option(
            "--allowed-local-media-path",
            "--allowed_local_media_path",
            help=(
                "Directory that local media references in chat and TTS requests "
                "must resolve inside. file:// references are disabled when this is "
                "omitted; bare local paths stay allowed by default but are also "
                "restricted to this directory once it is configured."
            ),
        ),
    ] = None,
    allowed_media_domain: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-media-domain",
            "--allowed_media_domain",
            help=(
                "Restrict remote media references to this domain. Repeat the "
                "flag to allow multiple domains. When omitted, remote HTTP(S) "
                "references from any public host are allowed."
            ),
        ),
    ] = None,
    tts_batch_max_items: Annotated[
        int,
        typer.Option(
            "--tts-batch-max-items",
            help="Maximum number of items accepted by /v1/audio/speech/batch.",
        ),
    ] = DEFAULT_TTS_BATCH_MAX_ITEMS,
    enable_speech_sse_named_events: Annotated[
        bool,
        typer.Option(
            "--enable-speech-sse-named-events",
            help=(
                "Enable named SSE events for /v1/audio/speech with "
                "stream_format=sse. Adds event lines and reports failures as "
                "speech.audio.error. Omit to preserve data-only frames."
            ),
        ),
    ] = False,
    mem_fraction_static: Annotated[
        float | None,
        typer.Option(
            "--mem-fraction-static",
            help=(
                "Set engine.mem_fraction_static on every SGLang engine stage. "
                "A dotted per-stage flag (--<stage>.engine.mem_fraction_static) "
                "overrides this for that stage. If omitted, SGLang chooses "
                "the value automatically."
            ),
        ),
    ] = None,
    stage_offload_components: Annotated[
        str | None,
        typer.Option(
            "--stage-offload-components",
            "--stage_offload_components",
            help=(
                "Comma-separated components to run serially on the GPU, each "
                "offloading itself from the GPU before the next one runs."
            ),
        ),
    ] = None,
    log_level: Annotated[
        Literal["debug", "info", "warning", "error", "critical"],
        typer.Option(help="Log level (default: info)."),
    ] = "info",
    enable_realtime: Annotated[
        bool,
        typer.Option(
            "--enable-realtime",
            "--enable_realtime",
            help="Mount the OpenAI Realtime WebSocket endpoint at /v1/realtime.",
        ),
    ] = False,
    skip_server_warmup: Annotated[
        bool,
        typer.Option(
            "--skip-server-warmup",
            "--skip_server_warmup",
            help="Report ready without running the pipeline's warmup first.",
        ),
    ] = False,
    realtime_session_update_timeout_s: Annotated[
        float | None,
        typer.Option(
            "--realtime-session-update-timeout-s",
            callback=validate_realtime_timeout,
            help=(
                "Set the timeout for the first session.update, in seconds. "
                "Use --enable-realtime with this option. "
                "If you do not set this option, the server uses the pipeline configuration."
            ),
        ),
    ] = None,
    realtime_idle_timeout_s: Annotated[
        float | None,
        typer.Option(
            "--realtime-idle-timeout-s",
            callback=validate_realtime_timeout,
            help=(
                "Set the idle timeout for shared sessions, in seconds. "
                "Use --enable-realtime with this option. "
                "If you do not set this option, the server uses the pipeline configuration."
            ),
        ),
    ] = None,
    realtime_listening_event_enabled: Annotated[
        bool | None,
        typer.Option(
            "--realtime-listening-event-enabled/--no-realtime-listening-event",
            help=(
                "Emit sglang.turn.listening after input ends without a response. "
                "Use --enable-realtime with this option. "
                "If you do not set this option, the server uses the pipeline configuration."
            ),
        ),
    ] = None,
    realtime_listening_event_grace_s: Annotated[
        float | None,
        typer.Option(
            "--realtime-listening-event-grace-s",
            callback=validate_realtime_timeout,
            help=(
                "Seconds after drain without a started response before the "
                "listening event. "
                "Use --enable-realtime with this option. "
                "If you do not set this option, the server uses the pipeline configuration."
            ),
        ),
    ] = None,
) -> None:
    """Serve the pipeline.

    Per-stage settings are dotted flags mirroring the YAML stages:
    mapping, with the stages. prefix implied:
    --thinker.engine.mem_fraction_static 0.6,
    --vocoder.factory.max_concurrency 8, --talker_ar.gpu 1,
    --thinker.process thinker.
    """
    root_logger = logging.getLogger()
    logging.basicConfig(level=log_level.upper(), format=LOG_FORMAT)
    # note (Chenyang): sglang serve installs a root console handler before this
    # runs, which makes basicConfig a no-op. Set the level and the console
    # format directly so both CLIs log alike, and keep plugin handlers intact.
    root_logger.setLevel(log_level.upper())
    for root_handler in root_logger.handlers:
        if type(root_handler) is logging.StreamHandler:
            root_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        else:
            pass
    configure_dependency_loggers()

    validate_colocate_cli_request(
        colocate=colocate,
        config=config,
        text_only=text_only,
    )

    # --- Resolve config ---
    selected_variant = resolve_variant(
        config=config, text_only=text_only, variant=variant
    )
    if config:
        try:
            config_manager = ConfigManager.from_file(
                config, model_path_override=model_path
            )
        except (ConfigPathError, ValueError) as exc:
            # A file that does not parse, an unknown path in a stage entry,
            # two entries disagreeing about one path: all of these carry a
            # message written to be read, not a traceback.
            raise typer.BadParameter(str(exc)) from exc
    elif selected_variant is not None:
        if model_path is None:
            raise typer.BadParameter("--model-path is required unless --config is set")
        else:
            pass
        try:
            config_manager = ConfigManager.from_model_path(
                model_path, variant=selected_variant
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    else:
        if model_path is None:
            raise typer.BadParameter("--model-path is required unless --config is set")
        else:
            pass
        config_manager = ConfigManager.from_model_path(model_path)
    pipeline_config_cls = type(config_manager.config)
    if pipeline_config_cls.is_realtime_only and not enable_realtime:
        raise typer.BadParameter(
            f"{pipeline_config_cls.__name__} serves only /v1/realtime. "
            "Add --enable-realtime."
        )
    else:
        pass

    # we use ctx to capture the arguments that are used to modify the configuration on the fly
    # we do expect the extra arguments to be pairs of names and values
    try:
        extra_args = config_manager.parse_extra_args(ctx.args)
    except ValueError as exc:
        # A dotted flag with no value, or a stray token that pairs with
        # nothing: the message names the argument, a traceback would bury it.
        raise typer.BadParameter(str(exc)) from exc
    # The broadcast flags become patches so they resolve together with the
    # dotted overrides at declared precedence, instead of being written over
    # the merged config afterwards.
    flag_patches = patches_from_broadcast_flags(
        config_manager.config,
        mem_fraction_static=mem_fraction_static,
    )
    if config and model_path is not None:
        # note (kermit): Keep the path flag in the CLI patch set to detect conflicting dotted overrides.
        flag_patches = flag_patches.merge(
            patches_from_model_path_flag(model_path, config_manager.config)
        )
    else:
        pass
    try:
        cli_patches = patches_from_dotted_cli(extra_args, config_manager.config).merge(
            flag_patches
        )
        stage_gpus = {}
        if current_platform.is_cpu():
            cli_patches, stage_gpus = split_cpu_placement(
                config_manager.config, cli_patches
            )
        else:
            pass
        merged_config = config_manager.merge_config({}, extra_patches=cli_patches)
        if current_platform.is_cpu():
            merged_config = apply_engine_writes(
                merged_config,
                cpu_stage_env_writes(
                    stage_gpus=stage_gpus,
                    mem_fraction_static_stages=mem_fraction_static_stages(
                        config_manager.source_patches.merge(cli_patches)
                    ),
                ),
            )
        else:
            pass
    except (ConfigPathError, ValueError) as exc:
        # Unknown path, unwritable path, two sources disagreeing at one
        # precedence, or a value the schema refuses. Every one of these
        # carries a message written to be read; a traceback would bury it
        # under the merge internals.
        raise typer.BadParameter(str(exc)) from exc
    if colocate:
        validate_colocate_config(merged_config)
    else:
        pass
    merged_config = apply_stage_offload_cli_overrides(
        merged_config,
        stage_offload_components=stage_offload_components,
    )
    replica_profile = decide_replica_profile(
        merged_config,
        user_patches=[*config_manager.source_patches, *cli_patches],
        device_info=NvmlDeviceInfo(),
        mps_client=SubprocessMpsControlClient(),
    )
    if replica_profile.message is not None:
        logger.info(replica_profile.message)
    else:
        pass
    merged_config = apply_engine_writes(merged_config, replica_profile.writes)
    merged_config = apply_default_draft_engine_overrides(merged_config)
    merged_config = apply_tensor_parallel_engine_overrides(merged_config)

    if should_print_merged_config(colocate=colocate, log_level=log_level):
        print_merged_config(merged_config)
    else:
        pass

    launch_server(
        merged_config,
        host=host,
        port=port,
        model_name=model_name,
        log_level=log_level,
        enable_realtime=enable_realtime,
        realtime_session_update_timeout_s=realtime_session_update_timeout_s,
        realtime_idle_timeout_s=realtime_idle_timeout_s,
        realtime_listening_event_enabled=realtime_listening_event_enabled,
        realtime_listening_event_grace_s=realtime_listening_event_grace_s,
        allowed_local_media_path=validate_allowed_local_media_path(
            allowed_local_media_path
        ),
        allowed_media_domains=normalize_allowed_media_domains(allowed_media_domain),
        tts_batch_max_items=validate_tts_batch_max_items(tts_batch_max_items),
        enable_speech_sse_named_events=enable_speech_sse_named_events,
        skip_server_warmup=skip_server_warmup,
    )
