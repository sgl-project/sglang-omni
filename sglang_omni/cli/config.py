from __future__ import annotations

import logging
from dataclasses import replace
from enum import Enum
from typing import Annotated, NamedTuple, Optional

import typer
import yaml

from sglang_omni.cli.serve import (
    default_draft_engine_writes,
    patches_from_broadcast_flags,
    resolve_variant,
    tensor_parallel_engine_writes,
)
from sglang_omni.config.compat import canonicalize_dotted_key
from sglang_omni.config.manager import ConfigManager, resolve_config_cls_for_model_path
from sglang_omni.config.patch import (
    ConfigPatch,
    ConfigPatchSet,
    ConfigSource,
    SourceKind,
)
from sglang_omni.config.path import ConfigPath, ConfigPathError
from sglang_omni.config.resolver import ConfigResolver, ResolvedConfig, diff_configs
from sglang_omni.config.runtime import apply_engine_writes, metrics_label_engine_writes
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.config.sources import (
    dump_user_config,
    patches_from_dotted_cli,
    sources_from_config_file,
)
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.mps.control import SubprocessMpsControlClient
from sglang_omni.mps.devices import NvmlDeviceInfo
from sglang_omni.mps.replica_profiles import decide_replica_profile
from sglang_omni.pipeline.replicas import warn_replica_device_overrides

logger = logging.getLogger(__name__)

config_app = typer.Typer(help="Inspect, resolve and export the pipeline configuration")

_MODEL_PATH_HELP = "The Hugging Face model ID or the path to the model directory."
_CONFIG_HELP = "Path to a pipeline config file, as accepted by `sgl-omni serve`."
_TEXT_ONLY_HELP = "Use the thinker-only pipeline, as `sgl-omni serve --text-only` does."
VARIANT_HELP = "Use this pipeline variant, as `sgl-omni serve --variant` does."
_MEM_FRACTION_HELP = (
    "Set engine.mem_fraction_static on every SGLang engine stage, as "
    "`sgl-omni serve --mem-fraction-static` does."
)


def dump_yaml(data: object) -> str:
    return yaml.dump(
        data,
        sort_keys=False,  # preserve order
        default_flow_style=False,  # use block style (not inline)
        indent=2,  # control indentation
        allow_unicode=True,
    )


@config_app.command()
def view(
    model_path: Annotated[
        str,
        typer.Option(
            help="The Hugging Face model ID or the path to the model directory."
        ),
    ],
) -> None:
    """View the model's pipeline configuration."""
    config_cls = resolve_config_cls_for_model_path(model_path)
    config = config_cls(model_path=model_path)
    print(dump_yaml(dump_user_config(config)))


@config_app.command()
def export(
    model_path: Annotated[
        str,
        typer.Option(
            help="The Hugging Face model ID or the path to the model directory."
        ),
    ],
    output_path: Annotated[
        str | None, typer.Option(help="Path to the output JSON file.")
    ] = None,
) -> None:
    """Export the default pipeline configuration to a YAML file."""
    # get the default pipeline config for the model

    config_cls = resolve_config_cls_for_model_path(model_path)
    config = config_cls(model_path=model_path)

    # export config in a yaml file
    if output_path is None:
        output_path = f"./config_{config.name}.yaml"
    else:
        pass

    with open(output_path, "w") as f:
        f.write(dump_yaml(dump_user_config(config)))
    print(f"Pipeline config exported to {output_path}")


# ----------------------------------------------------------------------
# resolve / explain
# ----------------------------------------------------------------------


class ResolveOutput(str, Enum):
    """What config resolve writes to stdout."""

    config = "config"
    diff = "diff"
    provenance = "provenance"


class Resolution(NamedTuple):
    """Everything these commands need to answer a question about a launch."""

    baseline: PipelineConfig
    """The config before any source was applied, for --show diff."""

    resolved: ResolvedConfig


def resolve_sources(
    *,
    model_path: str | None,
    config_file: str | None,
    text_only: bool,
    variant: str | None,
    mem_fraction_static: float | None,
    argv: list[str],
) -> Resolution:
    """Build the configuration sgl-omni serve would build from this input.

    Not a re-implementation of the launch path: ConfigManager.merge_config
    resolves the very same patch set through the very same resolver. The only
    difference is that a launch throws the provenance away and this keeps it,
    which is what lets these commands answer *which source set this value*.
    """
    if config_file is None and model_path is None:
        raise typer.BadParameter("--model-path is required unless --config is set")
    else:
        pass
    selected_variant = resolve_variant(
        config=config_file, text_only=text_only, variant=variant
    )

    try:
        if config_file:
            baseline, patches = sources_from_config_file(
                config_file, model_path_override=model_path
            )
        else:
            manager = ConfigManager.from_model_path(
                str(model_path), variant=selected_variant
            )
            baseline, patches = manager.config, ConfigPatchSet()

        patches = patches.merge(
            patches_from_broadcast_flags(
                baseline, mem_fraction_static=mem_fraction_static
            )
        )
        extra_args = ConfigManager(baseline).parse_extra_args(list(argv))
        patches = patches.merge(
            patches_from_dotted_cli(extra_args, baseline, origin="command line")
        )
        resolved = ConfigResolver(baseline).resolve(patches)
        if config_file and model_path is not None:
            # note (kermit): The checkpoint selected at construction is a CLI value, so it has no model default.
            resolved.provenance.baseline.pop("model_path", None)
        else:
            pass
        # The same post-merge derivations serve runs; they only fill keys no
        # source set, so the previewed config is the launched one.
        replica_profile = decide_replica_profile(
            resolved.config,
            user_patches=patches,
            device_info=NvmlDeviceInfo(),
            mps_client=SubprocessMpsControlClient(),
        )
        profiled = apply_engine_writes(resolved.config, replica_profile.writes)
        logical_plan, logical_stages = compile_logical_processes(profiled)
        warn_replica_device_overrides(logical_stages, logical_plan)
        draft_writes = default_draft_engine_writes(profiled)
        drafted = apply_engine_writes(profiled, draft_writes)
        derivation_writes = tensor_parallel_engine_writes(drafted)
        tensor_parallel = apply_engine_writes(drafted, derivation_writes)
        metrics_writes = metrics_label_engine_writes(tensor_parallel)
        derived = apply_engine_writes(tensor_parallel, metrics_writes)
        # The derivation may fill a key a source explicitly cleared (an
        # engine key set to none is unset again, and unset keys are the
        # derivation's to fill). Re-record what the launched config holds so
        # explain's headline reports it, with the winner's own input kept on
        # its line and the rewrite noted.
        # note (ArtificialIdoit): Metrics writes remove the legacy stage key, but explain must retain its source history.
        removed_metric_label_paths = {f"{path}.stage" for path in metrics_writes}
        for patch in resolved.patches.ordered():
            value = (
                None
                if patch.key in removed_metric_label_paths
                else patch.path.read(derived)
            )
            resolved.provenance.record_resolved(patch.key, value)
        # A purely derived key has no patch; give it an entry of its own so
        # explain names the derivation instead of claiming a model default.
        derivation_sources = (
            (
                replica_profile.writes,
                ConfigSource(
                    SourceKind.MODEL_DEFAULT,
                    detail="the replica profile measured on this GPU, added at launch",
                ),
            ),
            (
                draft_writes,
                ConfigSource(
                    SourceKind.MODEL_DEFAULT,
                    detail="the model's default draft, added at launch",
                ),
            ),
            (
                derivation_writes,
                ConfigSource(
                    SourceKind.MODEL_DEFAULT,
                    detail="derived from the resolved TP settings at launch",
                ),
            ),
            (
                metrics_writes,
                ConfigSource(
                    SourceKind.MODEL_DEFAULT,
                    detail="the stage's name as its metrics label, added at launch",
                ),
            ),
        )
        for writes, derivation_source in derivation_sources:
            for path_text, value in writes.items():
                if resolved.provenance.touched(path_text):
                    continue
                else:
                    pass
                derivation_patch = ConfigPatch.create(
                    path_text, value, derivation_source, root=type(baseline)
                )
                resolved.provenance.record(derivation_patch, winning=True)
                resolved.provenance.record_resolved(
                    path_text, derivation_patch.path.read(derived)
                )
        return Resolution(baseline, replace(resolved, config=derived))
    except (ConfigPathError, ValueError) as exc:
        # An unknown path, a path the schema will not let a user write, two
        # sources disagreeing at one precedence, a malformed dotted argument,
        # a config file that does not parse: all of these are things the user
        # typed, and all of them carry a message written to be read. A
        # traceback would bury it.
        raise typer.BadParameter(str(exc)) from exc


@config_app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def resolve(
    ctx: typer.Context,
    model_path: Annotated[str | None, typer.Option(help=_MODEL_PATH_HELP)] = None,
    config: Annotated[str | None, typer.Option(help=_CONFIG_HELP)] = None,
    text_only: Annotated[
        bool, typer.Option("--text-only", help=_TEXT_ONLY_HELP)
    ] = False,
    variant: Annotated[str | None, typer.Option("--variant", help=VARIANT_HELP)] = None,
    mem_fraction_static: Annotated[
        float | None, typer.Option("--mem-fraction-static", help=_MEM_FRACTION_HELP)
    ] = None,
    show: Annotated[
        ResolveOutput,
        typer.Option(
            help=(
                "config: the whole resolved pipeline. "
                "diff: only the fields the sources changed. "
                "provenance: every source that contributed, winner last."
            )
        ),
    ] = ResolveOutput.config,
) -> None:
    """Show the configuration a serve command with these arguments would use.

    Takes the same arguments as sgl-omni serve, including dotted overrides
    (the stages. prefix is implied, exactly as on serve):

        sgl-omni config resolve --model-path Qwen/Qwen3-Omni \\
            --thinker.tp_size 4 --show diff
    """
    resolution = resolve_sources(
        model_path=model_path,
        config_file=config,
        text_only=text_only,
        variant=variant,
        mem_fraction_static=mem_fraction_static,
        argv=ctx.args,
    )
    provenance = resolution.resolved.provenance

    if show is ResolveOutput.config:
        print(dump_yaml(dump_user_config(resolution.resolved.config)))
        return
    else:
        pass

    if show is ResolveOutput.diff:
        # Against the baseline config rather than against the recorded patches,
        # so that a field an alias carried along is shown as changed too.
        baseline_values = resolution.baseline.model_dump()
        file_model_path = next(
            (
                entry.value
                for entry in provenance.entries.get("model_path", [])
                if entry.source.kind is SourceKind.YAML_FILE and not entry.winning
            ),
            None,
        )
        if model_path is not None and isinstance(file_model_path, str):
            # note (kermit): Preserve the diff against the YAML path without loading that checkpoint.
            baseline_values["model_path"] = file_model_path
            if resolution.baseline.name == resolution.baseline.model_path:
                baseline_values["name"] = file_model_path
            else:
                pass
        else:
            pass
        changes = diff_configs(baseline_values, resolution.resolved.config)
        if not changes:
            print("No configuration source changed the pipeline's defaults.")
            return
        else:
            pass
        for change in changes:
            print(f"{change.path}: {change.expected!r} -> {change.actual!r}")
        return
    else:
        pass

    if not provenance.paths():
        print("No configuration source touched the pipeline's defaults.")
        return
    else:
        pass
    print("\n\n".join(provenance.explain(path) for path in provenance.paths()))


@config_app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def explain(
    ctx: typer.Context,
    # Declared in the pre-Annotated style, and spelled Optional[str]
    # rather than str | None, on purpose. This file is compiled with
    # from __future__ import annotations, and typer 0.9 -- the floor this
    # project supports -- resolves those string annotations without
    # include_extras, so an Annotated[..., typer.Argument()] marker is
    # dropped and the parameter silently becomes --path; the positional then
    # falls through to ctx.args and is parsed as half a dotted override.
    # The options below survive that only because a default of None makes
    # get_type_hints rewrite them into Optional[str] anyway, which this
    # parameter -- defaulting to an ArgumentInfo -- does not get.
    path: Optional[str] = typer.Argument(  # noqa: UP045  # typer 0.9 compatibility
        None,
        help=(
            "Config path, canonical (stages.thinker.factory.max_seq_len) or "
            "CLI-spelled (thinker.factory.max_seq_len). Omit to list every "
            "path a source touched. Pass it before any dotted override so "
            "it is not mistaken for one."
        ),
    ),
    model_path: Annotated[str | None, typer.Option(help=_MODEL_PATH_HELP)] = None,
    config: Annotated[str | None, typer.Option(help=_CONFIG_HELP)] = None,
    text_only: Annotated[
        bool, typer.Option("--text-only", help=_TEXT_ONLY_HELP)
    ] = False,
    variant: Annotated[str | None, typer.Option("--variant", help=VARIANT_HELP)] = None,
    mem_fraction_static: Annotated[
        float | None, typer.Option("--mem-fraction-static", help=_MEM_FRACTION_HELP)
    ] = None,
) -> None:
    """Say where one configuration value came from, and what it overrode.

        sgl-omni config explain stages.thinker.factory.max_seq_len \\
            --config omni.yaml --thinker.factory.max_seq_len 8192
    """
    # note (ArtificialIdoit): Click may consume the first dotted override as the optional path.
    if path is not None and path.startswith("--"):
        ctx.args.insert(0, path)
        path = None
    else:
        pass

    resolution = resolve_sources(
        model_path=model_path,
        config_file=config,
        text_only=text_only,
        variant=variant,
        mem_fraction_static=mem_fraction_static,
        argv=ctx.args,
    )
    provenance = resolution.resolved.provenance

    if path is None:
        if not provenance.paths():
            print("No configuration source touched the pipeline's defaults.")
            return
        else:
            pass
        for touched in provenance.paths():
            winner = provenance.winner(touched)
            assert winner is not None  # a touched path always has a winner
            value = provenance.resolved_value(touched, winner.value)
            print(f"{touched} = {value!r}  <- {winner.source.describe()}")
        return
    else:
        pass

    try:
        canonical = canonicalize_dotted_key(path, resolution.baseline)
        compiled = ConfigPath.parse(canonical, type(resolution.baseline))
    except ConfigPathError as exc:
        # Carries did you mean: suggestions, which a traceback would bury.
        raise typer.BadParameter(str(exc)) from exc

    if provenance.touched(compiled.raw):
        print(provenance.explain(compiled.raw))
        return
    else:
        pass
    try:
        value = compiled.read(resolution.resolved.config)
    except ConfigPathError:
        # The path parses (a free mapping key or extra factory key can) but
        # nothing wrote it, so there is no value to show.
        print(f"{compiled.raw} is not set")
        print("  no source touched this path and the model declares no default")
        return
    print(f"{compiled.raw} = {value!r}")
    print("  no source touched this path; the value is the model's own default")
