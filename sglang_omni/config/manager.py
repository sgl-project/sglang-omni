import os
from collections.abc import Iterable, Mapping

from transformers import AutoConfig

from sglang_omni.config.patch import ConfigPatchSet
from sglang_omni.config.resolver import ConfigResolver
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.config.sources import patches_from_dotted_cli, sources_from_config_file
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY, resolve_variant
from sglang_omni.utils import (
    architecture_from_hf_config,
    try_resolve_arch_from_auk_layout,
    try_resolve_arch_from_cosyvoice3_layout,
    try_resolve_arch_from_magenta_rt3_layout,
    try_resolve_arch_from_miburi_layout,
    try_resolve_arch_from_mistral_config,
    try_resolve_arch_from_nemo_config,
    try_resolve_arch_from_personaplex_layout,
    try_resolve_arch_from_raw_config,
    try_resolve_arch_from_zonos3_layout,
    try_resolve_ming3_dense_tts,
)
from sglang_omni.utils.hf import load_raw_config


def resolve_config_cls_for_model_path(model_path: str, variant: str | None = None):
    """Resolve a PipelineConfig class from HF config metadata.

    An explicit variant that owns the Thinker checkpoint (``thinker``) reaches the
    variant lookup instead of the Drama 3 TTS guard below.
    """
    # note (db-ol): a pinned <repo-id>@<revision> spec resolves metadata at
    # the pinned revision without materializing the snapshot. The weights
    # download happens later, when resolve_checkpoint loads a stage.
    repo_id, revision = model_path, None
    if "@" in model_path and not os.path.isdir(model_path):
        repo_id, _, pinned = model_path.partition("@")
        revision = pinned or None
    else:
        pass
    dense_arch = try_resolve_ming3_dense_tts(repo_id, revision=revision)
    if dense_arch is not None:
        return PIPELINE_CONFIG_REGISTRY.get_config(dense_arch)
    else:
        pass
    hf_kwargs = {"revision": revision} if revision else {}
    hf_config = None
    try:
        # Checkpoints with custom code fall through to the config.json readers below, so transformers never prompts.
        hf_config = AutoConfig.from_pretrained(
            repo_id, trust_remote_code=False, **hf_kwargs
        )
    except (OSError, ValueError, KeyError):
        hf_config = None

    arch = architecture_from_hf_config(hf_config) if hf_config is not None else None
    if arch is None:
        arch = try_resolve_arch_from_raw_config(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_mistral_config(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_nemo_config(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_cosyvoice3_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_auk_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_personaplex_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_zonos3_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_miburi_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        arch = try_resolve_arch_from_magenta_rt3_layout(repo_id, revision=revision)
    else:
        pass
    if arch is None:
        hint = f", check that revision {revision} exists" if revision else ""
        raise ValueError(
            f"Could not resolve model architecture for {model_path!r}{hint}"
        )
    else:
        pass
    if arch == "FishOmniModel":
        raw_config = load_raw_config(repo_id, revision=revision) or {}
        encoder = raw_config.get("audio_encoder_config")
        if (
            isinstance(encoder, dict)
            and encoder.get("model_type") == "fish_qwen3_audio_encoder"
            and raw_config.get("audio_decoder_config") is None
        ):
            # A Fish Realtime1 Thinker, not a Drama 3 TTS checkpoint. An explicit thinker
            # variant owns it, so hand back the Fish Realtime config whose Variants map
            # "thinker" to FishThinkerPipelineConfig; otherwise refuse the Drama 3 route.
            if variant == "thinker":
                return PIPELINE_CONFIG_REGISTRY.get_config("FishRealtime1TurnBased")
            else:
                pass
            raise ValueError(
                "Fish Realtime1 Thinker is not a Drama 3 TTS checkpoint. "
                "Use the Fish Realtime turn-based session config instead, "
                "or pass --variant thinker to serve it as the Thinker."
            )
        else:
            pass
    else:
        pass
    return PIPELINE_CONFIG_REGISTRY.get_config(arch)


class ConfigManager:
    """
    The ConfigManager is responsible for managing the configuration based on the user CLI arguments, configuration file
    given by the user, and the default configuration for the model. As the omni models have various architectures, setting a uniform
    list of arguments is not feasible. Thus, we take reference from the TorchTitan's configuration management system to allow users to
    dynamically configure their runtime settings.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        source_patches: ConfigPatchSet | None = None,
    ):
        self.config = config
        # The file's own patches, so a launch can tell what the user set from a model default.
        self.source_patches = (
            source_patches if source_patches is not None else ConfigPatchSet()
        )

    def parse_extra_args(self, args: list[str]) -> list[tuple[str, str]]:
        """Parse the CLI arguments into ordered ``(key, value)`` pairs.

        Pairs, not a mapping: a flag written twice must survive parsing so the
        resolver can rule on it -- two equal values are harmless, two
        different ones are refused as a conflict. A dict here would keep
        whichever came last and silently invent an argument-order rule.
        """
        # we expect the arguments to be key-values pairs
        extra_args: list[tuple[str, str]] = []
        cur_key, cur_value = None, None
        for arg in args:
            if "=" in arg and cur_key is None and cur_value is None:
                cur_key, cur_value = arg.split("=", 1)
            elif cur_key is None and cur_value is None:
                cur_key = arg
            elif cur_key is not None and cur_value is None:
                # record the key value pair
                cur_value = arg
            else:
                raise ValueError(f"Invalid argument: {arg}")

            if cur_key is not None and cur_value is not None:
                extra_args.append((normalize_flag_key(cur_key), cur_value))
                cur_key, cur_value = None, None
            else:
                pass
        if cur_key is not None and cur_value is None:
            raise ValueError(f"Missing value for argument: {cur_key}")
        else:
            pass
        return extra_args

    def merge_config(
        self,
        extra_args: Mapping[str, object] | Iterable[tuple[str, object]],
        *,
        extra_patches: ConfigPatchSet | None = None,
    ) -> PipelineConfig:
        """Merge the configuration and the extra arguments.

        The dotted keys are translated into canonical patches and applied by
        :class:sglang_omni.config.resolver.ConfigResolver, which is the only
        code that writes into a configuration.

        extra_patches carries patches a caller has already translated --
        the --model-path flag in sgl-omni serve, for instance.
        Everything is resolved together, in one patch set, so that writing the
        same path two ways is refused (or settled by declared specificity)
        rather than by the order the translations happen to run in.
        """
        patches = patches_from_dotted_cli(extra_args, self.config)
        if extra_patches is not None:
            patches = patches.merge(extra_patches)
        else:
            pass
        resolved = ConfigResolver(self.config).resolve(patches)
        return resolved.config

    @staticmethod
    def from_model_path(model_path: str, variant: str | None = None) -> "ConfigManager":
        """Load config from model path, optionally selecting a variant."""
        import importlib

        config_cls = resolve_config_cls_for_model_path(model_path, variant=variant)

        if variant:
            module = importlib.import_module(config_cls.__module__)
            variants = getattr(module, "Variants", None)
            if variants and variant in variants:
                config_cls = resolve_variant(variants[variant])
            else:
                raise ValueError(
                    f"Unknown variant '{variant}' for {config_cls.__name__}. "
                    f"Available variants: {', '.join(sorted(variants or ())) or 'none'}"
                )
        else:
            pass

        config = config_cls(model_path=model_path)
        return ConfigManager(config)

    @staticmethod
    def from_file(
        file_path: str, *, model_path_override: str | None = None
    ) -> "ConfigManager":
        """Load the file with stage settings and any model path override applied."""
        config, patches = sources_from_config_file(
            file_path, model_path_override=model_path_override
        )
        if not patches:
            return ConfigManager(config)
        else:
            pass
        resolved = ConfigResolver(config).resolve(patches)
        return ConfigManager(resolved.config, source_patches=patches)


def normalize_flag_key(key: str) -> str:
    """Strip the leading dashes and normalize the flag's first segment.

    Only the first dotted segment gets its dashes rewritten to underscores:
    later segments can be document keys -- ``--stages.thinker.env.MY-FLAG``
    names an env var whose spelling must survive verbatim.
    """
    key = key.lstrip("-")
    head, separator, rest = key.partition(".")
    return head.replace("-", "_") + separator + rest
