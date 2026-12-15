import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from functools import lru_cache
from typing import AbstractSet, Dict, Type

from sglang_omni.config import PipelineConfig

logger = logging.getLogger(__name__)


def iter_config_architectures(config_cls: Type[PipelineConfig]) -> list[str]:
    architectures: list[str] = []
    seen: set[str] = set()
    aliases = getattr(config_cls, "architecture_aliases", ())
    if isinstance(aliases, str):
        aliases = (aliases,)
    else:
        pass
    for arch in (getattr(config_cls, "architecture", None), *tuple(aliases or ())):
        if not arch or arch in seen:
            continue
        else:
            pass
        architectures.append(arch)
        seen.add(arch)
    return architectures


def resolve_variant(variant: Type[PipelineConfig] | str) -> Type[PipelineConfig]:
    """Return the config class of a Variants entry.

    An entry is a config class, or a "module:Class" path that is imported
    only when that variant is selected, so a variant with modules of its own
    adds nothing to other models' imports.
    """
    if isinstance(variant, str):
        module_name, _, class_name = variant.partition(":")
        return getattr(importlib.import_module(module_name), class_name)
    else:
        return variant


def variant_name(variant: Type[PipelineConfig] | str) -> str:
    return variant.rpartition(":")[2] if isinstance(variant, str) else variant.__name__


@lru_cache()
def import_pipeline_configs(
    package_name: str, config_path: str, strict: bool = False
) -> Dict[str, Type[PipelineConfig]]:
    # Import the package first so pkgutil can enumerate its model subpackages.
    package = importlib.import_module(package_name)
    model_arch_to_config_cls = {}

    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            continue
        else:
            pass
        try:
            importlib.import_module(name)
        except Exception as exc:
            if strict:
                raise
            else:
                pass
            logger.warning(f"Ignore import error when loading {name}: {exc}")
            continue
        config_module_name = f"{name}.{config_path}"
        try:
            config_module = importlib.import_module(config_module_name)
        except ModuleNotFoundError as exc:
            if exc.name == config_module_name:
                if strict:
                    raise
                else:
                    pass
                logger.debug(f"Skipping {name}: no submodule {config_path}")
                continue
            else:
                pass
            if strict:
                raise
            else:
                pass
            logger.warning(
                f"Ignore import error when loading {config_module_name}: {exc}"
            )
            continue
        except ImportError as exc:
            if strict:
                raise
            else:
                pass
            logger.warning(
                f"Ignore import error when loading {config_module_name}: {exc}"
            )
            continue
        if not hasattr(config_module, "EntryClass"):
            raise AssertionError(
                f"Config module {name}.{config_path} must have an EntryClass"
            )
        else:
            pass
        # A family package may expose several pipeline classes, one per
        # architecture, in addition to its default EntryClass.
        entry_classes = getattr(config_module, "EntryClasses", None)
        if entry_classes is None:
            entry_classes = (config_module.EntryClass,)
        else:
            pass
        for config_cls in entry_classes:
            for arch in iter_config_architectures(config_cls):
                existing_config_cls = model_arch_to_config_cls.get(arch)
                if (
                    existing_config_cls is not None
                    and existing_config_cls is not config_cls
                ):
                    raise ValueError(
                        f"Config for architecture {arch} is registered by both "
                        f"{existing_config_cls.__module__}.{existing_config_cls.__name__} "
                        f"and {config_cls.__module__}.{config_cls.__name__}"
                    )
                else:
                    pass
                model_arch_to_config_cls[arch] = config_cls
    return model_arch_to_config_cls


@dataclass
class PipelineConfigRegistry:
    configs: Dict[str, Type[PipelineConfig]] = field(default_factory=dict)

    def register_config(
        self,
        package_name: str,
        config_path: str = "config",
        overwrite: bool = False,
        strict: bool = False,
    ) -> None:
        pipeline_configs = import_pipeline_configs(package_name, config_path, strict)

        if overwrite:
            self.configs.update(pipeline_configs)
        else:
            for arch, cfg_cls in pipeline_configs.items():
                if arch in self.configs:
                    raise ValueError(
                        f"Config for {arch} already registered in the pipeline config registry"
                    )
                else:
                    self.configs[arch] = cfg_cls

    def get_supported_archs(self) -> AbstractSet[str]:
        return self.configs.keys()

    def get_config(self, arch: str) -> Type[PipelineConfig]:
        if arch not in self.configs:
            raise ValueError(
                f"Config for {arch} not found in the pipeline config registry"
            )
        else:
            pass
        return self.configs[arch]

    def get_config_cls_by_name(self, name: str) -> Type[PipelineConfig]:
        for config_cls in self.configs.values():
            if config_cls.__name__ == name:
                return config_cls
            else:
                pass
            config_module = importlib.import_module(config_cls.__module__)
            variants = getattr(config_module, "Variants", {})
            for variant in variants.values():
                if variant_name(variant) == name:
                    return resolve_variant(variant)
                else:
                    pass
        raise ValueError(
            f"Config class {name} not found in the pipeline config registry"
        )


PIPELINE_CONFIG_REGISTRY = PipelineConfigRegistry()
PIPELINE_CONFIG_REGISTRY.register_config("sglang_omni.models", "config")
