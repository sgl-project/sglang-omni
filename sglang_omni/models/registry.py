import importlib
import logging
import pkgutil
import re
from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import AbstractSet

from sglang_omni.config import PipelineConfig

logger = logging.getLogger(__name__)


def iter_config_architectures(config_cls: type[PipelineConfig]) -> list[str]:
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


def resolve_variant(variant: type[PipelineConfig] | str) -> type[PipelineConfig]:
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


def variant_name(variant: type[PipelineConfig] | str) -> str:
    return variant.rpartition(":")[2] if isinstance(variant, str) else variant.__name__


def import_config_cls(
    name: str, config_path: str, strict: bool = False
) -> type[PipelineConfig] | None:
    """Import one model package and return its config's EntryClass.

    Returns None when the package has no config module, or when it fails to
    import and strict is off.
    """
    try:
        importlib.import_module(name)
    except Exception as exc:
        if strict:
            raise
        else:
            pass
        logger.warning(f"Ignore import error when loading {name}: {exc}")
        return None
    config_module_name = f"{name}.{config_path}"
    try:
        config_module = importlib.import_module(config_module_name)
    except ImportError as exc:
        if strict:
            raise
        else:
            pass
        if isinstance(exc, ModuleNotFoundError) and exc.name == config_module_name:
            logger.debug(f"Skipping {name}: no submodule {config_path}")
        else:
            logger.warning(
                f"Ignore import error when loading {config_module_name}: {exc}"
            )
        return None
    if not hasattr(config_module, "EntryClass"):
        raise AssertionError(
            f"Config module {config_module_name} must have an EntryClass"
        )
    else:
        pass
    return config_module.EntryClass


@lru_cache()
def import_pipeline_configs(
    package_name: str, config_path: str, strict: bool = False
) -> dict[str, type[PipelineConfig]]:
    # Import the package first so pkgutil can enumerate its model subpackages.
    package = importlib.import_module(package_name)
    model_arch_to_config_cls = {}

    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            continue
        else:
            pass
        config_cls = import_config_cls(name, config_path, strict)
        if config_cls is None:
            continue
        else:
            pass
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


def iter_packages_mentioning(
    package_name: str, config_path: str, word: str
) -> Iterator[str]:
    """Yield the model packages whose source contains word, without importing them.

    Packages that mention it in their config module come first, then those that
    mention it in another file, such as an architecture constant in hf_config.
    """
    pattern = re.compile(rf"(?<!\w){re.escape(word)}(?!\w)")

    def mentions(path: Path) -> bool:
        return (
            pattern.search(path.read_text(encoding="utf-8", errors="ignore"))
            is not None
        )

    package = importlib.import_module(package_name)
    remaining: list[tuple[str, Path]] = []
    for finder, name, ispkg in pkgutil.iter_modules(package.__path__):
        config_file = Path(finder.path, name, *config_path.split(".")).with_suffix(
            ".py"
        )
        if not ispkg or not config_file.is_file():
            continue
        else:
            pass
        if mentions(config_file):
            yield f"{package_name}.{name}"
        else:
            remaining.append((f"{package_name}.{name}", Path(finder.path, name)))
    for name, directory in remaining:
        if any(mentions(path) for path in directory.rglob("*.py")):
            yield name
        else:
            pass


class LazyConfigMap(MutableMapping):
    """Architecture to config class, importing model packages only when needed.

    A lookup imports the packages whose source mentions the architecture until
    one declares it, and imports every package only when none does. The source
    search only decides what to import first: the imported config class decides
    the result, so a new model needs no registration. Iterating imports every
    package. Entries set directly take precedence.
    """

    def __init__(self, package_name: str, config_path: str) -> None:
        self.package_name = package_name
        self.config_path = config_path
        self.loaded: dict[str, type[PipelineConfig]] = {}
        self.all_loaded = False

    def import_mentioning(self, word: str) -> Iterator[type[PipelineConfig]]:
        """Import the packages that mention word one by one, yielding their configs."""
        if self.all_loaded:
            return
        else:
            pass
        for name in iter_packages_mentioning(self.package_name, self.config_path, word):
            config_cls = import_config_cls(name, self.config_path)
            if config_cls is None:
                continue
            else:
                pass
            for arch in iter_config_architectures(config_cls):
                yield self.loaded.setdefault(arch, config_cls)

    def import_all(self) -> None:
        if self.all_loaded:
            return
        else:
            pass
        configs = import_pipeline_configs(self.package_name, self.config_path)
        self.loaded = {**configs, **self.loaded}
        self.all_loaded = True

    def __getitem__(self, arch: str) -> type[PipelineConfig]:
        if arch in self.loaded:
            return self.loaded[arch]
        else:
            pass
        for _ in self.import_mentioning(arch):
            if arch in self.loaded:
                return self.loaded[arch]
            else:
                pass
        self.import_all()
        return self.loaded[arch]

    def __setitem__(self, arch: str, config_cls: type[PipelineConfig]) -> None:
        self.loaded[arch] = config_cls

    def __delitem__(self, arch: str) -> None:
        # note (panxyz123): Load everything first, so a later lookup does not import the deleted entry again.
        self.import_all()
        del self.loaded[arch]

    def __iter__(self) -> Iterator[str]:
        self.import_all()
        return iter(self.loaded)

    def __len__(self) -> int:
        self.import_all()
        return len(self.loaded)


@dataclass
class PipelineConfigRegistry:
    configs: MutableMapping[str, type[PipelineConfig]] = field(default_factory=dict)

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

    def get_config(self, arch: str) -> type[PipelineConfig]:
        if arch not in self.configs:
            raise ValueError(
                f"Config for {arch} not found in the pipeline config registry"
            )
        else:
            pass
        return self.configs[arch]

    def get_config_cls_by_name(self, name: str) -> type[PipelineConfig]:
        if isinstance(self.configs, LazyConfigMap):
            candidates = chain(
                self.configs.import_mentioning(name), self.configs.values()
            )
        else:
            candidates = self.configs.values()
        for config_cls in candidates:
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


PIPELINE_CONFIG_REGISTRY = PipelineConfigRegistry(
    configs=LazyConfigMap("sglang_omni.models", "config")
)
