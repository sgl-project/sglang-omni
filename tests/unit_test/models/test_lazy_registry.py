"""Registry lookups import only the model they need, and return what a full import returns."""

import importlib
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from sglang_omni.models.registry import (
    PIPELINE_CONFIG_REGISTRY,
    LazyConfigMap,
    PipelineConfigRegistry,
    import_pipeline_configs,
    variant_name,
)

HEAVY_MODULES = ("torch", "transformers", "torchaudio", "scipy", "sklearn")


def run_python(code: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_every_lookup_returns_the_class_a_full_import_returns() -> None:
    eager = import_pipeline_configs("sglang_omni.models", "config")
    eager_registry = PipelineConfigRegistry(configs=dict(eager))
    names: set[str] = set()
    for arch, config_cls in eager.items():
        # note (panxyz123): A new map per lookup, so each one goes through the source search instead of reusing an earlier result.
        lazy = LazyConfigMap("sglang_omni.models", "config")
        assert lazy[arch] is config_cls
        names.add(config_cls.__name__)
        variants = getattr(
            importlib.import_module(config_cls.__module__), "Variants", {}
        )
        names.update(variant_name(variant) for variant in variants.values())
    for name in sorted(names):
        lazy_registry = PipelineConfigRegistry(
            configs=LazyConfigMap("sglang_omni.models", "config")
        )
        assert lazy_registry.get_config_cls_by_name(
            name
        ) is eager_registry.get_config_cls_by_name(name)
    assert list(LazyConfigMap("sglang_omni.models", "config")) == list(eager)
    assert set(PIPELINE_CONFIG_REGISTRY.get_supported_archs()) == set(eager)


def test_importing_the_registry_imports_no_model_package_or_heavy_library() -> None:
    loaded = run_python(
        f"""
        import json, sys
        import sglang_omni.models.registry
        print(json.dumps({{
            "heavy": [m for m in {HEAVY_MODULES!r} if m in sys.modules],
            "model_packages": sorted(
                m for m in sys.modules
                if m.startswith("sglang_omni.models.")
                and m != "sglang_omni.models.registry"
            ),
        }}))
        """
    )
    assert loaded == {"heavy": [], "model_packages": []}


def test_a_lookup_does_not_import_unrelated_model_packages() -> None:
    loaded = run_python(
        """
        import json, sys
        from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
        config_cls = PIPELINE_CONFIG_REGISTRY.get_config("Qwen3ASRForConditionalGeneration")
        print(json.dumps({
            "module": config_cls.__module__,
            "unrelated": sorted(
                m for m in ("firered_tts3", "ming_omni", "moss_transcribe_diarize")
                if f"sglang_omni.models.{m}" in sys.modules
            ),
        }))
        """
    )
    assert loaded == {"module": "sglang_omni.models.qwen3_asr.config", "unrelated": []}


@pytest.fixture
def model_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request):
    """A package of small models, declared in the ways the real ones are."""
    package_name = "lazy_models_" + re.sub(r"\W", "_", request.node.name)
    files = {
        "__init__.py": "",
        "literal/__init__.py": "",
        "literal/config.py": """
            class LiteralConfig:
                architecture = "LiteralModel"
                architecture_aliases = ("Literal-Alias",)
            class LiteralVariant(LiteralConfig):
                pass
            EntryClass = LiteralConfig
            Variants = {"small": LiteralVariant}
        """,
        "constant/__init__.py": "",
        "constant/hf_config.py": 'ARCHITECTURE = "ConstantModel"',
        "constant/config.py": f"""
            from {package_name}.constant.hf_config import ARCHITECTURE
            class ConstantConfig:
                architecture = ARCHITECTURE
            EntryClass = ConstantConfig
        """,
        "computed/__init__.py": "",
        "computed/config.py": """
            class ComputedConfig:
                architecture = "Computed" + "Model"
            EntryClass = ComputedConfig
        """,
        "a_mention/__init__.py": "",
        "a_mention/config.py": """
            # Shares its checkpoint format with LiteralModel.
            class MentionConfig:
                architecture = "MentionModel"
            EntryClass = MentionConfig
        """,
        "broken/__init__.py": 'raise RuntimeError("broken")',
        "broken/config.py": """
            class BrokenConfig:
                architecture = "BrokenModel"
            EntryClass = BrokenConfig
        """,
        "no_config/__init__.py": "",
    }
    for name, text in files.items():
        path = tmp_path / package_name / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package_name
    for module in [m for m in sys.modules if m.split(".")[0] == package_name]:
        del sys.modules[module]


def imported_models(package_name: str) -> set[str]:
    return {m.split(".")[1] for m in sys.modules if m.startswith(f"{package_name}.")}


@pytest.mark.parametrize(
    ("arch", "config_name", "imported"),
    [
        ("LiteralModel", "LiteralConfig", {"a_mention", "literal"}),
        ("Literal-Alias", "LiteralConfig", {"literal"}),
        ("ConstantModel", "ConstantConfig", {"constant"}),
        (
            "ComputedModel",
            "ComputedConfig",
            {"a_mention", "computed", "constant", "literal", "no_config"},
        ),
    ],
)
def test_a_model_is_found_without_being_registered_anywhere(
    model_packages: str, arch: str, config_name: str, imported: set[str]
) -> None:
    registry = PipelineConfigRegistry(configs=LazyConfigMap(model_packages, "config"))
    assert registry.get_config(arch).__name__ == config_name
    assert imported_models(model_packages) == imported


def test_a_config_class_name_imports_only_its_package(model_packages: str) -> None:
    registry = PipelineConfigRegistry(configs=LazyConfigMap(model_packages, "config"))
    assert (
        registry.get_config_cls_by_name("LiteralVariant").__name__ == "LiteralVariant"
    )
    assert imported_models(model_packages) == {"literal"}


@pytest.mark.parametrize("arch", ["BrokenModel", "UnknownModel"])
def test_a_missing_or_broken_model_is_reported_as_not_found(
    model_packages: str, arch: str
) -> None:
    registry = PipelineConfigRegistry(configs=LazyConfigMap(model_packages, "config"))
    with pytest.raises(ValueError, match=f"{arch} not found"):
        registry.get_config(arch)
    assert registry.get_config("LiteralModel").__name__ == "LiteralConfig"


def test_entries_set_directly_take_precedence_and_can_be_deleted(
    model_packages: str,
) -> None:
    class Override:
        architecture = "LiteralModel"

    registry = PipelineConfigRegistry(configs=LazyConfigMap(model_packages, "config"))
    registry.configs["LiteralModel"] = Override
    assert registry.get_config("LiteralModel") is Override
    assert "LiteralModel" in list(registry.configs)
    assert registry.get_config("LiteralModel") is Override
    del registry.configs["LiteralModel"]
    assert "LiteralModel" not in registry.configs


@pytest.mark.parametrize("package", ["higgs_tts", "moss_transcribe_diarize"])
def test_a_checkpoint_of_a_model_type_registered_at_package_import_still_resolves(
    package: str, tmp_path: Path
) -> None:
    # note (panxyz123): These packages register their HF model_type with AutoConfig when imported. The registry no longer imports them before the architecture is read, so AutoConfig rejects the type and the architecture comes from the raw config.json.
    config_cls = importlib.import_module(
        f"sglang_omni.models.{package}.config"
    ).EntryClass
    hf_config_module = importlib.import_module(
        f"sglang_omni.models.{package}.hf_config"
    )
    model_type = next(
        value.model_type
        for value in vars(hf_config_module).values()
        if isinstance(value, type)
        and value.__module__ == hf_config_module.__name__
        and getattr(value, "model_type", "")
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": model_type, "architectures": [config_cls.architecture]}
        )
    )
    resolved = run_python(
        f"""
        import json, sys
        from sglang_omni.config.manager import resolve_config_cls_for_model_path
        imported_before = "sglang_omni.models.{package}" in sys.modules
        config_cls = resolve_config_cls_for_model_path({str(tmp_path)!r})
        print(json.dumps({{
            "imported_before": imported_before,
            "config_cls": f"{{config_cls.__module__}}:{{config_cls.__name__}}",
        }}))
        """
    )
    assert resolved == {
        "imported_before": False,
        "config_cls": f"{config_cls.__module__}:{config_cls.__name__}",
    }


@pytest.mark.parametrize("sglang_installed", [True, False])
def test_a_model_path_resolves_with_and_without_sglang(
    sglang_installed: bool, tmp_path: Path
) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dots_tts",
                "architectures": ["DotsTTSForConditionalGeneration"],
            }
        )
    )
    resolved = run_python(
        f"""
        import json, sys
        if not {sglang_installed}:
            sys.modules["sglang"] = None  # makes "import sglang" raise ImportError
        from sglang_omni.config.manager import resolve_config_cls_for_model_path
        imported_with_manager = "sglang.srt.configs" in sys.modules
        config_cls = resolve_config_cls_for_model_path({str(tmp_path)!r})
        print(json.dumps({{
            "module": config_cls.__module__,
            "imported_with_manager": imported_with_manager,
            "imported_to_resolve": "sglang.srt.configs" in sys.modules,
        }}))
        """
    )
    assert resolved == {
        "module": "sglang_omni.models.dots_tts.config",
        "imported_with_manager": False,
        "imported_to_resolve": sglang_installed,
    }
