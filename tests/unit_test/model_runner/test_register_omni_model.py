# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
from types import SimpleNamespace
from unittest import mock

import pytest
import sglang.srt.models.registry as registry_mod

import sglang_omni.model_runner.sglang_model_runner as runner_mod
import sglang_omni.models.ming_omni.registration as ming_registration_mod


def test_register_omni_model_skips_unimportable(monkeypatch):
    registry = SimpleNamespace(models={})
    monkeypatch.setattr(registry_mod, "ModelRegistry", registry)

    def fake_import(name, *args, **kwargs):
        if "higgs_tts" in name:
            raise ModuleNotFoundError(
                "No module named 'qwen_vl_utils'", name="qwen_vl_utils"
            )
        return mock.MagicMock()

    def fail_ming_model_registry():
        raise ModuleNotFoundError("No module named 'flashinfer'", name="flashinfer")

    monkeypatch.setattr(importlib, "import_module", fake_import)
    monkeypatch.setattr(
        ming_registration_mod, "register_ming_model_registry", fail_ming_model_registry
    )

    runner_mod.SGLModelRunner.register_omni_model(object())

    assert "MossTTSDelaySGLangModel" in registry.models
    assert "VoxCPMSGLangModel" in registry.models
    assert "VoxCPM2SGLangModel" in registry.models
    assert "HiggsMultimodalQwen3ForConditionalGeneration" not in registry.models


def test_register_omni_model_raises_on_sglang_import_error(monkeypatch):
    """A model module that fails on a missing serving-stack name raises instead of being skipped."""
    registry = SimpleNamespace(models={})
    monkeypatch.setattr(registry_mod, "ModelRegistry", registry)

    def fake_import(module_path, *args, **kwargs):
        if "nemotron_transcribe" in module_path:
            raise ImportError(
                "cannot import name 'add_prefix' from 'sglang.srt.utils'",
                name="sglang.srt.utils",
            )
        return mock.MagicMock()

    monkeypatch.setattr(importlib, "import_module", fake_import)

    with pytest.raises(ImportError, match="add_prefix"):
        runner_mod.SGLModelRunner.register_omni_model(object())


def test_register_omni_model_raises_on_sglang_import_error_in_ming_registration(
    monkeypatch,
):
    """A Ming-Omni config registration that fails on a missing serving-stack module raises instead of being skipped."""
    monkeypatch.setattr(registry_mod, "ModelRegistry", SimpleNamespace(models={}))
    monkeypatch.setattr(
        importlib, "import_module", lambda module_path: mock.MagicMock()
    )

    def fail_ming_hf_config():
        raise ModuleNotFoundError(
            "No module named 'sglang.srt.utils.hf_transformers'",
            name="sglang.srt.utils.hf_transformers",
        )

    monkeypatch.setattr(
        ming_registration_mod, "register_ming_hf_config", fail_ming_hf_config
    )

    with pytest.raises(ModuleNotFoundError, match="hf_transformers"):
        runner_mod.SGLModelRunner.register_omni_model(object())
