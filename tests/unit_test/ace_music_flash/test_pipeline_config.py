import json

from sglang_omni.config.manager import resolve_config_cls_for_model_path
from sglang_omni.models.ace_music_flash.config import AceMusicFlashPipelineConfig


def test_root_manifest_resolves_the_ace_music_pipeline(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model": "ace-music-v1-flash",
                "components": {"lm": {}, "dit": {}, "decoder": {}},
            }
        ),
        encoding="utf-8",
    )

    assert (
        resolve_config_cls_for_model_path(str(tmp_path)) is AceMusicFlashPipelineConfig
    )


def test_other_component_manifest_does_not_resolve_as_ace_music(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model": "another-model",
                "components": {"lm": {}, "dit": {}, "decoder": {}},
            }
        ),
        encoding="utf-8",
    )

    try:
        resolve_config_cls_for_model_path(str(tmp_path))
    except ValueError as error:
        assert "Could not resolve model architecture" in str(error)
    else:
        raise AssertionError("a different component manifest resolved as ACE Music")


def test_pipeline_defaults_enable_acoustic_graphs_without_speculation():
    config = AceMusicFlashPipelineConfig(model_path="/tmp/ace-music")

    assert config.stages[1].factory.use_cudagraph
    assert "speculative_algorithm" not in config.stages[0].engine.overrides()
