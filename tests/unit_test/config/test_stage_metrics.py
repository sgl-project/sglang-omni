# SPDX-License-Identifier: Apache-2.0

import pytest

from sglang_omni.config.runtime import (
    apply_engine_writes,
    metrics_label_engine_writes,
    resolve_stage_typed_kwargs,
)
from sglang_omni.config.schema import PipelineConfig, ProcessConfig
from sglang_omni.config.topology import compile_logical_processes
from sglang_omni.pipeline.replicas import expand_replica_stages


@pytest.mark.parametrize(
    ("num_replicas", "enable_metrics", "expected_labels"),
    [
        (
            2,
            True,
            {
                "thinker@r0": {
                    "stage": "thinker",
                    "stage_replica": "0",
                    "team": "audio",
                },
                "thinker@r1": {
                    "stage": "thinker",
                    "stage_replica": "1",
                    "team": "audio",
                },
            },
        ),
        (1, True, {"thinker": {"stage": "thinker", "team": "audio"}}),
        (2, False, {"thinker@r0": {"team": "audio"}, "thinker@r1": {"team": "audio"}}),
    ],
    ids=["replicated", "single", "disabled"],
)
def test_stage_factory_metrics_labels(
    pipeline_config: PipelineConfig,
    num_replicas: int,
    enable_metrics: bool,
    expected_labels: dict[str, dict[str, str]],
) -> None:
    config = pipeline_config.model_copy(
        update={"processes": {"gen": ProcessConfig(num_replicas=num_replicas)}}
    )
    custom_labels = {"team": "audio"}
    if num_replicas > 1 and enable_metrics:
        custom_labels["stage_replica"] = "shared"
    else:
        pass
    config = apply_engine_writes(
        config,
        {
            "stages.thinker.engine.enable_metrics": enable_metrics,
            "stages.thinker.engine.extra_metric_labels": custom_labels,
        },
    )
    config = apply_engine_writes(config, metrics_label_engine_writes(config))
    process_plan, stages = compile_logical_processes(config)
    expanded, _ = expand_replica_stages(stages, process_plan)

    labels = {
        stage.name: resolve_stage_typed_kwargs(stage)["server_args_overrides"][
            "extra_metric_labels"
        ]
        for stage in expanded
        if stage.engine is not None
    }

    assert labels == expected_labels
