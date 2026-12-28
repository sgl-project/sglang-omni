# Config

SGLang-Omni uses declarative config as the contract between model-specific
pipeline definitions and the model-agnostic runtime. `PipelineConfig` describes
the whole pipeline: model path, stage list, endpoints, and relay backend.
`StageConfig` describes one logical stage: how to construct it, where it runs,
where its normal results go, and whether it participates in fan-in or streaming
edges.

The config layer is intentionally static. It should make topology, placement,
and stage construction visible before the runtime starts; request-time behavior
belongs in stages, schedulers, model runners, and model-local payload logic.

## Declarative Config

Pipelines are declared with `PipelineConfig` and `StageConfig` in the model's
`config.py`. Stage topology — which stages exist, how they route, where
requests enter — lives here and only here; config files and CLI flags override
settings on these stages but never add or remove them.

Example:

```python
# Every non-TP stage must declare `process` explicitly — there is no implicit
# default. Each stage below runs in its own OS process; multiple stages can
# share an OS process by giving them the same `process` value (see
# `Qwen3OmniSpeechColocatedPipelineConfig` for that pattern).
stages = [
    StageConfig(
        name="preprocessing",
        process="preprocessing",
        factory_path="...create_preprocessing_executor",
        next=["image_encoder", "audio_encoder", "mm_aggregate"],
        project_payload={
            "image_encoder": "...project_preprocessing_to_image_encoder",
            "audio_encoder": "...project_preprocessing_to_audio_encoder",
            "mm_aggregate": "...project_preprocessing_to_mm_aggregate",
        },
    ),
    StageConfig(
        name="mm_aggregate",
        process="mm_aggregate",
        factory_path="...create_aggregate_executor",
        wait_for=["preprocessing", "image_encoder", "audio_encoder"],
        merge_fn="...merge_for_thinker",
        next="thinker",
    ),
    EngineStageConfig(               # drives an SGLang engine, so engine.* exists
        name="thinker",
        process="thinker",
        factory_path="...create_sglang_thinker_executor_from_config",
        factory=FactoryArgs(max_seq_len=8192),
        gpu=0,
        next=["decode", "talker_ar"],
        stream_to=["talker_ar"],
    ),
    StageConfig(
        name="decode",
        process="decode",
        factory_path="...create_decode_executor",
        terminal=True,
    ),
]
```

## Consumer Groups

Stage settings are grouped by the module that consumes them:

| Group | Consumer | Examples |
| --- | --- | --- |
| stage top level | parent process: placement, process planning, wiring | `gpu`, `tp_size`, `process`, `gpu_memory_fraction` |
| `engine.*` | SGLang `ServerArgs` (only on `EngineStageConfig` stages) | `mem_fraction_static`, `max_running_requests`, `disable_cuda_graph` |
| `factory.*` | the stage factory's signature | `dtype`, `max_seq_len`, `max_concurrency`, `enable_async_decode` |

Each group declares its commonly tuned fields, which validate eagerly. **Any
other key passes through untouched**: the group vocabularies belong to their
consumers, so the entry side never format-checks unknown keys. A free-form
`factory.*` key reaches the stage factory under its own name; a free-form
`engine.*` key travels in the `server_args_overrides` mapping to SGLang,
which rules on it. This is how factory-specific knobs are passed — what used
to be a `factory_args` entry is now written under `factory.*`:

```yaml
stages:
  latent_engine:
    factory:
      num_steps: 4          # not a declared FactoryArgs field; passed to the
                            # factory as num_steps=4, validated by its signature
```

A value the factory does not accept is an error at stage construction, not a
silent no-op.

`engine.disable_speculative_decoding: true` never reaches SGLang. It drops
every `speculative_*` key from the stage's `engine.*` block, whether the
model's defaults, a config file or the CLI set it, so one setting turns off
the stage's draft.

The switch relies on one rule: a stage's draft is set only through its
`engine.speculative_*` keys, and its engine builder reads the draft from the
overrides, as every current draft does. A draft set under `factory.*`, or
turned on by an engine builder's own defaults, would stay on. A new drafter
follows the same rule, including one that is the model's own code rather than
an SGLang draft worker.

Every published draft a stage serves has one entry in
`sglang_omni/speculative/draft_registry.py`: the draft repo, its full
revision, the algorithm and its other `speculative_*` settings, the license
and whether the model turns it on by default. A draft whose model card states
no license stays off by default. No two entries share a draft repo. A stage
can have several drafts of one algorithm, and at most one of them is on by
default on each platform. A stage that names a registry draft without a `speculative_draft_model_revision` key
loads the entry's revision. A revision the stage sets wins, and `none` loads
the repo's default branch. A cookbook command, an example config or a model's
defaults that serve the draft give that entry's algorithm, draft repo and
settings. They leave the revision out, and a revision they do give must match
the entry. `sgl-omni serve` adds a default-on entry's draft after every
source is merged, so the model path and TP size that launch decide it. An
entry is default-on through `is_default_on` on CUDA and through
`is_default_on_xpu` on Intel XPU, and on no other platform. Its draft goes
only to that entry's model path, with or without an `@<revision>` pin, or a
Hugging Face cache snapshot of it, and only to a stage not placed on `cpu` with
`tp_size` 1, or at most the entry's `max_default_on_tp_size`, that sets neither `disable_speculative_decoding`,
`enable_mixed_chunk` nor a `speculative_algorithm` other than the entry's. An entry with
`max_default_on_running_requests` goes only to a stage whose
`max_running_requests` is set and at most that. An entry with
`min_default_on_gpu_memory_gib` goes only to a stage whose every GPU reports at
least that much total memory, reading the GPUs from its process's
`replica_devices` when those are set; a GPU whose memory cannot be read counts
as too small. Like the TP derivation, it
fills only the `speculative_*` keys no source set.
`sgl-omni config resolve` shows these keys and the engine block as written,
and the pinned revision is added when the stage's server args are built.
`tests/unit_test/speculative/test_draft_registry.py` checks these rules, so a
new draft adds its entry in the same change.

A model measured on one GPU model has an entry in `sglang_omni/mps/replica_profiles.py`: the model path, the GPU's NVML name and total memory, the replica count, the processes it replicates and the per-replica settings. `sgl-omni serve` applies the entry after every source is merged and before the default-on draft, for that entry's model path, with or without an `@<revision>` pin or as a Hugging Face cache snapshot, on a GPU whose NVML name matches and whose total memory is within 2%, where native MPS can start and no earlier run left MPS state a new launch cannot join, when every replicated process has a stage on that GPU and the replicas' reserved memory, fractions and byte reserves alike, is free. It writes the entry's settings, `processes.<name>.num_replicas` and `replica_devices` on the pipeline's GPU, and `mps: on` unless a source set `mps`. A source that writes anything under `processes`, `mps: off`, a stage's `process`, `tp_size`, `gpu_memory_fraction` or `total_reserve_bytes`, an engine's `mem_fraction_static`, `max_total_tokens` or `kv_cache_bytes`, or any setting of the entry keeps its own config, and the launch logs why. `sgl-omni config resolve` makes the same decision on the host it runs on, and `config explain` names the profile as the source of what it wrote. `tests/unit_test/mps/test_mps_replica_profiles.py` checks that every config in `examples/mps_dp/<gpu>/` is its model's entry at the file's replica count, so a new entry adds its measured configs in the same change.

## Setting Values: YAML and CLI

There are exactly two user-facing spellings of one path language.

**YAML** — the `stages:` mapping, keyed by stage name:

```yaml
config_cls: MossTTSPipelineConfig
model_path: OpenMOSS-Team/MOSS-TTS

stages:
  tts_engine:
    tp_size: 2
    engine:
      mem_fraction_static: 0.7
  vocoder:
    factory:
      dtype: bfloat16
```

Entries merge by name: a field the file does not write keeps the model's
default. Naming a stage the config class does not define is an error that
lists the real stage names.

**CLI** — dotted flags with the `stages.` prefix implied; the flag starts
from the stage name exactly as the mapping does:

```bash
sgl-omni serve --config omni.yaml \
    --tts_engine.tp_size 2 \
    --tts_engine.engine.mem_fraction_static 0.7 \
    --vocoder.factory.dtype bfloat16 \
    --vocoder.process vocoder
```

CLI text is coerced by the declared field type; free-form group keys fall
back to YAML scalar parsing (`true` → bool, `7` → int). Writing one path
twice at the same precedence is refused, never silently last-one-wins.
The command line outranks the config file; an explicit dotted path outranks
the broadcast flag below.

**Shared values** — the `shared:` selector list writes one value into several
stages at once:

```yaml
shared:
  - select:
      stages: [preprocessing, latent_engine]   # or engine: true, exclude: [...]
    factory:
      num_steps: 4
```

The entry expands to one patch per matched stage before resolution. An
explicit per-stage entry (under `stages:` or as a dotted flag) overrides the
expansion; two `shared` entries writing one leaf conflict.

**Broadcast flag** — `--mem-fraction-static 0.7` fans one value out to every
SGLang engine stage's `engine.mem_fraction_static`. It is the one convenience
flag left; a dotted per-stage spelling overrides it without being a conflict.

**Inspection** — `sgl-omni config resolve` prints the configuration a launch
with the same arguments would use (`--show config|diff|provenance`), and
`sgl-omni config explain PATH` names the source that set a value and what it
overrode. Both run the same merge as `serve`.

## Metrics

`engine.enable_metrics: true` on an SGLang engine stage makes `sgl-omni serve`
export that stage's scheduler metrics in Prometheus format at `/metrics`. To
turn it on for every engine stage:

```yaml
shared:
  - select:
      engine: true
    engine:
      enable_metrics: true
```

or per stage, `--thinker.engine.enable_metrics true`. Each engine series carries an `omni_stage` label with the logical stage name, besides SGLang's `model_name` and rank labels, so two stages of one model stay apart. The launch adds it whether it starts from `sgl-omni serve` or `launch_server`, other `extra_metric_labels` are kept but cannot replace `omni_stage`, and `sgl-omni config resolve` shows it.

The old Omni engine label `stage` is reserved for SGLang request phases and is ignored in `extra_metric_labels`; update existing engine metric selectors to use `omni_stage`.

For process replicas, the runtime sets `stage_replica` to the zero-based replica index. Filter by `omni_stage` to select the logical stage and by `stage_replica` to select an individual replica.

With a speculative draft, `sglang:spec_accept_length` is the mean number of
tokens each verify step keeps and `sglang:spec_accept_rate` the share of
proposed draft tokens accepted. SGLang updates these gauges each time it logs
decode stats (every 40 decode steps by default), so a falling acceptance
length shows a draft that has stopped paying off on the traffic it serves.

To enable SGLang Diffusion metrics for a native generation stage, add the switch to its factory settings. Replace `generation` with the name of the stage in your pipeline.

```yaml
stages:
  generation:
    factory:
      server_args_overrides:
        enable_metrics: true
```

Scrape the same `/metrics` endpoint for the worker's `sglang:diffusion_*` series. For example, `sglang:diffusion_requests_total{status="success",is_warmup="false"}` counts one successful request even when it produces multiple images. The worker supplies the original labels and histogram buckets. The `sglang:diffusion_stage_host_latency_seconds` histogram measures elapsed wall time on the host around each Diffusion pipeline stage, with the Diffusion stage name in its `stage` label.

Without `enable_metrics` on any stage, `/metrics` is not served.

The same stage switch also enables Omni HTTP-process speech playback metrics on that `/metrics` scrape for `POST /v1/audio/speech`.

| Metric | Type | Meaning |
| --- | --- | --- |
| `sglang_omni:audio_ttfp_seconds` | Histogram | Request arrival to the first successful streamed audio payload send, in seconds. |
| `sglang_omni:audio_rtf` | Histogram | Request arrival to final successful response send, divided by output audio duration after speed conversion and resampling. |
| `sglang_omni:audio_e2e_latency_seconds` | Histogram | Request arrival to the final successful audio response send, excluding subsequent cleanup, in seconds. |
| `sglang_omni:audio_duration_seconds` | Histogram | Generated audio duration after speed conversion and resampling, for responses the server finishes sending. |
| `sglang_omni:audio_chunk_interval_seconds` | Histogram | Wall-clock interval between successful streamed audio payload sends, in seconds. |
| `sglang_omni:audio_playback_underrun_seconds` | Histogram | Largest estimated playback-buffer underrun per completed stream with at least two non-empty audio chunks, in seconds. |
| `sglang_omni:audio_continuity_ok_total{threshold_ms}` | Counter | Completed streams with at least two non-empty audio chunks and a maximum underrun no larger than 50, 100, or 200 milliseconds. |

The RTF and E2E latency histograms carry a `stream="true|false"` label to separate streaming and non-streaming requests. RTF buckets include 0.02 and 0.05. Continuity counters export zero for all thresholds before any stream passes.


## `StageConfig` Reference

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | required | Unique stage identifier. Set by the config class; a config file addresses stages by name and never renames them. |
| `factory_path` | `str` | required | Dotted import path to the stage factory. |
| `engine` | `EngineArgs` or `None` | `None` | SGLang ServerArgs overrides. Exists only on `EngineStageConfig` stages; writing it elsewhere is a path error. |
| `factory` | `FactoryArgs` | empty | Constructor kwargs for the stage factory, passed by field name. Unknown keys pass through. |
| `next` | `str`, `list[str]`, or `None` | `None` | Static downstream stage or stages for normal result routing. |
| `terminal` | `bool` | `False` | Marks a stage as terminal; terminal results are sent to the coordinator. |
| `route_fn` | `str` or `None` | `None` | Dotted function path for request-aware result routing. The function receives `(request_id, stage_output)` and returns a downstream stage name or list of stage names. |
| `gpu` | `int`, `list[int]`, or `None` | `None` | GPU id for the stage. `None` means CPU placement. A list is used for tensor parallel ranks. |
| `tp_size` | `int` | `1` | Number of tensor-parallel ranks. Must match `len(gpu)` when `gpu` is a list. |
| `gpu_memory_fraction` | `float` or `None` | `None` | Per-stage-rank budget as a fraction of total physical GPU memory. Required per stage when multiple processes share one GPU. |
| `process` | `str` or `None` | `None` | OS process group identifier. Non-TP stages with the same `process` value share a single OS process; every non-TP stage must declare one explicitly. For TP stages, `process` is optional and acts as a prefix for the derived rank-process names (`{process}_tp{rank}`); if unset, the stage name is used as the prefix. |
| `env` | `dict[str, str]` | `{}` | Per-stage env defaults applied in this stage's worker process at spawn; never overrides `os.environ`. |
| `wait_for` | `list[str]` or `None` | `None` | Upstream stages required before this stage can execute a request. |
| `wait_for_fn` | `str` or `None` | `None` | Dotted function path for request-aware fan-in source selection. |
| `merge_fn` | `str` or `None` | `None` | Dotted import path to the fan-in merge function. Required when `wait_for` is set. |
| `stream_to` | `list[str]` | `[]` | Static superset of streaming targets for chunks such as hidden states or codec codes. |
| `stream_done_to_fn` | `str` or `None` | `None` | Dotted function path for request-aware stream-completion targets. |
| `project_payload` | `dict[str, str]` | `{}` | Optional target-stage to dotted projection function mapping used before writing a downstream payload. |
| `comm` | `CommConfig` or `None` | `None` | Per-stage communication pool and Mooncake options. |
| `http_routes` | `list[str]` | `[]` | Path prefixes of HTTP routes this stage serves from its own process. The Omni server relays every request under them to the stage, so the routes start with the stage and the HTTP process never imports the runtime behind them. The stage's scheduler provides the ASGI app through `http_app()`, and the stage must run as one instance. |

Routing rule: set exactly one of `next` or `terminal=True`. `route_fn` is an
optional request-aware override for stages that already declare `next`.
Fan-in follows the same static-superset pattern: keep `wait_for` as the full
set of possible upstream stages, and use `wait_for_fn` only to select the
active per-request subset. When using `stream_done_to_fn`, keep `stream_to`
as the static superset because runtime prep derives stream receivers from it.

## `PipelineConfig` Reference

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `model_path` | `str` | required | Hugging Face model id or local checkpoint path. |
| `stages` | `list[StageConfig]` | required | Stage definitions. Config files override fields on them by name and cannot add or remove stages. |
| `name` | `str` or `None` | `model_path` | Pipeline name. Used for reporting and runtime identification. |
| `entry_stage` | `str` or `None` | first stage | Declared by the config class when the first stage is not the entry. Not settable from a config file or the CLI. |
| `fused_stages` | `list[list[str]]` | `[]` | Adjacent linear stage groups to colocate in one runtime process. |
| `env_defaults` | `dict[str, str]` | `{}` | Environment defaults applied before stage factory imports. Existing process values take precedence. |
| `mps` | `off`, `on`, or `auto` | `off` | Native CUDA MPS policy for eligible same-GPU worker processes. |
| `replica_binding` | `round_robin` or `least_in_flight` | `round_robin` | Which replica of each replicated Process a new request goes to ([Process Topology](../basic_usage/process_topology.md)). |
| `endpoints` | `EndpointsConfig` | IPC defaults | Endpoint allocation settings. |
| `placement` | `PlacementConfig` | defaults | Placement planning limits, e.g. `max_total_gpu_memory_fraction_per_gpu`. |
| `stream_delivery` | `StreamDeliveryConfig` | 1 GiB | `max_total_backlog_bytes`: undelivered stream bytes the coordinator may hold for all readers together; over it, the longest-idle streams fail. `none` turns it off. |
| `terminal_stages_fn` | `str` or `None` | `None` | Dotted function path for request-aware terminal-stage resolution. |
| `config_cls` | `str` | class name | Stored automatically and used when loading a saved config file. |

Class-level hooks a model config may declare:

- `stage_config_types: ClassVar[dict[str, type[StageConfig]]]` — the
  `StageConfig` subclass a named stage compiles paths against; mapping a
  stage to `EngineStageConfig` is what makes `engine.*` exist on it.
- `stage_factory_kwargs(stage_name)` — constructor kwargs the pipeline author
  passes to the factory in code (wiring, not configuration). A user-set
  `factory.*` value with the same name overrides the hook's value.
- `tensor_parallel_server_args_overrides(stage_name, tp_size)` /
  `topology_gated_custom_all_reduce_stages()` — engine overrides derived from
  the resolved TP topology at launch.
- `entry_stage_admission_limit()` returns how many requests one entry stage
  replica admits at once when that stage owns admission, such as a UMM
  controller. The coordinator caps in-flight requests at this value times the
  entry process replicas, or at the running+queued capacity of an engine stage
  when that is lower, since the entry stage may send any request to any engine
  stage. `None` (the default) derives the cap from the generation engine.
- `StageConfig.check_launch_inputs()` — a `StageConfig` subclass from
  `stage_config_types` overrides it to raise `ValueError` for a file the
  stage's factory would refuse, as the `speech_video` stage does for its
  avatar. `sgl-omni serve` calls it on every stage before it starts the
  services and the stage processes. The base method does nothing.

Derived values are computed from stages, not manually maintained:
`resolved_entry_stage`, `terminal_stages`, `gpu_placement`.

### Stage Fusion

`fused_stages` is a framework-level colocation hint. It keeps every listed
logical stage as a normal `Stage`; it does not create a synthetic scheduler.
At runtime prep, each fused group adds a process-colocation constraint, and
ordinary Stage routing can then use process-local dispatch for eligible hops.
A group must be adjacent, linear, non-TP, and fit on at most one GPU.

### Deployment-Level Cache Environment

Setting `SGLANG_CACHE_DIR` in the launching process environment is an opt-in,
deployment-level cache configuration. When `sgl-omni` starts with
`SGLANG_CACHE_DIR` set and `SGLANG_JIT_CACHE_DIR` unset or empty,
`sglang_omni.cli` populates `SGLANG_JIT_CACHE_DIR=<SGLANG_CACHE_DIR>/jit` in
`os.environ` before CLI submodule and `sglang` imports. Because stage-level
YAML `env_defaults` and `stages[].env` only fill keys absent from `os.environ`,
that deployment-level `SGLANG_CACHE_DIR` and its derived `SGLANG_JIT_CACHE_DIR`
take precedence over stage-level YAML cache settings. External
`services[].env` entries in `launch.yaml` still override `os.environ`; when a
service sets a different `SGLANG_CACHE_DIR`, `ServiceProcesses` recomputes
`SGLANG_JIT_CACHE_DIR` only if the parent value was Omni's derived default,
preserving explicit parent `SGLANG_JIT_CACHE_DIR` overrides. When
`SGLANG_CACHE_DIR` is unset at launch, `sglang_omni.cli` does not set
`SGLANG_JIT_CACHE_DIR`, and stage-level YAML cache settings apply normally.

## How Values Reach a Factory

Two channels feed a stage factory, resolved in the parent process and applied
against the factory signature in the worker:

```text
PipelineConfig.stage_factory_kwargs(name)      # author channel: code wiring
stage.factory.*                                # config channel: by field name
stage.engine.*  ->  server_args_overrides      # config channel: one dict to SGLang
```

Per key, the config channel wins over the author channel;
`server_args_overrides` merges per key the same way. A configured key the
factory does not accept raises at construction. Standard kwargs
(`model_path`, `gpu_id`, `total_gpu_memory_fraction`) are injected only when
the factory signature declares them; `gpu_id` is owned by placement and is
rejected from the author channel.

### Device and GPU placement contract

A stage's card is placement's decision, made in the parent process from
`stage.gpu` (or `processes.<name>.replica_devices` when configured, including a single replica)
and handed to the factory as `gpu_id`. The factory's `device` argument is
only ever a device type: `cpu` to keep a stage on the host, or a platform
type such as `cuda`/`npu` that must match the host. It never carries an
index. `cuda:1` in a config is refused, and so are `factory.gpu_id` and the
two memory-fraction kwargs listed in `PLACEMENT_OWNED_FACTORY_KWARGS`
(`sglang_omni/config/schema.py`), because those are injected by placement.

Replica devices take precedence over stage GPU IDs regardless of YAML/CLI precedence. Expansion logs the overridden stage GPU and effective replica assignments; CPU stages are unchanged. No special GPU sentinel is needed.

Inside a factory the two values meet in one helper:

1. Declare both parameters, `device: str | None = None` and
   `gpu_id: int | None = None`. A GPU-placed stage whose factory has no
   `gpu_id` parameter is refused by name before any weight is loaded.
2. Call `sglang_omni.utils.device.resolve_concrete_device(device, gpu_id)`.
   It checks the requested type against the host platform, takes the index
   from `gpu_id`, and only when neither side supplied one asks the host
   which card the process already sits on. Do not call `resolve_device_spec`
   from a factory and do not combine the two values by hand.
3. A factory that builds SGLang `ServerArgs` itself writes the resolved
   type into `server_args_overrides["device"]` through
   `sglang_omni.scheduling.sglang_backend.pin_resolved_device_type`, which
   also rejects an operator override that names a different device. The
   shared `SGLangGenerationEngineBuilder` already does this.

`tests/unit_test/test_stage_device_contract.py` sweeps every model, topology
and stage in the repository against these rules; a new model is covered
without registering anything. Because every GPU factory follows them, any
GPU process can be given `num_replicas`/`replica_devices`
(`basic_usage/process_topology.md`).

## Runtime Prep and Runner

Runtime prep builds the resolved state used by the runner:

- validate stage names and static topology
- compute the entry stage and terminal stages
- allocate ZMQ endpoints
- carry dotted factory, merge, route, and projection paths into worker specs
- resolve both kwargs channels without importing stage factories
- build relay config from stage placement and relay backend
- wire stream targets and same-GPU stream fast paths

Serving uses `MultiProcessPipelineRunner` for both single-process and
multi-process topologies. Runtime prep first resolves GPU placement, then
process topology: every non-TP stage must declare `process` explicitly, and
explicit `stage.process` groups non-TP stages declaratively. A process group
may contain CPU stages and stages on at most one GPU. Multiple process groups
may share the same GPU only when per-stage `gpu_memory_fraction` budgets are
explicit and fit the configured placement limit.

```text
pipeline/
|-- stage_workers.py    # StageLaunchConfig, subprocess entrypoint, StageGroup
|-- runtime_config.py   # endpoint/runtime-dir/placement prep
`-- mp_runner.py        # Cross-stage orchestration and coordinator ownership
```

The child process does not recompile the pipeline. The main process builds
fully resolved, picklable stage/process specs; the child imports stage
factories, builds schedulers, constructs `Stage` objects, signals ready, and
runs one or more non-TP stages in the same event loop.

## Tensor Parallelism

Tensor parallelism inside a stage is orthogonal to pipeline parallelism between
stages.

```bash
sgl-omni serve --model-path ... --thinker.tp_size 4 --thinker.gpu "[0, 1, 2, 3]"
```

For `tp_size > 1`, the runner derives one process per TP rank. Each process runs
the stage scheduler and model worker with a different `tp_rank` and GPU. NCCL
collectives inside model forward keep TP ranks in lockstep. `StageConfig.process`
is optional for TP stages; if set, it acts as the prefix for the derived
per-rank process names (`{process}_tp{rank}`). TP ranks always own their OS
process exclusively.

Only rank 0 owns external stage IO:

- rank 0 receives ZMQ messages from the coordinator or previous stage
- rank 0 fans work and aborts out to follower ranks
- all ranks make the same scheduling decisions
- only rank 0 sends downstream results or terminal completions

Each TP stage gets its own NCCL port allocation so multiple TP groups can exist
inside one pipeline.
