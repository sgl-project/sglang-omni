# RL Admin Control

SGLang-Omni exposes a small administrative API for inference-side RL workflows.
The contract follows the SGLang and Miles control surface while preserving the
Omni pipeline boundary:

```text
Worker HTTP API -> Client -> Coordinator -> Stage -> Scheduler -> ModelWorker
```

The control plane carries only metadata and small result summaries. Tensor
payloads and bulk checkpoint data must be moved through disk, a distributed
group, or another data plane.

## Authentication

Admin endpoints are unauthenticated by default for backward compatibility. They
require `Authorization: Bearer <key>` when either of these is set:

- `admin_api_key` passed to the worker `create_app(...)`
- `SGLANG_OMNI_ADMIN_KEY` in the environment

Send administrative requests directly to the worker endpoints. The Omni Router does not expose these APIs or broadcast administrative requests.

## Worker Endpoints

The worker server supports:

- `GET|POST /model_info`
- `POST /pause_generation`
- `POST /continue_generation`
- `POST /update_weights_from_disk`
- `POST /update_weights_from_tensor`
- `POST /init_weights_update_group`
- `POST /destroy_weights_update_group`
- `POST /update_weights_from_distributed`
- `GET|POST /weights_checker`
- `POST /flush_cache`
- `GET /cache_stats`

`/update_weights_from_disk` is the primary implemented update path. It pauses
the target scheduler, optionally aborts active requests, calls the underlying
SGLang model runner update method, optionally flushes cache, and resumes unless
`keep_pause=true`. From-disk updates run on the scheduler thread. If active
requests are present, the update is rejected unless the request sets
`abort_all_requests=true` or generation was already paused with `mode=retract`.

`/init_weights_update_group` and `/destroy_weights_update_group` manage the
SGLang/Miles distributed update process group. `/update_weights_from_distributed`
then sends metadata (`names`, `dtypes`, `shapes`, `group_name`, and optional
`load_format` / `weight_version`) through the admin control plane while the
actual tensors move over the distributed group. The distributed update path uses
the same scheduler-thread lifecycle as disk updates: active requests must be
aborted or safely retracted, cache is flushed by default, and the visible
`weight_version` is updated after a successful runner update. If the distributed
update fails, the scheduler remains paused because SGLang may have partially
updated the model weights; recover by reloading or otherwise repairing the
worker before calling `continue_generation`.

`/update_weights_from_tensor` is still reserved for a future tensor data-plane
integration and returns HTTP 501 from the worker HTTP API. Once
enabled, a failed tensor update leaves the scheduler paused because tensor
loading is non-transactional; repair the worker before calling
`continue_generation`.

## Stage and TP Behavior

The Coordinator sends one admin operation to each target stage and waits for
stage results. For TP stages, rank 0 fans the operation out to follower ranks,
collects one result per rank, and returns a stage-level aggregate result with
`rank_results`.

Stages without an admin-capable scheduler return a successful skipped result so
mixed pipelines can broadcast model info or pause commands without failing on
pre/post-processing stages.

## Weight Checker

`/weights_checker` supports `snapshot`, `reset_tensors`, `compare`, and
`checksum`. The Omni checker computes strict SHA256 digests from each tensor's
name, dtype, shape, and raw bytes, then derives a per-rank checksum from the
sorted tensor digests. Full-model SHA256 checks block inference on that worker
until the digest completes.

## Cache Administration

The worker API exposes `POST /flush_cache` and `GET /cache_stats` on every app built with `create_app(...)` via `register_admin`.

> **Security recommendation:** Set `SGLANG_OMNI_ADMIN_KEY` (or pass `admin_api_key` to `create_app(...)`) in any shared or production deployment. `/flush_cache` is cheap to call and costly to absorb because it drops cached KV prefixes, encoder outputs, reference prompts, and speaker artifacts across the server. When configured, both endpoints require `Authorization: Bearer <key>`.

### `POST /flush_cache`

`/flush_cache` clears the Omni scheduler prefix cache and reusable caches registered with stages or the API server, including uploaded-voice artifacts, between idle runs (such as benchmark iterations). Native engine KV caches such as Cosmos3 Reasoner's and unregistered model caches such as Nemotron Transcribe's multimodal embedding cache are outside this interface. A stage reports `prefix_cache: "not_applicable"` when it does not expose a prefix-cache flush.

- **Up-front refusal and single-round commit (`HTTP 400`):** The coordinator first rejects the request before messaging stages if it tracks in-flight requests, pending completions, abort tasks, open sessions, session graphs, or busy API-process caches. Otherwise it dispatches one `flush_cache` round without holding an admission gate. Each stage checks its active requests, receive tasks, in-flight aborted scheduler work (including `OmniScheduler` request-build threads, `SimpleScheduler`, and `ThreadedSimpleScheduler`), and cache busy state; a busy stage refuses without clearing its own caches, and the response carries per-stage receipts (`prefix_cache`, `cleared_stage_caches`, `busy_stage_caches`, and `cleared_process_caches` / `busy_process_caches` on cache owners) showing what each stage cleared or skipped. API-process caches are cleared only when all stages succeed. New traffic can refill evicted caches immediately.
- **Deadline enforcement and partial timeout receipts (`HTTP 504`):** One monotonic `_deadline` spans the coordinator admin-lock wait and IPC dispatch and is checked when a stage or queued scheduler action picks up the request. On TP stages, ranks agree on expiry and readiness over the TP CPU process group; uniform errors across every rank return `HTTP 400` like TP1, while only diverged TP reset outcomes (or an unavailable outcome collective) terminate the worker. Timeouts or expired actions return `HTTP 504` carrying `{"detail": <AdminResponse>}` with every stage receipt received before the deadline and timeout rows for missing stages.
- **Busy cache IDs:** Any cache that refuses a clear is reported by its stable registry ID (`<name>:<id>`), matching the keys returned by `/cache_stats`.

### `GET /cache_stats`

`/cache_stats` returns lifetime counters and current occupancy (`entries`, `bytes`, `evictions`, and wrapper `hits`/`misses`/`merged` where tracked; unavailable counters are `null`) for each stage's `stage_caches`, each worker process's shared `process_caches` (reported once by its `process_cache_owner`), and the API server process (`stage="api_server"`, `role="api_server"`). A null `prefix_cache` means that the stage does not report prefix-cache statistics. Prefix-cache counters (`new_tokens`, `cached_tokens`, `cached_share`) persist across `/flush_cache`; benchmark clients should take deltas around their measurement window.
