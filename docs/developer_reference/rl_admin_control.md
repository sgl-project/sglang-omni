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

The worker API exposes `POST /flush_cache` and `GET /cache_stats` on every app
built with `create_app(...)` via `register_admin`.

> **Security recommendation:** Set `SGLANG_OMNI_ADMIN_KEY` (or pass
> `admin_api_key` to `create_app(...)`) in any shared or production deployment.
> `/flush_cache` is cheap to call and costly to absorb because it drops cached
> KV prefixes, encoder outputs, reference prompts, and speaker artifacts across
> the server. When configured, both endpoints require
> `Authorization: Bearer <key>`.

### `POST /flush_cache`

`/flush_cache` clears the Omni scheduler's prefix cache and reusable caches registered with stages or the API server, including uploaded-voice artifacts. A successful response applies to those caches. Native engine KV caches such as Cosmos3 Reasoner's, and unregistered model caches such as Nemotron Transcribe's multimodal embedding cache, are outside this interface. A stage reports `prefix_cache: "not_applicable"` when it does not expose a prefix-cache flush.

- **Two-phase zero-mutation preflight refusal (`HTTP 400`):** The coordinator
  first rejects the request if it tracks any in-flight requests, pending
  completions, abort tasks, open sessions, session graphs, API-side
  speech/voice preparations, or a draining prior flush. Otherwise it closes
  new request, session, and speech-preparation admission and runs a read-only
  preflight (`check_flush_cache`) across the API cache registry and every
  target stage and TP rank. Stages check for computation still running after
  a request was cancelled. Any preflight refusal
  (`phase: "preflight"`) returns `HTTP 400` with the structured
  `AdminResponse` under `detail` (including an `api_server` row marked
  `skipped: true`) and leaves every cache untouched. If a stage or cache fails
  later during commit (`phase: "commit"`), `HTTP 400` carries the per-stage
  receipts showing which stages succeeded or failed before the error.
- **Deadline enforcement and partial timeout receipts (`HTTP 504`):** One
  absolute monotonic deadline includes the coordinator's admin-lock wait
  and applies across IPC dispatch, preflight, commit entry, and cache clear
  checks. Stage output, speaker artifact, and MiniCPM-o reference embedding
  caches recheck the deadline after taking their cache locks. Admission stays closed while
  an authorized API cache clear is running or while a cancelled worker commit
  is draining up to its deadline. On TP stages, ranks coordinate readiness and
  reset entry over the TP CPU process group (which uses the configured Gloo
  group timeout); any partial or exception-uncertain TP prefix reset
  fail-stops the worker rather than serving diverged KV state. If a stage, TP
  follower, or API cache step times out or expires, the endpoint returns
  `HTTP 504` carrying `{"detail": <AdminResponse>}` with every stage receipt
  confirmed before the coordinator deadline (and leader-aggregated TP rank
  receipts when received in time), timeout rows for unknown stages/ranks, and
  an `api_server` row marked `timed_out: true` (plus `skipped: true` when API
  cache clearing had not started). All coordinator-backed admin routes share
  the same `HTTP 504` `AdminErrorResponse` handler and schema.
- **Busy cache IDs:** Any cache that refuses a clear is reported by its stable
  registry ID (`<name>:<id>`), matching the keys returned by `/cache_stats`.

### `GET /cache_stats`

`/cache_stats` returns lifetime counters and current occupancy (`entries`,
`bytes`, `evictions`, and wrapper `hits`/`misses`/`merged` where tracked;
unavailable counters are `null`) for each stage's `stage_caches`, each worker
process's shared `process_caches` (reported once by its `process_cache_owner`),
and the API server process (`stage="api_server"`, `role="api_server"`). A null `prefix_cache` means that the stage does not report prefix-cache statistics. The same cache coverage applies to the statistics and flush endpoints.
Prefix-cache counters (`new_tokens`, `cached_tokens`, `cached_share`) are
lifetime totals that persist across `/flush_cache`; benchmark clients should
take deltas around their measurement window. New traffic after a flush can
refill evicted caches immediately.
