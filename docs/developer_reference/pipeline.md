# Pipeline Overview

## Coordinator

`Coordinator` is the global request router. It registers stage endpoints, sends
new requests to the entry stage, receives `CompleteMessage` and `StreamMessage`
events, and resolves client futures or streams.

Key responsibilities:

- route new requests to `entry_stage`
- track request state: pending, running, completed, failed, aborted
- collect terminal stage completions
- merge results when a pipeline has multiple terminal stages, such as `decode`
  and `code2wav`
- broadcast abort messages to all stages

The coordinator is stage-implementation agnostic. In a tensor
parallel stage group, it only talks to rank 0. Peer ranks stay internal to the
stage group.

## Stage

`Stage` is an IO shell. It handles all inter-stage communication. It receives control messages, reads
and writes relay payloads, performs fan-in when needed, and pushes all executable
work into `scheduler.inbox`.

```python
class Stage:
    def __init__(
        self,
        name,
        control_plane,
        relay,
        get_next,
        input_handler,
        scheduler,
        stream_targets,
        same_gpu_targets,
    ):
        self.scheduler = scheduler
```

Stage responsibilities:

- receive `SubmitMessage`, `DataReadyMessage`, `ShutdownMessage`, and profiler
  control messages over ZMQ
- receive `AbortMessage` over the coordinator broadcast channel
- read and write full `StagePayload` objects through relay
- aggregate inputs with `AggregatedInput` for fan-in stages
- route normal results to downstream stages or the coordinator
- route streaming chunks, including same-GPU CUDA IPC and cross-GPU relay
- drain `scheduler.outbox` and convert scheduler output into control-plane
  messages

A stage whose config lists `http_routes` also serves the ASGI app its
scheduler returns from `http_app()`, on a Unix socket in the pipeline's IPC
runtime directory, from a thread with its own event loop. The app's lifespan
starts before the stage reports ready and ends when the stage stops, and the
Omni HTTP server relays every request under those path prefixes to the
socket as ASGI messages, streaming bodies both ways and passing a client
disconnect on. A runtime that already lives in the stage process, such as a
native engine with its own HTTP API, therefore serves that API without being
imported into the HTTP process, and its routes answer 503 with the cause when
the stage stops serving.

The important invariant is that `Stage` does not branch on scheduler type.
`SimpleScheduler`, `OmniScheduler`, `SessionScheduler` (stages that keep state
per session), and streaming schedulers all present the same surface.

## Scheduler

All schedulers implement the same interface:

```python
class Scheduler:
    inbox: Queue[IncomingMessage]
    outbox: Queue[OutgoingMessage]

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def abort(self, request_id: str) -> None: ...
```

Scheduler messages are used to communicate with stage layer:

```python
class IncomingMessage:
    request_id: str
    type: Literal["new_request", "stream_chunk", "stream_done"]
    data: Any

class OutgoingMessage:
    request_id: str
    type: Literal["result", "stream", "error"]
    data: Any
    target: str | None
    metadata: dict[str, Any] | None
```

### OmniScheduler

`OmniScheduler` is used by autoregressive stages. It composes with SGLang's
upstream scheduler. The goal is to reuse SGLang's
batch selection, KV cache management, prefill/decode scheduling, and tree cache
while keeping SGLang-Omni's transport, request objects, and streaming behavior
outside the upstream scheduler. (SGLang's overlap loop is not used:
`OmniScheduler.event_loop_overlap` raises, because that loop has no handling
for SGLang-Omni's chunk boundaries. A stage with a speculative worker overlaps
through `event_loop_spec_overlap`.)

An AR stage can pair an `ARSessionAdapter` with synchronous DFlash or EAGLE3 decoding when its builder already opts into speculative decoding. This requires unquantized static NHD KV pools with page size 1, a shared request-to-token table, and a draft using shared full-dimension Neox RoPE without draft windowing; an EAGLE3 draft must also run on one draft runner (`enable_multi_layer_eagle` off). Other configurations are rejected at startup.

Session admission reserves space for the draft block, including other pending appends. A finished speculative turn retains the same KV prefix as plain decoding: it ends before the final output token, which the next unit's prefill recomputes. A history cut moves and repositions both target and draft KV before releasing their shared tail slots. Under TP above 1, each rank applies the same session edits to its own shard of both pools. Terminal session stages stream each committed token through the session adapter's stream method.

An EAGLE3 draft's KV at a position also encodes the token after it. The retained prefix ends just before the final output token, which starts the next prefill, so the draft's last retained position already holds that token and the next draft extend covers only the new positions. After a rewind or a history cut, the draft position just before each boundary keeps the token that used to follow it, which can lower acceptance there.

### SimpleScheduler

`SimpleScheduler` is for non-AR stages such as preprocessing, encoders,
aggregation, and decode. It has no KV cache and no SGLang batching. The loop is:

```text
inbox.get() -> compute function -> outbox.put(result or error)
```

It supports a batch compute function for stages where local batching is
useful.

### SessionScheduler

`SessionScheduler` serves stages that keep state per session. Each request is
one session operation: open, append, or close. The stage keeps one cursor per
session, so a session's operations run in arrival order.

With `SessionHooks`, each call runs one unit and concurrent workers serve
different sessions. With `BatchedSessionHooks`, `append_batch` runs the
earliest ready unit of every ready session in one call; that one hook call
replaces the concurrent workers. When fewer sessions are ready than open, an
idle stage waits up to `gather_window_ms` for more appends; each stage derives
that window from its own per-call floor, and 0 runs with what is ready.

A session whose state exceeds `max_state_bytes_per_session` after an append
is ended alone. An exception raised by `append_batch` ends every session in
that call. Sessions outside the failed call continue.

### UMMController

`UMMController` serves interleaved (UMM) requests that alternate between model
phases, such as understanding, generation, and inspection of the generated
media, until the model's adapter completes them. It is the scheduler of the
entry stage, which loops through ordinary phase stages on main's stage graph:

```text
orchestrator -> reasoner -> orchestrator -> generator -> ... -> output
```

A model supplies a `UMMAdapter` with four callbacks. `start` and `advance`
return a `UMMStep` that names the next phase and its request, or completes the
request, together with the outputs accepted by that step. `usage` reports the
bytes of the adapter's retained state, and `close` releases that state once
per request. Phase names are the model's own: the orchestrator's
`factory.phases` maps each one to a stage, and two phases may share a stage.
Each dispatch carries a continuation in its request metadata, so phase stages
only need to return the request they received. Every callback receives the
request's `UMMContext`, whose `execution_id`, `request`, `deadline`,
`remaining_dispatches`, `outputs`, and `shedding` the adapter only reads. An
adapter that finds a request it cannot finish before its deadline, usually
while it plans another one, calls `shed()` on that request's context. The
controller's deadline sweep then fails it with the capacity error (HTTP 503,
which tells the client to retry later), the pipeline aborts its queued and
running phase work, and the request closes once with reason `shed`, just as a
request that reaches its deadline fails with the `timeout_s` error (HTTP 500)
and closes with reason `expired`.

A step can also list phases in `dispatches` to run them at once, at most one per stage of a request. A step that starts no phase waits while others run, and `advance` reports each result as it returns, so an adapter whose phases finish out of order holds its outputs to publish them in model order.

A pipeline config subclasses `UMMPipelineConfig` and declares an
`orchestrator` stage (factory `create_umm_controller`, route_fn `route_umm`,
stream_done_to_fn `umm_stream_done_targets`, `stream_to` and `next` naming
`output`), an `output` stage in the same process (factory
`create_umm_output_stage`, terminal, accepting streams before its payload),
and the phase stages, each routing back to `orchestrator` without a
`stream_to`. The orchestrator's factory arguments set the adapter factory
path, the phase map, and the required bounds: `max_dispatches`,
`max_outputs`, `max_active` (which also caps the coordinator, never above the
running+queued capacity of an engine phase stage), `max_retained_bytes`, and
`timeout_s`. The config rejects any other wiring, and a missing or
non-positive bound, at load time. Accepted segments stream to the client in
order through the output stage when the request streams.

### Code2WavScheduler

`Code2WavScheduler` is a streaming vocoder scheduler. It handles:

- `new_request`: initialize per-request state
- `stream_chunk`: accumulate and decode code chunks
- `stream_done`: flush remaining audio and emit a final result

## Model Runner

The model runner layer owns the AR forward path. The design target is:

```text
ForwardBatch -> before/custom forward hooks -> model forward -> post hook -> output processing
```

The shared base runner owns common mechanics: `ForwardBatch` construction,
sampling, logit processing, repetition penalty handling, output processing, and
conversion into scheduler output.

### ThinkerModelRunner

`ThinkerModelRunner` is for Qwen-omni thinker-style AR models. Its model-specific job is
to prepare the forward batch by injecting multimodal embeddings such as image,
video, audio, and deepstack inputs before the model forward.

### FeedbackARModelRunner

The refactor design identifies a shared `FeedbackARModelRunner` role for AR
models whose next decode step depends on feedback produced by the previous step
inside the same model runner. Qwen3-Omni talker and Fish Audio S2-Pro both fit
this shape; Qwen3 currently implements the pattern in its talker runner.

The abstraction covers self-contained feedback loops only:

- write previous-step feedback into model buffers before forward
- run the AR backbone and secondary head inside model `forward()`
- extract codebook outputs and feedback tensors after forward
- push stream or result output to the scheduler outbox

Cross-stage feedback, where the producer and consumer live in different
schedulers and communicate through relay, is out of scope for this runner.

The design groups model-specific feedback behavior into a small strategy:

```python
class FeedbackStrategy:
    def write_buffers(self, model, schedule_batch, requests) -> None: ...
    def extract_output(self, model, schedule_batch, requests, outbox) -> None: ...
    def prefill_forward(self, tp_worker, forward_batch, ...) -> object | None: ...
```
