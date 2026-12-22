# SGLive client

SGLive (`examples/sglive`) is a gateway that works on a screen from spoken or typed requests. This page is the protocol between Voxt and that gateway, as the prototype client uses it. The prototype is `internal/sglive`, and `cmd/voxt-sglive` runs it from a terminal. The app does not use it yet.

```sh
go run ./cmd/voxt-sglive -url ws://127.0.0.1:8900/ws
```

Type one request a line. `y` or `n` answers a confirmation. `stop` or Ctrl-C stops the task.

## Who does what

Voxt captures speech, recognises it on this Mac, shows the state, and asks the user to confirm. The gateway decides what a request means, reads the screen, and acts. The gateway runs on the same computer as the screen, so the client dials only loopback addresses (`Dial`, `TestDialOnlyThisComputer`).

## Messages from Voxt

One WebSocket at `/ws` carries JSON text messages.

| Message | Meaning | Client | Recording |
|---|---|---|---|
| `{"type":"text","text":…}` | A request. It replaces the running task. | `SendText` | `look.txt`, `replaced.txt` |
| `{"type":"confirm","id":…,"ok":…}` | The answer to the confirmation with that id. | `Confirm` | `confirmed.txt`, `declined.txt` |
| `{"type":"stop"}` | Stop everything. | `Stop` | `stopped.txt`, `stop_then_send.txt` |

The gateway also takes microphone audio as binary messages and a `goto` message in browser mode. The client sends neither.

The client refuses a request while a confirmation is open. The gateway would read that text as the answer (`TestConfirmationIsAnsweredByItsID`).

## Events from the gateway

`State.Apply` handles every event. The recordings are in `internal/sglive/testdata`, and `TestRecordedSessions` plays each one.

| Event | Meaning | Ends the request | Recording |
|---|---|---|---|
| `user_text` | The gateway has the text. | No | all |
| `task` | The gateway starts. `route` is `look` for a task that works from the screen, or the name of a single action. | No | `look.txt`, `routed.txt` |
| `action` | One action ran, or failed. | If `route` is not `look` | `routed.txt` |
| `confirm_request` | The gateway waits for an answer to `id`. | No | `confirmed.txt` |
| `declined` | The action was refused. | Yes | `declined.txt` |
| `done` | The task finished with `answer`. | Yes | `look.txt` |
| `ignored` | The text was not a request. | Yes | `ignored.txt` |
| `error` | Routing or the task failed. | Yes | `error.txt` |
| `stopped` | `reason` says why. `superseded` means that a new request replaced the task. | Unless `superseded` | `stopped.txt`, `replaced.txt` |
| `dictation` | Dictation mode went on or off. In this mode a text has no `task` event. | Yes | `dictation.txt` |
| `frame` | A picture of the screen, five times a second. | No | The client drops it. |

The client ignores the `speech_started`, `speech_stopped`, and `front_*` events. They belong to audio that it does not send.

## Gaps in the protocol

The prototype works around these gaps or cannot handle them. They are input for the next gateway.

1. **Events do not name their request.** The client works out the owner from the order of the events. It cannot tell an `error` of a replaced task from an `error` of the new request. Each request needs an id that every event repeats.
2. **A single action has no end event.** The client has to know that every route except `look` ends at its first `action`.
3. **An `action` event does not say whether the action failed.** The gateway tells only the model.
4. **A task that reaches the step limit ends without an event.** The client waits until the user stops it. https://github.com/sgl-project/sglang-omni/pull/5432 adds an `error` event.
5. **A request can disappear.** A sound at the microphone cancels a typed request that is still being routed, and no event says so.
6. **A new connection learns nothing.** The gateway sends no protocol version, running task, or open confirmation, so a client cannot recover after it reconnects.
7. **The client cannot say that the user is speaking.** The gateway pauses its actions for speech that it hears itself. When Voxt recognises the speech, the gateway hears about it only after the sentence ends.
8. **Browser mode ignores the id of a confirmation.** A late answer can approve a different action. https://github.com/sgl-project/sglang-omni/pull/5431 checks the id. The client already sends it.
9. **Frames cannot be turned off.** Each one is a base64 JPEG inside a JSON message, so a client needs a large read limit (`readLimit`).
10. **An `error` has only a text.** It has no code, so the app cannot translate it or decide whether to retry.

## Record the sessions again

The recordings come from the real gateway with scripted model replies, a headless browser, and the local form page. A relay between `voxt-sglive` and the gateway wrote down both directions and left out the frames. If the gateway changes an event, record the sessions again. `TestRecordedSessions` then shows what the client has to follow.
