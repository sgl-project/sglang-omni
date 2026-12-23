# SGLive client

SGLive (`examples/sglive`) is a gateway that works on a screen from spoken or typed requests. This page is the protocol between Voxt and that gateway, as the prototype uses it. The client is `internal/sglive`. Two programs use it: the app (`app/tasks_sglive.go`), as an experiment that is off by default, and `cmd/voxt-sglive` in a terminal.

## Try it in the app

Set `VOXTNEW_SGLIVE` to the address of a running gateway when you start Voxt. Quit a Voxt that is already open first.

```sh
open --env VOXTNEW_SGLIVE=ws://127.0.0.1:8900/ws build/darwin-arm64/Voxt.app
```

Every task then goes to that gateway instead of DeepSeek Harness. Turn on Tasks in Settings, press the task shortcut, say what to do, and select **Send**. The card shows each action, asks before the gateway sends, submits, deletes, or pays, and has the **Stop** button. Selected text stays in Voxt: the gateway sees the screen itself, and a stop word in the text would stop it. All tasks share one connection, so the words of a second task stop the first one.

To hear the answers, also set `VOXTNEW_SGLIVE_SPEAK` to `1`:

```sh
open --env VOXTNEW_SGLIVE=ws://127.0.0.1:8900/ws --env VOXTNEW_SGLIVE_SPEAK=1 build/darwin-arm64/Voxt.app
```

macOS then reads each answer aloud with `say`, in the system voice, or in the voice Tingting if the answer contains Chinese. Voxt stops reading when you start a recording, send new words, close the card, or quit. It does not read an answer that arrives while Voxt records you or a meeting. It reads only the answer, not the actions or the question before a confirmation. A gateway with its own microphone can hear the voice, so use headphones there.

The tests in `app/tasks_sglive_test.go` go from a spoken sentence to the finished card. They play the recordings below. To run them against a real gateway, set `VOXTNEW_SGLIVE` for `go test`. The gateway then needs the scripted model replies that the recordings were made with.

### Build it beside your own Voxt

macOS keeps the Accessibility and Microphone permissions for each app identifier. Build the experiment with its own identifier, so that it does not change the permissions of the Voxt you use:

```sh
scripts/release-config.sh --overlay release/mygo.sglive.json
go tool mygo build -skip-dmg      # build/darwin-arm64/Voxt SGLive.app
git checkout mygo.json
```

Both apps use the same data folder, and only one of them runs at a time. Sign with a fixed identity to keep the permissions after a rebuild ([development.md](development.md)).

If the gateway runs from a folder that must not change, such as a signed app, set `SESSION_LOG_DIR` to a folder outside it.

## Try it in a terminal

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
| `{"type":"hello","confirm_button":true}` | The client has a button for confirmations. | `Dial` | all |
| `{"type":"text","text":…}` | A request. It replaces the running task. | `SendText` | `look.txt`, `replaced.txt` |
| `{"type":"confirm","id":…,"ok":…}` | The answer to the confirmation with that id. | `Confirm` | `confirmed.txt`, `declined.txt` |
| `{"type":"stop"}` | Stop everything. | `Stop` | `stopped.txt`, `stop_then_send.txt` |

On the desktop, a click or a key press stops the task, because the user takes over. The click on **Allow** is such a click. After `hello`, the gateway therefore keeps an open confirmation through input other than Esc, and a yes does not count that input as a takeover. It still checks that the target did not change (`test_click_on_the_confirm_button_is_not_a_takeover` in `examples/sglive/tests/test_desktop.py`).

The gateway also takes microphone audio as binary messages and a `goto` message in browser mode. The client sends neither.

The client refuses a request while a confirmation is open. The gateway would read that text as the answer (`TestConfirmationIsAnsweredByItsID`).

## Events from the gateway

`State.Apply` handles every event. The recordings are in `internal/sglive/testdata`, and `TestRecordedSessions` plays each one.

| Event | Meaning | Ends the request | Recording |
|---|---|---|---|
| `user_text` | The gateway has the text. | No | all |
| `task` | The gateway starts. `route` is `look` for a task that works from the screen, or the name of a single action. | No | `look.txt`, `routed.txt` |
| `action` | One action ran. `failed` is true if it did not work. | If `route` is not `look` | `routed.txt`, `failed.txt` |
| `confirm_request` | The gateway waits for an answer to `id`. | No | `confirmed.txt` |
| `declined` | The action was refused. | Yes | `declined.txt` |
| `done` | The task finished with `answer`. | Yes | `look.txt` |
| `ignored` | The text was not a request. | Yes | `ignored.txt` |
| `error` | Routing or the task failed. | Yes | `error.txt` |
| `stopped` | `reason` says why. `superseded` means that a new request replaced the task. | Unless `superseded` | `stopped.txt`, `replaced.txt` |
| `dictation` | Dictation mode went on or off. In this mode a text has no `task` event. | Yes | `dictation.txt` |
| `frame` | A picture of the screen, five times a second. | No | The client drops it. |

The client ignores the `speech_started`, `speech_stopped`, and `front_*` events. They belong to audio that it does not send. It also ignores `session_state`, `action_started`, and `action_feedback`, which the page uses to draw the pointer. It ignores `mic_state` and `mic_control`, which are for the microphone of the gateway.

## Gaps in the protocol

The prototype works around these gaps or cannot handle them. They are input for the next gateway.

1. **Events do not name their request.** The client works out the owner from the order of the events. It cannot tell an `error` of a replaced task from an `error` of the new request. Each request needs an id that every event repeats.
2. **A single action has no end event.** The client has to know that every route except `look` ends at its first `action`.
3. **A task that reaches the step limit ends without an event.** The client waits until the user stops it. https://github.com/sgl-project/sglang-omni/pull/5432 adds an `error` event.
4. **A request can disappear.** A sound at the microphone cancels a typed request that is still being routed, and no event says so.
5. **A new connection learns nothing.** The gateway sends no protocol version, running task, or open confirmation, so a client cannot recover after it reconnects. On the desktop, the gateway stops the task and drops the open confirmation when the client leaves. **Try again** therefore sends the request again, with the instruction to do only what is left, and the gateway asks for a new approval.
6. **The client cannot say that the user is speaking.** The gateway pauses its actions for speech that it hears itself. When Voxt recognises the speech, the gateway hears about it only after the sentence ends.
7. **Frames cannot be turned off.** Each one is a base64 JPEG inside a JSON message, so a client needs a large read limit (`readLimit`).
8. **An `error` has only a text.** It has no code, so the app cannot translate it or decide whether to retry.
9. **No event says that the gateway is ready.** On a Mac with a local model, the first request waited 21 seconds for the model to load, and the client could not show why.

## Record the sessions again

The recordings come from the real gateway with scripted model replies, a headless browser, and the local form page. A relay between `voxt-sglive` and the gateway wrote down both directions and left out the frames. If the gateway changes an event, record the sessions again. `TestRecordedSessions` then shows what the client has to follow.
