# SGLive client

SGLive (`examples/sglive`) is a gateway that works on a screen from spoken or typed requests. This page is the protocol between Voxt and that gateway, as the prototype uses it. The client is `internal/sglive`. Two programs use it: the app (`app/tasks_sglive.go`), as an experiment that is off by default, and `cmd/voxt-sglive` in a terminal.

## Try it in the app

Set `VOXTNEW_SGLIVE` to the address of a running gateway when you start Voxt. Quit a Voxt that is already open first.

```sh
open --env VOXTNEW_SGLIVE=ws://127.0.0.1:8900/ws build/darwin-arm64/Voxt.app
```

Every task then goes to that gateway instead of DeepSeek Harness. Turn on Tasks in Settings, press the task shortcut, say what to do, and select **Send**. Voxt then brings the app that you spoke in back to the front, because the gateway acts in the app in front (`TestSGLiveSendGivesTheFrontBack`). The card shows each action, asks before the gateway sends, submits, deletes, or pays, and has the **Stop** button. If SGLive asks a question, answer it on the card or in your next words to the same task. An answer that begins with "new task:" or "换个任务" replaces the task on the same card. **Don't answer** tells SGLive to go on without it (`TestSGLiveQuestion`). An action after which the screen did not change says "no change seen", and one that may not have worked says "not sure that it worked". While a screenshot is on its way to a model, the card says **Sending the screen**, and the folded card shows an upload icon, for at least one second each time (`TestSGLiveSaysThatItSendsTheScreen`).

While you speak or write to a task, SGLive does nothing, and the card says **Paused**. The pause starts with the recording or your first key and ends when you send or clear the draft (`TestSGLiveComposing`, `TestSGLivePausesForAFollowUp`). It also ends when you leave the draft, or 30 seconds after its last change. Your words then stay in the draft, and the next change pauses the task again (`TestSGLiveUnfinishedDraft`). Whenever you send new words, the action that runs is cancelled and nothing more is done for the old request until the gateway has them (`TestSGLiveWordsStopAnAct`). With `--client-screen`, a plain dictation pauses the task too, because a click of Voxt could move the field that its text goes to. Any other gateway goes on during a dictation (`TestSGLiveUserIsBusy`). If the gateway works on the desktop, a click or a key press still stops the task, so there the pause helps only while you speak. Only while SGLive on macOS waits for your answer may you click and type in Voxt.

Selected text stays in Voxt: the gateway sees the screen itself, and a stop word in the text would stop it. All tasks share one connection, so the words of a second task stop the first one (`TestSGLiveSecondTask`). A task goes on only with what began it: after you change the variable, start a new task (`TestSGLiveTaskKeepsItsBackend`).

The gateway can also leave the screen to Voxt: start it with `--client-screen`. It then needs no permission of its own. Such a gateway asks Voxt to look at the screen, click, type, press keys and open apps ([below](#looks-and-acts)). Put the cursor in a text field, press the task shortcut, and say "Start dictation. The meeting is at three." Voxt types the text there, and nowhere else: if you moved to another field or changed the selection, it types nothing and the card says why (`TestSGLiveDictatesHere`). A task can click only the controls that Voxt lists. Double-clicks, right-clicks, clicks with a key held, drags and scrolling do not work yet, and the model is told so. A single spoken command works too: "select all" presses the keys in the app where you spoke, and nothing if another app is in front by then (`TestSGLivePressesASpokenKey`), and "open Notes" opens the app.

Dictation mode stays on after that, for every card: the gateway types whatever you say next. The phrase may begin each dictation, and it is not typed. To leave the mode, say "Stop dictation", or select **Stop** while a task runs. If nothing was typed, **Try again** and **Resume task** send your last words again as you said them. Once the text may be in the field, the card offers neither (`TestSGLiveDictatesAgain`, `TestSGLiveNeverRepeatsADictation`). If any other act of the request may have been done, they ask the gateway to look at the screen and do only what is left (`TestSGLiveResumesOnlyWhatIsLeft`). They always do so after a restart of Voxt, because nobody knows then what was done (`TestSGLiveResumesAfterARestart`). Your last words are those of the request that ran, with the follow-up that answered its question and without a follow-up that the gateway ignored (`TestSGLiveResumesTheRequestThatRan`). Voxt never types those words of its own, and ends a dictation mode that is still on first.

To hear the answers, also set `VOXTNEW_SGLIVE_SPEAK` to `1`:

```sh
open --env VOXTNEW_SGLIVE=ws://127.0.0.1:8900/ws --env VOXTNEW_SGLIVE_SPEAK=1 build/darwin-arm64/Voxt.app
```

macOS then reads each answer aloud with `say`, in the system voice, or in the voice Tingting if the answer contains Chinese. Voxt stops reading when you start a recording, send new words, close the card, or quit. It does not read an answer that arrives while Voxt records you or a meeting. It reads only the answer, not the actions or the question before a confirmation. A gateway with its own microphone can hear the voice, so use headphones there.

The tests in `app/tasks_sglive_test.go` go from a spoken sentence to the finished card. Those in `app/tasks_sglive_screen_test.go` are for a gateway with `--client-screen`. They play the recordings below. To run them against a real gateway, set `VOXTNEW_SGLIVE` for `go test`. The gateway then needs the scripted model replies that the recordings were made with. `TestSGLiveStopWhileItTypesDictation` is skipped there, because a real gateway types the words before the stop arrives.

### Build it beside your own Voxt

macOS keeps the Accessibility and Microphone permissions for each app identifier. Build the experiment with its own identifier, so that it does not change the permissions of the Voxt you use:

```sh
scripts/release-config.sh --overlay release/mygo.sglive.json
go tool mygo build -skip-dmg      # build/darwin-arm64/Voxt SGLive.app
git checkout mygo.json
```

Before Tasks first go to the gateway, Voxt says that it can send pictures of the whole screen to its model, and Cancel leaves Tasks off (`TestSGLiveFirstTurnOn`). The Screen Recording and Accessibility permissions belong to the app that started the gateway, or to Voxt with `--client-screen`. Voxt learns which only when a task connects, so the settings show no state. Settings → Experimental opens both in System Settings.

Both apps use the same data folder, and only one of them runs at a time. Sign with a fixed identity to keep the permissions after a rebuild ([development.md](development.md)).

If the gateway runs from a folder that must not change, such as a signed app, pass `--session-log-dir` with a folder outside it.

## Try it in a terminal

```sh
go run ./cmd/voxt-sglive -url ws://127.0.0.1:8900/ws
```

Type one request a line. `y` or `n` answers the confirmation of your own request, and the line after a question answers it. The confirmation of another client has no "y or n", and `y` or `n` then sends nothing (`TestRunLeavesTheConfirmationOfAnotherClient`). `stop` or Ctrl-C stops the task. If the gateway works on the desktop, you cannot answer here: the key press goes to the terminal, so it stops the task.

## Who does what

Voxt captures speech, recognises it on this Mac, shows the state, and asks the user to confirm. The gateway decides what a request means, reads the screen, and acts. With `--client-screen` it calls for each act instead, and Voxt does it (`internal/sglive/hand.go` and `act.go`, `app/tasks_sglive_screen.go` and `tasks_sglive_press.go`). The gateway runs on the same computer as the screen, so the client dials only loopback addresses and follows no redirect (`TestDialOnlyThisComputer`, `TestDialFollowsNoRedirect`).

## Messages from Voxt

One WebSocket at `/ws` carries JSON text messages.

| Message | Meaning | Client | Recording |
|---|---|---|---|
| `{"type":"hello","pid":…,"frames":false,"screen":true}` | Identify the process showing confirmations and opt out of screen previews on this connection. `screen` says that the client answers `call`. The app sends it only to a gateway whose `ready` has `client`. Without it, such a gateway answers each `text` with an `error`. | `Dial` | all (recorded before the preview option); `screen`: `calls_*.txt` |
| `{"type":"text","text":…,"id":…}` | A request. It replaces the running task. `id` is optional: a string of 1 to 64 characters that the client chooses. Any other value counts as no id. The client sends a new random id with each text. A gateway with `--client-screen` also gets `app`, the name of the app where the user made the request. | `SendText` | `look.txt`, `replaced.txt`; `app`: `calls_*.txt` |
| `{"type":"call_result","call_id":…,"output":…,"image":…}` | What a `call` came to. Exactly one for each. Only a `look` that worked has `image`, a JPEG in base64. | `CallResult` | `calls_*.txt` |
| `{"type":"confirm","id":…,"ok":…}` | The answer to the confirmation with that id. | `Confirm` | `confirmed.txt`, `declined.txt` |
| `{"type":"question_response","id":…,"text":…,"request":…}` | The answer to the question with that id. `request` is optional: a new id, by the rules for the `id` of a `text`. If the answer begins with "new task:" or "换个任务" and more words follow, it replaces the task and is a request with that id. Any other answer starts no request, and no event has its `request`. Without a `request`, the answer to a request with an id is only an answer, also if it begins with "new task:". A `text` answers the question too, and one that begins with "new task:" replaces the task. Only a `text` without an id, or speech, can also answer a confirmation. | `Answer` | `question.txt`, `question_text.txt`, `question_replaced.txt` |
| `{"type":"stop"}` | Stop everything. | `Stop` | `stopped.txt`, `stop_then_send.txt` |
| `{"type":"composing","on":…}` | The user speaks or types the next request. While `on` is true, the running task waits and does no action. To replace the task, send `text` first and `"on":false` after it, so that the old task does nothing in between. `"on":false` alone lets the task go on. If several clients compose, the task waits for all of them. On the desktop, a key press or click still stops the task, so there it helps only with speech that the client recognises. | `Composing` | `composing.txt` |

On the desktop, a click or a key press stops the task, because the user takes over. The click on **Allow** or on an answer is such a click. While a confirmation or a question is open, the gateway on macOS and Windows therefore does not count input on the windows of the process that `hello` names (on Windows, using the top-level window owner so clicks inside a WebView2 child window still count as the client). Esc and input anywhere else still stop the task, so a yes cannot act on something that the user selected meanwhile (`test_only_input_on_the_client_answers_what_the_gateway_asks` and `test_windows_only_input_on_the_client_answers_what_the_gateway_asks` in `examples/sglive/tests/test_desktop.py`). On Windows, when a client sends no `pid` in `hello`, any input still stops a pending confirmation and only Esc stops a pending question.

The gateway also takes microphone audio as binary messages and a `goto` message in browser mode. The client sends neither.

A `text` with an id never approves an action, also if it says "yes" and if the confirmation belongs to another client. It declines the open confirmation, and then runs as a request (`test_a_text_with_an_id_never_approves`). The app and `voxt-sglive` therefore refuse a request while their own confirmation is open. If the confirmation opens just before the text goes out, the gateway declines it (`TestSGLiveConfirmationOpensBeforeTheWordsGoOut`).

### What an act came to

`output` is `{"result":…,"reason":…,"message":…,"change":…,"checked":…,"confirmed":…}`. `confirmed` is true if the user allowed an act that cannot be undone. It is absent for a switch of System Settings, which can be turned back. It is also absent if the card asked only because of a checkout page, because the gateway tells its model that a confirmed act cannot be undone, and each step of a checkout has its own Continue. `message` is one English sentence and never has the user's text.

| `result` | Meaning | What the gateway does | Recording |
|---|---|---|---|
| `done` | It was done. `change` is `seen` if Voxt saw a change, `none` if it looked and saw none, and absent if it could not check, or if it opened an app. `checked` says what showed the change: `value` (the text reads back the same), or `control`, `near` or `window` (see `screen.act` in [helper-protocol.md](helper-protocol.md)). | Goes on. If an app opened or `change` is `seen`, the action `succeeded`. Else it is `uncertain`, and `code` says whether nothing changed (`unchanged`) or nobody checked (`unchecked`). | `calls_dictation.txt`, `calls_key.txt` |
| `refused` | Voxt did not do it. `reason` is `stopped`, `user_spoke`, `user_input` (the user clicked, typed or scrolled) or `declined` if that was for the user. | After `user_spoke` it waits for the end of `composing` and calls once more. After the other reasons it ends the request. Otherwise the action failed. | `calls_stopped.txt`, `calls_user_spoke.txt` |
| `view_changed` | Not done: the user's field or selection is another one now. For a click: another window is in front, or the control moved or is covered. | The action failed. | `calls_view_changed.txt` |
| `failed` | Tried, and certainly not done. | The action failed. | |
| `unsure` | It may be done, for example because the field did not show the text, or because Voxt could not read it back. | The action is `uncertain`, and the request ends with an `error`. The gateway does not repeat it, and tells the model and the client the `message`. | `calls_unsure.txt` |

Voxt does one act at a time, only for a request that goes on, and none while the user speaks or writes. Stop, `ended`, new words, and the end of the connection cancel an act that has not pasted yet. A paste that went out is still checked, and its real result is sent (`TestHandCancels`). The act of a new request waits for that (`TestHandWaitsForACancelledAct`). If the gateway no longer waits for a result, it ignores it.

### Looks and acts

The gateway sends these calls for a task that works from the screen. The recordings do not have them: the tests in `app/tasks_sglive_press_test.go` play lines written by hand, and `examples/sglive/tests/test_client_screen.py` has a real gateway look and click with a scripted model.

- `look` takes no arguments. `output` has the fields of the helper's `screen.look` ([helper-protocol.md](helper-protocol.md)) without `jpeg`, or `{"error":…}` with one sentence. If the user ended the look, `reason` is `stopped` or `user_input` as for an act. Words of the user do not end a look.
- `act` with `{"action":"click","view":…,"control":…,"element":…}` presses control number `control`, from 1, of the look `view`. `element` is what the model aims at, in its words. Voxt uses it only to decide whether to ask. A click that the model aims by position goes to the smallest listed control there, if the name that the model gave is its whole name.
- `act` with `{"action":"type","text":…,"view":…}` pastes `text`, at most 10,000 characters, at the cursor. The focus must be in a text field that can be edited, and must be the one of the look, or where an act of Voxt since then moved it in the same window. After a click on a text field or a combo box, it must be in that field. So "click a field, then type" works in one reply with one `view`. The helper checks the focus again right before ⌘V. Without `view` it is a dictation, into the field where the user spoke.
- `act` with `{"action":"key","key":…,"ms":…,"view":…}` presses `key`: `Enter`, `Command+l`, or several keys at once such as `ArrowRight+d`. `ms`, from 1 to 3000, holds them. Without `view` it is a spoken command, and the app where the user spoke must be in front. If Voxt does not know that app, as in a task of an earlier run, the act is `failed`.
- `"ask":true` in a `click` or a `key` says that the model wants the user to be asked first. Voxt takes it only as one more reason to ask: without it, every other check still counts, and with it, none is skipped.
- `act` with `{"action":"open_app","name":…}` opens an app or brings it to the front, and waits at most 12 seconds for that.

The gateway waits at most 10 seconds for a look, and with no limit for an act, because the card may ask. It does not look while the user speaks or writes. A look that failed ends the task with an `error`, or without another event if it has a `reason`. For a task, the results mean more than in the table above:

- `view_changed`: the gateway drops the rest of the model's reply, tells the model the `message`, and looks again. After three in a row, with no act done in between, the task ends with an `error`.
- After any other paste of Voxt, such as a dictation of the user during the task, an act on the look before it is `view_changed` too, because the field is another one now (`testAPasteThatIsNoActEndsTheLook`).
- `refused` with `user_spoke`: it looks again too, once the user has finished. This does not count toward the three.
- `failed`, `unsure`, and `refused` without a reason: it drops the rest of the reply, tells the model, and looks again.
- `declined` ends the task with `declined`. `stopped` and `user_input` end it without another event.
- `done` with `confirmed`: the model is told that the act cannot be undone.
- `done` with `seen`: if `checked` is `value`, `control` or `near`, the gateway does not tell the model that the act changed little or nothing, whatever its next look shows. The task still ends as stuck after ten equal actions between which the looks hardly changed, unless the user asked for a number of clicks. With `window`, which a clock or a video also gives, with `none`, or without `change`, also for `open_app`, the gateway compares its two looks itself. If they are the same, it sends `no_effect`, and the card says "no change seen". A click counts toward a requested number of clicks either way.

For each of these, Voxt asks the helper what it would press, and judges the names that are really on the screen (`internal/sglive/risk.go`). The words that need a yes are the gateway's own, and one table holds both to them (`TestRisk`, `examples/sglive/tests/test_client_risk.py`). Then the card asks, with no time limit, and shows the name of the control and of the app: "click Send in Mail" (`TestSGLiveAskNamesTheApp`). A yes counts for one act. If nobody knows whether an allowed act worked, Voxt does not press a control of the same name again in the same request, also not by Return after a click (`TestHandRepeatsNoUnsureActOfAnotherKind`). It does not press the same shortcut again either, in whatever words (`TestHandRepeatsNoUnsureKey`). **Known gap:** a shortcut has no name on the screen, so Command+Return after an unsure click on Send asks once more, and the card does not say that the message may be out. An act that asked only because of a checkout page is not remembered: each step has its own Continue, and the card asks about the next one too (`TestHandAsksAgainAfterAnUnsureCheckout`).

A key asks when the gateway's own rules say so: shortcuts that delete, close, quit, or send (`internal/sglive/risk_keys.go`, `TestRiskKeys`). Command+Backspace does not ask in a text field, where it deletes a line, unless the field is in a dialog, where it presses Delete or Don't Save. Backspace alone does not ask in a text field either. Anywhere else it asks, because it deletes the selected message or file, also where an app does not say that a text field has the focus. Return and Space press something, so Voxt also judges the name of the focused control and of the window's default button, and the card says "press Enter (Send) in Mail" (`TestHandActs`). In a chat box that sends on Return but has no default button, nothing on the screen says so. There Voxt relies on the model: the gateway tells it to write `ask` in front of an action that pays, sends or deletes, and an act with `ask` always asks (`TestHandActs`, `test_the_models_mark_reaches_the_client`). **Known gap:** this is no guarantee. If the model leaves the mark out, such a Return sends the message without a question.

On a checkout or payment page every button asks, whatever its name says, except one that leaves the page, such as Back or Cancel. Return in a field of one line, on a radio button, or on a checkbox asks too, because it can submit the page. This holds for clicks, and for Return and Space on a focused button. The card then says "click Start in Safari (on a checkout page)" (`TestHandAsksOnACheckoutPage`, `TestSGLiveClicksHere`). If the button has no name on the screen, the card says that the words are SGLive's. Voxt knows such a page by its address, or by that of a page around it (`internal/sglive/risk_checkout.go`). A browser that gives no address is judged by names alone. The helper reads the address again right before the press, and presses nothing if it is another one. The address stays on this Mac: the helper leaves out the query, and Voxt neither logs it, shows it, nor sends it to the gateway. The rules are the gateway's own, and `risk_checkout.json` holds both to them (`TestCheckout`, `test_client_risk.py`).

In System Settings, Voxt also asks before a switch, clicked or pressed with Space or Return, unless its page or its name is known to be harmless, such as the page Displays or the switch Wi-Fi. So a page that macOS renames, or a language that Voxt does not know, asks once too often and not too little. Of the buttons there, only those ask that turn something off, let somebody in or turn a protection on, such as Turn Off Encryption or Allow. The row Firewall in the sidebar only opens a page and does not ask. A key asks more often than a click, because Voxt does not know what kind of control has the focus, and after another act it no longer trusts the title of the look (`internal/sglive/risk_settings.go`, `TestSettingsRisk`, `TestHandAsksBeforeASecuritySwitch`, `TestHandAsksBeforeAKeyOnASwitch`). **Known gaps:** these buttons are known only in English and Simplified Chinese, a spoken "press Space" without a look does not ask, and a choice from a menu there, such as when to ask for the password, does not ask.

Nothing is typed or pressed in a password field or while an app has secure input on. Typed text is read back: the same text gives `done` with `change` and `checked`, anything else `unsure`. Your clipboard comes back soon after the field shows the text, or 1.5 seconds after the paste, also if the field did not change, unless something else was copied meanwhile (`testOnlyTheUsersWordsStayOnTheClipboard`). An app that reads the clipboard later than that pastes what you had copied. Only a dictation stays on the clipboard if the field did not change, because those words are yours. A held key comes up again at a stop, at the user's own input, in another window, and when the helper exits.

While macOS asks for a permission, a password or the keychain, only the user may answer. Voxt then sends no picture, does not click, type or press a key, and opens no app, also if the dialog came after the look or is not in front. The task ends, and the card says why (`TestSGLiveLeavesSystemDialogsToTheUser`, `TestSGLiveTypesNothingBesideASystemDialog`, `TestSGLivePressesNoSpokenKeyBesideASystemDialog`, `TestSGLiveSaysThatADialogKeepsASpokenAppBack`, `testNothingIsPressedWhileMacOSAsksTheUser`). **Known gaps:** a dialog of a process that is not in the list (`SystemPrompts`) counts as any other window. One is the question whether an app may send notifications, because the process that shows it also shows every notification. The other way round, the progress window "Verifying…" of a large downloaded app stops a task too, because it belongs to the process that asks whether to open the app.

From the first look until no request goes on, the helper watches the user's own input. A click, a key or scrolling outside Voxt's windows stops the task (`TestSGLiveUserInputStops`). Moving the mouse without a click does not stop it, on purpose: a nudge of the mouse is not the user taking over (`testWhoseInputCounts`). The rest of a flick on the trackpad does not count either. If the helper restarts, nobody sees that input for a moment, so the task stops too (`TestSGLiveWatchesAgain`). A request begins in the app where the user spoke. If Voxt is in front, it first brings that app back, and later in the request the app that was in front before Voxt, but not while the user speaks or types in Voxt. If a third app is in front at the first look, Voxt does not look at it, and the task ends with a sentence that says so (`TestSGLiveLooksOnlyWhereTheUserSpoke`). An app that was restarted before **Resume task** is still the same app (`TestSGLiveResumesInARestartedApp`). Words from the microphone of the card begin in the app that you are in at that moment, while a result is still inserted where the task was first spoken (`TestSGLiveCardMicrophoneBeginsInTheAppInFront`). After a look or an act, the task may go on in other apps (`TestSGLiveHome`). During that time the browsers of App enhancement show their pages to Voxt, as App enhancement does.

## Events from the gateway

The first message of every connection is `{"type":"ready","screen":…}`. `screen` is `desktop` if the gateway works on the real desktop, `browser` if it works on its own browser, or `client` if it works on the client's screen through `call`. In browser mode, a task that another client started can still run. `Dial` waits for `ready` and refuses a gateway that begins with anything else, because such a gateway never says that a request ended. The card then tells the user to update the gateway. On the desktop, or with `client`, the gateway takes one client and closes a second connection with code 4001. It also does so for a moment after a client left, so `Dial` tries again for 2 seconds (`TestDialWaitsForItsPlace`). After that, the card says that another client uses the desktop (`TestSGLiveGatewayRefusesTheClient`).

If a request has an id, its events repeat it as `request`. `stopped` never has it, because one stop can end several requests, and events of the microphone, the voice front, and a `question_response` that is only an answer have none. When the request is over, the gateway sends `{"type":"ended","request":…}`: exactly one for each `text` with an id, and for each `question_response` that became a request, after all its other events, whether it finished, was ignored, failed, was replaced, or was stopped (`examples/sglive/tests/test_request_ids.py`). A request without an id gets neither.

An answer that replaces the task begins with a `user_text` that has the new id, before the `ended` of the task that it replaces. A client therefore waits for the new request only after it has seen the id in an event: a gateway that does not know `request` in a `question_response` never sends it, and takes the words as an ordinary answer. Voxt sends a new random id with each answer and shows the new request on the same card, with the words as a follow-up (`TestSGLiveQuestion`).

A card can have several requests: its first one and the follow-ups sent while it runs. `Turn` keeps them, and drops the events of requests that it did not send. Only `ended` ends a request. The other events say what the request came to, and `stopped` changes nothing. When every request of the card has ended, the card shows what the newest one that started came to (`TestTurnWithAFollowUp`). The recordings are in `internal/sglive/testdata`, and `TestRecordedSessions` plays each one. `examples/sglive/tests/test_client_screen.py` plays `calls_*.txt` to the real gateway too, so neither side can change alone.

| Event | Meaning | The outcome | Recording |
|---|---|---|---|
| `user_text` | The gateway has the text. | No | all |
| `task` | The gateway starts. `route` is `look` for a task that works from the screen, or the name of a single action. | No | `look.txt`, `routed.txt` |
| `action` | One action ran. `status` is `failed` if it did not work, or `uncertain`. For an uncertain one, `code` is `unchanged` or `unchecked` if the client did it, and absent if nobody knows whether it was done. | No | `routed.txt`, `failed.txt` |
| `action_feedback` | `no_effect` means that the screen did not change after the action `action_id`. | No | `no_change.txt` |
| `confirm_request` | The gateway waits for an answer to `id`. | No | `confirmed.txt` |
| `assistant_message` | `kind` is `question` if the gateway waits for an answer to `id`, or `progress`. Questions and confirmations are counted apart. | No | `question.txt` |
| `question_answered` | The question `id` has its answer. After a `text`, the event has the id of that text, which then ends. | Of that text | `question.txt`, `question_text.txt` |
| `declined` | The action was refused. | Yes | `declined.txt` |
| `done` | The task or the single action finished. `answer` is empty for a single action. | Yes | `look.txt`, `routed.txt` |
| `ignored` | The text was not a request, or the gateway's microphone interrupted a typed request before it started. In the latter case the event carries the original text and `reason` is `interrupted_by_speech`. | Yes | `ignored.txt`, `ignored_follow_up.txt` |
| `error` | Routing or the task failed. `code` is `model` if the gateway could not reach its model, `screen` if it could not read or use the screen, or `internal` for anything else, such as a key that does not exist. The app shows its own words for each, with `message` as the detail. Errors of the voice front have no code. | Yes | `error.txt`, `routed_failed.txt` |
| `stopped` | `reason` says why. `superseded` means that a new request replaced the task. | No | `stopped.txt`, `replaced.txt` |
| `dictation` | Dictation mode went on or off. In this mode a text has no `task` event. With `client`, a text that begins with the phrase gets `"on":true` again. `typing` means that the request also has text, which the gateway types next. A stop also turns the mode off. | Unless `typing` | `dictation.txt`, `dictation_text.txt`, `dictation_failed.txt`, `dictation_stopped.txt` |
| `call` | Only with `client`: the client should do `name` with `arguments` and answer with `call_id`. `name` is `act`, or `look` (see above). The `action` of an `act` is `type` with `text`, `click`, or another action, which Voxt refuses. | No | `calls_*.txt` |
| `ended` | The last event of the request. If it had no outcome, it was stopped or replaced. | No | all |
| `frame` | A screen preview from an older gateway or already in flight before `hello`. The client keeps its large read limit and discards these frames. None with `client`. | No | The client drops it. |
| `models_ready` | Startup warm-up received a reply from one or more local models (`router`, `executor`, `asr`). `models` lists the models that have answered so far. Sent as models finish warm-up, and right after `ready` on a new connection if any model has answered. | No | None |
| `screen_upload` | `state` is `start` right before a model request that carries a screenshot, and `end` when that request finishes, fails, or is cancelled. Requests can overlap, so a screenshot is on its way while any `id` has a `start` and no `end`. It never has `request`: the gateway can send a screenshot while the user still speaks, and a cancelled one can end after `ended`. The pictures for the voice front are announced too, one every few seconds even without a task. | No | None |

A request that is ignored or cannot be routed does not stop the task before it. A follow-up then leaves the card working, with its open confirmation, and the card says why the words did not start. If the task ended in the meantime, its card still shows that answer or error (`TestSGLiveTaskEndsBeforeItsRefusedFollowUp`). For words of another card, the app sends `stop` first, because the first card already says that it stopped (`TestSGLiveRequestThatDoesNotStart`).

The client ignores the `speech_started`, `speech_stopped`, and `front_*` events. They belong to audio that it does not send. It also ignores `session_state`, `action_started`, and the other `action_feedback`, which the page uses to draw the pointer. It ignores `mic_state` and `mic_control`, which are for the microphone of the gateway. It also ignores `models_ready` until the client tracks startup warm-up.

## Gaps in the protocol

The prototype works around these gaps or cannot handle them. They are input for the next gateway.

1. **A new connection learns nothing.** `ready` names only the kind of screen. The gateway sends no protocol version, running task, or open confirmation, so a client cannot recover after it reconnects. On the desktop, the gateway stops the task and drops the open confirmation when the client leaves. **Try again** therefore sends the request again, with the instruction to do only what is left, and the gateway asks for a new approval. With `client`, it sends only the user's words if Voxt did nothing for them yet.
2. **The client does not show that the models are loading.** On a Mac with a local model, the first request waited 21 seconds for the model to load, and the client could not show why. The gateway now sends `models_ready` with the `models` that answered startup warm-up (and right after `ready` on a new connection once any model has answered). The client does not use it yet.

## Record the sessions again

The recordings `calls_*.txt` come from the real gateway with `--client-screen`, no model, and a client that sends scripted results. The others come from the real gateway with scripted model replies, a headless browser, and the local form page. A client that sent the messages of each session wrote down both directions and left out the frames. If the gateway changes an event, record the sessions again. `TestRecordedSessions` then shows what the client has to follow.
