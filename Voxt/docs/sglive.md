# SGLive client

SGLive (`examples/sglive`) is a gateway that works on a screen from spoken or typed requests. This page is the protocol between Voxt and that gateway, as the prototype uses it. The client is `internal/sglive`. Two programs use it: the app (`app/tasks_sglive.go`), as an experiment that is off by default, and `cmd/voxt-sglive` in a terminal. The SGLive that Voxt for Mac itself contains does not use it: it has [its own bar](#the-sglive-in-voxt).

## The settings of the SGLive in Voxt

If Voxt contains SGLive, Settings → SGLive (under Features) turns it on. The section shows only what you decide: the model, the consents, the shortcut, and a permission that is missing. The rest is automatic, and nobody has to set it:

- **Speech model.** SGLive hears you with the speech model of Transcribe. The section names it only while it is not ready, or if it is an online service, which needs your consent.
- **Check of the model.** Voxt sends one small test picture when you choose a model and each time SGLive opens. The section shows a check that failed or was slow.
- **Microphone.** SGLive listens with the microphone set in System Settings → Sound, not with the one chosen in Microphone and sound.
- **Sounds.** The start sound plays at the press of the shortcut, before anything else happens, and a different one once SGLive has started (`TestSGLiveStartSounds`). That one is Voxt's own Vibraphone, or Wood or Kalimba if Vibraphone is a sound of a recording already. It waits for the microphone if that turns on too, and does not play if the microphone fails or the start sound is None. Until then a notice as wide as the box of a dictation says “SGLive 正在启动” (`TestSGLiveStartNoticeIsWide`), and then the bar says “SGLive 启动成功” for three seconds (`test_approved_start.py`). Voxt tells the bar when it plays that sound, so neither comes before the microphone is open. The start and stop sounds of Settings → Microphone and sound also play when SGLive's microphone turns on and off, but not while Voxt records for itself (`TestSGLiveMicSounds`).
- **Proxy.** SGLive uses the proxy of the Mac, not one set in Voxt.
- **Language.** The bar is in Chinese if the first language of macOS is Chinese, and otherwise in English. You can speak either to it.
- **Look.** The bar opens in the theme, the accent color and the reading font of Settings → Appearance, like the other overlays. Turn on **Larger floating bar** in Settings → SGLive to enlarge the text, buttons and captions. Changes take effect the next time SGLive opens.

## Try it in the app

Set `VOXTNEW_SGLIVE` to the address of a running gateway when you start Voxt. The gateway takes one client on the desktop, and by default that is its own floating controls, so start it with `python -m gateway --desktop --no-native-client`. Quit a Voxt that is already open first.

```sh
open --env VOXTNEW_SGLIVE=ws://127.0.0.1:8900/ws build/darwin-arm64/Voxt.app
```

Every task then goes to that gateway instead of DeepSeek Harness. Turn on Tasks in Settings, press the task shortcut, say what to do, and select **Send**. Voxt then brings the app that you spoke in back to the front, because the gateway acts in the app in front (`TestSGLiveSendGivesTheFrontBack`). The card shows each action, asks before the gateway sends, submits, deletes, or pays, and has the **Stop** button. If SGLive asks a question, answer it on the card or in your next words to the same task. An answer that begins with "new task:" or "换个任务" replaces the task on the same card. **Don't answer** tells SGLive to go on without it (`TestSGLiveQuestion`). An action after which the screen did not change says "no change seen". While a screenshot is on its way to a model, the card says **Sending the screen**, and the folded card shows an upload icon, for at least one second each time (`TestSGLiveSaysThatItSendsTheScreen`).

While you speak or write to a task, SGLive does nothing, and the card says **Paused**. The pause starts with the recording or your first key and ends when you send or clear the draft (`TestSGLiveComposing`, `TestSGLivePausesForAFollowUp`). It also ends when you leave the draft, or 30 seconds after its last change. Your words then stay in the draft, and the next change pauses the task again (`TestSGLiveUnfinishedDraft`). Whenever you send new words, the action that runs is cancelled and nothing more is done for the old request until the gateway has them (`TestSGLiveWordsStopAnAct`). With `--client-screen`, a plain dictation pauses the task too, because a click of Voxt could move the field that its text goes to. Any other gateway goes on during a dictation (`TestSGLiveUserIsBusy`). If the gateway works on the desktop, a click or a key press still stops the task, so there the pause helps only while you speak. Only while SGLive on macOS waits for your answer may you click and type in Voxt.

Selected text stays in Voxt: the gateway sees the screen itself, and a stop word in the text would stop it. All tasks share one connection, so the words of a second task stop the first one (`TestSGLiveSecondTask`). Each card has a conversation of its own, so SGLive does not mix up what was said and done for different cards (`TestSGLiveConversationOfACard`). A task goes on only with what began it: after you change the variable, start a new task (`TestSGLiveTaskKeepsItsBackend`).

The gateway can also leave the screen to Voxt: start it with `--client-screen`. It then needs no permission of its own. So far such a gateway asks Voxt to type, and to look at the screen and click ([below](#looks-and-clicks)). Put the cursor in a text field, press the task shortcut, and say "Start dictation. The meeting is at three." Voxt types the text there, and nowhere else: if you moved to another field or changed the selection, it types nothing and the card says why (`TestSGLiveDictatesHere`). A task can click only the controls that Voxt lists. Its other actions fail, and the model is told so.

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

Before Tasks first go to the gateway, Voxt says that it can send pictures of the whole screen to its model, and sends nothing before Got it (`TestTaskToldOther`). The Screen Recording and Accessibility permissions belong to the app that started the gateway, or to Voxt with `--client-screen`. Voxt learns which only when a task connects, so the settings show no state. Lab → Experiments opens both in System Settings. With `--client-screen`, Voxt checks its Screen Recording permission before it sends the words of a task. If it is missing, macOS asks the user for it (only once), and the task ends before it starts, with a card that says where to allow it (`TestSGLiveNeedsScreenRecording`).

Both apps use the same data folder, and only one of them runs at a time. Sign with a fixed identity to keep the permissions after a rebuild ([development.md](development.md)).

If the gateway runs from a folder that must not change, such as a signed app, pass `--session-log-dir` with a folder outside it.

## The page of the SGLive in Voxt

While SGLive is on, it has a page in the sidebar, under Features (`TestSGLivePageShows`). Settings → Appearance → Features in the sidebar can hide the link without stopping SGLive. An open bar keeps the link visible. The page has no number shortcut, and those of the other pages stay as they were.

The page has one main button. It opens SGLive with the microphone on, or closes it (`TestSGLivePageOpens`). The second click of a double click does nothing, so closing does not turn the microphone on again. While SGLive waits for a permission, the main button opens System Settings, and **Close SGLive** is next to it. The microphone also turns on after that wait, or if you open it again there after a failure. If a model, a speech model or a consent is missing, the page says so and the button leads to where you solve it (`TestSGLivePageSetup`). After a failure you can open SGLive again, and a second button leads to the service or the permission that was the reason (`TestSGLivePageAfterAFailure`). Below are the shortcut, the model, a link to the settings and three examples. The sidebar says **Open** while SGLive is open. If you turn SGLive off, the page goes away and Home takes its place.

## The SGLive in Voxt

Voxt for Mac can contain the gateway with a Python of its own, in `Contents/Resources/sglive` (Apple silicon only). If `features.sglive.on` is set, Voxt opens it with its own bar: the microphone, typing, Stop and the confirmations are the gateway's. Voxt adds the shortcut, the permissions, the key of the model, and the recognizer. Tasks have nothing to do with it. With `VOXTNEW_SGLIVE`, Voxt starts none of its own (`TestSGLiveIsOff`). The process is `internal/sglive/gateway.go` and `process.go`, its transcription address is `ears.go`, and the app's part is `app/sglive_run.go`, `sglive_run_gateway.go`, `sglive_run_speech.go` and `sglive_run_check.go`.

**Live subtitles.** Ask the native bar to caption the sound of a video. The router can call `voxt_captions` with `show` (saved position), `top`, `bottom` or `hide`. The gateway sends a `captions` event with that action to Voxt. Top and bottom refer to the screen. Voxt records system audio only, leaving the microphone available for commands. Its existing translation, history, final transcription and summary settings apply. These can save audio and use configured services. The bar acknowledges the request. Voxt reports any wait or failure separately.

- For system-only subtitles, hide stops capture. Show within five seconds resumes the same session. During saving, the latest show or position request waits up to five seconds for a new system-only session. Hide cancels the request. If saving takes longer, ask again after it ends.
- A save question cancels any pending start. With history off, saving or discarding requires a choice on the meeting card. With history on, Voxt keeps a short recording after 30 seconds if its “Started by mistake?” question goes unanswered. Neither show nor hide answers the question. Ask again after deciding.
- For a meeting already showing subtitles, hide stops the caption display and returns to the meeting view. Microphone and system recording continue. Show can restore those subtitles in the same meeting. The saved meeting mode and collapse preference are unchanged by hide. For other recordings, switch to subtitles on the meeting card.

**The bar.** The shortcut opens the bar with the microphone on, and then turns the microphone off and on (`TestSGLiveBarShortcut`). [Its page](#the-page-of-the-sglive-in-voxt) opens it with the microphone on too. The menu bar and the settings open it with the microphone off. Its x, or **Close SGLive** in the menu bar or on the page, closes it. Nothing else opens the microphone: not the button of the notice after a failure, not the end of a dictation (`TestSGLiveMicStaysOff`).

| What happens | What Voxt does |
|---|---|
| A model, a recognizer or a consent is missing | Starts nothing, and says what is missing (`TestSGLiveNeeds`, `TestSGLiveNeedsARecognizer`). |
| The user clicks x | Nothing more: the bar is closed (`TestSGLiveClosedByItsUser`). |
| A permission is missing | Has macOS ask for one after the other, waits for each, and goes on by itself (`TestSGLiveAsksForOnePermission`). |
| The model or the recognizer cannot work | Closes the bar and says which one, and where to change it (`TestSGLiveModelCannotWork`, `TestSGLiveSpeechServiceCannotWork`, `TestSGLiveSpeechModelDoesNotLoad`). |
| The model or an online recognizer does not answer the check in time | Shows a notice; the bar stays open (`TestSGLiveModelCannotWork`, `TestSGLiveSpeechServiceCannotWork`). |
| It cannot start, is not ready within a minute, or crashes | Says so, with a button to start it again. Voxt never starts it again by itself. |
| The model, its address, its key or a consent changes, or SGLive is turned off | Closes the bar (`TestSGLiveChanges`). |
| The Mac goes to sleep, or Voxt quits | Closes the bar, also while macOS asks about the Keychain (`TestSGLiveQuitsWhileTheKeychainAsks`). |
| Voxt crashes | The gateway's input ends, so it ends itself. |
| An update replaced Voxt on the disk | Starts nothing until Voxt is reopened (`TestSGLiveNeedsTheSameVoxt`). |

To end the process, Voxt closes its standard input, sends SIGTERM after 5 seconds, and SIGKILL 2 seconds later (`TestGatewayIsKilled`). On Windows, which has no SIGTERM, it ends the process after the 5 seconds (`TestGatewayIsKilledAtOnce`). A new bar waits for the end of the old process.

**The notices.** What Voxt has to say about SGLive shows in the one voice panel: in a card or in Rewrite if one is open, and never in place of a recording (`TestSGLiveInTheVoicePanel`). Settings → SGLive and the page keep it in sight.

**The check of the model and the recognizer.** Each time the bar opens, Voxt sends the model one small test picture, as the settings do when you choose a model. A hosted model charges for it. It goes out once the permissions and the key are there, and the bar does not wait for the answer. It goes through the proxy of the Mac, as SGLive's own requests do. An online recognizer gets the connection test of its settings, which sends silence. A recognizer on this Mac is loaded, which the first utterance needs anyway. Voxt closes the bar only for what stays wrong: no connection, a refused key, a model that is not there, a wrong address, or a speech model that does not load. If an answer is slow, a notice says so and the bar stays open. It also stays open if the service is busy or fails, or it refuses the test request: the first request then says what is wrong. A result for a bar that is closed does nothing (`TestSGLiveCheckComesLate`).

**A request that fails later.** The bar says in one sentence, in its own language, which service failed and where to look. The gateway writes the reason to standard error in a line that starts with `SGLive could not do a request:`, and Voxt puts these lines into its log (`TestGatewayLogsFailedRequests`). The error of a service is there with its text, without the key and the secret path. Any other error can quote what you said or what is on the screen, so the line has only its type and the place in the code. If Voxt could not recognize an utterance, it also shows a notice with the button to the right settings, once for each open bar (`TestSGLiveSpeechFailsLater`).

**The lines between them.** The first line on the gateway's standard input is `{"token":…,"key":…,"request":…,"asr_base_url":…}`. Later lines are `{"mic":true}`, `{"hold":true}`, `{"raw_mic":true}` and `{"stop":true}`. The gateway writes `{"event":"ready","port":…}`, `{"event":"mic","active":…}` and `{"event":"typing","active":…}`. The token, the key and the address are in that line only: not in the arguments, the environment, the log or an error (`TestGatewayGetsSecretsOnlyOnItsInput`, `TestSGLiveDoesNotStart`). Before Voxt reads the key, it checks that the service is still saved with the address that you chose. `request` says how the service wants its requests. It is absent for a custom server, and the gateway then asks as an SGLang server wants it. The request settings of the text clean-up are not in it, as they were not when the model was checked with a picture (`TestSGLiveLeavesOutTheCleanUpSettings`).

**What it hears.** The gateway finds where an utterance ends, and sends it as a WAV file to `asr_base_url`. That is an address of Voxt on 127.0.0.1 with a secret path, and any other path gets 404 (`TestEars`). Voxt recognizes the utterance with the model of Transcribe and with the dictionary, so no second speech model is loaded (`TestSGLiveHears`). It does not look for speech in it again: the check of a dictation takes a "stop" of less than 250 ms for noise (`TestUtteranceShortStop`). The speech model MOSS has that check of its own and can still miss one. Nothing of it goes into the history or the log. Another recognizer on this Mac is used from the next utterance on. One online needs a consent of its own, and without it the bar closes. Voxt loads the model when the bar opens and when the microphone goes on. The speech server does one request after another, so an utterance waits for the one that runs. A dictation or a file goes there in pieces of at most a minute, and the utterance comes in between. With Qwen3-ASR 1.7B on one Mac, a short sentence took 0.13 s, and 2.1 s (at most 2.5 s) while a long file was transcribed. The first one after a start took 5.6 s, because the model has to load.

**Polishing a request.** With `features.sglive.polish`, the gateway sends the words of a spoken request to `asr_base_url` + `/polish` as `{"text":…}`, and Voxt answers with the same field after the clean-up of Transcribe, with its prompt, dictionary and snippets (`TestPolish`, `TestPolishSnippets`, `TestEarsPolish`). The gateway uses that text as it is: for the caption, the task, the text to type and the history. The same holds for text in dictation mode and for the answer to a question of SGLive. The clean-up can therefore change any word, as in a dictation. The router works on the words as they were said, at the same time. A stop, words that are not for SGLive, a yes or no to a confirmation, and keys and apps that the gateway knows without the router do not wait. Everything else waits at most 3 seconds. If the router finds text to type, it reads it again from the cleaned text. If no model is ready or the clean-up fails, the words are used as they were said. The dictionary's aliases are replaced in what SGLive hears also with the setting off.

**While Voxt records.** SGLive hears nothing while Voxt records the microphone itself: for a dictation, a translation, a rewrite, a note, a task, or a try in the settings, also during a meeting. Those words are not for SGLive. The hold lasts as long as the recording, so it also ends if the recording fails, is cancelled, or the helper restarts (`TestSGLiveHeldByADictation`, `TestSGLiveHoldEndsWithAFailure`). It goes on when Tab or a shortcut makes the recording another feature's (`TestSGLiveHeldWhileFeaturesSwitch`). During a hold the shortcut never turns the microphone on.

A meeting, subtitles and a voice memo do not hold SGLive. Its microphone goes off when one of them starts to record the microphone, and the shortcut or the bar turns it on again (`TestSGLiveDuringAMeeting`). It then stays on through a pause. The recording also hears what you say to SGLive. Until the recording ends, the microphone opens without echo cancellation: macOS applies that to the whole device, and the recording got about 35 dB quieter. SGLive can then hear what the speakers play, so headphones help.

**A microphone that does not open.** The gateway answers each `mic` line with what came of it, so after a failure the next press of the shortcut asks for the microphone again (`TestSGLiveMicDoesNotOpen`).

**Stopping.** On a Mac your own clicks, keys and scrolling do not stop the task (`test_the_users_own_input_does_not_stop_a_mac_task`). Only the stop button of the bar, SGLive's own shortcut and quitting do. Without a task the shortcut turns the microphone on or off (`TestSGLiveOneShortcut`). The gateway decides which. There is no other shortcut to set for the stop. A press that comes late, after a change of the shortcuts, only stops. Esc does not stop the task (`TestSGLiveEscape`), also when it closes a card (`TestSGLiveInTheVoicePanel`). Neither does a word: recognition takes other words for a stop (`test_a_stop_word_does_not_stop_a_task`). “停” still says no to a confirmation, and “别发了” is a change to the task: SGLive does not send.

**Keys of SGLive.** The keys that SGLive types are none of yours: they fire no shortcut, switch no recording, and a waiting card or a shortcut being recorded does not take them (`HotkeyInjectedTests`). What you type in the bar is for the bar: meanwhile a waiting card has no keys, so C and Return do not copy or insert its answer (`TestSGLiveTypingBesideACard`).

**Network.** SGLive reaches its model through the proxy of the Mac, not through one set in Voxt, and so do both checks of the model (`TestSGLiveModelIsCheckedOnItsOwnWay`). It never uses a proxy for Voxt's own address on 127.0.0.1.

**Permissions.** The gateway needs Accessibility, Screen Recording and Input Monitoring, and its microphone program needs Microphone. Before each start, Voxt has the gateway read the first three (`--permissions`), because macOS can judge it apart from Voxt. Voxt gets what is missing one by one, in the order Microphone, Accessibility, Screen Recording, Input Monitoring: macOS asks, Voxt names that permission in a notice and in Settings → SGLive, and reads it again every 2 seconds. Input Monitoring is last because Voxt can have it with Accessibility. If one is not there after 5 minutes, nothing starts, and Voxt names it (`TestSGLiveNeedsPermissions`). Windows has only the microphone to ask about (`TestSGLiveNeedsOnlyTheMicrophone`).

**Held keys.** The gateway releases what it holds when its input ends or on SIGTERM. After a crash or SIGKILL it cannot, so Voxt's helper does it: it follows the gateway's events while the process lives (`screen.follow` in [helper-protocol.md](helper-protocol.md), `TestSGLiveNewHelper`). A key that you hold yourself stays down. The helper on Windows does not have `screen.follow` yet, and the log says so at each start.

Not checked yet on a real Mac: the real gateway and its bar, the permission dialogs, the events of the real gateway in the helper's tap, and sleep.

## The gateway inside Voxt for Mac

`scripts/build-sglive.sh` puts the gateway and a Python of its own into `resources/darwin-arm64/sglive`, which `go tool mygo build` ships as `Voxt.app/Contents/Resources/sglive`. Voxt starts the first of these. The second is for a Voxt that acts itself, which is not in the app yet:

```sh
# SGLive as it is on its own, with its floating bar and its microphone
sglive/bin/python3.12 -I -B -m gateway --supervised --desktop --native-client --executor-notes --session-log-dir DIR --max-steps 50 --executor-base-url https://host/v1 --executor-model MODEL
# Voxt as the client, which connects itself
sglive/bin/python3.12 -I -B -m gateway --supervised --client-screen --executor-base-url https://host/v1 --executor-model MODEL
```

`-I` and `-B` keep the user's own Python packages out and write nothing into the signed app.

1. **Start.** Voxt writes one line of JSON to standard input, `{"token": "…", "key": "…"}`, and keeps the pipe open. The token is new for each start and has at least 32 characters. The key is the one of the model service, and is left out for a service without one. Both hold only visible ASCII characters. They are never arguments, and the gateway writes them neither to its output nor to its errors. API keys in the environment are ignored. The field `asr_base_url`, for example `http://127.0.0.1:50123/SECRET/v1`, is optional and takes the place of `--asr-base-url`. The gateway reaches an address of this Mac directly, also if a proxy is set. It comes here because its path can hold a secret, and an error of that service names only its HTTP status. The optional field `request` says how the service wants its requests: `{"max_tokens_field": "max_completion_tokens", "extra_body": {"thinking": {"type": "disabled"}, "temperature": null}}`. With it the gateway leaves out the fields that only an SGLang server knows, and applies `extra_body` to every Chat Completions request as a JSON merge patch, as Voxt does with a service's request settings, so `null` takes a field out. Requests that go to Claude for the screen use Anthropic's own format and do not change.
2. **Ready.** The gateway takes a free port on 127.0.0.1 and writes one line to standard output, `{"event": "ready", "port": 49888}`. Its messages go to standard error. With `--native-client` the line comes when the bar runs and is shown, at the latest after 30 seconds. The microphone is off then.
3. **Connect.** With `--native-client` the gateway's own client is connected, and Voxt opens no connection: a desktop has only one client. Otherwise Voxt opens `ws://127.0.0.1:PORT/ws` with the header `Authorization: Bearer TOKEN`. Without the right token the answer is HTTP 403. The page, `/metrics` and every other address answer HTTP 404.
4. **Microphone** (with `--native-client`). Each later line on standard input is one of these. Any other line is ignored with a message on standard error that does not repeat it.
   - `{"mic": true}` and `{"mic": false}` turn the microphone on and off, as its icon on the bar does. If it is just opening or closing, the last line counts once that is done.
   - `{"hold": true}` is for the time that Voxt records for itself. The microphone stays as it is, but SGLive hears nothing. A sentence that is being said or recognized is dropped. During a hold neither the icon nor `{"mic": true}` opens the microphone. Both can close it. A running task goes on, and the shortcut still stops it. `{"hold": false}` ends the hold, and SGLive starts from nothing.
   - `{"raw_mic": true}` makes the microphone open without echo cancellation, also from the bar, until `{"raw_mic": false}`. One that is open stays as it is.
   - `{"stop": true}` stops the task at once. Voxt sends it for a press of SGLive's shortcut while Voxt records, and for a late one.
   - `{"stop_or_mic": true}` or `false` stops a running task, or without one does what `{"mic": …}` does. Voxt sends it for SGLive's shortcut while the bar is open. The microphone event that follows says how the microphone is.
   - `{"stop_keys": "⌥Esc"}` is the name of the shortcut that stops, for the bar. Voxt does not send it. `{"stop_keys": "Esc"}` makes Esc stop the task. At the start, and with `{"stop_keys": ""}`, it does not.

   The gateway writes `{"event": "mic", "active": true}` or `false` to standard output at each change, also when the user clicks the icon or the microphone fails. It also writes one after a `mic` line that changed nothing, so that Voxt learns of a microphone that did not open. An event says how the microphone is now. Lines that come close together can share one, so do not count them.

   It writes `{"event": "typing", "active": true}` when the user starts typing in the bar's field, and `false` when that ends.

   The gateway watches the user's keys and mouse. An action that meets them is cut short, and the task goes on with a new look at the screen once the user pauses. With `--supervised` the gateway watches behind Voxt, so a shortcut that Voxt swallows does neither.
5. **End.** Voxt closes standard input. A crash of Voxt closes it too. The gateway then ends the connection and the task, lets go of a key or a mouse button that the task holds, closes the bar and the microphone, also if they hang, and exits, at the latest after 4.5 seconds. SIGTERM does the same but has no time limit. After SIGKILL the gateway can let go of nothing, so Voxt sends it only if the process still runs well after that, and then has to release the keys and the mouse button itself.

While it is open, SGLive remembers the conversation, so asking the same thing again can get an answer from memory. Closing SGLive and opening it again begins a new conversation. The memory is not written to a file, also not to `--session-log-dir`. Only `--dump-dir`, which is for debugging, keeps what was said and done.

| Exit code | Meaning |
| --- | --- |
| 0 | Standard input ended, or the user closed the bar with x |
| 1 | The bar or its connection failed after the ready line |
| 2 | Wrong arguments, or a line on standard input that cannot be used |
| 3 | The start failed, for example because a permission is missing or the bar did not come. Standard error says why |
| 4 | The gateway was stuck and did not end in time. A key may still be down |
| SIGTERM | It ended because of that signal |

**A process that waits.** While SGLive is on and its bar is closed, Voxt keeps one such process that has loaded its libraries and waits for its first line, so that the shortcut opens the bar at once (`TestSGLiveOpensWithTheSpareProcess`). It takes about 110 MB of memory. It has no key, shows nothing and reads no screen. Voxt starts it only if macOS gives SGLive all three permissions, because macOS can keep refusing a process that started without them (`TestSGLiveHasNoSpareWithoutPermissions`). Another setting replaces it. If it is gone or does not fit, the shortcut starts a new process.

`sglive/bin/python3.12 -I -B -m gateway --permissions` prints which of the three macOS permissions Voxt has, for example `{"accessibility": true, "screen_recording": false, "input_monitoring": false}`. It only reads them and opens no dialog.

On Windows `--supervised` works with `--client-screen`, and with `--desktop` but not `--native-client`. Voxt for Windows starts the gateway from `sglive\python.exe` in its folder, if it is there, with the arguments it uses on the Mac. No release contains it yet, and a gateway that refuses `--native-client` ends before its bar opens. Windows has no SIGTERM, and `TerminateProcess` is like SIGKILL, so Voxt closes standard input and waits. A stuck gateway lets go of the mouse button before it exits with code 4. The gateway does not watch the keys behind Voxt there, so a shortcut of Voxt counts as input of the user.

The bar and the microphone are programs of their own. They get no key and no token, not even in their environment. `scripts/build-sglive.sh` compiles the microphone program, `gateway/sglive-native-mic`, so the user's Mac needs no compiler. It signs it with the entitlement `com.apple.security.device.audio-input` (`scripts/sglive/microphone.entitlements`), which `mygo` keeps. macOS asks for the microphone in the name of Voxt, with the `NSMicrophoneUsageDescription` of `mygo.json`.

`scripts/sglive/check.sh DIR` checks a runtime. It starts the gateway with its bar too, but with a stand-in for the bar's window and for the screen, and it never runs the microphone program. `scripts/build-sglive.sh` and `scripts/release-verify.sh` run it. After a change of `scripts/sglive/requirements.in`, write `requirements.txt` again with the command in that file, and update [NOTICE](../NOTICE).

## Try it in a terminal

```sh
go run ./cmd/voxt-sglive -url ws://127.0.0.1:8900/ws
```

Type one request a line. `y` or `n` answers the confirmation of your own request, and the line after a question answers it. The confirmation of another client has no "y or n", and `y` or `n` then sends nothing (`TestRunLeavesTheConfirmationOfAnotherClient`). `stop` or Ctrl-C stops the task. If the gateway works on the desktop, you cannot answer here: the key press goes to the terminal, so it stops the task.

## Who does what

Voxt captures speech, recognises it on this Mac, shows the state, and asks the user to confirm. The gateway decides what a request means, reads the screen, and acts. With `--client-screen` it calls for each act instead, and Voxt does it (`internal/sglive/hand.go` and `click.go`, `app/tasks_sglive_screen.go` and `tasks_sglive_press.go`). The gateway runs on the same computer as the screen, so the client dials only loopback addresses and follows no redirect (`TestDialOnlyThisComputer`, `TestDialFollowsNoRedirect`).

## Messages from Voxt

One WebSocket at `/ws` carries JSON text messages.

| Message | Meaning | Client | Recording |
|---|---|---|---|
| `{"type":"hello","pid":…,"frames":false,"screen":true}` | Identify the process showing confirmations and opt out of screen previews on this connection. `screen` says that the client answers `call`. The app sends it only to a gateway whose `ready` has `client`. Without it, such a gateway answers each `text` with an `error`. | `Dial` | all (recorded before the preview option); `screen`: `calls_*.txt` |
| `{"type":"text","text":…,"id":…}` | A request. It replaces the running task. `id` is optional: a string of 1 to 64 characters that the client chooses. Any other value counts as no id. The client sends a new random id with each text. `conversation` is optional, by the same rules: the gateway remembers what was said and done for each conversation apart, for the 20 used last, until the client leaves. The app sends one for each card. A gateway with `--client-screen` also gets `app`, the name of the app where the user made the request. | `SendText` | `look.txt`, `replaced.txt`; `app`: `calls_*.txt` |
| `{"type":"call_result","call_id":…,"output":…,"image":…}` | What a `call` came to. Exactly one for each. Only a `look` that worked has `image`, a JPEG in base64. | `CallResult` | `calls_*.txt` |
| `{"type":"confirm","id":…,"ok":…}` | The answer to the confirmation with that id. | `Confirm` | `confirmed.txt`, `declined.txt` |
| `{"type":"question_response","id":…,"text":…,"request":…}` | The answer to the question with that id. `request` is optional: a new id, by the rules for the `id` of a `text`. If the answer begins with "new task:" or "换个任务" and more words follow, it replaces the task and is a request with that id. Any other answer starts no request, and no event has its `request`. Without a `request`, the answer to a request with an id is only an answer, also if it begins with "new task:". A `text` answers the question too, and one that begins with "new task:" replaces the task. Only a `text` without an id, or speech, can also answer a confirmation. | `Answer` | `question.txt`, `question_text.txt`, `question_replaced.txt` |
| `{"type":"stop"}` | Stop everything. | `Stop` | `stopped.txt`, `stop_then_send.txt` |
| `{"type":"composing","on":…}` | The user speaks or types the next request. While `on` is true, the running task waits and does no action. To replace the task, send `text` first and `"on":false` after it, so that the old task does nothing in between. `"on":false` alone lets the task go on. If several clients compose, the task waits for all of them. On the desktop, a key press or click still stops the task, so there it helps only with speech that the client recognises. | `Composing` | `composing.txt` |

A click or a key press of the user does not stop a task, but the action that meets it is refused. The click on **Allow** or on an answer is such a click. While a confirmation or a question is open, the gateway on macOS and Windows therefore does not count input on the windows of the process that `hello` names (on Windows, using the top-level window owner so clicks inside a WebView2 child window still count as the client). Input anywhere else makes the gateway refuse the action after the yes and look again. So a yes cannot act on something that the user selected meanwhile. Esc stops the task on both, except inside Voxt (`test_only_input_on_the_client_answers_what_the_gateway_asks` and `test_windows_only_input_on_the_client_answers_what_the_gateway_asks` in `examples/sglive/tests/test_desktop.py`). When a client sends no `pid` in `hello`, the click on **Allow** counts as well, and the gateway asks again after a new look.

The gateway also takes microphone audio as binary messages and a `goto` message in browser mode. The client sends neither.

A `text` with an id never approves an action, also if it says "yes" and if the confirmation belongs to another client. It declines the open confirmation, and then runs as a request (`test_a_text_with_an_id_never_approves`). The app and `voxt-sglive` therefore refuse a request while their own confirmation is open. If the confirmation opens just before the text goes out, the gateway declines it (`TestSGLiveConfirmationOpensBeforeTheWordsGoOut`).

### What an act came to

`output` is `{"result":…,"reason":…,"message":…,"change":…,"checked":…,"confirmed":…}`. `confirmed` is true if the user allowed an act that cannot be undone. It is absent for a switch of System Settings, which can be turned back. It is also absent if the card asked only because of a checkout page, because the gateway tells its model that a confirmed act cannot be undone, and each step of a checkout has its own Continue. `message` is one English sentence and never has the user's text.

| `result` | Meaning | What the gateway does | Recording |
|---|---|---|---|
| `done` | It was done. `change` is `seen` if Voxt saw it. A click has no `change`: Voxt does not check it yet. `checked` is `value`: the text reads back the same. | Goes on. Without `seen`, the action is `uncertain`. | `calls_dictation.txt` |
| `refused` | Voxt did not do it. `reason` is `stopped`, `user_spoke`, `user_input` (the user clicked, typed or scrolled) or `declined` if that was for the user. | After `user_spoke` it waits for the end of `composing` and calls once more. After the other reasons it ends the request. Otherwise the action failed. | `calls_stopped.txt`, `calls_user_spoke.txt`, `calls_key.txt` |
| `view_changed` | Not done: the user's field or selection is another one now. For a click: another window is in front, or the control moved or is covered. | The action failed. | `calls_view_changed.txt` |
| `failed` | Tried, and certainly not done. | The action failed. | |
| `unsure` | It may be done, for example because the field did not show the text, or because Voxt could not read it back. | The action is `uncertain`, and the request ends with an `error`. The gateway does not repeat it. | `calls_unsure.txt` |

Voxt does one act at a time, only for a request that goes on, and none while the user speaks or writes. Stop, `ended`, new words, and the end of the connection cancel an act that has not pasted yet. A paste that went out is still checked, and its real result is sent (`TestHandCancels`). The act of a new request waits for that (`TestHandWaitsForACancelledAct`). If the gateway no longer waits for a result, it ignores it.

### Looks and clicks

The gateway sends these calls for a task that works from the screen. The recordings do not have them: the tests in `app/tasks_sglive_press_test.go` play lines written by hand, and `examples/sglive/tests/test_client_screen.py` has a real gateway look and click with a scripted model.

- `look` takes no arguments. `output` has the fields of the helper's `screen.look` ([helper-protocol.md](helper-protocol.md)) without `jpeg`, or `{"error":…}` with one sentence. If the user ended the look, `reason` is `stopped` or `user_input` as for an act. Words of the user do not end a look.
- `act` with `{"action":"click","view":…,"control":…,"element":…}` presses control number `control`, from 1, of the look `view`. `element` is what the model aims at, in its words. Voxt uses it only to decide whether to ask. A click that the model aims by position goes to the smallest listed control there, if the name that the model gave is its whole name.

The gateway waits at most 10 seconds for a look, and with no limit for a click, because the card may ask. It does not look while the user speaks or writes. A look that failed ends the task with an `error`, or without another event if it has a `reason`. For a task, the results mean more than in the table above:

- `view_changed`: the gateway drops the rest of the model's reply, tells the model the `message`, and looks again. After three in a row, with no click done in between, the task ends with an `error`.
- `refused` with `user_spoke`: it looks again too, once the user has finished. This does not count toward the three.
- `failed`, `unsure`, and `refused` without a reason: it drops the rest of the reply, tells the model, and looks again.
- `declined` ends the task with `declined`. `stopped` and `user_input` end it without another event.
- `done` with `confirmed`: the model is told that the act cannot be undone.

For a click, Voxt asks the helper what it would press, and judges the names that are really on the screen (`internal/sglive/risk.go`). The words that need a yes are the gateway's own, and one table holds both to them (`TestRisk`, `examples/sglive/tests/test_client_risk.py`). Then the card asks, with no time limit, and shows the name of the control and of the app: "click Send in Mail" (`TestSGLiveAskNamesTheApp`). A yes counts for one click. If nobody knows whether an allowed click worked, Voxt does not do it again in the same request (`TestHandRepeatsNoUnsureClick`). A click that asked only because of a checkout page is not remembered: the card asks about the next one too (`TestHandAsksAgainAfterAnUnsureCheckout`).

On a checkout or payment page every button asks, whatever its name says, except one that leaves the page, such as Back or Cancel. The card then says "click Start in Safari (on a checkout page)" (`TestHandAsksOnACheckoutPage`, `TestSGLiveClicksHere`). If the button has no name on the screen, the card says that the words are SGLive's. Voxt knows such a page by its address, or by that of a page around it (`internal/sglive/risk_checkout.go`). A browser that gives no address is judged by names alone. The helper reads the address again right before the press, and presses nothing if it is another one. The address stays on this Mac: the helper leaves out the query, and Voxt neither logs it, shows it, nor sends it to the gateway. The rules are the gateway's own, and `risk_checkout.json` holds both to them (`TestCheckout`, `test_client_risk.py`).

In System Settings, Voxt also asks before a switch, unless its page or its name is known to be harmless, such as the page Displays or the switch Wi-Fi. So a page that macOS renames, or a language that Voxt does not know, asks once too often and not too little. Of the buttons there, only those ask that turn something off, let somebody in or turn a protection on, such as Turn Off Encryption or Allow. The row Firewall in the sidebar only opens a page and does not ask (`internal/sglive/risk_settings.go`, `TestSettingsRisk`, `TestHandAsksBeforeASecuritySwitch`). **Known gaps:** these buttons are known only in English and Simplified Chinese, and a choice from a menu there, such as when to ask for the password, does not ask.

While macOS asks for a permission, a password or the keychain, only the user may answer. Voxt then sends no picture and neither clicks nor types, also if the dialog came after the look or is not in front. The task ends, and the card says why (`TestSGLiveLeavesSystemDialogsToTheUser`, `TestSGLiveTypesNothingBesideASystemDialog`, `testNothingIsPressedWhileMacOSAsksTheUser`). **Known gaps:** a dialog of a process that is not in the list (`SystemPrompts`) counts as any other window. One is the question whether an app may send notifications, because the process that shows it also shows every notification. The other way round, the progress window "Verifying…" of a large downloaded app stops a task too, because it belongs to the process that asks whether to open the app.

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
| `action` | One action ran. `status` is `failed` if it did not work, or `uncertain`. | No | `routed.txt`, `failed.txt` |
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
| `models_ready` | Startup warm-up received a reply from one or more local models (`router`, `executor`, `asr`). `models` lists the models that have answered so far. Sent as models finish warm-up, and right after `ready` on a new connection if any model has answered. `loading` lists the local models that warm-up asked and that have not answered yet; it is left out when there is none. A model leaves it when it answers warm-up or a request, or when warm-up cannot reach it. A request that arrives first ends warm-up, so the models still in `loading` are the ones that this request may wait for. | No | None |
| `screen_upload` | `state` is `start` right before a model request that carries a screenshot, and `end` when that request finishes, fails, or is cancelled. Requests can overlap, so a screenshot is on its way while any `id` has a `start` and no `end`. It never has `request`: the gateway can send a screenshot while the user still speaks, and a cancelled one can end after `ended`. The pictures for the voice front are announced too, one every few seconds even without a task. | No | None |

A request that is ignored or cannot be routed does not stop the task before it. A follow-up then leaves the card working, with its open confirmation, and the card says why the words did not start. If the task ended in the meantime, its card still shows that answer or error (`TestSGLiveTaskEndsBeforeItsRefusedFollowUp`). For words of another card, the app sends `stop` first, because the first card already says that it stopped (`TestSGLiveRequestThatDoesNotStart`).

The client ignores the `speech_started`, `speech_stopped`, and `front_*` events. They belong to audio that it does not send. It also ignores `session_state`, `action_started`, and the other `action_feedback`, which the page uses to draw the pointer. It ignores `mic_state` and `mic_control`, which are for the microphone of the gateway. It also ignores `models_ready` until the client tracks startup warm-up.

## Gaps in the protocol

The prototype works around these gaps or cannot handle them. They are input for the next gateway.

1. **A new connection learns nothing.** `ready` names only the kind of screen. The gateway sends no protocol version, running task, or open confirmation, so a client cannot recover after it reconnects. On the desktop, the gateway stops the task and drops the open confirmation when the client leaves. **Try again** therefore sends the request again, with the instruction to do only what is left, and the gateway asks for a new approval. With `client`, it sends only the user's words if Voxt did nothing for them yet.
2. **The client does not show that the models are loading.** On a Mac with a local model, the first request waited 21 seconds for the model to load, and the client could not show why. The gateway now sends `models_ready` with the `models` that answered startup warm-up and the ones still `loading` (and right after `ready` on a new connection once there is either). The client does not use it yet.

## Record the sessions again

The recordings `calls_*.txt` come from the real gateway with `--client-screen`, no model, and a client that sends scripted results. The others come from the real gateway with scripted model replies, a headless browser, and the local form page. A client that sent the messages of each session wrote down both directions and left out the frames. If the gateway changes an event, record the sessions again. `TestRecordedSessions` then shows what the client has to follow.
