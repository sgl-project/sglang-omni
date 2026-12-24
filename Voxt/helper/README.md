# voxtnew-helper

The small Swift process VoxtNew runs beside its window, for what MyGo cannot do from Go:

- **capture**: record the microphone (AVAudioEngine) and stream mono PCM16 to the app (`capture.*`), falling back along the user's devices to the default input, with a watchdog for inputs that start without audio;
- **hotkeys**: watch the keyboard with a CGEventTap, so that `fn`, a single modifier, chords, double taps and long presses can be shortcuts, deciding on the tap's thread whether to swallow each key (`hotkey.*`);
- **text in and out**: what is focused in the app in front, its selected text (Accessibility, else ⌘C when the app allows), and pasting through the clipboard with keys after it and the clipboard put back (`textio.*`);
- **the app in front**: kept from NSWorkspace and told to the app (`app.frontmost`, `app.activated`, and `front` in each `hotkey.event`);
- **browser URLs**: the front tab's URL from the Accessibility tree only, with no Automation consent to ask (`browser.url`), and the apps to pick from for app enhancement (`app.list`) with their icons (`app.icons`);
- **a window's picture**: a JPEG of the window the user speaks into, for a language model that reads images, only when the user turned that on (`screen.window`, Screen Recording);
- **the screen in front**: the display as a JPEG without Voxt's windows, and the controls of the window in front, for a model that works on the screen (`screen.look`, Accessibility and Screen Recording);
- **acts on it**: a click on a listed control, text into the focused field, keys, and opening an app; each done once, and never after the user clicked, typed or scrolled (`screen.watch`, `screen.target`, `screen.act`, Accessibility);
- **the clipboard's picture**: a JPEG of the copied image, for Rewrite's language model, only when the user turned that on (`clipboard.image`);
- **permissions**: Microphone, Accessibility, Speech Recognition, Screen Recording and System Audio Recording as the helper sees them, and macOS's prompts (`permissions.*`);
- **the output's mute**: the default output device's mute while VoxtNew records (`output.*`), the mutes it made kept in a journal and undone when the app goes away, before sleep, or by the next helper.

It speaks [helper protocol 1](../docs/helper-protocol.md) over stdin and stdout; `internal/helper` supervises it (handshake, restarts, stderr to `~/Library/Logs/VoxtNew/helper.log`, call timings). The helper keeps no settings: Go decides (which device, when ⌘C may run, the delays, the keys) and passes it in the params. Its shapes come from the M0 spikes on a Mac (the project's `research/spikes.md`).

macOS checks the helper's permissions against Voxt.app, its responsible process: the prompts and System Settings name Voxt, and a helper outside the bundle (`VOXTNEW_HELPER`) has the app's grants too.

## Layout

```
helper/
  Package.swift              Swift 6, macOS 15, no third-party dependencies
  Sources/VoxtNewHelperKit/ pure logic, tested without permissions:
    Wire.swift, WireTypes.swift   the protocol (mirror of internal/helper/proto)
    HotkeyRecognizer.swift        chords, taps, double taps, long presses, swallowing
    PCMFramer.swift               PCM16 frames and levels
    CaptureSource.swift           downmix and resampling; the test-only file input
    Apps.swift                    app.list's merge; app.icons' sizes; the web area around the focus
    ManualAccessibility.swift     which apps get AXManualAccessibility, once per process
    ScreenRules.swift             screen.look's list: roles, names, order, limits; which window and display
    ScreenPress.swift             screen.act: what a press reaches, whose input counts, who wins when a stop and a press meet
    PageRules.swift               screen.target: the button of a web page that a press reaches, and the page's addresses
    ScreenChange.swift            screen.act: what counts as a change after an act, where it is, when to stop looking
    InputRules.swift              screen.act: which focus takes text, what Return presses, reading text back, app names, held keys
    KeyCombo.swift                screen.act: the names of keys and shortcuts
    KeyLayout.swift               screen.act: which key types a character on the current layout
    OutputMute.swift              the output's claims and their journal (MuteClaims), the watch's changes
  Sources/VoxtNewHelper/    the executable:
    main.swift, Server.swift      stdin/stdout, hello, routing, the capture job, slow-request lines
    Capture.swift                 AVAudioEngine, devices, watchdog
    Hotkey.swift                  the event tap
    FrontApps.swift               the app in front, AXManualAccessibility (Electron apps, app.configure's browsers)
    TextIO.swift                  focus, selection, paste
    Browser.swift                 browser URLs (AX), app.list
    AppIcons.swift                app.icons: apps' icons as PNGs
    ScreenWindow.swift            screen.window: a JPEG of an app's front window (ScreenCaptureKit)
    ScreenLook.swift              screen.look: the controls (AX) and the display's picture
    ScreenAct.swift               screen.target and screen.act: the checks, the press action and the mouse click
    ScreenCheck.swift             screen.act: the control (AX) and the display's picture before and after an act
    ScreenInput.swift             screen.target and screen.act: text, keys, opening apps
    InputWatch.swift              screen.watch: the user's own input
    ClipboardImage.swift          clipboard.image: the copied image as a JPEG
    Permissions.swift             Microphone, Accessibility, Speech Recognition, Screen Recording, System Audio Recording
    Output.swift                  Core Audio's output devices, their listeners, undoing on exit and sleep
  Tests/VoxtNewHelperKitTests/  FixtureTests (helper/Fixtures), the recognizer, the framer, the file input, ManualAccessibility, ScreenRules, OutputMute
  Sources/VoxtNewANEKit/    voxtnew-ane's pure logic:
    LogMel.swift                  Cohere Transcribe 2's input features (transformers' feature extractor)
    ANEWire.swift                 its input frames and output events
    SpeechTrack.swift             a stream's audio, the speech gate, where to cut a long sentence
    Silero.swift                  Silero VAD v6 on the CPU, the speech gate when sileroDir is given
    LiveStream.swift              a stream's partials, pieces and final; the streams sharing one model
    LiveStream+Meeting.swift      merged meeting streams (S frames): mixing, speaker-change cuts, who is the local user
    Diarization.swift             Nemotron 3 streaming diarization: the mel, the embedder, the steps
    SpeakerCache.swift            Nemotron 3 speaker cache (AOSC) and FIFO
    ANEText.swift                 SentencePiece tokens to text; joining sentences
  Sources/VoxtNewANE/       voxtnew-ane: main.swift (serve, file, diar), CohereModel.swift and NemotronStep.swift (Core ML)
  Tests/VoxtNewANEKitTests/ LogMelTests (features against transformers), LiveStreamTests (streams with a fake model, the wire), SileroTests
  Fixtures/                  golden transcripts, shared with Go; audio/ for the file input's tests; ane/ for LogMel's
  Support/                   Info.plist and ane-Info.plist (linked into the binaries), helper.entitlements
```

## Build and test

On a Mac with Xcode (from Linux through `scripts/mac.sh`):

```sh
scripts/build-helper.sh                  # release build, signed, into resources/darwin-arm64/helper/
scripts/build-helper.sh --out DIR        # elsewhere: a helper outside the app (VOXTNEW_HELPER)
cd helper && swift test                  # the Kits: fixtures, recognizer, framer; voxtnew-ane's features and streams
```

`go tool mygo build` ships `resources/darwin-arm64/helper/voxtnew-helper` as `Voxt.app/Contents/Resources/helper/voxtnew-helper`. It is signed with `Support/helper.entitlements` (mygo.json `macos.helperEntitlements`: the microphone under the hardened runtime). `voxtnew-ane` ships in the same folder and has no entitlements. The version in `Support/Info.plist` must match the one in mygo.json (the build script checks).

Without Xcode, the fake helper stands in (it records a tone): `go build -o /tmp/fakehelper ./internal/helper/helpertest/cmd/fakehelper`, then `VOXTNEW_HELPER=/tmp/fakehelper`.

## voxtnew-ane

A second process for meeting speech on the Neural Engine, live and after the meeting: Cohere Transcribe 2, exported to Core ML (github.com/ultragtx/cohere-transcribe-coreml-ane), from a folder of compiled models (`encoder_*.mlmodelc`, `decoder_q16_c128_f150.mlmodelc`, `decoder_q1_c128_f150.mlmodelc`, `vocab.json`). It is separate from the helper so that a model load (a minute the first time, while macOS compiles the models for this Mac's Neural Engine) or a crash never holds up capture or hotkeys.

- **Streams.** Once per second of audio, the open sentence of each stream is recognised again (`partial`). The tokens of the last refresh are checked instead of decoded again. A 0.5 s pause makes the sentence final (`piece`, with its start and end). A sentence longer than 10 s is cut at a pause in its second half. All streams share one model; the stream furthest behind goes first.
- **Speech gate.** With `sileroDir` (the `vad.silero` weights), Silero VAD decides what is speech. Without it, an energy gate follows the track's own level, so a quiet system track is not taken for silence. Silence is not recognised.
- **Merged meetings.** With `diarDir` (Nemotron 3, Core ML), a meeting sends one stereo stream in every mode (`S` frames: microphone left, system right); a `C` frame says which channels carry audio, and a channel without audio is not analysed (without the microphone, the system channel takes the mix's speech frames). The two channels are mixed and recognised once. Diarization labels each piece with a speaker; per-channel speech decides whether that speaker is the local user. Without the system channel, diarization does not run and every piece is the local user's; it starts again where the system audio comes back, from the speakers it knew. A speaker change also ends a sentence. A meeting's streams share a key (`O` frame): a stream opened after a pause, a mode change or a restart goes on from the last one's speaker cache and votes, so the speakers keep their numbers. When the process exits, Go reopens the meeting's stream after 1 s, doubling up to 30 s while new ones end before saying anything; a new process has no speaker cache, so its speakers are numbered after the old ones. Known limit: speech on the microphone while the system audio is also speaking votes for the system side (that is how an echo looks), so someone who only ever talks over the remote side is never the local user.
- **Wire.** Frames (`O`, `A`, `S`, `C`, `F`, `X`) in, JSON lines out, both in `ANEWire.swift`. Input is read from the start, so the app need not wait for `ready`.

```sh
helper/.build/release/voxtnew-ane serve <models> [sileroDir [diarDir]]          # the live streams, over stdin/stdout
helper/.build/release/voxtnew-ane file <models> <manifest.jsonl> [sileroDir]    # offline: {"id","wav","lang"} lines in, {"id","text"} out
helper/.build/release/voxtnew-ane diar <diarDir> <wav>                          # development check: speaker turns as RTTM
```

On an M1 Max, the 2B model's live recognition of two streams at once kept the Neural Engine busy about 44% of the time, a refresh taking about 200 ms. Each sentence was final about a second after it ended.

## Recording a file instead of the microphone (tests only)

`VOXTNEW_HELPER_CAPTURE_FILE=<audio file>` makes `capture.start` play that file (any rate and channels) through the capture path a microphone takes — downmix, resampling, framing, `capture.level` and `capture.pcm`, the same endings — at a microphone's pace (`VOXTNEW_HELPER_CAPTURE_SPEED=4` plays it four times as fast), then silence until `capture.stop`. The microphone is never asked for, so it runs on a Mac nobody sits at, from an ssh session. It exists for the headless Mac tests (`scripts/mac-e2e.sh`, `mac_e2e_test.go`; docs/helper-protocol.md §4); the app never sets it.

```sh
printf '%s\n' '{"id":"1","method":"helper.hello","params":{"protocol":1,"app":"cli"}}' \
  '{"id":"s1","method":"capture.start","params":{"maxSeconds":2}}' \
  | VOXTNEW_HELPER_CAPTURE_FILE=testdata/speech/sample-zh-en.wav helper/.build/debug/voxtnew-helper | cut -c1-120
```

## Trying it by hand

The helper answers on a terminal too (its permissions are then the terminal's, not VoxtNew's):

```sh
printf '%s\n' '{"id":"1","method":"helper.hello","params":{"protocol":1,"app":"cli"}}' \
  '{"id":"2","method":"capture.devices"}' '{"id":"3","method":"browser.url","params":{"bundleId":"com.google.Chrome"}}' \
  | helper/.build/debug/voxtnew-helper
```

In the app, the shortcuts work as soon as the helper is ready: fn (or what Transcribe's page binds) records, and the logs panel (source helper, debug level) lists each event with the app in front.
