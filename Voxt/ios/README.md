# Voxt for iPhone

The iOS app of Voxt, from [#4684](https://github.com/sgl-project/sglang-omni/issues/4684): an app that records, recognises the speech and then transcribes, translates or rewrites it with the user's language model, and the Voxt keyboard, which transcribes or translates speech into any app's text field. Everything for iOS lives in this directory; the macOS app's code is unchanged.

## What it shares with the macOS app

The features' logic is the macOS app's Go code, not a port of it. `voxtcore/` calls the same packages the macOS session uses:

| Step | Package | Behaviour kept |
|---|---|---|
| Prompts | `internal/compose` | the layered prompt (role, input policy, clean-up, structure, task, dictionary notes, glossary, output contract), English and Chinese templates, long speech cleaned up in parts |
| Language models | `internal/llm` | the presets (OpenAI, Anthropic, Gemini, DeepSeek, Ollama, ... and any OpenAI-compatible server), retries and timeouts, the connection test, thinking stripped from answers |
| Answers | `internal/compose` | `CleanOutput`, `CleanRewrite`, `ParseAnswer`: Translate asks again strictly when the answer looks untranslated; Rewrite from scratch answers with a title |
| Snippets | `internal/snippet` | a trigger alone gives its text as saved; triggers inside speech are marked for the model and restored after it |
| Remote speech | `internal/providers` (`internal/asr/*`) | The desktop app's speech providers, including Meta Muse Voice, with dictionary terms as hints |
| Languages | `internal/lang` | the language table with English and Chinese names |

The steps follow `internal/session` (`run_transcribe.go`, `cleanup.go`, `write.go`, `snippets.go`); `voxtcore/process.go` names the function each one mirrors.

## Layout

```
ios/
├── voxtcore/          Go: the shared core behind one JSON call per operation (Calls), tested on any platform
│   └── cabi/          Go: its C ABI (VoxtCoreCall, VoxtCoreCancel, VoxtCoreFree), built as a static library
├── VoxtKit/           Swift package
│   ├── Sources/CVoxtCore/   the C ABI's header
│   ├── Sources/VoxtKit/     the bridge (VoxtCore), settings, Keychain, recording, speech engines, the session, history, the keyboard's host (Dictation/), the local models' downloader (Download/)
│   ├── Sources/VoxtUI/      the SwiftUI screens and their strings (en, zh-Hans)
│   ├── Sources/VoxtBridge/  what the keyboard and the app share: commands and state through the App Group
│   ├── Sources/VoxtKeyboard/ the keyboard's model and view and their strings (no Go core)
│   └── Tests/               Swift Testing: the session with fakes, the stores, the bridge against the real Go core, the keyboard and its host, the strings
├── App/               the app target: project.yml (XcodeGen), the entry point, the permission prompts
│   ├── Keyboard/            the keyboard extension: VoxtKeyboard's view over the text field
│   ├── Support/             Info.plist additions and entitlements (the App Group, voxt://, background audio)
│   └── UITests/             XCUITest: every feature driven in the simulator against fake_server.py
└── scripts/           build-core.sh (the Go core per SDK), test-kit.sh (VoxtKit's tests on a Mac)
```

The session (`VoxtKit/Session/VoiceSession.swift`) is the iOS counterpart of `internal/session`: idle → recording → recognising → composing → done or failed. The speech engines are behind `SpeechEngine`:

- **On this iPhone**: Apple's speech recognition (`SFSpeechRecognizer`), with "Only on this iPhone" on by default, so the audio never leaves the device; a language the iPhone cannot recognise offline fails with a message instead of going to Apple.
- **Remote speech service**: built-in presets through the Go core (`OpenAI Transcribe`, `OpenAI Live Transcribe`, `Aliyun Bailian ASR` including `qwen3-asr-flash-realtime`, `Doubao`, `Zhipu GLM-ASR`, `StepFun`, `Xiaomi MiMo`, `Google Gemini`, `Meta Muse Voice`), with connection testing.

For live OpenAI dictation select **OpenAI Live Transcribe** in **Settings → Speech models → Remote speech service**, enter an OpenAI API key and leave the address and model at their defaults. Audio, the main language (the system language by default), other languages selected for mixed speech and active dictionary hints go to OpenAI while you speak. If streaming fails, Voxt can resend the recording to this same service and use a partial transcript if the retry also fails. Switching speech services resets the address and model fields. Keys are stored separately for each preset. The existing **OpenAI Transcribe** preset still uploads finished recordings.

To use [Muse Voice Transcribe](https://dev.meta.ai/docs/speech-to-text), open **Settings → Speech models → Remote speech service** and choose **Meta Muse Voice** under **Service**. Enter a Meta Model API key, leave the address and model blank for the defaults, and tap **Test connection**. Voxt sends audio and active dictionary terms to Meta when you use this service.

Keys stay in the Keychain (`llm.<preset>`, `asr.remote` / `asr.<preset>`, the macOS app's account names), readable after the first unlock and never synced off the device. Settings and history are JSON files in Application Support with file protection.

## The Voxt keyboard

A keyboard extension cannot record, and has little memory, so the keyboard does neither the speech nor the language model's step: the app does both, with the same session as its Voice screen.

- **The app holds the microphone.** Tapping Open Voxt in the keyboard (or enabling Settings → Voxt keyboard → Ready when Voxt opens, off by default) turns the keyboard's session on: `DictationHost` (VoxtKit) keeps the microphone open in the background (`audio` mode, mixing over Bluetooth A2DP while idle and switching to HFP only while recording) until the user turns it off or iOS ends the app. After 5 minutes without use it lets the microphone go but keeps listening for the keyboard: while iOS still runs Voxt, the next press asks it to take the microphone again in place, with a deadline after which the press is dropped, and the keyboard says it listens only once Voxt records. When iOS has suspended or ended Voxt, or will not open the microphone in the background, the keyboard shows Open Voxt and switches apps only when that is tapped. iOS lets an app in the background go on with audio it holds, not open it, which is why the app holds it between dictations; after a call or a route change it opens it again by itself.
- **The keyboard asks, the app answers.** They share the App Group's container (`VoxtBridge`): the keyboard writes a command (start, stop with the feature, cancel), the app writes its state (ready, recording with the level, processing, done with the answer, failed with the app's message, and a heartbeat), and each posts a Darwin notification so that the other reads the file at once. The keyboard types each answer once through its text field's proxy and acknowledges `resultID` so the app clears the answer text from `state.json` (with a short retention timeout and `clearHistory` cleanup as fallback).
- **Using it.** Pick Transcribe or Translate in the top pill (or hold the button and slide right for Translate, left for Transcribe), tap to start speaking, and tap the live waveform pill or checkmark to finish (or ✕ to cancel). Without a session (Voxt not opened since the phone started, or closed), tap Open Voxt to turn one on.
- **Setup.** Settings → General → Keyboard → Keyboards: add Voxt and allow Full Access, which the App Group needs. The keyboard reaches only the Voxt app.

## Build and run

Needs Xcode 16 or later, Go (`GOTOOLCHAIN=auto` fetches the version in `../go.mod`) and [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```sh
cd Voxt/ios/App
xcodegen
open Voxt.xcodeproj
```

Pick a signing team and run on an iPhone or the simulator. For an iPhone, set `DEVELOPMENT_TEAM` and, unless you are on Voxt's team, `VOXT_BUNDLE_ID` in the project's build settings (see `App/project.yml`): the keyboard and the App Group follow the bundle id. The pre-build step runs `scripts/build-core.sh xcode`, which builds the Go core for the SDK being built into `ios/build/<sdk>/`. On first launch, set up a language model in Settings → Language models. The Go core is built for arm64 only, so the simulator needs an Apple silicon Mac.

## Tests

```sh
cd Voxt
CGO_ENABLED=0 go test ./ios/...     # the core: every feature's step against a fake OpenAI-compatible server on loopback
ios/scripts/test-kit.sh             # builds the core for this Mac, then VoxtKit's Swift tests against it
```

`test-kit.sh` also runs with only the Command Line Tools: it adds their Swift Testing and builds against their macOS 26 SDK, because the newer SDK's SwiftUI needs macro plugins that only Xcode has.

The UI tests (`App/UITests`) drive the app in the simulator: the three screens, the language model's connection test, translating typed text into the history, transcribing a recording through a remote speech service, and Rewrite over a text and from scratch. They talk to a fake OpenAI-compatible server on this Mac, so they need no account or key:

```sh
cd Voxt/ios
python3 App/UITests/fake_server.py &
cd App && xcodegen
xcodebuild test -project Voxt.xcodeproj -scheme Voxt -destination 'platform=iOS Simulator,name=iPhone 17'
TEST_RUNNER_VOXT_UI_LANGUAGE=zh-Hans xcodebuild test -project Voxt.xcodeproj -scheme Voxt -destination 'platform=iOS Simulator,name=iPhone 17'
```

The recording tests use this Mac's microphone: allow Simulator in System Settings → Privacy & Security → Microphone. Keep code signing on (the simulator signs locally): without it the Keychain refuses the keys.

## Not yet

- **Voxt's own speech models on the iPhone** (Whisper small, Qwen3-ASR 0.6B on the Omni native MLX runtime). iOS apps cannot start the `*_server` processes the macOS app supervises, so this needs the runtime built for iOS and served in the app's process; it plugs in as another `SpeechEngine`.
- **Sync with the macOS app** (settings, dictionary, prompts, snippets): `AppSettings` keeps the macOS field names where they mean the same, for the format still to agree.
- **Streaming answers**, App enhancement, meetings, the ChatGPT sign-in (its preset is left out) and the app icon.
- **In the keyboard**: Rewrite (of the text field's selection), and the field's text as context for the language model.
