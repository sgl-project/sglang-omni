# Voxt for Android

Voxt turns speech into editable text in the app or at the cursor in another app. It also translates, rewrites and summarizes text. One APK supports Android 9 and later. Open it to explore the interface without an account, microphone access or a model download. Speech and writing require a network connection and a service you choose.

## Connect a service

Choose a setup path on **Voice** or open **Settings → Providers**.

- **Connect Google Gemini** opens a form for a [Gemini API key](https://aistudio.google.com/apikey). The default model is `gemini-3.1-flash-lite` for both speech and writing. Expand the model settings to change it. Use a model that accepts audio for speech.
- **Use your own API** accepts an account name, an OpenAI-compatible HTTPS base URL such as `https://api.example.com/v1`, an optional key and the model IDs your server provides. Enter several IDs separated by commas. Leave either model list empty to use the account for only one task. The base URL must exclude `/audio/transcriptions` and `/chat/completions`.

**Test speech** sends a bundled Mandarin sample. **Test writing** sends a short greeting. These tests are optional and the provider may charge for them. **Save and use** selects the first enabled model for each unconfigured role. Review the speech and language choices at the top of **Voice**. The model pickers also let you select a different service for in-app recordings or summaries.

A speech service alone is enough for dictation. A writing service alone can translate or rewrite typed text and summarize saved transcripts. To keep the original wording while retaining the other writing features, choose **Language models → Off (keep the raw transcript)**. Dictionary substitutions, snippets and formatting still apply.

## Try it in five minutes

1. In **Transcribe**, tap **Start recording**, allow microphone access and speak for a few sentences. Pause briefly between sentences to see the first section while you keep talking. Stop to finish shorter recordings. You can pause, resume, add a bookmark or note, and select a microphone when Android exposes multiple inputs. While cleanup is pending, **Use raw text** finishes with the transcript. Edit or copy the result. **Clear** offers undo.
2. In **Translate**, choose a language and speak or paste text. In **Rewrite**, paste a paragraph and type or speak an instruction. To draft from scratch, leave the source empty. Switch between the three tabs to revisit each draft during the current session.
3. In **History**, open a saved recording and choose **Summarize**. Select several recordings to combine them. Review the sources, ask a follow-up question, or choose an earlier version of the summary. Search, copy and export use the selected version.
4. In **Settings → Voxt keyboard**, grant microphone access and tap **Enable keyboard**. Enable **Voxt Voice** in Android settings, return to Voxt, tap **Choose keyboard** and select it. Open a text field in another app. Tap anywhere on the pad to start and tap again to finish, or hold to talk and release. The top controls give way to a waveform. Tap the timer to switch between transcription and translation while recording. **ABC** opens the keyboard picker.
5. After insertion, try **Undo** and **Restore**. If cleanup fails, the keyboard leaves the field untouched. Choose **Re-polish** to retry with just the text or **Insert raw text** to use the transcript immediately. Moving to another field or hiding the keyboard clears both choices and cancels pending work. Password fields disable dictation.

**Settings → Writing → Preview transcription during recording** controls the app and keyboard. It is on by default. Each section makes a separate API request. Turn it off to send longer sections if you prefer more context or your provider charges a minimum per request. Long recordings can still be sent in sections before you stop.

Long-press the launcher icon for shortcuts or add **Voxt recording** to Quick Settings. The tile opens Voxt for confirmation. To work with text from another app, select it and choose **Edit in Voxt**, or share text to Voxt. Returning a replacement to an editable field requires confirmation.

## Recover an interrupted recording

- If the active microphone disconnects or stops delivering samples, Voxt tries to reopen it up to three times. If Android mutes the microphone, restore access and tap **Resume**. Voxt stays paused until then.
- If a speech request fails, recording stops. Check the message for a key, account access, quota, rate limit, connection or service issue. **Retry** sends the failed section and any remaining audio to the same model and endpoint. Previously recognized sections stay in the transcript. You can copy them in the app or choose **Insert partial text** on the keyboard.
- An in-session retry is available even with history off. With **Keep original recordings** enabled, failed recordings are also available in **History** after a restart. Retrying from history transcribes the saved recording again. Keyboard recordings additionally require keyboard history.

## Privacy and storage

- The selected speech service receives recordings and may receive language hints, speech context and enabled dictionary terms. Long recordings can be sent in sections before you stop. Cancellation cannot recall sections already sent. The selected writing service receives the text, instructions and relevant context for each request. Provider retention and charges depend on your account.
- **Settings → History and privacy** controls local storage. Text history is on by default. Original audio and keyboard history are opt-in. The sample stays out of history. Private keyboard inputs are excluded from history. **Keep original recordings** enables playback and retry, including for interrupted takes. Deleting audio alone keeps the completed text.
- In-app recording pauses when Voxt leaves the foreground unless **Record in the background** is enabled and notifications are allowed. Use the recording notification to pause, resume, stop or cancel. This setting does not extend keyboard sessions.
- Automatic summaries are off by default. **Voice → More** offers a review of recent recordings before summarizing or asking about them. Each connected destination needs a separate opt-in for automatic delivery. A manual send shows the content and asks for confirmation. Connected apps need an accessible endpoint with a supported token or no sign-in. Browser-based sign-in and iCloud sync are unavailable.
- API keys are encrypted with an Android Keystore key and bound to the configured endpoint. **Settings → Import and export** exchanges writing preferences, languages, terms and snippets with iPhone and Mac through `.voxtlibrary` files. These files exclude service addresses, keys, history and audio.
- In **Settings → About**, tap **Version** five times to reveal diagnostics. Logging is opt-in. A diagnostic sample from History omits text and audio unless you explicitly include them for that export. Review each package before sharing.

The app uses the former Lite application ID, `org.sglang.voxt.compact`. Installing a matching-signature update preserves history, recordings and saved accounts. Old model caches are removed. A previously inactive account stays inactive. If you used system speech or offline models, choose a service before recording again. The former full package, `org.sglang.voxt`, has separate storage. Installing this APK leaves that package and its data alone.

## How it works

The Kotlin app uses Jetpack Compose. The native Android keyboard uses `InputMethodService`. Both call [Dictation.kt](app/src/main/java/org/sglang/voxt/Dictation.kt) for recording, cancellation and delivery. [Microphones.kt](app/src/main/java/org/sglang/voxt/Microphones.kt) captures 16 kHz mono PCM16. [Speech.kt](app/src/main/java/org/sglang/voxt/Speech.kt) submits sections in order and combines their results.

[AudioSegments.kt](app/src/main/java/org/sglang/voxt/AudioSegments.kt) looks for natural pauses near six seconds for live previews. A long pause can trigger an earlier request once speech resumes. Continuous speech gets up to eight seconds to find a quieter boundary. Quiet samples stay in the recording. Saved files and recordings with previews off use 12–20 second windows. Providers that support diarization can return timestamped speaker turns for longer windows. Labels are scoped to each window because different requests may reuse speaker numbers.

[Services.kt](app/src/main/java/org/sglang/voxt/Services.kt) sends requests with OkHttp. [Google's OpenAI-compatible API](https://ai.google.dev/gemini-api/docs/openai) accepts WAV as `input_audio` in `/chat/completions`. Other speech services receive multipart WAV at `/audio/transcriptions`. Writing uses `/chat/completions`. There is no bundled inference runtime, model download, system speech fallback or automatic retry through another provider. Local code handles audio capture, formatting, editing, SQLite history and optional playback.

The interface supports English, Simplified and Traditional Chinese, Japanese, Korean, French, German, Spanish, Russian and Hindi. See [CREDITS](app/src/main/assets/CREDITS) for licenses and sample provenance.

## Build and test

Run these commands in `Voxt/android` with JDK 17, Android SDK platform 36, Android build tools and platform tools. Set `ANDROID_HOME` or supply `sdk.dir` in an untracked `local.properties`. The Gradle wrapper and Maven dependencies need a network connection on the first build. No NDK or model files are required.

```bash
./gradlew :app:assemblePreview :app:testDebugUnitTest :app:lintDebug :app:lintPreview
adb devices
adb -s DEVICE_SERIAL install -r app/build/outputs/apk/preview/app-preview.apk
```

The preview uses release shrinking, HTTPS and a local Android debug signing key. App debugging is disabled. Use test data and test credentials. `:app:assembleRelease` builds an unsigned APK for a separate signing process. Debug builds permit plain HTTP only on `127.0.0.1` for mock servers.

### Device tests

On an unlocked, dedicated Android emulator in portrait orientation, run the script below. Pass a serial when several devices are attached. With no argument, the script targets a single emulator. It builds and installs the debug and instrumentation APKs over the matching package and runs every test. Use a separate test device to avoid interrupting an existing installation.

```bash
./test-ui.sh emulator-5554
```

[RecognitionTest](app/src/androidTest/java/org/sglang/voxt/RecognitionTest.kt), [VoiceUiTest](app/src/androidTest/java/org/sglang/voxt/VoiceUiTest.kt) and [VoxtUiTest](app/src/androidTest/java/org/sglang/voxt/VoxtUiTest.kt) use local mock responses. They exercise request routing, cancellation, translation, rewriting, summaries, permission-free sample replay, selection editing, history and saved audio without a live key. To check a real keyboard integration, use two ordinary fields and a password field in another app. Verify one insertion, undo and restore, then change fields while waiting for a result and check that neither field changes.

### ApkSim on Apple silicon

Install Google's [Android CLI](https://developer.android.com/tools/agents/android-cli) and `jq` on `PATH`. The script enables experimental ApkSim, disables CLI metrics, starts an isolated instance with audio disabled and resets it on exit. The first run downloads the runtime. Pass a built APK to run without Gradle, ADB, a phone or an Android emulator. Omitting the argument builds a debug APK first.

```bash
./test-apksim.sh app/build/outputs/apk/preview/app-preview.apk
```

The script checks both setup paths, the missing-key warning, independent drafts, undo, language switching, the dictionary and model pickers. Screenshots and logs go to `build/reports/voxt-apksim-*`. Use a device for microphone routing and cross-app keyboard tests.

### Automation selectors

Compose exposes the exact IDs below. Use `By.res("voice.record")` without a package prefix. For the native keyboard, include `org.sglang.voxt.compact:id/` and query all windows, including the input method window.

| Action | IDs in order |
| --- | --- |
| Connect Gemini | `voice.google` → `provider.apiKey` → `provider.save` |
| Configure another API | `voice.custom` → `provider.name` → `provider.endpoint` → `provider.speech` or `provider.language` → `provider.save` |
| Record | `voice.record` → `voice.stage.listening` → `voice.stage.pause` → `voice.stage.resume` → `voice.record` → `voice.result` |
| Skip pending cleanup | `voice.useRaw` → `voice.result` |
| Recover after a speech error | `voice.retry` or `voice.copyPartial` when a section is available |
| Recover after keyboard cleanup fails | `cleanup` to retry or `restore` to insert the raw text |
| Edit a result | `voice.result.edit` → `voice.result.editor` → `voice.result.save` |
| Translate or rewrite | `voice.feature.translate` → `voice.source` → `voice.translate`, or `voice.feature.rewrite` → `voice.instruction` → `voice.rewrite` |
| Search history | `tab.history` → `history.search` → `history.row.<UUID>` → `history.detail` |
| Configure the keyboard | `tab.settings` → `settings.keyboard` → `keyboard.enable` → `keyboard.choose` |
| Dictate and undo | `microphone` → `secondary` → `restore` |
