# Voxt for Android

Voxt transcribes, translates, rewrites and summarizes text on ARM64 phones running Android 9 or later. It includes a transcript editor, searchable history and a system voice keyboard.

| Package | First use | After setup |
| --- | --- | --- |
| Voxt Lite (about 55 MB for the preview) | Open Voice and start dictating with Android’s speech service. No Voxt model download is required. | Keep using system speech or install the optional 1.52 GB Qwen pack. |
| Voxt (about 1.65 GB) | The APK includes both Qwen models. | Speech and writing run offline by default. |

The packages can coexist and keep independent histories, downloads and preferences. Allow several GB of free storage for installation and model files. Preview builds use a debug signature. Keep personal recordings and production service credentials off test builds.

## Try it on a phone

1. Open **Voxt Lite**. On a fresh install, the Voice screen shows **System speech → Raw transcript**. Tap **Start recording**, allow microphone access and say a short sentence. Stop or pause speaking to finish. Tap **Edit** to revise the result, then **Copy**. You can undo **Clear**.
2. To dictate in another app, open **Settings → Voxt keyboard → Enable keyboard**, turn on **Voxt Voice Lite** in Android settings, return to Voxt and tap **Choose keyboard**. Select **Voxt Voice Lite** and focus a text field in the other app. The full package calls its keyboard **Voxt Voice**.
3. Tap the keyboard microphone and speak. Voxt inserts only the final text at the cursor. Tap **Switch keyboard** to return to a typing keyboard.

**System speech** uses Android’s selected recognition service, often Google. The provider may send audio over the internet. Android controls language availability and when a pause ends the utterance. Voxt requests the selected main language or leaves it to the service, stops listening after at most one minute and cancels if the app goes into the background while listening. System speech works with the live microphone only. It provides text without a copy of the audio. If the phone has no working service, enable one in Android or install an offline model. Voxt keeps existing model choices on upgrade and never retries a failed local recording through the system service.

### Optional offline setup

In Lite, tap **Set up offline dictation → Download** or open **Settings → Speech models** and select the download next to **Qwen3-ASR 0.6B**. Keep Voxt open. You can close the dialog, pause or resume the transfer. If Hugging Face is unreachable, pause and enable **Use HF-Mirror** to request the same files from the third-party site `hf-mirror.com`. Voxt verifies the same SHA-256 digests for both sources. Metered downloads require a separate opt-in.

When the pack is ready, tap **Use offline models** to select Qwen for speech and writing. If you closed the dialog, choose **Qwen3-ASR 0.6B** and **Qwen3.5 0.8B** in the two model pickers. To switch back, choose **Settings → Speech models → System speech**. A separate **In-app recordings** choice overrides the default for the app only.

With Qwen, try **Voice → More → Try a sample** to transcribe a five-second Mandarin recording without microphone access. For your own recordings, pause to release the microphone, resume to continue and stop to finish. The microphone label shows the input Android is using when available. AI cleanup, translation, rewriting, summaries and selected-text editing need a writing model from the pack or a separately selected writing service. Basic dictation, dictionary replacements and snippets work without one.

**Settings → History and privacy** controls storage. App transcripts are saved locally by default. Original recordings and keyboard history are opt-in. Demo results stay out of history. The built-in models work offline. Downloading larger models uses the network. Selecting an online speech or writing service sends it the corresponding audio or text, including when dictating from the keyboard. Text copied to the system clipboard or inserted into another app is subject to that destination’s privacy settings.

The keyboard disables dictation in fields Android identifies as passwords. Switching fields, hiding the keyboard or cancelling discards the pending result. Permission and keyboard activation are separate choices. For background recording, saved audio or speaker labels, select a local speech model. To continue an in-app recording when you switch apps or lock the phone, enable **Settings → History and privacy → Record in the background** and allow notifications. The recording notification offers pause, resume, stop and cancel.

## Find a recording or summary

- Turn on **Keep original recordings** before recording if you want to listen again or retry a failed take later. For speaker labels, enable **Settings → Providers → Separate speakers on device**. This applies to local in-app recordings of at least five seconds. When the preview detects multiple voices in the last 20 seconds, it shows speaker labels and times measured from the start of recording. Drag the captions down to review earlier remarks in the preview. Tap the down arrow to return to the latest speech. Preview labels can change. After you stop, the app analyzes the full recording in sections of about two minutes and restarts numbering in each section. Tap a label in the transcript to rename that speaker.
- From **History**, open a recording and generate a summary, or select several recordings and combine them. The **Summary** filter lists saved summaries separately. At the top of a summary, tap the source count and total duration to jump to its entries. Tap play beside a saved recording, or open its text and use Back to return to the summary. Choose **Transcript** to check the words behind a summary.
- Choose **v1**, **v2** or a later version to make it the active summary. Saved summaries remember this choice after a restart. Search, copy and export use that version. Regenerating adds a new version without replacing the earlier ones. Choosing a version does not resend the summary to connected apps.
- Use **Voice → More** to summarize today's recordings or ask about recent ones. Review the dates and entries before continuing. An online model receives the selected content. A connected destination receives only the scope you choose. Automatic delivery of new summaries requires separate opt-in for each destination.
- Deleting only an audio file preserves the completed transcript. Deleting a source entry removes it from the linked transcript and keeps the written summary and its versions. Delete the summary separately to remove its text. **Delete all history** also removes saved recordings and failed takes but keeps cumulative statistics. **Delete history, recordings and voice statistics** also clears the counters and diagnostics. Both actions require two confirmations and preserve model settings, vocabulary and API keys.
- **Settings → Import and export** exchanges writing preferences, language choices, dictionary terms and snippets with iPhone and Mac using `.voxtlibrary` files. Credentials, service endpoints, history and audio stay on the original device. Android has no iCloud sync. Service accounts use OpenAI-compatible endpoints. Connected apps require an endpoint that accepts the configured token or allows access without signing in. Browser-based sign-in is unavailable.

For a quick start, open **Settings → Shortcuts and sharing**. Add the recording tile to Quick Settings or long-press the app icon for launcher shortcuts. Once setup is complete and microphone access is granted, tapping the tile starts recording when both the speech and writing models are local. Other cases open the app for confirmation. In another app, select text and choose Voxt, review the result and confirm the replacement in an editable field.

## Share diagnostics

Tap **Settings → About → Version** five times to show developer options. **Diagnostics** records processing details only when you turn logging on. Its export omits transcripts, audio, prompts, keys and event timestamps.

To investigate one recording, open its **History** entry and choose **Share diagnostic sample**. By default the ZIP contains the app version, mode, status, duration and processing time. Text and saved audio require separate choices each time. For rewrites, only the result can be included as text. Review the selection before choosing a recipient. Deleting the recording or its history entry removes its cached diagnostic packages from Voxt. Copies already sent elsewhere remain with the recipient.

## Build and test

Use JDK 17, CMake, Ninja and an Android SDK with platform 36, platform tools, build tools 35.0.0 and NDK 28.2.13676358. Set `ANDROID_HOME` or provide `sdk.dir` in an untracked `local.properties`. Set `ANDROID_NDK_HOME` if the NDK is outside the SDK. Run these commands in `Voxt/android`.

Build Lite with the Gradle property below. The build skips the four large first-use model files, even when the full models are already cached. The app ID is `org.sglang.voxt.compact`.

```bash
./gradlew -PvoxtLite=true :app:assemblePreview :app:testDebugUnitTest :app:lintDebug
adb -d install -r app/build/outputs/apk/preview/app-preview.apk
```

The preview uses release settings and the local Android debug signing key. It has debugging disabled and requires HTTPS. To run the full instrumentation suite against Lite, also build `:app:assembleDebug :app:assembleDebugAndroidTest` with `-PvoxtLite=true`, install both debug APKs and install the optional Qwen pack before running `org.sglang.voxt.compact.test/androidx.test.runner.AndroidJUnitRunner`.

Omit the property to build the full offline client (`org.sglang.voxt`). Copy the first APK before switching packages within the same build type if you need both.

```bash
./gradlew :app:assembleDebug :app:testDebugUnitTest :app:lintDebug
adb -d install -r app/build/outputs/apk/debug/app-debug.apk
```

The first build downloads the ARM64 runtime, models, tokenizer, llama.cpp source and notices listed in [offline-files.json](offline-files.json). The `prepareOffline` task verifies SHA-256 digests and stores the files in `.offline/`. The Gradle wrapper and Maven dependencies also need a connection on first use. Subsequent builds can use `./gradlew --offline` with the same tasks and populated caches. Keep `.offline/`, SDK paths, keys and build products out of version control.

### Test an APK on an Apple silicon Mac with ApkSim

Install Google's [Android CLI](https://developer.android.com/tools/agents/android-cli) and make sure `android` and `jq` are on `PATH`. The experimental `apksim` command was tested with Android CLI 1.1.17205650 and its Android 17 runtime. Its first invocation downloads the runtime. The script sets `ANDROID_CLI_APKSIM=1` and disables CLI metrics.

From `Voxt/android`, pass the full offline ARM64 APK to skip the build. This path needs no phone, Android Emulator, ADB, Gradle or test APK. Running `./test-apksim.sh` without an argument builds the full APK first using the prerequisites above.

```bash
./test-apksim.sh app/build/outputs/apk/debug/app-debug.apk
```

The script starts an isolated instance with audio disabled and microphone access denied. It finds controls by their Compose IDs, checks the bundled Mandarin recording and original text, cancels an edit, restores a cleared result and checks that the sample stayed out of history. It also switches the interface to Chinese, checks the dictionary dialog and both model pickers, then translates a Chinese sentence with the bundled writing model.

Each run prints its `build/reports/voxt-apksim-*` directory with screenshots, the latest view tree and runtime logs. A failed check exits nonzero. The script resets only its own instance on exit. Use a phone for microphone capture, keyboard integration, permissions and performance measurements. ApkSim executes the app on the Mac's hardware.

To explore the APK manually in a window, run the following command. The `voxt-manual` instance keeps its own settings between launches.

```bash
ANDROID_CLI_APKSIM=1 android --no-metrics apksim -- app/build/outputs/apk/debug/app-debug.apk --instance voxt-manual --window --audio null
```

### Run the UI tests on an Android device or emulator

Start one unlocked ARM64 Android emulator in portrait mode and run the following command from `Voxt/android`. It builds and installs the debug app and test APK with `adb install -r`, runs [VoxtUiTest](app/src/androidTest/java/org/sglang/voxt/VoxtUiTest.kt) and exits with a failure status if a test fails. The default targets only the emulator, even with a phone attached. Pass a serial from `adb devices` as the first argument to select a specific test device. Use a dedicated device because instrumentation stops any running Voxt process.

```bash
./test-ui.sh
```

The tests use AndroidX UI Automator and real offline models. They cover the welcome screen, navigation, settings, dialogs, editing and menus in Chinese and English. The sample flow checks the Mandarin transcript and original text, cancels an edit, clears the result and restores it. It needs no microphone grant, external service or keyboard switch. The test sets local model preferences in memory and restores them on exit. Run just one UI automation service at a time on a device.

External drivers can use the exact Android `resource-id`, for example `By.res("voice.record")`. Compose exposes these names without the `org.sglang.voxt:id/` prefix. Use the single-argument selector and disable automatic package prefixing if a driver adds it. The native keyboard uses Android view IDs such as `org.sglang.voxt:id/microphone`. Accessibility labels remain localized.

| Flow | Resource IDs in action order |
| --- | --- |
| Lite first launch | `voice.systemNotice`, `voice.record` or `voice.offline` → `setup.download` / `setup.close` |
| Full first launch | `onboarding.next` to enter the guide, or `onboarding.demo` to run the sample |
| System dictation | `voice.record` → `voice.stage.listening` → stop or wait for the service → `voice.result` or `voice.notice` |
| Navigate | `tab.voice`, `tab.history`, `tab.settings`, `navigation.back` |
| Offline sample | `voice.more` → `voice.feature.demo` → wait for `voice.result` |
| Record locally with permission | `voice.record` → wait for `voice.stage.listening` → `voice.stage.pause` → `voice.stage.resume` → `voice.record` → wait for `voice.result` |
| Cancel | `voice.stage.cancel` while recording, or `voice.cancel` while processing |
| Edit and undo | `voice.result.edit` → `voice.result.editor` → `voice.result.save` → `voice.clear` → `voice.undo` |
| Translate | `voice.more` → `voice.feature.translate` → `voice.source` → `voice.translate` |
| Rewrite | `voice.more` → `voice.feature.rewrite` → `voice.source` → `voice.instruction` → `voice.rewrite` |
| History | `history.search`, `history.filter.transcribe`, `history.row.<UUID>`, `history.detail` |
| Summary sources | `history.filter.summaries` → `history.row.<UUID>` → `summary.detail.sourcesAnchor` → `meeting.play.<source UUID>` (checkable) or `meeting.source.<source UUID>` |
| History selection | `history.select` → `history.selectAll` → `history.batch.more` → `history.batch.export` or `history.batch.ask` |
| Follow-up questions | `voice.more` → `voice.feature.ask` → `recent.ask` → `meeting.followup.input` → `meeting.followup.send` |
| Models | `voice.pipeline.speech` → `picker.speech.system`, `picker.speech.setup` or `picker.speech.small` when installed. Use `voice.pipeline.language` for writing. |
| Settings | `settings.keyboard`, `settings.writingStyle`, `settings.languages`, `settings.dictionary`, `settings.providers`, `settings.privacy` |

When a previous result is visible, use `voice.clear` to show `voice.more` again. Wait for the appropriate state before tapping the record button a second time. The same ID starts and finishes recording. `voice.notice` displays messages including errors. Allow time for cold model loading.

### Run all device tests

With the debug app installed, run the following commands on an unlocked ARM64 test phone. `adb -d` selects the single USB device. For a dedicated ARM64 emulator use `adb -s` with its serial instead.

```bash
./gradlew :app:assembleDebugAndroidTest
adb -d install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb -d shell am instrument -w org.sglang.voxt.test/androidx.test.runner.AndroidJUnitRunner
adb -d uninstall org.sglang.voxt.test
```

Unit tests cover audio boundaries, uneven reads, preservation of samples, transcript joining and password flags. Device tests use the real model to check the bundled sample, silence and cancellation followed by a fresh request. They do not request microphone access or change the selected keyboard.

For a keyboard smoke test, use two ordinary fields and one password field in a test app. Speak in the first field and check that stopping inserts the text once. Repeat while switching fields immediately after tapping stop, then while hiding the keyboard. Check that neither field changes and that the system microphone indicator goes away. Check that tapping the disabled microphone in the password field leaves recording off.

## Recognition and limitations

[SystemSpeech.kt](app/src/main/java/org/sglang/voxt/SystemSpeech.kt) creates an Android `SpeechRecognizer` on the main thread for each utterance, shows optional partial results, waits for the final callback and releases the recognizer on completion or cancellation. The provider controls compute and network use. Voxt does not open a second microphone or pass stored recordings to it.

[Speech.kt](app/src/main/java/org/sglang/voxt/Speech.kt) runs Qwen3-ASR 0.6B INT8 with sherpa-onnx 2.0.4 and ONNX Runtime on four CPU threads by default. [Composition.kt](app/src/main/java/org/sglang/voxt/Composition.kt) uses Qwen3.5 0.8B with llama.cpp for writing. Optional downloads offer Qwen3-ASR 1.7B and Qwen3 4B. The activity and keyboard share the local recognizer. Loading overlaps recording, inference is serialized and the recognizer is released after a minute of inactivity. The Qwen runtimes use the CPU. The test device was a Galaxy S25+ running Android 16. The package targets ARM64 devices from Android 9 onward. Allow several GB of free memory during local inference. Lower-memory phones and older Android versions still need device testing.

[AudioSegments.kt](app/src/main/java/org/sglang/voxt/AudioSegments.kt) accepts 16 kHz mono PCM16. In ordinary dictation it keeps up to 20 seconds together, then finds the quietest 100 ms window between seconds 12 and 20 and splits at its start. The next segment retains the remaining samples. Capture continues while the previous segment is decoded. Short recordings can show an interim preview before the first split. The keyboard commits only once on stop. Users may see recognition errors at a split, especially in continuous or mixed-dialect speech.

For a repeatable quality check, run [OfflineRecognitionTest.kt](app/src/androidTest/java/org/sglang/voxt/OfflineRecognitionTest.kt) with the five [shared iOS audio fixtures](../ios/BenchFixtures/manifest.json). The tests check key words in English, Mandarin and mixed-language dictation, including a spoken correction from Friday to Thursday. The shortest Mandarin clip may need a learned dictionary entry for “Omni”. Test your own vocabulary and longer recordings before relying on a transcript.

The app offers Simplified and Traditional Chinese, English, Japanese, Korean, French, German, Spanish, Russian and Hindi. The voice keyboard supports dictation and translation. Switch to a typing keyboard for a full letter layout. See [CREDITS](app/src/main/assets/CREDITS) for the model, runtime, artwork and sample licenses.
