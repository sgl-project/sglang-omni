import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
@Suite(.serialized) struct AppModelTests {
    func model(_ dir: URL, core: FakeCore = FakeCore(), keys: KeyStore = MemoryKeyStore(), saveDelay: Duration = .zero,
               recorder: FakeRecorder = FakeRecorder(), channel: DictationChannel? = nil) -> AppModel {
        AppModel(core: core, keys: keys, recorder: recorder, directory: dir, saveDelay: saveDelay, channel: channel,
                 microphoneAllowed: { true })
    }

    @Test func settingsAreSavedOnceTypingPausesAndReadBack() async {
        let dir = scratchDirectory()
        let typing = model(dir, saveDelay: .seconds(3600))
        typing.settings.languageModel.preset = "ollama"
        #expect(model(dir).settings.languageModel.preset == "openai", "not written on every change")
        typing.saveNow()
        #expect(model(dir).settings.languageModel.preset == "ollama", "saveNow writes at once")

        let first = model(dir)
        first.settings.languageModel.preset = "deepseek"
        first.settings.lastFeature = .rewrite
        await first.waitForSave()
        let again = model(dir)
        #expect(again.settings.languageModel.preset == "deepseek")
        #expect(again.session.feature == .rewrite, "the voice screen opens with the last feature")
    }

    @Test func openingTheAppReadiesTheKeyboard() async throws {
        let recorder = FakeRecorder()
        let channel = testChannel()
        let m = model(scratchDirectory(), recorder: recorder, channel: channel)
        let host = try #require(m.dictation)
        #expect(!m.settings.keyboard.ready, "off by default so non-keyboard users do not hold the mic")
        await m.readyKeyboard()
        #expect(!host.active && recorder.heldCount == 0)
        m.settings.keyboard.ready = true
        await m.readyKeyboard()
        #expect(host.active && channel.state()?.phase == .ready)
        m.turnOffKeyboard()
        #expect(!host.active && !m.settings.keyboard.ready)
        await m.readyKeyboard()
        #expect(!host.active, "turning off disables auto-ready on the next foreground")
        #expect(model(scratchDirectory()).dictation == nil, "no App Group, no keyboard")
    }

    @Test func enablingInKeyboardMicReleasesBackgroundDictationHost() async throws {
        let recorder = FakeRecorder()
        let channel = testChannel()
        let m = model(scratchDirectory(), recorder: recorder, channel: channel)
        let host = try #require(m.dictation)

        // Start in Route A with Soniox remote speech: main app holds mic.
        _ = m.saveKey("sk-test-soniox", for: KeyAccount.speech("soniox"))
        m.settings.speech.engine = .remote
        m.settings.speech.preset = "soniox"
        m.settings.keyboard.ready = true
        await m.readyKeyboard()
        #expect(host.active)
        #expect(m.shouldHoldBackgroundDictationHost)

        // Turning ON experimental in-keyboard mic immediately releases the container app's
        // background VoiceProcessingIO session so WebKit capture has zero hardware contention.
        m.settings.developer.experimentalInKeyboardMic = true
        #expect(!m.shouldHoldBackgroundDictationHost)
        #expect(!host.active)

        // Foregrounding again while in-keyboard mic is ON must not re-acquire background mic.
        await m.readyKeyboard()
        #expect(!host.active)

        // Switching to on-device ASR (unsupported by in-keyboard capture) restores Route A.
        m.settings.speech.engine = .onDevice
        #expect(m.shouldHoldBackgroundDictationHost)
        await m.readyKeyboard()
        #expect(host.active)

        // Switching back to remote + turning OFF in-keyboard mic keeps Route A active.
        m.settings.speech.engine = .remote
        m.settings.developer.experimentalInKeyboardMic = false
        #expect(m.shouldHoldBackgroundDictationHost)
        await m.readyKeyboard()
        #expect(host.active)
    }

    @Test func theKeyboardHasASessionOfItsOwn() async throws {
        let recorder = FakeRecorder()
        let channel = testChannel()
        let m = model(scratchDirectory(), recorder: recorder, channel: channel)
        m.session.feature = .rewrite
        await m.dictation?.activate()
        try channel.send(DictationCommand(id: 1, action: .start))
        m.dictation?.handleCommand()
        await waitUntil { recorder.started == 1 }
        #expect(channel.state()?.phase == .recording)
        #expect(m.session.state == .idle && m.session.feature == .rewrite, "the Voice screen's session is left alone")

        // Recording is exclusive across the two sessions sharing one MicRecorder.
        await m.session.start()
        #expect(m.session.state == .failed(.microphoneBusy))
        #expect(channel.state()?.phase == .recording, "a busy rejection does not disturb the active recording")
        m.dictation?.end()
    }

    /// iOS suspends the app once the keyboard's microphone is let go, and a suspended app's idle timers stand still.
    @Test(arguments: [true, false]) func theModelsGoWithTheKeyboardsMicrophoneInTheBackground(background: Bool) async throws {
        let wasBackground = VoxtProcessLifecycle.shared.isBackground, unload = LocalEngines.unloadIdle
        let released = Counter()
        LocalEngines.unloadIdle = { still in if still() { released.add() }; return true }
        defer { VoxtProcessLifecycle.shared.isBackground = wasBackground; LocalEngines.unloadIdle = unload }
        let m = model(scratchDirectory(), channel: testChannel()), host = try #require(m.dictation)
        host.beat = .milliseconds(10)
        host.idleTimeout = .milliseconds(45)
        VoxtProcessLifecycle.shared.isBackground = background
        await host.activate()
        await waitUntil(seconds: 2) { !host.active }
        #expect(!host.active)
        await waitUntil(seconds: background ? 2 : 0.2) { released.value == 1 }
        #expect(released.value == (background ? 1 : 0))
        #expect(m.aneModelManager.unloadRequestCount == (background ? 1 : 0))
    }

    @Test(arguments: [false, true]) func handlingAKeyboardTakeInHistoryClearsItFromTheChannel(retry: Bool) async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = FakeRecorder()
        let core = FakeCore()
        core.error = CoreError(code: CoreError.languageModel, message: "timeout")
        let channel = testChannel()
        let m = model(dir, core: core, recorder: recorder, channel: channel)
        m.settings.speech.engine = .remote
        let host = try #require(m.dictation)
        await host.activate()
        defer { host.end() }
        try channel.send(DictationCommand(id: 1, action: .start))
        host.handleCommand()
        await waitUntil { recorder.started == 1 }
        try channel.send(DictationCommand(id: 2, action: .stop))
        host.handleCommand()
        await waitUntil { channel.state()?.phase == .failed }
        let id = try #require(channel.state()?.take)
        m.reloadHistory()
        let take = try #require(m.unsent.first { $0.id == id })
        if retry {
            core.error = nil
            await m.retry(take)
        } else {
            m.deleteUnsent([id])
            let directory = dir.appendingPathComponent("Takes")
            let pcmAfterDelete = try FileManager.default.contentsOfDirectory(atPath: directory.path).filter { $0.hasSuffix(".pcm") }
            #expect(pcmAfterDelete.isEmpty)
            TakeStore(directory: directory).recover()
            #expect(TakeStore(directory: directory).takes().isEmpty)
        }
        #expect(channel.state()?.take == nil && m.unsent.isEmpty)
    }

    @Test func retryFromHistoryDeliversOnlyToHistory() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let audio = dir.appendingPathComponent("Takes")
        let store = TakeStore(directory: audio)
        let original = try store.begin(feature: .rewrite, source: "a draft")
        try store.append(Array(repeating: 0.25, count: 8_000)[...], to: original.id)
        let channel = testChannel()
        try channel.publish(DictationState(phase: .done, resultID: 9))
        let recorder = FakeRecorder()
        let m = model(dir, recorder: recorder, channel: channel)
        let take = try #require(m.unsent.first)
        #expect(take.id == original.id && take.status == .interrupted)
        m.settings.speech.engine = .remote
        await m.dictation?.activate()
        defer { m.dictation?.end() }
        let before = try #require(channel.state())
        await m.retry(take)
        let entry = try #require(m.history.first)
        #expect(entry.result == "done" && entry.feature == .rewrite && entry.source == "a draft" && entry.speech == "remote")
        #expect(m.unsent.isEmpty && m.retryingID == nil && recorder.started == 0)
        // Delivered audio stays archived on the history entry until the history entry is deleted.
        #expect(entry.audioID == take.id && m.hasAudio(for: entry))
        #expect(channel.state()?.resultID == before.resultID && channel.state()?.result == "")
        m.deleteHistory([entry.id])
        let remainingPCM = try FileManager.default.contentsOfDirectory(atPath: audio.path).filter { $0.hasSuffix(".pcm") }
        #expect(remainingPCM.isEmpty && !m.hasAudio(for: entry))
    }

    @Test func launchDropsExpiredTakesFromTheUnsentList() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let audio = dir.appendingPathComponent("Takes")
        let store = TakeStore(directory: audio)
        let expired = try store.begin(feature: .transcribe, source: "")
        try store.append(Array(repeating: 0.5, count: 4_000)[...], to: expired.id)
        try ageTake(expired.id, in: audio, by: 8 * 24 * 60 * 60)
        let m = model(dir)
        #expect(m.unsent.isEmpty)
        let remainingPCM = try FileManager.default.contentsOfDirectory(atPath: audio.path).filter { $0.hasSuffix(".pcm") }
        #expect(remainingPCM.isEmpty)
    }

    @Test func clearingHistoryRemovesLastKeyboardResultFromDisk() async throws {
        let recorder = FakeRecorder()
        let channel = testChannel()
        let m = model(scratchDirectory(), recorder: recorder, channel: channel)
        m.settings.speech.engine = .remote
        await m.dictation?.activate()
        try channel.send(DictationCommand(id: 1, action: .start))
        m.dictation?.handleCommand()
        await waitUntil { recorder.started == 1 }
        try channel.send(DictationCommand(id: 2, action: .stop, feature: .transcribe))
        m.dictation?.handleCommand()
        await waitUntil { channel.state()?.phase == .done }
        #expect(channel.state()?.result == "done")
        m.clearHistory()
        #expect(channel.state()?.result == "")
        m.dictation?.end()
    }

    @Test func aRefusedKeyReportsTheKeychainStatus() {
        let keys = RefusingKeyStore()
        let m = model(scratchDirectory(), keys: keys)
        #expect(m.saveKey("sk-1", for: KeyAccount.speech) == -34018 && keys.key(KeyAccount.speech) == nil)
        keys.refuse = false
        #expect(m.saveKey("sk-1", for: KeyAccount.speech) == nil && keys.key(KeyAccount.speech) == "sk-1")
    }

    @Test func theSessionReadsTheCurrentSettings() async throws {
        let core = FakeCore()
        let keys = MemoryKeyStore()
        let m = model(scratchDirectory(), core: core, keys: keys)
        m.settings.languageModel = .init(preset: "deepseek", baseURL: "", model: "deepseek-chat")
        #expect(m.saveKey("sk-d", for: KeyAccount.languageModel("deepseek")) == nil)
        m.session.feature = .translate
        m.session.source = "你好"
        m.session.translateTyped()
        await m.session.settled()
        let request = try #require(core.requests.first)
        #expect(request.provider == CoreProvider(preset: "deepseek", model: "deepseek-chat", key: "sk-d"))
        #expect(keys.key("llm.deepseek") == "sk-d")
        #expect(m.history.count == 1, "published history refreshes immediately when a session writes an entry")
        m.deleteHistory([m.history[0].id])
        #expect(m.history.isEmpty)
    }

    @Test func languageNamesFallBackToTheCode() {
        let m = model(scratchDirectory())
        #expect(m.languageName("xx") == "xx")
    }

    @Test func appLanguagePersistsAndSyncsToKeyboard() async {
        let previous = UILanguage.current
        defer { UILanguage.current = previous }

        let dir = scratchDirectory()
        let channel = testChannel()
        let m = model(dir, channel: channel)
        await m.loadCatalogues()
        m.settings.general.language = "zh-Hans"
        #expect(UILanguage.current == "zh-Hans")
        #expect(m.uiLocale.identifier == "zh-Hans")
        #expect(channel.language() == "zh-Hans")
        #expect(L("App language") == "界面语言")
        await m.waitForSave()

        let reloaded = model(dir, channel: channel)
        #expect(reloaded.settings.general.language == "zh-Hans")
        reloaded.settings.general.language = "en"
        #expect(channel.language() == "en")
        #expect(L("App language") == "App language")
    }

    @Test func appBuildInfoFormatsVersionAndBuildNumber() {
        #expect(AppBuildInfo.format(shortVersion: "2.0.0", build: "35") == "2.0.0 (35)")
        #expect(AppBuildInfo.format(shortVersion: "2.0.0", build: nil) == "2.0.0")
        #expect(AppBuildInfo.format(shortVersion: "2.0.0", build: "") == "2.0.0")
        #expect(AppBuildInfo.format(shortVersion: nil, build: "35") == "Build 35")
        #expect(AppBuildInfo.format(shortVersion: nil, build: nil) == "—")
    }

    @Test func languageSearchMatchesEnglishChineseNativeAndCode() {
        let ja = Language(code: "ja", name: "Japanese", chinese: "日语", native: "日本語")
        let zh = Language(code: "zh", name: "Chinese", chinese: "中文", native: "中文")
        #expect(LanguageSearch.matches(ja, query: ""))
        #expect(LanguageSearch.matches(ja, query: "japan"))
        #expect(LanguageSearch.matches(ja, query: "日语"))
        #expect(LanguageSearch.matches(ja, query: "日本"))
        #expect(LanguageSearch.matches(ja, query: "JA"))
        #expect(!LanguageSearch.matches(ja, query: "中文"))
        #expect(LanguageSearch.matches(zh, query: "zh"))
        #expect(LanguageSearch.matches(zh, query: "中"))
    }

    @Test func historyTimeFormatShowsClearClockTimeAndDuration() {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0)!
        let now = cal.date(from: DateComponents(year: 2026, month: 12, day: 12, hour: 15, minute: 30))!
        let today = cal.date(from: DateComponents(year: 2026, month: 12, day: 12, hour: 9, minute: 5))!
        let yesterday = cal.date(from: DateComponents(year: 2026, month: 12, day: 11, hour: 14, minute: 20))!
        let earlier = cal.date(from: DateComponents(year: 2026, month: 10, day: 3, hour: 8, minute: 0))!

        #expect(HistoryTimeFormat.timestamp(today, now: now, calendar: cal, chinese: true) == "09:05")
        #expect(HistoryTimeFormat.timestamp(today, now: now, calendar: cal, chinese: false) == "09:05")
        #expect(HistoryTimeFormat.timestamp(yesterday, now: now, calendar: cal, chinese: true) == "昨天 14:20")
        #expect(HistoryTimeFormat.timestamp(yesterday, now: now, calendar: cal, chinese: false) == "Yesterday 14:20")
        #expect(HistoryTimeFormat.timestamp(earlier, now: now, calendar: cal, chinese: true) == "10月3日 08:00")
        #expect(HistoryTimeFormat.duration(12.4) == "12s")
        #expect(HistoryTimeFormat.duration(80.0) == "1m 20s")
        #expect(HistoryTimeFormat.duration(0.4) == "1s")
    }

    @Test func handleExternalURLNeverClaimsAwakeWhenActivationFailsAndRecoversOnRetry() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-wake-test-\(UUID().uuidString)")
        let channel = DictationChannel(directory: dir.appendingPathComponent("Dictation"), name: "test.wake.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        recorder.holdError = RecorderError.noInput
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: recorder,
            directory: dir,
            saveDelay: .milliseconds(10),
            channel: channel,
            microphoneAllowed: { true }
        )

        // 1) When microphone.hold() fails, the app MUST NOT lie and say "Keyboard awake",
        //    and MUST surface keyboardWakeError while leaving channel state offline.
        await model.handleExternalURL(DictationChannel.startURL)
        #expect(!model.keyboardActive)
        #expect(!model.keyboardJustWoken)
        #expect(model.keyboardWakeError != nil)
        #expect(channel.state()?.isAlive(at: Date()) != true)

        // 2) Once the microphone recovers, activating succeeds, clears the error,
        //    and publishes a live .ready state that the keyboard immediately accepts.
        recorder.holdError = nil
        await model.handleExternalURL(DictationChannel.startURL)
        #expect(model.keyboardActive)
        #expect(model.keyboardJustWoken)
        #expect(model.keyboardWakeError == nil)
        let state = try #require(channel.state())
        #expect(state.phase == .ready && state.isAlive(at: Date()))

        // 3) Re-opening voxt://dictation while already active MUST re-verify hold()
        //    and immediately publish a fresh aliveUntil timestamp (never a stale no-op).
        let beforeHeldCount = recorder.heldCount
        try channel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(-5)))
        #expect(channel.state()?.isAlive(at: Date()) == false)
        await model.handleExternalURL(DictationChannel.startURL)
        #expect(recorder.heldCount == beforeHeldCount + 1)
        #expect(channel.state()?.isAlive(at: Date()) == true)

        // 4) Toggling settings.keyboard.ready off ends dictation; toggling it back on immediately re-activates.
        model.settings.keyboard.ready = false
        #expect(!model.keyboardActive)
        model.settings.keyboard.ready = true
        await waitUntil(seconds: 2) { model.keyboardActive }
        #expect(model.keyboardActive && channel.state()?.isAlive(at: Date()) == true)
        model.turnOffKeyboard()
    }

    @Test func inKeyboardMicPromptOffersOnceForEligibleRemoteSpeechAndRespectsChoice() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ikb-prompt-\(UUID().uuidString)")
        let channel = DictationChannel(directory: dir.appendingPathComponent("Dictation"), name: "test.ikb.prompt.\(UUID().uuidString)")
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .milliseconds(10),
            channel: channel,
            microphoneAllowed: { true }
        )

        // 1) On-device Apple Speech cannot use standalone in-keyboard mic -> never show prompt.
        model.settings.speech.engine = .onDevice
        #expect(!model.shouldShowInKeyboardMicPrompt)

        // 2) Eligible remote speech provider (e.g. OpenAI / Soniox) -> show one-time lightweight prompt.
        _ = model.saveKey("sk-test-openai", for: KeyAccount.speech("openai"))
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        model.settings.speech.endpoint = "https://api.openai.com/v1/audio/transcriptions"
        model.settings.speech.model = "gpt-4o-mini-transcribe"
        model.settings.keyboard.ready = true
        #expect(model.shouldShowInKeyboardMicPrompt)

        // 3) Accepting enables experimental in-keyboard mic, dismisses the prompt, and releases background host hold.
        model.enableExperimentalInKeyboardMicFromPrompt()
        #expect(model.settings.developer.experimentalInKeyboardMic)
        #expect(model.settings.keyboard.inKeyboardMicPromptDismissed)
        #expect(!model.shouldShowInKeyboardMicPrompt)
        #expect(!model.shouldHoldBackgroundDictationHost)

        // 4) Dismissing keeps default off and never nags again.
        let model2 = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ikb-dismiss-\(UUID().uuidString)"),
            saveDelay: .milliseconds(10),
            channel: DictationChannel(directory: dir.appendingPathComponent("Dictation2"), name: "test.ikb.dismiss.\(UUID().uuidString)"),
            microphoneAllowed: { true }
        )
        _ = model2.saveKey("sk-test-openai", for: KeyAccount.speech("openai"))
        model2.settings.speech.engine = .remote
        model2.settings.speech.preset = "openai"
        model2.settings.speech.endpoint = "https://api.openai.com/v1/audio/transcriptions"
        model2.settings.speech.model = "gpt-4o-mini-transcribe"
        #expect(model2.shouldShowInKeyboardMicPrompt)
        model2.dismissInKeyboardMicPrompt()
        #expect(!model2.settings.developer.experimentalInKeyboardMic)
        #expect(model2.settings.keyboard.inKeyboardMicPromptDismissed)
        #expect(!model2.shouldShowInKeyboardMicPrompt)

        // 5) Legacy settings.json without `inKeyboardMicPromptDismissed` defaults to false so existing users see it once.
        let legacyJSON = Data("{\"version\":2,\"keyboard\":{\"ready\":true}}".utf8)
        let decoded = try SettingsStore.decode(legacyJSON)
        #expect(decoded.keyboard.ready)
        #expect(!decoded.keyboard.inKeyboardMicPromptDismissed)
    }

    @Test func handleExternalURLDetectsNoiseCancelWakeWithoutConsumingPendingAutoRecord() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-noise-wake-\(UUID().uuidString)")
        let channel = DictationChannel(directory: dir.appendingPathComponent("Dictation"), name: "test.noise.wake.\(UUID().uuidString)")
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .milliseconds(10),
            channel: channel,
            microphoneAllowed: { true }
        )

        channel.setPendingAutoRecord(PendingAutoRecord(feature: .transcribe, preferHostMic: true))
        await model.handleExternalURL(DictationChannel.startURL)
        #expect(model.keyboardActive)
        #expect(model.keyboardJustWoken)
        #expect(model.keyboardWokenForNoiseCancel)
        // Must peek without consuming so the keyboard still auto-starts recording when the user switches back.
        let pending = channel.consumePendingAutoRecord(now: Date())
        #expect(pending?.preferHostMic == true)
        model.turnOffKeyboard()
    }

    @Test func handleExternalURLRetriesTransientHoldFailureOnceDuringAppSwitch() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-retry-wake-\(UUID().uuidString)")
        let channel = DictationChannel(directory: dir.appendingPathComponent("Dictation"), name: "test.retry.wake.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        // Simulate Codex still releasing its audio session for ~50-150ms during app switch:
        // 1st hold() fails with transient OSStatus 560557684, 2nd hold() succeeds.
        recorder.holdError = NSError(domain: NSOSStatusErrorDomain, code: 560557684)
        recorder.holdFailuresRemaining = 1
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: recorder,
            directory: dir,
            saveDelay: .milliseconds(10),
            channel: channel,
            microphoneAllowed: { true }
        )

        // Clear holdError after the first failure triggers by setting holdError only for holdFailuresRemaining:
        // Wait: FakeRecorder throws `holdError` when `holdError != nil` even after `holdFailuresRemaining == 0`,
        // so pass nil `holdError` (throws transient `RecorderError.noInput` once, then succeeds).
        recorder.holdError = nil
        recorder.holdFailuresRemaining = 1

        await model.handleExternalURL(DictationChannel.startURL)
        #expect(model.keyboardActive)
        #expect(model.keyboardJustWoken)
        #expect(model.keyboardWakeError == nil)
        #expect(recorder.heldCount == 1)
        model.turnOffKeyboard()
    }

    @Test func expiredInterruptedInKeyboardRecordingPreservesAudioInPendingHistoryInsteadOfDeleting() {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-expired-ikb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let ch = DictationChannel(directory: dir, name: "test.expired.ikb.\(UUID().uuidString)")

        let now = Date()
        let pcm = Data(repeating: 0x20, count: 48_000) // 1.5s @ 16kHz PCM16
        let rec = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: nil,
            startedAt: now.addingTimeInterval(-125),
            interruptedAt: now.addingTimeInterval(-120),
            liveTranscript: "screen locked mid sentence"
        )
        ch.saveInterruptedInKeyboardRecording(rec, pcm16: pcm)

        // Past 60s TTL: must NOT auto-resume, MUST preserve into pending History takes instead of silently dropping!
        #expect(ch.consumeInterruptedInKeyboardRecording(maxAge: 60, now: now) == nil)
        let saved = ch.drainPendingHistory()
        #expect(saved.count == 1)
        #expect(saved.first?.pcm16?.count == 48_000)
        #expect(saved.first?.item.failedError != nil)
    }

    @Test func voiceSessionKeepsScreenAwakeDuringRecordingAndRestoresOnStopOrCancel() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-idle-timer-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        final class AwakeLog: @unchecked Sendable {
            let lock = NSLock()
            var values: [Bool] = []
            func append(_ v: Bool) { lock.withLock { values.append(v) } }
            func last() -> Bool? { lock.withLock { values.last } }
        }
        let awakeLog = AwakeLog()
        let recorder = FakeRecorder()
        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in FakeSpeech("hello") },
            microphoneAllowed: { true },
            setScreenAwake: { awakeLog.append($0) }
        )
        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()
        #expect(session.state == .recording)
        #expect(awakeLog.last() == true)

        session.cancel()
        await session.settled()
        #expect(session.state == .idle)
        #expect(awakeLog.last() == false)

        await session.start()
        #expect(session.state == .recording)
        #expect(awakeLog.last() == true)

        session.stop()
        await session.settled()
        #expect(awakeLog.last() == false)
    }
}

/// A Keychain without the app's entitlement (errSecMissingEntitlement)
/// while refuse is set.
final class RefusingKeyStore: KeyStore, @unchecked Sendable {
    var refuse = true
    private let keys = MemoryKeyStore()

    func key(_ account: String) -> String? { keys.key(account) }

    func setKey(_ key: String?, for account: String) throws {
        if refuse {
            throw KeychainError(status: -34018)
        }
        try keys.setKey(key, for: account)
    }
}
