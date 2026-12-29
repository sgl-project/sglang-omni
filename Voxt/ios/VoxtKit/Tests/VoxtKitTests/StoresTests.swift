import Foundation
import Testing
@testable import VoxtKit

@Suite struct StoresTests {
    @Test func wavHeaderAndSamples() {
        let data = WAV.encode([0, 1, -1, 2], sampleRate: 16_000)
        #expect(data.count == 44 + 8)
        #expect(String(decoding: data[0..<4], as: UTF8.self) == "RIFF")
        #expect(String(decoding: data[8..<16], as: UTF8.self) == "WAVEfmt ")
        let rate = data[24..<28].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        #expect(UInt32(littleEndian: rate) == 16_000)
        let samples = data[44...].withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        #expect(samples == [0, Int16.max, -Int16.max, Int16.max], "clipped to -1...1")
        #expect(Recording(samples: [Float](repeating: 0, count: 8_000)).duration == 0.5)
    }

    @Test func settingsRoundTripAndABrokenFileIsKeptAside() throws {
        let dir = scratchDirectory()
        let store = SettingsStore(directory: dir)
        #expect(store.load() == AppSettings())
        var s = AppSettings()
        s.general.mainLanguage = "zh"
        s.languageModel = .init(preset: "deepseek", baseURL: "", model: "deepseek-chat")
        s.dictionary.terms = [Term(term: "SGLang", aliases: ["s g lang"])]
        s.snippets = [Snippet(trigger: "addr", text: "1 Main St")]
        try store.save(s)
        let loaded = store.load()
        #expect(loaded == s, "settings with terms and snippets must round-trip equal")
        #expect(loaded.general.mainLanguage == "zh" && loaded.languageModel.preset == "deepseek")
        #expect(loaded.dictionary.terms.map(\.term) == ["SGLang"])
        try Data("{".utf8).write(to: dir.appendingPathComponent("settings.json"))
        #expect(store.load() == AppSettings())
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("settings.broken.json").path))
    }

    @Test func aDocumentMissingFieldsKeepsTheOthers() throws {
        let dir = scratchDirectory()
        // An older version's document: no speech settings, a dictionary without notes.
        let old = #"{"languageModel":{"preset":"ollama"},"dictionary":{"terms":[{"term":"Voxt"}]},"lastFeature":"rewrite"}"#
        try Data(old.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let s = SettingsStore(directory: dir).load()
        #expect(s.languageModel.preset == "ollama" && s.languageModel.model.isEmpty)
        #expect(s.dictionary.terms.map(\.term) == ["Voxt"] && s.dictionary.enabled)
        #expect(s.speech == AppSettings.Speech() && s.lastFeature == .rewrite)

        // A field held as null keeps its default, not the whole document reset.
        let nulls = #"{"speech":{"endpoint":null,"model":"whisper-1"},"general":{"mainLanguage":"ja"}}"#
        try Data(nulls.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let n = SettingsStore(directory: dir).load()
        #expect(n.speech.endpoint.isEmpty && n.speech.model == "whisper-1" && n.general.mainLanguage == "ja")
    }

    @Test func unknownEnumValuesFallBackToDefaultsWithoutResettingSettings() throws {
        let dir = scratchDirectory()
        let newer = #"{"general":{"mainLanguage":"zh"},"languageModel":{"preset":"deepseek"},"speech":{"engine":"localWhisper","model":"whisper-1"},"lastFeature":"meeting","futureFlag":true}"#
        try Data(newer.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let s = SettingsStore(directory: dir).load()
        #expect(s.general.mainLanguage == "zh")
        #expect(s.languageModel.preset == "deepseek")
        #expect(s.speech.engine == .onDevice && s.speech.model == "whisper-1")
        #expect(s.lastFeature == .transcribe)
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("settings.json").path))
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent("settings.broken.json").path))
    }

    @Test func v1SettingsMigrateToNaturalStructureWhileRespectingV2OptOut() throws {
        let dir = scratchDirectory()
        let v1 = #"{"version":1,"transcribe":{"cleanup":true,"structure":false,"prompt":"keep concise"}}"#
        try Data(v1.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let migrated = SettingsStore(directory: dir).load()
        #expect(migrated.version == AppSettings.currentVersion)
        #expect(migrated.transcribe.structure == true)
        #expect(migrated.transcribe.prompt == "keep concise")

        let v2OptOut = #"{"version":2,"transcribe":{"cleanup":true,"structure":false,"prompt":""}}"#
        try Data(v2OptOut.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let respected = SettingsStore(directory: dir).load()
        #expect(respected.version == 2)
        #expect(respected.transcribe.structure == false)
    }

    @Test func developerDefaultsResetRestoresTuningAndCustomPromptsWithoutHidingMenu() {
        var s = AppSettings()
        s.developer.enabled = true
        s.developer.liveStreamingEnabled = false
        s.developer.speculativeHeadStartEnabled = false
        s.transcribe.structure = false
        s.transcribe.prompt = "custom transcribe rule"
        s.translate.prompt = "custom translate rule"
        s.rewrite.prompt = "custom rewrite rule"

        s.resetDeveloperDefaults()

        #expect(s.developer.enabled == true)
        #expect(s.developer.liveStreamingEnabled == true)
        #expect(s.developer.speculativeHeadStartEnabled == true)
        #expect(s.transcribe.cleanup == true)
        #expect(s.transcribe.structure == true)
        #expect(s.transcribe.prompt.isEmpty)
        #expect(s.translate.prompt.isEmpty)
        #expect(s.rewrite.prompt.isEmpty)
    }

    @Test func mainLanguageFollowsTheDevice() {
        var s = AppSettings()
        #expect(s.mainLanguage(preferred: ["zh-Hans-CN"]) == "zh-Hans")
        #expect(s.mainLanguage(preferred: []) == "en")
        s.general.mainLanguage = "ja"
        #expect(s.mainLanguage(preferred: ["zh-Hans-CN"]) == "ja")
        s.dictionary.enabled = false
        s.dictionary.terms = [Term(term: "x")]
        s.dictionary.notes = "notes"
        #expect(s.activeTerms.isEmpty && s.activeNotes == nil)
    }

    @Test func historyIsNewestFirstAndBounded() throws {
        let dir = scratchDirectory()
        let store = HistoryStore(directory: dir, limit: 2)
        let a = HistoryEntry(feature: .transcribe, speech: "a", result: "A")
        let b = HistoryEntry(feature: .translate, speech: "b", result: "B")
        let c = HistoryEntry(feature: .rewrite, speech: "c", result: "C")
        try store.add(a)
        try store.add(b)
        try store.add(c)
        #expect(store.entries().map(\.result) == ["C", "B"])
        try store.delete([c.id])
        #expect(store.entries().map(\.result) == ["B"])
        try store.clear()
        #expect(store.entries().isEmpty)

        // A corrupt history file is moved aside instead of silently wiped.
        try Data("{broken".utf8).write(to: dir.appendingPathComponent("history.json"))
        try store.add(a)
        #expect(store.entries().map(\.result) == ["A"])
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("history.broken.json").path))
    }

    @Test func memoryKeysAndAccounts() throws {
        let keys = MemoryKeyStore()
        try keys.setKey("sk-1", for: KeyAccount.languageModel("openai"))
        #expect(keys.key("llm.openai") == "sk-1")
        try keys.setKey("", for: "llm.openai")
        #expect(keys.key("llm.openai") == nil)
        #expect(KeyAccount.speech == "asr.remote")
        #expect(KeyAccount.speech("openai") == "asr.remote")
        #expect(KeyAccount.speech("aliyun") == "asr.aliyun")
    }

    @Test func recognizerLocales() {
        let us = Locale(identifier: "en_US")
        #expect(AppleSpeechEngine.localeIdentifier("en", current: us) == "en-US")
        #expect(AppleSpeechEngine.localeIdentifier("zh", current: us) == "zh-CN")
        #expect(AppleSpeechEngine.localeIdentifier("zh", current: Locale(identifier: "zh_Hant_TW")) == "zh_TW")
        #expect(AppleSpeechEngine.localeIdentifier("fr", current: us) == "fr")
        #expect(AppleSpeechEngine.localeIdentifier(nil, current: us) == "en_US")
    }

    @Test func meterLevel() {
        #expect(MicRecorder.level([]) == 0)
        #expect(MicRecorder.level([1, -1]) == 1)
        #expect(MicRecorder.level([0.0001]) == 0)
    }

    @Test func configurationChangeGraceWindowRearmsInsteadOfInterrupting() {
        final class MutableClock: @unchecked Sendable {
            private let lock = NSLock()
            private var value: TimeInterval
            init(_ value: TimeInterval) { self.value = value }
            var now: TimeInterval {
                get { lock.withLock { value } }
                set { lock.withLock { value = newValue } }
            }
        }
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() { lock.withLock { value += 1 } }
            var count: Int { lock.withLock { value } }
        }

        let clock = MutableClock(100.0)
        let recorder = MicRecorder(clock: { clock.now })
        let interrupts = Counter()
        var recordingRearms = 0
        var idleRearms = 0

        // Idle: re-arms the held microphone rather than interrupting.
        recorder.handleConfigurationChange(rearmRecording: { recordingRearms += 1 }, rearmIdle: { idleRearms += 1 })
        #expect(idleRearms == 1 && recordingRearms == 0 && interrupts.count == 0)

        // Start recording at t=100.0; route changes within startupRouteChangeGrace re-arm in place.
        recorder.record(onLevel: { _ in }, onInterrupted: { interrupts.increment() })
        clock.now = 100.2
        recorder.handleConfigurationChange(rearmRecording: { recordingRearms += 1 }, rearmIdle: { idleRearms += 1 })
        #expect(recordingRearms == 1 && interrupts.count == 0 && idleRearms == 1)

        // Exact boundary (t=101.0) still re-arms; if re-arm throws, falls back to interrupting.
        clock.now = 100.0 + MicRecorder.startupRouteChangeGrace
        recorder.handleConfigurationChange(rearmRecording: { throw RecorderError.noInput }, rearmIdle: { idleRearms += 1 })
        #expect(interrupts.count == 1 && idleRearms == 1)

        // Later during a long recording, a route change still attempts to re-arm seamlessly.
        clock.now = 100.0 + MicRecorder.startupRouteChangeGrace + 30.0
        recorder.handleConfigurationChange(rearmRecording: { recordingRearms += 1 }, rearmIdle: { idleRearms += 1 })
        #expect(recordingRearms == 2 && interrupts.count == 1 && idleRearms == 1)

        // After stop(), recording state is cleared and configuration changes only re-arm idle.
        _ = recorder.stop()
        recorder.handleConfigurationChange(rearmRecording: { recordingRearms += 1 }, rearmIdle: { idleRearms += 1 })
        #expect(idleRearms == 2 && recordingRearms == 2 && interrupts.count == 1)
    }

    @Test func configurationChangeActionBoundaries() {
        #expect(MicRecorder.configurationChangeAction(running: false, startedAt: 10, now: 10.1) == .rearmHeld)
        #expect(MicRecorder.configurationChangeAction(running: true, startedAt: nil, now: 10.1) == .rearmRecording)
        #expect(MicRecorder.configurationChangeAction(running: true, startedAt: 10, now: 9.9) == .rearmRecording)
        #expect(MicRecorder.configurationChangeAction(running: true, startedAt: 10, now: 10.0) == .rearmRecording)
        #expect(MicRecorder.configurationChangeAction(running: true, startedAt: 10, now: 11.0) == .rearmRecording)
        #expect(MicRecorder.configurationChangeAction(running: true, startedAt: 10, now: 55.0) == .rearmRecording)
    }

    @Test func remoteEngineSendsTheWAVThroughTheCore() async throws {
        let core = FakeCore()
        let keys = MemoryKeyStore([KeyAccount.speech("aliyun"): "sk-aliyun"])
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = "aliyun"
        settings.speech.endpoint = "https://dashscope-intl.aliyuncs.com"
        settings.speech.model = "qwen3-asr-flash-realtime"
        settings.speech.appID = "app-1"
        let provider = settings.speech.provider(keys: keys)
        #expect(provider == SpeechProvider(preset: "aliyun", endpoint: "https://dashscope-intl.aliyuncs.com",
                                           model: "qwen3-asr-flash-realtime", key: "sk-aliyun", appID: "app-1"))
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratchDirectory())(settings, keys)
        let text = try await engine.transcribe(SpeechInput(recording: Recording(samples: [0, 0]), language: "zh", terms: []))
        #expect(text == "remote")
        let req = try #require(core.speechRequests.last)
        #expect(req.preset == "aliyun" && req.endpoint == "https://dashscope-intl.aliyuncs.com"
                && req.model == "qwen3-asr-flash-realtime" && req.key == "sk-aliyun"
                && req.appID == "app-1" && req.language == "zh")
    }

    @Test func syncSnapshotTransfersDictionarySnippetsAndPreferencesWithoutTouchingLocalConfig() throws {
        var desktop = AppSettings()
        desktop.dictionary.notes = "Synced notes"
        desktop.dictionary.terms = [Term(term: "Voxt", aliases: ["fox"])]
        desktop.snippets = [Snippet(trigger: "sig", text: "Best, Team")]
        desktop.translate.targetLanguage = "ja"
        desktop.languageModel.preset = "custom"
        desktop.languageModel.baseURL = "http://desktop-only/v1"

        let snapshot = VoxtSyncSnapshot.capture(from: desktop)
        let data = try JSONEncoder().encode(snapshot)
        let decoded = try JSONDecoder().decode(VoxtSyncSnapshot.self, from: data)

        var phone = AppSettings()
        phone.languageModel.preset = "openai"
        phone.languageModel.baseURL = "https://api.openai.com/v1"
        phone.keyboard.ready = true
        decoded.apply(to: &phone)

        #expect(phone.dictionary.notes == "Synced notes")
        #expect(phone.dictionary.terms == [Term(term: "Voxt", aliases: ["fox"])])
        #expect(phone.snippets == [Snippet(trigger: "sig", text: "Best, Team")])
        #expect(phone.translate.targetLanguage == "ja")
        // Local device settings remain isolated from desktop sync.
        #expect(phone.languageModel.preset == "openai")
        #expect(phone.languageModel.baseURL == "https://api.openai.com/v1")
        #expect(phone.keyboard.ready == true)
    }
}
