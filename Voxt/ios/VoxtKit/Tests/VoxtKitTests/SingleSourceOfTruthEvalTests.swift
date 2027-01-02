import Foundation
import Observation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized)
struct SingleSourceOfTruthEvalTests {
    // MARK: - 1. ANE Silent Revert & Canonical localSpeechTarget

    @Test func legacyLocalANEDecodesToQwen17BNotAppleSpeech() throws {
        // Older builds serialized `engine: "localANE"` alongside `localModel: "appleSpeech"`.
        let json = """
        {
          "engine": "localANE",
          "localModel": "appleSpeech",
          "requireOffline": true,
          "localCleanup": false
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(AppSettings.Speech.self, from: json)
        #expect(decoded.engine == .onDevice)
        #expect(decoded.localModel == .qwen3ASR17BANE)
        #expect(decoded.effectiveLocalModel == .qwen3ASR17BANE)
        #expect(decoded.localSpeechTarget == .qwen3_17B)
        #expect(decoded.uses17B)
    }

    @Test @MainActor
    func activateLocalANENormalizesAndSurvivesSaveReload() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })

        app.activateLocalSpeech(.localANE)
        #expect(app.settings.speech.engine == .onDevice)
        #expect(app.settings.speech.localModel == .qwen3ASR17BANE)
        #expect(app.settings.speech.localRecognition == .qwen3_17B)
        #expect(app.settings.speech.localSpeechTarget == .qwen3_17B)
        #expect(app.settings.recentSpeechModels.first == "local::qwen3_17B")

        let reloaded = SettingsStore(directory: dir).load()
        #expect(reloaded.speech.engine == .onDevice)
        #expect(reloaded.speech.localModel == .qwen3ASR17BANE)
        #expect(reloaded.speech.localSpeechTarget == .qwen3_17B)
    }

    // MARK: - 2. Cleanup Off Suppresses Local Cleanup LLM

    @Test func effectiveLocalSpeechSuppressesLocalCleanupWhenTranscribeCleanupOff() {
        var settings = AppSettings()
        settings.speech.engine = .local
        settings.speech.localCleanup = true
        settings.transcribe.cleanup = false
        #expect(settings.effectiveLocalSpeech.localCleanup == false)
        // Stored preference stays intact when user toggles cleanup back on.
        #expect(settings.speech.localCleanup == true)
        settings.transcribe.cleanup = true
        #expect(settings.effectiveLocalSpeech.localCleanup == true)
    }

    @Test func localModelStatusWaitingReports17BWakeupWhenNotLoadedInRAM() {
        var s = AppSettings.Speech()
        s.engine = .onDevice
        s.localModel = .qwen3ASR17BANE
        #expect(!LocalModelStatus.waiting(LocalReadiness(), s, is17BLoadedInMemory: false).isEmpty)
        #expect(LocalModelStatus.waiting(LocalReadiness(), s, is17BLoadedInMemory: true).isEmpty)

        var sLocal = AppSettings.Speech()
        sLocal.engine = .local
        sLocal.localRecognition = .qwen3_17B
        #expect(!LocalModelStatus.waiting(LocalReadiness(), sLocal, is17BLoadedInMemory: false).isEmpty)
    }

    // MARK: - 3. Deleted Providers & Disabled Models Never Appear in Recents

    @Test @MainActor
    func recentsFilterDeletedAccountsAndDisabledModelsBeforeLimit() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })

        let openaiEntry = try #require(AIProviderCatalog.entry(id: "openai"))
        let kimiEntry = try #require(AIProviderCatalog.entry(id: "moonshot"))
        let openaiAcct = app.createProviderAccount(for: openaiEntry, label: "OpenAI", apiKey: "sk-openai").account
        let kimiAcct = app.createProviderAccount(for: kimiEntry, label: "Kimi", apiKey: "sk-kimi").account

        let deletedGPT = AppModel.modelRefKey(accountID: openaiAcct.id, modelID: "gpt-4.1-mini")
        let disabledKimi = AppModel.modelRefKey(accountID: kimiAcct.id, modelID: "kimi-k2-turbo")
        let activeKimi = AppModel.modelRefKey(accountID: kimiAcct.id, modelID: "kimi-k2")
        app.setModelEnabled(true, modelID: "kimi-k2-turbo", accountID: kimiAcct.id)
        app.setModelEnabled(true, modelID: "kimi-k2", accountID: kimiAcct.id)

        app.settings.recentLanguageModels = [deletedGPT, disabledKimi, activeKimi]
        app.settings.pinnedLanguageModels = [deletedGPT, disabledKimi, activeKimi]

        // Deleting OpenAI must eagerly prune its refs from recent & pinned.
        app.removeProviderAccount(id: openaiAcct.id)
        #expect(!app.settings.recentLanguageModels.contains(deletedGPT))
        #expect(!app.settings.pinnedLanguageModels.contains(deletedGPT))

        // Disabling a single model inside an active provider must prune it too.
        app.setModelEnabled(false, modelID: "kimi-k2-turbo", accountID: kimiAcct.id)
        #expect(!app.settings.recentLanguageModels.contains(disabledKimi))
        #expect(!app.settings.pinnedLanguageModels.contains(disabledKimi))

        // Even if stale refs are injected directly (e.g. from iCloud sync), derived selector excludes them.
        app.settings.recentLanguageModels = [deletedGPT, disabledKimi, "missing::model", activeKimi]
        #expect(app.validRecentLanguageModelRefs(limit: 4) == [activeKimi])
        #expect(app.validRecentLanguageModelRefs(limit: 1) == [activeKimi])
    }

    @Test @MainActor
    func recentSpeechRefsFilterUninstalledLocalAndDeletedRemote() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })

        app.settings.recentSpeechModels = ["local::localANE", "local::qwen3_06B", "deleted::whisper-1", "local::onDevice"]
        let valid = app.validRecentSpeechModelRefs(limit: 4)
        #expect(valid == ["local::onDevice"])
    }

    // MARK: - 4. Use-Raw Interrupt in VoiceSession, DictationHost & KeyboardModel

    @Test @MainActor
    func useRawSpeechNowInterruptsHangingLLMAndSavesWithoutUnsentTake() async throws {
        let takes = TakeStore(directory: scratchDirectory())
        let harness = Harness(speech: "raw spoken sentence", takes: takes)
        harness.core.hang = true
        let session = harness.session(.transcribe)

        await session.start()
        #expect(session.state == .recording)
        session.stop()
        try await require { session.state == .composing }

        session.useRawSpeechNow()
        #expect(session.state == .done)
        #expect(session.result == "raw spoken sentence")
        #expect(session.speech == "raw spoken sentence")
        #expect(takes.takes().isEmpty, "useRawSpeechNow must not leave an unsent take")

        let entry = try #require(harness.history.recent(1).first)
        #expect(entry.result == "raw spoken sentence")
        #expect(entry.metrics?.llmMs == nil)
        #expect(entry.metrics?.path == "use_raw")
    }

    @Test @MainActor
    func dictationHostPublishesRawSpeechAndExecutesUseRawCommand() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "group.voxt.ssot.\(UUID().uuidString)")
        let harness = Harness(speech: "keep this raw text")
        harness.core.hang = true
        let session = harness.session(.transcribe)
        let host = DictationHost(
            channel: channel,
            session: session,
            microphone: harness.recorder,
            microphoneAllowed: { true },
            describe: { String(describing: $0) }
        )
        await host.activate()
        defer { host.end() }

        let input = FakeInput()
        let keyboard = KeyboardModel(channel: channel, input: input, openApp: { _ in })

        try channel.send(DictationCommand(id: 1, action: .start, feature: .transcribe, deadline: Date().addingTimeInterval(10)))
        host.handleCommand()
        try await require { session.state == .recording }

        try channel.send(DictationCommand(id: 2, action: .stop, feature: .transcribe))
        host.handleCommand()
        try await require { channel.state()?.phase == .processing && channel.state()?.rawSpeech == "keep this raw text" }

        keyboard.refresh()
        #expect(keyboard.rawSpeech == "keep this raw text")
        #expect(keyboard.canUseRawNow)

        keyboard.useRawNow()
        host.handleCommand()
        try await require { channel.state()?.phase == .done && channel.state()?.result == "keep this raw text" }

        keyboard.refresh()
        #expect(input.typed == ["keep this raw text"])
        #expect(keyboard.rawSpeech.isEmpty)
        #expect(!keyboard.canUseRawNow)
    }

    // MARK: - 5. Aliyun Voice-Chat vs ASR Filter & Simplified UI Contracts

    @Test func speechModelFilterRejectsVoiceChatAndTTSModels() {
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("qwen-audio-3.1-realtime-flash"))
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("qwen-audio-3.1-realtime-plus"))
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("qwen-omni-turbo-realtime"))
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("cosyvoice-v2"))
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("gpt-4o-realtime-preview"))
        #expect(!ProviderModelDiscovery.isLikelySpeechModel("tts-1"))

        #expect(ProviderModelDiscovery.isLikelySpeechModel("qwen-audio-3.0-asr-flash-streaming"))
        #expect(ProviderModelDiscovery.isLikelySpeechModel("qwen3-asr-flash-realtime"))
        #expect(ProviderModelDiscovery.isLikelySpeechModel("fun-asr-realtime"))
        #expect(ProviderModelDiscovery.isLikelySpeechModel("whisper-1"))
        #expect(ProviderModelDiscovery.isLikelySpeechModel("gpt-4o-mini-transcribe"))
    }

    @Test func historyViewSeparatesUnsentTabAndKeyboardUsesDirectTap() throws {
        let iosURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .appendingPathComponent("Sources")
        let historyText = try String(contentsOf: iosURL.appendingPathComponent("VoxtUI/HistoryView.swift"), encoding: .utf8)
        #expect(historyText.contains("enum HistoryTabFilter"))
        #expect(historyText.contains("history.filter.unsent"))
        #expect(!historyText.contains("VoxtSectionHeader(L(\"Not sent\"))"),
                "Not sent must live in its own tab, never pinned above successful history")

        let kbText = try String(contentsOf: iosURL.appendingPathComponent("VoxtKeyboard/KeyboardView.swift"), encoding: .utf8)
        #expect(kbText.contains(".lineLimit(1)") && kbText.contains(".truncationMode(.head)"),
                "Keyboard live preview must stay single-line head-truncated pending UX research")
        #expect(!kbText.contains("keyboardMultilinePreview"),
                "Boxed multiline preview must stay removed from KeyboardView")
        #expect(!kbText.contains("keyboard.preview.useRaw"),
                "Keyboard preview box raw-tap affordance must stay deferred")
        // Processing stage must stay 2-control (cancel + capsule) with no third button.
        let procRange = try #require(kbText.range(of: "private func processingStage("))
        let procSlice = String(kbText[procRange.lowerBound...])
        #expect(procSlice.contains("processingCancelButton") && procSlice.contains("processingCapsule"))
        #expect(!procSlice.contains("useRawButton"), "Keyboard must not add a third button in processingStage")
    }

    // MARK: - 6. Prevent Key Refresh / Discovery From Overwriting Built-In Speech Models

    private final class MockAliyunDiscoveryProtocol: URLProtocol, @unchecked Sendable {
        nonisolated(unsafe) static var models: [String] = []
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            let items = Self.models.map { ["id": $0] }
            let body = (try? JSONSerialization.data(withJSONObject: ["data": items])) ?? Data()
            let resp = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
            client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }

    private final class AliyunCatalogCore: CoreService, @unchecked Sendable {
        func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 1) }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok") }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func presets() async throws -> [Preset] {
            [Preset(id: "dashscope", name: "Aliyun", baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1", models: ["qwen-plus"], defaultModel: "qwen-plus")]
        }
        func speechPresets() async throws -> [SpeechPreset] {
            [SpeechPreset(id: "aliyun", name: "Aliyun Bailian ASR", endpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference", models: ["fun-asr-realtime", "qwen3-asr-flash-realtime"], defaultModel: "fun-asr-realtime")]
        }
        func languages() async throws -> [Language] { [] }
    }

    @Test @MainActor
    func discoverModelsForBuiltInAliyunNeverOverwritesWorkingSpeechModelOrBloatsEnabledModels() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.aliyun.disc.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockAliyunDiscoveryProtocol.models = []
        }

        let app = AppModel(core: AliyunCatalogCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        let entry = try #require(AIProviderCatalog.entry(id: "aliyun"))
        let (acct, err) = app.createProviderAccount(for: entry, apiKey: "sk-old")
        #expect(err == nil)
        app.activateSpeechModel(account: acct, model: "fun-asr-realtime")
        #expect(app.settings.speech.model == "fun-asr-realtime")

        // Simulate replacing key and running live `/models` discovery returning chat + voice-chat models.
        MockAliyunDiscoveryProtocol.models = ["qwen-max", "qwen-audio-3.1-realtime-flash", "qwen-audio-3.1-realtime-plus"]
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [MockAliyunDiscoveryProtocol.self]
        let session = URLSession(configuration: cfg)

        let found = try await app.discoverModelsForAccount(accountID: acct.id, tokenOverride: "sk-new", forceRefresh: true, session: session)
        #expect(found == MockAliyunDiscoveryProtocol.models)
        let updated = try #require(app.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        #expect(updated.enabledModels.isEmpty, "Built-in provider enabledModels must never be bloated by raw /models dumps")
        #expect(app.settings.speech.model == "fun-asr-realtime", "Replacing key / discovery must never overwrite active working speech model")

        // Even when saved speech model was empty, built-in default must win over discovered voice-chat model.
        app.settings.savedSpeechServices = []
        app.settings.speech.model = ""
        let found2 = try await app.discoverModelsForAccount(accountID: acct.id, tokenOverride: "sk-new-2", forceRefresh: true, session: session)
        #expect(found2 == MockAliyunDiscoveryProtocol.models)
        let savedSpeech = app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model ?? ""
        #expect(savedSpeech == "")
    }

    @Test @MainActor
    func corruptedAliyunSpeechSelectionSelfHealsOnLaunch() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        var bad = AppSettings()
        bad.speech.engine = .remote
        bad.speech.preset = "aliyun"
        bad.speech.model = "qwen-audio-3.1-realtime-flash"
        bad.savedSpeechServices = [
            SavedProviderProfile(id: "aliyun", preset: "aliyun", endpoint: "", model: "qwen-audio-3.1-realtime-flash")
        ]
        var bloated = (0..<59).map { "qwen-model-\($0)" }
        bloated.append("qwen-audio-3.1-realtime-flash")
        bad.providerAccounts = [
            ProviderAccount(id: "aliyun", providerID: "aliyun", supportsSpeech: true, supportsLanguage: true, enabledModels: bloated)
        ]
        try SettingsStore(directory: dir).save(bad)

        let app = AppModel(core: AliyunCatalogCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })
        #expect(app.settings.speech.model == "qwen-audio-3.1-realtime-flash")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "qwen-audio-3.1-realtime-flash")
        #expect(app.settings.providerAccounts.first(where: { $0.id == "aliyun" })?.enabledModels.count == 60)
    }

    @Test func speechModelFilterRejectsNonRealtimeAliyunModels() {
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("fun-asr-flash-2026-06-15", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("fun-asr-mtl", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("paraformer-v2", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("sensevoice-v1", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("fun-asr-flash-8k-realtime", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("qwen-audio-3.1-realtime-flash", forProvider: "aliyun"))
        #expect(!ProviderModelDiscovery.isSupportedSpeechModel("qwen-audio-3.0-asr-flash", forProvider: "aliyun"))

        #expect(ProviderModelDiscovery.isSupportedSpeechModel("fun-asr-realtime", forProvider: "aliyun"))
        #expect(ProviderModelDiscovery.isSupportedSpeechModel("fun-asr-realtime-2026-02-28", forProvider: "aliyun"))
        #expect(ProviderModelDiscovery.isSupportedSpeechModel("qwen3-asr-flash-realtime", forProvider: "aliyun"))
        #expect(ProviderModelDiscovery.isSupportedSpeechModel("qwen3-asr-flash-realtime-2026-02-10", forProvider: "aliyun"))
        #expect(ProviderModelDiscovery.isSupportedSpeechModel("qwen3-asr-flash", forProvider: "aliyun"))
        #expect(ProviderModelDiscovery.isSupportedSpeechModel("qwen-audio-3.0-asr-flash-streaming", forProvider: "aliyun"))
    }

    @Test @MainActor
    func corruptedAliyunFileModelAndBloatedListWithoutQwenAudioSelfHeal() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        var bad = AppSettings()
        bad.speech.engine = .remote
        bad.speech.preset = "aliyun"
        bad.speech.model = "fun-asr-flash-2026-06-15"
        bad.savedSpeechServices = [
            SavedProviderProfile(id: "aliyun", preset: "aliyun", endpoint: "", model: "fun-asr-flash-2026-06-15")
        ]
        // 60 models with NO qwen-audio-* entry and NO fun-asr-realtime.
        let bloated = (0..<60).map { "qwen-chat-\($0)" }
        bad.providerAccounts = [
            ProviderAccount(id: "aliyun", providerID: "aliyun", supportsSpeech: true, supportsLanguage: true, enabledModels: bloated)
        ]
        try SettingsStore(directory: dir).save(bad)

        let app = AppModel(core: AliyunCatalogCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })
        #expect(app.settings.speech.model == "fun-asr-flash-2026-06-15")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "fun-asr-flash-2026-06-15")
        #expect(app.settings.providerAccounts.first(where: { $0.id == "aliyun" })?.enabledModels.count == 60)
    }

    @Test @MainActor
    func setModelEnabledFiltersFallbackByCapabilityOnDualAliyunAccount() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.aliyun.fallback.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        let app = AppModel(core: AliyunCatalogCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        let entry = try #require(AIProviderCatalog.entry(id: "aliyun"))
        var (acct, err) = app.createProviderAccount(for: entry, apiKey: "sk-test")
        #expect(err == nil)
        acct.enabledModels = ["qwen-plus", "qwen-max", "qwen3-asr-flash-realtime", "fun-asr-realtime"]
        _ = app.saveProviderAccount(acct)

        app.activateSpeechModel(account: acct, model: "qwen3-asr-flash-realtime")
        app.activateLanguageModel(account: acct, model: "qwen-plus")

        // Disabling active speech model must clear selection and request reselection (never silently swap).
        app.setModelEnabled(false, modelID: "qwen3-asr-flash-realtime", accountID: acct.id)
        #expect(app.settings.speech.model == "")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "")
        #expect(app.pendingModelReselection == .speech)

        // Disabling active language model must clear selection and request reselection (never silently swap).
        app.setModelEnabled(false, modelID: "qwen-plus", accountID: acct.id)
        #expect(app.settings.languageModel.model == "")
        #expect(app.settings.savedLanguageModels.first(where: { $0.id == "dashscope" })?.model == "")
        #expect(app.pendingModelReselection == .language)
    }

    @Test @MainActor
    func retiredAliyunSnapshotsMigrateToCanonicalLiveModels() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        var bad = AppSettings()
        bad.speech.engine = .remote
        bad.speech.preset = "aliyun"
        bad.speech.model = "qwen3-asr-flash-realtime-2026-02-10"
        bad.savedSpeechServices = [
            SavedProviderProfile(id: "aliyun", preset: "aliyun", endpoint: "", model: "fun-asr-realtime-2025-11-07")
        ]
        try SettingsStore(directory: dir).save(bad)

        let app = AppModel(core: AliyunCatalogCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })
        #expect(app.settings.speech.model == "qwen3-asr-flash-realtime")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "fun-asr-realtime")
    }

    @Test func keyboardRealtimeStreamerFailsFastOnBareDashScopeErrorFrame() async throws {
        let cfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechModel: "qwen3-asr-flash-realtime-2026-02-10",
            liveStreamingEnabled: true
        )
        let streamer = try #require(KeyboardRealtimeStreamer(config: cfg, apiKey: "sk-test", onPartial: { _, _ in }))
        let bareErr = #"{"code":"InvalidParameter","message":"Model not exist.","request_id":"r1"}"#.data(using: .utf8)!
        streamer.ingestServerEventForTesting(bareErr)
        let outcome = await streamer.finish(trailingPCM: Data())
        #expect(outcome.fallbackReason?.contains("Model not exist.") == true, "Expected bare DashScope error to surface Model not exist., got: \(String(describing: outcome.fallbackReason))")
    }

    @Test func keyboardRealtimeStreamerRejectsNonRealtimeAliyunModels() {
        let base = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechModel: "fun-asr-flash-2026-06-15",
            liveStreamingEnabled: true
        )
        #expect(!KeyboardRealtimeStreamer.supports(config: base, apiKey: "sk-test"))

        var voiceChat = base
        voiceChat.speechModel = "qwen-audio-3.1-realtime-flash"
        #expect(!KeyboardRealtimeStreamer.supports(config: voiceChat, apiKey: "sk-test"))

        var validRealtime = base
        validRealtime.speechModel = "qwen3-asr-flash-realtime-2026-02-10"
        #expect(KeyboardRealtimeStreamer.supports(config: validRealtime, apiKey: "sk-test"))

        var validInference = base
        validInference.speechModel = "fun-asr-realtime"
        #expect(KeyboardRealtimeStreamer.supports(config: validInference, apiKey: "sk-test"))
    }

    // MARK: - 7. Dual-Capability Connection Test & Dated Snapshot Decluttering

    private final class DualTestCore: CoreService, @unchecked Sendable {
        var providerCalls = 0
        var speechCalls = 0
        var testedSpeechModels: [String?] = []
        var testedSpeechEndpoints: [String?] = []
        var providerResult: Result<TestResult, Error> = .success(TestResult(latencyMillis: 400))
        var speechResults: [Result<TestResult, Error>] = [.success(TestResult(latencyMillis: 320))]

        func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 1) }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok") }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            providerCalls += 1
            return try providerResult.get()
        }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            speechCalls += 1
            testedSpeechModels.append(provider.model)
            testedSpeechEndpoints.append(provider.endpoint)
            let idx = min(speechCalls - 1, speechResults.count - 1)
            return try speechResults[idx].get()
        }
        func presets() async throws -> [Preset] {
            [Preset(id: "dashscope", name: "Aliyun", baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1", models: ["qwen-plus", "qwen-plus-2025-12-01", "qwen-max"], defaultModel: "qwen-plus")]
        }
        func speechPresets() async throws -> [SpeechPreset] {
            [SpeechPreset(
                id: "aliyun",
                name: "Aliyun Bailian ASR",
                endpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
                models: [
                    "qwen3-asr-flash",
                    "qwen3-asr-flash-2025-09-08",
                    "qwen-audio-3.0-asr-flash-streaming",
                    "qwen3-asr-flash-realtime",
                    "qwen3-asr-flash-realtime-2026-02-10",
                    "qwen3-asr-flash-realtime-2025-10-27",
                    "fun-asr-realtime",
                    "fun-asr-realtime-2026-02-28",
                    "fun-asr-realtime-2025-11-07",
                    "fun-asr-realtime-2025-09-15",
                    "paraformer-realtime-v2",
                    "paraformer-realtime-v1",
                ],
                defaultModel: "fun-asr-realtime"
            )]
        }
        func languages() async throws -> [Language] { [] }
    }

    @Test @MainActor func dualCapabilityAccountTestReportsSpeechFailureEvenWhenLanguageSucceeds() {
        let langOutcome: Result<(result: TestResult, switchedModel: String?), Error> = .success((TestResult(latencyMillis: 400), nil))
        let speechErr = CoreError(code: "speech", message: "asr aliyun: network: EOF")
        let speechOutcome: Result<(result: TestResult, switchedModel: String?), Error> = .failure(speechErr)

        let combined = AppModel.evaluateDualConnectionTest(languageResult: langOutcome, speechResult: speechOutcome)
        #expect(combined.isError)
        #expect(combined.message.contains("400"))
        #expect(combined.message.contains(VoxtErrorDisplay.message(for: speechErr)))
        #expect(combined.message.contains("Speech failed"))
    }

    @Test @MainActor func dualCapabilityAccountTestSucceedsOnlyWhenBothLanguageAndSpeechPass() {
        let langOutcome: Result<(result: TestResult, switchedModel: String?), Error> = .success((TestResult(latencyMillis: 400), nil))
        let speechOutcome: Result<(result: TestResult, switchedModel: String?), Error> = .success((TestResult(latencyMillis: 320), nil))

        let combined = AppModel.evaluateDualConnectionTest(languageResult: langOutcome, speechResult: speechOutcome)
        #expect(!combined.isError)
        #expect(combined.message.contains("400"))
        #expect(combined.message.contains("320"))
    }

    @Test @MainActor
    func aliyunDefaultSpeechPickerPrioritizesDefaultAndCanonicalAliasesOverDatedSnapshots() async throws {
        #expect(ProviderModelDiscovery.isDatedModelSnapshot("qwen3-asr-flash-2025-09-08"))
        #expect(ProviderModelDiscovery.isDatedModelSnapshot("fun-asr-realtime-2026-02-28"))
        #expect(ProviderModelDiscovery.isDatedModelSnapshot("qwen3-asr-flash-realtime-20260210"))
        #expect(!ProviderModelDiscovery.isDatedModelSnapshot("glm-asr-2512"))
        #expect(!ProviderModelDiscovery.isDatedModelSnapshot("fun-asr-realtime"))
        #expect(!ProviderModelDiscovery.isDatedModelSnapshot("qwen3-asr-flash"))

        let dir = scratchDirectory()
        let suite = "voxt.aliyun.order.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        let entry = try #require(AIProviderCatalog.entry(id: "aliyun"))
        let (acct, err) = app.createProviderAccount(for: entry, apiKey: "sk-test")
        #expect(err == nil)

        let top4 = app.enabledSpeechModels(for: acct)
        #expect(top4.first == "fun-asr-realtime")
        #expect(top4.allSatisfy { !ProviderModelDiscovery.isDatedModelSnapshot($0) }, "Default top-4 speech picker must not show dated snapshots: \(top4)")
    }

    @Test @MainActor
    func configuredProviderTestFailsLoudWithActionableFixInsteadOfSilentModelSwitch() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.aliyun.unsupported.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let core = DualTestCore()
        core.speechResults = [
            .failure(CoreError(code: "speech", message: "asr aliyun: config: model fun-asr-flash-2026-06-15 is a batch/file model and does not support realtime streaming")),
            .success(TestResult(latencyMillis: 280)),
        ]
        // Cache contains another file-only model that must NOT be recommended.
        ProviderModelDiscovery.saveCachedModels(
            ["fun-asr-flash-2026-07-01", "qwen-max"],
            for: "https://dashscope.aliyuncs.com/compatible-mode/v1",
            defaults: defaults
        )

        let app = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        let entry = try #require(AIProviderCatalog.entry(id: "aliyun"))
        let (acct, err) = app.createProviderAccount(for: entry, apiKey: "sk-test")
        #expect(err == nil)
        app.activateSpeechModel(account: acct, model: "fun-asr-flash-2026-06-15")

        do {
            _ = try await app.testSpeechProviderWithModelFallback(
                preset: "aliyun",
                endpoint: nil,
                model: "fun-asr-flash-2026-06-15",
                key: "sk-test",
                appID: nil,
                accountID: acct.id,
                allowAutoSwitch: false
            )
            Issue.record("Expected explicit error instead of silent speech model switch")
        } catch {
            let msg = VoxtErrorDisplay.message(for: error)
            #expect(msg.contains("fun-asr-flash-2026-06-15"), "Error must name the failing model: \(msg)")
            #expect(msg.contains("fun-asr-realtime"), "Error must suggest the concrete working replacement: \(msg)")
        }
        #expect(core.testedSpeechModels == ["fun-asr-flash-2026-06-15"], "Must not silently retry/switch on configured provider test")
        #expect(app.settings.speech.model == "fun-asr-flash-2026-06-15", "Must not silently mutate user's selected model")
    }

    @Test @MainActor
    func configuredLanguageProviderTestFailsLoudWithoutSilentSwitch() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.lang.noswitch.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let core = DualTestCore()
        core.providerResult = .failure(CoreError(
            code: CoreError.languageModel,
            message: #"llm.model_not_found detail="This model models/gemini-2.5-flash is deprecated. Please update your code to use models/gemini-3.5-flash-lite." model="gemini-2.5-flash" provider="gemini" status="404""#
        ))
        let app = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        app.settings.languageModel = .init(preset: "gemini", model: "gemini-2.5-flash")

        do {
            _ = try await app.testLanguageProviderWithModelFallback(
                preset: "gemini",
                baseURL: nil,
                model: "gemini-2.5-flash",
                key: "g-key",
                allowAutoSwitch: false
            )
            Issue.record("Expected explicit error instead of silent language model switch")
        } catch {
            let msg = VoxtErrorDisplay.message(for: error)
            #expect(msg.contains("gemini-2.5-flash"), "Error must name failing model: \(msg)")
            #expect(msg.contains("gemini-3.5-flash-lite"), "Error must suggest replacement: \(msg)")
        }
        #expect(core.providerCalls == 1)
        #expect(app.settings.languageModel.model == "gemini-2.5-flash")
    }

    @Test func providersHubViewNeverSilentlyAutoSwitchesModels() throws {
        let iosURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
        let hubText = try String(contentsOf: iosURL.appendingPathComponent("VoxtKit/Sources/VoxtUI/ProvidersHubView.swift"), encoding: .utf8)
        let allowFalseCount = hubText.components(separatedBy: "allowAutoSwitch: false").count - 1
        #expect(allowFalseCount >= 2, "ProvidersHubView must pass allowAutoSwitch: false for both Language and Speech tests")
        #expect(!hubText.contains("allowAutoSwitch: true"))

        let agentsText = try String(contentsOf: iosURL.appendingPathComponent("AGENTS.md"), encoding: .utf8)
        #expect(agentsText.contains("No silent fallback on abnormal errors"))
    }

    @Test @MainActor
    func resolvedTestSpeechModelIDIgnoresLanguageModelsInCustomIDs() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.aliyun.customids.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        let entry = try #require(AIProviderCatalog.entry(id: "aliyun"))
        var (acct, err) = app.createProviderAccount(for: entry, apiKey: "sk-test")
        #expect(err == nil)
        acct.customModelIDs = ["qwen-max", "fun-asr-flash-2026-06-15", "qwen3-asr-flash-realtime"]
        acct.enabledModels = ["qwen-max"]
        _ = app.saveProviderAccount(acct)
        app.settings.savedSpeechServices = []

        let resolved = app.resolvedTestSpeechModelID(for: acct)
        #expect(resolved == "fun-asr-realtime" || resolved == "qwen3-asr-flash-realtime")
        #expect(resolved != "qwen-max")
        #expect(resolved != "fun-asr-flash-2026-06-15")
    }

    @Test @MainActor
    func customSpeechOnlyProviderTestFallsBackToBaseURLAndHonorsExplicitModel() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.custom.speechonly.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let core = DualTestCore()
        let app = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        var (acct, err) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1/audio/transcriptions",
            speechEndpoint: "",
            apiKey: "sk-test",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err == nil)
        acct.customModelIDs = ["moss-stt-v1"]
        acct.enabledModels = ["moss-stt-v1"]
        _ = app.saveProviderAccount(acct)

        #expect(acct.effectiveSpeechEndpoint == "https://api.mosi.cn/v1/audio/transcriptions")
        #expect(
            ProviderAccountDetailView.resolvedTestSpeechEndpoint(
                speechEndpoint: "",
                llmBaseURL: "https://api.mosi.cn/v1/audio/transcriptions",
                isCustom: true
            ) == "https://api.mosi.cn/v1/audio/transcriptions"
        )
        #expect(
            ProviderAccountDetailView.resolvedTestSpeechEndpoint(
                speechEndpoint: "",
                llmBaseURL: "https://api.openai.com/v1",
                isCustom: false
            ) == nil
        )
        #expect(app.resolvedTestSpeechModelID(for: acct) == "moss-stt-v1")

        _ = try await app.testSpeechProviderWithModelFallback(
            preset: "custom",
            endpoint: nil,
            model: "moss-stt-v1",
            key: "sk-test",
            appID: nil,
            accountID: acct.id
        )
        #expect(core.testedSpeechEndpoints.last == "https://api.mosi.cn/v1/audio/transcriptions")
    }

    @Test @MainActor
    func removingActiveRemoteSpeechAccountPromptsReselectionInsteadOfSilentFallback() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.reselect.speech.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        var (acct, err) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1/audio/transcriptions",
            speechEndpoint: "",
            apiKey: "sk-moss",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err == nil)
        acct.customModelIDs = ["moss-stt-v1"]
        acct.enabledModels = ["moss-stt-v1"]
        _ = app.saveProviderAccount(acct)

        app.activateSpeechModel(account: acct, model: "moss-stt-v1")
        #expect(app.settings.speech.engine == .remote)
        #expect(app.settings.speech.preset == acct.id)
        #expect(app.isActiveSpeechModelConfigured == true)
        #expect(app.canSupportInKeyboardMic == true)

        app.removeProviderAccount(id: acct.id)
        #expect(app.settings.speech.preset == "")
        #expect(app.isActiveSpeechModelConfigured == false)
        #expect(app.canSupportInKeyboardMic == false)
        #expect(app.pendingModelReselection == .speech)

        // Simulate an already-stranded Build 145 user stuck on phantom "openai" with no OpenAI key.
        app.pendingModelReselection = nil
        app.settings.speech.engine = .remote
        app.settings.speech.preset = "openai"
        #expect(app.isActiveSpeechModelConfigured == false)
        #expect(app.canSupportInKeyboardMic == false)
        #expect(app.speechDisplayName == L("Not configured"))

        app.activateLocalSpeech(.remote)
        #expect(app.pendingModelReselection == .speech)

        // Explicitly selecting Moss clears pendingModelReselection cleanly.
        var (moss2, err2) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1/audio/transcriptions",
            speechEndpoint: "",
            apiKey: "sk-moss-2",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err2 == nil)
        moss2.customModelIDs = ["moss-stt-v1"]
        moss2.enabledModels = ["moss-stt-v1"]
        _ = app.saveProviderAccount(moss2)
        app.activateSpeechModel(account: moss2, model: "moss-stt-v1")
        #expect(app.pendingModelReselection == nil)
        #expect(app.isActiveSpeechModelConfigured == true)
        #expect(app.settings.speech.preset == moss2.id)

        // Deleting an active speech provider even when a SECOND remote speech provider exists
        // must clear preset and prompt reselection instead of silently switching behind the user's back.
        let (backup, err3) = app.createCustomOpenAICompatibleAccount(
            label: "Backup ASR",
            llmBaseURL: "https://asr.backup.test/v1/audio/transcriptions",
            speechEndpoint: "",
            apiKey: "sk-backup",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err3 == nil)
        #expect(backup.id != moss2.id)
        app.removeProviderAccount(id: moss2.id)
        #expect(app.settings.speech.preset == "")
        #expect(app.pendingModelReselection == .speech)
    }

    @Test @MainActor
    func customSpeechOnlyAccountExposesExplicitModelsInCatalogAndPicker() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.custom.catalog.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        var (acct, err) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1/audio/transcriptions",
            speechEndpoint: "",
            apiKey: "sk-moss",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err == nil)
        acct.customModelIDs = ["moss-stt-v1"]
        acct.enabledModels = ["moss-stt-v1"]
        _ = app.saveProviderAccount(acct)

        #expect(app.suggestedSpeechModels(for: acct).contains("moss-stt-v1"))
        #expect(app.enabledSpeechModels(for: acct).contains("moss-stt-v1"))
    }

    @Test @MainActor
    func deletingParentProviderPurgesAllDerivedSelectionsHistoryAndZombieKeys() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.ssot.delete.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let keys = MemoryKeyStore()
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: keys, recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        let openAI = try #require(AIProviderCatalog.entry(id: "openai"))
        let (acct, err) = app.createProviderAccount(for: openAI, apiKey: "sk-openai-dual")
        #expect(err == nil)
        #expect(app.providerStore.accounts.contains(where: { $0.id == acct.id }))
        #expect(keys.key(KeyAccount.languageModel("openai")) == "sk-openai-dual")
        #expect(keys.key(KeyAccount.speech("openai")) == "sk-openai-dual")

        // Track fine-grained Observation updates on providerStore.accounts.
        var accountsObservedChanged = false
        withObservationTracking {
            _ = app.providerStore.accounts
        } onChange: {
            accountsObservedChanged = true
        }
        // Unrelated mutation must NOT fire providerStore.accounts observation.
        app.settings.general.mainLanguage = "ja"
        #expect(!accountsObservedChanged)

        // Activate BOTH Speech and Language on the same dual-capability parent provider,
        // plus recent/pinned shortcuts and scenario overrides.
        app.activateSpeechModel(account: acct, model: "gpt-4o-mini-transcribe")
        app.activateLanguageModel(account: acct, model: "gpt-5.4-mini")
        app.recordRecentSpeechModel(AppModel.modelRefKey(accountID: acct.id, modelID: "gpt-4o-mini-transcribe"))
        app.recordRecentLanguageModel(AppModel.modelRefKey(accountID: acct.id, modelID: "gpt-5.4-mini"))
        app.settings.pinnedSpeechModels = [AppModel.modelRefKey(accountID: acct.id, modelID: "gpt-4o-mini-transcribe")]
        app.settings.pinnedLanguageModels = [AppModel.modelRefKey(accountID: acct.id, modelID: "gpt-5.4-mini")]
        app.setSpeechLongOverride(.remote(accountID: acct.id, modelID: "gpt-4o-mini-transcribe"))
        app.setSummaryLLMOverride(.remote(accountID: acct.id, modelID: "gpt-5.4-mini"))
        // Equatable diffing: selecting models/overrides on the same account must NOT invalidate accounts observers.
        #expect(!accountsObservedChanged)

        // Delete parent provider: BOTH speech & language slots, overrides, recents, pins, and Keychain keys vanish.
        app.removeProviderAccount(id: acct.id)
        #expect(accountsObservedChanged)
        #expect(app.settings.speech.preset == "")
        #expect(app.settings.activeSpeechServiceID == "")
        #expect(app.settings.languageModel.preset == "")
        #expect(app.settings.activeLanguageModelID == "")
        #expect(app.settings.speechLongOverride == nil)
        #expect(app.settings.summaryLLMOverride == nil)
        #expect(app.settings.recentSpeechModels.isEmpty)
        #expect(app.settings.pinnedSpeechModels.isEmpty)
        #expect(app.settings.recentLanguageModels.isEmpty)
        #expect(app.settings.pinnedLanguageModels.isEmpty)
        #expect(app.speechDisplayName == L("Not configured"))
        #expect(app.llmDisplayName == L("Not configured"))
        #expect(app.providerStore.accounts.filter { $0.id == acct.id }.isEmpty)
        #expect(app.providerStore.speechAccounts.filter { $0.id == acct.id }.isEmpty)
        #expect(app.providerStore.languageAccounts.filter { $0.id == acct.id }.isEmpty)
        #expect(app.providerStore.validRecentSpeechRefs.isEmpty)
        #expect(app.providerStore.validRecentLanguageRefs.isEmpty)

        // Stale override read-side SSOT: if an override references a deleted account, label must NOT show the dead model.
        app.settings.speechLongOverride = AppSettings.SpeechRoleOverride(engine: .remote, localModel: .appleSpeech, accountID: "deleted-acct", slotID: "openai", model: "gpt-4o-mini-transcribe")
        app.settings.summaryLLMOverride = AppSettings.LanguageRoleOverride(accountID: "deleted-acct", slotID: "openai", model: "gpt-5.4-mini")
        #expect(app.speechLongOverrideLabel == L("Same as default"))
        #expect(app.summaryLLMOverrideLabel == L("Same as default"))
        app.settings.speechLongOverride = nil
        app.settings.summaryLLMOverride = nil

        // Zombie Keychain test: create built-in dual provider, toggle supportsSpeech off, then delete parent.
        let (acct2, err2) = app.createProviderAccount(for: openAI, apiKey: "sk-openai-zombie")
        #expect(err2 == nil)
        var disabledSpeech = acct2
        disabledSpeech.supportsSpeech = false
        _ = app.saveProviderAccount(disabledSpeech)
        app.removeProviderAccount(id: acct2.id)
        #expect((keys.key(KeyAccount.languageModel("openai")) ?? "").isEmpty)
        #expect((keys.key(KeyAccount.speech("openai")) ?? "").isEmpty)
        #expect(app.configuredProviderAccounts.filter { $0.providerID == "openai" }.isEmpty)

        // Deleting a speech provider while local speech is active must clear speech.preset (never mutate to "openai").
        let (acct3, err3) = app.createProviderAccount(for: openAI, apiKey: "sk-openai-local")
        #expect(err3 == nil)
        app.activateSpeechModel(account: acct3, model: "gpt-4o-mini-transcribe")
        app.activateLocalSpeech(.onDevice)
        app.removeProviderAccount(id: acct3.id)
        #expect(app.settings.speech.preset == "")

        // Disabling the active defaultModel must NOT restore that disabled defaultModel.
        var (acct4, err4) = app.createProviderAccount(for: openAI, apiKey: "sk-openai-disable")
        #expect(err4 == nil)
        acct4.enabledModels = ["gpt-5.4-mini"]
        _ = app.saveProviderAccount(acct4)
        app.activateLanguageModel(account: acct4, model: "gpt-5.4-mini")
        app.setModelEnabled(false, modelID: "gpt-5.4-mini", accountID: acct4.id)
        #expect(app.settings.languageModel.model != "gpt-5.4-mini")
    }

    @Test func clearedActiveSlotsSurviveColdDecodeAndICloudMergeWithoutResurrectingOpenAI() throws {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = ""
        settings.activeSpeechServiceID = ""
        settings.savedSpeechServices = []
        settings.languageModel = AppSettings.LanguageModel(preset: "")
        settings.activeLanguageModelID = ""
        settings.savedLanguageModels = []

        let encoded = try JSONEncoder().encode(settings)
        let decoded = try JSONDecoder().decode(AppSettings.self, from: encoded)
        #expect(decoded.speech.preset == "")
        #expect(decoded.activeSpeechServiceID == "")
        #expect(decoded.languageModel.preset == "")
        #expect(decoded.activeLanguageModelID == "")
        #expect(decoded.activeSpeechProfile.id == "")
        #expect(decoded.activeLanguageModelProfile.id == "")

        // Legacy payload missing savedSpeechServices/savedLanguageModels and empty presets must NOT resurrect "openai".
        let legacyJSON = """
        {
          "speech": { "engine": "remote", "preset": "" },
          "languageModel": { "preset": "", "baseURL": "", "model": "" }
        }
        """.data(using: .utf8)!
        let legacyDecoded = try JSONDecoder().decode(AppSettings.self, from: legacyJSON)
        #expect(legacyDecoded.speech.preset == "")
        #expect(legacyDecoded.activeSpeechServiceID == "")
        #expect(legacyDecoded.languageModel.preset == "")
        #expect(legacyDecoded.activeLanguageModelID == "")

        // iCloud merge with empty remote active slots must NOT resurrect "openai".
        let payload = ICloudSettingsPayload(from: settings, updatedAt: Date(timeIntervalSince1970: 20))
        let merged = ICloudSettingsSync.merge(
            local: AppSettings(),
            localUpdatedAt: Date(timeIntervalSince1970: 10),
            remote: payload
        )
        #expect(merged.speech.preset == "")
        #expect(merged.activeSpeechServiceID == "")
        #expect(merged.languageModel.preset == "")
        #expect(merged.activeLanguageModelID == "")
    }

    @Test @MainActor
    func customSpeechOnlySetPrimaryModelPersistsIntoSavedSpeechService() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.custom.speech.primary.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        let (acct, err) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1",
            speechEndpoint: "https://api.mosi.cn/v1/audio/transcriptions",
            apiKey: "sk-moss",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err == nil)
        app.setCustomPrimaryModelID("moss-transcribe-diarize", for: acct.id)
        let savedSpeech = app.settings.savedSpeechServices.first(where: { $0.id == acct.id })
        #expect(savedSpeech?.model == "moss-transcribe-diarize")
        let fresh = try #require(app.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        #expect(app.enabledSpeechModels(for: fresh).contains("moss-transcribe-diarize"))
    }

    @Test @MainActor
    func providerDetailPostSaveNudgeMatchesActiveStateWithoutGuessingModels() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.postsave.nudge.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        // 1. Speech-only account while active speech slot is unconfigured -> .unconfigured speech nudge, no language nudge.
        app.settings.speech.engine = .remote
        app.settings.speech.preset = ""
        let (moss, err) = app.createCustomOpenAICompatibleAccount(
            label: "Moss",
            llmBaseURL: "https://api.mosi.cn/v1",
            speechEndpoint: "https://api.mosi.cn/v1/audio/transcriptions",
            apiKey: "sk-moss",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err == nil)
        let n1 = ProviderAccountDetailView.postSaveNudgeTargets(for: moss, model: app)
        #expect(n1.speech == .unconfigured)
        #expect(n1.language == nil)

        // 2. Activate Moss -> both nudges disappear.
        app.activateSpeechModel(account: moss, model: "moss-transcribe-diarize")
        let n2 = ProviderAccountDetailView.postSaveNudgeTargets(for: moss, model: app)
        #expect(n2.speech == nil)
        #expect(n2.language == nil)

        // 3. Save a second speech-only account while Moss is active -> .switchAvailable.
        let (backup, err2) = app.createCustomOpenAICompatibleAccount(
            label: "Backup ASR",
            llmBaseURL: "https://backup.test/v1",
            speechEndpoint: "https://backup.test/v1/audio/transcriptions",
            apiKey: "sk-backup",
            supportsSpeech: true,
            supportsLanguage: false
        )
        #expect(err2 == nil)
        let n3 = ProviderAccountDetailView.postSaveNudgeTargets(for: backup, model: app)
        #expect(n3.speech == .switchAvailable)
        #expect(n3.language == nil)

        // 4. Dual-capability account saved when neither is active on it -> both nudges returned independently.
        app.settings.transcribe.cleanup = true
        app.settings.speech.localCleanup = false
        app.settings.languageModel.preset = ""
        let (dual, err3) = app.createCustomOpenAICompatibleAccount(
            label: "Dual",
            llmBaseURL: "https://dual.test/v1",
            speechEndpoint: "https://dual.test/v1/audio/transcriptions",
            apiKey: "sk-dual",
            supportsSpeech: true,
            supportsLanguage: true
        )
        #expect(err3 == nil)
        let n4 = ProviderAccountDetailView.postSaveNudgeTargets(for: dual, model: app)
        #expect(n4.speech == .switchAvailable)
        #expect(n4.language == .unconfigured)
    }

    @Test @MainActor
    func freshInstallLocalCleanupBlindSpotAndEmptyKeyAccountNeverInventOpenAI() async throws {
        // KeyAccount.speech("") must NOT alias OpenAI's "asr.remote", while explicit "openai" keeps macOS compat.
        #expect(KeyAccount.speech("") == "")
        #expect(KeyAccount.speech("openai") == "asr.remote")

        // selectSpeechPreset("") / selectLanguageModelPreset("") must clear active slot, never coerce to "openai".
        var s = AppSettings()
        let emptySpeech = s.selectSpeechPreset("")
        #expect(emptySpeech.id == "")
        #expect(s.speech.preset == "")
        #expect(s.activeSpeechServiceID == "")
        let emptyLLM = s.selectLanguageModelPreset("")
        #expect(emptyLLM.id == "")
        #expect(s.languageModel.preset == "")
        #expect(s.activeLanguageModelID == "")

        // Stale explicit overrides must return nil instead of silently falling back to primary.
        var staleOv = AppSettings()
        staleOv.summaryLLMOverride = AppSettings.LanguageRoleOverride(accountID: "gone", slotID: "openai", model: "gpt-4.1-mini")
        #expect(staleOv.resolvedLLMForSummary(keys: MemoryKeyStore()) == nil)
        staleOv.speechLongOverride = AppSettings.SpeechRoleOverride(engine: .remote, localModel: .appleSpeech, accountID: "gone", slotID: "", model: "whisper-1")
        #expect(staleOv.resolvedSpeechForLongSession() == nil)

        // Fresh install: engine == .onDevice, localCleanup == true, transcribe.cleanup == true, zero providers.
        let dir = scratchDirectory()
        let suite = "voxt.fresh.blindspot.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()
        app.settings.speech.engine = .onDevice
        app.settings.speech.localCleanup = true
        app.settings.transcribe.cleanup = true
        app.syncProviderStore()
        #expect(app.isActiveLanguageModelConfigured == false)
        #expect(app.llmDisplayName == L("Not configured"))
        #expect(app.pipelineLanguageName(.transcribe) == L("Not configured"))
    }

    @Test @MainActor
    func disablingModelsNeverResurrectsPrefix2OrLiesWithCount1OrMutatesActive() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.no.resurrect.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let app = AppModel(core: DualTestCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        let openAI = try #require(AIProviderCatalog.entry(id: "openai"))
        var (acct, err) = app.createProviderAccount(for: openAI, apiKey: "sk-dual")
        #expect(err == nil)
        // Explicitly enable ONLY a language model -> speech enabled list must be empty (no prefix(2) resurrection).
        acct.enabledModels = ["gpt-4.1-mini"]
        _ = app.saveProviderAccount(acct)
        let fresh = try #require(app.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        #expect(app.enabledSpeechModels(for: fresh).isEmpty)

        // Activate gpt-4.1-mini, then disable it -> must clear model to "" and request reselection (not swap to .first).
        app.activateLanguageModel(account: fresh, model: "gpt-4.1-mini")
        app.setModelEnabled(false, modelID: "gpt-4.1-mini", accountID: fresh.id)
        #expect(app.settings.languageModel.model == "")
        #expect(app.pendingModelReselection == .language)

        // addCustomModelID must NOT overwrite an already-active language model.
        app.activateLanguageModel(account: fresh, model: "gpt-4.1-mini")
        app.addCustomModelID("my-other-model", to: fresh.id)
        #expect(app.settings.languageModel.model == "gpt-4.1-mini")

        // OAuth sign-in on ChatGPT must NOT hijack an already-configured LLM.
        _ = app.applyCodexAuthResult(CodexAuthResult(item: "tok", email: "user@test.com", accountID: "acct-1"))
        #expect(app.settings.languageModel.preset == "openai")
    }

    @Test @MainActor
    func speechAndLanguageModelShortValuesNeverFallbackToDefaultOrProviderName() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.nofallback.display.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let channel = DictationChannel(directory: dir.appendingPathComponent("channel"), name: "test.nofallback.\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let keys = MemoryKeyStore()
        let app = AppModel(core: DualTestCore(), keys: keys, recorder: FakeRecorder(), directory: dir, saveDelay: .zero, channel: channel, defaults: defaults, microphoneAllowed: { true })
        await app.loadCatalogues()

        // 1. Local speech engines display concrete local model names.
        app.settings.speech.engine = .onDevice
        app.settings.speech.localModel = .appleSpeech
        #expect(app.speechModelShortValue == L("Apple Speech"))
        app.settings.speech.engine = SpeechEngineKind.localANE
        #expect(app.speechModelShortValue == L("Qwen3-ASR 1.7B (ANE)"))

        // 2. Remote speech with key + concrete model -> shows exact model ID.
        app.settings.speech.engine = SpeechEngineKind.remote
        app.settings.speech.preset = "soniox"
        try keys.setKey("sk-soniox", for: KeyAccount.speech("soniox"))
        app.settings.speech.model = "stt-rt-v6"
        #expect(app.speechModelShortValue == "stt-rt-v6")

        // 3. Remote speech with key + EMPTY model -> MUST show Not configured (NEVER "Soniox" or defaultModel).
        app.settings.speech.model = ""
        #expect(app.speechModelShortValue == L("Not configured"))
        app.syncExperimentalKeyboardMicConfig()
        #expect(channel.experimentalMicConfig()?.speechModel == "")

        // 4. Remote LLM with key + concrete model -> shows exact model ID.
        app.settings.transcribe.cleanup = true
        app.settings.languageModel.preset = "openai"
        try keys.setKey("sk-openai", for: KeyAccount.languageModel("openai"))
        app.settings.languageModel.model = "gpt-6-luna"
        #expect(app.pipelineLanguageName(.transcribe) == "gpt-6-luna")

        // 5. Remote LLM with key + EMPTY model -> MUST show Not configured (NEVER provider name or defaultModel).
        app.settings.languageModel.model = ""
        #expect(app.pipelineLanguageName(.transcribe) == L("Not configured"))
        app.syncExperimentalKeyboardMicConfig()
        #expect(channel.experimentalMicConfig()?.llmModel == "")
    }
}
