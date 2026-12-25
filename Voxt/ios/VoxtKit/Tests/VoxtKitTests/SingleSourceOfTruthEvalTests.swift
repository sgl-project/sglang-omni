import Foundation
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

    // MARK: - 2. Shuo #3: Cleanup Off Suppresses Local Cleanup LLM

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

    // MARK: - 5. Aliyun Voice-Chat vs ASR Filter (leb bug) & Simplified UI Contracts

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

    // MARK: - 6. Prevent Key Refresh / Discovery From Overwriting Built-In Speech Models (leb regression)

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
        let suite = "voxt.leb.disc.\(UUID().uuidString)"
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
        #expect(savedSpeech == "fun-asr-realtime")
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
        #expect(app.settings.speech.model == "fun-asr-realtime")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "fun-asr-realtime")
        #expect(app.settings.providerAccounts.first(where: { $0.id == "aliyun" })?.enabledModels.isEmpty == true)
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
        #expect(app.settings.speech.model == "fun-asr-realtime")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "fun-asr-realtime")
        #expect(app.settings.providerAccounts.first(where: { $0.id == "aliyun" })?.enabledModels.isEmpty == true)
    }

    @Test @MainActor
    func setModelEnabledFiltersFallbackByCapabilityOnDualAliyunAccount() async throws {
        let dir = scratchDirectory()
        let suite = "voxt.leb.fallback.\(UUID().uuidString)"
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

        // Disabling active speech model must fall back to another speech model, never an LLM.
        app.setModelEnabled(false, modelID: "qwen3-asr-flash-realtime", accountID: acct.id)
        #expect(app.settings.speech.model == "fun-asr-realtime")
        #expect(app.settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "fun-asr-realtime")

        // Disabling active language model must fall back to another language model, never an ASR model.
        app.setModelEnabled(false, modelID: "qwen-plus", accountID: acct.id)
        #expect(app.settings.languageModel.model == "qwen-max")
        #expect(app.settings.savedLanguageModels.first(where: { $0.id == "dashscope" })?.model == "qwen-max")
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

    // MARK: - 7. Dual-Capability Connection Test & Dated Snapshot Decluttering (leb follow-up)

    private final class DualTestCore: CoreService, @unchecked Sendable {
        var providerCalls = 0
        var speechCalls = 0
        var testedSpeechModels: [String?] = []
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
        let suite = "voxt.leb.order.\(UUID().uuidString)"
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
        let suite = "voxt.leb.unsupported.\(UUID().uuidString)"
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
        let suite = "voxt.leb.customids.\(UUID().uuidString)"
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
}
