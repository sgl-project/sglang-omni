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
        #expect(kbText.contains(".lineLimit(3)"), "Keyboard preview must show up to 3 lines")
        #expect(kbText.contains("model.useRawNow()"), "Keyboard preview must support direct tap to use raw text")
        #expect(kbText.contains("keyboard.preview.useRaw"))
        // Processing stage must stay 2-control (cancel + capsule) with no third button.
        let procRange = try #require(kbText.range(of: "private func processingStage("))
        let procSlice = String(kbText[procRange.lowerBound...])
        #expect(procSlice.contains("processingCancelButton") && procSlice.contains("processingCapsule"))
        #expect(!procSlice.contains("useRawButton"), "Keyboard must not add a third button in processingStage")
    }
}
