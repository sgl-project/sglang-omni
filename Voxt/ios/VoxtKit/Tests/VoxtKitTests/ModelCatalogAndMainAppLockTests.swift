import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct ModelCatalogAndMainAppLockTests {
    private final class DummyTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        func insertText(_ text: String) {}
        func deleteBackward() {}
    }

    @Test @MainActor func mainAppSessionFinishClearsMainAppRecordingLockWhenDictationHostOff() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-lock-fix-\(UUID().uuidString)")
        let channelDir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-lock-ch-\(UUID().uuidString)")
        let suite = "voxt.lock.fix.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: channelDir)
        }

        let channel = DictationChannel(directory: channelDir, name: "test.lock.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        recorder.seconds = 1.0
        let core = FakeCore()
        core.speechText = "hello world"
        core.answer = ProcessResult(text: "Hello world", latencyMillis: 5)
        core.delay = .milliseconds(30)

        let model = AppModel(
            core: core,
            keys: MemoryKeyStore([
                KeyAccount.speech("openai"): "sk-fake-asr",
                KeyAccount.languageModel("openai"): "sk-fake-llm",
            ]),
            recorder: recorder,
            directory: dir,
            channel: channel,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        model.settings.languageModel.preset = "openai"
        model.settings.transcribe.cleanup = true

        // 1. While Main App is actively recording, keyboard MUST be blocked.
        await model.session.start()
        #expect(model.session.state == .recording)
        #expect(channel.mainAppRecording == true)

        var openedAppWhileRecording = false
        let kbWhileRecording = KeyboardModel(channel: channel, input: DummyTextInput(), openApp: { _ in openedAppWhileRecording = true })
        kbWhileRecording.press()
        #expect(!openedAppWhileRecording)
        if case .failed(let msg) = kbWhileRecording.status {
            #expect(!msg.isEmpty)
        } else {
            Issue.record("Expected keyboard to block while Main App is recording, got \(kbWhileRecording.status)")
        }

        // 2. Stop recording and let session finish through .recognizing -> .composing -> .done.
        model.session.stop()
        for _ in 0..<80 {
            if case .done = model.session.state { break }
            if case .failed = model.session.state { break }
            try await Task.sleep(for: .milliseconds(25))
        }
        guard case .done = model.session.state else {
            Issue.record("Expected session to finish with .done, got \(model.session.state)")
            return
        }

        #expect(
            channel.mainAppRecording == false,
            "channel.mainAppRecording must be false after Main App finishes (.done), otherwise keyboard is locked for 4 hours"
        )

        var openedAppAfterDone = false
        let kbAfterDone = KeyboardModel(channel: channel, input: DummyTextInput(), openApp: { _ in openedAppAfterDone = true })
        kbAfterDone.press()
        if case .failed(let msg) = kbAfterDone.status {
            Issue.record("Keyboard must NOT fail with busy lock after Main App finishes, got: \(msg)")
        }
        #expect(openedAppAfterDone, "Keyboard should wake host app cleanly once Main App recording finishes")

        // 3. Cancel path must also release the lock immediately.
        await model.session.start()
        #expect(model.session.state == .recording)
        #expect(channel.mainAppRecording == true)
        model.session.cancel()
        try await Task.sleep(for: .milliseconds(20))
        #expect(channel.mainAppRecording == false)
    }

    @Test func isDatedModelSnapshotMatchesExactRegexSemantics() {
        let cases: [(String, Bool)] = [
            ("qwen3-asr-flash-2025-09-08", true),
            ("qwen3-asr-flash-realtime-2026-02-10", true),
            ("qwen3-asr-flash-realtime-20260210", true),
            ("foo-2025-10-27-preview", true),
            ("foo-20260210-beta", true),
            ("  qwen-plus-2025-01-15  ", true),
            ("Qwen-Plus-20250115", true),
            ("glm-asr-2512", false),
            ("fun-asr-realtime", false),
            ("gpt-4.1-mini", false),
            ("qwen3-asr-flash", false),
            ("model-2025-10-279", false),
            ("model-202602101", false),
            ("model-1999-10-27", false),
            ("model-202a-10-27", false),
            ("model-2025-1-2", false),
            ("", false),
            ("2025-09-08", false), // must be preceded by '-'
            ("model-2025-09-08-", true),
            ("a-20000101", true),
            ("a-2099-12-31", true),
            ("a-2025-01-01-20260202", true),
        ]
        for (input, expected) in cases {
            let actual = SpeechModelCompatibility.isDatedModelSnapshot(input)
            #expect(actual == expected, "Mismatch for \(input): expected \(expected), got \(actual)")
        }
    }

    @Test func providerModelDiscoveryCacheUpdatesAndIsolatesSuites() {
        let suiteA = "voxt.cache.a.\(UUID().uuidString)"
        let suiteB = "voxt.cache.b.\(UUID().uuidString)"
        let defaultsA = UserDefaults(suiteName: suiteA)!
        let defaultsB = UserDefaults(suiteName: suiteB)!
        defer {
            defaultsA.removePersistentDomain(forName: suiteA)
            defaultsB.removePersistentDomain(forName: suiteB)
        }

        let base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsA) == nil)
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsB) == nil)

        ProviderModelDiscovery.saveCachedModels(["qwen-plus", "qwen-max"], for: base, defaults: defaultsA)
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsA) == ["qwen-plus", "qwen-max"])
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsB) == nil, "In-memory cache must not leak across UserDefaults suites")

        ProviderModelDiscovery.saveCachedModels(["qwen-turbo"], for: base, defaults: defaultsA)
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsA) == ["qwen-turbo"])

        ProviderModelDiscovery.saveCachedModels(["deepseek-chat"], for: base, defaults: defaultsB)
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsB) == ["deepseek-chat"])
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaultsA) == ["qwen-turbo"])
    }

    @Test @MainActor func aliyun100ModelCatalogAndEnabledLookupStaysFast() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-perf-aliyun-\(UUID().uuidString)")
        let suite = "voxt.perf.aliyun.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let aliyunBase = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        let cached100: [String] = (0..<100).map { i in
            if i < 12 {
                return "qwen3-asr-flash-realtime-2026-02-\(String(format: "%02d", (i % 28) + 1))"
            } else if i % 3 == 0 {
                return "qwen-plus-2025-07-\(String(format: "%02d", (i % 28) + 1))"
            } else if i % 5 == 0 {
                return "qwen-turbo-202509\(String(format: "%02d", (i % 28) + 1))"
            } else {
                return "qwen-model-variant-\(i)"
            }
        }
        ProviderModelDiscovery.saveCachedModels(cached100, for: aliyunBase, defaults: defaults)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore([
                KeyAccount.speech("aliyun"): "sk-fake",
                KeyAccount.languageModel("aliyun"): "sk-fake",
            ]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        let account = ProviderAccount(
            id: "aliyun",
            providerID: "aliyun",
            label: "Aliyun",
            llmBaseURL: aliyunBase,
            speechEndpoint: "",
            supportsSpeech: true,
            supportsLanguage: true,
            enabledModels: [],
            customModelIDs: []
        )
        model.settings.providerAccounts = [account]

        // Simulate 20 layout/scroll frames checking enabled state for every model twice (entries + Toggle.get).
        let clock = ContinuousClock()
        let start = clock.now
        var enabledHits = 0
        for _ in 0..<20 {
            let speech = model.suggestedSpeechModels(for: account)
            let lang = model.suggestedLanguageModels(for: account)
            let all = Array(Set(speech + lang))
            for id in all {
                if model.isModelEnabled(id, on: account) {
                    enabledHits += 1
                }
            }
        }
        let elapsed = start.duration(to: clock.now)
        let elapsedMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
        print(String(format: "[ModelCatalogPerf] 20 iterations x ~100 Aliyun models = %.2f ms (enabledHits=%d)", elapsedMs, enabledHits))
        #expect(enabledHits > 0)
        #expect(elapsedMs < 50.0, "Catalog + enabled checks took \(String(format: "%.2f", elapsedMs)) ms (budget: < 50 ms)")
    }

    @Test func providerModelCatalogViewStructuralGuard() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let repoRoot = testFile
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
        let pickerURL = repoRoot.appendingPathComponent("Sources/VoxtUI/ModelPickerSheet.swift")
        let source = try String(contentsOf: pickerURL, encoding: .utf8)

        guard let startRange = source.range(of: "struct ProviderModelCatalogView: View {"),
              let endRange = source.range(of: "struct ActiveSpeechPickerSheet: View {") else {
            Issue.record("Could not locate ProviderModelCatalogView section in ModelPickerSheet.swift")
            return
        }
        let catalogSection = String(source[startRange.lowerBound..<endRange.lowerBound])

        #expect(!catalogSection.contains("model.isModelEnabled("), "ProviderModelCatalogView must use precomputed Set<String> instead of calling model.isModelEnabled per row")
        #expect(catalogSection.contains("List {"), "ProviderModelCatalogView must use lazy List instead of Form for large catalogs")
        #expect(!catalogSection.contains("Form {"), "ProviderModelCatalogView must not use Form for large catalogs")
        #expect(catalogSection.contains("ModelCatalogToggleRow"), "ProviderModelCatalogView must extract Equatable ModelCatalogToggleRow")
        #expect(!catalogSection.contains(".fixedSize(horizontal: false, vertical: true)"), "ProviderModelCatalogView rows must not use .fixedSize(horizontal: false, vertical: true) inside ForEach")
    }

    @Test @MainActor func openRouter250ModelCatalogAndEnabledLookupStaysFast() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-perf-or-\(UUID().uuidString)")
        let suite = "voxt.perf.or.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let base = "https://openrouter.ai/api/v1"
        let vendors = ["openai", "anthropic", "google", "meta-llama", "deepseek", "qwen", "mistralai"]
        // Simulate maxDiscoveredModels (100) + 150 custom entries = 250 models total.
        let cached100: [String] = (0..<100).map { i in
            "\(vendors[i % vendors.count])/model-\(i)-2025-09-\(String(format: "%02d", (i % 28) + 1))"
        }
        let custom150: [String] = (100..<250).map { i in
            "\(vendors[i % vendors.count])/custom-model-\(i)"
        }
        ProviderModelDiscovery.saveCachedModels(cached100, for: base, defaults: defaults)

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore([KeyAccount.languageModel("openrouter"): "sk-fake"]),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        let account = ProviderAccount(
            id: "openrouter",
            providerID: "openrouter",
            label: "Work",
            llmBaseURL: base,
            speechEndpoint: "",
            supportsSpeech: false,
            supportsLanguage: true,
            enabledModels: [],
            customModelIDs: custom150
        )
        model.settings.providerAccounts = [account]

        let clock = ContinuousClock()
        let start = clock.now
        var enabledHits = 0
        var totalCount = 0
        for _ in 0..<20 {
            let lang = model.suggestedLanguageModels(for: account)
            totalCount = model.enabledModelCount(for: account)
            for id in lang {
                if model.isModelEnabled(id, on: account) {
                    enabledHits += 1
                }
            }
        }
        let elapsed = start.duration(to: clock.now)
        let elapsedMs = Double(elapsed.components.seconds) * 1000.0 + Double(elapsed.components.attoseconds) / 1e15
        print(String(format: "[ModelCatalogPerf] OpenRouter 20 iterations x 250 models = %.2f ms (enabledHits=%d, count=%d)", elapsedMs, enabledHits, totalCount))
        #expect(enabledHits > 0)
        #expect(totalCount > 0)
        #expect(elapsedMs < 50.0, "250-model catalog took \(String(format: "%.2f", elapsedMs)) ms (budget: < 50 ms)")
    }

    @Test func modelPickerSheetsDropRowFixedSize() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let pickerURL = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI/ModelPickerSheet.swift")
        let source = try String(contentsOf: pickerURL, encoding: .utf8)
        #expect(
            !source.contains(".fixedSize(horizontal: false, vertical: true)"),
            "ModelPickerSheet rows must not use .fixedSize(horizontal: false, vertical: true) inside List/ForEach"
        )
    }

    @Test @MainActor func testConnectionNeverSilentlyWritesAndOnlyPromptsWhenUnsavedDraftSucceeds() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-deepseek-prompt-\(UUID().uuidString)")
        let suite = "voxt.deepseek.prompt.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: dir)
        }

        let keys = MemoryKeyStore([KeyAccount.languageModel("deepseek"): "sk-old-invalid"])
        let model = AppModel(
            core: FakeCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        let account = ProviderAccount(
            id: "deepseek",
            providerID: "deepseek",
            label: "Personal",
            supportsSpeech: false,
            supportsLanguage: true
        )
        model.settings.providerAccounts = [account]
        model.settings.languageModel = .init(preset: "deepseek", model: "deepseek-v4-pro")
        model.settings.savedLanguageModels = [SavedProviderProfile(id: "deepseek", model: "deepseek-v4-pro")]

        // 1. Failed test with changed draft: no prompt, Keychain untouched.
        let promptOnFail = ProviderAccountDetailView.shouldPromptToSaveAfterTest(
            testSucceeded: false,
            providersLocked: false,
            model: model,
            account: account,
            label: "Personal",
            apiKey: "sk-bad-typo",
            llmBaseURL: "",
            speechEndpoint: "",
            appID: "",
            supportsSpeech: false,
            supportsLanguage: true,
            isCustom: false,
            keyOptional: false
        )
        #expect(promptOnFail == false)
        #expect(keys.key(KeyAccount.languageModel("deepseek")) == "sk-old-invalid")

        // 2. Passing test with unchanged draft: no noisy alert, Keychain untouched.
        let promptWhenUnchanged = ProviderAccountDetailView.shouldPromptToSaveAfterTest(
            testSucceeded: true,
            providersLocked: false,
            model: model,
            account: account,
            label: "Personal",
            apiKey: "sk-old-invalid",
            llmBaseURL: "",
            speechEndpoint: "",
            appID: "",
            supportsSpeech: false,
            supportsLanguage: true,
            isCustom: false,
            keyOptional: false
        )
        #expect(promptWhenUnchanged == false)
        #expect(keys.key(KeyAccount.languageModel("deepseek")) == "sk-old-invalid")

        // 3. Passing test with changed draft: prompts user, and STILL does not silently write Keychain.
        let promptWhenChanged = ProviderAccountDetailView.shouldPromptToSaveAfterTest(
            testSucceeded: true,
            providersLocked: false,
            model: model,
            account: account,
            label: "Personal",
            apiKey: "sk-new-valid",
            llmBaseURL: "",
            speechEndpoint: "",
            appID: "",
            supportsSpeech: false,
            supportsLanguage: true,
            isCustom: false,
            keyOptional: false
        )
        #expect(promptWhenChanged == true)
        #expect(keys.key(KeyAccount.languageModel("deepseek")) == "sk-old-invalid")
        #expect(model.settings.languageModel.provider(keys: keys).key == "sk-old-invalid")

        // 4. Structural guard: silent auto-save helper must stay removed.
        let testFile = URL(fileURLWithPath: #filePath)
        let hubURL = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI/ProvidersHubView.swift")
        let source = try String(contentsOf: hubURL, encoding: .utf8)
        #expect(!source.contains("persistValidatedDraftIfNeeded"))
    }

    @Test func providersHubAPIKeyFieldHasRevealClearAndDisappearReset() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let hubURL = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI/ProvidersHubView.swift")
        let source = try String(contentsOf: hubURL, encoding: .utf8)

        guard let detailStart = source.range(of: "struct ProviderAccountDetailView: View {"),
              let addStart = source.range(of: "struct AddProviderAccountSheet: View {") else {
            Issue.record("Could not locate ProviderAccountDetailView or AddProviderAccountSheet")
            return
        }
        let detailSection = String(source[detailStart.lowerBound..<addStart.lowerBound])
        let addSection = String(source[addStart.lowerBound...])

        for (name, section) in [("ProviderAccountDetailView", detailSection), ("AddProviderAccountSheet", addSection)] {
            #expect(section.contains("@State private var showAPIKey = false"), "\(name) must hold showAPIKey state")
            #expect(section.contains("\"eye.slash\"") && section.contains("\"eye\""), "\(name) must provide eye reveal toggle")
            #expect(section.contains("\"xmark.circle.fill\""), "\(name) must provide one-tap clear button")
            #expect(section.contains(".onDisappear") && section.contains("showAPIKey = false"), "\(name) must reset showAPIKey on disappear")
        }
    }

    @Test func manageModelsSeparatesSpeechAndLanguageWithoutCrossProviderSuggestion() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let uiDir = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI")

        let settingsSource = try String(contentsOf: uiDir.appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        guard let localStart = settingsSource.range(of: "struct LocalANEModelsView: View {"),
              let localEnd = settingsSource.range(of: "private var qwen17BRow") else {
            Issue.record("Could not locate LocalANEModelsView in SettingsView.swift")
            return
        }
        let localSection = String(settingsSource[localStart.lowerBound..<localEnd.lowerBound])
        #expect(!localSection.contains("shouldCollapseLLM"))
        #expect(!localSection.contains("expandLocalLLM"))
        #expect(!localSection.contains("inactiveLLMSummary"))
        #expect(!localSection.contains("localModels.expandLLM"))
        #expect(!localSection.contains("Currently using cloud:"))
        #expect(localSection.contains("VoxtSectionHeader(L(\"Speech recognition (ASR)\"))"))
        #expect(localSection.contains("VoxtSectionHeader(L(\"Language cleanup (LLM)\"))"))

        let pickerSource = try String(contentsOf: uiDir.appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        guard let catStart = pickerSource.range(of: "struct ProviderModelCatalogView: View {"),
              let catEnd = pickerSource.range(of: "struct ActiveSpeechPickerSheet: View {") else {
            Issue.record("Could not locate ProviderModelCatalogView in ModelPickerSheet.swift")
            return
        }
        let catalogSection = String(pickerSource[catStart.lowerBound..<catEnd.lowerBound])
        #expect(catalogSection.contains("let speechEntries: [ModelEntry]"))
        #expect(catalogSection.contains("let languageEntries: [ModelEntry]"))
        #expect(catalogSection.contains("VoxtSectionHeader(L(\"Speech models\"))"))
        #expect(catalogSection.contains("VoxtSectionHeader(L(\"Language models\"))"))
    }
}
