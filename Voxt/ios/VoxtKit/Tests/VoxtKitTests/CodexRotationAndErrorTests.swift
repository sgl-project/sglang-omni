import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite struct CodexRotationAndErrorTests {
    private final class RotatingProcessCore: CoreService, @unchecked Sendable {
        private let lock = NSLock()
        private var nextIndex = 1
        var pollResult = MeetingSummaryPollResult(done: true)
        var rotatedKeysToEmit: [String] = []
        var processDelay: Duration?

        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            if let processDelay {
                try? await Task.sleep(for: processDelay)
            }
            let rotated: String? = lock.withLock {
                guard !rotatedKeysToEmit.isEmpty else { return nil }
                return rotatedKeysToEmit.removeFirst()
            }
            return ProcessResult(text: request.text, latencyMillis: 5, rotatedKey: rotated)
        }

        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "ok")
        }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func presets() async throws -> [Preset] {
            [Preset(id: "codex", name: "ChatGPT (OpenAI)", baseURL: "https://api.openai.com/v1", signIn: true, models: ["gpt-6.1-sol"], defaultModel: "gpt-6.1-sol")]
        }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }

        func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
            MeetingSummaryStartResult(jobID: "job-1")
        }

        func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
            pollResult
        }
    }

    @Test func speculativeCleanerPersistsRotatedKeyEvenWhenDiscarded() async {
        let core = RotatingProcessCore()
        core.rotatedKeysToEmit = ["rotated-spec-r2"]
        let captured = LockedKeys()
        let cleaner = SpeculativeCleaner(core: core) { key in
            captured.append(key)
        }
        cleaner.speculate(
            text: "This is a guess",
            request: ProcessRequest(
                task: "transcribe",
                text: "This is a guess",
                mainLanguage: "en",
                feature: CoreFeature(cleanup: true),
                provider: CoreProvider(preset: "codex", model: "gpt-6.1-sol", key: "r1")
            )
        )
        // Wait for background task to complete, then resolve with a DIFFERENT final string so the guess is discarded.
        try? await Task.sleep(for: .milliseconds(80))
        let reused = await cleaner.resolve(finalText: "Completely different final transcript")
        #expect(reused == nil)
        #expect(captured.all == ["rotated-spec-r2"])
    }

    @Test @MainActor func voiceSessionSlidingWindowPolisherPersistsRotatedKey() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-codex-rot-swp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = RotatingProcessCore()
        core.rotatedKeysToEmit = ["rotated-block-r2"]
        let keys = MemoryKeyStore([KeyAccount.languageModel("codex"): "initial-r1"])
        var settings = AppSettings()
        settings.languageModel = AppSettings.LanguageModel(preset: "codex", model: "gpt-6.1-sol")
        settings.transcribe.cleanup = true
        settings.speech.engine = .onDevice

        let longText = String(repeating: "This is a long dictation segment for testing token rotation. ", count: 10)
        #expect(longText.count > 450)

        let env = SessionEnvironment(
            core: core,
            recorder: FakeRecorder(),
            keys: keys,
            history: HistoryStore(directory: dir),
            speech: { _, _ in FakeSpeech(longText) },
            microphoneAllowed: { true },
            beginBackgroundTask: nil
        )
        let session = VoiceSession(environment: env, settings: { settings })
        await session.start()
        session.stop()
        for _ in 0..<80 where session.state != .done {
            try await Task.sleep(for: .milliseconds(25))
        }
        #expect(session.state == .done)
        #expect(keys.key(KeyAccount.languageModel("codex")) == "rotated-block-r2")
    }

    @Test @MainActor func appModelReprocessHistoryPersistsRotatedKey() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-codex-rot-reproc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = RotatingProcessCore()
        core.rotatedKeysToEmit = ["rotated-reproc-r2"]
        let keys = MemoryKeyStore([KeyAccount.languageModel("codex"): "initial-r1"])
        let suiteName = "voxt.test.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let model = AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.languageModel = AppSettings.LanguageModel(preset: "codex", model: "gpt-6.1-sol")
        model.settings.transcribe.cleanup = true

        let entry = HistoryEntry(feature: .transcribe, speech: "hello world", result: "hello world", seconds: 2)
        try model.historyStore.add(entry)
        _ = try await model.reprocessHistoryText(entry)
        #expect(keys.key(KeyAccount.languageModel("codex")) == "rotated-reproc-r2")
    }

    @Test func streamMeetingSummaryPreservesErrorCodeAndField() async {
        let core = RotatingProcessCore()
        core.pollResult = MeetingSummaryPollResult(
            seq: 1,
            done: true,
            error: "ChatGPT (Codex) sign-in expired",
            errorCode: CoreError.config,
            errorField: "sign_in"
        )
        let req = MeetingSummaryRequest(
            transcript: "Alice: hi",
            provider: CoreProvider(preset: "codex", model: "gpt-6.1-sol", key: "r1")
        )
        do {
            for try await _ in core.streamMeetingSummary(req) {}
            Issue.record("Expected CoreError to be thrown")
        } catch let err as CoreError {
            #expect(err.code == CoreError.config)
            #expect(err.field == "sign_in")
            #expect(err.message == "ChatGPT (Codex) sign-in expired")
        } catch {
            Issue.record("Expected CoreError, got \(error)")
        }
    }

    @Test func errorDisplayLocalizesSignInErrorsInEnglishAndChinese() {
        let prev = UILanguage.current
        defer { UILanguage.current = prev }

        let structured = CoreError(code: CoreError.config, message: "ChatGPT (Codex) sign-in expired", field: "sign_in")
        let rawCodex = CoreError(code: CoreError.languageModel, message: #"llm.sign_in provider="codex""#)
        let rawFuture = CoreError(code: CoreError.languageModel, message: #"llm.sign_in provider="claude""#)
        let futureExpired = CoreError(code: CoreError.config, message: "Claude sign-in expired", field: "sign_in")

        UILanguage.current = "en"
        let enStruct = VoxtErrorDisplay.message(for: structured)
        let enRawCodex = VoxtErrorDisplay.message(for: rawCodex)
        let enRawFuture = VoxtErrorDisplay.message(for: rawFuture)
        let enFutureExpired = VoxtErrorDisplay.message(for: futureExpired)
        #expect(enStruct == "Provider sign-in expired or missing. Sign in again in Settings → Providers.")
        #expect(enRawCodex == enStruct)
        #expect(enRawFuture == enStruct)
        #expect(enFutureExpired == enStruct)
        #expect(!enStruct.contains("llm.sign_in"))
        #expect(!enStruct.contains("ChatGPT"))
        #expect(!enStruct.contains("does not offer"))

        UILanguage.current = "zh-Hans"
        let zhStruct = VoxtErrorDisplay.message(for: structured)
        let zhRawFuture = VoxtErrorDisplay.message(for: rawFuture)
        #expect(zhStruct.contains("模型提供方"))
        #expect(zhStruct == zhRawFuture)
        #expect(!zhStruct.contains("llm.sign_in"))
        #expect(!zhStruct.contains("ChatGPT"))
        #expect(!zhStruct.contains("暂不支持"))
    }

    @Test func evalEveryLLMCallSitePersistsRotatedOAuthKey() throws {
        let iosRoot = Self.iosDirectoryURL()
        let scanRoots = [
            iosRoot.appendingPathComponent("VoxtKit/Sources"),
            iosRoot.appendingPathComponent("App"),
        ]
        let callMarkers = [
            "core.process(",
            "core.testProvider(",
            "core.summarizeMeeting(",
            "core.streamMeetingSummary(",
            "core.followUpMeeting(",
            "UniversalLLMExecutor.shared.execute(",
        ]
        let persistenceMarkers = [
            "rotatedKey",
            "persistRotatedLanguageModelKey",
            "onRotatedKey",
            "onRotatedSecret",
        ]

        var checkedSites = 0
        var violations: [String] = []
        let fm = FileManager.default
        for root in scanRoots {
            guard let enumerator = fm.enumerator(at: root, includingPropertiesForKeys: nil) else { continue }
            for case let fileURL as URL in enumerator where fileURL.pathExtension == "swift" {
                let rel = fileURL.path.replacingOccurrences(of: iosRoot.path + "/", with: "")
                if rel.contains("/Tests/") || rel.contains("UITests/") { continue }
                let text = try String(contentsOf: fileURL, encoding: .utf8)
                let lines = text.components(separatedBy: .newlines)
                for (idx, line) in lines.enumerated() {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    if trimmed.hasPrefix("//") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*") { continue }
                    guard callMarkers.contains(where: { line.contains($0) }) else { continue }
                    checkedSites += 1
                    let start = max(0, idx - 3)
                    let end = min(lines.count - 1, idx + 45)
                    let window = lines[start...end].joined(separator: "\n")
                    if !persistenceMarkers.contains(where: { window.contains($0) }) {
                        violations.append("\(rel):\(idx + 1): \(trimmed)")
                    }
                }
            }
        }
        #expect(checkedSites >= 10, "Expected to inspect >= 10 LLM call sites, found \(checkedSites)")
        #expect(violations.isEmpty, "LLM call sites missing rotatedKey persistence:\n\(violations.joined(separator: "\n"))")
    }

    @Test func evalDeviceLocalOAuthKeychainNeverCachedOrSynced() throws {
        let iosRoot = Self.iosDirectoryURL()
        let keyStoreText = try String(
            contentsOf: iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtKit/Settings/KeyStore.swift"),
            encoding: .utf8
        )
        #expect(keyStoreText.contains("if !deviceLocalOnly"))
        #expect(keyStoreText.contains("kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly"))

        let pipelineText = try String(
            contentsOf: iosRoot.appendingPathComponent("App/Keyboard/ExperimentalWebKit/KeyboardDirectPipeline.swift"),
            encoding: .utf8
        )
        #expect(pipelineText.contains("isDeviceLocalAccount"))
        #expect(pipelineText.contains("kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly"))
        #expect(pipelineText.contains("if !Self.isDeviceLocalAccount(config.llmKeyAccount)"))
    }

    @Test @MainActor func codexInPlaceReLoginPreservesSlotAndLabel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-codex-relogin-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suiteName = "voxt.relogin.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let keys = MemoryKeyStore([KeyAccount.languageModel("codex"): "old-expired-token"])
        let model = AppModel(
            core: RotatingProcessCore(),
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        let original = ProviderAccount(
            id: "codex",
            providerID: "codex",
            label: "Work",
            email: "work@example.com",
            accountUID: "acct-1",
            supportsSpeech: false,
            supportsLanguage: true,
            credentialRef: ProviderCredentialRef(credID: KeyAccount.languageModel("codex"), kind: "oauth_token", syncPolicy: .deviceLocal)
        )
        model.settings.providerAccounts = [original]
        model.codexNeedsReconnectAccountIDs.insert("codex")

        let fresh = CodexAuthResult(item: "fresh-token-v2", email: "work@example.com", accountID: "acct-1")
        _ = model.applyCodexAuthResult(fresh, targetAccountID: "codex", label: "Work")

        #expect(model.configuredCodexAccounts.count == 1)
        #expect(model.configuredCodexAccounts.first?.id == "codex")
        #expect(model.configuredCodexAccounts.first?.label == "Work")
        #expect(!model.codexNeedsReconnectAccountIDs.contains("codex"))
        #expect(keys.key(KeyAccount.languageModel("codex")) == "fresh-token-v2")
    }

    @Test func evalNoObsoleteSignInCopyOrRawSignInErrorsInUI() throws {
        let iosRoot = Self.iosDirectoryURL()
        let resourcesURL = iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtUI/Resources")
        let key = "Provider sign-in expired or missing. Sign in again in Settings → Providers."
        let locales = ["de", "en", "es", "fr", "hi", "ja", "ko", "ru", "zh-Hans", "zh-Hant"]
        for lang in locales {
            let fileURL = resourcesURL.appendingPathComponent("\(lang).lproj/Localizable.strings")
            let text = try String(contentsOf: fileURL, encoding: .utf8)
            #expect(!text.contains("This service needs a sign-in, which the iOS app does not offer yet."), "\(lang) still contains obsolete sign-in copy")
            #expect(!text.contains("暂不支持。请在“设置 → 语言模型”"), "\(lang) still contains obsolete zh sign-in copy")
            #expect(!text.contains("ChatGPT sign-in expired or missing."), "\(lang) still contains Codex-specific sign-in copy")
            #expect(text.contains("\"\(key)\" ="), "\(lang) missing updated provider-neutral sign-in expired key")
            if let line = text.components(separatedBy: .newlines).first(where: { $0.hasPrefix("\"\(key)\" =") }) {
                #expect(!line.contains("·"), "\(lang) sign-in string must not contain middle dot")
                #expect(!line.contains("llm.sign_in"), "\(lang) sign-in string must not contain raw code")
            }
        }

        // Enforce provider-agnostic helper naming across Go voxtcore.
        let voxtcoreURL = iosRoot.appendingPathComponent("voxtcore")
        if let files = try? FileManager.default.contentsOfDirectory(at: voxtcoreURL, includingPropertiesForKeys: nil) {
            for f in files where f.pathExtension == "go" {
                let goText = try String(contentsOf: f, encoding: .utf8)
                #expect(!goText.contains("isCodexSignedOut"), "\(f.lastPathComponent) must use isProviderSignedOut instead of isCodexSignedOut")
            }
        }

        let uiFiles = [
            "VoxtKit/Sources/VoxtUI/HistoryView.swift",
            "VoxtKit/Sources/VoxtUI/MeetingViews.swift",
            "VoxtKit/Sources/VoxtUI/ProvidersHubView.swift",
            "VoxtKit/Sources/VoxtUI/OnboardingView.swift",
        ]
        for rel in uiFiles {
            let content = try String(contentsOf: iosRoot.appendingPathComponent(rel), encoding: .utf8)
            #expect(content.contains("VoxtErrorDisplay.message(for:"), "\(rel) must route user-facing errors through VoxtErrorDisplay")
        }
    }

    private static func iosDirectoryURL() -> URL {
        // .../Voxt/ios/VoxtKit/Tests/VoxtKitTests/CodexRotationAndErrorTests.swift -> .../Voxt/ios
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
    }

    private final class LockedKeys: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [String] = []
        var all: [String] { lock.withLock { items } }
        func append(_ s: String) { lock.withLock { items.append(s) } }
    }
}
