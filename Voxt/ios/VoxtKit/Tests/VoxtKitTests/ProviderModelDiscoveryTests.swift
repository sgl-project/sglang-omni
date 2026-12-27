import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct ProviderModelDiscoveryTests {
    private final class MockModelsURLProtocol: URLProtocol {
        nonisolated(unsafe) static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            guard let handler = Self.handler else {
                client?.urlProtocol(self, didFailWithError: URLError(.unknown))
                return
            }
            do {
                let (resp, data) = try handler(request)
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: data)
                client?.urlProtocolDidFinishLoading(self)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
            }
        }

        override func stopLoading() {}
    }

    private func mockSession() -> URLSession {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [MockModelsURLProtocol.self]
        return URLSession(configuration: cfg)
    }

    @Test func modelsEndpointNormalizesBaseURLsAndRejectsInsecureRemoteHTTP() {
        #expect(ProviderModelDiscovery.modelsEndpointURL(from: "https://api.example.com")?.absoluteString == "https://api.example.com/v1/models")
        #expect(ProviderModelDiscovery.modelsEndpointURL(from: "https://api.example.com/v1/")?.absoluteString == "https://api.example.com/v1/models")
        #expect(ProviderModelDiscovery.modelsEndpointURL(from: "https://api.example.com/v1/chat/completions")?.absoluteString == "https://api.example.com/v1/models")
        #expect(ProviderModelDiscovery.modelsEndpointURL(from: "http://127.0.0.1:8080/v1")?.absoluteString == "http://127.0.0.1:8080/v1/models")
        #expect(ProviderModelDiscovery.modelsEndpointURL(from: "http://insecure.example.com/v1") == nil)
    }

    @Test func parsesModelsAndPicksSensibleDefaults() {
        let json = """
        {"data":[{"id":"text-embedding-3-small"},{"id":"gpt-4.1-mini"},{"id":"whisper-large-v3"},{"id":"gpt-4.1-mini"}]}
        """.data(using: .utf8)!
        let models = ProviderModelDiscovery.parseModelsResponse(json)
        #expect(models == ["text-embedding-3-small", "gpt-4.1-mini", "whisper-large-v3"])
        #expect(ProviderModelDiscovery.pickDefaultLanguageModel(from: models) == "gpt-4.1-mini")
        #expect(ProviderModelDiscovery.pickDefaultSpeechModel(from: models) == "whisper-large-v3")
    }

    @MainActor
    @Test func discoverModelsPopulatesCustomAccountAndSelectsDefaultLanguageModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-disc-\(UUID().uuidString)")
        let suite = "voxt.disc.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        let (created, err) = model.createCustomOpenAICompatibleAccount(
            label: "Acme Gateway",
            llmBaseURL: "https://gw.acme.example/v1",
            apiKey: "sk-test",
            supportsSpeech: false,
            supportsLanguage: true
        )
        #expect(err == nil)

        var capturedAuth: String?
        MockModelsURLProtocol.handler = { req in
            capturedAuth = req.value(forHTTPHeaderField: "Authorization")
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"text-embedding-3-small"},{"id":"acme-chat-1"}]}"#.data(using: .utf8)!
            return (resp, body)
        }

        let found = try await model.discoverModelsForCustomAccount(accountID: created.id, session: mockSession())
        #expect(capturedAuth == "Bearer sk-test")
        #expect(found == ["text-embedding-3-small", "acme-chat-1"])

        let updated = try #require(model.configuredProviderAccounts.first(where: { $0.id == created.id }))
        #expect(updated.customModelIDs.contains("acme-chat-1"))
        #expect(model.resolvedTestLanguageModelID(for: updated) == "acme-chat-1")
    }

    private final class FakeCustomOAuthCore: CoreService, @unchecked Sendable {
        func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 1) }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok") }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func presets() async throws -> [Preset] { [] }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }
        func mcpOAuthExchange(_ request: MCPOAuthExchangeRequest) async throws -> MCPOAuthTokenBundle {
            MCPOAuthTokenBundle(
                accessToken: "fake_mcp_token",
                refreshToken: "rt_1",
                tokenEndpoint: "https://oauth.acme.example/token",
                clientID: "cli_1"
            )
        }
    }

    @MainActor
    @Test func customOAuthCallbackStoresTokenAndDiscoversModels() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-coauth-\(UUID().uuidString)")
        let suite = "voxt.coauth.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let core = FakeCustomOAuthCore()
        let model = AppModel(
            core: core,
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        var capturedAuth: String?
        MockModelsURLProtocol.handler = { req in
            capturedAuth = req.value(forHTTPHeaderField: "Authorization")
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"oauth-model-pro"}]}"#.data(using: .utf8)!
            return (resp, body)
        }

        let res = try await model.completeCustomProviderOAuthManual(
            input: "http://127.0.0.1:9999/oauth/callback?code=abc&state=xyz",
            targetAccountID: nil,
            label: "OAuth Gateway",
            baseURL: "https://oauth.acme.example/v1",
            session: mockSession()
        )
        #expect(capturedAuth == "Bearer fake_mcp_token")
        #expect(model.accountKey(for: res.account) == "fake_mcp_token")
        #expect(res.discoveredModels == ["oauth-model-pro"])
        #expect(model.resolvedTestLanguageModelID(for: res.account) == "oauth-model-pro")
    }

    @Test func parsesGoogleModelsPrefixAndSkipsNonLanguageModels() {
        let json = """
        {"data":[
          {"id":"models/embedding-001"},
          {"id":"models/imagen-3.0-generate"},
          {"id":"models/veo-2.0"},
          {"id":"models/aqa"},
          {"id":"models/lyria-realtime"},
          {"id":"models/gemini-2.5-flash-native-audio"},
          {"id":"models/gemini-3.5-transcribe-live"},
          {"id":"models/gemini-3.5-flash-lite"},
          {"id":"models/gemini-3.6-flash"}
        ]}
        """.data(using: .utf8)!
        let models = ProviderModelDiscovery.parseModelsResponse(json)
        #expect(models.contains("gemini-3.5-flash-lite"))
        #expect(!models.contains(where: { $0.hasPrefix("models/") }))
        #expect(ProviderModelDiscovery.pickDefaultLanguageModel(from: models) == "gemini-3.5-flash-lite")
    }

    @Test func fetchModelsUsesAnthropicHeadersForAnthropicPreset() async throws {
        defer { MockModelsURLProtocol.handler = nil }
        var capturedAPIKey: String?
        var capturedVersion: String?
        var capturedAuth: String?
        MockModelsURLProtocol.handler = { req in
            capturedAPIKey = req.value(forHTTPHeaderField: "x-api-key")
            capturedVersion = req.value(forHTTPHeaderField: "anthropic-version")
            capturedAuth = req.value(forHTTPHeaderField: "Authorization")
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"claude-haiku-5-5"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        let models = try await ProviderModelDiscovery.fetchModels(
            baseURL: "https://api.anthropic.com/v1",
            bearerToken: "sk-ant-test",
            presetID: "anthropic",
            session: mockSession()
        )
        #expect(models == ["claude-haiku-5-5"])
        #expect(capturedAPIKey == "sk-ant-test")
        #expect(capturedVersion == "2023-06-01")
        #expect(capturedAuth == nil)
    }

    @Test func extractsSuggestedReplacementModelCleanly() {
        let raw = "This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements."
        #expect(ProviderModelDiscovery.extractSuggestedReplacementModel(from: raw) == "gemini-3.5-flash-lite")
        #expect(ProviderModelDiscovery.extractSuggestedReplacementModel(from: "Please use the API documentation for more details.") == nil)
        #expect(ProviderModelDiscovery.extractSuggestedReplacementModel(from: "Model not found.") == nil)
    }

    @Test func voxtErrorDisplayFormatsLLMErrorCodesCleanly() {
        let rawArrayError = #"llm.model_not_found detail="[{\n \"error\": {\n \"code\": 404,\n \"message\": \"This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite for the latest features and improvements. We recommend you to use the Interactions API (https://aistudio.google.com/docs/interactions).\"}}]" model="gemini-2.5-flash" provider="gemini" status="404""#
        let formatted = VoxtErrorDisplay.message(for: rawArrayError)
        #expect(!formatted.contains("{"))
        #expect(!formatted.contains("\\\""))
        #expect(!formatted.contains("detail="))
        #expect(formatted.contains("gemini-2.5-flash"))

        let cleanGoError = #"llm.model_not_found detail="This model models/gemini-2.5-flash is no longer available to new users." model="gemini-2.5-flash" provider="gemini" status="404""#
        let formattedClean = VoxtErrorDisplay.message(for: cleanGoError)
        #expect(!formattedClean.contains("detail="))
        #expect(formattedClean.contains("gemini-2.5-flash"))

        #expect(!VoxtErrorDisplay.message(for: #"llm.auth provider="gemini" status="401""#).contains("llm.auth"))
        let authWithDetail = VoxtErrorDisplay.message(for: #"llm.auth provider="deepseek" status="401" detail="Authentication Fails, Your api key is invalid""#)
        #expect(authWithDetail.contains("Authentication Fails, Your api key is invalid"))
        #expect(!authWithDetail.contains("llm.auth"))
        #expect(!authWithDetail.contains("detail="))
        let sessionAuth = SessionProblem.config(#"llm.auth provider="deepseek" status="401" detail="Authentication Fails""#).message
        #expect(sessionAuth.contains("Authentication Fails"))
        #expect(!sessionAuth.contains("llm.auth"))
        let coreConfigAuth = VoxtErrorDisplay.message(for: CoreError(code: CoreError.config, message: #"llm.auth provider="deepseek" status="401" detail="Invalid key""#))
        #expect(coreConfigAuth.contains("Invalid key"))
        #expect(!coreConfigAuth.contains("llm.auth"))
        #expect(!VoxtErrorDisplay.message(for: #"llm.rate_limited provider="openai" retry_after="5""#).contains("llm.rate_limited"))
        #expect(!VoxtErrorDisplay.message(for: #"llm.overloaded provider="anthropic""#).contains("llm.overloaded"))
        #expect(!VoxtErrorDisplay.message(for: #"llm.timeout provider="openai" seconds="20""#).contains("llm.timeout"))
        #expect(!VoxtErrorDisplay.message(for: #"llm.network provider="openai" detail="connection refused""#).contains("llm.network"))
        #expect(!VoxtErrorDisplay.message(for: #"llm.server provider="openai" status="500""#).contains("llm.server"))
        #expect(!VoxtErrorDisplay.message(for: "asr mistral: auth (status 401): invalid api key").contains("asr mistral:"))
        #expect(!VoxtErrorDisplay.message(for: "asr groq: quota (status 429): rate limit").contains("asr groq:"))
        #expect(!VoxtErrorDisplay.message(for: "asr soniox: timeout: timed out").contains("asr soniox:"))
        #expect(!VoxtErrorDisplay.message(for: "asr soniox: network: connection refused").contains("asr soniox:"))
        #expect(!VoxtErrorDisplay.message(for: "asr openai: server (status 500): internal").contains("asr openai:"))
        #expect(!VoxtErrorDisplay.message(for: "asr mistral: config (status 404): model not found").contains("asr mistral:"))
        #expect(ProviderModelDiscovery.isModelNotFoundError(CoreError(code: CoreError.speech, message: "asr mistral: config (status 404): not found")))

        let asrAddrMsg = VoxtErrorDisplay.message(for: CoreError(code: CoreError.config, message: "asr custom: config: API address is required"))
        #expect(asrAddrMsg == L("Enter a valid speech service address in Settings → Speech models."))
        #expect(!asrAddrMsg.contains("Language models") && !asrAddrMsg.contains("语言模型"))

        let asrModelMsg = VoxtErrorDisplay.message(for: CoreError(code: CoreError.config, message: "asr custom: config: model is required"))
        #expect(asrModelMsg.contains("Speech models") || asrModelMsg.contains("语音识别模型"))
        #expect(!asrModelMsg.contains("Language models") && !asrModelMsg.contains("语言模型"))

        let sessionAsrAddr = SessionProblem.config("asr custom: config: API address is required").message
        #expect(sessionAsrAddr == L("Enter a valid speech service address in Settings → Speech models."))
        #expect(!sessionAsrAddr.contains("Language models") && !sessionAsrAddr.contains("语言模型"))
    }

    @MainActor
    @Test func discoverModelsWorksForBuiltInPresetUsingPresetBaseURL() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-builtin-disc-\(UUID().uuidString)")
        let suite = "voxt.builtindisc.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let core = FallbackTestCore(
            presetList: [
                Preset(
                    id: "gemini",
                    name: "Google Gemini",
                    baseURL: "https://generativelanguage.googleapis.com/v1beta/openai",
                    models: ["gemini-3.5-flash-lite"],
                    defaultModel: "gemini-3.5-flash-lite"
                )
            ],
            failFor: { _ in nil }
        )
        let model = AppModel(
            core: core,
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        await model.loadCatalogues()
        let geminiEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "gemini" }))
        let (acct, err) = model.createProviderAccount(for: geminiEntry, apiKey: "g-key")
        #expect(err == nil)

        var requestedURL: String?
        MockModelsURLProtocol.handler = { req in
            requestedURL = req.url?.absoluteString
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"models/gemini-3.5-flash-lite"},{"id":"models/gemini-3.6-flash"}]}"#.data(using: .utf8)!
            return (resp, body)
        }

        let found = try await model.discoverModelsForAccount(accountID: acct.id, session: mockSession())
        #expect(requestedURL == "https://generativelanguage.googleapis.com/v1beta/openai/models")
        #expect(found == ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
        let updated = try #require(model.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        #expect(updated.customModelIDs.contains("gemini-3.6-flash"))
    }

    private final class FallbackTestCore: CoreService, @unchecked Sendable {
        var testedModels: [String] = []
        var presetList: [Preset]
        var failFor: (String) -> Error?
        init(presetList: [Preset] = [], failFor: @escaping (String) -> Error?) {
            self.presetList = presetList
            self.failFor = failFor
        }
        func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 1) }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok") }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            let m = provider.model ?? ""
            testedModels.append(m)
            if let err = failFor(m) { throw err }
            return TestResult(latencyMillis: 42)
        }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func presets() async throws -> [Preset] { presetList }
        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }
    }

    @MainActor
    @Test func testLanguageProviderAutoRecoversViaHintAndLiveModelsAndDoesNotLoop() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-fallback-\(UUID().uuidString)")
        let suite = "voxt.fallback.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let geminiPreset = Preset(id: "gemini", name: "Google Gemini", baseURL: "https://generativelanguage.googleapis.com/v1beta/openai", models: ["gemini-2.5-flash"], defaultModel: "gemini-2.5-flash")

        // Case 1: Vendor error suggests replacement model
        let hintCore = FallbackTestCore(presetList: [geminiPreset]) { m in
            if m == "gemini-2.5-flash" {
                return CoreError(
                    code: CoreError.languageModel,
                    message: #"llm.model_not_found detail="This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite." model="gemini-2.5-flash" provider="gemini" status="404""#
                )
            }
            return nil
        }
        let m1 = AppModel(core: hintCore, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await m1.loadCatalogues()
        m1.settings.languageModel = .init(preset: "gemini", model: "gemini-2.5-flash")

        let res1 = try await m1.testLanguageProviderWithModelFallback(
            preset: "gemini",
            baseURL: nil,
            model: "gemini-2.5-flash",
            key: "g-key",
            allowAutoSwitch: true,
            session: mockSession()
        )
        #expect(res1.switchedModel == "gemini-3.5-flash-lite")
        #expect(res1.result.latencyMillis == 42)
        #expect(m1.settings.languageModel.model == "gemini-3.5-flash-lite")
        #expect(hintCore.testedModels == ["gemini-2.5-flash", "gemini-3.5-flash-lite"])

        // Case 2: No replacement hint -> fetches GET /models, picks new model, retries once
        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"models/gemini-2.5-flash"},{"id":"models/gemini-3.6-flash"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        let discCore = FallbackTestCore(presetList: [geminiPreset]) { m in
            if m == "gemini-2.5-flash" {
                return CoreError(code: CoreError.languageModel, message: #"llm.model_not_found model="gemini-2.5-flash" provider="gemini" status="404""#)
            }
            return nil
        }
        let m2 = AppModel(core: discCore, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await m2.loadCatalogues()
        m2.settings.languageModel = .init(preset: "gemini", model: "gemini-2.5-flash")

        let res2 = try await m2.testLanguageProviderWithModelFallback(
            preset: "gemini",
            baseURL: nil,
            model: "gemini-2.5-flash",
            key: "g-key",
            allowAutoSwitch: true,
            session: mockSession()
        )
        #expect(res2.switchedModel == "gemini-3.6-flash")
        #expect(m2.settings.languageModel.model == "gemini-3.6-flash")
        #expect(discCore.testedModels == ["gemini-2.5-flash", "gemini-3.6-flash"])

        // Case 3: Auth 401 must NOT retry
        let authCore = FallbackTestCore { _ in
            CoreError(code: CoreError.languageModel, message: #"llm.auth provider="gemini" status="401""#)
        }
        let m3 = AppModel(core: authCore, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await #expect(throws: CoreError.self) {
            _ = try await m3.testLanguageProviderWithModelFallback(
                preset: "gemini",
                baseURL: nil,
                model: "gemini-3.5-flash-lite",
                key: "bad-key",
                session: mockSession()
            )
        }
        #expect(authCore.testedModels == ["gemini-3.5-flash-lite"])
    }

    @MainActor
    @Test func persistentCacheServesFreshWithoutNetworkIgnoresEmptyAndSurvivesOffline() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-cache-\(UUID().uuidString)")
        let suite = "voxt.cache.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let base = "https://generativelanguage.googleapis.com/v1beta/openai"
        let t0 = Date()

        // Save valid cache; empty save must NOT wipe it.
        ProviderModelDiscovery.saveCachedModels(["gemini-3.5-flash-lite", "gemini-3.6-flash"], for: base, now: t0, defaults: defaults)
        ProviderModelDiscovery.saveCachedModels([], for: base, now: t0.addingTimeInterval(10), defaults: defaults)
        #expect(ProviderModelDiscovery.cachedModels(for: base, defaults: defaults) == ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
        #expect(ProviderModelDiscovery.isCacheFresh(for: base, now: t0.addingTimeInterval(3600), defaults: defaults))
        #expect(!ProviderModelDiscovery.isCacheFresh(for: base, now: t0.addingTimeInterval(ProviderModelDiscovery.defaultCacheTTL + 1), defaults: defaults))

        let core = FallbackTestCore(
            presetList: [Preset(id: "gemini", name: "Google Gemini", baseURL: base, models: ["gemini-3.5-flash-lite"], defaultModel: "gemini-3.5-flash-lite")],
            failFor: { _ in nil }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()
        let entry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "gemini" }))
        let (acct, _) = model.createProviderAccount(for: entry, apiKey: "g-key")

        // Fresh cache: forceRefresh=false must make ZERO network requests.
        var networkCalls = 0
        MockModelsURLProtocol.handler = { _ in
            networkCalls += 1
            throw URLError(.notConnectedToInternet)
        }
        let fresh = try await model.discoverModelsForAccount(accountID: acct.id, forceRefresh: false, session: mockSession())
        #expect(networkCalls == 0)
        #expect(fresh == ["gemini-3.5-flash-lite", "gemini-3.6-flash"])

        // Stale cache + offline: falls back to stale cache without wiping.
        ProviderModelDiscovery.saveCachedModels(
            ["gemini-3.5-flash-lite", "gemini-3.6-flash"],
            for: base,
            now: Date().addingTimeInterval(-(ProviderModelDiscovery.defaultCacheTTL + 60)),
            defaults: defaults
        )
        let offlineFallback = try await model.discoverModelsForAccount(accountID: acct.id, forceRefresh: false, session: mockSession())
        #expect(networkCalls == 1)
        #expect(offlineFallback == ["gemini-3.5-flash-lite", "gemini-3.6-flash"])
    }

    private final class SpeechFallbackTestCore: CoreService, @unchecked Sendable {
        var testedSpeechModels: [String] = []
        var presetList: [Preset]
        var speechPresetList: [SpeechPreset]
        var failSpeechFor: (String) -> Error?
        init(
            presetList: [Preset] = [],
            speechPresetList: [SpeechPreset] = [],
            failSpeechFor: @escaping (String) -> Error? = { _ in nil }
        ) {
            self.presetList = presetList
            self.speechPresetList = speechPresetList
            self.failSpeechFor = failSpeechFor
        }
        func process(_ request: ProcessRequest) async throws -> ProcessResult { ProcessResult(text: request.text, latencyMillis: 1) }
        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "ok") }
        func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 10) }
        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            let m = provider.model ?? ""
            testedSpeechModels.append(m)
            if let err = failSpeechFor(m) { throw err }
            return TestResult(latencyMillis: 33)
        }
        func presets() async throws -> [Preset] { presetList }
        func speechPresets() async throws -> [SpeechPreset] { speechPresetList }
        func languages() async throws -> [Language] { [] }
    }

    @MainActor
    @Test func dualCapabilitySeparatesSpeechAndLanguageModelsAndSonioxDiscoversViaRestEndpoint() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-asr-disc-\(UUID().uuidString)")
        let suite = "voxt.asrdisc.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let core = SpeechFallbackTestCore(
            presetList: [
                Preset(id: "openai", name: "OpenAI", baseURL: "https://api.openai.com/v1", models: ["gpt-5.4-mini"], defaultModel: "gpt-5.4-mini"),
                Preset(id: "mistral", name: "Mistral", baseURL: "https://api.mistral.ai/v1", models: ["mistral-small-latest"], defaultModel: "mistral-small-latest"),
            ],
            speechPresetList: [
                SpeechPreset(id: "openai", name: "OpenAI Transcribe", endpoint: "https://api.openai.com/v1/audio/transcriptions", models: ["gpt-4o-mini-transcribe"], defaultModel: "gpt-4o-mini-transcribe"),
                SpeechPreset(id: "mistral", name: "Mistral", endpoint: "https://api.mistral.ai/v1/audio/transcriptions", models: ["voxtral-mini-transcribe-3-0"], defaultModel: "voxtral-mini-transcribe-3-0"),
                SpeechPreset(id: "soniox", name: "Soniox", transport: "ws_soniox", endpoint: "wss://stt-rt.soniox.com/transcribe-websocket", restEndpoint: "https://api.soniox.com/v1", models: ["stt-rt-v6"], defaultModel: "stt-rt-v6"),
            ],
            failSpeechFor: { modelID in
                if modelID == "voxtral-mini-latest" {
                    return CoreError(code: CoreError.speech, message: "asr mistral: config (status 404): model does not exist")
                }
                return nil
            }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()

        // Dual-capability separation (OpenAI)
        let oaEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "openai" }))
        let (oaAcct, _) = model.createProviderAccount(for: oaEntry, apiKey: "sk-oa")
        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"gpt-5.4-mini"},{"id":"gpt-4o-mini-transcribe"},{"id":"whisper-1"},{"id":"voxtral-mini-transcribe-3-0"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        _ = try await model.discoverModelsForAccount(accountID: oaAcct.id, session: mockSession())
        let updatedOA = try #require(model.configuredProviderAccounts.first(where: { $0.id == oaAcct.id }))
        let langModels = model.suggestedLanguageModels(for: updatedOA)
        let speechModels = model.suggestedSpeechModels(for: updatedOA)
        #expect(langModels.contains("gpt-5.4-mini"))
        #expect(!langModels.contains("whisper-1"))
        #expect(!langModels.contains("voxtral-mini-transcribe-3-0"))
        #expect(speechModels.contains("whisper-1"))
        #expect(speechModels.contains("gpt-4o-mini-transcribe"))
        #expect(!speechModels.contains("gpt-5.4-mini"))

        // Speech-only discovery via restEndpoint (Soniox)
        let sxEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "soniox" }))
        let (sxAcct, _) = model.createProviderAccount(for: sxEntry, apiKey: "sx-key")
        var sxURL: String?
        MockModelsURLProtocol.handler = { req in
            sxURL = req.url?.absoluteString
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"stt-rt-v6"},{"id":"stt-rt-v4"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        let sxFound = try await model.discoverModelsForAccount(accountID: sxAcct.id, session: mockSession())
        #expect(sxURL == "https://api.soniox.com/v1/models")
        #expect(sxFound == ["stt-rt-v6", "stt-rt-v4"])

        // Speech model_not_found fallback (Mistral)
        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"mistral-small-latest"},{"id":"voxtral-mini-latest"},{"id":"voxtral-mini-transcribe-3-0"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        model.settings.speech.preset = "mistral"
        model.settings.speech.model = "voxtral-mini-latest"
        let fb = try await model.testSpeechProviderWithModelFallback(
            preset: "mistral",
            endpoint: nil,
            model: "voxtral-mini-latest",
            key: "m-key",
            appID: nil,
            allowAutoSwitch: true,
            session: mockSession()
        )
        #expect(fb.switchedModel == "voxtral-mini-transcribe-3-0")
        #expect(fb.result.latencyMillis == 33)
        #expect(model.settings.speech.model == "voxtral-mini-transcribe-3-0")
        #expect(core.testedSpeechModels == ["voxtral-mini-latest", "voxtral-mini-transcribe-3-0"])
    }

    @MainActor
    @Test func liveDiscoveryReplacesStaleBuiltInPresetsAndAlignsCounts() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ssot-ds-\(UUID().uuidString)")
        let suite = "voxt.ssot.ds.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let core = SpeechFallbackTestCore(
            presetList: [
                Preset(
                    id: "deepseek",
                    name: "DeepSeek",
                    baseURL: "https://api.deepseek.com/v1",
                    models: ["deepseek-flash", "deepseek-v4-pro", "deepseek-chat"],
                    defaultModel: "deepseek-flash"
                ),
            ],
            speechPresetList: [],
            failSpeechFor: { _ in nil }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()

        let dsEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "deepseek" }))
        var (dsAcct, _) = model.createProviderAccount(for: dsEntry, apiKey: "sk-ds")
        dsAcct.enabledModels = ["deepseek-flash", "deepseek-v4-pro", "deepseek-chat"]
        dsAcct.customModelIDs = ["deepseek-flash", "my-custom-deepseek"]
        _ = model.saveProviderAccount(dsAcct)
        model.settings.languageModel = .init(preset: "deepseek", model: "deepseek-flash")
        model.settings.upsertSavedLanguageModel(SavedProviderProfile(id: "deepseek", preset: "deepseek", model: "deepseek-flash"), activate: true)

        // Before live discovery, offline fallback exposes the 3 built-in preset models.
        #expect(Set(model.suggestedLanguageModels(for: dsAcct)).isSuperset(of: ["deepseek-flash", "deepseek-v4-pro", "deepseek-chat"]))

        // Once /v1/models returns the real live list, stale presets vanish and counts align.
        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"{"data":[{"id":"deepseek-chat"},{"id":"deepseek-reasoner"}]}"#.data(using: .utf8)!
            return (resp, body)
        }
        let found = try await model.discoverModelsForAccount(accountID: dsAcct.id, session: mockSession())
        #expect(found == ["deepseek-chat", "deepseek-reasoner"])

        let updated = try #require(model.configuredProviderAccounts.first(where: { $0.id == dsAcct.id }))
        let langModels = model.suggestedLanguageModels(for: updated)
        #expect(!langModels.contains("deepseek-flash"))
        #expect(!langModels.contains("deepseek-v4-pro"))
        #expect(langModels.contains("deepseek-chat"))
        #expect(langModels.contains("deepseek-reasoner"))
        #expect(langModels.contains("my-custom-deepseek"))
        #expect(model.settings.languageModel.model == "deepseek-flash")
        #expect(model.settings.savedLanguageModels.first(where: { $0.id == "deepseek" })?.model == "deepseek-flash")

        // When no manual custom model exists, total matches the live API count (2);
        // curated enabledModels keeps surviving live choice (1), while empty enabledModels enables both (2).
        var clean = updated
        clean.customModelIDs = clean.customModelIDs.filter { $0 != "my-custom-deepseek" }
        _ = model.saveProviderAccount(clean)
        #expect(model.totalCatalogModelCount(for: clean) == 2)
        #expect(model.enabledModelCount(for: clean) == 1)
        clean.enabledModels = []
        _ = model.saveProviderAccount(clean)
        #expect(model.totalCatalogModelCount(for: clean) == 2)
        #expect(model.enabledModelCount(for: clean) == 2)
    }

    @MainActor
    @Test func dashScopeNativeModelsEndpointParsesOutputModelsAndPreservesASR() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ds-native-\(UUID().uuidString)")
        let suite = "voxt.dsnative.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let nativeSample = #"{"output":{"total":3,"page_no":1,"page_size":100,"models":[{"model":"qwen-plus"},{"model":"fun-asr-realtime"},{"model":"qwen3-asr-flash-realtime"}]}}"#.data(using: .utf8)!
        #expect(ProviderModelDiscovery.parseModelsResponse(nativeSample) == ["qwen-plus", "fun-asr-realtime", "qwen3-asr-flash-realtime"])

        #expect(
            ProviderModelDiscovery.dashScopeNativeModelsEndpointURL(from: "https://dashscope.aliyuncs.com/compatible-mode/v1", pageNo: 1, pageSize: 100)?.absoluteString
                == "https://dashscope.aliyuncs.com/api/v1/models?page_no=1&page_size=100"
        )
        #expect(
            ProviderModelDiscovery.dashScopeNativeModelsEndpointURL(from: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", pageNo: 2, pageSize: 100)?.absoluteString
                == "https://dashscope-intl.aliyuncs.com/api/v1/models?page_no=2&page_size=100"
        )
        #expect(ProviderModelDiscovery.dashScopeNativeModelsEndpointURL(from: "https://api.deepseek.com/v1") == nil)

        MockModelsURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            if url.contains("/compatible-mode/v1/models") {
                let items = (0..<105).map { #"{"id":"qwen-llm-\#($0)"}"# }.joined(separator: ",")
                return (resp, #"{"data":[\#(items)]}"#.data(using: .utf8)!)
            }
            if url.contains("/api/v1/models") {
                let body = #"{"output":{"total":4,"page_no":1,"page_size":100,"models":[{"model":"fun-asr-realtime"},{"model":"qwen3-asr-flash-realtime"},{"model":"qwen-audio-3.1-realtime-flash"},{"model":"paraformer-v2"}]}}"#.data(using: .utf8)!
                return (resp, body)
            }
            return (HTTPURLResponse(url: req.url!, statusCode: 404, httpVersion: nil, headerFields: nil)!, Data())
        }

        let fetched = try await ProviderModelDiscovery.fetchModels(
            baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
            bearerToken: "sk-dash",
            presetID: "aliyun",
            session: mockSession()
        )
        #expect(fetched.contains("fun-asr-realtime"))
        #expect(fetched.contains("qwen3-asr-flash-realtime"))

        let core = SpeechFallbackTestCore(
            presetList: [
                Preset(id: "dashscope", name: "DashScope", baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1", models: ["qwen-plus"], defaultModel: "qwen-plus"),
            ],
            speechPresetList: [
                SpeechPreset(
                    id: "aliyun",
                    name: "Aliyun Bailian ASR",
                    transport: "ws_aliyun",
                    endpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
                    models: ["fun-asr-realtime", "qwen3-asr-flash-realtime", "paraformer-realtime-v2"],
                    defaultModel: "fun-asr-realtime"
                ),
                SpeechPreset(
                    id: "doubao",
                    name: "Doubao",
                    transport: "ws_doubao",
                    endpoint: "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async",
                    models: ["volc.seedasr.sauc.duration", "volc.bigasr.sauc.duration"],
                    defaultModel: "volc.seedasr.sauc.duration"
                ),
            ],
            failSpeechFor: { _ in nil }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()

        let aliyunEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "aliyun" }))
        let (aliyunAcct, _) = model.createProviderAccount(for: aliyunEntry, apiKey: "sk-dash")
        model.settings.speech.preset = "aliyun"
        model.settings.speech.model = "paraformer-realtime-v2"
        model.settings.upsertSavedSpeechService(SavedProviderProfile(id: "aliyun", preset: "aliyun", model: "paraformer-realtime-v2"), activate: true)

        _ = try await model.discoverModelsForAccount(accountID: aliyunAcct.id, session: mockSession())
        let updatedAliyun = try #require(model.configuredProviderAccounts.first(where: { $0.id == aliyunAcct.id }))
        let speechModels = model.suggestedSpeechModels(for: updatedAliyun)
        #expect(speechModels.contains("fun-asr-realtime"))
        #expect(speechModels.contains("qwen3-asr-flash-realtime"))
        #expect(!speechModels.contains("paraformer-realtime-v2"))
        #expect(!speechModels.contains("qwen-audio-3.1-realtime-flash"))
        #expect(!speechModels.contains("paraformer-v2"))
        #expect(model.settings.speech.model == "paraformer-realtime-v2")

        // Doubao has no /models endpoint, so it must still fall back to its preset resource IDs.
        let doubaoEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "volcengine" }))
        let (doubaoAcct, _) = model.createProviderAccount(for: doubaoEntry, apiKey: "sk-db")
        #expect(model.suggestedSpeechModels(for: doubaoAcct).contains("volc.seedasr.sauc.duration"))
    }

    @Test func parseModelsWithMetadataExtractsRealAPICapabilities() {
        // OpenRouter architecture.input_modalities / output_modalities
        let openRouterJSON = #"""
        {"data":[
          {"id":"google/gemini-2.5-flash","architecture":{"input_modalities":["text","audio"],"output_modalities":["text"]}},
          {"id":"openai/whisper-large","architecture":{"input_modalities":["audio"],"output_modalities":["text"]}},
          {"id":"anthropic/claude-sonnet-4","architecture":{"input_modalities":["text"],"output_modalities":["text"]}},
          {"id":"openai/text-embedding-3-small","architecture":{"input_modalities":["text"],"output_modalities":["embeddings"]}}
        ]}
        """#.data(using: .utf8)!
        let openRouterParsed = ProviderModelDiscovery.parseModelsWithMetadata(openRouterJSON)
        let orMap = Dictionary(uniqueKeysWithValues: openRouterParsed.map { ($0.id, $0.capability) })
        #expect(orMap["google/gemini-2.5-flash"] == .both)
        #expect(orMap["openai/whisper-large"] == .speech)
        #expect(orMap["anthropic/claude-sonnet-4"] == .language)
        #expect(orMap["openai/text-embedding-3-small"] == .other)

        // SiliconFlow / Together type / sub_type
        let sfJSON = #"""
        {"data":[
          {"id":"FunAudioLLM/SenseVoiceSmall","type":"audio","sub_type":"speech-to-text"},
          {"id":"deepseek-ai/DeepSeek-V3","type":"chat","sub_type":"chat"},
          {"id":"BAAI/bge-m3","type":"embedding","sub_type":"embedding"},
          {"id":"FunAudioLLM/CosyVoice2","type":"audio","sub_type":"text-to-speech"},
          {"id":"vendor/generic-audio","type":"audio"}
        ]}
        """#.data(using: .utf8)!
        let sfParsed = ProviderModelDiscovery.parseModelsWithMetadata(sfJSON)
        let sfMap = Dictionary(uniqueKeysWithValues: sfParsed.map { ($0.id, $0.capability) })
        #expect(sfMap["FunAudioLLM/SenseVoiceSmall"] == .speech)
        #expect(sfMap["deepseek-ai/DeepSeek-V3"] == .language)
        #expect(sfMap["BAAI/bge-m3"] == .other)
        #expect(sfMap["FunAudioLLM/CosyVoice2"] == .other)
        #expect(sfMap["vendor/generic-audio"] == .unclassified)

        // Gemini name + supportedGenerationMethods
        let geminiJSON = #"""
        {"models":[
          {"name":"models/gemini-2.5-flash","supportedGenerationMethods":["generateContent"]},
          {"name":"models/text-embedding-004","supportedGenerationMethods":["embedContent"]}
        ]}
        """#.data(using: .utf8)!
        let geminiParsed = ProviderModelDiscovery.parseModelsWithMetadata(geminiJSON)
        let gMap = Dictionary(uniqueKeysWithValues: geminiParsed.map { ($0.id, $0.capability) })
        #expect(gMap["gemini-2.5-flash"] == .language)
        #expect(gMap["text-embedding-004"] == .other)

        // Bare OpenAI / MOSS payload must stay .unclassified (never guess from ID strings)
        let bareJSON = #"""
        {"data":[
          {"id":"moss-transcribe-diarize-pro","object":"model","created":1,"owned_by":"moss"},
          {"id":"moss-speech","object":"model","created":1,"owned_by":"moss"}
        ]}
        """#.data(using: .utf8)!
        let bareParsed = ProviderModelDiscovery.parseModelsWithMetadata(bareJSON)
        #expect(bareParsed.count == 2)
        #expect(bareParsed.allSatisfy { $0.capability == .unclassified })

        // Backward-compatible decoding of legacy cache JSON without capabilities field
        let suite = "voxt.legacycache.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            ProviderModelDiscovery.clearInMemoryCache(for: defaults)
            defaults.removePersistentDomain(forName: suite)
        }
        let legacyCache = #"{"https://api.example.com/v1/models":{"models":["m-1","m-2"],"fetchedAt":0}}"#.data(using: .utf8)!
        defaults.set(legacyCache, forKey: "voxt.providerModelDiscoveryCache.v1")
        ProviderModelDiscovery.clearInMemoryCache(for: defaults)
        #expect(ProviderModelDiscovery.cachedModels(for: "https://api.example.com/v1", defaults: defaults) == ["m-1", "m-2"])
        #expect(ProviderModelDiscovery.cachedModelCapabilities(for: "https://api.example.com/v1", defaults: defaults).isEmpty)
    }

    @MainActor
    @Test func mossSpeechDiscoveryShowsAll18ModelsTransparentlyAndAllowsEnablingUnclassified() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-moss-18-\(UUID().uuidString)")
        let suite = "voxt.moss18.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            ProviderModelDiscovery.clearInMemoryCache(for: defaults)
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
            MockModelsURLProtocol.handler = nil
        }

        let core = SpeechFallbackTestCore(
            presetList: [
                Preset(id: "openai", name: "OpenAI", baseURL: "https://api.meta-test.example/v1", models: ["gpt-test"], defaultModel: "gpt-test"),
            ],
            speechPresetList: [
                SpeechPreset(
                    id: "moss",
                    name: "MOSS",
                    endpoint: "https://api.mosi.cn/v1/audio/transcriptions",
                    restEndpoint: "https://api.mosi.cn/v1",
                    models: ["moss-transcribe-diarize-pro"],
                    defaultModel: "moss-transcribe-diarize-pro"
                ),
            ],
            failSpeechFor: { _ in nil }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()

        let mossEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "moss" }))
        let (mossAcct, _) = model.createProviderAccount(for: mossEntry, apiKey: "sk-moss")

        let all18 = [
            "moss-transcribe-diarize-flash-2026-09-02",
            "moss-transcribe-diarize-pro",
            "moss-speech",
            "moss-speech-enhance",
            "moss-tts",
            "moss-tts-realtime",
            "moss-ttsd",
            "moss-voice-generator",
            "moss-tts-delay",
            "moss-tts-local",
            "moss-tts-nano",
            "kimi-k3",
            "kimi-k3-thinking",
            "nex-n2.6",
            "nex-n2.6-mini",
            "moss-vl-pro",
            "moss-vl-flash",
            "moss-image-prompt-enhancer-1.0",
        ]
        #expect(all18.count == 18)

        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let items = all18.map { #"{"id":"\#($0)","object":"model","created":1,"owned_by":"moss"}"# }.joined(separator: ",")
            return (resp, #"{"data":[\#(items)]}"#.data(using: .utf8)!)
        }

        let found = try await model.discoverModelsForAccount(accountID: mossAcct.id, session: mockSession())
        #expect(found.count == 18)

        let updated = try #require(model.configuredProviderAccounts.first(where: { $0.id == mossAcct.id }))
        let verifiedSpeech = model.suggestedSpeechModels(for: updated)
        #expect(verifiedSpeech.count == 2)
        #expect(verifiedSpeech.contains("moss-transcribe-diarize-pro"))
        #expect(verifiedSpeech.contains("moss-transcribe-diarize-flash-2026-09-02"))

        let unclassified = model.unclassifiedModels(for: updated)
        #expect(unclassified.count == 16)
        #expect(unclassified.contains("moss-speech"))
        #expect(unclassified.contains("kimi-k3"))

        #expect(model.totalCatalogModelCount(for: updated) == 2)
        #expect(model.totalVisibleCatalogModelCount(for: updated) == 18)
        #expect(model.enabledModelCount(for: updated) == 2)

        let summary = model.discoverySummaryMessage(for: updated, rawDiscoveredCount: 18)
        #expect(summary.contains("18"))
        #expect(summary.contains("2"))
        #expect(summary.contains("16"))

        model.setModelEnabled(true, modelID: "moss-speech", accountID: updated.id)
        let refreshed = try #require(model.configuredProviderAccounts.first(where: { $0.id == updated.id }))
        #expect(model.enabledSpeechModels(for: refreshed).contains("moss-speech"))
        #expect(model.enabledModelCount(for: refreshed) == 3)

        model.setModelEnabled(false, modelID: "moss-speech", accountID: refreshed.id)
        let afterOff = try #require(model.configuredProviderAccounts.first(where: { $0.id == refreshed.id }))
        #expect(!model.enabledSpeechModels(for: afterOff).contains("moss-speech"))
        #expect(model.enabledModelCount(for: afterOff) == 2)

        // Metadata-first beats string heuristics on a language-only provider
        let metaAcct = model.createCustomOpenAICompatibleAccount(
            label: "Meta Test",
            llmBaseURL: "https://api.meta-test.example/v1",
            speechEndpoint: "",
            apiKey: "sk-meta",
            supportsSpeech: false,
            supportsLanguage: true
        ).account
        MockModelsURLProtocol.handler = { req in
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!
            let body = #"""
            {"data":[
              {"id":"custom-audio-model","type":"chat","sub_type":"chat"},
              {"id":"plain-name-embed","type":"embedding"}
            ]}
            """#.data(using: .utf8)!
            return (resp, body)
        }
        _ = try await model.discoverModelsForAccount(accountID: metaAcct.id, session: mockSession())
        let metaUpdated = try #require(model.configuredProviderAccounts.first(where: { $0.id == metaAcct.id }))
        #expect(model.suggestedLanguageModels(for: metaUpdated).contains("custom-audio-model"))
        #expect(!model.suggestedLanguageModels(for: metaUpdated).contains("plain-name-embed"))
        #expect(model.unclassifiedModels(for: metaUpdated).contains("plain-name-embed"))
    }

    @MainActor
    @Test func disablingAllModelsKeepsEnabledCountZeroAcrossPersistence() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-zero-enabled-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let defaults = UserDefaults(suiteName: "voxt-zero-enabled-\(UUID().uuidString)")!

        let core = SpeechFallbackTestCore(
            presetList: [],
            speechPresetList: [
                SpeechPreset(
                    id: "moss",
                    name: "MOSS",
                    endpoint: "https://api.mosi.cn/v1/audio/transcriptions",
                    restEndpoint: "https://api.mosi.cn/v1",
                    models: ["moss-transcribe-diarize-pro", "moss-transcribe-diarize-flash-2026-09-02"],
                    defaultModel: "moss-transcribe-diarize-pro"
                ),
            ],
            failSpeechFor: { _ in nil }
        )
        let model = AppModel(core: core, keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, defaults: defaults, microphoneAllowed: { true })
        await model.loadCatalogues()

        let mossEntry = try #require(AIProviderCatalog.allEntries().first(where: { $0.id == "moss" }))
        let (mossAcct, _) = model.createProviderAccount(for: mossEntry, apiKey: "sk-moss")
        #expect(model.enabledModelCount(for: mossAcct) == 2)

        model.setModelEnabled(false, modelID: "moss-transcribe-diarize-pro", accountID: mossAcct.id)
        let afterOne = try #require(model.configuredProviderAccounts.first(where: { $0.id == mossAcct.id }))
        #expect(model.enabledModelCount(for: afterOne) == 1)

        model.setModelEnabled(false, modelID: "moss-transcribe-diarize-flash-2026-09-02", accountID: mossAcct.id)
        let afterZero = try #require(model.configuredProviderAccounts.first(where: { $0.id == mossAcct.id }))
        #expect(afterZero.enabledModels.isEmpty)
        #expect(afterZero.hasCuratedEnabledModels == true)
        #expect(model.enabledModelCount(for: afterZero) == 0)
        #expect(model.enabledModelIDSet(for: afterZero).isEmpty)
        #expect(model.resolvedAccountCatalog(for: afterZero).enabledCount == 0)

        // JSON round-trip preserves explicitly emptied catalog across relaunch.
        let encoded = try JSONEncoder().encode(afterZero)
        let decoded = try JSONDecoder().decode(ProviderAccount.self, from: encoded)
        #expect(decoded.enabledModels.isEmpty)
        #expect(decoded.hasCuratedEnabledModels == true)
        #expect(model.enabledModelCount(for: decoded) == 0)

        // Re-enabling one model brings enabled count back to 1.
        model.setModelEnabled(true, modelID: "moss-transcribe-diarize-pro", accountID: mossAcct.id)
        let afterOneAgain = try #require(model.configuredProviderAccounts.first(where: { $0.id == mossAcct.id }))
        #expect(model.enabledModelCount(for: afterOneAgain) == 1)

        // Legacy JSON lacking hasCuratedEnabledModels with empty enabledModels keeps starter defaults.
        let legacyJSON = #"{"id":"moss","providerID":"moss","supportsSpeech":true,"supportsLanguage":false,"enabledModels":[]}"#.data(using: .utf8)!
        let legacy = try JSONDecoder().decode(ProviderAccount.self, from: legacyJSON)
        #expect(legacy.hasCuratedEnabledModels == false)
        #expect(model.enabledModelCount(for: legacy) == 2)
    }

    @Test func parsesProviderDeclaredStreamingCapabilitiesInModelsMetadata() {
        let json = """
        {"data":[
          {"id":"moss-transcribe-diarize-pro","type":"audio","sub_type":"speech-to-text","capabilities":{"transcribe":true,"diarize":true,"http_stream":true,"realtime_ws":false}},
          {"id":"custom-realtime-asr","capabilities":{"transcribe":true,"http_stream":false,"realtime_ws":true}},
          {"id":"plain-asr","sub_type":"asr","supports_streaming":true},
          {"id":"bare-model"}
        ]}
        """.data(using: .utf8)!

        let parsed = ProviderModelDiscovery.parseModelsWithMetadata(json)
        let byID = Dictionary(uniqueKeysWithValues: parsed.map { ($0.id, $0) })

        #expect(byID["moss-transcribe-diarize-pro"]?.capability == .speech)
        #expect(byID["moss-transcribe-diarize-pro"]?.supportsHTTPStream == true)
        #expect(byID["moss-transcribe-diarize-pro"]?.supportsRealtimeWS == false)

        #expect(byID["custom-realtime-asr"]?.capability == .speech)
        #expect(byID["custom-realtime-asr"]?.supportsHTTPStream == false)
        #expect(byID["custom-realtime-asr"]?.supportsRealtimeWS == true)

        #expect(byID["plain-asr"]?.capability == .speech)
        #expect(byID["plain-asr"]?.supportsHTTPStream == true)
        #expect(byID["plain-asr"]?.supportsRealtimeWS == nil)

        #expect(byID["bare-model"]?.capability == .unclassified)
        #expect(byID["bare-model"]?.supportsHTTPStream == nil)
        #expect(byID["bare-model"]?.supportsRealtimeWS == nil)
    }
}
