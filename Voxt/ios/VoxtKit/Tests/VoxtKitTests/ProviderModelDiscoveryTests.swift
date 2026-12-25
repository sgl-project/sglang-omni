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
}
