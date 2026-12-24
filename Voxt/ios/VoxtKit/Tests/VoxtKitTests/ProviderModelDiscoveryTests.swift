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
}
