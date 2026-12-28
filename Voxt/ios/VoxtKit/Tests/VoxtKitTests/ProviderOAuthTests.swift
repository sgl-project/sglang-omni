import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

private final class SIWCMockURLProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var handler: ((URLRequest) throws -> (HTTPURLResponse, Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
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

private func makeSIWCMockSession() -> URLSession {
    let cfg = URLSessionConfiguration.ephemeral
    cfg.protocolClasses = [SIWCMockURLProtocol.self]
    return URLSession(configuration: cfg)
}

private func readRequestBody(_ request: URLRequest) -> Data {
    if let body = request.httpBody { return body }
    guard let stream = request.httpBodyStream else { return Data() }
    stream.open()
    defer { stream.close() }
    var data = Data()
    var buf = [UInt8](repeating: 0, count: 4096)
    while stream.hasBytesAvailable {
        let n = stream.read(&buf, maxLength: buf.count)
        if n > 0 { data.append(buf, count: n) } else { break }
    }
    return data
}

private final class FakeProviderOAuthCore: CoreService, @unchecked Sendable {
    var lastCodexStart: CodexAuthStartRequest?
    var lastCodexStatus: CodexAuthStatusRequest?
    var lastProviderExchange: ProviderAuthExchangeRequest?

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        ProcessResult(text: request.text, latencyMillis: 5)
    }
    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        SpeechResult(text: "ok")
    }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult {
        TestResult(latencyMillis: 12)
    }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
        TestResult(latencyMillis: 12)
    }
    func presets() async throws -> [Preset] {
        [
            Preset(id: "codex", name: "ChatGPT (OpenAI)", baseURL: "https://api.openai.com/v1", signIn: true, models: ["gpt-6.1-sol"], defaultModel: "gpt-6.1-sol"),
            Preset(id: "openrouter", name: "OpenRouter", baseURL: "https://openrouter.ai/api/v1", models: ["openai/gpt-4.1-mini"], defaultModel: "openai/gpt-4.1-mini"),
        ]
    }
    func speechPresets() async throws -> [SpeechPreset] {
        [
            SpeechPreset(id: "openrouter", name: "OpenRouter", endpoint: "https://openrouter.ai/api/v1/audio/transcriptions", models: ["qwen/qwen3-asr-1.7b"], defaultModel: "qwen/qwen3-asr-1.7b"),
        ]
    }
    func languages() async throws -> [Language] { [] }

    func codexAuthStart(_ request: CodexAuthStartRequest) async throws -> CodexAuthStartResult {
        lastCodexStart = request
        return CodexAuthStartResult(
            sessionID: "codex-test-1",
            authorizeURL: "https://auth.openai.com/api/accounts/authorize?client_id=oaiapp_test",
            redirectURI: "http://127.0.0.1:49152/auth/callback",
            state: "st-1",
            verifier: "ver-1",
            hostID: request.hostID,
            mode: "siwc"
        )
    }

    func codexAuthStatus(_ request: CodexAuthStatusRequest) async throws -> CodexAuthStatusResult {
        lastCodexStatus = request
        return CodexAuthStatusResult(
            signedIn: !request.item.isEmpty,
            email: "siwc@example.com",
            accountID: "acct-siwc",
            mode: "siwc",
            clientID: "oaiapp_existing_99",
            hostID: "urn:uuid:11111111-2222-4333-8444-555555555555"
        )
    }

    func providerAuthStart(_ request: ProviderAuthStartRequest) async throws -> ProviderAuthStartResult {
        ProviderAuthStartResult(
            sessionID: "or-test-1",
            provider: request.provider,
            authorizeURL: "https://openrouter.ai/auth?callback_url=http%3A%2F%2F127.0.0.1%3A49152%2Fauth%2Fcallback%2Fst-or-1",
            redirectURI: "http://127.0.0.1:49152/auth/callback/st-or-1",
            state: "st-or-1",
            verifier: "ver-or-1"
        )
    }

    func providerAuthExchange(_ request: ProviderAuthExchangeRequest) async throws -> ProviderAuthResult {
        lastProviderExchange = request
        return ProviderAuthResult(
            provider: "openrouter",
            credentialKind: "api_key",
            secret: "sk-or-v1-fake-001",
            userID: "user_or_1"
        )
    }
}

@Suite(.serialized)
struct ProviderOAuthTests {
    @Test func siwcRefreshUsesDynamicFieldsPreservesMetadataAndRewritesEndpoint() async throws {
        let session = makeSIWCMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "codex",
            model: "gpt-6.1-sol",
            wireAPI: "responses",
            endpoint: "https://api.openai.com/v1/responses",
            auth: LLMAuthPlan(
                kind: "oauth_refresh",
                oauth: LLMOAuthRefreshPlan(
                    tokenEndpoint: "https://auth.openai.com/api/accounts/oauth/token",
                    clientID: "",
                    contentType: "application/x-www-form-urlencoded",
                    refreshField: "r",
                    accountField: "a",
                    emailField: "e",
                    clientIDField: "cid",
                    tokenEndpointField: "tu",
                    resourceField: "res",
                    modeField: "m"
                )
            ),
            headers: [
                "User-Agent": "Voxt",
                "Accept": "text/event-stream, application/json",
            ],
            bareBody: true,
            streamRequired: true,
            skipPrewarm: true
        )

        let siwcDict: [String: Any] = [
            "v": 2,
            "m": "siwc",
            "r": "rt-siwc-1",
            "cid": "oaiapp_dyn_1",
            "hid": "urn:uuid:11111111-2222-4333-8444-555555555555",
            "res": "https://api.openai.com/v1",
            "tu": "https://siwc.example.test/api/accounts/oauth/token",
        ]
        let siwcBlob = try #require(OAuthRefreshTokenCache.encodeBase64URLJSON(siwcDict))

        var tokenURLHit = ""
        var tokenCT = ""
        var tokenForm = ""
        var inferenceURL = ""
        var inferenceHeaders: [String: String] = [:]
        var rotatedBlob = ""

        SIWCMockURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            if url.contains("/api/accounts/oauth/token") {
                tokenURLHit = url
                tokenCT = req.value(forHTTPHeaderField: "Content-Type") ?? ""
                tokenForm = String(data: readRequestBody(req), encoding: .utf8) ?? ""
                let payload = #"{"access_token":"at-siwc-1","refresh_token":"rt-siwc-2","expires_in":3600}"#
                let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
                return (resp, Data(payload.utf8))
            }
            inferenceURL = url
            inferenceHeaders = req.allHTTPHeaderFields ?? [:]
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!
            return (resp, Data(sse.utf8))
        }

        let out = try await executor.execute(
            plan: plan,
            secret: siwcBlob,
            system: "brief",
            user: "hello",
            onRotatedSecret: { rotatedBlob = $0 },
            session: session
        )
        #expect(out == "hi")
        #expect(tokenURLHit == "https://siwc.example.test/api/accounts/oauth/token")
        #expect(tokenCT.contains("application/x-www-form-urlencoded"))
        #expect(tokenForm.contains("client_id=oaiapp_dyn_1"))
        #expect(tokenForm.contains("refresh_token=rt-siwc-1"))
        #expect(tokenForm.contains("resource=https%3A%2F%2Fapi.openai.com%2Fv1"))
        #expect(inferenceURL == "https://api.openai.com/v1/responses")
        #expect(inferenceHeaders["Authorization"] == "Bearer at-siwc-1")
        #expect(inferenceHeaders["originator"] == nil)
        #expect(inferenceHeaders["ChatGPT-Account-ID"] == nil)
        #expect(inferenceHeaders["User-Agent"] == "Voxt")

        let rotated = try #require(OAuthRefreshTokenCache.decodeBase64URLJSON(rotatedBlob))
        #expect(rotated["r"] as? String == "rt-siwc-2")
        #expect(rotated["m"] as? String == "siwc")
        #expect(rotated["cid"] as? String == "oaiapp_dyn_1")
        #expect(rotated["hid"] as? String == "urn:uuid:11111111-2222-4333-8444-555555555555")
        #expect(rotated["res"] as? String == "https://api.openai.com/v1")
        #expect(rotated["tu"] as? String == "https://siwc.example.test/api/accounts/oauth/token")

        // Legacy non-SIWC blob without m:"siwc" / cid must be rejected as invalidOAuthSession.
        let legacyBlob = try #require(OAuthRefreshTokenCache.encodeBase64URLJSON(["r": "rt-old", "a": "acct-old", "e": "old@example.com"]))
        do {
            _ = try await executor.execute(plan: plan, secret: legacyBlob, system: "brief", user: "hi", session: session)
            Issue.record("Expected legacy non-SIWC blob to fail with invalidOAuthSession")
        } catch UniversalLLMError.invalidOAuthSession {
            // expected
        }
    }

    @MainActor
    @Test func appModelOpenRouterSignInAndStableHostID() async throws {
        let core = FakeProviderOAuthCore()
        let keys = MemoryKeyStore()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-proauth-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )

        // Stable device-local hostID for OpenAI SIWC.
        let hid1 = model.openAIHostID
        let hid2 = model.openAIHostID
        #expect(hid1.hasPrefix("urn:uuid:"))
        #expect(hid1 == hid2)

        // Existing codex account passes hostID + existingClientID on re-auth.
        let existing = ProviderAccount(id: "codex", providerID: "codex", supportsSpeech: false, supportsLanguage: true)
        model.settings.providerAccounts = [existing]
        _ = model.saveKey("existing-siwc-item", for: KeyAccount.languageModel("codex"))
        _ = try? await model.startOpenAISignIn(targetAccountID: "codex", label: "Work", forceFreshLogin: true)
        #expect(core.lastCodexStart?.hostID == hid1)
        #expect(core.lastCodexStart?.existingClientID == "oaiapp_existing_99")

        // OpenRouter callback saves sk-or-v1-fake-001 shared across Speech & Language.
        let savedKey = try await model.exchangeOpenRouterCallback("http://127.0.0.1:49152/auth/callback/st-or-1?code=or-code-1")
        #expect(savedKey == "sk-or-v1-fake-001")
        #expect(keys.key(KeyAccount.languageModel("openrouter")) == "sk-or-v1-fake-001")
        #expect(keys.key(KeyAccount.speech("openrouter")) == "sk-or-v1-fake-001")
        #expect(model.configuredProviderAccounts.contains(where: { $0.id == "openrouter" }))
    }

    @Test func oauthRefreshTokenCacheCoalescesConcurrentCallersAndUsesRotatedBlobOn401Retry() async throws {
        let session = makeSIWCMockSession()
        let cache = OAuthRefreshTokenCache()

        let oauthPlan = LLMOAuthRefreshPlan(
            tokenEndpoint: "https://oauth-singleflight.example.test/oauth/token",
            clientID: "cid_test",
            contentType: "application/x-www-form-urlencoded",
            refreshField: "r",
            accountField: "a",
            emailField: "e",
            clientIDField: "cid",
            tokenEndpointField: "tu",
            resourceField: "res",
            modeField: "m"
        )
        let plan = ResolvedLLMPlan(
            preset: "codex",
            model: "gpt-6.1-sol",
            wireAPI: "responses",
            endpoint: "https://api.openai.com/v1/responses",
            auth: LLMAuthPlan(kind: "oauth_refresh", oauth: oauthPlan),
            bareBody: true,
            streamRequired: true,
            skipPrewarm: true
        )

        let blobR1 = try #require(OAuthRefreshTokenCache.encodeBase64URLJSON([
            "v": 2,
            "m": "siwc",
            "r": "R1-single-use",
            "a": "acct-sf-1",
            "e": "sf@example.com",
            "cid": "cid_test",
            "tu": "https://oauth-singleflight.example.test/oauth/token",
        ]))

        final class SpyState: @unchecked Sendable {
            private let lock = NSLock()
            var refreshBodies: [String] = []
            var inferenceAttempts = 0
            var rotatedCallbacks: [String] = []

            func recordRefresh(_ body: String) -> Int {
                lock.withLock {
                    refreshBodies.append(body)
                    return refreshBodies.count
                }
            }
            func nextInferenceAttempt() -> Int {
                lock.withLock {
                    inferenceAttempts += 1
                    return inferenceAttempts
                }
            }
            func recordRotated(_ blob: String) {
                lock.withLock { rotatedCallbacks.append(blob) }
            }
            func snapshot() -> (refreshes: [String], rotated: [String]) {
                lock.withLock { (refreshBodies, rotatedCallbacks) }
            }
        }
        let spy = SpyState()

        SIWCMockURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            if url.contains("/oauth/token") {
                // Slow slightly so all 8 concurrent callers overlap inside actor reentrancy window.
                Thread.sleep(forTimeInterval: 0.04)
                let body = String(data: readRequestBody(req), encoding: .utf8) ?? ""
                let n = spy.recordRefresh(body)
                let payload: String
                if n == 1 {
                    payload = #"{"access_token":"at-1","refresh_token":"R2-rotated","expires_in":3600}"#
                } else {
                    payload = #"{"access_token":"at-2","refresh_token":"R3-rotated","expires_in":3600}"#
                }
                let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
                return (resp, Data(payload.utf8))
            }
            let attempt = spy.nextInferenceAttempt()
            if attempt == 1 {
                let resp = HTTPURLResponse(url: req.url!, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
                return (resp, Data(#"{"error":"token_expired"}"#.utf8))
            }
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"recovered\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!
            return (resp, Data(sse.utf8))
        }

        // 1. 8 concurrent callers on cold/expired R1 must execute EXACTLY ONE refresh HTTP POST.
        let tokens = try await withThrowingTaskGroup(of: String.self) { group in
            for _ in 0..<8 {
                group.addTask {
                    let cred = try await cache.resolve(
                        cacheKey: "codex|sf",
                        storedBlob: blobR1,
                        oauthPlan: oauthPlan,
                        forceRefresh: false,
                        session: session,
                        onRotatedSecret: { spy.recordRotated($0) }
                    )
                    return cred.accessToken
                }
            }
            var out: [String] = []
            for try await tok in group { out.append(tok) }
            return out
        }
        #expect(tokens == Array(repeating: "at-1", count: 8))
        let afterBurst = spy.snapshot()
        #expect(afterBurst.refreshes.count == 1)
        #expect(afterBurst.refreshes[0].contains("refresh_token=R1-single-use"))
        #expect(afterBurst.rotated.count == 1)

        // Late caller still holding stale R1 hits rotatedBlobs -> cache hit, 0 extra refresh HTTP calls.
        let lateCred = try await cache.resolve(
            cacheKey: "codex|sf",
            storedBlob: blobR1,
            oauthPlan: oauthPlan,
            forceRefresh: false,
            session: session,
            onRotatedSecret: nil
        )
        #expect(lateCred.accessToken == "at-1")
        #expect(spy.snapshot().refreshes.count == 1)

        // 2. HTTP 401 retry in UniversalLLMExecutor must pass rotated R2 (NEVER burned R1).
        let freshExecutor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let spy2 = SpyState()
        SIWCMockURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            if url.contains("/oauth/token") {
                let body = String(data: readRequestBody(req), encoding: .utf8) ?? ""
                let n = spy2.recordRefresh(body)
                let payload = (n == 1)
                    ? #"{"access_token":"at-stale","refresh_token":"R2-fresh","expires_in":3600}"#
                    : #"{"access_token":"at-good","refresh_token":"R3-fresh","expires_in":3600}"#
                let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
                return (resp, Data(payload.utf8))
            }
            let attempt = spy2.nextInferenceAttempt()
            if attempt == 1 {
                let resp = HTTPURLResponse(url: req.url!, statusCode: 401, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
                return (resp, Data(#"{"error":"unauthorized"}"#.utf8))
            }
            let auth = req.value(forHTTPHeaderField: "Authorization") ?? ""
            #expect(auth == "Bearer at-good")
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok-401-retry\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n"
            let resp = HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!
            return (resp, Data(sse.utf8))
        }

        let result = try await freshExecutor.execute(
            plan: plan,
            secret: blobR1,
            system: "sys",
            user: "hi",
            onRotatedSecret: { spy2.recordRotated($0) },
            session: session
        )
        #expect(result == "ok-401-retry")
        let snap2 = spy2.snapshot()
        #expect(snap2.refreshes.count == 2)
        #expect(snap2.refreshes[0].contains("refresh_token=R1-single-use"))
        #expect(snap2.refreshes[1].contains("refresh_token=R2-fresh"))
        #expect(!snap2.refreshes[1].contains("R1-single-use"))
    }

    @Test func keyStoreTreatsMCPOAuthAccountsAndOAuthPayloadsAsDeviceLocal() {
        #expect(KeychainStore.isDeviceLocalAccount("mcp.oauth.notion") == true)
        #expect(KeychainStore.isDeviceLocalAccount("MCP.OAUTH.LINEAR") == true)
        #expect(KeychainStore.isDeviceLocalAccount("mcp.notion") == false)

        let oauthPayload = #"{"oauth":{"accessToken":"at_1","refreshToken":"rt_1"}}"#
        let staticBearerPayload = #"{"token":"ntn_static_secret"}"#
        #expect(KeychainStore.isDeviceLocalAccount("mcp.notion", secret: oauthPayload) == true)
        #expect(KeychainStore.isDeviceLocalAccount("mcp.notion", secret: staticBearerPayload) == false)
    }
}
