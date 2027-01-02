import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit

private final class MockLLMURLProtocol: URLProtocol, @unchecked Sendable {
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

private func makeMockSession() -> URLSession {
    let cfg = URLSessionConfiguration.ephemeral
    cfg.protocolClasses = [MockLLMURLProtocol.self]
    return URLSession(configuration: cfg)
}

private func readBody(_ request: URLRequest) -> Data {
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

@Suite(.serialized)
struct UniversalLLMExecutorTests {
    @Test func goCoreResolvesAllLLMPlansAndRoundTripsConfig() async throws {
        let core = VoxtCore()
        let codex = try await core.resolveLLMPlan(LLMPlanRequest(preset: "codex"))
        #expect(codex.wireAPI == "responses")
        #expect(codex.endpoint == "https://api.openai.com/v1/responses")
        #expect(codex.auth.kind == "oauth_refresh")
        #expect(codex.auth.oauth?.contentType == "application/x-www-form-urlencoded")
        #expect(codex.auth.oauth?.accountHeader == nil)
        #expect(codex.headers?["originator"] == nil)
        #expect(codex.bareBody == true)
        #expect(codex.streamRequired == true)
        #expect(codex.skipPrewarm == true)

        let openai = try await core.resolveLLMPlan(LLMPlanRequest(preset: "openai", model: "gpt-4.1-mini"))
        #expect(openai.wireAPI == "chat_completions")
        #expect(openai.supportsPredictedOutputs == true)
        #expect(openai.maxTokensField == "max_completion_tokens")

        let deepseek = try await core.resolveLLMPlan(LLMPlanRequest(preset: "deepseek"))
        #expect(deepseek.extraBodyJSON?.contains("disabled") == true)

        let anthropicMsg = try await core.resolveLLMPlan(LLMPlanRequest(preset: "anthropic", api: "messages"))
        #expect(anthropicMsg.wireAPI == "anthropic_messages")
        #expect(anthropicMsg.auth.kind == "header")
        #expect(anthropicMsg.auth.headerName == "x-api-key")
        #expect(anthropicMsg.headers?["anthropic-version"] == "2023-06-01")

        // Backward-compatible ExperimentalKeyboardMicConfig round-trip
        let cfg = ExperimentalKeyboardMicConfig(enabled: true, llmPreset: "codex", llmPlan: codex)
        let encoded = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: encoded)
        #expect(decoded.llmPlan == codex)

        let legacy = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data("{}".utf8))
        #expect(legacy.llmPlan == nil)
    }

    @Test func responsesOAuthRefreshRotatesTokenAndRetries401Once() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "oauth-demo",
            model: "gpt-6-luna",
            wireAPI: "responses",
            endpoint: "https://example.test/backend/responses",
            auth: LLMAuthPlan(
                kind: "oauth_refresh",
                oauth: LLMOAuthRefreshPlan(
                    tokenEndpoint: "https://auth.example.test/oauth/token",
                    clientID: "client-123",
                    contentType: "application/json",
                    refreshField: "r",
                    accountField: "a",
                    emailField: "e",
                    accountHeader: "X-Account-ID"
                )
            ),
            headers: ["originator": "voxt_test"],
            bareBody: true,
            streamRequired: true
        )

        let initialBlob = OAuthRefreshTokenCache.encodeBase64URLJSON([
            "r": "rt_initial",
            "a": "acct_1",
            "e": "user@example.test",
        ])!

        final class StringRecorder: @unchecked Sendable {
            private let lock = NSLock()
            private var values: [String] = []
            func append(_ v: String) {
                lock.lock(); defer { lock.unlock() }
                values.append(v)
            }
            var snapshot: [String] {
                lock.lock(); defer { lock.unlock() }
                return values
            }
        }
        var tokenRefreshCount = 0
        var llmCallCount = 0
        let rotatedBlobs = StringRecorder()

        MockLLMURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            if url == "https://auth.example.test/oauth/token" {
                tokenRefreshCount += 1
                let payload = try JSONSerialization.jsonObject(with: readBody(req)) as? [String: String]
                #expect(payload?["grant_type"] == "refresh_token")
                #expect(payload?["client_id"] == "client-123")
                let access = tokenRefreshCount == 1 ? "at_stale_1" : "at_fresh_2"
                let nextRefresh = tokenRefreshCount == 1 ? "rt_rotated_1" : "rt_rotated_2"
                let respData = try JSONSerialization.data(withJSONObject: [
                    "access_token": access,
                    "refresh_token": nextRefresh,
                    "expires_in": 3600,
                ])
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, respData)
            }

            llmCallCount += 1
            #expect(req.value(forHTTPHeaderField: "originator") == "voxt_test")
            #expect(req.value(forHTTPHeaderField: "X-Account-ID") == "acct_1")
            let bodyObj = try JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]
            #expect(bodyObj?["store"] as? Bool == false)
            #expect(bodyObj?["stream"] as? Bool == true)
            #expect(bodyObj?["temperature"] == nil) // bareBody omits sampling fields

            if llmCallCount == 1 {
                #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer at_stale_1")
                return (HTTPURLResponse(url: req.url!, statusCode: 401, httpVersion: nil, headerFields: nil)!, Data("unauthorized".utf8))
            }

            #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer at_fresh_2")
            let sse = """
            event: response.output_text.delta
            data: {"type":"response.output_text.delta","delta":"<output>Hello "}

            event: response.output_text.delta
            data: {"type":"response.output_text.delta","delta":"world.</output>"}

            event: response.completed
            data: {"type":"response.completed","response":{"output":[{"content":[{"type":"output_text","text":"<output>Hello world.</output>"}]}]}}

            """
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }

        let output = try await executor.execute(
            plan: plan,
            secret: initialBlob,
            system: "Clean dictation.",
            user: "<input>hello world</input>",
            onRotatedSecret: { rotatedBlobs.append($0) },
            session: session
        )
        #expect(output == "<output>Hello world.</output>")
        #expect(tokenRefreshCount == 2)
        #expect(llmCallCount == 2)
        let recorded = rotatedBlobs.snapshot
        #expect(recorded.count == 2)
        let latestDecoded = OAuthRefreshTokenCache.decodeBase64URLJSON(recorded.last!)
        #expect(latestDecoded?["r"] as? String == "rt_rotated_2")
        #expect(latestDecoded?["a"] as? String == "acct_1")
    }

    @Test func chatCompletionsExtraBodyAndAnthropicMessagesWorkGenerically() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())

        // 1) Chat Completions with custom headers + extraBodyJSON
        let chatPlan = ResolvedLLMPlan(
            preset: "generic-chat",
            model: "demo-fast",
            wireAPI: "chat_completions",
            endpoint: "https://chat.example.test/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer"),
            headers: ["X-Title": "Voxt"],
            extraBodyJSON: #"{"thinking":{"type":"disabled"}}"#,
            maxTokensField: "max_tokens"
        )
        MockLLMURLProtocol.handler = { req in
            #expect(req.value(forHTTPHeaderField: "Authorization") == "Bearer sk-test")
            #expect(req.value(forHTTPHeaderField: "X-Title") == "Voxt")
            let body = try JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]
            let thinking = body?["thinking"] as? [String: String]
            #expect(thinking?["type"] == "disabled")
            let reply = Data(#"{"choices":[{"message":{"content":"<output>Clean chat</output>"}}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, reply)
        }
        let chatOut = try await executor.execute(plan: chatPlan, secret: "sk-test", system: "sys", user: "usr", session: session)
        #expect(chatOut == "<output>Clean chat</output>")

        // 2) Anthropic Messages API with custom header auth
        let msgPlan = ResolvedLLMPlan(
            preset: "generic-messages",
            model: "claude-test",
            wireAPI: "anthropic_messages",
            endpoint: "https://msg.example.test/v1/messages",
            auth: LLMAuthPlan(kind: "header", headerName: "x-api-key"),
            headers: ["anthropic-version": "2023-06-01"],
            extraBodyJSON: #"{"thinking":{"type":"disabled"}}"#
        )
        MockLLMURLProtocol.handler = { req in
            #expect(req.value(forHTTPHeaderField: "x-api-key") == "ant-key")
            #expect(req.value(forHTTPHeaderField: "anthropic-version") == "2023-06-01")
            #expect(req.value(forHTTPHeaderField: "Authorization") == nil)
            let reply = Data(#"{"content":[{"type":"text","text":"<output>Clean messages</output>"}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, reply)
        }
        let msgOut = try await executor.execute(plan: msgPlan, secret: "ant-key", system: "sys", user: "usr", session: session)
        #expect(msgOut == "<output>Clean messages</output>")
    }

    @Test func oauthRefreshCacheIsolatesMultipleAccountsOnSamePreset() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "codex",
            model: "gpt-5.4-mini",
            wireAPI: "responses",
            endpoint: "https://example.test/backend/responses",
            auth: LLMAuthPlan(
                kind: "oauth_refresh",
                oauth: LLMOAuthRefreshPlan(
                    tokenEndpoint: "https://auth.example.test/oauth/token",
                    clientID: "client-multi",
                    contentType: "application/json",
                    refreshField: "r",
                    accountField: "a",
                    emailField: "e",
                    accountHeader: "ChatGPT-Account-ID"
                )
            ),
            bareBody: true,
            streamRequired: true
        )
        let blob1 = OAuthRefreshTokenCache.encodeBase64URLJSON([
            "r": "rt_acct_1",
            "a": "acct_work",
            "e": "work@example.test",
        ])!
        let blob2 = OAuthRefreshTokenCache.encodeBase64URLJSON([
            "r": "rt_acct_2",
            "a": "acct_personal",
            "e": "personal@example.test",
        ])!

        var refreshedTokens: [String] = []
        var seenPairs: [(String?, String?)] = []

        MockLLMURLProtocol.handler = { req in
            let url = req.url!.absoluteString
            if url == "https://auth.example.test/oauth/token" {
                let payload = try JSONSerialization.jsonObject(with: readBody(req)) as? [String: String]
                let rt = payload?["refresh_token"] ?? ""
                refreshedTokens.append(rt)
                let at = rt == "rt_acct_1" ? "at_work" : "at_personal"
                let respData = try JSONSerialization.data(withJSONObject: [
                    "access_token": at,
                    "refresh_token": rt,
                    "expires_in": 3600,
                ])
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, respData)
            }
            seenPairs.append((req.value(forHTTPHeaderField: "Authorization"), req.value(forHTTPHeaderField: "ChatGPT-Account-ID")))
            let sse = """
            event: response.completed
            data: {"type":"response.completed","response":{"output":[{"content":[{"type":"output_text","text":"<output>ok</output>"}]}]}}

            """
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }

        _ = try await executor.execute(plan: plan, secret: blob1, system: "s", user: "u", session: session)
        _ = try await executor.execute(plan: plan, secret: blob2, system: "s", user: "u", session: session)
        // Re-running account 1 must hit account 1's cached token without refreshing or leaking account 2's token.
        _ = try await executor.execute(plan: plan, secret: blob1, system: "s", user: "u", session: session)

        #expect(refreshedTokens == ["rt_acct_1", "rt_acct_2"])
        #expect(seenPairs.count == 3)
        #expect(seenPairs[0].0 == "Bearer at_work" && seenPairs[0].1 == "acct_work")
        #expect(seenPairs[1].0 == "Bearer at_personal" && seenPairs[1].1 == "acct_personal")
        #expect(seenPairs[2].0 == "Bearer at_work" && seenPairs[2].1 == "acct_work")
    }

    @Test func defaultReasoningEffortMatchesModelFamily() {
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.4-mini") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.4") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.4-nano") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.1") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.2") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "openai/gpt-5.4-mini") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5") == "minimal")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5-mini") == "minimal")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5-nano") == "minimal")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "o1") == "low")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "o3-mini") == "low")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "o4-mini") == "low")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5-pro") == nil)
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.2-pro") == nil)
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-5.2-codex") == nil)
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-6-luna") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-6") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "opencode-go/gpt-6-luna") == "none")
        #expect(UniversalLLMExecutor.defaultReasoningEffort(for: "gpt-6-pro") == nil)
    }

    @Test func responsesBareBodyAndNonBareBodySetReasoningNoneAndRetryOn400() async throws {
        // 1. bareBody: true (Codex OAuth) with gpt-6-luna sends reasoning.effort = "none" and omits temperature/max_output_tokens.
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let barePlan = ResolvedLLMPlan(
            preset: "codex",
            model: "gpt-6-luna",
            wireAPI: "responses",
            endpoint: "https://example.test/backend/responses",
            auth: LLMAuthPlan(kind: "bearer"),
            bareBody: true
        )
        var captured: [[String: Any]] = []
        MockLLMURLProtocol.handler = { req in
            let body = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            captured.append(body)
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"OK\"}\n\ndata: [DONE]\n\n"
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }
        let bareOut = try await executor.execute(plan: barePlan, secret: "tok", system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(bareOut == "OK")
        #expect((captured[0]["reasoning"] as? [String: Any])?["effort"] as? String == "none")
        #expect(captured[0]["temperature"] == nil)
        #expect(captured[0]["max_output_tokens"] == nil)

        // 2. bareBody: false with gpt-5.4-mini sets reasoning.effort = "none" unless overridden in extraBodyJSON.
        captured.removeAll()
        let stdPlan = ResolvedLLMPlan(
            preset: "openai",
            model: "gpt-5.4-mini",
            wireAPI: "responses",
            endpoint: "https://example.test/v1/responses",
            auth: LLMAuthPlan(kind: "bearer"),
            bareBody: false
        )
        _ = try await executor.execute(plan: stdPlan, secret: "sk", system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect((captured[0]["reasoning"] as? [String: Any])?["effort"] as? String == "none")

        captured.removeAll()
        let overridePlan = ResolvedLLMPlan(
            preset: "openai",
            model: "gpt-5.4-mini",
            wireAPI: "responses",
            endpoint: "https://example.test/v1/responses",
            auth: LLMAuthPlan(kind: "bearer"),
            extraBodyJSON: #"{"reasoning":{"effort":"low"}}"#,
            bareBody: false
        )
        _ = try await executor.execute(plan: overridePlan, secret: "sk", system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect((captured[0]["reasoning"] as? [String: Any])?["effort"] as? String == "low")

        // 3. HTTP 400 rejecting reasoning.effort retries once without reasoning and succeeds.
        captured.removeAll()
        MockLLMURLProtocol.handler = { req in
            let body = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            captured.append(body)
            if captured.count == 1 {
                let err = #"{"error":{"message":"Unsupported parameter: 'reasoning.effort' is not supported for this model."}}"#
                return (HTTPURLResponse(url: req.url!, statusCode: 400, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(err.utf8))
            }
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Retried\"}\n\ndata: [DONE]\n\n"
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }
        let retriedOut = try await executor.execute(plan: barePlan, secret: "tok", system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(retriedOut == "Retried")
        #expect(captured.count == 2)
        #expect((captured[0]["reasoning"] as? [String: Any])?["effort"] as? String == "none")
        #expect(captured[1]["reasoning"] == nil)
    }

    @Test func reasoningEffort400RetriesOnceWithoutReasoningEffortAndSucceeds() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "openai",
            model: "gpt-5.4-mini",
            wireAPI: "chat_completions",
            endpoint: "https://api.openai.com/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer"),
            maxTokensField: "max_completion_tokens"
        )
        var capturedBodies: [[String: Any]] = []
        MockLLMURLProtocol.handler = { req in
            let body = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            capturedBodies.append(body)
            if capturedBodies.count == 1 {
                let errJSON = #"{"error":{"message":"Unsupported value: 'reasoning_effort' does not support 'minimal' with this model.","type":"invalid_request_error","param":"reasoning_effort"}}"#
                return (HTTPURLResponse(url: req.url!, statusCode: 400, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(errJSON.utf8))
            }
            let reply = Data(#"{"choices":[{"message":{"content":"<output>Recovered cleanly</output>"}}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, reply)
        }

        let output = try await executor.execute(plan: plan, secret: "sk-test", system: "sys", user: "usr", session: session)
        #expect(output == "<output>Recovered cleanly</output>")
        #expect(capturedBodies.count == 2)
        #expect(capturedBodies[0]["reasoning_effort"] as? String == "none")
        #expect(capturedBodies[1]["reasoning_effort"] == nil)
    }

    @Test func httpErrorExtractsFullCleanMessageFromPrettyPrintedJSON() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "openai",
            model: "demo-chat",
            wireAPI: "chat_completions",
            endpoint: "https://example.test/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer")
        )
        let fullMessage = "Unsupported value: 'reasoning_effort' does not support 'minimal' with this model. Please use 'none', 'low', 'medium', 'high', or omit the parameter entirely when calling this endpoint."
        let prettyJSON = """
        {
          "error": {
            "message": "\(fullMessage)",
            "type": "invalid_request_error",
            "param": "reasoning_effort",
            "code": "unsupported_value"
          }
        }
        """
        MockLLMURLProtocol.handler = { req in
            return (HTTPURLResponse(url: req.url!, statusCode: 400, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(prettyJSON.utf8))
        }

        do {
            _ = try await executor.execute(plan: plan, secret: "sk-test", system: "sys", user: "usr", session: session)
            Issue.record("Expected HTTP 400 error")
        } catch let err as UniversalLLMError {
            let text = err.localizedDescription
            #expect(text.contains(fullMessage))
            #expect(!text.contains("{\n"))
            #expect(!text.contains("\"error\""))
        }
    }

    @Test func extractHTTPErrorDetailParsesOpenAI401Cleanly() {
        let raw = """
        {
          "error": {
            "message": "You didn't provide an API key. You need to provide your API key in an Authorization header using Bearer auth (i.e. Authorization: Bearer YOUR_KEY).",
            "type": "invalid_request_error",
            "param": null,
            "code": null
          }
        }
        """
        let clean = UniversalLLMExecutor.extractHTTPErrorDetail(from: raw)
        #expect(clean == "You didn't provide an API key. You need to provide your API key in an Authorization header using Bearer auth (i.e. Authorization: Bearer YOUR_KEY).")
    }

    @Test func unknownWireAPIAndAuthKindFailExplicitly() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())

        let badWire = ResolvedLLMPlan(
            preset: "test",
            model: "m",
            wireAPI: "bogus_wire",
            endpoint: "https://example.test/v1/bogus",
            auth: LLMAuthPlan(kind: "bearer")
        )
        do {
            _ = try await executor.execute(plan: badWire, secret: "sk", system: "s", user: "u", session: session)
            Issue.record("Expected unsupportedWireAPI error")
        } catch let err as UniversalLLMError {
            guard case .unsupportedWireAPI(let got) = err else {
                Issue.record("Wrong error: \(err)")
                return
            }
            #expect(got == "bogus_wire")
        }

        let badAuth = ResolvedLLMPlan(
            preset: "test",
            model: "m",
            wireAPI: "chat_completions",
            endpoint: "https://example.test/v1/chat/completions",
            auth: LLMAuthPlan(kind: "magic_auth")
        )
        do {
            _ = try await executor.execute(plan: badAuth, secret: "sk", system: "s", user: "u", session: session)
            Issue.record("Expected unsupportedAuthKind error")
        } catch let err as UniversalLLMError {
            guard case .unsupportedAuthKind(let got) = err else {
                Issue.record("Wrong error: \(err)")
                return
            }
            #expect(got == "magic_auth")
        }
    }

    @Test func chatCompletionsOmitsHardcoded2048CapMatchingUpstreamGo() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let models = ["kimi-k3-2-flash", "gpt-4o-mini", "custom-chat", "gpt-5.4-mini"]
        for model in models {
            var capturedBody: [String: Any] = [:]
            let plan = ResolvedLLMPlan(
                preset: "custom",
                model: model,
                wireAPI: "chat_completions",
                endpoint: "https://example.test/v1/chat/completions",
                auth: LLMAuthPlan(kind: "bearer")
            )
            MockLLMURLProtocol.handler = { req in
                capturedBody = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
                let reply = Data(#"{"choices":[{"message":{"content":"<output>ok</output>"}}]}"#.utf8)
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, reply)
            }
            let out = try await executor.execute(plan: plan, secret: "sk-test", system: "sys", user: "usr", session: session)
            #expect(out == "<output>ok</output>")
            #expect(capturedBody["max_tokens"] == nil, "model \(model) must not get hardcoded max_tokens: 2048")
            #expect(capturedBody["max_completion_tokens"] == nil, "model \(model) must not get hardcoded max_completion_tokens: 2048")
        }

        // Explicit extraBodyJSON cap is honored on first attempt.
        var explicitBody: [String: Any] = [:]
        let cappedPlan = ResolvedLLMPlan(
            preset: "custom",
            model: "custom-chat",
            wireAPI: "chat_completions",
            endpoint: "https://example.test/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer"),
            extraBodyJSON: #"{"max_tokens":1024}"#
        )
        MockLLMURLProtocol.handler = { req in
            explicitBody = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            let reply = Data(#"{"choices":[{"message":{"content":"<output>ok</output>"}}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, reply)
        }
        _ = try await executor.execute(plan: cappedPlan, secret: "sk-test", system: "sys", user: "usr", session: session)
        #expect(explicitBody["max_tokens"] as? Int == 1024)
    }

    @Test func chatCompletionsEmptyContentWithLengthOrReasoningRetriesOnceWithoutCap() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "custom",
            model: "custom-thinker",
            wireAPI: "chat_completions",
            endpoint: "https://example.test/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer"),
            extraBodyJSON: #"{"max_tokens":2048}"#
        )
        // 1. Non-streaming retry strips explicit cap on finish_reason == length + reasoning_content
        var nonStreamBodies: [[String: Any]] = []
        MockLLMURLProtocol.handler = { req in
            let body = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            nonStreamBodies.append(body)
            if nonStreamBodies.count == 1 {
                let emptyLength = Data(#"{"choices":[{"finish_reason":"length","message":{"content":"","reasoning_content":"still thinking..."}}]}"#.utf8)
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, emptyLength)
            }
            let reply = Data(#"{"choices":[{"finish_reason":"stop","message":{"content":"<output>recovered after uncapped retry</output>"}}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, reply)
        }
        let nonStreamOut = try await executor.execute(plan: plan, secret: "sk-test", system: "sys", user: "usr", session: session)
        #expect(nonStreamOut == "<output>recovered after uncapped retry</output>")
        #expect(nonStreamBodies.count == 2)
        #expect(nonStreamBodies[0]["max_tokens"] as? Int == 2048)
        #expect(nonStreamBodies[1]["max_tokens"] == nil)

        // 2. Streaming retry strips explicit cap on empty content + reasoning delta + finish_reason == length
        var streamBodies: [[String: Any]] = []
        MockLLMURLProtocol.handler = { req in
            let body = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            streamBodies.append(body)
            if streamBodies.count == 1 {
                let sse = """
                data: {"choices":[{"delta":{"reasoning_content":"pondering"}}]}

                data: {"choices":[{"delta":{},"finish_reason":"length"}]}

                data: [DONE]

                """
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
            }
            let sse = """
            data: {"choices":[{"delta":{"content":"<output>stream recovered</output>"},"finish_reason":"stop"}]}

            data: [DONE]

            """
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }
        let streamOut = try await executor.execute(plan: plan, secret: "sk-test", system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(streamOut == "<output>stream recovered</output>")
        #expect(streamBodies.count == 2)
        #expect(streamBodies[0]["max_tokens"] as? Int == 2048)
        #expect(streamBodies[1]["max_tokens"] == nil)
    }

    @Test func llmOutputSanitizerMatchesUpstreamGoStripThinking() {
        let zip2Leak = #"<|open|>tools<|sep|><|open|>call tool="Bash" index="1"<|sep|>true<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"#
        #expect(LLMOutputSanitizer.cleanFinalOutput(zip2Leak) == "")
        #expect(LLMOutputSanitizer.cleanFinalOutput("  <think>hidden thought</think>\n你好") == "你好")
        #expect(LLMOutputSanitizer.cleanFinalOutput("<|channel>thought\nplan<channel|>  你好") == "你好")
        // Mid-sentence literal tokens are preserved untouched (strict 1:1 Go StripThinking behavior).
        #expect(LLMOutputSanitizer.cleanFinalOutput("prefix <|sep|> middle") == "prefix <|sep|> middle")
        #expect(LLMOutputSanitizer.sanitizeStreamingPreview("<thi") == "")
        #expect(LLMOutputSanitizer.sanitizeStreamingPreview("<think>reasoning") == "")
        #expect(LLMOutputSanitizer.sanitizeStreamingPreview("<think>done</think>你好") == "你好")
        #expect(LLMOutputSanitizer.sanitizeStreamingPreview("<|open|>tools<|sep|>call") == "")
        #expect(LLMOutputSanitizer.sanitizeStreamingPreview("literal <|sep|> text") == "literal <|sep|> text")
    }

    @Test func asrTranscriptSanitizerStripsDiarizationAndDropsNonSpeechTags() {
        #expect(ASRTranscriptSanitizer.clean("<|speaker:0|> [music]") == "")
        #expect(ASRTranscriptSanitizer.clean("[silence]") == "")
        #expect(ASRTranscriptSanitizer.clean("(music)") == "")
        #expect(ASRTranscriptSanitizer.clean("♪ ♪") == "")
        #expect(ASRTranscriptSanitizer.clean("[blank_audio]") == "")
        #expect(ASRTranscriptSanitizer.clean("<|speaker:0|> 你好世界") == "你好世界")
        #expect(ASRTranscriptSanitizer.clean("<|zh|><|speaker:1|> 明天见 [laughter]") == "明天见")
    }

    private final class MockOAuthAccessTokenStore: OAuthAccessTokenStore, @unchecked Sendable {
        private let lock = NSLock()
        private var items: [String: CachedOAuthAccessToken] = [:]
        func load(cacheKey: String) -> CachedOAuthAccessToken? { lock.withLock { items[cacheKey] } }
        func save(_ token: CachedOAuthAccessToken, cacheKey: String) { lock.withLock { items[cacheKey] = token } }
        func delete(cacheKey: String) { lock.withLock { items.removeValue(forKey: cacheKey) } }
    }

    @Test func oauthAccessTokenCachePersistsAcrossProcessesAndInvalidatesOnBlobChangeOrForceRefresh() async throws {
        let store = MockOAuthAccessTokenStore()
        let session = makeMockSession()
        let oauth = LLMOAuthRefreshPlan(tokenEndpoint: "https://example.test/oauth/token", clientID: "cid", contentType: "application/x-www-form-urlencoded", refreshField: "r", accountField: "a", emailField: "e")
        let plan = ResolvedLLMPlan(preset: "codex", model: "gpt-6-luna", wireAPI: "responses", endpoint: "https://example.test/v1/responses", auth: LLMAuthPlan(kind: "oauth_refresh", oauth: oauth), bareBody: true, streamRequired: true)

        func encodeBlob(_ dict: [String: Any]) -> String {
            let data = try! JSONSerialization.data(withJSONObject: dict)
            return data.base64EncodedString().replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
        }

        let blob1 = encodeBlob(["r": "rt_1", "a": "acct_1", "e": "u@example.test"])
        let blob2 = encodeBlob(["r": "rt_2_new_login", "a": "acct_1", "e": "u@example.test"])
        var refreshCalls = 0
        MockLLMURLProtocol.handler = { req in
            if req.url?.path == "/oauth/token" {
                refreshCalls += 1
                let token = "at_\(refreshCalls)"
                let body = #"{"access_token":"\#(token)","expires_in":3600}"#
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(body.utf8))
            }
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\ndata: [DONE]\n\n"
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }

        // Process A prewarms OAuth into shared persistent store.
        let execA = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache(persistentStore: store))
        await execA.prewarmOAuth(plan: plan, secret: blob1, session: session)
        #expect(refreshCalls == 1)

        // Fresh Process B hits persistent cache with 0 refresh calls.
        let execB = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache(persistentStore: store))
        _ = try await execB.execute(plan: plan, secret: blob1, system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(refreshCalls == 1)

        // Changed blob (re-login) mismatches blobHash -> refreshes.
        _ = try await execB.execute(plan: plan, secret: blob2, system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(refreshCalls == 2)

        // Force refresh bypasses persistent cache and invalidation clears it.
        let cred = try await execB.tokenCache.resolve(cacheKey: "k_test", storedBlob: blob2, oauthPlan: oauth, forceRefresh: true, session: session, onRotatedSecret: nil)
        #expect(cred.accessToken == "at_3")
        #expect(store.load(cacheKey: "k_test") != nil)
        await execB.tokenCache.invalidate(cacheKey: "k_test")
        #expect(store.load(cacheKey: "k_test") == nil)
    }

    @Test func chatCompletionsPredictionStripsExplicitTokenCapsMatchingGo() async throws {
        let session = makeMockSession()
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
        let plan = ResolvedLLMPlan(
            preset: "openai",
            model: "gpt-4.1-mini",
            wireAPI: "chat_completions",
            endpoint: "https://api.openai.com/v1/chat/completions",
            auth: LLMAuthPlan(kind: "bearer"),
            extraBodyJSON: #"{"max_tokens":512,"max_completion_tokens":512}"#,
            maxTokensField: "max_completion_tokens",
            supportsPredictedOutputs: true
        )
        var captured: [String: Any] = [:]
        MockLLMURLProtocol.handler = { req in
            captured = (try? JSONSerialization.jsonObject(with: readBody(req)) as? [String: Any]) ?? [:]
            let reply = Data(#"{"choices":[{"message":{"content":"<output>ok</output>"}}]}"#.utf8)
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, reply)
        }
        _ = try await executor.execute(plan: plan, secret: "sk", system: "sys", user: "usr", prediction: "draft text here", session: session)
        #expect(captured["prediction"] != nil)
        #expect(captured["max_tokens"] == nil)
        #expect(captured["max_completion_tokens"] == nil)
    }

    @Test func prewarmOAuthUsesBoundedShortTimeoutAndClearsInFlightOnOfflineFailure() async throws {
        let store = MockOAuthAccessTokenStore()
        let session = makeMockSession()
        let oauth = LLMOAuthRefreshPlan(tokenEndpoint: "https://example.test/oauth/token", clientID: "cid", contentType: "application/x-www-form-urlencoded", refreshField: "r", accountField: "a", emailField: "e")
        let plan = ResolvedLLMPlan(preset: "codex", model: "gpt-6-luna", wireAPI: "responses", endpoint: "https://example.test/v1/responses", auth: LLMAuthPlan(kind: "oauth_refresh", oauth: oauth), bareBody: true, streamRequired: true)

        func encodeBlob(_ dict: [String: Any]) -> String {
            let data = try! JSONSerialization.data(withJSONObject: dict)
            return data.base64EncodedString().replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
        }

        let blob = encodeBlob(["r": "rt_offline", "a": "acct_1", "e": "u@example.test"])
        let executor = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache(persistentStore: store))

        let lock = NSLock()
        var tokenTimeouts: [TimeInterval] = []
        var tokenAttempts = 0

        MockLLMURLProtocol.handler = { req in
            if req.url?.path == "/oauth/token" {
                let attempt = lock.withLock { () -> Int in
                    tokenTimeouts.append(req.timeoutInterval)
                    tokenAttempts += 1
                    return tokenAttempts
                }
                if attempt == 1 {
                    throw URLError(.notConnectedToInternet)
                }
                let body = #"{"access_token":"fresh-after-offline","expires_in":3600}"#
                return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!, Data(body.utf8))
            }
            let sse = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"recovered\"}\n\ndata: [DONE]\n\n"
            return (HTTPURLResponse(url: req.url!, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "text/event-stream"])!, Data(sse.utf8))
        }

        // Step 1: prewarm runs during Airplane Mode -> fails quietly, clears inFlight.
        await executor.prewarmOAuth(plan: plan, secret: blob, session: session)

        // Step 2: network returns -> foreground execute succeeds with fresh token.
        let result = try await executor.execute(plan: plan, secret: blob, system: "sys", user: "usr", onDelta: { _ in }, session: session)
        #expect(result == "recovered")

        let recordedTimeouts = lock.withLock { tokenTimeouts }
        #expect(recordedTimeouts.count == 2)
        #expect(recordedTimeouts[0] <= 5.0)
        #expect(recordedTimeouts[0] == 4.0)
        #expect(recordedTimeouts[1] == 10.0)
    }
}
