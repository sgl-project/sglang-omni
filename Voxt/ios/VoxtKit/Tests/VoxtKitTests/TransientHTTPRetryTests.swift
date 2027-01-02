import Foundation
import Testing
@testable import VoxtBridge

@Suite(.serialized) struct TransientHTTPRetryTests {
    private final class StubURLProtocol: URLProtocol, @unchecked Sendable {
        struct Step: Sendable {
            let status: Int
            let headers: [String: String]
            let body: Data
            let contentType: String
            let error: (any Error & Sendable)?

            init(
                status: Int,
                headers: [String: String] = [:],
                body: String,
                contentType: String = "application/json",
                error: (any Error & Sendable)? = nil
            ) {
                self.status = status
                self.headers = headers
                self.body = Data(body.utf8)
                self.contentType = contentType
                self.error = error
            }

            static func fail(_ error: any Error & Sendable) -> Step {
                Step(status: 0, body: "", error: error)
            }
        }

        private static let lock = NSLock()
        private static var steps: [Step] = []
        private static var recordedURLs: [String] = []
        private static var requestCount = 0

        static func reset(with newSteps: [Step]) {
            lock.withLock {
                steps = newSteps
                recordedURLs = []
                requestCount = 0
            }
        }

        static func stats() -> (count: Int, urls: [String]) {
            lock.withLock { (requestCount, recordedURLs) }
        }

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            let (step, urlString) = Self.lock.withLock { () -> (Step, String) in
                let idx = min(Self.requestCount, max(0, Self.steps.count - 1))
                Self.requestCount += 1
                let urlStr = request.url?.absoluteString ?? ""
                Self.recordedURLs.append(urlStr)
                return (Self.steps[idx], urlStr)
            }
            _ = urlString
            if let err = step.error {
                client?.urlProtocol(self, didFailWithError: err)
                return
            }
            var headers = step.headers
            if headers["Content-Type"] == nil {
                headers["Content-Type"] = step.contentType
            }
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: step.status,
                httpVersion: "HTTP/1.1",
                headerFields: headers
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: step.body)
            client?.urlProtocolDidFinishLoading(self)
        }

        override func stopLoading() {}
    }

    private func makeStubSession() -> URLSession {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [StubURLProtocol.self]
        return URLSession(configuration: cfg)
    }

    private func makePlan(
        endpoint: String = "https://stub.invalid/v1/chat/completions",
        wireAPI: String = "chat_completions",
        streamRequired: Bool = false
    ) -> ResolvedLLMPlan {
        ResolvedLLMPlan(
            preset: "stub",
            model: "test-model",
            wireAPI: wireAPI,
            endpoint: endpoint,
            auth: LLMAuthPlan(kind: "bearer"),
            streamRequired: streamRequired,
            keyOptional: false
        )
    }

    @Test func retriesPlain429AndSucceedsOnSecondAttempt() async throws {
        StubURLProtocol.reset(with: [
            .init(status: 429, headers: ["Retry-After": "0"], body: #"{"error":{"message":"rate limit exceeded"}}"#),
            .init(status: 200, body: #"{"choices":[{"message":{"content":"Cleaned output."}}]}"#),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        let result = try await executor.execute(
            plan: makePlan(),
            secret: "sk-test",
            system: "clean",
            user: "uh hello",
            session: makeStubSession()
        )
        #expect(result == "Cleaned output.")
        let stats = StubURLProtocol.stats()
        #expect(stats.count == 2)
        #expect(stats.urls == [
            "https://stub.invalid/v1/chat/completions",
            "https://stub.invalid/v1/chat/completions",
        ])
    }

    @Test func retries502IncompleteChunkedReadAndSucceeds() async throws {
        StubURLProtocol.reset(with: [
            .init(
                status: 502,
                body: #"{"error":{"message":"peer closed connection without sending complete message body (incomplete chunked read)"}}"#
            ),
            .init(status: 200, body: #"{"choices":[{"message":{"content":"Recovered reply."}}]}"#),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        let result = try await executor.execute(
            plan: makePlan(),
            secret: "sk-test",
            system: "clean",
            user: "hello world",
            session: makeStubSession()
        )
        #expect(result == "Recovered reply.")
        #expect(StubURLProtocol.stats().count == 2)
    }

    @Test func doesNotRetryQuota429Or404() async throws {
        StubURLProtocol.reset(with: [
            .init(status: 429, body: #"{"error":{"type":"insufficient_quota","message":"quota exhausted"}}"#),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        await #expect(throws: UniversalLLMError.self) {
            _ = try await executor.execute(
                plan: makePlan(),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                session: makeStubSession()
            )
        }
        #expect(StubURLProtocol.stats().count == 1)

        StubURLProtocol.reset(with: [
            .init(status: 404, body: #"{"error":{"message":"model not found"}}"#),
        ])
        await #expect(throws: UniversalLLMError.self) {
            _ = try await executor.execute(
                plan: makePlan(),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                session: makeStubSession()
            )
        }
        #expect(StubURLProtocol.stats().count == 1)
    }

    @Test func doesNotRetryStreamingAfterFirstDeltaEmitted() async throws {
        final class EmittingAbortProtocol: URLProtocol, @unchecked Sendable {
            private static let lock = NSLock()
            private static var count = 0
            private static var firstDeltaGate = DispatchSemaphore(value: 0)
            static func reset() {
                lock.withLock {
                    count = 0
                    firstDeltaGate = DispatchSemaphore(value: 0)
                }
            }
            static func calls() -> Int { lock.withLock { count } }
            static func notifyDeltaReceived() {
                lock.withLock { firstDeltaGate }.signal()
            }
            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
            override func startLoading() {
                let gate = Self.lock.withLock { () -> DispatchSemaphore in
                    Self.count += 1
                    return Self.firstDeltaGate
                }
                let resp = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "text/event-stream"]
                )!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n"
                client?.urlProtocol(self, didLoad: Data(sse.utf8))
                DispatchQueue.global().async { [weak self] in
                    _ = gate.wait(timeout: .now() + .seconds(2))
                    guard let self else { return }
                    self.client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
                }
            }
            override func stopLoading() {}
        }

        EmittingAbortProtocol.reset()
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [EmittingAbortProtocol.self]
        let session = URLSession(configuration: cfg)
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        var received: [String] = []
        let recorder = DeltaRecorder()

        await #expect(throws: Error.self) {
            _ = try await executor.execute(
                plan: makePlan(streamRequired: true),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                onDelta: { text in
                    recorder.append(text)
                    EmittingAbortProtocol.notifyDeltaReceived()
                },
                session: session
            )
        }
        received = recorder.all()
        #expect(!received.isEmpty)
        #expect(EmittingAbortProtocol.calls() == 1)
    }

    private final class DeltaRecorder: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [String] = []
        func append(_ s: String) { lock.withLock { items.append(s) } }
        func all() -> [String] { lock.withLock { items } }
    }

    @Test func retryDelayHonorsShortRetryAfterAndFailsFastOnLongRetryAfter() {
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(429, detail: "rate limit"))
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(500, detail: ""))
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(502, detail: "incomplete chunked read"))
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(503, detail: "busy"))
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(504, detail: "gateway timeout"))
        #expect(TransientHTTPRetry.isRetryableHTTPStatus(529, detail: "overloaded"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(429, detail: "insufficient_quota"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(429, detail: "You exceeded your current billing credit"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(400, detail: "bad request"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(401, detail: "unauthorized"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(403, detail: "forbidden"))
        #expect(!TransientHTTPRetry.isRetryableHTTPStatus(404, detail: "not found"))

        #expect(TransientHTTPRetry.parseRetryAfterSeconds("2") == 2.0)
        #expect(TransientHTTPRetry.parseRetryAfterSeconds(" 1.5 ") == 1.5)
        #expect(TransientHTTPRetry.parseRetryAfterSeconds("invalid") == nil)

        let shortDelay = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: "1.5")
        #expect(shortDelay == 1_500_000_000)

        let tinyDelay = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: "0")
        #expect(tinyDelay == 100_000_000)

        let longDelay = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: "60")
        #expect(longDelay == nil)

        let backoff1 = TransientHTTPRetry.delayNanoseconds(attempt: 1, retryAfterHeader: nil, jitterValue: 0.0)
        let backoff2 = TransientHTTPRetry.delayNanoseconds(attempt: 2, retryAfterHeader: nil, jitterValue: 0.0)
        #expect(backoff1 == 450_000_000)
        #expect(backoff2 == 900_000_000)
    }

    @Test func retriesRemoteCannotConnectToHostOnStreamingAndSucceeds() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.cannotConnectToHost)),
            .init(
                status: 200,
                body: "data: {\"choices\":[{\"delta\":{\"content\":\"Recovered.\"}}]}\n\ndata: [DONE]\n\n",
                contentType: "text/event-stream"
            ),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        let result = try await executor.execute(
            plan: makePlan(endpoint: "https://stub.invalid/v1/chat/completions", streamRequired: true),
            secret: "sk-test",
            system: "clean",
            user: "hello",
            session: makeStubSession()
        )
        #expect(result == "Recovered.")
        #expect(StubURLProtocol.stats().count == 2)
    }

    @Test func retriesRemoteNetworkConnectionLostOnNonStreamingAndSucceeds() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.networkConnectionLost)),
            .init(
                status: 200,
                body: #"{"choices":[{"message":{"content":"Recovered non-stream."}}]}"#
            ),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        let result = try await executor.execute(
            plan: makePlan(endpoint: "https://stub.invalid/v1/chat/completions", streamRequired: false),
            secret: "sk-test",
            system: "clean",
            user: "hello",
            session: makeStubSession()
        )
        #expect(result == "Recovered non-stream.")
        #expect(StubURLProtocol.stats().count == 2)
    }

    @Test func doesNotRetryLoopbackCannotConnectToHost() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.cannotConnectToHost)),
        ])
        let executor = UniversalLLMExecutor(retrySleep: { _ in })
        await #expect(throws: Error.self) {
            _ = try await executor.execute(
                plan: makePlan(endpoint: "http://127.0.0.1:11434/v1/chat/completions", streamRequired: false),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                session: makeStubSession()
            )
        }
        #expect(StubURLProtocol.stats().count == 1)
    }

    @Test func classifiesRetryableStreamErrorMessages() {
        #expect(TransientHTTPRetry.isRetryableStreamErrorMessage("peer closed connection without sending complete message body (incomplete chunked read)"))
        #expect(TransientHTTPRetry.isRetryableStreamErrorMessage("Connection reset by peer"))
        #expect(TransientHTTPRetry.isRetryableStreamErrorMessage("unexpected EOF"))
        #expect(TransientHTTPRetry.isRetryableStreamErrorMessage("upstream temporarily unavailable"))
        #expect(TransientHTTPRetry.isRetryableStreamErrorMessage("502 Bad Gateway"))
        #expect(!TransientHTTPRetry.isRetryableStreamErrorMessage("Incorrect API key provided"))
        #expect(!TransientHTTPRetry.isRetryableStreamErrorMessage("insufficient_quota"))
        #expect(!TransientHTTPRetry.isRetryableStreamErrorMessage("invalid audio format"))
    }

    private final class SleepCounter: @unchecked Sendable {
        private let lock = NSLock()
        private var count = 0
        func increment() { lock.withLock { count += 1 } }
        func value() -> Int { lock.withLock { count } }
    }

    @Test func classifiesOfflineAndCancellationErrors() {
        let remoteURL = URL(string: "https://stub.invalid")!
        #expect(TransientHTTPRetry.isOfflineError(URLError(.notConnectedToInternet)))
        #expect(TransientHTTPRetry.isOfflineError(URLError(.dataNotAllowed)))
        #expect(TransientHTTPRetry.isOfflineError(URLError(.internationalRoamingOff)))
        #expect(!TransientHTTPRetry.isOfflineError(URLError(.networkConnectionLost)))
        #expect(!TransientHTTPRetry.isRetryableTransportError(URLError(.notConnectedToInternet), url: remoteURL))
        #expect(TransientHTTPRetry.isCancellationError(CancellationError()))
        #expect(TransientHTTPRetry.isCancellationError(URLError(.cancelled)))
        #expect(!TransientHTTPRetry.isCancellationError(URLError(.timedOut)))
    }

    @Test func airplaneModeOfflineErrorFailsFastWithoutRetryOrNonStreamFallback() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.notConnectedToInternet)),
        ])
        let sleeps = SleepCounter()
        let executor = UniversalLLMExecutor(retrySleep: { _ in sleeps.increment() })
        await #expect(throws: Error.self) {
            _ = try await executor.execute(
                plan: makePlan(endpoint: "https://stub.invalid/v1/chat/completions", streamRequired: false),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                onDelta: { _ in },
                session: makeStubSession()
            )
        }
        #expect(StubURLProtocol.stats().count == 1)
        #expect(sleeps.value() == 0)
    }

    @Test func urlErrorCancelledFailsFastWithoutNonStreamFallback() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.cancelled)),
        ])
        let sleeps = SleepCounter()
        let executor = UniversalLLMExecutor(retrySleep: { _ in sleeps.increment() })
        await #expect(throws: Error.self) {
            _ = try await executor.execute(
                plan: makePlan(endpoint: "https://stub.invalid/v1/chat/completions", streamRequired: false),
                secret: "sk-test",
                system: "clean",
                user: "hello",
                onDelta: { _ in },
                session: makeStubSession()
            )
        }
        #expect(StubURLProtocol.stats().count == 1)
        #expect(sleeps.value() == 0)
    }

    @Test func wifiToCellularConnectionLostRetriesImmediatelyOnFreshSocketWithZeroBackoff() async throws {
        StubURLProtocol.reset(with: [
            .fail(URLError(.networkConnectionLost)),
            .init(
                status: 200,
                body: #"{"choices":[{"message":{"content":"Switched to 5G."}}]}"#
            ),
        ])
        let sleeps = SleepCounter()
        let executor = UniversalLLMExecutor(retrySleep: { _ in sleeps.increment() })
        let result = try await executor.execute(
            plan: makePlan(endpoint: "https://stub.invalid/v1/chat/completions", streamRequired: false),
            secret: "sk-test",
            system: "clean",
            user: "hello",
            session: makeStubSession()
        )
        #expect(result == "Switched to 5G.")
        #expect(StubURLProtocol.stats().count == 2)
        #expect(sleeps.value() == 0)
    }
}
