#if canImport(CryptoKit)
import CryptoKit
#endif
import Foundation
#if canImport(Security)
import Security
#endif

/// Mirrors desktop Go `internal/llm/client.go` reasoning & protocol cleanup so
/// `<think>`, `<|channel>`, and serialized tool-call replies never enter the cursor.
public enum LLMOutputSanitizer {
    private static let leadingTagPairs: [(open: String, close: String)] = [
        ("<think>", "</think>"),
        ("<|channel>", "<channel|>"),
        ("<|open|>", ""),
    ]

    /// Removes a leading `<think>...</think>` or `<|channel>...<channel|>` block,
    /// and discards `<|open|>` serialized tool-call messages entirely.
    /// Strictly mirrors desktop Go `internal/llm/client.go:StripThinking` so
    /// ordinary mid-sentence literal tokens are never stripped.
    public static func stripLeadingThinkingAndProtocol(_ s: String) -> String {
        let trimmedStart = s.drop(while: { $0 == " " || $0 == "\t" || $0 == "\r" || $0 == "\n" })
        let lead = String(trimmedStart)
        for pair in leadingTagPairs where lead.hasPrefix(pair.open) {
            if pair.close.isEmpty {
                return ""
            }
            let afterOpen = lead.index(lead.startIndex, offsetBy: pair.open.count)
            if let closeRange = lead.range(of: pair.close, range: afterOpen..<lead.endIndex) {
                let tail = lead[closeRange.upperBound...].drop(while: { $0 == " " || $0 == "\t" || $0 == "\r" || $0 == "\n" })
                return String(tail)
            }
            return ""
        }
        return s
    }

    /// Cleans a finalized LLM reply before inserting into the user's cursor.
    public static func cleanFinalOutput(_ raw: String) -> String {
        stripLeadingThinkingAndProtocol(raw).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Hides incomplete or active leading reasoning/protocol prefixes while streaming live deltas.
    public static func sanitizeStreamingPreview(_ accumulated: String) -> String {
        let trimmedStart = String(accumulated.drop(while: { $0 == " " || $0 == "\t" || $0 == "\r" || $0 == "\n" }))
        guard !trimmedStart.isEmpty else { return "" }
        for pair in leadingTagPairs {
            if trimmedStart.hasPrefix(pair.open) {
                if pair.close.isEmpty { return "" }
                let afterOpen = trimmedStart.index(trimmedStart.startIndex, offsetBy: pair.open.count)
                if let closeRange = trimmedStart.range(of: pair.close, range: afterOpen..<trimmedStart.endIndex) {
                    let tail = trimmedStart[closeRange.upperBound...].drop(while: { $0 == " " || $0 == "\t" || $0 == "\r" || $0 == "\n" })
                    return String(tail)
                }
                return ""
            }
            if trimmedStart.count < pair.open.count && pair.open.hasPrefix(trimmedStart) {
                return ""
            }
        }
        return accumulated
    }
}

/// Strips diarization/meta tags (`<|speaker:0|>`, `<|zh|>`, etc.) and non-speech-only
/// markers (`[music]`, `[silence]`, `(music)`, `♪`) from remote ASR outputs.
public enum ASRTranscriptSanitizer {
    private static let specialTagRegex = try? NSRegularExpression(pattern: #"<\|[^|>]*\|>"#)
    private static let nonSpeechMarkerRegex = try? NSRegularExpression(
        pattern: #"(?i)(?:\[\s*(?:music|silence|laughter|applause|noise|blank[_\s]?audio|inaudible|sigh|cough|breathing|cheering)\s*\]|\(\s*(?:music|silence|laughter|applause|noise|blank[_\s]?audio|inaudible|sigh|cough|breathing|cheering)\s*\)|[♪♫♬♩]+)"#
    )

    public static func clean(_ raw: String) -> String {
        var s = raw
        if let specialTagRegex {
            let range = NSRange(s.startIndex..<s.endIndex, in: s)
            s = specialTagRegex.stringByReplacingMatches(in: s, range: range, withTemplate: " ")
        }
        if let nonSpeechMarkerRegex {
            let range = NSRange(s.startIndex..<s.endIndex, in: s)
            s = nonSpeechMarkerRegex.stringByReplacingMatches(in: s, range: range, withTemplate: " ")
        }
        let collapsed = s.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let hasContent = collapsed.unicodeScalars.contains { scalar in
            CharacterSet.alphanumerics.contains(scalar)
                || (0x4E00...0x9FFF).contains(scalar.value)
                || (0x3400...0x4DBF).contains(scalar.value)
                || (0x3040...0x30FF).contains(scalar.value)
                || (0xAC00...0xD7AF).contains(scalar.value)
        }
        return hasContent ? collapsed : ""
    }
}

/// Bounded same-model transient HTTP retry policy shared by `UniversalLLMExecutor` and
/// `KeyboardDirectPipeline` (never switches providers or models).
public enum TransientHTTPRetry {
    public static let retryableServerStatuses: Set<Int> = [500, 502, 503, 504, 529]
    private static let nonRetryableQuotaMarkers: [String] = [
        "insufficient_quota",
        "quota",
        "billing",
        "credit",
        "balance",
        "usage_limit",
        "plan_type",
    ]

    public static func isRetryableHTTPStatus(_ status: Int, detail: String) -> Bool {
        if retryableServerStatuses.contains(status) {
            return true
        }
        if status == 429 {
            let lower = detail.lowercased()
            return !nonRetryableQuotaMarkers.contains(where: { lower.contains($0) })
        }
        return false
    }

    public static func parseRetryAfterSeconds(_ header: String?) -> TimeInterval? {
        guard let raw = header?.trimmingCharacters(in: .whitespacesAndNewlines),
              !raw.isEmpty,
              let seconds = TimeInterval(raw),
              seconds.isFinite,
              seconds >= 0 else {
            return nil
        }
        return seconds
    }

    public static func delayNanoseconds(
        attempt: Int,
        retryAfterHeader: String?,
        maxAcceptedRetryAfter: TimeInterval = 8.0,
        baseSeconds: TimeInterval = 0.45,
        maxBackoffSeconds: TimeInterval = 2.0,
        jitterFraction: Double = 0.25,
        jitterValue: Double? = nil
    ) -> UInt64? {
        if let retryAfter = parseRetryAfterSeconds(retryAfterHeader) {
            if retryAfter > maxAcceptedRetryAfter {
                return nil
            }
            let clamped = max(0.1, retryAfter)
            return UInt64((clamped * 1_000_000_000).rounded())
        }
        let exp = pow(2.0, Double(max(0, attempt - 1)))
        let base = min(maxBackoffSeconds, baseSeconds * exp)
        let j = max(0.0, min(1.0, jitterValue ?? Double.random(in: 0.0...1.0)))
        let delaySeconds = base + base * jitterFraction * j
        return UInt64((delaySeconds * 1_000_000_000).rounded())
    }

    public static func isLoopbackHost(_ url: URL) -> Bool {
        guard let host = url.host?.lowercased(), !host.isEmpty else {
            return false
        }
        return host == "localhost"
            || host == "127.0.0.1"
            || host == "::1"
            || host == "[::1]"
            || host == "0.0.0.0"
            || host.hasPrefix("127.")
            || host.hasSuffix(".local")
    }

    public static func isOfflineError(_ error: Error) -> Bool {
        if let urlErr = error as? URLError {
            switch urlErr.code {
            case .notConnectedToInternet, .dataNotAllowed, .internationalRoamingOff:
                return true
            default:
                return false
            }
        }
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain {
            switch nsErr.code {
            case NSURLErrorNotConnectedToInternet, NSURLErrorDataNotAllowed, NSURLErrorInternationalRoamingOff:
                return true
            default:
                break
            }
        }
        if let underlying = nsErr.userInfo[NSUnderlyingErrorKey] as? Error {
            return isOfflineError(underlying)
        }
        return false
    }

    public static func isCancellationError(_ error: Error) -> Bool {
        if error is CancellationError {
            return true
        }
        if let urlErr = error as? URLError, urlErr.code == .cancelled {
            return true
        }
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
            return true
        }
        if let underlying = nsErr.userInfo[NSUnderlyingErrorKey] as? Error {
            return isCancellationError(underlying)
        }
        return false
    }

    public static func isImmediateSocketDrop(_ error: Error) -> Bool {
        if let urlErr = error as? URLError, urlErr.code == .networkConnectionLost {
            return true
        }
        let nsErr = error as NSError
        if nsErr.domain == NSPOSIXErrorDomain && Int32(nsErr.code) == ECONNRESET {
            return true
        }
        if let underlying = nsErr.userInfo[NSUnderlyingErrorKey] as? Error {
            return isImmediateSocketDrop(underlying)
        }
        return false
    }

    public static func isRetryableTransportError(_ error: Error, url: URL) -> Bool {
        if isOfflineError(error) || isCancellationError(error) {
            return false
        }
        if let urlErr = error as? URLError {
            switch urlErr.code {
            case .networkConnectionLost,
                 .timedOut,
                 .dnsLookupFailed,
                 .cannotFindHost,
                 .secureConnectionFailed:
                return true
            case .cannotConnectToHost:
                return !isLoopbackHost(url)
            default:
                return false
            }
        }
        let nsErr = error as NSError
        if nsErr.domain == NSPOSIXErrorDomain {
            switch Int32(nsErr.code) {
            case ECONNRESET, ETIMEDOUT:
                return true
            case ECONNREFUSED:
                return !isLoopbackHost(url)
            default:
                break
            }
        }
        if let underlying = nsErr.userInfo[NSUnderlyingErrorKey] as? Error {
            return isRetryableTransportError(underlying, url: url)
        }
        return false
    }

    private static let retryableStreamErrorMarkers: [String] = [
        "peer closed connection",
        "incomplete chunked read",
        "connection reset",
        "broken pipe",
        "unexpected eof",
        "connection aborted",
        "temporarily unavailable",
        "bad gateway",
        "gateway timeout",
        "overloaded",
    ]

    /// True when an SSE error event carries a transient upstream gateway/socket drop
    /// (e.g., httpx `peer closed connection without sending complete message body`).
    public static func isRetryableStreamErrorMessage(_ message: String) -> Bool {
        let lower = message.lowercased()
        return retryableStreamErrorMarkers.contains(where: { lower.contains($0) })
    }
}

private struct HTTPStatusWithRetryAfter: Error {
    let status: Int
    let detail: String
    let retryAfter: String?

    var publicError: UniversalLLMError {
        .httpStatus(status, detail)
    }
}

private final class AtomicBoolFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func setTrue() {
        lock.withLock { value = true }
    }

    func get() -> Bool {
        lock.withLock { value }
    }
}

public enum UniversalLLMError: Error, LocalizedError, Sendable {
    case badEndpoint
    case unsupportedWireAPI(String)
    case unsupportedAuthKind(String)
    case missingCredential
    case invalidOAuthSession
    case oauthRefreshFailed(Int, String)
    case httpStatus(Int, String)
    case emptyStream

    public var errorDescription: String? {
        switch self {
        case .badEndpoint:
            return "Invalid LLM endpoint"
        case .unsupportedWireAPI(let api):
            return "Unsupported LLM wire API: \(api)"
        case .unsupportedAuthKind(let kind):
            return "Unsupported LLM auth kind: \(kind)"
        case .missingCredential:
            return "Missing LLM credential"
        case .invalidOAuthSession:
            return "Invalid OAuth session"
        case .oauthRefreshFailed(let status, let code):
            return code.isEmpty ? "OAuth refresh failed (\(status))" : "OAuth refresh failed (\(status): \(code))"
        case .httpStatus(let status, let detail):
            return detail.isEmpty ? "LLM HTTP error (\(status))" : "LLM HTTP \(status): \(detail)"
        case .emptyStream:
            return "LLM stream ended without output"
        }
    }
}

public struct CachedOAuthAccessToken: Codable, Equatable, Sendable {
    public let blobHash: String
    public let accessToken: String
    public let accountID: String?
    public let isSIWC: Bool
    public let apiBaseURL: String?
    public let expiresAt: Date?

    public init(
        blobHash: String,
        accessToken: String,
        accountID: String?,
        isSIWC: Bool,
        apiBaseURL: String?,
        expiresAt: Date?
    ) {
        self.blobHash = blobHash
        self.accessToken = accessToken
        self.accountID = accountID
        self.isSIWC = isSIWC
        self.apiBaseURL = apiBaseURL
        self.expiresAt = expiresAt
    }
}

public protocol OAuthAccessTokenStore: Sendable {
    func load(cacheKey: String) -> CachedOAuthAccessToken?
    func save(_ token: CachedOAuthAccessToken, cacheKey: String)
    func delete(cacheKey: String)
}

#if canImport(Security)
/// Device-local Keychain cache for short-lived OAuth access tokens.
/// Stored separately from `llm.codex` so Go's 3900-byte refresh-blob limit is untouched
/// and Main App / Keyboard Extension reuse valid access tokens without re-refreshing.
public final class KeychainOAuthAccessTokenStore: OAuthAccessTokenStore, Sendable {
    private static let service = "Voxt.OAuthAccessCache"

    public init() {}

    public func load(cacheKey: String) -> CachedOAuthAccessToken? {
        guard !cacheKey.isEmpty else { return nil }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.service,
            kSecAttrAccount as String: cacheKey,
            kSecAttrSynchronizable as String: kCFBooleanFalse!,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else {
            return nil
        }
        return try? JSONDecoder().decode(CachedOAuthAccessToken.self, from: data)
    }

    public func save(_ token: CachedOAuthAccessToken, cacheKey: String) {
        guard !cacheKey.isEmpty, let data = try? JSONEncoder().encode(token) else { return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.service,
            kSecAttrAccount as String: cacheKey,
            kSecAttrSynchronizable as String: kCFBooleanFalse!,
        ]
        let updated = SecItemUpdate(
            query as CFDictionary,
            [
                kSecValueData as String: data,
                kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
            ] as CFDictionary
        )
        if updated != errSecSuccess {
            var addQuery = query
            addQuery[kSecValueData as String] = data
            addQuery[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
            _ = SecItemAdd(addQuery as CFDictionary, nil)
        }
    }

    public func delete(cacheKey: String) {
        guard !cacheKey.isEmpty else { return }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: Self.service,
            kSecAttrAccount as String: cacheKey,
            kSecAttrSynchronizable as String: kCFBooleanFalse!,
        ]
        _ = SecItemDelete(query as CFDictionary)
    }
}
#endif

/// Thread-safe in-memory OAuth2 access-token cache that exchanges a stored
/// base64url-encoded JSON session blob (refresh token + optional account/email)
/// for a short-lived Bearer token according to a declarative `LLMOAuthRefreshPlan`.
public actor OAuthRefreshTokenCache {
    public struct ResolvedCredential: Sendable {
        public let accessToken: String
        public let accountID: String?
        public let isSIWC: Bool
        public let apiBaseURL: String?
        /// Most recent stored OAuth session blob (updated whenever the refresh endpoint rotates the refresh token).
        public let latestBlob: String?

        public init(
            accessToken: String,
            accountID: String?,
            isSIWC: Bool = false,
            apiBaseURL: String? = nil,
            latestBlob: String? = nil
        ) {
            self.accessToken = accessToken
            self.accountID = accountID
            self.isSIWC = isSIWC
            self.apiBaseURL = apiBaseURL
            self.latestBlob = latestBlob
        }
    }

    private struct CachedEntry {
        var sourceBlob: String
        var accessToken: String
        var accountID: String?
        var isSIWC: Bool
        var apiBaseURL: String?
        var expiresAt: Date?
    }

    private struct RefreshRequestBundle: Sendable {
        let request: URLRequest
        let effectiveBlob: String
        let refreshToken: String
        let isSIWC: Bool
        let apiBaseURL: String?
        let initialAccountID: String?
    }

    private struct RefreshOutcome: Sendable {
        let credential: ResolvedCredential
        let latestBlob: String
        let mutatedBlob: Bool
        let expiresAt: Date?
    }

    private let persistentStore: OAuthAccessTokenStore?
    private var entries: [String: CachedEntry] = [:]
    private var inFlight: [String: (id: UUID, task: Task<ResolvedCredential, Error>)] = [:]
    /// Maps previously burned/rotated session blobs (`R1`) to the newest rotated blob (`R2`)
    /// so concurrent callers holding a stale snapshot never re-POST a single-use refresh token.
    private var rotatedBlobs: [String: String] = [:]

    public init(persistentStore: OAuthAccessTokenStore? = nil) {
        self.persistentStore = persistentStore
    }

    private static func sha256Hex(_ value: String) -> String {
        let data = Data(value.utf8)
        #if canImport(CryptoKit)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        #else
        return String(value.hashValue)
        #endif
    }

    public func invalidate(cacheKey: String) {
        entries.removeValue(forKey: cacheKey)
        persistentStore?.delete(cacheKey: cacheKey)
    }

    private func canonicalBlob(for blob: String) -> String {
        var current = blob
        var hops = 0
        while hops < 16, let next = rotatedBlobs[current], !next.isEmpty, next != current {
            current = next
            hops += 1
        }
        return current
    }

    private func recordRefreshSuccess(
        cacheKey: String,
        flightID: UUID,
        originalBlob: String,
        effectiveBlob: String,
        outcome: RefreshOutcome,
        onRotatedSecret: (@Sendable (String) -> Void)?
    ) {
        if inFlight[cacheKey]?.id == flightID {
            inFlight.removeValue(forKey: cacheKey)
        }
        if outcome.mutatedBlob {
            if rotatedBlobs.count > 64 {
                rotatedBlobs.removeAll(keepingCapacity: true)
            }
            if originalBlob != outcome.latestBlob {
                rotatedBlobs[originalBlob] = outcome.latestBlob
            }
            if effectiveBlob != outcome.latestBlob {
                rotatedBlobs[effectiveBlob] = outcome.latestBlob
            }
            onRotatedSecret?(outcome.latestBlob)
        }
        entries[cacheKey] = CachedEntry(
            sourceBlob: outcome.latestBlob,
            accessToken: outcome.credential.accessToken,
            accountID: outcome.credential.accountID,
            isSIWC: outcome.credential.isSIWC,
            apiBaseURL: outcome.credential.apiBaseURL,
            expiresAt: outcome.expiresAt
        )
        persistentStore?.save(
            CachedOAuthAccessToken(
                blobHash: Self.sha256Hex(outcome.latestBlob),
                accessToken: outcome.credential.accessToken,
                accountID: outcome.credential.accountID,
                isSIWC: outcome.credential.isSIWC,
                apiBaseURL: outcome.credential.apiBaseURL,
                expiresAt: outcome.expiresAt
            ),
            cacheKey: cacheKey
        )
    }

    private func clearInFlight(cacheKey: String, flightID: UUID) {
        if inFlight[cacheKey]?.id == flightID {
            inFlight.removeValue(forKey: cacheKey)
        }
    }

    public func resolve(
        cacheKey: String,
        storedBlob: String,
        oauthPlan: LLMOAuthRefreshPlan,
        forceRefresh: Bool,
        session: URLSession,
        requestTimeout: TimeInterval = 10,
        onRotatedSecret: (@Sendable (String) -> Void)?
    ) async throws -> ResolvedCredential {
        let effectiveBlob = canonicalBlob(for: storedBlob)
        let now = Date()
        if !forceRefresh,
           let cached = entries[cacheKey],
           (cached.sourceBlob == effectiveBlob || cached.sourceBlob == storedBlob),
           !cached.accessToken.isEmpty,
           (cached.expiresAt == nil || now.addingTimeInterval(60) < cached.expiresAt!) {
            return ResolvedCredential(
                accessToken: cached.accessToken,
                accountID: cached.accountID,
                isSIWC: cached.isSIWC,
                apiBaseURL: cached.apiBaseURL,
                latestBlob: cached.sourceBlob
            )
        }
        if !forceRefresh,
           let persisted = persistentStore?.load(cacheKey: cacheKey),
           !persisted.accessToken.isEmpty,
           (persisted.expiresAt == nil || now.addingTimeInterval(60) < persisted.expiresAt!) {
            let effHash = Self.sha256Hex(effectiveBlob)
            let origHash = Self.sha256Hex(storedBlob)
            if persisted.blobHash == effHash || persisted.blobHash == origHash {
                let matchedBlob = persisted.blobHash == effHash ? effectiveBlob : storedBlob
                entries[cacheKey] = CachedEntry(
                    sourceBlob: matchedBlob,
                    accessToken: persisted.accessToken,
                    accountID: persisted.accountID,
                    isSIWC: persisted.isSIWC,
                    apiBaseURL: persisted.apiBaseURL,
                    expiresAt: persisted.expiresAt
                )
                return ResolvedCredential(
                    accessToken: persisted.accessToken,
                    accountID: persisted.accountID,
                    isSIWC: persisted.isSIWC,
                    apiBaseURL: persisted.apiBaseURL,
                    latestBlob: matchedBlob
                )
            }
        }

        // Single-flight coalescing per cacheKey prevents actor reentrancy from POSTing
        // the same single-use refresh token concurrently.
        if let existing = inFlight[cacheKey] {
            return try await existing.task.value
        }

        let bundle = try Self.buildRefreshRequest(effectiveBlob: effectiveBlob, oauthPlan: oauthPlan, requestTimeout: requestTimeout)
        let flightID = UUID()
        let task = Task<ResolvedCredential, Error> { [weak self] in
            do {
                let outcome = try await Self.executeRefreshRequest(
                    bundle: bundle,
                    oauthPlan: oauthPlan,
                    session: session
                )
                if let self {
                    await self.recordRefreshSuccess(
                        cacheKey: cacheKey,
                        flightID: flightID,
                        originalBlob: storedBlob,
                        effectiveBlob: effectiveBlob,
                        outcome: outcome,
                        onRotatedSecret: onRotatedSecret
                    )
                }
                return outcome.credential
            } catch {
                if let self {
                    await self.clearInFlight(cacheKey: cacheKey, flightID: flightID)
                }
                throw error
            }
        }
        inFlight[cacheKey] = (id: flightID, task: task)
        return try await task.value
    }

    private static func buildRefreshRequest(
        effectiveBlob: String,
        oauthPlan: LLMOAuthRefreshPlan,
        requestTimeout: TimeInterval = 10
    ) throws -> RefreshRequestBundle {
        guard let decoded = decodeBase64URLJSON(effectiveBlob),
              let refreshToken = decoded[oauthPlan.refreshField] as? String,
              !refreshToken.isEmpty else {
            throw UniversalLLMError.invalidOAuthSession
        }

        let modeValue = (oauthPlan.modeField.flatMap { decoded[$0] as? String } ?? "").lowercased()
        let isSIWC = modeValue == "siwc"
        let dynamicClientID = oauthPlan.clientIDField.flatMap { decoded[$0] as? String }?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveClientID = (dynamicClientID?.isEmpty == false) ? dynamicClientID! : oauthPlan.clientID
        if effectiveClientID.isEmpty || effectiveClientID == "dynamic_agent_client" {
            throw UniversalLLMError.invalidOAuthSession
        }
        if oauthPlan.modeField != nil && !isSIWC && oauthPlan.clientID.isEmpty {
            throw UniversalLLMError.invalidOAuthSession
        }
        let dynamicTokenEndpoint = oauthPlan.tokenEndpointField.flatMap { decoded[$0] as? String }?.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveTokenEndpoint = (dynamicTokenEndpoint?.isEmpty == false) ? dynamicTokenEndpoint! : oauthPlan.tokenEndpoint
        let dynamicResource = oauthPlan.resourceField.flatMap { decoded[$0] as? String }?.trimmingCharacters(in: .whitespacesAndNewlines)
        let apiBaseURL: String? = isSIWC ? "https://api.openai.com/v1" : nil

        guard let tokenURL = URL(string: effectiveTokenEndpoint) else {
            throw UniversalLLMError.badEndpoint
        }

        var req = URLRequest(url: tokenURL, timeoutInterval: requestTimeout)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Accept")
        let useForm = isSIWC || oauthPlan.contentType.lowercased().contains("x-www-form-urlencoded")
        if useForm {
            req.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
            var pairs: [(String, String)] = [
                ("grant_type", "refresh_token"),
                ("client_id", effectiveClientID),
                ("refresh_token", refreshToken),
            ]
            if let resource = dynamicResource, !resource.isEmpty {
                pairs.append(("resource", resource))
            } else if isSIWC {
                pairs.append(("resource", "https://api.openai.com/v1"))
            }
            let formAllowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
            let encoded = pairs.map { key, value in
                let ek = key.addingPercentEncoding(withAllowedCharacters: formAllowed) ?? key
                let ev = value.addingPercentEncoding(withAllowedCharacters: formAllowed) ?? value
                return "\(ek)=\(ev)"
            }.joined(separator: "&")
            req.httpBody = encoded.data(using: .utf8)
        } else {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            let body: [String: String] = [
                "client_id": effectiveClientID,
                "grant_type": "refresh_token",
                "refresh_token": refreshToken,
            ]
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }

        let initialAccountID = oauthPlan.accountField.flatMap { decoded[$0] as? String }
        return RefreshRequestBundle(
            request: req,
            effectiveBlob: effectiveBlob,
            refreshToken: refreshToken,
            isSIWC: isSIWC,
            apiBaseURL: apiBaseURL,
            initialAccountID: initialAccountID
        )
    }

    private static func executeRefreshRequest(
        bundle: RefreshRequestBundle,
        oauthPlan: LLMOAuthRefreshPlan,
        session: URLSession
    ) async throws -> RefreshOutcome {
        let now = Date()
        let (data, response) = try await session.data(for: bundle.request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let code = extractOAuthErrorCode(data)
            throw UniversalLLMError.oauthRefreshFailed(status, code)
        }

        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let accessToken = json["access_token"] as? String,
              !accessToken.isEmpty else {
            throw UniversalLLMError.oauthRefreshFailed(status, "missing_access_token")
        }

        var decoded = decodeBase64URLJSON(bundle.effectiveBlob) ?? [:]
        var mutatedBlob = false
        if let newRefresh = json["refresh_token"] as? String,
           !newRefresh.isEmpty,
           newRefresh != bundle.refreshToken {
            decoded[oauthPlan.refreshField] = newRefresh
            mutatedBlob = true
        }

        var accountID = bundle.initialAccountID
        if let idToken = json["id_token"] as? String {
            let claims = decodeJWTPayload(idToken)
            if let acctField = oauthPlan.accountField,
               let claimAcct = extractAccountID(from: claims),
               !claimAcct.isEmpty,
               claimAcct != accountID {
                accountID = claimAcct
                decoded[acctField] = claimAcct
                mutatedBlob = true
            }
            if let emailField = oauthPlan.emailField,
               let claimEmail = claims?["email"] as? String,
               !claimEmail.isEmpty,
               claimEmail != (decoded[emailField] as? String) {
                decoded[emailField] = claimEmail
                mutatedBlob = true
            }
        }

        var latestBlob = bundle.effectiveBlob
        if mutatedBlob, let reencoded = encodeBase64URLJSON(decoded) {
            latestBlob = reencoded
        }

        let expiresAt: Date?
        if let expSec = json["expires_in"] as? Double, expSec > 0 {
            expiresAt = now.addingTimeInterval(expSec)
        } else if let expInt = json["expires_in"] as? Int, expInt > 0 {
            expiresAt = now.addingTimeInterval(TimeInterval(expInt))
        } else if let jwtExp = decodeJWTPayload(accessToken)?["exp"] as? Double {
            expiresAt = Date(timeIntervalSince1970: jwtExp)
        } else {
            expiresAt = nil
        }

        let credential = ResolvedCredential(
            accessToken: accessToken,
            accountID: accountID,
            isSIWC: bundle.isSIWC,
            apiBaseURL: bundle.apiBaseURL,
            latestBlob: latestBlob
        )
        return RefreshOutcome(
            credential: credential,
            latestBlob: latestBlob,
            mutatedBlob: mutatedBlob,
            expiresAt: expiresAt
        )
    }

    static func decodeBase64URLJSON(_ value: String) -> [String: Any]? {
        var padded = value
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let rem = padded.count % 4
        if rem != 0 {
            padded += String(repeating: "=", count: 4 - rem)
        }
        guard let data = Data(base64Encoded: padded),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return obj
    }

    static func encodeBase64URLJSON(_ dict: [String: Any]) -> String? {
        guard let data = try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys]) else {
            return nil
        }
        return data.base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    private static func decodeJWTPayload(_ token: String) -> [String: Any]? {
        let parts = token.split(separator: ".")
        guard parts.count >= 2 else { return nil }
        return decodeBase64URLJSON(String(parts[1]))
    }

    private static func extractAccountID(from claims: [String: Any]?) -> String? {
        guard let claims else { return nil }
        if let auth = claims["https://api.openai.com/auth"] as? [String: Any],
           let acct = auth["chatgpt_account_id"] as? String, !acct.isEmpty {
            return acct
        }
        if let acct = claims["chatgpt_account_id"] as? String, !acct.isEmpty {
            return acct
        }
        return nil
    }

    private static func extractOAuthErrorCode(_ data: Data) -> String {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return "" }
        if let s = obj["error"] as? String { return s }
        if let nested = obj["error"] as? [String: Any], let c = nested["code"] as? String { return c }
        return ""
    }
}

/// Generic declarative executor for `ResolvedLLMPlan`.
/// Supports `chat_completions`, `responses` (SSE + JSON), and `anthropic_messages`,
/// plus `bearer`, `header`, `oauth_refresh` (with single 401 refresh-retry & rotation
/// write-back), and `none` auth — with ZERO provider-ID conditionals.
public struct UniversalLLMExecutor: Sendable {
    #if canImport(Security)
    public static let shared = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache(persistentStore: KeychainOAuthAccessTokenStore()))
    #else
    public static let shared = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())
    #endif

    public let tokenCache: OAuthRefreshTokenCache
    private let retrySleep: @Sendable (UInt64) async throws -> Void
    private static let maxTransientRetries = 2

    public init(
        tokenCache: OAuthRefreshTokenCache = OAuthRefreshTokenCache(),
        retrySleep: (@Sendable (UInt64) async throws -> Void)? = nil
    ) {
        self.tokenCache = tokenCache
        self.retrySleep = retrySleep ?? { nanoseconds in
            try await Task.sleep(nanoseconds: nanoseconds)
        }
    }

    /// Quietly warms/refreshes an OAuth access token during speech so Stop does not stall on auth.
    public func prewarmOAuth(
        plan: ResolvedLLMPlan,
        secret: String,
        onRotatedSecret: (@Sendable (String) -> Void)? = nil,
        session: URLSession = .shared
    ) async {
        guard plan.auth.kind == "oauth_refresh", let oauth = plan.auth.oauth else { return }
        let trimmed = secret.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        _ = try? await tokenCache.resolve(
            cacheKey: oauthCacheKey(plan: plan, secret: trimmed),
            storedBlob: trimmed,
            oauthPlan: oauth,
            forceRefresh: false,
            session: session,
            requestTimeout: 4.0,
            onRotatedSecret: onRotatedSecret
        )
    }

    public func execute(
        plan: ResolvedLLMPlan,
        secret: String,
        system: String,
        user: String,
        prediction: String? = nil,
        onDelta: (@Sendable (String) -> Void)? = nil,
        onRotatedSecret: (@Sendable (String) -> Void)? = nil,
        session: URLSession = .shared,
        taskDelegate: (any URLSessionTaskDelegate)? = nil
    ) async throws -> String {
        guard ["chat_completions", "responses", "anthropic_messages"].contains(plan.wireAPI) else {
            throw UniversalLLMError.unsupportedWireAPI(plan.wireAPI)
        }
        guard ["none", "bearer", "header", "oauth_refresh"].contains(plan.auth.kind) else {
            throw UniversalLLMError.unsupportedAuthKind(plan.auth.kind)
        }
        guard let url = URL(string: plan.endpoint) else {
            throw UniversalLLMError.badEndpoint
        }
        let trimmedSecret = secret.trimmingCharacters(in: .whitespacesAndNewlines)
        if !plan.keyOptional && plan.auth.kind != "none" && trimmedSecret.isEmpty {
            throw UniversalLLMError.missingCredential
        }

        return try await executeWithAuthRetry(
            url: url,
            plan: plan,
            secret: trimmedSecret,
            system: system,
            user: user,
            prediction: prediction,
            onDelta: onDelta,
            onRotatedSecret: onRotatedSecret,
            session: session,
            taskDelegate: taskDelegate,
            allowExtras: true,
            allowPrediction: true,
            allowReasoningEffort: true,
            forceOAuthRefresh: false
        )
    }

    private struct ReasoningBudgetExhaustedError: Error {}

    private static func makeFreshRetrySession(copying base: URLSession) -> URLSession {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.waitsForConnectivity = false
        cfg.timeoutIntervalForRequest = base.configuration.timeoutIntervalForRequest
        cfg.protocolClasses = base.configuration.protocolClasses
        cfg.httpAdditionalHeaders = base.configuration.httpAdditionalHeaders
        return URLSession(configuration: cfg)
    }

    private func executeWithAuthRetry(
        url: URL,
        plan: ResolvedLLMPlan,
        secret: String,
        system: String,
        user: String,
        prediction: String?,
        onDelta: (@Sendable (String) -> Void)?,
        onRotatedSecret: (@Sendable (String) -> Void)?,
        session: URLSession,
        taskDelegate: (any URLSessionTaskDelegate)? = nil,
        allowExtras: Bool,
        allowPrediction: Bool,
        allowReasoningEffort: Bool,
        allowMaxTokensCap: Bool = true,
        forceOAuthRefresh: Bool,
        transientAttempt: Int = 0
    ) async throws -> String {
        let useStream = plan.streamRequired || (onDelta != nil && plan.wireAPI != "anthropic_messages")
        let body = buildRequestBody(
            plan: plan,
            system: system,
            user: user,
            prediction: allowPrediction ? prediction : nil,
            stream: useStream,
            allowExtras: allowExtras,
            allowReasoningEffort: allowReasoningEffort,
            allowMaxTokensCap: allowMaxTokensCap
        )
        var req = URLRequest(url: url, timeoutInterval: 25)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let headers = plan.headers {
            for (k, v) in headers {
                req.setValue(v, forHTTPHeaderField: k)
            }
        }
        let latestSecret = try await attachAuth(
            to: &req,
            plan: plan,
            secret: secret,
            forceRefresh: forceOAuthRefresh,
            session: session,
            onRotatedSecret: onRotatedSecret
        )
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let emittedAnyDelta = AtomicBoolFlag()
        let wrappedOnDelta: (@Sendable (String) -> Void)? = onDelta.map { callback in
            { text in
                emittedAnyDelta.setTrue()
                callback(text)
            }
        }

        do {
            if useStream {
                return try await performStreaming(
                    request: req,
                    plan: plan,
                    onDelta: wrappedOnDelta,
                    session: session,
                    taskDelegate: taskDelegate
                )
            } else {
                return try await performNonStreaming(
                    request: req,
                    plan: plan,
                    session: session,
                    taskDelegate: taskDelegate
                )
            }
        } catch is ReasoningBudgetExhaustedError {
            if allowMaxTokensCap {
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: latestSecret,
                    system: system,
                    user: user,
                    prediction: prediction,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    taskDelegate: taskDelegate,
                    allowExtras: allowExtras,
                    allowPrediction: allowPrediction,
                    allowReasoningEffort: allowReasoningEffort,
                    allowMaxTokensCap: false,
                    forceOAuthRefresh: forceOAuthRefresh,
                    transientAttempt: transientAttempt
                )
            }
            if useStream {
                throw UniversalLLMError.emptyStream
            }
            return ""
        } catch let httpErr as HTTPStatusWithRetryAfter {
            let status = httpErr.status
            let detail = httpErr.detail
            if status == 401,
               plan.auth.kind == "oauth_refresh",
               !forceOAuthRefresh {
                await tokenCache.invalidate(cacheKey: oauthCacheKey(plan: plan, secret: latestSecret))
                if latestSecret != secret {
                    await tokenCache.invalidate(cacheKey: oauthCacheKey(plan: plan, secret: secret))
                }
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: latestSecret,
                    system: system,
                    user: user,
                    prediction: prediction,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    taskDelegate: taskDelegate,
                    allowExtras: allowExtras,
                    allowPrediction: allowPrediction,
                    allowReasoningEffort: allowReasoningEffort,
                    allowMaxTokensCap: allowMaxTokensCap,
                    forceOAuthRefresh: true,
                    transientAttempt: transientAttempt
                )
            }
            if !emittedAnyDelta.get(),
               transientAttempt < Self.maxTransientRetries,
               TransientHTTPRetry.isRetryableHTTPStatus(status, detail: detail),
               let delayNs = TransientHTTPRetry.delayNanoseconds(
                   attempt: transientAttempt + 1,
                   retryAfterHeader: httpErr.retryAfter
               ) {
                try await retrySleep(delayNs)
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: latestSecret,
                    system: system,
                    user: user,
                    prediction: prediction,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    taskDelegate: taskDelegate,
                    allowExtras: allowExtras,
                    allowPrediction: allowPrediction,
                    allowReasoningEffort: allowReasoningEffort,
                    allowMaxTokensCap: allowMaxTokensCap,
                    forceOAuthRefresh: forceOAuthRefresh,
                    transientAttempt: transientAttempt + 1
                )
            }
            if status == 400 || status == 422 {
                let lowerDetail = detail.lowercased()
                let isReasoningRejection = allowReasoningEffort
                    && Self.isReasoningModel(plan.model)
                    && (lowerDetail.contains("reasoning_effort")
                        || lowerDetail.contains("reasoning.effort")
                        || lowerDetail.contains("\"reasoning\"")
                        || lowerDetail.contains("reasoning")
                        || lowerDetail.contains("unsupported value"))
                if isReasoningRejection {
                    return try await executeWithAuthRetry(
                        url: url,
                        plan: plan,
                        secret: latestSecret,
                        system: system,
                        user: user,
                        prediction: prediction,
                        onDelta: onDelta,
                        onRotatedSecret: onRotatedSecret,
                        session: session,
                        taskDelegate: taskDelegate,
                        allowExtras: allowExtras,
                        allowPrediction: allowPrediction,
                        allowReasoningEffort: false,
                        allowMaxTokensCap: allowMaxTokensCap,
                        forceOAuthRefresh: forceOAuthRefresh,
                        transientAttempt: transientAttempt
                    )
                }
                let isParamRejection = lowerDetail.contains("extra")
                    || lowerDetail.contains("prediction")
                    || lowerDetail.contains("unknown")
                    || lowerDetail.contains("unrecognized")
                    || lowerDetail.contains("unsupported")
                    || lowerDetail.contains("not allowed")
                    || lowerDetail.contains("invalid")
                if isParamRejection && ((allowExtras && !(plan.extraBodyJSON ?? "").isEmpty) || (allowPrediction && prediction != nil && plan.supportsPredictedOutputs)) {
                    return try await executeWithAuthRetry(
                        url: url,
                        plan: plan,
                        secret: latestSecret,
                        system: system,
                        user: user,
                        prediction: nil,
                        onDelta: onDelta,
                        onRotatedSecret: onRotatedSecret,
                        session: session,
                        taskDelegate: taskDelegate,
                        allowExtras: false,
                        allowPrediction: false,
                        allowReasoningEffort: allowReasoningEffort,
                        allowMaxTokensCap: allowMaxTokensCap,
                        forceOAuthRefresh: forceOAuthRefresh,
                        transientAttempt: transientAttempt
                    )
                }
            }
            throw httpErr.publicError
        } catch let err as UniversalLLMError {
            throw err
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if TransientHTTPRetry.isCancellationError(error) {
                if error is CancellationError { throw CancellationError() }
                throw error
            }
            if !emittedAnyDelta.get(),
               transientAttempt < Self.maxTransientRetries,
               TransientHTTPRetry.isRetryableTransportError(error, url: url) {
                if transientAttempt == 0 && TransientHTTPRetry.isImmediateSocketDrop(error) {
                    let freshSession = Self.makeFreshRetrySession(copying: session)
                    defer { freshSession.finishTasksAndInvalidate() }
                    return try await executeWithAuthRetry(
                        url: url,
                        plan: plan,
                        secret: latestSecret,
                        system: system,
                        user: user,
                        prediction: prediction,
                        onDelta: onDelta,
                        onRotatedSecret: onRotatedSecret,
                        session: freshSession,
                        taskDelegate: taskDelegate,
                        allowExtras: allowExtras,
                        allowPrediction: allowPrediction,
                        allowReasoningEffort: allowReasoningEffort,
                        allowMaxTokensCap: allowMaxTokensCap,
                        forceOAuthRefresh: forceOAuthRefresh,
                        transientAttempt: transientAttempt + 1
                    )
                }
                if let delayNs = TransientHTTPRetry.delayNanoseconds(
                    attempt: transientAttempt + 1,
                    retryAfterHeader: nil
                ) {
                    try await retrySleep(delayNs)
                    let freshSession = Self.makeFreshRetrySession(copying: session)
                    defer { freshSession.finishTasksAndInvalidate() }
                    return try await executeWithAuthRetry(
                        url: url,
                        plan: plan,
                        secret: latestSecret,
                        system: system,
                        user: user,
                        prediction: prediction,
                        onDelta: onDelta,
                        onRotatedSecret: onRotatedSecret,
                        session: freshSession,
                        taskDelegate: taskDelegate,
                        allowExtras: allowExtras,
                        allowPrediction: allowPrediction,
                        allowReasoningEffort: allowReasoningEffort,
                        allowMaxTokensCap: allowMaxTokensCap,
                        forceOAuthRefresh: forceOAuthRefresh,
                        transientAttempt: transientAttempt + 1
                    )
                }
            }
            if useStream && !plan.streamRequired && !emittedAnyDelta.get() && !TransientHTTPRetry.isOfflineError(error) && !TransientHTTPRetry.isCancellationError(error) {
                // Seamless fallback to standard non-streaming POST if a proxy/network drops SSE.
                let fallbackBody = buildRequestBody(
                    plan: plan,
                    system: system,
                    user: user,
                    prediction: nil,
                    stream: false,
                    allowExtras: allowExtras,
                    allowReasoningEffort: allowReasoningEffort,
                    allowMaxTokensCap: allowMaxTokensCap
                )
                var fallbackReq = req
                fallbackReq.httpBody = try JSONSerialization.data(withJSONObject: fallbackBody)
                do {
                    return try await performNonStreaming(request: fallbackReq, plan: plan, session: session, taskDelegate: taskDelegate)
                } catch is ReasoningBudgetExhaustedError {
            if allowMaxTokensCap {
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: latestSecret,
                    system: system,
                    user: user,
                    prediction: prediction,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    taskDelegate: taskDelegate,
                    allowExtras: allowExtras,
                    allowPrediction: allowPrediction,
                    allowReasoningEffort: allowReasoningEffort,
                    allowMaxTokensCap: false,
                    forceOAuthRefresh: forceOAuthRefresh,
                    transientAttempt: transientAttempt
                )
            }
            if useStream {
                throw UniversalLLMError.emptyStream
            }
            return ""
        } catch let httpErr as HTTPStatusWithRetryAfter {
                    throw httpErr.publicError
                }
            }
            throw error
        }
    }

    private func oauthCacheKey(plan: ResolvedLLMPlan, secret: String) -> String {
        let ep = plan.auth.oauth?.tokenEndpoint ?? ""
        let cid = plan.auth.oauth?.clientID ?? ""
        var discriminator = ""
        if let oauth = plan.auth.oauth,
           let decoded = OAuthRefreshTokenCache.decodeBase64URLJSON(secret) {
            let acct = oauth.accountField.flatMap { decoded[$0] as? String } ?? ""
            let email = oauth.emailField.flatMap { decoded[$0] as? String } ?? ""
            if !acct.isEmpty || !email.isEmpty {
                discriminator = "\(acct)|\(email.lowercased())"
            }
        }
        if discriminator.isEmpty {
            discriminator = String(secret.prefix(24))
        }
        return "\(plan.preset)|\(ep)|\(cid)|\(discriminator)"
    }

    @discardableResult
    private func attachAuth(
        to request: inout URLRequest,
        plan: ResolvedLLMPlan,
        secret: String,
        forceRefresh: Bool,
        session: URLSession,
        onRotatedSecret: (@Sendable (String) -> Void)?
    ) async throws -> String {
        switch plan.auth.kind {
        case "none":
            return secret
        case "header":
            if !secret.isEmpty, let name = plan.auth.headerName, !name.isEmpty {
                request.setValue(secret, forHTTPHeaderField: name)
            }
            return secret
        case "oauth_refresh":
            guard let oauth = plan.auth.oauth else {
                throw UniversalLLMError.invalidOAuthSession
            }
            let cred = try await tokenCache.resolve(
                cacheKey: oauthCacheKey(plan: plan, secret: secret),
                storedBlob: secret,
                oauthPlan: oauth,
                forceRefresh: forceRefresh,
                session: session,
                onRotatedSecret: onRotatedSecret
            )
            request.setValue("Bearer \(cred.accessToken)", forHTTPHeaderField: "Authorization")
            if !cred.isSIWC,
               let acctHeader = oauth.accountHeader, !acctHeader.isEmpty,
               let acctID = cred.accountID, !acctID.isEmpty {
                request.setValue(acctID, forHTTPHeaderField: acctHeader)
            }
            return cred.latestBlob ?? secret
        case "bearer":
            if !secret.isEmpty {
                request.setValue("Bearer \(secret)", forHTTPHeaderField: "Authorization")
            }
            return secret
        default:
            throw UniversalLLMError.unsupportedAuthKind(plan.auth.kind)
        }
    }

    private func buildRequestBody(
        plan: ResolvedLLMPlan,
        system: String,
        user: String,
        prediction: String?,
        stream: Bool,
        allowExtras: Bool,
        allowReasoningEffort: Bool,
        allowMaxTokensCap: Bool = true
    ) -> [String: Any] {
        var body: [String: Any] = [:]
        if allowExtras,
           !plan.bareBody,
           let rawExtra = plan.extraBodyJSON,
           let data = rawExtra.data(using: .utf8),
           let extraDict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            for (k, v) in extraDict {
                body[k] = v
            }
        }

        switch plan.wireAPI {
        case "responses":
            let instructions = system.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "Process the input and return only the final answer."
                : system
            let input: [[String: Any]] = [["role": "user", "content": user]]
            if plan.bareBody {
                var bare: [String: Any] = [
                    "model": plan.model,
                    "instructions": instructions,
                    "input": input,
                    "store": false,
                    "stream": true,
                ]
                if allowReasoningEffort,
                   Self.isReasoningModel(plan.model),
                   let effort = Self.defaultReasoningEffort(for: plan.model) {
                    bare["reasoning"] = ["effort": effort]
                }
                return bare
            }
            body["model"] = plan.model
            body["instructions"] = instructions
            body["input"] = input
            body["store"] = false
            body["max_output_tokens"] = 2048
            if allowReasoningEffort,
               Self.isReasoningModel(plan.model),
               body["reasoning"] == nil,
               let effort = Self.defaultReasoningEffort(for: plan.model) {
                body["reasoning"] = ["effort": effort]
            }
            if stream {
                body["stream"] = true
            }
            return body

        case "anthropic_messages":
            body["model"] = plan.model
            body["max_tokens"] = 2048
            if !system.isEmpty {
                if system.count >= 1500 {
                    body["system"] = [[
                        "type": "text",
                        "text": system,
                        "cache_control": ["type": "ephemeral"],
                    ]]
                } else {
                    body["system"] = system
                }
            }
            body["messages"] = [["role": "user", "content": user]]
            return body

        case "chat_completions":
            body["model"] = plan.model
            body["messages"] = [
                ["role": "system", "content": system],
                ["role": "user", "content": user],
            ]
            let isReasoning = Self.isReasoningModel(plan.model)
            let usingPrediction = !isReasoning && prediction != nil && plan.supportsPredictedOutputs
            let maxField = (plan.maxTokensField?.isEmpty == false) ? (plan.maxTokensField ?? "max_tokens") : "max_tokens"
            if isReasoning {
                if allowReasoningEffort,
                   body["reasoning_effort"] == nil,
                   let effort = Self.defaultReasoningEffort(for: plan.model) {
                    body["reasoning_effort"] = effort
                }
            } else if usingPrediction, let prediction {
                body.removeValue(forKey: "max_tokens")
                body.removeValue(forKey: "max_completion_tokens")
                body.removeValue(forKey: maxField)
                body["temperature"] = 0.1
                body["prediction"] = ["type": "content", "content": prediction]
            } else {
                body["temperature"] = 0.1
            }
            // Match upstream Go internal/llm/openai.go: never inject a hardcoded 2048 cap on
            // chat_completions; if an explicit extraBodyJSON cap exhausted reasoning, strip it on retry.
            if !allowMaxTokensCap {
                body.removeValue(forKey: "max_tokens")
                body.removeValue(forKey: "max_completion_tokens")
                body.removeValue(forKey: maxField)
            }
            if stream {
                body["stream"] = true
            }
            return body
        default:
            return body
        }
    }

    private func performStreaming(
        request: URLRequest,
        plan: ResolvedLLMPlan,
        onDelta: (@Sendable (String) -> Void)?,
        session: URLSession,
        taskDelegate: (any URLSessionTaskDelegate)? = nil
    ) async throws -> String {
        let (bytes, response) = try await session.bytes(for: request, delegate: taskDelegate)
        let httpResp = response as? HTTPURLResponse
        let status = httpResp?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            var errText = ""
            for try await line in bytes.lines {
                errText += line
                errText += "\n"
                if errText.count >= 4096 { break }
            }
            throw HTTPStatusWithRetryAfter(
                status: status,
                detail: Self.extractHTTPErrorDetail(from: errText),
                retryAfter: httpResp?.value(forHTTPHeaderField: "Retry-After")
            )
        }

        if plan.wireAPI == "responses" {
            return try await parseResponsesSSE(bytes: bytes, onDelta: onDelta)
        }
        return try await parseChatCompletionsSSE(bytes: bytes, onDelta: onDelta)
    }

    private func parseChatCompletionsSSE(
        bytes: URLSession.AsyncBytes,
        onDelta: (@Sendable (String) -> Void)?
    ) async throws -> String {
        struct StreamChunk: Decodable {
            struct Choice: Decodable {
                struct Delta: Decodable {
                    var content: String?
                    var reasoning_content: String?
                    var reasoning: String?
                }
                var delta: Delta?
                var finish_reason: String?
            }
            var choices: [Choice]?
        }
        var full = ""
        var sawReasoning = false
        var finishReason = ""
        let decoder = JSONDecoder()
        for try await line in bytes.lines {
            try Task.checkCancellation()
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("data:") else { continue }
            let payload = trimmed.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let chunk = try? decoder.decode(StreamChunk.self, from: data),
                  let choice = chunk.choices?.first else {
                continue
            }
            if let reason = choice.finish_reason, !reason.isEmpty {
                finishReason = reason
            }
            if let r = choice.delta?.reasoning_content, !r.isEmpty {
                sawReasoning = true
            } else if let r = choice.delta?.reasoning, !r.isEmpty {
                sawReasoning = true
            }
            if let delta = choice.delta?.content, !delta.isEmpty {
                full += delta
                let preview = LLMOutputSanitizer.sanitizeStreamingPreview(full)
                if !preview.isEmpty {
                    onDelta?(preview)
                }
            }
        }
        let cleaned = LLMOutputSanitizer.stripLeadingThinkingAndProtocol(full).trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.isEmpty {
            if finishReason == "length" || sawReasoning {
                throw ReasoningBudgetExhaustedError()
            }
            throw UniversalLLMError.emptyStream
        }
        return cleaned
    }

    private func parseResponsesSSE(
        bytes: URLSession.AsyncBytes,
        onDelta: (@Sendable (String) -> Void)?
    ) async throws -> String {
        var full = ""
        var completedFallback = ""
        for try await line in bytes.lines {
            try Task.checkCancellation()
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("data:") else { continue }
            let payload = trimmed.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let event = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let type = event["type"] as? String else {
                continue
            }
            switch type {
            case "response.output_text.delta":
                if let delta = event["delta"] as? String, !delta.isEmpty {
                    full += delta
                    onDelta?(full)
                }
            case "response.output_text.done":
                if full.isEmpty, let text = event["text"] as? String, !text.isEmpty {
                    full = text
                    onDelta?(full)
                }
            case "response.completed", "response.incomplete":
                if let resp = event["response"] as? [String: Any] {
                    completedFallback = Self.extractResponsesOutputText(from: resp)
                }
            case "response.failed":
                let respErr = (event["response"] as? [String: Any])?["error"] as? [String: Any]
                let msg = (respErr?["message"] as? String) ?? "response failed"
                throw UniversalLLMError.httpStatus(500, msg)
            case "error":
                let msg = (event["message"] as? String) ?? ((event["error"] as? [String: Any])?["message"] as? String) ?? "stream error"
                throw UniversalLLMError.httpStatus(500, msg)
            default:
                break
            }
        }
        let final = full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? completedFallback : full
        guard !final.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw UniversalLLMError.emptyStream
        }
        return final
    }

    private func performNonStreaming(
        request: URLRequest,
        plan: ResolvedLLMPlan,
        session: URLSession,
        taskDelegate: (any URLSessionTaskDelegate)? = nil
    ) async throws -> String {
        let (data, response) = try await session.data(for: request, delegate: taskDelegate)
        let httpResp = response as? HTTPURLResponse
        let status = httpResp?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let raw = String(data: data.prefix(4096), encoding: .utf8) ?? ""
            throw HTTPStatusWithRetryAfter(
                status: status,
                detail: Self.extractHTTPErrorDetail(from: raw),
                retryAfter: httpResp?.value(forHTTPHeaderField: "Retry-After")
            )
        }
        switch plan.wireAPI {
        case "responses":
            guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return ""
            }
            return Self.extractResponsesOutputText(from: obj).trimmingCharacters(in: .whitespacesAndNewlines)
        case "anthropic_messages":
            struct Reply: Decodable {
                struct Block: Decodable { var type: String?; var text: String? }
                var content: [Block]?
            }
            let decoded = try JSONDecoder().decode(Reply.self, from: data)
            return decoded.content?
                .filter { $0.type == nil || $0.type == "text" }
                .compactMap(\.text)
                .joined()
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        case "chat_completions":
            struct Reply: Decodable {
                struct Choice: Decodable {
                    struct Message: Decodable {
                        var content: String?
                        var reasoning_content: String?
                        var reasoning: String?
                    }
                    var message: Message?
                    var finish_reason: String?
                }
                var choices: [Choice]?
            }
            let decoded = try JSONDecoder().decode(Reply.self, from: data)
            let choice = decoded.choices?.first
            let rawContent = choice?.message?.content ?? ""
            let cleaned = LLMOutputSanitizer.stripLeadingThinkingAndProtocol(rawContent).trimmingCharacters(in: .whitespacesAndNewlines)
            if cleaned.isEmpty {
                let hasReasoning = !(choice?.message?.reasoning_content ?? "").isEmpty
                    || !(choice?.message?.reasoning ?? "").isEmpty
                if choice?.finish_reason == "length" || hasReasoning {
                    throw ReasoningBudgetExhaustedError()
                }
            }
            return cleaned
        default:
            throw UniversalLLMError.unsupportedWireAPI(plan.wireAPI)
        }
    }

    private static func extractResponsesOutputText(from response: [String: Any]) -> String {
        guard let output = response["output"] as? [[String: Any]] else { return "" }
        var pieces: [String] = []
        for item in output {
            guard let content = item["content"] as? [[String: Any]] else { continue }
            for block in content {
                if (block["type"] as? String) == "output_text",
                   let text = block["text"] as? String {
                    pieces.append(text)
                }
            }
        }
        return pieces.joined()
    }

    private static func isReasoningModel(_ model: String) -> Bool {
        let base = normalizedModelID(model)
        return base.hasPrefix("gpt-5") || base.hasPrefix("gpt-6") || base.hasPrefix("o1") || base.hasPrefix("o3") || base.hasPrefix("o4")
    }

    private static func normalizedModelID(_ model: String) -> String {
        let lower = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let slash = lower.lastIndex(of: "/") {
            return String(lower[lower.index(after: slash)...])
        }
        return lower
    }

    /// Selects the lowest-latency supported `reasoning_effort` per OpenAI model family.
    /// `gpt-5.1` and newer (including `gpt-5.4-mini`) reject `"minimal"` and expect `"none"`.
    internal static func defaultReasoningEffort(for model: String) -> String? {
        let m = normalizedModelID(model)
        if m == "gpt-5-pro" || m.hasPrefix("gpt-5-pro-")
            || m == "gpt-5.2-pro" || m.hasPrefix("gpt-5.2-pro-")
            || m == "gpt-5.2-codex" || m.hasPrefix("gpt-5.2-codex-") {
            return nil
        }
        if m.hasPrefix("gpt-5."), m.count >= 7 {
            let minor = m[m.index(m.startIndex, offsetBy: 6)]
            if minor >= "1" && minor <= "9" {
                return "none"
            }
        }
        if m == "gpt-6-pro" || m.hasPrefix("gpt-6-pro-") {
            return nil
        }
        if m == "gpt-6" || m.hasPrefix("gpt-6-") || m.hasPrefix("gpt-6.") {
            return "none"
        }
        if m == "gpt-5" || m.hasPrefix("gpt-5-") {
            return "minimal"
        }
        if m.hasPrefix("o1") || m.hasPrefix("o3") || m.hasPrefix("o4") {
            return "low"
        }
        return nil
    }

    /// Extracts a clean, single-line human-readable error message from JSON API errors
    /// (up to 400 characters) instead of returning truncated pretty-printed JSON braces.
    public static func extractHTTPErrorDetail(from raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if let data = trimmed.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let errDict = obj["error"] as? [String: Any],
               let msg = errDict["message"] as? String {
                let clean = msg.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty { return String(clean.prefix(400)) }
            }
            if let errStr = obj["error"] as? String {
                let clean = errStr.trimmingCharacters(in: .whitespacesAndNewlines)
                if !clean.isEmpty { return String(clean.prefix(400)) }
            }
            for key in ["message", "detail"] {
                if let str = obj[key] as? String {
                    let clean = str.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !clean.isEmpty { return String(clean.prefix(400)) }
                }
            }
        }
        let collapsed = trimmed
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        return String(collapsed.prefix(400))
    }
}
