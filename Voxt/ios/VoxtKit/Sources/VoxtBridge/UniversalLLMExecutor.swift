import Foundation

public enum UniversalLLMError: Error, LocalizedError, Sendable {
    case badEndpoint
    case unsupportedWireAPI(String)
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

/// Thread-safe in-memory OAuth2 access-token cache that exchanges a stored
/// base64url-encoded JSON session blob (refresh token + optional account/email)
/// for a short-lived Bearer token according to a declarative `LLMOAuthRefreshPlan`.
public actor OAuthRefreshTokenCache {
    public struct ResolvedCredential: Sendable {
        public let accessToken: String
        public let accountID: String?
        public let isSIWC: Bool
        public let apiBaseURL: String?

        public init(accessToken: String, accountID: String?, isSIWC: Bool = false, apiBaseURL: String? = nil) {
            self.accessToken = accessToken
            self.accountID = accountID
            self.isSIWC = isSIWC
            self.apiBaseURL = apiBaseURL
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

    private var entries: [String: CachedEntry] = [:]

    public init() {}

    public func invalidate(cacheKey: String) {
        entries.removeValue(forKey: cacheKey)
    }

    public func resolve(
        cacheKey: String,
        storedBlob: String,
        oauthPlan: LLMOAuthRefreshPlan,
        forceRefresh: Bool,
        session: URLSession,
        onRotatedSecret: (@Sendable (String) -> Void)?
    ) async throws -> ResolvedCredential {
        let now = Date()
        if !forceRefresh,
           let cached = entries[cacheKey],
           cached.sourceBlob == storedBlob,
           !cached.accessToken.isEmpty,
           (cached.expiresAt == nil || now.addingTimeInterval(60) < cached.expiresAt!) {
            return ResolvedCredential(
                accessToken: cached.accessToken,
                accountID: cached.accountID,
                isSIWC: cached.isSIWC,
                apiBaseURL: cached.apiBaseURL
            )
        }

        guard var decoded = Self.decodeBase64URLJSON(storedBlob),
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

        var req = URLRequest(url: tokenURL, timeoutInterval: 20)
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

        let (data, response) = try await session.data(for: req)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let code = Self.extractOAuthErrorCode(data)
            throw UniversalLLMError.oauthRefreshFailed(status, code)
        }

        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let accessToken = json["access_token"] as? String,
              !accessToken.isEmpty else {
            throw UniversalLLMError.oauthRefreshFailed(status, "missing_access_token")
        }

        var mutatedBlob = false
        if let newRefresh = json["refresh_token"] as? String,
           !newRefresh.isEmpty,
           newRefresh != refreshToken {
            decoded[oauthPlan.refreshField] = newRefresh
            mutatedBlob = true
        }

        var accountID = oauthPlan.accountField.flatMap { decoded[$0] as? String }
        if let idToken = json["id_token"] as? String {
            let claims = Self.decodeJWTPayload(idToken)
            if let acctField = oauthPlan.accountField,
               let claimAcct = Self.extractAccountID(from: claims),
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

        var latestBlob = storedBlob
        if mutatedBlob, let reencoded = Self.encodeBase64URLJSON(decoded) {
            latestBlob = reencoded
            onRotatedSecret?(reencoded)
        }

        let expiresAt: Date?
        if let expSec = json["expires_in"] as? Double, expSec > 0 {
            expiresAt = now.addingTimeInterval(expSec)
        } else if let expInt = json["expires_in"] as? Int, expInt > 0 {
            expiresAt = now.addingTimeInterval(TimeInterval(expInt))
        } else if let jwtExp = Self.decodeJWTPayload(accessToken)?["exp"] as? Double {
            expiresAt = Date(timeIntervalSince1970: jwtExp)
        } else {
            expiresAt = nil
        }

        entries[cacheKey] = CachedEntry(
            sourceBlob: latestBlob,
            accessToken: accessToken,
            accountID: accountID,
            isSIWC: isSIWC,
            apiBaseURL: apiBaseURL,
            expiresAt: expiresAt
        )
        return ResolvedCredential(
            accessToken: accessToken,
            accountID: accountID,
            isSIWC: isSIWC,
            apiBaseURL: apiBaseURL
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
    public static let shared = UniversalLLMExecutor(tokenCache: OAuthRefreshTokenCache())

    public let tokenCache: OAuthRefreshTokenCache

    public init(tokenCache: OAuthRefreshTokenCache = OAuthRefreshTokenCache()) {
        self.tokenCache = tokenCache
    }

    /// Synthesizes a minimal fallback plan when reading a legacy pre-Build-108 config
    /// that did not yet include `llmPlan`.
    public static func fallbackPlan(
        preset: String,
        baseURL: String,
        model: String,
        keyOptional: Bool
    ) -> ResolvedLLMPlan {
        let trimmed = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let stripped = trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        let endpoint = stripped.hasSuffix("/chat/completions") ? stripped : "\(stripped)/chat/completions"
        return ResolvedLLMPlan(
            preset: preset,
            model: model,
            wireAPI: "chat_completions",
            endpoint: endpoint,
            auth: LLMAuthPlan(kind: "bearer"),
            keyOptional: keyOptional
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
        session: URLSession = .shared
    ) async throws -> String {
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
            allowExtras: true,
            allowPrediction: true,
            forceOAuthRefresh: false
        )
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
        allowExtras: Bool,
        allowPrediction: Bool,
        forceOAuthRefresh: Bool
    ) async throws -> String {
        let useStream = plan.streamRequired || (onDelta != nil && plan.wireAPI != "anthropic_messages")
        let body = buildRequestBody(
            plan: plan,
            system: system,
            user: user,
            prediction: allowPrediction ? prediction : nil,
            stream: useStream,
            allowExtras: allowExtras
        )
        var req = URLRequest(url: url, timeoutInterval: 25)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if let headers = plan.headers {
            for (k, v) in headers {
                req.setValue(v, forHTTPHeaderField: k)
            }
        }
        try await attachAuth(
            to: &req,
            plan: plan,
            secret: secret,
            forceRefresh: forceOAuthRefresh,
            session: session,
            onRotatedSecret: onRotatedSecret
        )
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        do {
            if useStream {
                return try await performStreaming(
                    request: req,
                    plan: plan,
                    onDelta: onDelta,
                    session: session
                )
            } else {
                return try await performNonStreaming(
                    request: req,
                    plan: plan,
                    session: session
                )
            }
        } catch let err as UniversalLLMError {
            if case .httpStatus(401, _) = err,
               plan.auth.kind == "oauth_refresh",
               !forceOAuthRefresh {
                await tokenCache.invalidate(cacheKey: oauthCacheKey(plan: plan, secret: secret))
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: secret,
                    system: system,
                    user: user,
                    prediction: prediction,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    allowExtras: allowExtras,
                    allowPrediction: allowPrediction,
                    forceOAuthRefresh: true
                )
            }
            if case .httpStatus(let code, _) = err,
               (code == 400 || code == 422),
               (allowExtras && !(plan.extraBodyJSON ?? "").isEmpty) || (allowPrediction && prediction != nil && plan.supportsPredictedOutputs) {
                return try await executeWithAuthRetry(
                    url: url,
                    plan: plan,
                    secret: secret,
                    system: system,
                    user: user,
                    prediction: nil,
                    onDelta: onDelta,
                    onRotatedSecret: onRotatedSecret,
                    session: session,
                    allowExtras: false,
                    allowPrediction: false,
                    forceOAuthRefresh: forceOAuthRefresh
                )
            }
            throw err
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if useStream && !plan.streamRequired {
                // Seamless fallback to standard non-streaming POST if a proxy/network drops SSE.
                let fallbackBody = buildRequestBody(
                    plan: plan,
                    system: system,
                    user: user,
                    prediction: nil,
                    stream: false,
                    allowExtras: false
                )
                var fallbackReq = req
                fallbackReq.httpBody = try JSONSerialization.data(withJSONObject: fallbackBody)
                return try await performNonStreaming(request: fallbackReq, plan: plan, session: session)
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

    private func attachAuth(
        to request: inout URLRequest,
        plan: ResolvedLLMPlan,
        secret: String,
        forceRefresh: Bool,
        session: URLSession,
        onRotatedSecret: (@Sendable (String) -> Void)?
    ) async throws {
        switch plan.auth.kind {
        case "none":
            break
        case "header":
            if !secret.isEmpty, let name = plan.auth.headerName, !name.isEmpty {
                request.setValue(secret, forHTTPHeaderField: name)
            }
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
        default: // "bearer"
            if !secret.isEmpty {
                request.setValue("Bearer \(secret)", forHTTPHeaderField: "Authorization")
            }
        }
    }

    private func buildRequestBody(
        plan: ResolvedLLMPlan,
        system: String,
        user: String,
        prediction: String?,
        stream: Bool,
        allowExtras: Bool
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
                return [
                    "model": plan.model,
                    "instructions": instructions,
                    "input": input,
                    "store": false,
                    "stream": true,
                ]
            }
            body["model"] = plan.model
            body["instructions"] = instructions
            body["input"] = input
            body["store"] = false
            body["max_output_tokens"] = 2048
            if stream {
                body["stream"] = true
            }
            return body

        case "anthropic_messages":
            body["model"] = plan.model
            body["max_tokens"] = 2048
            if !system.isEmpty {
                body["system"] = system
            }
            body["messages"] = [["role": "user", "content": user]]
            return body

        default: // "chat_completions"
            body["model"] = plan.model
            body["messages"] = [
                ["role": "system", "content": system],
                ["role": "user", "content": user],
            ]
            let isReasoning = Self.isReasoningModel(plan.model)
            let usingPrediction = !isReasoning && prediction != nil && plan.supportsPredictedOutputs
            let maxField = (plan.maxTokensField?.isEmpty == false) ? (plan.maxTokensField ?? "max_tokens") : "max_tokens"
            if isReasoning {
                if body["reasoning_effort"] == nil {
                    body["reasoning_effort"] = "minimal"
                }
                body["max_completion_tokens"] = 2048
            } else if usingPrediction, let prediction {
                body["temperature"] = 0.1
                body["prediction"] = ["type": "content", "content": prediction]
            } else {
                body["temperature"] = 0.1
                body[maxField] = 2048
            }
            if stream {
                body["stream"] = true
            }
            return body
        }
    }

    private func performStreaming(
        request: URLRequest,
        plan: ResolvedLLMPlan,
        onDelta: (@Sendable (String) -> Void)?,
        session: URLSession
    ) async throws -> String {
        let (bytes, response) = try await session.bytes(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            var errText = ""
            for try await line in bytes.lines {
                errText += line
                if errText.count >= 200 { break }
            }
            throw UniversalLLMError.httpStatus(status, String(errText.prefix(160)))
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
                struct Delta: Decodable { var content: String? }
                var delta: Delta?
            }
            var choices: [Choice]?
        }
        var full = ""
        for try await line in bytes.lines {
            try Task.checkCancellation()
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.hasPrefix("data:") else { continue }
            let payload = trimmed.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let chunk = try? JSONDecoder().decode(StreamChunk.self, from: data),
                  let delta = chunk.choices?.first?.delta?.content,
                  !delta.isEmpty else {
                continue
            }
            full += delta
            onDelta?(full)
        }
        let cleaned = full.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { throw UniversalLLMError.emptyStream }
        return full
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
        session: URLSession
    ) async throws -> String {
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let detail = String(data: data.prefix(160), encoding: .utf8) ?? ""
            throw UniversalLLMError.httpStatus(status, detail)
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
        default:
            struct Reply: Decodable {
                struct Choice: Decodable {
                    struct Message: Decodable { var content: String? }
                    var message: Message?
                }
                var choices: [Choice]?
            }
            let decoded = try JSONDecoder().decode(Reply.self, from: data)
            return decoded.choices?.first?.message?.content?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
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
        let m = model.lowercased()
        return m.hasPrefix("gpt-5") || m.hasPrefix("o1") || m.hasPrefix("o3") || m.hasPrefix("o4")
    }
}
