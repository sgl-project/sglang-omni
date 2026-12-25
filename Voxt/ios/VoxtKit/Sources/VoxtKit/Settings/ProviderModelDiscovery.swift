import Foundation
import VoxtBridge

/// OpenAI-compatible `GET /models` model discovery helper for custom providers.
/// Works identically with standard OAuth 2.1 Bearer tokens and static API keys.
public enum ProviderModelDiscovery {
    public static let maxDiscoveredModels = 100
    public static let defaultCacheTTL: TimeInterval = 6 * 60 * 60
    private static let cacheDefaultsKey = "voxt.providerModelDiscoveryCache.v1"
    private static let maxCachedEndpoints = 40

    private struct CachedEntry: Codable {
        let models: [String]
        let fetchedAt: Date
    }

    private static func normalizedCacheKey(for baseURL: String) -> String? {
        modelsEndpointURL(from: baseURL)?.absoluteString.lowercased()
    }

    private static func loadCache(defaults: UserDefaults) -> [String: CachedEntry] {
        guard let data = defaults.data(forKey: cacheDefaultsKey),
              let decoded = try? JSONDecoder().decode([String: CachedEntry].self, from: data) else {
            return [:]
        }
        return decoded
    }

    /// Returns cached models immediately (even if stale/offline) for zero-latency UI.
    public static func cachedModels(for baseURL: String, defaults: UserDefaults = .standard) -> [String]? {
        guard let key = normalizedCacheKey(for: baseURL),
              let entry = loadCache(defaults: defaults)[key],
              !entry.models.isEmpty else {
            return nil
        }
        return entry.models
    }

    public static func isCacheFresh(
        for baseURL: String,
        ttl: TimeInterval = defaultCacheTTL,
        now: Date = Date(),
        defaults: UserDefaults = .standard
    ) -> Bool {
        guard let key = normalizedCacheKey(for: baseURL),
              let entry = loadCache(defaults: defaults)[key],
              !entry.models.isEmpty else {
            return false
        }
        return now.timeIntervalSince(entry.fetchedAt) < ttl
    }

    /// Persists discovered models locally; ignores empty arrays so failures never wipe valid cache.
    public static func saveCachedModels(
        _ models: [String],
        for baseURL: String,
        now: Date = Date(),
        defaults: UserDefaults = .standard
    ) {
        let cleaned = Array(models.prefix(maxDiscoveredModels))
        guard !cleaned.isEmpty, let key = normalizedCacheKey(for: baseURL) else { return }
        var cache = loadCache(defaults: defaults)
        cache[key] = CachedEntry(models: cleaned, fetchedAt: now)
        if cache.count > maxCachedEndpoints {
            let trimmedKeys = cache.sorted { $0.value.fetchedAt > $1.value.fetchedAt }
                .prefix(maxCachedEndpoints)
                .map(\.key)
            let keep = Set(trimmedKeys)
            cache = cache.filter { keep.contains($0.key) }
        }
        if let data = try? JSONEncoder().encode(cache) {
            defaults.set(data, forKey: cacheDefaultsKey)
        }
    }

    private static let nonLanguageModelTokens = [
        "embedding",
        "embed",
        "tts",
        "whisper",
        "dall-e",
        "moderation",
        "rerank",
        "transcribe",
        "audio-",
        "native-audio",
        "-live",
        "imagen",
        "veo",
        "aqa",
        "lyria",
        "voxtral",
        "stt-",
        "sensevoice",
        "paraformer",
        "scribe",
        "asr",
    ]

    public static func isLikelySpeechModel(_ id: String) -> Bool {
        SpeechModelCompatibility.isLikelySpeechModel(id)
    }

    public static func isSupportedSpeechModel(_ id: String, forProvider providerID: String) -> Bool {
        SpeechModelCompatibility.isSupportedSpeechModel(id, forProvider: providerID)
    }

    public static func isDatedModelSnapshot(_ id: String) -> Bool {
        SpeechModelCompatibility.isDatedModelSnapshot(id)
    }

    public static func prioritizeCanonicalModels(_ models: [String], defaultModel: String? = nil) -> [String] {
        SpeechModelCompatibility.prioritizeCanonicalModels(models, defaultModel: defaultModel)
    }

    public static func modelsEndpointURL(from rawBaseURL: String) -> URL? {
        var trimmed = rawBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        guard !trimmed.isEmpty, let url = URL(string: trimmed),
              let scheme = url.scheme?.lowercased(),
              let host = url.host?.lowercased(),
              !host.isEmpty else {
            return nil
        }
        let isLoopback = host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "[::1]"
        guard scheme == "https" || (scheme == "http" && isLoopback) else {
            return nil
        }
        guard var comps = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            return nil
        }
        var path = comps.path
        while path.hasSuffix("/") {
            path.removeLast()
        }
        for suffix in ["/chat/completions", "/responses", "/audio/transcriptions", "/speech_to_text", "/models"] {
            if path.lowercased().hasSuffix(suffix) {
                path = String(path.dropLast(suffix.count))
                while path.hasSuffix("/") {
                    path.removeLast()
                }
                break
            }
        }
        if path.isEmpty {
            comps.path = "/v1/models"
        } else {
            comps.path = path + "/models"
        }
        comps.query = nil
        comps.fragment = nil
        return comps.url
    }

    public static func parseModelsResponse(_ data: Data) -> [String] {
        struct ModelItem: Decodable { let id: String }
        struct Envelope: Decodable {
            let data: [ModelItem]?
            let models: [ModelItem]?
        }
        guard let decoded = try? JSONDecoder().decode(Envelope.self, from: data) else {
            return []
        }
        let items = decoded.data ?? decoded.models ?? []
        var seen: Set<String> = []
        var out: [String] = []
        for item in items {
            var id = item.id.trimmingCharacters(in: .whitespacesAndNewlines)
            if id.lowercased().hasPrefix("models/") {
                id = String(id.dropFirst("models/".count))
            }
            guard !id.isEmpty, seen.insert(id).inserted else { continue }
            out.append(id)
            if out.count >= maxDiscoveredModels { break }
        }
        return out
    }

    public static func stripModelsPrefix(_ modelID: String) -> String {
        let trimmed = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.lowercased().hasPrefix("models/") {
            return String(trimmed.dropFirst("models/".count))
        }
        return trimmed
    }

    /// Extracts a replacement model ID suggested by a vendor's deprecation / 404 message
    /// (e.g. `"Please update your code to use models/gemini-3.5-flash-lite for ..."`).
    public static func extractSuggestedReplacementModel(from raw: String) -> String? {
        let patterns = [
            #"(?:use|switch to|migrate to|replaced by|try)\s+['"`]?(?:models/)?([A-Za-z0-9._:/-]+)['"`]?"#,
        ]
        for pattern in patterns {
            guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else { continue }
            let range = NSRange(raw.startIndex..<raw.endIndex, in: raw)
            for match in regex.matches(in: raw, options: [], range: range) {
                guard match.numberOfRanges >= 2,
                      let capRange = Range(match.range(at: 1), in: raw) else { continue }
                var candidate = String(raw[capRange])
                    .trimmingCharacters(in: CharacterSet(charactersIn: ".,;:()[]\"'`"))
                candidate = stripModelsPrefix(candidate)
                // Require at least one hyphen, digit, or slash so prose words like "the" never match.
                let hasModelShape = candidate.contains("-") || candidate.contains("/") || candidate.rangeOfCharacter(from: .decimalDigits) != nil
                if !candidate.isEmpty, hasModelShape, !candidate.lowercased().hasPrefix("http") {
                    return candidate
                }
            }
        }
        return nil
    }

    public static func isModelNotFoundError(_ error: Error) -> Bool {
        let text = ((error as? LocalizedError)?.errorDescription ?? String(describing: error)).lowercased()
        let rawDesc = String(describing: error).lowercased()
        let combined = text + " " + rawDesc
        if combined.contains("llm.model_not_found")
            || combined.contains("model_not_found")
            || combined.contains("model not found")
            || combined.contains("no longer available")
            || (combined.contains("model") && (combined.contains("does not exist") || combined.contains("invalid model"))) {
            return true
        }
        if combined.contains("status=\"404\"") && combined.contains("model") {
            return true
        }
        if combined.contains("(status 404)") && (combined.contains("asr ") || combined.contains("model")) {
            return true
        }
        return false
    }

    public static func isUnsupportedSpeechModelError(_ error: Error) -> Bool {
        let text = ((error as? LocalizedError)?.errorDescription ?? String(describing: error)).lowercased()
        let rawDesc = String(describing: error).lowercased()
        let combined = text + " " + rawDesc
        return combined.contains("not a speech-to-text")
            || combined.contains("batch/file model")
            || combined.contains("does not support realtime")
            || combined.contains("takes 8 khz")
    }

    public static func isLikelyLanguageModel(_ id: String) -> Bool {
        let lower = id.lowercased()
        return !nonLanguageModelTokens.contains(where: { lower.contains($0) })
    }

    public static func pickDefaultLanguageModel(from models: [String]) -> String? {
        if let preferred = models.first(where: { isLikelyLanguageModel($0) }) {
            return preferred
        }
        return models.first
    }

    public static func pickDefaultSpeechModel(from models: [String], providerID: String? = nil, allowAnyFallback: Bool = false) -> String? {
        let candidates: [String]
        if let providerID, !providerID.isEmpty {
            candidates = models.filter { isSupportedSpeechModel($0, forProvider: providerID) }
        } else {
            candidates = models.filter { isLikelySpeechModel($0) }
        }
        let ordered = prioritizeCanonicalModels(candidates)
        if let preferred = ordered.first {
            return preferred
        }
        return allowAnyFallback ? models.first : nil
    }

    public static func fetchModels(
        baseURL: String,
        bearerToken: String?,
        presetID: String? = nil,
        session: URLSession = .shared
    ) async throws -> [String] {
        guard let url = modelsEndpointURL(from: baseURL) else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url, timeoutInterval: 8)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let token = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines), !token.isEmpty {
            if presetID?.lowercased() == "anthropic" {
                request.setValue(token, forHTTPHeaderField: "x-api-key")
                request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            } else {
                request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
        }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? -1
            throw NSError(
                domain: "VoxtModelDiscovery",
                code: code,
                userInfo: [NSLocalizedDescriptionKey: "HTTP \(code)"]
            )
        }
        return parseModelsResponse(data)
    }
}
