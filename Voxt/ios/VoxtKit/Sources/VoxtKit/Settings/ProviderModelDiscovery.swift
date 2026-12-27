import Foundation
import VoxtBridge

/// OpenAI-compatible `GET /models` model discovery helper for custom providers.
/// Works identically with standard OAuth 2.1 Bearer tokens and static API keys.
public enum ProviderModelDiscovery {
    public static let maxDiscoveredModels = 100
    public static let defaultCacheTTL: TimeInterval = 6 * 60 * 60
    private static let cacheDefaultsKey = "voxt.providerModelDiscoveryCache.v1"
    private static let maxCachedEndpoints = 40

    public enum DiscoveredModelCapability: String, Codable, Equatable, Sendable {
        case speech
        case language
        case both
        case other
        case unclassified
    }

    public struct DiscoveredModelInfo: Codable, Equatable, Sendable {
        public let id: String
        public let capability: DiscoveredModelCapability
        public let supportsHTTPStream: Bool?
        public let supportsRealtimeWS: Bool?

        public init(
            id: String,
            capability: DiscoveredModelCapability,
            supportsHTTPStream: Bool? = nil,
            supportsRealtimeWS: Bool? = nil
        ) {
            self.id = id
            self.capability = capability
            self.supportsHTTPStream = supportsHTTPStream
            self.supportsRealtimeWS = supportsRealtimeWS
        }
    }

    private struct CachedEntry: Codable {
        let models: [String]
        let fetchedAt: Date
        let capabilities: [String: DiscoveredModelCapability]?

        init(models: [String], fetchedAt: Date, capabilities: [String: DiscoveredModelCapability]? = nil) {
            self.models = models
            self.fetchedAt = fetchedAt
            self.capabilities = capabilities
        }
    }

    private final class WeakCacheBox {
        weak var defaults: UserDefaults?
        var entries: [String: CachedEntry]

        init(defaults: UserDefaults, entries: [String: CachedEntry]) {
            self.defaults = defaults
            self.entries = entries
        }
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var inMemoryCache: [ObjectIdentifier: WeakCacheBox] = [:]
    nonisolated(unsafe) private static var normalizedKeyCache: [String: String?] = [:]
    nonisolated(unsafe) private static var _cacheRevision: Int = 0

    /// Monotonic revision bumped whenever discovered model cache entries change or are cleared.
    public static var cacheRevision: Int {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return _cacheRevision
    }

    /// Clears the process-wide decoded cache (used by tests that mutate or reset `UserDefaults` directly).
    public static func clearInMemoryCache(for defaults: UserDefaults? = nil) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let defaults {
            inMemoryCache.removeValue(forKey: ObjectIdentifier(defaults))
        } else {
            inMemoryCache.removeAll()
            normalizedKeyCache.removeAll()
        }
        _cacheRevision &+= 1
    }

    private static func normalizedCacheKey(for baseURL: String) -> String? {
        cacheLock.lock()
        if let hit = normalizedKeyCache[baseURL] {
            cacheLock.unlock()
            return hit
        }
        cacheLock.unlock()

        let computed = modelsEndpointURL(from: baseURL)?.absoluteString.lowercased()

        cacheLock.lock()
        if normalizedKeyCache.count >= 128 {
            normalizedKeyCache.removeAll(keepingCapacity: true)
        }
        normalizedKeyCache[baseURL] = computed
        cacheLock.unlock()
        return computed
    }

    private static func loadCache(defaults: UserDefaults) -> [String: CachedEntry] {
        let id = ObjectIdentifier(defaults)
        cacheLock.lock()
        if let box = inMemoryCache[id], box.defaults === defaults {
            let entries = box.entries
            cacheLock.unlock()
            return entries
        }
        cacheLock.unlock()

        let decoded: [String: CachedEntry]
        if let data = defaults.data(forKey: cacheDefaultsKey),
           let parsed = try? JSONDecoder().decode([String: CachedEntry].self, from: data) {
            decoded = parsed
        } else {
            decoded = [:]
        }

        cacheLock.lock()
        if inMemoryCache.count > 16 {
            inMemoryCache = inMemoryCache.filter { $0.value.defaults != nil }
        }
        inMemoryCache[id] = WeakCacheBox(defaults: defaults, entries: decoded)
        cacheLock.unlock()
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

    /// Returns cached provider-declared model capabilities, if available (empty for legacy cache entries).
    public static func cachedModelCapabilities(
        for baseURL: String,
        defaults: UserDefaults = .standard
    ) -> [String: DiscoveredModelCapability] {
        guard let key = normalizedCacheKey(for: baseURL),
              let entry = loadCache(defaults: defaults)[key] else {
            return [:]
        }
        return entry.capabilities ?? [:]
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
        capabilities: [String: DiscoveredModelCapability]? = nil,
        for baseURL: String,
        now: Date = Date(),
        defaults: UserDefaults = .standard
    ) {
        let cleaned = Array(models.prefix(maxDiscoveredModels))
        guard !cleaned.isEmpty, let key = normalizedCacheKey(for: baseURL) else { return }
        let keepIDs = Set(cleaned)
        let filteredCapabilities: [String: DiscoveredModelCapability]? = capabilities.flatMap { raw in
            let filtered = raw.filter { keepIDs.contains($0.key) }
            return filtered.isEmpty ? nil : filtered
        }
        var cache = loadCache(defaults: defaults)
        cache[key] = CachedEntry(models: cleaned, fetchedAt: now, capabilities: filteredCapabilities)
        if cache.count > maxCachedEndpoints {
            let trimmedKeys = cache.sorted { $0.value.fetchedAt > $1.value.fetchedAt }
                .prefix(maxCachedEndpoints)
                .map(\.key)
            let keep = Set(trimmedKeys)
            cache = cache.filter { keep.contains($0.key) }
        }
        let id = ObjectIdentifier(defaults)
        cacheLock.lock()
        if inMemoryCache.count > 16 {
            inMemoryCache = inMemoryCache.filter { $0.value.defaults != nil }
        }
        inMemoryCache[id] = WeakCacheBox(defaults: defaults, entries: cache)
        _cacheRevision &+= 1
        cacheLock.unlock()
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

    public static func dashScopeNativeModelsEndpointURL(
        from rawBaseURL: String,
        pageNo: Int = 1,
        pageSize: Int = 100
    ) -> URL? {
        guard let url = URL(string: rawBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)),
              url.scheme?.lowercased() == "https",
              let host = url.host?.lowercased(),
              host == "dashscope.aliyuncs.com" || host == "dashscope-intl.aliyuncs.com" else {
            return nil
        }
        var comps = URLComponents()
        comps.scheme = "https"
        comps.host = host
        comps.path = "/api/v1/models"
        comps.queryItems = [
            URLQueryItem(name: "page_no", value: String(max(1, pageNo))),
            URLQueryItem(name: "page_size", value: String(max(1, min(pageSize, 100)))),
        ]
        return comps.url
    }

    private static func parseDashScopePage(_ data: Data) -> (models: [String], total: Int?) {
        struct DashScopeModelItem: Decodable { let model: String }
        struct DashScopeOutput: Decodable {
            let total: Int?
            let models: [DashScopeModelItem]?
        }
        struct DashScopeEnvelope: Decodable {
            let output: DashScopeOutput?
        }
        guard let decoded = try? JSONDecoder().decode(DashScopeEnvelope.self, from: data),
              let output = decoded.output else {
            return ([], nil)
        }
        var seen: Set<String> = []
        var out: [String] = []
        for item in output.models ?? [] {
            let id = stripModelsPrefix(item.model)
            guard !id.isEmpty, seen.insert(id).inserted else { continue }
            out.append(id)
        }
        return (out, output.total)
    }

    public static func parseModelsWithMetadata(_ data: Data) -> [DiscoveredModelInfo] {
        struct Architecture: Decodable {
            let input_modalities: [String]?
            let output_modalities: [String]?
            let modality: String?
        }
        struct Capabilities: Decodable {
            let transcribe: Bool?
            let audio_transcription: Bool?
            let http_stream: Bool?
            let streaming: Bool?
            let realtime_ws: Bool?
            let realtime: Bool?
        }
        struct ModelItem: Decodable {
            let id: String?
            let name: String?
            let type: String?
            let sub_type: String?
            let architecture: Architecture?
            let supportedGenerationMethods: [String]?
            let capabilities: Capabilities?
            let supports_streaming: Bool?
        }
        struct Envelope: Decodable {
            let data: [ModelItem]?
            let models: [ModelItem]?
        }

        func classify(_ item: ModelItem) -> DiscoveredModelCapability {
            // 1. OpenRouter architecture.input_modalities / output_modalities
            if let arch = item.architecture {
                let inputs = Set((arch.input_modalities ?? []).map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
                let outputs = Set((arch.output_modalities ?? []).map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
                if !inputs.isEmpty || !outputs.isEmpty {
                    let hasTextOut = outputs.contains("text")
                    let hasAudioIn = inputs.contains("audio")
                    let hasTextIn = inputs.contains("text")
                    if hasTextOut && hasAudioIn && hasTextIn {
                        return .both
                    }
                    if hasTextOut && hasAudioIn {
                        return .speech
                    }
                    if hasTextOut && hasTextIn {
                        return .language
                    }
                    return .other
                }
            }

            // 2. SiliconFlow / Together sub_type / type
            let subType = item.sub_type?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            if !subType.isEmpty {
                switch subType {
                case "speech-to-text", "asr", "transcription", "stt":
                    return .speech
                case "text-to-speech", "tts", "embedding", "embeddings", "image", "image-generation", "video", "rerank", "moderation":
                    return .other
                case "chat", "language", "code", "vlm", "vision":
                    return .language
                default:
                    break
                }
            }

            let type = item.type?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            if !type.isEmpty {
                switch type {
                case "asr", "transcription", "stt", "speech-to-text":
                    return .speech
                case "chat", "language", "code":
                    return .language
                case "embedding", "embeddings", "image", "video", "rerank", "moderation", "tts":
                    return .other
                case "audio":
                    // Ambiguous without sub_type (could be TTS or ASR); never guess.
                    return .unclassified
                default:
                    break
                }
            }

            // 3. Gemini supportedGenerationMethods
            if let methods = item.supportedGenerationMethods, !methods.isEmpty {
                let normalized = Set(methods.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() })
                if normalized.contains("generatecontent") || normalized.contains("streamgeneratecontent") {
                    return .language
                }
                return .other
            }

            // 4. OpenAI-compatible capabilities object (e.g. transcribe / audio_transcription)
            if let caps = item.capabilities, (caps.transcribe == true || caps.audio_transcription == true) {
                return .speech
            }

            // 5. Never guess capabilities from model ID strings.
            return .unclassified
        }

        var seen: Set<String> = []
        var out: [DiscoveredModelInfo] = []
        if let decoded = try? JSONDecoder().decode(Envelope.self, from: data) {
            let items = decoded.data ?? decoded.models ?? []
            for item in items {
                let rawID = item.id ?? item.name ?? ""
                let id = stripModelsPrefix(rawID)
                guard !id.isEmpty, seen.insert(id).inserted else { continue }
                let httpStream = item.capabilities?.http_stream ?? item.capabilities?.streaming ?? item.supports_streaming
                let realtimeWS = item.capabilities?.realtime_ws ?? item.capabilities?.realtime
                out.append(DiscoveredModelInfo(
                    id: id,
                    capability: classify(item),
                    supportsHTTPStream: httpStream,
                    supportsRealtimeWS: realtimeWS
                ))
                if out.count >= maxDiscoveredModels { break }
            }
        }
        if out.isEmpty {
            let native = parseDashScopePage(data).models
            for id in native where seen.insert(id).inserted {
                out.append(DiscoveredModelInfo(id: id, capability: .unclassified))
                if out.count >= maxDiscoveredModels { break }
            }
        }
        return out
    }

    public static func parseModelsResponse(_ data: Data) -> [String] {
        parseModelsWithMetadata(data).map(\.id)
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
        for token in nonLanguageModelTokens {
            if SpeechModelCompatibility.asciiContains(id, token) {
                return false
            }
        }
        return true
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

    public static func fetchModelsWithMetadata(
        baseURL: String,
        bearerToken: String?,
        presetID: String? = nil,
        session: URLSession = .shared
    ) async throws -> [DiscoveredModelInfo] {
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
        let primary = parseModelsWithMetadata(data)
        guard dashScopeNativeModelsEndpointURL(from: baseURL) != nil else {
            return primary
        }
        var nativeAll: [String] = []
        var nativeSeen = Set<String>()
        for pageNo in 1...3 {
            guard let nativeURL = dashScopeNativeModelsEndpointURL(from: baseURL, pageNo: pageNo, pageSize: 100) else { break }
            var nativeReq = URLRequest(url: nativeURL, timeoutInterval: 8)
            nativeReq.httpMethod = "GET"
            nativeReq.setValue("application/json", forHTTPHeaderField: "Accept")
            if let token = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines), !token.isEmpty {
                nativeReq.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            guard let (nativeData, nativeResp) = try? await session.data(for: nativeReq),
                  let nativeHTTP = nativeResp as? HTTPURLResponse,
                  (200..<300).contains(nativeHTTP.statusCode) else {
                break
            }
            let page = parseDashScopePage(nativeData)
            if page.models.isEmpty { break }
            for id in page.models where nativeSeen.insert(id).inserted {
                nativeAll.append(id)
            }
            if let total = page.total, nativeAll.count >= total {
                break
            }
        }
        guard !nativeAll.isEmpty else { return primary }
        // Keep supported DashScope ASR models ahead of LLM bulk items so capping never drops them.
        let primaryCaps = Dictionary(primary.map { ($0.id, $0.capability) }, uniquingKeysWith: { first, _ in first })
        var merged: [DiscoveredModelInfo] = []
        var seen = Set<String>()
        for id in nativeAll where isSupportedSpeechModel(id, forProvider: "aliyun") && seen.insert(id).inserted {
            merged.append(DiscoveredModelInfo(id: id, capability: primaryCaps[id] ?? .unclassified))
        }
        for info in primary where isSupportedSpeechModel(info.id, forProvider: "aliyun") && seen.insert(info.id).inserted {
            merged.append(info)
        }
        for info in primary where seen.insert(info.id).inserted {
            merged.append(info)
        }
        for id in nativeAll where seen.insert(id).inserted {
            merged.append(DiscoveredModelInfo(id: id, capability: primaryCaps[id] ?? .unclassified))
        }
        return Array(merged.prefix(maxDiscoveredModels))
    }

    public static func fetchModels(
        baseURL: String,
        bearerToken: String?,
        presetID: String? = nil,
        session: URLSession = .shared
    ) async throws -> [String] {
        try await fetchModelsWithMetadata(
            baseURL: baseURL,
            bearerToken: bearerToken,
            presetID: presetID,
            session: session
        ).map(\.id)
    }
}
