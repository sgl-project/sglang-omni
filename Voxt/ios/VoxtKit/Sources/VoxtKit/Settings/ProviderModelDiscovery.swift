import Foundation

/// OpenAI-compatible `GET /models` model discovery helper for custom providers.
/// Works identically with standard OAuth 2.1 Bearer tokens and static API keys.
public enum ProviderModelDiscovery {
    public static let maxDiscoveredModels = 100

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
    ]

    private static let speechModelTokens = [
        "whisper",
        "transcribe",
        "asr",
        "stt",
    ]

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
        for suffix in ["/chat/completions", "/responses", "/audio/transcriptions", "/models"] {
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
            let id = item.id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, seen.insert(id).inserted else { continue }
            out.append(id)
            if out.count >= maxDiscoveredModels { break }
        }
        return out
    }

    public static func pickDefaultLanguageModel(from models: [String]) -> String? {
        if let preferred = models.first(where: { id in
            let lower = id.lowercased()
            return !nonLanguageModelTokens.contains(where: { lower.contains($0) })
        }) {
            return preferred
        }
        return models.first
    }

    public static func pickDefaultSpeechModel(from models: [String]) -> String? {
        models.first(where: { id in
            let lower = id.lowercased()
            return speechModelTokens.contains(where: { lower.contains($0) })
        })
    }

    public static func fetchModels(
        baseURL: String,
        bearerToken: String?,
        session: URLSession = .shared
    ) async throws -> [String] {
        guard let url = modelsEndpointURL(from: baseURL) else {
            throw URLError(.badURL)
        }
        var request = URLRequest(url: url, timeoutInterval: 15)
        request.httpMethod = "GET"
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let token = bearerToken?.trimmingCharacters(in: .whitespacesAndNewlines), !token.isEmpty {
            request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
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
