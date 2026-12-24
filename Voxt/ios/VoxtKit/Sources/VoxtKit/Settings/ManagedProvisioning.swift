import Foundation

/// Non-secret remote MCP server definition supplied via MDM managed app configuration
/// or a `voxt://setup?data=...` provisioning link.
public struct ProvisionedMCPServer: Codable, Equatable, Sendable {
    public var name: String
    public var url: String

    public init(name: String, url: String) {
        self.name = name
        self.url = url
    }
}

/// Zero-server provisioning profile supported through:
/// 1. Apple MDM Managed App Configuration (`com.apple.configuration.managed`)
/// 2. User-confirmed `voxt://setup?data=<base64url-json>` links or QR codes
///
/// Strictly non-secret: API keys and OAuth tokens are never read from or encoded into
/// provisioning profiles. Users authenticate via provider OAuth or Keychain directly.
public struct VoxtProvisioningProfile: Codable, Equatable, Sendable {
    public static let managedDefaultsKey = "com.apple.configuration.managed"
    public static let maxPayloadBytes = 64 * 1024
    public static let maxDictionaryTerms = 200
    public static let maxMCPServers = 20

    public var version: Int
    public var organization: String?
    public var llmProviderName: String?
    public var llmBaseURL: String?
    public var llmModel: String?
    public var llmPreset: String?
    public var speechEngine: String?
    public var speechBaseURL: String?
    public var speechModel: String?
    public var enforceLocalSpeech: Bool?
    public var disableICloudSync: Bool?
    public var dictionaryTerms: [String]?
    public var mcpServers: [ProvisionedMCPServer]?

    public init(
        version: Int = 1,
        organization: String? = nil,
        llmProviderName: String? = nil,
        llmBaseURL: String? = nil,
        llmModel: String? = nil,
        llmPreset: String? = nil,
        speechEngine: String? = nil,
        speechBaseURL: String? = nil,
        speechModel: String? = nil,
        enforceLocalSpeech: Bool? = nil,
        disableICloudSync: Bool? = nil,
        dictionaryTerms: [String]? = nil,
        mcpServers: [ProvisionedMCPServer]? = nil
    ) {
        self.version = version
        self.organization = organization
        self.llmProviderName = llmProviderName
        self.llmBaseURL = llmBaseURL
        self.llmModel = llmModel
        self.llmPreset = llmPreset
        self.speechEngine = speechEngine
        self.speechBaseURL = speechBaseURL
        self.speechModel = speechModel
        self.enforceLocalSpeech = enforceLocalSpeech
        self.disableICloudSync = disableICloudSync
        self.dictionaryTerms = dictionaryTerms
        self.mcpServers = mcpServers
    }

    enum CodingKeys: String, CodingKey {
        case version
        case organization
        case llmProviderName
        case llmBaseURL
        case llmModel
        case llmPreset
        case speechEngine
        case speechBaseURL
        case speechModel
        case enforceLocalSpeech
        case disableICloudSync
        case dictionaryTerms
        case mcpServers
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 1
        organization = try c.decodeIfPresent(String.self, forKey: .organization)
        llmProviderName = try c.decodeIfPresent(String.self, forKey: .llmProviderName)
        llmBaseURL = try c.decodeIfPresent(String.self, forKey: .llmBaseURL)
        llmModel = try c.decodeIfPresent(String.self, forKey: .llmModel)
        llmPreset = try c.decodeIfPresent(String.self, forKey: .llmPreset)
        speechEngine = try c.decodeIfPresent(String.self, forKey: .speechEngine)
        speechBaseURL = try c.decodeIfPresent(String.self, forKey: .speechBaseURL)
        speechModel = try c.decodeIfPresent(String.self, forKey: .speechModel)
        enforceLocalSpeech = try c.decodeIfPresent(Bool.self, forKey: .enforceLocalSpeech)
        disableICloudSync = try c.decodeIfPresent(Bool.self, forKey: .disableICloudSync)
        dictionaryTerms = try c.decodeIfPresent([String].self, forKey: .dictionaryTerms)
        mcpServers = try c.decodeIfPresent([ProvisionedMCPServer].self, forKey: .mcpServers)
    }

    /// Validates URLs, sizes, and non-emptiness, returning a trimmed profile or `nil`.
    public func validated() -> VoxtProvisioningProfile? {
        func trimmed(_ value: String?) -> String? {
            guard let t = value?.trimmingCharacters(in: .whitespacesAndNewlines), !t.isEmpty else { return nil }
            return t
        }
        func validEndpoint(_ value: String?) -> String? {
            guard let raw = trimmed(value) else { return nil }
            guard Self.isAllowedEndpointURL(raw) else { return nil }
            return raw
        }

        let org = trimmed(organization)
        let providerName = trimmed(llmProviderName)
        let model = trimmed(llmModel)
        let preset = trimmed(llmPreset)
        let sEngine = trimmed(speechEngine)
        let sModel = trimmed(speechModel)

        if let raw = trimmed(llmBaseURL), !Self.isAllowedEndpointURL(raw) {
            return nil
        }
        let llmURL = validEndpoint(llmBaseURL)

        if let raw = trimmed(speechBaseURL), !Self.isAllowedEndpointURL(raw) {
            return nil
        }
        let speechURL = validEndpoint(speechBaseURL)

        if let sEngine, !["onDevice", "local", "remote"].contains(sEngine) {
            return nil
        }

        if let terms = dictionaryTerms, terms.count > Self.maxDictionaryTerms {
            return nil
        }
        let cleanTerms: [String]? = dictionaryTerms.map { raw in
            var seen: Set<String> = []
            var out: [String] = []
            for item in raw {
                let t = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !t.isEmpty else { continue }
                let key = t.lowercased()
                if seen.insert(key).inserted {
                    out.append(t)
                }
            }
            return out
        }.flatMap { $0.isEmpty ? nil : $0 }

        if let servers = mcpServers, servers.count > Self.maxMCPServers {
            return nil
        }
        var cleanServers: [ProvisionedMCPServer] = []
        if let servers = mcpServers {
            for srv in servers {
                let u = srv.url.trimmingCharacters(in: .whitespacesAndNewlines)
                guard Self.isAllowedEndpointURL(u) else { return nil }
                let n = srv.name.trimmingCharacters(in: .whitespacesAndNewlines)
                let fallback = URL(string: u)?.host ?? "MCP"
                cleanServers.append(ProvisionedMCPServer(name: n.isEmpty ? fallback : n, url: u))
            }
        }
        let finalServers = cleanServers.isEmpty ? nil : cleanServers

        let hasContent = org != nil
            || providerName != nil
            || llmURL != nil
            || model != nil
            || preset != nil
            || sEngine != nil
            || speechURL != nil
            || sModel != nil
            || enforceLocalSpeech != nil
            || disableICloudSync != nil
            || cleanTerms != nil
            || finalServers != nil
        guard hasContent else { return nil }

        return VoxtProvisioningProfile(
            version: version,
            organization: org,
            llmProviderName: providerName,
            llmBaseURL: llmURL,
            llmModel: model,
            llmPreset: preset,
            speechEngine: sEngine,
            speechBaseURL: speechURL,
            speechModel: sModel,
            enforceLocalSpeech: enforceLocalSpeech,
            disableICloudSync: disableICloudSync,
            dictionaryTerms: cleanTerms,
            mcpServers: finalServers
        )
    }

    public static func isAllowedEndpointURL(_ raw: String) -> Bool {
        guard let url = URL(string: raw),
              let scheme = url.scheme?.lowercased(),
              let host = url.host?.lowercased(),
              !host.isEmpty else {
            return false
        }
        if scheme == "https" {
            return true
        }
        if scheme == "http" {
            return host == "127.0.0.1" || host == "localhost"
        }
        return false
    }

    public static func fromManagedDefaults(_ defaults: UserDefaults) -> VoxtProvisioningProfile? {
        guard let dict = defaults.dictionary(forKey: managedDefaultsKey),
              JSONSerialization.isValidJSONObject(dict),
              let data = try? JSONSerialization.data(withJSONObject: dict),
              data.count <= maxPayloadBytes,
              let decoded = try? JSONDecoder().decode(VoxtProvisioningProfile.self, from: data) else {
            return nil
        }
        return decoded.validated()
    }

    public static func isSetupURL(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "voxt" && url.host?.lowercased() == "setup"
    }

    public static func parseSetupURL(_ url: URL) -> VoxtProvisioningProfile? {
        guard isSetupURL(url),
              let comps = URLComponents(url: url, resolvingAgainstBaseURL: false),
              let raw = comps.queryItems?.first(where: { $0.name == "data" })?.value,
              !raw.isEmpty,
              let data = Data(base64URLEncoded: raw),
              data.count <= maxPayloadBytes,
              let decoded = try? JSONDecoder().decode(VoxtProvisioningProfile.self, from: data) else {
            return nil
        }
        return decoded.validated()
    }

    public func encodeSetupURL() -> URL? {
        guard let valid = validated(),
              let data = try? JSONEncoder().encode(valid),
              data.count <= Self.maxPayloadBytes else {
            return nil
        }
        var comps = URLComponents()
        comps.scheme = "voxt"
        comps.host = "setup"
        comps.queryItems = [URLQueryItem(name: "data", value: data.base64URLEncodedString())]
        return comps.url
    }

    /// Human-readable, non-secret summary displayed before applying a setup link.
    public var summaryLines: [String] {
        var lines: [String] = []
        if let organization {
            lines.append(organization)
        }
        if let llmBaseURL {
            if let llmProviderName {
                lines.append("\(llmProviderName): \(llmBaseURL)")
            } else {
                lines.append(llmBaseURL)
            }
        } else if let llmPreset {
            lines.append(llmPreset)
        }
        if let llmModel {
            lines.append(llmModel)
        }
        if enforceLocalSpeech == true {
            lines.append("On-device speech only")
        }
        if disableICloudSync == true {
            lines.append("iCloud sync disabled")
        }
        if let terms = dictionaryTerms, !terms.isEmpty {
            lines.append("\(terms.count) dictionary terms")
        }
        if let servers = mcpServers, !servers.isEmpty {
            lines.append("\(servers.count) MCP servers")
        }
        return lines
    }
}

private extension Data {
    init?(base64URLEncoded string: String) {
        var s = string
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let rem = s.count % 4
        if rem > 0 {
            s += String(repeating: "=", count: 4 - rem)
        }
        self.init(base64Encoded: s)
    }

    func base64URLEncodedString() -> String {
        base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }
}
