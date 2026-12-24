import Foundation

/// Granular user-mutability scopes controlled by Apple MDM Managed App Configuration.
public enum ManagedPolicyScope: String, Codable, CaseIterable, Hashable, Sendable {
    case providers
    case speechModel
    case languageModel
    case mcpServers
    case iCloudSync
    case importExport
    case dictionary
    case prompts
    case resetData
}

/// Effective MDM lock policy derived from `com.apple.configuration.managed`.
/// Unmanaged personal devices always use `.unmanaged` (zero restrictions).
public struct ManagedPolicy: Equatable, Sendable {
    public static let unmanaged = ManagedPolicy(isManaged: false, organization: nil, lockedScopes: [])

    public var isManaged: Bool
    public var organization: String?
    public var lockedScopes: Set<ManagedPolicyScope>

    public init(isManaged: Bool, organization: String?, lockedScopes: Set<ManagedPolicyScope>) {
        self.isManaged = isManaged
        self.organization = organization
        self.lockedScopes = lockedScopes
    }

    public func isLocked(_ scope: ManagedPolicyScope) -> Bool {
        isManaged && lockedScopes.contains(scope)
    }
}

/// Remote MCP server definition supplied via MDM managed app configuration
/// or a `voxt://setup?data=...` provisioning link.
///
/// `authMode`, `authHeaderName`, and `authToken` are strictly MDM-only:
/// `voxt://setup` links never accept static tokens or credentials.
public struct ProvisionedMCPServer: Codable, Equatable, Sendable {
    public static let allowedAuthModes: Set<String> = ["oauth", "bearerToken", "customHeader", "none"]

    public var name: String
    public var url: String
    public var authMode: String?
    public var authHeaderName: String?
    public var authToken: String?

    public init(
        name: String,
        url: String,
        authMode: String? = nil,
        authHeaderName: String? = nil,
        authToken: String? = nil
    ) {
        self.name = name
        self.url = url
        self.authMode = authMode
        self.authHeaderName = authHeaderName
        self.authToken = authToken
    }

    public var hasSecret: Bool {
        !(authToken?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
    }

    public var isReadyWithoutInteractiveLogin: Bool {
        let mode = authMode?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "oauth"
        if mode == "none" { return true }
        return (mode == "bearerToken" || mode == "customHeader") && hasSecret
    }
}

/// Zero-server provisioning profile supported through:
/// 1. Apple MDM Managed App Configuration (`com.apple.configuration.managed`) —
///    supports full setup-free deployment including credentials, onboarding skip, and
///    configurable mutability policies (`lockedScopes` / `editableScopes`).
/// 2. User-confirmed `voxt://setup?data=<base64url-json>` links or QR codes —
///    strictly non-secret and non-locking (rejects API keys, MCP tokens, policy locks,
///    and `skipOnboarding: true`).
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
    public var llmAPIKey: String?
    public var speechEngine: String?
    public var speechPreset: String?
    public var speechBaseURL: String?
    public var speechModel: String?
    public var speechAPIKey: String?
    public var mainLanguage: String?
    public var transcribeSystemPrompt: String?
    public var translateSystemPrompt: String?
    public var enforceLocalSpeech: Bool?
    public var disableICloudSync: Bool?
    public var skipOnboarding: Bool?
    public var lockedScopes: [String]?
    public var editableScopes: [String]?
    public var dictionaryTerms: [String]?
    public var mcpServers: [ProvisionedMCPServer]?

    public init(
        version: Int = 1,
        organization: String? = nil,
        llmProviderName: String? = nil,
        llmBaseURL: String? = nil,
        llmModel: String? = nil,
        llmPreset: String? = nil,
        llmAPIKey: String? = nil,
        speechEngine: String? = nil,
        speechPreset: String? = nil,
        speechBaseURL: String? = nil,
        speechModel: String? = nil,
        speechAPIKey: String? = nil,
        mainLanguage: String? = nil,
        transcribeSystemPrompt: String? = nil,
        translateSystemPrompt: String? = nil,
        enforceLocalSpeech: Bool? = nil,
        disableICloudSync: Bool? = nil,
        skipOnboarding: Bool? = nil,
        lockedScopes: [String]? = nil,
        editableScopes: [String]? = nil,
        dictionaryTerms: [String]? = nil,
        mcpServers: [ProvisionedMCPServer]? = nil
    ) {
        self.version = version
        self.organization = organization
        self.llmProviderName = llmProviderName
        self.llmBaseURL = llmBaseURL
        self.llmModel = llmModel
        self.llmPreset = llmPreset
        self.llmAPIKey = llmAPIKey
        self.speechEngine = speechEngine
        self.speechPreset = speechPreset
        self.speechBaseURL = speechBaseURL
        self.speechModel = speechModel
        self.speechAPIKey = speechAPIKey
        self.mainLanguage = mainLanguage
        self.transcribeSystemPrompt = transcribeSystemPrompt
        self.translateSystemPrompt = translateSystemPrompt
        self.enforceLocalSpeech = enforceLocalSpeech
        self.disableICloudSync = disableICloudSync
        self.skipOnboarding = skipOnboarding
        self.lockedScopes = lockedScopes
        self.editableScopes = editableScopes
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
        case llmAPIKey
        case speechEngine
        case speechPreset
        case speechBaseURL
        case speechModel
        case speechAPIKey
        case mainLanguage
        case transcribeSystemPrompt
        case translateSystemPrompt
        case enforceLocalSpeech
        case disableICloudSync
        case skipOnboarding
        case lockedScopes
        case editableScopes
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
        llmAPIKey = try c.decodeIfPresent(String.self, forKey: .llmAPIKey)
        speechEngine = try c.decodeIfPresent(String.self, forKey: .speechEngine)
        speechPreset = try c.decodeIfPresent(String.self, forKey: .speechPreset)
        speechBaseURL = try c.decodeIfPresent(String.self, forKey: .speechBaseURL)
        speechModel = try c.decodeIfPresent(String.self, forKey: .speechModel)
        speechAPIKey = try c.decodeIfPresent(String.self, forKey: .speechAPIKey)
        mainLanguage = try c.decodeIfPresent(String.self, forKey: .mainLanguage)
        transcribeSystemPrompt = try c.decodeIfPresent(String.self, forKey: .transcribeSystemPrompt)
        translateSystemPrompt = try c.decodeIfPresent(String.self, forKey: .translateSystemPrompt)
        enforceLocalSpeech = try c.decodeIfPresent(Bool.self, forKey: .enforceLocalSpeech)
        disableICloudSync = try c.decodeIfPresent(Bool.self, forKey: .disableICloudSync)
        skipOnboarding = try c.decodeIfPresent(Bool.self, forKey: .skipOnboarding)
        lockedScopes = try c.decodeIfPresent([String].self, forKey: .lockedScopes)
        editableScopes = try c.decodeIfPresent([String].self, forKey: .editableScopes)
        dictionaryTerms = try c.decodeIfPresent([String].self, forKey: .dictionaryTerms)
        mcpServers = try c.decodeIfPresent([ProvisionedMCPServer].self, forKey: .mcpServers)
    }

    /// Validates URLs, sizes, scope names, and channel security boundaries.
    /// Set `allowSecretsAndPolicy: true` ONLY for Apple MDM Managed App Configuration.
    public func validated(allowSecretsAndPolicy: Bool = false) -> VoxtProvisioningProfile? {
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
        let llmKey = trimmed(llmAPIKey)
        let sEngine = trimmed(speechEngine)
        let sPreset = trimmed(speechPreset)
        let sModel = trimmed(speechModel)
        let sKey = trimmed(speechAPIKey)
        let lang = trimmed(mainLanguage)
        let transcribePrompt = trimmed(transcribeSystemPrompt)
        let translatePrompt = trimmed(translateSystemPrompt)

        if !allowSecretsAndPolicy {
            if llmKey != nil || sKey != nil || lockedScopes != nil || editableScopes != nil || skipOnboarding == true {
                return nil
            }
        }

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

        var cleanLocked: [String]? = nil
        if let rawLocked = lockedScopes {
            var out: [String] = []
            for item in rawLocked {
                let s = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard s == "all" || ManagedPolicyScope(rawValue: s) != nil else { return nil }
                if !out.contains(s) { out.append(s) }
            }
            cleanLocked = out
        }

        var cleanEditable: [String]? = nil
        if let rawEditable = editableScopes {
            var out: [String] = []
            for item in rawEditable {
                let s = item.trimmingCharacters(in: .whitespacesAndNewlines)
                guard ManagedPolicyScope(rawValue: s) != nil else { return nil }
                if !out.contains(s) { out.append(s) }
            }
            cleanEditable = out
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
                let mode = trimmed(srv.authMode)
                if let mode, !ProvisionedMCPServer.allowedAuthModes.contains(mode) {
                    return nil
                }
                let headerName = trimmed(srv.authHeaderName)
                let token = trimmed(srv.authToken)
                if !allowSecretsAndPolicy, token != nil {
                    return nil
                }
                let n = srv.name.trimmingCharacters(in: .whitespacesAndNewlines)
                let fallback = URL(string: u)?.host ?? "MCP"
                cleanServers.append(
                    ProvisionedMCPServer(
                        name: n.isEmpty ? fallback : n,
                        url: u,
                        authMode: mode,
                        authHeaderName: headerName,
                        authToken: token
                    )
                )
            }
        }
        let finalServers = cleanServers.isEmpty ? nil : cleanServers

        let hasContent = org != nil
            || providerName != nil
            || llmURL != nil
            || model != nil
            || preset != nil
            || llmKey != nil
            || sEngine != nil
            || sPreset != nil
            || speechURL != nil
            || sModel != nil
            || sKey != nil
            || lang != nil
            || transcribePrompt != nil
            || translatePrompt != nil
            || enforceLocalSpeech != nil
            || disableICloudSync != nil
            || skipOnboarding != nil
            || cleanLocked != nil
            || cleanEditable != nil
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
            llmAPIKey: llmKey,
            speechEngine: sEngine,
            speechPreset: sPreset,
            speechBaseURL: speechURL,
            speechModel: sModel,
            speechAPIKey: sKey,
            mainLanguage: lang,
            transcribeSystemPrompt: transcribePrompt,
            translateSystemPrompt: translatePrompt,
            enforceLocalSpeech: enforceLocalSpeech,
            disableICloudSync: disableICloudSync,
            skipOnboarding: skipOnboarding,
            lockedScopes: cleanLocked,
            editableScopes: cleanEditable,
            dictionaryTerms: cleanTerms,
            mcpServers: finalServers
        )
    }

    /// Resolves effective mutability lock scopes for an Apple MDM managed profile.
    /// Any locked scope automatically disables personal iCloud sync and settings import/export
    /// unless explicitly exempted by the MDM administrator.
    public func resolvedManagedPolicy() -> ManagedPolicy {
        var locked: Set<ManagedPolicyScope> = []
        let explicitlyAllowed = Set((editableScopes ?? []).compactMap(ManagedPolicyScope.init(rawValue:)))
        if let editableScopes {
            let allowed = Set(editableScopes.compactMap(ManagedPolicyScope.init(rawValue:)))
            locked = Set(ManagedPolicyScope.allCases).subtracting(allowed)
        }
        if let lockedScopes {
            for raw in lockedScopes {
                let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if s == "all" {
                    locked.formUnion(ManagedPolicyScope.allCases)
                } else if let scope = ManagedPolicyScope(rawValue: s) {
                    locked.insert(scope)
                }
            }
        }
        if enforceLocalSpeech == true {
            locked.insert(.speechModel)
        }
        if disableICloudSync == true {
            locked.insert(.iCloudSync)
        }
        if !locked.isEmpty {
            if disableICloudSync != false && !explicitlyAllowed.contains(.iCloudSync) {
                locked.insert(.iCloudSync)
            }
            if !explicitlyAllowed.contains(.importExport) {
                locked.insert(.importExport)
            }
        }
        return ManagedPolicy(isManaged: true, organization: organization, lockedScopes: locked)
    }

    /// Minimal Apple MDM Managed App Configuration plist template (`com.apple.configuration.managed`).
    public static let sampleMDMPlistXML: String = """
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
        <key>organization</key>
        <string>Example Corp</string>
        <key>llmBaseURL</key>
        <string>https://ai-gateway.example.com/v1</string>
        <key>llmModel</key>
        <string>gpt-4.1-mini</string>
        <key>enforceLocalSpeech</key>
        <false/>
        <key>disableICloudSync</key>
        <true/>
        <key>lockedScopes</key>
        <array>
            <string>providers</string>
            <string>languageModel</string>
            <string>mcpServers</string>
            <string>iCloudSync</string>
            <string>importExport</string>
        </array>
    </dict>
    </plist>
    """

    /// True when MDM supplies enough configuration for a user to skip interactive setup.
    public var isSetupFreeReady: Bool {
        if skipOnboarding == true { return true }
        if skipOnboarding == false { return false }
        if let k = llmAPIKey?.trimmingCharacters(in: .whitespacesAndNewlines), !k.isEmpty { return true }
        if enforceLocalSpeech == true { return true }
        if mcpServers?.contains(where: \.isReadyWithoutInteractiveLogin) == true { return true }
        return false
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
        return decoded.validated(allowSecretsAndPolicy: true)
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
        return decoded.validated(allowSecretsAndPolicy: false)
    }

    public func encodeSetupURL() -> URL? {
        guard let valid = validated(allowSecretsAndPolicy: false),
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

    /// Human-readable, strictly non-secret summary displayed before applying a setup link.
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
