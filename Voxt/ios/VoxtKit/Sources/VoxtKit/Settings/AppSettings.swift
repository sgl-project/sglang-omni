import Foundation
import KotoSessionKit
import VoxtBridge

public typealias ChineseSpacingMode = VoxtBridge.ChineseSpacingMode

/// A feature of a voice session, as on macOS: Transcribe writes down what
/// was said, Translate translates it, Rewrite follows a spoken instruction
/// over a text (or writes from scratch).
public enum Feature: String, Codable, CaseIterable, Identifiable, Sendable {
    case transcribe, translate, rewrite

    public var id: String { rawValue }

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = Feature(rawValue: raw) ?? .transcribe
    }
}

/// Where speech is recognised.
public enum SpeechEngineKind: String, Codable, Sendable {
    /// Apple's speech recognition, on the device when it can (offline).
    case onDevice
    /// Experimental on-device Qwen3-ASR-1.7B running on Apple Neural Engine (Core AI + Core ML, iOS 27+).
    case localANE
    /// An OpenAI-compatible speech service (/v1/audio/transcriptions).
    case remote
    /// Experimental: Voxt's own models on this iPhone. Only builds with VoxtLocal offer it (LocalEngines).
    case local

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = SpeechEngineKind(rawValue: raw) ?? .onDevice
    }
}

/// A saved remote provider configuration (LLM or remote speech service).
/// `id` is either a standard preset ID (`"openai"`, `"aliyun"`, `"soniox"`, `"deepseek"`)
/// or a unique custom slot ID (`"custom"`, `"custom-2"`, `"custom-3"`, ...),
/// matching macOS `providers.NextCustom`.
public struct SavedProviderProfile: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    /// Underlying preset/protocol family (`"custom"` for `"custom"`, `"custom-2"`, ...).
    public var preset: String
    /// Optional user-facing label (used especially for multiple custom slots).
    public var label: String
    /// Custom base URL (for LLM) or endpoint URL (for remote speech).
    public var endpoint: String
    public var model: String
    /// Optional App ID for speech services that use one (e.g. Doubao).
    public var appID: String
    /// Opaque preservation of macOS per-provider recognitionPrompt for lossless `.voxtlibrary` round-trips.
    public var recognitionPrompt: String
    /// Optional per-provider speech transport override (`nil` = `.automatic`).
    public var speechTransport: SpeechTransport?

    public init(
        id: String,
        preset: String? = nil,
        label: String = "",
        endpoint: String = "",
        model: String = "",
        appID: String = "",
        recognitionPrompt: String = "",
        speechTransport: SpeechTransport? = nil
    ) {
        let normalizedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        self.id = normalizedID
        if let preset, !preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            self.preset = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            self.preset = Self.canonicalPreset(for: normalizedID)
        }
        self.label = label
        self.endpoint = endpoint
        self.model = model
        self.appID = appID
        self.recognitionPrompt = recognitionPrompt
        self.speechTransport = speechTransport
    }

    enum CodingKeys: String, CodingKey {
        case id, preset, label, endpoint, model, appID, recognitionPrompt, speechTransport, speechTransportMode
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id)
        try c.encode(preset, forKey: .preset)
        try c.encode(label, forKey: .label)
        try c.encode(endpoint, forKey: .endpoint)
        try c.encode(model, forKey: .model)
        try c.encode(appID, forKey: .appID)
        try c.encode(recognitionPrompt, forKey: .recognitionPrompt)
        try c.encodeIfPresent(speechTransport, forKey: .speechTransport)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decodedID = (try c.decodeIfPresent(String.self, forKey: .id) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        self.id = decodedID
        let decodedPreset = (try c.decodeIfPresent(String.self, forKey: .preset) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        self.preset = decodedPreset.isEmpty ? Self.canonicalPreset(for: decodedID) : decodedPreset
        self.label = try c.decodeIfPresent(String.self, forKey: .label) ?? ""
        self.endpoint = try c.decodeIfPresent(String.self, forKey: .endpoint) ?? ""
        self.model = try c.decodeIfPresent(String.self, forKey: .model) ?? ""
        self.appID = try c.decodeIfPresent(String.self, forKey: .appID) ?? ""
        self.recognitionPrompt = try c.decodeIfPresent(String.self, forKey: .recognitionPrompt) ?? ""
        if let decoded = try c.decodeIfPresent(SpeechTransport.self, forKey: .speechTransport) {
            self.speechTransport = decoded == .automatic ? nil : decoded
        } else if let legacy = try c.decodeIfPresent(SpeechTransport.self, forKey: .speechTransportMode) {
            self.speechTransport = legacy == .automatic ? nil : legacy
        } else {
            self.speechTransport = nil
        }
    }

    /// Returns true when `id` is `"custom"` or `"custom-N"` (N >= 2, canonical integer),
    /// matching macOS `llm.IsCustom`.
    public static func isCustomID(_ id: String) -> Bool {
        if id == "custom" { return true }
        guard id.hasPrefix("custom-") else { return false }
        let suffix = String(id.dropFirst("custom-".count))
        guard let n = Int(suffix), n >= 2, String(n) == suffix else { return false }
        return true
    }

    /// Maps any numbered multi-account slot (`"custom-2"`, `"openai-2"`, `"codex-2"`, `"dashscope-2"`)
    /// back to its canonical Go preset ID (`"custom"`, `"openai"`, `"codex"`, `"dashscope"`).
    public static func canonicalPreset(for id: String) -> String {
        if let dash = id.lastIndex(of: "-") {
            let suffix = String(id[id.index(after: dash)...])
            if let n = Int(suffix), n >= 2, String(n) == suffix {
                let prefix = String(id[..<dash])
                if !prefix.isEmpty {
                    return prefix
                }
            }
        }
        return id
    }

    /// Returns the numeric slot suffix (`>= 2`) for a numbered multi-account slot, or `nil` for default slots.
    public static func slotNumber(for id: String) -> Int? {
        guard let dash = id.lastIndex(of: "-") else { return nil }
        let suffix = String(id[id.index(after: dash)...])
        guard let n = Int(suffix), n >= 2, String(n) == suffix else { return nil }
        return n
    }

    /// Generates the next unused slot ID for any base preset (`"<base>"`, `"<base>-2"`, `"<base>-3"`, ...).
    public static func nextSlotID(base: String, existingIDs: Set<String>) -> String {
        if !existingIDs.contains(base) {
            return base
        }
        var n = 2
        while existingIDs.contains("\(base)-\(n)") {
            n += 1
        }
        return "\(base)-\(n)"
    }

    /// Generates the next unused custom slot ID (`"custom"`, `"custom-2"`, `"custom-3"`, ...),
    /// matching macOS `providers.NextCustom`.
    public static func nextCustomID(existingIDs: Set<String>) -> String {
        nextSlotID(base: "custom", existingIDs: existingIDs)
    }
}

/// Sync policy for a `ProviderCredentialRef` (Voxt Cross-Platform Sync Primitive 2).
public enum CredentialSyncPolicy: String, Codable, Equatable, Hashable, Sendable {
    /// API keys synced via encrypted OS Keychain / E2EE Vault.
    case syncedVault = "synced_vault"
    /// Device-bound OAuth refresh tokens (never exported or synced across devices).
    case deviceLocal = "device_local"
}

/// Non-secret pointer to a provider account's Keychain credential (`CredentialRef`).
public struct ProviderCredentialRef: Codable, Equatable, Hashable, Sendable {
    public var credID: String
    /// `"api_key"`, `"oauth_token"`, or `"none"`.
    public var kind: String
    public var syncPolicy: CredentialSyncPolicy

    public init(credID: String, kind: String, syncPolicy: CredentialSyncPolicy) {
        self.credID = credID
        self.kind = kind
        self.syncPolicy = syncPolicy
    }
}

/// First-class configured provider account/instance stored in `AppSettings.providerAccounts`.
/// Follows Voxt's 5-Primitive Sync Protocol:
/// - Stable `id` + open capability strings (`capabilities`)
/// - Non-secret `credentialRef` separating `synced_vault` API keys from `device_local` OAuth tokens
/// - Lossless `unknownFields` passthrough so newer platforms never get clobbered on round-trip.
public struct ProviderAccount: Codable, Equatable, Identifiable, Sendable {
    /// Slot ID: default slot equals `providerID` (`"openai"`, `"codex"`, `"aliyun"`, `"custom"`),
    /// additional accounts append `-2`, `-3`, ... (`"openai-2"`, `"codex-2"`, `"custom-2"`).
    public var id: String
    /// Canonical brand ID in `AIProviderCatalog` (e.g. `"codex"`, `"openai"`, `"aliyun"`, `"volcengine"`, `"custom"`).
    public var providerID: String
    /// Optional user-facing label (e.g. `"Personal"`, `"Work"`, `"Company Proxy"`).
    public var label: String
    /// Optional custom LLM base URL override (required for `"custom"`).
    public var llmBaseURL: String
    /// Optional custom remote ASR endpoint override (falls back to `llmBaseURL` for `"custom"`).
    public var speechEndpoint: String
    /// Optional ASR App ID (e.g. Volcengine/Doubao legacy console).
    public var appID: String
    /// Cached OAuth identity email for display (ChatGPT Sign-In).
    public var email: String
    /// Cached OAuth account UID (`chatgpt_account_id`) for deduplication across re-logins.
    public var accountUID: String
    /// Whether this instance exposes Speech models (editable for `"custom"`, fixed by brand for built-ins).
    public var supportsSpeech: Bool
    /// Whether this instance exposes Language models (editable for `"custom"`, fixed by brand for built-ins).
    public var supportsLanguage: Bool
    /// Open capability tags (e.g. `["speech", "language", "runtime.cloud.http"]`).
    public var capabilities: [String]
    /// Non-secret credential reference (separates `synced_vault` vs `device_local`).
    public var credentialRef: ProviderCredentialRef?
    /// Curated enabled model IDs for Layer 2 -> Layer 3 filtering (empty = smart starter defaults unless `hasCuratedEnabledModels` is true).
    public var enabledModels: [String]
    /// True once the user has explicitly curated `enabledModels` (including disabling every model).
    public var hasCuratedEnabledModels: Bool
    /// User-added custom model IDs for this provider instance.
    public var customModelIDs: [String]
    /// Unknown string metadata preserved verbatim across cross-platform round-trips.
    public var unknownFields: [String: String]?

    public init(
        id: String,
        providerID: String,
        label: String = "",
        llmBaseURL: String = "",
        speechEndpoint: String = "",
        appID: String = "",
        email: String = "",
        accountUID: String = "",
        supportsSpeech: Bool = false,
        supportsLanguage: Bool = true,
        capabilities: [String]? = nil,
        credentialRef: ProviderCredentialRef? = nil,
        enabledModels: [String] = [],
        hasCuratedEnabledModels: Bool = false,
        customModelIDs: [String] = [],
        unknownFields: [String: String]? = nil
    ) {
        self.id = id
        self.providerID = providerID
        self.label = label
        self.llmBaseURL = llmBaseURL
        self.speechEndpoint = speechEndpoint
        self.appID = appID
        self.email = email
        self.accountUID = accountUID
        self.supportsSpeech = supportsSpeech
        self.supportsLanguage = supportsLanguage
        if let capabilities {
            self.capabilities = capabilities
        } else {
            var caps: [String] = []
            if supportsSpeech { caps.append("speech") }
            if supportsLanguage { caps.append("language") }
            caps.append(providerID == "codex" ? "runtime.cloud.oauth" : "runtime.cloud.http")
            self.capabilities = caps
        }
        self.credentialRef = credentialRef
        self.enabledModels = enabledModels
        self.hasCuratedEnabledModels = hasCuratedEnabledModels
        self.customModelIDs = customModelIDs
        self.unknownFields = unknownFields
    }

    public var effectiveSpeechEndpoint: String {
        let sp = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sp.isEmpty { return sp }
        return providerID == "custom" ? llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines) : ""
    }

    /// True once the user has explicitly curated `enabledModels` (including disabling every model).
    public var usesExplicitEnabledModels: Bool {
        hasCuratedEnabledModels || !enabledModels.isEmpty
    }

    enum CodingKeys: String, CodingKey {
        case id, providerID, label, llmBaseURL, speechEndpoint, appID, email, accountUID
        case supportsSpeech, supportsLanguage, capabilities, credentialRef
        case enabledModels, hasCuratedEnabledModels, customModelIDs, unknownFields
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        providerID = try c.decodeIfPresent(String.self, forKey: .providerID) ?? SavedProviderProfile.canonicalPreset(for: id)
        label = try c.decodeIfPresent(String.self, forKey: .label) ?? ""
        llmBaseURL = try c.decodeIfPresent(String.self, forKey: .llmBaseURL) ?? ""
        speechEndpoint = try c.decodeIfPresent(String.self, forKey: .speechEndpoint) ?? ""
        appID = try c.decodeIfPresent(String.self, forKey: .appID) ?? ""
        email = try c.decodeIfPresent(String.self, forKey: .email) ?? ""
        accountUID = try c.decodeIfPresent(String.self, forKey: .accountUID) ?? ""
        supportsSpeech = try c.decodeIfPresent(Bool.self, forKey: .supportsSpeech) ?? false
        supportsLanguage = try c.decodeIfPresent(Bool.self, forKey: .supportsLanguage) ?? true
        if let decodedCaps = try c.decodeIfPresent([String].self, forKey: .capabilities) {
            capabilities = decodedCaps
        } else {
            var caps: [String] = []
            if supportsSpeech { caps.append("speech") }
            if supportsLanguage { caps.append("language") }
            caps.append(providerID == "codex" ? "runtime.cloud.oauth" : "runtime.cloud.http")
            capabilities = caps
        }
        credentialRef = try c.decodeIfPresent(ProviderCredentialRef.self, forKey: .credentialRef)
        enabledModels = try c.decodeIfPresent([String].self, forKey: .enabledModels) ?? []
        hasCuratedEnabledModels = try c.decodeIfPresent(Bool.self, forKey: .hasCuratedEnabledModels) ?? false
        customModelIDs = try c.decodeIfPresent([String].self, forKey: .customModelIDs) ?? []
        unknownFields = try c.decodeIfPresent([String: String].self, forKey: .unknownFields)
    }

    /// True when this account's secret is strictly device-local (e.g. rotating OAuth refresh token).
    public var isDeviceLocalSecret: Bool {
        credentialRef?.syncPolicy == .deviceLocal || providerID == "codex"
    }

    /// Derives the LLM slot ID (`"dashscope"`, `"dashscope-2"`, `"openai"`, `"openai-2"`, `"codex"`, `"codex-2"`, `"custom-2"`).
    public func llmSlotID(canonicalLLMPreset: String?) -> String? {
        guard supportsLanguage, let base = canonicalLLMPreset, !base.isEmpty else { return nil }
        if let n = SavedProviderProfile.slotNumber(for: id) {
            return "\(base)-\(n)"
        }
        return base
    }

    /// Derives the Speech slot ID (`"aliyun"`, `"aliyun-2"`, `"doubao"`, `"doubao-2"`, `"openai"`, `"openai-2"`, `"custom-2"`).
    public func speechSlotID(canonicalSpeechPreset: String?) -> String? {
        guard supportsSpeech, let base = canonicalSpeechPreset, !base.isEmpty else { return nil }
        if let n = SavedProviderProfile.slotNumber(for: id) {
            return "\(base)-\(n)"
        }
        return base
    }
}

/// The iOS app's settings, kept as one JSON document (SettingsStore).
/// Field names follow the macOS settings where they mean the same, so that
/// a later sync can map them (issue #4684, milestone 4). Keys are never
/// here: they live in the Keychain (KeyStore).
public struct AppSettings: Codable, Equatable, Sendable {
    public struct General: Codable, Equatable, Sendable {
        public init() {}

        /// The UI language as a BCP-47 tag ("en", "zh-Hans"), or "" to follow the iPhone.
        public var language = ""
        /// The user's main language ("" follows the device's).
        public var mainLanguage = ""
        public var otherLanguages: [String] = []
    }

    public struct FeatureSettings: Codable, Equatable, Sendable {
        public init(
            cleanup: Bool = true,
            basicCleanup: Bool = true,
            structure: Bool = false,
            prompt: String = "",
            omitTrailingPeriod: Bool = false,
            chineseSpacing: ChineseSpacingMode = .latin
        ) {
            self.cleanup = cleanup
            self.basicCleanup = basicCleanup
            self.structure = structure
            self.prompt = prompt
            self.omitTrailingPeriod = omitTrailingPeriod
            self.chineseSpacing = chineseSpacing
        }

        public var cleanup = true
        /// Preserves macOS's built-in clean-up rules toggle across `.voxtlibrary` round-trips.
        public var basicCleanup = true
        public var structure = false
        public var prompt = ""
        public var omitTrailingPeriod = false
        public var chineseSpacing: ChineseSpacingMode = .latin

        enum CodingKeys: String, CodingKey {
            case cleanup, basicCleanup, structure, prompt, omitTrailingPeriod, chineseSpacing
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.cleanup = try c.decodeIfPresent(Bool.self, forKey: .cleanup) ?? true
            self.basicCleanup = try c.decodeIfPresent(Bool.self, forKey: .basicCleanup) ?? true
            self.structure = try c.decodeIfPresent(Bool.self, forKey: .structure) ?? false
            self.prompt = try c.decodeIfPresent(String.self, forKey: .prompt) ?? ""
            self.omitTrailingPeriod = try c.decodeIfPresent(Bool.self, forKey: .omitTrailingPeriod) ?? false
            self.chineseSpacing = try c.decodeIfPresent(ChineseSpacingMode.self, forKey: .chineseSpacing) ?? .latin
        }
    }

    public struct Translate: Codable, Equatable, Sendable {
        public init() {}

        public var cleanup = true
        public var prompt = ""
        public var targetLanguage = "en"
    }

    public struct LanguageModel: Codable, Equatable, Sendable {
        public init() {}

        public init(preset: String, baseURL: String = "", model: String = "") {
            self.preset = preset
            self.baseURL = baseURL
            self.model = model
        }

        /// A preset's id (VoxtCore.presets).
        public var preset = "openai"
        public var baseURL = ""
        public var model = ""
    }

    public struct Speech: Codable, Equatable, Sendable {
        public init() {}

        public var engine = SpeechEngineKind.onDevice
        /// Which on-device model runs when `engine == .onDevice` (Apple Speech built-in or an ANE model).
        public var localModel = LocalSpeechModelID.appleSpeech
        /// Only on the device: never send the audio to Apple's servers (Apple Speech only).
        public var requireOffline = true
        /// A remote speech preset id (VoxtCore.speechPresets).
        public var preset = "openai"
        public var endpoint = ""
        public var model = ""
        /// Optional App ID for speech services that use one (e.g. Doubao).
        public var appID = ""
        /// Engine .local: the local model cleans up the text once it is ready; off types what was recognised
        /// unless `useCloudCleanupWithLocalASR` explicitly opted into cloud cleanup.
        public var localCleanup = true
        /// Engine .local with `localCleanup == false`: explicitly route cleanup to the chosen cloud LLM
        /// instead of returning raw recognition-only text. Keeps legacy `localCleanup == false` offline by default.
        public var useCloudCleanupWithLocalASR = false
        /// Engine .local: which model recognises.
        public var localRecognition = LocalRecognitionChoice.qwen3_06B
        /// Which local model does it.
        public var localCleanupModel = LocalCleanupChoice.qwen3_4B
        /// Whether the user explicitly added the peer `On-Device ANE` provider in Settings → Providers.
        public var localANEProviderAdded = false
        /// Whether recognition and clean-up stay in memory together; nil: not chosen, so Voxt's recommendation.
        public var localMemory: LocalMemoryMode?
        /// True when both on-device ASR and on-device cleanup LLM are active (3-tier residency policy).
        public var hasLocalCleanupActive: Bool { engine == .local && localCleanup }
        /// Single-model mode exposes 2 residency tiers (`onDemand`, `turns` = keep warm briefly).
        /// Dual-model mode exposes 3 residency tiers (`onDemand`, `turns` = keep speech warm, `together` = keep both warm).
        public var availableMemoryModes: [LocalMemoryMode] {
            hasLocalCleanupActive ? [.onDemand, .turns, .together] : [.onDemand, .turns]
        }
        /// The mode in use (clamped to `.turns` when single-model mode has stored `.together`).
        public var memoryMode: LocalMemoryMode {
            let raw = localMemory ?? recommendedMemory
            if !hasLocalCleanupActive && raw == .together {
                return .turns
            }
            return raw
        }
        /// The 1.7B with the 4B takes turns even where both fit: loaded together they brought a memory warning on a 12 GB
        /// iPhone, and changing over takes 0.4 s.
        public var recommendedMemory: LocalMemoryMode {
            localCleanup && uses17B && localCleanupModel == .qwen3_4B ? .turns : LocalEngines.recommendedMemory
        }
        /// Both stay loaded because the user said so, not because Voxt recommends it.
        public var keepsBothModels: Bool { hasLocalCleanupActive && localMemory == .together }

        /// A backup from another iPhone may choose models this one cannot run: the defaults run on every one.
        public mutating func dropUnsupportedLocalModels(on device: Qwen3ASRANEDeviceCapability = Qwen3ASRANEModelStore.deviceCapability()) {
            if !localRecognition.runs(on: device) { localRecognition = .qwen3_06B }
            if !localCleanupModel.runs(on: device) { localCleanupModel = .qwen3_4B }
        }

        /// The on-device model that cleans up this feature's text, nil when the chosen language model does (LocalSwitchCore).
        func localCleanupName(for feature: Feature) -> String? {
            guard engine == .local, feature == .transcribe else { return nil }
            if localCleanup { return localCleanupModel.name }
            return useCloudCleanupWithLocalASR ? nil : "none"
        }

        public enum LocalSpeechTarget: Equatable, Sendable {
            case appleSpeech
            case qwen3_06B
            case qwen3_17B
        }

        /// Single source of truth for which on-device speech model is active, regardless of legacy `.localANE` / `.local` representation.
        public var localSpeechTarget: LocalSpeechTarget? {
            switch engine {
            case .remote: return nil
            case .localANE: return .qwen3_17B
            case .onDevice: return effectiveLocalModel == .qwen3ASR17BANE ? .qwen3_17B : .appleSpeech
            case .local: return localRecognition == .qwen3_17B ? .qwen3_17B : .qwen3_06B
            }
        }

        /// Effective local model even if an in-memory caller still sets legacy `engine = .localANE`.
        public var effectiveLocalModel: LocalSpeechModelID {
            engine == .localANE ? .qwen3ASR17BANE : localModel
        }

        /// The 1.7B recognises, whatever cleans up after it.
        public var uses17B: Bool {
            switch engine {
            case .localANE: true
            case .onDevice: localModel == .qwen3ASR17BANE
            case .local: localRecognition == .qwen3_17B
            case .remote: false
            }
        }

        enum CodingKeys: String, CodingKey {
            case engine, localModel, requireOffline, preset, endpoint, model, appID, localCleanup, useCloudCleanupWithLocalASR, localRecognition, localCleanupModel, localANEProviderAdded, localMemory
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let decodedEngine = try c.decodeIfPresent(SpeechEngineKind.self, forKey: .engine) ?? .onDevice
            let decodedLocal = try c.decodeIfPresent(LocalSpeechModelID.self, forKey: .localModel)
            if decodedEngine == .localANE {
                // Lossless migration from Build 94/95 `engine = "localANE"` into the unified local model catalog.
                // Never fall back to `decodedLocal` because older builds serialized `localModel = "appleSpeech"`.
                self.engine = .onDevice
                self.localModel = .qwen3ASR17BANE
            } else {
                self.engine = decodedEngine
                self.localModel = decodedLocal ?? .appleSpeech
            }
            self.requireOffline = try c.decodeIfPresent(Bool.self, forKey: .requireOffline) ?? true
            self.preset = try c.decodeIfPresent(String.self, forKey: .preset) ?? "openai"
            self.endpoint = try c.decodeIfPresent(String.self, forKey: .endpoint) ?? ""
            self.model = try c.decodeIfPresent(String.self, forKey: .model) ?? ""
            self.appID = try c.decodeIfPresent(String.self, forKey: .appID) ?? ""
            self.localCleanup = try c.decodeIfPresent(Bool.self, forKey: .localCleanup) ?? true
            self.useCloudCleanupWithLocalASR = try c.decodeIfPresent(Bool.self, forKey: .useCloudCleanupWithLocalASR) ?? false
            // a model this build does not know (settings synced from a newer one) reads as the default
            self.localRecognition = try c.decodeIfPresent(String.self, forKey: .localRecognition).flatMap(LocalRecognitionChoice.init) ?? .qwen3_06B
            self.localCleanupModel = try c.decodeIfPresent(String.self, forKey: .localCleanupModel).flatMap(LocalCleanupChoice.init) ?? .qwen3_4B
            self.localANEProviderAdded = try c.decodeIfPresent(Bool.self, forKey: .localANEProviderAdded) ?? false
            self.localMemory = try c.decodeIfPresent(String.self, forKey: .localMemory).flatMap(LocalMemoryMode.init)
        }
    }

    /// How long the main app holds the background microphone open while idle (used only when
    /// background mic mode is active, e.g. on-device ANE speech or manual host-app mode).
    public enum BackgroundMicIdleTimeout: String, Codable, CaseIterable, Sendable {
        case afterEachUse = "after_each_use"
        case fiveMinutes = "5m"
        case thirtyMinutes = "30m"

        public var duration: Duration {
            switch self {
            case .afterEachUse: .zero
            case .fiveMinutes: .seconds(300)
            case .thirtyMinutes: .seconds(1800)
            }
        }

        public var minutes: Int {
            switch self {
            case .afterEachUse: 0
            case .fiveMinutes: 5
            case .thirtyMinutes: 30
            }
        }
    }

    /// The Voxt keyboard (iOS only).
    public struct Keyboard: Codable, Equatable, Sendable {
        public init() {}

        /// Opening the app turns the keyboard's session on, so that the
        /// keyboard works in other apps without coming back here. Off by default
        /// so users who do not use the keyboard do not hold the mic in the background.
        public var ready = false
        /// Set to true once the user has chosen or dismissed the one-time prompt
        /// offering experimental in-keyboard recording (shown in Onboarding or Home).
        public var inKeyboardMicPromptDismissed = false
        /// Idle timeout before releasing the main-app background microphone hold.
        public var idleTimeout: BackgroundMicIdleTimeout = .fiveMinutes

        enum CodingKeys: String, CodingKey {
            case ready, inKeyboardMicPromptDismissed, idleTimeout
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            ready = try c.decodeIfPresent(Bool.self, forKey: .ready) ?? false
            inKeyboardMicPromptDismissed = try c.decodeIfPresent(Bool.self, forKey: .inKeyboardMicPromptDismissed) ?? false
            let rawTimeout = try c.decodeIfPresent(String.self, forKey: .idleTimeout)
            idleTimeout = rawTimeout.flatMap(BackgroundMicIdleTimeout.init) ?? .fiveMinutes
        }
    }

    public struct Dictionary: Codable, Equatable, Sendable {
        public init() {}

        public var enabled = true
        /// Free-text speech context sent to ASR (who speaks, domain, topic),
        /// active regardless of `enabled` (matching macOS `settings.Dictionary.SpeechContext`).
        public var speechContext = ""
        /// Markdown notes for the language model (never sent to ASR).
        public var notes = ""
        /// Preserves macOS's `Dictionary.NotesOff` toggle across `.voxtlibrary` round-trips.
        public var notesOff = false
        public var terms: [Term] = []
        /// Opt-in Advanced mode toggle (reveals multi-provider profiles, speech context, notes).
        public var advancedEnabled = false

        enum CodingKeys: String, CodingKey {
            case enabled, speechContext, notes, notesOff, terms, advancedEnabled
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
            self.speechContext = try c.decodeIfPresent(String.self, forKey: .speechContext) ?? ""
            self.notes = try c.decodeIfPresent(String.self, forKey: .notes) ?? ""
            self.notesOff = try c.decodeIfPresent(Bool.self, forKey: .notesOff) ?? false
            self.terms = try c.decodeIfPresent([Term].self, forKey: .terms) ?? []
            self.advancedEnabled = try c.decodeIfPresent(Bool.self, forKey: .advancedEnabled) ?? false
        }
    }

    /// Developer / power-user fine-tuning options (accessible directly from Settings).
    public struct Developer: Codable, Equatable, Sendable {
        public init() {}

        /// Legacy flag preserved for backward compatibility; Developer Options are now directly accessible.
        public var enabled = false
        /// Streams audio to the ASR engine during recording when supported.
        public var liveStreamingEnabled = true
        /// Pre-runs LLM cleanup on speech pauses and at Stop to hide latency.
        public var speculativeHeadStartEnabled = true
        /// Uses OpenAI Predicted Outputs for faster transcribe cleanup on gpt-4.1* / gpt-4o*.
        public var predictedOutputsEnabled = true
        /// Experimental isolated in-keyboard WebKit audio capture (default OFF;
        /// falls back automatically to container-app Route A whenever unavailable).
        public var experimentalInKeyboardMic = false
        /// Optional full raw system prompt override for Transcribe (empty = shared built-in template).
        public var transcribeSystemPromptOverride = ""
        /// Optional full raw system prompt override for Translate (empty = shared built-in template).
        public var translateSystemPromptOverride = ""
    }

    /// Optional speech-model override for long / Main App sessions (`speech.long` role).
    /// When `nil`, inherits the primary `speech` setting (zero breaking change).
    public struct SpeechRoleOverride: Codable, Equatable, Sendable {
        public var engine: SpeechEngineKind
        public var localModel: LocalSpeechModelID
        public var accountID: String
        public var slotID: String
        public var model: String

        public init(
            engine: SpeechEngineKind = .remote,
            localModel: LocalSpeechModelID = .appleSpeech,
            accountID: String = "",
            slotID: String = "",
            model: String = ""
        ) {
            self.engine = engine
            self.localModel = localModel
            self.accountID = accountID
            self.slotID = slotID
            self.model = model
        }
    }

    /// Optional language-model override for meeting summaries & follow-up Q&A (`llm.reasoning` role).
    /// When `nil`, inherits the primary `languageModel` setting (zero breaking change).
    public struct LanguageRoleOverride: Codable, Equatable, Sendable {
        public var accountID: String
        public var slotID: String
        public var model: String

        public init(accountID: String, slotID: String, model: String = "") {
            self.accountID = accountID
            self.slotID = slotID
            self.model = model
        }
    }

    public static let currentVersion = 3

    public var version = AppSettings.currentVersion
    public var general = General()
    public var transcribe = FeatureSettings(cleanup: true, structure: true)
    public var translate = Translate()
    public var rewrite = FeatureSettings(cleanup: true, structure: false)
    public var languageModel = LanguageModel()
    /// Single source of truth for local-engine loading and routing: turning off dictation cleanup
    /// always suppresses local cleanup LLM loading/execution regardless of stored `speech.localCleanup`.
    public var effectiveLocalSpeech: AppSettings.Speech {
        var s = speech
        if !transcribe.cleanup {
            s.localCleanup = false
        }
        return s
    }

    /// One-time migration for Build 141's `/v1/models` auto-enable corruption bug
    /// (e.g. voice-chat `qwen-audio-3.1-realtime-flash` or file-only `fun-asr-flash-2026-06-15`
    /// written over the user's working model) and retired DashScope snapshots verified
    /// to return `"Model not exist."`. Not a general runtime fallback.
    @discardableResult
    public mutating func repairCorruptedAliyunSpeechSelection() -> Bool {
        var changed = false
        if speech.engine == .remote,
           SavedProviderProfile.canonicalPreset(for: speech.preset) == "aliyun" {
            let trimmed = speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
            if let replacement = SpeechModelCompatibility.retiredAliyunSpeechModelReplacements[trimmed.lowercased()] {
                speech.model = replacement
                changed = true
            }
        }
        for idx in savedSpeechServices.indices {
            guard SavedProviderProfile.canonicalPreset(for: savedSpeechServices[idx].preset) == "aliyun"
                    || SavedProviderProfile.canonicalPreset(for: savedSpeechServices[idx].id) == "aliyun" else {
                continue
            }
            let trimmed = savedSpeechServices[idx].model.trimmingCharacters(in: .whitespacesAndNewlines)
            if let replacement = SpeechModelCompatibility.retiredAliyunSpeechModelReplacements[trimmed.lowercased()] {
                savedSpeechServices[idx].model = replacement
                changed = true
            }
        }
        return changed
    }

    public var speech = Speech()
    /// Saved remote language model profiles (including remembered per-preset settings & custom-N slots).
    public var savedLanguageModels: [SavedProviderProfile] = []
    /// ID of the active profile in `savedLanguageModels` (kept synced with `languageModel.preset`).
    public var activeLanguageModelID = "openai"
    /// Saved remote speech service profiles (including remembered per-preset settings & custom-N slots).
    public var savedSpeechServices: [SavedProviderProfile] = []
    /// ID of the active profile in `savedSpeechServices` (kept synced with `speech.preset`).
    public var activeSpeechServiceID = "openai"
    public var dictionary = Dictionary()
    public var snippets: [Snippet] = []
    public var keyboard = Keyboard()
    public var developer = Developer()
    public var diagnostics = DiagnosticsConfig()
    /// Unified configured provider accounts/instances (default + multi-account + custom OpenAI-compatible).
    /// Non-secret metadata only; secrets live strictly in Keychain.
    public var providerAccounts: [ProviderAccount] = []
    /// Connected external apps & custom MCP servers (non-secret metadata only; tokens live in Keychain).
    public var connectors: [KotoMCPServerConfig] = []
    /// Connector IDs that automatically receive newly generated summary artifacts (defaults to empty = OFF).
    public var autoSendConnectorIDs: [String] = []
    /// Pinned Speech models (`"<accountID>::<modelID>"` or `"local::apple"` / `"local::qwen"`).
    public var pinnedSpeechModels: [String] = []
    /// Pinned Language models (`"<accountID>::<modelID>"`).
    public var pinnedLanguageModels: [String] = []
    /// Recently selected Speech models (ring buffer, max 5).
    public var recentSpeechModels: [String] = []
    /// Recently selected Language models (ring buffer, max 5).
    public var recentLanguageModels: [String] = []
    /// Optional speech override for long / Main App recordings (`nil` = inherit primary `speech`).
    public var speechLongOverride: SpeechRoleOverride? = nil
    /// Optional language model override for meeting summaries & follow-up Q&A (`nil` = inherit primary `languageModel`).
    public var summaryLLMOverride: LanguageRoleOverride? = nil
    /// The feature the voice screen opens with.
    public var lastFeature = Feature.transcribe

    public init() {}

    enum CodingKeys: String, CodingKey {
        case version, general, transcribe, translate, rewrite, languageModel, speech
        case savedLanguageModels, activeLanguageModelID, savedSpeechServices, activeSpeechServiceID
        case dictionary, snippets, keyboard, developer, diagnostics, providerAccounts, connectors, autoSendConnectorIDs
        case pinnedSpeechModels, pinnedLanguageModels, recentSpeechModels, recentLanguageModels
        case speechLongOverride, summaryLLMOverride
        case lastFeature
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.version = try c.decodeIfPresent(Int.self, forKey: .version) ?? AppSettings.currentVersion
        self.general = try c.decodeIfPresent(General.self, forKey: .general) ?? General()
        self.transcribe = try c.decodeIfPresent(FeatureSettings.self, forKey: .transcribe) ?? FeatureSettings(cleanup: true, structure: true)
        self.translate = try c.decodeIfPresent(Translate.self, forKey: .translate) ?? Translate()
        self.rewrite = try c.decodeIfPresent(FeatureSettings.self, forKey: .rewrite) ?? FeatureSettings(cleanup: true, structure: false)
        self.languageModel = try c.decodeIfPresent(LanguageModel.self, forKey: .languageModel) ?? LanguageModel()
        self.speech = try c.decodeIfPresent(Speech.self, forKey: .speech) ?? Speech()
        let decodedLLMs = try c.decodeIfPresent([SavedProviderProfile].self, forKey: .savedLanguageModels)
        let decodedActiveLLM = try c.decodeIfPresent(String.self, forKey: .activeLanguageModelID)
        let decodedSpeech = try c.decodeIfPresent([SavedProviderProfile].self, forKey: .savedSpeechServices)
        let decodedActiveSpeech = try c.decodeIfPresent(String.self, forKey: .activeSpeechServiceID)
        self.dictionary = try c.decodeIfPresent(Dictionary.self, forKey: .dictionary) ?? Dictionary()
        self.snippets = try c.decodeIfPresent([Snippet].self, forKey: .snippets) ?? []
        self.keyboard = try c.decodeIfPresent(Keyboard.self, forKey: .keyboard) ?? Keyboard()
        self.developer = try c.decodeIfPresent(Developer.self, forKey: .developer) ?? Developer()
        self.diagnostics = try c.decodeIfPresent(DiagnosticsConfig.self, forKey: .diagnostics) ?? DiagnosticsConfig()
        self.providerAccounts = try c.decodeIfPresent([ProviderAccount].self, forKey: .providerAccounts) ?? []
        self.connectors = try c.decodeIfPresent([KotoMCPServerConfig].self, forKey: .connectors) ?? []
        self.autoSendConnectorIDs = try c.decodeIfPresent([String].self, forKey: .autoSendConnectorIDs) ?? []
        self.pinnedSpeechModels = try c.decodeIfPresent([String].self, forKey: .pinnedSpeechModels) ?? []
        self.pinnedLanguageModels = try c.decodeIfPresent([String].self, forKey: .pinnedLanguageModels) ?? []
        self.recentSpeechModels = try c.decodeIfPresent([String].self, forKey: .recentSpeechModels) ?? []
        self.recentLanguageModels = try c.decodeIfPresent([String].self, forKey: .recentLanguageModels) ?? []
        self.speechLongOverride = try c.decodeIfPresent(SpeechRoleOverride.self, forKey: .speechLongOverride)
        self.summaryLLMOverride = try c.decodeIfPresent(LanguageRoleOverride.self, forKey: .summaryLLMOverride)
        self.lastFeature = try c.decodeIfPresent(Feature.self, forKey: .lastFeature) ?? .transcribe

        if let decodedLLMs {
            self.savedLanguageModels = decodedLLMs
            self.activeLanguageModelID = decodedActiveLLM ?? self.languageModel.preset
        } else {
            self.savedLanguageModels = []
            self.activeLanguageModelID = self.languageModel.preset
            if !self.languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self.backfillSavedLanguageModelFromLegacy()
            }
        }

        if let decodedSpeech {
            self.savedSpeechServices = decodedSpeech
            self.activeSpeechServiceID = decodedActiveSpeech ?? self.speech.preset
        } else {
            self.savedSpeechServices = []
            self.activeSpeechServiceID = self.speech.preset
            if !self.speech.preset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self.backfillSavedSpeechServiceFromLegacy()
            }
        }
    }
}

public extension AppSettings {
    /// The main language: the setting, else the device's preferred one
    /// (a lang code: "zh", "en").
    func mainLanguage(preferred: [String] = Locale.preferredLanguages) -> String {
        if !general.mainLanguage.isEmpty {
            return general.mainLanguage
        }
        guard let first = preferred.first else {
            return "en"
        }
        return Locale(identifier: first).language.languageCode?.identifier ?? "en"
    }

    /// The glossary the requests carry: none when the dictionary is off.
    var activeTerms: [Term] {
        dictionary.enabled ? dictionary.terms.filter { !$0.term.trimmingCharacters(in: .whitespaces).isEmpty } : []
    }

    /// The notes the requests carry (strictly for LLM cleanup, never ASR).
    var activeNotes: String? {
        dictionary.enabled && !dictionary.notes.isEmpty ? dictionary.notes : nil
    }

    /// Free-text speech context sent to remote ASR (who speaks, domain, topic).
    /// Active even when `dictionary.enabled == false`, matching macOS `settings.go:309`.
    var activeSpeechContext: String? {
        let trimmed = dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    /// Currently active remote speech profile (reflecting live `speech` fields plus preserved metadata).
    var activeSpeechProfile: SavedProviderProfile {
        let trimmed = speech.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = trimmed.isEmpty ? activeSpeechServiceID.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
        let existing = savedSpeechServices.first(where: { $0.id == id })
        return SavedProviderProfile(
            id: id,
            preset: existing?.preset ?? (id.isEmpty ? "" : SavedProviderProfile.canonicalPreset(for: id)),
            label: existing?.label ?? "",
            endpoint: speech.endpoint,
            model: speech.model,
            appID: speech.appID,
            recognitionPrompt: existing?.recognitionPrompt ?? "",
            speechTransport: existing?.speechTransport
        )
    }

    /// Currently active language model profile (reflecting live `languageModel` fields plus preserved metadata).
    var activeLanguageModelProfile: SavedProviderProfile {
        let trimmed = languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = trimmed.isEmpty ? activeLanguageModelID.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
        let existing = savedLanguageModels.first(where: { $0.id == id })
        return SavedProviderProfile(
            id: id,
            preset: existing?.preset ?? (id.isEmpty ? "" : SavedProviderProfile.canonicalPreset(for: id)),
            label: existing?.label ?? "",
            endpoint: languageModel.baseURL,
            model: languageModel.model,
            appID: "",
            recognitionPrompt: existing?.recognitionPrompt ?? ""
        )
    }

    // MARK: - Multi-Model Saved Speech Profiles

    /// Snapshots the live `speech` struct fields into `savedSpeechServices`, preserving label and recognitionPrompt.
    mutating func syncCurrentSpeechToSaved() {
        let profile = activeSpeechProfile
        guard !profile.id.isEmpty else { return }
        activeSpeechServiceID = profile.id
        upsertSavedSpeechService(profile, activate: false)
    }

    /// Upserts a speech profile by `id` (preserving existing non-empty `label`/`recognitionPrompt` if omitted).
    mutating func upsertSavedSpeechService(_ profile: SavedProviderProfile, activate: Bool = false) {
        guard !profile.id.isEmpty else { return }
        if let idx = savedSpeechServices.firstIndex(where: { $0.id == profile.id }) {
            var updated = profile
            if updated.label.isEmpty && !savedSpeechServices[idx].label.isEmpty {
                updated.label = savedSpeechServices[idx].label
            }
            if updated.recognitionPrompt.isEmpty && !savedSpeechServices[idx].recognitionPrompt.isEmpty {
                updated.recognitionPrompt = savedSpeechServices[idx].recognitionPrompt
            }
            if updated.speechTransport == nil && savedSpeechServices[idx].speechTransport != nil {
                updated.speechTransport = savedSpeechServices[idx].speechTransport
            }
            savedSpeechServices[idx] = updated
        } else {
            savedSpeechServices.append(profile)
        }
        if activate {
            applyActiveSpeechProfile(profile)
        }
    }

    /// Returns the saved transport override for a speech slot (`.automatic` when unset).
    public func savedSpeechTransport(forSlotID slotID: String) -> SpeechTransport {
        savedSpeechServices.first(where: { $0.id == slotID })?.speechTransport ?? .automatic
    }

    /// Switches active speech service to an existing saved profile by `id` in one call,
    /// snapshotting the previous active profile first so no fields are lost.
    @discardableResult
    mutating func selectSpeechService(id: String) -> SavedProviderProfile? {
        let normalizedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedID.isEmpty else { return nil }
        snapshotCurrentSpeechIfConfigured()
        guard let target = savedSpeechServices.first(where: { $0.id == normalizedID }) else {
            return nil
        }
        applyActiveSpeechProfile(target)
        return target
    }

    /// Switches to `preset` (`"aliyun"`, `"soniox"`, `"openai"`, `"custom"`, ...),
    /// remembering the previous preset's fields and restoring any previously saved fields for `preset`.
    @discardableResult
    mutating func selectSpeechPreset(_ preset: String) -> SavedProviderProfile {
        let normalizedID = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedID.isEmpty else {
            snapshotCurrentSpeechIfConfigured()
            activeSpeechServiceID = ""
            speech.preset = ""
            speech.endpoint = ""
            speech.model = ""
            speech.appID = ""
            return SavedProviderProfile(id: "")
        }
        snapshotCurrentSpeechIfConfigured()
        if let existing = savedSpeechServices.first(where: { $0.id == normalizedID }) {
            applyActiveSpeechProfile(existing)
            return existing
        }
        let created = SavedProviderProfile(id: normalizedID)
        savedSpeechServices.append(created)
        applyActiveSpeechProfile(created)
        return created
    }

    /// Adds a new custom speech service slot (`"custom"`, `"custom-2"`, `"custom-3"`, ...),
    /// matching macOS `providers.NextCustom`, and selects it as active.
    @discardableResult
    mutating func addCustomSpeechService(
        label: String = "",
        endpoint: String = "",
        model: String = "",
        appID: String = ""
    ) -> SavedProviderProfile {
        snapshotCurrentSpeechIfConfigured()
        var existingIDs = Set(savedSpeechServices.map(\.id))
        if SavedProviderProfile.isCustomID(speech.preset) {
            existingIDs.insert(speech.preset)
        }
        let id = SavedProviderProfile.nextCustomID(existingIDs: existingIDs)
        let profile = SavedProviderProfile(
            id: id,
            preset: "custom",
            label: label,
            endpoint: endpoint,
            model: model,
            appID: appID
        )
        savedSpeechServices.append(profile)
        applyActiveSpeechProfile(profile)
        return profile
    }

    /// Removes a saved speech profile by `id`. If it was active, clears active selection
    /// so callers explicitly prompt the user to choose a replacement (no silent fallback).
    @discardableResult
    mutating func removeSavedSpeechService(id: String) -> Bool {
        let normalizedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let idx = savedSpeechServices.firstIndex(where: { $0.id == normalizedID }) else {
            return false
        }
        let wasActive = (activeSpeechServiceID == normalizedID || speech.preset == normalizedID)
        savedSpeechServices.remove(at: idx)
        if wasActive {
            activeSpeechServiceID = ""
            speech.preset = ""
            speech.endpoint = ""
            speech.model = ""
            speech.appID = ""
        }
        return true
    }

    // MARK: - Multi-Model Saved Language Model Profiles

    /// Snapshots the live `languageModel` struct fields into `savedLanguageModels`, preserving label and recognitionPrompt.
    mutating func syncCurrentLanguageModelToSaved() {
        let profile = activeLanguageModelProfile
        guard !profile.id.isEmpty else { return }
        activeLanguageModelID = profile.id
        upsertSavedLanguageModel(profile, activate: false)
    }

    /// Upserts a language model profile by `id` (preserving existing non-empty `label`/`recognitionPrompt` if omitted).
    mutating func upsertSavedLanguageModel(_ profile: SavedProviderProfile, activate: Bool = false) {
        guard !profile.id.isEmpty else { return }
        if let idx = savedLanguageModels.firstIndex(where: { $0.id == profile.id }) {
            var updated = profile
            if updated.label.isEmpty && !savedLanguageModels[idx].label.isEmpty {
                updated.label = savedLanguageModels[idx].label
            }
            if updated.recognitionPrompt.isEmpty && !savedLanguageModels[idx].recognitionPrompt.isEmpty {
                updated.recognitionPrompt = savedLanguageModels[idx].recognitionPrompt
            }
            savedLanguageModels[idx] = updated
        } else {
            savedLanguageModels.append(profile)
        }
        if activate {
            applyActiveLanguageModelProfile(profile)
        }
    }

    /// Switches active language model to an existing saved profile by `id` in one call,
    /// snapshotting the previous active profile first so no fields are lost.
    @discardableResult
    mutating func selectLanguageModel(id: String) -> SavedProviderProfile? {
        let normalizedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedID.isEmpty else { return nil }
        snapshotCurrentLanguageModelIfConfigured()
        guard let target = savedLanguageModels.first(where: { $0.id == normalizedID }) else {
            return nil
        }
        applyActiveLanguageModelProfile(target)
        return target
    }

    /// Switches to `preset` (`"openai"`, `"deepseek"`, `"openrouter"`, `"custom"`, ...),
    /// remembering the previous preset's fields and restoring any previously saved fields for `preset`.
    @discardableResult
    mutating func selectLanguageModelPreset(_ preset: String) -> SavedProviderProfile {
        let normalizedID = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedID.isEmpty else {
            snapshotCurrentLanguageModelIfConfigured()
            activeLanguageModelID = ""
            languageModel = LanguageModel(preset: "")
            return SavedProviderProfile(id: "")
        }
        snapshotCurrentLanguageModelIfConfigured()
        if let existing = savedLanguageModels.first(where: { $0.id == normalizedID }) {
            applyActiveLanguageModelProfile(existing)
            return existing
        }
        let created = SavedProviderProfile(id: normalizedID)
        savedLanguageModels.append(created)
        applyActiveLanguageModelProfile(created)
        return created
    }

    /// Adds a new custom language model slot (`"custom"`, `"custom-2"`, `"custom-3"`, ...),
    /// matching macOS `providers.NextCustom`, and selects it as active.
    @discardableResult
    mutating func addCustomLanguageModel(
        label: String = "",
        baseURL: String = "",
        model: String = ""
    ) -> SavedProviderProfile {
        snapshotCurrentLanguageModelIfConfigured()
        var existingIDs = Set(savedLanguageModels.map(\.id))
        if SavedProviderProfile.isCustomID(languageModel.preset) {
            existingIDs.insert(languageModel.preset)
        }
        let id = SavedProviderProfile.nextCustomID(existingIDs: existingIDs)
        let profile = SavedProviderProfile(
            id: id,
            preset: "custom",
            label: label,
            endpoint: baseURL,
            model: model
        )
        savedLanguageModels.append(profile)
        applyActiveLanguageModelProfile(profile)
        return profile
    }

    /// Removes a saved language model profile by `id`. If it was active, clears active selection
    /// so callers explicitly prompt the user to choose a replacement (no silent fallback).
    @discardableResult
    mutating func removeSavedLanguageModel(id: String) -> Bool {
        let normalizedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let idx = savedLanguageModels.firstIndex(where: { $0.id == normalizedID }) else {
            return false
        }
        let wasActive = (activeLanguageModelID == normalizedID || languageModel.preset == normalizedID)
        savedLanguageModels.remove(at: idx)
        if wasActive {
            activeLanguageModelID = ""
            languageModel = LanguageModel(preset: "")
        }
        return true
    }

    /// Resolves a configured language model provider for an explicit slot + model override
    /// (used both by `summaryLLMOverride` and by one-off Regenerate sheet model overrides).
    func resolvedLanguageProvider(
        slotID: String,
        accountID: String? = nil,
        modelOverride: String? = nil,
        keys: KeyStore
    ) -> (provider: CoreProvider, keyAccount: String, modelLabel: String)? {
        let trimmedSlot = slotID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedSlot.isEmpty else { return nil }
        let saved = savedLanguageModels.first(where: { $0.id == trimmedSlot })
        let account = accountID.flatMap { aid in providerAccounts.first(where: { $0.id == aid }) }
            ?? providerAccounts.first(where: { $0.id == trimmedSlot })
        guard account != nil || saved != nil else { return nil }
        let canonical = saved?.preset.isEmpty == false
            ? saved!.preset
            : SavedProviderProfile.canonicalPreset(for: trimmedSlot)
        let baseURLRaw: String = {
            if let ep = account?.llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines), !ep.isEmpty {
                return ep
            }
            if let ep = saved?.endpoint.trimmingCharacters(in: .whitespacesAndNewlines), !ep.isEmpty {
                return ep
            }
            return trimmedSlot == languageModel.preset ? languageModel.baseURL : ""
        }()
        let modelRaw: String = {
            if let m = modelOverride?.trimmingCharacters(in: .whitespacesAndNewlines), !m.isEmpty {
                return m
            }
            if let m = saved?.model.trimmingCharacters(in: .whitespacesAndNewlines), !m.isEmpty {
                return m
            }
            return trimmedSlot == languageModel.preset ? languageModel.model : ""
        }()
        let keyAccount = KeyAccount.languageModel(trimmedSlot)
        let provider = CoreProvider(
            preset: canonical,
            baseURL: baseURLRaw.isEmpty ? nil : baseURLRaw,
            model: modelRaw.isEmpty ? nil : modelRaw,
            key: keys.key(keyAccount)
        )
        let label = modelRaw.isEmpty ? canonical : modelRaw
        return (provider, keyAccount, label)
    }

    /// Resolves the language model used for meeting summaries and follow-up Q&A (`llm.reasoning` role).
    /// Returns `nil` when an explicit override is stale/invalid (never silently bills primary).
    func resolvedLLMForSummary(keys: KeyStore) -> (provider: CoreProvider, keyAccount: String, modelLabel: String)? {
        if let override = summaryLLMOverride {
            return resolvedLanguageProvider(
                slotID: override.slotID,
                accountID: override.accountID,
                modelOverride: override.model,
                keys: keys
            )
        }
        let presetID = languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !presetID.isEmpty else { return nil }
        let primary = languageModel.provider(keys: keys)
        let keyAccount = KeyAccount.languageModel(presetID)
        let modelRaw = languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
        let label = modelRaw.isEmpty ? primary.preset : modelRaw
        return (primary, keyAccount, label)
    }

    /// True when the user has a usable model configured for automatic meeting summaries.
    /// - When an explicit `summaryLLMOverride` is set, only checks that override (independent of dictation `transcribe.cleanup`).
    /// - When inheriting the default language model, requires `transcribe.cleanup == true` and a usable provider.
    public func hasConfiguredSummaryModel(keys: KeyStore) -> Bool {
        if let override = summaryLLMOverride {
            guard let resolved = resolvedLanguageProvider(
                slotID: override.slotID,
                accountID: override.accountID,
                modelOverride: override.model,
                keys: keys
            ) else {
                return false
            }
            return Self.isUsableSummaryProvider(resolved.provider)
        }
        guard transcribe.cleanup else { return false }
        return Self.isUsableSummaryProvider(languageModel.provider(keys: keys))
    }

    private static func isUsableSummaryProvider(_ provider: CoreProvider) -> Bool {
        let preset = provider.preset.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !preset.isEmpty, preset != "none", preset != "off" else { return false }
        let hasKey = !(provider.key?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let hasCustomBase = (preset == "custom" || preset == "ollama")
            && !(provider.baseURL?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        return hasKey || hasCustomBase
    }

    /// Resolves the speech configuration for long / Main App recordings (`speech.long` role).
    /// Returns `nil` when an explicit `.remote` override is malformed/stale (never silently falls back to primary).
    func resolvedSpeechForLongSession() -> AppSettings.Speech? {
        guard let override = speechLongOverride else { return speech }
        var resolved = speech
        resolved.engine = override.engine
        if override.engine != .remote {
            resolved.localModel = override.engine == .localANE ? .qwen3ASR17BANE : override.localModel
            return resolved
        }
        let slotID = override.slotID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !slotID.isEmpty else { return nil }
        let saved = savedSpeechServices.first(where: { $0.id == slotID })
        let account = providerAccounts.first(where: { $0.id == override.accountID })
        guard account != nil || saved != nil else { return nil }
        resolved.preset = slotID
        if let ep = account?.speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines), !ep.isEmpty {
            resolved.endpoint = ep
        } else if account?.providerID == "custom",
                  let ep = account?.llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines), !ep.isEmpty {
            resolved.endpoint = ep
        } else {
            resolved.endpoint = saved?.endpoint ?? ""
        }
        let m = override.model.trimmingCharacters(in: .whitespacesAndNewlines)
        resolved.model = m.isEmpty ? (saved?.model ?? "") : m
        resolved.appID = (account?.appID.isEmpty == false ? account?.appID : saved?.appID) ?? ""
        return resolved
    }

    /// Keeps existing `providerAccounts` endpoints (and non-empty `appID`) aligned with
    /// `savedLanguageModels` / `savedSpeechServices` after import or older-peer sync,
    /// because resolution helpers prefer `providerAccounts` overrides over saved profiles.
    mutating func reconcileProviderAccountsFromSavedProfiles() {
        for idx in providerAccounts.indices {
            let providerID = providerAccounts[idx].providerID
            let llmSlot: String?
            let speechSlot: String?
            if providerID == "custom" {
                llmSlot = providerAccounts[idx].supportsLanguage ? providerAccounts[idx].id : nil
                speechSlot = providerAccounts[idx].supportsSpeech ? providerAccounts[idx].id : nil
            } else {
                let canonicalLLM = providerID == "aliyun" ? "dashscope" : providerID
                let canonicalSpeech = providerID == "volcengine" ? "doubao" : providerID
                llmSlot = providerAccounts[idx].llmSlotID(canonicalLLMPreset: canonicalLLM)
                speechSlot = providerAccounts[idx].speechSlotID(canonicalSpeechPreset: canonicalSpeech)
            }
            if let llmSlot, let saved = savedLanguageModels.first(where: { $0.id == llmSlot }) {
                providerAccounts[idx].llmBaseURL = saved.endpoint
                let savedModel = saved.model.trimmingCharacters(in: .whitespacesAndNewlines)
                if !savedModel.isEmpty {
                    if providerID == "custom", !providerAccounts[idx].customModelIDs.contains(savedModel) {
                        providerAccounts[idx].customModelIDs.append(savedModel)
                    }
                    if !providerAccounts[idx].hasCuratedEnabledModels,
                       !providerAccounts[idx].enabledModels.isEmpty,
                       !providerAccounts[idx].enabledModels.contains(savedModel) {
                        providerAccounts[idx].enabledModels.append(savedModel)
                    }
                }
            }
            if let speechSlot, let saved = savedSpeechServices.first(where: { $0.id == speechSlot }) {
                providerAccounts[idx].speechEndpoint = saved.endpoint
                if !saved.appID.isEmpty {
                    providerAccounts[idx].appID = saved.appID
                }
                let savedModel = saved.model.trimmingCharacters(in: .whitespacesAndNewlines)
                if !savedModel.isEmpty {
                    if providerID == "custom", !providerAccounts[idx].customModelIDs.contains(savedModel) {
                        providerAccounts[idx].customModelIDs.append(savedModel)
                    }
                    if !providerAccounts[idx].hasCuratedEnabledModels,
                       !providerAccounts[idx].enabledModels.isEmpty,
                       !providerAccounts[idx].enabledModels.contains(savedModel) {
                        providerAccounts[idx].enabledModels.append(savedModel)
                    }
                }
            }
        }
    }

    /// Resets developer tuning toggles and custom feature rules back to factory defaults
    /// without hiding the Developer section or clearing API keys/dictionary.
    mutating func resetDeveloperDefaults() {
        let keepVisible = developer.enabled
        developer = Developer()
        developer.enabled = keepVisible
        transcribe.cleanup = true
        transcribe.structure = true
        transcribe.prompt = ""
        translate.cleanup = true
        translate.prompt = ""
        rewrite.cleanup = true
        rewrite.prompt = ""
    }
}

internal extension AppSettings {
    mutating func backfillSavedLanguageModelFromLegacy() {
        let id = languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else {
            activeLanguageModelID = ""
            return
        }
        activeLanguageModelID = id
        if savedLanguageModels.isEmpty {
            savedLanguageModels = [
                SavedProviderProfile(
                    id: id,
                    endpoint: languageModel.baseURL,
                    model: languageModel.model
                )
            ]
        }
    }

    mutating func backfillSavedSpeechServiceFromLegacy() {
        let id = speech.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else {
            activeSpeechServiceID = ""
            return
        }
        activeSpeechServiceID = id
        if savedSpeechServices.isEmpty {
            savedSpeechServices = [
                SavedProviderProfile(
                    id: id,
                    endpoint: speech.endpoint,
                    model: speech.model,
                    appID: speech.appID
                )
            ]
        }
    }

    private mutating func snapshotCurrentSpeechIfConfigured() {
        let currentID = speech.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !currentID.isEmpty else { return }
        let alreadySaved = savedSpeechServices.contains(where: { $0.id == currentID })
        let hasCustomValues = !speech.endpoint.isEmpty || !speech.model.isEmpty || !speech.appID.isEmpty
        if alreadySaved || hasCustomValues || currentID != "openai" {
            syncCurrentSpeechToSaved()
        }
    }

    private mutating func snapshotCurrentLanguageModelIfConfigured() {
        let currentID = languageModel.preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !currentID.isEmpty else { return }
        let alreadySaved = savedLanguageModels.contains(where: { $0.id == currentID })
        let hasCustomValues = !languageModel.baseURL.isEmpty || !languageModel.model.isEmpty
        if alreadySaved || hasCustomValues || currentID != "openai" {
            syncCurrentLanguageModelToSaved()
        }
    }

    private mutating func applyActiveSpeechProfile(_ profile: SavedProviderProfile) {
        activeSpeechServiceID = profile.id
        speech.preset = profile.id
        speech.endpoint = profile.endpoint
        speech.model = profile.model
        speech.appID = profile.appID
    }

    private mutating func applyActiveLanguageModelProfile(_ profile: SavedProviderProfile) {
        activeLanguageModelID = profile.id
        languageModel = LanguageModel(preset: profile.id, baseURL: profile.endpoint, model: profile.model)
    }
}

public extension AppSettings.LanguageModel {
    /// The core's setup of this language model, with its key.
    /// Uses per-slot Keychain account (`KeyAccount.languageModel(preset)`) while passing
    /// the canonical Go preset (`"openai"` for `"openai-2"`, `"codex"` for `"codex-2"`, `"custom"` for `"custom-2"`).
    func provider(keys: KeyStore) -> CoreProvider {
        CoreProvider(
            preset: SavedProviderProfile.canonicalPreset(for: preset),
            baseURL: baseURL.isEmpty ? nil : baseURL,
            model: model.isEmpty ? nil : model,
            key: keys.key(KeyAccount.languageModel(preset))
        )
    }
}

public extension AppSettings.Speech {
    /// The core's setup of this remote speech service, with its key.
    /// Uses per-slot Keychain account (`KeyAccount.speech(preset)`) while mapping
    /// custom slots (`custom-2`, `custom-3`, ...) to canonical `"custom"` transport preset.
    func provider(keys: KeyStore) -> SpeechProvider {
        SpeechProvider(
            preset: SavedProviderProfile.canonicalPreset(for: preset),
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: keys.key(KeyAccount.speech(preset)),
            appID: appID.isEmpty ? nil : appID
        )
    }
}

/// Loads and saves the settings document in a directory (Application
/// Support in the app, a temporary one in tests).
public final class SettingsStore: @unchecked Sendable {
    private let url: URL
    private let lock = NSLock()
    /// True if `load()` hit a non-ENOENT read error (e.g. Data Protection locked
    /// on a background wake), preventing `save(_:)` from overwriting user settings
    /// with blank defaults until a load succeeds or the user explicitly saves.
    private var readFailed = false

    public init(directory: URL) {
        url = directory.appendingPathComponent("settings.json")
    }

    /// The saved settings; the defaults when there are none or they cannot
    /// be read (a broken file is kept aside, not overwritten; a transient I/O
    /// error leaves the file on disk untouched).
    public func load() -> AppSettings {
        lock.lock()
        defer { lock.unlock() }
        let data: Data
        do {
            data = try Data(contentsOf: url)
            readFailed = false
        } catch let error as CocoaError where error.code == .fileReadNoSuchFile {
            readFailed = false
            return AppSettings()
        } catch let error as NSError where error.domain == NSPOSIXErrorDomain && error.code == Int(ENOENT) {
            readFailed = false
            return AppSettings()
        } catch {
            readFailed = true
            return AppSettings()
        }
        do {
            return try Self.decode(data)
        } catch {
            let aside = url.deletingPathExtension().appendingPathExtension("broken.json")
            try? FileManager.default.removeItem(at: aside)
            try? FileManager.default.moveItem(at: url, to: aside)
            return AppSettings()
        }
    }

    /// A document over the defaults: a field it lacks (written by an older
    /// version) or holds as null keeps its default instead of failing the
    /// whole document, which would reset the user's settings.
    static func decode(_ data: Data) throws -> AppSettings {
        let saved = try JSONSerialization.jsonObject(with: data)
        let savedDict = saved as? [String: Any]
        let savedVersion = savedDict?["version"] as? Int ?? 1
        let defaults = try JSONSerialization.jsonObject(with: JSONEncoder().encode(AppSettings()))
        let merged = try JSONSerialization.data(withJSONObject: merge(saved, over: defaults))
        var settings = try JSONDecoder().decode(AppSettings.self, from: merged)
        if savedVersion < 2 {
            // One-time migration from v1 -> v2: enable natural paragraphing for existing upgraders.
            // Once saved at v2, an explicit user opt-out (structure = false) is respected.
            settings.transcribe.structure = true
            settings.version = AppSettings.currentVersion
        }
        if savedDict?["savedLanguageModels"] == nil {
            settings.backfillSavedLanguageModelFromLegacy()
        }
        if savedDict?["savedSpeechServices"] == nil {
            settings.backfillSavedSpeechServiceFromLegacy()
        }
        return settings
    }

    private static func merge(_ value: Any, over base: Any) -> Any {
        guard var object = base as? [String: Any], let saved = value as? [String: Any] else {
            return value
        }
        for (key, v) in saved where !(v is NSNull) {
            object[key] = object[key].map { merge(v, over: $0) } ?? v
        }
        return object
    }

    public func save(_ settings: AppSettings) throws {
        lock.lock()
        defer { lock.unlock() }
        if readFailed {
            // Do not overwrite an unreadable existing settings.json with defaults.
            if FileManager.default.fileExists(atPath: url.path) {
                return
            }
            readFailed = false
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: url, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
    }
}
