import Foundation

/// Abstraction over `NSUbiquitousKeyValueStore` so iCloud settings sync is fully unit-testable.
public protocol CloudKeyValueBacking: Sendable {
    func data(forKey key: String) -> Data?
    func set(_ data: Data?, forKey key: String)
    @discardableResult func synchronize() -> Bool
}

/// Live iCloud Key-Value Store backing for syncing non-secret user preferences,
/// dictionary terms, snippets, and model choices across the user's Apple devices.
public final class UbiquitousKVStoreBacking: CloudKeyValueBacking, @unchecked Sendable {
    private let store: NSUbiquitousKeyValueStore

    public init(store: NSUbiquitousKeyValueStore = .default) {
        self.store = store
    }

    public func data(forKey key: String) -> Data? {
        store.data(forKey: key)
    }

    public func set(_ data: Data?, forKey key: String) {
        if let data {
            store.set(data, forKey: key)
        } else {
            store.removeObject(forKey: key)
        }
    }

    @discardableResult
    public func synchronize() -> Bool {
        // `NSUbiquitousKeyValueStore.synchronize()` is deprecated and blocks `@MainActor`;
        // iOS/macOS automatically sync KVS changes in the background.
        true
    }
}

/// Versioned, non-secret settings payload stored in iCloud Key-Value Store.
///
/// Strictly excludes API keys (synced separately via end-to-end encrypted iCloud Keychain)
/// and ephemeral per-device state (keyboard background ready toggle, diagnostics, last feature).
public struct ICloudSettingsPayload: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var updatedAt: Date
    public var general: AppSettings.General
    public var languageModel: AppSettings.LanguageModel
    public var speech: AppSettings.Speech
    /// v3 multi-model profiles (optional for backward compatibility with v2 payloads).
    public var savedLanguageModels: [SavedProviderProfile]?
    public var activeLanguageModelID: String?
    public var savedSpeechServices: [SavedProviderProfile]?
    public var activeSpeechServiceID: String?
    /// Unified configured provider accounts (optional for backward compatibility with pre-Build-109 payloads).
    public var providerAccounts: [ProviderAccount]?
    public var transcribe: AppSettings.FeatureSettings
    public var translate: AppSettings.Translate
    public var rewrite: AppSettings.FeatureSettings
    public var dictionary: AppSettings.Dictionary
    public var snippets: [Snippet]
    public var transcribeSystemPromptOverride: String
    public var translateSystemPromptOverride: String
    /// Normalized lowercased term -> deletion timestamp (tombstone) so a term
    /// deleted on one device is not resurrected by another device's older copy.
    public var deletedTerms: [String: Date]?
    /// Normalized lowercased snippet trigger -> deletion timestamp (tombstone).
    public var deletedSnippets: [String: Date]?

    public init(
        from settings: AppSettings,
        updatedAt: Date = Date(),
        deletedTerms: [String: Date] = [:],
        deletedSnippets: [String: Date] = [:]
    ) {
        self.schemaVersion = 1
        self.updatedAt = updatedAt
        self.general = settings.general
        self.languageModel = settings.languageModel
        self.speech = settings.speech
        self.savedLanguageModels = settings.savedLanguageModels
        self.activeLanguageModelID = settings.activeLanguageModelID
        self.savedSpeechServices = settings.savedSpeechServices
        self.activeSpeechServiceID = settings.activeSpeechServiceID
        self.providerAccounts = settings.providerAccounts.isEmpty ? nil : settings.providerAccounts
        self.transcribe = settings.transcribe
        self.translate = settings.translate
        self.rewrite = settings.rewrite
        self.dictionary = settings.dictionary
        self.snippets = settings.snippets
        self.transcribeSystemPromptOverride = settings.developer.transcribeSystemPromptOverride
        self.translateSystemPromptOverride = settings.developer.translateSystemPromptOverride
        self.deletedTerms = deletedTerms.isEmpty ? nil : deletedTerms
        self.deletedSnippets = deletedSnippets.isEmpty ? nil : deletedSnippets
    }
}

/// Result of merging local and remote iCloud settings, including combined tombstones.
public struct ICloudMergeResult: Equatable, Sendable {
    public var settings: AppSettings
    public var deletedTerms: [String: Date]
    public var deletedSnippets: [String: Date]

    public init(
        settings: AppSettings,
        deletedTerms: [String: Date] = [:],
        deletedSnippets: [String: Date] = [:]
    ) {
        self.settings = settings
        self.deletedTerms = deletedTerms
        self.deletedSnippets = deletedSnippets
    }
}

/// Coordinates non-secret settings sync with iCloud Key-Value Store using
/// tombstone-aware union-merge for dictionary terms & snippets and timestamp LWW for scalar preferences.
public struct ICloudSettingsSync: Sendable {
    public static let payloadKey = "voxt.icloud.settings.v1"
    public static let enabledDefaultsKey = KeychainStore.syncPreferenceKey
    public static let localTimestampDefaultsKey = "voxt.icloud.localSettingsUpdatedAt"
    public static let deletedTermsDefaultsKey = "voxt.icloud.deletedTerms"
    public static let deletedSnippetsDefaultsKey = "voxt.icloud.deletedSnippets"
    /// Tombstones older than 90 days are pruned to keep the KVS payload compact.
    public static let tombstoneRetentionSeconds: TimeInterval = 90 * 24 * 3600

    private let backing: CloudKeyValueBacking

    public init(backing: CloudKeyValueBacking = UbiquitousKVStoreBacking()) {
        self.backing = backing
    }

    /// Reads the latest remote payload from iCloud KVS if available and decodable.
    public func readRemote() -> ICloudSettingsPayload? {
        guard let data = backing.data(forKey: Self.payloadKey) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(ICloudSettingsPayload.self, from: data)
    }

    /// Writes the current non-secret settings snapshot to iCloud KVS.
    public func push(
        _ settings: AppSettings,
        updatedAt: Date = Date(),
        deletedTerms: [String: Date] = [:],
        deletedSnippets: [String: Date] = [:]
    ) {
        let prunedTerms = Self.pruneTombstones(deletedTerms, now: updatedAt)
        let prunedSnippets = Self.pruneTombstones(deletedSnippets, now: updatedAt)
        let payload = ICloudSettingsPayload(
            from: settings,
            updatedAt: updatedAt,
            deletedTerms: prunedTerms,
            deletedSnippets: prunedSnippets
        )
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(payload) else { return }
        backing.set(data, forKey: Self.payloadKey)
    }

    /// Normalizes a term or trigger into a canonical tombstone/dedupe key.
    public static func normalizedKey(_ raw: String) -> String {
        raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Updates a tombstone map after transitioning from `previousKeys` to `currentKeys`:
    /// removed keys receive a `now` tombstone; present keys have any tombstone cleared.
    public static func updatedTombstones(
        existing: [String: Date],
        previousKeys: Set<String>,
        currentKeys: Set<String>,
        now: Date = Date()
    ) -> [String: Date] {
        var next = pruneTombstones(existing, now: now)
        for removed in previousKeys.subtracting(currentKeys) where !removed.isEmpty {
            next[removed] = now
        }
        for present in currentKeys where !present.isEmpty {
            next.removeValue(forKey: present)
        }
        return next
    }

    public static func pruneTombstones(_ map: [String: Date], now: Date = Date()) -> [String: Date] {
        let cutoff = now.addingTimeInterval(-tombstoneRetentionSeconds)
        return map.filter { !$0.key.isEmpty && $0.value >= cutoff }
    }

    /// Merges remote iCloud settings into local settings (convenience overload without tombstones).
    public static func merge(
        local: AppSettings,
        localUpdatedAt: Date,
        remote: ICloudSettingsPayload
    ) -> AppSettings {
        mergeWithTombstones(
            local: local,
            localUpdatedAt: localUpdatedAt,
            localDeletedTerms: [:],
            localDeletedSnippets: [:],
            remote: remote
        ).settings
    }

    /// Merges remote iCloud settings into local settings with deletion tombstones:
    /// - Dictionary terms and snippets are union-merged, respecting newer tombstones so
    ///   deletions propagate cleanly across devices without resurrection.
    /// - Scalar preferences use timestamp Last-Write-Wins, while preserving device-local state
    ///   (keyboard background ready flag, diagnostics, last-used feature, and Voxt's own on-device models).
    public static func mergeWithTombstones(
        local: AppSettings,
        localUpdatedAt: Date,
        localDeletedTerms: [String: Date],
        localDeletedSnippets: [String: Date],
        remote: ICloudSettingsPayload,
        now: Date = Date()
    ) -> ICloudMergeResult {
        var merged = local
        let remoteWinsScalars = remote.updatedAt > localUpdatedAt
        let remoteDeletedTerms = remote.deletedTerms ?? [:]
        let remoteDeletedSnippets = remote.deletedSnippets ?? [:]

        let remoteIsV3 = remote.savedLanguageModels != nil || remote.savedSpeechServices != nil

        if remoteWinsScalars {
            merged.general = remote.general
            merged.languageModel = remote.languageModel
            merged.speech = remote.speech.keepingLocalModels(of: local.speech)
            if let remoteLLMs = remote.savedLanguageModels {
                merged.savedLanguageModels = remoteLLMs
                merged.activeLanguageModelID = (remote.activeLanguageModelID?.isEmpty == false ? remote.activeLanguageModelID! : nil)
                    ?? (remote.languageModel.preset.isEmpty ? "openai" : remote.languageModel.preset)
            } else {
                merged.upsertSavedLanguageModel(
                    SavedProviderProfile(
                        id: remote.languageModel.preset.isEmpty ? "openai" : remote.languageModel.preset,
                        endpoint: remote.languageModel.baseURL,
                        model: remote.languageModel.model
                    ),
                    activate: true
                )
            }
            if let remoteSpeech = remote.savedSpeechServices {
                merged.savedSpeechServices = remoteSpeech
                merged.activeSpeechServiceID = (remote.activeSpeechServiceID?.isEmpty == false ? remote.activeSpeechServiceID! : nil)
                    ?? (remote.speech.preset.isEmpty ? "openai" : remote.speech.preset)
            } else {
                merged.upsertSavedSpeechService(
                    SavedProviderProfile(
                        id: remote.speech.preset.isEmpty ? "openai" : remote.speech.preset,
                        endpoint: remote.speech.endpoint,
                        model: remote.speech.model,
                        appID: remote.speech.appID
                    ),
                    activate: true
                )
            }
            if let remoteAccounts = remote.providerAccounts {
                merged.providerAccounts = remoteAccounts
            } else {
                merged.reconcileProviderAccountsFromSavedProfiles()
            }
            merged.transcribe = remote.transcribe
            merged.translate = remote.translate
            merged.rewrite = remote.rewrite
            merged.developer.transcribeSystemPromptOverride = remote.transcribeSystemPromptOverride
            merged.developer.translateSystemPromptOverride = remote.translateSystemPromptOverride
            merged.dictionary.enabled = remote.dictionary.enabled
            if !remote.dictionary.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || local.dictionary.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                merged.dictionary.notes = remote.dictionary.notes
            }
            if !remote.dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || local.dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                merged.dictionary.speechContext = remote.dictionary.speechContext
            }
            if remoteIsV3 {
                merged.dictionary.advancedEnabled = remote.dictionary.advancedEnabled
            }
        } else {
            if merged.dictionary.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               !remote.dictionary.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                merged.dictionary.notes = remote.dictionary.notes
            }
            if merged.dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               !remote.dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                merged.dictionary.speechContext = remote.dictionary.speechContext
            }
        }

        let liveLocalTerms = local.dictionary.terms.filter { term in
            let key = normalizedKey(term.term)
            guard !key.isEmpty else { return false }
            if let deletedAt = remoteDeletedTerms[key], deletedAt > localUpdatedAt {
                return false
            }
            return true
        }
        let liveRemoteTerms = remote.dictionary.terms.filter { term in
            let key = normalizedKey(term.term)
            guard !key.isEmpty else { return false }
            if let deletedAt = localDeletedTerms[key], deletedAt > remote.updatedAt {
                return false
            }
            return true
        }
        merged.dictionary.terms = unionTerms(
            primary: remoteWinsScalars ? liveRemoteTerms : liveLocalTerms,
            secondary: remoteWinsScalars ? liveLocalTerms : liveRemoteTerms
        )

        let liveLocalSnippets = local.snippets.filter { snippet in
            let key = normalizedKey(snippet.trigger)
            if !key.isEmpty, let deletedAt = remoteDeletedSnippets[key], deletedAt > localUpdatedAt {
                return false
            }
            return true
        }
        let liveRemoteSnippets = remote.snippets.filter { snippet in
            let key = normalizedKey(snippet.trigger)
            if !key.isEmpty, let deletedAt = localDeletedSnippets[key], deletedAt > remote.updatedAt {
                return false
            }
            return true
        }
        merged.snippets = unionSnippets(
            primary: remoteWinsScalars ? liveRemoteSnippets : liveLocalSnippets,
            secondary: remoteWinsScalars ? liveLocalSnippets : liveRemoteSnippets
        )

        let survivingTermKeys = Set(merged.dictionary.terms.map { normalizedKey($0.term) })
        let survivingSnippetKeys = Set(merged.snippets.map { normalizedKey($0.trigger) })

        let combinedTermTombstones = combineTombstones(
            localDeletedTerms,
            remoteDeletedTerms,
            excluding: survivingTermKeys,
            now: now
        )
        let combinedSnippetTombstones = combineTombstones(
            localDeletedSnippets,
            remoteDeletedSnippets,
            excluding: survivingSnippetKeys,
            now: now
        )

        return ICloudMergeResult(
            settings: merged,
            deletedTerms: combinedTermTombstones,
            deletedSnippets: combinedSnippetTombstones
        )
    }

    private static func combineTombstones(
        _ a: [String: Date],
        _ b: [String: Date],
        excluding liveKeys: Set<String>,
        now: Date
    ) -> [String: Date] {
        var out = a
        for (k, v) in b {
            if let prev = out[k] {
                out[k] = max(prev, v)
            } else {
                out[k] = v
            }
        }
        for k in liveKeys {
            out.removeValue(forKey: k)
        }
        return pruneTombstones(out, now: now)
    }

    private static func unionTerms(primary: [Term], secondary: [Term]) -> [Term] {
        var out = primary
        var seen = Set(primary.map { normalizedKey($0.term) })
        for item in secondary {
            let key = normalizedKey(item.term)
            guard !key.isEmpty, !seen.contains(key) else { continue }
            seen.insert(key)
            out.append(item)
        }
        return out
    }

    private static func unionSnippets(primary: [Snippet], secondary: [Snippet]) -> [Snippet] {
        var out = primary
        var seenIDs = Set(primary.map(\.id))
        var seenTriggers = Set(primary.map { normalizedKey($0.trigger) })
        for item in secondary {
            let triggerKey = normalizedKey(item.trigger)
            guard !seenIDs.contains(item.id), (triggerKey.isEmpty || !seenTriggers.contains(triggerKey)) else { continue }
            seenIDs.insert(item.id)
            if !triggerKey.isEmpty { seenTriggers.insert(triggerKey) }
            out.append(item)
        }
        return out
    }
}

private extension AppSettings.Speech {
    /// These settings with this device's choice of Voxt's own on-device models: another device's may not be downloaded
    /// here, its build may not have them, and its memory mode may not fit this one.
    func keepingLocalModels(of device: Self) -> Self {
        var speech = self
        let remoteIsLocal = engine == .local || engine == .localANE || (engine == .onDevice && effectiveLocalModel == .qwen3ASR17BANE)
        let deviceIsLocal = device.engine == .local || device.engine == .localANE || (device.engine == .onDevice && device.effectiveLocalModel == .qwen3ASR17BANE)
        if remoteIsLocal || deviceIsLocal {
            speech.engine = device.engine
            speech.localModel = device.localModel
        }
        speech.localCleanup = device.localCleanup
        speech.localRecognition = device.localRecognition
        speech.localCleanupModel = device.localCleanupModel
        speech.localANEProviderAdded = device.localANEProviderAdded
        speech.localMemory = device.localMemory
        return speech
    }
}
