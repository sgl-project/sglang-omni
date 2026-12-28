import Foundation

/// Slices of user preferences that can synchronize with desktop Voxt 2.x.
///
/// Device-local secrets (Keychain API keys) and ephemeral device state
/// (last-used feature, keyboard auto-ready) are intentionally excluded.
public enum VoxtSyncScope: String, Codable, CaseIterable, Hashable, Sendable {
    case dictionary
    case snippets
    case preferences
}

/// Versioned, device-independent snapshot exchanged with desktop Voxt 2.x
/// for dictionary, snippets, and feature-rule synchronization.
public struct VoxtSyncSnapshot: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var updatedAt: Date
    public var dictionary: AppSettings.Dictionary?
    public var snippets: [Snippet]?
    public var general: AppSettings.General?
    public var transcribe: AppSettings.FeatureSettings?
    public var translate: AppSettings.Translate?
    public var rewrite: AppSettings.FeatureSettings?

    public init(
        schemaVersion: Int = 1,
        updatedAt: Date = Date(),
        dictionary: AppSettings.Dictionary? = nil,
        snippets: [Snippet]? = nil,
        general: AppSettings.General? = nil,
        transcribe: AppSettings.FeatureSettings? = nil,
        translate: AppSettings.Translate? = nil,
        rewrite: AppSettings.FeatureSettings? = nil
    ) {
        self.schemaVersion = schemaVersion
        self.updatedAt = updatedAt
        self.dictionary = dictionary
        self.snippets = snippets
        self.general = general
        self.transcribe = transcribe
        self.translate = translate
        self.rewrite = rewrite
    }

    /// Captures the requested sync scopes from `AppSettings` without touching Keychain secrets.
    public static func capture(
        from settings: AppSettings,
        scopes: Set<VoxtSyncScope> = Set(VoxtSyncScope.allCases),
        updatedAt: Date = Date()
    ) -> VoxtSyncSnapshot {
        VoxtSyncSnapshot(
            updatedAt: updatedAt,
            dictionary: scopes.contains(.dictionary) ? settings.dictionary : nil,
            snippets: scopes.contains(.snippets) ? settings.snippets : nil,
            general: scopes.contains(.preferences) ? settings.general : nil,
            transcribe: scopes.contains(.preferences) ? settings.transcribe : nil,
            translate: scopes.contains(.preferences) ? settings.translate : nil,
            rewrite: scopes.contains(.preferences) ? settings.rewrite : nil
        )
    }

    /// Merges non-nil sections of this snapshot into `settings`, leaving local model endpoints and keys untouched.
    public func apply(to settings: inout AppSettings) {
        if let dictionary { settings.dictionary = dictionary }
        if let snippets { settings.snippets = snippets }
        if let general { settings.general = general }
        if let transcribe { settings.transcribe = transcribe }
        if let translate { settings.translate = translate }
        if let rewrite { settings.rewrite = rewrite }
    }
}

/// Live status of an attached desktop sync provider.
public enum VoxtSyncStatus: Equatable, Sendable {
    case localOnly
    case idle(lastSynced: Date?)
    case syncing
    case failed(String)
}

/// Extension point for synchronizing dictionary, snippets, and preferences with desktop Voxt 2.x
/// (e.g., over Tailcat, LAN pairing, or iCloud).
public protocol SettingsSyncProvider: Sendable {
    var displayName: String { get }
    var supportedScopes: Set<VoxtSyncScope> { get }
    func pullSnapshot() async throws -> VoxtSyncSnapshot?
    func pushSnapshot(_ snapshot: VoxtSyncSnapshot) async throws
}
