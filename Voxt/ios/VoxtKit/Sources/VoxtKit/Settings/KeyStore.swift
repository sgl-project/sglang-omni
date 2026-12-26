import Foundation
import Security

/// The API keys, by account: "llm.<preset>" for a language model service,
/// "asr.remote" for the remote speech service (the macOS app's accounts).
public protocol KeyStore: Sendable {
    func key(_ account: String) -> String?
    func setKey(_ key: String?, for account: String) throws
}

/// Optional capability for KeyStores that can migrate keys between iCloud Keychain
/// (end-to-end encrypted across Apple devices) and device-only Keychain.
public protocol SyncCapableKeyStore: KeyStore {
    func migrateKeys(accounts: [String], toSynchronizable synchronizable: Bool)
}

public enum KeyAccount {
    public static func languageModel(_ preset: String) -> String { "llm.\(preset)" }
    public static let speech = "asr.remote"
    public static func speech(_ preset: String) -> String {
        let trimmed = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        return trimmed == "openai" ? speech : "asr.\(trimmed)"
    }
    /// Keychain account for a connected MCP app's secret (OAuth JSON bundle or Bearer/custom token).
    public static func mcp(_ serverID: String) -> String { "mcp.\(serverID)" }
}

/// The keys in the device's Keychain (service "Voxt"), readable after the
/// first unlock. When iCloud sync is enabled (default), keys are stored with
/// `kSecAttrSynchronizable = true` so Apple end-to-end encrypts and syncs them
/// across the user's devices and app reinstalls via iCloud Keychain.
public struct KeychainStore: SyncCapableKeyStore {
    public static let syncPreferenceKey = "voxt.icloud.sync"

    private final class Cache: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [String: String?] = [:]

        func get(_ account: String) -> (hit: Bool, value: String?) {
            lock.withLock {
                if let entry = values[account] {
                    return (true, entry)
                }
                return (false, nil)
            }
        }

        func set(_ value: String?, for account: String) {
            lock.withLock { values[account] = value }
        }

        func invalidateAll() {
            lock.withLock { values.removeAll() }
        }
    }

    let service: String
    private let syncEnabled: @Sendable () -> Bool
    private let cache = Cache()

    public init(
        service: String = "Voxt",
        syncEnabled: @escaping @Sendable () -> Bool = {
            UserDefaults.standard.object(forKey: KeychainStore.syncPreferenceKey) as? Bool ?? true
        }
    ) {
        self.service = service
        self.syncEnabled = syncEnabled
    }

    private func query(_ account: String, synchronizable: Bool) -> [String: Any] {
        [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecAttrSynchronizable as String: synchronizable ? kCFBooleanTrue! : kCFBooleanFalse!,
        ]
    }

    private func read(_ account: String, synchronizable: Bool) -> String? {
        var q = query(account, synchronizable: synchronizable)
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var item: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &item) == errSecSuccess, let data = item as? Data else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    private func write(_ key: String, for account: String, synchronizable: Bool) throws {
        let accessible: CFString = synchronizable
            ? kSecAttrAccessibleAfterFirstUnlock
            : kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let attributes: [String: Any] = [
            kSecValueData as String: Data(key.utf8),
            kSecAttrAccessible as String: accessible,
        ]
        let updated = SecItemUpdate(query(account, synchronizable: synchronizable) as CFDictionary, attributes as CFDictionary)
        if updated == errSecSuccess {
            return
        }
        guard updated == errSecItemNotFound else {
            throw KeychainError(status: updated)
        }
        var q = query(account, synchronizable: synchronizable)
        q[kSecValueData as String] = Data(key.utf8)
        q[kSecAttrAccessible as String] = accessible
        let added = SecItemAdd(q as CFDictionary, nil)
        guard added == errSecSuccess else {
            throw KeychainError(status: added)
        }
    }

    private func delete(_ account: String, synchronizable: Bool) throws {
        let status = SecItemDelete(query(account, synchronizable: synchronizable) as CFDictionary)
        guard status == errSecSuccess || status == errSecItemNotFound else {
            throw KeychainError(status: status)
        }
    }

    /// Returns true for credentials that MUST remain strictly device-local (e.g. rotating
    /// single-use OAuth refresh tokens like `llm.codex`, `llm.codex-2`, or `mcp.oauth.*`)
    /// and never sync through iCloud Keychain.
    public static func isDeviceLocalAccount(_ account: String) -> Bool {
        let lower = account.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return lower == "llm.codex"
            || lower.hasPrefix("llm.codex-")
            || lower.hasPrefix("mcp.oauth.")
    }

    /// Payload-aware device-local check: also treats `mcp.*` accounts storing an OAuth 2.1
    /// JSON token bundle (`"oauth"` / `"refreshToken"` / `"refresh_token"`) as strictly
    /// device-local so rotating refresh tokens never collide across iCloud Keychain devices,
    /// while preserving static MCP bearer tokens' syncability.
    public static func isDeviceLocalAccount(_ account: String, secret: String?) -> Bool {
        if isDeviceLocalAccount(account) {
            return true
        }
        let lower = account.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard lower.hasPrefix("mcp.") else { return false }
        return isMCPOAuthPayload(secret)
    }

    private static func isMCPOAuthPayload(_ secret: String?) -> Bool {
        guard let raw = secret?.trimmingCharacters(in: .whitespacesAndNewlines),
              raw.hasPrefix("{"),
              let data = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        if let oauth = obj["oauth"] as? [String: Any], !oauth.isEmpty {
            return true
        }
        if let rt = obj["refreshToken"] as? String, !rt.isEmpty {
            return true
        }
        if let rt = obj["refresh_token"] as? String, !rt.isEmpty {
            return true
        }
        return false
    }

    private static func bypassesReadCache(_ account: String) -> Bool {
        if isDeviceLocalAccount(account) { return true }
        return account.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("mcp.")
    }

    public func key(_ account: String) -> String? {
        let deviceLocalByName = Self.isDeviceLocalAccount(account)
        let deviceLocalOnly = Self.bypassesReadCache(account)
        if !deviceLocalOnly {
            let cached = cache.get(account)
            if cached.hit {
                return cached.value
            }
        }
        let preferSync = deviceLocalByName ? false : syncEnabled()
        if let primary = read(account, synchronizable: preferSync) {
            let isDeviceLocal = deviceLocalByName || Self.isDeviceLocalAccount(account, secret: primary)
            if isDeviceLocal && preferSync {
                // Demote any legacy iCloud-synced OAuth token (e.g. MCP OAuth bundle) to device-local Keychain.
                if (try? write(primary, for: account, synchronizable: false)) != nil {
                    try? delete(account, synchronizable: true)
                }
            }
            if !deviceLocalOnly && !isDeviceLocal {
                cache.set(primary, for: account)
            }
            return primary
        }
        if let fallback = read(account, synchronizable: !preferSync) {
            let isDeviceLocal = deviceLocalByName || Self.isDeviceLocalAccount(account, secret: fallback)
            if isDeviceLocal {
                // Demote any legacy iCloud-synced OAuth token back to device-local Keychain.
                if !preferSync {
                    if (try? write(fallback, for: account, synchronizable: false)) != nil {
                        try? delete(account, synchronizable: true)
                    }
                }
            } else if preferSync {
                // Silently migrate legacy device-only API keys into iCloud Keychain when sync is enabled.
                if (try? write(fallback, for: account, synchronizable: true)) != nil {
                    try? delete(account, synchronizable: false)
                }
            }
            if !deviceLocalOnly && !isDeviceLocal {
                cache.set(fallback, for: account)
            }
            return fallback
        }
        if !deviceLocalOnly {
            cache.set(nil, for: account)
        }
        return nil
    }

    public func setKey(_ key: String?, for account: String) throws {
        guard let key, !key.isEmpty else {
            try delete(account, synchronizable: true)
            try delete(account, synchronizable: false)
            cache.set(nil, for: account)
            return
        }
        let isDeviceLocal = Self.isDeviceLocalAccount(account, secret: key)
        let targetSync = isDeviceLocal ? false : syncEnabled()
        try write(key, for: account, synchronizable: targetSync)
        // Remove any copy in the opposite scope so turning sync on/off leaves one source of truth.
        try? delete(account, synchronizable: !targetSync)
        if !Self.bypassesReadCache(account) && !isDeviceLocal {
            cache.set(key, for: account)
        }
    }

    public func migrateKeys(accounts: [String], toSynchronizable synchronizable: Bool) {
        for account in Set(accounts) {
            let existing = read(account, synchronizable: !synchronizable) ?? read(account, synchronizable: synchronizable)
            guard let existing, !existing.isEmpty else { continue }
            let targetSync = Self.isDeviceLocalAccount(account, secret: existing) ? false : synchronizable
            if (try? write(existing, for: account, synchronizable: targetSync)) != nil {
                try? delete(account, synchronizable: !targetSync)
            }
        }
        cache.invalidateAll()
    }
}

public struct KeychainError: Error, Equatable {
    public var status: OSStatus
}
