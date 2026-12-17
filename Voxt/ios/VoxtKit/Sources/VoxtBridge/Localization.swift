import Foundation

/// Locale-agnostic UI language resolver for both the iOS app and keyboard
/// extension, matching desktop `internal/i18n` BCP-47 resolution rules.
public enum AppLocalization {
    /// Fallback supported UI language tags when no bundle is supplied.
    public static let supported = ["en", "zh-Hans"]

    /// Discovers every installed `.lproj` localization in `bundle`, English
    /// first, excluding `"Base"`. Adding a new `.lproj` requires no code changes.
    public static func supportedLocales(in bundle: Bundle) -> [String] {
        var tags: [String] = []
        var seen: Set<String> = []
        for raw in bundle.localizations {
            guard raw != "Base" else { continue }
            let normalized = raw.replacingOccurrences(of: "_", with: "-")
            let canonical: String
            switch normalized.lowercased() {
            case "zh-hans": canonical = "zh-Hans"
            case "zh-hant": canonical = "zh-Hant"
            default: canonical = normalized
            }
            if seen.insert(canonical.lowercased()).inserted {
                tags.append(canonical)
            }
        }
        tags.sort { a, b in
            if a == "en" { return true }
            if b == "en" { return false }
            return a.localizedCaseInsensitiveCompare(b) == .orderedAscending
        }
        return tags.isEmpty ? supported : tags
    }

    /// Maps a BCP-47 tag to a supported UI language tag, or nil if empty/unsupported.
    public static func match(_ tag: String, supported: [String] = supported) -> String? {
        let lower = tag
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        guard !lower.isEmpty else { return nil }

        // Exact case-insensitive match first.
        if let exact = supported.first(where: { $0.lowercased() == lower }) {
            return exact
        }

        // Chinese script/region normalization against whichever scripts are installed.
        if lower == "zh" || lower.hasPrefix("zh-hans") || lower == "zh-cn" || lower.hasPrefix("zh-cn-") || lower == "zh-sg" || lower.hasPrefix("zh-sg-") {
            return supported.first(where: { $0.lowercased() == "zh-hans" })
        }
        if lower.hasPrefix("zh-hant") || lower == "zh-tw" || lower.hasPrefix("zh-tw-") || lower == "zh-hk" || lower.hasPrefix("zh-hk-") || lower == "zh-mo" || lower.hasPrefix("zh-mo-") {
            return supported.first(where: { $0.lowercased() == "zh-hant" })
        }

        // Generic primary-subtag match ("ja-JP" -> "ja", "es-MX" -> "es", "en-US" -> "en").
        let primary = lower.split(separator: "-", maxSplits: 1).first.map(String.init) ?? lower
        if primary == "zh" {
            return nil
        }
        return supported.first(where: { $0.lowercased() == primary })
    }

    /// Resolves a stored preference ("", "en", "zh-Hans", ...) against preferred system languages.
    public static func resolve(_ tag: String, preferred: [String] = Locale.preferredLanguages, supported: [String] = supported) -> String {
        if let explicit = match(tag, supported: supported) {
            return explicit
        }
        for candidate in preferred {
            if let matched = match(candidate, supported: supported) {
                return matched
            }
        }
        return "en"
    }

    /// Whether the resolved UI language is a Chinese locale.
    public static func isChinese(_ tag: String, preferred: [String] = Locale.preferredLanguages, supported: [String] = supported) -> Bool {
        resolve(tag, preferred: preferred, supported: supported).hasPrefix("zh")
    }

    /// Native display name shown in the language picker ("English", "简体中文", "日本語", ...).
    /// Resolves dynamically via Foundation `Locale` so adding a new locale needs no code edits.
    public static func displayName(_ tag: String) -> String {
        let trimmed = tag.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return tag }
        let normalized = trimmed.replacingOccurrences(of: "_", with: "-")
        let lower = normalized.lowercased()
        if lower == "zh-hans" { return "简体中文" }
        if lower == "zh-hant" { return "繁體中文" }
        let primary = lower.split(separator: "-", maxSplits: 1).first.map(String.init) ?? lower
        let knownLanguages = Set(Locale.LanguageCode.isoLanguageCodes.map(\.identifier))
        guard knownLanguages.contains(primary) else {
            return tag
        }
        let loc = Locale(identifier: normalized)
        guard let localized = loc.localizedString(forIdentifier: normalized), !localized.isEmpty else {
            return tag
        }
        return localized.prefix(1).uppercased(with: loc) + localized.dropFirst()
    }

    /// Locale matching the resolved UI language.
    public static func locale(for tag: String, preferred: [String] = Locale.preferredLanguages, supported: [String] = supported) -> Locale {
        Locale(identifier: resolve(tag, preferred: preferred, supported: supported))
    }

    /// Looks up key in the resolved .lproj inside base.
    public static func string(_ key: String, in base: Bundle, language tag: String, preferred: [String] = Locale.preferredLanguages) -> String {
        let available = supportedLocales(in: base)
        let resolved = resolve(tag, preferred: preferred, supported: available)
        let candidate = Bundle.preferredLocalizations(from: base.localizations, forPreferences: [resolved]).first
        let path = candidate.flatMap { base.path(forResource: $0, ofType: "lproj") }
            ?? base.path(forResource: resolved, ofType: "lproj")
            ?? base.path(forResource: resolved.lowercased(), ofType: "lproj")
        guard let path, let lproj = Bundle(path: path) else {
            return base.localizedString(forKey: key, value: key, table: nil)
        }
        return lproj.localizedString(forKey: key, value: key, table: nil)
    }
}
