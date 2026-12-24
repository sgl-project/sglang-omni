import Foundation

/// Resolves Voxt's UI language ("", "en", "zh-Hans") for both the app and
/// the keyboard extension, matching macOS settings.General.Language.
public enum AppLocalization {
    /// Supported explicit UI language tags in picker order.
    public static let supported = ["en", "zh-Hans"]

    /// Maps a BCP-47 tag to a supported UI language tag, or nil if empty/unsupported.
    public static func match(_ tag: String) -> String? {
        let lower = tag
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        guard !lower.isEmpty else { return nil }
        if lower == "zh" || lower.hasPrefix("zh-hans") || lower == "zh-cn" || lower.hasPrefix("zh-cn-") || lower == "zh-sg" || lower.hasPrefix("zh-sg-") {
            return "zh-Hans"
        }
        if lower == "en" || lower.hasPrefix("en-") {
            return "en"
        }
        return nil
    }

    /// Resolves a stored preference ("", "en", "zh-Hans") against preferred system languages.
    public static func resolve(_ tag: String, preferred: [String] = Locale.preferredLanguages) -> String {
        if let explicit = match(tag) {
            return explicit
        }
        for candidate in preferred {
            if let matched = match(candidate) {
                return matched
            }
        }
        return "en"
    }

    /// Whether the resolved UI language is Simplified Chinese.
    public static func isChinese(_ tag: String, preferred: [String] = Locale.preferredLanguages) -> Bool {
        resolve(tag, preferred: preferred).hasPrefix("zh")
    }

    /// Native display name shown in the language picker.
    public static func displayName(_ tag: String) -> String {
        switch tag {
        case "en": return "English"
        case "zh-Hans": return "简体中文"
        default: return tag
        }
    }

    /// Locale matching the resolved UI language.
    public static func locale(for tag: String, preferred: [String] = Locale.preferredLanguages) -> Locale {
        Locale(identifier: resolve(tag, preferred: preferred))
    }

    /// Looks up key in the resolved .lproj inside base.
    public static func string(_ key: String, in base: Bundle, language tag: String, preferred: [String] = Locale.preferredLanguages) -> String {
        let resolved = resolve(tag, preferred: preferred)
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
