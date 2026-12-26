import Foundation

/// Resolves Voxt's UI language across all supported locales for both the app and
/// the keyboard extension, matching macOS settings.General.Language.
public enum AppLocalization {
    /// Supported explicit UI language tags in picker order.
    public static let supported = [
        "en",
        "zh-Hans",
        "zh-Hant",
        "ja",
        "ko",
        "es",
        "fr",
        "de",
        "hi",
        "ru",
    ]

    /// Maps a BCP-47 tag to a supported UI language tag, or nil if empty/unsupported.
    public static func match(_ tag: String) -> String? {
        let lower = tag
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        guard !lower.isEmpty else { return nil }
        if lower.hasPrefix("zh-hant")
            || lower == "zh-tw" || lower.hasPrefix("zh-tw-")
            || lower == "zh-hk" || lower.hasPrefix("zh-hk-")
            || lower == "zh-mo" || lower.hasPrefix("zh-mo-") {
            return "zh-Hant"
        }
        if lower == "zh" || lower.hasPrefix("zh-hans")
            || lower == "zh-cn" || lower.hasPrefix("zh-cn-")
            || lower == "zh-sg" || lower.hasPrefix("zh-sg-") {
            return "zh-Hans"
        }
        if lower == "en" || lower.hasPrefix("en-") { return "en" }
        if lower == "ja" || lower.hasPrefix("ja-") { return "ja" }
        if lower == "ko" || lower.hasPrefix("ko-") { return "ko" }
        if lower == "es" || lower.hasPrefix("es-") { return "es" }
        if lower == "fr" || lower.hasPrefix("fr-") { return "fr" }
        if lower == "de" || lower.hasPrefix("de-") { return "de" }
        if lower == "hi" || lower.hasPrefix("hi-") { return "hi" }
        if lower == "ru" || lower.hasPrefix("ru-") { return "ru" }
        return nil
    }

    /// Resolves a stored preference ("", "en", "zh-Hans", ...) against preferred system languages.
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

    /// Whether the resolved UI language is Chinese (Simplified or Traditional).
    public static func isChinese(_ tag: String, preferred: [String] = Locale.preferredLanguages) -> Bool {
        resolve(tag, preferred: preferred).hasPrefix("zh")
    }

    /// Native display name shown in the language picker.
    public static func displayName(_ tag: String) -> String {
        switch tag {
        case "en": return "English"
        case "zh-Hans": return "简体中文"
        case "zh-Hant": return "繁體中文"
        case "ja": return "日本語"
        case "ko": return "한국어"
        case "es": return "Español"
        case "fr": return "Français"
        case "de": return "Deutsch"
        case "hi": return "हिन्दी"
        case "ru": return "Русский"
        default: return tag
        }
    }

    /// Locale matching the resolved UI language.
    public static func locale(for tag: String, preferred: [String] = Locale.preferredLanguages) -> Locale {
        Locale(identifier: resolve(tag, preferred: preferred))
    }

    private struct BundleKey: Hashable {
        let bundlePath: String
        let language: String
    }

    private final class BundleCache: @unchecked Sendable {
        private let lock = NSLock()
        private var bundles: [BundleKey: Bundle] = [:]

        func bundle(in base: Bundle, resolved: String) -> Bundle {
            let key = BundleKey(bundlePath: base.bundlePath, language: resolved)
            if let cached = lock.withLock({ bundles[key] }) {
                return cached
            }
            let candidate = Bundle.preferredLocalizations(from: base.localizations, forPreferences: [resolved]).first
            let path = candidate.flatMap { base.path(forResource: $0, ofType: "lproj") }
                ?? base.path(forResource: resolved, ofType: "lproj")
                ?? base.path(forResource: resolved.lowercased(), ofType: "lproj")
            let resolvedBundle = path.flatMap(Bundle.init(path:)) ?? base
            return lock.withLock {
                if let existing = bundles[key] {
                    return existing
                }
                bundles[key] = resolvedBundle
                return resolvedBundle
            }
        }
    }

    private static let bundleCache = BundleCache()

    /// Looks up key in the resolved .lproj inside base.
    public static func string(_ key: String, in base: Bundle, language tag: String, preferred: [String] = Locale.preferredLanguages) -> String {
        let resolved = resolve(tag, preferred: preferred)
        let bundle = bundleCache.bundle(in: base, resolved: resolved)
        return bundle.localizedString(forKey: key, value: key, table: nil)
    }
}
