import Foundation

/// The characters Chinese speech is written in, for a user whose main
/// language is Chinese. The choice is kept in the main language's tag
/// ("zh-Hant"), as on macOS; the rules are internal/lang's ChineseScript,
/// WithChineseScript and Canonical. Cantonese stays as recognised.
public enum ChineseScript: String, CaseIterable, Identifiable, Sendable {
    case simplified = "zh-Hans"
    case traditional = "zh-Hant"

    public var id: String { rawValue }

    /// The script for a user whose main language is main and who reads the
    /// languages reads, most preferred first: main's own, else the first
    /// Chinese language's. Nil when main is not Chinese or nothing says.
    public init?(main: String, reads: [String] = []) {
        guard Self.applies(to: main) else { return nil }
        if let named = Self.named(main) {
            self = named
            return
        }
        guard let read = reads.first(where: Self.applies) else { return nil }
        self = Self.named(read) ?? .simplified
    }

    /// Whether tag is Chinese (Mandarin).
    public static func applies(to tag: String) -> Bool { code(tag) == "zh" }

    /// A Chinese tag's lang code ("zh-Hant-TW" is "zh"); another tag stays.
    public static func code(_ tag: String) -> String {
        ["zh", "cmn"].contains(subtags(tag).first) ? "zh" : tag
    }

    private static func subtags(_ tag: String) -> [String] {
        tag.lowercased().split { $0 == "-" || $0 == "_" }.map(String.init)
    }

    /// The script a tag names, or its region's.
    private static func named(_ tag: String) -> ChineseScript? {
        let rest = subtags(tag).dropFirst()
        if let script = rest.first(where: { $0 == "hans" || $0 == "hant" }) {
            return script == "hant" ? .traditional : .simplified
        }
        switch rest.first(where: { $0.count == 2 }) {
        case "tw", "hk", "mo": return .traditional
        case "cn", "sg", "my": return .simplified
        default: return nil
        }
    }
}

public extension AppSettings {
    /// The script to write Chinese in; nil when the main language is not
    /// Chinese, or nothing says and the text stays as recognised.
    func chineseScript(preferred: [String] = Locale.preferredLanguages) -> ChineseScript? {
        ChineseScript(main: mainLanguage(preferred: preferred))
    }

    /// Writes Chinese in script from now on. A main language that followed
    /// the iPhone's is set to it, to hold the choice.
    mutating func writeChinese(in script: ChineseScript, preferred: [String] = Locale.preferredLanguages) {
        let main = mainLanguage(preferred: preferred)
        guard ChineseScript.applies(to: main) else { return }
        general.mainLanguage = script.rawValue
    }

    /// The main language's lang code, for its picker ("" follows the
    /// iPhone). A script chosen for Chinese stays when it is picked again.
    var mainLanguageCode: String {
        get { ChineseScript.code(general.mainLanguage) }
        set {
            let chosen = ChineseScript(main: general.mainLanguage)
            general.mainLanguage = ChineseScript.applies(to: newValue) ? chosen?.rawValue ?? newValue : newValue
        }
    }
}
