import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtUI

/// The iOS counterpart of internal/i18n's TestKeyParity: every L literal
/// in VoxtUI (K in VoxtKeyboard) has an English and a Simplified Chinese
/// string, no string is unused, and a translation keeps its message's
/// format verbs.
@Suite struct LocalizationTests {
    static func sources(_ module: String) -> URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("../../Sources/\(module)").standardized
    }

    static let ui = sources("VoxtUI")
    /// Each module with strings, and its string function.
    static let modules = [(ui, "L"), (sources("VoxtKeyboard"), "K")]

    static func table(_ locale: String, in module: URL = ui) throws -> [String: String] {
        let url = module.appendingPathComponent("Resources/\(locale).lproj/Localizable.strings")
        let data = try Data(contentsOf: url)
        return try #require(PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String])
    }

    static func literals(in module: URL = ui, function: String = "L") throws -> Set<String> {
        var keys = Set<String>()
        let files = FileManager.default.enumerator(at: module, includingPropertiesForKeys: nil)
        let pattern = try NSRegularExpression(pattern: #"\b"# + function + #"\("((?:[^"\\]|\\.)*)""#)
        while let url = files?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let source = try String(contentsOf: url, encoding: .utf8)
            for match in pattern.matches(in: source, range: NSRange(source.startIndex..., in: source)) {
                let literal = String(source[Range(match.range(at: 1), in: source)!])
                keys.insert(literal.replacingOccurrences(of: #"\""#, with: "\""))
            }
        }
        return keys
    }

    static func verbs(_ s: String) -> [String] {
        let pattern = try! NSRegularExpression(pattern: #"%(\.\d+)?[@dfs]"#)
        return pattern.matches(in: s, range: NSRange(s.startIndex..., in: s)).map { String(s[Range($0.range, in: s)!]) }
    }

    @Test func everyMessageHasBothLanguages() throws {
        #expect(try Self.literals().count > 50)
        #expect(AppLocalization.supported.count == 10)
        for (module, function) in Self.modules {
            let used = try Self.literals(in: module, function: function)
            #expect(used.count > 10, "\(module.lastPathComponent)")
            for locale in AppLocalization.supported {
                let table = try Self.table(locale, in: module)
                #expect(used.subtracting(table.keys).sorted() == [], "missing in \(module.lastPathComponent) \(locale)")
                #expect(Set(table.keys).subtracting(used).sorted() == [], "unused in \(module.lastPathComponent) \(locale)")
            }
        }
    }

    @Test func translationsKeepTheirFormatVerbs() throws {
        for (module, _) in Self.modules {
            for locale in AppLocalization.supported where locale != "en" {
                for (key, value) in try Self.table(locale, in: module) {
                    #expect(Self.verbs(key) == Self.verbs(value), "\(locale): \(key)")
                }
            }
            for (key, value) in try Self.table("en", in: module) {
                #expect(key == value)
            }
        }
    }

    @Test func theKeyboardUsesTheAppsWords() throws {
        for locale in AppLocalization.supported {
            let app = try Self.table(locale)
            let keyboard = try Self.table(locale, in: Self.sources("VoxtKeyboard"))
            for (key, value) in keyboard where app[key] != nil {
                #expect(app[key] == value, "\(locale): \(key)")
            }
        }
    }

    @Test func chineseUsesTheProductWords() throws {
        let zh = try Self.table("zh-Hans")
        #expect(zh["Transcribe"] == "转录" && zh["Translate"] == "翻译" && zh["Rewrite"] == "改写")
        #expect(zh["Dictionary"] == "词典" && zh["Language models"] == "语言模型" && zh["Speech models"] == "语音识别模型")
        for value in zh.values {
            #expect(!value.contains("语音模型"), "speech models are 语音识别模型: \(value)")
        }
        for (module, _) in Self.modules {
            for (key, value) in try Self.table("zh-Hans", in: module) {
                #expect(!value.contains("输"), "avoid '输' in Chinese copy (\(key)): \(value)")
            }
        }
    }

    @Test func appLocalizationMatchesAndResolvesLanguages() {
        #expect(AppLocalization.match("") == nil)
        #expect(AppLocalization.match("zh") == "zh-Hans")
        #expect(AppLocalization.match("zh_CN") == "zh-Hans")
        #expect(AppLocalization.match("zh-Hans-CN") == "zh-Hans")
        #expect(AppLocalization.match("zh-SG") == "zh-Hans")
        #expect(AppLocalization.match("zh-TW") == "zh-Hant")
        #expect(AppLocalization.match("zh-HK") == "zh-Hant")
        #expect(AppLocalization.match("zh-Hant-TW") == "zh-Hant")
        #expect(AppLocalization.match("en-US") == "en")
        #expect(AppLocalization.match("ja-JP") == "ja")
        #expect(AppLocalization.match("ko-KR") == "ko")
        #expect(AppLocalization.match("es-MX") == "es")
        #expect(AppLocalization.match("fr-FR") == "fr")
        #expect(AppLocalization.match("de-DE") == "de")
        #expect(AppLocalization.match("hi-IN") == "hi")
        #expect(AppLocalization.match("ru-RU") == "ru")
        #expect(AppLocalization.match("pt-BR") == nil)

        #expect(AppLocalization.resolve("zh-Hans", preferred: ["en-US"]) == "zh-Hans")
        #expect(AppLocalization.resolve("en", preferred: ["zh-Hans-CN"]) == "en")
        #expect(AppLocalization.resolve("", preferred: ["ja-JP", "zh-Hans-CN"]) == "ja")
        #expect(AppLocalization.resolve("", preferred: ["fr-FR"]) == "fr")
        #expect(AppLocalization.resolve("", preferred: ["pt-BR"]) == "en")
        #expect(AppLocalization.isChinese("zh-Hans", preferred: ["en-US"]))
        #expect(AppLocalization.isChinese("zh-Hant", preferred: ["en-US"]))
        #expect(!AppLocalization.isChinese("en", preferred: ["zh-Hans-CN"]))
        #expect(AppLocalization.displayName("en") == "English")
        #expect(AppLocalization.displayName("zh-Hans") == "简体中文")
        #expect(AppLocalization.displayName("zh-Hant") == "繁體中文")
        #expect(AppLocalization.displayName("ja") == "日本語")
        #expect(AppLocalization.displayName("ko") == "한국어")
        #expect(AppLocalization.displayName("es") == "Español")
        #expect(AppLocalization.displayName("fr") == "Français")
        #expect(AppLocalization.displayName("de") == "Deutsch")
        #expect(AppLocalization.displayName("hi") == "हिन्दी")
        #expect(AppLocalization.displayName("ru") == "Русский")
        #expect(AppLocalization.displayName("xx") == "xx")
        #expect(KeyboardView.localized("Transcribe", language: "zh-Hans") == "转录")
        #expect(KeyboardView.localized("Transcribe", language: "en") == "Transcribe")
        #expect(KeyboardView.localized("Transcribe", language: "ja") != "Transcribe")
    }

    /// Statically scan
    /// shipped SwiftUI views so no raw untranslated literal slips past `L(...)` / `K(...)`.
    @Test func noUnlocalizedSwiftUILiteralsInShippedViews() throws {
        let allowedLiterals: Set<String> = ["", "Voxt", " "]
        let pattern = try NSRegularExpression(
            pattern: #"\b(?:Text|Button|Label|Section|Toggle|Picker|navigationTitle)\(\s*"([^"\\]+)"\s*[,)]"#
        )
        var violations: [String] = []
        for (module, _) in Self.modules {
            let files = FileManager.default.enumerator(at: module, includingPropertiesForKeys: nil)
            while let url = files?.nextObject() as? URL {
                guard url.pathExtension == "swift" else { continue }
                let source = try String(contentsOf: url, encoding: .utf8)
                for (index, line) in source.components(separatedBy: .newlines).enumerated() {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") { continue }
                    let range = NSRange(line.startIndex..., in: line)
                    for match in pattern.matches(in: line, range: range) {
                        guard let r = Range(match.range(at: 1), in: line) else { continue }
                        let literal = String(line[r])
                        if allowedLiterals.contains(literal) { continue }
                        violations.append("\(url.lastPathComponent):\(index + 1): \"\(literal)\"")
                    }
                }
            }
        }
        #expect(violations.isEmpty, "Unlocalized SwiftUI literals: \(violations.joined(separator: ", "))")
    }

    /// Verify app-level
    /// `InfoPlist.strings` permission prompts exist and are localized for both languages.
    @Test func infoPlistPermissionPromptsAreLocalizedAndValid() throws {
        let appResources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../App/Resources")
            .standardized
        let requiredKeys = ["NSMicrophoneUsageDescription", "NSSpeechRecognitionUsageDescription"]
        for locale in AppLocalization.supported {
            let url = appResources.appendingPathComponent("\(locale).lproj/InfoPlist.strings")
            let data = try Data(contentsOf: url)
            let table = try #require(
                PropertyListSerialization.propertyList(from: data, format: nil) as? [String: String],
                "Invalid InfoPlist.strings for \(locale)"
            )
            for key in requiredKeys {
                let value = table[key]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                #expect(!value.isEmpty, "Missing \(key) in \(locale) InfoPlist.strings")
            }
        }
    }
}
