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
        for (module, function) in Self.modules {
            let used = try Self.literals(in: module, function: function)
            #expect(used.count > 10, "\(module.lastPathComponent)")
            for locale in ["en", "zh-Hans"] {
                let table = try Self.table(locale, in: module)
                #expect(used.subtracting(table.keys).sorted() == [], "missing in \(module.lastPathComponent) \(locale)")
                #expect(Set(table.keys).subtracting(used).sorted() == [], "unused in \(module.lastPathComponent) \(locale)")
            }
        }
    }

    @Test func translationsKeepTheirFormatVerbs() throws {
        for (module, _) in Self.modules {
            for (key, value) in try Self.table("zh-Hans", in: module) {
                #expect(Self.verbs(key) == Self.verbs(value), "\(key)")
            }
            for (key, value) in try Self.table("en", in: module) {
                #expect(key == value)
            }
        }
    }

    @Test func theKeyboardUsesTheAppsWords() throws {
        let app = try Self.table("zh-Hans")
        let keyboard = try Self.table("zh-Hans", in: Self.sources("VoxtKeyboard"))
        for (key, value) in keyboard where app[key] != nil {
            #expect(app[key] == value, "\(key)")
        }
    }

    static var terminologyURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../../internal/i18n/terminology.json")
            .standardized
    }

    struct TerminologySpec: Decodable {
        struct LocaleSpec: Decodable {
            let tag: String
            let name: String
            let status: String
        }
        struct ConceptSpec: Decodable {
            let id: String
            let scope: String
            let canonical: [String: String]
            let requiredKeys: [String: [String]]?
            let forbidden: [String: [String]]?
            let allowForbiddenInKeys: [String: [String]]?
        }
        struct StyleRules: Decodable {
            struct PatternRule: Decodable {
                let pattern: String
                let scope: String?
                let allowInKeys: [String]?
            }
            struct LiteralRule: Decodable {
                let literal: String
                let scope: String?
                let allowInKeys: [String]?
            }
            let bannedBrands: [String]
            let bannedPatterns: [String: [PatternRule]]?
            let bannedLiterals: [String: [LiteralRule]]?
        }
        let locales: [LocaleSpec]
        let concepts: [ConceptSpec]
        let styleRules: StyleRules
    }

    static func duplicateKeys(in stringsURL: URL) throws -> [String] {
        let source = try String(contentsOf: stringsURL, encoding: .utf8)
        let pattern = try NSRegularExpression(pattern: #"(?m)^\s*"((?:[^"\\]|\\.)*)"\s*="#)
        var seen = Set<String>()
        var dups: [String] = []
        for match in pattern.matches(in: source, range: NSRange(source.startIndex..., in: source)) {
            let key = String(source[Range(match.range(at: 1), in: source)!])
                .replacingOccurrences(of: #"\""#, with: "\"")
            if !seen.insert(key).inserted {
                dups.append(key)
            }
        }
        return dups
    }

    @Test func noDuplicateKeysInStringsTables() throws {
        let spec = try JSONDecoder().decode(TerminologySpec.self, from: Data(contentsOf: Self.terminologyURL))
        let activeLocales = spec.locales.filter { $0.status == "active" }.map(\.tag)
        for (module, _) in Self.modules {
            for locale in activeLocales {
                let url = module.appendingPathComponent("Resources/\(locale).lproj/Localizable.strings")
                let dups = try Self.duplicateKeys(in: url)
                #expect(dups.isEmpty, "duplicate keys in \(module.lastPathComponent)/\(locale): \(dups)")
            }
        }
    }

    @Test func terminologyMatchesSharedRegistry() throws {
        let spec = try JSONDecoder().decode(TerminologySpec.self, from: Data(contentsOf: Self.terminologyURL))
        let activeLocales = spec.locales.filter { $0.status == "active" }.map(\.tag)
        let moduleMap: [(name: String, url: URL)] = [
            ("ios_ui", Self.ui),
            ("ios_keyboard", Self.sources("VoxtKeyboard")),
        ]

        for locale in activeLocales {
            let tables = try Dictionary(uniqueKeysWithValues: moduleMap.map { ($0.name, try Self.table(locale, in: $0.url)) })

            for concept in spec.concepts {
                guard let want = concept.canonical[locale] else { continue }
                for (catName, keys) in concept.requiredKeys ?? [:] {
                    guard let tbl = tables[catName] else { continue }
                    for k in keys {
                        #expect(tbl[k] == want, "\(concept.id) (\(catName)/\(locale))[\(k)] = \(tbl[k] ?? "nil"), want \(want)")
                    }
                }
                if concept.scope == "shared" || concept.scope == "ios" {
                    for bad in concept.forbidden?[locale] ?? [] {
                        for (catName, tbl) in tables {
                            let allowed = Set(concept.allowForbiddenInKeys?[catName] ?? [])
                            for (k, v) in tbl where !allowed.contains(k) {
                                let hit = locale == "en"
                                    ? v.localizedCaseInsensitiveContains(bad)
                                    : v.contains(bad)
                                #expect(!hit, "\(concept.id) (\(catName)/\(locale))[\(k)] contains forbidden \(bad): \(v)")
                            }
                        }
                    }
                }
            }

            for (catName, tbl) in tables {
                for (k, v) in tbl {
                    for brand in spec.styleRules.bannedBrands {
                        #expect(!k.contains(brand) && !v.contains(brand), "banned brand \(brand) in \(catName)/\(locale)[\(k)]")
                    }
                }
                for rule in spec.styleRules.bannedPatterns?[locale] ?? [] {
                    guard rule.scope == nil || rule.scope == "shared" || rule.scope == "ios" else { continue }
                    let allowed = Set(rule.allowInKeys ?? [])
                    let regex = try NSRegularExpression(pattern: rule.pattern, options: [.caseInsensitive])
                    for (k, v) in tbl where !allowed.contains(k) {
                        let hit = regex.firstMatch(in: v, range: NSRange(v.startIndex..., in: v)) != nil
                        #expect(!hit, "banned pattern \(rule.pattern) in \(catName)/\(locale)[\(k)]: \(v)")
                    }
                }
                for rule in spec.styleRules.bannedLiterals?[locale] ?? [] {
                    guard rule.scope == nil || rule.scope == "shared" || rule.scope == "ios" else { continue }
                    let allowed = Set(rule.allowInKeys ?? [])
                    for (k, v) in tbl where !allowed.contains(k) {
                        #expect(!v.contains(rule.literal), "banned literal \(rule.literal) in \(catName)/\(locale)[\(k)]: \(v)")
                    }
                }
            }
        }
    }

    @Test func appLocalizationMatchesAndResolvesLanguages() {
        #expect(AppLocalization.match("") == nil)
        #expect(AppLocalization.match("zh") == "zh-Hans")
        #expect(AppLocalization.match("zh_CN") == "zh-Hans")
        #expect(AppLocalization.match("zh-Hans-CN") == "zh-Hans")
        #expect(AppLocalization.match("zh-SG") == "zh-Hans")
        #expect(AppLocalization.match("zh-TW") == nil)
        #expect(AppLocalization.match("en-US") == "en")
        #expect(AppLocalization.match("fr") == nil)

        #expect(AppLocalization.resolve("zh-Hans", preferred: ["en-US"]) == "zh-Hans")
        #expect(AppLocalization.resolve("en", preferred: ["zh-Hans-CN"]) == "en")
        #expect(AppLocalization.resolve("", preferred: ["ja-JP", "zh-Hans-CN"]) == "zh-Hans")
        #expect(AppLocalization.resolve("", preferred: ["fr-FR"]) == "en")
        #expect(AppLocalization.isChinese("zh-Hans", preferred: ["en-US"]))
        #expect(!AppLocalization.isChinese("en", preferred: ["zh-Hans-CN"]))
        #expect(AppLocalization.displayName("en") == "English")
        #expect(AppLocalization.displayName("zh-Hans") == "简体中文")
        #expect(AppLocalization.displayName("xx") == "xx")
        #expect(KeyboardView.localized("Transcribe", language: "zh-Hans") == "转录")
        #expect(KeyboardView.localized("Transcribe", language: "en") == "Transcribe")
    }

    /// Statically scans shipped SwiftUI views so no raw untranslated literal slips past `L(...)` / `K(...)`.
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

    /// Verifies app-level `InfoPlist.strings` permission prompts exist and are localized for both languages.
    @Test func infoPlistPermissionPromptsAreLocalizedAndValid() throws {
        let appResources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../../App/Resources")
            .standardized
        let requiredKeys = ["NSMicrophoneUsageDescription", "NSSpeechRecognitionUsageDescription"]
        for locale in ["en", "zh-Hans"] {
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
