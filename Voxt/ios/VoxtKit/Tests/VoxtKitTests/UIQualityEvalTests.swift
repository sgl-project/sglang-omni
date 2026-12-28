import Foundation
import KotoSessionKit
import SwiftUI
import Testing
import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKit
@testable import VoxtUI

#if canImport(AppKit)
import AppKit
#endif

/// Permanent mechanical evaluation guardrails for Voxt iOS UI/UX quality.
/// Enforced automatically by `ios-gate.sh` (`./scripts/test-kit.sh --no-parallel`).
@Suite struct UIQualityEvalTests {
    private static func iosDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
    }

    private static func uiSourcesURL() -> URL {
        iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtUI")
    }

    private static func swiftFiles(under root: URL) -> [URL] {
        guard let enumerator = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil) else {
            return []
        }
        var urls: [URL] = []
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            urls.append(url)
        }
        return urls
    }

    // MARK: - Eval 1: Warning/Error banners never use checkmarks

    @Test func evalWarningAndErrorBannersNeverUseCheckmark() throws {
        #expect(VoxtNotice.symbolName(for: .neutral) == "info.circle")
        #expect(VoxtNotice.symbolName(for: .success) == "checkmark.circle")
        #expect(VoxtNotice.symbolName(for: .warning) == "exclamationmark.triangle")
        #expect(VoxtNotice.symbolName(for: .error) == "exclamationmark.circle.fill")
        #expect(!VoxtNotice.symbolName(for: .warning).contains("checkmark"))
        #expect(!VoxtNotice.symbolName(for: .error).contains("checkmark"))

        let uiRoot = Self.uiSourcesURL()
        var violations: [String] = []
        for url in Self.swiftFiles(under: uiRoot) {
            let lines = try String(contentsOf: url, encoding: .utf8).components(separatedBy: .newlines)
            for (idx, line) in lines.enumerated() {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") { continue }
                if line.contains("checkmark.circle") {
                    let windowStart = max(0, idx - 6)
                    let windowEnd = min(lines.count - 1, idx + 6)
                    let window = lines[windowStart...windowEnd].joined(separator: "\n")
                    if window.contains("feedbackNotice")
                        || window.contains("warningSoft")
                        || window.contains("recordSoft") {
                        violations.append("\(url.lastPathComponent):\(idx + 1): \(trimmed)")
                    }
                }
            }
        }
        #expect(violations.isEmpty, "Checkmark icon used inside warning/error/feedback banner:\n\(violations.joined(separator: "\n"))")
    }

    // MARK: - Eval 2: Detail prose never truncates with ellipses

    @Test func evalMeetingAndHistoryDetailProseNeverTruncates() throws {
        let uiRoot = Self.uiSourcesURL()
        let meetingText = try String(contentsOf: uiRoot.appendingPathComponent("MeetingViews.swift"), encoding: .utf8)
        let meetingLines = meetingText.components(separatedBy: .newlines)
        let meetingAnchors = [
            "Text(meeting.title)",
            "Text(meeting.body)",
            "Text(point)",
            "Text(todo)",
            "Text(turn.question)",
            "Text(turn.answer)",
            "Text(note.text.isEmpty",
            "Text(seg.displayText)",
            "Text(transcriptCopyText)",
        ]
        var violations: [String] = []
        for anchor in meetingAnchors {
            let matches = meetingLines.enumerated().filter { $0.element.contains(anchor) }
            #expect(!matches.isEmpty, "Anchor \(anchor) missing from MeetingViews.swift")
            for (idx, _) in matches {
                let end = min(meetingLines.count - 1, idx + 12)
                let window = meetingLines[idx...end].joined(separator: "\n")
                if !window.contains(".fixedSize(horizontal: false, vertical: true)")
                    || !window.contains(".lineLimit(nil)") {
                    violations.append("MeetingViews.swift:\(idx + 1) (\(anchor)) missing .fixedSize(horizontal: false, vertical: true) and/or .lineLimit(nil)")
                }
            }
        }

        let historyText = try String(contentsOf: uiRoot.appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        let historyLines = historyText.components(separatedBy: .newlines)
        let historyAnchors = [
            "Text(entry.title)",
            "Text(entry.result)",
            "Text(entry.source)",
            "Text(entry.speech)",
        ]
        for anchor in historyAnchors {
            let matches = historyLines.enumerated().filter { $0.element.contains(anchor) }
            for (idx, _) in matches {
                let end = min(historyLines.count - 1, idx + 12)
                let window = historyLines[idx...end].joined(separator: "\n")
                // Skip compact single-line history list rows only inside HistoryRow; require full wrap in HistoryDetail.
                if let detailRange = historyText.range(of: "struct HistoryDetail"),
                   historyLines[0..<idx].joined(separator: "\n").count > historyText.distance(from: historyText.startIndex, to: detailRange.lowerBound) {
                    if !window.contains(".fixedSize(horizontal: false, vertical: true)")
                        || !window.contains(".lineLimit(nil)") {
                        violations.append("HistoryView.swift:\(idx + 1) (\(anchor)) missing .fixedSize(horizontal: false, vertical: true) and/or .lineLimit(nil)")
                    }
                }
            }
        }
        #expect(violations.isEmpty, "Detail prose truncation risk:\n\(violations.joined(separator: "\n"))")
    }

    #if canImport(AppKit)
    @Test @MainActor func evalMeetingDualTabContentLongProseExpandsHeight() {
        let longBody = String(repeating: "硬件调研是实现项目的必要环节，重点是数据采集能力以及对软件方案的约束。", count: 14)
        let summary = KotoMeetingSummary(
            title: "关于硬件调研和数据分析协同方案的阶段总结讨论记录",
            body: longBody,
            takeaways: [
                String(repeating: "AI 分析依赖数据采集和数据分析，场景定位已有大量图像数据。", count: 4),
                String(repeating: "应避免脱离硬件能力的承诺，需要在可实现性和体验间取得平衡。", count: 4),
            ],
            todos: [
                String(repeating: "继续调研候选硬件的数据采集种类、持续采集能力及物理局限。", count: 3),
                String(repeating: "确认目标健康分析所需数据集是否存在以及是否需要自行研究。", count: 3),
            ]
        )
        let view = MeetingDualTabContent(
            meeting: summary,
            fallbackTranscript: "",
            durationSeconds: 120,
            isGeneratingSummary: false
        )
        .frame(width: 375)
        let host = NSHostingView(rootView: view)
        host.layoutSubtreeIfNeeded()
        let fitting = host.fittingSize
        #expect(fitting.height >= 420, "Expected MeetingDualTabContent to wrap full long prose (got height \(fitting.height))")
    }
    #endif

    // MARK: - Eval 3: Built-in connectors & providers have bundled offline icons

    @Test @MainActor func evalAllBuiltInConnectorsAndProvidersHaveBundledIcons() {
        for preset in VoxtConnectorDirectory.presets {
            #expect(AppFaviconCache.bundledImage(id: preset.id) != nil, "Missing bundled offline icon for connector \(preset.id)")
            let config = preset.toServerConfig()
            let iconURL = config.iconURL ?? ""
            #expect(!iconURL.contains("google.com/s2/favicons"), "Connector \(preset.id) must not persist google.com favicon URL")
        }
        for entry in AIProviderCatalog.allEntries() {
            #expect(AppFaviconCache.bundledImage(id: entry.id) != nil, "Missing bundled offline icon for AI provider \(entry.id)")
        }
        let brandIconsDir = Self.uiSourcesURL().appendingPathComponent("Resources/BrandIcons")
        let allIDs = VoxtConnectorDirectory.presets.map(\.id) + AIProviderCatalog.allEntries().map(\.id)
        for id in allIDs {
            let fileURL = brandIconsDir.appendingPathComponent("brand_\(id).png")
            let data = try? Data(contentsOf: fileURL)
            #expect((data?.count ?? 0) > 500, "Bundled brand icon brand_\(id).png is too small (\(data?.count ?? 0) bytes)")
            if let data, data.count >= 24 {
                #expect(data.prefix(8) == Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]), "brand_\(id).png is not a valid PNG")
                let width = data[16..<20].reduce(0) { ($0 << 8) | Int($1) }
                let height = data[20..<24].reduce(0) { ($0 << 8) | Int($1) }
                #expect(width >= 96 && height >= 96, "brand_\(id).png resolution too low: \(width)x\(height)")
            }
        }
    }

    // MARK: - Eval 4: Zero English leaks in connectors, providers & formatters

    @Test @MainActor func evalZeroEnglishLeaksInConnectorsProvidersAndFormatters() {
        let prev = UILanguage.current
        defer { UILanguage.current = prev }
        UILanguage.current = "zh-Hans"

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-eval-i18n-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suiteName = "voxt.eval.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        UILanguage.current = "zh-Hans"

        let cjkRegex = try! NSRegularExpression(pattern: #"[\u4E00-\u9FFF]"#)
        for preset in VoxtConnectorDirectory.presets {
            let subtitle = model.connectorOutcomeSubtitle(preset.toServerConfig())
            let range = NSRange(subtitle.startIndex..., in: subtitle)
            #expect(cjkRegex.firstMatch(in: subtitle, range: range) != nil, "Connector \(preset.id) subtitle not localized in zh-Hans: \(subtitle)")
            #expect(subtitle != preset.summary, "Connector \(preset.id) leaked raw preset.summary: \(subtitle)")
        }

        let chineseBrands = ["aliyun", "volcengine", "zhipu", "stepfun", "mimo", "moss", "siliconflow", "moonshot"]
        for id in chineseBrands {
            guard let entry = AIProviderCatalog.entry(id: id) else {
                Issue.record("Missing catalog entry \(id)")
                continue
            }
            let localized = AIProviderCatalog.localizedDisplayName(for: entry)
            let range = NSRange(localized.startIndex..., in: localized)
            #expect(cjkRegex.firstMatch(in: localized, range: range) != nil, "AI provider \(id) display name not localized in zh-Hans: \(localized)")
        }

        let sameDur = HistoryPerformanceMetrics(totalMs: 16_300, asrMs: nil, llmMs: 16_300, speechEngine: "Apple Speech")
        let pillZh = HistoryPerformanceFormatter.inlinePill(for: sameDur, totalPrefix: "总耗时")
        #expect(!pillZh.contains("·"), "inlinePill must not contain middle dot: \(pillZh)")
        #expect(!pillZh.contains("LLM 16.3s"), "inlinePill must omit redundant LLM duration identical to totalMs: \(pillZh)")

        let pillEn = HistoryPerformanceFormatter.inlinePill(for: sameDur, totalPrefix: "Total")
        #expect(!pillEn.contains("·"), "inlinePill (en) must not contain middle dot: \(pillEn)")
        #expect(!pillEn.contains("LLM 16.3s"), "inlinePill (en) must omit redundant LLM duration identical to totalMs: \(pillEn)")
    }

    // MARK: - Eval 5: No text-letter placeholder badges ("OS", "+", 2-letter ASCII)

    @Test func evalNoTextLetterPlaceholderBadges() throws {
        let uiRoot = Self.uiSourcesURL()
        let pattern = try NSRegularExpression(pattern: #"AppFaviconView\([^)]*url:\s*nil[^)]*glyph:\s*"([^"]+)""#)
        var violations: [String] = []
        for url in Self.swiftFiles(under: uiRoot) {
            let lines = try String(contentsOf: url, encoding: .utf8).components(separatedBy: .newlines)
            for (idx, line) in lines.enumerated() {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") { continue }
                let range = NSRange(line.startIndex..., in: line)
                for match in pattern.matches(in: line, range: range) {
                    let glyph = String(line[Range(match.range(at: 1), in: line)!])
                    let isMultiLetterASCII = glyph.range(of: #"^[A-Za-z]{2,}$"#, options: .regularExpression) != nil
                    if glyph == "OS" || glyph == "+" || isMultiLetterASCII {
                        violations.append("\(url.lastPathComponent):\(idx + 1): glyph=\"\(glyph)\"")
                    }
                }
            }
        }
        #expect(violations.isEmpty, "Use SF Symbol VoxtIconBadge instead of text placeholder:\n\(violations.joined(separator: "\n"))")
    }

    // MARK: - Eval 6: Signed-in OAuth exposes in-place Re-login & zero raw error.localizedDescription

    @Test func evalSignedInOAuthExposesInPlaceReSignInAndNoRawErrors() throws {
        let uiRoot = Self.uiSourcesURL()
        let providersText = try String(contentsOf: uiRoot.appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)
        #expect(providersText.contains("providers.codex.signInAgain"), "CodexAccountDetailView must expose an in-place Sign in again button")
        #expect(providersText.contains("forceFreshLogin: true"), "Sign in again must force fresh login targeting existing account")

        var violations: [String] = []
        let rawAssign = try NSRegularExpression(pattern: #"(?:errorMessage|exportLibraryError)\s*=\s*error\.localizedDescription"#)
        let excludedFiles: Set<String> = ["DiagnosticsSettings.swift", "DiagnosticsViews.swift"]
        for fileURL in Self.swiftFiles(under: uiRoot) {
            let rel = fileURL.lastPathComponent
            if excludedFiles.contains(rel) { continue }
            let lines = try String(contentsOf: fileURL, encoding: .utf8).components(separatedBy: .newlines)
            for (idx, line) in lines.enumerated() {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") { continue }
                let range = NSRange(line.startIndex..., in: line)
                if rawAssign.firstMatch(in: line, range: range) != nil {
                    violations.append("\(rel):\(idx + 1): \(trimmed)")
                }
            }
        }
        #expect(violations.isEmpty, "Route user-facing errors through VoxtErrorDisplay.message(for:):\n\(violations.joined(separator: "\n"))")
    }

    // MARK: - Eval 7: Follow-up pending bubble/stop, History tabBar hide & monochrome

    @Test func evalFollowUpHasPendingBubbleAndCancelableStop() throws {
        let meetingText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("MeetingViews.swift"), encoding: .utf8)
        #expect(meetingText.contains("pendingFollowUpQuestion"), "Follow-up must show pending question bubble immediately")
        #expect(meetingText.contains("followUpTask?.cancel()"), "Follow-up must allow canceling in-flight task")
        #expect(meetingText.contains("\"stop.fill\""), "Follow-up must swap disabled spinner for active stop.fill button")
    }

    @Test func evalHistorySelectionHidesTabBarAndNoBlueLeak() throws {
        let historyText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        #expect(historyText.contains("for: .tabBar)"), "History selection mode must hide .tabBar to prevent overlap")
        #expect(!historyText.contains(".foregroundStyle(.blue)"), "HistoryView must stay monochrome (no .blue leak)")
        #expect(!historyText.contains("Color.blue"), "HistoryView must stay monochrome (no Color.blue leak)")
        #expect(historyText.contains("selectedEntries.isEmpty"), "Single physical recording must be summarizable from History multi-select")
        #expect(!historyText.contains("if activeArtifact == nil {\n                                Button {\n                                    Task { await runSummary() }"), "HistoryDetail must allow creating a new summary even when one already exists")
    }

    @Test func evalSystemAccessOnboardingAndSettingsEntryExist() throws {
        let onboardingText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("OnboardingView.swift"), encoding: .utf8)
        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(onboardingText.contains("struct SystemAccessStep"), "Onboarding must include a skippable SystemAccessStep")
        #expect(onboardingText.contains("struct SystemShortcutsGuideView"), "SystemShortcutsGuideView must be reachable from Settings")
        #expect(settingsText.contains("settings.systemShortcuts"), "Settings must expose Siri & Shortcuts guide entry")
    }

    @Test func evalModelPickersAreCollapsibleByProvider() throws {
        let pickerText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(pickerText.contains("collapsedAccountIDs"), "ModelPickerSheet must support collapsing by provider account")
        #expect(pickerText.contains("picker.provider.toggle."), "ModelPickerSheet provider headers must be interactive toggles")
        #expect(pickerText.contains("picker.provider.toggle.appleSpeech"), "ModelPickerSheet Apple Speech section must be collapsible")
        #expect(pickerText.contains("picker.provider.toggle.localANE"), "ModelPickerSheet On-Device ANE section must be collapsible")
    }

    // MARK: - Eval 8: Build 127 UI consistency (sheet theming, semantic red delete, inline search, honest Shortcuts)

    private static func extractSheetClosureBodies(in source: String) -> [(line: Int, body: String)] {
        let chars = Array(source)
        var results: [(Int, String)] = []
        let needle = Array(".sheet(")
        var i = 0
        var line = 1
        while i + needle.count <= chars.count {
            if chars[i] == "\n" {
                line += 1
                i += 1
                continue
            }
            if Array(chars[i..<(i + needle.count)]) == needle {
                let sheetLine = line
                // Find the matching ')' of `.sheet(...)`, skipping nested parens/braces inside Binding(...).
                var j = i + needle.count
                var parenDepth = 1
                while j < chars.count && parenDepth > 0 {
                    if chars[j] == "(" { parenDepth += 1 }
                    else if chars[j] == ")" { parenDepth -= 1 }
                    j += 1
                }
                // Advance to opening '{' of trailing content closure.
                while j < chars.count && chars[j] != "{" && chars[j] != "\n" {
                    j += 1
                }
                if j < chars.count && chars[j] == "{" {
                    let bodyStart = j
                    var braceDepth = 1
                    j += 1
                    while j < chars.count && braceDepth > 0 {
                        if chars[j] == "{" { braceDepth += 1 }
                        else if chars[j] == "}" { braceDepth -= 1 }
                        j += 1
                    }
                    let body = String(chars[bodyStart..<j])
                    results.append((sheetLine, body))
                }
            }
            i += 1
        }
        return results
    }

    @Test func evalEverySwiftUISheetAppliesVoxtThemed() throws {
        let uiRoot = Self.uiSourcesURL()
        var violations: [String] = []
        var checkedCount = 0
        for url in Self.swiftFiles(under: uiRoot) {
            let source = try String(contentsOf: url, encoding: .utf8)
            for (line, body) in Self.extractSheetClosureBodies(in: source) {
                // Pure UIKit UIActivityViewController wrappers carry no SwiftUI controls.
                if body.contains("LibraryShareSheet(") { continue }
                checkedCount += 1
                if !body.contains(".voxtThemed(") {
                    violations.append("\(url.lastPathComponent):\(line) .sheet(...) missing .voxtThemed(...) — modal toggles/controls will leak iOS green/blue tint")
                }
            }
        }
        #expect(checkedCount >= 20, "Expected to inspect at least 20 SwiftUI .sheet sites (got \(checkedCount))")
        #expect(violations.isEmpty, "Unthemed SwiftUI sheets found:\n\(violations.joined(separator: "\n"))")
    }

    @Test func evalDestructiveActionsUseUnifiedSemanticRed() throws {
        let uiRoot = Self.uiSourcesURL()
        let historyText = try String(contentsOf: uiRoot.appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        #expect(
            !historyText.contains("destructive ? theme.colors.record.color"),
            "HistoryView batch delete button must use semantic Color.red, not monochrome theme.colors.record.color"
        )
        #expect(
            historyText.contains("Color.red.opacity(isRetrying ? 0.36 : 1.0)"),
            "UnsentTakeDetail delete button must stay semantic red (dimmed) while retrying"
        )

        let connectorsText = try String(contentsOf: uiRoot.appendingPathComponent("ConnectorsView.swift"), encoding: .utf8)
        #expect(
            connectorsText.contains("Color.red.opacity(busy ? 0.36 : 1.0)"),
            "ConnectorDetailView disconnect/remove button must stay semantic red (dimmed) while busy"
        )

        let buttonURL = Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtDesign/Components/VoxtButton.swift")
        let buttonText = try String(contentsOf: buttonURL, encoding: .utf8)
        #expect(
            !buttonText.contains("case .primary, .destructive:"),
            "VoxtButtonStyle .destructive must use semantic Color.red instead of monochrome primary ink"
        )
        #expect(buttonText.contains("Color.red"), "VoxtButtonStyle .destructive must style with Color.red")
    }

    @Test func evalShortcutsGuideNeverUsesDeceptiveCreateURLOrCarPlay() throws {
        let uiRoot = Self.uiSourcesURL()
        let onboardingText = try String(contentsOf: uiRoot.appendingPathComponent("OnboardingView.swift"), encoding: .utf8)
        #expect(!onboardingText.contains("shortcuts://create-shortcut"), "Never link to shortcuts://create-shortcut (opens empty editor)")
        #expect(!onboardingText.localizedCaseInsensitiveContains("carplay"), "CarPlay auto-recording example must be removed")
        #expect(!onboardingText.contains("ShortcutsLink("), "Must not show Apple's jarring colorful ShortcutsLink() button in monochrome UI")

        for locale in AppLocalization.supported {
            let locURL = uiRoot.appendingPathComponent("Resources/\(locale).lproj/Localizable.strings")
            let text = try String(contentsOf: locURL, encoding: .utf8)
            #expect(!text.localizedCaseInsensitiveContains("carplay"), "\(locale) Localizable.strings must not mention CarPlay")
        }
    }

    @Test func evalProvidersAndConnectorsAvoidNavigationBarDrawerSearch() throws {
        let uiRoot = Self.uiSourcesURL()
        for file in ["ProvidersHubView.swift", "ConnectorsView.swift"] {
            let text = try String(contentsOf: uiRoot.appendingPathComponent(file), encoding: .utf8)
            #expect(
                !text.contains(".navigationBarDrawer(displayMode: .always)"),
                "\(file) must not use .navigationBarDrawer(displayMode: .always) (causes iOS 26 push border flash & sheet bottom overlap)"
            )
            #expect(text.contains("VoxtSearchField("), "\(file) must use inline VoxtSearchField")
        }
    }

    @Test func evalLiveActivityExtensionHasAppGroupEntitlement() throws {
        let iosRoot = Self.iosDirectoryURL()
        let entURL = iosRoot.appendingPathComponent("App/Support/LiveActivity.entitlements")
        #expect(FileManager.default.fileExists(atPath: entURL.path), "Missing LiveActivity.entitlements for Dynamic Island button IPC")
        let entText = try String(contentsOf: entURL, encoding: .utf8)
        #expect(entText.contains("com.apple.security.application-groups"))
        #expect(entText.contains("$(VOXT_APP_GROUP)"))

        let projectYML = try String(contentsOf: iosRoot.appendingPathComponent("App/project.yml"), encoding: .utf8)
        #expect(projectYML.contains("CODE_SIGN_ENTITLEMENTS: Support/LiveActivity.entitlements"))
    }

    @Test func evalShortcutTemplatesScriptAndBundledInstallerExist() throws {
        let iosRoot = Self.iosDirectoryURL()
        let scriptURL = iosRoot.appendingPathComponent("scripts/generate-shortcuts.py")
        #expect(FileManager.default.fileExists(atPath: scriptURL.path), "Missing build-time generate-shortcuts.py script")

        let projectYML = try String(contentsOf: iosRoot.appendingPathComponent("App/project.yml"), encoding: .utf8)
        #expect(projectYML.contains("generate-shortcuts.py"))
        #expect(projectYML.contains("PRODUCT_BUNDLE_IDENTIFIER"))
        #expect(projectYML.contains("DEVELOPMENT_TEAM"))
        #expect(projectYML.contains("Resources/ShortcutTemplates"))
        #expect(projectYML.contains("ShortcutLinks.json"))
        let linksURL = iosRoot.appendingPathComponent("App/Resources/ShortcutLinks.json")
        #expect(FileManager.default.fileExists(atPath: linksURL.path), "Missing ShortcutLinks.json config for official iCloud shortcut links")

        let onboardingText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("OnboardingView.swift"), encoding: .utf8)
        #expect(onboardingText.contains("VoxtShortcutTemplateInstaller"))
        #expect(onboardingText.contains("ShortcutLinks"))
        #expect(onboardingText.contains("www.icloud.com"))
        #expect(onboardingText.contains("/shortcuts/"))
        #expect(onboardingText.contains("com.apple.shortcut"))
        #expect(onboardingText.contains("L(\"Add to Shortcuts\")"))
    }

    // MARK: - Behavioral: Shortcut template installer language & URL validation

    @Test @MainActor func evalShortcutTemplateInstallerLanguageAndLinkValidation() {
        #expect(
            VoxtShortcutTemplateInstaller.resolvedPreferredLanguage(
                uiLanguage: "",
                preferredLanguages: ["zh-Hans-CN"]
            ) == "zh-Hans"
        )
        #expect(
            VoxtShortcutTemplateInstaller.resolvedPreferredLanguage(
                uiLanguage: "",
                preferredLanguages: ["zh-Hant-TW"]
            ) == "zh-Hans"
        )
        #expect(
            VoxtShortcutTemplateInstaller.resolvedPreferredLanguage(
                uiLanguage: "",
                preferredLanguages: ["en-US"]
            ) == "en"
        )
        #expect(
            VoxtShortcutTemplateInstaller.resolvedPreferredLanguage(
                uiLanguage: "en",
                preferredLanguages: ["zh-Hans-CN"]
            ) == "en"
        )
        #expect(VoxtShortcutTemplateInstaller.parseValidICloudLink(from: "") == nil)
        #expect(VoxtShortcutTemplateInstaller.parseValidICloudLink(from: "   ") == nil)
        #expect(VoxtShortcutTemplateInstaller.parseValidICloudLink(from: "https://example.com/shortcuts/abc") == nil)
        #expect(VoxtShortcutTemplateInstaller.parseValidICloudLink(from: "https://www.icloud.com/shortcuts/") == nil)
        #expect(
            VoxtShortcutTemplateInstaller.parseValidICloudLink(from: "https://www.icloud.com/shortcuts/abc123")?.absoluteString
                == "https://www.icloud.com/shortcuts/abc123"
        )
    }

    // MARK: - Behavioral: AppModel background batch job state & typed notice

    @Test @MainActor func appModelBatchJobLifecycleAndTypedNotice() async {
        let prev = UILanguage.current
        defer { UILanguage.current = prev }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-eval-batch-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let suiteName = "voxt.eval.batch.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        UILanguage.current = "zh-Hans"

        #expect(model.activeHistoryBatchJob == nil)
        model.startHistoryBatchCombine(entries: [])
        #expect(model.historyFeedbackNotice != nil)
        #expect(model.historyFeedbackNotice?.tone == .warning)
        model.dismissHistoryFeedbackNotice()
        #expect(model.historyFeedbackNotice == nil)
    }
}
