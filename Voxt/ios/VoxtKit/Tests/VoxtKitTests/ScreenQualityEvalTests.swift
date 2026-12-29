import Foundation
import SwiftUI
import Testing
@testable import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKit
@testable import VoxtUI

#if os(macOS)
import AppKit
#endif

/// Permanent screen-agnostic visual, density, progressive-disclosure, and Anti-AI-Slop evals.
/// Runs under BOTH `VOXT_LOCAL=0` and `VOXT_LOCAL=1` via `ios-gate.sh`.
@Suite(.serialized) struct ScreenQualityEvalTests {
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

    private static func designSourcesURL() -> URL {
        iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtDesign")
    }

    private static func keyboardSourcesURL() -> URL {
        iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtKeyboard")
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

    // MARK: - Invariant 1: Provider-First neutral architecture & single-owner screens

    @Test func evalProviderFirstLocalArchitecture() throws {
        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        let providersText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)

        // ProvidersHubView must keep ONE neutral peer list (no privileged On-device vs Cloud split).
        #expect(!providersText.contains("VoxtSectionHeader(L(\"On-device\"))"), "ProvidersHubView must not pin a privileged On-device section")
        #expect(!providersText.contains("VoxtSectionHeader(L(\"Cloud\"))"), "ProvidersHubView must not split On-device away from Cloud")

        // Settings outer row must use neutral provider count, never "On-device + %d".
        #expect(!settingsText.contains("On-device + %d"), "SettingsView must not imply priority via 'On-device + %d'")

        func structBody(_ name: String, in source: String) -> String? {
            guard let startRange = source.range(of: "struct \(name): View") else { return nil }
            let tail = String(source[startRange.lowerBound...])
            if let endRange = tail.range(of: "\nstruct ", range: tail.index(after: tail.startIndex)..<tail.endIndex) {
                return String(tail[..<endRange.lowerBound])
            }
            if let endRange = tail.range(of: "\nprivate struct ", range: tail.index(after: tail.startIndex)..<tail.endIndex) {
                return String(tail[..<endRange.lowerBound])
            }
            return tail
        }

        // AppleSpeechProviderDetailView must stay strictly scoped to Apple Speech.
        guard let appleBody = structBody("AppleSpeechProviderDetailView", in: settingsText) else {
            Issue.record("AppleSpeechProviderDetailView missing from SettingsView.swift")
            return
        }
        #expect(!appleBody.contains("Qwen"), "AppleSpeechProviderDetailView must not mix Qwen models in")
        #expect(!appleBody.contains("LocalModelRow("), "AppleSpeechProviderDetailView must not embed ANE model rows")

        // LocalANEProviderDetailView must mirror ProviderAccountDetailView (no stacked model walls).
        guard let aneDetailBody = structBody("LocalANEProviderDetailView", in: settingsText) else {
            Issue.record("LocalANEProviderDetailView missing from SettingsView.swift")
            return
        }
        #expect(!aneDetailBody.contains("LocalModelsSection("), "LocalANEProviderDetailView must not embed LocalModelsSection")
        #expect(!aneDetailBody.contains("Qwen3ASRANESettingsSection("), "LocalANEProviderDetailView must not embed Qwen3ASRANESettingsSection")
        #expect(!aneDetailBody.contains("LocalModelRow("), "LocalANEProviderDetailView must delegate model rows to LocalANEModelsView")

        // LocalANEModelsView must have zero LocalFactsText walls and include non-endorsing Tested header/footer.
        guard let aneModelsBody = structBody("LocalANEModelsView", in: settingsText) else {
            Issue.record("LocalANEModelsView missing from SettingsView.swift")
            return
        }
        #expect(!aneModelsBody.contains("LocalFactsText("), "LocalANEModelsView must not render LocalFactsText walls")
        #expect(aneModelsBody.contains("L(\"Tested\")"), "LocalANEModelsView must label curated models neutrally as Tested")
        #expect(
            aneModelsBody.contains("Third-party open models tested with Voxt, downloaded directly from Hugging Face."),
            "LocalANEModelsView must carry the concise non-endorsing origin line"
        )

        let localStatusText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("LocalModelStatus.swift"), encoding: .utf8)
        if let footerIdx = localStatusText.range(of: "} footer: {") {
            let footerTail = String(localStatusText[footerIdx.upperBound...])
            let footerHead = String(footerTail.prefix(800))
            #expect(
                !footerHead.contains("ForEach("),
                "LocalModelStatus footer must stay concise (<= 3 lines), never a ForEach wall of model specs"
            )
        }
    }

    // MARK: - Invariant 2: Zero engineering telemetry leaked into primary user screens

    @Test func evalPrimaryScreensNeverLeakEngineeringTelemetry() throws {
        let allowedFiles: Set<String> = [
            "DeveloperSettings.swift",
            "DeveloperTelemetryView.swift",
            "DiagnosticsSettings.swift",
            "DiagnosticsViews.swift",
            "OpenSourceLicensesView.swift",
            "PerformanceStageBreakdownCard.swift",
            "VoxtDesignCatalogView.swift",
            "OnDeviceAdvancedDiagnosticsView.swift",
        ]
        let bannedTokens = [
            "TTFT",
            "Prefill",
            "tok/s",
            "Core ML",
            "Core AI",
            "GB RAM",
            "peak RAM",
            "residentMB",
            "Apache-2.0",
            "github.com/",
        ]
        // Also allow telemetry inside OnDeviceAdvancedDiagnosticsView struct if nested in SettingsView.swift.
        var violations: [String] = []
        for url in Self.swiftFiles(under: Self.uiSourcesURL()) + Self.swiftFiles(under: Self.keyboardSourcesURL()) {
            let name = url.lastPathComponent
            if allowedFiles.contains(name) { continue }
            let raw = try String(contentsOf: url, encoding: .utf8)
            var skipNestedAdvanced = false
            var braceDepth = 0
            for (idx, line) in raw.components(separatedBy: .newlines).enumerated() {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.contains("struct OnDeviceAdvancedDiagnosticsView") || trimmed.contains("struct HistoryPerformanceCard") {
                    skipNestedAdvanced = true
                    braceDepth = 0
                }
                if skipNestedAdvanced {
                    braceDepth += line.filter { $0 == "{" }.count
                    braceDepth -= line.filter { $0 == "}" }.count
                    if braceDepth <= 0 && line.contains("}") { skipNestedAdvanced = false }
                    continue
                }
                if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*") { continue }
                for token in bannedTokens where line.contains(token) {
                    violations.append("\(name):\(idx + 1) [\(token)]: \(trimmed)")
                }
            }
        }
        #expect(
            violations.isEmpty,
            "Engineering telemetry / OSS attribution leaked into primary UI screens:\n\(violations.joined(separator: "\n"))"
        )
    }

    // MARK: - Invariant 3: Zero decorative status dots (Anti-AI-Slop Rule 7)

    @Test func evalZeroDecorativeStatusDotsOutsideLiveRecording() throws {
        let allowedFiles: Set<String> = [
            "VoxtMicOrb.swift",
            "VoxtVoiceStage.swift",
            "VoxtStatusBar.swift",
            "VoxtDesignCatalogView.swift",
            "VoxtCard.swift",
            "VoxtSegmentedControl.swift",
            "VoxtInputField.swift",
        ]
        let roots = [Self.uiSourcesURL(), Self.designSourcesURL(), Self.keyboardSourcesURL()]
        var violations: [String] = []
        for root in roots {
            for url in Self.swiftFiles(under: root) {
                let name = url.lastPathComponent
                if allowedFiles.contains(name) { continue }
                let lines = try String(contentsOf: url, encoding: .utf8).components(separatedBy: .newlines)
                for (idx, line) in lines.enumerated() {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") || trimmed.hasPrefix("/*") || trimmed.hasPrefix("*") { continue }
                    if line.contains("VoxtStatusDot(") || line.contains("statusActive:") {
                        violations.append("\(name):\(idx + 1): \(trimmed)")
                    }
                }
            }
        }
        #expect(
            violations.isEmpty,
            "Decorative status dot found outside live-recording allowlist:\n\(violations.joined(separator: "\n"))"
        )
    }

    // MARK: - Invariant 4: Strictly monochrome local-model views (no .green chrome)

    @Test func evalLocalModelViewsStayMonochrome() throws {
        let files = ["LocalModelStatus.swift", "LocalSetupView.swift", "SettingsView.swift"]
        var violations: [String] = []
        for name in files {
            let lines = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent(name), encoding: .utf8).components(separatedBy: .newlines)
            for (idx, line) in lines.enumerated() {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("//") || trimmed.hasPrefix("///") { continue }
                if line.contains(".foregroundStyle(.green)") || line.contains("Color.green") {
                    violations.append("\(name):\(idx + 1): \(trimmed)")
                }
            }
        }
        #expect(violations.isEmpty, "Non-monochrome green chrome in local-model views:\n\(violations.joined(separator: "\n"))")
    }

    // MARK: - Invariant 13: Keyboard Design Constitution & Zero-Jump Continuity

    @Test func evalKeyboardDesignConstitutionInvariant13() throws {
        let kbText = try String(contentsOf: Self.keyboardSourcesURL().appendingPathComponent("KeyboardView.swift"), encoding: .utf8)
        let dictationText = try String(contentsOf: Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtBridge/Dictation.swift"), encoding: .utf8)
        let chromeText = try String(contentsOf: Self.designSourcesURL().appendingPathComponent("Components/VoxtKeyboardChrome.swift"), encoding: .utf8)
        let segmentedText = try String(contentsOf: Self.designSourcesURL().appendingPathComponent("Components/VoxtSegmentedControl.swift"), encoding: .utf8)

        func slice(from startMarker: String, to endMarker: String, in text: String) -> String? {
            guard let start = text.range(of: startMarker) else { return nil }
            let rest = text[start.lowerBound...]
            if let end = rest.range(of: endMarker, range: rest.index(after: rest.startIndex)..<rest.endIndex) {
                return String(rest[..<end.lowerBound])
            }
            return String(rest)
        }

        // 1. Live transcript MUST disable iOS 26/27 automatic ScrollView edge blur, forbid .blur(,
        //    and gate any pure-alpha top fade .mask strictly on `isOverflowing`.
        guard let transcriptBody = slice(from: "private struct KeyboardLiveTranscriptView: View", to: "#if os(iOS)", in: kbText) else {
            Issue.record("KeyboardLiveTranscriptView missing from KeyboardView.swift")
            return
        }
        #expect(transcriptBody.contains("scrollEdgeEffectHidden(true, for: .all)") || kbText.contains("scrollEdgeEffectHidden(true, for: .all)"), "KeyboardLiveTranscriptView must disable iOS 26/27 automatic ScrollView edge blur")
        #expect(!transcriptBody.contains(".blur("), "KeyboardLiveTranscriptView must NEVER blur live transcript text")
        if transcriptBody.contains(".mask") {
            #expect(transcriptBody.contains("if isOverflowing {"), "KeyboardLiveTranscriptView top fade .mask must be strictly gated on isOverflowing so 1–2 line takes stay 100% crisp")
        }

        // 2. pausedWhileClosedPill MUST NOT nest capsules inside capsules.
        guard let pausedBody = slice(from: "private var pausedWhileClosedPill: some View", to: "private func dictionarySuggestionPill", in: kbText) else {
            Issue.record("pausedWhileClosedPill missing from KeyboardView.swift")
            return
        }
        #expect(!pausedBody.contains("Capsule()"), "pausedWhileClosedPill must be a flat borderless row with zero nested capsules")
        #expect(!pausedBody.contains(".strokeBorder("), "pausedWhileClosedPill must not draw border strokes")

        // 3. No shape collapse between Idle (78×78 circle) and Recording/Processing.
        #expect(!dictationText.contains("case waveCapsule"), "UILabKeyboardRecordingUX must not expose shape-collapsing waveCapsule")
        #expect(!kbText.contains("useCapsule"), "topReclaimKeyboardBody must keep identical 78×78 circle geometry across Idle/Recording/Processing")

        // 4. topReclaimDock MUST use true-centering ZStack and ZERO VoxtStatusPill / VoxtRecordingDot.
        guard let dockBody = slice(from: "private func topReclaimDock(", to: "private var listeningCancelButton:", in: kbText) else {
            Issue.record("topReclaimDock missing from KeyboardView.swift")
            return
        }
        #expect(dockBody.contains("ZStack {"), "topReclaimDock must center status/undo via ZStack, not asymmetric HStack spacers")
        #expect(!dockBody.contains("VoxtStatusPill("), "topReclaimDock must not wrap live status in a bordered VoxtStatusPill")
        #expect(!dockBody.contains("VoxtRecordingDot("), "topReclaimDock must not render a decorative status dot")

        // 5. Borderless keyboard chrome (no harsh hairline strokeBorder on dock keys or glass segmented switcher).
        #expect(!chromeText.contains("overlay(shape.strokeBorder("), "VoxtKeyboardChrome dock keys must stay borderless")
        guard let glassCase = slice(from: "case .glass:", to: "private func segmentButton", in: segmentedText) else {
            Issue.record("case .glass missing from VoxtSegmentedControl.swift")
            return
        }
        #expect(!glassCase.contains(".strokeBorder("), "VoxtSegmentedControl .glass style must stay borderless")

        // 6. Real breathing margin between live transcript bottom and primary orb (incl. outer halo).
        guard let bodySlice = slice(from: "private var topReclaimKeyboardBody: some View", to: "private func topReclaimUpperZone(", in: kbText) else {
            Issue.record("topReclaimKeyboardBody missing from KeyboardView.swift")
            return
        }
        func extractCGFloat(pattern: String, in text: String) -> CGFloat? {
            guard let regex = try? NSRegularExpression(pattern: pattern),
                  let match = regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
                  let range = Range(match.range(at: 1), in: text),
                  let value = Double(text[range]) else { return nil }
            return CGFloat(value)
        }
        let upperHeight = extractCGFloat(pattern: #"topReclaimUpperZone\([^\n]*\)\s*\.frame\(height:\s*([0-9.]+)\)"#, in: bodySlice)
        let upperTop = extractCGFloat(pattern: #"topReclaimUpperZone\([^\n]*\)\s*\.frame\(height:\s*[0-9.]+\)\s*\.padding\(\.top,\s*([0-9.]+)\)"#, in: bodySlice)
        let orbTop = extractCGFloat(pattern: #"\.padding\(\.top,\s*([0-9.]+)\)\s*//"#, in: bodySlice.components(separatedBy: "topReclaimIdleOrb").last ?? "")
        if let upperHeight, let upperTop, let orbTop {
            #expect(upperHeight <= 60, "topReclaimUpperZone height must stay <= 60 pt (2 crisp lines + overflow fade zone), got \(upperHeight) pt")
            let gapToOrbCore = orbTop - (upperTop + upperHeight)
            #expect(gapToOrbCore >= 24, "Live transcript bottom must leave >= 24 pt clear margin to primary orb core (got \(gapToOrbCore) pt)")
        } else {
            Issue.record("Could not parse topReclaimUpperZone / orb top geometry in topReclaimKeyboardBody (upperHeight=\(String(describing: upperHeight)), upperTop=\(String(describing: upperTop)), orbTop=\(String(describing: orbTop)))")
        }
    }

    // MARK: - Invariant 5: Real SwiftUI layout, height/density budgets & visual PNG audit

    #if os(macOS)
    @MainActor
    private func makeModel() -> AppModel {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-screen-eval-\(UUID().uuidString)")
        let suite = "voxt.screen.eval.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            saveDelay: .zero,
            defaults: defaults,
            microphoneAllowed: { true }
        )
    }

    @MainActor
    private func measureView<V: View>(_ view: V, width: CGFloat, fixedHeight: CGFloat? = nil, dark: Bool, lang: String, exportTo path: URL? = nil) -> CGSize {
        let prev = UILanguage.current
        UILanguage.current = lang
        defer { UILanguage.current = prev }

        let scheme: ColorScheme = dark ? .dark : .light
        let wrapped = Group {
            if let fixedHeight {
                view.frame(width: width, height: fixedHeight)
            } else {
                view.frame(width: width)
            }
        }
        .voxtThemed()
        .environment(\.colorScheme, scheme)
        let hosting = NSHostingView(rootView: wrapped)
        let targetHeight = fixedHeight ?? 1600
        hosting.frame = NSRect(x: 0, y: 0, width: width, height: targetHeight)
        hosting.layoutSubtreeIfNeeded()
        let size = hosting.fittingSize
        if let path {
            let renderH = fixedHeight ?? max(min(size.height, 2200), 680)
            hosting.frame = NSRect(x: 0, y: 0, width: width, height: renderH)
            hosting.layoutSubtreeIfNeeded()
            if let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) {
                hosting.cacheDisplay(in: hosting.bounds, to: rep)
                if let png = rep.representation(using: .png, properties: [:]) {
                    try? png.write(to: path)
                }
            }
        }
        return size
    }

    @Test @MainActor func evalPrimaryScreensRenderCleanlyAndRespectDensityBudget() throws {
        let savedFactory = LocalEngines.factory
        defer { LocalEngines.factory = savedFactory }

        let exportDir: URL? = ProcessInfo.processInfo.environment["VOXT_RENDER_UI_AUDIT_DIR"]
            .flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0, isDirectory: true) }
        if let exportDir {
            try FileManager.default.createDirectory(at: exportDir, withIntermediateDirectories: true)
        }

        for localAvailable in [false, true] {
            if localAvailable {
                LocalEngines.factory = { _ in throw LocalEngineError.unavailable("stub") }
            } else {
                LocalEngines.factory = nil
            }
            let model = makeModel()
            for width in [CGFloat(375), CGFloat(390)] {
                for lang in ["en", "zh-Hans"] {
                    for dark in [false, true] {
                        let tag = "local\(localAvailable ? 1 : 0)-\(Int(width))-\(lang)-\(dark ? "dark" : "light")"
                        let aneModelsURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("local-ane-models-\(dark ? "dark" : "light").png")
                            : nil
                        let aneModelsSize = measureView(LocalANEModelsView(model: model), width: width, dark: dark, lang: lang, exportTo: aneModelsURL)
                        #expect(aneModelsSize.height > 100, "LocalANEModelsView empty (\(tag))")
                        #expect(aneModelsSize.width <= width + 1.0, "LocalANEModelsView horizontal overflow \(aneModelsSize.width) > \(width) (\(tag))")
                        #expect(aneModelsSize.height <= 920, "LocalANEModelsView too tall in default state: \(aneModelsSize.height)pt (\(tag))")

                        let aneDetailURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("local-ane-detail-\(dark ? "dark" : "light").png")
                            : nil
                        let aneDetailSize = measureView(LocalANEProviderDetailView(model: model), width: width, dark: dark, lang: lang, exportTo: aneDetailURL)
                        #expect(aneDetailSize.height > 100, "LocalANEProviderDetailView empty (\(tag))")
                        #expect(aneDetailSize.width <= width + 1.0, "LocalANEProviderDetailView overflow \(aneDetailSize.width) > \(width) (\(tag))")

                        let appleURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable && !dark)
                            ? exportDir?.appendingPathComponent("apple-speech-light.png")
                            : nil
                        let appleSize = measureView(AppleSpeechProviderDetailView(model: model), width: width, dark: dark, lang: lang, exportTo: appleURL)
                        #expect(appleSize.height > 40, "AppleSpeechProviderDetailView empty (\(tag))")
                        #expect(appleSize.height <= 450, "AppleSpeechProviderDetailView unexpectedly bloated: \(appleSize.height)pt (\(tag))")
                        #expect(appleSize.width <= width + 1.0, "AppleSpeechProviderDetailView overflow \(appleSize.width) > \(width) (\(tag))")

                        let speechURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("speech-picker-\(dark ? "dark" : "light").png")
                            : nil
                        let speechSize = measureView(ActiveSpeechPickerSheet(model: model), width: width, fixedHeight: 720, dark: dark, lang: lang, exportTo: speechURL)
                        #expect(speechSize.height > 100, "ActiveSpeechPickerSheet empty (\(tag))")
                        #expect(speechSize.width <= width + 1.0, "ActiveSpeechPickerSheet overflow (\(tag))")

                        let langURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("language-picker-\(dark ? "dark" : "light").png")
                            : nil
                        let langSize = measureView(ActiveLanguagePickerSheet(model: model), width: width, fixedHeight: 720, dark: dark, lang: lang, exportTo: langURL)
                        #expect(langSize.height > 100, "ActiveLanguagePickerSheet empty (\(tag))")
                        #expect(langSize.width <= width + 1.0, "ActiveLanguagePickerSheet overflow (\(tag))")

                        let hubURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("providers-hub-\(dark ? "dark" : "light").png")
                            : nil
                        let hubSize = measureView(ProvidersHubView(model: model), width: width, dark: dark, lang: lang, exportTo: hubURL)
                        #expect(hubSize.height > 100, "ProvidersHubView empty (\(tag))")
                        #expect(hubSize.width <= width + 1.0, "ProvidersHubView overflow \(hubSize.width) > \(width) (\(tag))")

                        // Fast pass for remaining primary screens at canonical width/locale.
                        if width == 390 && lang == "zh-Hans" && !dark {
                            let others: [(String, AnyView)] = [
                                ("SettingsView", AnyView(SettingsView(model: model))),
                                ("VoiceView", AnyView(VoiceView(model: model, session: model.session))),
                                ("HistoryView", AnyView(HistoryView(model: model))),
                                ("ConnectorsView", AnyView(ConnectorsView(model: model))),
                                ("OnboardingView", AnyView(OnboardingView(model: model, step: .welcome))),
                                ("DeveloperTelemetryView", AnyView(DeveloperTelemetryView(model: model))),
                            ]
                            for (name, view) in others {
                                let url = localAvailable && name == "VoiceView"
                                    ? exportDir?.appendingPathComponent("voice-light.png")
                                    : nil
                                let size = measureView(view, width: width, dark: dark, lang: lang, exportTo: url)
                                #expect(size.height > 100, "\(name) empty (\(tag))")
                                #expect(size.width <= width + 1.0, "\(name) overflow \(size.width) > \(width) (\(tag))")
                            }
                        }
                    }
                }
            }
        }
    }
    #endif

    @Test func evalVoiceHomeNeverRendersLocalDownloadCard() throws {
        let voiceText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("VoiceView.swift"), encoding: .utf8)
        #expect(!voiceText.contains("LocalSetupCard("), "VoiceView must never render LocalSetupCard")
        #expect(!voiceText.contains("model.voiceSetup"), "VoiceView must never branch on model.voiceSetup")
    }
}
