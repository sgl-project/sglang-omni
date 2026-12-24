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

    // MARK: - Invariant 1: Single-owner On-device screen (no stacked rival panels or footer walls)

    @Test func evalOnDeviceModelsViewHasSingleOwnerAndCompactFooter() throws {
        let settingsText = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        guard let startRange = settingsText.range(of: "struct OnDeviceModelsView: View") else {
            Issue.record("OnDeviceModelsView missing from SettingsView.swift")
            return
        }
        let tail = String(settingsText[startRange.lowerBound...])
        let bodyChunk: String
        if let endRange = tail.range(of: "\nstruct ", range: tail.index(after: tail.startIndex)..<tail.endIndex) {
            bodyChunk = String(tail[..<endRange.lowerBound])
        } else if let endRange = tail.range(of: "\nprivate struct ", range: tail.index(after: tail.startIndex)..<tail.endIndex) {
            bodyChunk = String(tail[..<endRange.lowerBound])
        } else {
            bodyChunk = tail
        }

        // Must never stack two competing model-management sections on one screen.
        let hasLegacyLocalSection = bodyChunk.contains("LocalModelsSection(")
        let hasLegacyANESection = bodyChunk.contains("Qwen3ASRANESettingsSection(")
        #expect(
            !(hasLegacyLocalSection && hasLegacyANESection),
            "OnDeviceModelsView stacks competing LocalModelsSection and Qwen3ASRANESettingsSection on the same screen"
        )

        // Primary On-device screen must never embed a ForEach capsule/spec wall in a Form footer.
        #expect(!bodyChunk.contains("LocalFactsText("), "OnDeviceModelsView must not render LocalFactsText walls")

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
            "DiagnosticsSettings.swift",
            "DiagnosticsViews.swift",
            "OpenSourceLicensesView.swift",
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
        for url in Self.swiftFiles(under: Self.uiSourcesURL()) {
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
        let roots = [Self.uiSourcesURL(), Self.designSourcesURL()]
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
                        let onDeviceURL: URL? = (width == 390 && lang == "zh-Hans" && localAvailable)
                            ? exportDir?.appendingPathComponent("on-device-\(dark ? "dark" : "light").png")
                            : nil
                        let onDeviceSize = measureView(OnDeviceModelsView(model: model), width: width, dark: dark, lang: lang, exportTo: onDeviceURL)
                        #expect(onDeviceSize.height > 100, "OnDeviceModelsView empty (\(tag))")
                        #expect(onDeviceSize.width <= width + 1.0, "OnDeviceModelsView horizontal overflow \(onDeviceSize.width) > \(width) (\(tag))")
                        #expect(onDeviceSize.height <= 920, "OnDeviceModelsView too tall in default state: \(onDeviceSize.height)pt (\(tag))")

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

                        // Fast pass for remaining primary screens at canonical width/locale.
                        if width == 390 && lang == "zh-Hans" && !dark {
                            let others: [(String, AnyView)] = [
                                ("SettingsView", AnyView(SettingsView(model: model))),
                                ("ProvidersHubView", AnyView(ProvidersHubView(model: model))),
                                ("VoiceView", AnyView(VoiceView(model: model, session: model.session))),
                                ("HistoryView", AnyView(HistoryView(model: model))),
                                ("ConnectorsView", AnyView(ConnectorsView(model: model))),
                                ("OnboardingView", AnyView(OnboardingView(model: model, step: .welcome))),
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
}
