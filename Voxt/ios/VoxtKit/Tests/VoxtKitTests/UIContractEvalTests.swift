import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized)
struct UIContractEvalTests {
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

    // MARK: - 1. Single-model 2-tier / Dual-model 3-tier memory residency

    @Test func singleModelMemoryModesExcludeTogetherAndAvoidTwoModelCopy() {
        var single = AppSettings.Speech()
        single.engine = .local
        single.localCleanup = false
        #expect(!single.hasLocalCleanupActive)
        #expect(single.availableMemoryModes == [.onDemand, .turns])
        single.localMemory = .together
        #expect(single.memoryMode == .turns, "single-model mode must clamp stored .together to .turns (keep warm briefly)")
        #expect(!single.keepsBothModels)

        for mode in single.availableMemoryModes {
            let label = LocalModelStatus.name(mode, dualModel: false)
            #expect(!label.localizedCaseInsensitiveContains("both"))
            #expect(!label.contains("两个"))
        }

        var dual = AppSettings.Speech()
        dual.engine = .local
        dual.localCleanup = true
        #expect(dual.hasLocalCleanupActive)
        #expect(dual.availableMemoryModes == [.onDemand, .turns, .together])
        dual.localMemory = .together
        #expect(dual.keepsBothModels)
        dual.localMemory = .onDemand
        #expect(dual.memoryMode == .onDemand)
        #expect(dual.memoryMode.unloadsAfterUse)
        #expect(dual.memoryMode.takesTurns)
    }

    @Test func onDemandMemoryModeUnloadsImmediatelyOnTakeEnded() async throws {
        final class Counter: @unchecked Sendable {
            let lock = NSLock()
            var unloaded = 0
            func inc() { lock.withLock { unloaded += 1 } }
            var value: Int { lock.withLock { unloaded } }
        }
        let counter = Counter()
        let prevFactory = LocalEngines.factory
        let prevUnload = LocalEngines.unloadIdle
        defer {
            LocalEngines.factory = prevFactory
            LocalEngines.unloadIdle = prevUnload
        }
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        LocalEngines.unloadIdle = { _ in counter.inc(); return true }

        var s = AppSettings.Speech()
        s.engine = .local
        s.localMemory = .onDemand
        _ = try await LocalEngines.shared(s).value
        LocalEngines.takeEnded()
        for _ in 0..<40 where counter.value == 0 {
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(counter.value >= 1, ".onDemand must immediately unload local models on takeEnded()")
    }

    // MARK: - 2. zh-Hans forbidden word & decorative dot guard

    @Test func zhHansLocalizableContainsZeroForbiddenSlopWords() throws {
        let stringsURL = Self.uiSourcesURL().appendingPathComponent("Resources/zh-Hans.lproj/Localizable.strings")
        let content = try String(contentsOf: stringsURL, encoding: .utf8)
        let banned = ["遥测", "服务商", "•", "·"]
        var hits: [String] = []
        for (idx, line) in content.components(separatedBy: .newlines).enumerated() {
            guard let eq = line.range(of: "\" = \"") else { continue }
            let value = String(line[eq.upperBound...])
            for token in banned where value.contains(token) {
                hits.append("L\(idx + 1) [\(token)]: \(line)")
            }
        }
        #expect(hits.isEmpty, "Forbidden zh-Hans copy found:\n\(hits.joined(separator: "\n"))")
    }

    // MARK: - 3. Performance & Diagnostics view (4 pills + single empty state)

    @Test func developerTelemetryViewUsesFourNonClippedWindowsAndSingleEmptyState() throws {
        #expect(DeveloperTelemetryView.displayWindows == [.hour1, .hour24, .day3, .day7])
        let source = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("DeveloperTelemetryView.swift"), encoding: .utf8)
        #expect(source.contains("if data.totalRuns == 0"), "Must render single unified empty state when totalRuns == 0")
        #expect(source.contains("L(\"Performance & diagnostics\")"))
        #expect(!source.contains("ScrollView(.horizontal"))
    }

    // MARK: - 4. OrganizationMDMView hides admin actions on personal devices

    @Test func organizationViewHidesAdminActionsByDefaultOnPersonalDevices() throws {
        let source = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("OrganizationMDMView.swift"), encoding: .utf8)
        #expect(source.contains("DisclosureGroup(isExpanded: $showTeamDeployment)"))
        #expect(source.contains("@State private var showTeamDeployment = false"))
        #expect(source.contains("if !model.activeManagedPolicy.isManaged"))
    }

    // MARK: - 5. ModelPickerSheet trailing Done & resolved default

    @Test func modelPickerSheetUsesTrailingConfirmationDoneAndShowsResolvedDefault() throws {
        let source = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(!source.contains("ToolbarItem(placement: .cancellationAction)"), "Done button should use trailing .confirmationAction per HIG")
        #expect(source.contains("ToolbarItem(placement: .confirmationAction)"))
        #expect(source.contains("Currently using: %@"))
    }

    // MARK: - 6. LocalANEModelsView separates ASR and LLM sections

    @Test func localANEModelsViewSplitsSpeechAndLanguageSections() throws {
        let source = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(source.contains("VoxtSectionHeader(L(\"Speech recognition (ASR)\"))"))
        #expect(source.contains("VoxtSectionHeader(L(\"Language cleanup (LLM)\"))"))
        #expect(source.contains("memoryStrategySection"))
    }

    @Test func backgroundStandbyTimeoutAndLocalANEExperimentalFraming() throws {
        let kbSettings = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("KeyboardViews.swift"), encoding: .utf8)
        let activeBlock = kbSettings.range(of: "if !inKeyboardMicActive")
        let pickerIdx = kbSettings.range(of: "keyboard.idleTimeout")
        #expect(activeBlock != nil && pickerIdx != nil && activeBlock!.lowerBound < pickerIdx!.lowerBound, "idle timeout picker must be scoped inside !inKeyboardMicActive")
        #expect(kbSettings.contains("BackgroundMicIdleTimeout.afterEachUse"))
        #expect(kbSettings.contains("BackgroundMicIdleTimeout.fiveMinutes"))
        #expect(kbSettings.contains("BackgroundMicIdleTimeout.thirtyMinutes"))
        #expect(!kbSettings.contains("L(\"Never\")"), "must never expose an infinite mic hold option")

        let settings = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        #expect(settings.contains("VoxtBadge(L(\"Experimental\"))"))
        #expect(settings.contains("Offline privacy and local testing"))

        let kbViewURL = Self.uiSourcesURL()
            .deletingLastPathComponent()
            .appendingPathComponent("VoxtKeyboard/KeyboardView.swift")
        let kbView = try String(contentsOf: kbViewURL, encoding: .utf8)
        #expect(kbView.contains("model.idleTimeoutMinutes"))
        #expect(kbView.contains("Mic closes after each take. Tap to open Voxt"))
        #expect(kbView.contains("Mic closes after %d min idle. Tap to open Voxt"))
    }

    @Test func genericConnectorsSurfacingAndBugsFixedAcrossDailyViews() throws {
        let ui = Self.uiSourcesURL()
        let history = try String(contentsOf: ui.appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        let sendSheet = try String(contentsOf: ui.appendingPathComponent("SendToConnectorSheet.swift"), encoding: .utf8)
        let connectors = try String(contentsOf: ui.appendingPathComponent("ConnectorsView.swift"), encoding: .utf8)
        let voice = try String(contentsOf: ui.appendingPathComponent("VoiceView.swift"), encoding: .utf8)

        #expect(history.contains("mergedSentReceipts"), "HistoryDetail must merge entry and linked artifact receipts")
        #expect(history.contains(".swipeActions(edge: .leading"), "History rows must offer leading swipe send for connected apps")
        #expect(sendSheet.contains("connectedApps.first?.contentScope"), "SendToConnectorSheet must honor configured connector contentScope")
        #expect(connectors.contains("if model.settings.developer.enabled"), "Connector tool count must stay hidden outside developer mode")
        #expect(connectors.contains("current.voxtKind == .notion"), "ConnectorDestinationPickerSheet must auto-load Notion pages on open")
        #expect(voice.contains("primaryConnectorButtonLabel"), "VoiceView must label single connected app on send buttons")
    }

    @Test func siriControlWidgetTogglesAndClaimsTenthShortcutWithoutBreakingInvariants() throws {
        let iosRoot = Self.uiSourcesURL()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let liveIntents = try String(contentsOf: iosRoot.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let controlWidget = try String(contentsOf: iosRoot.appendingPathComponent("App/LiveActivity/VoxtRecordControlWidget.swift"), encoding: .utf8)
        let appIntents = try String(contentsOf: iosRoot.appendingPathComponent("App/Sources/VoxtAppIntents.swift"), encoding: .utf8)
        let voxtApp = try String(contentsOf: iosRoot.appendingPathComponent("App/Sources/VoxtApp.swift"), encoding: .utf8)

        #expect(liveIntents.contains("var toggleIfRecording: Bool"))
        #expect(controlWidget.contains("StartVoxtRecordingIntent(toggleIfRecording: true)"))
        #expect(appIntents.contains("struct PauseResumeVoxtRecordingIntent: AppIntent, AudioRecordingIntent, LiveActivityIntent"))
        #expect(!appIntents.contains("dialog: IntentDialog(\"Voxt status:"))
        #expect(appIntents.contains("intent: SendRecordingToVoxtConnectorIntent()"))
        #expect(voxtApp.contains("VoxtAppShortcutsProvider.updateAppShortcutParameters()"))
    }

    @Test func historyPerformanceCardUsesPureMonochromeRowsAndShowsLLMModel() throws {
        let history = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        let cardStart = try #require(history.range(of: "private struct HistoryPerformanceCard: View"))
        let cardSlice = history[cardStart.lowerBound..<history.index(cardStart.lowerBound, offsetBy: min(400, history.distance(from: cardStart.lowerBound, to: history.endIndex)))]
        #expect(cardSlice.contains("PerformanceStageBreakdownCard("))

        let unified = try String(contentsOf: Self.uiSourcesURL().appendingPathComponent("PerformanceStageBreakdownCard.swift"), encoding: .utf8)
        #expect(unified.contains("metrics.llmModel"))
        #expect(unified.contains("stageRow("))
        #expect(!unified.contains("Circle()"))
        #expect(!unified.contains("Color.blue"))
        #expect(!unified.contains("Color.teal"))
        #expect(!unified.contains("Color.orange"))
        #expect(!unified.contains("Color.amber"))
        #expect(!unified.contains("Text(verbatim: path)"))
        #expect(unified.contains("localizedPathLabel("))
        #expect(unified.contains("label: \"DSP\""))
        #expect(unified.contains("emptyText: L(\"Off\")"))

        let statusBarURL = Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtDesign/Components/VoxtStatusBar.swift")
        let statusBar = try String(contentsOf: statusBarURL, encoding: .utf8)
        let noticeStart = try #require(statusBar.range(of: "private var messageText: some View"))
        let noticeSlice = statusBar[noticeStart.lowerBound..<statusBar.index(noticeStart.lowerBound, offsetBy: min(500, statusBar.distance(from: noticeStart.lowerBound, to: statusBar.endIndex)))]
        #expect(noticeSlice.contains(".lineLimit(nil)"))
        #expect(noticeSlice.contains(".textSelection(.enabled)"))
    }

    @Test func zeroDefaultUIContractsForPickerRegionOnboardingAndVoice() throws {
        let uiDir = Self.uiSourcesURL()

        let picker = try String(contentsOf: uiDir.appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(!picker.contains("max(visibleModels.count, 1)"))
        #expect(!picker.contains("remoteSpeechRow(account: account, slotID: slotID, modelID: \"\")"))
        #expect(!picker.contains("remoteLanguageRow(account: account, slotID: slotID, modelID: \"\")"))
        #expect(!picker.contains("model.speechPreset?.defaultModel"))
        #expect(!picker.contains("model.preset?.defaultModel"))
        #expect(picker.contains("var headerNotice: String? = nil"))

        let providers = try String(contentsOf: uiDir.appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)
        #expect(!providers.contains("AIProviderRegion.defaultRegion()"))
        #expect(!providers.contains("private var selectedRegion: AIProviderRegion = .defaultRegion()"))
        #expect(providers.contains("private var selectedRegion: AIProviderRegion? = nil"))
        #expect(!providers.contains("Suggested"))

        let onboarding = try String(contentsOf: uiDir.appendingPathComponent("OnboardingView.swift"), encoding: .utf8)
        #expect(!onboarding.contains("selectedPreset?.defaultModel"))
        #expect(onboarding.contains("L(\"Select provider\")"))
        #expect(onboarding.contains("L(\"Select a provider first\")"))

        let root = try String(contentsOf: uiDir.appendingPathComponent("RootView.swift"), encoding: .utf8)
        #expect(root.contains("headerNotice:"))

        let voice = try String(contentsOf: uiDir.appendingPathComponent("VoiceView.swift"), encoding: .utf8)
        #expect(voice.contains("speechUnconfigured"))
        #expect(voice.contains("languageUnconfigured"))
    }

    @Test func modelDiscoveryTransparencyAndDoubleConfirmContracts() throws {
        let uiDir = Self.uiSourcesURL()

        let providers = try String(contentsOf: uiDir.appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)
        #expect(providers.contains("discoverySummaryMessage("))
        #expect(!providers.contains("L(\"Found %d models\","))
        #expect(providers.contains("totalVisibleCatalogModelCount("))

        let picker = try String(contentsOf: uiDir.appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        #expect(!picker.contains("max(enabledInCatalog"))
        #expect(picker.contains("unclassifiedEntries"))
        #expect(picker.contains("Other models from provider (%d)"))
        #expect(picker.contains("Enable uncategorized model?"))
        #expect(picker.contains("Enable anyway"))
        #expect(picker.contains("Enable it only if you know what it does."))
        #expect(!picker.contains("provider's discretion"))
    }

    @Test func historyAndDeveloperTelemetryShareUnifiedBreakdownCardAndCanonicalExportJump() throws {
        let uiDir = Self.uiSourcesURL()
        let history = try String(contentsOf: uiDir.appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        let telemetry = try String(contentsOf: uiDir.appendingPathComponent("DeveloperTelemetryView.swift"), encoding: .utf8)
        let card = try String(contentsOf: uiDir.appendingPathComponent("PerformanceStageBreakdownCard.swift"), encoding: .utf8)

        #expect(history.contains("PerformanceStageBreakdownCard("))
        #expect(telemetry.contains("PerformanceStageBreakdownCard("))
        #expect(telemetry.contains("performance.stat.p50"))
        #expect(telemetry.contains("performance.stat.p95"))
        #expect(telemetry.contains("performance.openExportSettings"))
        #expect(!telemetry.contains("performance.stat.scrubber"))
        #expect(!telemetry.contains("ScrollView(.horizontal"))
        #expect(!telemetry.contains("exportDiagnosticBundle("))
        #expect(card.contains("PerformanceStageBreakdown"))
        #expect(!card.contains("·"))
        #expect(!card.contains("•"))
        #expect(!card.contains("—"))
    }

    @Test func transparentOffStateCaptionOnDeviceWarningAndRetryRedirectContracts() throws {
        let uiDir = Self.uiSourcesURL()
        let kbView = try String(contentsOf: uiDir.deletingLastPathComponent().appendingPathComponent("VoxtKeyboard/KeyboardView.swift"), encoding: .utf8)
        let picker = try String(contentsOf: uiDir.appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        let history = try String(contentsOf: uiDir.appendingPathComponent("HistoryView.swift"), encoding: .utf8)
        let appModel = try String(contentsOf: uiDir.appendingPathComponent("AppModel.swift"), encoding: .utf8)

        #expect(kbView.contains("model.closedByIdleTimeout"))
        #expect(kbView.contains("model.inKeyboardMicPausedForLocalSpeech"))
        #expect(kbView.contains("On-device speech runs in Voxt. Tap to open"))
        #expect(kbView.contains("Tap to open Voxt to start voice"))

        #expect(picker.contains("pendingLocalPauseConfirm"))
        #expect(picker.contains("Use on-device speech in Voxt app?"))
        #expect(picker.contains("Runs in Voxt app instead of inside the keyboard"))

        #expect(appModel.contains("func retry(_ take: Take) async -> HistoryEntry?"))
        #expect(history.contains("let created = await model.retry(take)"))
        #expect(history.contains("model.pendingHistoryDeepLink = .recording(created.id)"))
    }

    @Test func voiceViewShowsAlwaysVisibleModeSwitcherAndInModeClear() throws {
        let uiDir = Self.uiSourcesURL()
        let voice = try String(contentsOf: uiDir.appendingPathComponent("VoiceView.swift"), encoding: .utf8)

        #expect(voice.contains("VoxtSegmentedControl("))
        #expect(voice.contains("\"voice.feature.transcribe\""))
        #expect(voice.contains("\"voice.feature.translate\""))
        #expect(voice.contains("\"voice.feature.rewrite\""))
        #expect(voice.contains("isEnabled: !session.isBusy"))
        #expect(!voice.contains("moreToolbarMenu"))
        #expect(!voice.contains("\"voice.more\""))
        #expect(!voice.contains("resetToTranscribe()"))
        #expect(voice.contains("session.switchFeature(to:"))
        #expect(voice.contains("session.clearCurrentMode()"))
        #expect(voice.contains("session.$resultFeature"))
        #expect(voice.contains("session.showsResultForCurrentFeature"))
        #expect(voice.contains("session.activeFailureForCurrentFeature"))
    }

    @Test func keyboardRecoverySinglePreviewPillAndUnifiedRetryContracts() throws {
        let kbDir = Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtKeyboard")
        let kbView = try String(contentsOf: kbDir.appendingPathComponent("KeyboardView.swift"), encoding: .utf8)
        let kbModel = try String(contentsOf: kbDir.appendingPathComponent("KeyboardModel.swift"), encoding: .utf8)

        #expect(kbView.contains("\"keyboard.recovery.insert\""))
        #expect(kbView.contains("\"keyboard.recovery.dismiss\""))
        #expect(kbView.contains(".lineLimit(1)"))
        #expect(kbView.contains(".truncationMode(.tail)"))
        #expect(kbView.contains("compactRecoveryPreview("))
        #expect(!kbView.contains("K(\"Copy\")"))

        #expect(kbModel.contains("peekPendingInKeyboardResult"))
        #expect(kbModel.contains("peekRetryableInKeyboardTake"))
    }

    @Test func speechTransportAdvancedPickerAndKeyboardOptionAContracts() throws {
        let uiDir = Self.uiSourcesURL()
        let kbDir = uiDir.deletingLastPathComponent().appendingPathComponent("VoxtKeyboard")

        let providers = try String(contentsOf: uiDir.appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)
        #expect(providers.contains("\"provider.detail.speechTransportMode\""))
        #expect(providers.contains("\"provider.detail.advanced\""))
        #expect(providers.contains("\"Change recognition mode?\""))
        #expect(providers.contains("\"Automatic (%@)\""))
        #expect(providers.contains("speechTransportExplanation"))
        #expect(!providers.contains("model.settings.developer.enabled, supportedSpeechTransports"))
        #expect(providers.contains(".pickerStyle(.menu)"))
        #expect(providers.contains("ContinuousClock.now"))

        let kbView = try String(contentsOf: kbDir.appendingPathComponent("KeyboardView.swift"), encoding: .utf8)
        #expect(kbView.contains("model.$rawSpeech"))
        #expect(kbView.contains("K(\"Polishing…\")"))
        #expect(kbView.contains("\"keyboard.processing.streamPreview\""))
        #expect(kbView.contains("if model.showSlowPolishSkip && model.canUseRawNow"))
    }

    @Test func processingCapsuleIsInertAntiCancelContract() throws {
        let kbDir = Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtKeyboard")
        let kbView = try String(contentsOf: kbDir.appendingPathComponent("KeyboardView.swift"), encoding: .utf8)
        let start = try #require(kbView.range(of: "private func processingCapsule(")?.lowerBound)
        let end = try #require(kbView.range(of: "private var offStage", range: start..<kbView.endIndex)?.lowerBound)
        let capsuleBody = String(kbView[start..<end])
        #expect(!capsuleBody.contains("model.cancelProcessing()"))
        #expect(!kbView.contains("Text(K(\"Tap to cancel\"))"))
        #expect(kbView.contains("processingCancelButton"))
    }
}
