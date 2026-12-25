import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

/// Permanent regression guards for the Build 122 forensic audit fixes shipped in Build 123.
@Suite struct Build123AuditRegressionTests {
    private static var iosRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../..")
            .standardized
    }

    private func read(_ relativePath: String) throws -> String {
        let url = Self.iosRoot.appendingPathComponent(relativePath)
        return try String(contentsOf: url, encoding: .utf8)
    }

    @Test func liveActivityExtensionDeclaresPlistKeyAndStrictMainAppGuard() throws {
        let plist = try read("App/Support/LiveActivity-Info.plist")
        #expect(plist.contains("VoxtAppGroup"))
        #expect(plist.contains("$(VOXT_APP_GROUP)"))

        let project = try read("App/project.yml")
        #expect(project.contains("VOXT_MAIN_APP"))

        let intents = try read("App/LiveActivity/VoxtLiveActivityIntents.swift")
        #expect(intents.contains("#if VOXT_MAIN_APP"))
        #expect(intents.contains("#if !VOXT_MAIN_APP"))
        #expect(intents.contains("static var isDiscoverable: Bool = false"))
        #expect(!intents.contains("dialog: \"Recording with Voxt.\""))
    }

    @Test func onboardingTryItStepAdvancesToSystemAccess() throws {
        let onboarding = try read("VoxtKit/Sources/VoxtUI/OnboardingView.swift")
        #expect(onboarding.contains("button: card == .done ? L(\"Continue\") : nil"))
        #expect(onboarding.contains("model.advanceOnboarding()"))
    }

    @Test func settingsSearchMatchesTrademarksAndAcknowledgements() throws {
        let settings = try read("VoxtKit/Sources/VoxtUI/SettingsView.swift")
        for token in ["acknowledgements", "trademark", "brand", "logo", "协议", "致谢", "商标", "品牌", "版权"] {
            #expect(settings.contains("\"\(token)\""), "SettingsView showAboutSection missing keyword: \(token)")
        }

        let licenses = try read("VoxtKit/Sources/VoxtUI/OpenSourceLicensesView.swift")
        #expect(licenses.contains("trademarkKeywords"))
        #expect(licenses.contains(".searchable(text: $search"))
        #expect(licenses.contains("init(initialQuery: String = \"\")"))
    }

    @Test func modelPickerHandlesOffSelectionLocalBadgeAndDeduplicatedSectionID() throws {
        let picker = try read("VoxtKit/Sources/VoxtUI/ModelPickerSheet.swift")
        #expect(picker.contains("private var isOffSelected: Bool"))
        #expect(picker.contains("VoxtIconBadge(\"cpu\", size: 22, cornerRadius: 5, bordered: true)"))
        #expect(picker.contains("item.title.lowercased().contains(query)"))
        let appleOccurrences = picker.components(separatedBy: "private static let appleSpeechSectionID").count - 1
        let aneOccurrences = picker.components(separatedBy: "private static let localANESectionID").count - 1
        let legacyOccurrences = picker.components(separatedBy: "private static let onDeviceSectionID").count - 1
        #expect(appleOccurrences == 1, "Expected exactly 1 appleSpeechSectionID declaration, found \(appleOccurrences)")
        #expect(aneOccurrences == 1, "Expected exactly 1 localANESectionID declaration, found \(aneOccurrences)")
        #expect(legacyOccurrences == 0, "Expected 0 legacy onDeviceSectionID declarations, found \(legacyOccurrences)")
    }

    @Test func providersHubPassesBundledIDAndPreservesCodexTargetID() throws {
        let hub = try read("VoxtKit/Sources/VoxtUI/ProvidersHubView.swift")
        #expect(hub.contains("bundledID: resolvedProviderID == \"custom\" ? nil : resolvedProviderID"))
        #expect(hub.contains("model.codexKeychainItem(for: account.id).isEmpty"))
        #expect(hub.contains("activeAccountID = targetID ?? model.configuredCodexAccounts.last"))
        #expect(hub.contains("CoreError.cancelled"))

        let connectorsModel = try read("VoxtKit/Sources/VoxtUI/AppModel+Connectors.swift")
        #expect(connectorsModel.contains("needsReconnect.insert(id)"))
        #expect(connectorsModel.contains("takeaways: existingMeeting?.takeaways ?? []"))
        #expect(connectorsModel.contains("takeaways: artifact.summary.takeaways"))
        #expect(connectorsModel.contains("updatedMeeting.upsertReceipt(receipt)"))
        #expect(connectorsModel.contains("updatedArtifact.summary.upsertReceipt(receipt)"))
    }

    @Test func historyDetailRegeneratesCombinedArtifactsAndConfirmsDeletion() throws {
        let history = try read("VoxtKit/Sources/VoxtUI/HistoryView.swift")
        #expect(history.contains("model.regenerateArtifact(art, options: options)"))
        #expect(history.contains(".confirmationDialog("))
        #expect(history.contains("L(\"Delete this summary?\")"))
        #expect(history.contains("cameFromSummaryID: UUID?"))
        #expect(history.contains("summary.detail.sourcesAnchor"))
        #expect(history.contains("summaryError: String?"))
        #expect(history.contains("recordingError: String?"))
        #expect(!history.contains("formatBatchSummary"))
        #expect(history.contains("consumePendingCombinedArtifact()"))
        #expect(history.contains("history.batch.more"))
        #expect(!history.contains("history.selection.more"))

        let meetingViews = try read("VoxtKit/Sources/VoxtUI/MeetingViews.swift")
        #expect(meetingViews.contains("followUpTaskID == token"))
        #expect(meetingViews.contains("@FocusState private var isFollowUpFocused"))
        #expect(meetingViews.contains("axis: .vertical"))
    }

    @Test func resultCardObservesSessionStateOutsideConditionalAndUsesCleanDock() throws {
        let voice = try read("VoxtKit/Sources/VoxtUI/VoiceView.swift")
        let onChangeIdx = try #require(voice.range(of: ".onChange(of: session.state)")?.lowerBound)
        let groupIdx = try #require(voice.range(of: "Group {\n            if session.state == .done")?.lowerBound)
        #expect(groupIdx < onChangeIdx)
        #expect(!voice.contains("primaryOutputActions"))
        #expect(!voice.contains("handoffActions"))
    }

    @Test func connectorsGateManualPasteOnOAuthAndDisableButtonsWhileBusy() throws {
        let connectors = try read("VoxtKit/Sources/VoxtUI/ConnectorsView.swift")
        #expect(connectors.contains("if current.authMode == .oauth {\n                            Button {"))
        #expect(connectors.contains("VoxtIconBadge(\"plus\", size: 32, cornerRadius: 8, bordered: true)"))

        let sendSheet = try read("VoxtKit/Sources/VoxtUI/SendToConnectorSheet.swift")
        #expect(sendSheet.contains(".disabled(sendingID != nil || connectingID != nil)"))

        let favicon = try read("VoxtKit/Sources/VoxtUI/Support/AppFaviconView.swift")
        #expect(favicon.contains("shared.memory.object(forKey: cacheKey)"))
        #expect(favicon.contains(".scaledToFill()"))
    }
}
