import Foundation
import KotoSessionKit
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct SystemIntentsEvalTests {
    private final class IntentFakeCore: CoreService, @unchecked Sendable {
        private let lock = NSLock()
        var summaryRequests: [MeetingSummaryRequest] = []
        var followUpRequests: [MeetingFollowUpRequest] = []

        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            ProcessResult(text: request.text, latencyMillis: 5)
        }

        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "ok", latencyMillis: 5)
        }

        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func presets() async throws -> [Preset] {
            [
                Preset(
                    id: "openai",
                    name: "OpenAI",
                    baseURL: "https://api.openai.com/v1",
                    signIn: false,
                    models: ["gpt-5.4"],
                    defaultModel: "gpt-5.4"
                )
            ]
        }

        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }

        func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
            lock.withLock { summaryRequests.append(request) }
            return MeetingSummaryStartResult(jobID: "intent-job-1")
        }

        func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
            MeetingSummaryPollResult(
                seq: 1,
                done: true,
                result: MeetingSummaryResult(
                    title: "Weekly Product Sync",
                    body: "Shipped Build 121 vocal intents and control widget.",
                    takeaways: ["Keep Voxt as an audio OS and protocol layer"],
                    todos: ["Validate Action Button recording on device"],
                    latencyMillis: 18
                )
            )
        }

        func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
            MeetingSummaryCancelResult(cancelled: true)
        }

        func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
            lock.withLock { followUpRequests.append(request) }
            return MeetingFollowUpResult(
                answer: "Grounded answer: \(request.question)",
                model: request.provider.model ?? "gpt-5.4",
                latencyMillis: 11
            )
        }
    }

    @MainActor
    private func makeIsolatedModel(core: CoreService = IntentFakeCore()) -> (AppModel, FakeRecorder, URL, String) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-intents-eval-\(UUID().uuidString)")
        let suiteName = "voxt.intents.eval.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        let recorder = FakeRecorder()
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "sk-test-intent",
            KeyAccount.speech("openai"): "sk-test-intent-speech",
        ])
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: recorder,
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        model.settings.languageModel = AppSettings.LanguageModel(preset: "openai", model: "gpt-5.4")
        model.settings.speech.engine = .remote
        model.settings.speech.preset = "openai"
        VoxtSystemIntentBridge.shared.register(model)
        return (model, recorder, dir, suiteName)
    }

    @MainActor
    private func tearDown(_ dir: URL, suiteName: String, model: AppModel? = nil) {
        model?.session.cancel()
        VoxtSystemIntentBridge.shared.resetForTesting()
        UserDefaults(suiteName: suiteName)?.removePersistentDomain(forName: suiteName)
        try? FileManager.default.removeItem(at: dir)
    }

    @Test @MainActor func latestTranscriptFallsBackToSpeechAndExposesMetadata() throws {
        let (model, _, dir, suite) = makeIsolatedModel()
        defer { tearDown(dir, suiteName: suite) }

        #expect(VoxtSystemIntentBridge.shared.latestTranscript() == nil)

        let older = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_000),
            feature: .transcribe,
            speech: "older speech",
            result: "Older result",
            title: "Older",
            seconds: 12
        )
        let newerSpeechOnly = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_120),
            feature: .transcribe,
            speech: "Raw speech fallback",
            result: "   ",
            title: "Morning Memo",
            seconds: 42
        )
        _ = try model.historyStore.addAll([older, newerSpeechOnly])

        let latest = try #require(VoxtSystemIntentBridge.shared.latestTranscript())
        #expect(latest.id == newerSpeechOnly.id)
        #expect(latest.title == "Morning Memo")
        #expect(latest.text == "Raw speech fallback")
        #expect(latest.seconds == 42)
    }

    @Test @MainActor func recordingQueriesAndSearchHitSQLiteHistory() throws {
        let (model, _, dir, suite) = makeIsolatedModel()
        defer { tearDown(dir, suiteName: suite) }

        let alpha = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_010),
            feature: .transcribe,
            speech: "raw alpha",
            result: "Discuss launch readiness and TestFlight",
            title: "Launch Prep",
            seconds: 30
        )
        let beta = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_000_020),
            feature: .transcribe,
            speech: "raw beta",
            result: "Grocery list apples and coffee",
            title: "Errands",
            seconds: 10
        )
        _ = try model.historyStore.addAll([alpha, beta])

        let recent = VoxtSystemIntentBridge.shared.recentRecordings(limit: 10)
        #expect(recent.map(\.id) == [beta.id, alpha.id])

        let byID = VoxtSystemIntentBridge.shared.recordings(ids: [alpha.id])
        #expect(byID.map(\.id) == [alpha.id])
        #expect(byID.first?.text == "Discuss launch readiness and TestFlight")

        let hits = VoxtSystemIntentBridge.shared.searchRecordings(query: "TestFlight", limit: 10)
        #expect(hits.map(\.id) == [alpha.id])
    }

    @Test @MainActor func summaryQueriesSearchAndMarkdownFormatting() throws {
        let (model, _, dir, suite) = makeIsolatedModel()
        defer { tearDown(dir, suiteName: suite) }

        let s1 = HistoryArtifact(
            kind: .summary,
            createdAt: Date(timeIntervalSince1970: 1_700_001_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_001_000),
            sourceRecordingIDs: [],
            seconds: 180,
            summary: KotoMeetingSummary(
                title: "Architecture Review",
                body: "Agreed to keep Voxt orthogonal to coding harnesses.",
                takeaways: ["Expose MCP and AppIntents", "Avoid embedding bash sandboxes"],
                todos: ["Ship Build 121 to Me group"]
            )
        )
        let s2 = HistoryArtifact(
            kind: .summary,
            createdAt: Date(timeIntervalSince1970: 1_700_002_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_002_000),
            sourceRecordingIDs: [],
            seconds: 90,
            summary: KotoMeetingSummary(
                title: "Design Check-In",
                body: "Reviewed offline brand icons and collapsible providers.",
                takeaways: ["Zero middle dots in UI"],
                todos: ["Verify dark mode contrast"]
            )
        )
        try model.historyStore.saveArtifact(s1)
        try model.historyStore.saveArtifact(s2)

        let latest = try #require(VoxtSystemIntentBridge.shared.latestSummary())
        #expect(latest.id == s2.id)

        let recent = VoxtSystemIntentBridge.shared.recentSummaries(limit: 10)
        #expect(recent.map(\.id) == [s2.id, s1.id])

        let fetched = VoxtSystemIntentBridge.shared.summaries(ids: [s1.id])
        #expect(fetched.count == 1)
        let md = fetched[0].formattedMarkdown
        #expect(md.contains("# Architecture Review"))
        #expect(md.contains("Agreed to keep Voxt orthogonal to coding harnesses."))
        #expect(md.contains("- Expose MCP and AppIntents"))
        #expect(md.contains("- [ ] Ship Build 121 to Me group"))
        #expect(!md.contains("·"))

        let hits = VoxtSystemIntentBridge.shared.searchSummaries(query: "harnesses", limit: 10)
        #expect(hits.map(\.id) == [s1.id])
    }

    @Test @MainActor func summarizeLatestRecordingAndAskSummaryUseAppModel() async throws {
        let core = IntentFakeCore()
        let (model, _, dir, suite) = makeIsolatedModel(core: core)
        defer { tearDown(dir, suiteName: suite) }

        await #expect(throws: VoxtSystemIntentBridge.BridgeError.noRecordings) {
            _ = try await VoxtSystemIntentBridge.shared.summarizeLatestRecording()
        }
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.emptyQuestion) {
            _ = try await VoxtSystemIntentBridge.shared.askSummary(id: nil, question: "   ")
        }
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.noSummaries) {
            _ = try await VoxtSystemIntentBridge.shared.askSummary(id: nil, question: "What changed?")
        }

        let entry = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_003_000),
            feature: .transcribe,
            speech: "Shipped Build 121 vocal intents and control widget.",
            result: "Shipped Build 121 vocal intents and control widget.",
            title: "Standup",
            seconds: 95
        )
        _ = try model.historyStore.add(entry)

        let summary = try await VoxtSystemIntentBridge.shared.summarizeLatestRecording()
        #expect(summary.title == "Weekly Product Sync")
        #expect(core.summaryRequests.count == 1)
        #expect(VoxtSystemIntentBridge.shared.latestSummary()?.id == summary.id)

        let answer = try await VoxtSystemIntentBridge.shared.askSummary(id: summary.id, question: "What should we validate?")
        #expect(answer == "Grounded answer: What should we validate?")
        #expect(core.followUpRequests.count == 1)

        let missingID = UUID()
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.summaryNotFound(missingID)) {
            _ = try await VoxtSystemIntentBridge.shared.askSummary(id: missingID, question: "Still there?")
        }
    }

    @Test @MainActor func startAndStopRecordingDriveSessionCleanly() async throws {
        let (model, recorder, dir, suite) = makeIsolatedModel()
        defer { tearDown(dir, suiteName: suite, model: model) }

        #expect(VoxtSystemIntentBridge.shared.stopRecording() == false)

        let started = try await VoxtSystemIntentBridge.shared.startRecording()
        #expect(started == true)
        #expect(recorder.started == 1)
        #expect(model.session.state == .recording)

        let startedAgain = try await VoxtSystemIntentBridge.shared.startRecording()
        #expect(startedAgain == true)
        #expect(recorder.started == 1)

        let stopped = VoxtSystemIntentBridge.shared.stopRecording()
        #expect(stopped == true)
    }

    @Test func appIntentsAndControlWidgetStructuralGuardrails() throws {
        let appRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
            .appendingPathComponent("App")

        let liveIntentsURL = appRoot.appendingPathComponent("LiveActivity/VoxtLiveActivityIntents.swift")
        let controlWidgetURL = appRoot.appendingPathComponent("LiveActivity/VoxtRecordControlWidget.swift")
        let bundleURL = appRoot.appendingPathComponent("LiveActivity/VoxtLiveActivityBundle.swift")
        let appIntentsURL = appRoot.appendingPathComponent("Sources/VoxtAppIntents.swift")
        let voxtAppURL = appRoot.appendingPathComponent("Sources/VoxtApp.swift")
        let bridgeURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../Sources/VoxtUI/VoxtSystemIntentBridge.swift")
            .standardized

        let liveIntents = try String(contentsOf: liveIntentsURL, encoding: .utf8)
        let controlWidget = try String(contentsOf: controlWidgetURL, encoding: .utf8)
        let bundle = try String(contentsOf: bundleURL, encoding: .utf8)
        let appIntents = try String(contentsOf: appIntentsURL, encoding: .utf8)
        let voxtApp = try String(contentsOf: voxtAppURL, encoding: .utf8)
        let bridge = try String(contentsOf: bridgeURL, encoding: .utf8)

        // Background audio recording intent stays zero-Go compatible for the widget extension.
        #expect(liveIntents.contains("struct StartVoxtRecordingIntent: AudioRecordingIntent"))
        #expect(liveIntents.contains("openAppWhenRun: Bool = false"))
        #expect(liveIntents.contains("#if VOXT_MAIN_APP"))
        #expect(!liveIntents.contains("#if canImport(VoxtUI)"))

        // Control Center / Lock Screen / Action Button widget.
        #expect(controlWidget.contains("struct VoxtRecordControlWidget: ControlWidget"))
        #expect(controlWidget.contains("StartVoxtRecordingIntent(toggleIfRecording: true)"))
        #expect(bundle.contains("VoxtRecordControlWidget()"))

        // Indexed entities + composable vocal intents.
        for token in [
            "struct VoxtSummaryEntity: IndexedEntity",
            "struct VoxtRecordingEntity: IndexedEntity",
            "struct StopVoxtRecordingIntent: AppIntent",
            "struct GetLatestTranscriptIntent: AppIntent",
            "struct GetLatestSummaryIntent: AppIntent",
            "struct SearchVoxtSummariesIntent: AppIntent",
            "struct SearchVoxtRecordingsIntent: AppIntent",
            "struct SummarizeLatestRecordingIntent: AppIntent",
            "struct AskVoxtSummaryIntent: AppIntent",
            "struct VoxtAppShortcutsProvider: AppShortcutsProvider",
        ] {
            #expect(appIntents.contains(token), "Missing \(token) in VoxtAppIntents.swift")
        }

        // Apple appintentsmetadataprocessor fails if any AppShortcut phrase omits \(.applicationName).
        let phrasesPattern = try NSRegularExpression(pattern: #"phrases:\s*\[(.*?)\]"#, options: [.dotMatchesLineSeparators])
        let stringPattern = try NSRegularExpression(pattern: #""((?:[^"\\]|\\.)*)""#)
        let fullRange = NSRange(appIntents.startIndex..., in: appIntents)
        let phraseBlocks = phrasesPattern.matches(in: appIntents, range: fullRange)
        #expect(!phraseBlocks.isEmpty, "VoxtAppShortcutsProvider must declare AppShortcut phrases")
        for block in phraseBlocks {
            let blockText = String(appIntents[Range(block.range(at: 1), in: appIntents)!])
            let literalMatches = stringPattern.matches(in: blockText, range: NSRange(blockText.startIndex..., in: blockText))
            #expect(!literalMatches.isEmpty, "Each phrases block must contain at least one phrase")
            for match in literalMatches {
                let phrase = String(blockText[Range(match.range(at: 1), in: blockText)!])
                #expect(phrase.contains(#"\(.applicationName)"#), "Phrase missing \\(.applicationName): \(phrase)")
            }
        }

        // App shares the same AppModel instance with background AppIntents.
        #expect(voxtApp.contains("VoxtSystemIntentBridge.shared.resolveOrCreateLiveModel()"))

        // Zero middle dots in any new Part B source file.
        for (name, source) in [
            ("VoxtSystemIntentBridge.swift", bridge),
            ("VoxtLiveActivityIntents.swift", liveIntents),
            ("VoxtRecordControlWidget.swift", controlWidget),
            ("VoxtAppIntents.swift", appIntents),
        ] {
            #expect(!source.contains("·"), "Forbidden middle dot in \(name)")
        }

        // Entities must support direct Siri & Spotlight tap-to-open navigation.
        #expect(appIntents.contains("struct OpenVoxtSummaryIntent: OpenIntent"))
        #expect(appIntents.contains("struct OpenVoxtRecordingIntent: OpenIntent"))
        #expect(appIntents.contains("URLRepresentableEntity"))
        #expect(voxtApp.contains("CSSearchableItemActionType"))
    }

    @Test @MainActor func siriAndSpotlightDeepLinksRouteDirectlyToExactSummaryOrRecording() async throws {
        let (model, _, dir, suite) = makeIsolatedModel()
        defer { tearDown(dir, suiteName: suite, model: model) }

        let entry = HistoryEntry(
            date: Date(timeIntervalSince1970: 1_700_009_000),
            feature: .transcribe,
            speech: "Reviewed Q4 architecture milestones.",
            result: "Reviewed Q4 architecture milestones.",
            title: "Architecture Review",
            seconds: 120
        )
        _ = try model.historyStore.add(entry)
        let artifact = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [entry.id],
            seconds: 120,
            summary: KotoMeetingSummary(
                title: "Q4 Architecture Summary",
                body: "Aligned on Q4 deliverables.",
                takeaways: ["Ship iOS deep links"],
                todos: ["Verify Siri tap navigation"]
            )
        )
        try model.historyStore.saveArtifact(artifact)

        // 1. OpenIntent bridge calls route directly to exact item on History tab.
        VoxtSystemIntentBridge.shared.openSummary(id: artifact.id)
        #expect(model.requestedRootTab == 1)
        #expect(model.pendingHistoryDeepLink == .summary(artifact.id))

        model.pendingHistoryDeepLink = nil
        model.requestedRootTab = nil
        VoxtSystemIntentBridge.shared.openRecording(id: entry.id)
        #expect(model.requestedRootTab == 1)
        #expect(model.pendingHistoryDeepLink == .recording(entry.id))

        // 2. Spotlight CSSearchableItem identifiers (both raw UUID and AppIntents-prefixed) resolve cleanly.
        model.pendingHistoryDeepLink = nil
        let openedSummary = model.openSpotlightItem(identifier: "dev.hehehai.voxtnew.ios/VoxtSummaryEntity/\(artifact.id.uuidString)")
        #expect(openedSummary == true)
        #expect(model.pendingHistoryDeepLink == .summary(artifact.id))

        model.pendingHistoryDeepLink = nil
        let openedRecording = model.openSpotlightItem(identifier: entry.id.uuidString)
        #expect(openedRecording == true)
        #expect(model.pendingHistoryDeepLink == .recording(entry.id))

        #expect(model.openSpotlightItem(identifier: UUID().uuidString) == false)

        // 3. voxt://summary/<uuid> and voxt://recording/<uuid> URLs route to History tab & exact detail.
        let summaryURL = URL(string: "voxt://summary/\(artifact.id.uuidString)")!
        let recordingURL = URL(string: "voxt://recording/\(entry.id.uuidString)")!
        #expect(RootView.targetTab(for: summaryURL) == 1)
        #expect(RootView.targetTab(for: recordingURL) == 1)

        model.pendingHistoryDeepLink = nil
        await model.handleExternalURL(summaryURL)
        #expect(model.pendingHistoryDeepLink == .summary(artifact.id))

        model.pendingHistoryDeepLink = nil
        await model.handleExternalURL(recordingURL)
        #expect(model.pendingHistoryDeepLink == .recording(entry.id))
    }
}
