import Foundation
import KotoSessionKit
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized) struct Build125FeaturesTests {
    private final class B125FakeCore: CoreService, @unchecked Sendable {
        private let lock = NSLock()
        var summaryRequests: [MeetingSummaryRequest] = []
        var followUpRequests: [MeetingFollowUpRequest] = []
        var processRequests: [ProcessRequest] = []
        var mcpCalls: [MCPToolsCallRequest] = []

        func process(_ request: ProcessRequest) async throws -> ProcessResult {
            lock.withLock { processRequests.append(request) }
            let prefix = request.instruction ?? request.task
            return ProcessResult(text: "[\(prefix)] \(request.text)", latencyMillis: 4)
        }

        func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
            SpeechResult(text: "ok", latencyMillis: 4)
        }

        func testProvider(_ provider: CoreProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
            TestResult(latencyMillis: 1)
        }

        func presets() async throws -> [Preset] {
            [
                Preset(id: "openai", name: "OpenAI", baseURL: "https://api.openai.com/v1", signIn: false, models: ["gpt-5.4"], defaultModel: "gpt-5.4"),
                Preset(id: "zhipu", name: "Zhipu GLM", baseURL: "https://open.bigmodel.cn/api/paas/v4", signIn: false, models: ["glm-4.5-air"], defaultModel: "glm-4.5-air", keyURL: "https://bigmodel.cn/usercenter/proj-mgmt/apikeys"),
                Preset(id: "moonshot", name: "Moonshot (Kimi)", baseURL: "https://api.moonshot.cn/v1", signIn: false, models: ["kimi-k2.5"], defaultModel: "kimi-k2.5", keyURL: "https://platform.moonshot.cn/console/api-keys"),
                Preset(id: "dashscope", name: "Qwen", baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1", signIn: false, models: ["qwen-plus"], defaultModel: "qwen-plus", keyURL: "https://bailian.console.aliyun.com/?tab=model#/api-key"),
                Preset(id: "minimax", name: "MiniMax", baseURL: "https://api.minimaxi.com/v1", signIn: false, models: ["MiniMax-M2.5"], defaultModel: "MiniMax-M2.5", keyURL: "https://platform.minimaxi.com/user-center/basic-information/interface-key"),
            ]
        }

        func speechPresets() async throws -> [SpeechPreset] { [] }
        func languages() async throws -> [Language] { [] }

        func meetingSummarizeStart(_ request: MeetingSummaryRequest) async throws -> MeetingSummaryStartResult {
            lock.withLock { summaryRequests.append(request) }
            return MeetingSummaryStartResult(jobID: "b125-job-\(summaryRequests.count)")
        }

        func meetingSummarizePoll(_ request: MeetingSummaryPollRequest) async throws -> MeetingSummaryPollResult {
            let count = lock.withLock { summaryRequests.count }
            return MeetingSummaryPollResult(
                seq: 1,
                done: true,
                result: MeetingSummaryResult(
                    title: "Daily Digest \(count)",
                    body: "Synthesized \(count) request(s).",
                    takeaways: ["Takeaway A"],
                    todos: ["Follow up item 1"],
                    latencyMillis: 12
                )
            )
        }

        func meetingSummarizeCancel(_ request: MeetingSummaryCancelRequest) async throws -> MeetingSummaryCancelResult {
            MeetingSummaryCancelResult(cancelled: true)
        }

        func followUpMeeting(_ request: MeetingFollowUpRequest) async throws -> MeetingFollowUpResult {
            lock.withLock { followUpRequests.append(request) }
            return MeetingFollowUpResult(
                answer: "Recent memory answer: \(request.question)",
                model: request.provider.model ?? "gpt-5.4",
                latencyMillis: 9
            )
        }

        func mcpToolsCall(_ request: MCPToolsCallRequest) async throws -> MCPToolsCallResult {
            lock.withLock { mcpCalls.append(request) }
            return MCPToolsCallResult(
                resultJSON: #"{"content":[{"type":"text","text":"Created https://www.notion.so/page-123"}]}"#,
                isError: false,
                unauthorized: false
            )
        }
    }

    @MainActor
    private func makeModel(core: CoreService = B125FakeCore()) -> (AppModel, FakeRecorder, URL, String) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-b125-\(UUID().uuidString)")
        let suite = "voxt.b125.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let recorder = FakeRecorder()
        let keys = MemoryKeyStore([
            KeyAccount.languageModel("openai"): "sk-fake-b125-openai",
            KeyAccount.speech("openai"): "sk-fake-b125-speech",
            KeyAccount.mcp("notion"): #"{"accessToken":"tok-fake-notion","tokenType":"Bearer"}"#,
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
        return (model, recorder, dir, suite)
    }

    @MainActor
    private func tearDown(_ dir: URL, suite: String, model: AppModel? = nil) {
        model?.session.cancel()
        VoxtSystemIntentBridge.shared.resetForTesting()
        UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: dir)
    }

    // MARK: - 1. Dual-region providers

    @Test func dualRegionDefaultFollowsSystemRegion() {
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "CN") == .china)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "zh_CN") == .china)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "en_CN") == .china)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "en_US") == .international)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "ja_JP") == .international)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: "zh_TW") == .international)
        #expect(AIProviderRegion.defaultRegion(forLocaleIdentifier: nil) == .international)
    }

    @Test func dualRegionEndpointsAndInferenceCoverAllFourProviders() {
        for id in ["zhipu", "moonshot", "aliyun", "minimax"] {
            #expect(AIProviderRegion.supportsDualRegion(providerID: id))
        }
        #expect(!AIProviderRegion.supportsDualRegion(providerID: "openai"))

        let zhipuCN = AIProviderRegion.endpoints(for: "zhipu", region: .china)
        let zhipuIntl = AIProviderRegion.endpoints(for: "zhipu", region: .international)
        #expect(zhipuCN?.llmBaseURL == "https://open.bigmodel.cn/api/paas/v4")
        #expect(zhipuIntl?.llmBaseURL == "https://api.z.ai/api/paas/v4")
        #expect(zhipuIntl?.speechEndpoint == "https://api.z.ai/api/paas/v4/audio/transcriptions")

        let kimiCN = AIProviderRegion.endpoints(for: "moonshot", region: .china)
        let kimiIntl = AIProviderRegion.endpoints(for: "moonshot", region: .international)
        #expect(kimiCN?.llmBaseURL == "https://api.moonshot.cn/v1")
        #expect(kimiIntl?.llmBaseURL == "https://api.moonshot.ai/v1")

        let qwenCN = AIProviderRegion.endpoints(for: "aliyun", region: .china)
        let qwenIntl = AIProviderRegion.endpoints(for: "aliyun", region: .international)
        #expect(qwenCN?.llmBaseURL == "https://dashscope.aliyuncs.com/compatible-mode/v1")
        #expect(qwenIntl?.llmBaseURL == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
        #expect(qwenIntl?.speechEndpoint == "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference")

        let mmCN = AIProviderRegion.endpoints(for: "minimax", region: .china)
        let mmIntl = AIProviderRegion.endpoints(for: "minimax", region: .international)
        #expect(mmCN?.llmBaseURL == "https://api.minimaxi.com/v1")
        #expect(mmCN?.speechEndpoint == "https://api.minimaxi.com/v1/speech_to_text")
        #expect(mmIntl?.llmBaseURL == "https://api.minimax.io/v1")
        #expect(mmIntl?.speechEndpoint == "https://api.minimax.io/v1/speech_to_text")

        #expect(AIProviderRegion.inferredRegion(providerID: "zhipu", llmBaseURL: "https://api.z.ai/api/paas/v4", speechEndpoint: "", defaultRegion: .china) == .international)
        #expect(AIProviderRegion.inferredRegion(providerID: "minimax", llmBaseURL: "https://api.minimaxi.com/v1", speechEndpoint: "", defaultRegion: .international) == .china)
        #expect(AIProviderRegion.inferredRegion(providerID: "moonshot", llmBaseURL: "", speechEndpoint: "", defaultRegion: .international) == .international)
    }

    // MARK: - 2. Mainstream providers & connectors expansion

    @Test func catalogIncludesMainstreamProvidersAndOfficialMCPConnectors() {
        #expect(AIProviderCatalog.entry(id: "groq")?.capability == .speechAndLanguage)
        #expect(AIProviderCatalog.entry(id: "mistral")?.capability == .speechAndLanguage)
        #expect(AIProviderCatalog.entry(id: "fireworks")?.capability == .speechAndLanguage)
        #expect(AIProviderCatalog.entry(id: "together")?.capability == .languageOnly)
        #expect(AIProviderCatalog.entry(id: "hunyuan")?.capability == .languageOnly)
        #expect(AIProviderCatalog.entry(id: "siliconflow")?.capability == .speechAndLanguage)

        #expect(VoxtConnectorDirectory.preset(id: "notion")?.endpoint == "https://mcp.notion.com/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "feishu")?.endpoint == "https://mcp.feishu.cn/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "lark")?.endpoint == "https://mcp.larksuite.com/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "linear")?.endpoint == "https://mcp.linear.app/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "confluence")?.endpoint == "https://mcp.atlassian.com/v1/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "asana")?.endpoint == "https://mcp.asana.com/v2/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "jira")?.endpoint == "https://mcp.atlassian.com/v1/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "github")?.endpoint == "https://api.githubcopilot.com/mcp/")
        #expect(VoxtConnectorDirectory.preset(id: "todoist")?.endpoint == "https://ai.todoist.net/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "clickup")?.endpoint == "https://mcp.clickup.com/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "monday")?.endpoint == "https://mcp.monday.com/mcp")
        #expect(VoxtConnectorDirectory.preset(id: "hubspot")?.endpoint == "https://mcp.hubspot.com")
        #expect(VoxtConnectorDirectory.presets.count == 12)
        #expect(VoxtConnectorDirectory.presets.allSatisfy { $0.kind != .custom })
    }

    // MARK: - 3. Connector auto-send

    @Test @MainActor func connectorAutoSendDefaultsOffPersistsAndDeduplicates() async throws {
        let legacyJSON = #"{}"#.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(AppSettings.self, from: legacyJSON)
        #expect(decoded.autoSendConnectorIDs.isEmpty)

        let core = B125FakeCore()
        let (model, _, dir, suite) = makeModel(core: core)
        defer { tearDown(dir, suite: suite, model: model) }

        let notion = KotoMCPServerConfig(
            id: "notion",
            kind: "notion",
            name: "Notion",
            endpoint: "https://mcp.notion.com/mcp",
            connected: true,
            needsReconnect: false,
            defaultTool: "notion-create-pages",
            discoveredTools: [
                KotoMCPTool(name: "notion-create-pages", description: "Create pages", readOnlyHint: false)
            ]
        )
        let expiredLinear = KotoMCPServerConfig(
            id: "linear",
            kind: "linear",
            name: "Linear",
            endpoint: "https://mcp.linear.app/mcp",
            connected: true,
            needsReconnect: true,
            defaultTool: "save_document",
            discoveredTools: [
                KotoMCPTool(name: "save_document", description: "Save document", readOnlyHint: false)
            ]
        )
        model.upsertConnector(notion)
        model.upsertConnector(expiredLinear)

        #expect(!model.isAutoSendEnabled(forConnectorID: "notion"))
        model.setAutoSendEnabled(true, forConnectorID: "notion")
        model.setAutoSendEnabled(true, forConnectorID: "linear")
        #expect(model.isAutoSendEnabled(forConnectorID: "notion"))
        #expect(model.connectorConnectedSubtitle(notion).contains(L("Auto-save")))

        let artifact = HistoryArtifact(
            kind: .summary,
            sourceRecordingIDs: [],
            seconds: 60,
            summary: KotoMeetingSummary(title: "Sync Notes", body: "Key takeaway here.")
        )
        try model.historyStore.saveArtifact(artifact)

        let updated = await model.autoSendArtifactToEnabledConnectors(artifact)
        #expect(core.mcpCalls.count == 1)
        #expect(updated.summary.sentReceipts.contains(where: { $0.connectorID == "notion" }))

        // Second call must skip already-sent connector.
        _ = await model.autoSendArtifactToEnabledConnectors(updated)
        #expect(core.mcpCalls.count == 1)
    }

    // MARK: - 4. New VoxtSystemIntentBridge capabilities & AppIntents source checks

    @Test @MainActor func bridgeToggleSummarizeTodayAndAskRecentMemory() async throws {
        let core = B125FakeCore()
        let (model, recorder, dir, suite) = makeModel(core: core)
        defer { tearDown(dir, suite: suite, model: model) }

        // Toggle recording starts when idle and stops when recording.
        let started = try await VoxtSystemIntentBridge.shared.toggleRecording()
        #expect(started == true)
        #expect(model.session.state == .recording)
        let stillRecording = try await VoxtSystemIntentBridge.shared.toggleRecording()
        #expect(stillRecording == false)
        #expect(model.session.state != .recording)
        _ = recorder

        // No recordings today -> explicit error.
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.noRecordingsToday) {
            _ = try await VoxtSystemIntentBridge.shared.summarizeTodayRecordings()
        }

        // No recent memory -> explicit error (no silent fallback to old summary!).
        let oldSummary = HistoryArtifact(
            kind: .summary,
            createdAt: Date().addingTimeInterval(-14 * 86400),
            updatedAt: Date().addingTimeInterval(-14 * 86400),
            sourceRecordingIDs: [],
            seconds: 120,
            summary: KotoMeetingSummary(title: "Old Unrelated Meeting", body: "Very old content")
        )
        try model.historyStore.saveArtifact(oldSummary)
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.noRecentMemory) {
            _ = try await VoxtSystemIntentBridge.shared.askRecentMemory(hours: 24, question: "What did I promise yesterday?")
        }

        // Two recordings today -> merges into N:M summary.
        let now = Date()
        let startOfToday = Calendar.current.startOfDay(for: now)
        let span = min(1800.0, max(0.0, now.timeIntervalSince(startOfToday)))
        let r1 = HistoryEntry(date: now.addingTimeInterval(-span), feature: .transcribe, speech: "First note", result: "First note", title: "Morning", seconds: 30)
        let r2 = HistoryEntry(date: now.addingTimeInterval(-span / 3.0), feature: .transcribe, speech: "Second note", result: "Second note", title: "Afternoon", seconds: 45)
        _ = try model.historyStore.addAll([r1, r2])

        let digest = try await VoxtSystemIntentBridge.shared.summarizeTodayRecordings()
        #expect(digest.title.contains("Daily Digest"))
        #expect(core.summaryRequests.count == 1)
        #expect(core.summaryRequests[0].sources?.count == 2)

        // Recent memory now answers grounded on recent context.
        let answer = try await VoxtSystemIntentBridge.shared.askRecentMemory(hours: 24, question: "What did I promise?")
        #expect(answer == "Recent memory answer: What did I promise?")
        #expect(core.followUpRequests.count == 1)

        // Composable primitives: findRecordings / findSummaries / summarizeRecordings with custom instruction.
        let foundRecs = VoxtSystemIntentBridge.shared.findRecordings(
            query: "Second",
            since: now.addingTimeInterval(-3600),
            until: now
        )
        #expect(foundRecs.map(\.id) == [r2.id])

        let foundSums = VoxtSystemIntentBridge.shared.findSummaries(
            query: "Old",
            since: Date().addingTimeInterval(-15 * 86400),
            until: Date().addingTimeInterval(-13 * 86400)
        )
        #expect(foundSums.map(\.id) == [oldSummary.id])

        let composed = try await VoxtSystemIntentBridge.shared.summarizeRecordings(
            ids: [r2.id, r1.id],
            instruction: "Focus only on risks and owners."
        )
        #expect(composed.title.contains("Daily Digest"))
        #expect(core.summaryRequests.last?.instruction == "Focus only on risks and owners.")
        #expect(core.summaryRequests.last?.sources?.count == 2)

        // Custom date range explicitly matches historical summary within range and rejects empty range.
        let rangedAnswer = try await VoxtSystemIntentBridge.shared.askRecentMemory(
            since: Date().addingTimeInterval(-15 * 86400),
            until: Date().addingTimeInterval(-13 * 86400),
            question: "What was decided two weeks ago?"
        )
        #expect(rangedAnswer == "Recent memory answer: What was decided two weeks ago?")
        await #expect(throws: VoxtSystemIntentBridge.BridgeError.noRecentMemory) {
            _ = try await VoxtSystemIntentBridge.shared.askRecentMemory(
                since: Date().addingTimeInterval(-40 * 86400),
                until: Date().addingTimeInterval(-35 * 86400),
                question: "Anything here?"
            )
        }
    }

    @Test func appIntentsExposePropertiesTransferableAndNewIntents() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let appIntents = try String(contentsOf: root.appendingPathComponent("App/Sources/VoxtAppIntents.swift"), encoding: .utf8)
        let liveIntents = try String(contentsOf: root.appendingPathComponent("App/LiveActivity/VoxtLiveActivityIntents.swift"), encoding: .utf8)
        let onboarding = try String(contentsOf: root.appendingPathComponent("VoxtKit/Sources/VoxtUI/OnboardingView.swift"), encoding: .utf8)

        for token in [
            "Transferable",
            "@Property",
            "EntityPropertyQuery",
            "struct VoxtConnectorEntity: AppEntity",
            "struct StartVoxtRecordingWithModeIntent: AudioRecordingIntent, LiveActivityIntent",
            "struct PauseResumeVoxtRecordingIntent: AppIntent",
            "struct StopVoxtRecordingIntent: AppIntent",
            "var waitForTranscript: Bool",
            "struct CancelVoxtRecordingIntent: AppIntent",
            "struct GetVoxtRecordingStatusIntent: AppIntent",
            "struct FindVoxtRecordingsIntent: AppIntent",
            "struct FindVoxtSummariesIntent: AppIntent",
            "struct GetVoxtSummarySourcesIntent: AppIntent",
            "struct GetVoxtRecordingSummariesIntent: AppIntent",
            "struct SummarizeVoxtRecordingsIntent: AppIntent",
            "struct CombineVoxtSummariesIntent: AppIntent",
            "struct SummarizeTodayRecordingsIntent: AppIntent",
            "struct AskRecentVoiceMemoryIntent: AppIntent",
            "struct AskVoxtContextIntent: AppIntent",
            "struct ProcessTextWithVoxtIntent: AppIntent",
            "struct SendSummaryToVoxtConnectorIntent: AppIntent",
            "struct SendRecordingToVoxtConnectorIntent: AppIntent",
            "enum VoiceMemoryWindow: String, AppEnum",
            #"Ask \(.applicationName) about \(\.$window)"#,
        ] {
            #expect(appIntents.contains(token), "Missing \(token) in VoxtAppIntents.swift")
        }
        // Apple caps AppShortcutsProvider.appShortcuts at 10 entries.
        let shortcutCount = appIntents.components(separatedBy: "AppShortcut(").count - 1
        #expect(shortcutCount <= 10, "Too many AppShortcuts: \(shortcutCount)")
        #expect(appIntents.contains("struct ToggleVoxtRecordingIntent: AudioRecordingIntent"))
        #expect(appIntents.contains("ReturnsValue<Bool>"))
        #expect(!liveIntents.contains("struct ToggleVoxtRecordingIntent"))
        #expect(onboarding.contains("struct FeatureOnboardingSheet: View"))
        #expect(onboarding.contains("weekly_mcp_rollup"))
        #expect(onboarding.contains("voice_to_custom_mcp"))
        #expect(onboarding.contains("settings.systemShortcuts.featureHighlights"))
    }

    // MARK: - 5. Skippable feature onboarding for new & existing users

    @Test @MainActor func featureOnboardingAutoSuppressesUsedAndHandlesDismissalAndReplay() throws {
        let suite = "voxt.b125.fo.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        defer { defaults.removePersistentDomain(forName: suite) }

        // Test launch overrides
        let allState = FeatureOnboardingState.load(from: defaults, environment: [FeatureOnboardingState.testLaunchEnvKey: "all"])
        #expect(allState.pendingFeatures() == FeatureSpotlightID.allCases)

        let noneState = FeatureOnboardingState.load(from: defaults, environment: [FeatureOnboardingState.testLaunchEnvKey: "none"])
        #expect(noneState.pendingFeatures().isEmpty)

        let partial = FeatureOnboardingState.load(from: defaults, environment: [FeatureOnboardingState.testLaunchEnvKey: "connectorsAutoSave"])
        #expect(partial.pendingFeatures() == [.connectorsAutoSave])

        // Existing user with no seen/used flags sees all 3 until they adopt or skip.
        let (model, _, dir, modelSuite) = makeModel()
        defer { tearDown(dir, suite: modelSuite, model: model) }
        // Simulate real upgrade (no XCTest silencing).
        model.dismissFeatureOnboarding(markShownAsSeen: false)
        var fresh = FeatureOnboardingState()
        fresh.save(to: defaults)
        #expect(FeatureOnboardingState.load(from: defaults, environment: [:]).pendingFeatures() == FeatureSpotlightID.allCases)

        // Marking connectors used hides it automatically.
        model.markFeatureUsed(.connectorsAutoSave)
        #expect(model.featureOnboarding.usedIDs.contains(.connectorsAutoSave))

        // Replay presents all 3 even if previously seen/used, and dismiss clears sheet.
        model.presentFeatureOnboardingReplay()
        #expect(model.activeFeatureOnboarding == FeatureSpotlightID.allCases)
        model.openFeatureFromOnboarding(.connectorsAutoSave)
        #expect(model.activeFeatureOnboarding == nil)
        #expect(model.requestedRootTab == 2)
        #expect(model.openConnectorsRequested == true)

        model.presentFeatureOnboardingReplay()
        model.openFeatureFromOnboarding(.systemVoiceAccess)
        #expect(model.openSystemShortcutsRequested == true)

        model.presentFeatureOnboardingReplay()
        model.openFeatureFromOnboarding(.multiRecordingSummaries)
        #expect(model.requestedRootTab == 1)

        // Finishing first-run onboarding marks all current highlights seen so new users aren't double-prompted.
        model.finishOnboarding()
        #expect(model.featureOnboarding.seenIDs == Set(FeatureSpotlightID.allCases))
    }

    // MARK: - 6. All 6 composable primitive layers on VoxtSystemIntentBridge

    @Test @MainActor func bridgeSixLayerComposablePrimitivesEndToEnd() async throws {
        let core = B125FakeCore()
        let (model, _, dir, suite) = makeModel(core: core)
        defer { tearDown(dir, suite: suite, model: model) }

        // Layer 1: Capture status / pause / cancel
        #expect(VoxtSystemIntentBridge.shared.recordingStatus() == .idle)
        let started = try await VoxtSystemIntentBridge.shared.startRecording(feature: .translate)
        #expect(started == true)
        #expect(VoxtSystemIntentBridge.shared.recordingStatus() == .recording)
        let pausedStatus = try await VoxtSystemIntentBridge.shared.pauseOrResumeRecording()
        #expect(pausedStatus == .paused)
        let cancelled = VoxtSystemIntentBridge.shared.cancelRecording()
        #expect(cancelled == true)
        #expect(VoxtSystemIntentBridge.shared.recordingStatus() == .idle)

        // Seed 3 recordings and 2 summaries (N:M graph).
        let now = Date()
        let r1 = HistoryEntry(date: now.addingTimeInterval(-7200), feature: .transcribe, speech: "Quote Alpha 100", result: "Quote Alpha 100", title: "Call 1", seconds: 60)
        let r2 = HistoryEntry(date: now.addingTimeInterval(-3600), feature: .transcribe, speech: "Quote Beta 200", result: "Quote Beta 200", title: "Call 2", seconds: 90)
        let r3 = HistoryEntry(date: now.addingTimeInterval(-1200), feature: .transcribe, speech: "Unlinked Gamma note", result: "Unlinked Gamma note", title: "Memo 3", seconds: 30)
        _ = try model.historyStore.addAll([r1, r2, r3])

        let s1 = HistoryArtifact(
            kind: .summary,
            createdAt: now.addingTimeInterval(-6000),
            updatedAt: now.addingTimeInterval(-6000),
            sourceRecordingIDs: [r1.id],
            seconds: 60,
            summary: KotoMeetingSummary(title: "Alpha Summary", body: "Alpha body details.")
        )
        let s2 = HistoryArtifact(
            kind: .summary,
            createdAt: now.addingTimeInterval(-3000),
            updatedAt: now.addingTimeInterval(-3000),
            sourceRecordingIDs: [r1.id, r2.id],
            seconds: 150,
            summary: KotoMeetingSummary(title: "Combined Beta Summary", body: "Beta body details.")
        )
        try model.historyStore.saveArtifact(s1)
        try model.historyStore.saveArtifact(s2)

        // Layer 2: N:M graph traversal
        let sourcesOfS2 = try VoxtSystemIntentBridge.shared.recordingsForSummary(id: s2.id)
        #expect(sourcesOfS2.map(\.id) == [r1.id, r2.id])
        let sumsOfR1 = VoxtSystemIntentBridge.shared.summariesForRecording(id: r1.id)
        #expect(Set(sumsOfR1.map(\.id)) == Set([s1.id, s2.id]))
        #expect(VoxtSystemIntentBridge.shared.allRecordings().first(where: { $0.id == r1.id })?.summaryCount == 2)

        // Layer 3: Recursive N:M combineSummaries
        let rollup = try await VoxtSystemIntentBridge.shared.combineSummaries(ids: [s1.id, s2.id], instruction: "Compare quotes")
        #expect(rollup.title.contains("Daily Digest"))
        #expect(core.summaryRequests.last?.instruction == "Compare quotes")

        // Layer 4: askContext aggregates ALL matched summaries AND unlinked recordings (not just latest!).
        _ = try await VoxtSystemIntentBridge.shared.askContext(
            since: now.addingTimeInterval(-10800),
            until: now,
            question: "Compare Alpha, Beta, and Gamma"
        )
        let transcriptPayload = core.followUpRequests.last?.transcript ?? ""
        #expect(transcriptPayload.contains("Alpha Summary"))
        #expect(transcriptPayload.contains("Combined Beta Summary"))
        #expect(transcriptPayload.contains("Unlinked Gamma note"))

        // Layer 5: Text process engine
        let processed = try await VoxtSystemIntentBridge.shared.processText(
            "rough draft text",
            mode: .custom,
            instruction: "Turn into task spec"
        )
        #expect(processed.contains("Turn into task spec"))
        #expect(processed.contains("rough draft text"))

        // Layer 6: Dynamic MCP dispatch including a user-added custom MCP server
        let customMCP = KotoMCPServerConfig(
            id: "my-agent",
            kind: "custom",
            name: "My Agent",
            endpoint: "https://agent.example.com/mcp",
            connected: true,
            needsReconnect: false,
            defaultTool: "create_task",
            discoveredTools: [
                KotoMCPTool(name: "create_task", description: "Create task", readOnlyHint: false)
            ]
        )
        model.upsertConnector(customMCP)
        _ = try model.keys.setKey(#"{"accessToken":"tok-agent","tokenType":"Bearer"}"#, for: KeyAccount.mcp("my-agent"))
        #expect(VoxtSystemIntentBridge.shared.connectedConnectors().contains(where: { $0.id == "my-agent" }))

        let sumURL = try await VoxtSystemIntentBridge.shared.sendSummaryToConnector(summaryID: rollup.id, connectorID: "my-agent")
        #expect(sumURL.contains("https://www.notion.so/page-123"))
        let recURL = try await VoxtSystemIntentBridge.shared.sendRecordingToConnector(recordingID: r3.id, connectorID: "my-agent", scope: .transcriptOnly)
        #expect(recURL.contains("https://www.notion.so/page-123"))
        #expect(core.mcpCalls.count == 2)
    }
}
