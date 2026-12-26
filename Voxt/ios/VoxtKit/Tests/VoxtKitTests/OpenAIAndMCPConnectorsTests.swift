import Foundation
import KotoSessionKit
import XCTest
@testable import VoxtKit
@testable import VoxtUI

private final class FakeOpenAIMCPCore: CoreService, @unchecked Sendable {
    var presetList: [Preset] = [
        Preset(id: "openai", name: "OpenAI", baseURL: "https://api.openai.com/v1", defaultModel: "gpt-4.1-mini"),
        Preset(id: "codex", name: "ChatGPT (OpenAI)", baseURL: "https://api.openai.com/v1", signIn: true, models: ["gpt-6.1-sol", "gpt-6-luna"], defaultModel: "gpt-6.1-sol"),
    ]
    var rotatedKeyOnTest: String?
    var requireRefreshOnce = false
    var callCount = 0
    var lastToolCall: MCPToolsCallRequest?
    var mcpToolsCallResult: MCPToolsCallResult?
    var mcpToolsListHandler: ((MCPToolsListRequest) throws -> MCPToolsListResult)?
    var mcpToolsCallHandler: ((MCPToolsCallRequest) throws -> MCPToolsCallResult)?
    var recordedToolCalls: [MCPToolsCallRequest] = []

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        ProcessResult(text: request.text, latencyMillis: 10)
    }
    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        SpeechResult(text: "hello")
    }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult {
        TestResult(latencyMillis: 120, rotatedKey: rotatedKeyOnTest)
    }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult {
        TestResult(latencyMillis: 50)
    }
    func presets() async throws -> [Preset] { presetList }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }

    func codexAuthExchange(_ request: CodexAuthExchangeRequest) async throws -> CodexAuthResult {
        CodexAuthResult(item: "encoded_codex_item_v1", email: "alex@example.com")
    }

    func codexAuthStatus(_ request: CodexAuthStatusRequest) async throws -> CodexAuthStatusResult {
        CodexAuthStatusResult(signedIn: !request.item.isEmpty, email: "alex@example.com")
    }

    func mcpOAuthExchange(_ request: MCPOAuthExchangeRequest) async throws -> MCPOAuthTokenBundle {
        MCPOAuthTokenBundle(
            accessToken: "tok_initial",
            refreshToken: "rt_1",
            tokenEndpoint: "https://mcp.feishu.cn/token",
            clientID: "cli_1"
        )
    }

    func mcpOAuthRefresh(_ request: MCPOAuthRefreshRequest) async throws -> MCPOAuthTokenBundle {
        MCPOAuthTokenBundle(
            accessToken: "tok_refreshed",
            refreshToken: "rt_2",
            tokenEndpoint: request.tokenEndpoint,
            clientID: request.clientID
        )
    }

    func mcpToolsList(_ request: MCPToolsListRequest) async throws -> MCPToolsListResult {
        if let handler = mcpToolsListHandler {
            return try handler(request)
        }
        return MCPToolsListResult(
            serverName: "Feishu MCP",
            tools: [
                MCPToolWire(name: "search-doc", description: "Search docs", readOnlyHint: true),
                MCPToolWire(
                    name: "create-doc",
                    description: "Create cloud doc",
                    inputSchemaJSON: #"{"type":"object","properties":{"title":{"type":"string"},"markdown":{"type":"string"},"folder_token":{"type":"string"}}}"#
                ),
            ]
        )
    }

    func mcpToolsCall(_ request: MCPToolsCallRequest) async throws -> MCPToolsCallResult {
        callCount += 1
        lastToolCall = request
        recordedToolCalls.append(request)
        if requireRefreshOnce && request.headers?["Authorization"] == "Bearer tok_initial" {
            return MCPToolsCallResult(unauthorized: true)
        }
        if let handler = mcpToolsCallHandler {
            return try handler(request)
        }
        if let override = mcpToolsCallResult {
            return override
        }
        return MCPToolsCallResult(
            resultJSON: #"{"content":[{"type":"text","text":"{\"doc_url\":\"https://acme.feishu.cn/docx/doxcn999\"}"}]}"#,
            isError: false,
            unauthorized: false
        )
    }
}

@MainActor
final class OpenAIAndMCPConnectorsTests: XCTestCase {
    private func makeModel(core: FakeOpenAIMCPCore, keys: MemoryKeyStore) -> AppModel {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mcp-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )
    }

    func testOpenAICodexSignInStatusRotationAndSignOut() async throws {
        let core = FakeOpenAIMCPCore()
        let keys = MemoryKeyStore()
        let model = makeModel(core: core, keys: keys)

        let email = try await model.exchangeOpenAICallback("http://localhost:1455/auth/callback?code=abc&state=s1")
        XCTAssertEqual(email, "alex@example.com")
        XCTAssertTrue(model.codexSignedIn)
        XCTAssertEqual(model.settings.languageModel.preset, "codex")
        XCTAssertEqual(keys.key(KeyAccount.languageModel("codex")), "encoded_codex_item_v1")

        model.persistRotatedLanguageModelKey("encoded_codex_item_v2", preset: "codex")
        XCTAssertEqual(keys.key(KeyAccount.languageModel("codex")), "encoded_codex_item_v2")

        model.signOutOpenAI()
        XCTAssertFalse(model.codexSignedIn)
        XCTAssertNil(keys.key(KeyAccount.languageModel("codex")))
    }

    func testFeishuOAuthRefreshRetryAndPersistentReceipt() async throws {
        let core = FakeOpenAIMCPCore()
        core.requireRefreshOnce = true
        let keys = MemoryKeyStore()
        let model = makeModel(core: core, keys: keys)

        let connected = try await model.exchangeConnectorOAuthCallback(
            id: "feishu",
            input: "http://127.0.0.1:45000/oauth/callback?code=c1&state=s1"
        )
        XCTAssertTrue(connected.connected)
        XCTAssertEqual(connected.defaultTool, "create-doc")
        XCTAssertNotNil(keys.key(KeyAccount.mcp("feishu")))

        let entry = HistoryEntry(
            feature: .transcribe,
            speech: "Alice: Ship Build 107.",
            result: "Aligned on Build 107.",
            title: "Roadmap Sync",
            seconds: 150,
            meeting: KotoMeetingSummary(title: "Roadmap Sync", body: "Aligned on Build 107.", todos: ["Push Me build"])
        )
        try model.historyStore.add(entry)
        model.reloadHistory()

        let (receipt, updated) = try await model.sendEntryToConnector(
            entry: entry,
            connectorID: "feishu",
            scopeOverride: .summaryOnly
        )
        XCTAssertEqual(core.callCount, 2)
        XCTAssertEqual(core.lastToolCall?.headers?["Authorization"], "Bearer tok_refreshed")
        XCTAssertEqual(receipt.url, "https://acme.feishu.cn/docx/doxcn999")
        XCTAssertEqual(updated.meeting?.sentReceipts.count, 1)

        let reloaded = model.history.first(where: { $0.id == entry.id })
        XCTAssertEqual(reloaded?.meeting?.sentReceipts.first?.url, "https://acme.feishu.cn/docx/doxcn999")

        // Verify secrets are NEVER written to AppSettings JSON
        let settingsData = try JSONEncoder().encode(model.settings)
        let settingsText = String(decoding: settingsData, as: UTF8.self)
        XCTAssertFalse(settingsText.contains("tok_refreshed"))
        XCTAssertFalse(settingsText.contains("rt_2"))
    }

    func testUnifiedProviderCatalogSharedKeySyncAndFavicons() async throws {
        let model = makeModel(core: FakeOpenAIMCPCore(), keys: MemoryKeyStore())

        // All catalog entries carry valid favicon URLs.
        XCTAssertNotNil(AIProviderCatalog.codexSignIn.faviconURL)
        XCTAssertEqual(AIProviderCatalog.codexSignIn.capability, .languageOnly)
        for entry in AIProviderCatalog.apiProviders {
            XCTAssertNotNil(entry.faviconURL, "Missing favicon URL for \(entry.id)")
        }

        // Saving a key once on a dual-capability provider (Alibaba Cloud: aliyun <-> dashscope)
        // populates BOTH Speech and Language Keychain accounts.
        let aliyun = try XCTUnwrap(AIProviderCatalog.entry(id: "aliyun"))
        XCTAssertTrue(aliyun.isDualCapability)
        XCTAssertNil(model.saveProviderKey("sk-qwen-shared", for: aliyun))
        XCTAssertEqual(model.keys.key(KeyAccount.languageModel("dashscope")), "sk-qwen-shared")
        XCTAssertEqual(model.keys.key(KeyAccount.speech("aliyun")), "sk-qwen-shared")
        XCTAssertEqual(model.providerKey(for: aliyun), "sk-qwen-shared")
        XCTAssertEqual(model.configuredProviderAccountsCount, 1)

        // Backward compatibility: legacy key saved only on asr.openai is still visible in Providers Hub.
        let openai = try XCTUnwrap(AIProviderCatalog.entry(id: "openai"))
        XCTAssertNil(model.saveKey("sk-legacy-asr-only", for: KeyAccount.speech("openai")))
        XCTAssertEqual(model.providerKey(for: openai), "sk-legacy-asr-only")
        XCTAssertEqual(model.configuredProviderAccountsCount, 2)
    }

    func testExpandedDirectoryAndRegistryConnectorLifecycle() async throws {
        let model = makeModel(core: FakeOpenAIMCPCore(), keys: MemoryKeyStore())

        XCTAssertEqual(model.builtInConnectors.count, 12)
        let builtInIDs = Set(model.builtInConnectors.map(\.id))
        XCTAssertEqual(builtInIDs, ["notion", "feishu", "lark", "confluence", "linear", "jira", "asana", "github", "todoist", "clickup", "monday", "hubspot"])
        XCTAssertTrue(VoxtConnectorDirectory.presets.allSatisfy { $0.kind != .custom })
        XCTAssertFalse(builtInIDs.contains("stripe"))
        XCTAssertFalse(builtInIDs.contains("supabase"))
        XCTAssertFalse(builtInIDs.contains("slack"))
        XCTAssertTrue(model.customConnectors.isEmpty)
        for cfg in model.builtInConnectors {
            XCTAssertNotNil(cfg.faviconURL, "Missing favicon for \(cfg.id)")
        }

        // Adding a custom MCP server places it in customConnectors, and removing it deletes it cleanly.
        let custom = try await model.addCustomConnector(
            name: "Acme Notes",
            endpoint: "https://mcp.acme.test/mcp",
            authMode: .bearerToken,
            customHeaderName: "Authorization",
            token: "tok-acme"
        )
        XCTAssertEqual(model.customConnectors.count, 1)
        XCTAssertEqual(custom.name, "Acme Notes")

        // Disconnecting a curated connector keeps it in builtInConnectors; removing a custom connector deletes it.
        var jira = try XCTUnwrap(model.connector(id: "jira"))
        jira.connected = true
        model.upsertConnector(jira)
        XCTAssertTrue(model.customConnectors.allSatisfy { $0.id != "jira" })
        model.removeOrDisconnectConnector(id: "jira")
        XCTAssertEqual(model.connector(id: "jira")?.connected, false)

        model.removeOrDisconnectConnector(id: custom.id)
        XCTAssertTrue(model.customConnectors.isEmpty)
    }

    func testMultiAccountProvidersAndCustomOpenAICompatibleSeparation() async throws {
        let keys = MemoryKeyStore()
        let model = makeModel(core: FakeOpenAIMCPCore(), keys: keys)

        // Initially nothing configured -> all catalog entries in Available.
        XCTAssertTrue(model.configuredProviderAccounts.isEmpty)
        XCTAssertTrue(model.availableProviderEntries.contains(where: { $0.id == "openai" }))

        let openai = try XCTUnwrap(AIProviderCatalog.entry(id: "openai"))
        let (acct1, err1) = model.createProviderAccount(for: openai, label: "Personal", apiKey: "sk-personal")
        XCTAssertNil(err1)
        XCTAssertEqual(acct1.id, "openai")
        XCTAssertEqual(keys.key(KeyAccount.languageModel("openai")), "sk-personal")
        XCTAssertEqual(keys.key(KeyAccount.speech("openai")), "sk-personal")

        // Adding a 2nd account for OpenAI allocates "openai-2" with isolated Keychain keys.
        let (acct2, err2) = model.createProviderAccount(for: openai, label: "Work", apiKey: "sk-work")
        XCTAssertNil(err2)
        XCTAssertEqual(acct2.id, "openai-2")
        XCTAssertEqual(keys.key(KeyAccount.languageModel("openai-2")), "sk-work")
        XCTAssertEqual(keys.key(KeyAccount.speech("openai-2")), "sk-work")
        XCTAssertEqual(keys.key(KeyAccount.languageModel("openai")), "sk-personal")
        XCTAssertEqual(SavedProviderProfile.canonicalPreset(for: "openai-2"), "openai")

        // Adding two custom OpenAI-compatible gateways allocates "custom" and "custom-2".
        let (c1, _) = model.createCustomOpenAICompatibleAccount(
            label: "Gateway A",
            llmBaseURL: "https://a.example.test/v1",
            apiKey: "sk-a",
            supportsSpeech: false,
            supportsLanguage: true
        )
        let (c2, _) = model.createCustomOpenAICompatibleAccount(
            label: "Gateway B",
            llmBaseURL: "https://b.example.test/v1",
            apiKey: "sk-b",
            supportsSpeech: true,
            supportsLanguage: true
        )
        XCTAssertEqual(c1.id, "custom")
        XCTAssertEqual(c2.id, "custom-2")
        XCTAssertEqual(model.configuredProviderAccounts.count, 4)
        XCTAssertFalse(model.availableProviderEntries.contains(where: { $0.id == "openai" }))
        XCTAssertEqual(model.configuredSpeechAccounts.map(\.id), ["openai", "openai-2", "custom-2"])
        XCTAssertEqual(model.configuredLanguageAccounts.map(\.id), ["openai", "openai-2", "custom", "custom-2"])

        // Selecting model on 2nd account resolves canonical preset for Go while reading "llm.openai-2".
        model.activateLanguageModel(account: acct2, model: "gpt-4.1-mini")
        let wireProvider = model.settings.languageModel.provider(keys: keys)
        XCTAssertEqual(wireProvider.preset, "openai")
        XCTAssertEqual(wireProvider.key, "sk-work")

        // Removing 2nd account leaves 1st account completely intact.
        model.removeProviderAccount(id: "openai-2")
        XCTAssertNil(keys.key(KeyAccount.languageModel("openai-2")))
        XCTAssertEqual(keys.key(KeyAccount.languageModel("openai")), "sk-personal")
        XCTAssertEqual(model.configuredProviderAccounts.count, 3)
    }

    func testThreeLayerModelCurationPinningAndRecents() throws {
        let keys = MemoryKeyStore()
        let model = makeModel(core: FakeOpenAIMCPCore(), keys: keys)

        let openrouter = try XCTUnwrap(AIProviderCatalog.entry(id: "openrouter"))
        let (acct, err) = model.createProviderAccount(for: openrouter, label: "Main", apiKey: "sk-or-test")
        XCTAssertNil(err)

        // Add custom model ID -> automatically appears in catalog & enabled allowlist.
        model.addCustomModelID("anthropic/claude-sonnet-4", to: acct.id)
        model.addCustomModelID("openai/gpt-5-mini", to: acct.id)
        let refreshed = try XCTUnwrap(model.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        XCTAssertTrue(model.isModelEnabled("anthropic/claude-sonnet-4", on: refreshed))
        XCTAssertTrue(model.enabledLanguageModels(for: refreshed).contains("anthropic/claude-sonnet-4"))

        // Disabling a model removes it from Layer 3 while keeping it in Layer 2 catalog.
        model.setModelEnabled(false, modelID: "openai/gpt-5-mini", accountID: acct.id)
        let afterDisable = try XCTUnwrap(model.configuredProviderAccounts.first(where: { $0.id == acct.id }))
        XCTAssertFalse(model.isModelEnabled("openai/gpt-5-mini", on: afterDisable))
        XCTAssertTrue(model.suggestedLanguageModels(for: afterDisable).contains("openai/gpt-5-mini"))

        // Pinning & activating updates pinned + recents ring buffer cleanly.
        let refKey = AppModel.modelRefKey(accountID: acct.id, modelID: "anthropic/claude-sonnet-4")
        model.togglePinLanguageModel(refKey)
        XCTAssertEqual(model.settings.pinnedLanguageModels, [refKey])
        model.activateLanguageModel(account: afterDisable, model: "anthropic/claude-sonnet-4")
        XCTAssertEqual(model.settings.recentLanguageModels.first, refKey)
        model.togglePinLanguageModel(refKey)
        XCTAssertTrue(model.settings.pinnedLanguageModels.isEmpty)
    }

    func testProviderFirstNavigationAndRetryIndicatorContract() throws {
        let uiRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("../../Sources/VoxtUI")
            .standardized

        let settingsSrc = try String(contentsOf: uiRoot.appendingPathComponent("SettingsView.swift"), encoding: .utf8)
        let subpagesSrc = try String(contentsOf: uiRoot.appendingPathComponent("SettingsSubpages.swift"), encoding: .utf8)
        let providersSrc = try String(contentsOf: uiRoot.appendingPathComponent("ProvidersHubView.swift"), encoding: .utf8)
        let historySrc = try String(contentsOf: uiRoot.appendingPathComponent("HistoryView.swift"), encoding: .utf8)

        // 1. No redundant ModelDefaultsView wrapper or legacy SpeechSettings/LanguageModelSettings views.
        XCTAssertFalse(subpagesSrc.contains("struct ModelDefaultsView"))
        XCTAssertFalse(settingsSrc.contains("ModelDefaultsView("))
        XCTAssertFalse(settingsSrc.contains("struct SpeechSettings:"))
        XCTAssertFalse(settingsSrc.contains("struct LanguageModelSettings:"))

        // 2. Settings Group 2 puts Providers FIRST, followed directly by ActiveSpeechPickerSheet & ActiveLanguagePickerSheet.
        let providersRange = try XCTUnwrap(settingsSrc.range(of: "ProvidersHubView(model: model)"))
        let speechSheetRange = try XCTUnwrap(settingsSrc.range(of: "ActiveSpeechPickerSheet(model: model)"))
        let languageSheetRange = try XCTUnwrap(settingsSrc.range(of: "ActiveLanguagePickerSheet(model: model)"))
        XCTAssertLessThan(providersRange.lowerBound, speechSheetRange.lowerBound)
        XCTAssertLessThan(speechSheetRange.lowerBound, languageSheetRange.lowerBound)

        // 3. ProvidersHubView routes built-in Apple Speech and peer On-Device ANE symmetrically (never legacy SpeechSettings).
        XCTAssertTrue(providersSrc.contains("AppleSpeechProviderDetailView(model: model)"))
        XCTAssertTrue(providersSrc.contains("LocalANEProviderDetailView(model: model)"))
        XCTAssertFalse(providersSrc.contains("SpeechSettings("))
        XCTAssertTrue(settingsSrc.contains("struct AppleSpeechProviderDetailView:"))
        XCTAssertTrue(settingsSrc.contains("struct LocalANEProviderDetailView:"))
        XCTAssertTrue(settingsSrc.contains("struct LocalANEModelsView:"))

        // 4. History swipe-to-retry shows retrying indicator even when showRetry == false, and avoids dark-mode white-on-white tint.
        let unsentFuncRange = try XCTUnwrap(historySrc.range(of: "private func unsentRowContent("))
        let showRetryRange = try XCTUnwrap(historySrc.range(of: "if showRetry {", range: unsentFuncRange.upperBound..<historySrc.endIndex))
        let retryIndicatorRange = try XCTUnwrap(historySrc.range(of: "model.retryingID == take.id", range: unsentFuncRange.upperBound..<historySrc.endIndex))
        XCTAssertLessThan(retryIndicatorRange.lowerBound, showRetryRange.lowerBound, "retrying indicator must render even when showRetry is false")
        let swipeRange = try XCTUnwrap(historySrc.range(of: ".swipeActions(edge: .leading"))
        let swipeSlice = String(historySrc[swipeRange.lowerBound..<historySrc.index(swipeRange.lowerBound, offsetBy: min(400, historySrc.distance(from: swipeRange.lowerBound, to: historySrc.endIndex)))])
        XCTAssertFalse(swipeSlice.contains(".tint(theme.colors.ink.color)"), "swipe retry button must not use white-on-white ink tint in dark mode")

        // 5. No middle-dot AI slop anywhere in VoxtUI Swift sources, no fake pin UI, and no fake circle button in VoiceView empty state.
        let voiceSrc = try String(contentsOf: uiRoot.appendingPathComponent("VoiceView.swift"), encoding: .utf8)
        let pickerSrc = try String(contentsOf: uiRoot.appendingPathComponent("ModelPickerSheet.swift"), encoding: .utf8)
        XCTAssertFalse(pickerSrc.contains("Pinned & recent"))
        XCTAssertFalse(pickerSrc.contains("togglePinSpeechModel"))
        XCTAssertFalse(pickerSrc.contains("togglePinLanguageModel"))
        XCTAssertFalse(voiceSrc.contains("Image(systemName: \"waveform\")\n                    .font(.system(size: 24"))
        XCTAssertTrue(voiceSrc.contains("lineLimit(9)"), "VoiceView latest note card should display multiple readable lines")

        let enumerator = FileManager.default.enumerator(at: uiRoot, includingPropertiesForKeys: nil)
        while let url = enumerator?.nextObject() as? URL {
            guard url.pathExtension == "swift" else { continue }
            let src = try String(contentsOf: url, encoding: .utf8)
            XCTAssertFalse(src.contains("·"), "unexpected middle dot in \(url.lastPathComponent)")
        }
    }

    func testSendingPlainNoteToNotionPreservesNonMeetingViewAndPersistsReceipt() async throws {
        let keys = MemoryKeyStore()
        let fakeCore = FakeOpenAIMCPCore()
        fakeCore.mcpToolsCallResult = MCPToolsCallResult(
            resultJSON: #"{"content":[{"type":"text","text":"{\"url\":\"https://www.notion.so/mock-page-123\"}"}]}"#,
            isError: false,
            unauthorized: false
        )
        let model = makeModel(core: fakeCore, keys: keys)
        let prevDiag = DiagnosticsLog.shared.currentConfig()
        DiagnosticsLog.shared.setConfig(DiagnosticsConfig(enabled: true))
        defer { DiagnosticsLog.shared.setConfig(prevDiag) }

        var notion = try XCTUnwrap(VoxtConnectorDirectory.preset(id: "notion")?.toServerConfig())
        notion.connected = true
        notion.defaultTool = "notion-create-pages"
        notion.discoveredTools = [KotoMCPTool(name: "notion-create-pages", title: "Create pages", description: "Create Notion pages")]
        model.upsertConnector(notion)

        let plainEntry = HistoryEntry(
            id: UUID(),
            date: Date(),
            feature: .transcribe,
            speech: "plain dictation",
            result: "Plain dictation result.",
            title: "Plain Note",
            seconds: 4.0,
            meeting: nil
        )
        _ = try model.historyStore.replace(plainEntry)

        let (receipt, updated) = try await model.sendEntryToConnector(
            entry: plainEntry,
            connectorID: "notion",
            scopeOverride: .transcriptOnly
        )

        XCTAssertEqual(receipt.url, "https://www.notion.so/mock-page-123")
        XCTAssertEqual(updated.meeting?.sentReceipts.count, 1)
        // Crucial: sending a normal dictation to Notion must NOT turn it into a meeting dual-tab view!
        XCTAssertEqual(updated.meeting?.hasMeetingView, false)
        XCTAssertEqual(updated.meeting?.body ?? "", "")

        let reloaded = try XCTUnwrap(model.historyStore.entries().first(where: { $0.id == plainEntry.id }))
        XCTAssertEqual(reloaded.meeting?.hasMeetingView, false)
        XCTAssertEqual(reloaded.meeting?.sentReceipts.first?.url, "https://www.notion.so/mock-page-123")

        // VoiceSession.applySentReceipt must likewise keep hasMeetingView == false for plain notes.
        model.session.applySentReceipt(receipt)
        XCTAssertEqual(model.session.meetingSummary?.hasMeetingView, false)
        XCTAssertEqual(model.session.meetingSummary?.sentReceipts.first?.url, "https://www.notion.so/mock-page-123")

        // DiagnosticsLog must capture MCP send breadcrumbs.
        let names = DiagnosticsLog.shared.events().map(\.name)
        XCTAssertTrue(names.contains("mcp.send.start"))
        XCTAssertTrue(names.contains("mcp.send.ok"))
    }

    func testSaveProviderAccountPreservesDistinctASRKeyWhenLLMKeyUnchanged() throws {
        let keys = MemoryKeyStore()
        let model = makeModel(core: FakeOpenAIMCPCore(), keys: keys)

        model.settings.savedLanguageModels = [
            SavedProviderProfile(id: "custom", preset: "custom", label: "Gateway", endpoint: "https://llm.example.test/v1", model: "gpt-4.1-mini")
        ]
        model.settings.savedSpeechServices = [
            SavedProviderProfile(id: "custom", preset: "custom", label: "Gateway", endpoint: "https://asr.example.test/v1", model: "whisper-1")
        ]
        try keys.setKey("sk-llm", for: KeyAccount.languageModel("custom"))
        try keys.setKey("sk-asr", for: KeyAccount.speech("custom"))

        let hydrated = try XCTUnwrap(model.configuredProviderAccounts.first(where: { $0.id == "custom" }))
        // Pressing Save in ProviderAccountDetailView without changing the shown LLM key must NOT clobber a distinct ASR key.
        XCTAssertNil(model.saveProviderAccount(hydrated, apiKey: "sk-llm"))
        XCTAssertEqual(keys.key(KeyAccount.languageModel("custom")), "sk-llm")
        XCTAssertEqual(keys.key(KeyAccount.speech("custom")), "sk-asr")

        // Explicitly entering a brand-new key still updates both slots.
        XCTAssertNil(model.saveProviderAccount(hydrated, apiKey: "sk-new"))
        XCTAssertEqual(keys.key(KeyAccount.languageModel("custom")), "sk-new")
        XCTAssertEqual(keys.key(KeyAccount.speech("custom")), "sk-new")
    }

    func testCollectDestinationsParsesGenericConnectorIDKeys() {
        let json = """
        {
          "content": [
            {
              "type": "text",
              "text": "{\\"results\\":[{\\"page_id\\":\\"pg-1\\",\\"title\\":\\"Product Notes\\"},{\\"database_id\\":\\"db-2\\",\\"title\\":\\"Weekly Sync\\"},{\\"node_token\\":\\"wk-3\\",\\"title\\":\\"Engineering Wiki\\"},{\\"folder_token\\":\\"fd-4\\",\\"name\\":\\"Inbox Folder\\"},{\\"team_id\\":\\"tm-5\\",\\"name\\":\\"Core Team\\"},{\\"id\\":\\"id-6\\",\\"name\\":\\"Fallback Item\\"}]}"
            }
          ]
        }
        """
        let options = AppModel.parseDestinationOptions(fromMCPResultJSON: json, kind: "generic")
        XCTAssertEqual(options.map(\.id), ["pg-1", "db-2", "wk-3", "fd-4", "tm-5", "id-6"])
        XCTAssertEqual(options.map(\.label), ["Product Notes", "Weekly Sync", "Engineering Wiki", "Inbox Folder", "Core Team", "Fallback Item"])
    }

    func testUpsertConnectedConnectorDoesNotMarkAutoSaveUsedUntilSendOrAutoSaveEnabled() async throws {
        let suite = "voxt.test.connectors.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        defer { defaults.removePersistentDomain(forName: suite) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-conn-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = AppModel(
            core: FakeOpenAIMCPCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )
        var feishu = try XCTUnwrap(VoxtConnectorDirectory.preset(id: "feishu")?.toServerConfig())
        feishu.connected = true
        feishu.defaultTool = "feishu-create-doc"
        feishu.discoveredTools = [KotoMCPTool(name: "feishu-create-doc", title: "Create doc", description: "Create Feishu doc")]
        model.upsertConnector(feishu)

        XCTAssertFalse(model.featureOnboarding.usedIDs.contains(.connectorsAutoSave))
        XCTAssertFalse(model.runtimeUsedFeatures().contains(.connectorsAutoSave))

        let plainEntry = HistoryEntry(feature: .transcribe, speech: "hi", result: "Hi.", seconds: 2.0)
        _ = try model.historyStore.replace(plainEntry)
        _ = try await model.sendEntryToConnector(entry: plainEntry, connectorID: "feishu")
        XCTAssertTrue(model.featureOnboarding.usedIDs.contains(.connectorsAutoSave))
    }

    func testLegacyBuild144CustomKindMigratesToTypedConnectorKinds() {
        let expected: [(String, VoxtConnectorKind)] = [
            ("confluence", .confluence),
            ("asana", .asana),
            ("jira", .jira),
            ("github", .github),
            ("todoist", .todoist),
            ("clickup", .clickup),
            ("monday", .monday),
            ("hubspot", .hubspot),
        ]
        for (id, kind) in expected {
            let legacy = KotoMCPServerConfig(id: id, kind: "custom", name: id, endpoint: "https://example.test/mcp")
            XCTAssertEqual(legacy.voxtKind, kind, "Legacy config for \(id) must resolve to \(kind)")
        }
        let trulyCustom = KotoMCPServerConfig(id: "custom-abc123", kind: "custom", name: "My MCP", endpoint: "https://my.test/mcp")
        XCTAssertEqual(trulyCustom.voxtKind, .custom)
    }

    func testParseDestinationForAllEightNewlyIntegratedConnectors() {
        let confPage = VoxtConnectorDirectory.parseDestination(kind: .confluence, input: "https://acme.atlassian.net/wiki/spaces/ENG/pages/12345/Notes")
        XCTAssertEqual(confPage?.id, "https://acme.atlassian.net|ENG|12345")
        XCTAssertEqual(confPage?.kind, "confluence_space")

        let confSpace = VoxtConnectorDirectory.parseDestination(kind: .confluence, input: "https://acme.atlassian.net/wiki/spaces/ENG")
        XCTAssertEqual(confSpace?.id, "https://acme.atlassian.net|ENG")
        XCTAssertEqual(confSpace?.kind, "confluence_space")

        let jiraBoard = VoxtConnectorDirectory.parseDestination(kind: .jira, input: "https://acme.atlassian.net/jira/software/projects/ENG/boards/1")
        XCTAssertEqual(jiraBoard?.id, "https://acme.atlassian.net|ENG")
        XCTAssertEqual(jiraBoard?.kind, "jira_project")

        let jiraBrowse = VoxtConnectorDirectory.parseDestination(kind: .jira, input: "https://acme.atlassian.net/browse/ENG-42")
        XCTAssertEqual(jiraBrowse?.id, "https://acme.atlassian.net|ENG")
        XCTAssertEqual(jiraBrowse?.kind, "jira_project")

        let jiraRaw = VoxtConnectorDirectory.parseDestination(kind: .jira, input: "ENG")
        XCTAssertEqual(jiraRaw?.id, "ENG")
        XCTAssertEqual(jiraRaw?.kind, "jira_project")

        let asanaProj = VoxtConnectorDirectory.parseDestination(kind: .asana, input: "https://app.asana.com/0/1204567890123456/list")
        XCTAssertEqual(asanaProj?.id, "1204567890123456")
        XCTAssertEqual(asanaProj?.kind, "asana_project")

        let ghURL = VoxtConnectorDirectory.parseDestination(kind: .github, input: "https://github.com/octocat/hello-world/issues")
        XCTAssertEqual(ghURL?.id, "octocat/hello-world")
        XCTAssertEqual(ghURL?.kind, "github_repo")

        let ghSlug = VoxtConnectorDirectory.parseDestination(kind: .github, input: "octocat/hello-world")
        XCTAssertEqual(ghSlug?.id, "octocat/hello-world")
        XCTAssertEqual(ghSlug?.kind, "github_repo")

        XCTAssertNil(VoxtConnectorDirectory.parseDestination(kind: .github, input: "octocat"))

        let todoist = VoxtConnectorDirectory.parseDestination(kind: .todoist, input: "https://app.todoist.com/app/project/work-2345678")
        XCTAssertEqual(todoist?.id, "2345678")
        XCTAssertEqual(todoist?.kind, "project_id")

        let clickup = VoxtConnectorDirectory.parseDestination(kind: .clickup, input: "https://app.clickup.com/12345/v/li/901234567")
        XCTAssertEqual(clickup?.id, "901234567")
        XCTAssertEqual(clickup?.kind, "list_id")

        let monday = VoxtConnectorDirectory.parseDestination(kind: .monday, input: "https://acme.monday.com/boards/9876543210/views/1")
        XCTAssertEqual(monday?.id, "9876543210")
        XCTAssertEqual(monday?.kind, "board_id")

        let hsURL = VoxtConnectorDirectory.parseDestination(kind: .hubspot, input: "https://app.hubspot.com/contacts/123/record/0-3/555666")
        XCTAssertEqual(hsURL?.id, "deal|555666")
        XCTAssertEqual(hsURL?.kind, "hubspot_record")

        let hsRaw = VoxtConnectorDirectory.parseDestination(kind: .hubspot, input: "contact:777")
        XCTAssertEqual(hsRaw?.id, "contact|777")
        XCTAssertEqual(hsRaw?.kind, "hubspot_record")
    }

    private func decodeJSONDict(_ json: String) throws -> [String: Any] {
        let data = try XCTUnwrap(json.data(using: .utf8))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    func testBuildArgumentsJSONForAllEightNewlyIntegratedConnectors() throws {
        let payload = KotoMCPPayload(
            title: "Sprint Review",
            summary: "Shipped Build 145 with 12 connectors.",
            takeaways: ["Zero regressions"],
            todos: ["Monitor battery drain"],
            transcript: "Full spoken transcript here.",
            recordedAt: Date(timeIntervalSince1970: 1_700_000_000),
            scope: .summaryOnly
        )

        // 1. Confluence
        let confTool = KotoMCPTool(
            name: "createConfluencePage",
            inputSchemaJSON: #"{"type":"object","properties":{"cloudId":{"type":"string"},"spaceId":{"type":"string"},"parentId":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["cloudId","spaceId","title","body"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .confluence, tool: confTool, payload: payload, destination: nil))
        let confArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .confluence,
            tool: confTool,
            payload: payload,
            destination: KotoMCPDestination(id: "cloud-1|ENG|12345", label: "ENG", kind: "confluence_space")
        ))
        XCTAssertEqual(confArgs["cloudId"] as? String, "cloud-1")
        XCTAssertEqual(confArgs["spaceId"] as? String, "ENG")
        XCTAssertEqual(confArgs["parentId"] as? String, "12345")
        XCTAssertEqual(confArgs["title"] as? String, "Sprint Review")
        XCTAssertTrue((confArgs["body"] as? String ?? "").contains("Shipped Build 145"))

        // 2. Jira
        let jiraTool = KotoMCPTool(
            name: "createJiraIssue",
            inputSchemaJSON: #"{"type":"object","properties":{"cloudId":{"type":"string"},"projectKey":{"type":"string"},"issueTypeName":{"type":"string"},"summary":{"type":"string"},"description":{"type":"string"}},"required":["cloudId","projectKey","issueTypeName","summary"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .jira, tool: jiraTool, payload: payload, destination: nil))
        let jiraArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .jira,
            tool: jiraTool,
            payload: payload,
            destination: KotoMCPDestination(id: "cloud-1|ENG", label: "ENG", kind: "jira_project")
        ))
        XCTAssertEqual(jiraArgs["cloudId"] as? String, "cloud-1")
        XCTAssertEqual(jiraArgs["projectKey"] as? String, "ENG")
        XCTAssertEqual(jiraArgs["issueTypeName"] as? String, "Task")
        XCTAssertEqual(jiraArgs["summary"] as? String, "Sprint Review")
        XCTAssertTrue((jiraArgs["description"] as? String ?? "").contains("Shipped Build 145"))

        // 3. Asana
        let asanaTool = KotoMCPTool(
            name: "asana_create_task",
            inputSchemaJSON: #"{"type":"object","properties":{"workspace":{"type":"string"},"projects":{"type":"array","items":{"type":"string"}},"name":{"type":"string"},"notes":{"type":"string"}},"required":["workspace","name"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .asana, tool: asanaTool, payload: payload, destination: nil))
        let asanaArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .asana,
            tool: asanaTool,
            payload: payload,
            destination: KotoMCPDestination(id: "ws-1|proj-2", label: "Product", kind: "asana_project")
        ))
        XCTAssertEqual(asanaArgs["workspace"] as? String, "ws-1")
        XCTAssertEqual(asanaArgs["projects"] as? [String], ["proj-2"])
        XCTAssertEqual(asanaArgs["name"] as? String, "Sprint Review")
        XCTAssertTrue((asanaArgs["notes"] as? String ?? "").contains("Shipped Build 145"))

        // 4. GitHub (create_issue & issue_write)
        let ghCreate = KotoMCPTool(
            name: "create_issue",
            inputSchemaJSON: #"{"type":"object","properties":{"owner":{"type":"string"},"repo":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["owner","repo","title"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .github, tool: ghCreate, payload: payload, destination: nil))
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .github, tool: ghCreate, payload: payload, destination: KotoMCPDestination(id: "invalid", label: "invalid", kind: "github_repo")))
        let ghArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .github,
            tool: ghCreate,
            payload: payload,
            destination: KotoMCPDestination(id: "octocat/hello-world", label: "octocat/hello-world", kind: "github_repo")
        ))
        XCTAssertEqual(ghArgs["owner"] as? String, "octocat")
        XCTAssertEqual(ghArgs["repo"] as? String, "hello-world")
        XCTAssertEqual(ghArgs["title"] as? String, "Sprint Review")
        XCTAssertTrue((ghArgs["body"] as? String ?? "").contains("Shipped Build 145"))

        let ghWrite = KotoMCPTool(
            name: "issue_write",
            inputSchemaJSON: #"{"type":"object","properties":{"method":{"type":"string"},"owner":{"type":"string"},"repo":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["method","owner","repo","title"]}"#
        )
        let ghWriteArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .github,
            tool: ghWrite,
            payload: payload,
            destination: KotoMCPDestination(id: "octocat/hello-world", label: "octocat/hello-world", kind: "github_repo")
        ))
        XCTAssertEqual(ghWriteArgs["method"] as? String, "create")
        XCTAssertEqual(ghWriteArgs["owner"] as? String, "octocat")
        XCTAssertEqual(ghWriteArgs["repo"] as? String, "hello-world")

        // 5. Todoist (nested add-tasks + Inbox nil destination + flat add_task)
        let todoistNested = KotoMCPTool(
            name: "add-tasks",
            inputSchemaJSON: #"{"type":"object","properties":{"tasks":{"type":"array","items":{"type":"object"}}},"required":["tasks"]}"#
        )
        let todoistInbox = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(kind: .todoist, tool: todoistNested, payload: payload, destination: nil))
        let inboxTasks = try XCTUnwrap(todoistInbox["tasks"] as? [[String: Any]])
        XCTAssertEqual(inboxTasks.first?["content"] as? String, "Sprint Review")
        XCTAssertNil(inboxTasks.first?["projectId"])

        let todoistProj = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .todoist,
            tool: todoistNested,
            payload: payload,
            destination: KotoMCPDestination(id: "2345678", label: "Work", kind: "project_id")
        ))
        let projTasks = try XCTUnwrap(todoistProj["tasks"] as? [[String: Any]])
        XCTAssertEqual(projTasks.first?["projectId"] as? String, "2345678")

        let todoistFlat = KotoMCPTool(
            name: "add_task",
            inputSchemaJSON: #"{"type":"object","properties":{"content":{"type":"string"},"description":{"type":"string"},"project_id":{"type":"string"}},"required":["content"]}"#
        )
        let todoistFlatArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .todoist,
            tool: todoistFlat,
            payload: payload,
            destination: KotoMCPDestination(id: "2345678", label: "Work", kind: "project_id")
        ))
        XCTAssertEqual(todoistFlatArgs["content"] as? String, "Sprint Review")
        XCTAssertEqual(todoistFlatArgs["project_id"] as? String, "2345678")

        // 6. ClickUp
        let clickupTool = KotoMCPTool(
            name: "clickup_create_task",
            inputSchemaJSON: #"{"type":"object","properties":{"list_id":{"type":"string"},"name":{"type":"string"},"description":{"type":"string"}},"required":["list_id","name"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .clickup, tool: clickupTool, payload: payload, destination: nil))
        let clickupArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .clickup,
            tool: clickupTool,
            payload: payload,
            destination: KotoMCPDestination(id: "901234567", label: "Backlog", kind: "list_id")
        ))
        XCTAssertEqual(clickupArgs["list_id"] as? String, "901234567")
        XCTAssertEqual(clickupArgs["name"] as? String, "Sprint Review")
        XCTAssertTrue((clickupArgs["description"] as? String ?? "").contains("Shipped Build 145"))

        // 7. monday.com (integer board_id)
        let mondayTool = KotoMCPTool(
            name: "create_item",
            inputSchemaJSON: #"{"type":"object","properties":{"board_id":{"type":"integer"},"item_name":{"type":"string"}},"required":["board_id","item_name"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .monday, tool: mondayTool, payload: payload, destination: nil))
        let mondayArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .monday,
            tool: mondayTool,
            payload: payload,
            destination: KotoMCPDestination(id: "9876543210", label: "Roadmap", kind: "board_id")
        ))
        XCTAssertEqual(mondayArgs["board_id"] as? Int, 9876543210)
        XCTAssertEqual(mondayArgs["item_name"] as? String, "Sprint Review")

        // 8. HubSpot
        let hsTool = KotoMCPTool(
            name: "create_note",
            inputSchemaJSON: #"{"type":"object","properties":{"noteBody":{"type":"string"},"associatedObjectType":{"type":"string"},"associatedObjectId":{"type":"string"}},"required":["noteBody","associatedObjectType","associatedObjectId"]}"#
        )
        XCTAssertThrowsError(try VoxtConnectorDirectory.buildArgumentsJSON(kind: .hubspot, tool: hsTool, payload: payload, destination: nil))
        let hsArgs = try decodeJSONDict(VoxtConnectorDirectory.buildArgumentsJSON(
            kind: .hubspot,
            tool: hsTool,
            payload: payload,
            destination: KotoMCPDestination(id: "deal|555666", label: "Acme Deal", kind: "hubspot_record")
        ))
        XCTAssertEqual(hsArgs["associatedObjectType"] as? String, "deal")
        XCTAssertEqual(hsArgs["associatedObjectId"] as? String, "555666")
        XCTAssertTrue((hsArgs["noteBody"] as? String ?? "").contains("Shipped Build 145"))
    }

    func testEndToEndDiscoveryAutoSelectAndSendForAllEightConnectors() async throws {
        let suite = "voxt.test.all12.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.removePersistentDomain(forName: suite)
        defer { defaults.removePersistentDomain(forName: suite) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-all12-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = FakeOpenAIMCPCore()
        let keys = MemoryKeyStore()
        let model = AppModel(
            core: core,
            keys: keys,
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        func configure(_ id: String, tools: [KotoMCPTool], defaultTool: String) throws {
            var cfg = try XCTUnwrap(VoxtConnectorDirectory.preset(id: id)?.toServerConfig())
            cfg.connected = true
            cfg.defaultTool = defaultTool
            cfg.discoveredTools = tools
            model.upsertConnector(cfg)
        }

        // Discovery responses for all 8 kinds
        core.mcpToolsCallHandler = { req in
            switch req.toolName {
            case "getAccessibleAtlassianResources":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"[{\"id\":\"cloud-42\",\"name\":\"Acme Cloud\"}]"}]}"#)
            case "getConfluenceSpaces":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"results\":[{\"id\":\"sp-1\",\"key\":\"ENG\",\"name\":\"Engineering\"}]}"}]}"#)
            case "getVisibleJiraProjects":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"values\":[{\"key\":\"ENG\",\"name\":\"Engineering Jira\"}]}"}]}"#)
            case "asana_list_workspaces":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"data\":[{\"gid\":\"ws-9\",\"name\":\"Acme WS\"}]}"}]}"#)
            case "asana_search_projects":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"data\":[{\"gid\":\"proj-7\",\"name\":\"Mobile\"}]}"}]}"#)
            case "get_me":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"login\":\"octocat\"}"}]}"#)
            case "search_repositories":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"items\":[{\"full_name\":\"octocat/voxt-ios\"}]}"}]}"#)
            case "find-projects":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"projects\":[{\"id\":\"td-1\",\"name\":\"Inbox\"}]}"}]}"#)
            case "clickup_get_workspace_hierarchy":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"spaces\":[{\"lists\":[{\"id\":\"cu-1\",\"name\":\"Sprint\"}]}]}"}]}"#)
            case "get_boards":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"boards\":[{\"id\":9876543210,\"name\":\"Product Roadmap\"}]}"}]}"#)
            case "search_crm_objects":
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"results\":[{\"id\":\"555\",\"properties\":{\"dealname\":\"Acme Renewal\"}}]}"}]}"#)
            default:
                return MCPToolsCallResult(resultJSON: #"{"content":[{"type":"text","text":"{\"url\":\"https://example.test/created/\#(req.toolName)\"}"}]}"#)
            }
        }

        // Configure each connector with discovery + write tools
        try configure("confluence", tools: [
            KotoMCPTool(name: "getAccessibleAtlassianResources", readOnlyHint: true),
            KotoMCPTool(name: "getConfluenceSpaces", readOnlyHint: true),
            KotoMCPTool(name: "createConfluencePage", inputSchemaJSON: #"{"type":"object","properties":{"cloudId":{"type":"string"},"spaceId":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["cloudId","spaceId","title","body"]}"#),
        ], defaultTool: "createConfluencePage")

        try configure("jira", tools: [
            KotoMCPTool(name: "getAccessibleAtlassianResources", readOnlyHint: true),
            KotoMCPTool(name: "getVisibleJiraProjects", readOnlyHint: true),
            KotoMCPTool(name: "createJiraIssue", inputSchemaJSON: #"{"type":"object","properties":{"cloudId":{"type":"string"},"projectKey":{"type":"string"},"issueTypeName":{"type":"string"},"summary":{"type":"string"},"description":{"type":"string"}},"required":["cloudId","projectKey","issueTypeName","summary"]}"#),
        ], defaultTool: "createJiraIssue")

        try configure("asana", tools: [
            KotoMCPTool(name: "asana_list_workspaces", readOnlyHint: true),
            KotoMCPTool(name: "asana_search_projects", readOnlyHint: true),
            KotoMCPTool(name: "asana_create_task", inputSchemaJSON: #"{"type":"object","properties":{"workspace":{"type":"string"},"projects":{"type":"array"},"name":{"type":"string"},"notes":{"type":"string"}},"required":["workspace","name"]}"#),
        ], defaultTool: "asana_create_task")

        try configure("github", tools: [
            KotoMCPTool(name: "get_me", readOnlyHint: true),
            KotoMCPTool(name: "search_repositories", readOnlyHint: true),
            KotoMCPTool(name: "create_issue", inputSchemaJSON: #"{"type":"object","properties":{"owner":{"type":"string"},"repo":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["owner","repo","title"]}"#),
        ], defaultTool: "create_issue")

        try configure("todoist", tools: [
            KotoMCPTool(name: "find-projects", readOnlyHint: true),
            KotoMCPTool(name: "add-tasks", inputSchemaJSON: #"{"type":"object","properties":{"tasks":{"type":"array"}},"required":["tasks"]}"#),
        ], defaultTool: "add-tasks")

        try configure("clickup", tools: [
            KotoMCPTool(name: "clickup_get_workspace_hierarchy", readOnlyHint: true),
            KotoMCPTool(name: "clickup_create_task", inputSchemaJSON: #"{"type":"object","properties":{"list_id":{"type":"string"},"name":{"type":"string"},"description":{"type":"string"}},"required":["list_id","name"]}"#),
        ], defaultTool: "clickup_create_task")

        try configure("monday", tools: [
            KotoMCPTool(name: "get_boards", readOnlyHint: true),
            KotoMCPTool(name: "create_item", inputSchemaJSON: #"{"type":"object","properties":{"board_id":{"type":"integer"},"item_name":{"type":"string"}},"required":["board_id","item_name"]}"#),
        ], defaultTool: "create_item")

        try configure("hubspot", tools: [
            KotoMCPTool(name: "search_crm_objects", readOnlyHint: true),
            KotoMCPTool(name: "create_note", inputSchemaJSON: #"{"type":"object","properties":{"noteBody":{"type":"string"},"associatedObjectType":{"type":"string"},"associatedObjectId":{"type":"string"}},"required":["noteBody","associatedObjectType","associatedObjectId"]}"#),
        ], defaultTool: "create_note")

        // Verify destination discovery across all 8 connectors
        let confOpts = try await model.fetchConnectorDestinations(connectorID: "confluence")
        XCTAssertEqual(confOpts.first?.id, "cloud-42|sp-1")
        let jiraOpts = try await model.fetchConnectorDestinations(connectorID: "jira")
        XCTAssertEqual(jiraOpts.first?.id, "cloud-42|ENG")
        let asanaOpts = try await model.fetchConnectorDestinations(connectorID: "asana")
        XCTAssertEqual(asanaOpts.first?.id, "ws-9|proj-7")
        let ghOpts = try await model.fetchConnectorDestinations(connectorID: "github")
        XCTAssertEqual(ghOpts.first?.id, "octocat/voxt-ios")
        let todoOpts = try await model.fetchConnectorDestinations(connectorID: "todoist")
        XCTAssertEqual(todoOpts.first?.id, "td-1")
        let cuOpts = try await model.fetchConnectorDestinations(connectorID: "clickup")
        XCTAssertEqual(cuOpts.first?.id, "cu-1")
        let monOpts = try await model.fetchConnectorDestinations(connectorID: "monday")
        XCTAssertEqual(monOpts.first?.id, "9876543210")
        let hsOpts = try await model.fetchConnectorDestinations(connectorID: "hubspot")
        XCTAssertEqual(hsOpts.first?.id, "deal|555")
        XCTAssertEqual(hsOpts.first?.label, "Acme Renewal")

        // Verify refreshConnectorTools auto-selects single discovered destination for Jira & ClickUp
        core.mcpToolsListHandler = { _ in
            MCPToolsListResult(serverName: "Jira MCP", tools: [
                MCPToolWire(name: "getAccessibleAtlassianResources", readOnlyHint: true),
                MCPToolWire(name: "getVisibleJiraProjects", readOnlyHint: true),
                MCPToolWire(name: "createJiraIssue", inputSchemaJSON: #"{"type":"object","properties":{"cloudId":{"type":"string"},"projectKey":{"type":"string"},"issueTypeName":{"type":"string"},"summary":{"type":"string"},"description":{"type":"string"}},"required":["cloudId","projectKey","issueTypeName","summary"]}"#),
            ])
        }
        var jiraCfg = try XCTUnwrap(model.connector(id: "jira"))
        jiraCfg.destination = nil
        model.upsertConnector(jiraCfg)
        let refreshedJira = try await model.refreshConnectorTools(id: "jira")
        XCTAssertEqual(refreshedJira.destination?.id, "cloud-42|ENG")

        // Assign discovered destinations and send end-to-end for all 8
        let destMap: [String: ConnectorDestinationOption] = [
            "confluence": confOpts[0],
            "jira": jiraOpts[0],
            "asana": asanaOpts[0],
            "github": ghOpts[0],
            "todoist": todoOpts[0],
            "clickup": cuOpts[0],
            "monday": monOpts[0],
            "hubspot": hsOpts[0],
        ]
        var entry = HistoryEntry(feature: .transcribe, speech: "Discuss Q1 plan", result: "Aligned on Q1 plan.", title: "Q1 Planning", seconds: 12.0)
        _ = try model.historyStore.replace(entry)

        for (id, opt) in destMap.sorted(by: { $0.key < $1.key }) {
            var cfg = try XCTUnwrap(model.connector(id: id))
            cfg.destination = opt.asDestination
            model.upsertConnector(cfg)
            let (receipt, updated) = try await model.sendEntryToConnector(entry: entry, connectorID: id)
            entry = updated
            XCTAssertNotNil(receipt.url, "Missing receipt URL for \(id)")
            XCTAssertTrue(receipt.url?.hasPrefix("https://example.test/created/") == true, "Unexpected receipt URL for \(id): \(receipt.url ?? "nil")")
        }
        XCTAssertEqual(entry.meeting?.sentReceipts.count, 8)
    }
}
