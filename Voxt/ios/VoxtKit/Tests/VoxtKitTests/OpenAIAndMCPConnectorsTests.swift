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
        MCPToolsListResult(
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
        if requireRefreshOnce && request.headers?["Authorization"] == "Bearer tok_initial" {
            return MCPToolsCallResult(unauthorized: true)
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
}
