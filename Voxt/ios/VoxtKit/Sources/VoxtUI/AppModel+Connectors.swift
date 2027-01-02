import Foundation
import KotoSessionKit
import VoxtKit

/// Stored in Keychain (`KeyAccount.mcp(id)`) so all connector secrets stay out of `AppSettings`.
private struct StoredMCPSecret: Codable {
    var oauth: MCPOAuthTokenBundle?
    var token: String?
}

/// Discovered destination candidate (e.g. a Linear Team or Notion Page).
public struct ConnectorDestinationOption: Identifiable, Hashable, Sendable {
    public var id: String
    public var label: String
    public var kind: String

    public init(id: String, label: String, kind: String) {
        self.id = id
        self.label = label
        self.kind = kind
    }

    public var asDestination: KotoMCPDestination {
        KotoMCPDestination(id: id, label: label, kind: kind)
    }
}

public enum ConnectorSendError: LocalizedError {
    case notConnected(String)
    case missingTool(String)
    case needsReconnect(String)
    case serverError(String)

    public var errorDescription: String? {
        switch self {
        case let .notConnected(name):
            return L("%@ is not connected.", name)
        case let .missingTool(name):
            return L("No writable action found on %@.", name)
        case let .needsReconnect(name):
            return L("%@ session expired. Reconnect to continue.", name)
        case let .serverError(msg):
            return msg
        }
    }
}

@MainActor
extension AppModel {
    // MARK: - OpenAI (ChatGPT / Codex) Multi-Account OAuth

    public var isCodexSelected: Bool {
        SavedProviderProfile.canonicalPreset(for: settings.languageModel.preset) == "codex"
    }

    public var codexKeychainItem: String {
        (keys.key(KeyAccount.languageModel("codex")) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func codexKeychainItem(for accountID: String) -> String {
        (keys.key(KeyAccount.languageModel(accountID)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public func refreshCodexAuthStatus() async {
        // Refresh default slot plus any additional codex-N accounts.
        let codexIDs = Array(Set(["codex"] + settings.providerAccounts.filter { $0.providerID == "codex" }.map(\.id)))
        var anySignedIn = false
        var primaryEmail = ""
        var needsReconnect = Set<String>()

        for id in codexIDs.sorted() {
            let item = codexKeychainItem(for: id)
            guard !item.isEmpty else {
                if settings.providerAccounts.contains(where: { $0.id == id && $0.providerID == "codex" }) {
                    needsReconnect.insert(id)
                }
                continue
            }
            if let status = try? await core.codexAuthStatus(CodexAuthStatusRequest(item: item)) {
                if status.signedIn {
                    anySignedIn = true
                    let email = status.email ?? ""
                    let acctUID = status.accountID ?? ""
                    if primaryEmail.isEmpty && !email.isEmpty {
                        primaryEmail = email
                    }
                    if let idx = settings.providerAccounts.firstIndex(where: { $0.id == id }) {
                        if !email.isEmpty { settings.providerAccounts[idx].email = email }
                        if !acctUID.isEmpty { settings.providerAccounts[idx].accountUID = acctUID }
                    }
                } else {
                    needsReconnect.insert(id)
                }
            }
        }
        codexNeedsReconnectAccountIDs = needsReconnect
        codexSignedIn = anySignedIn
        codexEmail = primaryEmail
    }

    public func markCodexAccountNeedsReconnect(id: String, needsReconnect: Bool) {
        if needsReconnect {
            codexNeedsReconnectAccountIDs.insert(id)
        } else {
            codexNeedsReconnectAccountIDs.remove(id)
        }
    }

    public func persistRotatedLanguageModelKey(_ rotated: String?, preset: String) {
        guard let rotated, !rotated.isEmpty else { return }
        _ = saveKey(rotated, for: KeyAccount.languageModel(preset))
        if SavedProviderProfile.canonicalPreset(for: preset) == "codex" {
            Task { await refreshCodexAuthStatus() }
        }
    }

    /// Starts in-app OpenAI Sign-In via loopback callback.
    /// Uses cookie-isolated ephemeral `ASWebAuthenticationSession` + `prompt=login` when adding
    /// an additional account (`forceFreshLogin == true` or another ChatGPT account already exists)
    /// so Safari cookies never silently re-authorize Account #1.
    @discardableResult
    public func startOpenAISignIn(
        targetAccountID: String? = nil,
        label: String = "",
        forceFreshLogin: Bool = false
    ) async throws -> String {
        let shouldIsolate = forceFreshLogin || (!configuredCodexAccounts.isEmpty && targetAccountID == nil)
        var existingClientID: String?
        if let targetAccountID {
            let item = codexKeychainItem(for: targetAccountID)
            if !item.isEmpty,
               let status = try? await core.codexAuthStatus(CodexAuthStatusRequest(item: item)),
               let cid = status.clientID,
               !cid.isEmpty {
                existingClientID = cid
            }
        }
        let started = try await core.codexAuthStart(
            CodexAuthStartRequest(
                promptLogin: shouldIsolate,
                hostID: openAIHostID,
                existingClientID: existingClientID,
                appName: "Voxt"
            )
        )
        pendingCodexSession = started
        guard let url = URL(string: started.authorizeURL) else {
            throw CoreError(code: CoreError.config, message: L("Invalid authorization URL."))
        }
        let presented = OAuthBrowserPresenter.shared.present(url: url, ephemeral: shouldIsolate) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let sid = self.pendingCodexSession?.sessionID else { return }
                try? await self.core.codexAuthCancel(CodexAuthCancelRequest(sessionID: sid))
            }
        }
        guard presented else {
            throw CoreError(code: CoreError.cancelled, message: L("Browser unavailable. Paste the callback link instead."))
        }
        defer {
            OAuthBrowserPresenter.shared.dismiss(notify: false)
        }
        let result = try await core.codexAuthWait(CodexAuthWaitRequest(sessionID: started.sessionID))
        return applyCodexAuthResult(result, targetAccountID: targetAccountID, label: label)
    }

    /// Completes OpenAI Sign-In when the user pastes a callback URL or authorization code manually.
    @discardableResult
    public func exchangeOpenAICallback(
        _ input: String,
        targetAccountID: String? = nil,
        label: String = ""
    ) async throws -> String {
        var req = CodexAuthExchangeRequest(input: input, hostID: openAIHostID)
        if let pending = pendingCodexSession {
            req.sessionID = pending.sessionID
            req.redirectURI = pending.redirectURI
            req.state = pending.state
            req.verifier = pending.verifier
            req.hostID = pending.hostID ?? openAIHostID
            req.mode = pending.mode
        }
        let result = try await core.codexAuthExchange(req)
        OAuthBrowserPresenter.shared.dismiss(notify: false)
        return applyCodexAuthResult(result, targetAccountID: targetAccountID, label: label)
    }

    // MARK: - OpenRouter OAuth 2.0 PKCE

    @discardableResult
    public func startOpenRouterSignIn(
        targetAccountID: String? = nil,
        label: String = "",
        forceFreshLogin: Bool = false
    ) async throws -> String {
        let started = try await core.providerAuthStart(
            ProviderAuthStartRequest(provider: "openrouter", promptLogin: forceFreshLogin)
        )
        pendingProviderAuthSession = started
        guard let url = URL(string: started.authorizeURL) else {
            throw CoreError(code: CoreError.config, message: L("Invalid authorization URL."))
        }
        let presented = OAuthBrowserPresenter.shared.present(url: url, ephemeral: forceFreshLogin) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let sid = self.pendingProviderAuthSession?.sessionID else { return }
                try? await self.core.providerAuthCancel(ProviderAuthCancelRequest(sessionID: sid))
            }
        }
        guard presented else {
            throw CoreError(code: CoreError.cancelled, message: L("Browser unavailable. Paste the callback link instead."))
        }
        defer {
            OAuthBrowserPresenter.shared.dismiss(notify: false)
        }
        let result = try await core.providerAuthWait(ProviderAuthWaitRequest(sessionID: started.sessionID))
        return applyOpenRouterAuthResult(result, targetAccountID: targetAccountID, label: label)
    }

    @discardableResult
    public func exchangeOpenRouterCallback(
        _ input: String,
        targetAccountID: String? = nil,
        label: String = ""
    ) async throws -> String {
        var req = ProviderAuthExchangeRequest(provider: "openrouter", input: input)
        if let pending = pendingProviderAuthSession {
            req.sessionID = pending.sessionID
            req.state = pending.state
            req.verifier = pending.verifier
        }
        let result = try await core.providerAuthExchange(req)
        OAuthBrowserPresenter.shared.dismiss(notify: false)
        return applyOpenRouterAuthResult(result, targetAccountID: targetAccountID, label: label)
    }

    @discardableResult
    func applyOpenRouterAuthResult(
        _ result: ProviderAuthResult,
        targetAccountID: String? = nil,
        label: String = ""
    ) -> String {
        let key = result.secret.trimmingCharacters(in: .whitespacesAndNewlines)
        pendingProviderAuthSession = nil
        guard !key.isEmpty else { return "" }
        let entry = AIProviderCatalog.entry(id: "openrouter") ?? AIProviderEntry(
            id: "openrouter",
            displayName: "OpenRouter",
            glyph: "OR",
            websiteDomain: "openrouter.ai",
            speechPresetID: "openrouter",
            llmPresetID: "openrouter",
            supportsOAuthSignIn: true
        )
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedAccount: ProviderAccount
        if let targetID = targetAccountID,
           var existing = settings.providerAccounts.first(where: { $0.id == targetID }) {
            if !cleanLabel.isEmpty { existing.label = cleanLabel }
            _ = saveProviderAccount(existing, apiKey: key)
            resolvedAccount = existing
        } else {
            let existingIDs = Set(configuredProviderAccounts.map(\.id))
            let hasDefault = existingIDs.contains("openrouter")
            if !hasDefault && targetAccountID == nil {
                resolvedAccount = createProviderAccount(for: entry, label: cleanLabel, apiKey: key).account
            } else if let targetID = targetAccountID, !targetID.isEmpty {
                let acct = ProviderAccount(
                    id: targetID,
                    providerID: "openrouter",
                    label: cleanLabel,
                    supportsSpeech: entry.speechPresetID != nil,
                    supportsLanguage: entry.llmPresetID != nil
                )
                _ = saveProviderAccount(acct, apiKey: key)
                resolvedAccount = acct
            } else {
                resolvedAccount = createProviderAccount(for: entry, label: cleanLabel, apiKey: key).account
            }
        }
        // Never hijack an already-configured active LLM when signing in to OpenRouter.
        if !isActiveLanguageModelConfigured {
            pendingModelReselection = .language
        }
        objectWillChange.send()
        return key
    }

    public func signOutOpenAI(accountID: String = "codex") {
        removeProviderAccount(id: accountID)
        let remaining = configuredCodexAccounts
        codexSignedIn = !remaining.isEmpty
        codexEmail = remaining.first?.email ?? ""
        pendingCodexSession = nil
        objectWillChange.send()
    }

    @discardableResult
    func applyCodexAuthResult(
        _ result: CodexAuthResult,
        targetAccountID: String? = nil,
        label: String = ""
    ) -> String {
        let email = (result.email ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let acctUID = (result.accountID ?? "").trimmingCharacters(in: .whitespacesAndNewlines)

        // Resolve target slot: explicit target -> deduplicate matching accountUID/email -> next free codex slot.
        let slotID: String
        if let explicit = targetAccountID, !explicit.isEmpty {
            slotID = explicit
        } else if !acctUID.isEmpty,
                  let matched = configuredCodexAccounts.first(where: { $0.accountUID == acctUID }) {
            slotID = matched.id
        } else if !email.isEmpty,
                  let matched = configuredCodexAccounts.first(where: { $0.email.caseInsensitiveCompare(email) == .orderedSame }) {
            slotID = matched.id
        } else {
            let existingIDs = Set(configuredProviderAccounts.map(\.id))
            slotID = SavedProviderProfile.nextSlotID(base: "codex", existingIDs: existingIDs)
        }

        let existing = settings.providerAccounts.first(where: { $0.id == slotID })
        let resolvedLabel = !label.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? label.trimmingCharacters(in: .whitespacesAndNewlines)
            : (existing?.label ?? "")
        let account = ProviderAccount(
            id: slotID,
            providerID: "codex",
            label: resolvedLabel,
            email: email.isEmpty ? (existing?.email ?? "") : email,
            accountUID: acctUID.isEmpty ? (existing?.accountUID ?? "") : acctUID,
            supportsSpeech: false,
            supportsLanguage: true,
            credentialRef: ProviderCredentialRef(
                credID: KeyAccount.languageModel(slotID),
                kind: "oauth_token",
                syncPolicy: .deviceLocal
            )
        )
        _ = saveProviderAccount(account, apiKey: result.item)
        codexNeedsReconnectAccountIDs.remove(slotID)
        codexSignedIn = true
        if !email.isEmpty || codexEmail.isEmpty {
            codexEmail = email
        }
        pendingCodexSession = nil

        // Never hijack an already-configured active LLM when signing in to ChatGPT.
        if !isActiveLanguageModelConfigured {
            pendingModelReselection = .language
        }
        objectWillChange.send()
        return email
    }

    // MARK: - Connected Apps & Custom MCP Servers

    /// Curated voice-note & meeting destinations owned by Voxt (7 focused apps) merged with user state.
    public var builtInConnectors: [KotoMCPServerConfig] {
        VoxtConnectorDirectory.presets.map { preset in
            if let saved = settings.connectors.first(where: { $0.id == preset.id }) {
                return saved
            }
            return preset.toServerConfig()
        }
    }

    /// User-added custom remote MCP servers (excluding Voxt's curated preset IDs).
    public var customConnectors: [KotoMCPServerConfig] {
        let curatedIDs = Set(VoxtConnectorDirectory.presets.map(\.id))
        return settings.connectors.filter { !curatedIDs.contains($0.id) }
    }

    /// All currently connected apps (built-in + custom).
    public var connectedConnectors: [KotoMCPServerConfig] {
        (builtInConnectors + customConnectors).filter(\.connected)
    }

    public func connector(id: String) -> KotoMCPServerConfig? {
        if let existing = settings.connectors.first(where: { $0.id == id }) {
            return existing
        }
        if let preset = VoxtConnectorDirectory.preset(id: id) {
            return preset.toServerConfig()
        }
        return nil
    }

    public func upsertConnector(_ config: KotoMCPServerConfig) {
        guard !isScopeLocked(.mcpServers) else { return }
        if let idx = settings.connectors.firstIndex(where: { $0.id == config.id }) {
            settings.connectors[idx] = config
        } else {
            settings.connectors.append(config)
        }
        saveNow()
    }

    public func removeOrDisconnectConnector(id: String) {
        guard !isScopeLocked(.mcpServers) else { return }
        _ = saveKey("", for: KeyAccount.mcp(id))
        pendingMCPSessions.removeValue(forKey: id)
        if let idx = settings.connectors.firstIndex(where: { $0.id == id }) {
            let isCurated = VoxtConnectorDirectory.preset(id: id) != nil
            if !isCurated {
                settings.connectors.remove(at: idx)
            } else {
                settings.connectors[idx].connected = false
                settings.connectors[idx].needsReconnect = false
                settings.connectors[idx].accountLabel = ""
                settings.connectors[idx].discoveredTools = []
            }
            saveNow()
        }
    }

    public func addCustomConnector(
        name: String,
        endpoint: String,
        authMode: KotoMCPAuthMode,
        customHeaderName: String,
        token: String
    ) async throws -> KotoMCPServerConfig {
        guard !isScopeLocked(.mcpServers) else {
            throw ConnectorSendError.serverError(L("Disabled by your organization's policy."))
        }
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanURL = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let id = "custom-\(UUID().uuidString.prefix(8).lowercased())"
        var config = KotoMCPServerConfig(
            id: id,
            kind: "custom",
            name: cleanName.isEmpty ? (URL(string: cleanURL)?.host ?? "MCP") : cleanName,
            endpoint: cleanURL,
            authMode: authMode,
            customHeaderName: customHeaderName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "Authorization"
                : customHeaderName.trimmingCharacters(in: .whitespacesAndNewlines),
            connected: false
        )
        upsertConnector(config)
        do {
            if authMode == .oauth {
                return try await connectConnectorOAuth(id: id)
            }
            try saveConnectorToken(token, for: id)
            config = try await refreshConnectorTools(id: id)
            return config
        } catch {
            removeOrDisconnectConnector(id: id)
            throw error
        }
    }

    /// Runs 1-tap RFC 9728 / 8414 / 7591 OAuth 2.1 + PKCE loopback login for any connector.
    @discardableResult
    public func connectConnectorOAuth(id: String) async throws -> KotoMCPServerConfig {
        guard !isScopeLocked(.mcpServers) else {
            throw CoreError(code: CoreError.config, message: managedOrganizationNotice ?? L("This setting is managed by your organization and cannot be changed."))
        }
        guard var config = connector(id: id) else {
            throw ConnectorSendError.notConnected(id)
        }
        DiagnosticsLog.shared.record(.connector, "mcp.oauth.start", fields: [
            "connector": config.id,
            "kind": config.kind
        ])
        let existingBundle = loadMCPSecret(for: id)?.oauth
        let started: MCPOAuthStartResult
        do {
            started = try await core.mcpOAuthStart(
                MCPOAuthStartRequest(endpoint: config.endpoint, clientName: "Voxt iOS", clientID: existingBundle?.clientID)
            )
        } catch {
            DiagnosticsLog.shared.record(.connector, "mcp.oauth.error", fields: [
                "connector": config.id,
                "stage": "start",
                "error": error.localizedDescription
            ])
            throw error
        }
        pendingMCPSessions[id] = started
        guard let url = URL(string: started.authorizeURL) else {
            throw CoreError(code: CoreError.config, message: L("Invalid authorization URL."))
        }
        let presented = OAuthBrowserPresenter.shared.present(url: url) { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, let sid = self.pendingMCPSessions[id]?.sessionID else { return }
                try? await self.core.mcpOAuthCancel(MCPOAuthCancelRequest(sessionID: sid))
            }
        }
        guard presented else {
            throw CoreError(code: CoreError.cancelled, message: L("Browser unavailable. Paste the callback link instead."))
        }
        defer {
            OAuthBrowserPresenter.shared.dismiss(notify: false)
        }
        let tokens: MCPOAuthTokenBundle
        do {
            tokens = try await core.mcpOAuthWait(MCPOAuthWaitRequest(sessionID: started.sessionID))
        } catch {
            DiagnosticsLog.shared.record(.connector, "mcp.oauth.error", fields: [
                "connector": config.id,
                "stage": "wait",
                "error": error.localizedDescription
            ])
            throw error
        }
        pendingMCPSessions.removeValue(forKey: id)
        config.authMode = .oauth
        upsertConnector(config)
        try saveMCPSecret(StoredMCPSecret(oauth: tokens, token: nil), for: id)
        DiagnosticsLog.shared.record(.connector, "mcp.oauth.ok", fields: [
            "connector": config.id,
            "kind": config.kind
        ])
        return try await refreshConnectorTools(id: id)
    }

    /// Manual fallback when user pastes the redirect URL or code for an MCP OAuth flow.
    @discardableResult
    public func exchangeConnectorOAuthCallback(id: String, input: String) async throws -> KotoMCPServerConfig {
        guard !isScopeLocked(.mcpServers) else {
            throw CoreError(code: CoreError.config, message: managedOrganizationNotice ?? L("This setting is managed by your organization and cannot be changed."))
        }
        guard var config = connector(id: id) else {
            throw ConnectorSendError.notConnected(id)
        }
        var req = MCPOAuthExchangeRequest(input: input)
        if let pending = pendingMCPSessions[id] {
            req.sessionID = pending.sessionID
            req.tokenEndpoint = pending.tokenEndpoint
            req.clientID = pending.clientID
            req.clientSecret = pending.clientSecret
            req.redirectURI = pending.redirectURI
            req.state = pending.state
            req.verifier = pending.verifier
            req.resource = pending.resource
        }
        let tokens = try await core.mcpOAuthExchange(req)
        pendingMCPSessions.removeValue(forKey: id)
        OAuthBrowserPresenter.shared.dismiss(notify: false)
        config.authMode = .oauth
        upsertConnector(config)
        try saveMCPSecret(StoredMCPSecret(oauth: tokens, token: nil), for: id)
        return try await refreshConnectorTools(id: id)
    }

    /// Connects or updates a connector using a Bearer token or custom header (e.g. `X-Lark-MCP-UAT`).
    @discardableResult
    public func connectConnectorWithToken(
        id: String,
        token: String,
        authMode: KotoMCPAuthMode,
        customHeaderName: String
    ) async throws -> KotoMCPServerConfig {
        guard !isScopeLocked(.mcpServers) else {
            throw CoreError(code: CoreError.config, message: managedOrganizationNotice ?? L("This setting is managed by your organization and cannot be changed."))
        }
        guard var config = connector(id: id) else {
            throw ConnectorSendError.notConnected(id)
        }
        config.authMode = authMode
        if !customHeaderName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            config.customHeaderName = customHeaderName.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        upsertConnector(config)
        try saveConnectorToken(token, for: id)
        return try await refreshConnectorTools(id: id)
    }

    /// Connects, discovers tools via `tools/list`, auto-selects best write tool, and fetches Linear teams when applicable.
    @discardableResult
    public func refreshConnectorTools(id: String) async throws -> KotoMCPServerConfig {
        guard var config = connector(id: id) else {
            throw ConnectorSendError.notConnected(id)
        }
        let listResult: MCPToolsListResult
        do {
            listResult = try await withMCPRefreshRetry(config: config) { headers in
                let res = try await self.core.mcpToolsList(MCPToolsListRequest(endpoint: config.endpoint, headers: headers))
                return (res, res.unauthorized == true)
            }
        } catch {
            DiagnosticsLog.shared.record(.connector, "mcp.tools.list.error", fields: [
                "connector": config.id,
                "error": error.localizedDescription
            ])
            throw error
        }
        let tools = listResult.tools.map { wire in
            KotoMCPTool(
                name: wire.name,
                title: wire.title,
                description: wire.description,
                inputSchemaJSON: wire.inputSchemaJSON,
                readOnlyHint: wire.readOnlyHint ?? false,
                destructiveHint: wire.destructiveHint ?? false
            )
        }
        DiagnosticsLog.shared.record(.connector, "mcp.tools.list.ok", fields: [
            "connector": config.id,
            "toolCount": "\(tools.count)"
        ])
        config.discoveredTools = tools
        config.connected = true
        config.needsReconnect = false
        if config.defaultTool.isEmpty || !tools.contains(where: { $0.name == config.defaultTool }) {
            if let recommended = VoxtConnectorDirectory.recommendedWriteTool(for: config, tools: tools) {
                config.defaultTool = recommended.name
            }
        }
        upsertConnector(config)

        // Opportunistically fetch destinations once when none is selected so single-target workspaces work out of the box.
        let autoDiscoverKinds: Set<VoxtConnectorKind> = [.linear, .confluence, .jira, .asana, .clickup, .monday, .github]
        if config.destination == nil, autoDiscoverKinds.contains(config.voxtKind),
           let options = try? await fetchConnectorDestinations(connectorID: id), options.count == 1 {
            config.destination = options[0].asDestination
            upsertConnector(config)
        }
        return config
    }

    /// Unified destination discovery across all 12 curated connectors.
    public func fetchConnectorDestinations(connectorID: String, query: String = "") async throws -> [ConnectorDestinationOption] {
        guard let config = connector(id: connectorID) else { return [] }
        switch config.voxtKind {
        case .linear:
            return try await fetchLinearTeams(connectorID: connectorID)
        case .notion:
            return try await searchNotionDestinations(connectorID: connectorID, query: query)
        case .confluence:
            guard let cloud = try await fetchAtlassianCloudID(config: config) else { return [] }
            let toolName = firstAvailableTool(in: config, candidates: ["getConfluenceSpaces", "listConfluenceSpaces"]) ?? "getConfluenceSpaces"
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: ["cloudId": cloud])
            return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "confluence_space").map {
                ConnectorDestinationOption(id: "\(cloud)|\($0.id)", label: $0.label, kind: "confluence_space")
            }
        case .jira:
            guard let cloud = try await fetchAtlassianCloudID(config: config) else { return [] }
            let toolName = firstAvailableTool(in: config, candidates: ["getVisibleJiraProjects", "getVisibleJiraProjectsForUser", "listJiraProjects"]) ?? "getVisibleJiraProjects"
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: ["cloudId": cloud])
            return Self.parseJiraProjectOptions(fromMCPResultJSON: raw, cloudID: cloud)
        case .asana:
            let wsTool = firstAvailableTool(in: config, candidates: ["asana_list_workspaces", "list_workspaces"]) ?? "asana_list_workspaces"
            let wsRaw = try await callMCPToolRaw(config: config, toolName: wsTool, arguments: [:])
            let workspaces = Self.parseDestinationOptions(fromMCPResultJSON: wsRaw, kind: "asana_workspace")
            guard let firstWS = workspaces.first else { return [] }
            if let projTool = firstAvailableTool(in: config, candidates: ["asana_search_projects", "search_projects", "get_projects", "list_projects"]) {
                let args: [String: Any] = projTool.contains("search")
                    ? ["workspace": firstWS.id, "name_pattern": query.isEmpty ? ".*" : query]
                    : ["workspace": firstWS.id]
                if let projRaw = try? await callMCPToolRaw(config: config, toolName: projTool, arguments: args) {
                    let projects = Self.parseDestinationOptions(fromMCPResultJSON: projRaw, kind: "asana_project")
                    if !projects.isEmpty {
                        return projects.map {
                            ConnectorDestinationOption(id: "\(firstWS.id)|\($0.id)", label: $0.label, kind: "asana_project")
                        }
                    }
                }
            }
            return workspaces
        case .github:
            let trimmedQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
            var searchQuery = trimmedQuery
            if searchQuery.isEmpty, let meTool = firstAvailableTool(in: config, candidates: ["get_me"]) {
                if let meRaw = try? await callMCPToolRaw(config: config, toolName: meTool, arguments: [:]),
                   let login = Self.extractStringField(fromMCPResultJSON: meRaw, key: "login") {
                    searchQuery = "user:\(login)"
                }
            }
            let toolName = firstAvailableTool(in: config, candidates: ["search_repositories"]) ?? "search_repositories"
            guard !searchQuery.isEmpty else {
                throw KotoMCPMappingError.missingDestination(L("Enter owner/repo to search GitHub repositories."))
            }
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: ["query": searchQuery])
            return Self.parseGitHubRepoOptions(fromMCPResultJSON: raw)
        case .todoist:
            let toolName = firstAvailableTool(in: config, candidates: ["find-projects", "find_projects", "get_projects", "list_projects"]) ?? "find-projects"
            let args: [String: Any] = query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? [:] : ["searchText": query]
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: args)
            return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "project_id")
        case .clickup:
            let toolName = firstAvailableTool(in: config, candidates: ["clickup_get_workspace_hierarchy", "get_workspace_hierarchy"]) ?? "clickup_get_workspace_hierarchy"
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: [:])
            return Self.parseClickUpListOptions(fromMCPResultJSON: raw)
        case .monday:
            let toolName = firstAvailableTool(in: config, candidates: ["get_boards", "list_boards", "monday_get_boards"]) ?? "get_boards"
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: [:])
            return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "board_id")
        case .hubspot:
            let toolName = firstAvailableTool(in: config, candidates: ["search_crm_objects", "crm_list_objects", "list_crm_objects"]) ?? "search_crm_objects"
            var args: [String: Any] = ["objectType": "deal", "limit": 20]
            let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { args["query"] = trimmed }
            let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: args)
            return Self.parseHubSpotRecordOptions(fromMCPResultJSON: raw, defaultType: "deal")
        case .feishu, .lark, .custom:
            return []
        }
    }

    private func firstAvailableTool(in config: KotoMCPServerConfig, candidates: [String]) -> String? {
        for name in candidates {
            if let hit = config.discoveredTools.first(where: { $0.name.lowercased() == name.lowercased() }) {
                return hit.name
            }
        }
        return nil
    }

    private func callMCPToolRaw(config: KotoMCPServerConfig, toolName: String, arguments: [String: Any]) async throws -> String {
        let argsJSON = try KotoMCPArgumentMapper.encodeArgumentsJSON(arguments)
        let res = try await withMCPRefreshRetry(config: config) { headers in
            let r = try await self.core.mcpToolsCall(
                MCPToolsCallRequest(endpoint: config.endpoint, headers: headers, toolName: toolName, argumentsJSON: argsJSON)
            )
            return (r, r.unauthorized == true)
        }
        return res.resultJSON ?? ""
    }

    private func fetchAtlassianCloudID(config: KotoMCPServerConfig) async throws -> String? {
        let toolName = firstAvailableTool(in: config, candidates: ["getAccessibleAtlassianResources"]) ?? "getAccessibleAtlassianResources"
        let raw = try await callMCPToolRaw(config: config, toolName: toolName, arguments: [:])
        return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "cloud").first?.id
    }

    /// Queries Linear `list_teams` so users can choose a default Team in the detail screen.
    public func fetchLinearTeams(connectorID: String) async throws -> [ConnectorDestinationOption] {
        guard let config = connector(id: connectorID) else { return [] }
        let res = try await withMCPRefreshRetry(config: config) { headers in
            let r = try await self.core.mcpToolsCall(
                MCPToolsCallRequest(endpoint: config.endpoint, headers: headers, toolName: "list_teams", argumentsJSON: "{}")
            )
            return (r, r.unauthorized == true)
        }
        guard let raw = res.resultJSON else { return [] }
        return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "team")
    }

    /// Searches Notion pages via `notion-search` to power the optional destination picker.
    public func searchNotionDestinations(connectorID: String, query: String) async throws -> [ConnectorDestinationOption] {
        guard let config = connector(id: connectorID) else { return [] }
        let argsJSON = try KotoMCPArgumentMapper.encodeArgumentsJSON(["query": query])
        let res = try await withMCPRefreshRetry(config: config) { headers in
            let r = try await self.core.mcpToolsCall(
                MCPToolsCallRequest(endpoint: config.endpoint, headers: headers, toolName: "notion-search", argumentsJSON: argsJSON)
            )
            return (r, r.unauthorized == true)
        }
        guard let raw = res.resultJSON else { return [] }
        return Self.parseDestinationOptions(fromMCPResultJSON: raw, kind: "page_id")
    }

    /// Sends a history entry (meeting summary and/or transcript) to a connected app,
    /// extracts the returned deep-link URL, and persists a provenance receipt on the entry.
    @discardableResult
    public func sendEntryToConnector(
        entry: HistoryEntry,
        connectorID: String,
        scopeOverride: KotoMCPContentScope? = nil
    ) async throws -> (receipt: KotoMCPSentReceipt, updatedEntry: HistoryEntry) {
        guard let config = connector(id: connectorID), config.connected else {
            let name = connector(id: connectorID).map(localizedConnectorName) ?? connectorID
            throw ConnectorSendError.notConnected(name)
        }
        guard let tool = config.resolvedTool else {
            throw ConnectorSendError.missingTool(localizedConnectorName(config))
        }

        let existingMeeting = entry.meeting
        let title = !(existingMeeting?.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            ? (existingMeeting?.title ?? entry.title)
            : entry.title
        let summaryBody = !(existingMeeting?.body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            ? (existingMeeting?.body ?? entry.result)
            : entry.result
        let transcriptText: String = {
            if let segs = existingMeeting?.segments, !segs.isEmpty {
                let formatted = KotoAdaptiveTimeline.plainTranscript(segs, roster: existingMeeting?.roster ?? KotoSpeakerRoster())
                if !formatted.isEmpty { return formatted }
            }
            return entry.speech.isEmpty ? entry.result : entry.speech
        }()

        let effectiveScope = scopeOverride ?? config.contentScope
        let startedAt = Date()
        DiagnosticsLog.shared.record(.connector, "mcp.send.start", fields: [
            "connector": config.id,
            "kind": config.kind,
            "tool": tool.name,
            "scope": effectiveScope.rawValue,
            "hasMeeting": existingMeeting?.hasMeetingView == true ? "true" : "false",
            "resultLen": "\(entry.result.count)",
        ])

        let payload = KotoMCPPayload(
            title: title,
            summary: summaryBody,
            takeaways: existingMeeting?.takeaways ?? [],
            todos: existingMeeting?.todos ?? [],
            transcript: transcriptText,
            recordedAt: entry.date,
            scope: effectiveScope
        )
        let argsJSON: String
        do {
            argsJSON = try VoxtConnectorDirectory.buildArgumentsJSON(
                kind: config.voxtKind,
                tool: tool,
                payload: payload,
                destination: config.destination
            )
        } catch {
            DiagnosticsLog.shared.record(.connector, "mcp.send.error", fields: [
                "connector": config.id,
                "stage": "map_args",
                "error": error.localizedDescription,
            ])
            throw error
        }

        let callResult: MCPToolsCallResult
        do {
            callResult = try await withMCPRefreshRetry(config: config) { headers in
                let r = try await self.core.mcpToolsCall(
                    MCPToolsCallRequest(
                        endpoint: config.endpoint,
                        headers: headers,
                        toolName: tool.name,
                        argumentsJSON: argsJSON
                    )
                )
                return (r, r.unauthorized == true)
            }
        } catch {
            let elapsedMs = max(0, Int(Date().timeIntervalSince(startedAt) * 1000))
            DiagnosticsLog.shared.record(.connector, "mcp.send.error", durationMs: elapsedMs, fields: [
                "connector": config.id,
                "stage": "tools_call",
                "error": error.localizedDescription,
            ])
            throw error
        }
        let elapsedMs = max(0, Int(Date().timeIntervalSince(startedAt) * 1000))
        if callResult.isError == true {
            let msg = Self.extractErrorText(fromMCPResultJSON: callResult.resultJSON) ?? L("The connected app rejected the request.")
            DiagnosticsLog.shared.record(.connector, "mcp.send.error", durationMs: elapsedMs, fields: [
                "connector": config.id,
                "stage": "server_reject",
                "error": msg,
            ])
            throw ConnectorSendError.serverError(msg)
        }

        let url = callResult.resultJSON.flatMap { KotoMCPSentReceipt.extractURL(fromToolResultJSON: $0) }
        DiagnosticsLog.shared.record(.connector, "mcp.send.ok", durationMs: elapsedMs, fields: [
            "connector": config.id,
            "tool": tool.name,
            "hasURL": url != nil ? "true" : "false",
            "resultBytes": "\(callResult.resultJSON?.utf8.count ?? 0)",
        ])
        let receipt = KotoMCPSentReceipt(
            connectorID: config.id,
            connectorName: localizedConnectorName(config),
            targetID: config.destination?.id,
            toolName: tool.name,
            targetLabel: defaultDestinationDisplay(for: config),
            url: url,
            sentAt: Date()
        )

        // Preserve non-meeting entries cleanly: storing receipts on a plain note must keep
        // `body` empty so `hasMeetingView` stays `false` and never tears down the view hierarchy mid-sheet.
        var updatedEntry = historyStore.entry(id: entry.id) ?? entry
        var updatedMeeting = updatedEntry.meeting ?? existingMeeting ?? KotoMeetingSummary()
        updatedMeeting.upsertReceipt(receipt)
        updatedEntry.meeting = updatedMeeting
        _ = try? historyStore.replace(updatedEntry)
        reloadHistory()
        markFeatureUsed(.connectorsAutoSave)
        if session.currentEntryID == updatedEntry.id {
            session.applySentReceipt(receipt)
        }
        return (receipt, updatedEntry)
    }

    public func sendArtifactToConnector(
        artifact: HistoryArtifact,
        connectorID: String,
        scopeOverride: KotoMCPContentScope? = nil
    ) async throws -> (KotoMCPSentReceipt, HistoryArtifact) {
        guard let config = connector(id: connectorID), config.connected else {
            let name = connector(id: connectorID).map(localizedConnectorName) ?? connectorID
            throw ConnectorSendError.notConnected(name)
        }
        guard let tool = config.resolvedTool else {
            throw ConnectorSendError.missingTool(localizedConnectorName(config))
        }

        let surviving = artifact.sourceRecordingIDs.compactMap { historyStore.entry(id: $0) }
        let transcriptText = surviving.map { rec -> String in
            if let segs = rec.meeting?.segments, !segs.isEmpty {
                let formatted = KotoAdaptiveTimeline.plainTranscript(segs, roster: rec.meeting?.roster ?? KotoSpeakerRoster())
                if !formatted.isEmpty { return formatted }
            }
            return rec.speech.isEmpty ? rec.result : rec.speech
        }.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.joined(separator: "\n\n")

        let effectiveScope = scopeOverride ?? config.contentScope
        let startedAt = Date()
        DiagnosticsLog.shared.record(.connector, "mcp.send.start", fields: [
            "connector": config.id,
            "kind": config.kind,
            "tool": tool.name,
            "scope": effectiveScope.rawValue,
            "hasMeeting": "true",
            "resultLen": "\(artifact.summary.body.count)",
        ])

        let payload = KotoMCPPayload(
            title: artifact.displayTitle,
            summary: artifact.summary.body,
            takeaways: artifact.summary.takeaways,
            todos: artifact.summary.todos,
            transcript: transcriptText,
            recordedAt: artifact.createdAt,
            scope: effectiveScope
        )
        let argsJSON = try VoxtConnectorDirectory.buildArgumentsJSON(
            kind: config.voxtKind,
            tool: tool,
            payload: payload,
            destination: config.destination
        )
        let callResult = try await withMCPRefreshRetry(config: config) { headers in
            let r = try await self.core.mcpToolsCall(
                MCPToolsCallRequest(
                    endpoint: config.endpoint,
                    headers: headers,
                    toolName: tool.name,
                    argumentsJSON: argsJSON
                )
            )
            return (r, r.unauthorized == true)
        }
        let elapsedMs = max(0, Int(Date().timeIntervalSince(startedAt) * 1000))
        if callResult.isError == true {
            let msg = Self.extractErrorText(fromMCPResultJSON: callResult.resultJSON) ?? L("The connected app rejected the request.")
            DiagnosticsLog.shared.record(.connector, "mcp.send.error", durationMs: elapsedMs, fields: [
                "connector": config.id,
                "stage": "server_reject",
                "error": msg,
            ])
            throw ConnectorSendError.serverError(msg)
        }
        let url = callResult.resultJSON.flatMap { KotoMCPSentReceipt.extractURL(fromToolResultJSON: $0) }
        let receipt = KotoMCPSentReceipt(
            connectorID: config.id,
            connectorName: localizedConnectorName(config),
            targetID: config.destination?.id,
            toolName: tool.name,
            targetLabel: defaultDestinationDisplay(for: config),
            url: url,
            sentAt: Date()
        )
        var updatedArtifact = historyStore.artifact(id: artifact.id) ?? artifact
        updatedArtifact.updatedAt = Date()
        updatedArtifact.summary.upsertReceipt(receipt)
        try? historyStore.saveArtifact(updatedArtifact)
        reloadSummaries()
        markFeatureUsed(.connectorsAutoSave)
        if session.currentArtifactID == updatedArtifact.id {
            session.applySentReceipt(receipt)
        }
        return (receipt, updatedArtifact)
    }

    // MARK: - Auto-Send Preferences & Execution

    public func isAutoSendEnabled(forConnectorID id: String) -> Bool {
        let lower = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return settings.autoSendConnectorIDs.contains { $0.lowercased() == lower }
    }

    public func setAutoSendEnabled(_ enabled: Bool, forConnectorID id: String) {
        let clean = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        let lower = clean.lowercased()
        settings.autoSendConnectorIDs.removeAll { $0.lowercased() == lower }
        if enabled {
            settings.autoSendConnectorIDs.append(clean)
            markFeatureUsed(.connectorsAutoSave)
        }
        saveNow()
        objectWillChange.send()
    }

    /// Quietly sends a newly generated summary artifact to every connected, healthy connector
    /// with auto-save enabled, skipping any connector that already has a receipt on this artifact.
    @discardableResult
    public func autoSendArtifactToEnabledConnectors(_ artifact: HistoryArtifact) async -> HistoryArtifact {
        let enabledIDs = Set(settings.autoSendConnectorIDs.map { $0.lowercased() })
        guard !enabledIDs.isEmpty else { return artifact }
        var current = artifact
        let targets = connectedConnectors.filter { cfg in
            enabledIDs.contains(cfg.id.lowercased()) && !cfg.needsReconnect
        }
        var failures: [(name: String, error: String)] = []
        for config in targets {
            if current.summary.sentReceipts.contains(where: { $0.connectorID.lowercased() == config.id.lowercased() }) {
                continue
            }
            do {
                let (_, updated) = try await sendArtifactToConnector(artifact: current, connectorID: config.id)
                current = updated
            } catch {
                DiagnosticsLog.shared.record(.connector, "mcp.autosend.error", fields: [
                    "connector": config.id,
                    "error": error.localizedDescription,
                ])
                failures.append((localizedConnectorName(config), error.localizedDescription))
            }
        }
        if !failures.isEmpty {
            let detail = failures.map { "\($0.name): \($0.error)" }.joined(separator: "\n")
            historyFeedbackNotice = HistoryFeedbackNotice(
                tone: .error,
                message: L("Auto-send failed for %d connector(s).", failures.count),
                detail: detail
            )
        }
        return current
    }

    // MARK: - Display Helpers

    public func localizedConnectorName(_ config: KotoMCPServerConfig) -> String {
        switch config.voxtKind {
        case .feishu: return L("Feishu")
        case .notion: return "Notion"
        case .lark: return "Lark"
        case .linear: return "Linear"
        case .confluence: return "Confluence"
        case .asana: return "Asana"
        case .jira: return "Jira"
        case .github: return "GitHub"
        case .todoist: return "Todoist"
        case .clickup: return "ClickUp"
        case .monday: return "monday.com"
        case .hubspot: return "HubSpot"
        case .custom: return config.name
        }
    }

    public func connectorOutcomeSubtitle(_ config: KotoMCPServerConfig) -> String {
        switch config.id.lowercased() {
        case "notion": return L("Save summaries directly as pages")
        case "feishu", "lark": return L("Save summaries directly as cloud docs")
        case "linear": return L("Save summaries and action items as issues or docs")
        case "confluence": return L("Save summaries to team spaces")
        case "asana": return L("Save summaries and action items as tasks")
        case "jira": return L("Save summaries and action items as tickets")
        case "github": return L("Save summaries as issues or PR discussions")
        case "todoist": return L("Turn summaries and action items into tasks")
        case "clickup": return L("Save summaries and action items as tasks or docs")
        case "monday": return L("Save summaries and follow-ups to boards")
        case "hubspot": return L("Log call summaries and follow-ups to CRM")
        default:
            break
        }
        switch config.voxtKind {
        case .notion: return L("Save summaries directly as pages")
        case .feishu, .lark: return L("Save summaries directly as cloud docs")
        case .linear: return L("Save summaries and action items as issues or docs")
        case .confluence: return L("Save summaries to team spaces")
        case .asana: return L("Save summaries and action items as tasks")
        case .jira: return L("Save summaries and action items as tickets")
        case .github: return L("Save summaries as issues or PR discussions")
        case .todoist: return L("Turn summaries and action items into tasks")
        case .clickup: return L("Save summaries and action items as tasks or docs")
        case .monday: return L("Save summaries and follow-ups to boards")
        case .hubspot: return L("Log call summaries and follow-ups to CRM")
        case .custom:
            return URL(string: config.endpoint)?.host ?? config.endpoint
        }
    }

    public func defaultDestinationDisplay(for config: KotoMCPServerConfig) -> String {
        if let dest = config.destination, !dest.label.isEmpty {
            return dest.label
        }
        switch config.voxtKind {
        case .notion: return L("Private draft")
        case .feishu, .lark: return L("My Library")
        case .linear:
            return config.resolvedTool?.name.lowercased() == "save_issue" ? L("Choose a team") : L("Private document")
        case .confluence: return L("Choose a space")
        case .asana: return L("Choose a project")
        case .jira: return L("Choose a project")
        case .github: return L("Choose a repository")
        case .todoist: return L("Inbox")
        case .clickup: return L("Choose a list")
        case .monday: return L("Choose a board")
        case .hubspot: return L("Choose a record")
        case .custom:
            return L("Default")
        }
    }

    public func connectorConnectedSubtitle(_ config: KotoMCPServerConfig) -> String {
        if config.needsReconnect {
            return L("Session expired")
        }
        let base: String
        if let dest = config.destination, !dest.label.isEmpty {
            base = dest.label
        } else if !config.accountLabel.isEmpty,
                  !config.accountLabel.lowercased().hasSuffix(" mcp") {
            base = config.accountLabel
        } else {
            base = defaultDestinationDisplay(for: config)
        }
        if isAutoSendEnabled(forConnectorID: config.id) {
            return "\(base), \(L("Auto-save"))"
        }
        return base
    }

    public func localizedActionLabel(for tool: KotoMCPTool) -> String {
        let key = VoxtConnectorDirectory.friendlyActionKey(for: tool)
        switch key {
        case "Create page": return L("Create page")
        case "Create meeting note": return L("Create meeting note")
        case "Create cloud doc": return L("Create cloud doc")
        case "Update cloud doc": return L("Update cloud doc")
        case "Create issue": return L("Create issue")
        case "Add comment": return L("Add comment")
        case "Create task": return L("Create task")
        case "Create document": return L("Create document")
        case "Create item": return L("Create item")
        case "Add update": return L("Add update")
        case "Create note": return L("Create note")
        default: return key
        }
    }

    public func localizedContentScopeLabel(_ scope: KotoMCPContentScope) -> String {
        switch scope {
        case .summaryOnly: return L("Summary only")
        case .summaryAndTranscript: return L("Summary + Transcript")
        case .transcriptOnly: return L("Transcript only")
        }
    }

    // MARK: - Private Keychain & Refresh Helpers

    private func loadMCPSecret(for id: String) -> StoredMCPSecret? {
        guard let raw = keys.key(KeyAccount.mcp(id)), !raw.isEmpty else { return nil }
        if let data = raw.data(using: .utf8),
           let decoded = try? JSONDecoder().decode(StoredMCPSecret.self, from: data)
        {
            return decoded
        }
        return StoredMCPSecret(oauth: nil, token: raw)
    }

    private func saveMCPSecret(_ secret: StoredMCPSecret, for id: String) throws {
        let data = try JSONEncoder().encode(secret)
        let str = String(decoding: data, as: UTF8.self)
        if let status = saveKey(str, for: KeyAccount.mcp(id)) {
            throw ConnectorSendError.serverError(L("Couldn't save key (%d).", Int(status)))
        }
    }

    func saveManagedConnectorToken(_ token: String, for id: String) {
        try? saveConnectorToken(token, for: id)
    }

    private func saveConnectorToken(_ token: String, for id: String) throws {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            _ = saveKey("", for: KeyAccount.mcp(id))
            return
        }
        try saveMCPSecret(StoredMCPSecret(oauth: nil, token: trimmed), for: id)
    }

    private func authHeaders(for config: KotoMCPServerConfig) -> [String: String] {
        guard let secret = loadMCPSecret(for: config.id) else { return [:] }
        switch config.authMode {
        case .oauth:
            guard let tok = secret.oauth?.accessToken, !tok.isEmpty else { return [:] }
            return ["Authorization": "Bearer \(tok)"]
        case .bearerToken:
            guard let tok = secret.token, !tok.isEmpty else { return [:] }
            return ["Authorization": tok.lowercased().hasPrefix("bearer ") ? tok : "Bearer \(tok)"]
        case .customHeader:
            guard let tok = secret.token, !tok.isEmpty else { return [:] }
            let header = config.customHeaderName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !header.isEmpty else { return [:] }
            return [header: tok]
        case .none:
            return [:]
        }
    }

    private func singleFlightMCPRefresh(for connectorID: String) async -> MCPOAuthTokenBundle? {
        if let existing = mcpRefreshTasks[connectorID] {
            return await existing.value
        }
        guard let oauth = loadMCPSecret(for: connectorID)?.oauth,
              let refresh = oauth.refreshToken, !refresh.isEmpty,
              let tokenEndpoint = oauth.tokenEndpoint, !tokenEndpoint.isEmpty,
              let clientID = oauth.clientID, !clientID.isEmpty
        else {
            return nil
        }
        let task = Task<MCPOAuthTokenBundle?, Never> { @MainActor [weak self] in
            guard let self else { return nil }
            defer { self.mcpRefreshTasks.removeValue(forKey: connectorID) }
            guard let refreshed = try? await self.core.mcpOAuthRefresh(
                MCPOAuthRefreshRequest(
                    tokenEndpoint: tokenEndpoint,
                    clientID: clientID,
                    clientSecret: oauth.clientSecret,
                    refreshToken: refresh,
                    resource: oauth.resource
                )
            ) else {
                return nil
            }
            try? self.saveMCPSecret(StoredMCPSecret(oauth: refreshed, token: nil), for: connectorID)
            return refreshed
        }
        mcpRefreshTasks[connectorID] = task
        return await task.value
    }

    private func withMCPRefreshRetry<T>(
        config: KotoMCPServerConfig,
        operation: ([String: String]) async throws -> (T, Bool)
    ) async throws -> T {
        let (first, unauth) = try await operation(authHeaders(for: config))
        guard unauth else { return first }

        // Attempt one coalesced silent OAuth 2.1 refresh if we have a refresh token.
        if config.authMode == .oauth,
           let refreshed = await singleFlightMCPRefresh(for: config.id)
        {
            let (second, unauth2) = try await operation(["Authorization": "Bearer \(refreshed.accessToken)"])
            if !unauth2 {
                var latest = self.connector(id: config.id) ?? config
                if latest.needsReconnect {
                    latest.needsReconnect = false
                    upsertConnector(latest)
                }
                return second
            }
        }

        var flagged = self.connector(id: config.id) ?? config
        flagged.needsReconnect = true
        upsertConnector(flagged)
        throw ConnectorSendError.needsReconnect(localizedConnectorName(flagged))
    }

    static func parseDestinationOptions(fromMCPResultJSON raw: String, kind: String) -> [ConnectorDestinationOption] {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return [] }
        var out: [ConnectorDestinationOption] = []
        collectDestinations(from: root, kind: kind, into: &out)
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }
    }

    private static let destinationIDKeys = [
        "id", "gid", "key", "page_id", "database_id", "node_token", "folder_token",
        "team_id", "space_id", "spaceId", "list_id", "board_id", "project_id", "full_name",
    ]

    private static func stringID(from value: Any?) -> String? {
        if let s = value as? String {
            let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return t.isEmpty ? nil : t
        }
        if let num = value as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() {
            return num.stringValue
        }
        return nil
    }

    private static func extractStringField(fromMCPResultJSON raw: String, key: String) -> String? {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return nil }
        return findStringField(in: root, key: key)
    }

    private static func findStringField(in value: Any, key: String) -> String? {
        if let dict = value as? [String: Any] {
            if let s = dict[key] as? String, !s.isEmpty { return s }
            if let text = dict["text"] as? String,
               let nestedData = text.data(using: .utf8),
               let nested = try? JSONSerialization.jsonObject(with: nestedData),
               let hit = findStringField(in: nested, key: key) {
                return hit
            }
            for (_, v) in dict {
                if let hit = findStringField(in: v, key: key) { return hit }
            }
        } else if let arr = value as? [Any] {
            for item in arr {
                if let hit = findStringField(in: item, key: key) { return hit }
            }
        }
        return nil
    }

    private static func parseJiraProjectOptions(fromMCPResultJSON raw: String, cloudID: String) -> [ConnectorDestinationOption] {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return [] }
        var out: [ConnectorDestinationOption] = []
        func walk(_ value: Any) {
            if let dict = value as? [String: Any] {
                if let key = dict["key"] as? String, !key.isEmpty,
                   let name = dict["name"] as? String, !name.isEmpty {
                    out.append(ConnectorDestinationOption(id: "\(cloudID)|\(key)", label: "\(name) (\(key))", kind: "jira_project"))
                }
                if let text = dict["text"] as? String,
                   let nestedData = text.data(using: .utf8),
                   let nested = try? JSONSerialization.jsonObject(with: nestedData) {
                    walk(nested)
                }
                for (_, v) in dict { walk(v) }
            } else if let arr = value as? [Any] {
                for item in arr { walk(item) }
            }
        }
        walk(root)
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }
    }

    private static func parseGitHubRepoOptions(fromMCPResultJSON raw: String) -> [ConnectorDestinationOption] {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return [] }
        var out: [ConnectorDestinationOption] = []
        func walk(_ value: Any) {
            if let dict = value as? [String: Any] {
                if let full = dict["full_name"] as? String, !full.isEmpty {
                    out.append(ConnectorDestinationOption(id: full, label: full, kind: "github_repo"))
                }
                if let text = dict["text"] as? String,
                   let nestedData = text.data(using: .utf8),
                   let nested = try? JSONSerialization.jsonObject(with: nestedData) {
                    walk(nested)
                }
                for (_, v) in dict { walk(v) }
            } else if let arr = value as? [Any] {
                for item in arr { walk(item) }
            }
        }
        walk(root)
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }
    }

    private static func parseClickUpListOptions(fromMCPResultJSON raw: String) -> [ConnectorDestinationOption] {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return [] }
        var out: [ConnectorDestinationOption] = []
        func walk(_ value: Any) {
            if let dict = value as? [String: Any] {
                if let lists = dict["lists"] as? [[String: Any]] {
                    for list in lists {
                        if let id = stringID(from: list["id"]),
                           let name = list["name"] as? String, !name.isEmpty {
                            out.append(ConnectorDestinationOption(id: id, label: name, kind: "list_id"))
                        }
                    }
                }
                if let text = dict["text"] as? String,
                   let nestedData = text.data(using: .utf8),
                   let nested = try? JSONSerialization.jsonObject(with: nestedData) {
                    walk(nested)
                }
                for (_, v) in dict { walk(v) }
            } else if let arr = value as? [Any] {
                for item in arr { walk(item) }
            }
        }
        walk(root)
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }
    }

    private static func parseHubSpotRecordOptions(fromMCPResultJSON raw: String, defaultType: String) -> [ConnectorDestinationOption] {
        guard let data = raw.data(using: .utf8),
              let root = try? JSONSerialization.jsonObject(with: data)
        else { return [] }
        var out: [ConnectorDestinationOption] = []
        func walk(_ value: Any) {
            if let dict = value as? [String: Any] {
                if let id = stringID(from: dict["id"]),
                   let props = dict["properties"] as? [String: Any] {
                    let firstLast = [props["firstname"] as? String, props["lastname"] as? String]
                        .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .filter { !$0.isEmpty }
                        .joined(separator: " ")
                    let label = (props["dealname"] as? String)
                        ?? (props["name"] as? String)
                        ?? (props["subject"] as? String)
                        ?? (firstLast.isEmpty ? nil : firstLast)
                        ?? (props["email"] as? String)
                        ?? ""
                    if !label.isEmpty {
                        let objType = (dict["objectType"] as? String)?.lowercased() ?? defaultType
                        out.append(ConnectorDestinationOption(id: "\(objType)|\(id)", label: label, kind: "hubspot_record"))
                    }
                }
                if let text = dict["text"] as? String,
                   let nestedData = text.data(using: .utf8),
                   let nested = try? JSONSerialization.jsonObject(with: nestedData) {
                    walk(nested)
                }
                for (_, v) in dict { walk(v) }
            } else if let arr = value as? [Any] {
                for item in arr { walk(item) }
            }
        }
        walk(root)
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }
    }

    private static func collectDestinations(from value: Any, kind: String, into out: inout [ConnectorDestinationOption]) {
        if let dict = value as? [String: Any] {
            if let id = destinationIDKeys.lazy.compactMap({ stringID(from: dict[$0]) }).first,
               let label = (dict["name"] as? String) ?? (dict["title"] as? String) ?? (dict["full_name"] as? String), !label.isEmpty
            {
                out.append(ConnectorDestinationOption(id: id, label: label, kind: kind))
            }
            if let text = dict["text"] as? String,
               let nestedData = text.data(using: .utf8),
               let nested = try? JSONSerialization.jsonObject(with: nestedData)
            {
                collectDestinations(from: nested, kind: kind, into: &out)
            }
            for (_, v) in dict {
                collectDestinations(from: v, kind: kind, into: &out)
            }
        } else if let arr = value as? [Any] {
            for item in arr {
                collectDestinations(from: item, kind: kind, into: &out)
            }
        }
    }

    private static func extractErrorText(fromMCPResultJSON raw: String?) -> String? {
        guard let raw, let data = raw.data(using: .utf8),
              let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let content = dict["content"] as? [[String: Any]],
              let text = content.first?["text"] as? String,
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return nil }
        return String(text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(240))
    }
}
