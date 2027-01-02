import KotoSessionKit
import SwiftUI
import VoxtDesign
import VoxtKit

private extension View {
    @ViewBuilder
    func noAutoCap() -> some View {
        #if os(iOS)
        self.textInputAutocapitalization(.never)
        #else
        self
        #endif
    }

    @ViewBuilder
    func urlKeyboard() -> some View {
        #if os(iOS)
        self.keyboardType(.URL)
        #else
        self
        #endif
    }
}

/// App icon tile preferring real cached favicon with monochrome glyph fallback.
struct MonochromeConnectorTile: View {
    let glyph: String
    var bundledID: String? = nil
    var faviconURL: URL? = nil
    var fallbackURLs: [URL] = []
    var size: CGFloat = 32

    var body: some View {
        AppFaviconView(
            url: faviconURL,
            glyph: glyph,
            bundledID: bundledID,
            fallbackURLs: fallbackURLs,
            size: size
        )
    }

    static func glyph(for config: KotoMCPServerConfig) -> String {
        if let preset = VoxtConnectorDirectory.preset(id: config.id) ?? VoxtConnectorDirectory.preset(for: config.voxtKind) {
            return preset.glyph
        }
        let trimmed = config.name.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "M" : String(trimmed.prefix(1)).uppercased()
    }
}

/// Settings -> Connected Apps: clean voice-note destination directory
/// (Connected apps at top, curated voice-note destinations below, custom MCP tucked in Other).
struct ConnectorsView: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @State private var showingAddCustom = false
    @State private var prefillCustomEndpoint = ""
    @Environment(\.voxtTheme) private var theme

    private var trimmedQuery: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var filteredBuiltInConfigs: [KotoMCPServerConfig] {
        let connectedIDs = Set(model.connectedConnectors.map(\.id))
        let matchedPresets = VoxtConnectorDirectory.filter(query: trimmedQuery)
        return matchedPresets.compactMap { preset in
            if trimmedQuery.isEmpty && connectedIDs.contains(preset.id) {
                return nil
            }
            return model.connector(id: preset.id) ?? preset.toServerConfig()
        }
    }

    private var filteredCustomConnectors: [KotoMCPServerConfig] {
        let unconnected = model.customConnectors.filter { !$0.connected }
        guard !trimmedQuery.isEmpty else { return unconnected }
        let q = trimmedQuery.lowercased()
        return unconnected.filter {
            $0.name.lowercased().contains(q) || $0.endpoint.lowercased().contains(q)
        }
    }

    var body: some View {
        Form {
            Section {
                VoxtSearchField(
                    L("Search apps or paste MCP URL…"),
                    text: $search,
                    identifier: "connectors.search"
                )
                .listRowInsets(EdgeInsets(top: 0, leading: 0, bottom: 0, trailing: 0))
                .listRowBackground(Color.clear)
            }

            if !model.connectedConnectors.isEmpty && trimmedQuery.isEmpty {
                Section {
                    ForEach(model.connectedConnectors) { config in
                        NavigationLink {
                            ConnectorDetailView(model: model, connectorID: config.id)
                        } label: {
                            connectorRow(config)
                        }
                        .accessibilityIdentifier("connectors.connected.\(config.id)")
                    }
                } header: {
                    VoxtSectionHeader(L("Connected"))
                        .textCase(nil)
                }
            }

            if VoxtConnectorDirectory.isRemoteURL(trimmedQuery) && !model.isScopeLocked(.mcpServers) {
                Section {
                    Button {
                        prefillCustomEndpoint = trimmedQuery
                        showingAddCustom = true
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconBadge("plus", size: 32, cornerRadius: 8, bordered: true)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L("Add custom MCP server"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(verbatim: trimmedQuery)
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                            }
                            Spacer()
                            Image(systemName: "plus.circle")
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                        .padding(.vertical, 2)
                    }
                    .accessibilityIdentifier("connectors.quickAddURL")
                }
            }

            Section {
                if filteredBuiltInConfigs.isEmpty && filteredCustomConnectors.isEmpty {
                    Text(L("No matching apps in directory."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else {
                    ForEach(filteredBuiltInConfigs) { config in
                        NavigationLink {
                            ConnectorDetailView(model: model, connectorID: config.id)
                        } label: {
                            connectorRow(config)
                        }
                        .accessibilityIdentifier("connectors.row.\(config.id)")
                    }

                    ForEach(filteredCustomConnectors) { config in
                        NavigationLink {
                            ConnectorDetailView(model: model, connectorID: config.id)
                        } label: {
                            connectorRow(config)
                        }
                        .accessibilityIdentifier("connectors.row.\(config.id)")
                    }
                    .onDelete { offsets in
                        guard !model.isScopeLocked(.mcpServers) else { return }
                        let items = filteredCustomConnectors
                        for idx in offsets where items.indices.contains(idx) {
                            model.removeOrDisconnectConnector(id: items[idx].id)
                        }
                    }
                    .deleteDisabled(model.isScopeLocked(.mcpServers))
                }
            } header: {
                VoxtSectionHeader(L("App directory"))
                    .textCase(nil)
            } footer: {
                if model.isScopeLocked(.mcpServers), let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if !model.isScopeLocked(.mcpServers) {
                Section {
                    Button {
                        prefillCustomEndpoint = VoxtConnectorDirectory.isRemoteURL(trimmedQuery) ? trimmedQuery : ""
                        showingAddCustom = true
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconBadge("plus", size: 32, cornerRadius: 8, bordered: true)
                            Text(L("Add custom service (MCP)…"))
                                .voxtText(.body)
                        }
                        .foregroundStyle(theme.colors.textPrimary.color)
                    }
                    .accessibilityIdentifier("connectors.addCustom")
                } header: {
                    VoxtSectionHeader(L("Other"))
                        .textCase(nil)
                } footer: {
                    Text(L("Credentials stay in your iPhone Keychain and can be disconnected anytime."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Connected apps"))
        .inlineTitle()
        .hideTabBarOnPush()
        .sheet(isPresented: $showingAddCustom) {
            AddCustomConnectorSheet(model: model, initialEndpoint: prefillCustomEndpoint)
                .voxtThemed()
        }
    }

    @ViewBuilder
    private func connectorRow(_ config: KotoMCPServerConfig) -> some View {
        HStack(spacing: VoxtSpacing.sp3) {
            MonochromeConnectorTile(
                glyph: MonochromeConnectorTile.glyph(for: config),
                bundledID: VoxtConnectorDirectory.preset(id: config.id)?.id,
                faviconURL: config.faviconURL,
                fallbackURLs: VoxtConnectorDirectory.fallbackFaviconURLs(websiteDomain: config.websiteDomain, endpoint: config.endpoint)
            )
            VStack(alignment: .leading, spacing: 2) {
                Text(model.localizedConnectorName(config))
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                Text(config.connected ? model.connectorConnectedSubtitle(config) : model.connectorOutcomeSubtitle(config))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }
            Spacer(minLength: VoxtSpacing.sp2)
            if config.connected {
                if config.needsReconnect {
                    VoxtBadge(L("Reconnect"))
                } else {
                    Text(L("Connected"))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            } else {
                VoxtBadge(L("Connect"))
            }
        }
        .padding(.vertical, 2)
    }
}

/// Calm App Detail screen (Screen 3 of v2):
/// - Unconnected: single primary sign-in CTA + quiet fallback link.
/// - Connected: calm identity header, human-friendly Save Settings up front,
///   all MCP/dev internals collapsed under `Advanced`, bottom inset Re-authorize / Disconnect.
struct ConnectorDetailView: View {
    @ObservedObject var model: AppModel
    let connectorID: String

    @State private var busy = false
    @State private var statusMessage: String?
    @State private var statusIsError = false
    @State private var showManualPaste = false
    @State private var manualCallbackInput = ""
    @State private var showAdvanced = false
    @State private var tokenInput = ""
    @State private var customHeaderInput = ""
    @State private var selectedAuthMode: KotoMCPAuthMode = .bearerToken
    @State private var showDestinationSheet = false
    @State private var confirmDisconnect = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var config: KotoMCPServerConfig {
        model.connector(id: connectorID) ?? KotoMCPServerConfig(id: connectorID, kind: "custom", name: connectorID, endpoint: "")
    }

    private var writableTools: [KotoMCPTool] {
        let nonReadOnly = config.discoveredTools.filter { !$0.readOnlyHint }
        return nonReadOnly.isEmpty ? config.discoveredTools : nonReadOnly
    }

    var body: some View {
        let current = config
        Form {
            // 1. Calm Header (or Unconnected Sign-In Hero)
            Section {
                HStack(spacing: VoxtSpacing.sp3) {
                    MonochromeConnectorTile(
                        glyph: MonochromeConnectorTile.glyph(for: current),
                        bundledID: VoxtConnectorDirectory.preset(id: current.id)?.id,
                        faviconURL: current.faviconURL,
                        fallbackURLs: VoxtConnectorDirectory.fallbackFaviconURLs(websiteDomain: current.websiteDomain, endpoint: current.endpoint),
                        size: 36
                    )
                    VStack(alignment: .leading, spacing: 3) {
                        Text(model.localizedConnectorName(current))
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(headerSubtitle(for: current))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                    }
                    Spacer()
                }
                .padding(.vertical, 2)

                if !current.connected || current.needsReconnect {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Button {
                            if current.authMode == .oauth {
                                runOAuth()
                            } else {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    showAdvanced = true
                                }
                            }
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(
                                    current.needsReconnect
                                        ? L("Reconnect %@", model.localizedConnectorName(current))
                                        : L("Connect %@", model.localizedConnectorName(current))
                                )
                            }
                        }
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .disabled(busy)
                        .accessibilityIdentifier("connector.connectOAuth")

                        if current.authMode == .oauth {
                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    showManualPaste.toggle()
                                }
                            } label: {
                                Text(L("Browser didn't return? Paste link"))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .frame(maxWidth: .infinity, alignment: .center)
                            }
                            .buttonStyle(.plain)
                            .padding(.top, 2)

                            if showManualPaste {
                                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                    TextField(L("Paste callback URL or code"), text: $manualCallbackInput)
                                        .noAutoCap()
                                        .autocorrectionDisabled()
                                        .font(.system(size: 13))
                                        .padding(10)
                                        .background(
                                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                                .fill(theme.colors.control.color)
                                        )
                                    Button {
                                        submitManualCallback()
                                    } label: {
                                        Text(L("Complete sign-in"))
                                    }
                                    .buttonStyle(.voxt(.secondary, size: .compact, fullWidth: true))
                                    .disabled(busy || manualCallbackInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                }
                            }
                        }
                    }
                    .padding(.vertical, 4)
                }

                if let statusMessage {
                    VoxtNotice(tone: statusIsError ? .error : .neutral, message: statusMessage)
                }
            }

            // 2. Human-Friendly Save Settings (visible when connected)
            if current.connected {
                Section {
                    if !writableTools.isEmpty {
                        Picker(L("Save as"), selection: toolSelectionBinding(current)) {
                            ForEach(writableTools) { tool in
                                Text(model.localizedActionLabel(for: tool)).tag(tool.name)
                            }
                        }
                    }

                    Button {
                        showDestinationSheet = true
                    } label: {
                        HStack {
                            Text(L("Default location"))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            Text(model.defaultDestinationDisplay(for: current))
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .lineLimit(1)
                            Image(systemName: "chevron.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                    }
                    .buttonStyle(.plain)

                    Picker(L("Default content"), selection: scopeSelectionBinding(current)) {
                        ForEach(KotoMCPContentScope.allCases, id: \.self) { scope in
                            Text(model.localizedContentScopeLabel(scope)).tag(scope)
                        }
                    }

                    Toggle(
                        L("Auto-save new summaries"),
                        isOn: Binding(
                            get: { model.isAutoSendEnabled(forConnectorID: current.id) },
                            set: { model.setAutoSendEnabled($0, forConnectorID: current.id) }
                        )
                    )
                    .accessibilityIdentifier("connector.detail.autoSend")
                } header: {
                    VoxtSectionHeader(L("Save settings"))
                        .textCase(nil)
                } footer: {
                    Text(destinationFooter(for: current))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            // 3. Collapsed Advanced Disclosure (all MCP jargon & Token/Header overrides live here)
            Section {
                DisclosureGroup(L("Advanced settings"), isExpanded: $showAdvanced) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        HStack {
                            Text(L("Server URL"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                            Spacer()
                            Text(verbatim: current.endpoint)
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundStyle(theme.colors.textMuted.color)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }

                        if model.settings.developer.enabled && !current.discoveredTools.isEmpty {
                            Picker(L("MCP tool"), selection: toolSelectionBinding(current)) {
                                ForEach(current.discoveredTools) { tool in
                                    Text(verbatim: tool.name).tag(tool.name)
                                }
                            }
                            Text(L("%d tools available", current.discoveredTools.count))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textMuted.color)
                        }

                        Divider()

                        Picker(L("Token auth"), selection: $selectedAuthMode) {
                            Text(L("Bearer token")).tag(KotoMCPAuthMode.bearerToken)
                            Text(L("Custom header")).tag(KotoMCPAuthMode.customHeader)
                        }
                        .pickerStyle(.segmented)
                        .disabled(model.isScopeLocked(.mcpServers))

                        if selectedAuthMode == .customHeader {
                            TextField(L("Header name"), text: $customHeaderInput)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .font(.system(size: 13, design: .monospaced))
                                .disabled(model.isScopeLocked(.mcpServers))
                        }

                        SecureField(
                            model.isScopeLocked(.mcpServers)
                                ? L("Configured by your organization")
                                : L("Paste access token"),
                            text: $tokenInput
                        )
                            .noAutoCap()
                            .autocorrectionDisabled()
                            .font(.system(size: 13))
                            .disabled(model.isScopeLocked(.mcpServers))

                        Button {
                            connectWithToken()
                        } label: {
                            Text(L("Save"))
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact, fullWidth: true))
                        .disabled(model.isScopeLocked(.mcpServers) || busy || tokenInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                    .padding(.vertical, 4)
                }

                if current.connected {
                    Button {
                        refreshTools()
                    } label: {
                        HStack {
                            Text(L("Test connection"))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            if busy { ProgressView().controlSize(.small) }
                        }
                    }
                    .disabled(busy)
                }
            } header: {
                VoxtSectionHeader(L("Advanced"))
                    .textCase(nil)
            }

            // 4. Native iOS Bottom Account Actions
            if current.connected {
                Section {
                    if current.authMode == .oauth {
                        Button {
                            runOAuth()
                        } label: {
                            Text(L("Re-authorize"))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                        }
                        .disabled(busy)
                    }
                    Button(role: .destructive) {
                        confirmDisconnect = true
                    } label: {
                        Text(VoxtConnectorDirectory.preset(id: current.id) == nil ? L("Remove service") : L("Disconnect"))
                            .voxtText(.body)
                            .foregroundStyle(Color.red.opacity(busy ? 0.36 : 1.0))
                    }
                    .opacity(model.isScopeLocked(.mcpServers) ? 0.36 : 1.0)
                    .disabled(busy || model.isScopeLocked(.mcpServers))
                } footer: {
                    if model.isScopeLocked(.mcpServers), let notice = model.managedOrganizationNotice {
                        Text(notice)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(model.localizedConnectorName(current))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            customHeaderInput = current.customHeaderName
            if current.authMode == .customHeader {
                selectedAuthMode = .customHeader
            }
        }
        .sheet(isPresented: $showDestinationSheet) {
            ConnectorDestinationPickerSheet(model: model, connectorID: connectorID)
                .voxtThemed()
        }
        .confirmationDialog(
            L("Disconnect %@?", model.localizedConnectorName(current)),
            isPresented: $confirmDisconnect,
            titleVisibility: .visible
        ) {
            Button(VoxtConnectorDirectory.preset(id: current.id) == nil ? L("Remove service") : L("Disconnect"), role: .destructive) {
                let wasCustom = VoxtConnectorDirectory.preset(id: current.id) == nil
                model.removeOrDisconnectConnector(id: connectorID)
                if wasCustom { dismiss() }
            }
            Button(L("Cancel"), role: .cancel) {}
        } message: {
            Text(L("Existing documents stay untouched. Voxt will stop sending new items until you reconnect."))
        }
    }

    private func headerSubtitle(for current: KotoMCPServerConfig) -> String {
        if !current.connected {
            return model.connectorOutcomeSubtitle(current)
        }
        if current.needsReconnect {
            return L("Session expired")
        }
        return model.defaultDestinationDisplay(for: current)
    }

    private func destinationFooter(for current: KotoMCPServerConfig) -> String {
        switch current.voxtKind {
        case .notion:
            return L("Defaults to a private draft page. Search or paste a Notion page link to save under a specific parent.")
        case .feishu, .lark:
            return L("Defaults to My Library. Paste a Drive folder or Wiki link to change the default destination.")
        case .linear:
            return L("Choose a team when saving as an issue, or save directly as a private document.")
        case .confluence:
            return L("Choose a space or paste a Confluence space or page link.")
        case .asana:
            return L("Choose a workspace or project, or paste an Asana project link.")
        case .jira:
            return L("Choose a Jira project or paste a project or issue link.")
        case .github:
            return L("Choose a repository or enter owner/repo.")
        case .todoist:
            return L("Defaults to Inbox. Choose a project or paste a Todoist project link.")
        case .clickup:
            return L("Choose a ClickUp list or paste a list link.")
        case .monday:
            return L("Choose a monday.com board or paste a board link.")
        case .hubspot:
            return L("Choose a HubSpot record or paste a record link.")
        case .custom:
            return L("Choose the default content format sent to this service.")
        }
    }

    private func toolSelectionBinding(_ current: KotoMCPServerConfig) -> Binding<String> {
        Binding(
            get: { current.resolvedTool?.name ?? current.defaultTool },
            set: { newTool in
                var updated = current
                updated.defaultTool = newTool
                model.upsertConnector(updated)
            }
        )
    }

    private func scopeSelectionBinding(_ current: KotoMCPServerConfig) -> Binding<KotoMCPContentScope> {
        Binding(
            get: { current.contentScope },
            set: { newScope in
                var updated = current
                updated.contentScope = newScope
                model.upsertConnector(updated)
            }
        )
    }

    private func runOAuth() {
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.connectConnectorOAuth(id: connectorID)
                statusIsError = false
                statusMessage = L("Connected successfully.")
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func submitManualCallback() {
        let raw = manualCallbackInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return }
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.exchangeConnectorOAuthCallback(id: connectorID, input: raw)
                manualCallbackInput = ""
                showManualPaste = false
                statusIsError = false
                statusMessage = L("Connected successfully.")
            } catch {
                statusIsError = true
                statusMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }

    private func connectWithToken() {
        let tok = tokenInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !tok.isEmpty else { return }
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.connectConnectorWithToken(
                    id: connectorID,
                    token: tok,
                    authMode: selectedAuthMode,
                    customHeaderName: customHeaderInput
                )
                tokenInput = ""
                statusIsError = false
                statusMessage = L("Connected successfully.")
            } catch {
                statusIsError = true
                statusMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }

    private func refreshTools() {
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.refreshConnectorTools(id: connectorID)
                statusIsError = false
                statusMessage = L("Connected")
            } catch {
                statusIsError = true
                statusMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }
}

/// Optional destination picker sheet:
/// - Linear: loads teams via `list_teams`
/// - Notion: searches pages via `notion-search` OR pastes a Notion URL
/// - Feishu / Lark: pastes a Drive folder (`fldcn…`) or Wiki (`wikcn…`) URL, or resets to My Library
struct ConnectorDestinationPickerSheet: View {
    @ObservedObject var model: AppModel
    let connectorID: String

    @State private var query = ""
    @State private var pastedInput = ""
    @State private var options: [ConnectorDestinationOption] = []
    @State private var loading = false
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var config: KotoMCPServerConfig {
        model.connector(id: connectorID) ?? KotoMCPServerConfig(id: connectorID, kind: "custom", name: connectorID, endpoint: "")
    }

    var body: some View {
        let current = config
        NavigationStack {
            Form {
                Section {
                    Button {
                        var updated = current
                        updated.destination = nil
                        model.upsertConnector(updated)
                        dismiss()
                    } label: {
                        HStack {
                            Text(defaultResetLabel(for: current.voxtKind))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            if current.destination == nil {
                                Image(systemName: "checkmark")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(theme.colors.ink.color)
                            }
                        }
                    }
                }

                if current.voxtKind == .notion || current.voxtKind == .github || current.voxtKind == .hubspot {
                    Section {
                        HStack {
                            TextField(searchPlaceholder(for: current.voxtKind), text: $query)
                                .submitLabel(.search)
                                .onSubmit { loadDestinations(for: current.voxtKind) }
                            Button(L("Search")) { loadDestinations(for: current.voxtKind) }
                                .disabled(loading)
                        }
                        if loading {
                            ProgressView().controlSize(.small)
                        } else if options.isEmpty && errorMessage == nil {
                            Text(emptySearchMessage(for: current.voxtKind))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                        ForEach(options) { opt in
                            optionRow(opt, current: current)
                        }
                    } header: {
                        VoxtSectionHeader(sectionTitle(for: current.voxtKind))
                            .textCase(nil)
                    }
                } else if isListableKind(current.voxtKind) {
                    Section {
                        if loading {
                            HStack(spacing: 8) {
                                ProgressView().controlSize(.small)
                                Text(loadingMessage(for: current.voxtKind))
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        } else if options.isEmpty {
                            Button(L("Reload")) { loadDestinations(for: current.voxtKind) }
                        } else {
                            ForEach(options) { opt in
                                optionRow(opt, current: current)
                            }
                        }
                    } header: {
                        VoxtSectionHeader(sectionTitle(for: current.voxtKind))
                            .textCase(nil)
                    }
                }

                Section {
                    TextField(pastePlaceholder(for: current.voxtKind), text: $pastedInput)
                        .noAutoCap()
                        .autocorrectionDisabled()
                    Button(L("Use this location")) {
                        if let parsed = VoxtConnectorDirectory.parseDestination(kind: current.voxtKind, input: pastedInput) {
                            var updated = current
                            updated.destination = parsed
                            model.upsertConnector(updated)
                            dismiss()
                        } else {
                            errorMessage = L("Could not recognize that link or ID.")
                        }
                    }
                    .disabled(pastedInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                } header: {
                    VoxtSectionHeader(L("Paste link or ID"))
                        .textCase(nil)
                }

                if let errorMessage {
                    Section {
                        VoxtNotice(tone: .error, message: errorMessage)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Default location"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .task {
                if current.voxtKind == .notion || current.voxtKind == .github || current.voxtKind == .hubspot || isListableKind(current.voxtKind) {
                    loadDestinations(for: current.voxtKind)
                }
            }
        }
    }

    @ViewBuilder
    private func optionRow(_ opt: ConnectorDestinationOption, current: KotoMCPServerConfig) -> some View {
        Button {
            var updated = current
            updated.destination = opt.asDestination
            model.upsertConnector(updated)
            dismiss()
        } label: {
            HStack {
                Text(opt.label)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                Spacer()
                if current.destination?.id == opt.id {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                }
            }
        }
    }

    private func isListableKind(_ kind: VoxtConnectorKind) -> Bool {
        switch kind {
        case .linear, .confluence, .jira, .asana, .todoist, .clickup, .monday:
            return true
        case .notion, .feishu, .lark, .github, .hubspot, .custom:
            return false
        }
    }

    private func searchPlaceholder(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .notion: return L("Search Notion pages…")
        case .github: return L("Search repositories…")
        case .hubspot: return L("Search HubSpot records…")
        default: return L("Search…")
        }
    }

    private func emptySearchMessage(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .notion: return L("No matching pages.")
        case .github: return L("No matching repositories.")
        case .hubspot: return L("No matching records.")
        default: return L("No matching items.")
        }
    }

    private func sectionTitle(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .notion: return L("Search workspace")
        case .linear: return L("Linear teams")
        case .confluence: return L("Confluence spaces")
        case .jira: return L("Jira projects")
        case .asana: return L("Asana projects")
        case .github: return L("GitHub repositories")
        case .todoist: return L("Todoist projects")
        case .clickup: return L("ClickUp lists")
        case .monday: return L("monday.com boards")
        case .hubspot: return L("HubSpot records")
        case .feishu, .lark, .custom: return L("Default location")
        }
    }

    private func loadingMessage(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .linear: return L("Loading teams…")
        default: return L("Loading…")
        }
    }

    private func defaultResetLabel(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .notion: return L("Private draft")
        case .feishu, .lark: return L("My Library")
        case .linear: return L("Private document")
        case .todoist: return L("Inbox")
        case .confluence, .asana, .jira, .github, .clickup, .monday, .hubspot, .custom: return L("Default")
        }
    }

    private func pastePlaceholder(for kind: VoxtConnectorKind) -> String {
        switch kind {
        case .notion: return L("Paste Notion page link or ID")
        case .feishu: return L("Paste Feishu folder or Wiki link")
        case .lark: return L("Paste Lark folder or Wiki link")
        case .linear: return L("Enter Linear team key or ID")
        case .confluence: return L("Paste Confluence space or page link")
        case .asana: return L("Paste Asana project link or GID")
        case .jira: return L("Paste Jira project link or key")
        case .github: return L("Enter owner/repo or GitHub link")
        case .todoist: return L("Paste Todoist project link or ID")
        case .clickup: return L("Paste ClickUp list link or ID")
        case .monday: return L("Paste monday.com board link or ID")
        case .hubspot: return L("Paste HubSpot record link or type:id")
        case .custom: return L("Optional destination ID")
        }
    }

    private func loadDestinations(for kind: VoxtConnectorKind) {
        loading = true
        errorMessage = nil
        Task {
            defer { loading = false }
            do {
                options = try await model.fetchConnectorDestinations(connectorID: connectorID, query: query)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }
}

/// Minimal 2-field Custom MCP sheet (Name + Server URL up front; auth collapsed under Advanced).
struct AddCustomConnectorSheet: View {
    @ObservedObject var model: AppModel
    var initialEndpoint: String = ""
    @State private var name = ""
    @State private var endpoint = ""
    @State private var showAdvanced = false
    @State private var authMode: KotoMCPAuthMode = .oauth
    @State private var headerName = "Authorization"
    @State private var token = ""
    @State private var busy = false
    @State private var errorMessage: String?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField(L("Name"), text: $name)
                    TextField(L("Server URL, https://…"), text: $endpoint)
                        .noAutoCap()
                        .autocorrectionDisabled()
                        .urlKeyboard()
                } footer: {
                    Text(L("Supports remote Streamable-HTTP MCP servers with OAuth or token auth."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    DisclosureGroup(L("Authentication"), isExpanded: $showAdvanced) {
                        Picker(L("Auth method"), selection: $authMode) {
                            Text(L("OAuth sign-in")).tag(KotoMCPAuthMode.oauth)
                            Text(L("Bearer token")).tag(KotoMCPAuthMode.bearerToken)
                            Text(L("Custom header")).tag(KotoMCPAuthMode.customHeader)
                            Text(L("None")).tag(KotoMCPAuthMode.none)
                        }
                        if authMode == .customHeader {
                            TextField(L("Header name"), text: $headerName)
                                .noAutoCap()
                                .autocorrectionDisabled()
                        }
                        if authMode == .bearerToken || authMode == .customHeader {
                            SecureField(L("Access token"), text: $token)
                                .noAutoCap()
                                .autocorrectionDisabled()
                        }
                    }
                }

                if let errorMessage {
                    Section {
                        VoxtNotice(tone: .error, message: errorMessage)
                    }
                }
            }
            .onAppear {
                if endpoint.isEmpty && !initialEndpoint.isEmpty {
                    endpoint = initialEndpoint
                    if name.isEmpty, let host = URL(string: initialEndpoint)?.host {
                        name = host.replacingOccurrences(of: #"^(www|mcp|api)\."#, with: "", options: .regularExpression)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Add custom service"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                        .disabled(busy)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(busy ? L("Connecting…") : L("Connect")) {
                        submit()
                    }
                    .disabled(busy || endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }

    private func submit() {
        busy = true
        errorMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.addCustomConnector(
                    name: name,
                    endpoint: endpoint,
                    authMode: authMode,
                    customHeaderName: headerName,
                    token: token
                )
                dismiss()
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }
}
