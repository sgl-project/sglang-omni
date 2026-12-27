import SwiftUI
import VoxtBridge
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

/// Layer 1: Single source of truth for AI provider accounts (`Settings → Providers`).
/// Every provider—built-in (`Apple Speech`), local runtime (`On-Device ANE`), or cloud/self-hosted—
/// sits symmetrically in one neutral list with zero forced priority.
struct ProvidersHubView: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @State private var showingCatalogSheet = false
    @Environment(\.voxtTheme) private var theme

    private var trimmedQuery: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private var showAppleSpeechRow: Bool {
        trimmedQuery.isEmpty
            || "apple speech ios offline built-in 语音 系统 苹果".contains(trimmedQuery)
            || L("Apple Speech").lowercased().contains(trimmedQuery)
            || L("Speech only, built-in").lowercased().contains(trimmedQuery)
    }

    private var showLocalANERow: Bool {
        guard model.isLocalANEProviderActive else { return false }
        return trimmedQuery.isEmpty
            || "on-device ane local qwen offline coreml coreai 本机 离线 模型".contains(trimmedQuery)
            || L("On-Device ANE").lowercased().contains(trimmedQuery)
            || L("Speech & Language, on-device").lowercased().contains(trimmedQuery)
            || L("Speech only, on-device").lowercased().contains(trimmedQuery)
    }

    private var filteredConfiguredAccounts: [ProviderAccount] {
        model.providerStore.accounts.filter { account in
            guard !trimmedQuery.isEmpty else { return true }
            let name = model.accountDisplayName(account).lowercased()
            let entry = model.catalogEntry(for: account)
            return name.contains(trimmedQuery)
                || account.id.lowercased().contains(trimmedQuery)
                || account.email.lowercased().contains(trimmedQuery)
                || account.llmBaseURL.lowercased().contains(trimmedQuery)
                || (entry?.keywords.contains(where: { $0.lowercased().contains(trimmedQuery) }) ?? false)
        }
    }

    private var visibleProviderCount: Int {
        (showAppleSpeechRow ? 1 : 0) + (showLocalANERow ? 1 : 0) + filteredConfiguredAccounts.count
    }

    var body: some View {
        Form {
            Section {
                VoxtSearchField(
                    L("Search connected accounts…"),
                    text: $search,
                    identifier: "providers.search"
                )
                .listRowInsets(EdgeInsets(top: 0, leading: 0, bottom: 0, trailing: 0))
                .listRowBackground(Color.clear)
            }

            // Single neutral peer list: Apple Speech, optional On-Device ANE, and connected cloud/self-hosted accounts.
            Section {
                if showAppleSpeechRow {
                    NavigationLink {
                        AppleSpeechProviderDetailView(model: model)
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconBadge("waveform", size: 32, cornerRadius: 8, bordered: true)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("Apple Speech"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(L("Speech only, built-in"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                            }
                            Spacer(minLength: VoxtSpacing.sp2)
                            Text(L("1 model"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                        .padding(.vertical, 2)
                    }
                    .accessibilityIdentifier("providers.appleSpeech")
                }

                if showLocalANERow {
                    NavigationLink {
                        LocalANEProviderDetailView(model: model)
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconBadge("cpu", size: 32, cornerRadius: 8, bordered: true)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(L("On-Device ANE"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(LocalEngines.available ? L("Speech & Language, on-device") : L("Speech only, on-device"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                            }
                            Spacer(minLength: VoxtSpacing.sp2)
                            let count = model.installedLocalANEModelCount
                            Text(count == 0 ? L("Not installed") : (count == 1 ? L("1 model") : L("%d models", count)))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                        .padding(.vertical, 2)
                    }
                    .accessibilityIdentifier("providers.localANE")
                }

                ForEach(filteredConfiguredAccounts) { account in
                    NavigationLink {
                        if account.providerID == "codex" {
                            CodexAccountDetailView(model: model, accountID: account.id)
                        } else {
                            ProviderAccountDetailView(
                                model: model,
                                existingAccount: account,
                                entry: model.catalogEntry(for: account)
                            )
                        }
                    } label: {
                        configuredAccountRow(account)
                    }
                    .accessibilityIdentifier("providers.configured.\(account.id)")
                    .swipeActions(edge: .trailing) {
                        if !model.isScopeLocked(.providers) {
                            Button(L("Delete"), role: .destructive) {
                                model.removeProviderAccount(id: account.id)
                            }
                        }
                    }
                }

                if visibleProviderCount == 0 {
                    Text(L("No matching providers."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            } header: {
                VoxtSectionHeader(
                    visibleProviderCount == 0
                        ? L("Providers")
                        : "\(L("Providers")) (\(visibleProviderCount))"
                )
                .textCase(nil)
            } footer: {
                if model.isScopeLocked(.providers), let notice = model.managedOrganizationNotice {
                    Text(notice)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            // Single clear bottom action: + Add provider account (hidden when locked by MDM)
            if !model.isScopeLocked(.providers) {
                Section {
                    Button {
                        VoxtHaptics.lightImpact()
                        showingCatalogSheet = true
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Image(systemName: "plus")
                                .font(.system(size: 13.5, weight: .semibold))
                            Text(L("Add provider account"))
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .listRowInsets(EdgeInsets(top: 6, leading: 2, bottom: 6, trailing: 2))
                    .listRowBackground(Color.clear)
                    .accessibilityIdentifier("providers.add")
                } footer: {
                    Text(L("Add multiple accounts for the same provider (e.g. Personal / Work). Save a key once to share it across Speech and Language models."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Providers"))
        .inlineTitle()
        .hideTabBarOnPush()
        .sheet(isPresented: $showingCatalogSheet) {
            ProviderCatalogSheet(model: model)
                .voxtThemed()
        }
        .task {
            await model.refreshCodexAuthStatus()
        }
    }

    private func configuredAccountRow(_ account: ProviderAccount) -> some View {
        let modelCount = model.enabledModelCount(for: account)
        let expired = account.providerID == "codex" && (model.codexNeedsReconnectAccountIDs.contains(account.id) || model.codexKeychainItem(for: account.id).isEmpty)
        return HStack(spacing: VoxtSpacing.sp3) {
            AppFaviconView(
                url: model.accountFaviconURL(account),
                glyph: model.accountGlyph(account),
                bundledID: account.providerID == "custom" ? nil : account.providerID
            )
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: model.accountDisplayName(account))
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                Text(configuredSubtitle(for: account))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }
            Spacer(minLength: VoxtSpacing.sp2)
            if expired {
                VoxtBadge(L("Sign in again"))
            } else {
                Text(modelCount == 1 ? L("1 model") : L("%d models", modelCount))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
        .padding(.vertical, 2)
    }

    private func configuredSubtitle(for account: ProviderAccount) -> String {
        if account.providerID == "codex" {
            return account.email.isEmpty ? L("Signed in") : account.email
        }
        if account.providerID == "custom" {
            let raw = account.llmBaseURL.isEmpty ? account.speechEndpoint : account.llmBaseURL
            return URL(string: raw)?.host ?? L("OpenAI-compatible")
        }
        switch (account.supportsSpeech, account.supportsLanguage) {
        case (true, true): return L("Speech & Language")
        case (true, false): return L("Speech only")
        default: return L("Language only")
        }
    }
}

/// Searchable provider catalog sheet opened from `+ Add provider account`.
/// Selecting any provider opens a fresh account instance setup (naturally supporting multi-account).
struct ProviderCatalogSheet: View {
    @ObservedObject var model: AppModel
    @State private var search = ""
    @State private var selectedEntry: AIProviderEntry?
    @State private var showingCustom = false
    @State private var confirmAddLocalANE = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var query: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private var entries: [AIProviderEntry] {
        let all = AIProviderCatalog.allEntries()
        guard !query.isEmpty else { return all }
        return all.filter { entry in
            entry.displayName.lowercased().contains(query)
                || entry.id.lowercased().contains(query)
                || entry.websiteDomain.lowercased().contains(query)
                || entry.keywords.contains(where: { $0.lowercased().contains(query) })
        }
    }

    private var showLocalANECatalogRow: Bool {
        query.isEmpty
            || "on-device ane local qwen offline neural engine 本机 离线 模型".contains(query)
            || L("On-Device ANE").lowercased().contains(query)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    VoxtSearchField(
                        L("Search providers…"),
                        text: $search,
                        identifier: "providers.catalog.search"
                    )
                    .listRowInsets(EdgeInsets(top: 0, leading: 0, bottom: 0, trailing: 0))
                    .listRowBackground(Color.clear)
                }

                Section {
                    if showLocalANECatalogRow {
                        let alreadyAdded = model.isLocalANEProviderActive
                        Button {
                            if alreadyAdded {
                                dismiss()
                            } else {
                                confirmAddLocalANE = true
                            }
                        } label: {
                            HStack(spacing: VoxtSpacing.sp3) {
                                VoxtIconBadge("cpu", size: 32, cornerRadius: 8, bordered: true)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("On-Device ANE"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(LocalEngines.available ? L("Speech & Language, on-device") : L("Speech only, on-device"))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                if alreadyAdded {
                                    Text(L("Added"))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                } else {
                                    Image(systemName: "chevron.right")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textMuted.color)
                                }
                            }
                            .contentShape(Rectangle())
                            .padding(.vertical, 2)
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("providers.available.localANE")
                    }

                    ForEach(entries) { entry in
                        Button {
                            selectedEntry = entry
                        } label: {
                            HStack(spacing: VoxtSpacing.sp3) {
                                AppFaviconView(url: entry.faviconURL, glyph: entry.glyph, bundledID: entry.id)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(verbatim: AIProviderCatalog.localizedDisplayName(for: entry))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(entrySubtitle(entry))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                            .padding(.vertical, 2)
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("providers.available.\(entry.id)")
                    }
                } header: {
                    VoxtSectionHeader(L("Built-in providers"))
                        .textCase(nil)
                }

                Section {
                    Button {
                        showingCustom = true
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            VoxtIconBadge("plus", size: 32, cornerRadius: 8, bordered: true)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L("Add OpenAI-compatible provider…"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(L("Custom base URL, multiple accounts, or local proxy"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                            }
                        }
                        .padding(.vertical, 2)
                    }
                    .accessibilityIdentifier("providers.addCustom")
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Add provider"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                }
            }
            .sheet(item: $selectedEntry) { entry in
                AddProviderAccountSheet(model: model, preselectedEntry: entry, onSaved: { dismiss() })
                    .voxtThemed()
            }
            .sheet(isPresented: $showingCustom) {
                AddProviderAccountSheet(model: model, preselectedEntry: nil, onSaved: { dismiss() })
                    .voxtThemed()
            }
            .alert(L("Experimental feature"), isPresented: $confirmAddLocalANE) {
                Button(L("Cancel"), role: .cancel) {}
                Button(L("Continue")) {
                    model.addLocalANEProvider()
                    VoxtHaptics.success()
                    dismiss()
                }
            } message: {
                Text(L("On-Device ANE models are experimental. They use significantly more memory and battery and may warm up your iPhone."))
            }
        }
        .presentationDetents([.large])
        .presentationDragIndicator(.visible)
    }

    private func entrySubtitle(_ entry: AIProviderEntry) -> String {
        let capability: String
        switch entry.capability {
        case .all, .speechAndLanguage: capability = L("Speech & Language")
        case .speechOnly: capability = L("Speech only")
        case .languageOnly: capability = L("Language only")
        }
        if entry.isSignIn { return L("%@, account sign-in", capability) }
        if entry.id == "openrouter" { return L("%@, sign-in or API key", capability) }
        if entry.keyOptional { return L("%@, runs locally", capability) }
        return capability
    }
}

/// Dedicated ChatGPT (OpenAI) Sign-In detail screen supporting 1 or multiple signed-in accounts.
struct CodexAccountDetailView: View {
    @ObservedObject var model: AppModel
    var accountID: String?

    @State private var activeAccountID: String?
    @State private var label = ""
    @State private var busy = false
    @State private var showManualPaste = false
    @State private var manualCallback = ""
    @State private var statusMessage: String?
    @State private var statusIsError = false
    @State private var confirmSignOut = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var currentAccount: ProviderAccount? {
        let targetID = activeAccountID ?? accountID
        if let targetID {
            return model.configuredCodexAccounts.first(where: { $0.id == targetID })
        }
        return nil
    }

    var body: some View {
        let entry = AIProviderCatalog.codexSignIn
        let account = currentAccount
        let signedIn = account != nil && !model.codexKeychainItem(for: account!.id).isEmpty
        let needsReconnect = account.map { model.codexNeedsReconnectAccountIDs.contains($0.id) } ?? false

        Form {
            Section {
                HStack(spacing: VoxtSpacing.sp3) {
                    AppFaviconView(url: entry.faviconURL, glyph: entry.glyph, bundledID: entry.id, size: 36, cornerRadius: 9)
                    VStack(alignment: .leading, spacing: 3) {
                        Text(verbatim: account.map(model.accountDisplayName) ?? entry.displayName)
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(
                            signedIn
                                ? (needsReconnect
                                    ? L("Session expired")
                                    : ((account?.email.isEmpty == false ? account?.email : nil) ?? L("Signed in")))
                                : L("Not signed in")
                        )
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    Spacer()
                }
                .padding(.vertical, 2)

                TextField(L("Account label (optional, e.g. Personal / Work)"), text: $label)
                    .onSubmit { saveLabel() }

                if !signedIn {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Button {
                            signIn(forceFresh: !model.configuredCodexAccounts.isEmpty)
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(L("Sign in with ChatGPT"))
                            }
                        }
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .disabled(busy)
                        .accessibilityIdentifier("providers.codex.signIn")

                        Button {
                            withAnimation(.easeInOut(duration: 0.2)) {
                                showManualPaste.toggle()
                            }
                        } label: {
                            Text(L("Having trouble? Paste sign-in link"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.vertical, 4)

                    if showManualPaste {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            TextField(L("Paste callback URL or code"), text: $manualCallback)
                                .noAutoCap()
                                .autocorrectionDisabled()
                            Button(L("Complete sign-in")) {
                                completeManual()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                            .disabled(busy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                } else if let account {
                    if needsReconnect {
                        VoxtNotice(tone: .warning, message: L("Provider sign-in expired or missing. Sign in again in Settings → Providers."))
                        Button {
                            signIn(forceFresh: true)
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                if busy { ProgressView().controlSize(.small) }
                                Text(L("Sign in again"))
                            }
                        }
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .disabled(busy)
                        .accessibilityIdentifier("providers.codex.signInAgain")
                    }

                    Button(L("Save label")) {
                        saveLabel()
                    }
                    .buttonStyle(.voxt(.secondary, size: .compact))

                    NavigationLink {
                        ProviderModelCatalogView(model: model, accountID: account.id)
                    } label: {
                        VoxtSettingRow(
                            title: L("Manage models"),
                            value: {
                                let c = model.enabledModelCount(for: account)
                                return c == 1 ? L("1 model") : L("%d models", c)
                            }()
                        )
                    }

                    Button {
                        testConnection(account: account)
                    } label: {
                        HStack {
                            Text(L("Test connection"))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            if busy { ProgressView().controlSize(.small) }
                        }
                    }
                    .disabled(busy)

                    if !needsReconnect {
                        Button {
                            signIn(forceFresh: true)
                        } label: {
                            HStack {
                                Text(L("Sign in again"))
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Spacer()
                                if busy { ProgressView().controlSize(.small) }
                            }
                        }
                        .disabled(busy)
                        .accessibilityIdentifier("providers.codex.signInAgain")
                    }

                    Button {
                        withAnimation(.easeInOut(duration: 0.2)) {
                            showManualPaste.toggle()
                        }
                    } label: {
                        Text(L("Having trouble? Paste sign-in link"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    .buttonStyle(.plain)

                    if showManualPaste {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            TextField(L("Paste callback URL or code"), text: $manualCallback)
                                .noAutoCap()
                                .autocorrectionDisabled()
                            Button(L("Complete sign-in")) {
                                completeManual()
                            }
                            .buttonStyle(.voxt(.secondary, size: .compact))
                            .disabled(busy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                }

                if let statusMessage {
                    VoxtNotice(tone: statusIsError ? .error : .neutral, message: statusMessage)
                        .accessibilityIdentifier("provider.detail.statusMessage")
                }
            } footer: {
                Text(L("ChatGPT sign-in powers text cleanup, translation, and summaries. Speech transcription uses on-device or a speech provider."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            if signedIn {
                Section {
                    Button {
                        addAnotherAccount()
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Image(systemName: "plus")
                                .font(.system(size: 13, weight: .semibold))
                            Text(L("Add another ChatGPT account"))
                        }
                        .foregroundStyle(theme.colors.textPrimary.color)
                    }
                    .disabled(busy)

                    Button(L("Sign out"), role: .destructive) {
                        confirmSignOut = true
                    }
                } footer: {
                    Text(L("Each ChatGPT sign-in stays on this device so sessions never interfere across devices."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(Text(verbatim: account.map(model.accountDisplayName) ?? entry.displayName))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            activeAccountID = accountID
            label = currentAccount?.label ?? ""
        }
        .task {
            await model.refreshCodexAuthStatus()
        }
        .confirmationDialog(L("Sign out of OpenAI?"), isPresented: $confirmSignOut, titleVisibility: .visible) {
            Button(L("Sign out"), role: .destructive) {
                if let id = currentAccount?.id {
                    model.signOutOpenAI(accountID: id)
                }
                dismiss()
            }
            Button(L("Cancel"), role: .cancel) {}
        }
    }

    private func saveLabel() {
        guard var account = currentAccount else { return }
        account.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
        _ = model.saveProviderAccount(account, apiKey: nil)
        statusIsError = false
        statusMessage = L("Saved.")
    }

    private func signIn(forceFresh: Bool) {
        busy = true
        statusMessage = nil
        let targetID = currentAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { busy = false }
            do {
                let email = try await model.startOpenAISignIn(
                    targetAccountID: targetID,
                    label: cleanLabel,
                    forceFreshLogin: forceFresh
                )
                activeAccountID = targetID ?? model.configuredCodexAccounts.last(where: {
                    email.isEmpty || $0.email.caseInsensitiveCompare(email) == .orderedSame
                })?.id ?? model.configuredCodexAccounts.last?.id
                statusIsError = false
                statusMessage = email.isEmpty ? L("Signed in") : L("Signed in as %@", email)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func addAnotherAccount() {
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                let email = try await model.startOpenAISignIn(targetAccountID: nil, label: "", forceFreshLogin: true)
                statusIsError = false
                statusMessage = email.isEmpty ? L("Signed in") : L("Signed in as %@", email)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func completeManual() {
        busy = true
        statusMessage = nil
        let raw = manualCallback
        let targetID = currentAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { busy = false }
            do {
                let email = try await model.exchangeOpenAICallback(raw, targetAccountID: targetID, label: cleanLabel)
                activeAccountID = targetID ?? model.configuredCodexAccounts.last(where: {
                    email.isEmpty || $0.email.caseInsensitiveCompare(email) == .orderedSame
                })?.id ?? model.configuredCodexAccounts.last?.id
                manualCallback = ""
                showManualPaste = false
                statusIsError = false
                statusMessage = email.isEmpty ? L("Signed in") : L("Signed in as %@", email)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func testConnection(account: ProviderAccount) {
        busy = true
        statusMessage = nil
        Task {
            defer { busy = false }
            do {
                let res = try await model.core.testProvider(
                    CoreProvider(
                        preset: "codex",
                        baseURL: model.presets.first(where: { $0.id == "codex" })?.baseURL ?? "https://api.openai.com/v1",
                        model: model.settings.languageModel.preset == account.id ? model.settings.languageModel.model : "",
                        key: model.codexKeychainItem(for: account.id)
                    )
                )
                model.persistRotatedLanguageModelKey(res.rotatedKey, preset: account.id)
                model.markCodexAccountNeedsReconnect(id: account.id, needsReconnect: false)
                statusIsError = false
                statusMessage = L("Connected (%d ms)", res.latencyMillis)
            } catch {
                if let coreErr = error as? CoreError, coreErr.code == CoreError.config, coreErr.field == "sign_in" {
                    model.markCodexAccountNeedsReconnect(id: account.id, needsReconnect: true)
                } else if error.localizedDescription.lowercased().contains("sign_in")
                    || error.localizedDescription.lowercased().contains("sign-in expired") {
                    model.markCodexAccountNeedsReconnect(id: account.id, needsReconnect: true)
                }
                statusIsError = true
                statusMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }
}

/// Shared API key, endpoint & multi-account detail view for any built-in or custom OpenAI-compatible provider.
struct ProviderAccountDetailView: View {
    @ObservedObject var model: AppModel
    let existingAccount: ProviderAccount?
    let entry: AIProviderEntry?

    @State private var currentAccountID: String?
    @State private var label = ""
    @State private var apiKey = ""
    @State private var showAPIKey = false
    @State private var llmBaseURL = ""
    @State private var speechEndpoint = ""
    @State private var appID = ""
    @State private var defaultModelID = ""
    @State private var initialSavedModelID = ""
    @State private var hasHydrated = false
    @State private var selectedRegion: AIProviderRegion? = nil
    @State private var supportsSpeech = false
    @State private var supportsLanguage = true
    @State private var speechTransport: SpeechTransport = .automatic
    @State private var pendingSpeechTransport: SpeechTransport? = nil
    @State private var transportOptions = SpeechTransportsResult(supported: [], defaultLive: "batch", defaultBatch: "batch")
    @State private var showAdvanced = false
    @State private var showManualPaste = false
    @State private var manualCallback = ""
    @State private var oauthBusy = false
    @State private var addAnotherEntry: AIProviderEntry? = nil
    @State private var isHydrating = true
    @State private var statusMessage: String?
    @State private var statusIsError = false
    @State private var testing = false
    @State private var showSaveAfterTestAlert = false
    @State private var didSaveSuccessfully = false
    @State private var postSavePickerSheet: AppModel.ModelReselectionTarget? = nil
    @State private var discoveringModels = false
    @State private var confirmRemove = false
    @Environment(\.openURL) private var openURL
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    static func preferredAccountForHydration(live: ProviderAccount?, existing: ProviderAccount?) -> ProviderAccount? {
        live ?? existing
    }

    private var isCustom: Bool {
        (existingAccount?.providerID ?? entry?.id ?? "custom") == "custom"
    }

    private var liveAccount: ProviderAccount? {
        guard let id = currentAccountID ?? existingAccount?.id else { return nil }
        return model.configuredProviderAccounts.first(where: { $0.id == id }) ?? existingAccount
    }

    private var resolvedProviderID: String {
        liveAccount?.providerID ?? entry?.id ?? "custom"
    }

    private var supportsDualRegion: Bool {
        !isCustom && AIProviderRegion.supportsDualRegion(providerID: resolvedProviderID)
    }

    private var activeRegionEndpoints: AIProviderRegion.RegionEndpoints? {
        guard supportsDualRegion, let selectedRegion else { return nil }
        return AIProviderRegion.endpoints(for: resolvedProviderID, region: selectedRegion)
    }

    private var displayTitle: String {
        if let account = liveAccount {
            return model.accountDisplayName(account)
        }
        return entry?.displayName ?? L("Custom (OpenAI-compatible)")
    }

    private var providersLocked: Bool {
        model.isScopeLocked(.providers)
    }

    var body: some View {
        Form {
            Section {
                HStack(spacing: VoxtSpacing.sp3) {
                    let resolvedProviderID = liveAccount?.providerID ?? entry?.id ?? "custom"
                    AppFaviconView(
                        url: liveAccount.flatMap(model.accountFaviconURL) ?? entry?.faviconURL,
                        glyph: liveAccount.map(model.accountGlyph) ?? entry?.glyph ?? "AI",
                        bundledID: resolvedProviderID == "custom" ? nil : resolvedProviderID,
                        size: 36,
                        cornerRadius: 9
                    )
                    VStack(alignment: .leading, spacing: 3) {
                        Text(verbatim: displayTitle)
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        Text(capabilityDescription)
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    Spacer()
                }
                .padding(.vertical, 2)

                TextField(
                    isCustom ? L("Name (e.g. Company Gateway)") : L("Account label (optional, e.g. Personal / Work)"),
                    text: $label
                )
                .disabled(providersLocked)

                if supportsDualRegion {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Text(L("Select your account region"))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        NeutralRegionSelector(
                            providerID: resolvedProviderID,
                            selection: $selectedRegion,
                            accessibilityPrefix: "provider.detail.region"
                        ) { next in
                            guard !isHydrating else { return }
                            if let ep = AIProviderRegion.endpoints(for: resolvedProviderID, region: next) {
                                llmBaseURL = ep.llmBaseURL
                                if let speechEP = ep.speechEndpoint {
                                    speechEndpoint = speechEP
                                }
                            }
                        }
                        if selectedRegion == nil {
                            Text(L("Select your account region before saving."))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    .padding(.vertical, 2)
                }

                if isCustom {
                    TextField(L("Base URL, https://…/v1"), text: $llmBaseURL)
                        .noAutoCap()
                        .autocorrectionDisabled()
                        .urlKeyboard()
                        .disabled(providersLocked)
                        .accessibilityIdentifier("provider.detail.llmBaseURL")
                    if supportsLanguage {
                        TextField(L("Model ID (e.g. gpt-4.1-mini)"), text: $defaultModelID)
                            .noAutoCap()
                            .autocorrectionDisabled()
                            .disabled(providersLocked)
                            .accessibilityIdentifier("provider.detail.modelID")
                    }
                    Toggle(L("Language models"), isOn: $supportsLanguage)
                        .disabled(providersLocked)
                        .accessibilityIdentifier("provider.detail.supportsLanguage")
                    Toggle(L("Speech models"), isOn: $supportsSpeech)
                        .disabled(providersLocked)
                        .accessibilityIdentifier("provider.detail.supportsSpeech")
                    if supportsSpeech {
                        TextField(L("Speech endpoint (optional, defaults to Base URL)"), text: $speechEndpoint)
                            .noAutoCap()
                            .autocorrectionDisabled()
                            .urlKeyboard()
                            .disabled(providersLocked)
                            .accessibilityIdentifier("provider.detail.customSpeechEndpoint")
                    }
                }

                if entry?.keyOptional != true {
                    if (liveAccount?.providerID ?? entry?.id) == "openrouter" {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Button {
                                signInOpenRouter()
                            } label: {
                                HStack(spacing: VoxtSpacing.sp2) {
                                    if oauthBusy { ProgressView().controlSize(.small) }
                                    Text(L("Sign in with OpenRouter"))
                                }
                            }
                            .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                            .disabled(oauthBusy)
                            .accessibilityIdentifier("providers.openrouter.signIn")

                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    showManualPaste.toggle()
                                }
                            } label: {
                                Text(L("Having trouble? Paste sign-in link"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .buttonStyle(.plain)

                            if showManualPaste {
                                TextField(L("Paste callback URL or code"), text: $manualCallback)
                                    .noAutoCap()
                                    .autocorrectionDisabled()
                                Button(L("Complete sign-in")) {
                                    completeOpenRouterManual()
                                }
                                .buttonStyle(.voxt(.secondary, size: .compact))
                                .disabled(oauthBusy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }
                        .padding(.vertical, 4)
                    }
                    if isCustom && !providersLocked {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            Button {
                                signInCustomOAuth()
                            } label: {
                                HStack(spacing: VoxtSpacing.sp2) {
                                    if oauthBusy { ProgressView().controlSize(.small) }
                                    Text(L("Sign in with OAuth"))
                                }
                            }
                            .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                            .disabled(oauthBusy || llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            .accessibilityIdentifier("providers.custom.oauthSignIn")

                            Text(L("Optional: auto-discovers OAuth 2.1 login and models if supported by your provider."))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)

                            Button {
                                withAnimation(.easeInOut(duration: 0.2)) {
                                    showManualPaste.toggle()
                                }
                            } label: {
                                Text(L("Having trouble? Paste sign-in link"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .buttonStyle(.plain)

                            if showManualPaste {
                                TextField(L("Paste callback URL or code"), text: $manualCallback)
                                    .noAutoCap()
                                    .autocorrectionDisabled()
                                Button(L("Complete sign-in")) {
                                    completeCustomOAuthManual()
                                }
                                .buttonStyle(.voxt(.secondary, size: .compact))
                                .disabled(oauthBusy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }
                        .padding(.vertical, 4)
                    }
                    let apiKeyPlaceholder = providersLocked
                        ? L("Configured by your organization")
                        : (isCustom ? L("API key (optional)") : L("API key"))
                    HStack(spacing: VoxtSpacing.sp2) {
                        if showAPIKey && !providersLocked {
                            TextField(apiKeyPlaceholder, text: $apiKey)
                                .font(.system(.body, design: .monospaced))
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .disablePasswordPrompt()
                                .disabled(providersLocked)
                                .accessibilityIdentifier("provider.detail.apiKey")
                        } else {
                            SecureField(apiKeyPlaceholder, text: $apiKey)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .disablePasswordPrompt()
                                .disabled(providersLocked)
                                .accessibilityIdentifier("provider.detail.apiKey")
                        }
                        if !providersLocked && !apiKey.isEmpty {
                            Button {
                                showAPIKey.toggle()
                            } label: {
                                Image(systemName: showAPIKey ? "eye.slash" : "eye")
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .frame(width: 28, height: 28)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(showAPIKey ? L("Hide API key") : L("Show API key"))
                            .accessibilityIdentifier("provider.detail.apiKey.toggleVisibility")

                            Button {
                                apiKey = ""
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .foregroundStyle(theme.colors.textMuted.color)
                                    .frame(width: 28, height: 28)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(L("Clear"))
                            .accessibilityIdentifier("provider.detail.apiKey.clear")
                        }
                    }
                } else {
                    Text(L("Runs locally — no API key required."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                if !isCustom {
                    DisclosureGroup(isExpanded: $showAdvanced) {
                        if entry?.llmPresetID != nil {
                            TextField(L("Custom LLM base URL (optional)"), text: $llmBaseURL)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .urlKeyboard()
                                .accessibilityIdentifier("provider.detail.llmBaseURL")
                        }
                        if entry?.speechPresetID != nil {
                            TextField(L("Custom speech endpoint (optional)"), text: $speechEndpoint)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .urlKeyboard()
                                .accessibilityIdentifier("provider.detail.speechEndpoint")
                        }
                        if entry?.speechPresetID == "doubao" {
                            TextField(L("App ID (optional)"), text: $appID)
                                .noAutoCap()
                                .autocorrectionDisabled()
                        }
                        if supportedSpeechTransports.count >= 2 {
                            speechTransportPicker
                        }
                    } label: {
                        Text(L("Advanced"))
                            .accessibilityIdentifier("provider.detail.advanced")
                    }
                } else if supportsSpeech, supportedSpeechTransports.count >= 2 {
                    DisclosureGroup(isExpanded: $showAdvanced) {
                        speechTransportPicker
                    } label: {
                        Text(L("Advanced"))
                            .accessibilityIdentifier("provider.detail.advanced")
                    }
                }

                HStack(spacing: VoxtSpacing.sp2) {
                    Button(L("Save")) {
                        save()
                    }
                    .buttonStyle(.voxt(.primary, size: .compact))
                    .disabled(
                        providersLocked
                        || (supportsDualRegion && selectedRegion == nil)
                        || (isCustom && llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    )
                    .accessibilityIdentifier("provider.detail.save")

                    if liveAccount != nil {
                        Button {
                            Task { await testConnection() }
                        } label: {
                            HStack(spacing: 4) {
                                if testing { ProgressView().controlSize(.small) }
                                Text(testing ? L("Testing…") : L("Test connection"))
                            }
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact))
                        .disabled(testing || (supportsDualRegion && selectedRegion == nil))
                        .accessibilityIdentifier("provider.detail.testConnection")
                    }
                }

                let portalURL = activeRegionEndpoints?.keyURL ?? entry.flatMap { model.providerKeyURL(for: $0) }
                if let portal = portalURL {
                    Button {
                        openURL(portal)
                    } label: {
                        HStack {
                            Text(L("Get API key"))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                    }
                }

                if let statusMessage {
                    VoxtNotice(tone: statusIsError ? .error : .neutral, message: statusMessage)
                        .accessibilityIdentifier("provider.detail.statusMessage")
                }

                if didSaveSuccessfully && !statusIsError, let account = liveAccount {
                    let nudge = Self.postSaveNudgeTargets(for: account, model: model)
                    if nudge.speech != nil {
                        Button {
                            VoxtHaptics.selection()
                            postSavePickerSheet = .speech
                        } label: {
                            HStack {
                                Text(L("Choose speech model"))
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(theme.colors.ink.color)
                                Spacer()
                                Image(systemName: "arrow.right")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(theme.colors.control.color)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("provider.detail.jumpSpeechPicker")
                    }
                    if nudge.language != nil {
                        Button {
                            VoxtHaptics.selection()
                            postSavePickerSheet = .language
                        } label: {
                            HStack {
                                Text(L("Choose language model"))
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(theme.colors.ink.color)
                                Spacer()
                                Image(systemName: "arrow.right")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .fill(theme.colors.control.color)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                            )
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("provider.detail.jumpLanguagePicker")
                    }
                }
            } header: {
                VoxtSectionHeader(L("Credentials"))
                    .textCase(nil)
            } footer: {
                if let selectedRegion, let ep = activeRegionEndpoints {
                    let regionName = selectedRegion == .china ? L("China Mainland") : L("International")
                    if supportsSpeech && supportsLanguage {
                        Text(L("Currently using %@ (%@). This key is shared automatically between Speech models and Language models.", regionName, ep.hostLabel))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    } else {
                        Text(L("Currently using %@ (%@).", regionName, ep.hostLabel))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                } else if supportsSpeech && supportsLanguage {
                    Text(L("This key is shared automatically between Speech models and Language models."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if let account = liveAccount {
                Section {
                    NavigationLink {
                        ProviderModelCatalogView(model: model, accountID: account.id)
                    } label: {
                        let enabled = model.enabledModelCount(for: account)
                        let verifiedTotal = model.totalCatalogModelCount(for: account)
                        let visibleTotal = max(model.totalVisibleCatalogModelCount(for: account), enabled)
                        let hasUnclassified = !model.unclassifiedModels(for: account).isEmpty
                        VoxtSettingRow(
                            title: L("Manage models"),
                            value: hasUnclassified
                                ? L("%d enabled, %d total", enabled, visibleTotal)
                                : L("%d / %d enabled", enabled, max(verifiedTotal, enabled))
                        )
                    }
                    .accessibilityIdentifier("providers.manageModels")

                    if !providersLocked && (supportsLanguage || supportsSpeech) && entry?.isSignIn != true && !effectiveDiscoveryBaseURL(for: account).isEmpty {
                        Button {
                            discoverModels(for: account.id)
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                if discoveringModels {
                                    ProgressView().controlSize(.small)
                                }
                                Text(discoveringModels ? L("Discovering models…") : L("Discover models"))
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
                        .disabled(discoveringModels)
                        .accessibilityIdentifier(isCustom ? "providers.custom.discoverModels" : "providers.discoverModels")
                    }
                } header: {
                    VoxtSectionHeader(L("Models"))
                        .textCase(nil)
                } footer: {
                    Text(L("Choose which models from this account appear in your Speech and Language pickers."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    if let entry, !providersLocked {
                        Button {
                            addAnotherEntry = entry
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                Image(systemName: "plus")
                                    .font(.system(size: 13, weight: .semibold))
                                Text(L("Add another %@ account", AIProviderCatalog.localizedDisplayName(for: entry)))
                            }
                            .foregroundStyle(theme.colors.textPrimary.color)
                        }
                    }

                    Button(L("Remove provider"), role: .destructive) {
                        confirmRemove = true
                    }
                    .disabled(providersLocked)
                    .accessibilityIdentifier("provider.detail.remove")
                } footer: {
                    if providersLocked, let notice = model.managedOrganizationNotice {
                        Text(notice)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(Text(verbatim: displayTitle))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            isHydrating = true
            let sourceAccount = Self.preferredAccountForHydration(live: liveAccount, existing: existingAccount)
            if !hasHydrated {
                if let existing = sourceAccount {
                    currentAccountID = existing.id
                    label = existing.label
                    llmBaseURL = existing.llmBaseURL
                    speechEndpoint = existing.speechEndpoint
                    appID = existing.appID
                    supportsSpeech = existing.supportsSpeech
                    supportsLanguage = existing.supportsLanguage
                    if let slotID = model.speechSlotID(for: existing) ?? (existing.providerID == "custom" && existing.supportsSpeech ? existing.id : nil) {
                        speechTransport = model.settings.savedSpeechTransport(forSlotID: slotID)
                    } else {
                        speechTransport = .automatic
                    }
                    apiKey = providersLocked ? "" : model.accountKey(for: existing)
                    if existing.providerID == "custom" {
                        let resolvedModel = model.resolvedTestLanguageModelID(for: existing)
                        defaultModelID = resolvedModel
                        initialSavedModelID = resolvedModel
                    }
                    if AIProviderRegion.supportsDualRegion(providerID: existing.providerID) {
                        if !existing.llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            || !existing.speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            selectedRegion = AIProviderRegion.inferredRegion(
                                providerID: existing.providerID,
                                llmBaseURL: existing.llmBaseURL,
                                speechEndpoint: existing.speechEndpoint
                            )
                        } else {
                            selectedRegion = nil
                        }
                    }
                } else if let entry {
                    supportsSpeech = entry.speechPresetID != nil
                    supportsLanguage = entry.llmPresetID != nil
                    // Multi-account fix: only prefill the legacy default key when adding the FIRST account.
                    apiKey = model.isProviderConfigured(entry) ? "" : model.providerKey(for: entry)
                    if AIProviderRegion.supportsDualRegion(providerID: entry.id) {
                        selectedRegion = nil
                        llmBaseURL = ""
                        speechEndpoint = ""
                    }
                }
                hasHydrated = true
            } else if let fresh = liveAccount, fresh.providerID == "custom" {
                // Returning from Manage models: refresh model only if draft is empty or no longer enabled,
                // without clobbering unsaved edits to URL, label, or API key.
                let draftModel = defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
                if draftModel.isEmpty || (fresh.usesExplicitEnabledModels && !fresh.enabledModels.contains(draftModel)) {
                    let resolvedModel = model.resolvedTestLanguageModelID(for: fresh)
                    defaultModelID = resolvedModel
                    initialSavedModelID = resolvedModel
                }
            }
            Task { @MainActor in
                isHydrating = false
            }
        }
        .onDisappear {
            showAPIKey = false
        }
        .sheet(item: $addAnotherEntry) { entry in
            AddProviderAccountSheet(model: model, preselectedEntry: entry)
                .voxtThemed()
        }
        .confirmationDialog(L("Remove provider?"), isPresented: $confirmRemove, titleVisibility: .visible) {
            Button(L("Remove provider"), role: .destructive) {
                if let id = liveAccount?.id {
                    model.removeProviderAccount(id: id)
                }
                dismiss()
            }
            Button(L("Cancel"), role: .cancel) {}
        }
        .task(id: speechTransportQueryKey) {
            guard supportsSpeech, let slotID = speechTransportSlotID else {
                transportOptions = SpeechTransportsResult(supported: [], defaultLive: "batch", defaultBatch: "batch")
                return
            }
            let canonical = SavedProviderProfile.canonicalPreset(for: slotID)
            let activeModel = liveAccount.map { model.resolvedTestSpeechModelID(for: $0) } ?? defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
            transportOptions = await model.speechTransports(
                preset: canonical,
                endpoint: speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines),
                model: activeModel
            )
        }
        .alert(L("Save changes?"), isPresented: $showSaveAfterTestAlert) {
            Button(L("Save")) {
                save()
            }
            Button(L("Not now"), role: .cancel) {}
        } message: {
            Text(L("Connection succeeded. Save these updated settings?"))
        }
        .alert(
            L("Change recognition mode?"),
            isPresented: Binding(
                get: { pendingSpeechTransport != nil },
                set: { if !$0 { pendingSpeechTransport = nil } }
            )
        ) {
            Button(L("Change mode")) {
                if let pending = pendingSpeechTransport {
                    applySpeechTransport(pending)
                }
                pendingSpeechTransport = nil
            }
            Button(L("Cancel"), role: .cancel) {
                pendingSpeechTransport = nil
            }
        } message: {
            Text(L("Actual support, latency, and stability depend on your provider. Changing this mode may not produce the expected result, and Voxt has limited control over server behavior. Consult your provider's documentation or support if issues occur."))
        }
        .sheet(item: $postSavePickerSheet) { target in
            switch target {
            case .speech:
                ActiveSpeechPickerSheet(model: model)
                    .voxtThemed()
            case .language:
                ActiveLanguagePickerSheet(model: model)
                    .voxtThemed()
            }
        }
    }

    private var capabilityDescription: String {
        switch (supportsSpeech, supportsLanguage) {
        case (true, true): return L("Speech & Language")
        case (true, false): return L("Speech only")
        default: return L("Language only")
        }
    }

    enum PostSaveNudgeKind: Equatable {
        case unconfigured
        case switchAvailable
    }

    @MainActor
    static func postSaveNudgeTargets(
        for account: ProviderAccount,
        model: AppModel
    ) -> (speech: PostSaveNudgeKind?, language: PostSaveNudgeKind?) {
        var speechNudge: PostSaveNudgeKind? = nil
        if account.supportsSpeech, let speechSlot = model.speechSlotID(for: account) {
            let activeHere = model.settings.speech.engine == .remote
                && model.settings.speech.preset == speechSlot
                && model.isActiveSpeechModelConfigured
            if !activeHere {
                speechNudge = model.isActiveSpeechModelConfigured ? .switchAvailable : .unconfigured
            }
        }
        var languageNudge: PostSaveNudgeKind? = nil
        if account.supportsLanguage, let llmSlot = model.llmSlotID(for: account) {
            let activeHere = model.settings.transcribe.cleanup
                && !model.settings.speech.hasLocalCleanupActive
                && model.settings.languageModel.preset == llmSlot
                && model.isActiveLanguageModelConfigured
            if !activeHere {
                languageNudge = model.isActiveLanguageModelConfigured ? .switchAvailable : .unconfigured
            }
        }
        return (speechNudge, languageNudge)
    }

    private func postSaveStatusMessage(base: String, account: ProviderAccount) -> String {
        let nudge = Self.postSaveNudgeTargets(for: account, model: model)
        if nudge.speech == .unconfigured && nudge.language == .unconfigured {
            return base + " " + L("No speech or language model is selected yet.")
        }
        if nudge.speech == .unconfigured {
            return base + " " + L("No speech model is selected yet.")
        }
        if nudge.language == .unconfigured {
            return base + " " + L("No language model is selected yet.")
        }
        if nudge.speech != nil || nudge.language != nil {
            return base + " " + L("Choose a model below if you want to switch.")
        }
        return base
    }

    private func save() {
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !isCustom, entry?.keyOptional != true, trimmedKey.isEmpty {
            didSaveSuccessfully = false
            statusIsError = true
            statusMessage = L("Add the API key first.")
            return
        }
        if var existing = liveAccount {
            existing.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
            existing.llmBaseURL = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
            existing.speechEndpoint = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
            existing.appID = appID.trimmingCharacters(in: .whitespacesAndNewlines)
            if isCustom {
                existing.supportsSpeech = supportsSpeech
                existing.supportsLanguage = supportsLanguage || !supportsSpeech
            }
            if let err = model.saveProviderAccount(existing, apiKey: entry?.keyOptional == true ? nil : trimmedKey) {
                didSaveSuccessfully = false
                statusIsError = true
                statusMessage = L("Couldn't save key (%d).", Int(err))
            } else {
                let cleanModel = defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
                if isCustom, !cleanModel.isEmpty {
                    model.setCustomPrimaryModelID(cleanModel, for: existing.id, replacing: initialSavedModelID)
                    initialSavedModelID = cleanModel
                }
                if supportsSpeech, let slotID = model.speechSlotID(for: existing) ?? (isCustom ? existing.id : nil) {
                    model.setSpeechTransport(
                        speechTransport,
                        forSlotID: slotID,
                        preset: SavedProviderProfile.canonicalPreset(for: slotID),
                        endpoint: existing.effectiveSpeechEndpoint,
                        appID: existing.appID
                    )
                }
                let base = entry?.keyOptional == true ? L("Saved.") : L("Saved to Keychain.")
                didSaveSuccessfully = true
                statusIsError = false
                statusMessage = postSaveStatusMessage(base: base, account: model.configuredProviderAccounts.first(where: { $0.id == existing.id }) ?? existing)
            }
        } else if let entry {
            let (created, err) = model.createProviderAccount(
                for: entry,
                label: label,
                apiKey: trimmedKey,
                llmBaseURL: llmBaseURL,
                speechEndpoint: speechEndpoint,
                appID: appID
            )
            currentAccountID = created.id
            if let err {
                didSaveSuccessfully = false
                statusIsError = true
                statusMessage = L("Couldn't save key (%d).", Int(err))
            } else {
                if supportsSpeech, speechTransport != .automatic, let slotID = model.speechSlotID(for: created) {
                    model.setSpeechTransport(
                        speechTransport,
                        forSlotID: slotID,
                        preset: SavedProviderProfile.canonicalPreset(for: slotID),
                        endpoint: created.effectiveSpeechEndpoint,
                        appID: created.appID
                    )
                }
                didSaveSuccessfully = true
                statusIsError = false
                statusMessage = postSaveStatusMessage(base: L("Saved to Keychain."), account: model.configuredProviderAccounts.first(where: { $0.id == created.id }) ?? created)
            }
        } else {
            let (created, err) = model.createCustomOpenAICompatibleAccount(
                label: label,
                llmBaseURL: llmBaseURL,
                speechEndpoint: speechEndpoint,
                apiKey: trimmedKey,
                supportsSpeech: supportsSpeech,
                supportsLanguage: supportsLanguage
            )
            currentAccountID = created.id
            if let err {
                didSaveSuccessfully = false
                statusIsError = true
                statusMessage = L("Couldn't save key (%d).", Int(err))
            } else {
                let cleanModel = defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleanModel.isEmpty {
                    model.setCustomPrimaryModelID(cleanModel, for: created.id)
                    initialSavedModelID = cleanModel
                }
                if supportsSpeech, speechTransport != .automatic {
                    model.setSpeechTransport(
                        speechTransport,
                        forSlotID: created.id,
                        preset: SavedProviderProfile.canonicalPreset(for: created.id),
                        endpoint: created.effectiveSpeechEndpoint,
                        appID: created.appID
                    )
                }
                didSaveSuccessfully = true
                statusIsError = false
                statusMessage = postSaveStatusMessage(base: L("Saved to Keychain."), account: model.configuredProviderAccounts.first(where: { $0.id == created.id }) ?? created)
            }
        }
    }

    private func signInOpenRouter() {
        oauthBusy = true
        statusMessage = nil
        let targetID = liveAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { oauthBusy = false }
            do {
                let key = try await model.startOpenRouterSignIn(
                    targetAccountID: targetID,
                    label: cleanLabel,
                    forceFreshLogin: targetID == nil && model.configuredProviderAccounts.contains(where: { $0.providerID == "openrouter" })
                )
                if !key.isEmpty {
                    apiKey = key
                    if let created = model.configuredProviderAccounts.last(where: { $0.providerID == "openrouter" }) {
                        currentAccountID = targetID ?? created.id
                    }
                    statusIsError = false
                    statusMessage = L("Signed in to OpenRouter.")
                }
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func effectiveDiscoveryBaseURL(for account: ProviderAccount) -> String {
        let draftLLM = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let draftSpeech = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let override = !draftLLM.isEmpty ? draftLLM : (!draftSpeech.isEmpty ? draftSpeech : nil)
        return model.discoveryBaseURL(for: account, override: override)
    }

    private func discoverModels(for accountID: String) {
        discoveringModels = true
        statusMessage = nil
        let cleanLLM = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSpeech = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let override = !cleanLLM.isEmpty ? cleanLLM : (!cleanSpeech.isEmpty ? cleanSpeech : nil)
        let cleanKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { discoveringModels = false }
            do {
                let found = try await model.discoverModelsForAccount(
                    accountID: accountID,
                    baseURLOverride: override,
                    tokenOverride: cleanKey.isEmpty ? nil : cleanKey
                )
                statusIsError = false
                if let acct = model.configuredProviderAccounts.first(where: { $0.id == accountID }) {
                    statusMessage = model.discoverySummaryMessage(for: acct, rawDiscoveredCount: found.count)
                    if isCustom, defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        let resolved = model.resolvedTestLanguageModelID(for: acct)
                        if !resolved.isEmpty {
                            defaultModelID = resolved
                            initialSavedModelID = resolved
                        }
                    }
                } else {
                    statusMessage = "\(found.count)"
                }
            } catch {
                statusIsError = true
                statusMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }

    private func signInCustomOAuth() {
        oauthBusy = true
        statusMessage = nil
        let targetID = liveAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanBase = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSpeech = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { oauthBusy = false }
            do {
                let res = try await model.startCustomProviderOAuthSignIn(
                    targetAccountID: targetID,
                    label: cleanLabel,
                    baseURL: cleanBase,
                    speechEndpoint: cleanSpeech,
                    supportsSpeech: supportsSpeech,
                    supportsLanguage: supportsLanguage
                )
                currentAccountID = res.account.id
                apiKey = model.accountKey(for: res.account)
                let resolved = model.resolvedTestLanguageModelID(for: res.account)
                if !resolved.isEmpty {
                    defaultModelID = resolved
                    initialSavedModelID = resolved
                }
                statusIsError = false
                statusMessage = model.discoverySummaryMessage(for: res.account, rawDiscoveredCount: res.discoveredModels.count)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func completeCustomOAuthManual() {
        oauthBusy = true
        statusMessage = nil
        let raw = manualCallback
        let targetID = liveAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanBase = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSpeech = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { oauthBusy = false }
            do {
                let res = try await model.completeCustomProviderOAuthManual(
                    input: raw,
                    targetAccountID: targetID,
                    label: cleanLabel,
                    baseURL: cleanBase,
                    speechEndpoint: cleanSpeech,
                    supportsSpeech: supportsSpeech,
                    supportsLanguage: supportsLanguage
                )
                currentAccountID = res.account.id
                apiKey = model.accountKey(for: res.account)
                manualCallback = ""
                showManualPaste = false
                let resolved = model.resolvedTestLanguageModelID(for: res.account)
                if !resolved.isEmpty {
                    defaultModelID = resolved
                    initialSavedModelID = resolved
                }
                statusIsError = false
                statusMessage = model.discoverySummaryMessage(for: res.account, rawDiscoveredCount: res.discoveredModels.count)
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func completeOpenRouterManual() {
        oauthBusy = true
        statusMessage = nil
        let raw = manualCallback
        let targetID = liveAccount?.id
        let cleanLabel = label.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { oauthBusy = false }
            do {
                let key = try await model.exchangeOpenRouterCallback(
                    raw,
                    targetAccountID: targetID,
                    label: cleanLabel
                )
                if !key.isEmpty {
                    apiKey = key
                    manualCallback = ""
                    showManualPaste = false
                    if let created = model.configuredProviderAccounts.last(where: { $0.providerID == "openrouter" }) {
                        currentAccountID = targetID ?? created.id
                    }
                    statusIsError = false
                    statusMessage = L("Signed in to OpenRouter.")
                }
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    statusIsError = true
                    statusMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    /// Pure read-only check deciding whether to ask the user to save after a passing connection test.
    /// Returns true only when the test succeeded, providers are unlocked, and at least one editable
    /// field differs from persisted settings/Keychain.
    @MainActor
    static func shouldPromptToSaveAfterTest(
        testSucceeded: Bool,
        providersLocked: Bool,
        model: AppModel,
        account: ProviderAccount,
        label: String,
        apiKey: String,
        llmBaseURL: String,
        speechEndpoint: String,
        appID: String,
        supportsSpeech: Bool,
        supportsLanguage: Bool,
        isCustom: Bool,
        keyOptional: Bool,
        defaultModelID: String = "",
        initialSavedModelID: String = ""
    ) -> Bool {
        guard testSucceeded, !providersLocked else { return false }
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !isCustom, !keyOptional, trimmedKey.isEmpty {
            return false
        }
        var updated = account
        updated.label = label.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.llmBaseURL = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.speechEndpoint = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.appID = appID.trimmingCharacters(in: .whitespacesAndNewlines)
        if isCustom {
            updated.supportsSpeech = supportsSpeech
            updated.supportsLanguage = supportsLanguage || !supportsSpeech
        }
        let existingKey = keyOptional ? "" : model.accountKey(for: account).trimmingCharacters(in: .whitespacesAndNewlines)
        let keyChanged = !keyOptional && trimmedKey != existingKey
        let cleanModel = defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanInitialModel = initialSavedModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        let customModelChanged = isCustom && supportsLanguage && !cleanModel.isEmpty && cleanModel != cleanInitialModel
        return updated != account || keyChanged || customModelChanged
    }

    static func resolvedTestSpeechEndpoint(
        speechEndpoint: String,
        llmBaseURL: String,
        isCustom: Bool
    ) -> String? {
        let cleanSpeech = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanSpeech.isEmpty { return cleanSpeech }
        guard isCustom else { return nil }
        let cleanBase = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        return cleanBase.isEmpty ? nil : cleanBase
    }

    private var speechTransportSlotID: String? {
        if let account = liveAccount {
            return model.speechSlotID(for: account) ?? (isCustom && supportsSpeech ? account.id : nil)
        }
        return entry?.speechPresetID
    }

    private var speechTransportQueryKey: String {
        let slot = speechTransportSlotID ?? ""
        let ep = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let activeModel = liveAccount.map { model.resolvedTestSpeechModelID(for: $0) } ?? defaultModelID.trimmingCharacters(in: .whitespacesAndNewlines)
        return "\(supportsSpeech)|\(slot)|\(ep)|\(activeModel)"
    }

    private var supportedSpeechTransports: [SpeechTransport] {
        transportOptions.supported.compactMap { raw in
            let parsed = SpeechTransport.normalized(raw)
            return parsed == .automatic ? nil : parsed
        }
    }

    private var resolvedAutomaticTransport: SpeechTransport {
        let raw = model.settings.developer.liveStreamingEnabled ? transportOptions.defaultLive : transportOptions.defaultBatch
        let parsed = SpeechTransport.normalized(raw)
        return parsed == .automatic ? .batch : parsed
    }

    private var speechTransportBinding: Binding<SpeechTransport> {
        Binding(
            get: { speechTransport },
            set: { newValue in
                guard newValue != speechTransport else { return }
                if newValue == .automatic {
                    applySpeechTransport(.automatic)
                } else {
                    pendingSpeechTransport = newValue
                }
            }
        )
    }

    @ViewBuilder
    private var speechTransportPicker: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker(L("Recognition mode"), selection: speechTransportBinding) {
                Text(String(format: L("Automatic (%@)"), speechTransportTitle(resolvedAutomaticTransport))).tag(SpeechTransport.automatic)
                ForEach(supportedSpeechTransports, id: \.self) { mode in
                    Text(speechTransportTitle(mode)).tag(mode)
                }
            }
            .pickerStyle(.menu)
            .accessibilityIdentifier("provider.detail.speechTransportMode")
            Text(speechTransportExplanation)
                .voxtText(.caption)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var speechTransportExplanation: String {
        switch speechTransport {
        case .automatic:
            if supportedSpeechTransports.contains(.websocket) {
                if resolvedAutomaticTransport == .websocket {
                    return L("Uses live WebSocket while speaking when available; otherwise uploads once after stopping (never guesses HTTP SSE).")
                }
                return L("Live streaming is off, so Automatic uploads once after stopping (standard HTTP JSON).")
            }
            return L("Defaults to a single response after stopping (standard HTTP JSON) for compatibility; never enables HTTP SSE automatically.")
        case .websocket:
            return L("Streams audio over WebSocket while you speak for the lowest stop-to-text latency.")
        case .sse:
            return L("Uploads the full recording after stopping with stream=true and reads incremental HTTP SSE text.")
        case .batch:
            return L("Uploads the full recording once after stopping and waits for one complete JSON response.")
        }
    }

    private func applySpeechTransport(_ newValue: SpeechTransport) {
        speechTransport = newValue
        guard !isHydrating, let slotID = speechTransportSlotID else { return }
        let canonical = SavedProviderProfile.canonicalPreset(for: slotID)
        model.setSpeechTransport(
            newValue,
            forSlotID: slotID,
            preset: canonical,
            endpoint: speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines),
            appID: appID.trimmingCharacters(in: .whitespacesAndNewlines)
        )
    }

    private func speechTransportTitle(_ mode: SpeechTransport) -> String {
        switch mode {
        case .automatic: return L("Automatic")
        case .websocket: return L("Live while speaking")
        case .sse: return L("Stream after stopping")
        case .batch: return L("Single response after stopping")
        }
    }

    private func testConnection() async {
        guard let account = liveAccount else { return }
        testing = true
        statusMessage = nil
        defer { testing = false }
        let startedAt = ContinuousClock.now
        let draftKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let key = (providersLocked && draftKey.isEmpty) ? model.accountKey(for: account) : draftKey
        let cleanLLMURL = llmBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanSpeechURL = speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanAppID = appID.trimmingCharacters(in: .whitespacesAndNewlines)

        var languageOutcome: Result<(result: TestResult, switchedModel: String?), Error>?
        if supportsLanguage, let llmSlot = model.llmSlotID(for: account) ?? (isCustom ? account.id : nil) {
            let canonical = SavedProviderProfile.canonicalPreset(for: llmSlot)
            let testModel = model.resolvedTestLanguageModelID(
                for: account,
                preferredModel: isCustom ? defaultModelID : nil
            )
            if isCustom && testModel.isEmpty {
                statusIsError = true
                statusMessage = L("Enter a model ID or add one in Manage models.")
                return
            }
            do {
                let outcome = try await model.testLanguageProviderWithModelFallback(
                    preset: canonical,
                    baseURL: cleanLLMURL.isEmpty ? nil : cleanLLMURL,
                    model: testModel.isEmpty ? nil : testModel,
                    key: key.isEmpty ? nil : key,
                    accountID: account.id,
                    allowAutoSwitch: false
                )
                model.persistRotatedLanguageModelKey(outcome.result.rotatedKey, preset: llmSlot)
                if let switched = outcome.switchedModel, isCustom {
                    defaultModelID = switched
                    initialSavedModelID = switched
                }
                languageOutcome = .success(outcome)
            } catch {
                languageOutcome = .failure(error)
            }
        }

        var speechOutcome: Result<(result: TestResult, switchedModel: String?), Error>?
        if supportsSpeech, let speechSlot = model.speechSlotID(for: account) ?? (isCustom ? account.id : nil) {
            let canonical = SavedProviderProfile.canonicalPreset(for: speechSlot)
            let testModel = model.resolvedTestSpeechModelID(for: account)
            do {
                let outcome = try await model.testSpeechProviderWithModelFallback(
                    preset: canonical,
                    endpoint: Self.resolvedTestSpeechEndpoint(
                        speechEndpoint: cleanSpeechURL,
                        llmBaseURL: cleanLLMURL,
                        isCustom: isCustom
                    ),
                    model: testModel.isEmpty ? nil : testModel,
                    key: key.isEmpty ? nil : key,
                    appID: cleanAppID.isEmpty ? nil : cleanAppID,
                    accountID: account.id,
                    speechTransport: speechTransport.wireValue,
                    allowAutoSwitch: false
                )
                speechOutcome = .success(outcome)
            } catch {
                speechOutcome = .failure(error)
            }
        }

        let evaluated = AppModel.evaluateDualConnectionTest(languageResult: languageOutcome, speechResult: speechOutcome)
        let elapsed = startedAt.duration(to: .now)
        let elapsedMs = max(1, Int(elapsed.components.seconds * 1000 + elapsed.components.attoseconds / 1_000_000_000_000_000))
        statusIsError = evaluated.isError
        statusMessage = evaluated.isError ? evaluated.message : "\(evaluated.message) (\(elapsedMs) ms)"
        if Self.shouldPromptToSaveAfterTest(
            testSucceeded: !evaluated.isError,
            providersLocked: providersLocked,
            model: model,
            account: account,
            label: label,
            apiKey: apiKey,
            llmBaseURL: llmBaseURL,
            speechEndpoint: speechEndpoint,
            appID: appID,
            supportsSpeech: supportsSpeech,
            supportsLanguage: supportsLanguage,
            isCustom: isCustom,
            keyOptional: entry?.keyOptional == true,
            defaultModelID: defaultModelID,
            initialSavedModelID: initialSavedModelID
        ) {
            showSaveAfterTestAlert = true
        }
    }
}

/// Modal sheet launched from `Providers` top-right `+` (or `Add another account`)
/// to add an OpenAI-compatible gateway OR an additional account for any built-in provider.
/// Neutral two-card region selector with zero default selection and zero suggested badge.
private struct NeutralRegionSelector: View {
    let providerID: String
    @Binding var selection: AIProviderRegion?
    let accessibilityPrefix: String
    let onSelect: (AIProviderRegion) -> Void
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        HStack(spacing: VoxtSpacing.sp2) {
            regionCard(.china, title: L("China Mainland"))
            regionCard(.international, title: L("International"))
        }
    }

    @ViewBuilder
    private func regionCard(_ region: AIProviderRegion, title: String) -> some View {
        let isSelected = selection == region
        let host = AIProviderRegion.endpoints(for: providerID, region: region)?.hostLabel ?? ""
        Button {
            VoxtHaptics.selection()
            selection = region
            onSelect(region)
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 4) {
                    Text(title)
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                    if isSelected {
                        Image(systemName: "checkmark")
                            .font(.system(size: 11, weight: .bold))
                            .foregroundStyle(theme.colors.ink.color)
                    }
                }
                if !host.isEmpty {
                    Text(verbatim: host)
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 11)
            .padding(.vertical, 10)
            .background(
                theme.colors.elevatedCard.color,
                in: RoundedRectangle(cornerRadius: 12, style: .continuous)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(
                        isSelected ? theme.colors.ink.color : theme.colors.border.color,
                        lineWidth: isSelected ? 1.5 : VoxtBorder.hairline
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("\(accessibilityPrefix).\(region.rawValue)")
    }
}

struct AddProviderAccountSheet: View {
    @ObservedObject var model: AppModel
    var preselectedEntry: AIProviderEntry? = nil
    var onSaved: (() -> Void)? = nil

    @State private var selectedProviderID = "custom"
    @State private var label = ""
    @State private var apiKey = ""
    @State private var showAPIKey = false
    @State private var baseURL = ""
    @State private var speechEndpoint = ""
    @State private var appID = ""
    @State private var modelID = ""
    @State private var selectedRegion: AIProviderRegion? = nil
    @State private var supportsLanguage = true
    @State private var supportsSpeech = false
    @State private var errorMessage: String?
    @State private var busy = false
    @State private var showManualPaste = false
    @State private var manualCallback = ""
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    static func preferredAccountForHydration(live: ProviderAccount?, existing: ProviderAccount?) -> ProviderAccount? {
        live ?? existing
    }

    private var isCustom: Bool { selectedProviderID == "custom" }
    private var isCodex: Bool { selectedProviderID == "codex" }
    private var isOpenRouter: Bool { selectedProviderID == "openrouter" }
    private var supportsDualRegion: Bool {
        !isCustom && AIProviderRegion.supportsDualRegion(providerID: selectedProviderID)
    }

    private var selectedEntry: AIProviderEntry? {
        AIProviderCatalog.entry(id: selectedProviderID)
    }

    var body: some View {
        NavigationStack {
            Form {
                if preselectedEntry == nil {
                    Section {
                        Picker(L("Provider"), selection: $selectedProviderID) {
                            Text(L("Custom (OpenAI-compatible)")).tag("custom")
                            if AppReleasePolicy.allowsUnofficialCodexSignIn {
                                Text(verbatim: AIProviderCatalog.codexSignIn.displayName).tag("codex")
                            }
                            ForEach(AIProviderCatalog.apiProviders) { entry in
                                Text(verbatim: entry.displayName).tag(entry.id)
                            }
                        }
                    }
                }

                Section {
                    TextField(
                        isCustom ? L("Name (e.g. Company Gateway)") : L("Account label (e.g. Work / Personal)"),
                        text: $label
                    )

                    if isCodex {
                        Text(
                            model.configuredCodexAccounts.isEmpty
                                ? L("Sign in with your ChatGPT account to use language models.")
                                : L("Opens an isolated sign-in session so you can add a second ChatGPT account without logging out of your first one.")
                        )
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    } else {
                        if supportsDualRegion {
                            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                Text(L("Select your account region"))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                NeutralRegionSelector(
                                    providerID: selectedProviderID,
                                    selection: $selectedRegion,
                                    accessibilityPrefix: "provider.add.region"
                                ) { next in
                                    applyRegionDefaults(providerID: selectedProviderID, region: next)
                                }
                                if selectedRegion == nil {
                                    Text(L("Select your account region before saving."))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                            }
                            .padding(.vertical, 2)
                        }
                        if isCustom || selectedEntry?.keyOptional == true {
                            TextField(L("Base URL, https://…/v1"), text: $baseURL)
                                .noAutoCap()
                                .autocorrectionDisabled()
                                .urlKeyboard()
                                .accessibilityIdentifier("providers.add.baseURL")
                        }
                        if isCustom {
                            if supportsLanguage {
                                TextField(L("Model ID (e.g. gpt-4.1-mini)"), text: $modelID)
                                    .noAutoCap()
                                    .autocorrectionDisabled()
                                    .accessibilityIdentifier("providers.add.modelID")
                            }
                            Toggle(L("Language models"), isOn: $supportsLanguage)
                                .accessibilityIdentifier("providers.add.supportsLanguage")
                            Toggle(L("Speech models"), isOn: $supportsSpeech)
                                .accessibilityIdentifier("providers.add.supportsSpeech")
                            if supportsSpeech {
                                TextField(L("Speech endpoint (optional)"), text: $speechEndpoint)
                                    .noAutoCap()
                                    .autocorrectionDisabled()
                                    .urlKeyboard()
                                    .accessibilityIdentifier("providers.add.speechEndpoint")
                            }
                        }
                        if selectedEntry?.speechPresetID == "doubao" {
                            TextField(L("App ID (optional)"), text: $appID)
                                .noAutoCap()
                                .autocorrectionDisabled()
                        }
                        if selectedEntry?.keyOptional != true {
                            if isOpenRouter {
                                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                    Button {
                                        signInOpenRouterSheet()
                                    } label: {
                                        HStack(spacing: VoxtSpacing.sp2) {
                                            if busy { ProgressView().controlSize(.small) }
                                            Text(L("Sign in with OpenRouter"))
                                        }
                                    }
                                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                                    .disabled(busy)
                                    .accessibilityIdentifier("providers.openrouter.signIn")

                                    Button {
                                        withAnimation(.easeInOut(duration: 0.2)) {
                                            showManualPaste.toggle()
                                        }
                                    } label: {
                                        Text(L("Having trouble? Paste sign-in link"))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .buttonStyle(.plain)

                                    if showManualPaste {
                                        TextField(L("Paste callback URL or code"), text: $manualCallback)
                                            .noAutoCap()
                                            .autocorrectionDisabled()
                                        Button(L("Complete sign-in")) {
                                            completeOpenRouterSheetManual()
                                        }
                                        .buttonStyle(.voxt(.secondary, size: .compact))
                                        .disabled(busy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                    }
                                }
                                .padding(.vertical, 4)
                            }
                            if isCustom {
                                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                    Button {
                                        signInCustomOAuthSheet()
                                    } label: {
                                        HStack(spacing: VoxtSpacing.sp2) {
                                            if busy { ProgressView().controlSize(.small) }
                                            Text(L("Sign in with OAuth"))
                                        }
                                    }
                                    .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                                    .disabled(busy || baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                    .accessibilityIdentifier("providers.custom.oauthSignIn")

                                    Text(L("Optional: auto-discovers OAuth 2.1 login and models if supported by your provider."))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)

                                    Button {
                                        withAnimation(.easeInOut(duration: 0.2)) {
                                            showManualPaste.toggle()
                                        }
                                    } label: {
                                        Text(L("Having trouble? Paste sign-in link"))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .buttonStyle(.plain)

                                    if showManualPaste {
                                        TextField(L("Paste callback URL or code"), text: $manualCallback)
                                            .noAutoCap()
                                            .autocorrectionDisabled()
                                        Button(L("Complete sign-in")) {
                                            completeCustomOAuthSheetManual()
                                        }
                                        .buttonStyle(.voxt(.secondary, size: .compact))
                                        .disabled(busy || manualCallback.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                    }
                                }
                                .padding(.vertical, 4)
                            }
                            let addKeyPlaceholder = isCustom ? L("API key (optional)") : L("API key")
                            HStack(spacing: VoxtSpacing.sp2) {
                                if showAPIKey {
                                    TextField(addKeyPlaceholder, text: $apiKey)
                                        .font(.system(.body, design: .monospaced))
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .noAutoCap()
                                        .autocorrectionDisabled()
                                        .disablePasswordPrompt()
                                        .accessibilityIdentifier("providers.add.apiKey")
                                } else {
                                    SecureField(addKeyPlaceholder, text: $apiKey)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .noAutoCap()
                                        .autocorrectionDisabled()
                                        .disablePasswordPrompt()
                                        .accessibilityIdentifier("providers.add.apiKey")
                                }
                                if !apiKey.isEmpty {
                                    Button {
                                        showAPIKey.toggle()
                                    } label: {
                                        Image(systemName: showAPIKey ? "eye.slash" : "eye")
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                            .frame(width: 28, height: 28)
                                            .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityLabel(showAPIKey ? L("Hide API key") : L("Show API key"))
                                    .accessibilityIdentifier("providers.add.apiKey.toggleVisibility")

                                    Button {
                                        apiKey = ""
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .foregroundStyle(theme.colors.textMuted.color)
                                            .frame(width: 28, height: 28)
                                            .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityLabel(L("Clear"))
                                    .accessibilityIdentifier("providers.add.apiKey.clear")
                                }
                            }
                        }
                    }
                }

                if let errorMessage {
                    Section {
                        VoxtNotice(tone: .error, message: errorMessage)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Add provider"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                        .disabled(busy)
                        .accessibilityIdentifier("providers.add.cancel")
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(isCodex ? L("Sign in") : L("Save")) {
                        submit()
                    }
                    .disabled(busy || !canSubmit)
                    .accessibilityIdentifier("providers.add.save")
                }
            }
            .onAppear {
                if let preselectedEntry {
                    selectedProviderID = preselectedEntry.id
                }
                if supportsDualRegion {
                    selectedRegion = nil
                    baseURL = ""
                    speechEndpoint = ""
                }
            }
            .onDisappear {
                showAPIKey = false
            }
            .onChange(of: selectedProviderID) { _, next in
                selectedRegion = nil
                baseURL = ""
                speechEndpoint = ""
            }
        }
    }

    private func applyRegionDefaults(providerID: String, region: AIProviderRegion) {
        if let ep = AIProviderRegion.endpoints(for: providerID, region: region) {
            baseURL = ep.llmBaseURL
            speechEndpoint = ep.speechEndpoint ?? ""
        }
    }

    private var canSubmit: Bool {
        if isCodex { return true }
        if supportsDualRegion && selectedRegion == nil { return false }
        if isCustom {
            let hasURL = !baseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || !speechEndpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            return hasURL && (supportsLanguage || supportsSpeech)
        }
        if selectedEntry?.keyOptional == true { return true }
        return !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func submit() {
        errorMessage = nil
        if isCodex {
            busy = true
            Task {
                defer { busy = false }
                do {
                    _ = try await model.startOpenAISignIn(
                        targetAccountID: nil,
                        label: label,
                        forceFreshLogin: !model.configuredCodexAccounts.isEmpty
                    )
                    dismiss()
                    onSaved?()
                } catch {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
            return
        }
        if isCustom {
            let (created, err) = model.createCustomOpenAICompatibleAccount(
                label: label,
                llmBaseURL: baseURL,
                speechEndpoint: speechEndpoint,
                apiKey: apiKey,
                supportsSpeech: supportsSpeech,
                supportsLanguage: supportsLanguage
            )
            if let err {
                errorMessage = L("Couldn't save key (%d).", Int(err))
                return
            }
            let cleanModel = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleanModel.isEmpty {
                model.setCustomPrimaryModelID(cleanModel, for: created.id)
            }
            let createdID = created.id
            Task { _ = try? await model.discoverModelsForAccount(accountID: createdID, forceRefresh: false) }
            dismiss()
            onSaved?()
            return
        }
        if let entry = selectedEntry {
            let (created, err) = model.createProviderAccount(
                for: entry,
                label: label,
                apiKey: apiKey,
                llmBaseURL: baseURL,
                speechEndpoint: speechEndpoint,
                appID: appID
            )
            if let err {
                errorMessage = L("Couldn't save key (%d).", Int(err))
                return
            }
            if entry.id != "codex" {
                let createdID = created.id
                Task { _ = try? await model.discoverModelsForAccount(accountID: createdID, forceRefresh: false) }
            }
            dismiss()
            onSaved?()
        }
    }

    private func signInOpenRouterSheet() {
        busy = true
        errorMessage = nil
        Task {
            defer { busy = false }
            do {
                _ = try await model.startOpenRouterSignIn(
                    targetAccountID: nil,
                    label: label,
                    forceFreshLogin: model.configuredProviderAccounts.contains(where: { $0.providerID == "openrouter" })
                )
                dismiss()
                onSaved?()
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func completeOpenRouterSheetManual() {
        busy = true
        errorMessage = nil
        let raw = manualCallback
        Task {
            defer { busy = false }
            do {
                _ = try await model.exchangeOpenRouterCallback(raw, targetAccountID: nil, label: label)
                dismiss()
                onSaved?()
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func signInCustomOAuthSheet() {
        busy = true
        errorMessage = nil
        let cleanBase = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { busy = false }
            do {
                _ = try await model.startCustomProviderOAuthSignIn(
                    targetAccountID: nil,
                    label: label,
                    baseURL: cleanBase,
                    speechEndpoint: speechEndpoint,
                    supportsSpeech: supportsSpeech,
                    supportsLanguage: supportsLanguage
                )
                dismiss()
                onSaved?()
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }

    private func completeCustomOAuthSheetManual() {
        busy = true
        errorMessage = nil
        let raw = manualCallback
        let cleanBase = baseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        Task {
            defer { busy = false }
            do {
                _ = try await model.completeCustomProviderOAuthManual(
                    input: raw,
                    targetAccountID: nil,
                    label: label,
                    baseURL: cleanBase,
                    speechEndpoint: speechEndpoint,
                    supportsSpeech: supportsSpeech,
                    supportsLanguage: supportsLanguage
                )
                dismiss()
                onSaved?()
            } catch {
                if !((error as? CoreError)?.code == CoreError.cancelled || error is CancellationError) {
                    errorMessage = VoxtErrorDisplay.message(for: error)
                }
            }
        }
    }
}

private extension View {
    @ViewBuilder
    func disablePasswordPrompt() -> some View {
        #if os(iOS)
        textContentType(.oneTimeCode)
        #else
        self
        #endif
    }
}
