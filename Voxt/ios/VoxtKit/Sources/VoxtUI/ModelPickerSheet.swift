import SwiftUI
import VoxtDesign
import VoxtKit

/// Selection result returned by `ActiveSpeechPickerSheet` so callers can either
/// update the global default or perform a one-off contextual retry on a History item.
public enum SpeechModelSelection: Equatable, Sendable {
    case local(SpeechEngineKind)
    case remote(accountID: String, modelID: String)
}

/// Selection result returned by `ActiveLanguagePickerSheet`.
public enum LanguageModelSelection: Equatable, Sendable {
    case off
    case remote(accountID: String, modelID: String)
}

/// Layer 2: Per-account searchable model catalog curation screen (`Manage models`).
/// Users enable 2–8 models out of a large provider catalog so Layer 3 stays calm and scannable.
struct ProviderModelCatalogView: View {
    @ObservedObject var model: AppModel
    let accountID: String

    @State private var search = ""
    @State private var filter: CatalogFilter = .all
    @State private var collapsedVendors: Set<String> = []
    @State private var showUnclassifiedModels = false
    @State private var pendingUnclassifiedModelID: String? = nil
    @State private var customModelDraft = ""
    @State private var showingAddCustomModel = false
    @State private var refreshingLiveModels = false
    @State private var refreshErrorMessage: String?
    @State private var didAutoRefresh = false
    @State private var cachedSnapshot: CatalogSnapshot?
    @State private var cachedSnapshotKey: CatalogSnapshotKey?
    @Environment(\.voxtTheme) private var theme

    private enum CatalogFilter: String, CaseIterable {
        case all
        case enabled
        case speech
        case language
    }

    private struct ModelEntry: Identifiable, Hashable {
        let modelID: String
        let supportsSpeech: Bool
        let supportsLanguage: Bool
        var isUnclassified: Bool = false
        var id: String { modelID }

        var vendorGroup: String {
            if let slash = modelID.firstIndex(of: "/") {
                return String(modelID[..<slash]).capitalized
            }
            return ""
        }

        var capabilityLabel: String {
            if isUnclassified {
                return L("Uncategorized")
            }
            switch (supportsSpeech, supportsLanguage) {
            case (true, true): return L("Speech & Language")
            case (true, false): return L("Speech")
            default: return L("Language")
            }
        }
    }

    private struct CatalogSnapshotKey: Equatable {
        let accountID: String
        let search: String
        let filter: CatalogFilter
        let enabledModels: [String]
        let hasCuratedEnabledModels: Bool
        let customModelIDs: [String]
        let llmBaseURL: String
        let speechEndpoint: String
        let discoveryRevision: Int
    }

    private struct CatalogSnapshot {
        let entries: [ModelEntry]
        let speechEntries: [ModelEntry]
        let languageEntries: [ModelEntry]
        let unclassifiedEntries: [ModelEntry]
        let vendors: [(name: String, items: [ModelEntry])]
        let enabledSet: Set<String>
        let enabledCount: Int
    }

    private var account: ProviderAccount? {
        model.configuredProviderAccounts.first(where: { $0.id == accountID })
    }

    private func snapshotKey(for account: ProviderAccount) -> CatalogSnapshotKey {
        CatalogSnapshotKey(
            accountID: account.id,
            search: search,
            filter: filter,
            enabledModels: account.enabledModels,
            hasCuratedEnabledModels: account.hasCuratedEnabledModels,
            customModelIDs: account.customModelIDs,
            llmBaseURL: account.llmBaseURL,
            speechEndpoint: account.speechEndpoint,
            discoveryRevision: model.modelDiscoveryRevision
        )
    }

    private func makeSnapshot(for account: ProviderAccount) -> CatalogSnapshot {
        let speechModels = account.supportsSpeech ? model.suggestedSpeechModels(for: account) : []
        let languageModels = account.supportsLanguage ? model.suggestedLanguageModels(for: account) : []
        let unclassifiedIDs = model.unclassifiedModels(for: account)
        let enabledSet = model.enabledModelIDSet(
            for: account,
            speechModels: speechModels,
            languageModels: languageModels
        )

        var map: [String: (speech: Bool, language: Bool)] = [:]
        var order: [String] = []
        for m in speechModels {
            if map[m] == nil { order.append(m) }
            let cur = map[m] ?? (false, false)
            map[m] = (true, cur.language)
        }
        for m in languageModels {
            if map[m] == nil { order.append(m) }
            let cur = map[m] ?? (false, false)
            map[m] = (cur.speech, true)
        }

        let enabledCount = Set(order + unclassifiedIDs).reduce(into: 0) { count, id in
            if enabledSet.contains(id) { count += 1 }
        }

        let q = search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filteredEntries: [ModelEntry] = order.compactMap { id in
            guard let flags = map[id] else { return nil }
            switch filter {
            case .all: break
            case .enabled: if !enabledSet.contains(id) { return nil }
            case .speech: if !flags.speech { return nil }
            case .language: if !flags.language { return nil }
            }
            if !q.isEmpty && !id.lowercased().contains(q) {
                return nil
            }
            return ModelEntry(modelID: id, supportsSpeech: flags.speech, supportsLanguage: flags.language)
        }

        let unclassifiedEntries: [ModelEntry] = unclassifiedIDs.compactMap { id in
            switch filter {
            case .all: break
            case .enabled: if !enabledSet.contains(id) { return nil }
            case .speech, .language: return nil
            }
            if !q.isEmpty && !id.lowercased().contains(q) {
                return nil
            }
            return ModelEntry(
                modelID: id,
                supportsSpeech: account.supportsSpeech,
                supportsLanguage: account.supportsLanguage,
                isUnclassified: true
            )
        }

        let speechEntries = filteredEntries.filter(\.supportsSpeech)
        let languageEntries = filteredEntries.filter { !$0.supportsSpeech && $0.supportsLanguage }

        return CatalogSnapshot(
            entries: filteredEntries,
            speechEntries: speechEntries,
            languageEntries: languageEntries,
            unclassifiedEntries: unclassifiedEntries,
            vendors: groupedVendors(for: filteredEntries),
            enabledSet: enabledSet,
            enabledCount: enabledCount
        )
    }

    private func refreshSnapshotIfNeeded(for account: ProviderAccount) {
        let key = snapshotKey(for: account)
        guard cachedSnapshotKey != key || cachedSnapshot == nil else { return }
        cachedSnapshotKey = key
        cachedSnapshot = makeSnapshot(for: account)
    }

    var body: some View {
        Group {
            if let account {
                let key = snapshotKey(for: account)
                let snapshot = (cachedSnapshotKey == key ? cachedSnapshot : nil) ?? makeSnapshot(for: account)
                let items = snapshot.entries
                let vendors = snapshot.vendors
                let enabledSet = snapshot.enabledSet
                List {
                    Section {
                        filterBar(for: account, enabledCount: snapshot.enabledCount)
                            .listRowInsets(EdgeInsets(top: 4, leading: 12, bottom: 4, trailing: 12))
                            .listRowBackground(Color.clear)
                    }

                    if items.isEmpty && snapshot.unclassifiedEntries.isEmpty {
                        Section {
                            Text(L("No matching models."))
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    } else if vendors.count > 1 && search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        ForEach(vendors, id: \.name) { group in
                            let isCollapsed = collapsedVendors.contains(group.name)
                            Section {
                                Button {
                                    withAnimation(.easeInOut(duration: 0.16)) {
                                        if isCollapsed {
                                            collapsedVendors.remove(group.name)
                                        } else {
                                            collapsedVendors.insert(group.name)
                                        }
                                    }
                                } label: {
                                    HStack {
                                        Text(verbatim: "\(group.name) (\(group.items.count))")
                                            .font(.system(size: 13, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        Spacer()
                                        Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)

                                if !isCollapsed {
                                    ForEach(group.items) { entry in
                                        ModelCatalogToggleRow(
                                            modelID: entry.modelID,
                                            capabilityLabel: entry.capabilityLabel,
                                            isEnabled: enabledSet.contains(entry.modelID)
                                        ) { newValue in
                                            model.setModelEnabled(newValue, modelID: entry.modelID, accountID: account.id)
                                        }
                                        .equatable()
                                    }
                                }
                            }
                        }
                    } else if !snapshot.speechEntries.isEmpty && !snapshot.languageEntries.isEmpty {
                        Section {
                            ForEach(snapshot.speechEntries) { entry in
                                ModelCatalogToggleRow(
                                    modelID: entry.modelID,
                                    capabilityLabel: entry.capabilityLabel,
                                    isEnabled: enabledSet.contains(entry.modelID)
                                ) { newValue in
                                    model.setModelEnabled(newValue, modelID: entry.modelID, accountID: account.id)
                                }
                                .equatable()
                            }
                        } header: {
                            VoxtSectionHeader(L("Speech models"))
                                .textCase(nil)
                        }

                        Section {
                            ForEach(snapshot.languageEntries) { entry in
                                ModelCatalogToggleRow(
                                    modelID: entry.modelID,
                                    capabilityLabel: entry.capabilityLabel,
                                    isEnabled: enabledSet.contains(entry.modelID)
                                ) { newValue in
                                    model.setModelEnabled(newValue, modelID: entry.modelID, accountID: account.id)
                                }
                                .equatable()
                            }
                        } header: {
                            VoxtSectionHeader(L("Language models"))
                                .textCase(nil)
                        }
                    } else if !items.isEmpty {
                        Section {
                            ForEach(items) { entry in
                                ModelCatalogToggleRow(
                                    modelID: entry.modelID,
                                    capabilityLabel: entry.capabilityLabel,
                                    isEnabled: enabledSet.contains(entry.modelID)
                                ) { newValue in
                                    model.setModelEnabled(newValue, modelID: entry.modelID, accountID: account.id)
                                }
                                .equatable()
                            }
                        } header: {
                            if !snapshot.unclassifiedEntries.isEmpty {
                                VoxtSectionHeader(L("Verified models"))
                                    .textCase(nil)
                            }
                        }
                    }

                    if !snapshot.unclassifiedEntries.isEmpty {
                        let isExpanded = showUnclassifiedModels
                            || !search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            || filter == .enabled
                        Section {
                            Button {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    showUnclassifiedModels.toggle()
                                }
                            } label: {
                                HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(L("Other models from provider (%d)", snapshot.unclassifiedEntries.count))
                                            .font(.system(size: 13, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        Text(L("Provider did not declare usage"))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    Spacer()
                                    Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("providers.catalog.unclassifiedToggle")

                            if isExpanded {
                                ForEach(snapshot.unclassifiedEntries) { entry in
                                    ModelCatalogToggleRow(
                                        modelID: entry.modelID,
                                        capabilityLabel: entry.capabilityLabel,
                                        isEnabled: enabledSet.contains(entry.modelID)
                                    ) { newValue in
                                        if newValue {
                                            pendingUnclassifiedModelID = entry.modelID
                                        } else {
                                            model.setModelEnabled(false, modelID: entry.modelID, accountID: account.id)
                                        }
                                    }
                                    .equatable()
                                }
                            }
                        } footer: {
                            if isExpanded {
                                Text(L("These uncategorized models may not fit what you need and might not work here. Enable them only if you know what they do."))
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                    }

                    Section {
                        if showingAddCustomModel {
                            HStack(spacing: VoxtSpacing.sp2) {
                                TextField(L("Model ID (e.g. gpt-4.1-mini)"), text: $customModelDraft)
                                    .plainInput()
                                Button(L("Add")) {
                                    let clean = customModelDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                                    guard !clean.isEmpty else { return }
                                    model.addCustomModelID(clean, to: account.id)
                                    customModelDraft = ""
                                    showingAddCustomModel = false
                                    VoxtHaptics.success()
                                }
                                .buttonStyle(.voxt(.primary, size: .compact))
                                .disabled(customModelDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        } else {
                            Button {
                                showingAddCustomModel = true
                            } label: {
                                Label(L("Add custom model ID"), systemImage: "plus")
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
                    }
                }
                .voxtGroupedSurface()
                .searchable(text: $search, prompt: Text(L("Search models…")))
                .navigationTitle(L("Manage models"))
                .inlineTitle()
                .hideTabBarOnPush()
                .onAppear {
                    refreshSnapshotIfNeeded(for: account)
                }
                .onChange(of: key) { _, _ in
                    refreshSnapshotIfNeeded(for: account)
                }
                .toolbar {
                    if canRefreshLiveModels(account) {
                        ToolbarItem(placement: .primaryAction) {
                            Button {
                                Task { await refreshLiveModels(for: account.id, forceRefresh: true) }
                            } label: {
                                if refreshingLiveModels {
                                    ProgressView().controlSize(.small)
                                } else {
                                    Image(systemName: "arrow.clockwise")
                                }
                            }
                            .disabled(refreshingLiveModels)
                            .accessibilityIdentifier("providers.catalog.refreshModels")
                        }
                    }
                }
                .task(id: account.id) {
                    if !didAutoRefresh, canRefreshLiveModels(account), !model.accountKey(for: account).isEmpty {
                        didAutoRefresh = true
                        await refreshLiveModels(for: account.id, forceRefresh: false, silent: true)
                    }
                }
                .alert(L("Couldn't refresh models"), isPresented: Binding(
                    get: { refreshErrorMessage != nil },
                    set: { if !$0 { refreshErrorMessage = nil } }
                )) {
                    Button(L("OK"), role: .cancel) { refreshErrorMessage = nil }
                } message: {
                    Text(refreshErrorMessage ?? "")
                }
                .alert(
                    L("Enable uncategorized model?"),
                    isPresented: Binding(
                        get: { pendingUnclassifiedModelID != nil },
                        set: { if !$0 { pendingUnclassifiedModelID = nil } }
                    ),
                    presenting: pendingUnclassifiedModelID
                ) { modelID in
                    Button(L("Cancel"), role: .cancel) {
                        pendingUnclassifiedModelID = nil
                    }
                    Button(L("Enable anyway")) {
                        model.setModelEnabled(true, modelID: modelID, accountID: account.id)
                        pendingUnclassifiedModelID = nil
                    }
                } message: { modelID in
                    Text(L("Your provider did not declare what %@ is for. It may not fit what you need and might not work here. Enable it only if you know what it does.", modelID))
                }
            } else {
                Text(L("Account not found."))
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
    }

    private func canRefreshLiveModels(_ account: ProviderAccount) -> Bool {
        (account.supportsLanguage || account.supportsSpeech)
            && account.providerID != "codex"
            && !model.discoveryBaseURL(for: account).isEmpty
    }

    private func refreshLiveModels(for accountID: String, forceRefresh: Bool = true, silent: Bool = false) async {
        refreshingLiveModels = true
        defer { refreshingLiveModels = false }
        do {
            _ = try await model.discoverModelsForAccount(accountID: accountID, forceRefresh: forceRefresh)
        } catch {
            if !silent {
                refreshErrorMessage = VoxtErrorDisplay.message(for: error)
            }
        }
    }

    private func filterBar(for account: ProviderAccount, enabledCount: Int) -> some View {
        let choices: [CatalogFilter] = {
            var arr: [CatalogFilter] = [.all, .enabled]
            if account.supportsSpeech && account.supportsLanguage {
                arr.append(.speech)
                arr.append(.language)
            }
            return arr
        }()
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                ForEach(choices, id: \.self) { item in
                    let active = filter == item
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { filter = item }
                    } label: {
                        Text(filterLabel(item, enabledCount: enabledCount))
                            .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("providers.catalog.filter.\(item.rawValue)")
                }
            }
        }
    }

    private func filterLabel(_ item: CatalogFilter, enabledCount: Int) -> String {
        switch item {
        case .all: return L("All")
        case .enabled: return "\(L("Enabled")) (\(enabledCount))"
        case .speech: return L("Speech")
        case .language: return L("Language")
        }
    }

    private func groupedVendors(for items: [ModelEntry]) -> [(name: String, items: [ModelEntry])] {
        var order: [String] = []
        var map: [String: [ModelEntry]] = [:]
        for item in items {
            let key = item.vendorGroup.isEmpty ? L("Models") : item.vendorGroup
            if map[key] == nil { order.append(key) }
            map[key, default: []].append(item)
        }
        return order.map { ($0, map[$0] ?? []) }
    }
}

private struct ModelCatalogToggleRow: View, Equatable {
    let modelID: String
    let capabilityLabel: String
    let isEnabled: Bool
    let onToggle: (Bool) -> Void

    @Environment(\.voxtTheme) private var theme

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.modelID == rhs.modelID
            && lhs.capabilityLabel == rhs.capabilityLabel
            && lhs.isEnabled == rhs.isEnabled
    }

    var body: some View {
        Toggle(
            isOn: Binding(
                get: { isEnabled },
                set: { onToggle($0) }
            )
        ) {
            VStack(alignment: .leading, spacing: 2) {
                Text(verbatim: modelID)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(2)
                Text(capabilityLabel)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
        .accessibilityIdentifier("catalog.model.\(modelID)")
    }
}

/// Layer 3: Searchable, collapsible, pinned/recent-first Speech Model Picker Sheet.
/// Search bar is visible at top but NOT auto-focused so 1-tap switches stay keyboard-free.
struct ActiveSpeechPickerSheet: View {
    @ObservedObject var model: AppModel
    var title: String = L("Speech model")
    var allowInheritDefault: Bool = false
    var isInheritedSelected: Bool = false
    var onSelectInheritDefault: (() -> Void)? = nil
    var onSelect: ((SpeechModelSelection) -> Void)? = nil
    var selectedSelection: SpeechModelSelection? = nil
    var headerNotice: String? = nil

    private static let appleSpeechSectionID = "__apple_speech__"
    private static let localANESectionID = "__local_ane__"

    @State private var search = ""
    @State private var collapsedAccountIDs: Set<String> = []
    @State private var expandedAllAccountIDs: Set<String> = []
    @State private var initializedCollapse = false
    @State private var showingLongRolePicker = false
    @State private var pendingCompileSpeech: AppModel.InstalledOnDeviceSpeechModel?
    @State private var pendingLocalPauseConfirm: PendingLocalSpeechPauseConfirmation?

    private struct PendingLocalSpeechPauseConfirmation: Equatable {
        let engine: SpeechEngineKind
        let item: AppModel.InstalledOnDeviceSpeechModel?
    }
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var query: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private var isAppleActive: Bool {
        if allowInheritDefault && isInheritedSelected { return false }
        if let selectedSelection {
            if case .local(.onDevice) = selectedSelection { return true }
            return false
        }
        return onSelect == nil && model.settings.speech.localSpeechTarget == .appleSpeech
    }

    private var isQwenActive: Bool {
        if allowInheritDefault && isInheritedSelected { return false }
        if let selectedSelection {
            if case .local(.localANE) = selectedSelection { return true }
            return false
        }
        return onSelect == nil && model.settings.speech.localSpeechTarget == .qwen3_17B
    }

    /// Voxt's own recognition (LocalEngines); its model is prepared in Settings, On-device.
    private var isVoxtActive: Bool {
        if allowInheritDefault && isInheritedSelected { return false }
        if let selectedSelection { return selectedSelection == .local(.local) }
        return onSelect == nil && model.settings.speech.engine == .local
    }

    private var installedLocalANE: [AppModel.InstalledOnDeviceSpeechModel] {
        model.installedLocalANESpeechModels
    }

    private func isOnDeviceSelected(_ entry: AppModel.InstalledOnDeviceSpeechModel) -> Bool {
        if let selectedSelection {
            switch entry.engine {
            case .onDevice:
                if entry.recognitionChoice == .qwen3_17B {
                    return selectedSelection == .local(.localANE)
                }
                return selectedSelection == .local(.onDevice)
            case .localANE: return selectedSelection == .local(.localANE)
            case .local: return selectedSelection == .local(.local)
            default: return false
            }
        }
        if allowInheritDefault && isInheritedSelected { return false }
        guard onSelect == nil else { return false }
        switch entry.recognitionChoice {
        case .qwen3_17B:
            return model.settings.speech.localSpeechTarget == .qwen3_17B
        case .qwen3_06B:
            return model.settings.speech.localSpeechTarget == .qwen3_06B
        case nil:
            return model.settings.speech.localSpeechTarget == .appleSpeech
        }
    }

    private var activeSlotID: String {
        model.settings.speech.preset
    }

    private var activeModelID: String {
        model.settings.speech.model.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        NavigationStack {
            List {
                if let notice = headerNotice, !notice.isEmpty, query.isEmpty {
                    Section {
                        VoxtNotice(tone: .neutral, message: notice)
                    }
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)
                }

                Section {
                    HStack(spacing: VoxtSpacing.sp2) {
                        Image(systemName: "magnifyingglass")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                        TextField(L("Search models…"), text: $search)
                            .plainInput()
                        if !search.isEmpty {
                            Button {
                                search = ""
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.vertical, 2)
                }

                if allowInheritDefault && query.isEmpty {
                    Section {
                        Button {
                            VoxtHaptics.selection()
                            onSelectInheritDefault?()
                            dismiss()
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Same as default"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("Currently using: %@", model.speechDisplayName))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                if isInheritedSelected {
                                    Image(systemName: "checkmark")
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(theme.colors.ink.color)
                                }
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }

                if query.isEmpty {
                    let quickRefs = quickAccessRefs
                    if !quickRefs.isEmpty {
                        let speechAccountsByID = Dictionary(uniqueKeysWithValues: model.providerStore.speechAccounts.map { ($0.id, $0) })
                        Section {
                            ForEach(quickRefs, id: \.self) { ref in
                                quickAccessRow(ref, accountsByID: speechAccountsByID)
                            }
                        } header: {
                            VoxtSectionHeader(L("Recent"))
                                .textCase(nil)
                        }
                    }
                }

                // Apple Speech (peer system built-in provider section)
                let appleMatches = query.isEmpty
                    || ["apple speech", "offline", "ios", "built-in", "苹果", "系统"].contains(where: { $0.contains(query) || query.contains($0) })
                    || L("Apple Speech").lowercased().contains(query)
                if appleMatches {
                    let isAppleCollapsed = query.isEmpty && collapsedAccountIDs.contains(Self.appleSpeechSectionID)
                    Section {
                        if query.isEmpty {
                            Button {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    if isAppleCollapsed {
                                        collapsedAccountIDs.remove(Self.appleSpeechSectionID)
                                    } else {
                                        collapsedAccountIDs.insert(Self.appleSpeechSectionID)
                                    }
                                }
                            } label: {
                                HStack {
                                    VoxtIconBadge("waveform", size: 22, cornerRadius: 5, bordered: true)
                                    Text(verbatim: "\(L("Apple Speech")) (1)")
                                        .font(.system(size: 13.5, weight: .semibold))
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Spacer()
                                    Image(systemName: isAppleCollapsed ? "chevron.right" : "chevron.down")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("picker.provider.toggle.appleSpeech")
                        }

                        if !isAppleCollapsed {
                            localRow(
                                title: L("Apple Speech"),
                                subtitle: L("Fast streaming"),
                                icon: "waveform",
                                engine: .onDevice,
                                selected: isAppleActive
                            )
                        }
                    } header: {
                        if !query.isEmpty {
                            VoxtSectionHeader(L("Apple Speech"))
                                .textCase(nil)
                        }
                    } footer: {
                        if onSelect == nil && model.settings.developer.experimentalInKeyboardMic {
                            Text(L("Runs in Voxt app instead of inside the keyboard"))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }

                // On-Device ANE (peer local runtime provider section, shown only when models are installed)
                let aneItems = installedLocalANE.filter { item in
                    query.isEmpty
                        || item.title.lowercased().contains(query)
                        || "on-device ane qwen local offline 本机 离线".contains(query)
                        || L("On-Device ANE").lowercased().contains(query)
                }
                if !aneItems.isEmpty {
                    let isANECollapsed = query.isEmpty && collapsedAccountIDs.contains(Self.localANESectionID)
                    Section {
                        if query.isEmpty {
                            Button {
                                withAnimation(.easeInOut(duration: 0.16)) {
                                    if isANECollapsed {
                                        collapsedAccountIDs.remove(Self.localANESectionID)
                                    } else {
                                        collapsedAccountIDs.insert(Self.localANESectionID)
                                    }
                                }
                            } label: {
                                HStack {
                                    VoxtIconBadge("cpu", size: 22, cornerRadius: 5, bordered: true)
                                    Text(verbatim: "\(L("On-Device ANE")) (\(aneItems.count))")
                                        .font(.system(size: 13.5, weight: .semibold))
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Spacer()
                                    Image(systemName: isANECollapsed ? "chevron.right" : "chevron.down")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("picker.provider.toggle.localANE")
                        }

                        if !isANECollapsed {
                            ForEach(aneItems) { item in
                                localRow(
                                    title: item.title,
                                    subtitle: model.localSpeechPickerSubtitle(item),
                                    icon: "cpu",
                                    item: item,
                                    engine: item.engine,
                                    selected: isOnDeviceSelected(item)
                                )
                            }
                        }
                    } header: {
                        if !query.isEmpty {
                            VoxtSectionHeader(L("On-Device ANE"))
                                .textCase(nil)
                        }
                    } footer: {
                        if onSelect == nil && model.settings.developer.experimentalInKeyboardMic {
                            Text(L("Runs in Voxt app instead of inside the keyboard"))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }

                // Configured remote speech accounts (collapsible when >3 accounts)
                let accounts = model.providerStore.speechAccounts
                ForEach(accounts) { account in
                    if let slotID = model.speechSlotID(for: account) {
                        let enabled = model.enabledSpeechModels(for: account)
                        let visibleModels: [String] = {
                            guard !query.isEmpty else { return enabled }
                            let acctMatch = model.accountDisplayName(account).lowercased().contains(query)
                            return acctMatch ? enabled : enabled.filter { $0.lowercased().contains(query) }
                        }()
                        if !visibleModels.isEmpty || (enabled.isEmpty && query.isEmpty) {
                            let isCollapsed = query.isEmpty && collapsedAccountIDs.contains(account.id)
                            Section {
                                if query.isEmpty {
                                    Button {
                                        withAnimation(.easeInOut(duration: 0.16)) {
                                            if isCollapsed {
                                                collapsedAccountIDs.remove(account.id)
                                            } else {
                                                collapsedAccountIDs.insert(account.id)
                                            }
                                        }
                                    } label: {
                                        HStack {
                                            AppFaviconView(
                                                url: model.accountFaviconURL(account),
                                                glyph: model.accountGlyph(account),
                                                bundledID: account.providerID == "custom" ? nil : account.providerID,
                                                size: 22,
                                                cornerRadius: 5
                                            )
                                            Text(verbatim: "\(model.accountDisplayName(account)) (\(visibleModels.count))")
                                                .font(.system(size: 13.5, weight: .semibold))
                                                .foregroundStyle(theme.colors.textPrimary.color)
                                            Spacer()
                                            Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                                                .font(.system(size: 11, weight: .semibold))
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .accessibilityIdentifier("picker.provider.toggle.\(account.id)")
                                }

                                if !isCollapsed {
                                    if visibleModels.isEmpty {
                                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                            Text(L("No speech models are enabled for this provider yet."))
                                                .voxtText(.footnote)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                            NavigationLink {
                                                ProviderModelCatalogView(model: model, accountID: account.id)
                                            } label: {
                                                HStack {
                                                    Text(L("Manage models"))
                                                        .font(.system(size: 13.5, weight: .semibold))
                                                        .foregroundStyle(theme.colors.textPrimary.color)
                                                    Spacer()
                                                    Image(systemName: "arrow.right")
                                                        .font(.system(size: 12, weight: .semibold))
                                                        .foregroundStyle(theme.colors.textSecondary.color)
                                                }
                                                .padding(.horizontal, 12)
                                                .padding(.vertical, 9)
                                                .background(theme.colors.elevatedCard.color, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                                                .overlay(
                                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                        .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                                                )
                                            }
                                            .buttonStyle(.plain)
                                        }
                                        .padding(.vertical, 4)
                                    } else {
                                        let showAll = !query.isEmpty || expandedAllAccountIDs.contains(account.id) || visibleModels.count <= 6
                                        let slice = showAll ? visibleModels : Array(visibleModels.prefix(5))
                                        ForEach(slice, id: \.self) { m in
                                            remoteSpeechRow(account: account, slotID: slotID, modelID: m)
                                        }
                                        if !showAll {
                                            Button {
                                                expandedAllAccountIDs.insert(account.id)
                                            } label: {
                                                Text(L("Show all (%d)", visibleModels.count))
                                                    .voxtText(.caption)
                                                    .foregroundStyle(theme.colors.textSecondary.color)
                                            }
                                        }
                                    }
                                }
                            } header: {
                                if !query.isEmpty {
                                    VoxtSectionHeader(model.accountDisplayName(account))
                                        .textCase(nil)
                                }
                            }
                        }
                    }
                }

                // Cursor-style search breakthrough for non-enabled catalog matches
                if !query.isEmpty {
                    let extras = hiddenSpeechMatches
                    if !extras.isEmpty {
                        Section {
                            ForEach(extras, id: \.refKey) { item in
                                Button {
                                    model.setModelEnabled(true, modelID: item.modelID, accountID: item.account.id)
                                    selectRemote(account: item.account, modelID: item.modelID)
                                } label: {
                                    HStack {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(verbatim: item.modelID)
                                                .voxtText(.body)
                                                .foregroundStyle(theme.colors.textPrimary.color)
                                            Text(verbatim: model.accountDisplayName(item.account))
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                        Spacer()
                                        Text(L("Use"))
                                            .font(.system(size: 11.5, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 5)
                                            .background(Capsule().fill(theme.colors.control.color))
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        } header: {
                            VoxtSectionHeader(L("Also available in your providers"))
                                .textCase(nil)
                        }
                    }
                }

                if onSelect == nil && !allowInheritDefault && query.isEmpty {
                    Section {
                        Button {
                            VoxtHaptics.selection()
                            showingLongRolePicker = true
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Long recordings"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("Optional model for in-app sessions"))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                Text(model.providerStore.speechLongOverrideLabel)
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("picker.speech.longRole")
                    } header: {
                        VoxtSectionHeader(L("By scenario"))
                            .textCase(nil)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(title)
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .sheet(isPresented: $showingLongRolePicker) {
                let currentLong: SpeechModelSelection? = model.settings.speechLongOverride.map { ov in
                    if ov.engine == .local { return .local(.local) }
                    if ov.engine != .remote {
                        return .local(ov.engine == .localANE ? .localANE : ov.localModel == .qwen3ASR17BANE ? .localANE : .onDevice)
                    }
                    return .remote(accountID: ov.accountID, modelID: ov.model)
                }
                ActiveSpeechPickerSheet(
                    model: model,
                    title: L("Long recordings"),
                    allowInheritDefault: true,
                    isInheritedSelected: model.settings.speechLongOverride == nil,
                    onSelectInheritDefault: {
                        model.setSpeechLongOverride(nil)
                    },
                    onSelect: { selection in
                        model.setSpeechLongOverride(selection)
                    },
                    selectedSelection: currentLong
                )
                .voxtThemed()
            }
            .onAppear {
                guard !initializedCollapse else { return }
                initializedCollapse = true
                let accounts = model.configuredSpeechAccounts
                if accounts.count > 3 {
                    let selectedRemoteAccountID: String? = {
                        if case .remote(let acctID, _) = selectedSelection { return acctID }
                        return nil
                    }()
                    let selectedIsApple: Bool = {
                        if allowInheritDefault && isInheritedSelected { return false }
                        if case .local(.onDevice) = selectedSelection { return true }
                        return selectedSelection == nil && isAppleActive
                    }()
                    let selectedIsANE: Bool = {
                        if allowInheritDefault && isInheritedSelected { return false }
                        if case .local(let eng) = selectedSelection { return eng != .onDevice }
                        return selectedSelection == nil && (isQwenActive || isVoxtActive)
                    }()
                    if !selectedIsApple {
                        collapsedAccountIDs.insert(Self.appleSpeechSectionID)
                    }
                    if !selectedIsANE {
                        collapsedAccountIDs.insert(Self.localANESectionID)
                    }
                    for acct in accounts {
                        let keepExpanded: Bool
                        if let selectedRemoteAccountID {
                            keepExpanded = (acct.id == selectedRemoteAccountID)
                        } else if selectedIsApple || selectedIsANE || (allowInheritDefault && isInheritedSelected) {
                            keepExpanded = false
                        } else {
                            keepExpanded = (model.speechSlotID(for: acct) == activeSlotID)
                        }
                        if !keepExpanded {
                            collapsedAccountIDs.insert(acct.id)
                        }
                    }
                }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        .alert(
            L("Compile %@ before using", pendingCompileSpeech?.title ?? ""),
            isPresented: Binding(
                get: { pendingCompileSpeech != nil },
                set: { if !$0 { pendingCompileSpeech = nil } }
            )
        ) {
            Button(L("Cancel"), role: .cancel) {
                pendingCompileSpeech = nil
            }
            Button(L("Compile now")) {
                if let item = pendingCompileSpeech {
                    model.activateLocalANESpeech(item)
                    let choice = item.recognitionChoice
                    pendingCompileSpeech = nil
                    dismiss()
                    model.openLocalModelsAndCompile(speech: choice)
                }
            }
        } message: {
            Text(L("First-time ANE compilation takes about 1 minute in the foreground. Without compiling first, using the keyboard may stall or fail."))
        }
        .alert(
            L("Use on-device speech in Voxt app?"),
            isPresented: Binding(
                get: { pendingLocalPauseConfirm != nil },
                set: { if !$0 { pendingLocalPauseConfirm = nil } }
            )
        ) {
            Button(L("Cancel"), role: .cancel) {
                pendingLocalPauseConfirm = nil
            }
            Button(L("Switch anyway")) {
                if let pending = pendingLocalPauseConfirm {
                    pendingLocalPauseConfirm = nil
                    applyLocalSpeechSelection(engine: pending.engine, item: pending.item)
                }
            }
        } message: {
            Text(L("iOS limits on-device speech to the Voxt app. Switching pauses in-keyboard recording and resumes it automatically if you switch back to a cloud speech model."))
        }
    }

    private var quickAccessRefs: [String] {
        model.providerStore.validRecentSpeechRefs
    }

    @ViewBuilder
    private func quickAccessRow(_ ref: String, accountsByID: [String: ProviderAccount]) -> some View {
        if ref == "local::onDevice" {
            localRow(title: L("Apple Speech"), subtitle: L("Apple Speech"), icon: "waveform", engine: .onDevice, selected: isAppleActive)
        } else if ref == "local::qwen3_06B" {
            let item = installedLocalANE.first(where: { $0.recognitionChoice == .qwen3_06B })
            localRow(title: LocalRecognitionChoice.qwen3_06B.name, subtitle: item.map { model.localSpeechPickerSubtitle($0) } ?? L("On-Device ANE"), icon: "cpu", item: item, engine: .local, selected: model.settings.speech.localSpeechTarget == .qwen3_06B)
        } else if ref == "local::qwen3_17B" || ref == "local::localANE" {
            let item = installedLocalANE.first(where: { $0.recognitionChoice == .qwen3_17B })
            localRow(title: L("Qwen3-ASR 1.7B"), subtitle: item.map { model.localSpeechPickerSubtitle($0) } ?? L("On-Device ANE"), icon: "cpu", item: item, engine: item?.engine ?? (LocalEngines.available ? .local : .localANE), selected: model.settings.speech.localSpeechTarget == .qwen3_17B)
        } else if ref == "local::local" {
            let item = installedLocalANE.first(where: { $0.recognitionChoice == model.settings.speech.localRecognition })
            localRow(title: model.settings.speech.localRecognition.name, subtitle: item.map { model.localSpeechPickerSubtitle($0) } ?? L("On-Device ANE"), icon: "cpu", item: item, engine: .local, selected: isVoxtActive)
        } else if let parsed = AppModel.parseModelRefKey(ref),
                  let account = accountsByID[parsed.accountID],
                  let slotID = model.speechSlotID(for: account) {
            remoteSpeechRow(account: account, slotID: slotID, modelID: parsed.modelID, showAccountSubtitle: true)
        }
    }

    private func applyLocalSpeechSelection(engine: SpeechEngineKind, item: AppModel.InstalledOnDeviceSpeechModel?) {
        if onSelect == nil,
           let item,
           let recognitionChoice = item.recognitionChoice,
           case .onDisk(compiled: false) = model.localSpeechRuntimeState(recognitionChoice) {
            pendingCompileSpeech = item
            return
        }
        if let onSelect {
            onSelect(.local(engine))
        } else if let item {
            model.activateLocalANESpeech(item)
        } else {
            model.activateLocalSpeech(engine)
        }
        dismiss()
    }

    private func localRow(title: String, subtitle: String, icon: String = "cpu", choice: LocalRecognitionChoice? = nil, item: AppModel.InstalledOnDeviceSpeechModel? = nil, engine: SpeechEngineKind, selected: Bool) -> some View {
        Button {
            VoxtHaptics.selection()
            if onSelect == nil,
               model.settings.developer.experimentalInKeyboardMic,
               model.settings.speech.engine == .remote {
                pendingLocalPauseConfirm = PendingLocalSpeechPauseConfirmation(engine: engine, item: item)
                return
            }
            applyLocalSpeechSelection(engine: engine, item: item)
        } label: {
            HStack(spacing: VoxtSpacing.sp3) {
                VoxtIconBadge(icon, size: 26, cornerRadius: 6, bordered: true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(subtitle)
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func remoteSpeechRow(account: ProviderAccount, slotID: String, modelID: String, showAccountSubtitle: Bool = false) -> some View {
        let selected: Bool = {
            if allowInheritDefault && isInheritedSelected { return false }
            if let selectedSelection {
                if case .remote(let selAcct, let selModel) = selectedSelection {
                    return selAcct == account.id && (modelID.isEmpty || selModel == modelID)
                }
                return false
            }
            return onSelect == nil
                && model.settings.speech.engine == .remote
                && activeSlotID == slotID
                && (modelID.isEmpty || activeModelID == modelID)
        }()
        return Button {
            selectRemote(account: account, modelID: modelID)
        } label: {
            HStack(spacing: VoxtSpacing.sp3) {
                AppFaviconView(
                    url: model.accountFaviconURL(account),
                    glyph: model.accountGlyph(account),
                    bundledID: account.providerID == "custom" ? nil : account.providerID,
                    size: 26,
                    cornerRadius: 6
                )
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: modelID.isEmpty ? model.accountDisplayName(account) : modelID)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(2)
                    if showAccountSubtitle {
                        Text(verbatim: model.accountDisplayName(account))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    } else if onSelect == nil && model.activeLocalCleanup != nil {
                        Text(L("For translate, rewrite & summaries"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("picker.speech.model.\(slotID).\(modelID)")
    }

    private func selectRemote(account: ProviderAccount, modelID: String) {
        VoxtHaptics.selection()
        if let onSelect {
            onSelect(.remote(accountID: account.id, modelID: modelID))
        } else {
            model.activateSpeechModel(account: account, model: modelID)
        }
        dismiss()
    }

    private var hiddenSpeechMatches: [(account: ProviderAccount, modelID: String, refKey: String)] {
        var out: [(ProviderAccount, String, String)] = []
        for account in model.configuredSpeechAccounts {
            let enabledSet = Set(model.enabledSpeechModels(for: account))
            for m in model.suggestedSpeechModels(for: account) where !enabledSet.contains(m) {
                if m.lowercased().contains(query) {
                    out.append((account, m, AppModel.modelRefKey(accountID: account.id, modelID: m)))
                }
            }
        }
        return Array(out.prefix(8))
    }
}

/// Layer 3: Searchable, collapsible, pinned/recent-first Language Model Picker Sheet.
struct ActiveLanguagePickerSheet: View {
    @ObservedObject var model: AppModel
    var title: String = L("Language model")
    var allowOff: Bool = true
    var allowInheritDefault: Bool = false
    var isInheritedSelected: Bool = false
    var onSelectInheritDefault: (() -> Void)? = nil
    var onSelect: ((LanguageModelSelection) -> Void)? = nil
    var selectedSelection: LanguageModelSelection? = nil
    var headerNotice: String? = nil

    @State private var search = ""
    @State private var collapsedAccountIDs: Set<String> = []
    @State private var expandedAllAccountIDs: Set<String> = []
    @State private var initializedCollapse = false
    @State private var showingSummaryRolePicker = false
    @State private var pendingCompileCleanup: LocalCleanupChoice?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    private var query: String {
        search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private var isOffSelected: Bool {
        if allowInheritDefault && isInheritedSelected { return false }
        if let selectedSelection {
            if case .off = selectedSelection { return true }
            return false
        }
        return onSelect == nil && !model.settings.transcribe.cleanup
    }

    private var activeSlotID: String {
        model.settings.languageModel.preset
    }

    private var activeModelID: String {
        model.settings.languageModel.model.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        NavigationStack {
            List {
                if let notice = headerNotice, !notice.isEmpty, query.isEmpty {
                    Section {
                        VoxtNotice(tone: .neutral, message: notice)
                    }
                    .listRowInsets(EdgeInsets())
                    .listRowBackground(Color.clear)
                }

                Section {
                    HStack(spacing: VoxtSpacing.sp2) {
                        Image(systemName: "magnifyingglass")
                            .font(.system(size: 14, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                        TextField(L("Search models…"), text: $search)
                            .plainInput()
                        if !search.isEmpty {
                            Button {
                                search = ""
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .buttonStyle(.plain)
                        }
                    }
                    .padding(.vertical, 2)
                }

                if allowInheritDefault && query.isEmpty {
                    let resolvedDefaultName: String = {
                        if model.settings.speech.hasLocalCleanupActive {
                            return model.settings.speech.localCleanupModel.name
                        }
                        if !model.settings.transcribe.cleanup {
                            return L("Off (raw transcript)")
                        }
                        if !model.providerStore.isActiveLanguageConfigured {
                            return L("Not configured")
                        }
                        let m = activeModelID
                        if let acct = model.providerStore.languageAccounts.first(where: { model.llmSlotID(for: $0) == activeSlotID }) {
                            return m.isEmpty ? model.accountDisplayName(acct) : "\(m) (\(model.accountDisplayName(acct)))"
                        }
                        return m.isEmpty ? L("Not configured") : m
                    }()
                    let defaultIsSmall08B = model.settings.speech.hasLocalCleanupActive && model.settings.speech.localCleanupModel == .qwen35_08B
                    Section {
                        Button {
                            VoxtHaptics.selection()
                            onSelectInheritDefault?()
                            dismiss()
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Same as default"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("Currently using: %@", resolvedDefaultName))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                if isInheritedSelected {
                                    Image(systemName: "checkmark")
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(theme.colors.ink.color)
                                }
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    } footer: {
                        if defaultIsSmall08B {
                            Text(L("Qwen3.5-0.8B is designed for single-line cleanup. Choose Qwen3-4B or a cloud model for long voice summaries."))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }

                if allowOff && query.isEmpty {
                    Section {
                        Button {
                            VoxtHaptics.selection()
                            if let onSelect {
                                onSelect(.off)
                            } else {
                                model.settings.transcribe.cleanup = false
                                model.saveNow()
                            }
                            dismiss()
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Off (raw transcript)"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("Keep speech recognition output without AI cleanup"))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                if isOffSelected {
                                    Image(systemName: "checkmark")
                                        .font(.system(size: 13, weight: .semibold))
                                        .foregroundStyle(theme.colors.ink.color)
                                }
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }

                // Dictation recognized by On-Device ANE uses on-device cleanup; cloud providers handle everything else.
                if onSelect == nil && !allowInheritDefault && LocalEngines.available && model.settings.speech.engine == .local {
                    let choices = model.installedLocalANECleanupModels.filter {
                        $0.runs() && (query.isEmpty || $0.name.lowercased().contains(query) || L("On-Device ANE").lowercased().contains(query))
                    }
                    if !choices.isEmpty {
                        let localANEID = "__local_ane__"
                        let isANECollapsed = query.isEmpty && collapsedAccountIDs.contains(localANEID)
                        Section {
                            if query.isEmpty {
                                Button {
                                    withAnimation(.easeInOut(duration: 0.16)) {
                                        if isANECollapsed {
                                            collapsedAccountIDs.remove(localANEID)
                                        } else {
                                            collapsedAccountIDs.insert(localANEID)
                                        }
                                    }
                                } label: {
                                    HStack {
                                        VoxtIconBadge("cpu", size: 22, cornerRadius: 5, bordered: true)
                                        Text(verbatim: "\(L("On-Device ANE")) (\(choices.count))")
                                            .font(.system(size: 13.5, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                        Spacer()
                                        Image(systemName: isANECollapsed ? "chevron.right" : "chevron.down")
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                                .accessibilityIdentifier("picker.provider.toggle.localANE")
                            }

                            if !isANECollapsed {
                                ForEach(choices, id: \.self) { localCleanupRow($0) }
                            }
                        } header: {
                            if !query.isEmpty {
                                VoxtSectionHeader(L("On-Device ANE"))
                                    .textCase(nil)
                            }
                        } footer: {
                            if !isANECollapsed {
                                Text(L("Dictation uses the on-device model. Everything else uses the cloud model below."))
                            }
                        }
                    }
                }

                let accounts = model.providerStore.languageAccounts
                if query.isEmpty {
                    let quickRefs = quickAccessRefs
                    if !quickRefs.isEmpty {
                        let accountsByID = Dictionary(uniqueKeysWithValues: accounts.map { ($0.id, $0) })
                        Section {
                            ForEach(quickRefs, id: \.self) { ref in
                                if let parsed = AppModel.parseModelRefKey(ref),
                                   let account = accountsByID[parsed.accountID],
                                   let slotID = model.llmSlotID(for: account) {
                                    remoteLanguageRow(account: account, slotID: slotID, modelID: parsed.modelID, showAccountSubtitle: true)
                                }
                            }
                        } header: {
                            VoxtSectionHeader(L("Recent"))
                                .textCase(nil)
                        }
                    }
                }

                if accounts.isEmpty {
                    Section {
                        VStack(spacing: VoxtSpacing.sp3) {
                            VoxtEmptyState(symbol: "cpu", title: L("No language providers configured yet"))
                            NavigationLink {
                                ProvidersHubView(model: model)
                            } label: {
                                Text(L("Add provider account"))
                            }
                            .buttonStyle(.voxt(.primary, size: .compact))
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, VoxtSpacing.sp2)
                        .listRowBackground(Color.clear)
                    }
                } else {
                    ForEach(accounts) { account in
                        if let slotID = model.llmSlotID(for: account) {
                            let enabled = model.enabledLanguageModels(for: account)
                            let visibleModels: [String] = {
                                guard !query.isEmpty else { return enabled }
                                let acctMatch = model.accountDisplayName(account).lowercased().contains(query)
                                return acctMatch ? enabled : enabled.filter { $0.lowercased().contains(query) }
                            }()
                            if !visibleModels.isEmpty || (enabled.isEmpty && query.isEmpty) {
                                let isCollapsed = query.isEmpty && collapsedAccountIDs.contains(account.id)
                                Section {
                                    if query.isEmpty {
                                        Button {
                                            withAnimation(.easeInOut(duration: 0.16)) {
                                                if isCollapsed {
                                                    collapsedAccountIDs.remove(account.id)
                                                } else {
                                                    collapsedAccountIDs.insert(account.id)
                                                }
                                            }
                                        } label: {
                                            HStack {
                                                AppFaviconView(
                                                    url: model.accountFaviconURL(account),
                                                    glyph: model.accountGlyph(account),
                                                    bundledID: account.providerID == "custom" ? nil : account.providerID,
                                                    size: 22,
                                                    cornerRadius: 5
                                                )
                                                Text(verbatim: "\(model.accountDisplayName(account)) (\(visibleModels.count))")
                                                    .font(.system(size: 13.5, weight: .semibold))
                                                    .foregroundStyle(theme.colors.textPrimary.color)
                                                Spacer()
                                                Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                                                    .font(.system(size: 11, weight: .semibold))
                                                    .foregroundStyle(theme.colors.textSecondary.color)
                                            }
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(.plain)
                                        .accessibilityIdentifier("picker.provider.toggle.\(account.id)")
                                    }

                                    if !isCollapsed {
                                        if visibleModels.isEmpty {
                                            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                                Text(L("No language models are enabled for this provider yet."))
                                                    .voxtText(.footnote)
                                                    .foregroundStyle(theme.colors.textSecondary.color)
                                                NavigationLink {
                                                    ProviderModelCatalogView(model: model, accountID: account.id)
                                                } label: {
                                                    HStack {
                                                        Text(L("Manage models"))
                                                            .font(.system(size: 13.5, weight: .semibold))
                                                            .foregroundStyle(theme.colors.textPrimary.color)
                                                        Spacer()
                                                        Image(systemName: "arrow.right")
                                                            .font(.system(size: 12, weight: .semibold))
                                                            .foregroundStyle(theme.colors.textSecondary.color)
                                                    }
                                                    .padding(.horizontal, 12)
                                                    .padding(.vertical, 9)
                                                    .background(theme.colors.elevatedCard.color, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                                                    .overlay(
                                                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                            .strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.hairline)
                                                    )
                                                }
                                                .buttonStyle(.plain)
                                            }
                                            .padding(.vertical, 4)
                                        } else {
                                            let showAll = !query.isEmpty || expandedAllAccountIDs.contains(account.id) || visibleModels.count <= 6
                                            let slice = showAll ? visibleModels : Array(visibleModels.prefix(5))
                                            ForEach(slice, id: \.self) { m in
                                                remoteLanguageRow(account: account, slotID: slotID, modelID: m)
                                            }
                                            if !showAll {
                                                Button {
                                                    expandedAllAccountIDs.insert(account.id)
                                                } label: {
                                                    Text(L("Show all (%d)", visibleModels.count))
                                                        .voxtText(.caption)
                                                        .foregroundStyle(theme.colors.textSecondary.color)
                                                }
                                            }
                                        }
                                    }
                                } header: {
                                    if !query.isEmpty {
                                        VoxtSectionHeader(model.accountDisplayName(account))
                                            .textCase(nil)
                                    }
                                }
                            }
                        }
                    }
                }

                if !query.isEmpty {
                    let extras = hiddenLanguageMatches
                    if !extras.isEmpty {
                        Section {
                            ForEach(extras, id: \.refKey) { item in
                                Button {
                                    model.setModelEnabled(true, modelID: item.modelID, accountID: item.account.id)
                                    selectRemote(account: item.account, modelID: item.modelID)
                                } label: {
                                    HStack {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(verbatim: item.modelID)
                                                .voxtText(.body)
                                                .foregroundStyle(theme.colors.textPrimary.color)
                                            Text(verbatim: model.accountDisplayName(item.account))
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                        Spacer()
                                        Text(L("Use"))
                                            .font(.system(size: 11.5, weight: .semibold))
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .padding(.horizontal, 10)
                                            .padding(.vertical, 5)
                                            .background(Capsule().fill(theme.colors.control.color))
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        } header: {
                            VoxtSectionHeader(L("Also available in your providers"))
                                .textCase(nil)
                        }
                    }
                }

                if onSelect == nil && !allowInheritDefault && query.isEmpty {
                    Section {
                        Button {
                            VoxtHaptics.selection()
                            showingSummaryRolePicker = true
                        } label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(L("Meeting summaries"))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Text(L("Optional model for summaries and follow-up"))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Spacer()
                                Text(model.providerStore.summaryLLMOverrideLabel)
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 11, weight: .semibold))
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("picker.language.summaryRole")
                    } header: {
                        VoxtSectionHeader(L("By scenario"))
                            .textCase(nil)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(title)
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .sheet(isPresented: $showingSummaryRolePicker) {
                let currentSummary: LanguageModelSelection? = model.settings.summaryLLMOverride.map {
                    .remote(accountID: $0.accountID, modelID: $0.model)
                }
                ActiveLanguagePickerSheet(
                    model: model,
                    title: L("Meeting summaries"),
                    allowOff: false,
                    allowInheritDefault: true,
                    isInheritedSelected: model.settings.summaryLLMOverride == nil,
                    onSelectInheritDefault: {
                        model.setSummaryLLMOverride(nil)
                    },
                    onSelect: { selection in
                        model.setSummaryLLMOverride(selection)
                    },
                    selectedSelection: currentSummary
                )
                .voxtThemed()
            }
            .onAppear {
                guard !initializedCollapse else { return }
                initializedCollapse = true
                let accounts = model.providerStore.languageAccounts
                if accounts.count > 3 {
                    let selectedRemoteAccountID: String? = {
                        if case .remote(let acctID, _) = selectedSelection { return acctID }
                        return nil
                    }()
                    for acct in accounts {
                        let keepExpanded: Bool
                        if let selectedRemoteAccountID {
                            keepExpanded = (acct.id == selectedRemoteAccountID)
                        } else if isOffSelected || (allowInheritDefault && isInheritedSelected) {
                            keepExpanded = false
                        } else {
                            keepExpanded = (model.llmSlotID(for: acct) == activeSlotID)
                        }
                        if !keepExpanded {
                            collapsedAccountIDs.insert(acct.id)
                        }
                    }
                }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        .alert(
            L("Compile %@ before using", pendingCompileCleanup?.name ?? ""),
            isPresented: Binding(
                get: { pendingCompileCleanup != nil },
                set: { if !$0 { pendingCompileCleanup = nil } }
            )
        ) {
            Button(L("Cancel"), role: .cancel) {
                pendingCompileCleanup = nil
            }
            Button(L("Compile now")) {
                if let choice = pendingCompileCleanup {
                    model.cleanUpDictation(with: choice)
                    pendingCompileCleanup = nil
                    dismiss()
                    model.openLocalModelsAndCompile(cleanup: choice)
                }
            }
        } message: {
            Text(L("First-time ANE compilation takes about 1 minute in the foreground. Without compiling first, using the keyboard may stall or fail."))
        }
    }

    private var quickAccessRefs: [String] {
        model.providerStore.validRecentLanguageRefs
    }

    private func localCleanupRow(_ choice: LocalCleanupChoice) -> some View {
        Button {
            VoxtHaptics.selection()
            if case .onDisk(compiled: false) = model.localCleanupRuntimeState(choice) {
                pendingCompileCleanup = choice
                return
            }
            model.cleanUpDictation(with: choice)
            dismiss()
        } label: {
            HStack(spacing: VoxtSpacing.sp3) {
                VoxtIconBadge("iphone", size: 26, cornerRadius: 6, bordered: true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: choice.name)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(model.localCleanupPickerSubtitle(choice))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                Spacer()
                if model.activeLocalCleanup == choice {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!choice.runs())
        .accessibilityIdentifier("picker.language.\(choice.rawValue)")
    }

    private func remoteLanguageRow(account: ProviderAccount, slotID: String, modelID: String, showAccountSubtitle: Bool = false) -> some View {
        let selected: Bool = {
            if allowInheritDefault && isInheritedSelected { return false }
            if let selectedSelection {
                if case .remote(let selAcct, let selModel) = selectedSelection {
                    return selAcct == account.id && (modelID.isEmpty || selModel == modelID)
                }
                return false
            }
            return onSelect == nil
                && model.activeLocalCleanup == nil
                && model.settings.transcribe.cleanup
                && activeSlotID == slotID
                && (modelID.isEmpty || activeModelID == modelID)
        }()
        return Button {
            selectRemote(account: account, modelID: modelID)
        } label: {
            HStack(spacing: VoxtSpacing.sp3) {
                AppFaviconView(
                    url: model.accountFaviconURL(account),
                    glyph: model.accountGlyph(account),
                    bundledID: account.providerID == "custom" ? nil : account.providerID,
                    size: 26,
                    cornerRadius: 6
                )
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: modelID.isEmpty ? model.accountDisplayName(account) : modelID)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(2)
                    if showAccountSubtitle {
                        Text(verbatim: model.accountDisplayName(account))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    } else if onSelect == nil && model.activeLocalCleanup != nil {
                        Text(L("For translate, rewrite & summaries"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
                Spacer()
                if selected {
                    Image(systemName: "checkmark")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.ink.color)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("picker.language.model.\(slotID).\(modelID)")
    }

    private func selectRemote(account: ProviderAccount, modelID: String) {
        VoxtHaptics.selection()
        if let onSelect {
            onSelect(.remote(accountID: account.id, modelID: modelID))
        } else {
            model.activateLanguageModel(account: account, model: modelID)
        }
        dismiss()
    }

    private var hiddenLanguageMatches: [(account: ProviderAccount, modelID: String, refKey: String)] {
        var out: [(ProviderAccount, String, String)] = []
        for account in model.configuredLanguageAccounts {
            let enabledSet = Set(model.enabledLanguageModels(for: account))
            for m in model.suggestedLanguageModels(for: account) where !enabledSet.contains(m) {
                if m.lowercased().contains(query) {
                    out.append((account, m, AppModel.modelRefKey(accountID: account.id, modelID: m)))
                }
            }
        }
        return Array(out.prefix(8))
    }
}
