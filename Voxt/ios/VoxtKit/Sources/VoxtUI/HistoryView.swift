import AVFoundation
import KotoSessionKit
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Single source of truth for History tab selection (eliminates competing `filter` + `summariesOnly` booleans).
public enum HistoryTabFilter: Equatable, Hashable, Sendable {
    case all
    case summaries
    case feature(Feature)
    case unsent

    public var feature: Feature? {
        if case .feature(let f) = self { return f }
        return nil
    }
}

/// Controls when the compact voice snapshot sharing card appears at the top of History.
public enum HistoryInsightsVisibility {
    public static func shouldShow(
        totalSessions: Int,
        isSelecting: Bool,
        searchQuery: String,
        activeFilter: Feature?
    ) -> Bool {
        totalSessions > 0
            && !isSelecting
            && searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && activeFilter == nil
    }
}

/// The finished sessions, newest first, with full-text search, feature filtering,
/// multi-select batch actions (delete, re-transcribe, re-process, copy, export),
/// and two-step confirmed Clear All inside the selection menu.
struct HistoryView: View {
    @ObservedObject var model: AppModel
    @State private var isSelecting = false
    @State private var selectedIDs: Set<UUID> = []
    @State private var selectedArtifactIDs: Set<UUID> = []
    @State private var selectedUnsentIDs: Set<UUID> = []
    @State private var confirmDeleteSelected = false
    @State private var confirmClearStep1 = false
    @State private var confirmClearStep2 = false
    @State private var showExportSheet = false
    @State private var showInsightsSheet = false
    @State private var sendSheetEntry: HistoryEntry?
    @State private var sendSheetArtifact: HistoryArtifact?
    @State private var search = ""
    @State private var searchTask: Task<Void, Never>?
    @State private var activeTab: HistoryTabFilter = .all
    @State private var createdArtifact: HistoryArtifact? = nil
    @State private var createdArtifactPath: [AppModel.HistoryDeepLinkTarget] = []
    @AppStorage("voxt.history.showTimings") private var showTimings = false
    @Environment(\.voxtTheme) private var theme

    private var filteredHistory: [HistoryEntry] {
        model.historyPageEntries
    }

    private var filteredSummaries: [HistoryArtifact] {
        model.summaryPageEntries
    }

    private var filteredUnsent: [Take] {
        guard activeTab == .unsent else { return [] }
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return model.unsent
            .filter { take in
                guard !query.isEmpty else { return true }
                return reason(take).localizedCaseInsensitiveContains(query)
                    || take.feature.label.localizedCaseInsensitiveContains(query)
            }
            .sorted { $0.date > $1.date }
    }

    private var selectedEntries: [HistoryEntry] {
        filteredHistory.filter { selectedIDs.contains($0.id) }
    }

    private var selectedArtifacts: [HistoryArtifact] {
        filteredSummaries.filter { selectedArtifactIDs.contains($0.id) }
    }

    private var selectedUnsentTakes: [Take] {
        filteredUnsent.filter { selectedUnsentIDs.contains($0.id) }
    }

    private var totalSelectedCount: Int {
        switch activeTab {
        case .summaries:
            return selectedArtifacts.count
        case .unsent:
            return selectedUnsentTakes.count
        case .all, .feature:
            return selectedEntries.count
        }
    }

    private var hasAnyItems: Bool {
        model.historyTotalCount > 0 || model.summaryTotalCount > 0 || !model.unsent.isEmpty
    }

    private var totalItemCount: Int {
        model.historyTotalCount + model.summaryTotalCount + model.unsent.count
    }

    private var selectedAudioCount: Int {
        switch activeTab {
        case .summaries:
            return 0
        case .unsent:
            return selectedUnsentTakes.filter { model.hasAudio(for: $0) }.count
        case .all, .feature:
            return selectedEntries.filter { model.hasAudio(for: $0) }.count
        }
    }

    private var allFilteredSelected: Bool {
        switch activeTab {
        case .summaries:
            return !filteredSummaries.isEmpty && filteredSummaries.allSatisfy { selectedArtifactIDs.contains($0.id) }
        case .unsent:
            return !filteredUnsent.isEmpty && filteredUnsent.allSatisfy { selectedUnsentIDs.contains($0.id) }
        case .all, .feature:
            return !filteredHistory.isEmpty && filteredHistory.allSatisfy { selectedIDs.contains($0.id) }
        }
    }

    private var isBatchRunning: Bool {
        model.activeHistoryBatchJob != nil
    }

    var body: some View {
        Group {
            if !hasAnyItems {
                VoxtEmptyState(symbol: "clock", title: L("Your transcripts appear here."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            } else {
                List {
                    if activeTab == .unsent {
                        if filteredUnsent.isEmpty {
                            Section {
                                VoxtEmptyState(
                                    symbol: "tray",
                                    title: search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? L("Your transcripts appear here.") : L("No matching history.")
                                )
                                .listRowBackground(Color.clear)
                            }
                        } else {
                            Section {
                                ForEach(filteredUnsent) { take in
                                    if isSelecting {
                                        Button {
                                            toggleUnsentSelection(take.id)
                                        } label: {
                                            HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                                                Image(systemName: selectedUnsentIDs.contains(take.id) ? "checkmark.circle.fill" : "circle")
                                                    .font(.system(size: 20, weight: .medium))
                                                    .foregroundStyle(
                                                        selectedUnsentIDs.contains(take.id)
                                                            ? theme.colors.ink.color
                                                            : theme.colors.textMuted.color
                                                    )
                                                    .padding(.top, 2)

                                                unsentRowContent(take, showRetry: false)
                                            }
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(.plain)
                                        .disabled(isBatchRunning)
                                    } else {
                                        NavigationLink(value: AppModel.HistoryDeepLinkTarget.unsent(take.id)) {
                                            unsentRowContent(take, showRetry: false)
                                        }
                                        .deleteDisabled(model.retryingID == take.id)
                                        .swipeActions(edge: .leading, allowsFullSwipe: true) {
                                            Button {
                                                VoxtHaptics.lightImpact()
                                                Task { await model.retry(take) }
                                            } label: {
                                                Label(L("Retry"), systemImage: "arrow.clockwise")
                                            }
                                            .tint(theme.colors.ink.color)
                                            .disabled(model.retryingID != nil)
                                        }
                                    }
                                }
                                .onDelete { offsets in
                                    guard !isSelecting else { return }
                                    let current = filteredUnsent
                                    let ids = Set(offsets.compactMap { current.indices.contains($0) ? current[$0].id : nil })
                                    if !ids.isEmpty { model.deleteUnsent(ids) }
                                }
                            }
                        }
                    } else if activeTab == .summaries {
                        if filteredSummaries.isEmpty {
                            Section {
                                VoxtEmptyState(symbol: "doc.text.magnifyingglass", title: search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? L("No summaries yet.") : L("No matching history."))
                                    .listRowBackground(Color.clear)
                            }
                        } else {
                            Section {
                                ForEach(Array(filteredSummaries.enumerated()), id: \.element.id) { index, artifact in
                                    Group {
                                        if isSelecting {
                                            Button {
                                                toggleArtifactSelection(artifact.id)
                                            } label: {
                                                HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                                                    Image(systemName: selectedArtifactIDs.contains(artifact.id) ? "checkmark.circle.fill" : "circle")
                                                        .font(.system(size: 20, weight: .medium))
                                                        .foregroundStyle(
                                                            selectedArtifactIDs.contains(artifact.id)
                                                                ? theme.colors.ink.color
                                                                : theme.colors.textMuted.color
                                                        )
                                                        .padding(.top, 2)

                                                    summaryRowContent(artifact)
                                                }
                                                .contentShape(Rectangle())
                                            }
                                            .buttonStyle(.plain)
                                            .disabled(isBatchRunning)
                                        } else {
                                            NavigationLink(value: AppModel.HistoryDeepLinkTarget.summary(artifact.id)) {
                                                summaryRowContent(artifact)
                                            }
                                            .swipeActions(edge: .leading, allowsFullSwipe: false) {
                                                if !model.connectedConnectors.isEmpty {
                                                    let healthy = model.connectedConnectors.filter { !$0.needsReconnect }
                                                    let label = healthy.count == 1 ? model.localizedConnectorName(healthy[0]) : L("Send")
                                                    Button {
                                                        VoxtHaptics.selection()
                                                        sendSheetArtifact = artifact
                                                    } label: {
                                                        Label(label, systemImage: "paperplane")
                                                    }
                                                    .tint(theme.colors.ink.color)
                                                }
                                            }
                                            .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                                                Button(role: .destructive) {
                                                    VoxtHaptics.lightImpact()
                                                    model.deleteArtifacts([artifact.id])
                                                } label: {
                                                    Label(L("Delete"), systemImage: "trash")
                                                }
                                            }
                                        }
                                    }
                                    .onAppear {
                                        if model.hasMoreSummaries && index >= filteredSummaries.count - 5 {
                                            model.loadMoreSummaries()
                                        }
                                    }
                                }

                                if model.hasMoreSummaries {
                                    HStack {
                                        Spacer()
                                        ProgressView()
                                            .tint(theme.colors.textMuted.color)
                                        Spacer()
                                    }
                                    .listRowBackground(Color.clear)
                                    .onAppear {
                                        model.loadMoreSummaries()
                                    }
                                }
                            }
                        }
                    } else if filteredHistory.isEmpty && model.historyTotalCount > 0 {
                        Section {
                            VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching history."))
                                .listRowBackground(Color.clear)
                        }
                    } else {
                        Section {
                            ForEach(Array(filteredHistory.enumerated()), id: \.element.id) { index, entry in
                                Group {
                                    if isSelecting {
                                        Button {
                                            toggleSelection(entry.id)
                                        } label: {
                                            HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                                                Image(systemName: selectedIDs.contains(entry.id) ? "checkmark.circle.fill" : "circle")
                                                    .font(.system(size: 20, weight: .medium))
                                                    .foregroundStyle(
                                                        selectedIDs.contains(entry.id)
                                                            ? theme.colors.ink.color
                                                            : theme.colors.textMuted.color
                                                    )
                                                    .padding(.top, 2)

                                                historyRowContent(entry)
                                            }
                                            .contentShape(Rectangle())
                                        }
                                        .buttonStyle(.plain)
                                        .disabled(isBatchRunning)
                                    } else {
                                        NavigationLink(value: AppModel.HistoryDeepLinkTarget.recording(entry.id)) {
                                            historyRowContent(entry)
                                        }
                                        .swipeActions(edge: .leading, allowsFullSwipe: false) {
                                            if !model.connectedConnectors.isEmpty {
                                                let healthy = model.connectedConnectors.filter { !$0.needsReconnect }
                                                let label = healthy.count == 1 ? model.localizedConnectorName(healthy[0]) : L("Send")
                                                Button {
                                                    VoxtHaptics.selection()
                                                    sendSheetEntry = entry
                                                } label: {
                                                    Label(label, systemImage: "paperplane")
                                                }
                                                .tint(theme.colors.ink.color)
                                            }
                                        }
                                        .swipeActions(edge: .trailing, allowsFullSwipe: true) {
                                            Button(role: .destructive) {
                                                VoxtHaptics.lightImpact()
                                                model.deleteHistory([entry.id])
                                            } label: {
                                                Label(L("Delete"), systemImage: "trash")
                                            }
                                        }
                                    }
                                }
                                .onAppear {
                                    if model.hasMoreHistory && index >= filteredHistory.count - 5 {
                                        model.loadMoreHistory()
                                    }
                                }
                            }

                            if model.hasMoreHistory {
                                HStack {
                                    Spacer()
                                    ProgressView()
                                        .tint(theme.colors.textMuted.color)
                                    Spacer()
                                }
                                .listRowBackground(Color.clear)
                                .onAppear {
                                    model.loadMoreHistory()
                                }
                            }
                        }
                    }
                }
                .voxtGroupedSurface()
                .safeAreaInset(edge: .top, spacing: 0) {
                    VStack(spacing: VoxtSpacing.sp2) {
                        if hasAnyItems {
                            filterBar
                        }
                        if let job = model.activeHistoryBatchJob {
                            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp3) {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    ProgressView()
                                        .tint(theme.colors.ink.color)
                                        .controlSize(.small)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(job.title)
                                            .voxtText(.callout)
                                            .fontWeight(.semibold)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .fixedSize(horizontal: false, vertical: true)
                                        Text(L("Continues in background if you switch tabs"))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                            .fixedSize(horizontal: false, vertical: true)
                                    }
                                    Spacer(minLength: VoxtSpacing.sp2)
                                    Button(L("Cancel")) {
                                        model.cancelHistoryBatchJob()
                                    }
                                    .buttonStyle(.voxt(.secondary, size: .compact))
                                    .accessibilityIdentifier("history.batch.cancel")
                                }
                            }
                            .accessibilityIdentifier("history.batch.running")
                        } else if let notice = model.historyFeedbackNotice {
                            HStack(alignment: .top, spacing: VoxtSpacing.sp2) {
                                VoxtNotice(tone: notice.tone, message: notice.message, detail: notice.detail)
                                Button {
                                    model.dismissHistoryFeedbackNotice()
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                        .frame(width: 28, height: 28)
                                        .background(Circle().fill(theme.colors.control.color))
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel(L("Dismiss"))
                                .accessibilityIdentifier("history.notice.dismiss")
                            }
                        }
                    }
                    .padding(.horizontal, VoxtSpacing.sp4)
                    .padding(.vertical, VoxtSpacing.sp2)
                    .background(theme.colors.groupedCanvas.color)
                }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if isSelecting {
                        selectionActionBar
                    }
                }
                #if os(iOS)
                .toolbar(isSelecting ? .hidden : .visible, for: .tabBar)
                #endif
            }
        }
        .searchable(text: $search, prompt: L("Search history"))
        .navigationTitle(isSelecting ? L("%d selected", totalSelectedCount) : L("History"))
        .toolbar {
            if hasAnyItems {
                if isSelecting {
                    ToolbarItem(placement: Self.leadingPlacement) {
                        Button(allFilteredSelected ? L("Deselect all") : L("Select all")) {
                            VoxtHaptics.selection()
                            switch activeTab {
                            case .summaries:
                                if allFilteredSelected {
                                    selectedArtifactIDs.removeAll()
                                } else {
                                    selectedArtifactIDs = Set(filteredSummaries.map(\.id))
                                }
                            case .unsent:
                                if allFilteredSelected {
                                    selectedUnsentIDs.removeAll()
                                } else {
                                    selectedUnsentIDs = Set(filteredUnsent.map(\.id))
                                }
                            case .all, .feature:
                                if allFilteredSelected {
                                    selectedIDs.removeAll()
                                } else {
                                    selectedIDs = Set(filteredHistory.map(\.id))
                                }
                            }
                        }
                        .disabled(isBatchRunning)
                    }

                    ToolbarItem(placement: Self.trailingPlacement) {
                        Button(L("Done")) {
                            exitSelection()
                        }
                        .fontWeight(.semibold)
                        .disabled(isBatchRunning)
                        .accessibilityIdentifier("history.selection.done")
                    }
                } else {
                    ToolbarItemGroup(placement: Self.trailingPlacement) {
                        if model.voiceInsights.totalSessions > 0 {
                            Button {
                                VoxtHaptics.selection()
                                showInsightsSheet = true
                            } label: {
                                Image(systemName: "chart.bar")
                            }
                            .accessibilityLabel(L("Voice insights"))
                            .accessibilityIdentifier("history.insights")
                        }

                        Button(L("Select")) {
                            VoxtHaptics.selection()
                            isSelecting = true
                            selectedIDs.removeAll()
                            selectedArtifactIDs.removeAll()
                            selectedUnsentIDs.removeAll()
                            model.dismissHistoryFeedbackNotice()
                        }
                        .accessibilityIdentifier("history.select")
                    }
                }
            }
        }
        .confirmationDialog(
            activeTab == .summaries
                ? L("Delete %d summaries?", selectedArtifacts.count)
                : L("Delete %d selected items?", totalSelectedCount),
            isPresented: $confirmDeleteSelected,
            titleVisibility: .visible
        ) {
            if activeTab == .summaries {
                Button(L("Delete %d summaries", selectedArtifacts.count), role: .destructive) {
                    let ids = Set(selectedArtifacts.map(\.id))
                    model.deleteArtifacts(ids)
                    selectedArtifactIDs.subtract(ids)
                    if filteredSummaries.isEmpty {
                        exitSelection()
                    }
                }
            } else {
                Button(L("Delete %d items", totalSelectedCount), role: .destructive) {
                    let historyIDs = Set(selectedEntries.map(\.id))
                    let unsentIDs = Set(selectedUnsentTakes.map(\.id))
                    if !historyIDs.isEmpty {
                        model.deleteHistory(historyIDs)
                        selectedIDs.subtract(historyIDs)
                    }
                    if !unsentIDs.isEmpty {
                        model.deleteUnsent(unsentIDs)
                        selectedUnsentIDs.subtract(unsentIDs)
                    }
                    if !hasAnyItems {
                        exitSelection()
                    }
                }
            }
        } message: {
            if activeTab == .summaries {
                Text(L("Underlying recordings will be kept."))
            }
        }
        .confirmationDialog(
            L("Delete the whole history?"),
            isPresented: $confirmClearStep1,
            titleVisibility: .visible
        ) {
            Button(L("Continue…"), role: .destructive) {
                confirmClearStep2 = true
            }
        } message: {
            Text(L("This will remove all %d transcripts, summaries, and saved recordings. Lifetime voice milestones are kept.", totalItemCount))
        }
        .alert(L("Confirm delete all?"), isPresented: $confirmClearStep2) {
            Button(L("Cancel"), role: .cancel) {}
            Button(L("Delete all"), role: .destructive) {
                model.clearAllHistory()
                exitSelection()
            }
        } message: {
            Text(L("All %d items will be permanently deleted and cannot be undone.", totalItemCount))
        }
        .sheet(isPresented: $showExportSheet) {
            HistoryExportSheet(model: model, entries: selectedEntries)
                .voxtThemed()
        }
        .sheet(item: $sendSheetEntry) { target in
            SendToConnectorSheet(
                model: model,
                entry: target,
                artifact: model.artifacts(forRecordingID: target.id).first
            )
            .voxtThemed()
        }
        .sheet(item: $sendSheetArtifact) { target in
            SendToConnectorSheet(
                model: model,
                artifact: target
            )
            .voxtThemed()
        }
        .sheet(item: $createdArtifact, onDismiss: { createdArtifactPath.removeAll() }) { created in
            NavigationStack(path: $createdArtifactPath) {
                SummaryDetailView(model: model, artifact: created)
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button(L("Done")) { createdArtifact = nil }
                        }
                    }
                    .navigationDestination(for: AppModel.HistoryDeepLinkTarget.self) { target in
                        switch target {
                        case .summary(let id):
                            if let art = model.historyStore.artifact(id: id) {
                                SummaryDetailView(model: model, artifact: art)
                            }
                        case .recording(let id):
                            if let rec = model.historyStore.entry(id: id) {
                                HistoryDetail(model: model, entry: rec)
                            }
                        case .recordingFromSummary(let entryID, let summaryID):
                            if let rec = model.historyStore.entry(id: entryID) {
                                HistoryDetail(model: model, entry: rec, cameFromSummaryID: summaryID)
                            }
                        case .unsent(let id):
                            if let take = model.unsent.first(where: { $0.id == id }) {
                                UnsentTakeDetail(model: model, take: take)
                            }
                        }
                    }
            }
            .environment(\.pushHistoryRoute) { target in
                createdArtifactPath.append(target)
            }
            .voxtThemed()
        }
        .sheet(isPresented: $showInsightsSheet) {
            NavigationStack {
                ScrollView {
                    VoiceInsightsCard(
                        entries: model.recentHistory,
                        language: model.settings.general.language,
                        insights: model.voiceInsights,
                        compact: false
                    )
                    .padding(16)
                }
                .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
                .navigationTitle(L("Voice insights"))
                .inlineTitle()
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button(L("Done")) { showInsightsSheet = false }
                    }
                }
            }
            .voxtThemed()
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
        .onAppear {
            model.ingestPendingKeyboardHistory(rescueInterrupted: true)
            model.reloadHistory(feature: activeTab.feature, search: search)
            consumePendingCombinedArtifact()
        }
        .onChange(of: search) { _, newValue in
            searchTask?.cancel()
            let currentTab = activeTab
            searchTask = Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(150))
                guard !Task.isCancelled else { return }
                switch currentTab {
                case .summaries:
                    model.querySummaries(search: newValue)
                case .unsent:
                    break
                case .all, .feature:
                    model.queryHistory(feature: currentTab.feature, search: newValue)
                }
            }
        }
        .onDisappear {
            searchTask?.cancel()
            searchTask = nil
        }
        .onChange(of: activeTab) { _, newTab in
            selectedIDs.removeAll()
            selectedArtifactIDs.removeAll()
            selectedUnsentIDs.removeAll()
            switch newTab {
            case .summaries:
                model.querySummaries(search: search)
            case .unsent:
                break
            case .all, .feature:
                model.queryHistory(feature: newTab.feature, search: search)
            }
        }
        .onChange(of: model.unsent.count) { _, count in
            if count == 0 && activeTab == .unsent {
                activeTab = .all
            }
        }
        .onChange(of: model.pendingCombinedArtifact) { _, _ in
            consumePendingCombinedArtifact()
        }
        .onChange(of: totalItemCount) { _, newCount in
            if newCount == 0 && isSelecting {
                exitSelection()
            }
        }
    }

    private func unsentRowContent(_ take: Take, showRetry: Bool) -> some View {
        let isRetrying = model.retryingID == take.id
        return VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(spacing: 6) {
                VoxtBadge(take.feature.label)
                if model.hasAudio(for: take) {
                    Image(systemName: "waveform")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
                Spacer()
                Text(HistoryTimeFormat.rowSummary(date: take.date, seconds: take.seconds, language: model.settings.general.language))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Text(reason(take))
                .voxtText(.body)
                .foregroundStyle(theme.colors.textPrimary.color)
                .opacity(isRetrying ? 0.55 : 1.0)
                .lineLimit(3)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
            if isRetrying {
                HStack(spacing: 6) {
                    ProgressView()
                        .tint(theme.colors.ink.color)
                        .controlSize(.small)
                    Text(model.retryStatusMessage)
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(
                    Capsule().fill(theme.colors.control.color)
                )
            } else if showRetry {
                HStack {
                    Spacer()
                    Button {
                        VoxtHaptics.lightImpact()
                        Task { await model.retry(take) }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.clockwise")
                                .font(.system(size: 12, weight: .semibold))
                            Text(L("Retry"))
                        }
                    }
                    .buttonStyle(.voxt(.secondary, size: .compact))
                    .disabled(model.retryingID != nil)
                }
            }
        }
        .padding(.vertical, VoxtSpacing.sp1)
    }

    private func summaryRowContent(_ artifact: HistoryArtifact) -> some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(spacing: 6) {
                if artifact.sourceRecordingIDs.count >= 2 {
                    VoxtBadge(L("%d sessions", artifact.sourceRecordingIDs.count))
                } else {
                    VoxtBadge(L("Summary"))
                }
                Spacer()
                Text(HistoryTimeFormat.rowSummary(date: artifact.updatedAt, seconds: artifact.seconds, language: model.settings.general.language))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Text(artifact.displayTitle)
                .voxtText(.body)
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(3)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.vertical, VoxtSpacing.sp1)
    }

    private func historyRowContent(_ entry: HistoryEntry) -> some View {
        let linkedCount = model.summaryCount(forRecordingID: entry.id)
        return VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(spacing: 6) {
                VoxtBadge(entry.feature.label)
                if linkedCount == 1 {
                    VoxtBadge(L("Summary"))
                } else if linkedCount > 1 {
                    VoxtBadge(L("%d summaries", linkedCount))
                }
                if model.hasAudio(for: entry) {
                    Image(systemName: "waveform")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
                Spacer()
                Text(HistoryTimeFormat.rowSummary(date: entry.date, seconds: entry.seconds, language: model.settings.general.language))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Text(entry.title.isEmpty ? entry.result : entry.title)
                .voxtText(.body)
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(3)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
            if showTimings, let metrics = entry.metrics {
                Text(HistoryPerformanceFormatter.inlinePill(for: metrics, totalPrefix: L("Total")))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(
                        Capsule().fill(theme.colors.control.color)
                    )
            }
        }
        .padding(.vertical, VoxtSpacing.sp1)
    }

    private var selectionActionBar: some View {
        VStack(spacing: 0) {
            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp2) {
                HStack(spacing: 2) {
                    batchActionButton(
                        symbol: "doc.on.doc",
                        title: L("Copy"),
                        disabled: (activeTab == .summaries ? selectedArtifacts.isEmpty : selectedEntries.isEmpty) || isBatchRunning
                    ) {
                        copySelected()
                    }
                    .accessibilityIdentifier("history.batch.copy")

                    batchActionButton(
                        symbol: "doc.text.magnifyingglass",
                        title: (activeTab != .summaries && selectedEntries.count <= 1) ? L("Summarize") : L("Combine"),
                        disabled: (activeTab == .summaries ? selectedArtifacts.count < 2 : selectedEntries.isEmpty) || isBatchRunning
                    ) {
                        startBatchCombineSummary()
                    }
                    .accessibilityIdentifier("history.batch.combine")

                    if activeTab != .summaries {
                        Menu {
                            Button {
                                VoxtHaptics.lightImpact()
                                showExportSheet = true
                            } label: {
                                Label(L("Export"), systemImage: "square.and.arrow.up")
                            }
                            .disabled(selectedEntries.isEmpty || isBatchRunning)
                            .accessibilityIdentifier("history.batch.export")

                            Button {
                                VoxtHaptics.lightImpact()
                                startBatchRetranscribe()
                            } label: {
                                Label(L("Re-transcribe"), systemImage: "waveform.badge.magnifyingglass")
                            }
                            .disabled(selectedAudioCount == 0 || isBatchRunning)
                            .accessibilityIdentifier("history.batch.retranscribe")

                            Button {
                                VoxtHaptics.lightImpact()
                                startBatchReprocess()
                            } label: {
                                Label(L("Re-process"), systemImage: "sparkles")
                            }
                            .disabled(selectedEntries.isEmpty || isBatchRunning)
                            .accessibilityIdentifier("history.batch.reprocess")

                            Divider()

                            Button(role: .destructive) {
                                confirmClearStep1 = true
                            } label: {
                                Label(L("Clear all history…"), systemImage: "trash")
                            }
                            .disabled(isBatchRunning)
                        } label: {
                            VStack(spacing: 4) {
                                Image(systemName: "ellipsis.circle")
                                    .font(.system(size: 16.5, weight: .medium))
                                Text(L("More"))
                                    .font(.system(size: 10.5, weight: .medium))
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.75)
                            }
                            .foregroundStyle(isBatchRunning ? theme.colors.textMuted.color.opacity(0.45) : theme.colors.textPrimary.color)
                            .frame(maxWidth: .infinity)
                            .frame(minHeight: 44)
                            .contentShape(Rectangle())
                        }
                        .disabled(isBatchRunning)
                        .accessibilityIdentifier("history.batch.more")
                    }

                    batchActionButton(
                        symbol: "trash",
                        title: L("Delete"),
                        destructive: true,
                        disabled: totalSelectedCount == 0 || isBatchRunning
                    ) {
                        confirmDeleteSelected = true
                    }
                    .accessibilityIdentifier("history.batch.delete")
                }
            }
            .shadow(color: Color.black.opacity(theme.isDark ? 0.42 : 0.14), radius: 14, x: 0, y: 6)
            .padding(.horizontal, VoxtSpacing.sp3)
            .padding(.top, VoxtSpacing.sp2)
            .padding(.bottom, VoxtSpacing.sp2)
            .voxtReadableColumn()
        }
        .background(
            LinearGradient(
                colors: [
                    theme.colors.groupedCanvas.color.opacity(0),
                    theme.colors.groupedCanvas.color,
                    theme.colors.groupedCanvas.color,
                ],
                startPoint: .top,
                endPoint: .bottom
            )
        )
    }

    private func batchActionButton(
        symbol: String,
        title: String,
        destructive: Bool = false,
        disabled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button {
            VoxtHaptics.lightImpact()
            action()
        } label: {
            VStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 16.5, weight: .medium))
                Text(title)
                    .font(.system(size: 10.5, weight: .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.75)
            }
            .foregroundStyle(
                destructive
                    ? Color.red.opacity(disabled ? 0.36 : 1.0)
                    : (disabled ? theme.colors.textMuted.color.opacity(0.45) : theme.colors.textPrimary.color)
            )
            .frame(maxWidth: .infinity)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
    }

    private func toggleSelection(_ id: UUID) {
        VoxtHaptics.selection()
        model.dismissHistoryFeedbackNotice()
        if selectedIDs.contains(id) {
            selectedIDs.remove(id)
        } else {
            selectedIDs.insert(id)
        }
    }

    private func toggleArtifactSelection(_ id: UUID) {
        VoxtHaptics.selection()
        model.dismissHistoryFeedbackNotice()
        if selectedArtifactIDs.contains(id) {
            selectedArtifactIDs.remove(id)
        } else {
            selectedArtifactIDs.insert(id)
        }
    }

    private func toggleUnsentSelection(_ id: UUID) {
        VoxtHaptics.selection()
        model.dismissHistoryFeedbackNotice()
        if selectedUnsentIDs.contains(id) {
            selectedUnsentIDs.remove(id)
        } else {
            selectedUnsentIDs.insert(id)
        }
    }

    private func exitSelection() {
        isSelecting = false
        selectedIDs.removeAll()
        selectedArtifactIDs.removeAll()
        selectedUnsentIDs.removeAll()
    }

    private func copySelected() {
        if activeTab == .summaries {
            let text = selectedArtifacts.map { $0.summary.markdownSummary() }.filter { !$0.isEmpty }.joined(separator: "\n\n---\n\n")
            guard !text.isEmpty else { return }
            Clipboard.copy(text)
            VoxtHaptics.success()
            model.historyFeedbackNotice = AppModel.HistoryFeedbackNotice(tone: .success, message: L("Copied %d items", selectedArtifacts.count))
            return
        }
        let text = HistoryExporter.combinedCopyText(entries: selectedEntries)
        guard !text.isEmpty else { return }
        Clipboard.copy(text)
        VoxtHaptics.success()
        model.historyFeedbackNotice = AppModel.HistoryFeedbackNotice(tone: .success, message: L("Copied %d items", selectedEntries.count))
    }

    private func startBatchRetranscribe() {
        let entryTargets = selectedEntries
        let unsentTargets = selectedUnsentTakes
        guard !entryTargets.isEmpty || !unsentTargets.isEmpty else { return }
        exitSelection()
        model.startHistoryBatchRetranscribe(entries: entryTargets, unsentTakes: unsentTargets)
    }

    private func startBatchCombineSummary() {
        if activeTab == .summaries {
            let targets = selectedArtifacts
            guard targets.count >= 2 else { return }
            exitSelection()
            model.startHistoryBatchCombine(artifacts: targets)
            return
        }
        let targets = selectedEntries
        guard !targets.isEmpty else { return }
        exitSelection()
        model.startHistoryBatchCombine(entries: targets)
    }

    private func startBatchReprocess() {
        let targets = selectedEntries
        guard !targets.isEmpty else { return }
        exitSelection()
        model.startHistoryBatchReprocess(entries: targets)
    }

    private func consumePendingCombinedArtifact() {
        if let artifact = model.pendingCombinedArtifact {
            VoxtHaptics.success()
            createdArtifact = artifact
            model.pendingCombinedArtifact = nil
        }
    }

    private static var leadingPlacement: ToolbarItemPlacement {
        #if os(iOS)
        .topBarLeading
        #else
        .navigation
        #endif
    }

    private static var trailingPlacement: ToolbarItemPlacement {
        #if os(iOS)
        .topBarTrailing
        #else
        .primaryAction
        #endif
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                filterPill(title: L("All"), selected: activeTab == .all) {
                    activeTab = .all
                }
                filterPill(title: L("Summaries"), selected: activeTab == .summaries) {
                    activeTab = .summaries
                }
                .accessibilityIdentifier("history.filter.summaries")
                ForEach(Feature.allCases) { item in
                    filterPill(title: item.label, selected: activeTab == .feature(item)) {
                        activeTab = .feature(item)
                    }
                }
                if !model.unsent.isEmpty || activeTab == .unsent {
                    let unsentCount = model.unsent.count
                    let unsentLabel = unsentCount > 0 ? "\(L("Not sent")) \(unsentCount)" : L("Not sent")
                    filterPill(title: unsentLabel, selected: activeTab == .unsent) {
                        activeTab = .unsent
                    }
                    .accessibilityIdentifier("history.filter.unsent")
                }
            }
            .padding(.vertical, 2)
        }
    }

    private func filterPill(title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button {
            VoxtHaptics.selection()
            action()
        } label: {
            Text(title)
                .font(.system(size: 12.5, weight: selected ? .semibold : .medium))
                .foregroundStyle(selected ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                .padding(.horizontal, 12)
                .frame(minHeight: 30)
                .background(
                    Capsule().fill(selected ? theme.colors.ink.color : theme.colors.elevatedCard.color)
                )
                .overlay {
                    if !selected {
                        Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    }
                }
        }
        .buttonStyle(.plain)
    }

    private func reason(_ take: Take) -> String {
        switch take.status {
        case .cancelled: return L("Cancelled")
        case .interrupted: return L("Interrupted")
        case .failed: return take.problem?.message ?? ""
        case .recording, .archived: return ""
        }
    }
}

struct SummaryDetailView: View {
    @ObservedObject var model: AppModel
    @State private var artifact: HistoryArtifact
    @State private var cachedSources: [HistoryEntry]
    @State private var regenerating = false
    @State private var streamingDraft: KotoMeetingSummary? = nil
    @State private var errorMessage: String? = nil
    @State private var showSendSheet = false
    @State private var confirmDeleteArtifact = false
    @StateObject private var sourcePlayer = HistoryAudioPlayer()
    @State private var playingSourceID: UUID? = nil
    @State private var sourcePlaybackTask: Task<Void, Never>? = nil
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    init(model: AppModel, artifact: HistoryArtifact) {
        self.model = model
        _artifact = State(initialValue: artifact)
        _cachedSources = State(initialValue: artifact.sourceRecordingIDs.compactMap { model.historyEntry(id: $0) })
    }

    private func refreshSources() {
        cachedSources = artifact.sourceRecordingIDs.compactMap { model.historyEntry(id: $0) }
    }

    private var survivingSources: [HistoryEntry] {
        cachedSources
    }

    private var singleSource: HistoryEntry? {
        let sources = survivingSources
        return sources.count == 1 ? sources[0] : nil
    }

    private var totalSourceDuration: String {
        let total = max(0, Int(survivingSources.reduce(0.0) { $0 + max(0, $1.seconds) }.rounded()))
        if total >= 60 {
            let mins = total / 60
            let secs = total % 60
            return secs == 0 ? "\(mins)m" : "\(mins)m \(secs)s"
        }
        return "\(total)s"
    }

    private func toggleSourcePlayback(_ src: HistoryEntry) {
        if playingSourceID == src.id, sourcePlayer.isPlaying {
            stopSourcePlayback()
            return
        }
        stopSourcePlayback()
        guard let audioID = src.audioID, model.hasAudio(for: src) else { return }
        playingSourceID = src.id
        sourcePlaybackTask = Task { @MainActor in
            defer { sourcePlaybackTask = nil }
            let url = await HistoryAudioExporter.exportWAVOffMainActor(audioID: audioID, takes: model.takes).value
            guard !Task.isCancelled, playingSourceID == src.id, let url else {
                if playingSourceID == src.id { playingSourceID = nil }
                return
            }
            do {
                try sourcePlayer.play(url: url)
            } catch {
                playingSourceID = nil
            }
        }
    }

    private func stopSourcePlayback() {
        sourcePlaybackTask?.cancel()
        sourcePlaybackTask = nil
        sourcePlayer.stop()
        playingSourceID = nil
    }

    private var fallbackTranscript: String {
        let sources = survivingSources
        if sources.isEmpty {
            return L("Source recordings were removed.")
        }
        return sources.map { src in
            let text = src.result.trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? src.speech : text
        }.filter { !$0.isEmpty }.joined(separator: "\n\n")
    }

    var body: some View {
        let sources = survivingSources
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                    if !sources.isEmpty {
                        Button {
                            withAnimation(.easeInOut(duration: 0.28)) {
                                proxy.scrollTo("summary.sources", anchor: .top)
                            }
                        } label: {
                            VoxtCard(surface: .elevated, padding: 0) {
                                HStack(spacing: VoxtSpacing.sp2) {
                                    Image(systemName: "waveform")
                                        .font(.system(size: 13, weight: .medium))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                    Text(sources.count == 1 ? L("From 1 recording") : L("From %d recordings", sources.count))
                                        .font(.system(size: 14, weight: .medium))
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Spacer()
                                    Text(verbatim: totalSourceDuration)
                                        .font(.system(size: 13))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                    Image(systemName: "arrow.down")
                                        .font(.system(size: 11, weight: .semibold))
                                        .foregroundStyle(theme.colors.textMuted.color)
                                }
                                .padding(.horizontal, VoxtSpacing.sp4)
                                .padding(.vertical, 11)
                            }
                        }
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("summary.detail.sourcesAnchor")
                    }

                    VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                        let displayed = (streamingDraft ?? artifact.summary)
                            .mergingRecordingMetadata(from: singleSource?.meeting)
                        MeetingDualTabContent(
                            model: model,
                            meeting: displayed,
                            fallbackTranscript: fallbackTranscript,
                            durationSeconds: artifact.seconds,
                            onGenerateSummary: { Task { await regenerate() } },
                            onRegenerateSummary: { opts in Task { await regenerate(options: opts) } },
                            onSelectVersion: { id in artifact = model.selectSummaryVersion(id: id, for: artifact) },
                            onRenameSpeaker: singleSource.map { src in
                                { spk, name in
                                    _ = model.renameSpeaker(speakerID: spk, displayName: name, for: src)
                                    refreshSources()
                                }
                            },
                            onAskFollowUp: { q, history in
                                try await model.askArtifactFollowUp(for: artifact, question: q, history: history)
                            },
                            onSend: { showSendSheet = true },
                            onDeleteSummary: {
                                confirmDeleteArtifact = true
                            },
                            isGeneratingSummary: regenerating,
                            summaryError: errorMessage
                        )
                    }

                    if !sources.isEmpty {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                            VoxtSectionHeader("\(L("Source recordings")) (\(sources.count))")
                                .padding(.horizontal, VoxtSpacing.sp1)
                            VoxtCard(surface: .elevated, padding: 0) {
                                VStack(spacing: 0) {
                                    ForEach(Array(sources.enumerated()), id: \.element.id) { index, src in
                                        let isPlaying = playingSourceID == src.id && sourcePlayer.isPlaying
                                        let canPlay = model.hasAudio(for: src)
                                        if index > 0 {
                                            Divider().padding(.leading, canPlay ? 58 : VoxtSpacing.sp4)
                                        }
                                        HStack(spacing: VoxtSpacing.sp3) {
                                            if canPlay {
                                                Button {
                                                    VoxtHaptics.lightImpact()
                                                    toggleSourcePlayback(src)
                                                } label: {
                                                    ZStack {
                                                        Circle()
                                                            .fill(isPlaying ? theme.colors.ink.color : theme.colors.control.color)
                                                            .frame(width: 32, height: 32)
                                                        Image(systemName: isPlaying ? "stop.fill" : "play.fill")
                                                            .font(.system(size: 11, weight: .semibold))
                                                            .foregroundStyle(isPlaying ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                                                            .offset(x: isPlaying ? 0 : 1)
                                                    }
                                                }
                                                .buttonStyle(.plain)
                                                .accessibilityLabel(isPlaying ? L("Stop") : L("Play recording"))
                                            }
                                            NavigationLink(value: AppModel.HistoryDeepLinkTarget.recordingFromSummary(entryID: src.id, summaryID: artifact.id)) {
                                                HStack(spacing: VoxtSpacing.sp2) {
                                                    VStack(alignment: .leading, spacing: 3) {
                                                        Text(src.title.isEmpty ? src.result : src.title)
                                                            .font(.system(size: 14.5, weight: .regular))
                                                            .foregroundStyle(theme.colors.textPrimary.color)
                                                            .lineLimit(2)
                                                            .multilineTextAlignment(.leading)
                                                        let meta = HistoryTimeFormat.rowSummary(
                                                            date: src.date,
                                                            seconds: src.seconds,
                                                            language: model.settings.general.language
                                                        )
                                                        Text("\(L("Part %d", index + 1)), \(meta)")
                                                            .voxtText(.caption)
                                                            .foregroundStyle(theme.colors.textSecondary.color)
                                                    }
                                                    Spacer()
                                                    Image(systemName: "chevron.right")
                                                        .font(.system(size: 12, weight: .semibold))
                                                        .foregroundStyle(theme.colors.textMuted.color)
                                                }
                                                .contentShape(Rectangle())
                                            }
                                            .buttonStyle(.plain)
                                        }
                                        .padding(.horizontal, VoxtSpacing.sp4)
                                        .padding(.vertical, 11)
                                    }
                                }
                            }
                        }
                        .id("summary.sources")
                    }
                }
                .padding(.horizontal, VoxtSpacing.sp4)
                .padding(.vertical, VoxtSpacing.sp3)
                .voxtReadableColumn()
            }
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .navigationTitle(L("Summary"))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            if let latest = model.artifact(id: artifact.id) {
                artifact = latest
                refreshSources()
            } else {
                dismiss()
            }
        }
        .onChange(of: artifact.sourceRecordingIDs) { _, _ in
            refreshSources()
        }
        .onDisappear {
            stopSourcePlayback()
        }
        .onChange(of: sourcePlayer.isPlaying) { _, playing in
            if !playing && sourcePlaybackTask == nil {
                playingSourceID = nil
            }
        }
        .confirmationDialog(
            L("Delete this summary?"),
            isPresented: $confirmDeleteArtifact,
            titleVisibility: .visible
        ) {
            Button(L("Delete summary"), role: .destructive) {
                model.deleteArtifacts([artifact.id])
                dismiss()
            }
        } message: {
            if artifact.sourceRecordingIDs.count >= 2 {
                Text(L("This summary covers %d source recordings. Those recordings will be kept.", artifact.sourceRecordingIDs.count))
            } else {
                Text(L("Underlying recordings will be kept."))
            }
        }
        .sheet(isPresented: $showSendSheet) {
            SendToConnectorSheet(model: model, artifact: artifact) { updated in
                artifact = updated
            }
            .voxtThemed()
        }
    }

    private func regenerate(options: AppModel.SummaryRegenerateOptions = AppModel.SummaryRegenerateOptions()) async {
        guard !regenerating else { return }
        regenerating = true
        errorMessage = nil
        defer {
            regenerating = false
            streamingDraft = nil
        }
        do {
            artifact = try await model.regenerateArtifact(artifact, options: options) { draft in
                streamingDraft = draft
            }
        } catch {
            errorMessage = VoxtErrorDisplay.message(for: error)
        }
    }
}

struct HistoryDetail: View {
    @ObservedObject var model: AppModel
    let cameFromSummaryID: UUID?
    @State private var entry: HistoryEntry
    @State private var linkedArtifacts: [HistoryArtifact] = []
    @State private var activeArtifactID: UUID? = nil
    @StateObject private var player = HistoryAudioPlayer()
    @State private var rerunning = false
    @State private var generatingSummary = false
    @State private var showSendSheet = false
    @State private var showSpeechRetryPicker = false
    @State private var showLanguageRetryPicker = false
    @State private var summaryError: String?
    @State private var recordingError: String?
    @State private var exportedAudioURL: URL?
    @State private var audioExportTask: Task<URL?, Never>?
    @State private var audioExportObserverTask: Task<Void, Never>?
    @State private var playbackTask: Task<Void, Never>?
    @State private var exportingDebug = false
    @State private var debugShareItem: DebugShareItem?
    @AppStorage("voxt.diagnostics.anonymizeBeforeShare") private var anonymizeDebug = false
    @Environment(\.locale) private var locale
    @Environment(\.dismiss) private var dismiss
    @Environment(\.pushHistoryRoute) private var pushHistoryRoute

    private struct DebugShareItem: Identifiable {
        let id = UUID()
        let url: URL
    }
    @Environment(\.voxtTheme) private var theme

    init(model: AppModel, entry: HistoryEntry, cameFromSummaryID: UUID? = nil) {
        self.model = model
        self.cameFromSummaryID = cameFromSummaryID
        _entry = State(initialValue: entry)
    }

    private var hasSavedAudio: Bool {
        model.hasAudio(for: entry)
    }

    private var activeArtifact: HistoryArtifact? {
        if let activeArtifactID, let found = linkedArtifacts.first(where: { $0.id == activeArtifactID }) {
            return found
        }
        if let solo = linkedArtifacts.first(where: { $0.sourceRecordingIDs.count == 1 }) {
            return solo
        }
        return linkedArtifacts.first
    }

    private var mergedSentReceipts: [KotoMCPSentReceipt] {
        var byConnector: [String: KotoMCPSentReceipt] = [:]
        let all = (entry.meeting?.sentReceipts ?? []) + linkedArtifacts.flatMap(\.summary.sentReceipts)
        for receipt in all {
            if let existing = byConnector[receipt.connectorID] {
                if receipt.sentAt >= existing.sentAt {
                    byConnector[receipt.connectorID] = receipt
                }
            } else {
                byConnector[receipt.connectorID] = receipt
            }
        }
        return byConnector.values.sorted { $0.sentAt > $1.sentAt }
    }

    private var hasSoloSummary: Bool {
        linkedArtifacts.contains(where: { $0.sourceRecordingIDs.count == 1 })
    }

    private func reloadLinkedArtifacts() {
        linkedArtifacts = model.artifacts(forRecordingID: entry.id, kind: .summary)
        if let currentID = activeArtifactID, !linkedArtifacts.contains(where: { $0.id == currentID }) {
            activeArtifactID = nil
        }
    }

    var body: some View {
        List {
            // Audio player & full transcript always appear FIRST so opening a recording
            // (including from a summary's source list) immediately focuses on the audio & transcript.
            Section {
                if hasSavedAudio {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Button {
                            VoxtHaptics.lightImpact()
                            togglePlayback()
                        } label: {
                            ZStack {
                                Circle()
                                    .fill(theme.colors.ink.color)
                                    .frame(width: 36, height: 36)
                                Image(systemName: player.isPlaying ? "stop.fill" : "play.fill")
                                    .font(.system(size: 12, weight: .semibold))
                                    .foregroundStyle(theme.colors.onInk.color)
                                    .offset(x: player.isPlaying ? 0 : 1)
                            }
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(player.isPlaying ? L("Stop") : L("Play recording"))

                        VStack(alignment: .leading, spacing: 2) {
                            Text(player.isPlaying ? L("Playing recording") : L("Audio recording"))
                                .font(.system(size: 14, weight: .medium))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Text(L("%.1f s", entry.seconds))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }

                        Spacer()

                        if let audioURL = exportedAudioURL {
                            ShareLink(item: audioURL) {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.system(size: 13, weight: .semibold))
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityLabel(L("Share audio"))
                        }
                    }
                    .padding(.vertical, 2)
                }

                if !entry.title.isEmpty {
                    Text(entry.title)
                        .voxtText(.cardTitle)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                }

                let displayedTranscript = entry.result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    ? entry.speech
                    : entry.result
                Text(displayedTranscript)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(nil)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)

                if !mergedSentReceipts.isEmpty {
                    SentReceiptsRow(receipts: mergedSentReceipts)
                }

                HStack(spacing: VoxtSpacing.sp2) {
                    VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                        Clipboard.copy(displayedTranscript)
                    }
                    let sendLabel: String = {
                        let healthy = model.connectedConnectors.filter { !$0.needsReconnect }
                        if healthy.count == 1, let only = healthy.first {
                            return model.localizedConnectorName(only)
                        }
                        return L("Send")
                    }()
                    Button {
                        showSendSheet = true
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "paperplane")
                                .font(.system(size: 12, weight: .semibold))
                            Text(sendLabel)
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .accessibilityIdentifier("history.detail.send")
                    ShareLink(item: displayedTranscript) {
                        HStack(spacing: 6) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 12, weight: .semibold))
                            Text(L("Share"))
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                }
                .padding(.top, VoxtSpacing.sp1)
            }

            // Unified N:M linked summaries section — displays all independent summaries (1 or N)
            // referencing this recording, without duplicating a truncated top chip bar.
            Section {
                ForEach(linkedArtifacts, id: \.id) { art in
                    let isCallerSummary = art.id == cameFromSummaryID
                    let scopeLabel = art.sourceRecordingIDs.count >= 2
                        ? L("From %d recordings", art.sourceRecordingIDs.count)
                        : L("This recording only")
                    let timeLabel = HistoryTimeFormat.rowSummary(
                        date: art.updatedAt,
                        seconds: art.seconds,
                        language: model.settings.general.language
                    )
                    if isCallerSummary {
                        Button {
                            dismiss()
                        } label: {
                            linkedSummaryRow(art: art, subtitle: "\(scopeLabel), \(timeLabel)")
                        }
                        .buttonStyle(.plain)
                    } else {
                        NavigationLink(value: AppModel.HistoryDeepLinkTarget.summary(art.id)) {
                            linkedSummaryRow(art: art, subtitle: "\(scopeLabel), \(timeLabel)")
                        }
                    }
                }

                if !entry.speech.isEmpty || !entry.result.isEmpty {
                    Button {
                        Task { await runSummary(createNew: true, openAfterCreate: true) }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp3) {
                            if generatingSummary {
                                ProgressView()
                                    .controlSize(.small)
                                    .frame(width: 20, height: 20)
                            } else {
                                Image(systemName: "plus")
                                    .font(.system(size: 14, weight: .semibold))
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                    .frame(width: 20, height: 20)
                            }
                            Text(generatingSummary ? L("Generating summary…") : (linkedArtifacts.isEmpty ? L("Generate summary") : L("New summary")))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                        }
                    }
                    .disabled(generatingSummary)
                    .accessibilityIdentifier("history.detail.generateSummary")
                }

                if let summaryError {
                    VoxtNotice(tone: .error, message: summaryError)
                        .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                        .listRowBackground(Color.clear)
                        .listRowSeparator(.hidden)
                }
            } header: {
                VoxtSectionHeader(
                    linkedArtifacts.isEmpty
                        ? L("Linked summaries")
                        : "\(L("Linked summaries")) (\(linkedArtifacts.count))"
                )
                .textCase(nil)
            }

            if hasSavedAudio || !entry.speech.isEmpty {
                Section {
                    if rerunning {
                        HStack(spacing: VoxtSpacing.sp2) {
                            ProgressView()
                                .tint(theme.colors.ink.color)
                                .controlSize(.small)
                            Text(model.retryStatusMessage)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    } else {
                        if hasSavedAudio {
                            Button {
                                showSpeechRetryPicker = true
                            } label: {
                                Label(L("Re-transcribe with another model…"), systemImage: "waveform.badge.magnifyingglass")
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
                        if !entry.speech.isEmpty || !entry.result.isEmpty {
                            Button {
                                showLanguageRetryPicker = true
                            } label: {
                                Label(L("Re-clean with another model…"), systemImage: "sparkles")
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
                        if model.settings.developer.enabled || (model.settings.diagnostics.enabled && model.settings.diagnostics.hasSensitiveCapture) {
                            Button {
                                guard !exportingDebug else { return }
                                exportingDebug = true
                                Task {
                                    defer { exportingDebug = false }
                                    if let url = await model.exportHistoryEntryDebugBundle(entry, anonymize: anonymizeDebug) {
                                        VoxtHaptics.selection()
                                        debugShareItem = DebugShareItem(url: url)
                                    }
                                }
                            } label: {
                                Label(L("Share debug sample (.zip)"), systemImage: "ladybug")
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                            .disabled(exportingDebug)
                            .accessibilityIdentifier("history.detail.shareDebug")
                        }
                    }

                    if let recordingError {
                        VoxtNotice(tone: .error, message: VoxtErrorDisplay.message(for: recordingError))
                            .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                            .listRowBackground(Color.clear)
                            .listRowSeparator(.hidden)
                    }
                } header: {
                    VoxtSectionHeader(L("Recording"))
                        .textCase(nil)
                } footer: {
                    Text(L("One-off retries keep your default models unchanged."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if (model.settings.developer.enabled || (model.settings.diagnostics.enabled && model.settings.diagnostics.hasSensitiveCapture)), let metrics = entry.metrics {
                Section {
                    HistoryPerformanceCard(metrics: metrics)
                } header: {
                    VoxtSectionHeader(L("Performance"))
                        .textCase(nil)
                }
            }

            if let kept = entry.keptMessage {
                Section {
                    VoxtNotice(tone: .warning, message: kept)
                        .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                        .listRowBackground(Color.clear)
                        .listRowSeparator(.hidden)
                } header: {
                    VoxtSectionHeader(L("Kept as recognised"))
                        .textCase(nil)
                }
            }
            if !entry.source.isEmpty {
                Section {
                    Text(entry.source)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                } header: {
                    VoxtSectionHeader(entry.feature == .rewrite ? L("Text to rewrite") : L("Text to translate"))
                        .textCase(nil)
                }
            }
            if !entry.speech.isEmpty {
                Section {
                    Text(entry.speech)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                } header: {
                    VoxtSectionHeader(entry.feature == .rewrite ? L("Instruction") : L("What was recognised"))
                        .textCase(nil)
                }
            }
            Section {
                LabeledContent(L("Feature")) {
                    VoxtBadge(entry.feature.label)
                }
                LabeledContent(L("Date")) {
                    Text(entry.date.formatted(Date.FormatStyle(date: .abbreviated, time: .shortened).locale(locale)))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                LabeledContent(L("Duration")) {
                    Text(L("%.1f s", entry.seconds))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(cameFromSummaryID == nil ? entry.feature.label : L("Recording"))
        .inlineTitle()
        .hideTabBarOnPush()
        .sheet(isPresented: $showSpeechRetryPicker) {
            ActiveSpeechPickerSheet(model: model, title: L("Re-transcribe with…"), onSelect: { selection in
                Task { await rerunAudio(with: selection) }
            })
            .voxtThemed()
        }
        .sheet(isPresented: $showLanguageRetryPicker) {
            ActiveLanguagePickerSheet(model: model, title: L("Re-clean with…"), allowOff: false, onSelect: { selection in
                Task { await rerunText(with: selection) }
            })
            .voxtThemed()
        }
        .onAppear {
            if let latest = model.historyEntry(id: entry.id) {
                entry = latest
            }
            reloadLinkedArtifacts()
            if hasSavedAudio && exportedAudioURL == nil {
                _ = ensureAudioExportTask()
            }
        }
        .sheet(isPresented: $showSendSheet) {
            SendToConnectorSheet(
                model: model,
                entry: entry,
                artifact: activeArtifact,
                onEntryUpdated: { updated in
                    entry = updated
                },
                onArtifactUpdated: { _ in
                    reloadLinkedArtifacts()
                }
            )
            .voxtThemed()
        }
        #if os(iOS)
        .sheet(item: $debugShareItem) { item in
            LibraryShareSheet(url: item.url) {
                debugShareItem = nil
            }
            .ignoresSafeArea()
        }
        #endif
        .onDisappear {
            audioExportTask?.cancel()
            audioExportTask = nil
            audioExportObserverTask?.cancel()
            audioExportObserverTask = nil
            playbackTask?.cancel()
            playbackTask = nil
            player.stop()
        }
    }

    @discardableResult
    private func ensureAudioExportTask() -> Task<URL?, Never>? {
        if let existing = audioExportTask {
            return existing
        }
        guard let audioID = entry.audioID, hasSavedAudio else { return nil }
        let task = HistoryAudioExporter.exportWAVOffMainActor(audioID: audioID, takes: model.takes)
        audioExportTask = task
        audioExportObserverTask?.cancel()
        audioExportObserverTask = Task { @MainActor in
            let url = await task.value
            guard !Task.isCancelled else { return }
            if let url {
                exportedAudioURL = url
            }
            audioExportTask = nil
            audioExportObserverTask = nil
        }
        return task
    }

    private func togglePlayback() {
        if player.isPlaying {
            playbackTask?.cancel()
            playbackTask = nil
            player.stop()
            return
        }
        if let url = exportedAudioURL {
            startPlaying(url: url)
            return
        }
        guard let exportTask = ensureAudioExportTask() else { return }
        playbackTask?.cancel()
        playbackTask = Task { @MainActor in
            let url = await exportTask.value
            guard !Task.isCancelled, let url else { return }
            exportedAudioURL = url
            startPlaying(url: url)
        }
    }

    private func startPlaying(url: URL) {
        do {
            try player.play(url: url)
            recordingError = nil
        } catch {
            recordingError = VoxtErrorDisplay.message(for: error)
        }
    }

    private func rerunAudio(with selection: SpeechModelSelection? = nil) async {
        player.stop()
        rerunning = true
        recordingError = nil
        defer { rerunning = false }
        do {
            entry = try await model.retranscribeHistory(entry, speechOverride: selection)
        } catch {
            recordingError = VoxtErrorDisplay.message(for: error)
        }
    }

    private func rerunText(with selection: LanguageModelSelection? = nil) async {
        rerunning = true
        recordingError = nil
        defer { rerunning = false }
        do {
            entry = try await model.reprocessHistoryText(entry, languageOverride: selection)
        } catch {
            recordingError = VoxtErrorDisplay.message(for: error)
        }
    }

    private func linkedSummaryRow(art: HistoryArtifact, subtitle: String) -> some View {
        HStack(spacing: VoxtSpacing.sp3) {
            Image(systemName: art.sourceRecordingIDs.count >= 2 ? "doc.on.doc" : "doc.text")
                .font(.system(size: 16, weight: .regular))
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(width: 20, height: 20)
            VStack(alignment: .leading, spacing: 2) {
                Text(art.displayTitle)
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(1)
                Text(verbatim: subtitle)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }
            Spacer()
        }
        .contentShape(Rectangle())
    }

    private func runSummary(
        options: AppModel.SummaryRegenerateOptions = AppModel.SummaryRegenerateOptions(),
        createNew: Bool = false,
        openAfterCreate: Bool = false
    ) async {
        generatingSummary = true
        summaryError = nil
        defer {
            generatingSummary = false
        }
        do {
            let saved: HistoryArtifact
            if !createNew, let art = activeArtifact, art.sourceRecordingIDs.count >= 2 {
                saved = try await model.regenerateArtifact(art, options: options)
            } else {
                let targetArtifact: HistoryArtifact? = (!createNew && activeArtifact?.sourceRecordingIDs.count == 1)
                    ? activeArtifact
                    : nil
                saved = try await model.generateMeetingSummary(
                    for: entry,
                    existingArtifact: targetArtifact,
                    options: options
                )
            }
            reloadLinkedArtifacts()
            activeArtifactID = saved.id
            if openAfterCreate {
                pushHistoryRoute(.summary(saved.id))
            }
        } catch {
            summaryError = VoxtErrorDisplay.message(for: error)
        }
    }
}

/// Compact pure-monochrome stage-by-stage timing card shown inside `HistoryDetail`.
private struct HistoryPerformanceCard: View {
    let metrics: HistoryPerformanceMetrics
    @Environment(\.voxtTheme) private var theme

    private var stageSum: Int {
        max(1, (metrics.dspMs ?? 0) + (metrics.asrMs ?? 0) + (metrics.llmMs ?? 0))
    }

    private var peakMs: Int {
        max(metrics.dspMs ?? 0, max(metrics.asrMs ?? 0, metrics.llmMs ?? 0))
    }

    private var resolvedLLMName: String? {
        if let model = metrics.llmModel?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty {
            return model
        }
        if let provider = metrics.llmProvider?.trimmingCharacters(in: .whitespacesAndNewlines), !provider.isEmpty {
            return provider
        }
        return nil
    }

    private var extraChips: [String] {
        var chips: [String] = []
        if metrics.headStart == "hit" {
            chips.append(L("Head start"))
        }
        if let tps = metrics.tokPerSec, tps > 0 {
            chips.append(String(format: "%.1f tok/s", tps))
        }
        if let rtf = metrics.rtf, rtf > 0 {
            chips.append(String(format: "RTF %.2f", rtf))
        }
        if let chunks = metrics.chunks, chunks > 1 {
            chips.append(L("%d chunks", chunks))
        }
        return chips
    }

    private var hasFooterChips: Bool {
        let hasSpeech = !(metrics.speechEngine?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        return hasSpeech || resolvedLLMName != nil || !extraChips.isEmpty
    }

    private static func localizedPathLabel(_ raw: String) -> String {
        switch raw {
        case "keyboard_direct": return L("In-keyboard")
        case "stream": return L("Streaming")
        case "batch": return L("Standard")
        case "rerun", "retry": return L("Retry")
        case "llm_rerun": return L("Re-clean")
        case "use_raw": return L("Raw")
        default: return raw
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(L("Total"))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    Text(HistoryPerformanceFormatter.formatDuration(ms: metrics.totalMs))
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.colors.ink.color)
                        .monospacedDigit()
                }
                Spacer(minLength: 8)
                if let path = metrics.path?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty {
                    Text(Self.localizedPathLabel(path))
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(theme.colors.control.color))
                }
            }

            VStack(spacing: 10) {
                stageRow(label: "DSP", ms: metrics.dspMs, emptyText: L("Off"))
                stageRow(label: "ASR", ms: metrics.asrMs, emptyText: "—")
                stageRow(label: "LLM", ms: metrics.llmMs, emptyText: L("Off"))
            }

            if hasFooterChips {
                Divider()
                    .overlay(theme.colors.divider.color)

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        if let engine = metrics.speechEngine?.trimmingCharacters(in: .whitespacesAndNewlines), !engine.isEmpty {
                            modelChip(prefix: "ASR", name: engine)
                        }
                        if let llm = resolvedLLMName {
                            modelChip(prefix: "LLM", name: llm)
                        }
                        ForEach(extraChips, id: \.self) { chip in
                            Text(chip)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .padding(.horizontal, 9)
                                .padding(.vertical, 4)
                                .background(Capsule().fill(theme.colors.control.color))
                        }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func stageRow(label: String, ms: Int?, emptyText: String) -> some View {
        let value = ms ?? 0
        let ratio = ms != nil ? CGFloat(max(0, value)) / CGFloat(stageSum) : 0
        let isPeak = value > 0 && value == peakMs
        let pctText = ms != nil ? "\(Int((ratio * 100).rounded()))%" : ""
        return HStack(spacing: 10) {
            Text(label)
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(isPeak ? theme.colors.ink.color : theme.colors.textSecondary.color)
                .frame(width: 34, alignment: .leading)
                .lineLimit(1)

            GeometryReader { geo in
                let trackW = max(geo.size.width, 1)
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(theme.colors.control.color)
                    if value > 0 {
                        Capsule()
                            .fill(isPeak ? theme.colors.ink.color : theme.colors.textSecondary.color.opacity(0.45))
                            .frame(width: min(trackW, max(6, trackW * ratio)))
                    }
                }
            }
            .frame(height: 6)

            Text(ms.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? emptyText)
                .font(.system(size: 13, weight: isPeak ? .bold : .medium, design: .monospaced))
                .foregroundStyle(ms == nil ? theme.colors.textMuted.color : (isPeak ? theme.colors.ink.color : theme.colors.textPrimary.color))
                .monospacedDigit()
                .frame(width: 54, alignment: .trailing)
                .lineLimit(1)
                .minimumScaleFactor(0.8)

            Text(pctText)
                .font(.system(size: 11, weight: isPeak ? .semibold : .medium, design: .monospaced))
                .foregroundStyle(isPeak ? theme.colors.textSecondary.color : theme.colors.textMuted.color)
                .monospacedDigit()
                .frame(width: 34, alignment: .trailing)
                .lineLimit(1)
        }
    }

    private func modelChip(prefix: String, name: String) -> some View {
        HStack(spacing: 6) {
            Text(prefix)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(theme.colors.textMuted.color)
            Text(verbatim: name)
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 4)
        .background(Capsule().fill(theme.colors.control.color))
        .overlay(
            Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }
}

/// Detail screen for a failed / unsent recording so users can play back the saved
/// audio, export the WAV, retry with current Speech/LLM models, share a 1-tap debug
/// bundle (.zip), or delete the take.
struct UnsentTakeDetail: View {
    @ObservedObject var model: AppModel
    @State private var take: Take
    @StateObject private var player = HistoryAudioPlayer()
    @State private var exportedAudioURL: URL?
    @State private var audioExportTask: Task<URL?, Never>?
    @State private var audioExportObserverTask: Task<Void, Never>?
    @State private var pendingActionTask: Task<Void, Never>?
    @State private var exportingDebug = false
    @State private var shareItem: ShareFile?
    @AppStorage("voxt.diagnostics.anonymizeBeforeShare") private var anonymizeDebug = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.locale) private var locale
    @Environment(\.voxtTheme) private var theme

    private struct ShareFile: Identifiable {
        let id = UUID()
        let url: URL
    }

    init(model: AppModel, take: Take) {
        self.model = model
        _take = State(initialValue: take)
    }

    private var hasSavedAudio: Bool {
        model.hasAudio(for: take)
    }

    private var isRetrying: Bool {
        model.retryingID == take.id
    }

    private var statusMessage: String {
        switch take.status {
        case .cancelled: return L("Cancelled")
        case .interrupted: return L("Interrupted")
        case .failed: return VoxtErrorDisplay.message(for: take.problem?.message ?? "")
        case .recording, .archived: return ""
        }
    }

    var body: some View {
        List {
            if !isRetrying && !statusMessage.isEmpty {
                Section {
                    HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                        Image(systemName: VoxtNotice.symbolName(for: take.status == .failed ? .error : .warning))
                            .font(.system(size: 15, weight: .semibold))
                            .foregroundStyle(take.status == .failed ? theme.colors.ink.color : theme.colors.warning.color)
                            .padding(.top, 2)
                            .accessibilityHidden(true)
                        Text(statusMessage)
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 2)
                }
            }

            Section {
                if hasSavedAudio {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Button {
                            togglePlayback()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: player.isPlaying ? "stop.fill" : "play.fill")
                                    .font(.system(size: 12, weight: .semibold))
                                Text(player.isPlaying ? L("Stop") : L("Play recording"))
                                    .font(.system(size: 13.5, weight: .semibold))
                            }
                        }
                        .buttonStyle(.voxt(.secondary, size: .compact))

                        Spacer()

                        Text(L("%.1f s", take.seconds))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)

                        Button {
                            shareAudio()
                        } label: {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 13, weight: .semibold))
                        }
                        .buttonStyle(.voxt(.subtle, size: .compact))
                        .accessibilityLabel(L("Share audio"))
                    }
                }

                if isRetrying {
                    HStack(spacing: VoxtSpacing.sp2) {
                        ProgressView()
                            .tint(theme.colors.ink.color)
                            .controlSize(.small)
                        Text(model.retryStatusMessage)
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                } else {
                    Button {
                        Task { await retryNow() }
                    } label: {
                        Label(L("Re-transcribe with current models"), systemImage: "arrow.clockwise")
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                    }
                    .disabled(model.retryingID != nil)
                }

                if model.settings.developer.enabled || (model.settings.diagnostics.enabled && model.settings.diagnostics.hasSensitiveCapture) {
                    Button {
                        guard !exportingDebug else { return }
                        exportingDebug = true
                        Task {
                            defer { exportingDebug = false }
                            if let url = await model.exportUnsentTakeDebugBundle(take, anonymize: anonymizeDebug) {
                                VoxtHaptics.selection()
                                shareItem = ShareFile(url: url)
                            }
                        }
                    } label: {
                        Label(L("Share debug sample (.zip)"), systemImage: "ladybug")
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                    }
                    .disabled(exportingDebug)
                }
            } header: {
                VoxtSectionHeader(L("Recording"))
                    .textCase(nil)
            } footer: {
                Text(L("Uses %@ and %@. Switch models in Settings anytime to re-run this recording.", model.speechDisplayName, model.llmDisplayName))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                LabeledContent(L("Feature")) {
                    VoxtBadge(take.feature.label)
                }
                LabeledContent(L("Date")) {
                    Text(take.date.formatted(Date.FormatStyle(date: .abbreviated, time: .shortened).locale(locale)))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                LabeledContent(L("Duration")) {
                    Text(L("%.1f s", take.seconds))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            Section {
                Button(role: .destructive) {
                    player.stop()
                    model.deleteUnsent([take.id])
                    dismiss()
                } label: {
                    Text(L("Delete"))
                        .foregroundStyle(Color.red.opacity(isRetrying ? 0.36 : 1.0))
                }
                .disabled(isRetrying)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Not sent"))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear {
            if hasSavedAudio && exportedAudioURL == nil {
                _ = ensureAudioExportTask()
            }
        }
        .onDisappear {
            audioExportTask?.cancel()
            audioExportTask = nil
            audioExportObserverTask?.cancel()
            audioExportObserverTask = nil
            pendingActionTask?.cancel()
            pendingActionTask = nil
            player.stop()
        }
        #if os(iOS)
        .sheet(item: $shareItem) { item in
            LibraryShareSheet(url: item.url) {
                shareItem = nil
            }
            .ignoresSafeArea()
        }
        #endif
    }

    @discardableResult
    private func ensureAudioExportTask() -> Task<URL?, Never>? {
        if let existing = audioExportTask {
            return existing
        }
        guard hasSavedAudio else { return nil }
        let task = HistoryAudioExporter.exportWAVOffMainActor(audioID: take.id, takes: model.takes)
        audioExportTask = task
        audioExportObserverTask?.cancel()
        audioExportObserverTask = Task { @MainActor in
            let url = await task.value
            guard !Task.isCancelled else { return }
            if let url {
                exportedAudioURL = url
            }
            audioExportTask = nil
            audioExportObserverTask = nil
        }
        return task
    }

    private func shareAudio() {
        if let url = exportedAudioURL {
            VoxtHaptics.selection()
            shareItem = ShareFile(url: url)
            return
        }
        guard let exportTask = ensureAudioExportTask() else { return }
        pendingActionTask?.cancel()
        pendingActionTask = Task { @MainActor in
            let url = await exportTask.value
            guard !Task.isCancelled, let url else { return }
            exportedAudioURL = url
            VoxtHaptics.selection()
            shareItem = ShareFile(url: url)
        }
    }

    private func togglePlayback() {
        if player.isPlaying {
            pendingActionTask?.cancel()
            pendingActionTask = nil
            player.stop()
            return
        }
        if let url = exportedAudioURL {
            try? player.play(url: url)
            return
        }
        guard let exportTask = ensureAudioExportTask() else { return }
        pendingActionTask?.cancel()
        pendingActionTask = Task { @MainActor in
            let url = await exportTask.value
            guard !Task.isCancelled, let url else { return }
            exportedAudioURL = url
            try? player.play(url: url)
        }
    }

    private func retryNow() async {
        player.stop()
        await model.retry(take)
        if let updated = model.unsent.first(where: { $0.id == take.id }) {
            take = updated
        } else {
            dismiss()
        }
    }
}

/// Exports saved raw PCM recordings to playable/shareable WAV files off `@MainActor`
/// so opening or tapping a 5–15 minute recording in History never freezes the UI.
enum HistoryAudioExporter {
    static func exportWAVOffMainActor(
        audioID: UUID,
        takes: TakeStore
    ) -> Task<URL?, Never> {
        Task.detached(priority: .userInitiated) {
            guard !Task.isCancelled else { return nil }
            return try? takes.exportWAV(audioID)
        }
    }
}

@MainActor
private final class HistoryAudioPlayer: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published private(set) var isPlaying = false
    private var audioPlayer: AVAudioPlayer?

    func play(url: URL) throws {
        stop()
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
        try? session.setActive(true)
        #endif
        let player = try AVAudioPlayer(contentsOf: url)
        player.delegate = self
        player.prepareToPlay()
        guard player.play() else {
            throw CocoaError(.fileReadUnknown)
        }
        audioPlayer = player
        isPlaying = true
    }

    func stop() {
        audioPlayer?.stop()
        audioPlayer = nil
        isPlaying = false
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor [weak self] in
            self?.isPlaying = false
            self?.audioPlayer = nil
        }
    }
}

/// Static human-readable clock timestamps and recording durations (never ticking relative stopwatches).
public enum HistoryTimeFormat {
    public static func timestamp(
        _ date: Date,
        now: Date = Date(),
        calendar: Calendar = .current,
        language: String? = nil
    ) -> String {
        let resolvedLanguage = language ?? UILanguage.current
        let comps = calendar.dateComponents([.year, .month, .day, .hour, .minute], from: date)
        let hhmm = String(format: "%02d:%02d", comps.hour ?? 0, comps.minute ?? 0)
        if calendar.isDate(date, inSameDayAs: now) {
            return hhmm
        }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) {
            return L("Yesterday %@", language: resolvedLanguage, hhmm)
        }
        let nowYear = calendar.component(.year, from: now)
        let month = comps.month ?? 1
        let day = comps.day ?? 1
        if (comps.year ?? nowYear) == nowYear {
            let locale = AppLocalization.locale(for: resolvedLanguage)
            let datePart = Self.monthDayString(date, locale: locale, calendar: calendar)
            return "\(datePart) \(hhmm)"
        }
        return String(format: "%04d/%02d/%02d", comps.year ?? nowYear, month, day)
    }

    private static let monthDayLock = NSLock()
    nonisolated(unsafe) private static var monthDayFormatters: [String: DateFormatter] = [:]

    private static func monthDayString(_ date: Date, locale: Locale, calendar: Calendar) -> String {
        let key = "\(locale.identifier)|\(calendar.identifier)|\(calendar.timeZone.identifier)"
        return monthDayLock.withLock {
            let formatter: DateFormatter
            if let cached = monthDayFormatters[key] {
                formatter = cached
            } else {
                let created = DateFormatter()
                created.calendar = calendar
                created.timeZone = calendar.timeZone
                created.locale = locale
                created.dateFormat = DateFormatter.dateFormat(fromTemplate: "MMMd", options: 0, locale: locale) ?? "MMM d"
                monthDayFormatters[key] = created
                formatter = created
            }
            return formatter.string(from: date)
        }
    }

    private static func legacyLanguageTag(forChinese flag: Bool) -> String {
        if flag { return "zh-Hans" }
        return "en"
    }

    public static func timestamp(
        _ date: Date,
        now: Date = Date(),
        calendar: Calendar = .current,
        chinese: Bool
    ) -> String {
        timestamp(date, now: now, calendar: calendar, language: legacyLanguageTag(forChinese: chinese))
    }

    public static func duration(_ seconds: TimeInterval) -> String {
        let total = max(1, Int(seconds.rounded()))
        if total < 60 {
            return "\(total)s"
        }
        let mins = total / 60
        let secs = total % 60
        return secs == 0 ? "\(mins)m" : "\(mins)m \(secs)s"
    }

    public static func rowSummary(
        date: Date,
        seconds: TimeInterval,
        now: Date = Date(),
        calendar: Calendar = .current,
        language: String? = nil
    ) -> String {
        let resolvedLanguage = language ?? UILanguage.current
        let time = timestamp(date, now: now, calendar: calendar, language: resolvedLanguage)
        guard seconds >= 0.5 else { return time }
        return L("%@, %@", language: resolvedLanguage, time, duration(seconds))
    }

    public static func rowSummary(
        date: Date,
        seconds: TimeInterval,
        now: Date = Date(),
        calendar: Calendar = .current,
        chinese: Bool
    ) -> String {
        rowSummary(date: date, seconds: seconds, now: now, calendar: calendar, language: legacyLanguageTag(forChinese: chinese))
    }
}
