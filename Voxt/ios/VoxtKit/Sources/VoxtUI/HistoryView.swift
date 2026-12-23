import AVFoundation
import SwiftUI
import VoxtDesign
import VoxtKit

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
    @State private var selectedUnsentIDs: Set<UUID> = []
    @State private var confirmDeleteSelected = false
    @State private var confirmClearStep1 = false
    @State private var confirmClearStep2 = false
    @State private var showExportSheet = false
    @State private var search = ""
    @State private var filter: Feature?
    @State private var batchTask: Task<Void, Never>?
    @State private var batchStatusText: String?
    @State private var feedbackNotice: String?
    @AppStorage("voxt.history.showTimings") private var showTimings = false
    @Environment(\.voxtTheme) private var theme

    private var filteredHistory: [HistoryEntry] {
        model.historyPageEntries
    }

    private var filteredUnsent: [Take] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return model.unsent.filter { take in
            if let filter, take.feature != filter { return false }
            guard !query.isEmpty else { return true }
            return reason(take).localizedCaseInsensitiveContains(query)
                || take.feature.label.localizedCaseInsensitiveContains(query)
        }
    }

    private var selectedEntries: [HistoryEntry] {
        filteredHistory.filter { selectedIDs.contains($0.id) }
    }

    private var selectedUnsentTakes: [Take] {
        filteredUnsent.filter { selectedUnsentIDs.contains($0.id) }
    }

    private var totalSelectedCount: Int {
        selectedEntries.count + selectedUnsentTakes.count
    }

    private var hasAnyItems: Bool {
        model.historyTotalCount > 0 || !model.unsent.isEmpty
    }

    private var totalItemCount: Int {
        model.historyTotalCount + model.unsent.count
    }

    private var selectedAudioCount: Int {
        selectedEntries.filter { model.hasAudio(for: $0) }.count
            + selectedUnsentTakes.filter { model.hasAudio(for: $0) }.count
    }

    private var allFilteredSelected: Bool {
        let totalFiltered = filteredHistory.count + filteredUnsent.count
        return totalFiltered > 0
            && filteredHistory.allSatisfy { selectedIDs.contains($0.id) }
            && filteredUnsent.allSatisfy { selectedUnsentIDs.contains($0.id) }
    }

    private var isBatchRunning: Bool {
        batchTask != nil
    }

    var body: some View {
        Group {
            if model.historyTotalCount == 0 && model.unsent.isEmpty {
                VoxtEmptyState(symbol: "clock", title: L("Your transcripts appear here."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            } else {
                List {
                    if HistoryInsightsVisibility.shouldShow(
                        totalSessions: model.voiceInsights.totalSessions,
                        isSelecting: isSelecting,
                        searchQuery: search,
                        activeFilter: filter
                    ) {
                        Section {
                            VoiceInsightsCard(
                                entries: model.recentHistory,
                                language: model.settings.general.language,
                                insights: model.voiceInsights,
                                compact: true
                            )
                            .listRowInsets(EdgeInsets(top: 4, leading: 0, bottom: 4, trailing: 0))
                            .listRowBackground(Color.clear)
                            .listRowSeparator(.hidden)
                        }
                    }

                    if !filteredUnsent.isEmpty {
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
                                    NavigationLink {
                                        UnsentTakeDetail(model: model, take: take)
                                    } label: {
                                        unsentRowContent(take, showRetry: false)
                                    }
                                    .deleteDisabled(model.retryingID == take.id)
                                    .swipeActions(edge: .leading, allowsFullSwipe: true) {
                                        Button {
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
                        } header: {
                            VoxtSectionHeader(L("Not sent"))
                                .textCase(nil)
                        }
                    }

                    if filteredHistory.isEmpty && model.historyTotalCount > 0 {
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
                                        NavigationLink {
                                            HistoryDetail(model: model, entry: entry)
                                        } label: {
                                            historyRowContent(entry)
                                        }
                                    }
                                }
                                .onAppear {
                                    if model.hasMoreHistory && index >= filteredHistory.count - 5 {
                                        model.loadMoreHistory()
                                    }
                                }
                            }
                            .onDelete { offsets in
                                guard !isSelecting else { return }
                                let current = filteredHistory
                                let ids = Set(offsets.compactMap { current.indices.contains($0) ? current[$0].id : nil })
                                if !ids.isEmpty { model.deleteHistory(ids) }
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
                    if hasAnyItems {
                        filterBar
                            .padding(.horizontal, VoxtSpacing.sp4)
                            .padding(.vertical, VoxtSpacing.sp2)
                            .background(theme.colors.groupedCanvas.color)
                    }
                }
                .safeAreaInset(edge: .bottom, spacing: 0) {
                    if isSelecting {
                        selectionActionBar
                    }
                }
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
                            if allFilteredSelected {
                                selectedIDs.removeAll()
                                selectedUnsentIDs.removeAll()
                            } else {
                                selectedIDs = Set(filteredHistory.map(\.id))
                                selectedUnsentIDs = Set(filteredUnsent.map(\.id))
                            }
                        }
                        .disabled(isBatchRunning)
                    }

                    ToolbarItemGroup(placement: Self.trailingPlacement) {
                        Menu {
                            Button(role: .destructive) {
                                confirmClearStep1 = true
                            } label: {
                                Label(L("Clear all history…"), systemImage: "trash")
                            }
                        } label: {
                            Image(systemName: "ellipsis.circle")
                        }
                        .disabled(isBatchRunning)
                        .accessibilityIdentifier("history.selection.more")

                        Button(L("Done")) {
                            exitSelection()
                        }
                        .fontWeight(.semibold)
                        .disabled(isBatchRunning)
                        .accessibilityIdentifier("history.selection.done")
                    }
                } else {
                    ToolbarItemGroup(placement: Self.trailingPlacement) {
                        Menu {
                            Button {
                                VoxtHaptics.selection()
                                showTimings.toggle()
                            } label: {
                                Label(
                                    L("Show timings"),
                                    systemImage: showTimings ? "checkmark" : "gauge.with.dots.needle.33percent"
                                )
                            }
                        } label: {
                            Image(systemName: "ellipsis.circle")
                        }
                        .accessibilityIdentifier("history.more")

                        Button(L("Select")) {
                            VoxtHaptics.selection()
                            isSelecting = true
                            selectedIDs.removeAll()
                            selectedUnsentIDs.removeAll()
                            feedbackNotice = nil
                        }
                        .accessibilityIdentifier("history.select")
                    }
                }
            }
        }
        .confirmationDialog(
            L("Delete %d selected items?", totalSelectedCount),
            isPresented: $confirmDeleteSelected,
            titleVisibility: .visible
        ) {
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
        .confirmationDialog(
            L("Delete the whole history?"),
            isPresented: $confirmClearStep1,
            titleVisibility: .visible
        ) {
            Button(L("Continue…"), role: .destructive) {
                confirmClearStep2 = true
            }
        } message: {
            Text(L("This will remove all %d transcripts and saved recordings. Lifetime voice milestones are kept.", totalItemCount))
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
        }
        .onAppear {
            model.ingestPendingKeyboardHistory(rescueInterrupted: true)
            model.queryHistory(feature: filter, search: search)
            model.reloadHistory()
        }
        .onChange(of: search) { _, newValue in
            model.queryHistory(feature: filter, search: newValue)
        }
        .onChange(of: filter) { _, newValue in
            model.queryHistory(feature: newValue, search: search)
        }
        .onDisappear {
            batchTask?.cancel()
            batchTask = nil
        }
        .onChange(of: totalItemCount) { _, newCount in
            if newCount == 0 && isSelecting {
                exitSelection()
            }
        }
    }

    private func unsentRowContent(_ take: Take, showRetry: Bool) -> some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(spacing: 6) {
                VoxtBadge(take.feature.label)
                if model.hasAudio(for: take) {
                    Image(systemName: "waveform")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
                Spacer()
                Text(HistoryTimeFormat.rowSummary(date: take.date, seconds: take.seconds, chinese: showsChinese))
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Text(reason(take))
                .voxtText(.body)
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(3)
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
            if showRetry {
                HStack {
                    Spacer()
                    if model.retryingID == take.id {
                        ProgressView()
                            .tint(theme.colors.ink.color)
                    } else {
                        Button {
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
        }
        .padding(.vertical, VoxtSpacing.sp1)
    }

    private func historyRowContent(_ entry: HistoryEntry) -> some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
            HStack(spacing: 6) {
                VoxtBadge(entry.feature.label)
                if model.hasAudio(for: entry) {
                    Image(systemName: "waveform")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
                Spacer()
                Text(HistoryTimeFormat.rowSummary(date: entry.date, seconds: entry.seconds, chinese: showsChinese))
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
                Text(HistoryPerformanceFormatter.inlinePill(for: metrics, chinese: showsChinese))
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
            Divider()

            VStack(spacing: 8) {
                if let batchStatusText {
                    HStack(spacing: 8) {
                        ProgressView()
                            .tint(theme.colors.ink.color)
                            .controlSize(.small)
                        Text(batchStatusText)
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineLimit(1)
                        Spacer()
                        Button(L("Cancel")) {
                            batchTask?.cancel()
                            batchTask = nil
                            self.batchStatusText = nil
                        }
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 8)
                } else if let feedbackNotice {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(theme.colors.ink.color)
                        Text(feedbackNotice)
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                            .minimumScaleFactor(0.85)
                        Spacer()
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 8)
                }

                HStack(spacing: 2) {
                    batchActionButton(
                        symbol: "doc.on.doc",
                        title: L("Copy"),
                        disabled: selectedEntries.isEmpty || isBatchRunning
                    ) {
                        copySelected()
                    }
                    .accessibilityIdentifier("history.batch.copy")

                    batchActionButton(
                        symbol: "square.and.arrow.up",
                        title: L("Export"),
                        disabled: selectedEntries.isEmpty || isBatchRunning
                    ) {
                        showExportSheet = true
                    }
                    .accessibilityIdentifier("history.batch.export")

                    batchActionButton(
                        symbol: "waveform.badge.magnifyingglass",
                        title: L("Re-transcribe"),
                        disabled: selectedAudioCount == 0 || isBatchRunning
                    ) {
                        startBatchRetranscribe()
                    }
                    .accessibilityIdentifier("history.batch.retranscribe")

                    batchActionButton(
                        symbol: "sparkles",
                        title: L("Re-process"),
                        disabled: selectedEntries.isEmpty || isBatchRunning
                    ) {
                        startBatchReprocess()
                    }
                    .accessibilityIdentifier("history.batch.reprocess")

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
                .padding(.horizontal, 6)
                .padding(.top, (batchStatusText == nil && feedbackNotice == nil) ? 8 : 2)
                .padding(.bottom, 8)
            }
            .voxtReadableColumn()
        }
        .background(theme.colors.elevatedCard.color.opacity(0.96))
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
                disabled
                    ? theme.colors.textMuted.color.opacity(0.45)
                    : (destructive ? Color.red : theme.colors.textPrimary.color)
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
        feedbackNotice = nil
        if selectedIDs.contains(id) {
            selectedIDs.remove(id)
        } else {
            selectedIDs.insert(id)
        }
    }

    private func toggleUnsentSelection(_ id: UUID) {
        VoxtHaptics.selection()
        feedbackNotice = nil
        if selectedUnsentIDs.contains(id) {
            selectedUnsentIDs.remove(id)
        } else {
            selectedUnsentIDs.insert(id)
        }
    }

    private func exitSelection() {
        batchTask?.cancel()
        batchTask = nil
        batchStatusText = nil
        feedbackNotice = nil
        isSelecting = false
        selectedIDs.removeAll()
        selectedUnsentIDs.removeAll()
    }

    private func copySelected() {
        let text = HistoryExporter.combinedCopyText(entries: selectedEntries)
        guard !text.isEmpty else { return }
        Clipboard.copy(text)
        VoxtHaptics.success()
        feedbackNotice = L("Copied %d items", selectedEntries.count)
    }

    private func startBatchRetranscribe() {
        let entryTargets = selectedEntries
        let unsentTargets = selectedUnsentTakes
        guard !entryTargets.isEmpty || !unsentTargets.isEmpty else { return }
        feedbackNotice = nil
        batchTask = Task {
            let summary = await model.batchRetranscribeSelection(
                entries: entryTargets,
                unsentTakes: unsentTargets
            ) { current, total in
                batchStatusText = L("Re-transcribing %d/%d…", current, total)
            }
            let remainingUnsentIDs = Set(model.unsent.map(\.id))
            selectedUnsentIDs.formIntersection(remainingUnsentIDs)
            batchStatusText = nil
            batchTask = nil
            feedbackNotice = formatBatchSummary(summary)
            if summary.succeeded > 0 { VoxtHaptics.success() }
        }
    }

    private func startBatchReprocess() {
        let targets = selectedEntries
        guard !targets.isEmpty else { return }
        feedbackNotice = nil
        batchTask = Task {
            let summary = await model.batchReprocessHistoryText(targets) { current, total in
                batchStatusText = L("Re-processing %d/%d…", current, total)
            }
            batchStatusText = nil
            batchTask = nil
            feedbackNotice = formatBatchSummary(summary)
            if summary.succeeded > 0 { VoxtHaptics.success() }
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

    private func formatBatchSummary(_ result: AppModel.BatchHistoryResult) -> String {
        if result.failed > 0, let err = result.firstError {
            return L("Updated %d, failed %d: %@", result.succeeded, result.failed, err)
        }
        if result.skipped > 0 {
            return L("Updated %d (%d skipped without audio)", result.succeeded, result.skipped)
        }
        return L("Updated %d items", result.succeeded)
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                filterPill(title: L("All"), selected: filter == nil) { filter = nil }
                ForEach(Feature.allCases) { item in
                    filterPill(title: item.label, selected: filter == item) { filter = item }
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

struct HistoryDetail: View {
    @ObservedObject var model: AppModel
    @State private var entry: HistoryEntry
    @StateObject private var player = HistoryAudioPlayer()
    @State private var rerunning = false
    @State private var rerunError: String?
    @State private var exportedAudioURL: URL?
    @State private var audioExportTask: Task<URL?, Never>?
    @State private var audioExportObserverTask: Task<Void, Never>?
    @State private var playbackTask: Task<Void, Never>?
    @State private var exportingDebug = false
    @State private var debugShareItem: DebugShareItem?
    @AppStorage("voxt.diagnostics.anonymizeBeforeShare") private var anonymizeDebug = false
    @Environment(\.locale) private var locale

    private struct DebugShareItem: Identifiable {
        let id = UUID()
        let url: URL
    }
    @Environment(\.voxtTheme) private var theme

    init(model: AppModel, entry: HistoryEntry) {
        self.model = model
        _entry = State(initialValue: entry)
    }

    private var hasSavedAudio: Bool {
        model.hasAudio(for: entry)
    }

    var body: some View {
        List {
            Section {
                if !entry.title.isEmpty {
                    Text(entry.title)
                        .voxtText(.cardTitle)
                        .foregroundStyle(theme.colors.textPrimary.color)
                }
                Text(entry.result)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .textSelection(.enabled)
                HStack(spacing: VoxtSpacing.sp2) {
                    VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                        Clipboard.copy(entry.result)
                    }
                    ShareLink(item: entry.result) {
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

            if hasSavedAudio || !entry.speech.isEmpty {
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

                            Text(L("%.1f s", entry.seconds))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)

                            if let audioURL = exportedAudioURL {
                                ShareLink(item: audioURL) {
                                    Image(systemName: "square.and.arrow.up")
                                        .font(.system(size: 13, weight: .semibold))
                                }
                                .buttonStyle(.voxt(.subtle, size: .compact))
                                .accessibilityLabel(L("Share audio"))
                            }
                        }
                    }

                    if rerunning {
                        HStack(spacing: VoxtSpacing.sp2) {
                            ProgressView()
                                .tint(theme.colors.ink.color)
                                .controlSize(.small)
                            Text(L("Processing with current models…"))
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    } else {
                        if hasSavedAudio {
                            Button {
                                Task { await rerunAudio() }
                            } label: {
                                Label(L("Re-transcribe with current models"), systemImage: "waveform.badge.magnifyingglass")
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
                        if !entry.speech.isEmpty || !entry.result.isEmpty {
                            Button {
                                Task { await rerunText() }
                            } label: {
                                Label(L("Re-process text with current LLM"), systemImage: "sparkles")
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                            }
                        }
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

                    if let rerunError {
                        VoxtNotice(tone: .warning, message: rerunError)
                            .listRowInsets(EdgeInsets(top: 4, leading: 2, bottom: 4, trailing: 2))
                            .listRowBackground(Color.clear)
                            .listRowSeparator(.hidden)
                    }
                } header: {
                    VoxtSectionHeader(L("Recording & re-run"))
                        .textCase(nil)
                } footer: {
                    Text(L("Uses %@ and %@. Switch models in Settings anytime to re-run this recording.", model.speechDisplayName, model.llmDisplayName))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if let metrics = entry.metrics {
                Section {
                    HistoryPerformanceCard(metrics: metrics)
                } header: {
                    VoxtSectionHeader(L("Performance"))
                        .textCase(nil)
                }
            }

            if !entry.warning.isEmpty {
                Section {
                    VoxtNotice(tone: .warning, message: entry.warning)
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
        .navigationTitle(entry.feature.label)
        .inlineTitle()
        .onAppear {
            if hasSavedAudio && exportedAudioURL == nil {
                _ = ensureAudioExportTask()
            }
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
            rerunError = nil
        } catch {
            rerunError = error.localizedDescription
        }
    }

    private func rerunAudio() async {
        player.stop()
        rerunning = true
        rerunError = nil
        defer { rerunning = false }
        do {
            entry = try await model.retranscribeHistory(entry)
        } catch {
            rerunError = error.localizedDescription
        }
    }

    private func rerunText() async {
        rerunning = true
        rerunError = nil
        defer { rerunning = false }
        do {
            entry = try await model.reprocessHistoryText(entry)
        } catch {
            rerunError = error.localizedDescription
        }
    }
}

/// Compact monochrome stage-by-stage timing card shown inside `HistoryDetail`.
private struct HistoryPerformanceCard: View {
    let metrics: HistoryPerformanceMetrics
    @Environment(\.voxtTheme) private var theme

    private var dspRatio: CGFloat {
        let sum = max(1, (metrics.dspMs ?? 0) + (metrics.asrMs ?? 0) + (metrics.llmMs ?? 0))
        return CGFloat(metrics.dspMs ?? 0) / CGFloat(sum)
    }

    private var asrRatio: CGFloat {
        let sum = max(1, (metrics.dspMs ?? 0) + (metrics.asrMs ?? 0) + (metrics.llmMs ?? 0))
        return CGFloat(metrics.asrMs ?? 0) / CGFloat(sum)
    }

    private var llmRatio: CGFloat {
        let sum = max(1, (metrics.dspMs ?? 0) + (metrics.asrMs ?? 0) + (metrics.llmMs ?? 0))
        return CGFloat(metrics.llmMs ?? 0) / CGFloat(sum)
    }

    private var detailChips: [String] {
        var chips: [String] = []
        if let engine = metrics.speechEngine, !engine.isEmpty {
            chips.append(engine)
        }
        if let path = metrics.path, !path.isEmpty {
            chips.append(path)
        }
        if metrics.headStart == "hit" {
            chips.append("HeadStart")
        }
        if let tps = metrics.tokPerSec, tps > 0 {
            chips.append(String(format: "%.1f tok/s", tps))
        }
        if let rtf = metrics.rtf, rtf > 0 {
            chips.append(String(format: "RTF %.2f", rtf))
        }
        if let chunks = metrics.chunks, chunks > 1 {
            chips.append("\(chunks) chunks")
        }
        return chips
    }

    var body: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            // 3-segment monochrome proportional bar (DSP / ASR / LLM).
            GeometryReader { geo in
                let totalW = max(geo.size.width, 1)
                HStack(spacing: 2) {
                    if dspRatio > 0.01 {
                        Capsule()
                            .fill(theme.colors.textMuted.color.opacity(0.45))
                            .frame(width: max(4, totalW * dspRatio - 2))
                    }
                    if asrRatio > 0.01 {
                        Capsule()
                            .fill(theme.colors.ink.color)
                            .frame(width: max(4, totalW * asrRatio - 2))
                    }
                    if llmRatio > 0.01 {
                        Capsule()
                            .fill(theme.colors.textSecondary.color.opacity(0.65))
                            .frame(maxWidth: .infinity)
                    }
                }
            }
            .frame(height: 6)

            // 4-tile timing breakdown grid.
            LazyVGrid(
                columns: [
                    GridItem(.flexible(), spacing: 8),
                    GridItem(.flexible(), spacing: 8),
                    GridItem(.flexible(), spacing: 8),
                    GridItem(.flexible(), spacing: 8),
                ],
                spacing: 8
            ) {
                tile(label: "DSP", value: metrics.dspMs.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "—")
                tile(label: "ASR", value: metrics.asrMs.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "—")
                tile(label: "LLM", value: metrics.llmMs.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "—")
                tile(label: L("Total"), value: HistoryPerformanceFormatter.formatDuration(ms: metrics.totalMs), emphasized: true)
            }

            if !detailChips.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(detailChips, id: \.self) { chip in
                            Text(chip)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 3)
                                .background(Capsule().fill(theme.colors.control.color))
                        }
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }

    private func tile(label: String, value: String, emphasized: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(theme.colors.textMuted.color)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 13.5, weight: emphasized ? .bold : .semibold, design: .monospaced))
                .foregroundStyle(emphasized ? theme.colors.ink.color : theme.colors.textPrimary.color)
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(theme.colors.control.color)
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
        case .failed: return take.problem?.message ?? ""
        case .recording, .archived: return ""
        }
    }

    var body: some View {
        List {
            if !statusMessage.isEmpty {
                Section {
                    Text(statusMessage)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .textSelection(.enabled)
                } header: {
                    VoxtSectionHeader(L("Not sent"))
                        .textCase(nil)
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
                        Text(L("Processing with current models…"))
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
            } header: {
                VoxtSectionHeader(L("Recording & re-run"))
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
                }
                .disabled(isRetrying)
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Not sent"))
        .inlineTitle()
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
        chinese: Bool
    ) -> String {
        let comps = calendar.dateComponents([.year, .month, .day, .hour, .minute], from: date)
        let hhmm = String(format: "%02d:%02d", comps.hour ?? 0, comps.minute ?? 0)
        if calendar.isDate(date, inSameDayAs: now) {
            return hhmm
        }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) {
            return chinese ? "昨天 \(hhmm)" : "Yesterday \(hhmm)"
        }
        let nowYear = calendar.component(.year, from: now)
        let month = comps.month ?? 1
        let day = comps.day ?? 1
        if (comps.year ?? nowYear) == nowYear {
            if chinese {
                return "\(month)月\(day)日 \(hhmm)"
            }
            let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            let label = months[max(0, min(11, month - 1))]
            return "\(label) \(day), \(hhmm)"
        }
        return String(format: "%04d/%02d/%02d", comps.year ?? nowYear, month, day)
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
        chinese: Bool
    ) -> String {
        let time = timestamp(date, now: now, calendar: calendar, chinese: chinese)
        guard seconds >= 0.5 else { return time }
        return chinese ? "\(time)，\(duration(seconds))" : "\(time), \(duration(seconds))"
    }
}
