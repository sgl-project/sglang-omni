import AVFoundation
import SwiftUI
import VoxtDesign
import VoxtKit

/// The finished sessions, newest first, with full-text search and feature filtering.
struct HistoryView: View {
    @ObservedObject var model: AppModel
    @State private var confirmClear = false
    @State private var search = ""
    @State private var filter: Feature?
    @Environment(\.voxtTheme) private var theme

    private var filteredHistory: [HistoryEntry] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return model.history.filter { entry in
            if let filter, entry.feature != filter { return false }
            guard !query.isEmpty else { return true }
            return entry.result.localizedCaseInsensitiveContains(query)
                || entry.title.localizedCaseInsensitiveContains(query)
                || entry.speech.localizedCaseInsensitiveContains(query)
                || entry.source.localizedCaseInsensitiveContains(query)
        }
    }

    private var filteredUnsent: [Take] {
        guard let filter else { return model.unsent }
        return model.unsent.filter { $0.feature == filter }
    }

    var body: some View {
        Group {
            if model.history.isEmpty && model.unsent.isEmpty {
                VoxtEmptyState(symbol: "clock", title: L("Your transcripts appear here."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            } else {
                List {
                    if !filteredUnsent.isEmpty {
                        Section {
                            ForEach(filteredUnsent) { take in
                                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                    HStack {
                                        VoxtBadge(take.feature.label)
                                        Spacer()
                                        Text(HistoryTimeFormat.timestamp(take.date, chinese: showsChinese))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                    }
                                    Text(reason(take))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .lineLimit(3)
                                    HStack {
                                        Text(L("%.1f s", take.seconds))
                                            .voxtText(.caption)
                                            .foregroundStyle(theme.colors.textSecondary.color)
                                        Spacer()
                                        if model.retryingID == take.id {
                                            ProgressView()
                                                .tint(theme.colors.ink.color)
                                        } else {
                                            Button(L("Retry"), systemImage: "arrow.clockwise") { Task { await model.retry(take) } }
                                                .buttonStyle(.voxt(.secondary, size: .compact))
                                                .disabled(model.retryingID != nil)
                                        }
                                    }
                                }
                                .padding(.vertical, VoxtSpacing.sp1)
                                .deleteDisabled(model.retryingID == take.id)
                            }
                            .onDelete { offsets in
                                let current = filteredUnsent
                                let ids = Set(offsets.compactMap { current.indices.contains($0) ? current[$0].id : nil })
                                if !ids.isEmpty { model.deleteUnsent(ids) }
                            }
                        } header: {
                            VoxtSectionHeader(L("Not sent"))
                                .textCase(nil)
                        }
                    }

                    if filteredHistory.isEmpty && !model.history.isEmpty {
                        Section {
                            VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching history."))
                                .listRowBackground(Color.clear)
                        }
                    } else {
                        Section {
                            ForEach(filteredHistory) { entry in
                                NavigationLink {
                                    HistoryDetail(model: model, entry: entry)
                                } label: {
                                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                                        HStack {
                                            VoxtBadge(entry.feature.label)
                                            Spacer()
                                            Text(HistoryTimeFormat.rowSummary(date: entry.date, seconds: entry.seconds, chinese: showsChinese))
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textSecondary.color)
                                        }
                                        Text(entry.title.isEmpty ? entry.result : entry.title)
                                            .voxtText(.body)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .lineLimit(3)
                                    }
                                    .padding(.vertical, VoxtSpacing.sp1)
                                }
                            }
                            .onDelete { offsets in
                                let current = filteredHistory
                                let ids = Set(offsets.compactMap { current.indices.contains($0) ? current[$0].id : nil })
                                if !ids.isEmpty { model.deleteHistory(ids) }
                            }
                        }
                    }
                }
                .voxtGroupedSurface()
                .safeAreaInset(edge: .top, spacing: 0) {
                    if !model.history.isEmpty {
                        filterBar
                            .padding(.horizontal, VoxtSpacing.sp4)
                            .padding(.vertical, VoxtSpacing.sp2)
                            .background(theme.colors.groupedCanvas.color)
                    }
                }
            }
        }
        .searchable(text: $search, prompt: L("Search history"))
        .navigationTitle(L("History"))
        .toolbar {
            if !model.history.isEmpty {
                Button(L("Clear"), role: .destructive) { confirmClear = true }
            }
        }
        .confirmationDialog(L("Delete the whole history?"), isPresented: $confirmClear, titleVisibility: .visible) {
            Button(L("Delete all"), role: .destructive) { model.clearHistory() }
        }
        .onAppear { model.reloadHistory() }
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
    @Environment(\.locale) private var locale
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
                    ShareLink(item: entry.result) { Label(L("Share"), systemImage: "square.and.arrow.up") }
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
                    }

                    if let rerunError {
                        VoxtNotice(tone: .warning, message: rerunError)
                            .listRowInsets(EdgeInsets())
                            .listRowBackground(Color.clear)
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

            if !entry.warning.isEmpty {
                Section {
                    VoxtNotice(tone: .warning, message: entry.warning)
                        .listRowInsets(EdgeInsets())
                        .listRowBackground(Color.clear)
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
                exportedAudioURL = model.exportAudioWAV(for: entry)
            }
        }
        .onDisappear {
            player.stop()
        }
    }

    private func togglePlayback() {
        if player.isPlaying {
            player.stop()
            return
        }
        if exportedAudioURL == nil {
            exportedAudioURL = model.exportAudioWAV(for: entry)
        }
        guard let url = exportedAudioURL else { return }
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
        return "\(time) · \(duration(seconds))"
    }
}
