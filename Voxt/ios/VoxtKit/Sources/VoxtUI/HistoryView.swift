import SwiftUI
import VoxtKit

/// The finished sessions, newest first.
struct HistoryView: View {
    @ObservedObject var model: AppModel
    @State private var confirmClear = false

    var body: some View {
        List {
            if !model.unsent.isEmpty {
                Section(L("Not sent")) {
                    ForEach(model.unsent) { take in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack {
                                Label(take.feature.label, systemImage: take.feature.symbol)
                                Spacer()
                                Text(take.date, style: .relative)
                            }
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            Text(reason(take)).lineLimit(3)
                            HStack {
                                Text(L("%.1f s", take.seconds)).font(.caption).foregroundStyle(.secondary)
                                Spacer()
                                if model.retryingID == take.id {
                                    ProgressView()
                                } else {
                                    Button(L("Retry"), systemImage: "arrow.clockwise") { Task { await model.retry(take) } }
                                        .buttonStyle(.borderless)
                                        .disabled(model.retryingID != nil)
                                }
                            }
                        }
                        .deleteDisabled(model.retryingID == take.id)
                    }
                    .onDelete { offsets in
                        // Background keyboard dictations/retries can mutate `unsent` while swipe-to-delete finishes.
                        let ids = Set(offsets.compactMap { model.unsent.indices.contains($0) ? model.unsent[$0].id : nil })
                        if !ids.isEmpty { model.deleteUnsent(ids) }
                    }
                }
            }
            if model.history.isEmpty && model.unsent.isEmpty {
                Text(L("Your transcripts appear here."))
                    .foregroundStyle(.secondary)
            }
            ForEach(model.history) { entry in
                NavigationLink {
                    HistoryDetail(entry: entry)
                } label: {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Label(entry.feature.label, systemImage: entry.feature.symbol)
                            Spacer()
                            Text(entry.date, style: .relative)
                        }
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        Text(entry.title.isEmpty ? entry.result : entry.title)
                            .lineLimit(3)
                        if let skip = entry.cleanupSkip {
                            Text(skip.message).font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
            }
            .onDelete { offsets in
                // Background keyboard dictations can prepend to `history` while swipe-to-delete finishes.
                let ids = Set(offsets.compactMap { model.history.indices.contains($0) ? model.history[$0].id : nil })
                if !ids.isEmpty { model.deleteHistory(ids) }
            }
        }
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

    private func reason(_ take: Take) -> String {
        switch take.status {
        case .cancelled: return L("Cancelled")
        case .interrupted: return L("Interrupted")
        case .failed: return take.problem?.message ?? ""
        case .recording: return ""
        }
    }
}

struct HistoryDetail: View {
    var entry: HistoryEntry
    @Environment(\.locale) private var locale

    var body: some View {
        List {
            Section {
                if !entry.title.isEmpty {
                    Text(entry.title).font(.headline)
                }
                Text(entry.result).textSelection(.enabled)
                HStack {
                    Button(L("Copy"), systemImage: "doc.on.doc") { Clipboard.copy(entry.result) }
                    ShareLink(item: entry.result) { Label(L("Share"), systemImage: "square.and.arrow.up") }
                }
                .buttonStyle(.borderless)
            }
            if let skip = entry.cleanupSkip {
                Section { Text(skip.message).font(.callout) }
            } else if !entry.warning.isEmpty {
                Section(L("Kept as recognised")) { Text(entry.warning).font(.callout) }
            }
            if !entry.source.isEmpty {
                Section(entry.feature == .rewrite ? L("Text to rewrite") : L("Text to translate")) {
                    Text(entry.source).textSelection(.enabled)
                }
            }
            if !entry.speech.isEmpty {
                Section(entry.feature == .rewrite ? L("Instruction") : L("What was recognised")) {
                    Text(entry.speech).textSelection(.enabled)
                }
            }
            Section {
                LabeledContent(L("Feature"), value: entry.feature.label)
                LabeledContent(L("Date"), value: entry.date.formatted(Date.FormatStyle(date: .abbreviated, time: .shortened).locale(locale)))
                LabeledContent(L("Duration"), value: L("%.1f s", entry.seconds))
            }
        }
        .navigationTitle(entry.feature.label)
        .inlineTitle()
    }
}
