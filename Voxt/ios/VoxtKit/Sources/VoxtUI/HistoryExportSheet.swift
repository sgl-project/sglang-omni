import SwiftUI
import VoxtDesign
import VoxtKit

/// Modal sheet letting the user choose what to export (cleaned text, raw transcript,
/// and/or saved WAV audio) and the text file format (MD, TXT, JSON, CSV) for selected history items.
struct HistoryExportSheet: View {
    @ObservedObject var model: AppModel
    let entries: [HistoryEntry]

    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    @State private var options = HistoryExportOptions()
    @State private var bundle: HistoryExportBundle?
    @State private var exportError: String?
    @State private var isBuildingExport = false
    @State private var exportTask: Task<Void, Never>?

    private var availableAudioCount: Int {
        entries.filter { model.hasAudio(for: $0) }.count
    }

    private var effectiveOptions: HistoryExportOptions {
        var opt = options
        if availableAudioCount == 0 {
            opt.includeAudio = false
        }
        return opt
    }

    private var canExport: Bool {
        effectiveOptions.hasAnyContent && !entries.isEmpty && bundle != nil && !(bundle?.fileURLs.isEmpty ?? true)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle(isOn: $options.includeCleaned) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(L("Cleaned text"))
                                .voxtText(.body)
                            Text(L("Formatted transcript, translation, or rewrite"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }

                    Toggle(isOn: $options.includeRawTranscript) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(L("Raw transcript"))
                                .voxtText(.body)
                            Text(L("Original speech recognition text before cleanup"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }

                    Toggle(isOn: $options.includeAudio) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(L("Audio recordings"))
                                .voxtText(.body)
                            Text(availableAudioCount > 0
                                 ? L("%d of %d selected have saved audio", availableAudioCount, entries.count)
                                 : L("No saved audio in selected items"))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    .disabled(availableAudioCount == 0)
                } header: {
                    VoxtSectionHeader(L("Content"))
                        .textCase(nil)
                }

                if effectiveOptions.includesAnyText {
                    Section {
                        VoxtSegmentedControl(
                            options: HistoryExportFormat.allCases.map {
                                VoxtSegmentOption($0, title: $0.shortLabel)
                            },
                            selection: $options.format,
                            style: .pill
                        )
                    } header: {
                        VoxtSectionHeader(L("File format"))
                            .textCase(nil)
                    } footer: {
                        Text(formatDescription(options.format))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                Section {
                    if let exportError {
                        VoxtNotice(tone: .error, message: exportError)
                            .listRowInsets(EdgeInsets())
                            .listRowBackground(Color.clear)
                    }

                    if isBuildingExport {
                        Button {} label: {
                            HStack(spacing: VoxtSpacing.sp2) {
                                ProgressView().controlSize(.small)
                                Text(L("Preparing export…"))
                            }
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                        .disabled(true)
                        .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                        .listRowBackground(Color.clear)
                    } else if let urls = bundle?.fileURLs, !urls.isEmpty, effectiveOptions.hasAnyContent {
                        ShareLink(items: urls) {
                            Label(exportButtonTitle, systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                        .listRowBackground(Color.clear)
                        .accessibilityIdentifier("history.export.share")
                    } else {
                        Button {} label: {
                            Label(L("Select at least one item to export"), systemImage: "square.and.arrow.up")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))
                        .disabled(true)
                        .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                        .listRowBackground(Color.clear)
                    }
                } footer: {
                    if effectiveOptions.hasAnyContent {
                        Text(summaryText)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Export (%d)", entries.count))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .onAppear {
                if availableAudioCount == 0 {
                    options.includeAudio = false
                }
                rebuildExport()
            }
            .onChange(of: options) { _, _ in
                rebuildExport()
            }
            .onDisappear {
                exportTask?.cancel()
                exportTask = nil
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }

    private var exportButtonTitle: String {
        if let count = bundle?.fileURLs.count, count > 1 {
            return L("Export %d files", count)
        }
        return L("Export")
    }

    private var summaryText: String {
        var parts: [String] = []
        if effectiveOptions.includesAnyText {
            parts.append(".\(effectiveOptions.format.fileExtension)")
        }
        if effectiveOptions.includeAudio, availableAudioCount > 0 {
            parts.append(L("%d WAV audio files", availableAudioCount))
        }
        return parts.joined(separator: " + ")
    }

    private func formatDescription(_ format: HistoryExportFormat) -> String {
        switch format {
        case .markdown: return L("Markdown (.md) — headings and metadata, great for notes.")
        case .plainText: return L("Plain text (.txt) — simple readable text.")
        case .json: return L("JSON (.json) — structured data for scripts and tools.")
        case .csv: return L("CSV (.csv) — spreadsheet table with UTF-8 encoding.")
        }
    }

    private func rebuildExport() {
        exportTask?.cancel()
        exportTask = nil
        let opt = effectiveOptions
        guard opt.hasAnyContent, !entries.isEmpty else {
            isBuildingExport = false
            bundle = nil
            exportError = nil
            return
        }
        isBuildingExport = true
        exportError = nil
        let snapshotEntries = entries
        exportTask = Task { @MainActor in
            do {
                let built = try await model.exportHistoryAsync(snapshotEntries, options: opt)
                guard !Task.isCancelled else { return }
                bundle = built
                exportError = nil
                isBuildingExport = false
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                bundle = nil
                exportError = VoxtErrorDisplay.message(for: error)
                isBuildingExport = false
            }
        }
    }
}
