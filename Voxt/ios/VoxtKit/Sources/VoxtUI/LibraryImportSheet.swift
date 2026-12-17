import SwiftUI
import UniformTypeIdentifiers
import VoxtDesign
import VoxtKit

#if os(iOS)
import UIKit
#endif

extension UTType {
    /// A Voxt library file (`.voxtlibrary`), declared in `Voxt-Info.plist`.
    static let voxtLibrary = UTType(importedAs: "io.github.sgl-project.voxt.library")
}

/// Visual confirmation sheet shown whenever a `.voxtlibrary` file is opened via AirDrop,
/// Files, Settings, or Onboarding. Clearly summarizes what will change before applying.
struct LibraryImportSheet: View {
    @ObservedObject var model: AppModel
    let library: Library
    let filename: String?
    @Environment(\.voxtTheme) private var theme

    private var preview: AppModel.LibraryPreview {
        model.libraryPreview(for: library)
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                    headerCard
                    detailsCard
                    if preview.totalKeysInFile > 0 {
                        keysCard
                    }
                    if preview.protectedEndpointCount > 0 {
                        VoxtNotice(
                            tone: .neutral,
                            message: L("Your existing custom endpoint for a saved API key stays protected and will not be overwritten.")
                        )
                    }
                }
                .padding(.horizontal, VoxtSpacing.sp4)
                .padding(.vertical, VoxtSpacing.sp4)
            }
            .background(theme.colors.groupedCanvas.color)
            .navigationTitle(L("Import settings"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) {
                        model.cancelLibrary()
                    }
                    .accessibilityIdentifier("library.cancel")
                }
            }
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: VoxtSpacing.sp2) {
                    Button {
                        model.confirmLibrary()
                    } label: {
                        Text(L("Import settings"))
                    }
                    .buttonStyle(.voxt(.primary, size: .large, fullWidth: true))
                    .accessibilityIdentifier("library.confirm")
                }
                .padding(.horizontal, VoxtSpacing.sp4)
                .padding(.top, VoxtSpacing.sp3)
                .padding(.bottom, VoxtSpacing.sp3)
                .background(theme.colors.groupedCanvas.color)
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }

    private var headerCard: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            HStack(spacing: VoxtSpacing.sp3) {
                ZStack {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(theme.colors.control.color)
                        .frame(width: 44, height: 44)
                    Image(systemName: "arrow.down.doc")
                        .font(.system(size: 20, weight: .medium))
                        .foregroundStyle(theme.colors.ink.color)
                }
                VStack(alignment: .leading, spacing: 3) {
                    Text(L("Import these settings?"))
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    if let filename, !filename.isEmpty {
                        Text(filename)
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    } else {
                        Text(L("Languages, prompts, dictionary and snippets will merge in; your history stays."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                Spacer(minLength: 0)
            }
        }
    }

    private var detailsCard: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                if let llm = preview.languageModelName {
                    previewRow(
                        icon: "sparkles",
                        title: L("Language model"),
                        value: llm,
                        detail: preview.languageModelDetail
                    )
                } else if let skipped = preview.languageModelSkippedNote {
                    previewRow(
                        icon: "sparkles",
                        title: L("Language model"),
                        value: L("Kept current"),
                        detail: skipped
                    )
                }

                Divider().overlay(theme.colors.border.color)

                if let speech = preview.speechName {
                    previewRow(
                        icon: "waveform",
                        title: L("Speech recognition"),
                        value: speech,
                        detail: preview.speechDetail
                    )
                } else if let skipped = preview.speechSkippedNote {
                    previewRow(
                        icon: "waveform",
                        title: L("Speech recognition"),
                        value: L("Kept current"),
                        detail: skipped
                    )
                }

                Divider().overlay(theme.colors.border.color)

                previewRow(
                    icon: "character.book.closed",
                    title: L("Dictionary & snippets"),
                    value: [
                        preview.termCount == 1 ? L("1 term") : L("%d terms", preview.termCount),
                        preview.snippetCount == 1 ? L("1 snippet") : L("%d snippets", preview.snippetCount),
                    ].joined(separator: showsChinese ? "，" : ", "),
                    detail: L("Merged with existing items; nothing on this iPhone is erased.")
                )
            }
        }
    }

    private var keysCard: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                Image(systemName: "key.fill")
                    .font(.system(size: 16, weight: .medium))
                    .foregroundStyle(theme.colors.ink.color)
                    .padding(.top, 2)
                VStack(alignment: .leading, spacing: 3) {
                    Text(
                        preview.newKeysCount > 0
                            ? L("%d new API key(s) ready to save", preview.newKeysCount)
                            : L("API keys already saved on this iPhone")
                    )
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    Text(
                        model.iCloudSyncEnabled
                            ? L("New keys save end-to-end encrypted in iCloud Keychain. Existing keys stay untouched.")
                            : L("New keys save in this iPhone's Keychain. Existing keys stay untouched.")
                    )
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
            }
        }
    }

    private func previewRow(icon: String, title: String, value: String, detail: String?) -> some View {
        HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
            Image(systemName: icon)
                .font(.system(size: 15, weight: .medium))
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(width: 20)
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text(title)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                    Spacer()
                    Text(value)
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .multilineTextAlignment(.trailing)
                }
                if let detail, !detail.isEmpty {
                    Text(detail)
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}

#if os(iOS)
/// Wraps `UIActivityViewController` for 1-tap Export & AirDrop sharing of a `.voxtlibrary` file,
/// automatically cleaning up the temporary export when the share sheet closes.
struct LibraryShareSheet: UIViewControllerRepresentable {
    let url: URL
    let onComplete: () -> Void

    func makeUIViewController(context: Context) -> UIActivityViewController {
        let controller = UIActivityViewController(activityItems: [url], applicationActivities: nil)
        controller.completionWithItemsHandler = { _, _, _, _ in
            onComplete()
        }
        return controller
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
#endif
