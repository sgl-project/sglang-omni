import Foundation
import SwiftUI
import VoxtDesign

/// A single bundled open-source dependency or embedded component notice.
public struct OpenSourceLicense: Identifiable, Codable, Hashable, Sendable {
    public let id: String
    public let name: String
    public let author: String
    public let url: String
    public let licenseName: String
    public let licenseText: String

    public init(
        id: String,
        name: String,
        author: String,
        url: String,
        licenseName: String,
        licenseText: String
    ) {
        self.id = id
        self.name = name
        self.author = author
        self.url = url
        self.licenseName = licenseName
        self.licenseText = licenseText
    }

    public var repositoryURL: URL? {
        URL(string: url)
    }

    /// Compact host/path label without scheme for scannable list rows.
    public var displayURL: String {
        url
            .replacingOccurrences(of: "https://", with: "")
            .replacingOccurrences(of: "http://", with: "")
    }
}

/// Loads and filters the build-time generated `licenses.json` embedded in `VoxtUI`.
public enum OpenSourceLicensesStore {
    public static func load() -> [OpenSourceLicense] {
        load(bundle: .module)
    }

    public static func load(bundle: Bundle) -> [OpenSourceLicense] {
        guard let url = bundle.url(forResource: "licenses", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let decoded = try? JSONDecoder().decode([OpenSourceLicense].self, from: data)
        else {
            return []
        }
        return decoded
    }

    public static func filter(_ licenses: [OpenSourceLicense], query: String) -> [OpenSourceLicense] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return licenses }
        return licenses.filter { item in
            item.name.localizedCaseInsensitiveContains(trimmed)
                || item.author.localizedCaseInsensitiveContains(trimmed)
                || item.licenseName.localizedCaseInsensitiveContains(trimmed)
                || item.url.localizedCaseInsensitiveContains(trimmed)
        }
    }
}

/// Monochrome list of open-source acknowledgements backed by bundled `licenses.json`.
struct OpenSourceLicensesView: View {
    private let licenses: [OpenSourceLicense]
    @State private var search = ""
    @Environment(\.voxtTheme) private var theme

    init(licenses: [OpenSourceLicense] = OpenSourceLicensesStore.load()) {
        self.licenses = licenses
    }

    private var filtered: [OpenSourceLicense] {
        OpenSourceLicensesStore.filter(licenses, query: search)
    }

    var body: some View {
        List {
            if filtered.isEmpty {
                Section {
                    VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching licenses."))
                        .listRowBackground(Color.clear)
                }
            } else {
                Section {
                    ForEach(filtered) { item in
                        NavigationLink {
                            OpenSourceLicenseDetailView(license: item)
                        } label: {
                            OpenSourceLicenseRow(license: item)
                        }
                        .accessibilityIdentifier("licenses.row.\(item.id)")
                    }
                } header: {
                    VoxtSectionHeader(L("Open source libraries"), trailing: "\(filtered.count)")
                        .textCase(nil)
                }
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search licenses"))
        .navigationTitle(L("Open source licenses"))
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
    }
}

private struct OpenSourceLicenseRow: View {
    let license: OpenSourceLicense
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
            HStack(alignment: .firstTextBaseline, spacing: VoxtSpacing.sp2) {
                Text(license.name)
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: VoxtSpacing.sp2)
                VoxtBadge(license.licenseName)
            }

            if !license.author.isEmpty {
                Text(license.author)
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }

            if !license.displayURL.isEmpty {
                Text(license.displayURL)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textMuted.color)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        }
        .padding(.vertical, 2)
    }
}

/// Offline detail view showing library metadata, clickable repository link, and full embedded license text.
struct OpenSourceLicenseDetailView: View {
    let license: OpenSourceLicense
    @State private var copied = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp4) {
                VoxtCard(surface: .elevated) {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                            Text(license.name)
                                .voxtText(.cardTitle)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .fixedSize(horizontal: false, vertical: true)

                            if !license.author.isEmpty {
                                Text(license.author)
                                    .voxtText(.callout)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }

                        VoxtBadge(license.licenseName)

                        if let url = license.repositoryURL {
                            Divider()
                                .overlay(theme.colors.divider.color)

                            Link(destination: url) {
                                HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                                    Text(license.url)
                                        .voxtText(.mono)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .multilineTextAlignment(.leading)
                                        .lineLimit(2)
                                        .truncationMode(.middle)
                                    Spacer(minLength: VoxtSpacing.sp2)
                                    Image(systemName: "arrow.up.right")
                                        .font(.system(size: 12, weight: .semibold))
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                            }
                            .accessibilityLabel(L("Open repository"))
                            .accessibilityIdentifier("licenses.detail.link")
                        }
                    }
                }

                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    VoxtSectionHeader(L("License text"))

                    VoxtCard(surface: .filled) {
                        Text(license.licenseText)
                            .voxtText(.mono)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .padding(.horizontal, VoxtSpacing.gutter)
            .padding(.vertical, VoxtSpacing.sp4)
            .voxtReadableColumn()
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .navigationTitle(license.name)
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
        .toolbar {
            ToolbarItem(placement: .automatic) {
                Button {
                    Clipboard.copy(license.licenseText)
                    VoxtHaptics.lightImpact()
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } label: {
                    Text(copied ? L("Copied") : L("Copy"))
                        .voxtText(.callout)
                }
                .accessibilityIdentifier("licenses.detail.copy")
            }
        }
    }
}
