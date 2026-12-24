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

/// Attribution record for a third-party brand or logo referenced inside Voxt.
public struct ThirdPartyTrademarkNotice: Identifiable, Hashable, Sendable {
    public let id: String
    public let brand: String
    public let owner: String

    public init(id: String, brand: String, owner: String) {
        self.id = id
        self.brand = brand
        self.owner = owner
    }
}

/// Complete attribution list for trademarks and logos shown in Voxt's provider
/// and connector directories. Logos are used strictly to identify supported services.
public enum ThirdPartyTrademarkNotices {
    public static let entries: [ThirdPartyTrademarkNotice] = [
        ThirdPartyTrademarkNotice(id: "aliyun", brand: "Alibaba Cloud, Qwen", owner: "Alibaba Group Holding Limited"),
        ThirdPartyTrademarkNotice(id: "anthropic", brand: "Anthropic, Claude", owner: "Anthropic, PBC"),
        ThirdPartyTrademarkNotice(id: "apple", brand: "Apple, iOS, Siri, Apple Speech", owner: "Apple Inc."),
        ThirdPartyTrademarkNotice(id: "asana", brand: "Asana", owner: "Asana, Inc."),
        ThirdPartyTrademarkNotice(id: "atlassian", brand: "Confluence, Jira", owner: "Atlassian Pty Ltd"),
        ThirdPartyTrademarkNotice(id: "clickup", brand: "ClickUp", owner: "Mango Technologies, Inc."),
        ThirdPartyTrademarkNotice(id: "deepseek", brand: "DeepSeek", owner: "Hangzhou DeepSeek Artificial Intelligence Co., Ltd."),
        ThirdPartyTrademarkNotice(id: "feishu", brand: "Feishu, Lark", owner: "ByteDance Ltd."),
        ThirdPartyTrademarkNotice(id: "fireworks", brand: "Fireworks AI", owner: "Fireworks AI, Inc."),
        ThirdPartyTrademarkNotice(id: "github", brand: "GitHub", owner: "GitHub, Inc."),
        ThirdPartyTrademarkNotice(id: "google", brand: "Google, Gemini", owner: "Google LLC"),
        ThirdPartyTrademarkNotice(id: "groq", brand: "Groq", owner: "Groq, Inc."),
        ThirdPartyTrademarkNotice(id: "hubspot", brand: "HubSpot", owner: "HubSpot, Inc."),
        ThirdPartyTrademarkNotice(id: "linear", brand: "Linear", owner: "Linear Orbit, Inc."),
        ThirdPartyTrademarkNotice(id: "lmstudio", brand: "LM Studio", owner: "Element Labs, Inc."),
        ThirdPartyTrademarkNotice(id: "meta", brand: "Meta, Muse", owner: "Meta Platforms, Inc."),
        ThirdPartyTrademarkNotice(id: "minimax", brand: "MiniMax", owner: "MiniMax Group"),
        ThirdPartyTrademarkNotice(id: "mistral", brand: "Mistral AI, Voxtral", owner: "Mistral AI"),
        ThirdPartyTrademarkNotice(id: "monday", brand: "monday.com", owner: "monday.com Ltd."),
        ThirdPartyTrademarkNotice(id: "moonshot", brand: "Moonshot AI, Kimi", owner: "Moonshot AI Ltd."),
        ThirdPartyTrademarkNotice(id: "moss", brand: "MOSS", owner: "MOSI Intelligence"),
        ThirdPartyTrademarkNotice(id: "notion", brand: "Notion", owner: "Notion Labs, Inc."),
        ThirdPartyTrademarkNotice(id: "ollama", brand: "Ollama", owner: "Ollama Inc."),
        ThirdPartyTrademarkNotice(id: "omlx", brand: "oMLX", owner: "oMLX Contributors"),
        ThirdPartyTrademarkNotice(id: "openai", brand: "OpenAI, ChatGPT, Codex", owner: "OpenAI, L.L.C."),
        ThirdPartyTrademarkNotice(id: "openrouter", brand: "OpenRouter", owner: "OpenRouter, Inc."),
        ThirdPartyTrademarkNotice(id: "siliconflow", brand: "SiliconFlow", owner: "SiliconFlow, Inc."),
        ThirdPartyTrademarkNotice(id: "soniox", brand: "Soniox", owner: "Soniox, Inc."),
        ThirdPartyTrademarkNotice(id: "stepfun", brand: "StepFun", owner: "StepFun AI"),
        ThirdPartyTrademarkNotice(id: "tencent", brand: "Tencent Hunyuan", owner: "Tencent Holdings Limited"),
        ThirdPartyTrademarkNotice(id: "todoist", brand: "Todoist", owner: "Doist Inc."),
        ThirdPartyTrademarkNotice(id: "together", brand: "Together AI", owner: "Together Computer, Inc."),
        ThirdPartyTrademarkNotice(id: "volcengine", brand: "Volcengine, Doubao", owner: "ByteDance Ltd."),
        ThirdPartyTrademarkNotice(id: "xai", brand: "xAI, Grok", owner: "xAI Corp."),
        ThirdPartyTrademarkNotice(id: "xiaomi", brand: "Xiaomi, MiMo", owner: "Xiaomi Corporation"),
        ThirdPartyTrademarkNotice(id: "zhipu", brand: "Zhipu AI, GLM", owner: "Zhipu AI"),
    ]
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

    private static let trademarkKeywords = ["trademark", "brand", "logo", "notice", "商标", "品牌", "版权", "徽标"]

    private var showsTrademarksSection: Bool {
        let q = search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if q.isEmpty { return true }
        if Self.trademarkKeywords.contains(where: { $0.contains(q) || q.contains($0) }) { return true }
        return ThirdPartyTrademarkNotices.entries.contains {
            $0.brand.localizedCaseInsensitiveContains(q) || $0.owner.localizedCaseInsensitiveContains(q)
        }
    }

    var body: some View {
        List {
            if filtered.isEmpty && !showsTrademarksSection {
                Section {
                    VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching licenses."))
                        .listRowBackground(Color.clear)
                }
            } else {
                if !filtered.isEmpty {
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

                if showsTrademarksSection {
                    Section {
                        Text(L("All product names, logos, and brands are property of their respective owners. They are used in Voxt solely to identify supported services and do not imply affiliation or endorsement."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(nil)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.vertical, 2)

                        NavigationLink {
                            ThirdPartyTrademarksView(initialQuery: Self.trademarkKeywords.contains(where: { $0.contains(search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()) }) ? "" : search)
                        } label: {
                            HStack {
                                Text(L("Third-party trademarks"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Spacer()
                                Text("\(ThirdPartyTrademarkNotices.entries.count)")
                                    .voxtText(.footnote)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                        }
                        .accessibilityIdentifier("licenses.trademarks")
                    } header: {
                        VoxtSectionHeader(L("Trademarks"))
                            .textCase(nil)
                    }
                }
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search licenses"))
        .navigationTitle(L("Open source licenses"))
        .inlineTitle()
        .hideTabBarOnPush()
    }
}

/// Monochrome directory of third-party brands and trademark owners shown in Voxt.
struct ThirdPartyTrademarksView: View {
    @State private var search: String
    @Environment(\.voxtTheme) private var theme

    init(initialQuery: String = "") {
        _search = State(initialValue: initialQuery)
    }

    private var filteredEntries: [ThirdPartyTrademarkNotice] {
        let q = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return ThirdPartyTrademarkNotices.entries }
        return ThirdPartyTrademarkNotices.entries.filter {
            $0.brand.localizedCaseInsensitiveContains(q) || $0.owner.localizedCaseInsensitiveContains(q)
        }
    }

    var body: some View {
        List {
            Section {
                Text(L("All product names, logos, and brands are property of their respective owners. They are used in Voxt solely to identify supported services and do not imply affiliation or endorsement."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(nil)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.vertical, 2)
            }

            if filteredEntries.isEmpty {
                Section {
                    VoxtEmptyState(symbol: "magnifyingglass", title: L("No matching licenses."))
                        .listRowBackground(Color.clear)
                }
            } else {
                Section {
                    ForEach(filteredEntries) { item in
                        VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                            Text(item.brand)
                                .font(.system(size: 15, weight: .medium))
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                            Text(item.owner)
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        .padding(.vertical, 2)
                        .accessibilityIdentifier("trademarks.row.\(item.id)")
                    }
                } header: {
                    VoxtSectionHeader(L("Brand owners"), trailing: "\(filteredEntries.count)")
                        .textCase(nil)
                }
            }
        }
        .voxtGroupedSurface()
        .searchable(text: $search, prompt: L("Search licenses"))
        .navigationTitle(L("Third-party trademarks"))
        .inlineTitle()
        .hideTabBarOnPush()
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
