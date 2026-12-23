import Foundation
import KotoSessionKit

/// Voxt-owned connector kind hint so KotoCore remains strictly vendor-neutral.
public enum VoxtConnectorKind: String, Codable, CaseIterable, Hashable, Sendable {
    case notion
    case feishu
    case lark
    case linear
    case custom
}

/// Curated voice-note connector preset owned by Voxt (NOT KotoCore).
/// KotoCore stays strictly protocol-only (`KotoMCPServerConfig`, `KotoMCPTool`,
/// `KotoMCPArgumentMapper`, `KotoMCPDestination`, `KotoMCPSentReceipt`).
public struct VoxtConnectorPreset: Identifiable, Hashable, Sendable {
    public let id: String
    public let kind: VoxtConnectorKind
    public let name: String
    public let endpoint: String
    public let glyph: String
    public let websiteDomain: String
    public let summary: String
    public let keywords: [String]
    public let preferredTools: [String]
    public let authMode: KotoMCPAuthMode

    public init(
        id: String,
        kind: VoxtConnectorKind,
        name: String,
        endpoint: String,
        glyph: String,
        websiteDomain: String,
        summary: String,
        keywords: [String],
        preferredTools: [String],
        authMode: KotoMCPAuthMode = .oauth
    ) {
        self.id = id
        self.kind = kind
        self.name = name
        self.endpoint = endpoint
        self.glyph = glyph
        self.websiteDomain = websiteDomain
        self.summary = summary
        self.keywords = keywords
        self.preferredTools = preferredTools
        self.authMode = authMode
    }

    public var faviconURL: URL? {
        VoxtConnectorDirectory.faviconURL(websiteDomain: websiteDomain, endpoint: endpoint)
    }

    public func toServerConfig() -> KotoMCPServerConfig {
        KotoMCPServerConfig(
            id: id,
            kind: kind.rawValue,
            name: name,
            endpoint: endpoint,
            authMode: authMode,
            websiteDomain: websiteDomain,
            iconURL: ""
        )
    }
}

/// Voxt's curated voice-note & meeting destination directory (7 focused apps:
/// Notion, Feishu, Lark, Linear, Confluence, Asana, Jira) plus custom MCP URL support.
public enum VoxtConnectorDirectory {
    public static let presets: [VoxtConnectorPreset] = [
        VoxtConnectorPreset(
            id: "notion",
            kind: .notion,
            name: "Notion",
            endpoint: "https://mcp.notion.com/mcp",
            glyph: "N",
            websiteDomain: "notion.so",
            summary: "Save summaries directly as pages",
            keywords: ["notion", "notes", "wiki", "docs", "pages", "笔记", "文档"],
            preferredTools: ["notion-create-pages", "create-pages", "create_page"]
        ),
        VoxtConnectorPreset(
            id: "feishu",
            kind: .feishu,
            name: "Feishu",
            endpoint: "https://mcp.feishu.cn/mcp",
            glyph: "飞",
            websiteDomain: "feishu.cn",
            summary: "Save summaries directly as cloud docs",
            keywords: ["feishu", "飞书", "docs", "cloud", "云文档", "妙记"],
            preferredTools: ["create-doc", "create_doc", "create-document"]
        ),
        VoxtConnectorPreset(
            id: "lark",
            kind: .lark,
            name: "Lark",
            endpoint: "https://mcp.larksuite.com/mcp",
            glyph: "L",
            websiteDomain: "larksuite.com",
            summary: "Save summaries directly as cloud docs",
            keywords: ["lark", "feishu", "docs", "workspace", "国际版飞书"],
            preferredTools: ["create-doc", "create_doc", "create-document"]
        ),
        VoxtConnectorPreset(
            id: "linear",
            kind: .linear,
            name: "Linear",
            endpoint: "https://mcp.linear.app/mcp",
            glyph: "Li",
            websiteDomain: "linear.app",
            summary: "Sync action items and notes to issues or docs",
            keywords: ["linear", "issue", "tasks", "todos", "待办", "任务"],
            preferredTools: ["save_document", "save_issue", "create_issue"]
        ),
        VoxtConnectorPreset(
            id: "confluence",
            kind: .custom,
            name: "Confluence",
            endpoint: "https://mcp.atlassian.com/v1/mcp",
            glyph: "C",
            websiteDomain: "atlassian.com",
            summary: "Save summaries to team spaces",
            keywords: ["confluence", "atlassian", "wiki", "docs", "团队文档"],
            preferredTools: ["createConfluencePage", "create_page", "create-page"]
        ),
        VoxtConnectorPreset(
            id: "asana",
            kind: .custom,
            name: "Asana",
            endpoint: "https://mcp.asana.com/sse",
            glyph: "A",
            websiteDomain: "asana.com",
            summary: "Save summaries and action items as tasks",
            keywords: ["asana", "tasks", "project", "todo", "任务"],
            preferredTools: ["asana_create_task", "create_task", "create-task"]
        ),
        VoxtConnectorPreset(
            id: "jira",
            kind: .custom,
            name: "Jira",
            endpoint: "https://mcp.atlassian.com/v1/mcp",
            glyph: "J",
            websiteDomain: "atlassian.com",
            summary: "Save summaries and action items as tickets",
            keywords: ["jira", "atlassian", "issue", "ticket", "bug", "工单"],
            preferredTools: ["createJiraIssue", "create_issue", "create-issue"]
        ),
        VoxtConnectorPreset(
            id: "github",
            kind: .custom,
            name: "GitHub",
            endpoint: "https://api.githubcopilot.com/mcp/",
            glyph: "GH",
            websiteDomain: "github.com",
            summary: "Save summaries as issues or PR discussions",
            keywords: ["github", "issue", "pr", "repo", "code", "代码", "工单"],
            preferredTools: ["create_issue", "add_issue_comment", "create-issue"]
        ),
        VoxtConnectorPreset(
            id: "todoist",
            kind: .custom,
            name: "Todoist",
            endpoint: "https://ai.todoist.net/mcp",
            glyph: "Td",
            websiteDomain: "todoist.com",
            summary: "Turn summaries and action items into tasks",
            keywords: ["todoist", "todo", "tasks", "checklist", "待办", "任务"],
            preferredTools: ["add-tasks", "add_task", "create_task"]
        ),
        VoxtConnectorPreset(
            id: "clickup",
            kind: .custom,
            name: "ClickUp",
            endpoint: "https://mcp.clickup.com/mcp",
            glyph: "CU",
            websiteDomain: "clickup.com",
            summary: "Save summaries and action items as tasks or docs",
            keywords: ["clickup", "task", "doc", "project", "任务", "文档"],
            preferredTools: ["clickup_create_task", "create_task", "create-task"]
        ),
        VoxtConnectorPreset(
            id: "monday",
            kind: .custom,
            name: "monday.com",
            endpoint: "https://mcp.monday.com/mcp",
            glyph: "Mo",
            websiteDomain: "monday.com",
            summary: "Save summaries and follow-ups to boards",
            keywords: ["monday", "board", "item", "project", "看板", "任务"],
            preferredTools: ["create_item", "create-item", "create_update"]
        ),
        VoxtConnectorPreset(
            id: "hubspot",
            kind: .custom,
            name: "HubSpot",
            endpoint: "https://mcp.hubspot.com",
            glyph: "HS",
            websiteDomain: "hubspot.com",
            summary: "Log call summaries and follow-ups to CRM",
            keywords: ["hubspot", "crm", "sales", "deal", "contact", "客户", "销售"],
            preferredTools: ["create_note", "create-note", "create_task"]
        ),
    ]

    public static func preset(id: String) -> VoxtConnectorPreset? {
        let lower = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return presets.first(where: { $0.id == lower })
    }

    public static func preset(for kind: VoxtConnectorKind) -> VoxtConnectorPreset? {
        guard kind != .custom else { return nil }
        return presets.first(where: { $0.kind == kind })
    }

    public static func filter(query: String) -> [VoxtConnectorPreset] {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return presets }
        return presets.filter { preset in
            preset.name.lowercased().contains(q)
                || preset.id.lowercased().contains(q)
                || preset.summary.lowercased().contains(q)
                || preset.websiteDomain.lowercased().contains(q)
                || preset.keywords.contains(where: { $0.lowercased().contains(q) })
        }
    }

    public static func isRemoteURL(_ raw: String) -> Bool {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return trimmed.hasPrefix("https://") || trimmed.hasPrefix("http://localhost") || trimmed.hasPrefix("http://127.0.0.1")
    }

    public static func faviconURL(iconURL: String? = nil, websiteDomain: String? = nil, endpoint: String? = nil) -> URL? {
        if let iconURL, !iconURL.isEmpty,
           !iconURL.contains("google.com/s2/favicons"),
           let url = URL(string: iconURL) {
            return url
        }
        return fallbackFaviconURLs(websiteDomain: websiteDomain, endpoint: endpoint).first
    }

    public static func fallbackFaviconURLs(websiteDomain: String? = nil, endpoint: String? = nil) -> [URL] {
        guard let domain = cleanDomain(websiteDomain) ?? cleanDomain(endpoint.flatMap { URL(string: $0)?.host }),
              !domain.isEmpty,
              let encoded = domain.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) else {
            return []
        }
        return [
            URL(string: "https://\(domain)/apple-touch-icon.png"),
            URL(string: "https://\(domain)/favicon.ico"),
            URL(string: "https://icons.duckduckgo.com/ip3/\(encoded).ico"),
            URL(string: "https://www.google.com/s2/favicons?domain=\(encoded)&sz=64"),
        ].compactMap { $0 }
    }

    private static func cleanDomain(_ raw: String?) -> String? {
        guard var s = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !s.isEmpty else {
            return nil
        }
        if let schemeRange = s.range(of: "://") {
            s = String(s[schemeRange.upperBound...])
        }
        if let slash = s.firstIndex(of: "/") {
            s = String(s[..<slash])
        }
        if s.hasPrefix("mcp.") {
            s = String(s.dropFirst(4))
        }
        return s.isEmpty ? nil : s
    }

    public static func recommendedWriteTool(
        for config: KotoMCPServerConfig,
        tools: [KotoMCPTool]
    ) -> KotoMCPTool? {
        var preferred: [String] = []
        if let preset = preset(id: config.id) ?? preset(for: config.voxtKind) {
            preferred = preset.preferredTools
            if config.voxtKind == .linear && config.destination != nil {
                preferred = ["save_issue", "create_issue", "save_document"]
            }
        }
        return KotoMCPTool.recommendedWriteTool(from: tools, preferredTools: preferred)
    }

    /// Human-readable English action key layered on top of KotoCore's generic `tool.friendlyActionKey`.
    public static func friendlyActionKey(for tool: KotoMCPTool) -> String {
        switch tool.name.lowercased() {
        case "notion-create-pages", "create-pages":
            return "Create page"
        case "notion-create-meeting-note":
            return "Create meeting note"
        default:
            return tool.friendlyActionKey
        }
    }

    /// Parses user-pasted URLs or raw identifiers for Voxt's curated connectors,
    /// falling back to `KotoMCPDestination.generic(input:)` for everything else.
    public static func parseDestination(kind: VoxtConnectorKind, input: String) -> KotoMCPDestination? {
        let trimmed = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        switch kind {
        case .feishu, .lark:
            if let token = firstMatch(in: trimmed, pattern: #"fld[a-z]{2}[A-Za-z0-9]+"#) {
                return KotoMCPDestination(id: token, label: token, kind: "folder_token")
            }
            if let token = firstMatch(in: trimmed, pattern: #"wik[a-z]{2}[A-Za-z0-9]+"#) {
                return KotoMCPDestination(id: token, label: token, kind: "wiki_node")
            }
            if trimmed.lowercased() == "my_library" {
                return nil
            }
            if let url = URL(string: trimmed), let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" {
                return nil
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "folder_token")
        case .notion:
            if let id = extractNotionUUID(from: trimmed) {
                return KotoMCPDestination(id: id, label: shortLabel(from: trimmed, fallback: id), kind: "page_id")
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "page_id")
        case .linear:
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "team")
        case .custom:
            return KotoMCPDestination.generic(input: trimmed)
        }
    }

    /// App-layer argument adapter for Voxt's curated non-flat MCP tools (Notion nested `pages`,
    /// Linear `save_issue`/`create_issue`/`save_document`), delegating all flat schemas directly
    /// to KotoCore's generic `KotoMCPArgumentMapper`.
    public static func buildArgumentsJSON(
        kind: VoxtConnectorKind,
        tool: KotoMCPTool,
        payload: KotoMCPPayload,
        destination: KotoMCPDestination?
    ) throws -> String {
        let lowerTool = tool.name.lowercased()
        let title = payload.effectiveTitle()
        let body = payload.renderMarkdown(stripLeadingHeading: true)
        let schemaProps: [String: [String: Any]] = {
            guard let json = tool.inputSchemaJSON,
                  let data = json.data(using: .utf8),
                  let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let props = root["properties"] as? [String: [String: Any]]
            else { return [:] }
            return props
        }()

        // Notion nested tool shapes
        if lowerTool == "notion-create-meeting-note" {
            var args: [String: Any] = ["title": title, "content": body]
            if let destination, !destination.id.isEmpty {
                let key = destination.kind.isEmpty ? "page_id" : destination.kind
                args["parent"] = [key: destination.id]
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }
        if lowerTool == "notion-create-pages" || lowerTool == "create-pages" || (kind == .notion && schemaProps.isEmpty) {
            var args: [String: Any] = [
                "pages": [["properties": ["title": title], "content": body]],
                "allow_async": false,
            ]
            if let destination, !destination.id.isEmpty {
                let key = destination.kind.isEmpty ? "page_id" : destination.kind
                args["parent"] = [key: destination.id]
            } else {
                args["creation_mode"] = "draft"
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Linear tool shapes
        if kind == .linear || lowerTool == "save_issue" || lowerTool == "create_issue" || lowerTool == "save_document" {
            if lowerTool == "save_issue" || lowerTool == "create_issue" {
                guard let destination, !destination.id.isEmpty else {
                    throw KotoMCPMappingError.missingDestination("Select a Linear team in connector settings before creating an issue.")
                }
                var args: [String: Any] = ["title": title, "description": body]
                if destination.kind == "project" {
                    args["project"] = destination.id
                } else {
                    args["team"] = destination.id
                }
                return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
            }
            var args: [String: Any] = ["title": title, "content": body]
            if let destination, !destination.id.isEmpty {
                if destination.kind == "project" {
                    args["project"] = destination.id
                } else if destination.kind == "team" {
                    if schemaProps["team"] != nil {
                        args["team"] = destination.id
                    } else {
                        args["private"] = true
                    }
                }
            } else {
                args["private"] = true
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Everything else (including Feishu/Lark flat schemas and all custom servers) goes through generic KotoCore mapper.
        return try KotoMCPArgumentMapper.buildArgumentsJSON(
            tool: tool,
            payload: payload,
            destination: destination
        )
    }

    private static func extractNotionUUID(from text: String) -> String? {
        if let dashed = firstMatch(
            in: text,
            pattern: #"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"#
        ) {
            return dashed.lowercased()
        }
        if let hex32 = firstMatch(in: text, pattern: #"[0-9a-fA-F]{32}"#) {
            let s = hex32.lowercased()
            let i0 = s.startIndex
            let i8 = s.index(i0, offsetBy: 8)
            let i12 = s.index(i8, offsetBy: 4)
            let i16 = s.index(i12, offsetBy: 4)
            let i20 = s.index(i16, offsetBy: 4)
            return "\(s[i0..<i8])-\(s[i8..<i12])-\(s[i12..<i16])-\(s[i16..<i20])-\(s[i20...])"
        }
        return nil
    }

    private static func shortLabel(from raw: String, fallback: String) -> String {
        if let url = URL(string: raw), let slug = url.pathComponents.last, !slug.isEmpty, slug != "/" {
            let cleaned = slug.replacingOccurrences(of: #"-[0-9a-fA-F]{32}$"#, with: "", options: .regularExpression)
                .replacingOccurrences(of: "-", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !cleaned.isEmpty { return cleaned }
        }
        return fallback
    }

    private static func firstMatch(in text: String, pattern: String) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              let swiftRange = Range(match.range, in: text)
        else { return nil }
        return String(text[swiftRange])
    }
}

public extension KotoMCPServerConfig {
    var voxtKind: VoxtConnectorKind {
        VoxtConnectorKind(rawValue: kind.lowercased()) ?? .custom
    }

    var faviconURL: URL? {
        VoxtConnectorDirectory.faviconURL(iconURL: iconURL, websiteDomain: websiteDomain, endpoint: endpoint)
    }
}
