import Foundation
import KotoSessionKit

/// Voxt-owned connector kind hint so KotoCore remains strictly vendor-neutral.
public enum VoxtConnectorKind: String, Codable, CaseIterable, Hashable, Sendable {
    case notion
    case feishu
    case lark
    case linear
    case confluence
    case asana
    case jira
    case github
    case todoist
    case clickup
    case monday
    case hubspot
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

/// Voxt's curated voice-note & meeting destination directory (12 integrated apps:
/// Notion, Feishu, Lark, Linear, Confluence, Asana, Jira, GitHub, Todoist, ClickUp,
/// monday.com, HubSpot) plus custom MCP URL support.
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
            kind: .confluence,
            name: "Confluence",
            endpoint: "https://mcp.atlassian.com/v1/mcp",
            glyph: "C",
            websiteDomain: "atlassian.com",
            summary: "Save summaries to team spaces",
            keywords: ["confluence", "atlassian", "wiki", "docs", "团队文档"],
            preferredTools: ["createConfluencePage", "createConfluenceContent", "create_page", "create-page"]
        ),
        VoxtConnectorPreset(
            id: "asana",
            kind: .asana,
            name: "Asana",
            endpoint: "https://mcp.asana.com/v2/mcp",
            glyph: "A",
            websiteDomain: "asana.com",
            summary: "Save summaries and action items as tasks",
            keywords: ["asana", "tasks", "project", "todo", "任务"],
            preferredTools: ["asana_create_task", "create_task", "create-task"]
        ),
        VoxtConnectorPreset(
            id: "jira",
            kind: .jira,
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
            kind: .github,
            name: "GitHub",
            endpoint: "https://api.githubcopilot.com/mcp/",
            glyph: "GH",
            websiteDomain: "github.com",
            summary: "Save summaries as issues or PR discussions",
            keywords: ["github", "issue", "pr", "repo", "code", "代码", "工单"],
            preferredTools: ["create_issue", "issue_write", "add_issue_comment", "create-issue"]
        ),
        VoxtConnectorPreset(
            id: "todoist",
            kind: .todoist,
            name: "Todoist",
            endpoint: "https://ai.todoist.net/mcp",
            glyph: "Td",
            websiteDomain: "todoist.com",
            summary: "Turn summaries and action items into tasks",
            keywords: ["todoist", "todo", "tasks", "checklist", "待办", "任务"],
            preferredTools: ["add-tasks", "add_tasks", "add_task", "create_task"]
        ),
        VoxtConnectorPreset(
            id: "clickup",
            kind: .clickup,
            name: "ClickUp",
            endpoint: "https://mcp.clickup.com/mcp",
            glyph: "CU",
            websiteDomain: "clickup.com",
            summary: "Save summaries and action items as tasks or docs",
            keywords: ["clickup", "task", "doc", "project", "任务", "文档"],
            preferredTools: ["clickup_create_task", "create_task", "create-task", "clickup_create_document"]
        ),
        VoxtConnectorPreset(
            id: "monday",
            kind: .monday,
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
            kind: .hubspot,
            name: "HubSpot",
            endpoint: "https://mcp.hubspot.com",
            glyph: "HS",
            websiteDomain: "hubspot.com",
            summary: "Log call summaries and follow-ups to CRM",
            keywords: ["hubspot", "crm", "sales", "deal", "contact", "客户", "销售"],
            preferredTools: ["create_note", "create-note", "crm_create_note", "create_task", "crm_create_task"]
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
        case "notion-create-pages", "create-pages", "createconfluencepage", "createconfluencecontent":
            return "Create page"
        case "notion-create-meeting-note":
            return "Create meeting note"
        case "createjiraissue", "issue_write", "create_issue", "create-issue":
            return "Create issue"
        case "add_issue_comment":
            return "Add comment"
        case "asana_create_task", "add-tasks", "add_tasks", "add_task", "clickup_create_task", "create_task", "create-task", "crm_create_task":
            return "Create task"
        case "clickup_create_document":
            return "Create document"
        case "create_item", "create-item":
            return "Create item"
        case "create_update":
            return "Add update"
        case "create_note", "create-note", "crm_create_note":
            return "Create note"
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
        case .confluence:
            if let url = URL(string: trimmed), let origin = urlOrigin(url) {
                let parts = url.pathComponents
                if let spacesIdx = parts.firstIndex(of: "spaces"), parts.indices.contains(spacesIdx + 1) {
                    let space = parts[spacesIdx + 1]
                    if let pagesIdx = parts.firstIndex(of: "pages"), parts.indices.contains(pagesIdx + 1) {
                        let pageID = parts[pagesIdx + 1]
                        return KotoMCPDestination(id: "\(origin)|\(space)|\(pageID)", label: "\(space) / \(pageID)", kind: "confluence_space")
                    }
                    return KotoMCPDestination(id: "\(origin)|\(space)", label: space, kind: "confluence_space")
                }
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "confluence_space")
        case .jira:
            if let url = URL(string: trimmed), let origin = urlOrigin(url) {
                let parts = url.pathComponents
                if let projIdx = parts.firstIndex(of: "projects"), parts.indices.contains(projIdx + 1) {
                    let key = parts[projIdx + 1].uppercased()
                    return KotoMCPDestination(id: "\(origin)|\(key)", label: key, kind: "jira_project")
                }
                if let browseIdx = parts.firstIndex(of: "browse"), parts.indices.contains(browseIdx + 1) {
                    let issueKey = parts[browseIdx + 1]
                    let key = issueKey.split(separator: "-").first.map(String.init) ?? issueKey
                    return KotoMCPDestination(id: "\(origin)|\(key.uppercased())", label: key.uppercased(), kind: "jira_project")
                }
            }
            let normalized = trimmed.uppercased()
            return KotoMCPDestination(id: normalized, label: normalized, kind: "jira_project")
        case .asana:
            if let gid = firstMatch(in: trimmed, pattern: #"app\.asana\.com/0/(\d+)"#, group: 1) {
                return KotoMCPDestination(id: gid, label: gid, kind: "asana_project")
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "asana_project")
        case .github:
            if let slug = parseGitHubRepoSlug(trimmed) {
                return KotoMCPDestination(id: slug, label: slug, kind: "github_repo")
            }
            return nil
        case .todoist:
            if let pid = firstMatch(in: trimmed, pattern: #"todoist\.com/app/project/(?:[^/?#]*-)?([A-Za-z0-9]+)"#, group: 1) {
                return KotoMCPDestination(id: pid, label: pid, kind: "project_id")
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "project_id")
        case .clickup:
            if let lid = firstMatch(in: trimmed, pattern: #"/li/(\d+)"#, group: 1) {
                return KotoMCPDestination(id: lid, label: lid, kind: "list_id")
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "list_id")
        case .monday:
            if let bid = firstMatch(in: trimmed, pattern: #"/boards/(\d+)"#, group: 1) {
                return KotoMCPDestination(id: bid, label: bid, kind: "board_id")
            }
            return KotoMCPDestination(id: trimmed, label: trimmed, kind: "board_id")
        case .hubspot:
            if let url = URL(string: trimmed), url.host?.lowercased().contains("hubspot") == true {
                let parts = url.pathComponents
                if let recIdx = parts.firstIndex(of: "record"), parts.indices.contains(recIdx + 2) {
                    let objCode = parts[recIdx + 1]
                    let recordID = parts[recIdx + 2]
                    let objType = hubSpotObjectType(forCode: objCode)
                    return KotoMCPDestination(id: "\(objType)|\(recordID)", label: "\(objType) \(recordID)", kind: "hubspot_record")
                }
            }
            if let sep = trimmed.firstIndex(where: { $0 == ":" || $0 == "|" }) {
                let objType = String(trimmed[..<sep]).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let recordID = String(trimmed[trimmed.index(after: sep)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !objType.isEmpty, !recordID.isEmpty {
                    return KotoMCPDestination(id: "\(objType)|\(recordID)", label: "\(objType) \(recordID)", kind: "hubspot_record")
                }
            }
            return nil
        case .custom:
            return KotoMCPDestination.generic(input: trimmed)
        }
    }

    /// App-layer argument adapter for Voxt's curated MCP tools across all 12 built-in connectors,
    /// delegating flat unknown/custom schemas directly to KotoCore's generic `KotoMCPArgumentMapper`.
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
        let requiredKeys: Set<String> = {
            guard let json = tool.inputSchemaJSON,
                  let data = json.data(using: .utf8),
                  let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let req = root["required"] as? [String]
            else { return [] }
            return Set(req)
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
        if kind == .linear {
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
                    guard schemaProps["team"] != nil else {
                        throw KotoMCPMappingError.invalidArguments("This Linear server's save_document tool does not accept a team destination.")
                    }
                    args["team"] = destination.id
                }
            } else {
                args["private"] = true
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Confluence
        if kind == .confluence {
            guard let destination, !destination.id.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a Confluence space in connector settings before creating a page.")
            }
            let parts = destination.id.split(separator: "|", omittingEmptySubsequences: false).map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            guard parts.count >= 2, !parts[0].isEmpty, !parts[1].isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a Confluence space or paste a full Confluence URL.")
            }
            var args: [String: Any] = ["title": title]
            if schemaProps["cloudId"] != nil || schemaProps.isEmpty {
                args["cloudId"] = parts[0]
            }
            if schemaProps["spaceId"] != nil {
                args["spaceId"] = parts[1]
            } else if schemaProps["space_id"] != nil {
                args["space_id"] = parts[1]
            } else if schemaProps["spaceKey"] != nil {
                args["spaceKey"] = parts[1]
            } else {
                args["spaceId"] = parts[1]
            }
            if parts.count >= 3, !parts[2].isEmpty {
                if schemaProps["parentId"] != nil || schemaProps.isEmpty {
                    args["parentId"] = parts[2]
                } else if schemaProps["parent_id"] != nil {
                    args["parent_id"] = parts[2]
                }
            }
            if schemaProps["content"] != nil && schemaProps["body"] == nil {
                args["content"] = body
            } else {
                args["body"] = body
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Jira
        if kind == .jira {
            guard let destination, !destination.id.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a Jira project in connector settings before creating an issue.")
            }
            let parts = destination.id.split(separator: "|", omittingEmptySubsequences: false).map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            let cloudId: String? = parts.count >= 2 && !parts[0].isEmpty ? parts[0] : nil
            let projectKey = (parts.count >= 2 ? parts[1] : parts[0]).uppercased()
            guard !projectKey.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a valid Jira project key.")
            }
            if requiredKeys.contains("cloudId") && cloudId == nil {
                throw KotoMCPMappingError.missingDestination("Select a Jira project from your Atlassian site so the Cloud ID is included.")
            }
            var args: [String: Any] = ["summary": title, "description": body]
            if let cloudId, schemaProps["cloudId"] != nil || schemaProps.isEmpty {
                args["cloudId"] = cloudId
            }
            if schemaProps["projectKey"] != nil {
                args["projectKey"] = projectKey
            } else if schemaProps["projectIdOrKey"] != nil {
                args["projectIdOrKey"] = projectKey
            } else if schemaProps["project"] != nil {
                args["project"] = projectKey
            } else {
                args["projectKey"] = projectKey
            }
            if schemaProps["issueTypeName"] != nil {
                args["issueTypeName"] = "Task"
            } else if schemaProps["issueType"] != nil {
                args["issueType"] = "Task"
            } else if schemaProps["issue_type"] != nil {
                args["issue_type"] = "Task"
            } else {
                args["issueTypeName"] = "Task"
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Asana
        if kind == .asana {
            let parts = destination?.id.split(separator: "|", omittingEmptySubsequences: false).map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) } ?? []
            var workspace: String?
            var project: String?
            if parts.count >= 2 {
                workspace = parts[0].isEmpty ? nil : parts[0]
                project = parts[1].isEmpty ? nil : parts[1]
            } else if parts.count == 1, !parts[0].isEmpty {
                if destination?.kind == "asana_workspace" {
                    workspace = parts[0]
                } else {
                    project = parts[0]
                }
            }
            if (requiredKeys.contains("workspace") && workspace == nil) || (workspace == nil && project == nil && !requiredKeys.isEmpty) {
                throw KotoMCPMappingError.missingDestination("Select an Asana workspace or project in connector settings before creating a task.")
            }
            var args: [String: Any] = ["name": title, "notes": body]
            if let workspace, schemaProps["workspace"] != nil || schemaProps.isEmpty {
                args["workspace"] = workspace
            }
            if let project, schemaProps["projects"] != nil || schemaProps.isEmpty {
                args["projects"] = [project]
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // GitHub
        if kind == .github {
            guard let destination, let slug = parseGitHubRepoSlug(destination.id) else {
                throw KotoMCPMappingError.missingDestination("Select a GitHub repository (owner/repo) in connector settings before creating an issue.")
            }
            let pair = slug.split(separator: "/").map(String.init)
            var args: [String: Any] = [
                "owner": pair[0],
                "repo": pair[1],
                "title": title,
                "body": body,
            ]
            if lowerTool == "issue_write" || schemaProps["method"] != nil {
                args["method"] = "create"
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // Todoist
        if kind == .todoist {
            if lowerTool == "add-tasks" || lowerTool == "add_tasks" || schemaProps["tasks"] != nil {
                var task: [String: Any] = ["content": title, "description": body]
                if let projectID = destination?.id.trimmingCharacters(in: .whitespacesAndNewlines), !projectID.isEmpty {
                    task["projectId"] = projectID
                }
                return try KotoMCPArgumentMapper.encodeArgumentsJSON(["tasks": [task]])
            }
            var args: [String: Any] = ["content": title, "description": body]
            if let projectID = destination?.id.trimmingCharacters(in: .whitespacesAndNewlines), !projectID.isEmpty {
                if schemaProps["projectId"] != nil {
                    args["projectId"] = projectID
                } else {
                    args["project_id"] = projectID
                }
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // ClickUp
        if kind == .clickup {
            guard let listID = destination?.id.trimmingCharacters(in: .whitespacesAndNewlines), !listID.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a ClickUp list in connector settings before creating a task.")
            }
            let isDoc = lowerTool.contains("doc")
            if isDoc {
                var args: [String: Any] = ["title": title, "content": body]
                if schemaProps["workspace_id"] != nil { args["workspace_id"] = listID }
                else if schemaProps["list_id"] != nil { args["list_id"] = listID }
                return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
            }
            var args: [String: Any] = ["name": title, "description": body]
            if schemaProps["listId"] != nil {
                args["listId"] = listID
            } else {
                args["list_id"] = listID
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // monday.com
        if kind == .monday {
            guard let boardRaw = destination?.id.trimmingCharacters(in: .whitespacesAndNewlines), !boardRaw.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a monday.com board in connector settings before creating an item.")
            }
            let boardType = (schemaProps["board_id"]?["type"] as? String)?.lowercased()
            let wantsInt = boardType == "integer" || boardType == "number"
            let boardValue: Any = wantsInt ? (Int(boardRaw) ?? boardRaw) : boardRaw
            var args: [String: Any] = [:]
            if schemaProps["boardId"] != nil && schemaProps["board_id"] == nil {
                args["boardId"] = boardValue
            } else {
                args["board_id"] = boardValue
            }
            if schemaProps["item_name"] != nil || schemaProps.isEmpty {
                args["item_name"] = title
            } else if schemaProps["name"] != nil {
                args["name"] = title
            } else {
                args["item_name"] = title
            }
            if schemaProps["body"] != nil {
                args["body"] = body
            } else if schemaProps["description"] != nil {
                args["description"] = body
            }
            return try KotoMCPArgumentMapper.encodeArgumentsJSON(args)
        }

        // HubSpot
        if kind == .hubspot {
            guard let destination, !destination.id.isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a HubSpot record in connector settings before creating a note.")
            }
            let parts = destination.id.split(separator: "|", omittingEmptySubsequences: false).map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            guard parts.count >= 2, !parts[0].isEmpty, !parts[1].isEmpty else {
                throw KotoMCPMappingError.missingDestination("Select a valid HubSpot record (type and ID).")
            }
            var args: [String: Any] = [:]
            if schemaProps["noteBody"] != nil || schemaProps.isEmpty {
                args["noteBody"] = body
            } else if schemaProps["body"] != nil {
                args["body"] = body
            } else {
                args["content"] = body
            }
            if schemaProps["associatedObjectType"] != nil || schemaProps.isEmpty {
                args["associatedObjectType"] = parts[0]
            } else if schemaProps["objectType"] != nil {
                args["objectType"] = parts[0]
            }
            if schemaProps["associatedObjectId"] != nil || schemaProps.isEmpty {
                args["associatedObjectId"] = parts[1]
            } else if schemaProps["objectId"] != nil {
                args["objectId"] = parts[1]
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

    private static func urlOrigin(_ url: URL) -> String? {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = url.host, !host.isEmpty else { return nil }
        return "\(scheme)://\(host)"
    }

    private static func parseGitHubRepoSlug(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let url = URL(string: trimmed), let host = url.host?.lowercased(), host == "github.com" || host == "www.github.com" {
            let comps = url.pathComponents.filter { $0 != "/" && !$0.isEmpty }
            guard comps.count >= 2 else { return nil }
            let repo = comps[1].replacingOccurrences(of: ".git", with: "")
            guard !comps[0].isEmpty, !repo.isEmpty else { return nil }
            return "\(comps[0])/\(repo)"
        }
        let parts = trimmed.split(separator: "/").map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
        guard parts.count == 2,
              !parts[0].isEmpty, !parts[1].isEmpty,
              !parts[0].contains(" "), !parts[1].contains(" "),
              !parts[0].contains(":") else { return nil }
        return "\(parts[0])/\(parts[1])"
    }

    private static func hubSpotObjectType(forCode code: String) -> String {
        switch code {
        case "0-1": return "contact"
        case "0-2": return "company"
        case "0-3": return "deal"
        case "0-5": return "ticket"
        default: return code
        }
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

    private static func firstMatch(in text: String, pattern: String, group: Int = 0) -> String? {
        guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        guard let match = regex.firstMatch(in: text, range: range),
              group < match.numberOfRanges,
              let swiftRange = Range(match.range(at: group), in: text)
        else { return nil }
        return String(text[swiftRange])
    }
}

public extension KotoMCPServerConfig {
    var voxtKind: VoxtConnectorKind {
        if let explicit = VoxtConnectorKind(rawValue: kind.lowercased()), explicit != .custom {
            return explicit
        }
        return VoxtConnectorKind(rawValue: id.lowercased()) ?? .custom
    }

    var faviconURL: URL? {
        VoxtConnectorDirectory.faviconURL(iconURL: iconURL, websiteDomain: websiteDomain, endpoint: endpoint)
    }
}
