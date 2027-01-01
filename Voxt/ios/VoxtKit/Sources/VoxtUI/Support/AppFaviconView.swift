import CryptoKit
import Foundation
import SwiftUI
import VoxtDesign
import VoxtKit

#if canImport(UIKit)
import UIKit
typealias FaviconPlatformImage = UIImage
#elseif canImport(AppKit)
import AppKit
typealias FaviconPlatformImage = NSImage
#endif

/// Shared in-memory + disk-backed favicon loader with bundled offline brand assets
/// and multi-URL fallback so AI providers and MCP apps never drop to raw letters.
@MainActor
final class AppFaviconCache {
    static let shared = AppFaviconCache()

    private let memory = NSCache<NSString, FaviconPlatformImage>()
    private var inFlight: [String: Task<FaviconPlatformImage?, Never>] = [:]
    private let diskDirectory: URL?

    private init() {
        memory.countLimit = 192
        if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            let dir = caches.appendingPathComponent("voxt-favicons", isDirectory: true)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            diskDirectory = dir
        } else {
            diskDirectory = nil
        }
    }

    static func bundledImage(id: String) -> FaviconPlatformImage? {
        let normalized = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return nil }
        let cacheKey = "bundled:\(normalized)" as NSString
        if let hit = shared.memory.object(forKey: cacheKey) {
            return hit
        }
        let name = "brand_\(normalized)"
        let url = Bundle.module.url(forResource: name, withExtension: "png", subdirectory: "BrandIcons")
            ?? Bundle.module.url(forResource: name, withExtension: "png")
        guard let url, let data = try? Data(contentsOf: url), let image = FaviconPlatformImage(data: data) else {
            return nil
        }
        shared.memory.setObject(image, forKey: cacheKey)
        return image
    }

    func cached(for url: URL) -> FaviconPlatformImage? {
        if let hit = memory.object(forKey: url.absoluteString as NSString) {
            return hit
        }
        if let diskURL = diskFileURL(for: url),
           let data = try? Data(contentsOf: diskURL),
           data.count >= 32,
           let img = FaviconPlatformImage(data: data) {
            memory.setObject(img, forKey: url.absoluteString as NSString)
            return img
        }
        return nil
    }

    func load(urls: [URL]) async -> FaviconPlatformImage? {
        let candidates = urls.filter { !($0.host?.lowercased().contains("google.com") == true && $0.path.contains("s2/favicons") && urls.count > 1) }
        let ordered = candidates.isEmpty ? urls : candidates
        guard let primary = ordered.first else { return nil }
        let key = primary.absoluteString
        if let hit = cached(for: primary) {
            return hit
        }
        if let existing = inFlight[key] {
            return await existing.value
        }
        let diskTarget = diskFileURL(for: primary)
        let task = Task<FaviconPlatformImage?, Never> {
            for candidate in ordered {
                var req = URLRequest(url: candidate, cachePolicy: .returnCacheDataElseLoad, timeoutInterval: 5)
                req.setValue("image/*", forHTTPHeaderField: "Accept")
                guard let (data, resp) = try? await URLSession.shared.data(for: req),
                      let http = resp as? HTTPURLResponse,
                      (200..<300).contains(http.statusCode),
                      data.count >= 32,
                      let image = FaviconPlatformImage(data: data) else {
                    continue
                }
                if let diskTarget {
                    try? data.write(to: diskTarget, options: .atomic)
                }
                return image
            }
            return nil
        }
        inFlight[key] = task
        let image = await task.value
        inFlight.removeValue(forKey: key)
        if let image {
            memory.setObject(image, forKey: key as NSString)
        }
        return image
    }

    func load(url: URL) async -> FaviconPlatformImage? {
        await load(urls: [url])
    }

    private func diskFileURL(for url: URL) -> URL? {
        guard let diskDirectory else { return nil }
        let digest = SHA256.hash(data: Data(url.absoluteString.utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return diskDirectory.appendingPathComponent("\(hex).img")
    }
}

/// Crisp rounded app/provider tile preferring bundled offline brand icons, then
/// multi-URL cached remote favicons, with a monochrome fallback only for unknown custom hosts.
struct AppFaviconView: View {
    let url: URL?
    let glyph: String
    var bundledID: String? = nil
    var fallbackURLs: [URL] = []
    var size: CGFloat = 32
    var cornerRadius: CGFloat = 8

    @State private var loadedImage: FaviconPlatformImage?
    @Environment(\.voxtTheme) private var theme

    private var bundled: FaviconPlatformImage? {
        guard let bundledID else { return nil }
        return AppFaviconCache.bundledImage(id: bundledID)
    }

    private var allURLs: [URL] {
        var list: [URL] = []
        if let url { list.append(url) }
        for f in fallbackURLs where !list.contains(f) { list.append(f) }
        return list
    }

    var body: some View {
        ZStack {
            if let bundled {
                platformSwiftUIImage(bundled)
                    .resizable()
                    .interpolation(.high)
                    .scaledToFill()
                    .frame(width: size, height: size)
                    .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            } else {
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(theme.colors.control.color)
                if let image = loadedImage ?? url.flatMap({ AppFaviconCache.shared.cached(for: $0) }) {
                    platformSwiftUIImage(image)
                        .resizable()
                        .interpolation(.high)
                        .scaledToFit()
                        .frame(width: max(14, size - 10), height: max(14, size - 10))
                        .padding(2)
                        .background(
                            RoundedRectangle(cornerRadius: max(4, cornerRadius - 2), style: .continuous)
                                .fill(Color.white.opacity(0.92))
                        )
                        .clipShape(RoundedRectangle(cornerRadius: max(3, cornerRadius - 2), style: .continuous))
                } else {
                    Text(verbatim: glyph)
                        .font(.system(size: max(11, size * 0.40), weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(1)
                        .minimumScaleFactor(0.75)
                }
            }
        }
        .frame(width: size, height: size)
        .overlay(
            RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                .strokeBorder(
                    theme.isDark ? Color.white.opacity(0.14) : theme.colors.divider.color,
                    lineWidth: VoxtBorder.hairline
                )
        )
        .task(id: "\(bundledID ?? "")|\(url?.absoluteString ?? "")") {
            if bundled != nil {
                loadedImage = nil
                return
            }
            guard !allURLs.isEmpty else {
                loadedImage = nil
                return
            }
            if let first = url, let cached = AppFaviconCache.shared.cached(for: first) {
                loadedImage = cached
                return
            }
            loadedImage = await AppFaviconCache.shared.load(urls: allURLs)
        }
    }

    private func platformSwiftUIImage(_ image: FaviconPlatformImage) -> Image {
        #if canImport(UIKit)
        Image(uiImage: image)
        #elseif canImport(AppKit)
        Image(nsImage: image)
        #endif
    }
}

/// Capability tier of an AI provider in the unified `Accounts & providers` hub.
public enum AIProviderCapability: String, CaseIterable, Hashable, Sendable {
    case all
    case speechAndLanguage
    case speechOnly
    case languageOnly
}

/// Unified descriptor mapping a single AI provider brand to its Speech preset ID,
/// Language Model preset ID, capability scope, and verified favicon domain.
/// Deployment region for dual-region providers operating separate China Mainland and International endpoints.
public enum AIProviderRegion: String, CaseIterable, Hashable, Sendable {
    case china
    case international

    public struct RegionEndpoints: Equatable, Sendable {
        public let llmBaseURL: String
        public let speechEndpoint: String?
        public let keyURL: URL
        public let hostLabel: String

        public init(llmBaseURL: String, speechEndpoint: String?, keyURL: URL, hostLabel: String) {
            self.llmBaseURL = llmBaseURL
            self.speechEndpoint = speechEndpoint
            self.keyURL = keyURL
            self.hostLabel = hostLabel
        }
    }

    public static func defaultRegion(forLocaleIdentifier id: String? = Locale.current.region?.identifier) -> AIProviderRegion {
        guard let raw = id?.trimmingCharacters(in: .whitespacesAndNewlines).uppercased(), !raw.isEmpty else {
            return .international
        }
        if raw == "CN" || raw.hasSuffix("_CN") || raw.hasSuffix("-CN") {
            return .china
        }
        return .international
    }

    public static func supportsDualRegion(providerID: String) -> Bool {
        switch providerID.lowercased() {
        case "zhipu", "moonshot", "aliyun", "dashscope", "minimax":
            return true
        default:
            return false
        }
    }

    public static func endpoints(for providerID: String, region: AIProviderRegion) -> RegionEndpoints? {
        switch (providerID.lowercased(), region) {
        case ("zhipu", .china):
            return RegionEndpoints(
                llmBaseURL: "https://open.bigmodel.cn/api/paas/v4",
                speechEndpoint: "https://open.bigmodel.cn/api/paas/v4/audio/transcriptions",
                keyURL: URL(string: "https://bigmodel.cn/usercenter/proj-mgmt/apikeys")!,
                hostLabel: "open.bigmodel.cn"
            )
        case ("zhipu", .international):
            return RegionEndpoints(
                llmBaseURL: "https://api.z.ai/api/paas/v4",
                speechEndpoint: "https://api.z.ai/api/paas/v4/audio/transcriptions",
                keyURL: URL(string: "https://z.ai/manage-apikey/apikey-list")!,
                hostLabel: "api.z.ai"
            )
        case ("moonshot", .china):
            return RegionEndpoints(
                llmBaseURL: "https://api.moonshot.cn/v1",
                speechEndpoint: nil,
                keyURL: URL(string: "https://platform.moonshot.cn/console/api-keys")!,
                hostLabel: "api.moonshot.cn"
            )
        case ("moonshot", .international):
            return RegionEndpoints(
                llmBaseURL: "https://api.moonshot.ai/v1",
                speechEndpoint: nil,
                keyURL: URL(string: "https://platform.kimi.ai/console/api-keys")!,
                hostLabel: "api.moonshot.ai"
            )
        case ("aliyun", .china), ("dashscope", .china):
            return RegionEndpoints(
                llmBaseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
                speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
                keyURL: URL(string: "https://bailian.console.aliyun.com/?tab=model#/api-key")!,
                hostLabel: "dashscope.aliyuncs.com"
            )
        case ("aliyun", .international), ("dashscope", .international):
            return RegionEndpoints(
                llmBaseURL: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                speechEndpoint: "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference",
                keyURL: URL(string: "https://modelstudio.console.alibabacloud.com/?tab=model#/api-key")!,
                hostLabel: "dashscope-intl.aliyuncs.com"
            )
        case ("minimax", .china):
            return RegionEndpoints(
                llmBaseURL: "https://api.minimaxi.com/v1",
                speechEndpoint: "https://api.minimaxi.com/v1/speech_to_text",
                keyURL: URL(string: "https://platform.minimaxi.com/user-center/basic-information/interface-key")!,
                hostLabel: "api.minimaxi.com"
            )
        case ("minimax", .international):
            return RegionEndpoints(
                llmBaseURL: "https://api.minimax.io/v1",
                speechEndpoint: "https://api.minimax.io/v1/speech_to_text",
                keyURL: URL(string: "https://platform.minimax.io/user-center/basic-information/interface-key")!,
                hostLabel: "api.minimax.io"
            )
        default:
            return nil
        }
    }

    public static func inferredRegion(
        providerID: String,
        llmBaseURL: String,
        speechEndpoint: String,
        defaultRegion: AIProviderRegion = .defaultRegion()
    ) -> AIProviderRegion {
        let combined = "\(llmBaseURL) \(speechEndpoint)".lowercased()
        switch providerID.lowercased() {
        case "zhipu":
            if combined.contains("api.z.ai") || combined.contains("z.ai") { return .international }
            if combined.contains("bigmodel.cn") { return .china }
        case "moonshot":
            if combined.contains("moonshot.ai") || combined.contains("kimi.ai") { return .international }
            if combined.contains("moonshot.cn") { return .china }
        case "aliyun", "dashscope":
            if combined.contains("dashscope-intl") || combined.contains("alibabacloud.com") { return .international }
            if combined.contains("dashscope.aliyuncs.com") { return .china }
        case "minimax":
            if combined.contains("minimax.io") { return .international }
            if combined.contains("minimaxi.com") { return .china }
        default:
            break
        }
        return defaultRegion
    }
}

public struct AIProviderEntry: Identifiable, Hashable, Sendable {
    public var id: String
    public var displayName: String
    public var glyph: String
    public var websiteDomain: String
    public var speechPresetID: String?
    public var llmPresetID: String?
    public var isSignIn: Bool
    public var supportsOAuthSignIn: Bool
    public var keyOptional: Bool
    public var keywords: [String]

    public init(
        id: String,
        displayName: String,
        glyph: String,
        websiteDomain: String,
        speechPresetID: String? = nil,
        llmPresetID: String? = nil,
        isSignIn: Bool = false,
        supportsOAuthSignIn: Bool = false,
        keyOptional: Bool = false,
        keywords: [String] = []
    ) {
        self.id = id
        self.displayName = displayName
        self.glyph = glyph
        self.websiteDomain = websiteDomain
        self.speechPresetID = speechPresetID
        self.llmPresetID = llmPresetID
        self.isSignIn = isSignIn
        self.supportsOAuthSignIn = supportsOAuthSignIn || isSignIn
        self.keyOptional = keyOptional
        self.keywords = keywords
    }

    public var capability: AIProviderCapability {
        switch (speechPresetID != nil, llmPresetID != nil) {
        case (true, true): return .speechAndLanguage
        case (true, false): return .speechOnly
        default: return .languageOnly
        }
    }

    public var isDualCapability: Bool {
        speechPresetID != nil && llmPresetID != nil
    }

    public var faviconURL: URL? {
        guard !websiteDomain.isEmpty,
              let encoded = websiteDomain.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) else {
            return nil
        }
        return URL(string: "https://www.google.com/s2/favicons?domain=\(encoded)&sz=64")
    }
}

/// Canonical catalog unifying Voxt's Speech (`speech_presets.json`) and Language
/// (`presets.json`) providers under one brand-level dimension.
public enum AIProviderCatalog {
    public static let codexSignIn = AIProviderEntry(
        id: "codex",
        displayName: "ChatGPT (OpenAI)",
        glyph: "OA",
        websiteDomain: "openai.com",
        speechPresetID: nil,
        llmPresetID: "codex",
        isSignIn: true,
        keywords: ["chatgpt", "openai", "codex", "oauth", "sign in", "登录"]
    )

    public static let apiProviders: [AIProviderEntry] = [
        // 9 Dual-Capability Providers (one shared API key unlocks both Speech & Language)
        AIProviderEntry(
            id: "openai",
            displayName: "OpenAI",
            glyph: "OA",
            websiteDomain: "openai.com",
            speechPresetID: "openai",
            llmPresetID: "openai",
            keywords: ["gpt", "whisper", "transcribe", "chatgpt"]
        ),
        AIProviderEntry(
            id: "openrouter",
            displayName: "OpenRouter",
            glyph: "OR",
            websiteDomain: "openrouter.ai",
            speechPresetID: "openrouter",
            llmPresetID: "openrouter",
            supportsOAuthSignIn: true,
            keywords: ["router", "gateway", "claude", "gemini", "gpt", "oauth", "sign in", "登录"]
        ),
        AIProviderEntry(
            id: "gemini",
            displayName: "Google Gemini",
            glyph: "Ge",
            websiteDomain: "gemini.google.com",
            speechPresetID: "gemini",
            llmPresetID: "gemini",
            keywords: ["google", "gemini", "aistudio", "谷歌"]
        ),
        AIProviderEntry(
            id: "aliyun",
            displayName: "Alibaba Cloud (Qwen)",
            glyph: "千",
            websiteDomain: "aliyun.com",
            speechPresetID: "aliyun",
            llmPresetID: "dashscope",
            keywords: ["qwen", "dashscope", "bailian", "阿里云", "通义", "百炼"]
        ),
        AIProviderEntry(
            id: "volcengine",
            displayName: "Volcengine (Doubao)",
            glyph: "豆",
            websiteDomain: "volcengine.com",
            speechPresetID: "doubao",
            llmPresetID: "volcengine",
            keywords: ["doubao", "ark", "bytedance", "豆包", "火山引擎"]
        ),
        AIProviderEntry(
            id: "zhipu",
            displayName: "Zhipu GLM",
            glyph: "智",
            websiteDomain: "bigmodel.cn",
            speechPresetID: "zhipu",
            llmPresetID: "zhipu",
            keywords: ["glm", "bigmodel", "智谱"]
        ),
        AIProviderEntry(
            id: "minimax",
            displayName: "MiniMax",
            glyph: "MM",
            websiteDomain: "minimaxi.com",
            speechPresetID: "minimax",
            llmPresetID: "minimax",
            keywords: ["hailuo", "minimax"]
        ),
        AIProviderEntry(
            id: "stepfun",
            displayName: "StepFun",
            glyph: "阶",
            websiteDomain: "stepfun.com",
            speechPresetID: "stepfun",
            llmPresetID: "stepfun",
            keywords: ["step", "阶跃星辰"]
        ),
        AIProviderEntry(
            id: "mimo",
            displayName: "Xiaomi MiMo",
            glyph: "Mi",
            websiteDomain: "xiaomimimo.com",
            speechPresetID: "mimo",
            llmPresetID: "mimo",
            keywords: ["xiaomi", "小米", "mimo"]
        ),

        // Speech-Only Providers
        AIProviderEntry(
            id: "soniox",
            displayName: "Soniox",
            glyph: "Sx",
            websiteDomain: "soniox.com",
            speechPresetID: "soniox",
            llmPresetID: nil,
            keywords: ["asr", "speech", "realtime", "diarization", "语音"]
        ),
        AIProviderEntry(
            id: "moss",
            displayName: "MOSS Speech",
            glyph: "Mo",
            websiteDomain: "mosi.cn",
            speechPresetID: "moss",
            llmPresetID: nil,
            keywords: ["mosi", "mtd", "diarize", "会议"]
        ),
        AIProviderEntry(
            id: "muse",
            displayName: "Meta Muse Voice",
            glyph: "Me",
            websiteDomain: "meta.ai",
            speechPresetID: "muse",
            llmPresetID: nil,
            keywords: ["meta", "muse", "asr"]
        ),
        AIProviderEntry(
            id: "siliconflow",
            displayName: "SiliconFlow",
            glyph: "SF",
            websiteDomain: "siliconflow.cn",
            speechPresetID: "siliconflow",
            llmPresetID: "siliconflow",
            keywords: ["硅基流动", "asr", "sensevoice", "deepseek", "qwen"]
        ),
        AIProviderEntry(
            id: "groq",
            displayName: "Groq",
            glyph: "Gq",
            websiteDomain: "groq.com",
            speechPresetID: "groq",
            llmPresetID: "groq",
            keywords: ["groq", "whisper", "fast", "llama"]
        ),
        AIProviderEntry(
            id: "mistral",
            displayName: "Mistral",
            glyph: "Ms",
            websiteDomain: "mistral.ai",
            speechPresetID: "mistral",
            llmPresetID: "mistral",
            keywords: ["mistral", "voxtral", "asr"]
        ),
        AIProviderEntry(
            id: "fireworks",
            displayName: "Fireworks AI",
            glyph: "Fw",
            websiteDomain: "fireworks.ai",
            speechPresetID: "fireworks",
            llmPresetID: "fireworks",
            keywords: ["fireworks", "whisper", "turbo", "deepseek"]
        ),

        // Language-Only Providers
        AIProviderEntry(
            id: "anthropic",
            displayName: "Anthropic",
            glyph: "Cl",
            websiteDomain: "anthropic.com",
            speechPresetID: nil,
            llmPresetID: "anthropic",
            keywords: ["claude", "haiku", "sonnet", "opus"]
        ),
        AIProviderEntry(
            id: "deepseek",
            displayName: "DeepSeek",
            glyph: "DS",
            websiteDomain: "deepseek.com",
            speechPresetID: nil,
            llmPresetID: "deepseek",
            keywords: ["深度求索", "deepseek"]
        ),
        AIProviderEntry(
            id: "xai",
            displayName: "xAI",
            glyph: "xA",
            websiteDomain: "x.ai",
            speechPresetID: nil,
            llmPresetID: "xai",
            keywords: ["grok", "xai"]
        ),
        AIProviderEntry(
            id: "moonshot",
            displayName: "Moonshot (Kimi)",
            glyph: "Ki",
            websiteDomain: "moonshot.cn",
            speechPresetID: nil,
            llmPresetID: "moonshot",
            keywords: ["kimi", "月之暗面"]
        ),
        AIProviderEntry(
            id: "together",
            displayName: "Together AI",
            glyph: "Tg",
            websiteDomain: "together.ai",
            speechPresetID: nil,
            llmPresetID: "together",
            keywords: ["together", "llama", "deepseek"]
        ),
        AIProviderEntry(
            id: "hunyuan",
            displayName: "Tencent Hunyuan",
            glyph: "混",
            websiteDomain: "hunyuan.tencent.com",
            speechPresetID: nil,
            llmPresetID: "hunyuan",
            keywords: ["tencent", "hunyuan", "腾讯", "混元"]
        ),
        AIProviderEntry(
            id: "ollama",
            displayName: "Ollama",
            glyph: "Ol",
            websiteDomain: "ollama.com",
            speechPresetID: nil,
            llmPresetID: "ollama",
            keyOptional: true,
            keywords: ["local", "self-hosted", "本地"]
        ),
        AIProviderEntry(
            id: "omlx",
            displayName: "oMLX",
            glyph: "ML",
            websiteDomain: "omlx.ai",
            speechPresetID: nil,
            llmPresetID: "omlx",
            keyOptional: true,
            keywords: ["mlx", "local", "mac", "本地"]
        ),
        AIProviderEntry(
            id: "lmstudio",
            displayName: "LM Studio",
            glyph: "LM",
            websiteDomain: "lmstudio.ai",
            speechPresetID: nil,
            llmPresetID: "lmstudio",
            keyOptional: true,
            keywords: ["local", "本地"]
        ),
    ]

    public static func allEntries() -> [AIProviderEntry] {
        [codexSignIn] + apiProviders
    }

    public static func entry(id: String) -> AIProviderEntry? {
        allEntries().first { $0.id == id }
    }

    public static func entry(forSpeechPreset id: String) -> AIProviderEntry? {
        let canonical = SavedProviderProfile.canonicalPreset(for: id)
        return apiProviders.first { $0.speechPresetID == canonical }
    }

    public static func entry(forLLMPreset id: String) -> AIProviderEntry? {
        let canonical = SavedProviderProfile.canonicalPreset(for: id)
        return allEntries().first { $0.llmPresetID == canonical }
    }

    public static func localizedDisplayName(for entry: AIProviderEntry) -> String {
        guard showsChinese else { return entry.displayName }
        switch entry.id {
        case "aliyun": return "阿里云（通义千问）"
        case "volcengine": return "火山引擎（豆包）"
        case "zhipu": return "智谱 GLM"
        case "stepfun": return "阶跃星辰"
        case "mimo": return "小米 MiMo"
        case "moss": return "MOSS 语音"
        case "siliconflow": return "硅基流动"
        case "moonshot": return "月之暗面（Kimi）"
        case "hunyuan": return "腾讯混元"
        default: return entry.displayName
        }
    }

    public static func filter(
        query: String,
        capability: AIProviderCapability = .all
    ) -> [AIProviderEntry] {
        let byCap = capability == .all ? apiProviders : apiProviders.filter { $0.capability == capability }
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !q.isEmpty else { return byCap }
        return byCap.filter { entry in
            entry.displayName.lowercased().contains(q)
                || entry.id.lowercased().contains(q)
                || entry.websiteDomain.lowercased().contains(q)
                || (entry.speechPresetID?.lowercased().contains(q) ?? false)
                || (entry.llmPresetID?.lowercased().contains(q) ?? false)
                || entry.keywords.contains(where: { $0.lowercased().contains(q) })
        }
    }
}
