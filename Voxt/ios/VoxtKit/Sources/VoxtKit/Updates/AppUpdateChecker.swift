import Foundation

/// Single source of truth for distribution-channel feature gating (App Store vs TestFlight / local).
/// Uses compile-time flag `VOXT_APP_STORE` or `VoxtDistributionChannel` in `Info.plist`, never
/// `sandboxReceipt`, because Apple App Review tests App Store submissions using sandbox accounts.
public enum AppReleasePolicy {
    /// Deterministic test override scoped to the current task.
    @TaskLocal public static var overrideIsAppStoreBuild: Bool? = nil

    public static var isAppStoreBuild: Bool {
        if let overrideIsAppStoreBuild {
            return overrideIsAppStoreBuild
        }
        #if VOXT_APP_STORE
        return true
        #else
        let raw = Bundle.main.object(forInfoDictionaryKey: "VoxtDistributionChannel") as? String
        return raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "appstore"
        #endif
    }

    /// Official App Store builds use only official APIs / official OAuth PKCE (e.g. OpenAI API key, OpenRouter OAuth).
    public static var allowsUnofficialCodexSignIn: Bool { !isAppStoreBuild }

    /// Official App Store builds never query an external custom update feed or link to TestFlight.
    public static var allowsExternalUpdateFeed: Bool { !isAppStoreBuild }
}

/// Identifies whether the installed app came from TestFlight (or local dev) vs App Store.
public enum AppDistributionChannel: String, Codable, Equatable, Sendable {
    case testFlight = "testflight"
    case appStore = "appstore"

    /// Detects the active distribution channel.
    /// Build-time App Store policy always wins (even when Apple App Review runs under `sandboxReceipt`).
    public static func detect(receiptURL: URL? = nil) -> AppDistributionChannel {
        if AppReleasePolicy.isAppStoreBuild {
            return .appStore
        }
        guard let receiptURL else { return .testFlight }
        if receiptURL.lastPathComponent == "sandboxReceipt" {
            return .testFlight
        }
        return .appStore
    }
}

/// Release metadata for one channel inside the remote JSON update feed.
public struct AppUpdateChannelRelease: Codable, Equatable, Sendable {
    public let latestVersion: String
    public let latestBuild: Int
    public let minSupportedBuild: Int
    public let publishedAt: String?
    public let updateURL: String
    public let fallbackURL: String?
    public let summary: [String: String]
    public let notes: [String: [String]]

    public init(
        latestVersion: String,
        latestBuild: Int,
        minSupportedBuild: Int = 0,
        publishedAt: String? = nil,
        updateURL: String,
        fallbackURL: String? = nil,
        summary: [String: String] = [:],
        notes: [String: [String]] = [:]
    ) {
        self.latestVersion = latestVersion
        self.latestBuild = latestBuild
        self.minSupportedBuild = minSupportedBuild
        self.publishedAt = publishedAt
        self.updateURL = updateURL
        self.fallbackURL = fallbackURL
        self.summary = summary
        self.notes = notes
    }

    private enum CodingKeys: String, CodingKey {
        case latestVersion
        case latestBuild
        case minSupportedBuild
        case publishedAt
        case updateURL
        case fallbackURL
        case summary
        case notes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        latestVersion = try c.decode(String.self, forKey: .latestVersion)
        latestBuild = try c.decode(Int.self, forKey: .latestBuild)
        minSupportedBuild = (try? c.decodeIfPresent(Int.self, forKey: .minSupportedBuild)) ?? 0
        publishedAt = try c.decodeIfPresent(String.self, forKey: .publishedAt)
        updateURL = try c.decode(String.self, forKey: .updateURL)
        fallbackURL = try c.decodeIfPresent(String.self, forKey: .fallbackURL)
        summary = (try? c.decodeIfPresent([String: String].self, forKey: .summary)) ?? [:]
        notes = (try? c.decodeIfPresent([String: [String]].self, forKey: .notes)) ?? [:]
    }

    /// Formatted `"1.0.0 (90)"` display string.
    public var versionDisplay: String {
        "\(latestVersion) (\(latestBuild))"
    }

    /// Picks the best localized one-line summary for the user's locale identifier.
    public func localizedSummary(for localeIdentifier: String) -> String {
        if let match = Self.resolve(in: summary, for: localeIdentifier), !match.isEmpty {
            return match
        }
        return localizedNotes(for: localeIdentifier).first ?? ""
    }

    /// Picks the best localized bullet list of changes for the user's locale identifier.
    public func localizedNotes(for localeIdentifier: String) -> [String] {
        Self.resolve(in: notes, for: localeIdentifier) ?? []
    }

    private static func resolve<T>(in map: [String: T], for localeIdentifier: String) -> T? {
        guard !map.isEmpty else { return nil }
        let normalized = localeIdentifier.replacingOccurrences(of: "_", with: "-").lowercased()
        let lowerMap = Dictionary(uniqueKeysWithValues: map.map { ($0.key.lowercased(), $0.value) })

        if let exact = lowerMap[normalized] {
            return exact
        }
        if normalized.hasPrefix("zh") {
            if normalized.contains("hant") || normalized.contains("-tw") || normalized.contains("-hk") || normalized.contains("-mo") {
                if let hant = lowerMap["zh-hant"] { return hant }
            }
            if let hans = lowerMap["zh-hans"] { return hans }
            if let zh = lowerMap["zh"] { return zh }
        }
        if let base = normalized.split(separator: "-").first.map(String.init),
           let baseMatch = lowerMap[base] {
            return baseMatch
        }
        return lowerMap["en"] ?? lowerMap["en-us"] ?? map.values.first
    }
}

/// Top-level JSON document served at `https://voxt-mobile.jingtao.io/updates/ios.json`.
public struct AppUpdateFeed: Codable, Equatable, Sendable {
    public let schema: Int
    public let testflight: AppUpdateChannelRelease?
    public let appstore: AppUpdateChannelRelease?

    public init(
        schema: Int = 1,
        testflight: AppUpdateChannelRelease?,
        appstore: AppUpdateChannelRelease?
    ) {
        self.schema = schema
        self.testflight = testflight
        self.appstore = appstore
    }

    public func release(for channel: AppDistributionChannel) -> AppUpdateChannelRelease? {
        switch channel {
        case .testFlight:
            return testflight
        case .appStore:
            return appstore
        }
    }
}

/// Result of comparing the current app binary against a decoded update feed.
public enum AppUpdateAvailability: Equatable, Sendable {
    case upToDate(currentVersion: String, currentBuild: Int)
    case updateAvailable(
        release: AppUpdateChannelRelease,
        channel: AppDistributionChannel,
        isMandatory: Bool,
        isBannerDismissed: Bool
    )

    public var availableRelease: AppUpdateChannelRelease? {
        switch self {
        case .upToDate:
            return nil
        case .updateAvailable(let release, _, _, _):
            return release
        }
    }

    public var channel: AppDistributionChannel? {
        switch self {
        case .upToDate:
            return nil
        case .updateAvailable(_, let channel, _, _):
            return channel
        }
    }

    /// True when the remote feed marks the current build below `minSupportedBuild`.
    public var isMandatory: Bool {
        if case .updateAvailable(_, _, let isMandatory, _) = self {
            return isMandatory
        }
        return false
    }

    /// True when the non-intrusive Home card should be shown (always true for mandatory updates).
    public var shouldShowBanner: Bool {
        switch self {
        case .upToDate:
            return false
        case .updateAvailable(_, _, let isMandatory, let isBannerDismissed):
            return isMandatory || !isBannerDismissed
        }
    }
}

/// Pure, deterministic evaluator comparing installed build/version with the remote feed.
public enum AppUpdateEvaluator {
    public static func evaluate(
        feed: AppUpdateFeed,
        channel: AppDistributionChannel,
        currentVersion: String,
        currentBuild: Int,
        dismissedBuild: Int?
    ) -> AppUpdateAvailability {
        guard feed.schema == 1,
              let release = feed.release(for: channel),
              release.latestBuild > 0 else {
            return .upToDate(currentVersion: currentVersion, currentBuild: currentBuild)
        }

        let isNewerBuild = release.latestBuild > currentBuild
        let isNewerSameBuildVersion = release.latestBuild == currentBuild
            && compareSemanticVersions(release.latestVersion, currentVersion) == .orderedDescending

        guard isNewerBuild || isNewerSameBuildVersion else {
            return .upToDate(currentVersion: currentVersion, currentBuild: currentBuild)
        }

        let isMandatory = release.minSupportedBuild > 0 && currentBuild < release.minSupportedBuild
        let isBannerDismissed = !isMandatory && dismissedBuild == release.latestBuild
        return .updateAvailable(
            release: release,
            channel: channel,
            isMandatory: isMandatory,
            isBannerDismissed: isBannerDismissed
        )
    }

    public static func compareSemanticVersions(_ lhs: String, _ rhs: String) -> ComparisonResult {
        let a = lhs.split(separator: ".").map { Int($0) ?? 0 }
        let b = rhs.split(separator: ".").map { Int($0) ?? 0 }
        let count = max(a.count, b.count)
        for i in 0..<count {
            let av = i < a.count ? a[i] : 0
            let bv = i < b.count ? b[i] : 0
            if av != bv {
                return av < bv ? .orderedAscending : .orderedDescending
            }
        }
        return .orderedSame
    }
}

/// UI-facing fetch lifecycle for the in-app update checker.
public enum AppUpdateFetchState: Equatable, Sendable {
    case idle
    case checking
    case checked(AppUpdateAvailability, checkedAt: Date)
    case failed(String)

    public var availability: AppUpdateAvailability? {
        if case .checked(let availability, _) = self {
            return availability
        }
        return nil
    }
}

/// Lightweight, throttled JSON update checker for TestFlight & App Store builds.
public actor AppUpdateChecker {
    public static let defaultFeedURL = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
    public static let defaultMinimumAutoInterval: TimeInterval = 30 * 60
    public static let dismissedBuildDefaultsKey = "voxt.updates.dismissedBuild"
    public static let lastCheckedDefaultsKey = "voxt.updates.lastCheckedAt"
    public static let nextAutoRetryDefaultsKey = "voxt.updates.nextAutoRetryAt"
    public static let failureCountDefaultsKey = "voxt.updates.consecutiveFailures"

    public static func failureBackoffInterval(forFailureCount count: Int) -> TimeInterval {
        switch count {
        case ..<1: return 0
        case 1: return 15 * 60
        case 2: return 60 * 60
        default: return 6 * 3600
        }
    }

    public typealias FetchHandler = @Sendable (URL) async throws -> (Data, HTTPURLResponse)

    private static let ephemeralSession: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 4
        config.timeoutIntervalForResource = 6
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        return URLSession(configuration: config)
    }()

    private let feedURL: URL
    private let channel: AppDistributionChannel
    private let currentVersion: String
    private let currentBuild: Int
    private let minimumAutoInterval: TimeInterval
    private let fetch: FetchHandler

    private var lastCheckedAt: Date?
    private var lastFeed: AppUpdateFeed?
    private var consecutiveFailures: Int
    private var nextAllowedAutoAttemptAt: Date?
    private var inFlight: Bool = false

    public init(
        feedURL: URL = AppUpdateChecker.defaultFeedURL,
        channel: AppDistributionChannel = AppDistributionChannel.detect(),
        currentVersion: String = (Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String) ?? "1.0.0",
        currentBuild: Int = Int((Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String) ?? "0") ?? 0,
        minimumAutoInterval: TimeInterval = AppUpdateChecker.defaultMinimumAutoInterval,
        lastCheckedAt: Date? = nil,
        consecutiveFailures: Int = 0,
        nextAllowedAutoAttemptAt: Date? = nil,
        fetch: FetchHandler? = nil
    ) {
        self.feedURL = feedURL
        self.channel = channel
        self.currentVersion = currentVersion
        self.currentBuild = currentBuild
        self.minimumAutoInterval = minimumAutoInterval
        self.lastCheckedAt = lastCheckedAt
        self.consecutiveFailures = max(0, consecutiveFailures)
        self.nextAllowedAutoAttemptAt = nextAllowedAutoAttemptAt
        self.fetch = fetch ?? Self.defaultFetch
    }

    public func backoffSnapshot() -> (consecutiveFailures: Int, nextAllowedAutoAttemptAt: Date?) {
        (consecutiveFailures, nextAllowedAutoAttemptAt)
    }

    /// Runs a throttled automatic check or an immediate manual check against the update feed.
    public func check(
        manual: Bool,
        now: Date = Date(),
        dismissedBuild: Int?
    ) async -> AppUpdateFetchState {
        if !manual {
            if inFlight {
                return .idle
            }
            if let nextAllowedAutoAttemptAt, now < nextAllowedAutoAttemptAt {
                if let lastFeed, let lastCheckedAt {
                    let eval = AppUpdateEvaluator.evaluate(
                        feed: lastFeed,
                        channel: channel,
                        currentVersion: currentVersion,
                        currentBuild: currentBuild,
                        dismissedBuild: dismissedBuild
                    )
                    return .checked(eval, checkedAt: lastCheckedAt)
                }
                return .idle
            }
            if let lastCheckedAt, now.timeIntervalSince(lastCheckedAt) < minimumAutoInterval {
                if let lastFeed {
                    let eval = AppUpdateEvaluator.evaluate(
                        feed: lastFeed,
                        channel: channel,
                        currentVersion: currentVersion,
                        currentBuild: currentBuild,
                        dismissedBuild: dismissedBuild
                    )
                    return .checked(eval, checkedAt: lastCheckedAt)
                }
                return .idle
            }
        }

        inFlight = true
        defer { inFlight = false }

        do {
            let (data, response) = try await fetch(feedURL)
            guard (200...299).contains(response.statusCode) else {
                consecutiveFailures += 1
                nextAllowedAutoAttemptAt = now.addingTimeInterval(Self.failureBackoffInterval(forFailureCount: consecutiveFailures))
                return .failed("HTTP \(response.statusCode)")
            }
            let feed = try JSONDecoder().decode(AppUpdateFeed.self, from: data)
            self.lastFeed = feed
            self.lastCheckedAt = now
            self.consecutiveFailures = 0
            self.nextAllowedAutoAttemptAt = nil
            let availability = AppUpdateEvaluator.evaluate(
                feed: feed,
                channel: channel,
                currentVersion: currentVersion,
                currentBuild: currentBuild,
                dismissedBuild: dismissedBuild
            )
            return .checked(availability, checkedAt: now)
        } catch {
            consecutiveFailures += 1
            nextAllowedAutoAttemptAt = now.addingTimeInterval(Self.failureBackoffInterval(forFailureCount: consecutiveFailures))
            return .failed(error.localizedDescription)
        }
    }

    /// Re-evaluates the last fetched feed locally (for example after dismissing a build) without hitting the network.
    public func reevaluate(dismissedBuild: Int?) -> AppUpdateFetchState? {
        guard let lastFeed, let lastCheckedAt else { return nil }
        let availability = AppUpdateEvaluator.evaluate(
            feed: lastFeed,
            channel: channel,
            currentVersion: currentVersion,
            currentBuild: currentBuild,
            dismissedBuild: dismissedBuild
        )
        return .checked(availability, checkedAt: lastCheckedAt)
    }

    private static func defaultFetch(_ url: URL) async throws -> (Data, HTTPURLResponse) {
        var req = URLRequest(url: url)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = 4
        let (data, response) = try await ephemeralSession.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw URLError(.badServerResponse)
        }
        return (data, http)
    }
}
