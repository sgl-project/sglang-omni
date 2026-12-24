import Foundation

/// Lightweight, decoupled App Group hint shared between Main App and Keyboard Extension
/// via its own dedicated `update_hint.json` file (never shares locks or files with dictation).
public struct AppUpdateHint: Codable, Equatable, Sendable {
    public var latestBuild: Int
    public var minSupportedBuild: Int
    public var dismissedBuild: Int?
    public var lastCheckedAt: Date?

    public init(
        latestBuild: Int = 0,
        minSupportedBuild: Int = 0,
        dismissedBuild: Int? = nil,
        lastCheckedAt: Date? = nil
    ) {
        self.latestBuild = latestBuild
        self.minSupportedBuild = minSupportedBuild
        self.dismissedBuild = dismissedBuild
        self.lastCheckedAt = lastCheckedAt
    }

    /// Returns the offered build number when an update should be hinted for `currentBuild`,
    /// or `nil` when up to date or snoozed for this build.
    public func visibleBuild(forCurrentBuild currentBuild: Int) -> Int? {
        guard latestBuild > currentBuild, latestBuild > 0 else { return nil }
        let mandatory = minSupportedBuild > 0 && currentBuild < minSupportedBuild
        if !mandatory, dismissedBuild == latestBuild {
            return nil
        }
        return latestBuild
    }
}

/// Atomic, fail-silent file store for `update_hint.json` inside the shared App Group container.
public struct AppUpdateHintStore: Sendable {
    public static let updateURL = URL(string: "voxt://update")!

    public static func isUpdate(_ url: URL) -> Bool {
        url.scheme?.lowercased() == "voxt" && url.host?.lowercased() == "update"
    }

    private let fileURL: URL

    public init(directory: URL) {
        self.fileURL = directory.appendingPathComponent("update_hint.json")
    }

    /// Opens the store alongside a `DictationChannel` without sharing any dictation locks or files.
    public static func forChannel(_ channel: DictationChannel) -> AppUpdateHintStore {
        AppUpdateHintStore(directory: channel.directory)
    }

    /// Opens the store in the app's configured App Group container (if available).
    public static func shared(bundle: Bundle = .main) -> AppUpdateHintStore? {
        guard let group = bundle.object(forInfoDictionaryKey: "VoxtAppGroup") as? String,
              !group.isEmpty,
              let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group) else {
            return nil
        }
        return AppUpdateHintStore(directory: container)
    }

    public func load() -> AppUpdateHint? {
        guard let data = try? Data(contentsOf: fileURL), data.count <= 4096 else {
            return nil
        }
        return try? JSONDecoder().decode(AppUpdateHint.self, from: data)
    }

    public func save(_ hint: AppUpdateHint) {
        guard let data = try? JSONEncoder().encode(hint) else { return }
        try? FileManager.default.createDirectory(
            at: fileURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try? data.write(to: fileURL, options: .atomic)
    }

    /// Updates check metadata while preserving any prior `dismissedBuild`.
    public func recordCheck(latestBuild: Int, minSupportedBuild: Int, checkedAt: Date) {
        var existing = load() ?? AppUpdateHint()
        existing.latestBuild = latestBuild
        existing.minSupportedBuild = minSupportedBuild
        existing.lastCheckedAt = checkedAt
        save(existing)
    }

    /// Records that the user dismissed `build` (synced between Main App and Keyboard).
    public func recordDismissed(build: Int) {
        var existing = load() ?? AppUpdateHint()
        existing.dismissedBuild = build
        save(existing)
    }
}

/// Distribution channel selector mirrored cleanly in `VoxtBridge` (zero Go / zero VoxtKit dependency).
public enum UpdateProbeChannel: String, Sendable, Equatable {
    case testFlight = "testflight"
    case appStore = "appstore"

    public static func detect(receiptURL: URL? = Bundle.main.appStoreReceiptURL) -> UpdateProbeChannel {
        guard let receiptURL else { return .testFlight }
        return receiptURL.lastPathComponent == "sandboxReceipt" ? .testFlight : .appStore
    }
}

public enum IsolatedUpdateProbeError: Error, Sendable {
    case badStatus(Int)
    case responseTooLarge
    case timeout
}

/// Completely decoupled, fault-isolated background update probe for the Keyboard Extension.
///
/// Safety guarantees:
/// - Never shares `URLSession.shared`, locks, queues, or files with dictation/audio capture.
/// - Hard 32 KB streaming byte cap (protects the 48 MB keyboard extension Jetsam ceiling).
/// - Hard wall-clock deadline + `session.invalidateAndCancel()` teardown (immune to hung DNS/TCP).
/// - Shared 24-hour App Group throttle + process-local attempt cooldown (zero retry storms).
public actor IsolatedUpdateProbe {
    public static let defaultFeedURL = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
    public static let maxResponseBytes = 32 * 1024
    public static let defaultMinInterval: TimeInterval = 24 * 3600
    public static let defaultDeadline: Duration = .seconds(3)

    public typealias FetchHandler = @Sendable (URL, Int) async throws -> Data

    private struct MinimalFeed: Decodable {
        struct Channel: Decodable {
            let latestBuild: Int
            let minSupportedBuild: Int?
        }
        let schema: Int
        let testflight: Channel?
        let appstore: Channel?
    }

    private let feedURL: URL
    private let channel: UpdateProbeChannel
    private let fetch: FetchHandler
    private var lastAttemptedAt: Date?

    public init(
        feedURL: URL = IsolatedUpdateProbe.defaultFeedURL,
        channel: UpdateProbeChannel = UpdateProbeChannel.detect(),
        fetch: FetchHandler? = nil
    ) {
        self.feedURL = feedURL
        self.channel = channel
        self.fetch = fetch ?? Self.ephemeralBoundedFetch
    }

    /// Checks for a newer build ONLY if the shared `lastCheckedAt` is older than `minInterval`.
    /// Always fail-silent: returns the best known visible build (or `nil`) without throwing.
    public func probeIfStale(
        store: AppUpdateHintStore,
        currentBuild: Int,
        now: Date = Date(),
        minInterval: TimeInterval = IsolatedUpdateProbe.defaultMinInterval,
        deadline: Duration = IsolatedUpdateProbe.defaultDeadline
    ) async -> Int? {
        let cached = store.load()
        if let lastChecked = cached?.lastCheckedAt, now.timeIntervalSince(lastChecked) < minInterval {
            return cached?.visibleBuild(forCurrentBuild: currentBuild)
        }
        // Prevent offline sessions from repeatedly attempting on every keyboard open.
        if let lastAttemptedAt, now.timeIntervalSince(lastAttemptedAt) < 1800 {
            return cached?.visibleBuild(forCurrentBuild: currentBuild)
        }
        lastAttemptedAt = now

        guard !Task.isCancelled else {
            return cached?.visibleBuild(forCurrentBuild: currentBuild)
        }

        let feedURL = self.feedURL
        let fetch = self.fetch
        let maxBytes = Self.maxResponseBytes

        let data: Data? = await withTaskGroup(of: Data?.self) { group in
            group.addTask {
                do {
                    return try await fetch(feedURL, maxBytes)
                } catch {
                    return nil
                }
            }
            group.addTask {
                try? await Task.sleep(for: deadline)
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            return first
        }

        guard !Task.isCancelled,
              let data,
              data.count <= maxBytes,
              let decoded = try? JSONDecoder().decode(MinimalFeed.self, from: data),
              decoded.schema == 1 else {
            return cached?.visibleBuild(forCurrentBuild: currentBuild)
        }

        let selected = (channel == .testFlight) ? decoded.testflight : decoded.appstore
        let latestBuild = selected?.latestBuild ?? 0
        let minSupported = selected?.minSupportedBuild ?? 0
        store.recordCheck(latestBuild: latestBuild, minSupportedBuild: minSupported, checkedAt: now)
        return store.load()?.visibleBuild(forCurrentBuild: currentBuild)
    }

    /// Ephemeral, single-shot, 32 KB streaming-capped fetch that forcefully tears down its
    /// dedicated `URLSession` on completion, error, timeout, or task cancellation.
    @Sendable
    private static func ephemeralBoundedFetch(url: URL, maxBytes: Int) async throws -> Data {
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.waitsForConnectivity = false
        config.httpMaximumConnectionsPerHost = 1
        config.timeoutIntervalForRequest = 3
        config.timeoutIntervalForResource = 3

        let session = URLSession(configuration: config)
        var request = URLRequest(url: url)
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.timeoutInterval = 3

        return try await withTaskCancellationHandler {
            defer { session.invalidateAndCancel() }
            let (bytes, response) = try await session.bytes(for: request)
            guard let http = response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
                let code = (response as? HTTPURLResponse)?.statusCode ?? -1
                throw IsolatedUpdateProbeError.badStatus(code)
            }
            if http.expectedContentLength > Int64(maxBytes) {
                throw IsolatedUpdateProbeError.responseTooLarge
            }
            var buffer = Data()
            buffer.reserveCapacity(min(2048, maxBytes))
            for try await byte in bytes {
                try Task.checkCancellation()
                buffer.append(byte)
                if buffer.count > maxBytes {
                    throw IsolatedUpdateProbeError.responseTooLarge
                }
            }
            return buffer
        } onCancel: {
            session.invalidateAndCancel()
        }
    }
}
