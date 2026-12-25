import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite("AppUpdateChecker")
struct AppUpdateCheckerTests {
    private static let sampleFeedJSON = """
    {
      "schema": 1,
      "testflight": {
        "latestVersion": "1.0.0",
        "latestBuild": 90,
        "minSupportedBuild": 80,
        "publishedAt": "2026-12-17T03:00:00Z",
        "updateURL": "itms-beta://",
        "fallbackURL": "https://testflight.apple.com/join/kk346nN4",
        "summary": {
          "en": "Live Activity controls, Dictionary advanced options, and multi-model slots",
          "zh-Hans": "新增灵动岛后台录音控制、词典高级选项与多模型配置"
        },
        "notes": {
          "en": [
            "Dynamic Island & Lock Screen Live Activity for background recording",
            "Dictionary advanced options with speech context and cleanup rules"
          ],
          "zh-Hans": [
            "灵动岛与锁屏实时活动：主 App 后台录音时可直接停止或取消",
            "词典高级选项：支持配置识别上下文与校对规则"
          ]
        }
      },
      "appstore": {
        "latestVersion": "1.1.0",
        "latestBuild": 100,
        "updateURL": "https://apps.apple.com/app/id6825204480",
        "summary": { "en": "App Store release" },
        "notes": { "en": ["Initial App Store launch"] }
      }
    }
    """

    @Test func detectsTestFlightVsAppStoreChannelFromReceiptURL() {
        let sandbox = URL(fileURLWithPath: "/private/var/mobile/Containers/Data/Application/123/StoreKit/sandboxReceipt")
        let prod = URL(fileURLWithPath: "/private/var/mobile/Containers/Data/Application/123/StoreKit/receipt")
        #expect(AppDistributionChannel.detect(receiptURL: sandbox) == .testFlight)
        #expect(AppDistributionChannel.detect(receiptURL: nil) == .testFlight)
        #expect(AppDistributionChannel.detect(receiptURL: prod) == .appStore)
    }

    @Test func evaluatesNewerBuildAsUpdateAvailableAndRespectsDismissalPerBuild() throws {
        let feed = try JSONDecoder().decode(AppUpdateFeed.self, from: Data(Self.sampleFeedJSON.utf8))

        // Build 89 < 90, not dismissed -> banner visible
        let active = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            dismissedBuild: nil
        )
        #expect(active.shouldShowBanner == true)
        #expect(active.availableRelease?.latestBuild == 90)

        // User tapped "Later" on build 90 -> banner hidden, but release still available in Settings
        let dismissed = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            dismissedBuild: 90
        )
        #expect(dismissed.shouldShowBanner == false)
        #expect(dismissed.availableRelease?.latestBuild == 90)

        // Previously dismissed build 89 does NOT suppress build 90
        let olderDismissed = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 88,
            dismissedBuild: 89
        )
        #expect(olderDismissed.shouldShowBanner == true)

        // Build 79 < minSupportedBuild (80) -> mandatory, overrides dismissal
        let mandatory = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 79,
            dismissedBuild: 90
        )
        #expect(mandatory.shouldShowBanner == true)
        if case .updateAvailable(_, _, let isMandatory, _) = mandatory {
            #expect(isMandatory == true)
        } else {
            Issue.record("Expected updateAvailable for build below minSupportedBuild")
        }

        // Build 90 == 90 or 91 > 90 -> up to date
        let equal = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 90,
            dismissedBuild: nil
        )
        #expect(equal.shouldShowBanner == false)
        #expect(equal.availableRelease == nil)

        let ahead = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 95,
            dismissedBuild: nil
        )
        #expect(ahead.availableRelease == nil)
    }

    @Test func selectsChannelSeparatelyAndFallsBackWhenAppStoreNull() throws {
        let feed = try JSONDecoder().decode(AppUpdateFeed.self, from: Data(Self.sampleFeedJSON.utf8))
        let appStoreEval = AppUpdateEvaluator.evaluate(
            feed: feed,
            channel: .appStore,
            currentVersion: "1.0.0",
            currentBuild: 90,
            dismissedBuild: nil
        )
        #expect(appStoreEval.availableRelease?.latestBuild == 100)

        let nullAppStoreJSON = """
        {
          "schema": 1,
          "testflight": {
            "latestVersion": "1.0.0",
            "latestBuild": 90,
            "updateURL": "itms-beta://",
            "notes": { "en": ["Fix"] }
          },
          "appstore": null
        }
        """
        let feed2 = try JSONDecoder().decode(AppUpdateFeed.self, from: Data(nullAppStoreJSON.utf8))
        let noAppStore = AppUpdateEvaluator.evaluate(
            feed: feed2,
            channel: .appStore,
            currentVersion: "1.0.0",
            currentBuild: 89,
            dismissedBuild: nil
        )
        #expect(noAppStore.availableRelease == nil)
    }

    @Test func localizesSummaryAndNotesWithChineseAndEnglishFallback() throws {
        let feed = try JSONDecoder().decode(AppUpdateFeed.self, from: Data(Self.sampleFeedJSON.utf8))
        let rel = try #require(feed.testflight)

        #expect(rel.localizedSummary(for: "zh-Hans-CN").contains("灵动岛"))
        #expect(rel.localizedSummary(for: "zh_CN").contains("灵动岛"))
        #expect(rel.localizedSummary(for: "zh-Hant").contains("灵动岛"))
        #expect(rel.localizedSummary(for: "en-US").contains("Live Activity"))
        #expect(rel.localizedSummary(for: "ja-JP").contains("Live Activity"))

        #expect(rel.localizedNotes(for: "zh-Hans").count == 2)
        #expect(rel.localizedNotes(for: "zh-Hans").first?.contains("灵动岛") == true)
        #expect(rel.localizedNotes(for: "en").first?.contains("Dynamic Island") == true)
    }

    @Test func handlesThrottlingManualBypassAndNetworkErrorsCleanly() async {
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() {
                lock.lock()
                value += 1
                lock.unlock()
            }
            var count: Int {
                lock.lock()
                defer { lock.unlock() }
                return value
            }
        }
        let counter = Counter()
        let url = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
        let okResponse = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let payload = Data(Self.sampleFeedJSON.utf8)

        let checker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            minimumAutoInterval: 4 * 3600,
            fetch: { _ in
                counter.increment()
                return (payload, okResponse)
            }
        )

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        // First auto check runs
        let r1 = await checker.check(manual: false, now: t0, dismissedBuild: nil)
        #expect(counter.count == 1)
        if case .checked(let avail, _) = r1 {
            #expect(avail.availableRelease?.latestBuild == 90)
        } else {
            Issue.record("Expected checked state on first fetch")
        }

        // Second auto check 10 minutes later is throttled (no extra network call)
        _ = await checker.check(manual: false, now: t0.addingTimeInterval(600), dismissedBuild: nil)
        #expect(counter.count == 1)

        // Manual check bypasses throttle immediately
        _ = await checker.check(manual: true, now: t0.addingTimeInterval(600), dismissedBuild: nil)
        #expect(counter.count == 2)

        // Auto check after > 4 hours runs again
        _ = await checker.check(manual: false, now: t0.addingTimeInterval(4 * 3600 + 601), dismissedBuild: nil)
        #expect(counter.count == 3)

        // HTTP 500 or malformed JSON returns `.failed` without crashing
        let badResp = HTTPURLResponse(url: url, statusCode: 503, httpVersion: nil, headerFields: nil)!
        let failingChecker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            fetch: { _ in (Data("not json".utf8), badResp) }
        )
        let failed = await failingChecker.check(manual: true, now: t0, dismissedBuild: nil)
        if case .failed = failed {
            // expected
        } else {
            Issue.record("Expected .failed state for HTTP 503")
        }
    }

    @Test func feedbackLinkPointsToJingtaoXProfile() {
        #expect(AppUpdateOpener.feedbackURL.absoluteString == "https://x.com/thejingtao")
    }

    @Test func defaultMinimumAutoIntervalIsThirtyMinutes() async {
        #expect(AppUpdateChecker.defaultMinimumAutoInterval == 30 * 60)

        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var value = 0
            func increment() {
                lock.lock()
                value += 1
                lock.unlock()
            }
            var count: Int {
                lock.lock()
                defer { lock.unlock() }
                return value
            }
        }
        let counter = Counter()
        let url = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
        let okResponse = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let payload = Data(Self.sampleFeedJSON.utf8)

        let checker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            fetch: { _ in
                counter.increment()
                return (payload, okResponse)
            }
        )
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        _ = await checker.check(manual: false, now: t0, dismissedBuild: nil)
        #expect(counter.count == 1)
        _ = await checker.check(manual: false, now: t0.addingTimeInterval(15 * 60), dismissedBuild: nil)
        #expect(counter.count == 1)
        _ = await checker.check(manual: false, now: t0.addingTimeInterval(31 * 60), dismissedBuild: nil)
        #expect(counter.count == 2)
    }

    @MainActor
    @Test func mandatoryUpdateAutoPresentsAndCannotBeDismissed() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mandatory-upd-\(UUID().uuidString)")
        let suite = "voxt.mandatory.upd.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }

        let url = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
        let okResponse = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let mandatoryJSON = """
        {
          "schema": 1,
          "testflight": {
            "latestVersion": "1.0.0",
            "latestBuild": 144,
            "minSupportedBuild": 144,
            "updateURL": "itms-beta://",
            "fallbackURL": "https://testflight.apple.com/join/kk346nN4",
            "summary": { "en": "Critical fix required." },
            "notes": { "en": ["Please update to Build 144."] }
          },
          "appstore": null
        }
        """
        let checker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 142,
            fetch: { _ in (Data(mandatoryJSON.utf8), okResponse) }
        )
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            updateChecker: checker,
            microphoneAllowed: { true }
        )

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        await model.checkForAppUpdatesIfNeeded(now: t0)
        #expect(model.isAppUpdateMandatory == true)
        #expect(model.showAppUpdateSheet == true)
        #expect(model.appUpdateState.availability?.isMandatory == true)

        model.dismissAppUpdateBanner()
        #expect(model.showAppUpdateSheet == true)
        #expect(model.shouldShowUpdateBanner == true)
        #expect(defaults.object(forKey: AppUpdateChecker.dismissedBuildDefaultsKey) == nil)

        // Structural guards for non-dismissible mandatory UI.
        let testFile = URL(fileURLWithPath: #filePath)
        let uiDir = testFile
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VoxtUI")
        let updateViews = try String(contentsOf: uiDir.appendingPathComponent("AppUpdateViews.swift"), encoding: .utf8)
        let rootView = try String(contentsOf: uiDir.appendingPathComponent("RootView.swift"), encoding: .utf8)
        #expect(updateViews.contains(".interactiveDismissDisabled(model.isAppUpdateMandatory)"))
        #expect(updateViews.contains("L(\"Update required\")"))
        #expect(rootView.contains("model.isAppUpdateMandatory"))
    }

    @Test func autoCheckAppliesExponentialBackoffOnFailureAndResetsOnManualOrSuccess() async {
        final class State: @unchecked Sendable {
            private let lock = NSLock()
            var count = 0
            var shouldFail = true
            func next() -> Bool {
                lock.lock()
                defer { lock.unlock() }
                count += 1
                return shouldFail
            }
            var calls: Int {
                lock.lock()
                defer { lock.unlock() }
                return count
            }
            func setFail(_ fail: Bool) {
                lock.lock()
                shouldFail = fail
                lock.unlock()
            }
        }
        let state = State()
        let url = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
        let okResponse = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let payload = Data(Self.sampleFeedJSON.utf8)

        let checker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            fetch: { _ in
                if state.next() {
                    throw URLError(.cannotConnectToHost)
                }
                return (payload, okResponse)
            }
        )

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        // Failure #1 -> 15 min backoff
        let r1 = await checker.check(manual: false, now: t0, dismissedBuild: nil)
        if case .failed = r1 {} else { Issue.record("Expected failure #1") }
        #expect(state.calls == 1)
        let b1 = await checker.backoffSnapshot()
        #expect(b1.consecutiveFailures == 1)
        #expect(b1.nextAllowedAutoAttemptAt == t0.addingTimeInterval(15 * 60))

        // Inside 15 min -> skipped silently
        let r1Skip = await checker.check(manual: false, now: t0.addingTimeInterval(5 * 60), dismissedBuild: nil)
        #expect(r1Skip == .idle)
        #expect(state.calls == 1)

        // Failure #2 -> 60 min backoff
        let t1 = t0.addingTimeInterval(16 * 60)
        _ = await checker.check(manual: false, now: t1, dismissedBuild: nil)
        #expect(state.calls == 2)
        let b2 = await checker.backoffSnapshot()
        #expect(b2.consecutiveFailures == 2)
        #expect(b2.nextAllowedAutoAttemptAt == t1.addingTimeInterval(60 * 60))

        // Inside 60 min -> skipped
        _ = await checker.check(manual: false, now: t1.addingTimeInterval(30 * 60), dismissedBuild: nil)
        #expect(state.calls == 2)

        // Failure #3 -> 6 hr backoff
        let t2 = t1.addingTimeInterval(61 * 60)
        _ = await checker.check(manual: false, now: t2, dismissedBuild: nil)
        #expect(state.calls == 3)
        let b3 = await checker.backoffSnapshot()
        #expect(b3.consecutiveFailures == 3)
        #expect(b3.nextAllowedAutoAttemptAt == t2.addingTimeInterval(6 * 3600))

        // Inside 6 hr -> skipped
        _ = await checker.check(manual: false, now: t2.addingTimeInterval(2 * 3600), dismissedBuild: nil)
        #expect(state.calls == 3)

        // Manual check bypasses backoff and resets failure state on success
        state.setFail(false)
        let t3 = t2.addingTimeInterval(2 * 3600)
        let recovered = await checker.check(manual: true, now: t3, dismissedBuild: nil)
        if case .checked = recovered {} else { Issue.record("Expected .checked after manual recovery") }
        #expect(state.calls == 4)
        let bReset = await checker.backoffSnapshot()
        #expect(bReset.consecutiveFailures == 0)
        #expect(bReset.nextAllowedAutoAttemptAt == nil)
    }

    @MainActor
    @Test func autoCheckDeduplicatesInFlightRequestsAndSkipsDuringActiveSession() async throws {
        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            var count = 0
            func inc() { lock.lock(); count += 1; lock.unlock() }
            var value: Int { lock.lock(); defer { lock.unlock() }; return count }
        }
        let counter = Counter()
        let url = URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!
        let okResponse = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: nil)!
        let payload = Data(Self.sampleFeedJSON.utf8)

        let slowChecker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 89,
            fetch: { _ in
                counter.inc()
                try await Task.sleep(for: .milliseconds(80))
                return (payload, okResponse)
            }
        )
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        async let a = slowChecker.check(manual: false, now: t0, dismissedBuild: nil)
        async let b = slowChecker.check(manual: false, now: t0, dismissedBuild: nil)
        _ = await (a, b)
        #expect(counter.value == 1)

        // AppModel skips auto-check while actively recording, and fails silently when idle & unreachable.
        let failCounter = Counter()
        let failingChecker = AppUpdateChecker(
            feedURL: url,
            channel: .testFlight,
            currentVersion: "1.0.0",
            currentBuild: 142,
            fetch: { _ in
                failCounter.inc()
                throw URLError(.timedOut)
            }
        )
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-upd-res-\(UUID().uuidString)")
        let suite = "voxt.upd.res.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer {
            try? FileManager.default.removeItem(at: dir)
            defaults.removePersistentDomain(forName: suite)
        }
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            defaults: defaults,
            updateChecker: failingChecker,
            microphoneAllowed: { true }
        )
        await model.session.start()
        #expect(model.session.state == .recording)
        await model.checkForAppUpdatesIfNeeded(now: t0)
        #expect(failCounter.value == 0)
        model.session.cancel()

        await model.checkForAppUpdatesIfNeeded(now: t0)
        #expect(failCounter.value == 1)
        if case .failed = model.appUpdateState {
            Issue.record("Auto update failure must stay silent (fail-open)")
        }
        #expect(defaults.integer(forKey: AppUpdateChecker.failureCountDefaultsKey) == 1)
        #expect(defaults.object(forKey: AppUpdateChecker.nextAutoRetryDefaultsKey) as? Date != nil)
    }
}
