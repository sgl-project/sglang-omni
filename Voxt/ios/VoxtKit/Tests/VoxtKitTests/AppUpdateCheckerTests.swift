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
}
