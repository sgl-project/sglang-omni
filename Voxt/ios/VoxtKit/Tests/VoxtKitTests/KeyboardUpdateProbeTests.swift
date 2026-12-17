import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard

@Suite("KeyboardUpdateProbe")
struct KeyboardUpdateProbeTests {
    private static let feed90JSON = """
    {
      "schema": 1,
      "testflight": {
        "latestVersion": "1.0.0",
        "latestBuild": 90,
        "minSupportedBuild": 0,
        "updateURL": "itms-beta://"
      },
      "appstore": null
    }
    """

    private func tempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-kb-update-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test func storePersistsAndClearsAutomaticallyWhenBuildUpgrades() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppUpdateHintStore(directory: dir)

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        store.save(AppUpdateHint(latestBuild: 90, minSupportedBuild: 0, dismissedBuild: nil, lastCheckedAt: t0))

        #expect(store.load()?.visibleBuild(forCurrentBuild: 89) == 90)
        // Upgrading keyboard binary immediately clears the hint without waiting for Main App
        #expect(store.load()?.visibleBuild(forCurrentBuild: 90) == nil)
        #expect(store.load()?.visibleBuild(forCurrentBuild: 91) == nil)

        // Dismissing build 90 suppresses 90, NOT 91
        store.recordDismissed(build: 90)
        #expect(store.load()?.visibleBuild(forCurrentBuild: 89) == nil)

        store.recordCheck(latestBuild: 91, minSupportedBuild: 0, checkedAt: t0.addingTimeInterval(3600))
        #expect(store.load()?.visibleBuild(forCurrentBuild: 89) == 91)

        // Mandatory build overrides dismissal
        store.recordDismissed(build: 91)
        store.recordCheck(latestBuild: 91, minSupportedBuild: 90, checkedAt: t0.addingTimeInterval(7200))
        #expect(store.load()?.visibleBuild(forCurrentBuild: 89) == 91)
    }

    @Test func probeRespects24HourSharedThrottleAndMakesZeroNetworkCallsWhenFresh() async throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppUpdateHintStore(directory: dir)
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        // Main App checked at t0
        store.save(AppUpdateHint(latestBuild: 90, minSupportedBuild: 0, dismissedBuild: nil, lastCheckedAt: t0))

        final class Counter: @unchecked Sendable {
            private let lock = NSLock()
            private var n = 0
            func inc() { lock.lock(); n += 1; lock.unlock() }
            var value: Int { lock.lock(); defer { lock.unlock() }; return n }
        }
        let calls = Counter()

        let probe = IsolatedUpdateProbe(
            feedURL: URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!,
            channel: .testFlight,
            fetch: { _, _ in
                calls.inc()
                return Data(Self.feed90JSON.utf8)
            }
        )

        // 6 hours later -> strictly throttled, 0 network calls, returns cached build 90
        let fresh = await probe.probeIfStale(
            store: store,
            currentBuild: 89,
            now: t0.addingTimeInterval(6 * 3600),
            minInterval: 24 * 3600,
            deadline: .seconds(1)
        )
        #expect(calls.value == 0)
        #expect(fresh == 90)

        // 25 hours later -> stale, executes 1 network call
        let stale = await probe.probeIfStale(
            store: store,
            currentBuild: 89,
            now: t0.addingTimeInterval(25 * 3600),
            minInterval: 24 * 3600,
            deadline: .seconds(1)
        )
        #expect(calls.value == 1)
        #expect(stale == 90)
    }

    @Test func probeEnforcesHardDeadlineAgainstHungServer() async throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppUpdateHintStore(directory: dir)

        let probe = IsolatedUpdateProbe(
            feedURL: URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!,
            channel: .testFlight,
            fetch: { _, _ in
                // Simulate a server black-holing TCP packets for 30 seconds
                try await Task.sleep(for: .seconds(30))
                return Data(Self.feed90JSON.utf8)
            }
        )

        let start = ContinuousClock.now
        let result = await probe.probeIfStale(
            store: store,
            currentBuild: 89,
            now: Date(),
            minInterval: 24 * 3600,
            deadline: .milliseconds(80)
        )
        let elapsed = start.duration(to: .now)

        #expect(result == nil)
        #expect(elapsed < .milliseconds(500))
    }

    @Test func probeRejectsOversizedCaptivePortalPayloadAbove32KB() async throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppUpdateHintStore(directory: dir)

        let hugePayload = Data(repeating: 0x41, count: IsolatedUpdateProbe.maxResponseBytes + 4096)
        let probe = IsolatedUpdateProbe(
            feedURL: URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!,
            channel: .testFlight,
            fetch: { _, maxBytes in
                guard hugePayload.count <= maxBytes else {
                    throw IsolatedUpdateProbeError.responseTooLarge
                }
                return hugePayload
            }
        )

        let result = await probe.probeIfStale(
            store: store,
            currentBuild: 89,
            now: Date(),
            minInterval: 24 * 3600,
            deadline: .seconds(1)
        )
        #expect(result == nil)
        #expect(store.load() == nil)
    }

    @Test func probeCancellationAbortsImmediatelyMidFlight() async throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = AppUpdateHintStore(directory: dir)

        let probe = IsolatedUpdateProbe(
            feedURL: URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!,
            channel: .testFlight,
            fetch: { _, _ in
                try await Task.sleep(for: .seconds(30))
                return Data(Self.feed90JSON.utf8)
            }
        )

        let start = ContinuousClock.now
        let task = Task {
            await probe.probeIfStale(
                store: store,
                currentBuild: 89,
                now: Date(),
                minInterval: 24 * 3600,
                deadline: .seconds(10)
            )
        }
        try? await Task.sleep(for: .milliseconds(25))
        task.cancel()
        let result = await task.value
        let elapsed = start.duration(to: .now)

        #expect(result == nil)
        #expect(elapsed < .milliseconds(400))
    }

    @Test func deepLinkRecognizesUpdateURLWithoutConflictingWithHistoryOrDictation() {
        #expect(AppUpdateHintStore.isUpdate(AppUpdateHintStore.updateURL) == true)
        #expect(AppUpdateHintStore.isUpdate(DictationChannel.historyURL) == false)
        #expect(AppUpdateHintStore.isUpdate(DictationChannel.startURL) == false)
        #expect(AppUpdateHintStore.isUpdate(DictationChannel.appURL) == false)
    }

    @Test @MainActor func tapToRecordIsCompletelyDecoupledFromHungUpdateProbe() async throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "test-kb-update-\(UUID().uuidString)")
        try channel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))

        let store = AppUpdateHintStore(directory: dir)
        store.save(AppUpdateHint(latestBuild: 90, minSupportedBuild: 0, dismissedBuild: nil, lastCheckedAt: nil))

        let hungProbe = IsolatedUpdateProbe(
            feedURL: URL(string: "https://voxt-mobile.jingtao.io/updates/ios.json")!,
            channel: .testFlight,
            fetch: { _, _ in
                try await Task.sleep(for: .seconds(30))
                return Data(Self.feed90JSON.utf8)
            }
        )

        final class StubTextInput: TextInput {
            var documentIdentifier: UUID? = UUID()
            var documentContextBeforeInput: String? = ""
            var documentContextAfterInput: String? = ""
            var selectedText: String? = nil
            var isReadyForInput: Bool = true
            func insertText(_ text: String) {}
            func deleteBackward() {}
        }

        var openedURLs: [URL] = []
        let input = StubTextInput()
        let model = KeyboardModel(
            channel: channel,
            input: input,
            openApp: { openedURLs.append($0) },
            updateHintStore: store,
            updateProbe: hungProbe,
            currentBuildNumber: 89
        )
        model.updateProbeIdleDelay = Duration.milliseconds(10)

        // 1. Cached hint loads instantaneously without waiting for the hung network probe
        model.appear()
        #expect(model.availableUpdateBuild == 90)

        // 2. Wait until hung probe is actively mid-flight, then tap mic immediately
        try? await Task.sleep(for: .milliseconds(30))
        let tapStart = ContinuousClock.now
        model.press()
        let tapElapsed = tapStart.duration(to: .now)

        // Recording starts immediately (< 50 ms) with zero blocking from the hung probe
        #expect(tapElapsed < .milliseconds(50))
        #expect(model.isRecording == true)

        // 3. Tapping bottom-left update button deep-links straight to voxt://update
        model.openUpdateInMainApp()
        #expect(openedURLs.last == AppUpdateHintStore.updateURL)

        model.disappear()
    }
}
