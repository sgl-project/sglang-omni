import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// 12-20 16:46: a press in a fresh keyboard showed Waking Voxt and then Tap to speak without recording, about five
/// minutes after the app's first launch (its microphone let go after idling). Each way a press can end like that.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct WakeIncidentTests {
    final class Opened { var urls: [URL] = [] }

    /// An app that let the microphone go after idling and was then suspended: its last beat ran out `stale` seconds ago
    /// and nothing reads the press.
    private func suspendedIdleApp(stale: TimeInterval = 3) throws -> DictationChannel {
        let channel = testChannel()
        try channel.publish(DictationState(phase: .idle, command: 0, aliveUntil: Date().addingTimeInterval(-stale), session: "s"))
        return channel
    }

    /// A second tap while the app wakes keeps the press: it ends at the deadline with Open Voxt, never silently back at
    /// Tap to speak (where every new press woke the same suspended app again until Voxt was opened by hand).
    @Test func aSecondTapWhileASuspendedAppWakesKeepsThePress() async throws {
        let channel = try suspendedIdleApp()
        let opened = Opened()
        let keyboard = KeyboardModel(channel: channel, input: FakeInput(), openApp: { opened.urls.append($0) })
        keyboard.handshakeTimeout = 1
        keyboard.refresh()
        #expect(keyboard.status == .ready)
        keyboard.press()
        keyboard.release()
        let start = try #require(channel.command())
        #expect(start.action == .start && keyboard.status == .waking)
        keyboard.press()  // the second tap
        keyboard.release()
        keyboard.refresh()
        #expect(channel.command() == start && keyboard.status == .waking, "\(keyboard.status)")
        try await Task.sleep(for: .milliseconds(1100))
        keyboard.refresh()
        #expect(keyboard.status == .off && channel.command()?.action == .cancel && opened.urls.isEmpty, "\(keyboard.status)")
    }

    /// The suspended app, one press: Open Voxt at the deadline, the press cancelled, and the next tap opens Voxt
    /// instead of waking the app again.
    @Test func aPressNoSuspendedAppReadsEndsWithOpenVoxt() async throws {
        let channel = try suspendedIdleApp()
        let opened = Opened()
        let keyboard = KeyboardModel(channel: channel, input: FakeInput(), openApp: { opened.urls.append($0) })
        keyboard.handshakeTimeout = 1
        keyboard.press()
        keyboard.release()
        keyboard.refresh()
        #expect(keyboard.status == .waking)
        try await Task.sleep(for: .milliseconds(1100))
        keyboard.refresh()
        let cancel = try #require(channel.command())
        #expect(keyboard.status == .off && cancel.action == .cancel)
        keyboard.press()
        #expect(channel.command() == cancel, "no new start to an app that did not answer")
        keyboard.activateApp()
        #expect(opened.urls == [DictationChannel.startURL])
    }

    /// A ready app (fresh heartbeat) that reads the press but whose recorder start stalls: the keyboard does not show
    /// listening before the app records, gives the press up at the deadline, and the late start records nothing.
    @Test func aReadyAppWhoseRecorderStallsIsNotShownListening() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        final class Clock { var now = Date() }
        let clock = Clock()
        k.keyboard.clock = { clock.now }  // the keyboard's own deadline moves; the app's copy of it stays 30 s away
        k.keyboard.handshakeTimeout = 30
        k.recorder.holds = true
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.recorder.isHolding }
        clock.now += 1
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording, "listening shown before the app records")
        clock.now += 30
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording && k.keyboard.status == .off, "\(k.keyboard.status)")
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        k.host.handleCommand()
        k.recorder.finishStart()
        await waitUntil(seconds: 10) { k.recorder.cancelled >= 1 }
        #expect(k.session.state != .recording && k.channel.state()?.listening == nil)
    }

    /// The app reads a press in time but its recorder starts only after the press's deadline, and the keyboard that
    /// pressed is gone (its process ended, so no cancel comes): the app does not keep recording for nobody.
    @Test func aStartThatRecordsAfterItsDeadlineWithTheKeyboardGoneStops() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        k.keyboard.handshakeTimeout = 8  // long enough for a loaded test machine to reach the recorder before it
        k.recorder.holds = true
        k.keyboard.press()
        let deadline = try #require(k.channel.command()?.deadline)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.recorder.isHolding }
        try #require(k.recorder.started == 1)
        try await Task.sleep(for: .seconds(max(0, deadline.timeIntervalSinceNow) + 0.1))  // the keyboard never reads again
        k.recorder.finishStart()
        await waitUntil(seconds: 10) { k.recorder.cancelled >= 1 }
        #expect(k.recorder.started == 1 && k.recorder.cancelled == 1 && k.session.state != .recording, "\(k.session.state)")
        #expect(k.channel.state()?.phase == .ready && k.channel.state()?.listening == nil)
    }
}

extension LocalEnginesTests {
    /// The keyboard appears in a fresh session and is pressed at once, with the app at idle and the 4B let go: the
    /// app reads both together, the restore loads in the background and the press records at once, before the load
    /// ends.
    @MainActor @Test func anAppearanceAndAPressReadTogetherAfterIdleRecordDuringTheRestore() async throws {
        let loader = GatedLoader()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        LocalEngines.update { $0.asr = .ready; $0.cleanup = .released(.idle) }
        defer { loader.open(5); LocalEngines.factory = nil; LocalEngines.update { $0.asr = .released(.idle); $0.cleanup = .released(.idle) } }
        let local = settings(.local)
        let k = await KeyboardAndHost(settings: { local })
        defer { k.host.end() }
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .milliseconds(30)
        k.host.end()
        await k.host.activate()
        await waitUntil(seconds: 10) { k.channel.state()?.phase == .idle }
        k.host.beat = .seconds(3600)
        k.keyboard.handshakeTimeout = 30
        k.keyboard.appear()
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { loader.calls >= 1 && k.channel.state()?.listening == request }
        #expect(loader.calls >= 1 && loader.loads.first?.localCleanup == true, "the restore is loading")
        #expect(k.channel.state()?.listening == request && k.recorder.started == 1)
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording)
        k.keyboard.cancel()
        k.host.handleCommand()
        k.keyboard.disappear()
    }
}
