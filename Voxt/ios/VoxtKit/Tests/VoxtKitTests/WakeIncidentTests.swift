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

    /// 12-20 16:45:38: Voxt woke from idle with no press (the microphone held again) and the next beat let it go again
    /// two seconds later: the idle period still counted from before the idle, so the press after it found an idle app
    /// that iOS then suspended. A wake starts a whole idle period.
    @Test func aWakeWithoutAPressHoldsTheMicrophoneForAWholeIdlePeriod() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        final class Uptime { var now = ContinuousClock.now }
        let uptime = Uptime()
        k.host.uptime = { uptime.now }
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .seconds(300)
        k.host.end()
        await k.host.activate()
        uptime.now += .seconds(301)
        await eventually { k.channel.state()?.phase == .idle }
        await k.host.activate()  // Voxt opened again: woke, no command
        #expect(k.channel.state()?.phase == .ready && k.recorder.isHeld)
        uptime.now += .seconds(299)
        try await Task.sleep(for: .milliseconds(200))  // many beats
        #expect(k.channel.state()?.phase == .ready && k.recorder.isHeld, "let go again within the idle period")
        uptime.now += .seconds(2)
        await eventually { k.channel.state()?.phase == .idle }  // a whole period later it rests again
        #expect(!k.recorder.isHeld)
    }

    /// A press that arrives while Voxt wakes from idle: both open the microphone, the press records once and the wake
    /// that finishes after it neither resets the state nor runs the press again.
    @Test func aPressDuringAWakeRecordsOnce() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .milliseconds(100)
        k.host.end()
        await k.host.activate()
        await eventually { k.channel.state()?.phase == .idle }
        k.recorder.gatesHold = true
        let wake = Task { await k.host.activate() }
        await eventually { k.recorder.waitingHolds == 1 }
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await eventually { k.recorder.waitingHolds == 2 }
        k.recorder.openHold()  // the wake's
        await wake.value
        k.recorder.openHold()  // the press's
        try await require { k.channel.state()?.listening == request }
        k.host.handleCommand()
        #expect(k.recorder.started == 1 && k.session.state == .recording)
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording)
        k.keyboard.cancel()
        k.host.handleCommand()
        #expect(k.recorder.started == 1 && k.session.state != .recording)
    }

    /// The app reads a press in time but its recorder starts only after the press's deadline, with the keyboard still
    /// there: no state the app publishes says listening for that press (a keyboard reading it would show a recording
    /// that the app then cancels), and the recording stops.
    @Test func aStartThatRecordsAfterItsDeadlineIsNeverAdvertisedAsListening() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        final class Seen: @unchecked Sendable { var listening: [String?] = [] }
        let seen = Seen()
        k.channel.published = { seen.listening.append($0.listening) }
        final class Clock { var now = Date() }
        let clock = Clock()
        k.host.clock = { clock.now }
        k.recorder.holds = true
        let id = (k.channel.state()?.command ?? 0) + 1
        let deadline = clock.now.addingTimeInterval(6)
        try k.channel.send(DictationCommand(id: id, action: .start, request: "late", deadline: deadline))
        k.host.handleCommand()
        try await require { k.recorder.isHolding }
        clock.now = deadline + 1
        k.recorder.finishStart()
        try await require { k.recorder.cancelled >= 1 }
        #expect(k.session.state != .recording && k.channel.state()?.phase == .ready)
        #expect(!seen.listening.contains("late"), "\(seen.listening)")
    }

    /// The other side: a recording that starts before its press's deadline says listening, and the keyboard that reads
    /// it only after the deadline (a late notification) still shows it and the app keeps recording.
    @Test func anOnTimeStartReadAfterTheDeadlineStillRecords() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        final class Clock { var now = Date() }
        let clock = Clock()
        k.keyboard.clock = { clock.now }
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == request }
        clock.now += k.keyboard.handshakeTimeout + 1
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording && k.session.state == .recording && k.recorder.cancelled == 0)
        k.keyboard.cancel()
        k.host.handleCommand()
    }

    /// Keyboard A waits for its press, keyboard B presses after it, and A gives its press up (it leaves the screen, or
    /// its deadline passes) before the app read either: A's cancel does not replace B's start, which records.
    @Test(arguments: ["leave", "timeout"])
    func aKeyboardGivingUpItsPressNeverReplacesAnotherKeyboardsStart(_ how: String) async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        final class Clock { var now = Date() }
        let clock = Clock()
        let a = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        a.clock = { clock.now }
        a.handshakeTimeout = 1
        a.press()
        let startA = try #require(k.channel.command())
        k.keyboard.press()
        let startB = try #require(k.channel.command())
        #expect(startB.id > startA.id)
        if how == "leave" {
            a.disappear()
        } else {
            clock.now += 2
            a.refresh()
            #expect(a.status == .off)
        }
        #expect(k.channel.command() == startB, "A's cancel replaced B's start")
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == startB.request }
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording && k.recorder.started == 1)
        k.keyboard.cancel()
        k.host.handleCommand()
    }

    /// A keyboard rebuilt while the app wakes for its press cancels that press. Another keyboard's start lands after the
    /// rebuilt one read the press and before its cancel takes the command lock: the cancel does not replace it. The
    /// keyboard's diagnostics file is a pipe, so the rebuilt keyboard waits in its "rebuilt" event, between the two.
    @Test func aRebuiltKeyboardsCancelNeverReplacesAnotherKeyboardsStart() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        let b = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        b.press()
        let startB = try Data(contentsOf: k.channel.directory.appendingPathComponent("command.json"))
        k.keyboard.press()  // the press the rebuilt keyboard finds, written after B's so it is the one in the file
        let startA = try #require(k.channel.command())
        k.channel.diagnostics = true
        let events = k.channel.directory.appendingPathComponent("events-keyboard.jsonl"), dir = k.channel.directory
        #expect(mkfifo(events.path, 0o600) == 0)
        let other = Thread {
            // another keyboard process: holds the command lock while its start goes in
            let lock = open(dir.appendingPathComponent("command.lock").path, O_CREAT | O_RDWR, 0o600)
            flock(lock, LOCK_EX)
            // each open returns once the rebuilt keyboard writes an event; its "loaded" event comes before it reads the press
            var buf = [UInt8](repeating: 0, count: 4096)
            while true {
                let pipe = open(events.path, O_RDONLY)
                var line = Data()
                while case let n = read(pipe, &buf, buf.count), n > 0 { line.append(contentsOf: buf[..<n]) }
                close(pipe)
                if String(decoding: line, as: UTF8.self).contains("\"rebuilt\"") { break }
            }
            try? startB.write(to: dir.appendingPathComponent("command.json"), options: .atomic)
            try? FileManager.default.removeItem(at: dir.appendingPathComponent("events-on"))  // no more events: nobody reads
            close(lock)
        }
        other.start()
        _ = testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in })
        let after = try #require(k.channel.command())
        #expect(after.action == .start && after.request != startA.request, "the rebuilt keyboard's cancel replaced B's start")
    }

    /// 12-20 16:46:20: the suspended idle app read the keyboard's cancel for a press whose start it never read (the
    /// cancel had replaced it). That ends cleanly: nothing records, and once Voxt is opened the next press records.
    @Test func aCancelThatReplacedAnUnreadStartEndsCleanly() async throws {
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .milliseconds(300)
        k.host.end()
        await k.host.activate()
        await eventually { k.channel.state()?.phase == .idle }
        final class Clock { var now = Date() }
        let clock = Clock()
        k.keyboard.clock = { clock.now }
        k.keyboard.handshakeTimeout = 1
        k.keyboard.press()
        let start = try #require(k.channel.command())
        clock.now += 2
        k.keyboard.refresh()
        let cancel = try #require(k.channel.command())
        #expect(cancel.action == .cancel && cancel.request == start.request && k.keyboard.status == .off)
        k.host.handleCommand()
        #expect(k.recorder.started == 0 && k.channel.state()?.phase == .idle && k.channel.state()?.command == cancel.id)
        k.host.idleTimeout = .seconds(300)  // a slow test machine does not idle it again before the press
        await k.host.activate()  // Voxt opened: woke
        k.keyboard.refresh()
        #expect(k.keyboard.status == .ready, "\(k.keyboard.status)")
        k.keyboard.press()
        let next = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        try await require { k.channel.state()?.listening == next }
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording && k.recorder.started == 1)
        k.keyboard.cancel()
        k.host.handleCommand()
    }

    /// Diagnostics name each step of a press after idle by its request, on both sides, so the next phone run shows the
    /// step it stopped at: the press with the age of the app's last beat, the app reading it, listening, the first audio,
    /// the cancel, a rebuilt keyboard giving a press up, and Voxt opened again.
    @Test func bothSidesLogEachStepOfAPressByItsRequest() async throws {
        let k = await KeyboardAndHost(diagnostics: true)
        defer { k.host.end() }
        k.host.beat = .milliseconds(10)
        k.host.idleTimeout = .milliseconds(30)
        k.host.end()
        await k.host.activate()
        await waitUntil(seconds: 10) { k.channel.state()?.phase == .idle }
        k.host.beat = .seconds(3600)
        func events(_ process: String, _ e: String) -> [[String: Any]] {
            let url = k.channel.directory.appendingPathComponent("events-\(process).jsonl")
            return ((try? String(contentsOf: url, encoding: .utf8)) ?? "").split(separator: "\n")
                .compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }.filter { $0["e"] as? String == e }
        }
        k.keyboard.handshakeTimeout = 30
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await waitUntil(seconds: 10) { !events("app", "first_level").isEmpty }
        k.keyboard.refresh()
        k.keyboard.cancel()
        k.host.handleCommand()
        let pressed = try #require(events("keyboard", "pressed").last)
        #expect(pressed["request"] as? String == request && pressed["from"] as? String == "idle" && (pressed["alive_ms"] as? Int ?? 0) > 0)
        #expect(events("keyboard", "confirmed").last?["request"] as? String == request)
        for e in ["work_started", "listening", "first_level", "cancel"] {
            #expect(events("app", e).last?["request"] as? String == request, "\(e)")
        }
        #expect(events("app", "activate").count == 2)

        k.keyboard.press()
        let rebuiltPress = try #require(k.channel.command()?.request)
        _ = KeyboardModel(channel: k.channel, input: k.input, openApp: { _ in })
        let end = try #require(events("keyboard", "wake_end").last)
        #expect(end["reason"] as? String == "rebuilt" && end["request"] as? String == rebuiltPress)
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
