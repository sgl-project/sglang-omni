@preconcurrency import AVFoundation
import Foundation
import OSLog
import Testing
@testable import VoxtKit

/// Fault-injecting audio session driver for testing every real-device audio-session
/// transition on macOS CI (including OSStatus 560557684, interruptions, and media reset).
final class FakeAudioSessionDriver: AudioSessionDriver, @unchecked Sendable {
    let lock = NSLock()
    var recordPermissionGranted = true
    var configureHistory: [Bool] = []
    var activeHistory: [Bool] = []
    var configureError: Error?
    var setActiveError: Error?
    var activeObserverCount = 0
    private var onInterruption: (@Sendable (_ began: Bool, _ shouldResume: Bool) -> Void)?
    private var onMediaReset: (@Sendable () -> Void)?

    func configure(mixWithOthers: Bool) throws {
        try lock.withLock {
            configureHistory.append(mixWithOthers)
            if let error = configureError { throw error }
        }
    }

    func setActive(_ active: Bool) throws {
        try lock.withLock {
            activeHistory.append(active)
            if active, let error = setActiveError { throw error }
        }
    }

    func observe(
        onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
        onMediaReset: @escaping @Sendable () -> Void
    ) -> [NSObjectProtocol] {
        lock.withLock {
            self.onInterruption = onInterruption
            self.onMediaReset = onMediaReset
            activeObserverCount += 2
        }
        return [NSObject(), NSObject()]
    }

    func removeObservers(_ observers: [NSObjectProtocol]) {
        lock.withLock {
            activeObserverCount = max(0, activeObserverCount - observers.count)
            if activeObserverCount == 0 {
                onInterruption = nil
                onMediaReset = nil
            }
        }
    }

    func postInterruption(began: Bool, shouldResume: Bool = true) {
        let cb = lock.withLock { onInterruption }
        cb?(began, shouldResume)
    }

    func postMediaReset() {
        let cb = lock.withLock { onMediaReset }
        cb?()
    }

    func route() -> [String: any Sendable] {
        ["in": "BluetoothHFP", "out": "BluetoothHFP", "hw_rate": 16_000.0, "in_ch": 1, "out_ch": 1]
    }
}

/// Fault-injecting audio engine driver for testing tap lifecycle, route changes,
/// mid-stream format changes, and engine rebuilds after media-services reset.
final class FakeAudioEngineDriver: AudioEngineDriver, @unchecked Sendable {
    let lock = NSLock()
    private var _running = false
    var startTapCount = 0
    var stopAndResetCount = 0
    var rebuildCount = 0
    var errorUntilRebuild: Error?
    var startTapError: Error?
    private var bufferHandler: (@Sendable (AVAudioPCMBuffer) -> Void)?
    private var configHandler: (@Sendable () -> Void)?

    var isRunning: Bool { lock.withLock { _running } }

    func setRunning(_ value: Bool) {
        lock.withLock { _running = value }
    }

    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try lock.withLock {
            startTapCount += 1
            if let error = startTapError ?? errorUntilRebuild {
                _running = false
                throw error
            }
            bufferHandler = onBuffer
            _running = true
        }
    }

    func stopAndReset() {
        lock.withLock {
            stopAndResetCount += 1
            _running = false
            bufferHandler = nil
        }
    }

    func rebuild() {
        lock.withLock {
            rebuildCount += 1
            errorUntilRebuild = nil
            _running = false
            bufferHandler = nil
        }
    }

    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol {
        lock.withLock { configHandler = handler }
        return NSObject()
    }

    func removeObserver(_ observer: NSObjectProtocol) {
        lock.withLock { configHandler = nil }
    }

    func emit(_ buffer: AVAudioPCMBuffer) {
        let cb = lock.withLock { bufferHandler }
        cb?(buffer)
    }

    func postConfigurationChange() {
        let cb = lock.withLock { configHandler }
        cb?()
    }

    func inputFormat() -> [String: any Sendable] { ["node_rate": 48_000.0, "node_ch": 1] }
}

/// AU2: the recorder's diagnostics lines, as the app's event file would get them.
private final class TraceLines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [(String, [String: any Sendable])] = []
    var sink: @Sendable (String, [String: any Sendable]) -> Void { { e, f in self.lock.withLock { self.lines.append((e, f)) } } }
    func events() -> [String] { lock.withLock { lines.map(\.0) } }
    func fields(_ event: String) -> [[String: any Sendable]] { lock.withLock { lines.filter { $0.0 == event }.map(\.1) } }
}

private func makeSineBuffer(sampleRate: Double, channels: AVAudioChannelCount, frames: AVAudioFrameCount) -> AVAudioPCMBuffer {
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: channels, interleaved: false)!
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
    buffer.frameLength = frames
    if let data = buffer.floatChannelData {
        for ch in 0..<Int(channels) {
            for i in 0..<Int(frames) {
                data[ch][i] = Float(sin(2.0 * .pi * 440.0 * Double(i) / sampleRate)) * 0.25
            }
        }
    }
    return buffer
}

/// Regression suite covering MicRecorder's real state machine, OSStatus 560557684 prevention,
/// AVAudioEngine configuration changes, interruptions, media-services reset, and SampleConverter.
@Suite(.timeLimit(.minutes(1))) struct MicRecorderBehaviorTests {
    @Test func heldBackgroundRecordingNeverDropsMixWithOthersOrRearmsRunningEngine() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        final class Clock: @unchecked Sendable {
            let lock = NSLock()
            var now: TimeInterval = 10
            func read() -> TimeInterval { lock.withLock { now } }
            func advance(_ dt: TimeInterval) { lock.withLock { now += dt } }
        }
        let clock = Clock()
        let recorder = MicRecorder(session: session, engine: engine, clock: { clock.read() })

        // Keyboard session holds the mic in foreground with mixWithOthers = true.
        try await recorder.hold(onLost: { _ in })
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(session.lock.withLock { session.activeHistory } == [true])
        #expect(engine.lock.withLock { engine.startTapCount } == 1)

        // User dictates from keyboard while Voxt is backgrounded:
        // start() MUST NOT switch to mixWithOthers=false (which causes OSStatus 560557684)
        // and MUST NOT stop/restart the already-running engine.
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(session.lock.withLock { session.activeHistory } == [true])
        #expect(engine.lock.withLock { engine.startTapCount } == 1)

        // Feed audio across a 48 kHz stereo buffer and stop: held engine stays open and mixable.
        engine.emit(makeSineBuffer(sampleRate: 48_000, channels: 2, frames: 2400))
        let rec = recorder.stop()
        #expect(!rec.samples.isEmpty)
        clock.advance(0.1)
        #expect(engine.isRunning)

        recorder.release()
        // the recorder's queue is serial: once release has closed the session, stop's work ran before it
        await eventually { session.lock.withLock { session.activeHistory }.last == false }
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(!engine.isRunning)
        #expect(session.lock.withLock { session.activeHistory }.last == false)
    }

    @Test func osStatus560557684OnRearmFailsCleanlyAndNotifiesOnLostInsteadOfZombieReadyState() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 100 })
        let lostBox = LockBox(false)

        try await recorder.hold(onLost: { _ in lostBox.set(true) })

        // Simulate iOS killing/stopping the engine in background and rejecting reactivation with OSStatus 560557684.
        engine.setRunning(false)
        session.postInterruption(began: true, shouldResume: false)  // start() below queues behind its work

        let cannotInterrupt = NSError(domain: NSOSStatusErrorDomain, code: 560557684)
        session.lock.withLock { session.setActiveError = cannotInterrupt }

        do {
            try await recorder.start(onLevel: { _ in }, onInterrupted: {})
            Issue.record("expected OSStatus 560557684 error")
        } catch let err as NSError {
            #expect(err.code == 560557684)
        }
        // Held state must be torn down and onLost invoked so DictationHost does not stay stuck in .ready.
        #expect(lostBox.get() == true)
        #expect(!engine.isRunning)
    }

    @Test func interruptionEndedWithoutShouldResumeDoesNotBlindlyRearmInBackground() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 50 })
        let lostBox = LockBox(false)

        try await recorder.hold(onLost: { _ in lostBox.set(true) })
        engine.setRunning(false)
        session.postInterruption(began: true, shouldResume: false)

        // Even if setActive would fail in background, shouldResume == false must not spuriously kill the hold.
        session.lock.withLock { session.setActiveError = NSError(domain: NSOSStatusErrorDomain, code: 560557684) }
        session.postInterruption(began: false, shouldResume: false)
        // Cannot fail on a slow machine (nothing to wait for); it only gives the queue time to see the error.
        try await Task.sleep(for: .milliseconds(30))
        #expect(lostBox.get() == false)

        // When shouldResume == true and activation succeeds, the held engine re-arms automatically.
        session.lock.withLock { session.setActiveError = nil }
        session.postInterruption(began: false, shouldResume: true)
        await eventually { engine.isRunning }
        #expect(engine.isRunning)
        #expect(lostBox.get() == false)
        recorder.release()
    }

    @Test func mediaServicesWereResetInterruptsActiveRecordingAndRebuildsEngine() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 20 })
        let interruptedBox = LockBox(false)

        try await recorder.hold(onLost: { _ in })
        try await recorder.start(onLevel: { _ in }, onInterrupted: { interruptedBox.set(true) })

        session.postMediaReset()
        await eventually { engine.lock.withLock { engine.rebuildCount } == 1 }
        #expect(interruptedBox.get() == true)
        #expect(engine.lock.withLock { engine.rebuildCount } == 1)

        _ = recorder.stop()
        await eventually { engine.isRunning }
        // After stopping the interrupted recording, the rebuilt held engine re-arms cleanly.
        #expect(engine.isRunning)
        recorder.release()
    }

    @Test func configurationChangeMidRecordingRearmsAndOnlyInterruptsIfRearmFails() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let clockBox = LockBox<TimeInterval>(10.0)
        let recorder = MicRecorder(session: session, engine: engine, clock: { clockBox.get() })
        let interruptedBox = LockBox(false)

        try await recorder.start(onLevel: { _ in }, onInterrupted: { interruptedBox.set(true) })
        let initialStarts = engine.lock.withLock { engine.startTapCount }

        // Mid-recording route/configuration change (even at 45s into a long voice note) -> re-arms seamlessly.
        clockBox.set(55.0)
        engine.postConfigurationChange()
        await eventually { engine.lock.withLock { engine.startTapCount } == initialStarts + 1 }
        #expect(interruptedBox.get() == false)
        #expect(engine.lock.withLock { engine.startTapCount } == initialStarts + 1)

        // Only if re-arming fails does it interrupt cleanly so captured audio is saved.
        engine.lock.withLock { engine.startTapError = RecorderError.noInput }
        clockBox.set(60.0)
        engine.postConfigurationChange()
        await eventually { interruptedBox.get() }
        #expect(interruptedBox.get() == true)
        recorder.cancel()
    }

    @Test func sampleConverterHandlesMultipleHardwareRatesChannelsZeroFramesAndMidStreamFormatSwitch() throws {
        let converter = try #require(SampleConverter())

        // Zero-frame buffer is safely ignored without crashing.
        let empty = makeSineBuffer(sampleRate: 48_000, channels: 1, frames: 0)
        #expect(converter.convert(empty) { _ in Issue.record("empty buffer must not emit") } == false)

        // Convert 48 kHz stereo -> 16 kHz mono, then 8 kHz mono (Bluetooth HFP), then 24 kHz mono, then 44.1 kHz stereo.
        let cases: [(Double, AVAudioChannelCount, AVAudioFrameCount)] = [
            (48_000, 2, 4800),
            (8_000, 1, 800),
            (24_000, 1, 2400),
            (44_100, 2, 4410),
            (16_000, 1, 1600),
        ]
        for (rate, ch, frames) in cases {
            var count = 0
            let ok = converter.convert(makeSineBuffer(sampleRate: rate, channels: ch, frames: frames)) { slice in
                count += slice.count
            }
            #expect(ok, "failed converting \(rate)Hz \(ch)ch")
            #expect(count > 1000 && count < 2200, "expected ~1600 samples for 0.1s at \(rate)Hz, got \(count)")
        }
    }

    @Test func formatFailureOnHeldRestartRecoversWithOneNewEngine() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        let lost = LockBox(false)
        try await recorder.hold { _ in lost.set(true) }
        engine.setRunning(false)
        engine.errorUntilRebuild = NSError(domain: "com.apple.coreaudio.avfaudio", code: -10868)
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.rebuildCount == 1)
        #expect(engine.startTapCount == 3)
        #expect(!lost.get())
        recorder.cancel()
        recorder.release()
    }

    @Test func persistentUnsupportedFormatStopsAfterOneRebuildAndNextPressWorks() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        engine.startTapError = NSError(domain: NSOSStatusErrorDomain, code: -10868)
        do {
            try await recorder.hold { _ in }
            Issue.record("expected unsupported format")
        } catch {
            #expect((error as NSError).code == -10868)
        }
        #expect(engine.rebuildCount == 1)
        #expect(engine.startTapCount == 2)
        #expect(session.activeObserverCount == 0)
        #expect(!engine.isRunning)
        engine.startTapError = nil
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.isRunning)
        recorder.cancel()
    }

    @Test func eachFailedStageIsTracedWithItsErrorAndRoute() async throws {
        for (stage, inject) in [("configure", 0), ("activate", 1), ("input_format", 2), ("engine_start", 3)] {
            let session = FakeAudioSessionDriver()
            let engine = FakeAudioEngineDriver()
            let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
            let trace = TraceLines()
            recorder.trace = trace.sink
            let error = NSError(domain: "test.audio", code: -50)
            switch inject {
            case 0: session.configureError = error
            case 1: session.setActiveError = error
            case 2: engine.startTapError = RecorderError.noInput
            default: engine.startTapError = error
            }
            await #expect(throws: (any Error).self) { try await recorder.hold { _ in } }
            let failed = trace.fields("mic_failed")
            #expect(failed.count == 1, "\(stage)")
            #expect(failed.first?["stage"] as? String == stage && failed.first?["path"] as? String == "open")
            if inject != 2 {
                #expect(failed.first?["domain"] as? String == "test.audio" && failed.first?["code"] as? Int == -50)
            }
            #expect(failed.first?["in"] as? String == "BluetoothHFP" && failed.first?["node_rate"] as? Double == 48_000)
            #expect(trace.events().contains("mic_rebuild") == (inject == 2), "only an invalid or unsupported input format rebuilds")
        }
    }

    @Test func aFormatSwitchTracesTheRebuildAndItsResult() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        let trace = TraceLines()
        recorder.trace = trace.sink
        try await recorder.hold { _ in }
        engine.setRunning(false)
        engine.errorUntilRebuild = NSError(domain: "com.apple.coreaudio.avfaudio", code: -10868)
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(trace.events() == ["mic_started", "mic_failed", "mic_rebuild", "mic_started"])
        #expect(trace.fields("mic_failed").first?["path"] as? String == "rearm" && trace.fields("mic_failed").first?["code"] as? Int == -10868)
        #expect(trace.fields("mic_rebuild").first?["ok"] as? Bool == true)
        recorder.cancel()
        recorder.release()

        let broken = FakeAudioEngineDriver()
        let again = MicRecorder(session: FakeAudioSessionDriver(), engine: broken, clock: { 0 })
        let lines = TraceLines()
        again.trace = lines.sink
        broken.startTapError = NSError(domain: NSOSStatusErrorDomain, code: -10868)
        await #expect(throws: (any Error).self) { try await again.hold { _ in } }
        #expect(lines.events() == ["mic_failed", "mic_rebuild"])
        #expect(lines.fields("mic_rebuild").first?["ok"] as? Bool == false && lines.fields("mic_rebuild").first?["code"] as? Int == -10868)
    }

    /// The diagnostics switch swaps the hook on the main thread while the queue and the notifications read it on
    /// theirs: neither side sees half a closure.
    @Test func swappingTheTraceWhileItIsReadIsSafe() async {
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: FakeAudioEngineDriver(), clock: { 0 })
        let lines = TraceLines()
        await withTaskGroup(of: Void.self) { group in
            group.addTask { for _ in 0..<200_000 { recorder.trace = lines.sink; recorder.trace = nil } }
            group.addTask { for i in 0..<200_000 { recorder.trace?("swap", ["i": i]) } }
        }
        recorder.trace = nil
        #expect(lines.events().allSatisfy { $0 == "swap" })
    }

    @Test func notificationsAndTheFirstFrameAreTracedOnceEach() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        let trace = TraceLines()
        recorder.trace = trace.sink
        let lost = LockBox(false)
        try await recorder.hold { _ in lost.set(true) }
        engine.emit(makeSineBuffer(sampleRate: 24_000, channels: 1, frames: 480))
        engine.emit(makeSineBuffer(sampleRate: 24_000, channels: 1, frames: 480))
        await eventually { !trace.fields("mic_first_frame").isEmpty }
        #expect(trace.fields("mic_first_frame").count == 1 && trace.fields("mic_first_frame").first?["rate"] as? Double == 24_000)
        // the same configuration change delivered twice re-arms twice, and neither loses the held microphone
        engine.postConfigurationChange()
        engine.postConfigurationChange()
        session.postInterruption(began: true, shouldResume: false)
        session.postMediaReset()
        await eventually { trace.fields("mic_started").filter { $0["path"] as? String == "rearm" }.count >= 2 && trace.fields("mic_config_change").count >= 2 }
        #expect(trace.fields("mic_config_change").count == 2 && trace.fields("mic_config_change").first?["recording"] as? Bool == false)
        #expect(trace.fields("mic_interruption").first?["began"] as? Bool == true)
        #expect(trace.events().contains("mic_media_reset"))
        #expect(trace.fields("mic_started").filter { $0["path"] as? String == "rearm" }.count >= 2)
        #expect(!lost.get())
        recorder.release()
    }

    /// P0: each take on a held microphone traces its own first frame (press to first audio), once.
    @Test func eachTakeTracesItsFirstFrameOnce() async throws {
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: engine, clock: { 0 })
        let trace = TraceLines()
        recorder.trace = trace.sink
        try await recorder.hold { _ in }
        engine.emit(makeSineBuffer(sampleRate: 24_000, channels: 1, frames: 480))  // held, not recording: no take
        for take in 1...2 {
            try await recorder.start(onLevel: { _ in }, onInterrupted: {})
            engine.emit(makeSineBuffer(sampleRate: 24_000, channels: 1, frames: 480))
            engine.emit(makeSineBuffer(sampleRate: 24_000, channels: 1, frames: 480))
            await eventually { trace.fields("take_first_frame").count == take }
            _ = recorder.stop()
        }
        try await Task.sleep(for: .milliseconds(20))
        #expect(trace.fields("take_first_frame").count == 2 && trace.fields("take_first_frame").first?["ms"] as? Int == 0)
        recorder.release()
    }

    @Test func failedStartReleasesSessionAndLeavesNoDanglingObservers() async {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        engine.startTapError = RecorderError.noInput
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })

        do {
            try await recorder.start(onLevel: { _ in }, onInterrupted: {})
            Issue.record("expected RecorderError.noInput")
        } catch let err as RecorderError {
            #expect(err == .noInput)
        } catch {
            Issue.record("unexpected error: \(error)")
        }
        #expect(session.lock.withLock { session.activeObserverCount } == 0)
        #expect(engine.rebuildCount == 1, "a zero input format gets one fresh engine, then gives up")
        #expect(session.lock.withLock { session.activeHistory } == [true, false])
    }

    /// After a Bluetooth input goes, the kept engine can read a 0 Hz input; a fresh engine reads the new route.
    @Test func aZeroInputFormatRebuildsTheEngineOnce() async throws {
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: engine, clock: { 0 })
        let trace = TraceLines()
        recorder.trace = trace.sink
        engine.errorUntilRebuild = RecorderError.noInput
        try await recorder.hold { _ in }
        #expect(engine.rebuildCount == 1 && engine.isRunning)
        #expect(trace.fields("mic_failed").first?["stage"] as? String == "input_format")
        #expect(trace.fields("mic_rebuild").first?["ok"] as? Bool == true)
        recorder.release()
    }

    /// A call deactivates the session; the press after it opens the session again even when the engine still says it runs.
    @Test func thePressAfterACallReactivatesTheSession() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        try await recorder.hold { _ in }
        session.postInterruption(began: true, shouldResume: false)
        #expect(engine.isRunning)
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.lock.withLock { session.activeHistory } == [true, true])
        #expect(engine.lock.withLock { engine.startTapCount } == 2)
        recorder.cancel()
        recorder.release()
    }

    /// During a call re-arming only fails: the hold waits for the call's end instead of being dropped (and the
    /// keyboard's session ended), so the next press after the call records.
    @Test func aCallKeepsTheHoldForItsEnd() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        let lost = LockBox(false)
        try await recorder.hold { _ in lost.set(true) }
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        session.postInterruption(began: true, shouldResume: false)
        engine.setRunning(false)
        session.lock.withLock { session.setActiveError = NSError(domain: NSOSStatusErrorDomain, code: 561_017_449) }
        _ = recorder.stop()  // the recording the call interrupted ends
        engine.postConfigurationChange()
        await withCheckedContinuation { done in recorder.queue.async { done.resume() } }
        #expect(!lost.get())

        session.lock.withLock { session.setActiveError = nil }
        session.postInterruption(began: false, shouldResume: true)
        await eventually { engine.isRunning || lost.get() }
        #expect(engine.isRunning && !lost.get())
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        engine.emit(makeSineBuffer(sampleRate: 48_000, channels: 1, frames: 4800))
        #expect(!recorder.stop().samples.isEmpty)
        recorder.release()
    }

    /// Release builds set no trace: a failed stage still leaves its stage and code in the system log.
    @Test func aFailedStageIsInTheSystemLog() async throws {
        let since = Date()
        let session = FakeAudioSessionDriver()
        session.configureError = NSError(domain: "test.audio", code: -51)
        let recorder = MicRecorder(session: session, engine: FakeAudioEngineDriver(), clock: { 0 })
        await #expect(throws: (any Error).self) { try await recorder.hold { _ in } }
        let store = try OSLogStore(scope: .currentProcessIdentifier)
        let lines = try store.getEntries(at: store.position(date: since), matching: NSPredicate(format: "category == 'microphone'"))
            .map(\.composedMessage)
        #expect(lines.contains { $0.contains("mic_failed stage=configure path=open domain=test.audio code=-51 route=hw_rate=16000.0 in=BluetoothHFP") })
    }
}

private final class LockBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T
    init(_ value: T) { self.value = value }
    func get() -> T { lock.withLock { value } }
    func set(_ new: T) { lock.withLock { value = new } }
}
