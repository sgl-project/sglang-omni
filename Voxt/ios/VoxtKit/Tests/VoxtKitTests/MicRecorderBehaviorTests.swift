@preconcurrency import AVFoundation
import Foundation
import Testing
@testable import VoxtKit

/// Fault-injecting audio session driver for testing every real-device audio-session
/// transition on macOS CI (including OSStatus 560557684, interruptions, and media reset).
private final class FakeAudioSessionDriver: AudioSessionDriver, @unchecked Sendable {
    let lock = NSLock()
    var recordPermissionGranted = true
    var configureHistory: [Bool] = []
    var activeHistory: [Bool] = []
    var preferredIOBufferHistory: [TimeInterval] = []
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

    func setPreferredIOBufferDuration(_ seconds: TimeInterval) {
        lock.withLock {
            preferredIOBufferHistory.append(seconds)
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
}

/// Fault-injecting audio engine driver for testing tap lifecycle, route changes,
/// mid-stream format changes, and engine rebuilds after media-services reset.
private final class FakeAudioEngineDriver: AudioEngineDriver, @unchecked Sendable {
    let lock = NSLock()
    private var _running = false
    var startTapCount = 0
    var stopAndResetCount = 0
    var rebuildCount = 0
    var voiceProcessingBypassHistory: [Bool] = []
    var startTapError: Error?
    var errorUntilRebuild: Error?
    private var bufferHandler: (@Sendable (AVAudioPCMBuffer) -> Void)?
    private var configHandler: (@Sendable () -> Void)?

    var isRunning: Bool { lock.withLock { _running } }

    func setRunning(_ value: Bool) {
        lock.withLock { _running = value }
    }

    func setVoiceProcessingBypassed(_ bypassed: Bool) {
        lock.withLock { voiceProcessingBypassHistory.append(bypassed) }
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
@Suite struct MicRecorderBehaviorTests {
    @Test func heldBackgroundRecordingStartsEngineInForegroundAndNeverTearsDownOnStop() async throws {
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

        // Regression guard against iOS background suspension & OSStatus 561145187 (cannotStartRecording):
        // hold() MUST start AVAudioEngine in the foreground BEFORE switching back to the keyboard,
        // and MUST configure mixWithOthers=true.
        try await recorder.hold(onLost: {})
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(session.lock.withLock { session.activeHistory } == [true])
        #expect(engine.isRunning && engine.lock.withLock { engine.startTapCount } == 1)

        // User dictates from keyboard while Voxt is backgrounded:
        // start() MUST reuse the already-running engine without dropping .mixWithOthers (OSStatus 560557684).
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(session.lock.withLock { session.activeHistory } == [true])
        #expect(engine.isRunning && engine.lock.withLock { engine.startTapCount } == 1)

        // Feed audio across a 48 kHz stereo buffer and stop:
        // stop() while held MUST keep the engine live (never tear down inputNode in the background).
        engine.emit(makeSineBuffer(sampleRate: 48_000, channels: 2, frames: 2400))
        let rec = recorder.stop()
        #expect(!rec.samples.isEmpty)
        clock.advance(0.1)
        try await Task.sleep(for: .milliseconds(40))
        #expect(session.lock.withLock { session.configureHistory } == [true])
        #expect(engine.isRunning && engine.lock.withLock { engine.rebuildCount } == 0)

        // If iOS ever stopped the engine in the background, calling hold() again upon foregrounding
        // MUST immediately re-open the engine so the next keyboard dictation works.
        engine.setRunning(false)
        try await recorder.hold(onLost: {})
        #expect(engine.isRunning && engine.lock.withLock { engine.startTapCount } == 2)

        recorder.release()
        try await Task.sleep(for: .milliseconds(40))
        #expect(!engine.isRunning)
        #expect(session.lock.withLock { session.activeHistory }.last == false)
    }

    @Test func osStatus560557684OnRearmFailsCleanlyAndNotifiesOnLostInsteadOfZombieReadyState() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 100 })
        let lostBox = LockBox(false)

        try await recorder.hold(onLost: { lostBox.set(true) })

        // Simulate iOS killing/stopping the session in background and rejecting reactivation with OSStatus 560557684.
        engine.setRunning(false)
        session.postInterruption(began: true, shouldResume: false)
        try await Task.sleep(for: .milliseconds(30))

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

        try await recorder.hold(onLost: { lostBox.set(true) })
        engine.setRunning(false)
        session.postInterruption(began: true, shouldResume: false)
        try await Task.sleep(for: .milliseconds(30))

        // Even if setActive would fail in background, shouldResume == false must not spuriously kill the hold.
        session.lock.withLock { session.setActiveError = NSError(domain: NSOSStatusErrorDomain, code: 560557684) }
        session.postInterruption(began: false, shouldResume: false)
        try await Task.sleep(for: .milliseconds(30))
        #expect(lostBox.get() == false)

        // When shouldResume == true and activation succeeds, the held session re-arms the engine.
        session.lock.withLock { session.setActiveError = nil }
        session.postInterruption(began: false, shouldResume: true)
        try await Task.sleep(for: .milliseconds(40))
        #expect(engine.isRunning)
        #expect(lostBox.get() == false)
        recorder.release()
    }

    @Test func midInterruptionConfigurationChangeDoesNotKillHeldSessionAndSoftRearmsOnEnd() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 60 })
        let lostBox = LockBox(false)

        try await recorder.hold(onLost: { lostBox.set(true) })
        // Foreground app (e.g. Codex) interrupts our background audio session AND triggers a route/config change while interrupted.
        engine.setRunning(false)
        session.lock.withLock { session.setActiveError = NSError(domain: NSOSStatusErrorDomain, code: 560557684) }
        session.postInterruption(began: true, shouldResume: false)
        try await Task.sleep(for: .milliseconds(25))
        engine.postConfigurationChange()
        try await Task.sleep(for: .milliseconds(35))

        // Mid-interruption config change MUST be deferred rather than calling failHeld()/onLost()!
        #expect(lostBox.get() == false)

        // When the foreground app releases audio (even with shouldResume == false), soft re-arm restores the engine.
        session.lock.withLock { session.setActiveError = nil }
        session.postInterruption(began: false, shouldResume: false)
        try await Task.sleep(for: .milliseconds(40))
        #expect(engine.isRunning)
        #expect(lostBox.get() == false)
        recorder.release()
    }

    @Test func mediaServicesWereResetInterruptsActiveRecordingAndRebuildsEngine() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 20 })
        let interruptedBox = LockBox(false)

        try await recorder.hold(onLost: {})
        try await recorder.start(onLevel: { _ in }, onInterrupted: { interruptedBox.set(true) })

        session.postMediaReset()
        try await Task.sleep(for: .milliseconds(40))
        #expect(interruptedBox.get() == true)
        #expect(engine.lock.withLock { engine.rebuildCount } >= 1)

        _ = recorder.stop()
        try await Task.sleep(for: .milliseconds(40))
        // After stopping the interrupted recording, held session re-arms the engine.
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
        try await Task.sleep(for: .milliseconds(40))
        #expect(interruptedBox.get() == false)
        #expect(engine.lock.withLock { engine.startTapCount } == initialStarts + 1)

        // Only if re-arming fails does it interrupt cleanly so captured audio is saved.
        engine.lock.withLock { engine.startTapError = RecorderError.noInput }
        clockBox.set(60.0)
        engine.postConfigurationChange()
        try await Task.sleep(for: .milliseconds(40))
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
        #expect(engine.lock.withLock { engine.rebuildCount } == 1, "a zero input format gets one fresh engine, then gives up")
        #expect(session.lock.withLock { session.activeHistory } == [true, false])
    }

    /// After a Bluetooth input goes, the kept engine can read a 0 Hz input; a fresh engine reads the new route.
    @Test func aZeroInputFormatRebuildsTheEngineOnce() async throws {
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: engine, clock: { 0 })
        engine.errorUntilRebuild = RecorderError.noInput
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.lock.withLock { engine.rebuildCount } == 1 && engine.isRunning)
        recorder.cancel()
    }

    @Test func formatFailureOnHeldRestartRecoversWithOneNewEngine() async throws {
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: engine, clock: { 0 })
        let lost = LockBox(false)
        try await recorder.hold(onLost: { lost.set(true) })
        engine.setRunning(false)
        engine.lock.withLock { engine.errorUntilRebuild = NSError(domain: "com.apple.coreaudio.avfaudio", code: -10868) }
        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.lock.withLock { engine.rebuildCount } == 1 && engine.isRunning)
        #expect(!lost.get())
        // The fresh engine still reports route changes.
        let starts = engine.lock.withLock { engine.startTapCount }
        engine.postConfigurationChange()
        try await Task.sleep(for: .milliseconds(40))
        #expect(engine.lock.withLock { engine.startTapCount } == starts + 1)
        recorder.cancel()
        recorder.release()
    }

    @Test func anotherStartErrorGetsNoFreshEngine() async {
        let engine = FakeAudioEngineDriver()
        engine.startTapError = NSError(domain: "test.audio", code: -1)
        let recorder = MicRecorder(session: FakeAudioSessionDriver(), engine: engine, clock: { 0 })
        await #expect(throws: (any Error).self) { try await recorder.hold {} }
        #expect(engine.rebuildCount == 0)
    }

    @Test func persistentUnsupportedFormatStopsAfterOneRebuild() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 0 })
        engine.startTapError = NSError(domain: NSOSStatusErrorDomain, code: -10868)
        do {
            try await recorder.start(onLevel: { _ in }, onInterrupted: {})
            Issue.record("expected unsupported format")
        } catch {
            #expect((error as NSError).code == -10868)
        }
        #expect(engine.lock.withLock { engine.rebuildCount } == 1)
        #expect(engine.lock.withLock { engine.startTapCount } == 2)
        #expect(session.lock.withLock { session.activeObserverCount } == 0)
        #expect(!engine.isRunning)
    }

    @Test func voiceProcessingEnablesOnlyForBuiltInMicWithoutHardwareVoiceCallProcessing() {
        // Built-in iPhone mic (no hardware voice-call DSP) -> ON (preserves 3-mic KTV beamforming).
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == true)
        // If any route reports onboard hardware voice-call processing -> OFF (prevents double-gating).
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: true
        ) == false)
        // Bluetooth HFP / LE / A2DP / CarAudio -> ALWAYS OFF so AirPods H2 runs its own 24 kHz
        // beamforming once without host VPIO / VoiceChat / Control Center Voice Isolation chopping speech.
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothHFP",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: true
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothHFP",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothLE",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothA2DP",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "CarAudio",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        // Wired / USB headsets -> OFF (single close capsule, avoids Phone Call volume HUD & Voice Isolation gate).
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "HeadsetMic",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "USBAudio",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        // Active iOS 26+ Studio-Quality Bluetooth recording -> OFF.
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothHFP",
            isBluetoothHighQualityRecordingEnabled: true,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        // Missing/empty port -> OFF.
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: nil,
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false
        ) == false)
    }

    @Test func voiceProcessingDisablesDuringBackgroundStandbyWhilePreservingForeground() {
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false,
            profile: .closeFieldDictation,
            isBackgroundStandby: false
        ) == true)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false,
            profile: .closeFieldDictation,
            isBackgroundStandby: true
        ) == false)
    }

    @Test func audioCapturePolicyEvalPreventsAirPodsAndWebKitFlipFlops() throws {
        let testFile = URL(fileURLWithPath: #filePath)
        let iosRoot = testFile
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios

        let recorderURL = iosRoot.appendingPathComponent("VoxtKit/Sources/VoxtKit/Audio/Recorder.swift")
        let recorderSrc = try String(contentsOf: recorderURL, encoding: .utf8)
        // Must keep .allowBluetoothHFP as the default (prevents Build 40-81 unfiltered 48 kHz mall ambient regression).
        #expect(recorderSrc.contains(".allowBluetoothHFP"))
        #expect(!recorderSrc.contains("insert(.bluetoothHighQualityRecording)"))
        // Must pass hasHardwareVoiceCallProcessing into shouldEnableVoiceProcessing (prevents Build 82-102 AirPods HFP double-gating).
        #expect(recorderSrc.contains("hasHardwareVoiceCallProcessing:"))

        let webkitURL = iosRoot.appendingPathComponent("App/Keyboard/ExperimentalWebKit/WebKitAudioCapture.swift")
        let webkitSrc = try String(contentsOf: webkitURL, encoding: .utf8)
        // Must keep echoCancellation/noiseSuppression/autoGainControl false (prevents Build 73/77 2s mute + 1.8kHz cutoff).
        #expect(webkitSrc.contains("echoCancellation: false"))
        #expect(webkitSrc.contains("noiseSuppression: false"))
        #expect(webkitSrc.contains("autoGainControl: false"))
    }

    @Test func routeSwitchRebuildPreservesConfigurationChangeObservation() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 10 })

        try await recorder.hold(onLost: {})
        #expect(engine.isRunning)
        let startsBefore = engine.lock.withLock { engine.startTapCount }

        // Simulate two consecutive route changes (e.g. Built-in -> AirPods -> Built-in).
        engine.postConfigurationChange()
        try await Task.sleep(for: .milliseconds(40))
        engine.postConfigurationChange()
        try await Task.sleep(for: .milliseconds(40))

        #expect(engine.lock.withLock { engine.startTapCount } >= startsBefore + 2)
        #expect(engine.isRunning)
        recorder.release()
    }

    @Test func micRecorderEntersIdleLowPowerOnHoldAndRestoresActivePowerOnRecordAndStop() async throws {
        let session = FakeAudioSessionDriver()
        let engine = FakeAudioEngineDriver()
        let recorder = MicRecorder(session: session, engine: engine, clock: { 10 })

        try await recorder.hold(onLost: {})
        #expect(engine.lock.withLock { engine.voiceProcessingBypassHistory.last } == true, "hold standby must bypass VPIO DSP")
        #expect(session.lock.withLock { session.preferredIOBufferHistory.last } == MicRecorder.idleIOBufferDuration, "hold standby must widen I/O buffer")

        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.lock.withLock { engine.voiceProcessingBypassHistory.last } == false, "active recording must re-enable VPIO DSP")
        #expect(session.lock.withLock { session.preferredIOBufferHistory.last } == MicRecorder.activeIOBufferDuration, "active recording must restore low-latency I/O buffer")

        _ = recorder.stop()
        try await Task.sleep(for: .milliseconds(30))
        #expect(engine.lock.withLock { engine.voiceProcessingBypassHistory.last } == true, "stop while held must return to standby VPIO bypass")
        #expect(session.lock.withLock { session.preferredIOBufferHistory.last } == MicRecorder.idleIOBufferDuration, "stop while held must widen I/O buffer again")

        try await recorder.start(onLevel: { _ in }, onInterrupted: {})
        #expect(engine.lock.withLock { engine.voiceProcessingBypassHistory.last } == false)
        recorder.cancel()
        try await Task.sleep(for: .milliseconds(30))
        #expect(engine.lock.withLock { engine.voiceProcessingBypassHistory.last } == true, "cancel while held must return to standby VPIO bypass")
        #expect(session.lock.withLock { session.preferredIOBufferHistory.last } == MicRecorder.idleIOBufferDuration)
        recorder.release()
    }

    @Test func a2dpPlaybackPrefersBuiltInMicOverHFP() {
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: true,
            outputPortTypes: ["BluetoothA2DPOutput"],
            inputPortTypes: ["MicrophoneBuiltIn"]
        ) == true)
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: false,
            outputPortTypes: ["BluetoothA2DPOutput"],
            inputPortTypes: ["MicrophoneBuiltIn"]
        ) == false)
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: true,
            outputPortTypes: ["BluetoothHFP"],
            inputPortTypes: ["BluetoothHFP"]
        ) == false)
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: true,
            outputPortTypes: ["Speaker"],
            inputPortTypes: ["MicrophoneBuiltIn"]
        ) == false)
    }
}

private final class LockBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: T
    init(_ value: T) { self.value = value }
    func get() -> T { lock.withLock { value } }
    func set(_ new: T) { lock.withLock { value = new } }
}
