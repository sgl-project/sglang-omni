@preconcurrency import AVFoundation
import Foundation

/// Records the microphone for a session.
public protocol AudioRecorder: AnyObject, Sendable {
    /// Starts recording; onLevel gets the input's level (0...1) about
    /// twenty times a second, on any thread. onInterrupted runs when the
    /// system interrupts audio or changes the route mid-recording.
    /// Opening the audio session can block for long (Bluetooth inputs), so it is async.
    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws
    /// The samples recorded so far from index on, for the take on disk.
    func samples(from index: Int) -> [Float]
    /// Stops and returns what was recorded; the audio closes after.
    func stop() -> Recording
    /// Stops and drops what was recorded.
    func cancel()
}

public extension AudioRecorder {
    func start(onLevel: @escaping @Sendable (Float) -> Void) async throws {
        try await start(onLevel: onLevel, onInterrupted: {})
    }
}

/// Keeps the microphone open between recordings. iOS lets an app in the
/// background go on with audio it holds, not open it, so the keyboard's
/// session holds the microphone while the user types in another app.
public protocol MicrophoneHolder: AnyObject, Sendable {
    /// Opens the microphone without recording (start then records at
    /// once). After an interruption (a call, Siri) or a route change it
    /// opens again by itself; onLost runs when it cannot.
    func hold(onLost: @escaping @Sendable () -> Void) async throws
    /// Closes the microphone, after the recording when one runs.
    func release()
}

public enum RecorderError: Error, Equatable {
    case microphoneDenied
    case busy
    case noInput
    case converter
}

/// The microphone through AVAudioEngine, converted to 16 kHz mono as it
/// comes in. The engine and the audio session are only touched on a
/// serial queue, off the main thread (iOS warns that activating a
/// session there can freeze the UI); the samples are under the lock.
public final class MicRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    /// Grace period after a recording starts during which an engine
    /// configuration change (such as Bluetooth switching from A2DP to HFP)
    /// re-arms the engine instead of interrupting the recording.
    static let startupRouteChangeGrace: TimeInterval = 1.0

    enum ConfigurationChangeAction: Equatable {
        case rearmRecording
        case interruptRecording
        case rearmHeld
    }

    private let engine = AVAudioEngine()
    private let queue = DispatchQueue(label: "voxt.recorder", qos: .userInitiated)
    private let lock = NSLock()
    private let clock: @Sendable () -> TimeInterval
    private var samples: [Float] = []
    /// Under the lock: recording (the tap keeps samples), when it started,
    /// and the current recording's callbacks.
    private var running = false
    private var recordingStartedAt: TimeInterval?
    private var onLevel: (@Sendable (Float) -> Void)?
    private var onInterrupted: (@Sendable () -> Void)?
    private var onLost: (@Sendable () -> Void)?
    /// On the queue: held open between recordings (hold()).
    private var held = false
    /// On the queue: whether the audio session is currently in held A2DP mixing mode.
    private var mixing = false
    /// On the queue: resources acquired in begin() that close() must release.
    private var sessionActive = false
    private var tapInstalled = false
    private var engineStarted = false
    private var observers: [NSObjectProtocol] = []

    public convenience init() {
        self.init(clock: { ProcessInfo.processInfo.systemUptime })
    }

    init(clock: @escaping @Sendable () -> TimeInterval) {
        self.clock = clock
    }

    /// Asks for the microphone; true when allowed.
    public static func requestPermission() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }

    public func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                continuation.resume(with: Result {
                    guard !self.lock.withLock({ self.running }) else {
                        throw RecorderError.busy
                    }
                    if !self.held {
                        try self.open(mixing: false)
                    } else if self.mixing {
                        try self.setCategory(mixing: false)
                        try self.rearm()
                    } else if !self.engine.isRunning {
                        try self.rearm() // stopped by an interruption that has not ended yet
                    }
                    self.record(onLevel: onLevel, onInterrupted: onInterrupted) // a held microphone records at once
                })
            }
        }
    }

    public func hold(onLost: @escaping @Sendable () -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                continuation.resume(with: Result {
                    if !self.engineStarted {
                        try self.open(mixing: true)
                    } else if !self.lock.withLock({ self.running }) {
                        try self.setCategory(mixing: true) // opened for a recording: stop ducking for the hours it is held
                    }
                    self.held = true
                    self.lock.withLock { self.onLost = onLost }
                })
            }
        }
    }

    public func release() {
        queue.async {
            self.held = false
            self.lock.withLock { self.onLost = nil }
            if !self.lock.withLock({ self.running }) {
                self.close()
            }
        }
    }

    /// Starts keeping samples, with this recording's callbacks.
    func record(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) {
        let startedAt = clock()
        lock.withLock {
            samples = []
            samples.reserveCapacity(Recording.sampleRate * 60)
            self.onLevel = onLevel
            self.onInterrupted = onInterrupted
            recordingStartedAt = startedAt
            running = true
        }
    }

    /// On the queue: opens the session and the tap; a failure part way
    /// closes only what was opened.
    private func open(mixing: Bool) throws {
        close()
        do {
            try begin(mixing: mixing)
        } catch {
            close()
            throw error
        }
    }

    private func begin(mixing: Bool) throws {
        #if os(iOS)
        guard AVAudioApplication.shared.recordPermission == .granted else {
            throw RecorderError.microphoneDenied
        }
        try setCategory(mixing: mixing)
        try AVAudioSession.sharedInstance().setActive(true, options: .notifyOthersOnDeactivation)
        sessionActive = true
        installObservers()
        #endif
        try startEngine()
    }

    /// On the queue: a recording ducks other apps' audio and allows Bluetooth HFP;
    /// a held idle microphone mixes with other audio over A2DP so headphones keep
    /// media quality until a recording actually starts.
    private func setCategory(mixing: Bool) throws {
        #if os(iOS)
        var options: AVAudioSession.CategoryOptions = [mixing ? .mixWithOthers : .duckOthers, .defaultToSpeaker]
        if mixing {
            options.insert(.allowBluetoothA2DP)
        } else {
            #if compiler(>=6.2)
            options.insert(.allowBluetoothHFP)
            #else
            options.insert(.allowBluetooth)
            #endif
        }
        try AVAudioSession.sharedInstance().setCategory(.playAndRecord, mode: .measurement, options: options)
        try AVAudioSession.sharedInstance().setAllowHapticsAndSystemSoundsDuringRecording(true)
        #endif
        self.mixing = mixing
    }

    /// On the queue: the tap, at the input's current format, and the engine.
    private func startEngine() throws {
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw RecorderError.noInput
        }
        guard let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(Recording.sampleRate), channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: format, to: target) else {
            throw RecorderError.converter
        }
        let ratio = target.sampleRate / format.sampleRate
        var out: AVAudioPCMBuffer? // reused while it is large enough (the tap's buffers are alike)
        var converting = false
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            // A held microphone that does not record converts nothing; a
            // new recording starts the converter afresh.
            guard let self, self.lock.withLock({ self.running }) else {
                converting = false
                return
            }
            if !converting {
                converting = true
                converter.reset()
            }
            let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
            if out.map({ $0.frameCapacity < capacity }) ?? true {
                out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity)
            }
            guard let out else { return }
            out.frameLength = 0
            var fed = false
            var error: NSError?
            converter.convert(to: out, error: &error) { _, status in
                if fed {
                    status.pointee = .noDataNow
                    return nil
                }
                fed = true
                status.pointee = .haveData
                return buffer
            }
            guard error == nil, let channel = out.floatChannelData?[0] else { return }
            let chunk = UnsafeBufferPointer(start: channel, count: Int(out.frameLength))
            if let onLevel = self.append(chunk) {
                onLevel(Self.level(chunk))
            }
        }
        tapInstalled = true
        engine.prepare()
        try engine.start()
        engineStarted = true
    }

    /// On the queue: removes the tap and stops the engine.
    private func stopEngine() {
        if tapInstalled {
            tapInstalled = false
            engine.inputNode.removeTap(onBus: 0)
        }
        if engineStarted {
            engineStarted = false
            engine.stop()
            engine.reset()
        }
    }

    /// On the queue: opens a held microphone again after the system
    /// stopped it (the route's format may have changed).
    private func rearm() throws {
        stopEngine()
        #if os(iOS)
        try AVAudioSession.sharedInstance().setActive(true, options: .notifyOthersOnDeactivation)
        sessionActive = true
        #endif
        try startEngine()
    }

    /// On the queue: re-arms a held microphone, or reports it lost.
    private func rearmHeld() {
        guard held, !lock.withLock({ running }) else { return }
        do {
            if !mixing {
                try setCategory(mixing: true)
            }
            try rearm()
        } catch {
            lock.withLock { onLost }?()
        }
    }

    static func configurationChangeAction(running: Bool, startedAt: TimeInterval?, now: TimeInterval,
                                          grace: TimeInterval = startupRouteChangeGrace) -> ConfigurationChangeAction {
        guard running else { return .rearmHeld }
        if let startedAt {
            let elapsed = now - startedAt
            if elapsed >= 0, elapsed <= grace {
                return .rearmRecording
            }
        }
        return .interruptRecording
    }

    private func notifyInterrupted() {
        let recording = lock.withLock { running ? onInterrupted : nil }
        recording?()
    }

    /// On the queue: handles AVAudioEngineConfigurationChange.
    /// Within the startup grace window (for example when AirPods switch from
    /// A2DP to HFP right after start()), re-arms the engine and keeps recording.
    /// If re-arming fails or the window has passed, interrupts the recording.
    func handleConfigurationChange(rearmRecording: () throws -> Void, rearmIdle: () -> Void) {
        let action = lock.withLock {
            Self.configurationChangeAction(running: running, startedAt: recordingStartedAt, now: clock())
        }
        switch action {
        case .rearmRecording:
            do {
                try rearmRecording()
            } catch {
                notifyInterrupted()
            }
        case .interruptRecording:
            notifyInterrupted()
        case .rearmHeld:
            rearmIdle()
        }
    }

    #if os(iOS)
    /// A recording ends where it is interrupted, except for a route-change
    /// configuration change within startupRouteChangeGrace of starting, which
    /// re-arms the engine in place. A held microphone opens again when an
    /// interruption ends or after a route change.
    private func installObservers() {
        let center = NotificationCenter.default
        let interruption = center.addObserver(forName: AVAudioSession.interruptionNotification, object: AVAudioSession.sharedInstance(), queue: nil) { [weak self] note in
            guard let self,
                  let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
            if type == .began {
                self.notifyInterrupted()
            } else {
                self.queue.async { self.rearmHeld() }
            }
        }
        let configChange = center.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { [weak self] _ in
            guard let self else { return }
            self.queue.async {
                self.handleConfigurationChange(rearmRecording: { try self.rearm() }, rearmIdle: { self.rearmHeld() })
            }
        }
        observers = [interruption, configChange]
    }
    #endif

    public func samples(from index: Int) -> [Float] {
        lock.withLock { index < samples.count ? Array(samples[index...]) : [] }
    }

    public func stop() -> Recording {
        let recording = lock.withLock {
            running = false
            recordingStartedAt = nil
            onLevel = nil
            onInterrupted = nil
            defer { samples = [] }
            return Recording(samples: samples)
        }
        queue.async {
            if !self.held {
                self.close()
            } else if !self.mixing {
                try? self.setCategory(mixing: true) // return to A2DP mixing while held idle
                if !self.engine.isRunning {
                    try? self.rearm()
                }
            }
        }
        return recording
    }

    public func cancel() {
        _ = stop()
    }

    /// Keeps chunk while recording; the recording's level callback then.
    private func append(_ chunk: UnsafeBufferPointer<Float>) -> (@Sendable (Float) -> Void)? {
        lock.withLock {
            guard running else { return nil }
            samples.append(contentsOf: chunk)
            return onLevel
        }
    }

    /// On the queue: removes observers and tap, stops and resets the engine,
    /// and gives the audio back to other apps.
    private func close() {
        held = false
        mixing = false
        lock.withLock {
            running = false
            recordingStartedAt = nil
            onLevel = nil
            onInterrupted = nil
            onLost = nil
        }
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
        observers = []
        stopEngine()
        #if os(iOS)
        if sessionActive {
            sessionActive = false
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
        #endif
    }

    /// A chunk's level for the meter: its RMS on a -50...0 dB scale.
    static func level<C: Collection<Float>>(_ chunk: C) -> Float {
        guard !chunk.isEmpty else { return 0 }
        var sum: Float = 0
        for s in chunk {
            sum += s * s
        }
        let rms = (sum / Float(chunk.count)).squareRoot()
        let db = 20 * log10(max(rms, 1e-6))
        return max(0, min(1, (db + 50) / 50))
    }
}
