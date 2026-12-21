@preconcurrency import AVFoundation
import Foundation
import os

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
    func hold(onLost: @escaping @Sendable (Error?) -> Void) async throws
    /// Closes the microphone, after the recording when one runs.
    func release()
}

public enum RecorderError: Error, Equatable {
    case microphoneDenied
    case busy
    case noInput
    case converter
}

/// Audio-session abstraction so MicRecorder's full session lifecycle and error
/// paths (including OSStatus 560557684, interruptions, and media-services reset)
/// execute and are tested identically on macOS and iOS.
protocol AudioSessionDriver: AnyObject {
    var recordPermissionGranted: Bool { get }
    func configure(mixWithOthers: Bool) throws
    func setActive(_ active: Bool) throws
    func observe(
        onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
        onMediaReset: @escaping @Sendable () -> Void
    ) -> [NSObjectProtocol]
    func removeObservers(_ observers: [NSObjectProtocol])
    /// AU2: the route's port types, the hardware rate and the channel counts; no port names or ids.
    func route() -> [String: any Sendable]
}

/// Audio-engine abstraction so tap installation, teardown, route changes, and
/// media-services rebuilds are deterministically testable in CI.
protocol AudioEngineDriver: AnyObject {
    var isRunning: Bool { get }
    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws
    func stopAndReset()
    func rebuild()
    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol
    func removeObserver(_ observer: NSObjectProtocol)
    /// AU2: the input node's format as the engine sees it.
    func inputFormat() -> [String: any Sendable]
}

/// Converts incoming microphone buffers of any hardware format (8/16/24/44.1/48 kHz,
/// mono or multi-channel) into 16 kHz mono Float32 samples, recreating the converter
/// safely whenever the hardware format changes across routes.
final class SampleConverter {
    private let targetFormat: AVAudioFormat
    private var inputFormat: AVAudioFormat?
    private var converter: AVAudioConverter?
    private var outputBuffer: AVAudioPCMBuffer?

    init?() {
        guard let target = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(Recording.sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            return nil
        }
        self.targetFormat = target
    }

    func reset() {
        converter?.reset()
    }

    /// Converts `buffer` into `Recording.sampleRate` mono Float32 samples and invokes `body`
    /// with the converted buffer slice. Returns `false` if the buffer was empty or could not be converted.
    @discardableResult
    func convert(_ buffer: AVAudioPCMBuffer, body: (UnsafeBufferPointer<Float>) -> Void) -> Bool {
        let frames = buffer.frameLength
        let format = buffer.format
        guard frames > 0, format.sampleRate > 0, format.channelCount > 0 else {
            return false
        }
        if inputFormat != format || converter == nil {
            guard let next = AVAudioConverter(from: format, to: targetFormat) else {
                return false
            }
            inputFormat = format
            converter = next
        }
        guard let converter else { return false }
        let ratio = targetFormat.sampleRate / format.sampleRate
        let capacity = AVAudioFrameCount(ceil(Double(frames) * ratio)) + 16
        if outputBuffer.map({ $0.frameCapacity < capacity }) ?? true {
            outputBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity)
        }
        guard let out = outputBuffer else { return false }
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
        guard error == nil, out.frameLength > 0, let channel = out.floatChannelData?[0] else {
            return false
        }
        body(UnsafeBufferPointer(start: channel, count: Int(out.frameLength)))
        return true
    }
}

private final class SystemAudioSessionDriver: AudioSessionDriver {
    var recordPermissionGranted: Bool {
        #if os(iOS)
        AVAudioApplication.shared.recordPermission == .granted
        #else
        true
        #endif
    }

    func configure(mixWithOthers: Bool) throws {
        #if os(iOS)
        // A held background session MUST keep .mixWithOthers and a single stable Bluetooth
        // configuration so starting dictation from the keyboard in the background never drops
        // .mixWithOthers or calls setActive(true) as an interrupting session (which iOS rejects
        // with OSStatus 560557684 / AVAudioSessionErrorCodeCannotInterruptOthers).
        var options: AVAudioSession.CategoryOptions = [mixWithOthers ? .mixWithOthers : .duckOthers, .defaultToSpeaker]
        #if compiler(>=6.2)
        options.insert(.allowBluetoothHFP)
        #else
        options.insert(.allowBluetooth)
        #endif
        let session = AVAudioSession.sharedInstance()
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            var hqOptions = options
            hqOptions.insert(.bluetoothHighQualityRecording)
            do {
                try session.setCategory(.playAndRecord, mode: .default, options: hqOptions)
            } catch {
                try session.setCategory(.playAndRecord, mode: .default, options: options)
            }
        } else {
            try session.setCategory(.playAndRecord, mode: .default, options: options)
        }
        #else
        try session.setCategory(.playAndRecord, mode: .default, options: options)
        #endif
        try session.setAllowHapticsAndSystemSoundsDuringRecording(true)
        #endif
    }

    func setActive(_ active: Bool) throws {
        #if os(iOS)
        if active {
            try AVAudioSession.sharedInstance().setActive(true)
        } else {
            try AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        }
        #endif
    }

    func observe(
        onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
        onMediaReset: @escaping @Sendable () -> Void
    ) -> [NSObjectProtocol] {
        #if os(iOS)
        let center = NotificationCenter.default
        let session = AVAudioSession.sharedInstance()
        let interruption = center.addObserver(forName: AVAudioSession.interruptionNotification, object: session, queue: nil) { note in
            guard let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                  let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }
            let optionsRaw = note.userInfo?[AVAudioSessionInterruptionOptionKey] as? UInt ?? 0
            let shouldResume = AVAudioSession.InterruptionOptions(rawValue: optionsRaw).contains(.shouldResume)
            onInterruption(type == .began, shouldResume)
        }
        let reset = center.addObserver(forName: AVAudioSession.mediaServicesWereResetNotification, object: session, queue: nil) { _ in
            onMediaReset()
        }
        return [interruption, reset]
        #else
        return []
        #endif
    }

    func removeObservers(_ observers: [NSObjectProtocol]) {
        for observer in observers {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func route() -> [String: any Sendable] {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        let route = session.currentRoute
        var fields: [String: any Sendable] = [
            "in": route.inputs.map(\.portType.rawValue).joined(separator: "+"),
            "out": route.outputs.map(\.portType.rawValue).joined(separator: "+"),
            "hw_rate": session.sampleRate, "in_ch": session.inputNumberOfChannels, "out_ch": session.outputNumberOfChannels,
        ]
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            fields["bt_hq"] = session.categoryOptions.contains(.bluetoothHighQualityRecording)
        }
        #endif
        return fields
        #else
        return [:]
        #endif
    }
}

private final class SystemAudioEngineDriver: AudioEngineDriver {
    private var engine = AVAudioEngine()

    var isRunning: Bool {
        engine.isRunning
    }

    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        stopAndReset()
        let input = engine.inputNode
        let hwFormat = input.inputFormat(forBus: 0)
        let outFormat = input.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0,
              outFormat.sampleRate > 0, outFormat.channelCount > 0 else {
            throw RecorderError.noInput
        }
        // Pass format: nil so AVAudioEngine binds the tap to the live hardware format instead
        // of raising an uncatchable ObjC NSException if the route format transitions mid-call.
        input.installTap(onBus: 0, bufferSize: 1024, format: nil) { buffer, _ in
            onBuffer(buffer)
        }
        do {
            engine.prepare()
            try engine.start()
        } catch {
            stopAndReset()
            throw error
        }
    }

    func stopAndReset() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        engine.reset()
    }

    func rebuild() {
        stopAndReset()
        engine = AVAudioEngine()
    }

    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol {
        NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil) { _ in
            handler()
        }
    }

    func removeObserver(_ observer: NSObjectProtocol) {
        NotificationCenter.default.removeObserver(observer)
    }

    func inputFormat() -> [String: any Sendable] {
        let format = engine.inputNode.inputFormat(forBus: 0)
        return ["node_rate": format.sampleRate, "node_ch": Int(format.channelCount)]
    }
}

/// The microphone through AVAudioEngine, converted to 16 kHz mono as it
/// comes in. The engine and the audio session are only touched on a
/// serial queue, off the main thread (iOS warns that activating a
/// session there can freeze the UI); the samples are under the lock.
public final class MicRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    /// Grace period after a recording starts during which an engine
    /// configuration change (such as a route switch right after start)
    /// re-arms the engine instead of interrupting the recording.
    static let startupRouteChangeGrace: TimeInterval = 1.0
    /// Minimum interval between level meter updates (20 Hz max).
    static let levelInterval: TimeInterval = 0.05

    enum ConfigurationChangeAction: Equatable {
        case rearmRecording
        case interruptRecording
        case rearmHeld
    }

    private let session: AudioSessionDriver
    private let engine: AudioEngineDriver
    static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "VoxtKit", category: "microphone")
    let queue = DispatchQueue(label: "voxt.recorder", qos: .userInitiated)
    private let lock = NSLock()
    private let clock: @Sendable () -> TimeInterval
    private var samples: [Float] = []
    /// Under the lock: recording (the tap keeps samples), when it started,
    /// and the current recording's callbacks.
    private var running = false
    private var recordingStartedAt: TimeInterval?
    private var lastLevelAt: TimeInterval?
    private var onLevel: (@Sendable (Float) -> Void)?
    private var onInterrupted: (@Sendable () -> Void)?
    private var onLost: (@Sendable (Error?) -> Void)?
    /// On the queue: held open between recordings (hold()).
    private var held = false
    /// On the queue: whether the audio session is configured with .mixWithOthers.
    private var mixing = false
    /// On the queue: resources acquired in begin() that close() must release.
    private var sessionActive = false
    /// On the queue: between an interruption's start and end (a call); re-arming then only fails and drops the hold.
    private var interrupted = false
    private var sessionObservers: [NSObjectProtocol] = []
    private var engineObserver: NSObjectProtocol?
    /// AU2: one line per audio stage failure, notification, rebuild and first frame; metadata only, nil when off.
    /// Under the lock: the diagnostics switch swaps it on the main thread while the queue and notifications read it.
    public var trace: (@Sendable (_ event: String, _ fields: [String: any Sendable]) -> Void)? {
        get { lock.withLock { traceSink } }
        set { lock.withLock { traceSink = newValue } }
    }
    private var traceSink: (@Sendable (_ event: String, _ fields: [String: any Sendable]) -> Void)?

    public convenience init() {
        self.init(
            session: SystemAudioSessionDriver(),
            engine: SystemAudioEngineDriver(),
            clock: { ProcessInfo.processInfo.systemUptime }
        )
    }

    init(
        session: AudioSessionDriver = SystemAudioSessionDriver(),
        engine: AudioEngineDriver = SystemAudioEngineDriver(),
        clock: @escaping @Sendable () -> TimeInterval
    ) {
        self.session = session
        self.engine = engine
        self.clock = clock
    }

    deinit {
        session.removeObservers(sessionObservers)
        if let engineObserver {
            engine.removeObserver(engineObserver)
        }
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
                    } else if !self.engine.isRunning || !self.sessionActive {
                        // An interruption (a call) deactivated the session even when the engine still says it runs.
                        // A held background session stays mixable (.mixWithOthers) so re-arming
                        // from the background never triggers OSStatus 560557684.
                        do {
                            try self.rearm(mixing: true)
                        } catch {
                            self.failHeld(error)
                            throw error
                        }
                    }
                    self.record(onLevel: onLevel, onInterrupted: onInterrupted) // a held microphone records at once
                })
            }
        }
    }

    public func hold(onLost: @escaping @Sendable (Error?) -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                continuation.resume(with: Result {
                    if !self.engine.isRunning {
                        try self.open(mixing: true)
                    } else if !self.lock.withLock({ self.running }) && !self.mixing {
                        try self.setCategory(mixing: true)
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
            lastLevelAt = nil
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
        guard session.recordPermissionGranted else {
            throw RecorderError.microphoneDenied
        }
        try step("configure", "open") { try setCategory(mixing: mixing) }
        try step("activate", "open") { try session.setActive(true) }
        sessionActive = true
        installObservers()
        try startEngine("open")
    }

    /// On the queue: runs one stage, reporting its failure.
    private func step(_ stage: String, _ path: String, _ body: () throws -> Void) throws {
        do {
            try body()
        } catch {
            report(stage, path, error)
            throw error
        }
    }

    private func report(_ stage: String, _ path: String, _ error: Error) {
        let e = error as NSError
        let route = session.route().merging(engine.inputFormat()) { $1 }
        // Release builds set no trace: the failing stage, its code and the route (port types and formats only) go to the system log.
        Self.log.error("mic_failed stage=\(stage, privacy: .public) path=\(path, privacy: .public) domain=\(e.domain, privacy: .public) code=\(e.code, privacy: .public) route=\(route.sorted { $0.key < $1.key }.map { "\($0.key)=\($0.value)" }.joined(separator: " "), privacy: .public)")
        trace?("mic_failed", route.merging(["stage": stage, "path": path, "domain": e.domain, "code": e.code]) { $1 })
    }

    private func audioFields() -> [String: any Sendable] {
        trace == nil ? [:] : session.route().merging(engine.inputFormat()) { $1 }
    }

    private func setCategory(mixing: Bool) throws {
        try session.configure(mixWithOthers: mixing)
        self.mixing = mixing
    }

    /// On the queue: installs the hardware tap and starts the engine; path is "open" or "rearm" (re-ready).
    private func startEngine(_ path: String) throws {
        do {
            try startInputTap()
        } catch {
            let e = error as NSError
            let zeroFormat = error as? RecorderError == .noInput
            guard zeroFormat || e.code == Int(kAudioUnitErr_FormatNotSupported)
                && (e.domain == "com.apple.coreaudio.avfaudio" || e.domain == NSOSStatusErrorDomain) else {
                report("engine_start", path, error)
                throw error
            }
            report(zeroFormat ? "input_format" : "engine_start", path, error)
            // An engine kept across a route change can still read the previous route's input format (0 Hz after a
            // Bluetooth input goes, or one the new route rejects). Try a fresh graph once.
            rebuildEngineObserver()
            do {
                try startInputTap()
            } catch {
                let e = error as NSError
                Self.log.error("mic_rebuild ok=false domain=\(e.domain, privacy: .public) code=\(e.code, privacy: .public)")
                trace?("mic_rebuild", ["ok": false, "domain": e.domain, "code": e.code])
                throw error
            }
            trace?("mic_rebuild", ["ok": true])
        }
        interrupted = false
        trace?("mic_started", audioFields().merging(["path": path]) { $1 })
    }

    private func startInputTap() throws {
        guard let converter = SampleConverter() else {
            throw RecorderError.converter
        }
        final class TapState: @unchecked Sendable {
            var converting = false
            var first = true
        }
        let tapState = TapState()
        let startedAt = clock()
        try engine.startTap { [weak self] buffer in
            guard let self else { return }
            if tapState.first, let trace = self.trace {
                tapState.first = false
                let fields: [String: any Sendable] = ["rate": buffer.format.sampleRate, "ch": Int(buffer.format.channelCount),
                                                      "ms": Int((self.clock() - startedAt) * 1000)]
                self.queue.async { trace("mic_first_frame", fields) }
            }
            // A held microphone that does not record converts nothing; a
            // new recording starts the converter afresh.
            guard self.lock.withLock({ self.running }) else {
                tapState.converting = false
                return
            }
            if !tapState.converting {
                tapState.converting = true
                converter.reset()
            }
            converter.convert(buffer) { chunk in
                if let onLevel = self.append(chunk) {
                    onLevel(Self.level(chunk))
                }
            }
        }
    }

    /// On the queue: removes the tap and stops/resets the engine.
    private func stopEngine() {
        engine.stopAndReset()
    }

    /// On the queue: opens the engine again after the system stopped it
    /// (for example after an interruption or route change).
    private func rearm(mixing: Bool) throws {
        stopEngine()
        if self.mixing != mixing || !sessionActive {
            try step("configure", "rearm") { try setCategory(mixing: mixing) }
        }
        if !sessionActive {
            try step("activate", "rearm") { try session.setActive(true) }
            sessionActive = true
        }
        try startEngine("rearm")
    }

    /// On the queue: closes a held session that can no longer run and notifies onLost.
    private func failHeld(_ error: Error?) {
        let lost = lock.withLock { onLost }
        close()
        lost?(error)
    }

    /// On the queue: re-arms a held microphone, or reports it lost.
    private func rearmHeld() {
        guard held, !interrupted, !lock.withLock({ running }) else { return }
        do {
            try rearm(mixing: true)
        } catch {
            failHeld(error)
        }
    }

    static func configurationChangeAction(running: Bool, startedAt: TimeInterval?, now: TimeInterval,
                                          grace: TimeInterval = startupRouteChangeGrace) -> ConfigurationChangeAction {
        // Always attempt to re-arm an active recording across route/configuration changes
        // (Bluetooth handoff, lock screen, system notification) so long voice notes never cut off;
        // handleConfigurationChange falls back to notifyInterrupted() if re-arming throws.
        return running ? .rearmRecording : .rearmHeld
    }

    private func notifyInterrupted() {
        let recording = lock.withLock { running ? onInterrupted : nil }
        recording?()
    }

    /// On the queue: handles AVAudioEngineConfigurationChange.
    /// Within the startup grace window, re-arms the engine and keeps recording.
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

    private func installObservers() {
        removeObservers()
        sessionObservers = session.observe(
            onInterruption: { [weak self] began, shouldResume in
                guard let self else { return }
                self.trace?("mic_interruption", ["began": began, "resume": shouldResume])
                if began {
                    self.notifyInterrupted()
                    self.queue.async {
                        self.sessionActive = false
                        self.interrupted = true
                    }
                } else {
                    self.queue.async {
                        self.interrupted = false
                        guard self.held, !self.lock.withLock({ self.running }) else { return }
                        if shouldResume {
                            self.rearmHeld()
                        }
                    }
                }
            },
            onMediaReset: { [weak self] in
                guard let self else { return }
                self.trace?("mic_media_reset", [:])
                self.notifyInterrupted()
                self.queue.async {
                    self.sessionActive = false
                    self.interrupted = false
                    self.rebuildEngineObserver()
                    if self.held && !self.lock.withLock({ self.running }) {
                        self.rearmHeld()
                    }
                }
            }
        )
        installEngineObserver()
    }

    private func installEngineObserver() {
        if let engineObserver {
            engine.removeObserver(engineObserver)
        }
        engineObserver = engine.observeConfigurationChange { [weak self] in
            guard let self else { return }
            self.queue.async {
                self.trace?("mic_config_change", self.audioFields().merging(["recording": self.lock.withLock { self.running }]) { $1 })
                self.handleConfigurationChange(
                    rearmRecording: { try self.rearm(mixing: self.held) },
                    rearmIdle: { self.rearmHeld() }
                )
            }
        }
    }

    private func rebuildEngineObserver() {
        if let engineObserver {
            engine.removeObserver(engineObserver)
            self.engineObserver = nil
        }
        engine.rebuild()
        installEngineObserver()
    }

    private func removeObservers() {
        session.removeObservers(sessionObservers)
        sessionObservers = []
        if let engineObserver {
            engine.removeObserver(engineObserver)
            self.engineObserver = nil
        }
    }

    public func samples(from index: Int) -> [Float] {
        lock.withLock { index >= 0 && index < samples.count ? Array(samples[index...]) : [] }
    }

    public func stop() -> Recording {
        let recording = lock.withLock {
            running = false
            recordingStartedAt = nil
            lastLevelAt = nil
            onLevel = nil
            onInterrupted = nil
            defer { samples = [] }
            return Recording(samples: samples)
        }
        queue.async {
            if !self.held {
                self.close()
            } else if !self.engine.isRunning {
                self.rearmHeld()
            }
        }
        return recording
    }

    public func cancel() {
        _ = stop()
    }

    /// Keeps chunk while recording; returns the level callback at most once
    /// per levelInterval to avoid 47 Hz main-actor redraw churn.
    func append(_ chunk: UnsafeBufferPointer<Float>) -> (@Sendable (Float) -> Void)? {
        let now = clock()
        return lock.withLock {
            guard running else { return nil }
            if samples.isEmpty, let trace = traceSink, let startedAt = recordingStartedAt {  // P0: press to first frame of this take
                let ms = Int((now - startedAt) * 1000)
                queue.async { trace("take_first_frame", ["ms": ms]) }
            }
            samples.append(contentsOf: chunk)
            guard let callback = onLevel else { return nil }
            if let last = lastLevelAt, now >= last, now - last < Self.levelInterval {
                return nil
            }
            lastLevelAt = now
            return callback
        }
    }

    /// On the queue: removes observers and tap, stops and resets the engine,
    /// and gives the audio back to other apps.
    private func close() {
        held = false
        mixing = false
        interrupted = false
        lock.withLock {
            running = false
            recordingStartedAt = nil
            lastLevelAt = nil
            onLevel = nil
            onInterrupted = nil
            onLost = nil
        }
        removeObservers()
        stopEngine()
        if sessionActive {
            sessionActive = false
            try? session.setActive(false)
        }
    }

    /// RMS level mapped to 0...1 on a log scale (-50...0 dB).
    static func level(_ samples: UnsafeBufferPointer<Float>) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sum: Float = 0
        for s in samples { sum += s * s }
        let rms = sqrt(sum / Float(samples.count))
        let db = 20 * log10(max(rms, 1e-6))
        return min(max((db + 50) / 50, 0), 1)
    }

    static func level(_ samples: [Float]) -> Float {
        samples.withUnsafeBufferPointer { level($0) }
    }
}
