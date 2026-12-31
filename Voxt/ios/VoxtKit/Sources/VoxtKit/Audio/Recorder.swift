@preconcurrency import AVFoundation
import Foundation
import VoxtBridge

/// Acoustic capture profile matched to the recording context:
/// - `.closeFieldDictation`: Keyboard & handheld dictation — bottom cardioid capsule + built-in VoiceProcessingIO.
/// - `.ambientMeeting`: Main App capture — bottom omnidirectional capsule + RemoteIO (VPIO off) so
///   across-the-table speakers are captured clearly instead of being gated as background noise.
public enum AudioCaptureProfile: String, Equatable, Sendable {
    case closeFieldDictation
    case ambientMeeting
}

/// Records the microphone for a session.
public protocol AudioRecorder: AnyObject, Sendable {
    /// Starts recording; onLevel gets the input's level (0...1) about
    /// twenty times a second, on any thread. onInterrupted runs when the
    /// system interrupts audio or changes the route mid-recording.
    /// Opening the audio session can block for long (Bluetooth inputs), so it is async.
    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws
    /// Starts recording using an explicit acoustic capture profile.
    func start(
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws
    /// Starts recording bound to a caller-supplied lease token so stale/cancelled
    /// attempts can never tear down another session's active recording.
    func start(
        lease: UUID,
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws
    /// The samples recorded so far from index on, for the take on disk.
    func samples(from index: Int) -> [Float]
    /// Stops and returns what was recorded; the audio closes after.
    func stop() -> Recording
    /// Stops and drops what was recorded.
    func cancel()
    /// Stops and drops only if the active recording matches `lease`.
    func cancel(lease: UUID)
    /// Marks a pending or active start lease as cancelled before/while it opens.
    func markLeaseCancelled(_ lease: UUID)
    /// Whether host VoiceProcessingIO is active for the current capture route.
    var isVoiceProcessingActive: Bool { get }
    /// Current audio input port type raw value (e.g. "MicrophoneBuiltIn", "BluetoothHFP").
    var activeInputPortType: String? { get }
    /// Currently available hardware microphone inputs.
    var availableAudioInputs: [AudioInputOption] { get }
    /// Explicitly chosen microphone port UID, or nil when Automatic.
    var preferredInputUID: String? { get }
    /// Registers a handler fired when available inputs or active input route changes.
    func setInputRouteChangeHandler(_ handler: (@Sendable (String?, [AudioInputOption]) -> Void)?)
    /// Switches the active microphone input (`nil` = Automatic) seamlessly, including mid-recording.
    @discardableResult
    func switchInput(to uid: String?) async throws -> String?
}

public extension AudioRecorder {
    var activeInputDeviceName: String? { nil }
    var isVoiceProcessingActive: Bool { true }
    var activeInputPortType: String? { nil }
    var availableAudioInputs: [AudioInputOption] { [] }
    var preferredInputUID: String? { nil }
    func setInputRouteChangeHandler(_ handler: (@Sendable (String?, [AudioInputOption]) -> Void)?) {}
    @discardableResult
    func switchInput(to uid: String?) async throws -> String? { nil }

    func start(
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws {
        try await start(onLevel: onLevel, onInterrupted: onInterrupted)
    }

    func start(
        lease: UUID,
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws {
        try await start(profile: profile, onLevel: onLevel, onInterrupted: onInterrupted)
    }

    func start(onLevel: @escaping @Sendable (Float) -> Void) async throws {
        try await start(onLevel: onLevel, onInterrupted: {})
    }

    func cancel(lease: UUID) {
        cancel()
    }

    func markLeaseCancelled(_ lease: UUID) {}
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
    case inputUnavailable(String)
}

/// Audio-session abstraction so MicRecorder's full session lifecycle and error
/// paths (including OSStatus 560557684, interruptions, and media-services reset)
/// execute and are tested identically on macOS and iOS.
protocol AudioSessionDriver: AnyObject {
    var recordPermissionGranted: Bool { get }
    func configure(mixWithOthers: Bool) throws
    func configure(mixWithOthers: Bool, preferredInputUID: String?) throws
    func setActive(_ active: Bool) throws
    func setPreferredIOBufferDuration(_ seconds: TimeInterval)
    func availableAudioInputs() -> [AudioInputOption]
    func currentAudioInputName() -> String?
    func setPreferredAudioInput(uid: String?) throws
    func observe(
        onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
        onMediaReset: @escaping @Sendable () -> Void
    ) -> [NSObjectProtocol]
    func observeRouteChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol?
    func removeObservers(_ observers: [NSObjectProtocol])
}

extension AudioSessionDriver {
    func configure(mixWithOthers: Bool, preferredInputUID: String?) throws {
        try configure(mixWithOthers: mixWithOthers)
    }
    func setPreferredIOBufferDuration(_ seconds: TimeInterval) {}
    func availableAudioInputs() -> [AudioInputOption] { [] }
    func currentAudioInputName() -> String? { nil }
    func setPreferredAudioInput(uid: String?) throws {}
    func observeRouteChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol? { nil }
}

/// Engine driver for active microphone capture. `stopAndReset()` / `rebuild()`
/// never access `inputNode` unless a tap was actually installed.
protocol AudioEngineDriver: AnyObject {
    var isRunning: Bool { get }
    var voiceProcessingStatus: String { get }
    var activeInputPortType: String? { get }
    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws
    func startTap(profile: AudioCaptureProfile, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws
    func startTap(profile: AudioCaptureProfile, allowVoiceProcessing: Bool, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws
    func setVoiceProcessingBypassed(_ bypassed: Bool)
    func stopAndReset()
    func rebuild()
    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol
    func removeObserver(_ observer: NSObjectProtocol)
}

extension AudioEngineDriver {
    var voiceProcessingStatus: String { "off" }
    var activeInputPortType: String? { nil }
    func setVoiceProcessingBypassed(_ bypassed: Bool) {}

    func startTap(profile: AudioCaptureProfile, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try startTap(onBuffer: onBuffer)
    }

    func startTap(profile: AudioCaptureProfile, allowVoiceProcessing: Bool, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try startTap(profile: profile, onBuffer: onBuffer)
    }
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
        // Fast path: 16 kHz mono non-interleaved Float32 needs zero resampling and avoids
        // AVAudioConverter's 4096-frame single-pass cap on large callbacks.
        if format.commonFormat == .pcmFormatFloat32,
           format.channelCount == 1,
           !format.isInterleaved,
           abs(format.sampleRate - targetFormat.sampleRate) < 1.0,
           let channel = buffer.floatChannelData?[0] {
            body(UnsafeBufferPointer(start: channel, count: Int(frames)))
            return true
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
        var fed = false
        var producedAny = false
        // Drain converter in case a single pass caps output at an internal chunk size.
        for _ in 0..<8 {
            out.frameLength = 0
            var error: NSError?
            let status = converter.convert(to: out, error: &error) { _, inputStatus in
                if fed {
                    inputStatus.pointee = .noDataNow
                    return nil
                }
                fed = true
                inputStatus.pointee = .haveData
                return buffer
            }
            guard error == nil, out.frameLength > 0, let channel = out.floatChannelData?[0] else {
                break
            }
            producedAny = true
            body(UnsafeBufferPointer(start: channel, count: Int(out.frameLength)))
            if status != .haveData {
                break
            }
        }
        return producedAny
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
        try configure(mixWithOthers: mixWithOthers, preferredInputUID: nil)
    }

    func configure(mixWithOthers: Bool, preferredInputUID: String?) throws {
        #if os(iOS)
        // A held background session MUST keep .mixWithOthers and a single stable Bluetooth
        // configuration so starting dictation from the keyboard in the background never drops
        // .mixWithOthers or calls setActive(true) as an interrupting session (which iOS rejects
        // with OSStatus 560557684 / AVAudioSessionErrorCodeCannotInterruptOthers).
        let base: AVAudioSession.CategoryOptions = [mixWithOthers ? .mixWithOthers : .duckOthers, .defaultToSpeaker]
        let session = AVAudioSession.sharedInstance()
        let preferBuiltIn = MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: session.isOtherAudioPlaying,
            outputPortTypes: session.currentRoute.outputs.map(\.portType.rawValue),
            inputPortTypes: session.currentRoute.inputs.map(\.portType.rawValue),
            preferredInputUID: preferredInputUID
        )
        var standard = base
        if !preferBuiltIn {
            #if compiler(>=6.2)
            standard.insert(.allowBluetoothHFP)
            #else
            standard.insert(.allowBluetooth)
            #endif
        }
        // Always use standard Bluetooth HFP (.allowBluetoothHFP) rather than iOS 26+
        // .bluetoothHighQualityRecording ("Studio-Quality" 48 kHz room capture):
        // Studio-Quality disables AirPods H2 onboard beamforming and captures unfiltered
        // mall/subway room noise, whereas HFP 24 kHz engages AirPods H2 hardware beamforming
        // once (while host VoiceProcessingIO stays OFF on Bluetooth HFP to prevent double-gating).
        do {
            try session.setCategory(.playAndRecord, mode: .default, options: standard)
            DiagnosticsLog.shared.record(.audio, "audio.session.category", fields: [
                "mixWithOthers": mixWithOthers ? "true" : "false",
                "btHighQuality": "disabled(voiceProcessing)",
                "btRoute": preferBuiltIn ? "builtInOverA2DP" : "allowHFP",
            ])
        } catch {
            DiagnosticsLog.shared.record(.audio, "audio.session.category", fields: [
                "mixWithOthers": mixWithOthers ? "true" : "false",
                "btHighQuality": "fallback",
                "btRoute": preferBuiltIn ? "builtInOverA2DP" : "allowHFP",
                "fallbackErr": error.localizedDescription,
            ])
            try session.setCategory(.playAndRecord, mode: .default, options: base)
        }
        try? session.setAllowHapticsAndSystemSoundsDuringRecording(true)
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

    func setPreferredIOBufferDuration(_ seconds: TimeInterval) {
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setPreferredIOBufferDuration(seconds)
        #endif
    }

    func availableAudioInputs() -> [AudioInputOption] {
        #if os(iOS)
        let ports = AVAudioSession.sharedInstance().availableInputs ?? []
        return ports.map { port in
            AudioInputOption(
                id: port.uid,
                name: port.portName,
                portType: port.portType.rawValue,
                isBuiltIn: port.portType == .builtInMic
            )
        }
        #else
        return []
        #endif
    }

    func currentAudioInputName() -> String? {
        #if os(iOS)
        let name = AVAudioSession.sharedInstance().currentRoute.inputs.first?.portName
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (name?.isEmpty == false) ? name : nil
        #else
        return nil
        #endif
    }

    func setPreferredAudioInput(uid: String?) throws {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        guard let uid, !uid.isEmpty else {
            try session.setPreferredInput(nil)
            return
        }
        let ports = session.availableInputs ?? []
        guard let matched = ports.first(where: { $0.uid == uid || (uid == "__builtin__" && $0.portType == .builtInMic) }) else {
            throw RecorderError.inputUnavailable(uid)
        }
        try session.setPreferredInput(matched)
        #endif
    }

    func observeRouteChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol? {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        return NotificationCenter.default.addObserver(forName: AVAudioSession.routeChangeNotification, object: session, queue: nil) { _ in
            handler()
        }
        #else
        return nil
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
}

private final class SystemAudioEngineDriver: AudioEngineDriver, @unchecked Sendable {
    private let engineLock = NSLock()
    private var _engine = AVAudioEngine()
    private var tapInstalled = false
    private var _voiceProcessingStatus = "off"
    private var _activeInputPortType: String?

    var voiceProcessingStatus: String {
        engineLock.withLock { _voiceProcessingStatus }
    }

    var activeInputPortType: String? {
        engineLock.withLock { _activeInputPortType }
    }

    private func setVoiceProcessingStatus(_ status: String) {
        engineLock.withLock { _voiceProcessingStatus = status }
    }

    private func setActiveInputPortType(_ portType: String?) {
        engineLock.withLock { _activeInputPortType = portType }
    }

    private var currentEngine: AVAudioEngine {
        engineLock.withLock { _engine }
    }

    private func replaceEngine(_ next: AVAudioEngine) {
        engineLock.withLock { _engine = next }
    }

    var isRunning: Bool {
        currentEngine.isRunning
    }

    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try startTap(profile: .closeFieldDictation, onBuffer: onBuffer)
    }

    func startTap(profile: AudioCaptureProfile, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try startTap(profile: profile, allowVoiceProcessing: true, onBuffer: onBuffer)
    }

    func startTap(profile: AudioCaptureProfile, allowVoiceProcessing: Bool, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        stopAndReset()
        #if os(iOS)
        let inputPort = AVAudioSession.sharedInstance().currentRoute.inputs.first
        let currentPort = inputPort?.portType.rawValue
        setActiveInputPortType((currentPort?.isEmpty == false) ? currentPort : nil)
        let btHQActive = Self.isBluetoothHighQualityRecordingActive(on: inputPort)
        let hwVoiceCallProc = inputPort?.hasHardwareVoiceCallProcessing ?? false
        let wantVP = MicRecorder.shouldEnableVoiceProcessing(
            portType: currentPort,
            isBluetoothHighQualityRecordingEnabled: btHQActive,
            hasHardwareVoiceCallProcessing: hwVoiceCallProc,
            profile: profile,
            isBackgroundStandby: !allowVoiceProcessing
        )
        if wantVP {
            do {
                try startTapInternal(enableVoiceProcessing: true, onBuffer: onBuffer)
                setVoiceProcessingStatus("enabled")
                return
            } catch {
                // Fall back seamlessly to standard RemoteIO if VoiceProcessingIO fails
                // on this route or simulator so recording is never blocked.
                rebuild()
                setVoiceProcessingStatus("fallback(\(error.localizedDescription))")
                try startTapInternal(enableVoiceProcessing: false, onBuffer: onBuffer)
                return
            }
        } else {
            if currentEngine.inputNode.isVoiceProcessingEnabled {
                rebuild()
            }
            if !allowVoiceProcessing {
                setVoiceProcessingStatus("off(standby)")
            } else if profile == .ambientMeeting {
                setVoiceProcessingStatus("off(ambient)")
            } else {
                setVoiceProcessingStatus(btHQActive ? "off(btHQ)" : "off(\(currentPort ?? "none"))")
            }
        }
        #endif
        try startTapInternal(enableVoiceProcessing: false, onBuffer: onBuffer)
    }

    #if os(iOS)
    static func isBluetoothHighQualityRecordingActive(on port: AVAudioSessionPortDescription?) -> Bool {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            return port?.bluetoothMicrophoneExtension?.highQualityRecording.isEnabled == true
        }
        #endif
        return false
    }
    #endif

    private func startTapInternal(
        enableVoiceProcessing: Bool,
        onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void
    ) throws {
        #if os(iOS)
        if enableVoiceProcessing {
            // ALWAYS start from a fresh AVAudioEngine when enabling VoiceProcessingIO:
            // reusing an engine after `stopAndReset()` / CoreAudio interruption leaves
            // the VoiceProcessing AU graph in a broken zombie state (forcing app kill).
            let fresh = AVAudioEngine()
            replaceEngine(fresh)
            tapInstalled = false
            let input = fresh.inputNode
            try input.setVoiceProcessingEnabled(true)
            input.isVoiceProcessingAGCEnabled = true
            input.isVoiceProcessingBypassed = false
            if #available(iOS 17.0, *) {
                input.voiceProcessingOtherAudioDuckingConfiguration = AVAudioVoiceProcessingOtherAudioDuckingConfiguration(
                    enableAdvancedDucking: false,
                    duckingLevel: .min
                )
            }
        }
        #endif
        let eng = currentEngine
        let input = eng.inputNode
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
        tapInstalled = true
        do {
            eng.prepare()
            try eng.start()
        } catch {
            stopAndReset()
            throw error
        }
    }

    func stopAndReset() {
        let eng = currentEngine
        if tapInstalled {
            eng.inputNode.removeTap(onBus: 0)
            tapInstalled = false
        }
        eng.stop()
        eng.reset()
    }

    func setVoiceProcessingBypassed(_ bypassed: Bool) {
        #if os(iOS)
        let eng = currentEngine
        guard eng.isRunning, eng.inputNode.isVoiceProcessingEnabled else { return }
        eng.inputNode.isVoiceProcessingBypassed = bypassed
        #endif
    }

    func rebuild() {
        stopAndReset()
        replaceEngine(AVAudioEngine())
        tapInstalled = false
    }

    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol {
        NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: nil, queue: nil) { [weak self] note in
            guard let self, (note.object as AnyObject?) === self.currentEngine else { return }
            handler()
        }
    }

    func removeObserver(_ observer: NSObjectProtocol) {
        NotificationCenter.default.removeObserver(observer)
    }
}

/// The microphone through AVAudioEngine, converted to 16 kHz mono as it
/// comes in. The engine and the audio session are only touched on a
/// serial queue, off the main thread (iOS warns that activating a
/// session there can freeze the UI); the samples are under the lock.
public final class MicRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    /// Low-latency hardware I/O buffer used while actively recording (~23 ms).
    public static let activeIOBufferDuration: TimeInterval = 0.023
    /// Coarse hardware I/O buffer used during background mic standby (~93 ms) to cut CPU wakeups ~4x.
    public static let idleIOBufferDuration: TimeInterval = 0.093

    /// Prefers the built-in iPhone microphone when another app is actively playing audio over
    /// Bluetooth A2DP (without an existing HFP link) so starting dictation does not trigger a
    /// 2–3 s HFP renegotiation or degrade stereo playback. An explicit non-nil `preferredInputUID`
    /// overrides this guard so user choice always wins.
    public static func shouldPreferBuiltInOverHFP(
        isOtherAudioPlaying: Bool,
        outputPortTypes: [String],
        inputPortTypes: [String],
        preferredInputUID: String? = nil
    ) -> Bool {
        if let preferredInputUID, !preferredInputUID.isEmpty {
            return false
        }
        guard isOtherAudioPlaying else { return false }
        let hasA2DPOutput = outputPortTypes.contains("BluetoothA2DPOutput")
        let hasHFP = outputPortTypes.contains("BluetoothHFP") || inputPortTypes.contains("BluetoothHFP")
        return hasA2DPOutput && !hasHFP
    }
    /// Grace period after a recording starts during which an engine
    /// configuration change (such as a route switch right after start)
    /// re-arms the engine instead of interrupting the recording.
    static let startupRouteChangeGrace: TimeInterval = 1.0
    /// Minimum interval between level meter updates (20 Hz max).
    static let levelInterval: TimeInterval = 0.05
    /// Fixed-size 1-second (16,000-sample / 64 KB) paged block capacity so the CoreAudio
    /// tap thread never performs multi-MB Array reallocations while holding `lock`.
    private static let blockCapacity = Recording.sampleRate

    enum ConfigurationChangeAction: Equatable {
        case rearmRecording
        case interruptRecording
        case rearmHeld
    }

    /// Describes a candidate built-in microphone capsule and its supported polar patterns.
    struct BuiltInMicCandidate: Equatable, Sendable {
        enum Orientation: Int, Equatable, Sendable {
            case bottom = 0
            case front = 1
            case back = 2
            case other = 3
        }

        enum PolarPattern: Int, Equatable, Sendable {
            case cardioid = 0
            case subcardioid = 1
            case omnidirectional = 2
            case other = 3
        }

        var id: Int
        var orientation: Orientation
        var supportedPatterns: [PolarPattern]
    }

    struct BuiltInMicChoice: Equatable, Sendable {
        var id: Int
        var pattern: BuiltInMicCandidate.PolarPattern
    }

    /// Picks the best built-in `.bottom` microphone polar pattern for `profile`:
    /// - `.closeFieldDictation`: directional `.cardioid` (fallback `.subcardioid`) to reject off-axis noise.
    /// - `.ambientMeeting`: `.omnidirectional` (fallback `.subcardioid`, never `.stereo` on `.bottom`) to
    ///   capture both nearby and across-the-table speakers evenly.
    static func preferredBuiltInMicChoice(
        from candidates: [BuiltInMicCandidate],
        profile: AudioCaptureProfile = .closeFieldDictation
    ) -> BuiltInMicChoice? {
        let bottom = candidates.filter { $0.orientation == .bottom }
        guard !bottom.isEmpty else { return nil }
        switch profile {
        case .closeFieldDictation:
            let directional = bottom.compactMap { candidate -> (BuiltInMicCandidate, BuiltInMicCandidate.PolarPattern)? in
                if candidate.supportedPatterns.contains(.cardioid) {
                    return (candidate, .cardioid)
                }
                if candidate.supportedPatterns.contains(.subcardioid) {
                    return (candidate, .subcardioid)
                }
                return nil
            }
            guard let best = directional.sorted(by: { $0.1.rawValue < $1.1.rawValue }).first else { return nil }
            return BuiltInMicChoice(id: best.0.id, pattern: best.1)
        case .ambientMeeting:
            for candidate in bottom {
                if candidate.supportedPatterns.contains(.omnidirectional) {
                    return BuiltInMicChoice(id: candidate.id, pattern: .omnidirectional)
                }
            }
            for candidate in bottom {
                if candidate.supportedPatterns.contains(.subcardioid) {
                    return BuiltInMicChoice(id: candidate.id, pattern: .subcardioid)
                }
            }
            return nil
        }
    }

    /// Enables Apple's host-side hardware `VoiceProcessingIO` (multi-mic spatial beamforming
    /// and ambient noise suppression) ONLY on the built-in iPhone microphone during
    /// `.closeFieldDictation` when no hardware voice-call DSP is already active.
    ///
    /// `.ambientMeeting` keeps `VoiceProcessingIO` OFF (RemoteIO) so distant voices across a table
    /// are never suppressed as background noise.
    /// Returns true when the active input port is a personal close-to-mouth
    /// headset/Bluetooth microphone rather than a tabletop built-in mic.
    public static func isCloseFieldHeadsetPort(_ portType: String?) -> Bool {
        guard let portType, !portType.isEmpty else { return false }
        switch portType {
        case "BluetoothHFP", "BluetoothLE", "BluetoothA2DP", "HeadsetMic":
            return true
        default:
            return false
        }
    }

    static func shouldEnableVoiceProcessing(
        portType: String?,
        isBluetoothHighQualityRecordingEnabled: Bool,
        hasHardwareVoiceCallProcessing: Bool = false,
        profile: AudioCaptureProfile = .closeFieldDictation,
        isBackgroundStandby: Bool = false
    ) -> Bool {
        guard !isBackgroundStandby else { return false }
        guard profile == .closeFieldDictation else { return false }
        guard let portType, !portType.isEmpty else { return false }
        guard !isBluetoothHighQualityRecordingEnabled, !hasHardwareVoiceCallProcessing else { return false }
        return portType == "MicrophoneBuiltIn"
    }

    private let session: AudioSessionDriver
    private let engine: AudioEngineDriver
    private let queue = DispatchQueue(label: "voxt.recorder", qos: .userInitiated)
    private let lock = NSLock()
    private let clock: @Sendable () -> TimeInterval
    private let activationRetryDelays: [TimeInterval]
    private var sampleBlocks: [ContiguousArray<Float>] = []
    private var totalSamples = 0
    /// Under the lock: recording (the tap keeps samples), lease ownership, when it started,
    /// and the current recording's callbacks.
    private var running = false
    private var activeRecordingLease: UUID?
    private var cancelledLeases: Set<UUID> = []
    private var recordingStartedAt: TimeInterval?
    private var lastLevelAt: TimeInterval?
    private var onLevel: (@Sendable (Float) -> Void)?
    private var onInterrupted: (@Sendable () -> Void)?
    private var onLost: (@Sendable () -> Void)?
    private var pcm16Sink: (@Sendable (Data) -> Void)?
    private var _preferredInputUID: String?
    private var onInputRouteChanged: (@Sendable (String?, [AudioInputOption]) -> Void)?
    /// On the queue: held open between recordings (hold()).
    private var held = false
    /// On the queue: whether the audio session is configured with .mixWithOthers.
    private var mixing = false
    /// On the queue: active acoustic capture profile currently armed on the engine.
    private var activeProfile: AudioCaptureProfile = .closeFieldDictation
    /// On the queue: resources acquired in begin() that close() must release.
    private var sessionActive = false
    /// On the queue: true between `interruption(began)` and `interruption(ended)` so
    /// mid-interruption AVAudioEngineConfigurationChange events are deferred instead
    /// of prematurely tearing down a held background session.
    private var audioInterrupted = false
    private var sessionObservers: [NSObjectProtocol] = []
    private var routeObserver: NSObjectProtocol?
    private var engineObserver: NSObjectProtocol?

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
        clock: @escaping @Sendable () -> TimeInterval,
        activationRetryDelays: [TimeInterval] = [0.15, 0.30, 0.50, 0.80]
    ) {
        self.session = session
        self.engine = engine
        self.clock = clock
        self.activationRetryDelays = activationRetryDelays
    }

    deinit {
        session.removeObservers(sessionObservers)
        if let routeObserver {
            session.removeObservers([routeObserver])
        }
        if let engineObserver {
            engine.removeObserver(engineObserver)
        }
    }

    /// Asks for the microphone; true when allowed.
    public static func requestPermission() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }

    public func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        try await start(profile: .closeFieldDictation, onLevel: onLevel, onInterrupted: onInterrupted)
    }

    public func start(
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws {
        try await start(lease: UUID(), profile: profile, onLevel: onLevel, onInterrupted: onInterrupted)
    }

    public func start(
        lease: UUID,
        profile: AudioCaptureProfile,
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                continuation.resume(with: Result {
                    if self.lock.withLock({ self.cancelledLeases.remove(lease) != nil }) {
                        throw CancellationError()
                    }
                    guard !self.lock.withLock({ self.running }) else {
                        throw RecorderError.busy
                    }
                    let wasOpenBeforeStart = self.held || self.engine.isRunning
                    if !self.held {
                        try self.open(mixing: false, profile: profile)
                    } else if !self.engine.isRunning || self.activeProfile != profile {
                        // A held background session MUST stay mixable (.mixWithOthers) so re-arming
                        // from the background or switching capture profile never triggers OSStatus 560557684.
                        do {
                            try self.rearm(mixing: true, profile: profile, retryActivation: true)
                        } catch {
                            // Keep the held session alive on transient activation refusals (e.g. Siri
                            // still releasing audio). Only tear down on non-transient errors or an
                            // exhausted cannotInterruptOthers (560557684) refusal where iOS revoked hold.
                            if !Self.isTransientActivationError(error) || (error as NSError).code == 560_557_684 {
                                self.failHeld(reason: "start_rearm_failed", error: error)
                            }
                            throw error
                        }
                    }
                    guard self.record(lease: lease, onLevel: onLevel, onInterrupted: onInterrupted) else {
                        if !self.held && !wasOpenBeforeStart {
                            self.close()
                        } else if self.held && (!self.engine.isRunning || self.activeProfile != .closeFieldDictation) {
                            self.rearmHeld()
                        }
                        throw CancellationError()
                    }
                })
            }
        }
    }

    public func hold(onLost: @escaping @Sendable () -> Void) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            queue.async {
                continuation.resume(with: Result {
                    // iOS requires AVAudioEngine.inputNode to be started while the container app
                    // is in the foreground (starting inputNode later from background fails with
                    // OSStatus 561145187 / cannotStartRecording, and silent output players are
                    // suspended by RunningBoard). Hold the mixable engine open while active;
                    // buffers are discarded unless `running == true`.
                    if !self.engine.isRunning {
                        try self.open(mixing: true, profile: .closeFieldDictation)
                    } else if !self.mixing {
                        try self.setCategory(mixing: true)
                    }
                    self.held = true
                    self.lock.withLock { self.onLost = onLost }
                    if !self.lock.withLock({ self.running }) {
                        self.applyIdlePowerMode(true)
                    }
                })
            }
        }
    }

    /// Toggles standby vs active recording power profile on an open held engine without tearing down
    /// the audio session (avoids iOS background reactivation refusal OSStatus 561145187).
    private func applyIdlePowerMode(_ idle: Bool) {
        engine.setVoiceProcessingBypassed(idle)
        session.setPreferredIOBufferDuration(idle ? Self.idleIOBufferDuration : Self.activeIOBufferDuration)
    }

    public func release() {
        queue.async {
            self.held = false
            self.audioInterrupted = false
            self.lock.withLock { self.onLost = nil }
            if !self.lock.withLock({ self.running }) {
                self.close()
            }
        }
    }

    public var activeInputDeviceName: String? {
        if let name = session.currentAudioInputName(), !name.isEmpty {
            return name
        }
        #if os(iOS)
        let name = AVAudioSession.sharedInstance().currentRoute.inputs.first?.portName
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (name?.isEmpty == false) ? name : nil
        #else
        return nil
        #endif
    }

    public var availableAudioInputs: [AudioInputOption] {
        session.availableAudioInputs()
    }

    public var preferredInputUID: String? {
        lock.withLock { _preferredInputUID }
    }

    public func setInputRouteChangeHandler(_ handler: (@Sendable (String?, [AudioInputOption]) -> Void)?) {
        lock.withLock { onInputRouteChanged = handler }
    }

    /// Switches microphone input seamlessly, including mid-recording, while preserving
    /// every buffered sample and automatically re-evaluating VPIO, polar pattern, and
    /// hardware sample-rate conversion. If the requested input is unavailable, leaves
    /// the active recording completely uninterrupted.
    @discardableResult
    public func switchInput(to uid: String?) async throws -> String? {
        let normalized = (uid?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty == false)
            ? uid?.trimmingCharacters(in: .whitespacesAndNewlines)
            : nil
        return try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result {
                    let oldName = self.activeInputDeviceName
                    let previousUID = self.lock.withLock { self._preferredInputUID }
                    let wasRunning = self.lock.withLock { self.running }
                    if let normalized {
                        let available = self.session.availableAudioInputs()
                        if !available.isEmpty && !available.contains(where: { $0.id == normalized || (normalized == "__builtin__" && $0.isBuiltIn) }) {
                            // Ensure BT HFP isn't hidden solely by A2DP guard before failing on external UID.
                            if self.sessionActive {
                                try? self.session.configure(mixWithOthers: self.mixing, preferredInputUID: normalized)
                            }
                            let refreshed = self.session.availableAudioInputs()
                            if !refreshed.contains(where: { $0.id == normalized || (normalized == "__builtin__" && $0.isBuiltIn) }) {
                                if self.sessionActive {
                                    try? self.session.configure(mixWithOthers: self.mixing, preferredInputUID: previousUID)
                                }
                                throw RecorderError.inputUnavailable(normalized)
                            }
                        }
                    }
                    if self.sessionActive {
                        try self.session.configure(mixWithOthers: self.mixing, preferredInputUID: normalized)
                    }
                    do {
                        try self.session.setPreferredAudioInput(uid: normalized)
                    } catch {
                        if self.sessionActive {
                            try? self.session.configure(mixWithOthers: self.mixing, preferredInputUID: previousUID)
                        }
                        throw error
                    }
                    self.lock.withLock { self._preferredInputUID = normalized }
                    if wasRunning {
                        try self.rearm(mixing: self.mixing, profile: self.activeProfile)
                    } else if self.held && self.sessionActive {
                        try self.rearm(mixing: true, profile: .closeFieldDictation)
                        self.applyIdlePowerMode(true)
                    }
                    let newName = self.activeInputDeviceName
                    let inputs = self.session.availableAudioInputs()
                    DiagnosticsLog.shared.record(.audio, "audio.input.switched", fields: [
                        "from": oldName ?? "none",
                        "to": newName ?? "none",
                        "portType": self.activeInputPortType ?? "none",
                        "vpio": self.engine.voiceProcessingStatus,
                        "midRecording": wasRunning ? "true" : "false",
                    ])
                    let cb = self.lock.withLock { self.onInputRouteChanged }
                    cb?(newName, inputs)
                    return newName
                })
            }
        }
    }

    func appendForTesting(_ samples: [Float]) {
        samples.withUnsafeBufferPointer { _ = append($0) }
    }

    public var isVoiceProcessingActive: Bool {
        engine.voiceProcessingStatus == "enabled"
    }

    public var activeInputPortType: String? {
        if let port = engine.activeInputPortType, !port.isEmpty {
            return port
        }
        #if os(iOS)
        let port = AVAudioSession.sharedInstance().currentRoute.inputs.first?.portType.rawValue
        return (port?.isEmpty == false) ? port : nil
        #else
        return nil
        #endif
    }

    /// Optional incremental sink receiving raw 16 kHz mono little-endian PCM16 chunks
    /// as audio arrives, encoded outside `lock` to keep CoreAudio tap latency O(chunk).
    public var onPCM16Chunk: (@Sendable (Data) -> Void)? {
        get { lock.withLock { pcm16Sink } }
        set { lock.withLock { pcm16Sink = newValue } }
    }

    /// Starts keeping samples, with this recording's callbacks. False if the lease was cancelled first: checked under
    /// the same lock, or a cancel in between left the microphone recording and the next start busy.
    @discardableResult
    func record(
        lease: UUID = UUID(),
        onLevel: @escaping @Sendable (Float) -> Void,
        onInterrupted: @escaping @Sendable () -> Void
    ) -> Bool {
        let startedAt = clock()
        let started = lock.withLock {
            guard cancelledLeases.remove(lease) == nil else { return false }
            sampleBlocks.removeAll(keepingCapacity: false)
            var first = ContiguousArray<Float>()
            first.reserveCapacity(Self.blockCapacity)
            sampleBlocks.append(first)
            totalSamples = 0
            self.onLevel = onLevel
            self.onInterrupted = onInterrupted
            recordingStartedAt = startedAt
            lastLevelAt = nil
            activeRecordingLease = lease
            running = true
            return true
        }
        if started {
            applyIdlePowerMode(false)
            recordCurrentAudioRoute(event: "audio.route")
        }
        return started
    }

    /// On the queue: opens the session and the tap; a failure part way
    /// closes only what was opened.
    private func open(mixing: Bool, profile: AudioCaptureProfile = .closeFieldDictation) throws {
        close()
        do {
            try begin(mixing: mixing, profile: profile)
        } catch {
            close()
            throw error
        }
    }

    /// Transient OSStatus codes seen when Siri, another interrupting app, or `mediaserverd`
    /// is still releasing or resetting audio hardware during a background AppIntent launch.
    static func isTransientActivationError(_ error: Error) -> Bool {
        let code = (error as NSError).code
        return code == 560_557_684      // cannotInterruptOthers
            || code == 561_145_187      // cannotStartRecording
            || code == 1_936_290_409    // siriIsRecording
            || code == 1_836_282_486    // mediaServicesFailed
            || code == 561_017_449      // insufficientPriority
    }

    private func activateSessionWithRetry(mixing: Bool) throws {
        var attempt = 0
        while true {
            do {
                try setCategory(mixing: mixing)
                try session.setActive(true)
                return
            } catch {
                let ns = error as NSError
                guard attempt < activationRetryDelays.count, Self.isTransientActivationError(error) else {
                    throw error
                }
                DiagnosticsLog.shared.record(.audio, "audio.activate.retry", fields: [
                    "attempt": "\(attempt + 1)",
                    "osStatus": "\(ns.code)",
                ])
                if ns.code == 1_836_282_486 {
                    engine.rebuild()
                }
                let delay = activationRetryDelays[attempt]
                if delay > 0 {
                    Thread.sleep(forTimeInterval: delay)
                }
                attempt += 1
            }
        }
    }

    private func begin(mixing: Bool, profile: AudioCaptureProfile) throws {
        guard session.recordPermissionGranted else {
            throw RecorderError.microphoneDenied
        }
        // Register mediaServicesWereReset and interruption observers BEFORE activating
        // AVAudioSession so a reset during background handoff is never missed.
        installObservers()
        let prefUID = lock.withLock { _preferredInputUID }
        try activateSessionWithRetry(mixing: mixing)
        sessionActive = true
        activeProfile = profile
        if let prefUID {
            do {
                try session.setPreferredAudioInput(uid: prefUID)
            } catch {
                // Previously saved device was unplugged before start: clear stale preference
                // and continue with the live system route so starting dictation never fails.
                DiagnosticsLog.shared.record(.audio, "audio.input.preferred_missing", fields: [
                    "uid": prefUID,
                ])
                lock.withLock { _preferredInputUID = nil }
                try? session.configure(mixWithOthers: mixing, preferredInputUID: nil)
                try? session.setPreferredAudioInput(uid: nil)
            }
        }
        configurePreferredBuiltInMic(profile: profile)
        try startEngine(profile: profile)
    }

    private func setCategory(mixing: Bool) throws {
        let prefUID = lock.withLock { _preferredInputUID }
        try session.configure(mixWithOthers: mixing, preferredInputUID: prefUID)
        self.mixing = mixing
    }

    /// Configures the built-in bottom microphone capsule's polar pattern for `profile`:
    /// directional cardioid for close-field keyboard dictation, omnidirectional for ambient meetings.
    private func configurePreferredBuiltInMic(profile: AudioCaptureProfile) {
        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        guard let currentPort = session.currentRoute.inputs.first, currentPort.portType == .builtInMic,
              let builtIn = session.availableInputs?.first(where: { $0.portType == .builtInMic }),
              let sources = builtIn.dataSources, !sources.isEmpty else {
            return
        }
        let candidates: [BuiltInMicCandidate] = sources.enumerated().map { idx, source in
            let orientation: BuiltInMicCandidate.Orientation = switch source.orientation {
            case .bottom: .bottom
            case .front: .front
            case .back: .back
            default: .other
            }
            let patterns: [BuiltInMicCandidate.PolarPattern] = (source.supportedPolarPatterns ?? []).map { pattern in
                switch pattern {
                case .cardioid: .cardioid
                case .subcardioid: .subcardioid
                case .omnidirectional: .omnidirectional
                default: .other
                }
            }
            return BuiltInMicCandidate(id: idx, orientation: orientation, supportedPatterns: patterns)
        }
        guard let choice = Self.preferredBuiltInMicChoice(from: candidates, profile: profile),
              sources.indices.contains(choice.id) else {
            return
        }
        let chosen = sources[choice.id]
        let avPattern: AVAudioSession.PolarPattern = {
            switch choice.pattern {
            case .cardioid: return .cardioid
            case .subcardioid: return .subcardioid
            case .omnidirectional: return .omnidirectional
            case .other: return .omnidirectional
            }
        }()
        let patternName: String = {
            switch choice.pattern {
            case .cardioid: return "cardioid"
            case .subcardioid: return "subcardioid"
            case .omnidirectional: return "omnidirectional"
            case .other: return "other"
            }
        }()
        var polarSetErr: String?
        do {
            try chosen.setPreferredPolarPattern(avPattern)
        } catch {
            polarSetErr = error.localizedDescription
        }
        var sourceSetErr: String?
        do {
            try builtIn.setPreferredDataSource(chosen)
        } catch {
            sourceSetErr = error.localizedDescription
        }
        recordCurrentAudioRoute(
            event: "audio.route.configured",
            extra: [
                "captureProfile": profile.rawValue,
                "preferredPattern": patternName,
                "polarErr": polarSetErr ?? "none",
                "sourceErr": sourceSetErr ?? "none",
            ]
        )
        #endif
    }

    private func recordCurrentAudioRoute(event: String, extra: [String: String] = [:]) {
        #if os(iOS)
        let av = AVAudioSession.sharedInstance()
        let input = av.currentRoute.inputs.first
        let selectedSource = input?.selectedDataSource
        let orientationStr: String = {
            guard let o = selectedSource?.orientation else { return "none" }
            switch o {
            case .bottom: return "bottom"
            case .front: return "front"
            case .back: return "back"
            case .top: return "top"
            case .left: return "left"
            case .right: return "right"
            default: return o.rawValue
            }
        }()
        let polarStr: String = {
            guard let p = selectedSource?.selectedPolarPattern else { return "none" }
            switch p {
            case .cardioid: return "cardioid"
            case .subcardioid: return "subcardioid"
            case .omnidirectional: return "omnidirectional"
            case .stereo: return "stereo"
            default: return p.rawValue
            }
        }()
        let availPolarsStr: String = {
            let patterns = selectedSource?.supportedPolarPatterns ?? []
            guard !patterns.isEmpty else { return "none" }
            return patterns.map { p in
                switch p {
                case .cardioid: return "cardioid"
                case .subcardioid: return "subcardioid"
                case .omnidirectional: return "omni"
                case .stereo: return "stereo"
                default: return p.rawValue
                }
            }.joined(separator: ",")
        }()
        let micModeStr: String = {
            switch AVCaptureDevice.activeMicrophoneMode {
            case .standard: return "standard"
            case .wideSpectrum: return "wideSpectrum"
            case .voiceIsolation: return "voiceIsolation"
            @unknown default: return "unknown"
            }
        }()
        var fields: [String: String] = [
            "portType": input?.portType.rawValue ?? "none",
            "portName": input?.portName ?? "none",
            "micSource": selectedSource?.dataSourceName ?? "default",
            "orientation": orientationStr,
            "polar": polarStr,
            "availPolars": availPolarsStr,
            "voiceProcessing": engine.voiceProcessingStatus,
            "captureProfile": activeProfile.rawValue,
            "btHighQualityActive": SystemAudioEngineDriver.isBluetoothHighQualityRecordingActive(on: input) ? "true" : "false",
            "hwVoiceCallProc": (input?.hasHardwareVoiceCallProcessing ?? false) ? "true" : "false",
            "micMode": micModeStr,
            "hwRate": "\(Int(av.sampleRate.rounded()))",
            "channels": "\(av.inputNumberOfChannels)",
            "ioBufMs": String(format: "%.1f", av.ioBufferDuration * 1000),
            "inputGain": String(format: "%.2f", av.inputGain),
            "mode": av.mode.rawValue,
        ]
        for (k, v) in extra {
            fields[k] = v
        }
        DiagnosticsLog.shared.record(.audio, event, fields: fields)
        #endif
    }

    /// On the queue: installs the hardware tap and starts the engine.
    private func startEngine(profile: AudioCaptureProfile) throws {
        guard let converter = SampleConverter() else {
            throw RecorderError.converter
        }
        final class TapState: @unchecked Sendable {
            var converting = false
        }
        let tapState = TapState()
        let onBuffer: @Sendable (AVAudioPCMBuffer) -> Void = { [weak self] buffer in
            // A held microphone that does not record converts nothing; a
            // new recording starts the converter afresh.
            guard let self, self.lock.withLock({ self.running }) else {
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
        do {
            try engine.startTap(profile: profile, allowVoiceProcessing: !mixing, onBuffer: onBuffer)
        } catch {
            let e = error as NSError
            guard error as? RecorderError == .noInput || e.code == Int(kAudioUnitErr_FormatNotSupported)
                && (e.domain == "com.apple.coreaudio.avfaudio" || e.domain == NSOSStatusErrorDomain) else { throw error }
            // An engine kept across a route change can still read the previous route's input format (0 Hz after a
            // Bluetooth input goes, or one the new route rejects). Try a fresh engine once.
            rebuildEngineObserver()
            do {
                try engine.startTap(profile: profile, allowVoiceProcessing: !mixing, onBuffer: onBuffer)
            } catch {
                DiagnosticsLog.shared.record(.audio, "audio.engine.rebuild", fields: ["ok": "false", "osStatus": "\((error as NSError).code)"])
                throw error
            }
            DiagnosticsLog.shared.record(.audio, "audio.engine.rebuild", fields: ["ok": "true", "osStatus": "\(e.code)"])
        }
    }

    /// On the queue: removes the tap and stops/resets the engine.
    private func stopEngine() {
        engine.stopAndReset()
    }

    /// On the queue: opens the engine again after the system stopped it
    /// (for example after an interruption or route change) or when switching capture profile.
    private func rearm(mixing: Bool, profile: AudioCaptureProfile, retryActivation: Bool = false) throws {
        stopEngine()
        if !sessionActive {
            if retryActivation {
                try activateSessionWithRetry(mixing: mixing)
            } else {
                try setCategory(mixing: mixing)
                // Passive rearms run on the serial queue during interruptions/route changes;
                // keep them non-blocking instead of sleeping inside activation retries.
                try session.setActive(true)
            }
            sessionActive = true
        } else if self.mixing != mixing {
            try setCategory(mixing: mixing)
        }
        activeProfile = profile
        configurePreferredBuiltInMic(profile: profile)
        try startEngine(profile: profile)
    }

    /// On the queue: closes a held session that can no longer run and notifies onLost.
    private func failHeld(reason: String = "rearm_failed", error: Error? = nil) {
        var fields: [String: String] = ["reason": reason]
        if let error {
            let ns = error as NSError
            fields["osStatus"] = String(ns.code)
            fields["err"] = String(error.localizedDescription.prefix(160))
        }
        DiagnosticsLog.shared.record(.audio, "audio.hold.lost", fields: fields)
        audioInterrupted = false
        let lost = lock.withLock { onLost }
        close()
        lost?()
    }

    /// On the queue: re-arms a held microphone, or reports it lost unless `soft` is true
    /// (used when an interruption ended without `.shouldResume` so a transient OS refusal
    /// does not destroy the hold prematurely).
    private func rearmHeld(soft: Bool = false) {
        guard held, !lock.withLock({ running }) else { return }
        if audioInterrupted {
            DiagnosticsLog.shared.record(.audio, "audio.hold.rearm", fields: ["action": "deferred_interrupted"])
            return
        }
        do {
            try rearm(mixing: true, profile: .closeFieldDictation)
            if !lock.withLock({ running }) {
                applyIdlePowerMode(true)
            }
            DiagnosticsLog.shared.record(.audio, "audio.hold.rearm", fields: ["ok": "true", "soft": soft ? "true" : "false"])
        } catch {
            let ns = error as NSError
            DiagnosticsLog.shared.record(.audio, "audio.hold.rearm", fields: [
                "ok": "false",
                "soft": soft ? "true" : "false",
                "osStatus": String(ns.code),
                "err": String(error.localizedDescription.prefix(160)),
            ])
            if !soft {
                failHeld(reason: "rearm_failed", error: error)
            }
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
            guard !audioInterrupted else {
                recordCurrentAudioRoute(event: "audio.route.changed", extra: ["action": "deferred_interrupted"])
                return
            }
            do {
                try rearmRecording()
                recordCurrentAudioRoute(event: "audio.route.changed", extra: ["action": "rearmed"])
            } catch {
                recordCurrentAudioRoute(event: "audio.route.changed", extra: ["action": "interrupted", "err": error.localizedDescription])
                notifyInterrupted()
            }
        case .interruptRecording:
            recordCurrentAudioRoute(event: "audio.route.changed", extra: ["action": "interrupted"])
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
                if began {
                    self.notifyInterrupted()
                    self.queue.async {
                        let wasRunning = self.lock.withLock { self.running }
                        self.audioInterrupted = true
                        self.sessionActive = false
                        DiagnosticsLog.shared.record(.audio, "audio.interruption", fields: [
                            "phase": "began",
                            "wasHeld": self.held ? "true" : "false",
                            "wasRunning": wasRunning ? "true" : "false",
                        ])
                    }
                } else {
                    self.queue.async {
                        let wasRunning = self.lock.withLock { self.running }
                        self.audioInterrupted = false
                        DiagnosticsLog.shared.record(.audio, "audio.interruption", fields: [
                            "phase": "ended",
                            "shouldResume": shouldResume ? "true" : "false",
                            "wasHeld": self.held ? "true" : "false",
                            "wasRunning": wasRunning ? "true" : "false",
                        ])
                        guard self.held, !wasRunning else { return }
                        // Always attempt re-arm on interruption end: when `shouldResume == false`
                        // (common when another app like Codex releases audio without `.notifyOthersOnDeactivation`),
                        // use soft re-arm so success restores the engine immediately while a background OS
                        // refusal leaves the hold alive instead of killing DictationHost.
                        self.rearmHeld(soft: !shouldResume)
                    }
                }
            },
            onMediaReset: { [weak self] in
                guard let self else { return }
                self.notifyInterrupted()
                self.queue.async {
                    self.audioInterrupted = false
                    self.sessionActive = false
                    DiagnosticsLog.shared.record(.audio, "audio.media_reset", fields: ["wasHeld": self.held ? "true" : "false"])
                    self.rebuildEngineObserver()
                    if self.held && !self.lock.withLock({ self.running }) {
                        self.rearmHeld()
                    }
                }
            }
        )
        routeObserver = session.observeRouteChange { [weak self] in
            guard let self else { return }
            let name = self.activeInputDeviceName
            let inputs = self.session.availableAudioInputs()
            let cb = self.lock.withLock { self.onInputRouteChanged }
            cb?(name, inputs)
        }
        installEngineObserver()
    }

    private func installEngineObserver() {
        if let engineObserver {
            engine.removeObserver(engineObserver)
        }
        engineObserver = engine.observeConfigurationChange { [weak self] in
            guard let self else { return }
            self.queue.async {
                self.handleConfigurationChange(
                    rearmRecording: { try self.rearm(mixing: self.held || self.mixing, profile: self.activeProfile) },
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
        routeObserver = session.observeRouteChange { [weak self] in
            guard let self else { return }
            let name = self.activeInputDeviceName
            let inputs = self.session.availableAudioInputs()
            let cb = self.lock.withLock { self.onInputRouteChanged }
            cb?(name, inputs)
        }
        installEngineObserver()
    }

    private func removeObservers() {
        session.removeObservers(sessionObservers)
        sessionObservers = []
        if let routeObserver {
            session.removeObservers([routeObserver])
            self.routeObserver = nil
        }
        if let engineObserver {
            engine.removeObserver(engineObserver)
            self.engineObserver = nil
        }
    }

    public func samples(from index: Int) -> [Float] {
        lock.withLock {
            guard index >= 0, index < totalSamples else { return [] }
            let count = totalSamples - index
            var out: [Float] = []
            out.reserveCapacity(count)
            var blockIndex = index / Self.blockCapacity
            var offsetInBlock = index % Self.blockCapacity
            while blockIndex < sampleBlocks.count {
                let block = sampleBlocks[blockIndex]
                if offsetInBlock < block.count {
                    out.append(contentsOf: block[offsetInBlock...])
                }
                blockIndex += 1
                offsetInBlock = 0
            }
            return out
        }
    }

    public func stop() -> Recording {
        stopInternal(collectSamples: true)
    }

    public func cancel() {
        _ = stopInternal(collectSamples: false)
    }

    public func cancel(lease: UUID) {
        let matchesActive = lock.withLock { () -> Bool in
            _ = cancelledLeases.remove(lease)
            return activeRecordingLease == lease
        }
        if matchesActive {
            _ = stopInternal(collectSamples: false, requiredLease: lease)
        }
    }

    public func markLeaseCancelled(_ lease: UUID) {
        let shouldStop = lock.withLock { () -> Bool in
            if activeRecordingLease == lease {
                return true
            }
            if cancelledLeases.count > 64 {
                cancelledLeases.removeAll()
            }
            cancelledLeases.insert(lease)
            return false
        }
        if shouldStop {
            _ = stopInternal(collectSamples: false, requiredLease: lease)
        }
    }

    private func stopInternal(collectSamples: Bool, requiredLease: UUID? = nil) -> Recording {
        let outcome: (stopped: Bool, blocks: [ContiguousArray<Float>], count: Int) = lock.withLock {
            if let requiredLease, activeRecordingLease != requiredLease {
                return (false, [], 0)
            }
            running = false
            activeRecordingLease = nil
            recordingStartedAt = nil
            lastLevelAt = nil
            onLevel = nil
            onInterrupted = nil
            let captured = collectSamples ? (sampleBlocks, totalSamples) : ([], 0)
            sampleBlocks = []
            totalSamples = 0
            return (true, captured.0, captured.1)
        }
        guard outcome.stopped else {
            return Recording(samples: [])
        }
        let blocks = outcome.blocks
        let count = outcome.count
        queue.async {
            if !self.held {
                self.close()
            } else {
                if !self.engine.isRunning || self.activeProfile != .closeFieldDictation {
                    self.rearmHeld()
                }
                if self.held && !self.lock.withLock({ self.running }) {
                    self.applyIdlePowerMode(true)
                }
            }
        }
        guard collectSamples, count > 0 else {
            return Recording(samples: [])
        }
        var flat: [Float] = []
        flat.reserveCapacity(count)
        for block in blocks {
            flat.append(contentsOf: block)
        }
        return Recording(samples: flat)
    }

    /// Keeps chunk while recording in fixed-size 1 s blocks (zero multi-MB tap reallocation);
    /// forwards optional PCM16 chunks outside `lock` and returns the level callback at most
    /// once per levelInterval to avoid 47 Hz main-actor redraw churn.
    func append(_ chunk: UnsafeBufferPointer<Float>) -> (@Sendable (Float) -> Void)? {
        let now = clock()
        let (levelCallback, sink): ((@Sendable (Float) -> Void)?, (@Sendable (Data) -> Void)?) = lock.withLock {
            guard running else { return (nil, nil) }
            let count = chunk.count
            if count > 0, let base = chunk.baseAddress {
                var offset = 0
                while offset < count {
                    if sampleBlocks.isEmpty || sampleBlocks[sampleBlocks.count - 1].count >= Self.blockCapacity {
                        var next = ContiguousArray<Float>()
                        next.reserveCapacity(Self.blockCapacity)
                        sampleBlocks.append(next)
                    }
                    let lastIdx = sampleBlocks.count - 1
                    let space = Self.blockCapacity - sampleBlocks[lastIdx].count
                    let take = min(space, count - offset)
                    sampleBlocks[lastIdx].append(contentsOf: UnsafeBufferPointer(start: base.advanced(by: offset), count: take))
                    offset += take
                }
                totalSamples += count
            }
            let activeSink = pcm16Sink
            guard let callback = onLevel else { return (nil, activeSink) }
            if let last = lastLevelAt, now >= last, now - last < Self.levelInterval {
                return (nil, activeSink)
            }
            lastLevelAt = now
            return (callback, activeSink)
        }
        if let sink, !chunk.isEmpty {
            var pcm = Data(count: chunk.count * 2)
            pcm.withUnsafeMutableBytes { raw in
                guard let dst = raw.bindMemory(to: Int16.self).baseAddress else { return }
                for i in 0..<chunk.count {
                    dst[i] = WAV.pcm16(chunk[i])
                }
            }
            sink(pcm)
        }
        return levelCallback
    }

    /// On the queue: removes observers and tap, stops and resets the engine,
    /// and gives the audio back to other apps.
    private func close() {
        held = false
        mixing = false
        lock.withLock {
            running = false
            activeRecordingLease = nil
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
