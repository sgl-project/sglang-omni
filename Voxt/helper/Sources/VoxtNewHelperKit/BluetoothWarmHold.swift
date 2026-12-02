import Foundation

// Warm-hold state machine for Stereo HFP Bluetooth inputs (e.g. AirPods).
//
// Opening a Bluetooth microphone normally requires macOS to renegotiate the
// headset from A2DP playback (tacl) to bidirectional audio (tsco), producing
// 1-4 s of digital zeros at the start of a dictation. After capture stops,
// macOS disconnects SCO again within ~2 s unless an IOProc stays attached.
//
// On devices that support Stereo HFP (48 kHz stereo downlink alongside the
// mic), requesting Stereo HFP before capture starts and holding a zero-stream
// Core Audio IOProc for a short linger window keeps consecutive dictations
// starting in tens of milliseconds without degrading music playback, lighting
// the macOS microphone indicator, or blocking idle sleep.
//
// Core Audio is behind BluetoothWarmHoldHardware (the executable's
// CoreAudioBluetoothWarmHold), so every transition is tested with a fake.

/// A Bluetooth input capable of Stereo HFP and its paired control device.
public struct StereoHFPDevice: Equatable, Sendable {
    public let inputID: UInt32
    /// The device that owns Stereo HFP format properties (the paired `:output`
    /// device on split AirPods devices, or `inputID` on a unified device).
    public let outputID: UInt32
    public let uid: String

    public init(inputID: UInt32, outputID: UInt32, uid: String) {
        self.inputID = inputID
        self.outputID = outputID
        self.uid = uid
    }
}

/// Core Audio operations for Stereo HFP activation and zero-stream warm-hold.
public protocol BluetoothWarmHoldHardware: AnyObject, Sendable {
    /// Returns the Stereo HFP descriptor if `inputID` is a Bluetooth input
    /// whose paired device supports and enables Stereo HFP without running in a
    /// degraded (<44.1 kHz) call profile; nil otherwise.
    func stereoHFPDevice(for inputID: UInt32) -> StereoHFPDevice?
    func isAlive(_ deviceID: UInt32) -> Bool
    /// Sets `kBluetoothAudioDevicePropertyFormat` (`btfo`): 1 for Stereo HFP, 0 for default.
    func setBluetoothFormat(_ format: Int, on outputID: UInt32) -> Bool
    /// Starts a no-op IOProc with all stream usage flags cleared so Core Audio
    /// keeps the transport warm while reporting `isRecording = false`.
    func startZeroStreamHold(on inputID: UInt32, onDeviceGone: @escaping @Sendable () -> Void) -> Bool
    func stopZeroStreamHold(on inputID: UInt32)
    /// Sets `kAudioHardwarePropertySleepingIsAllowed` (`slep`) on the system object.
    func setSleepingIsAllowed(_ allowed: Bool)
}

/// Schedules a one-shot linger timeout and returns a closure that cancels it.
public typealias LingerScheduler = @Sendable (TimeInterval, @escaping @Sendable () -> Void) -> (@Sendable () -> Void)

/// Manages Stereo HFP format activation and post-recording zero-stream linger.
/// Thread-safe; all transitions serialize on an internal lock.
public final class BluetoothWarmHold: @unchecked Sendable {
    public static let defaultLingerSeconds: TimeInterval = 20.0
    /// Minimum sample rate (Hz) considered non-degraded (44.1 kHz / 48 kHz vs
    /// 8/16/24 kHz legacy mono HFP).
    public static let minHighQualitySampleRate: Double = 44100.0

    private let hardware: BluetoothWarmHoldHardware
    private let lingerSeconds: TimeInterval
    private let scheduleLinger: LingerScheduler
    private let lock = NSLock()

    private var activeDevice: StereoHFPDevice?
    private var btfoActive = false
    private var holdingInputID: UInt32?
    private var recording = false
    private var sleepingIsAllowed = true
    private var lingerGeneration: UInt64 = 0
    private var cancelLinger: (@Sendable () -> Void)?

    public init(hardware: BluetoothWarmHoldHardware,
                lingerSeconds: TimeInterval = BluetoothWarmHold.defaultLingerSeconds,
                scheduleLinger: @escaping LingerScheduler = BluetoothWarmHold.dispatchLinger) {
        self.hardware = hardware
        self.lingerSeconds = lingerSeconds
        self.scheduleLinger = scheduleLinger
    }

    public var isHolding: Bool { lock.withLock { holdingInputID != nil } }
    public var currentDevice: StereoHFPDevice? { lock.withLock { activeDevice } }

    /// Prepares Stereo HFP for `inputID` before capture starts. Returns the
    /// descriptor when the device should use Stereo HFP capture, or nil for
    /// non-Bluetooth and legacy HFP devices.
    public func beginRecording(inputID: UInt32) -> StereoHFPDevice? {
        lock.withLock {
            cancelPendingLingerLocked()
            guard let device = hardware.stereoHFPDevice(for: inputID) else {
                releaseAllLocked()
                return nil
            }
            if activeDevice != device {
                releaseAllLocked()
                guard hardware.setBluetoothFormat(1, on: device.outputID) else {
                    return nil
                }
                activeDevice = device
                btfoActive = true
            }
            recording = true
            setSleepingLocked(false)
            return device
        }
    }

    /// Transitions out of active capture. When `park` is true and the device is
    /// still alive, starts (or keeps) the zero-stream IOProc hold so the link
    /// stays warm for `lingerSeconds` while allowing Mac idle sleep and keeping
    /// the microphone indicator off. Call before stopping the active capture
    /// IOProc for make-before-break handover.
    public func endRecording(park: Bool) {
        lock.withLock {
            recording = false
            guard park, let device = activeDevice, hardware.isAlive(device.inputID) else {
                releaseAllLocked()
                return
            }
            if holdingInputID != device.inputID {
                stopHoldLocked()
                let inputID = device.inputID
                let started = hardware.startZeroStreamHold(on: inputID) { [weak self] in
                    self?.deviceGone(inputID)
                }
                guard started else {
                    releaseAllLocked()
                    return
                }
                holdingInputID = inputID
            }
            setSleepingLocked(true)
            scheduleLingerLocked()
        }
    }

    /// Releases any warm-hold, resets `btfo` to 0, and allows idle sleep.
    /// Call on system sleep and helper shutdown.
    public func releaseAll() {
        lock.withLock {
            recording = false
            releaseAllLocked()
        }
    }

    /// Called asynchronously by the hardware layer if the held device dies.
    public func deviceGone(_ inputID: UInt32) {
        lock.withLock {
            guard holdingInputID == inputID || activeDevice?.inputID == inputID else { return }
            recording = false
            releaseAllLocked()
        }
    }

    private func lingerExpired(generation: UInt64) {
        lock.withLock {
            guard generation == lingerGeneration, !recording else { return }
            cancelLinger = nil
            releaseAllLocked()
        }
    }

    private func scheduleLingerLocked() {
        cancelPendingLingerLocked()
        lingerGeneration &+= 1
        let gen = lingerGeneration
        cancelLinger = scheduleLinger(lingerSeconds) { [weak self] in
            self?.lingerExpired(generation: gen)
        }
    }

    private func cancelPendingLingerLocked() {
        lingerGeneration &+= 1
        cancelLinger?()
        cancelLinger = nil
    }

    private func stopHoldLocked() {
        if let id = holdingInputID {
            holdingInputID = nil
            hardware.stopZeroStreamHold(on: id)
        }
    }

    private func releaseAllLocked() {
        cancelPendingLingerLocked()
        stopHoldLocked()
        if btfoActive, let device = activeDevice {
            btfoActive = false
            if hardware.isAlive(device.outputID) {
                _ = hardware.setBluetoothFormat(0, on: device.outputID)
            }
        }
        activeDevice = nil
        setSleepingLocked(true)
    }

    private func setSleepingLocked(_ allowed: Bool) {
        guard sleepingIsAllowed != allowed else { return }
        sleepingIsAllowed = allowed
        hardware.setSleepingIsAllowed(allowed)
    }

    public static let dispatchLinger: LingerScheduler = { delay, action in
        let timer = DispatchSource.makeTimerSource(queue: lingerQueue)
        timer.schedule(deadline: .now() + delay)
        timer.setEventHandler {
            timer.cancel()
            action()
        }
        timer.resume()
        return { timer.cancel() }
    }

    private static let lingerQueue = DispatchQueue(label: "voxtnew.bluetooth.linger", qos: .utility)
}

/// Resolves the paired `:output` UID for a split Bluetooth `:input` UID.
public func pairedBluetoothOutputUID(for inputUID: String) -> String? {
    guard inputUID.hasSuffix(":input") else { return nil }
    return String(inputUID.dropLast(":input".count)) + ":output"
}
