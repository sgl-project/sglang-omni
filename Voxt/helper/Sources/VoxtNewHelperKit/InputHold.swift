import Foundation

// A Bluetooth headset's input, kept running between recordings
// (capture.start's holdSeconds, docs/helper-protocol.md). On AirPods a
// recording a few seconds after another one gives its first 100 ms, then
// about half a second of zeros; it does not while an IOProc runs on the
// input. So after a recording that keeps its engine (ParkedInput) the
// helper leaves one IOProc on that input with every stream off, for as
// long as the app asked (0: not at all): no audio is read, and the
// microphone is not in use. An IOProc that cannot have every stream off
// is not started.
//
// Only an input that runs at 44.1 kHz or more is held. A headset in the
// older call mode (8 to 24 kHz) would play in telephone quality for as
// long.
//
// A recording that starts on the held input reads it through an IOProc of
// its own instead of an engine (the executable's DirectInputTap).
//
// Core Audio is behind InputHoldHardware (the executable's
// CoreAudioInputHold), so the rules are tested with a fake (InputHoldTests).

/// The inputs as Core Audio has them.
public protocol InputHoldHardware: AnyObject, Sendable {
    /// Whether device is a Bluetooth input that runs at InputHold.minimumRate
    /// or more now.
    func holdable(_ device: UInt32) -> Bool
    /// Starts an IOProc on device with every stream off; false, with
    /// nothing left running, when Core Audio refused the IOProc or would
    /// not switch a stream off.
    func start(_ device: UInt32) -> Bool
    /// Stops that IOProc.
    func stop(_ device: UInt32)
}

/// Sets a one-shot timer and returns what cancels it.
public typealias HoldTimer = @Sendable (TimeInterval, @escaping @Sendable () -> Void) -> (@Sendable () -> Void)

/// The input held after a recording, at most one. Thread-safe.
public final class InputHold: @unchecked Sendable {
    /// Below this rate (Hz) a Bluetooth input is in the older call mode.
    public static let minimumRate = 44100.0

    private let hardware: InputHoldHardware
    private let timer: HoldTimer
    private let lock = NSLock()
    private var device: UInt32?
    private var cancel: (@Sendable () -> Void)?
    /// Counts the deadlines set: one that fires late is not the current one.
    private var deadlines = 0

    public init(hardware: InputHoldHardware, timer: @escaping HoldTimer = InputHold.wallTimer) {
        self.hardware = hardware
        self.timer = timer
    }

    deinit {
        cancel?()
        if let device { hardware.stop(device) }
    }

    /// The input held now.
    public var held: UInt32? { lock.withLock { device } }

    /// A recording is about to start on device. True when device is held
    /// and still an input to hold: the hold then stays, with no deadline as
    /// under a recording, and the recording reads the device through its
    /// own IOProc (DirectInputTap), since the device runs already. A held
    /// input that is no longer one to hold is let go: an engine opens it
    /// afresh. A recording that then starts nowhere calls release().
    public func claim(_ device: UInt32) -> Bool {
        lock.withLock {
            guard self.device == device else { return false }
            clearDeadline()
            guard hardware.holdable(device) else {
                end()
                return false
            }
            return true
        }
    }

    /// A recording runs on device: its hold stays, with no deadline, and
    /// another input's ends.
    public func recording(on device: UInt32) {
        lock.withLock {
            clearDeadline()
            if self.device != device { end() }
        }
    }

    /// The recording on device stopped and its engine is kept: device is
    /// held for seconds more, then stop closes the recording's own use of
    /// the input. In that order, so that the input does not close in
    /// between; stop runs once, held or not.
    public func parked(on device: UInt32, seconds: Double, stop: () -> Void) {
        lock.withLock { hold(device, seconds: seconds) }
        stop()
    }

    /// Called with the lock.
    private func hold(_ device: UInt32, seconds: Double) {
        clearDeadline()
        guard seconds > 0, seconds.isFinite, hardware.holdable(device) else { return end() }
        if self.device != device {
            end()
            guard hardware.start(device) else { return }
            self.device = device
        }
        deadlines += 1
        let n = deadlines
        cancel = timer(seconds) { [weak self] in self?.expired(n) }
    }

    /// The recording ended another way, or the helper exits.
    public func release() {
        lock.withLock {
            clearDeadline()
            end()
        }
    }

    private func expired(_ n: Int) {
        lock.withLock {
            guard n == deadlines, cancel != nil else { return }
            cancel = nil
            end()
        }
    }

    private func clearDeadline() {
        cancel?()
        cancel = nil
    }

    private func end() {
        guard let d = device else { return }
        device = nil
        hardware.stop(d)
    }

    /// A timer on the wall clock: a hold that was due while the Mac slept
    /// ends when it wakes.
    public static let wallTimer: HoldTimer = { seconds, action in
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(wallDeadline: .now() + seconds)
        t.setEventHandler {
            t.cancel()
            action()
        }
        t.resume()
        return { t.cancel() }
    }

    private static let queue = DispatchQueue(label: "voxtnew.capture.hold", qos: .utility)
}
