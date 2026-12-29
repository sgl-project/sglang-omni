@preconcurrency import AVFoundation
import Foundation

// The audio path of a recording before PCMFramer: an input's buffers
// downmixed to mono at the input's rate, then resampled to the capture
// rate. The microphone (AVAudioEngine's tap) and the test-only file input
// share it, so a file recording goes through the same conversion, framing
// and notifications as a real one.

/// Mono at the input's rate → mono float at the capture rate: one
/// AVAudioConverter per input, so the resampler's state carries over from
/// one buffer to the next.
public final class MonoResampler: @unchecked Sendable {
    /// Mono at the input's rate (what downmix makes).
    public let mono: AVAudioFormat
    /// Mono at the capture rate.
    public let out: AVAudioFormat
    private let converter: AVAudioConverter

    public init?(inputRate: Double, rate: Int) {
        guard inputRate > 0, rate > 0,
              let mono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inputRate, channels: 1, interleaved: false),
              let out = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(rate), channels: 1, interleaved: false),
              let conv = AVAudioConverter(from: mono, to: out) else { return nil }
        conv.sampleRateConverterQuality = AVAudioQuality.medium.rawValue
        self.mono = mono
        self.out = out
        converter = conv
    }

    /// buffer (float, any channels, interleaved or not) averaged into a
    /// new mono buffer of format mono.
    public static func downmix(_ buffer: AVAudioPCMBuffer, into mono: AVAudioFormat) -> AVAudioPCMBuffer? {
        guard let data = buffer.floatChannelData else { return nil }
        let n = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        guard n > 0, channels > 0, let copy = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(n)),
              let dst = copy.floatChannelData?[0] else { return nil }
        copy.frameLength = AVAudioFrameCount(n)
        if buffer.format.isInterleaved {
            for i in 0 ..< n {
                var v: Float = 0
                for c in 0 ..< channels { v += data[0][i * channels + c] }
                dst[i] = v / Float(channels)
            }
        } else if channels == 1 {
            dst.update(from: data[0], count: n)
        } else {
            for i in 0 ..< n {
                var v: Float = 0
                for c in 0 ..< channels { v += data[c][i] }
                dst[i] = v / Float(channels)
            }
        }
        return copy
    }

    /// Resamples one mono buffer (format mono); the samples come out as
    /// the converter has them, a few held back for the next buffer.
    public func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * out.sampleRate / buffer.format.sampleRate + 64)
        guard let converted = AVAudioPCMBuffer(pcmFormat: out, frameCapacity: capacity) else { return nil }
        let given = OnceFlag()
        var error: NSError?
        converter.convert(to: converted, error: &error) { _, status in
            if given.take() {
                status.pointee = .haveData
                return buffer
            }
            status.pointee = .noDataNow
            return nil
        }
        return converted.frameLength > 0 ? converted : nil
    }
}

/// True the first time take() is called (the converter's input block).
private final class OnceFlag: @unchecked Sendable {
    private var done = false
    func take() -> Bool {
        if done { return false }
        done = true
        return true
    }
}

// MARK: Restarts

/// The inputs a restart tries in turn (nil: the default input). A
/// recording on the default input follows the new default; one on a
/// chosen input tries it again unless it went away (gone), then the rest
/// of devices in the user's order, then the default input. toDefault
/// (the watchdog's second try) goes straight to the default input.
public func restartOrder(devices: [String], current: String?, gone: Bool, toDefault: Bool = false) -> [String?] {
    guard let current, !toDefault else { return [nil] }
    var order: [String?] = gone ? [] : [current]
    for d in devices where !d.isEmpty && d != current && !order.contains(d) { order.append(d) }
    return order + [nil]
}

/// Whether an engine on the chosen input (Core Audio device id) is bound
/// to it with CurrentDevice. Not when it is the default input: an unbound
/// engine records from it already, and binding it made a USB input report
/// a configuration change and give no audio, so every start waited for
/// two watchdog rebuilds and the default input (3.1–3.6 s to the first
/// audio instead of about 0.35 s).
public func bindsChosenInput(_ device: UInt32, defaultInput: UInt32) -> Bool {
    device != defaultInput
}

/// Whether a chosen non-default input should be read directly through an
/// IOProc before falling back to a bound AVAudioEngine (#5406). When the
/// macOS default input is a Bluetooth headset, binding AVAudioEngine to a
/// different device (such as BuiltInMicrophoneDevice) via CurrentDevice can
/// stall past the 1.2 s watchdog twice and escalate to silent Bluetooth HFP.
/// On a watchdog retry after a silent direct read (allowDirect == false),
/// fall back to the bound engine instead of repeating the same direct read.
public func prefersDirectChosenInput(
    bound: Bool,
    defaultInputTransport: String?,
    allowDirect: Bool = true
) -> Bool {
    allowDirect && bound && defaultInputTransport == "bluetooth"
}

/// An IOProc remains bound to its original device and format. A chosen
/// input passes nil for defaultInput; a default of zero has no replacement yet.
public func directInputNeedsRestart(device: UInt32, defaultInput: UInt32?, initialRate: Double, currentRate: Double) -> Bool {
    if let defaultInput, defaultInput != 0, defaultInput != device { return true }
    return !currentRate.isFinite || currentRate <= 0 || abs(currentRate - initialRate) > 1
}

/// The engine kept ready (built and prepared, not started) for the next
/// recording: a new AVAudioEngine takes 370–450 ms to its first buffer, a
/// prepared one about 275 ms. A prepared engine does not open the input,
/// so the microphone is not in use and its indicator stays off until a
/// recording starts. It is taken only for the same input bound the same
/// way; a configuration change drops it.
public struct ParkedInput: Equatable, Sendable {
    public var device: UInt32
    public var bound: Bool

    public init(device: UInt32, bound: Bool) {
        self.device = device
        self.bound = bound
    }

    /// Whether a new recording on device (bound or not) takes it.
    public func serves(device: UInt32, bound: Bool) -> Bool {
        device == self.device && bound == self.bound
    }
}

/// Whether a recording that ended this way keeps its engine ready for the
/// next one: a stop or a cancel by the user, not an input that failed.
public func parksInput(after reason: String) -> Bool {
    reason == CaptureReason.stopped || reason == CaptureReason.maxSeconds
}

/// Counts the engines of one recording that delivered no audio: the
/// watchdog's silent engine and any engine rebuilt (a configuration
/// change, a lost input) before its first buffer count the same, so an
/// input that keeps reconfiguring itself without a sound cannot loop
/// forever. The second silent engine starts on the default input, a
/// third ends the job; an engine that delivers audio resets the count.
public struct NoAudioEscalation: Sendable {
    /// What the next engine start does after a silent one.
    public enum Step: Sendable {
        /// Try the inputs of restartOrder again.
        case order
        /// Go straight to the default input.
        case `default`
        /// Give up: no input is delivering audio.
        case end
    }

    /// The engines in a row that delivered no audio.
    public private(set) var silentEngines = 0

    public init() {}

    /// The engine being replaced delivered no audio.
    public mutating func silentEngine() -> Step {
        silentEngines += 1
        return silentEngines > 2 ? .end : silentEngines == 2 ? .default : .order
    }

    /// The running engine delivered audio: the next silence counts from
    /// one again.
    public mutating func engineHeard() {
        silentEngines = 0
    }
}

// MARK: The test-only file input

/// VOXTNEW_HELPER_CAPTURE_FILE (tests only): capture.start records this
/// audio file instead of the microphone, at the pace of a microphone
/// (VOXTNEW_HELPER_CAPTURE_SPEED times as fast, default 1), then
/// silence until it is stopped, without asking for the microphone.
public struct CaptureFileConfig: Sendable, Equatable {
    public static let fileVariable = "VOXTNEW_HELPER_CAPTURE_FILE"
    public static let speedVariable = "VOXTNEW_HELPER_CAPTURE_SPEED"

    public var path: String
    public var speed: Double

    public init(path: String, speed: Double = 1) {
        self.path = path
        self.speed = speed
    }

    /// The configuration env asks for, or nil (the microphone).
    public static func from(environment env: [String: String]) -> CaptureFileConfig? {
        guard let path = env[fileVariable], !path.isEmpty else { return nil }
        var speed = 1.0
        if let s = env[speedVariable], let v = Double(s), v > 0, v.isFinite { speed = min(v, 100) }
        return CaptureFileConfig(path: path, speed: speed)
    }

    /// The file's name, which the recording reports as its device.
    public var name: String { (path as NSString).lastPathComponent }
}

/// An audio file played as a microphone: AVAudioFile's buffers (float,
/// the file's rate and channels, which the capture path downmixes and
/// resamples), in chunks of chunkMs, as many as are due at the time
/// given, then silence. Not thread-safe: one queue drives it.
public final class CaptureFilePlayer: @unchecked Sendable {
    public let format: AVAudioFormat
    /// Frames in the file.
    public let length: AVAudioFramePosition
    public let speed: Double
    public let chunk: AVAudioFrameCount
    private let file: AVAudioFile
    private var start: Double?
    private var sent: Int64 = 0
    /// Frames of the file read so far (silence after its end not counted).
    public private(set) var fileFrames: Int64 = 0

    public init(path: String, speed: Double = 1, chunkMs: Int = 20) throws {
        file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        format = file.processingFormat
        length = file.length
        self.speed = speed > 0 ? speed : 1
        chunk = AVAudioFrameCount(max(1, Int(format.sampleRate * Double(max(1, chunkMs)) / 1000)))
    }

    /// True once the whole file was played.
    public var atEnd: Bool { fileFrames >= length }

    /// The chunks whose time has passed at now (monotonic ms), as a
    /// microphone delivers a buffer once it was heard: the first call
    /// starts the clock.
    public func due(now: Double) -> [AVAudioPCMBuffer] {
        let t0 = start ?? now
        start = t0
        let dueFrames = Int64(((now - t0) / 1000 * format.sampleRate * speed).rounded(.down))
        var out: [AVAudioPCMBuffer] = []
        while sent + Int64(chunk) <= dueFrames, let b = next() {
            sent += Int64(b.frameLength)
            out.append(b)
        }
        return out
    }

    /// The next chunk: the file's frames, padded with silence at its end.
    private func next() -> AVAudioPCMBuffer? {
        guard let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunk) else { return nil }
        var got: AVAudioFrameCount = 0
        if !atEnd {
            do {
                try file.read(into: b, frameCount: chunk)
                got = b.frameLength
            } catch {
                got = 0
            }
            fileFrames += Int64(got)
            if got == 0 { fileFrames = length } // unreadable rest: treat as the end
        }
        if got < chunk, let data = b.floatChannelData {
            let channels = format.isInterleaved ? 1 : Int(format.channelCount)
            let stride = format.isInterleaved ? Int(format.channelCount) : 1
            for c in 0 ..< channels {
                (data[c] + Int(got) * stride).update(repeating: 0, count: Int(chunk - got) * stride)
            }
            b.frameLength = chunk
        }
        return b
    }
}
