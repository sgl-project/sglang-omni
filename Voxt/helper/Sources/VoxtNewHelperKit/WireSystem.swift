@preconcurrency import AVFoundation
import CoreAudio
import Foundation

// capture.system: the sound the Mac plays, through a Core Audio process
// tap on the default output (docs/helper-protocol.md, capture.system).

/// capture.system's params: CaptureParams without devices.
public struct SystemParams: Codable, Sendable {
    public var sampleRate: Int?
    public var frameMs: Int?
    public var levelHz: Int?
    public var maxSeconds: Double?

    public init(sampleRate: Int? = nil, frameMs: Int? = nil, levelHz: Int? = nil, maxSeconds: Double? = nil) {
        self.sampleRate = sampleRate
        self.frameMs = frameMs
        self.levelHz = levelHz
        self.maxSeconds = maxSeconds
    }

    /// The same recording settings as a capture.start's.
    public var capture: CaptureParams { CaptureParams(sampleRate: sampleRate, frameMs: frameMs, levelHz: levelHz, maxSeconds: maxSeconds) }
}

/// What the process tap is asked for, on the default output: the sound of
/// every process but pids (exclusive) or of pids alone, mixed to one mono
/// stream, private to the helper, and left audible to the user unless muted.
public struct SystemTapPlan: Equatable, Sendable {
    public var pids: [Int32]
    public var mono = true
    public var mixdown = true
    public var isPrivate = true
    public var muted = false
    public var exclusive = true
}

/// capture.system's tap, leaving out ownPIDs (the helper and VoxtNew; 0, 1
/// and duplicates dropped).
public func systemTapPlan(ownPIDs: [Int32]) -> SystemTapPlan {
    var seen = Set<Int32>()
    return SystemTapPlan(pids: ownPIDs.filter { $0 > 1 && seen.insert($0).inserted })
}

/// Whether a tap names the output, by macOS's major version, or hears every
/// output. macOS 15 cannot tap one output in mono: without a stream the tap
/// has no format ("Stream out of range for tap", after 1.3 s; #4939), and on
/// the output's stream 0 its sound is garbled with no error (a 997 Hz tone
/// came back at 480 Hz, as stereo read as mono would).
public func systemTapNamesOutput(macOS major: Int) -> Bool { major != 15 }

/// Sample rate at which a process tap's aggregate IOProc delivers frames.
/// Because the aggregate device is clocked by its main subdevice (the default
/// output) with drift compensation enabled on the tap, Core Audio delivers
/// callbacks at the aggregate/output nominal rate even when
/// kAudioTapPropertyFormat reports a different rate (for example 48000 Hz
/// while a Bluetooth HFP headset runs at 16000 Hz, #6691).
public func systemTapSampleRate(
    tapFormatRate: Double,
    aggregateNominalRate: Double?,
    outputNominalRate: Double?
) -> Double {
    if let rate = aggregateNominalRate, rate.isFinite, rate > 0 { return rate }
    if let rate = outputNominalRate, rate.isFinite, rate > 0 { return rate }
    return tapFormatRate
}

/// Builds the AVAudioFormat for a process tap's aggregate IOProc buffers,
/// preserving the tap's channel count and PCM layout while applying the
/// aggregate/output nominal sample rate (#6691).
public func systemTapAudioFormat(
    tapDescription: AudioStreamBasicDescription,
    aggregateNominalRate: Double?,
    outputNominalRate: Double?
) -> AVAudioFormat? {
    var asbd = tapDescription
    let resolved = systemTapSampleRate(
        tapFormatRate: asbd.mSampleRate,
        aggregateNominalRate: aggregateNominalRate,
        outputNominalRate: outputNominalRate
    )
    guard resolved.isFinite, resolved > 0 else { return nil }
    asbd.mSampleRate = resolved
    return AVAudioFormat(streamDescription: &asbd)
}

/// Whether the aggregate or output nominal sample rate has moved away from
/// initialRate (such as a Bluetooth A2DP 48 kHz <-> HFP 16 kHz profile switch,
/// #6691), or both nominal rates could not be queried. Matches
/// directInputNeedsRestart's 1 Hz tolerance.
public func systemTapNeedsRestart(
    initialRate: Double,
    aggregateNominalRate: Double?,
    outputNominalRate: Double?
) -> Bool {
    if let agg = aggregateNominalRate, !agg.isFinite || agg <= 0 || abs(agg - initialRate) > 1 {
        return true
    }
    if let out = outputNominalRate, !out.isFinite || out <= 0 || abs(out - initialRate) > 1 {
        return true
    }
    return aggregateNominalRate == nil && outputNominalRate == nil
}

/// Index of the process tap's AudioBuffer in an aggregate device's input
/// AudioBufferList. When the output subdevice also exposes input streams
/// (for example BoomAudio's 6 input channels, #5336), Core Audio places the
/// subdevice's input buffers ahead of the tap's mono buffer. If the subdevice
/// input count could not be queried (nil), only a 1-buffer list is accepted so
/// a hardware microphone stream is never mistaken for the tap.
func selectSystemTapBufferIndex(
    count: Int,
    subdeviceInputBuffers: Int?,
    expectedChannels: UInt32,
    channelsAt: (Int) -> UInt32
) -> Int? {
    guard count > 0 else { return nil }
    guard let subdeviceInputBuffers else {
        return count == 1 && channelsAt(0) == expectedChannels ? 0 : nil
    }
    guard count > subdeviceInputBuffers else { return nil }
    let index = count - 1
    return channelsAt(index) == expectedChannels ? index : nil
}

/// Extracts the process tap's mono audio from an aggregate device's IOProc
/// input list into an AVAudioPCMBuffer matching format without copying sample
/// data. When the output subdevice adds input buffers ahead of the tap (#5336),
/// it wraps only the tap's trailing buffer so the subdevice's silent input is
/// skipped with zero heap allocations on the audio callback path.
public func systemTapPCMBuffer(
    from input: UnsafePointer<AudioBufferList>,
    format: AVAudioFormat,
    subdeviceInputBuffers: Int?
) -> AVAudioPCMBuffer? {
    let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: input))
    let count = buffers.count
    guard let index = selectSystemTapBufferIndex(
        count: count,
        subdeviceInputBuffers: subdeviceInputBuffers,
        expectedChannels: format.channelCount,
        channelsAt: { buffers[$0].mNumberChannels }
    ) else { return nil }
    if count == 1 {
        return AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: input, deallocator: nil)
    }
    let source = buffers[index]
    guard source.mData != nil, source.mDataByteSize > 0 else { return nil }
    var single = AudioBufferList(mNumberBuffers: 1, mBuffers: source)
    return AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: &single, deallocator: nil)
}

/// The tap of the System Audio Recording self-test: the helper's sound
/// alone, muted, so the tone it plays reaches the tap and not the speakers.
public func systemAudioTestPlan(helperPID: Int32) -> SystemTapPlan {
    SystemTapPlan(pids: [helperPID], muted: true, exclusive: false)
}

/// The self-test's tone, and the level a sample must pass to count as it:
/// macOS gives an app without the permission samples of exactly zero, and
/// the tone comes back at 0.7 to 1 times its level, by the output.
public let systemAudioTestTone: Float = 0.02
public let systemAudioTestFloor: Float = 0.001

/// Whether samples hold the self-test's tone.
public func systemAudioTestHeard(_ samples: UnsafeBufferPointer<Float>) -> Bool {
    samples.contains { abs($0) > systemAudioTestFloor }
}

/// The recordings that run: at most one capture.start and one
/// capture.system at a time.
public struct CaptureSlots<Run: AnyObject> {
    private var runs: [String: (job: String, run: Run)] = [:]

    public init() {}

    /// Takes method's slot for job; busy when one of its kind runs.
    public mutating func claim(_ method: String, job: String, _ run: Run) throws {
        if let cur = runs[method] { throw RPCError(Code.busy, "A recording is running already (\(cur.job))") }
        runs[method] = (job, run)
    }

    /// Frees the slot run holds, if it still does.
    public mutating func release(_ run: Run) {
        for (method, cur) in runs where cur.run === run { runs[method] = nil }
    }

    /// The run of job, of either kind.
    public func run(job: String) -> Run? { runs.values.first { $0.job == job }?.run }

    public var all: [Run] { runs.values.map(\.run) }
}

public extension CaptureFileConfig {
    static let systemFileVariable = "VOXTNEW_HELPER_SYSTEM_FILE"

    /// VOXTNEW_HELPER_SYSTEM_FILE (tests only): capture.system plays this
    /// file as capture.start plays VOXTNEW_HELPER_CAPTURE_FILE, at the same
    /// speed, without a tap; nil: the tap.
    static func system(from env: [String: String]) -> CaptureFileConfig? {
        guard let path = env[systemFileVariable], !path.isEmpty else { return nil }
        var e = env
        e[fileVariable] = path
        return from(environment: e)
    }
}
