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

/// Where a tap listens: the output (deviceUID), one of its streams as well
/// (stream), or every device (neither).
public struct SystemTapScope: Equatable, Sendable {
    public var deviceUID: String?
    public var stream: UInt?
}

/// The scopes SystemTap tries, in order, until Core Audio gives the tap a
/// format. macOS 15.5 gives a tap on a device without a stream none
/// ("Stream out of range for tap", #4939), so the output's first stream
/// comes next, as CATapDescription's device taps name one; then every
/// device, as Apple's sample taps.
public func systemTapScopes(outputUID: String) -> [SystemTapScope] {
    [SystemTapScope(deviceUID: outputUID), SystemTapScope(deviceUID: outputUID, stream: 0), SystemTapScope()]
}

/// capture.system's tap, leaving out ownPIDs (the helper and VoxtNew; 0, 1
/// and duplicates dropped).
public func systemTapPlan(ownPIDs: [Int32]) -> SystemTapPlan {
    var seen = Set<Int32>()
    return SystemTapPlan(pids: ownPIDs.filter { $0 > 1 && seen.insert($0).inserted })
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
