import Foundation

/// Underlying live WebSocket/streaming ASR transport controlled by `RotatingStreamCoordinator`.
/// Operates directly on 16 kHz mono little-endian PCM16 chunks for exact byte-offset accounting.
public protocol RotatingASRStream: Sendable {
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void)
    func sendPCM16(_ data: Data) async throws
    func finish() async throws -> String
    func cancel() async
}

/// Reason a live ASR stream was proactively or reactively rotated.
public enum StreamRotationReason: String, Sendable, Equatable {
    case proactiveSoft
    case proactiveHard
    case stallWatchdog
    case repetitionLoop
    case networkRecovery
}

/// Configuration for `RotatingStreamCoordinator` (ported from Mac `internal/meeting/live.go`
/// and `internal/meeting/repeat.go` for 1–2 hour continuous sessions).
public struct RotatingStreamConfig: Sendable, Equatable {
    /// Age after which the stream rotates cleanly at the next VAD pause (default 8 min).
    public var softRotationAge: Duration
    /// Maximum stream age before forcing rotation even during continuous speech (default 10 min,
    /// matching Mac `maxStreamLiveAge = 10 * time.Minute`).
    public var hardRotationAge: Duration
    /// Stall watchdog timeout: rotates a wedged stream when speech energy is active but no
    /// partials arrive (default 30 s, matching Mac `stalePartialLive = 30 * time.Second`).
    public var stallTimeout: Duration
    /// Minimum contiguous silence required to trigger a clean soft rotation after `softRotationAge`.
    public var pauseDurationForSoftRotate: Duration
    /// Normalized RMS energy threshold (`0...1`) for built-in PCM16 speech detection when an
    /// external VAD flag is not provided.
    public var speechEnergyThreshold: Float
    /// PCM16 mono sample rate in Hz (default 16,000 Hz = 32,000 bytes/sec).
    public var sampleRate: Int
    /// Minimum consecutive repeats of a 1-character unit to treat as a loop (matches Mac `#3981`:
    /// `"对对对对对"` stays, `"哈哈哈哈哈哈哈哈"` breaks).
    public var singleCharLoopRepeats: Int
    /// Minimum consecutive repeats of a multi-character unit to treat as an ASR hallucination loop
    /// (e.g., `"测试测试测试测试测试"`).
    public var multiCharLoopRepeats: Int
    /// Maximum unit length in Unicode scalars checked for loops (matches Mac `maxLoopUnit = 160`).
    public var maxLoopUnitChars: Int

    public init(
        softRotationAge: Duration = .seconds(480),
        hardRotationAge: Duration = .seconds(600),
        stallTimeout: Duration = .seconds(30),
        pauseDurationForSoftRotate: Duration = .milliseconds(400),
        speechEnergyThreshold: Float = 0.01,
        sampleRate: Int = 16_000,
        singleCharLoopRepeats: Int = 8,
        multiCharLoopRepeats: Int = 5,
        maxLoopUnitChars: Int = 160
    ) {
        self.softRotationAge = softRotationAge
        self.hardRotationAge = max(softRotationAge, hardRotationAge)
        self.stallTimeout = stallTimeout
        self.pauseDurationForSoftRotate = pauseDurationForSoftRotate
        self.speechEnergyThreshold = speechEnergyThreshold
        self.sampleRate = max(1, sampleRate)
        self.singleCharLoopRepeats = max(2, singleCharLoopRepeats)
        self.multiCharLoopRepeats = max(2, multiCharLoopRepeats)
        self.maxLoopUnitChars = max(1, maxLoopUnitChars)
    }
}

/// Thread-safe synchronous inbox so `setPartialHandler` callbacks delivered on arbitrary threads
/// are immediately visible to `RotatingStreamCoordinator` without task scheduling races.
private final class PartialInbox: @unchecked Sendable {
    private let lock = NSLock()
    private var latestGeneration: Int = -1
    private var latestText: String?
    private var latestAt: ContinuousClock.Instant?

    func post(generation: Int, text: String, at timestamp: ContinuousClock.Instant) {
        lock.withLock {
            guard generation >= latestGeneration else { return }
            latestGeneration = generation
            latestText = text
            latestAt = timestamp
        }
    }

    func drain(forGeneration generation: Int) -> (text: String, at: ContinuousClock.Instant)? {
        lock.withLock {
            guard latestGeneration == generation, let text = latestText, let at = latestAt else {
                return nil
            }
            latestText = nil
            latestAt = nil
            return (text, at)
        }
    }

    func reset(toGeneration generation: Int) {
        lock.withLock {
            latestGeneration = generation
            latestText = nil
            latestAt = nil
        }
    }
}

/// Manages 1–2 hour continuous streaming ASR over finite-lifetime WebSocket sessions.
///
/// Ports Mac Voxt's `internal/meeting/live.go` + `internal/meeting/repeat.go`:
/// - **Proactive zero-drop rotation**: soft-rotates at the next VAD pause after `softRotationAge`
///   (default 8 min) and hard-rotates at `hardRotationAge` (default 10 min), buffering any
///   reentrant PCM chunks arriving mid-rotation so **zero PCM bytes are ever dropped**.
/// - **30 s stall watchdog**: rotates a wedged stream when speech energy is active without partials.
/// - **Repetition-loop guard (`collapseLoops`)**: detects stuck ASR loops, commits the collapsed
///   text once, discards the looping stream's final text, and rotates immediately.
/// - **Monotonic `ackedPCMByteOffset` + gap-replay hook**: emits exact unacked byte ranges
///   (`onGapDetected(byteRange:)`) on network drops so callers can replay from `<id>.pcm` via
///   `TakeStore.readPCMRange(id:offset:length:)`.
public actor RotatingStreamCoordinator {
    public typealias StreamFactory = @Sendable () async throws -> any RotatingASRStream
    public typealias ClockProvider = @Sendable () -> ContinuousClock.Instant
    public typealias GapHandler = @Sendable (Range<Int64>) -> Void
    public typealias SegmentHandler = @Sendable (String) -> Void

    public let config: RotatingStreamConfig
    private let now: ClockProvider
    private let onCommitSegment: SegmentHandler?
    private let onGapDetected: GapHandler?
    private let streamFactory: StreamFactory
    private let partialInbox = PartialInbox()

    private var activeStream: (any RotatingASRStream)?
    private var streamGeneration: Int = 0
    private var streamOpenAt: ContinuousClock.Instant
    private var firstSpeechAt: ContinuousClock.Instant?
    private var lastPartialAt: ContinuousClock.Instant?
    private var gotPartial: Bool = false
    private var softRotateDue: Bool = false
    private var consecutiveSilence: Duration = .zero
    private var needsReopen: Bool = false
    private var isRotating: Bool = false
    private var isFinished: Bool = false

    /// Reentrancy buffer holding PCM chunks that arrive while a rotation `await` is in progress.
    private var rotationBuffer: [(chunkStart: Int64, data: Data)] = []

    private var streamSentEndByteOffset: Int64 = 0
    private var reportedGapEndOffset: Int64 = 0
    private var committedSegments: [String] = []

    /// Monotonically advancing byte offset in `<id>.pcm` acknowledged by completed streams or gap replay.
    public private(set) var ackedPCMByteOffset: Int64 = 0
    /// Total PCM16 bytes pushed into this coordinator.
    public private(set) var totalPushedBytes: Int64 = 0
    /// History of all rotations performed during this session.
    public private(set) var rotationReasons: [StreamRotationReason] = []
    /// Latest live partial text observed on the active stream.
    public private(set) var currentLivePartial: String = ""
    /// Last partial already scanned by `collapseLoops` so unchanged ticks skip O(N * maxUnit) scans.
    private var lastLoopCheckedPartial: String = ""

    /// Number of stream rotations performed so far.
    public var rotationCount: Int {
        rotationReasons.count
    }

    /// Stitched transcript across all cleanly committed segments so far.
    public var stitchedTranscript: String {
        Self.joinTranscriptSegments(committedSegments)
    }

    public init(
        config: RotatingStreamConfig = .init(),
        now: @escaping ClockProvider = { ContinuousClock.now },
        onCommitSegment: SegmentHandler? = nil,
        onGapDetected: GapHandler? = nil,
        streamFactory: @escaping StreamFactory
    ) {
        self.config = config
        self.now = now
        self.onCommitSegment = onCommitSegment
        self.onGapDetected = onGapDetected
        self.streamFactory = streamFactory
        self.streamOpenAt = now()
    }

    /// Opens the initial streaming ASR session.
    public func start() async throws {
        guard activeStream == nil && !isFinished else { return }
        try await openFreshStream()
    }

    /// Feeds raw 16 kHz mono PCM16 audio bytes into the active stream, applying VAD pause checks,
    /// repetition-loop guard, stall watchdog, proactive age rotation, and network gap tracking.
    public func pushPCM16(_ pcm: Data, speakingOverride: Bool? = nil) async throws {
        guard !pcm.isEmpty, !isFinished else { return }

        let chunkStart = totalPushedBytes
        totalPushedBytes += Int64(pcm.count)

        if isRotating {
            rotationBuffer.append((chunkStart: chunkStart, data: pcm))
            return
        }

        if activeStream == nil {
            if needsReopen {
                do {
                    try await openFreshStream()
                } catch {
                    emitUnackedGap(through: totalPushedBytes)
                    return
                }
            } else {
                try await openFreshStream()
            }
        }

        drainPartialInbox()

        let speaking = speakingOverride ?? Self.isSpeechPCM16(pcm, threshold: config.speechEnergyThreshold)
        let chunkDuration = Self.pcmDuration(byteCount: pcm.count, sampleRate: config.sampleRate)
        let timestamp = now()

        if speaking {
            consecutiveSilence = .zero
            if firstSpeechAt == nil {
                firstSpeechAt = timestamp
            }
        } else {
            consecutiveSilence += chunkDuration
        }

        guard let stream = activeStream else {
            emitUnackedGap(through: totalPushedBytes)
            return
        }

        do {
            try await stream.sendPCM16(pcm)
            streamSentEndByteOffset = max(streamSentEndByteOffset, chunkStart + Int64(pcm.count))
        } catch {
            // Mid-stream network drop: emit exact unacked PCM byte range and open a replacement stream.
            await recoverFromNetworkDrop(deadStream: stream)
            return
        }

        drainPartialInbox()

        // 1. Repetition-loop guard (Mac internal/meeting/live.go).
        // Only run loop detection when `currentLivePartial` changed since the previous tick.
        if !currentLivePartial.isEmpty && currentLivePartial != lastLoopCheckedPartial {
            lastLoopCheckedPartial = currentLivePartial
            let collapsed = Self.collapseLoops(
                currentLivePartial,
                singleCharMinRepeats: config.singleCharLoopRepeats,
                multiCharMinRepeats: config.multiCharLoopRepeats,
                maxUnitLength: config.maxLoopUnitChars
            )
            if collapsed != currentLivePartial {
                commitSegment(collapsed)
                await rotate(reason: .repetitionLoop, commitFinal: false, cancelOld: true)
                return
            }
        }

        // 2. Stall watchdog: speech energy active without fresh partials past `stallTimeout`.
        if isStalled(speaking: speaking, at: timestamp) {
            await rotate(reason: .stallWatchdog, commitFinal: true, cancelOld: false)
            return
        }

        // 3. Proactive rotation: hard cap at `hardRotationAge`, clean pause rotation after `softRotationAge`.
        let age = streamOpenAt.duration(to: timestamp)
        if age >= config.hardRotationAge {
            await rotate(reason: .proactiveHard, commitFinal: true, cancelOld: false)
            return
        }
        if age >= config.softRotationAge {
            softRotateDue = true
        }
        if softRotateDue && !speaking && consecutiveSilence >= config.pauseDurationForSoftRotate {
            await rotate(reason: .proactiveSoft, commitFinal: true, cancelOld: false)
        }
    }

    /// Marks an externally replayed gap range as acknowledged so `ackedPCMByteOffset` advances
    /// monotonically.
    public func markGapReplayed(through byteOffset: Int64) {
        if byteOffset > ackedPCMByteOffset {
            ackedPCMByteOffset = byteOffset
        }
    }

    /// Drains any buffered audio, finalizes the active stream, advances `ackedPCMByteOffset`,
    /// and returns the complete stitched transcript.
    public func finish() async throws -> String {
        guard !isFinished else { return stitchedTranscript }
        isFinished = true

        if let stream = activeStream {
            await drainRotationBuffer(into: stream)
            activeStream = nil
            do {
                let finalText = try await stream.finish()
                commitSegment(finalText)
                ackedPCMByteOffset = max(ackedPCMByteOffset, streamSentEndByteOffset)
            } catch {
                await stream.cancel()
                emitUnackedGap(through: totalPushedBytes)
            }
        }
        return stitchedTranscript
    }

    /// Cancels the active stream immediately without committing its final text.
    public func cancel() async {
        isFinished = true
        rotationBuffer.removeAll()
        if let stream = activeStream {
            activeStream = nil
            await stream.cancel()
        }
    }

    // MARK: - Rotation & Recovery Internals

    private func openFreshStream() async throws {
        let nextGeneration = streamGeneration + 1
        let opened = try await streamFactory()
        streamGeneration = nextGeneration
        partialInbox.reset(toGeneration: nextGeneration)

        let inbox = partialInbox
        let clock = now
        opened.setPartialHandler { text in
            inbox.post(generation: nextGeneration, text: text, at: clock())
        }

        activeStream = opened
        streamOpenAt = now()
        firstSpeechAt = nil
        lastPartialAt = nil
        gotPartial = false
        softRotateDue = false
        consecutiveSilence = .zero
        currentLivePartial = ""
        lastLoopCheckedPartial = ""
        needsReopen = false
    }

    private func rotate(
        reason: StreamRotationReason,
        commitFinal: Bool,
        cancelOld: Bool
    ) async {
        guard !isRotating else { return }
        isRotating = true
        defer { isRotating = false }

        let old = activeStream
        let oldSentEnd = streamSentEndByteOffset
        activeStream = nil

        if let old {
            if cancelOld {
                await old.cancel()
                ackedPCMByteOffset = max(ackedPCMByteOffset, oldSentEnd)
            } else {
                do {
                    let finalText = try await old.finish()
                    if commitFinal {
                        commitSegment(finalText)
                    }
                    ackedPCMByteOffset = max(ackedPCMByteOffset, oldSentEnd)
                } catch {
                    await old.cancel()
                    emitUnackedGap(through: oldSentEnd)
                }
            }
        }

        rotationReasons.append(reason)

        guard !isFinished else { return }
        do {
            try await openFreshStream()
            if let stream = activeStream {
                await drainRotationBuffer(into: stream)
            }
        } catch {
            needsReopen = true
            if !rotationBuffer.isEmpty {
                rotationBuffer.removeAll()
                emitUnackedGap(through: totalPushedBytes)
            }
        }
    }

    private func recoverFromNetworkDrop(deadStream: any RotatingASRStream) async {
        isRotating = true
        defer { isRotating = false }

        activeStream = nil
        await deadStream.cancel()
        emitUnackedGap(through: totalPushedBytes)
        rotationReasons.append(.networkRecovery)

        guard !isFinished else { return }
        do {
            try await openFreshStream()
            if let stream = activeStream {
                await drainRotationBuffer(into: stream)
            }
        } catch {
            needsReopen = true
            if !rotationBuffer.isEmpty {
                rotationBuffer.removeAll()
                emitUnackedGap(through: totalPushedBytes)
            }
        }
    }

    private func drainRotationBuffer(into stream: any RotatingASRStream) async {
        while !rotationBuffer.isEmpty {
            let pending = rotationBuffer
            rotationBuffer.removeAll()
            for item in pending {
                do {
                    try await stream.sendPCM16(item.data)
                    streamSentEndByteOffset = max(streamSentEndByteOffset, item.chunkStart + Int64(item.data.count))
                } catch {
                    await stream.cancel()
                    activeStream = nil
                    needsReopen = true
                    emitUnackedGap(through: totalPushedBytes)
                    rotationBuffer.removeAll()
                    return
                }
            }
        }
    }

    private func emitUnackedGap(through endOffset: Int64) {
        let startOffset = max(ackedPCMByteOffset, reportedGapEndOffset)
        guard endOffset > startOffset else { return }
        reportedGapEndOffset = endOffset
        onGapDetected?(startOffset..<endOffset)
    }

    private func drainPartialInbox() {
        if let update = partialInbox.drain(forGeneration: streamGeneration) {
            currentLivePartial = update.text
            lastPartialAt = update.at
            gotPartial = true
        }
    }

    private func isStalled(speaking: Bool, at timestamp: ContinuousClock.Instant) -> Bool {
        guard speaking else { return false }
        if gotPartial, let last = lastPartialAt {
            return last.duration(to: timestamp) >= config.stallTimeout
        }
        let baseline = firstSpeechAt ?? streamOpenAt
        return baseline.duration(to: timestamp) >= config.stallTimeout
    }

    private func commitSegment(_ raw: String) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        committedSegments.append(trimmed)
        onCommitSegment?(trimmed)
    }

    // MARK: - Pure DSP & Loop-Guard Helpers (ported from Mac internal/meeting/repeat.go)

    /// Collapses ASR hallucination repetition loops while preserving natural human stutters
    /// (`"对对对对对"`) and numbers (`"100000000"`), ported directly from Mac `internal/meeting/repeat.go`.
    public static func collapseLoops(
        _ text: String,
        singleCharMinRepeats: Int = 8,
        multiCharMinRepeats: Int = 5,
        maxUnitLength: Int = 160
    ) -> String {
        let scalars = Array(text.unicodeScalars)
        guard scalars.count >= min(singleCharMinRepeats, multiCharMinRepeats) else {
            return text
        }

        var out: [Unicode.Scalar] = []
        out.reserveCapacity(scalars.count)
        var changed = false
        var i = 0

        while i < scalars.count {
            let (unitLen, repeatCount) = loopAt(
                scalars: scalars,
                start: i,
                singleCharMinRepeats: singleCharMinRepeats,
                multiCharMinRepeats: multiCharMinRepeats,
                maxUnitLength: maxUnitLength
            )
            if repeatCount == 0 {
                out.append(scalars[i])
                i += 1
                continue
            }

            changed = true
            let minNeeded = unitLen == 1 ? singleCharMinRepeats : multiCharMinRepeats
            var bestStart = i
            var bestCount = repeatCount

            for k in i..<(i + unitLen) where k + unitLen <= scalars.count {
                if endsAtPunctuation(scalars[k..<(k + unitLen)]) {
                    let c = copiesAt(scalars: scalars, start: k, unitLen: unitLen)
                    if c >= minNeeded {
                        out.append(contentsOf: scalars[i..<k])
                        bestStart = k
                        bestCount = c
                        break
                    }
                }
            }

            out.append(contentsOf: scalars[bestStart..<(bestStart + unitLen)])
            i = bestStart + bestCount * unitLen

            // Drop a trailing partial copy of the looped unit at end of string.
            let remainingCount = scalars.count - i
            if remainingCount > 0 && remainingCount < unitLen {
                let unitSlice = scalars[(i - unitLen)..<(i - unitLen + remainingCount)]
                if scalars[i..<scalars.count].elementsEqual(unitSlice) {
                    i = scalars.count
                }
            }
        }

        guard changed else { return text }
        var result = String.UnicodeScalarView()
        result.append(contentsOf: out)
        return String(result).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func loopAt(
        scalars: [Unicode.Scalar],
        start i: Int,
        singleCharMinRepeats: Int,
        multiCharMinRepeats: Int,
        maxUnitLength: Int
    ) -> (unit: Int, count: Int) {
        let maxU = min(maxUnitLength, scalars.count - i)
        guard maxU >= 1 else { return (0, 0) }
        for u in 1...maxU {
            let minNeeded = (u == 1) ? singleCharMinRepeats : multiCharMinRepeats
            if i + u * minNeeded > scalars.count {
                continue
            }
            let n = copiesAt(scalars: scalars, start: i, unitLen: u)
            if n >= minNeeded && containsLetter(scalars[i..<(i + u)]) {
                return (u, n)
            }
        }
        return (0, 0)
    }

    private static func copiesAt(scalars: [Unicode.Scalar], start i: Int, unitLen u: Int) -> Int {
        var n = 1
        while i + (n + 1) * u <= scalars.count {
            let lhs = scalars[i..<(i + u)]
            let rhs = scalars[(i + n * u)..<(i + (n + 1) * u)]
            if !lhs.elementsEqual(rhs) {
                break
            }
            n += 1
        }
        return n
    }

    private static func containsLetter(_ slice: ArraySlice<Unicode.Scalar>) -> Bool {
        slice.contains { CharacterSet.letters.contains($0) }
    }

    private static func endsAtPunctuation(_ slice: ArraySlice<Unicode.Scalar>) -> Bool {
        var end = slice.endIndex
        while end > slice.startIndex {
            let prev = slice.index(before: end)
            if CharacterSet.whitespacesAndNewlines.contains(slice[prev]) {
                end = prev
            } else {
                return CharacterSet.punctuationCharacters.contains(slice[prev])
            }
        }
        return false
    }

    /// Computes normalized RMS energy of raw PCM16 little-endian bytes to detect speech energy.
    public static func isSpeechPCM16(_ pcm: Data, threshold: Float = 0.01) -> Bool {
        let sampleCount = pcm.count / 2
        guard sampleCount > 0 else { return false }
        var sumSquares: Double = 0
        pcm.withUnsafeBytes { raw in
            for idx in 0..<sampleCount {
                let sample = Int16(littleEndian: raw.loadUnaligned(fromByteOffset: idx * 2, as: Int16.self))
                let normalized = Double(sample) / Double(Int16.max)
                sumSquares += normalized * normalized
            }
        }
        let rms = Float(sqrt(sumSquares / Double(sampleCount)))
        return rms >= threshold
    }

    private static func pcmDuration(byteCount: Int, sampleRate: Int) -> Duration {
        let samples = Int64(byteCount / 2)
        let nanos = (samples * 1_000_000_000) / Int64(sampleRate)
        return .nanoseconds(nanos)
    }

    private static func joinTranscriptSegments(_ segments: [String]) -> String {
        var result = ""
        for seg in segments {
            let trimmed = seg.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if result.isEmpty {
                result = trimmed
            } else if let last = result.unicodeScalars.last, let first = trimmed.unicodeScalars.first,
                      last.isASCII && first.isASCII {
                result += " " + trimmed
            } else {
                result += trimmed
            }
        }
        return result
    }
}
