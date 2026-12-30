import AVFoundation
import Foundation
import KotoSessionKit
import Speech
import VoxtBridge

/// What a speech engine is asked.
public struct SpeechInput: Sendable {
    public var recording: Recording
    /// The language spoken (a lang code), nil to let the engine detect it.
    public var language: String?
    /// Ordered list of expected languages (main + otherLanguages) for multilingual-capable
    /// remote ASR services such as Soniox.
    public var languageHints: [String]?
    /// The dictionary's terms, as hints.
    public var terms: [Term]
    /// Optional script/language anchor prompt for multilingual remote ASR.
    public var prompt: String?

    public init(recording: Recording, language: String?, languageHints: [String]? = nil, terms: [Term], prompt: String? = nil) {
        self.recording = recording
        self.language = language
        self.languageHints = languageHints
        self.terms = terms
        self.prompt = prompt
    }
}

/// Recognises a recording.
public protocol SpeechEngine: Sendable {
    func transcribe(_ input: SpeechInput) async throws -> String
}

/// An active live speech recognition stream fed 16 kHz mono PCM while speaking.
public protocol StreamingSpeechSession: Sendable {
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void)
    func setSegmentsHandler(_ onSegments: @escaping @Sendable ([KotoSpeakerSegment]) -> Void)
    func append(_ samples: ArraySlice<Float>) async throws
    func finish() async throws -> String
    func cancel() async
    var latestAudioReport: AudioCleanReport? { get }
    var latestSegments: [KotoSpeakerSegment] { get }
}

public extension StreamingSpeechSession {
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {}
    func setSegmentsHandler(_ onSegments: @escaping @Sendable ([KotoSpeakerSegment]) -> Void) {}
    var latestAudioReport: AudioCleanReport? { nil }
    var latestSegments: [KotoSpeakerSegment] { [] }
}

/// Optional live-streaming capability on a `SpeechEngine`. When `startStreaming`
/// returns a session, `VoiceSession` feeds audio chunks during recording so Stop
/// only waits for the final tail instead of decoding the entire recording from scratch.
public protocol StreamingSpeechEngine: SpeechEngine {
    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)?
    func startStreaming(language: String?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)?
    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)?
    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?, enableSpeakerDiarization: Bool) async throws -> (any StreamingSpeechSession)?
}

public extension StreamingSpeechEngine {
    func startStreaming(language: String?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, terms: terms)
    }

    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, terms: terms, prompt: prompt)
    }

    func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?, enableSpeakerDiarization: Bool) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: languageHints, terms: terms, prompt: prompt)
    }
}

public enum SpeechError: Error, Equatable {
    case notAuthorized
    case unavailable(String)
    case notOffline(String)
    case noSpeech
}

/// Apple's speech recognition. With requireOffline it runs on the device
/// only, and refuses a language the device cannot recognise offline,
/// rather than sending the audio to Apple.
public struct AppleSpeechEngine: StreamingSpeechEngine {
    public var requireOffline: Bool
    public var scratch: URL

    public init(requireOffline: Bool, scratch: URL = FileManager.default.temporaryDirectory) {
        self.requireOffline = requireOffline
        self.scratch = scratch
    }

    public static func requestAuthorization() async -> Bool {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
    }

    /// Maximum duration (seconds) passed to a single `SFSpeechURLRecognitionRequest`.
    /// Apple's recognizer silently truncates or times out around 60 s; splitting longer
    /// recordings near quiet pauses preserves full long-form voice notes and meetings.
    static let maxChunkSeconds: Double = 45
    /// Search window (seconds) before the chunk limit to look for a low-energy pause.
    static let silenceSearchSeconds: Double = 6

    public func transcribe(_ input: SpeechInput) async throws -> String {
        // The first session asks; a refusal is the user's to undo in Settings.
        var authorized = SFSpeechRecognizer.authorizationStatus() == .authorized
        if SFSpeechRecognizer.authorizationStatus() == .notDetermined {
            authorized = await Self.requestAuthorization()
        }
        guard authorized else {
            throw SpeechError.notAuthorized
        }
        let locale = Self.resolveLocale(input.language)
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.isAvailable else {
            throw SpeechError.unavailable(locale.identifier)
        }
        if requireOffline && !recognizer.supportsOnDeviceRecognition {
            throw SpeechError.notOffline(locale.identifier)
        }
        let chunks = Self.splitChunks(input.recording)
        var parts: [String] = []
        for chunk in chunks {
            try Task.checkCancellation()
            do {
                let piece = try await transcribeChunk(
                    chunk,
                    recognizer: recognizer,
                    locale: locale,
                    terms: input.terms
                )
                let trimmed = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    parts.append(trimmed)
                }
            } catch SpeechError.noSpeech where chunks.count > 1 {
                // Silent segment inside a longer recording: skip and continue remaining segments.
                continue
            }
        }
        let joined = Self.joinTranscriptParts(parts, language: input.language)
        guard !joined.isEmpty else {
            throw SpeechError.noSpeech
        }
        return joined
    }

    /// Splits recordings longer than `maxChunkSeconds` at the lowest-energy 100 ms window
    /// inside the trailing `silenceSearchSeconds` so long dictations never hit Apple's ~60 s cap.
    static func splitChunks(
        _ recording: Recording,
        maxSeconds: Double = maxChunkSeconds,
        searchSeconds: Double = silenceSearchSeconds
    ) -> [Recording] {
        let rate = Recording.sampleRate
        let maxSamples = max(rate, Int(maxSeconds * Double(rate)))
        let samples = recording.samples
        guard samples.count > maxSamples else {
            return [recording]
        }
        let windowSize = max(1, rate / 10) // 100 ms energy window
        let searchSamples = min(maxSamples / 2, Int(searchSeconds * Double(rate)))
        var chunks: [Recording] = []
        var start = 0
        while start < samples.count {
            let remaining = samples.count - start
            if remaining <= maxSamples {
                chunks.append(Recording(samples: Array(samples[start..<samples.count])))
                break
            }
            let hardEnd = start + maxSamples
            let searchStart = max(start + windowSize, hardEnd - searchSamples)
            var bestCut = hardEnd
            var bestEnergy = Float.greatestFiniteMagnitude
            var cursor = searchStart
            while cursor + windowSize <= hardEnd {
                var energy: Float = 0
                for i in cursor..<(cursor + windowSize) {
                    let s = samples[i]
                    energy += s * s
                }
                if energy < bestEnergy {
                    bestEnergy = energy
                    bestCut = cursor + windowSize / 2
                }
                cursor += windowSize / 2
            }
            chunks.append(Recording(samples: Array(samples[start..<bestCut])))
            start = bestCut
        }
        return chunks
    }

    static func joinTranscriptParts(_ parts: [String], language: String?) -> String {
        let nonEmpty = parts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard nonEmpty.count > 1 else { return nonEmpty.first ?? "" }
        let isCJK = language?.hasPrefix("zh") == true || language == "ja" || language == "yue"
        if isCJK {
            return nonEmpty.joined()
        }
        var out = nonEmpty[0]
        for part in nonEmpty.dropFirst() {
            if let last = out.unicodeScalars.last, let first = part.unicodeScalars.first,
               Self.isCJKOrPunctuation(last) || Self.isCJKOrPunctuation(first) {
                out += part
            } else {
                out += " " + part
            }
        }
        return out
    }

    private static func isCJKOrPunctuation(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3000...0x303F, // CJK Symbols & Punctuation
             0x3040...0x30FF, // Hiragana & Katakana
             0x3400...0x4DBF, // CJK Extension A
             0x4E00...0x9FFF, // CJK Unified Ideographs
             0xF900...0xFAFF, // CJK Compatibility Ideographs
             0xFF00...0xFFEF: // Halfwidth and Fullwidth Forms (e.g. ，。？！)
            return true
        default:
            return false
        }
    }

    private func transcribeChunk(
        _ recording: Recording,
        recognizer: SFSpeechRecognizer,
        locale: Locale,
        terms: [Term]
    ) async throws -> String {
        try Task.checkCancellation()
        let url = try recording.write(to: scratch)
        defer { try? FileManager.default.removeItem(at: url) }
        let request = SFSpeechURLRecognitionRequest(url: url)
        request.requiresOnDeviceRecognition = requireOffline
        request.shouldReportPartialResults = false
        request.addsPunctuation = true
        request.taskHint = .dictation
        request.contextualStrings = Array(terms.map(\.term).prefix(100))
        let box = TaskBox()
        let once = Once()
        let timeoutTask = Task {
            try? await Task.sleep(for: .seconds(60))
            guard !Task.isCancelled else { return }
            box.timeout()
        }
        defer { timeoutTask.cancel() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let task = recognizer.recognitionTask(with: request) { result, error in
                    if let result, result.isFinal {
                        let text = result.bestTranscription.formattedString
                        box.finish()
                        once.run { text.isEmpty ? continuation.resume(throwing: SpeechError.noSpeech) : continuation.resume(returning: text) }
                    } else if let error {
                        // Apple reports a recording without speech as an error.
                        let nsError = error as NSError
                        let noSpeech = nsError.domain == "kAFAssistantErrorDomain" && [203, 1110].contains(nsError.code)
                        box.finish()
                        once.run { continuation.resume(throwing: noSpeech ? SpeechError.noSpeech : error) }
                    } else if result == nil {
                        box.finish()
                        once.run { continuation.resume(throwing: SpeechError.noSpeech) }
                    }
                }
                if !box.set(task, recognizer: recognizer, cancel: {
                    once.run { continuation.resume(throwing: CancellationError()) }
                }, onTimeout: {
                    once.run { continuation.resume(throwing: SpeechError.unavailable(locale.identifier)) }
                }) {
                    task.cancel()
                    once.run { continuation.resume(throwing: CancellationError()) }
                }
            }
        } onCancel: {
            box.cancel()
        }
    }

    /// Resolves a locale supported by `SFSpeechRecognizer`, falling back from
    /// unsupported language-region pairs (e.g. `en-JP` or `zh_US`) to a supported
    /// locale for the same language code.
    static func resolveLocale(
        _ code: String?,
        current: Locale = .current,
        supported: Set<Locale> = SFSpeechRecognizer.supportedLocales()
    ) -> Locale {
        let candidateID = localeIdentifier(code, current: current)
        let candidate = Locale(identifier: candidateID)
        if supported.isEmpty {
            return candidate
        }
        let normalized: (String) -> String = { $0.lowercased().replacingOccurrences(of: "_", with: "-") }
        let wanted = normalized(candidateID)
        if let exact = supported.first(where: { normalized($0.identifier) == wanted }) {
            return exact
        }
        let lang = (code?.isEmpty == false ? code! : current.language.languageCode?.identifier ?? "en").lowercased()
        let preferredFallback: String? = switch lang {
        case "en": "en-us"
        case "zh": "zh-cn"
        case "yue": "zh-hk"
        case "ja": "ja-jp"
        case "ko": "ko-kr"
        case "es": "es-es"
        default: nil
        }
        if let preferredFallback, let match = supported.first(where: { normalized($0.identifier) == preferredFallback }) {
            return match
        }
        if let sameLang = supported.sorted(by: { $0.identifier < $1.identifier })
            .first(where: { $0.language.languageCode?.identifier.lowercased() == lang }) {
            return sameLang
        }
        return candidate
    }

    /// The recognizer's locale for a lang code: the region the device
    /// uses for it when there is one ("en" → "en-US" on a US device).
    static func localeIdentifier(_ code: String?, current: Locale = .current) -> String {
        guard let code, !code.isEmpty else {
            return current.identifier
        }
        switch code {
        case "zh":
            if current.language.languageCode?.identifier == "zh" {
                return current.identifier
            }
            return "zh-CN"
        case "yue": return "zh-HK"
        default:
            if current.language.languageCode?.identifier == code, let region = current.region?.identifier {
                return "\(code)-\(region)"
            }
            return code
        }
    }

    /// Starts a live `SFSpeechAudioBufferRecognitionRequest` session so on-device Apple
    /// Speech decodes audio while the user speaks instead of waiting until Stop.
    /// Returns `nil` when permission hasn't been granted yet (falling back to batch, which prompts).
    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        guard SFSpeechRecognizer.authorizationStatus() == .authorized else {
            return nil
        }
        let locale = Self.resolveLocale(language)
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.isAvailable else {
            return nil
        }
        if requireOffline && !recognizer.supportsOnDeviceRecognition {
            return nil
        }
        return LiveAppleSpeechSession(
            recognizer: recognizer,
            requireOffline: requireOffline,
            language: language,
            terms: terms,
            maxSegmentSamples: Int(Self.maxChunkSeconds * Double(Recording.sampleRate))
        )
    }
}

/// Preserves pre-pause clauses when Apple's on-device `SFSpeechRecognizer` resets
/// its rolling hypothesis buffer mid-sentence (emitting a new clause with `isFinal == false`).
/// Also deduplicates if Apple later restores the full combined transcript prefix.
internal struct AppleSpeechTranscriptAccumulator: Sendable {
    var language: String?
    var committedParts: [String] = []
    var activeText: String = ""
    var activeStartTime: TimeInterval? = nil
    var activeEndTime: TimeInterval? = nil

    init(language: String?) {
        self.language = language
    }

    var fullText: String {
        var parts = committedParts
        if !activeText.isEmpty {
            parts.append(activeText)
        }
        return AppleSpeechEngine.joinTranscriptParts(parts, language: language)
    }

    mutating func ingest(text raw: String, startTime: TimeInterval?, endTime: TimeInterval?) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return fullText }

        // Deduplicate if Apple later restores the full transcript starting with committed clause(s).
        let normIncoming = Self.normalized(trimmed)
        if !normIncoming.isEmpty {
            var popped = false
            while let last = committedParts.last {
                let normLast = Self.normalized(last)
                if !normLast.isEmpty && normIncoming.hasPrefix(normLast) {
                    committedParts.removeLast()
                    popped = true
                } else {
                    break
                }
            }
            if popped {
                activeText = trimmed
                activeStartTime = (startTime ?? 0) > 0 ? startTime : nil
                activeEndTime = (endTime ?? 0) > 0 ? endTime : nil
                return fullText
            }
        }

        if Self.isBufferReset(
            previous: activeText,
            prevEnd: activeEndTime,
            incoming: trimmed,
            incomingStart: startTime
        ) {
            committedParts.append(activeText)
            activeText = trimmed
            activeStartTime = (startTime ?? 0) > 0 ? startTime : nil
            activeEndTime = (endTime ?? 0) > 0 ? endTime : nil
        } else {
            activeText = trimmed
            if let startTime, startTime > 0 {
                if let existingStart = activeStartTime {
                    activeStartTime = min(existingStart, startTime)
                } else {
                    activeStartTime = startTime
                }
            }
            if let endTime, endTime > 0 {
                activeEndTime = endTime
            }
        }
        return fullText
    }

    mutating func commitActiveAndReset() -> String {
        let committed = fullText
        committedParts = []
        activeText = ""
        activeStartTime = nil
        activeEndTime = nil
        return committed
    }

    static func normalized(_ s: String) -> String {
        String(s.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) })
    }

    private static func isBufferReset(
        previous: String,
        prevEnd: TimeInterval?,
        incoming: String,
        incomingStart: TimeInterval?
    ) -> Bool {
        guard !previous.isEmpty, incoming != previous else { return false }
        let normPrev = normalized(previous)
        let normInc = normalized(incoming)
        guard !normPrev.isEmpty, !normInc.isEmpty else { return false }

        // Normal prefix extension / truncation or long substring revision is never a reset.
        if normInc.hasPrefix(normPrev) || normPrev.hasPrefix(normInc) {
            return false
        }
        if min(normPrev.count, normInc.count) >= 4 && (normInc.contains(normPrev) || normPrev.contains(normInc)) {
            return false
        }

        // Case 1: Apple timestamp jumped forward past the previous hypothesis end.
        if let incStart = incomingStart, incStart > 0, let pEnd = prevEnd, pEnd > 0, incStart >= pEnd - 0.15 {
            return true
        }

        // Case 2: Zero-timestamp fallback — previous clause is substantial and incoming is disjoint.
        if normPrev.count >= 4 {
            let overlap = charOverlap(normPrev, normInc)
            if overlap < 0.25 && (normInc.count < normPrev.count || normPrev.count >= 8) {
                return true
            }
        }
        return false
    }

    private static func charOverlap(_ a: String, _ b: String) -> Double {
        let setA = Set(a)
        let setB = Set(b)
        let denom = min(setA.count, setB.count)
        guard denom > 0 else { return 0 }
        return Double(setA.intersection(setB).count) / Double(denom)
    }
}

/// Streams 16 kHz mono Float samples into `SFSpeechAudioBufferRecognitionRequest`,
/// automatically rolling over every 45 s (and on spontaneous mid-utterance `isFinal`)
/// so long voice notes never lose earlier clauses or hit Apple's 60 s cap.
private final class LiveAppleSpeechSession: StreamingSpeechSession, @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer
    private let requireOffline: Bool
    private let language: String?
    private let contextualStrings: [String]
    private let maxSegmentSamples: Int
    private let format: AVAudioFormat

    private let lock = NSLock()
    private var completedParts: [String] = []
    private var accumulator: AppleSpeechTranscriptAccumulator
    private var currentSegmentID: UInt64 = 0
    private var spontaneousRollovers = 0
    private static let maxSpontaneousRollovers = 12
    private var currentRequest: SFSpeechAudioBufferRecognitionRequest?
    private var currentTask: SFSpeechRecognitionTask?
    private var currentPartial = ""
    private var currentFinal: String?
    private var currentError: Error?
    private var currentDone = false
    private var waiters: [CheckedContinuation<String, Error>] = []
    private var samplesInSegment = 0
    private var cancelled = false
    private var endingSegment = false
    private var settleTask: Task<Void, Never>?
    private var onPartial: (@Sendable (String) -> Void)?
    /// After `endAudio()`, Apple's on-device recognizer often holds `isFinal` for 4-8 s
    /// even when `currentPartial` has already stabilized; settle quickly once unchanged.
    private static let endOfSpeechSettle: Duration = .milliseconds(650)

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    init?(
        recognizer: SFSpeechRecognizer,
        requireOffline: Bool,
        language: String?,
        terms: [Term],
        maxSegmentSamples: Int
    ) {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(Recording.sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            return nil
        }
        self.recognizer = recognizer
        self.requireOffline = requireOffline
        self.language = language
        self.accumulator = AppleSpeechTranscriptAccumulator(language: language)
        self.contextualStrings = Array(terms.map(\.term).prefix(100))
        self.maxSegmentSamples = max(Recording.sampleRate, maxSegmentSamples)
        self.format = format
        openSegmentLocked()
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        guard !samples.isEmpty else { return }
        var remaining = samples
        while !remaining.isEmpty {
            let needRollover: Bool = lock.withLock {
                if cancelled { return false }
                return samplesInSegment >= maxSegmentSamples
            }
            if needRollover {
                if let piece = try? await finishCurrentSegment(timeout: .seconds(6)), !piece.isEmpty {
                    lock.withLock { completedParts.append(piece) }
                }
                let ok: Bool = lock.withLock {
                    guard !cancelled else { return false }
                    openSegmentLocked()
                    return true
                }
                guard ok else { throw CancellationError() }
            }

            let capacity: Int = lock.withLock { max(1, maxSegmentSamples - samplesInSegment) }
            let takeCount = min(remaining.count, capacity)
            let chunk = remaining.prefix(takeCount)
            remaining = remaining.dropFirst(takeCount)

            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(chunk.count)) else {
                continue
            }
            buffer.frameLength = AVAudioFrameCount(chunk.count)
            if let dst = buffer.floatChannelData?[0] {
                chunk.withUnsafeBufferPointer { src in
                    if let base = src.baseAddress {
                        dst.update(from: base, count: chunk.count)
                    }
                }
            }
            let req: SFSpeechAudioBufferRecognitionRequest? = lock.withLock {
                guard !cancelled else { return nil }
                samplesInSegment += chunk.count
                return currentRequest
            }
            guard let req else { throw CancellationError() }
            req.append(buffer)
        }
    }

    func finish() async throws -> String {
        let lastPiece = try await finishCurrentSegment(timeout: .seconds(8))
        let parts: [String] = lock.withLock {
            var all = completedParts
            let trimmed = lastPiece.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                all.append(trimmed)
            }
            return all
        }
        let joined = AppleSpeechEngine.joinTranscriptParts(parts, language: language)
        guard !joined.isEmpty else {
            throw SpeechError.noSpeech
        }
        return joined
    }

    func cancel() async {
        let (req, task, settle, pending): (SFSpeechAudioBufferRecognitionRequest?, SFSpeechRecognitionTask?, Task<Void, Never>?, [CheckedContinuation<String, Error>]) = lock.withLock {
            cancelled = true
            let r = currentRequest
            let t = currentTask
            let s = settleTask
            let w = waiters
            currentRequest = nil
            currentTask = nil
            settleTask = nil
            waiters = []
            currentDone = true
            endingSegment = false
            return (r, t, s, w)
        }
        settle?.cancel()
        req?.endAudio()
        task?.cancel()
        for waiter in pending {
            waiter.resume(throwing: CancellationError())
        }
    }

    private func openSegmentLocked() {
        currentSegmentID &+= 1
        let activeSegmentID = currentSegmentID
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = requireOffline
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        request.taskHint = .dictation
        request.contextualStrings = contextualStrings

        currentRequest = request
        accumulator = AppleSpeechTranscriptAccumulator(language: language)
        currentPartial = ""
        currentFinal = nil
        currentError = nil
        currentDone = false
        endingSegment = false
        settleTask?.cancel()
        settleTask = nil
        samplesInSegment = 0

        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            self?.handleCallback(segmentID: activeSegmentID, result: result, error: error)
        }
        currentTask = task
    }

    private func handleCallback(segmentID: UInt64, result: SFSpeechRecognitionResult?, error: Error?) {
        let pending: [CheckedContinuation<String, Error>]
        let outcome: Result<String, Error>?
        var partialSnapshot: String?
        var partialCallback: (@Sendable (String) -> Void)?
        var shouldRescheduleSettle = false
        var previousSettle: Task<Void, Never>?
        var rolledOverTask: SFSpeechRecognitionTask?
        var rolledOverRequest: SFSpeechAudioBufferRecognitionRequest?
        lock.lock()
        guard segmentID == currentSegmentID, !cancelled else {
            lock.unlock()
            return
        }
        if let result {
            let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
            let segments = result.bestTranscription.segments
            let startTime = segments.first?.timestamp
            let endTime = segments.last.map { $0.timestamp + $0.duration }
            let prevFull = currentPartial
            if !text.isEmpty {
                let accumulated = accumulator.ingest(text: text, startTime: startTime, endTime: endTime)
                if !accumulated.isEmpty {
                    currentPartial = accumulated
                }
            }
            let changed = !currentPartial.isEmpty && currentPartial != prevFull
            if changed, let cb = onPartial {
                var combined = completedParts
                combined.append(currentPartial)
                partialSnapshot = AppleSpeechEngine.joinTranscriptParts(combined, language: language)
                partialCallback = cb
            }
            if result.isFinal {
                let finalized = accumulator.commitActiveAndReset()
                let resolvedText = finalized.isEmpty ? currentPartial : finalized
                if !endingSegment && spontaneousRollovers < Self.maxSpontaneousRollovers {
                    spontaneousRollovers += 1
                    if !resolvedText.isEmpty {
                        completedParts.append(resolvedText)
                    }
                    rolledOverRequest = currentRequest
                    rolledOverTask = currentTask
                    openSegmentLocked()
                    pending = []
                    outcome = nil
                } else {
                    currentFinal = resolvedText
                    currentDone = true
                    endingSegment = false
                    previousSettle = settleTask
                    settleTask = nil
                    pending = waiters
                    waiters = []
                    outcome = resolvedText.isEmpty ? .failure(SpeechError.noSpeech) : .success(resolvedText)
                }
            } else {
                if endingSegment && !currentPartial.isEmpty {
                    shouldRescheduleSettle = true
                }
                pending = []
                outcome = nil
            }
        } else if let error {
            let salvaged = accumulator.fullText.isEmpty ? currentPartial : accumulator.fullText
            if !endingSegment && !salvaged.isEmpty && spontaneousRollovers < Self.maxSpontaneousRollovers {
                spontaneousRollovers += 1
                _ = accumulator.commitActiveAndReset()
                completedParts.append(salvaged)
                rolledOverRequest = currentRequest
                rolledOverTask = currentTask
                openSegmentLocked()
                pending = []
                outcome = nil
            } else {
                currentDone = true
                endingSegment = false
                previousSettle = settleTask
                settleTask = nil
                pending = waiters
                waiters = []
                if !salvaged.isEmpty {
                    currentFinal = salvaged
                    outcome = .success(salvaged)
                } else {
                    let nsError = error as NSError
                    let noSpeech = nsError.domain == "kAFAssistantErrorDomain" && [203, 1110].contains(nsError.code)
                    let mapped: Error = noSpeech ? SpeechError.noSpeech : error
                    currentError = mapped
                    outcome = .failure(mapped)
                }
            }
        } else {
            let salvaged = accumulator.fullText.isEmpty ? currentPartial : accumulator.fullText
            if !endingSegment && !salvaged.isEmpty && spontaneousRollovers < Self.maxSpontaneousRollovers {
                spontaneousRollovers += 1
                _ = accumulator.commitActiveAndReset()
                completedParts.append(salvaged)
                rolledOverRequest = currentRequest
                rolledOverTask = currentTask
                openSegmentLocked()
                pending = []
                outcome = nil
            } else {
                currentDone = true
                endingSegment = false
                previousSettle = settleTask
                settleTask = nil
                pending = waiters
                waiters = []
                outcome = salvaged.isEmpty ? .failure(SpeechError.noSpeech) : .success(salvaged)
            }
        }
        lock.unlock()

        previousSettle?.cancel()
        rolledOverRequest?.endAudio()
        rolledOverTask?.cancel()
        if let partialSnapshot, let partialCallback {
            partialCallback(partialSnapshot)
        }
        if shouldRescheduleSettle {
            scheduleEndOfSpeechSettle()
        }
        if let outcome {
            for waiter in pending {
                waiter.resume(with: outcome)
            }
        }
    }

    private func scheduleEndOfSpeechSettle() {
        let old: Task<Void, Never>? = lock.withLock {
            guard endingSegment, !currentDone, !cancelled, !currentPartial.isEmpty else { return nil }
            let prev = settleTask
            let delay = Self.endOfSpeechSettle
            settleTask = Task { [weak self] in
                try? await Task.sleep(for: delay)
                guard !Task.isCancelled else { return }
                self?.resolveOnSettledPartial()
            }
            return prev
        }
        old?.cancel()
    }

    private func resolveOnSettledPartial() {
        let (task, pending, outcome): (SFSpeechRecognitionTask?, [CheckedContinuation<String, Error>], Result<String, Error>?) = lock.withLock {
            guard endingSegment, !currentDone, !cancelled, !currentPartial.isEmpty else {
                return (nil, [], nil)
            }
            currentDone = true
            endingSegment = false
            settleTask = nil
            let t = currentTask
            let w = waiters
            waiters = []
            currentFinal = currentPartial
            return (t, w, .success(currentPartial))
        }
        guard let outcome else { return }
        task?.cancel()
        for waiter in pending {
            waiter.resume(with: outcome)
        }
    }

    private func finishCurrentSegment(timeout: Duration) async throws -> String {
        let (req, hasSamples, hasPartial): (SFSpeechAudioBufferRecognitionRequest?, Bool, Bool) = lock.withLock {
            endingSegment = true
            return (currentRequest, samplesInSegment > 0, !currentPartial.isEmpty)
        }
        req?.endAudio()
        guard hasSamples else {
            lock.withLock { endingSegment = false }
            return ""
        }
        if hasPartial {
            scheduleEndOfSpeechSettle()
        }

        let timeoutTask = Task { [weak self] in
            try? await Task.sleep(for: timeout)
            guard !Task.isCancelled else { return }
            self?.resolveOnTimeout()
        }
        defer { timeoutTask.cancel() }

        return try await withCheckedThrowingContinuation { continuation in
            let immediate: Result<String, Error>? = lock.withLock {
                if cancelled {
                    return .failure(CancellationError())
                }
                if currentDone {
                    if let text = currentFinal, !text.isEmpty {
                        return .success(text)
                    }
                    if !currentPartial.isEmpty {
                        return .success(currentPartial)
                    }
                    return .failure(currentError ?? SpeechError.noSpeech)
                }
                waiters.append(continuation)
                return nil
            }
            if let immediate {
                continuation.resume(with: immediate)
            }
        }
    }

    private func resolveOnTimeout() {
        let (task, pending, outcome): (SFSpeechRecognitionTask?, [CheckedContinuation<String, Error>], Result<String, Error>) = lock.withLock {
            guard !currentDone else { return (nil, [], .failure(SpeechError.noSpeech)) }
            currentDone = true
            let t = currentTask
            let w = waiters
            waiters = []
            let salvaged = currentPartial
            let res: Result<String, Error> = salvaged.isEmpty
                ? .failure(SpeechError.unavailable("live stream timeout"))
                : .success(salvaged)
            return (t, w, res)
        }
        task?.cancel()
        for waiter in pending {
            waiter.resume(with: outcome)
        }
    }
}

/// A remote speech service, through the Go core (internal/providers.NewASR:
/// OpenAI-compatible uploads and WebSocket streams such as Aliyun Qwen3-ASR).
public struct RemoteSpeechEngine: StreamingSpeechEngine {
    public var core: CoreService
    public var preset: String
    public var endpoint: String
    public var model: String
    public var key: String?
    public var appID: String
    public var speechTransport: String?
    public var scratch: URL

    public init(core: CoreService, preset: String, endpoint: String, model: String, key: String?,
                appID: String = "", speechTransport: String? = nil,
                scratch: URL = FileManager.default.temporaryDirectory) {
        self.core = core
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.speechTransport = speechTransport
        self.scratch = scratch
    }

    /// Presets empirically verified to accept 32 kbps Apple hardware AAC (`.m4a`) uploads
    /// cleanly with 6-8x smaller payloads and 0 accuracy degradation (matches `speech_presets.json`).
    private static let m4aBatchPresets: Set<String> = [
        "openai", "siliconflow", "openrouter", "soniox", "minimax", "moss", "stepfun", "zhipu",
        "groq", "mistral", "fireworks",
    ]

    public static func shouldCompressToM4A(preset: String, durationSeconds: Double) -> Bool {
        guard durationSeconds >= 15.0 else { return false }
        let normalized = preset.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return false }
        return m4aBatchPresets.contains(normalized)
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        let cleanPreset = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanPreset.isEmpty else {
            throw CoreError(code: CoreError.config, message: "No speech provider configured.")
        }
        let trimmedRecording = AudioTrimmer.trimSilence(input.recording)
        let url: URL
        if Self.shouldCompressToM4A(preset: cleanPreset, durationSeconds: trimmedRecording.duration) {
            try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
            let m4aURL = scratch.appendingPathComponent("\(UUID().uuidString).m4a")
            let pcm16 = WAV.encodePCM16(trimmedRecording.samples[...])
            if AudioCompressor.compressPCM16ToM4AFile(pcm16: pcm16, to: m4aURL) {
                url = m4aURL
            } else {
                url = try trimmedRecording.write(to: scratch)
            }
        } else {
            url = try trimmedRecording.write(to: scratch)
        }
        defer { try? FileManager.default.removeItem(at: url) }
        let result = try await core.transcribe(SpeechRequest(
            path: url.path,
            preset: cleanPreset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: input.language,
            languageHints: input.languageHints,
            prompt: input.prompt,
            terms: input.terms,
            speechTransport: speechTransport
        ))
        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw SpeechError.noSpeech
        }
        return text
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, terms: terms, prompt: nil)
    }

    public func startStreaming(language: String?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: prompt)
    }

    public func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: languageHints, terms: terms, prompt: prompt, enableSpeakerDiarization: false)
    }

    public func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?, enableSpeakerDiarization: Bool) async throws -> (any StreamingSpeechSession)? {
        let cleanPreset = preset.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanPreset.isEmpty else {
            throw CoreError(code: CoreError.config, message: "No speech provider configured.")
        }
        let res = try await core.streamStart(StreamStartRequest(
            preset: cleanPreset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: language,
            languageHints: languageHints,
            prompt: prompt,
            terms: terms,
            enableSpeakerDiarization: enableSpeakerDiarization ? true : nil,
            speechTransport: speechTransport
        ))
        guard res.streaming, let streamID = res.streamID, !streamID.isEmpty else {
            return nil
        }
        return LiveRemoteSpeechSession(core: core, streamID: streamID)
    }
}

private final class LiveRemoteSpeechSession: StreamingSpeechSession, @unchecked Sendable {
    private let core: CoreService
    private let streamID: String
    private let lock = NSLock()
    private var onPartial: (@Sendable (String) -> Void)?
    private var onSegments: (@Sendable ([KotoSpeakerSegment]) -> Void)?
    private var lastPartial = ""
    private var segments: [KotoSpeakerSegment] = []
    private var audioReport: AudioCleanReport?

    var latestAudioReport: AudioCleanReport? {
        lock.withLock { audioReport }
    }

    var latestSegments: [KotoSpeakerSegment] {
        lock.withLock { segments }
    }

    init(core: CoreService, streamID: String) {
        self.core = core
        self.streamID = streamID
    }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    func setSegmentsHandler(_ onSegments: @escaping @Sendable ([KotoSpeakerSegment]) -> Void) {
        lock.withLock { self.onSegments = onSegments }
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        guard !samples.isEmpty else { return }
        let pcm = WAV.encodePCM16(samples)
        let res = try await core.streamPush(StreamPushRequest(
            streamID: streamID,
            pcmBase64: pcm.base64EncodedString()
        ))
        if let incoming = res.segments, !incoming.isEmpty {
            let coalesced = KotoAdaptiveTimeline.coalesce(incoming)
            let segCallback: (@Sendable ([KotoSpeakerSegment]) -> Void)? = lock.withLock {
                guard coalesced != segments else { return nil }
                segments = coalesced
                return onSegments
            }
            segCallback?(coalesced)
        }
        let partial = (res.partial ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !partial.isEmpty {
            let callback: (@Sendable (String) -> Void)? = lock.withLock {
                guard partial != lastPartial else { return nil }
                lastPartial = partial
                return onPartial
            }
            callback?(partial)
        }
    }

    func finish() async throws -> String {
        let res = try await core.streamFinish(StreamFinishRequest(streamID: streamID))
        lock.withLock {
            audioReport = res.audioReport
            if let finalSegs = res.segments, !finalSegs.isEmpty {
                segments = KotoAdaptiveTimeline.coalesce(finalSegs)
            }
        }
        let text = res.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw SpeechError.noSpeech
        }
        return text
    }

    func cancel() async {
        _ = try? await core.streamCancel(StreamCancelRequest(streamID: streamID))
    }
}

private final class TaskBox: @unchecked Sendable {
    private let lock = NSLock()
    private var task: SFSpeechRecognitionTask?
    private var recognizer: SFSpeechRecognizer?
    private var onCancel: (@Sendable () -> Void)?
    private var onTimeout: (@Sendable () -> Void)?
    private var cancelled = false

    func set(
        _ task: SFSpeechRecognitionTask,
        recognizer: SFSpeechRecognizer,
        cancel: @escaping @Sendable () -> Void,
        onTimeout: @escaping @Sendable () -> Void
    ) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if cancelled {
            return false
        }
        self.task = task
        self.recognizer = recognizer
        self.onCancel = cancel
        self.onTimeout = onTimeout
        return true
    }

    func finish() {
        lock.lock()
        task = nil
        recognizer = nil
        onCancel = nil
        onTimeout = nil
        lock.unlock()
    }

    func timeout() {
        lock.lock()
        let task = self.task
        let callback = onTimeout
        self.task = nil
        self.recognizer = nil
        self.onCancel = nil
        self.onTimeout = nil
        lock.unlock()
        task?.cancel()
        callback?()
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let task = self.task
        let callback = onCancel
        self.task = nil
        self.recognizer = nil
        self.onCancel = nil
        self.onTimeout = nil
        lock.unlock()
        task?.cancel()
        callback?()
    }
}

/// Runs its block once, from any thread.
final class Once: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false

    func run(_ block: () -> Void) {
        lock.lock()
        let first = !done
        done = true
        lock.unlock()
        if first {
            block()
        }
    }
}
