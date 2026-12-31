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
        return try await transcribeChunks(
            chunks,
            recognizer: recognizer,
            locale: locale,
            language: input.language,
            terms: input.terms
        )
    }

    func transcribeChunks(
        _ chunks: [Recording],
        recognizer: SFSpeechRecognizer,
        locale: Locale,
        language: String?,
        terms: [Term]
    ) async throws -> String {
        var parts: [String] = []
        for chunk in chunks {
            try Task.checkCancellation()
            do {
                let piece = try await transcribeChunk(
                    chunk,
                    recognizer: recognizer,
                    locale: locale,
                    language: language,
                    terms: terms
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
        let joined = Self.joinTranscriptParts(parts, language: language)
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
        language: String?,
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
        let transcriptBox = LockedAppleSpeechTranscript(language: language)
        let timeoutTask = Task {
            try? await Task.sleep(for: .seconds(60))
            guard !Task.isCancelled else { return }
            box.timeout()
        }
        defer { timeoutTask.cancel() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let task = recognizer.recognitionTask(with: request) { result, error in
                    if let result {
                        let span = AppleSpeechSegmentSpan(segments: result.bestTranscription.segments)
                        let snapshot = transcriptBox.update(result.bestTranscription.formattedString, span: span)
                        if result.isFinal {
                            box.finish()
                            once.run {
                                snapshot.isEmpty
                                    ? continuation.resume(throwing: SpeechError.noSpeech)
                                    : continuation.resume(returning: snapshot)
                            }
                        }
                    } else if let error {
                        let salvaged = transcriptBox.text
                        // Apple reports a recording without speech as an error.
                        let nsError = error as NSError
                        let noSpeech = nsError.domain == "kAFAssistantErrorDomain" && [203, 1110].contains(nsError.code)
                        box.finish()
                        once.run {
                            if !salvaged.isEmpty {
                                continuation.resume(returning: salvaged)
                            } else {
                                continuation.resume(throwing: noSpeech ? SpeechError.noSpeech : error)
                            }
                        }
                    } else {
                        let salvaged = transcriptBox.text
                        box.finish()
                        once.run {
                            salvaged.isEmpty
                                ? continuation.resume(throwing: SpeechError.noSpeech)
                                : continuation.resume(returning: salvaged)
                        }
                    }
                }
                if !box.set(task, recognizer: recognizer, cancel: {
                    once.run { continuation.resume(throwing: CancellationError()) }
                }, onTimeout: {
                    let salvaged = transcriptBox.text
                    once.run {
                        salvaged.isEmpty
                            ? continuation.resume(throwing: SpeechError.unavailable(locale.identifier))
                            : continuation.resume(returning: salvaged)
                    }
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

struct AppleSpeechSegmentSpan: Equatable, Sendable {
    var start: TimeInterval
    var end: TimeInterval

    init(start: TimeInterval, end: TimeInterval) {
        self.start = start
        self.end = end
    }

    init?(segments: [SFTranscriptionSegment]) {
        guard let first = segments.first, let last = segments.last else { return nil }
        let start = first.timestamp
        let end = last.timestamp + last.duration
        guard end > 0 else { return nil }
        self.start = start
        self.end = end
    }
}

/// Preserves earlier transcript segments across `SFSpeechRecognizer` mid-session resets
/// (triggered by pauses or Apple's ~10 s recognizer resets in both streaming and URL tasks).
struct AppleSpeechTranscript: Sendable {
    private let language: String?
    private var committed: [String] = []
    private var current = ""
    private var currentSpan: AppleSpeechSegmentSpan?
    private var lastCommittedEnd: TimeInterval?

    init(language: String?) {
        self.language = language
    }

    var text: String {
        var parts = committed
        if !current.isEmpty {
            parts.append(current)
        }
        return AppleSpeechEngine.joinTranscriptParts(parts, language: language)
    }

    var isEmpty: Bool {
        text.isEmpty
    }

    mutating func update(_ rawText: String, span: AppleSpeechSegmentSpan? = nil) -> String {
        let incoming = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !incoming.isEmpty else {
            return text
        }
        guard !current.isEmpty else {
            current = incoming
            currentSpan = span
            return text
        }
        // Collapse cumulative finals that re-emit the entire session from t=0.
        if !committed.isEmpty {
            let committedText = AppleSpeechEngine.joinTranscriptParts(committed, language: language)
            let startsFromEarlierTime = span == nil || lastCommittedEnd == nil || (span?.start ?? 0) < (lastCommittedEnd ?? 0) - 0.15
            if startsFromEarlierTime && incoming.lowercased().hasPrefix(committedText.lowercased()) {
                committed.removeAll(keepingCapacity: true)
                lastCommittedEnd = nil
                current = incoming
                currentSpan = span
                return text
            }
        }
        if isRestart(from: current, currentSpan: currentSpan, to: incoming, newSpan: span) {
            committed.append(current)
            if let oldEnd = currentSpan?.end {
                lastCommittedEnd = oldEnd
            }
            current = incoming
            currentSpan = span
        } else {
            current = incoming
            if let span {
                currentSpan = span
            }
        }
        return text
    }

    private func isRestart(
        from old: String,
        currentSpan oldSpan: AppleSpeechSegmentSpan?,
        to new: String,
        newSpan: AppleSpeechSegmentSpan?
    ) -> Bool {
        if let oldSpan, let newSpan {
            let segmentDuration = oldSpan.end - oldSpan.start
            let startAdvance = newSpan.start - oldSpan.start
            let nonOverlappingGap = newSpan.start >= oldSpan.end - 0.15
            return nonOverlappingGap && startAdvance >= 0.5 && (segmentDuration >= 0.5 || newSpan.start - oldSpan.end >= 0.35)
        }
        let normOld = Self.normalizedForOverlap(old)
        let normNew = Self.normalizedForOverlap(new)
        let overlaps = Self.hasRevisionOverlap(normOld, normNew)
        if oldSpan != nil {
            // Once a segment is time-stabilized, a disjoint volatile partial or a sharp contraction indicates a new utterance.
            if !overlaps {
                return true
            }
            return normOld.count >= 4 && normNew.count * 2 <= normOld.count
        }
        if overlaps {
            return false
        }
        if normNew.count < normOld.count {
            return true
        }
        return newSpan != nil && normOld.count >= 2 && (lastCommittedEnd != nil || normOld.count >= 6)
    }

    private static func normalizedForOverlap(_ text: String) -> String {
        let filtered = text.lowercased().unicodeScalars.filter {
            !CharacterSet.whitespacesAndNewlines.contains($0) &&
            !CharacterSet.punctuationCharacters.contains($0)
        }
        return String(String.UnicodeScalarView(filtered))
    }

    private static func hasRevisionOverlap(_ a: String, _ b: String) -> Bool {
        guard !a.isEmpty, !b.isEmpty else { return false }
        let minLen = min(a.count, b.count)
        let threshold = min(3, max(1, minLen / 2))
        if commonPrefixCount(a, b) >= threshold {
            return true
        }
        if commonPrefixCount(String(a.reversed()), String(b.reversed())) >= threshold {
            return true
        }
        if minLen >= 2 && (a.contains(b) || b.contains(a)) {
            return true
        }
        return false
    }

    private static func commonPrefixCount(_ a: String, _ b: String) -> Int {
        var count = 0
        for (ca, cb) in zip(a, b) {
            if ca != cb { break }
            count += 1
        }
        return count
    }
}

private final class LockedAppleSpeechTranscript: @unchecked Sendable {
    private let lock = NSLock()
    private var transcript: AppleSpeechTranscript

    init(language: String?) {
        self.transcript = AppleSpeechTranscript(language: language)
    }

    var text: String {
        lock.withLock { transcript.text }
    }

    func update(_ rawText: String, span: AppleSpeechSegmentSpan?) -> String {
        lock.withLock { transcript.update(rawText, span: span) }
    }
}

/// Streams 16 kHz mono Float samples into `SFSpeechAudioBufferRecognitionRequest`,
/// automatically rolling over every 45 s so long voice notes never hit Apple's 60 s cap.
final class LiveAppleSpeechSession: StreamingSpeechSession, @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer?
    private let requireOffline: Bool
    private let language: String?
    private let contextualStrings: [String]
    private let maxSegmentSamples: Int
    private let format: AVAudioFormat
    private let startsRecognitionTask: Bool

    private let lock = NSLock()
    private var completedParts: [String] = []
    private var currentRequest: SFSpeechAudioBufferRecognitionRequest?
    private var currentTask: SFSpeechRecognitionTask?
    private var currentTranscript: AppleSpeechTranscript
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
    /// even when the transcript has already stabilized; settle quickly once unchanged.
    private static let endOfSpeechSettle: Duration = .milliseconds(650)

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    init?(
        recognizer: SFSpeechRecognizer?,
        requireOffline: Bool,
        language: String?,
        terms: [Term],
        maxSegmentSamples: Int,
        startsRecognitionTask: Bool = true
    ) {
        if startsRecognitionTask && recognizer == nil {
            return nil
        }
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
        self.contextualStrings = Array(terms.map(\.term).prefix(100))
        self.maxSegmentSamples = max(Recording.sampleRate, maxSegmentSamples)
        self.format = format
        self.startsRecognitionTask = startsRecognitionTask
        self.currentTranscript = AppleSpeechTranscript(language: language)
        if startsRecognitionTask {
            openSegmentLocked()
        }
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
            let (req, startsTask): (SFSpeechAudioBufferRecognitionRequest?, Bool) = lock.withLock {
                guard !cancelled else { return (nil, false) }
                samplesInSegment += chunk.count
                return (currentRequest, startsRecognitionTask)
            }
            if startsTask {
                guard let req else { throw CancellationError() }
                req.append(buffer)
            }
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
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = requireOffline
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        request.taskHint = .dictation
        request.contextualStrings = contextualStrings

        currentRequest = request
        currentTranscript = AppleSpeechTranscript(language: language)
        currentFinal = nil
        currentError = nil
        currentDone = false
        endingSegment = false
        settleTask?.cancel()
        settleTask = nil
        samplesInSegment = 0

        if startsRecognitionTask, let recognizer {
            let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
                self?.handleCallback(result: result, error: error)
            }
            currentTask = task
        }
    }

    private func handleCallback(result: SFSpeechRecognitionResult?, error: Error?) {
        let text = result?.bestTranscription.formattedString
        let span = result.flatMap { AppleSpeechSegmentSpan(segments: $0.bestTranscription.segments) }
        handleRecognitionUpdate(
            text: text,
            span: span,
            isFinal: result?.isFinal ?? false,
            error: error
        )
    }

    func handleRecognitionUpdate(
        text rawText: String?,
        span: AppleSpeechSegmentSpan? = nil,
        isFinal: Bool,
        error: Error? = nil
    ) {
        let pending: [CheckedContinuation<String, Error>]
        let outcome: Result<String, Error>?
        var partialSnapshot: String?
        var partialCallback: (@Sendable (String) -> Void)?
        var shouldRescheduleSettle = false
        var previousSettle: Task<Void, Never>?
        lock.lock()
        if let rawText {
            let previousText = currentTranscript.text
            let updatedText = currentTranscript.update(rawText, span: span)
            let changed = !updatedText.isEmpty && updatedText != previousText
            if changed, let cb = onPartial {
                var combined = completedParts
                combined.append(updatedText)
                partialSnapshot = AppleSpeechEngine.joinTranscriptParts(combined, language: language)
                partialCallback = cb
            }
            if isFinal {
                currentFinal = updatedText
                currentDone = true
                endingSegment = false
                previousSettle = settleTask
                settleTask = nil
                pending = waiters
                waiters = []
                outcome = updatedText.isEmpty ? .failure(SpeechError.noSpeech) : .success(updatedText)
            } else {
                if endingSegment && !updatedText.isEmpty {
                    shouldRescheduleSettle = true
                }
                pending = []
                outcome = nil
            }
        } else if let error {
            currentDone = true
            endingSegment = false
            previousSettle = settleTask
            settleTask = nil
            let salvaged = currentTranscript.text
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
        } else {
            currentDone = true
            endingSegment = false
            previousSettle = settleTask
            settleTask = nil
            let salvaged = currentTranscript.text
            pending = waiters
            waiters = []
            outcome = salvaged.isEmpty ? .failure(SpeechError.noSpeech) : .success(salvaged)
        }
        lock.unlock()

        previousSettle?.cancel()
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
            guard endingSegment, !currentDone, !cancelled, !currentTranscript.isEmpty else { return nil }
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
            let settled = currentTranscript.text
            guard endingSegment, !currentDone, !cancelled, !settled.isEmpty else {
                return (nil, [], nil)
            }
            currentDone = true
            endingSegment = false
            settleTask = nil
            let t = currentTask
            let w = waiters
            waiters = []
            currentFinal = settled
            return (t, w, .success(settled))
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
            return (currentRequest, samplesInSegment > 0, !currentTranscript.isEmpty)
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
                    let salvaged = currentTranscript.text
                    if !salvaged.isEmpty {
                        return .success(salvaged)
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
            let salvaged = currentTranscript.text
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
    public var scratch: URL

    public init(core: CoreService, preset: String = "openai", endpoint: String, model: String, key: String?,
                appID: String = "", scratch: URL = FileManager.default.temporaryDirectory) {
        self.core = core
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.scratch = scratch
    }

    /// Presets empirically verified to accept 32 kbps Apple hardware AAC (`.m4a`) uploads
    /// cleanly with 6-8x smaller payloads and 0 accuracy degradation.
    private static let m4aBatchPresets: Set<String> = [
        "openai", "siliconflow", "openrouter", "soniox", "minimax", "moss", "stepfun", "zhipu",
    ]

    public static func shouldCompressToM4A(preset: String, durationSeconds: Double) -> Bool {
        guard durationSeconds >= 15.0 else { return false }
        let normalized = preset.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let effective = normalized.isEmpty ? "openai" : normalized
        return m4aBatchPresets.contains(effective)
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        let trimmedRecording = AudioTrimmer.trimSilence(input.recording)
        let url: URL
        if Self.shouldCompressToM4A(preset: preset, durationSeconds: trimmedRecording.duration) {
            let pcm16 = WAV.encodePCM16(trimmedRecording.samples[...])
            if let m4a = AudioCompressor.compressPCM16ToM4A(pcm16: pcm16) {
                try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
                let m4aURL = scratch.appendingPathComponent("\(UUID().uuidString).m4a")
                try m4a.write(to: m4aURL, options: .atomic)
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
            preset: preset.isEmpty ? nil : preset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: input.language,
            languageHints: input.languageHints,
            prompt: input.prompt,
            terms: input.terms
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
        let res = try await core.streamStart(StreamStartRequest(
            preset: preset.isEmpty ? nil : preset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: language,
            languageHints: languageHints,
            prompt: prompt,
            terms: terms,
            enableSpeakerDiarization: enableSpeakerDiarization ? true : nil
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
