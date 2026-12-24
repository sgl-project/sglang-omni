import Foundation
import Speech

/// What a speech engine is asked.
public struct SpeechInput: Sendable {
    public var recording: Recording
    /// The language spoken (a lang code), nil to let the engine detect it.
    public var language: String?
    /// The dictionary's terms, as hints.
    public var terms: [Term]

    public init(recording: Recording, language: String?, terms: [Term]) {
        self.recording = recording
        self.language = language
        self.terms = terms
    }
}

/// Recognises a recording.
public protocol SpeechEngine: Sendable {
    func transcribe(_ input: SpeechInput) async throws -> String
}

/// An active live speech recognition stream fed 16 kHz mono Float PCM chunks
/// while the user speaks, eliminating upload/decode wait after Stop.
public protocol StreamingSpeechSession: Sendable {
    var latestPartial: String { get }
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void)
    func append(_ samples: ArraySlice<Float>) async throws
    func finish() async throws -> String
    func cancel() async
}

public extension StreamingSpeechSession {
    var latestPartial: String { "" }
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {}
}

/// A speech engine that optionally supports live streaming while recording.
/// Returning `nil` from `startStreaming` falls back seamlessly to batch `transcribe(_:)`.
public protocol StreamingSpeechEngine: SpeechEngine {
    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)?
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

    /// Maximum duration (seconds) passed to a single server-backed `SFSpeechURLRecognitionRequest`.
    /// Apple documents a ~60 s limit for server speech requests (`requiresOnDeviceRecognition == false`);
    /// on-device recognition runs uncut to preserve word boundaries and punctuation.
    static let maxChunkSeconds: Double = 45
    /// Search window (seconds) before the chunk limit to look for a low-energy pause.
    static let silenceSearchSeconds: Double = 6

    static func chunks(for recording: Recording, requireOffline: Bool) -> [Recording] {
        requireOffline ? [recording] : splitChunks(recording)
    }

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
        let chunks = Self.chunks(for: input.recording, requireOffline: requireOffline)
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
        guard parts.count > 1 else { return parts.first ?? "" }
        let isCJK = language?.hasPrefix("zh") == true || language == "ja" || language == "yue"
        if isCJK {
            return parts.joined()
        }
        return parts.joined(separator: " ")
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

    /// Starts a live `SFSpeechAudioBufferRecognitionRequest` session so Apple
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
        // Only roll over at 45 s when server recognition is allowed; on-device stays uncut.
        let rollover = requireOffline ? Int.max : Int(Self.maxChunkSeconds * Double(Recording.sampleRate))
        return LiveAppleSpeechSession(
            recognizer: recognizer,
            requireOffline: requireOffline,
            language: language,
            terms: terms,
            maxSegmentSamples: rollover
        )
    }
}

/// Streams 16 kHz mono Float samples into `SFSpeechAudioBufferRecognitionRequest`.
private final class LiveAppleSpeechSession: StreamingSpeechSession, @unchecked Sendable {
    private let recognizer: SFSpeechRecognizer
    private let requireOffline: Bool
    private let language: String?
    private let contextualStrings: [String]
    private let maxSegmentSamples: Int
    private let format: AVAudioFormat

    private let lock = NSLock()
    private var completedParts: [String] = []
    private var currentRequest: SFSpeechAudioBufferRecognitionRequest?
    private var currentTask: SFSpeechRecognitionTask?
    private var currentPartial = ""
    private var currentFinal: String?
    private var currentError: Error?
    private var currentDone = false
    private var waiters: [CheckedContinuation<String, Error>] = []
    private var samplesInSegment = 0
    private var cancelled = false
    private var onPartial: (@Sendable (String) -> Void)?

    var latestPartial: String {
        lock.withLock {
            var combined = completedParts
            let trimmed = currentPartial.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                combined.append(trimmed)
            }
            return AppleSpeechEngine.joinTranscriptParts(combined, language: language)
        }
    }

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
                let piece = try await finishCurrentSegment(timeout: .seconds(6))
                if !piece.isEmpty {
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
        let (req, task, pending): (SFSpeechAudioBufferRecognitionRequest?, SFSpeechRecognitionTask?, [CheckedContinuation<String, Error>]) = lock.withLock {
            cancelled = true
            let r = currentRequest
            let t = currentTask
            let w = waiters
            currentRequest = nil
            currentTask = nil
            waiters = []
            currentDone = true
            return (r, t, w)
        }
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
        currentPartial = ""
        currentFinal = nil
        currentError = nil
        currentDone = false
        samplesInSegment = 0

        let task = recognizer.recognitionTask(with: request) { [weak self] result, error in
            self?.handleCallback(result: result, error: error)
        }
        currentTask = task
    }

    private func handleCallback(result: SFSpeechRecognitionResult?, error: Error?) {
        let pending: [CheckedContinuation<String, Error>]
        let outcome: Result<String, Error>?
        var partialSnapshot: String?
        var partialCallback: (@Sendable (String) -> Void)?
        lock.lock()
        if let result {
            let text = result.bestTranscription.formattedString.trimmingCharacters(in: .whitespacesAndNewlines)
            let changed = !text.isEmpty && text != currentPartial
            if !text.isEmpty {
                currentPartial = text
            }
            if changed, let cb = onPartial {
                var combined = completedParts
                combined.append(text)
                partialSnapshot = AppleSpeechEngine.joinTranscriptParts(combined, language: language)
                partialCallback = cb
            }
            if result.isFinal {
                currentFinal = text
                currentDone = true
                pending = waiters
                waiters = []
                outcome = text.isEmpty ? .failure(SpeechError.noSpeech) : .success(text)
            } else {
                pending = []
                outcome = nil
            }
        } else if let error {
            currentDone = true
            pending = waiters
            waiters = []
            // Propagate errors instead of returning partial text as success so
            // VoiceSession falls back to batch transcription on the full saved audio.
            let nsError = error as NSError
            let noSpeech = nsError.domain == "kAFAssistantErrorDomain" && [203, 1110].contains(nsError.code)
            let mapped: Error = noSpeech ? SpeechError.noSpeech : error
            currentError = mapped
            outcome = .failure(mapped)
        } else {
            currentDone = true
            pending = waiters
            waiters = []
            currentError = SpeechError.noSpeech
            outcome = .failure(SpeechError.noSpeech)
        }
        lock.unlock()

        if let partialSnapshot, let partialCallback {
            partialCallback(partialSnapshot)
        }
        if let outcome {
            for waiter in pending {
                waiter.resume(with: outcome)
            }
        }
    }

    private func finishCurrentSegment(timeout: Duration) async throws -> String {
        let (req, hasSamples): (SFSpeechAudioBufferRecognitionRequest?, Bool) = lock.withLock {
            (currentRequest, samplesInSegment > 0)
        }
        req?.endAudio()
        guard hasSamples else {
            return ""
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
        let localeID = recognizer.locale.identifier
        let (task, pending, outcome): (SFSpeechRecognitionTask?, [CheckedContinuation<String, Error>], Result<String, Error>) = lock.withLock {
            let t = currentTask
            let w = waiters
            waiters = []
            currentDone = true
            // Return an error on timeout instead of accepting a truncated partial,
            // so VoiceSession transcribes the full saved recording via batch fallback.
            let timeoutError = SpeechError.unavailable(localeID)
            currentError = timeoutError
            return (t, w, .failure(timeoutError))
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
    public var otherLanguages: [String]?
    public var scratch: URL

    public init(core: CoreService, preset: String = "openai", endpoint: String, model: String, key: String?,
                appID: String = "", otherLanguages: [String]? = nil, scratch: URL = FileManager.default.temporaryDirectory) {
        self.core = core
        self.preset = preset
        self.endpoint = endpoint
        self.model = model
        self.key = key
        self.appID = appID
        self.otherLanguages = otherLanguages
        self.scratch = scratch
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        let url = try input.recording.write(to: scratch)
        defer { try? FileManager.default.removeItem(at: url) }
        let result = try await core.transcribe(SpeechRequest(
            path: url.path,
            preset: preset.isEmpty ? nil : preset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: input.language,
            otherLanguages: otherLanguages,
            prompt: nil,
            terms: input.terms
        ))
        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw SpeechError.noSpeech
        }
        return text
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        let res = try await core.streamStart(StreamStartRequest(
            preset: preset.isEmpty ? nil : preset,
            endpoint: endpoint.isEmpty ? nil : endpoint,
            model: model.isEmpty ? nil : model,
            key: key,
            appID: appID.isEmpty ? nil : appID,
            language: language,
            otherLanguages: otherLanguages,
            prompt: nil,
            terms: terms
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
    private var lastPartial = ""

    init(core: CoreService, streamID: String) {
        self.core = core
        self.streamID = streamID
    }

    var latestPartial: String {
        lock.withLock { lastPartial }
    }

    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) {
        lock.withLock { self.onPartial = onPartial }
    }

    func append(_ samples: ArraySlice<Float>) async throws {
        guard !samples.isEmpty else { return }
        let pcm = WAV.encodePCM16(samples)
        let res = try await core.streamPush(StreamPushRequest(
            streamID: streamID,
            pcmBase64: pcm.base64EncodedString()
        ))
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
