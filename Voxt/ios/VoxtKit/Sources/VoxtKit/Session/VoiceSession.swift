import Combine
import Foundation
#if os(iOS) && canImport(CallKit)
import CallKit
#endif

/// Why a session ended without a result.
public enum SessionProblem: Codable, Equatable, Sendable {
    case microphoneDenied
    case microphoneBusy
    /// APP-04: another app holds the microphone (a call, a recording app); the system refused to share it.
    case microphoneInUse
    /// AU2: the microphone did not start (a format or engine error); a tap tries again. The system's error goes to diagnostics only.
    case microphoneUnavailable
    /// AU2: the microphone can only open again with Voxt on screen (a keyboard retry failed in the background).
    case microphoneNeedsApp
    case speechNotAuthorized
    case noSpeech
    /// The device cannot recognise this language offline (its locale).
    case notOffline(String)
    case speech(String)
    case languageModel(String)
    /// The language model's settings to check (the core's message).
    case config(String)
    /// What the language model's setup lacks (CoreError.field).
    case missing(String)
    /// The speech service's settings to check.
    case speechConfig(String)
    case notTranslated
    case truncated
    case emptyAnswer
    case noSource
    case other(String)
    /// The local models cannot load, and what to do about it (the raw reason is in the trace).
    case localModels(PackageProblem)
    /// H4: a warning beside a local result: why it is not the full clean-up.
    case cleanupSkipped(CleanupSkip)
}

/// A session's state, as the voice screen shows it.
public enum SessionState: Equatable, Sendable {
    case idle
    case starting
    case recording
    case recognizing
    case composing
    case done
    case failed(SessionProblem)
}

/// What a session needs from the app: the core, the microphone, the
/// speech engine the settings choose, the keys and the history.
public struct SessionEnvironment: Sendable {
    public var core: CoreService
    public var recorder: AudioRecorder
    public var keys: KeyStore
    public var history: HistoryStore
    public var speech: @Sendable (AppSettings, KeyStore) -> SpeechEngine
    public var microphoneAllowed: @Sendable () async -> Bool
    /// The shortest recording that is speech.
    public var minimumSeconds: Double = 0.3
    /// Where takes are kept until their text is delivered; nil keeps nothing.
    public var takes: TakeStore?
    /// How often a recording is appended to its take: at most this much is lost when the app is killed.
    public var flushInterval: Duration = .seconds(2)
    /// Streams audio to the ASR engine while speaking when the engine supports live streaming.
    public var enableLiveStreaming: Bool = true
    /// How often live PCM chunks are forwarded to the active streaming ASR session.
    public var streamInterval: Duration = .milliseconds(200)
    /// Off by default. When the stop comes before the live stream is set up, wait for that stream and give it the whole
    /// recording, instead of recognising the whole recording on the other path (which can give different text, M2).
    public var waitForLiveStream: Bool = false

    public init(core: CoreService, recorder: AudioRecorder, keys: KeyStore, history: HistoryStore,
                speech: @escaping @Sendable (AppSettings, KeyStore) -> SpeechEngine,
                microphoneAllowed: @escaping @Sendable () async -> Bool) {
        self.core = core
        self.recorder = recorder
        self.keys = keys
        self.history = history
        self.speech = speech
        self.microphoneAllowed = microphoneAllowed
    }

    /// The engine the settings choose: Apple's on the device, or the
    /// remote service with its key.
    public static func speechEngine(core: CoreService, scratch: URL) -> @Sendable (AppSettings, KeyStore) -> SpeechEngine {
        { settings, keys in
            switch settings.speech.engine {
            case .onDevice:
                return AppleSpeechEngine(requireOffline: settings.speech.requireOffline, scratch: scratch)
            case .local:
                return LocalEngines.speech(settings.speech)
            case .remote:
                return RemoteSpeechEngine(core: core, preset: settings.speech.preset, endpoint: settings.speech.endpoint,
                                          model: settings.speech.model, key: keys.key(KeyAccount.speech(settings.speech.preset)),
                                          appID: settings.speech.appID, scratch: scratch)
            }
        }
    }
}

/// One voice session at a time, the iOS counterpart of internal/session:
/// record → recognise → the feature's language-model step (the Go core)
/// → the result, kept in the history. A Rewrite answer can be followed
/// up: the next instruction carries the turns before it.
@MainActor
public final class VoiceSession: ObservableObject {
    @Published public private(set) var state = SessionState.idle
    /// The take kept for the last failure or cancel, if it was written.
    @Published public private(set) var kept: UUID?
    @Published public private(set) var level: Float = 0
    @Published public private(set) var liveTranscript = ""
    @Published public private(set) var speech = ""
    @Published public private(set) var result = ""
    @Published public private(set) var title = ""
    @Published public private(set) var warning = ""
    @Published public private(set) var warningField = ""
    /// MEAS-05: the last result's local outcome (source and clean-up times); nil off the local path.
    public private(set) var local: LocalOutcome?
    @Published public private(set) var turns: [CoreTurn] = []
    @Published public var feature: Feature
    /// The text Translate or Rewrite works on when it is typed or pasted.
    @Published public var source = ""

    /// The settings a session starts with (read when it starts its steps).
    public var settings: () -> AppSettings
    /// Optional peer check when two sessions share one microphone.
    public var microphoneBusy: (@MainActor () -> Bool)?
    /// Called on the main actor after a new entry is written to the history store.
    public var onHistoryChange: (() -> Void)?
    private let env: SessionEnvironment
    private var work: Task<Void, Never>?
    private var take: UUID?
    private var newTake = false
    private var written = 0
    private var takeWritten = false
    private var flushing: Task<Void, Never>?
    private var warmupTask: Task<Void, Never>?
    private var streamTask: Task<Void, Never>?
    private var liveStream: (any StreamingSpeechSession)?
    private var liveStreamFailed = false
    private var streamSent = 0
    private var streamReady: Task<(any StreamingSpeechSession)?, Error>?
    private var streamHandedOff = false  // a stop took the stream still being set up: the stream task must not cancel it
    private var started = Date()
    /// Set from a tap on record until the recording runs: the microphone's
    /// prompt and opening the audio take a while.
    private var starting: UUID?
    /// stop() came while starting: the recording stops as soon as it runs.
    private var stopRequested = false
    /// The start attempt that currently owns (or is opening) the shared recorder.
    private var recorderOwner: UUID?

    public init(environment: SessionEnvironment, feature: Feature = .transcribe, settings: @escaping () -> AppSettings) {
        env = environment
        self.feature = feature
        self.settings = settings
    }

    public var isBusy: Bool {
        switch state {
        case .starting, .recording, .recognizing, .composing: return true
        default: return false
        }
    }

    public var isUsingMicrophone: Bool {
        state == .starting || state == .recording || recorderOwner != nil
    }

    /// Starts recording, after the microphone permission.
    public func start() async {
        guard !isBusy, starting == nil else { return }
        kept = nil
        if microphoneBusy?() == true {
            state = .failed(.microphoneBusy)
            return
        }
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        reset(keepTurns: feature == .rewrite)
        state = .starting
        guard await env.microphoneAllowed() else {
            if starting == attempt {
                state = .failed(.microphoneDenied)
            }
            return
        }
        guard starting == attempt else { return }
        recorderOwner = attempt
        do {
            try await env.recorder.start(onLevel: { [weak self] value in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    self.level = value
                }
            }, onInterrupted: { [weak self] in
                Task { @MainActor in
                    guard let self, self.state == .starting || self.state == .recording else { return }
                    self.stop()
                }
            })
            guard starting == attempt else {
                // Release the recorder unless a newer attempt is already actively recording.
                if recorderOwner == attempt {
                    recorderOwner = nil
                }
                if state != .recording {
                    env.recorder.cancel()
                }
                return
            }
            started = Date()
            if let takes = env.takes {
                take = try? takes.begin(feature: feature, source: takeSource, turns: turns).id
                newTake = take != nil
                written = 0
                takeWritten = take != nil
            }
            state = .recording
            if takeWritten {
                let interval = env.flushInterval
                flushing = Task { [weak self] in
                    while !Task.isCancelled {
                        try? await Task.sleep(for: interval)
                        guard let self, !Task.isCancelled, self.state == .recording, self.takeWritten else { return }
                        self.append(self.env.recorder.samples(from: self.written)[...])
                    }
                }
            }
            startWarmupAndLiveStream(settings: settings())
            if stopRequested {
                stopRequested = false
                stop()
            }
        } catch {
            if recorderOwner == attempt {
                recorderOwner = nil
            }
            guard starting == attempt else { return }
            switch error as? RecorderError {
            case .microphoneDenied:
                state = .failed(.microphoneDenied)
            case .busy:
                state = .failed(.microphoneBusy)
            default:
                state = .failed(Self.microphoneTaken(error) ? .microphoneInUse : .microphoneUnavailable)
            }
        }
    }

    /// APP-04: the audio session refused because another app has the microphone: insufficient priority ('!pri',
    /// 561017449) or cannot interrupt others ('!int', 560557684). H3: or any failure, or a loss with no error, while a
    /// phone or VoIP call is in progress: the system then often reports a generic engine error instead.
    nonisolated static func microphoneTaken(_ error: Error?, inCall: Bool = callInProgress()) -> Bool {
        guard let e = error.map({ $0 as NSError }) else { return inCall }
        return inCall || e.domain == NSOSStatusErrorDomain && [561_017_449, 560_557_684].contains(e.code)
    }

    nonisolated static func callInProgress() -> Bool {
        #if os(iOS) && canImport(CallKit)
        CXCallObserver().calls.contains { !$0.hasEnded }
        #else
        false
        #endif
    }

    /// Stops recording and runs the rest of the session; while the
    /// recording is still starting, as soon as it runs.
    public func stop() {
        if state == .starting {
            stopRequested = true
            return
        }
        guard state == .recording else { return }
        recorderOwner = nil
        let recording = env.recorder.stop()
        flushing?.cancel()
        streamTask?.cancel()
        streamTask = nil
        let activeLiveStream = liveStream
        let sentCount = streamSent
        let streamBroken = liveStreamFailed
        let salvagedPartial = liveTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
        let pendingStream = env.waitForLiveStream && activeLiveStream == nil && !streamBroken ? streamReady : nil
        streamHandedOff = pendingStream != nil
        streamReady = nil
        liveStream = nil
        liveStreamFailed = false
        streamSent = 0
        liveTranscript = ""
        if take != nil, written < recording.samples.count { append(recording.samples[written...]) }
        level = 0
        guard recording.duration >= env.minimumSeconds else {
            if let activeLiveStream {
                Task { await activeLiveStream.cancel() }
            }
            if let pendingStream { Task { await (try? pendingStream.value)??.cancel() } }
            if let take { discard(take) }
            take = nil
            state = .failed(.noSpeech)
            return
        }
        if let take, takeWritten {
            try? env.takes?.mark(take, .recording, feature: feature, source: takeSource, turns: turns)
        }
        recognize(
            recording,
            liveStream: streamBroken ? nil : activeLiveStream,
            pendingStream: pendingStream,
            streamSent: sentCount,
            salvagedPartial: salvagedPartial
        )
    }

    private func recognize(
        _ recording: Recording,
        liveStream: (any StreamingSpeechSession)? = nil,
        pendingStream: Task<(any StreamingSpeechSession)?, Error>? = nil,
        streamSent: Int = 0,
        salvagedPartial: String = ""
    ) {
        let snapshot = settings()
        state = .recognizing
        final class Box: @unchecked Sendable {
            var recording: Recording?
            init(_ recording: Recording) { self.recording = recording }
        }
        let box = Box(recording)
        work = Task { [weak self] in
            guard let self, let audio = box.recording else { return }
            box.recording = nil
            let text: String?
            var liveStream = liveStream
            if liveStream == nil, let pendingStream, let ready = try? await pendingStream.value {
                liveStream = ready  // nothing was appended to it yet: streamSent is 0, finish appends the whole recording
            }
            if let liveStream {
                if let streamed = await self.finishLiveStream(liveStream, audio: audio, sent: streamSent) {
                    text = streamed
                } else if !Task.isCancelled {
                    // Seamless fallback to full saved recording so trailing audio is never
                    // silently truncated; salvage partial text only if batch also fails.
                    let fallbackSalvage = [liveStream.latestPartial, salvagedPartial]
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        .first { !$0.isEmpty } ?? ""
                    text = await self.transcribe(recording: audio, settings: snapshot, salvageOnFailure: fallbackSalvage)
                } else {
                    text = nil
                }
            } else {
                text = await self.transcribe(recording: audio, settings: snapshot, salvageOnFailure: salvagedPartial)
            }
            guard let text, !Task.isCancelled else { return }
            self.speech = text
            self.state = .composing
            await self.compose(speech: text, settings: snapshot)
        }
    }

    /// Translates the typed text, without speech.
    public func translateTyped() {
        guard !isBusy else { return }
        kept = nil
        let text = source.trimmingCharacters(in: .whitespacesAndNewlines)
        reset(keepTurns: false)
        guard !text.isEmpty else {
            state = .failed(.noSource)
            return
        }
        let snapshot = settings()
        started = Date()
        state = .composing
        work = Task { [weak self] in
            await self?.compose(speech: "", settings: snapshot)
        }
    }

    /// Ends the session and keeps any undelivered recording.
    public func cancel() {
        starting = nil
        stopRequested = false
        flushing?.cancel()
        warmupTask?.cancel()
        warmupTask = nil
        streamTask?.cancel()
        streamTask = nil
        streamReady = nil
        streamHandedOff = false
        liveTranscript = ""
        if let active = liveStream {
            liveStream = nil
            Task { await active.cancel() }
        }
        liveStreamFailed = false
        streamSent = 0
        if state == .recording {
            recorderOwner = nil
            if take != nil {
                let recording = env.recorder.stop()
                if written < recording.samples.count { append(recording.samples[written...]) }
            } else {
                env.recorder.cancel()
            }
        }
        work?.cancel()
        work = nil
        level = 0
        keepTake(.cancelled)
        state = .idle
    }

    /// Runs a kept take without opening the microphone.
    public func retry(_ id: UUID) async {
        guard !isBusy, let takes = env.takes, takes.claim(id) else { return }
        defer { takes.release(id) }
        let attempt = UUID()
        starting = attempt
        defer {
            if starting == attempt {
                starting = nil
            }
        }
        newTake = false
        kept = nil
        state = .recognizing
        // A long take is tens of megabytes of audio: read it off the main
        // actor so a retry does not freeze the interface while it loads.
        let loaded: (take: Take, recording: Recording)? = await Task.detached(priority: .userInitiated) {
            guard let saved = takes.takes().first(where: { $0.id == id }),
                  let recording = try? takes.recording(id) else { return nil }
            return (take: saved, recording: recording)
        }.value
        // Cancelled while loading PCM from disk.
        guard starting == attempt, state == .recognizing else { return }
        guard let saved = loaded else {
            state = .failed(.noSpeech)
            return
        }
        reset(keepTurns: false)
        take = id
        takeWritten = true
        written = saved.recording.samples.count
        feature = saved.take.feature
        source = saved.take.source
        turns = saved.take.turns
        started = Date().addingTimeInterval(-saved.recording.duration)
        recognize(saved.recording)
        await work?.value
    }

    /// Deletes a kept take.
    @discardableResult
    public func discard(_ id: UUID) -> Bool {
        guard env.takes?.delete(id) == true else { return false }
        forget(id)
        return true
    }

    /// Stops offering a take handled elsewhere (History), without deleting it.
    public func forget(_ id: UUID) {
        if kept == id { kept = nil }
    }

    private var takeSource: String {
        feature == .transcribe ? "" : source.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func append(_ samples: ArraySlice<Float>) {
        guard let take, let takes = env.takes, takeWritten, !samples.isEmpty else { return }
        do {
            try takes.append(samples, to: take)
            written += samples.count
        } catch {
            takeWritten = false
        }
    }

    private func keepTake(_ status: Take.Status, problem: SessionProblem? = nil) {
        kept = nil
        guard let id = take, let takes = env.takes else { return }
        take = nil
        guard takeWritten, Double(written) / Double(Recording.sampleRate) >= env.minimumSeconds else {
            if newTake { takes.delete(id) }
            return
        }
        if (try? takes.mark(id, status, feature: feature, source: takeSource, turns: turns, problem: problem)) != nil {
            kept = id
        }
    }

    /// Forgets a Rewrite conversation.
    public func clearConversation() {
        turns = []
        if !isBusy {
            reset(keepTurns: false)
        }
    }

    /// Why the result was kept as recognised (the language model's step
    /// was skipped), nil when it was not.
    public var warningProblem: SessionProblem? {
        if let skip = local?.skip { return .cleanupSkipped(skip) }  // the core's warning is raw ("piece 1 of 1 …")
        if !warningField.isEmpty {
            return .missing(warningField)
        }
        return warning.isEmpty ? nil : .other(warning)
    }

    private func reset(keepTurns: Bool) {
        stopRequested = false
        liveTranscript = ""
        speech = ""
        result = ""
        title = ""
        warning = ""
        warningField = ""
        local = nil
        if !keepTurns {
            turns = []
        }
        state = .idle
    }

    private func speechLanguage(for settings: AppSettings) -> String? {
        if settings.speech.engine == .onDevice {
            return settings.general.mainLanguage.isEmpty ? nil : settings.general.mainLanguage
        }
        return feature == .rewrite || settings.general.otherLanguages.isEmpty ? settings.mainLanguage() : nil
    }

    private func startWarmupAndLiveStream(settings snapshot: AppSettings) {
        warmupTask?.cancel()
        let provider = snapshot.languageModel.provider(keys: env.keys)
        let core = env.core
        warmupTask = Task {
            _ = try? await core.warmup(WarmupRequest(provider: provider))
        }

        streamTask?.cancel()
        liveTranscript = ""
        liveStream = nil
        liveStreamFailed = false
        streamSent = 0
        guard env.enableLiveStreaming,
              let streamingEngine = env.speech(snapshot, env.keys) as? StreamingSpeechEngine else {
            return
        }
        let lang = speechLanguage(for: snapshot)
        let terms = snapshot.activeTerms
        let interval = env.streamInterval
        let ready = Task { try await streamingEngine.startStreaming(language: lang, terms: terms) }
        streamReady = ready
        streamHandedOff = false
        streamTask = Task { [weak self] in
            guard let self else { return }
            do {
                guard let session = try await ready.value else {
                    return
                }
                guard !Task.isCancelled, self.state == .recording else {
                    if !self.streamHandedOff { await session.cancel() }
                    return
                }
                session.setPartialHandler { [weak self] partial in
                    Task { @MainActor in
                        guard let self, self.state == .recording else { return }
                        let trimmed = partial.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !trimmed.isEmpty && self.liveTranscript != trimmed {
                            self.liveTranscript = trimmed
                        }
                    }
                }
                self.liveStream = session
                while !Task.isCancelled, self.state == .recording {
                    // drain: a recorder that hands out less than one interval per read must not fall behind
                    var next = self.env.recorder.samples(from: self.streamSent)
                    while !next.isEmpty {
                        self.streamSent += next.count
                        do {
                            try await session.append(next[...])
                        } catch {
                            self.liveStreamFailed = true
                            await session.cancel()
                            self.liveStream = nil
                            return
                        }
                        next = self.env.recorder.samples(from: self.streamSent)
                    }
                    try? await Task.sleep(for: interval)
                }
            } catch {
                self.liveStreamFailed = true
            }
        }
    }

    private func finishLiveStream(
        _ stream: any StreamingSpeechSession,
        audio: Recording,
        sent: Int
    ) async -> String? {
        do {
            if sent < audio.samples.count {
                try await stream.append(audio.samples[sent...])
            }
            let text = try await stream.finish().trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? nil : text
        } catch {
            await stream.cancel()
            return nil
        }
    }

    private func transcribe(recording: Recording, settings: AppSettings, salvageOnFailure: String = "") async -> String? {
        let language = speechLanguage(for: settings)
        let engine = env.speech(settings, env.keys)
        let prepared = await cleanForSpeech(recording)
        do {
            return try await engine.transcribe(SpeechInput(recording: prepared, language: language, terms: settings.activeTerms))
        } catch {
            if !Task.isCancelled, !salvageOnFailure.isEmpty {
                return salvageOnFailure
            }
            finish(problem: Self.problem(speech: error))
            return nil
        }
    }

    /// Applies the shared Go `dsp.ProcessFile` front-end (high-pass + speech leveling + limiter)
    /// before ASR without altering the raw archived take on disk.
    private func cleanForSpeech(_ recording: Recording) async -> Recording {
        guard !recording.samples.isEmpty else { return recording }
        let pcm = WAV.encodePCM16(recording.samples[...])
        do {
            let res = try await env.core.cleanAudio(AudioCleanRequest(
                pcmBase64: pcm.base64EncodedString(),
                sampleRate: Recording.sampleRate
            ))
            guard let outData = Data(base64Encoded: res.pcmBase64), !outData.isEmpty else {
                return recording
            }
            let samples = WAV.decodePCM16(outData)
            return samples.isEmpty ? recording : Recording(samples: samples)
        } catch {
            return recording
        }
    }

    private func compose(speech text: String, settings: AppSettings) async {
        let request = Self.request(feature: feature, speech: text, source: source, turns: turns, settings: settings, keys: env.keys)
        do {
            let answer = try await LocalSwitchCore.$speech.withValue(settings.speech) { try await env.core.process(request) }
            guard !Task.isCancelled else { return }
            result = answer.text
            title = answer.title ?? ""
            warning = answer.degraded == true ? (answer.warning ?? "") : ""
            warningField = answer.degraded == true ? (answer.warningField ?? "") : ""
            local = answer.local
            keep(speech: text, request: request)
            if let take {
                discard(take)
                self.take = nil
            }
            if feature == .rewrite {
                turns.append(CoreTurn(instruction: text, source: request.text.isEmpty ? nil : request.text, title: answer.title, answer: answer.text))
                source = ""
            }
            state = .done
        } catch {
            finish(problem: Self.problem(core: error))
        }
    }

    /// Ends in problem, unless the session was cancelled meanwhile.
    private func finish(problem: SessionProblem) {
        guard !Task.isCancelled else { return }
        keepTake(.failed, problem: problem)
        state = .failed(problem)
    }

    /// Records a delivered answer in the history.
    private func keep(speech text: String, request: ProcessRequest) {
        let entry = HistoryEntry(feature: feature, speech: text, source: feature == .transcribe ? "" : (request.typed == true || feature == .rewrite ? request.text : ""),
                                 result: result, title: title, warning: warning, cleanupSkip: local?.skip, seconds: Date().timeIntervalSince(started))
        do {
            try env.history.add(entry)
            onHistoryChange?()
        } catch {
            // The answer is on screen, so it counts as delivered: a retry
            // would type it twice. Only the history entry is lost.
        }
    }

    /// The core's request for a feature's step.
    nonisolated static func request(feature: Feature, speech: String, source: String, turns: [CoreTurn],
                                    settings: AppSettings, keys: KeyStore) -> ProcessRequest {
        let provider = settings.languageModel.provider(keys: keys)
        var request = ProcessRequest(task: feature.rawValue, text: speech, mainLanguage: settings.mainLanguage(),
                                     otherLanguages: settings.general.otherLanguages, feature: CoreFeature(cleanup: true),
                                     notes: settings.activeNotes, terms: settings.activeTerms, provider: provider)
        let typed = source.trimmingCharacters(in: .whitespacesAndNewlines)
        switch feature {
        case .transcribe:
            let f = settings.transcribe
            request.feature = CoreFeature(cleanup: f.cleanup, structure: f.structure, prompt: f.prompt)
            request.snippets = settings.snippets
            if settings.speech.engine == .local, settings.speech.localStopBeforeCJK { request.stopBeforeCJK = true }
            if settings.speech.engine == .local, settings.speech.localFixedTemplate { request.fixedTemplate = true }
            if settings.speech.engine == .local, settings.speech.localPartLanguage { request.partLanguage = true }
        case .translate:
            let f = settings.translate
            request.feature = CoreFeature(cleanup: f.cleanup, prompt: f.prompt)
            request.targetLanguage = f.targetLanguage
            if speech.isEmpty {
                (request.text, request.typed) = (typed, true)
            }
        case .rewrite:
            let f = settings.rewrite
            request.feature = CoreFeature(cleanup: f.cleanup, prompt: f.prompt)
            (request.instruction, request.text) = (speech, typed)
            request.previous = turns.isEmpty ? nil : turns
        }
        return request
    }

    nonisolated static func problem(speech error: Error) -> SessionProblem {
        switch error {
        case SpeechError.notAuthorized: return .speechNotAuthorized
        case SpeechError.noSpeech: return .noSpeech
        case SpeechError.notOffline(let locale): return .notOffline(locale)
        case SpeechError.unavailable(let locale): return .speech(locale)
        case let e as CoreError where e.code == CoreError.config: return .speechConfig(e.message)
        case let e as CoreError: return .speech(e.message)
        case LocalEngineError.unavailable(let why): return .localModels(PackageProblem(why))
        default: return .speech(error.localizedDescription)
        }
    }

    nonisolated static func problem(core error: Error) -> SessionProblem {
        if case LocalEngineError.unavailable(let why) = error { return .localModels(PackageProblem(why)) }
        guard let e = error as? CoreError else {
            return .other(error.localizedDescription)
        }
        switch e.code {
        case CoreError.config: return e.field.map(SessionProblem.missing) ?? .config(e.message)
        case CoreError.untranslated: return .notTranslated
        case CoreError.truncated: return .truncated
        case CoreError.empty: return .emptyAnswer
        case CoreError.noText: return .noSpeech
        case CoreError.languageModel: return .languageModel(e.message)
        default: return .other(e.message)
        }
    }
}
