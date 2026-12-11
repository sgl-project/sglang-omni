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

public enum SpeechError: Error, Equatable {
    case notAuthorized
    case unavailable(String)
    case notOffline(String)
    case noSpeech
}

/// Apple's speech recognition. With requireOffline it runs on the device
/// only, and refuses a language the device cannot recognise offline,
/// rather than sending the audio to Apple.
public struct AppleSpeechEngine: SpeechEngine {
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
        try Task.checkCancellation()
        let url = try input.recording.write(to: scratch)
        defer { try? FileManager.default.removeItem(at: url) }
        let request = SFSpeechURLRecognitionRequest(url: url)
        request.requiresOnDeviceRecognition = requireOffline
        request.shouldReportPartialResults = false
        request.addsPunctuation = true
        request.contextualStrings = Array(input.terms.map(\.term).prefix(100))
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
}

/// A remote speech service, through the Go core (internal/providers.NewASR:
/// OpenAI-compatible uploads and WebSocket streams such as Aliyun Qwen3-ASR).
public struct RemoteSpeechEngine: SpeechEngine {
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
            prompt: nil,
            terms: input.terms
        ))
        let text = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw SpeechError.noSpeech
        }
        return text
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
