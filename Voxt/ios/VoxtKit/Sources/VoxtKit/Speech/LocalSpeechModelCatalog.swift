import Foundation

/// Identifies a specific on-device speech recognition model when `speech.engine == .onDevice`.
/// New ANE models (e.g. Qwen3-ASR 0.6B, Whisper ANE, SenseVoice ANE) simply add a case here
/// and one descriptor in `LocalSpeechModelCatalog.allModels`.
public enum LocalSpeechModelID: String, Codable, Equatable, Hashable, CaseIterable, Identifiable, Sendable {
    /// iOS built-in Apple Speech recognition (no download required).
    case appleSpeech = "apple_speech"
    /// Experimental Apache-2.0 Qwen3-ASR-1.7B running on Apple Neural Engine (Core AI + Core ML).
    case qwen3ASR17BANE = "qwen3_asr_1_7b_ane"

    public var id: String { rawValue }

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = LocalSpeechModelID(rawValue: raw) ?? .appleSpeech
    }
}

/// Static capability & display metadata for a local (on-device) speech model.
public struct LocalSpeechModelDescriptor: Equatable, Identifiable, Sendable {
    public let id: LocalSpeechModelID
    public let isSystemBuiltIn: Bool
    public let requiresCoreAI: Bool
    public let downloadSizeGB: Double?
    public let contextCapability: SpeechContextCapability

    public init(
        id: LocalSpeechModelID,
        isSystemBuiltIn: Bool,
        requiresCoreAI: Bool,
        downloadSizeGB: Double?,
        contextCapability: SpeechContextCapability
    ) {
        self.id = id
        self.isSystemBuiltIn = isSystemBuiltIn
        self.requiresCoreAI = requiresCoreAI
        self.downloadSizeGB = downloadSizeGB
        self.contextCapability = contextCapability
    }
}

/// Central registry of all on-device speech models supported by Voxt iOS.
public enum LocalSpeechModelCatalog {
    public static let allModels: [LocalSpeechModelDescriptor] = [
        LocalSpeechModelDescriptor(
            id: .appleSpeech,
            isSystemBuiltIn: true,
            requiresCoreAI: false,
            downloadSizeGB: nil,
            contextCapability: .unsupported
        ),
        LocalSpeechModelDescriptor(
            id: .qwen3ASR17BANE,
            isSystemBuiltIn: false,
            requiresCoreAI: true,
            downloadSizeGB: 2.14,
            contextCapability: .sharedCap(bytes: 360)
        ),
    ]

    public static func descriptor(for id: LocalSpeechModelID) -> LocalSpeechModelDescriptor {
        allModels.first { $0.id == id } ?? allModels[0]
    }
}

/// Thread-safe process foreground/background flag updated by `AppModel` scene-phase hooks
/// so off-MainActor callers (such as ASR engine selection) never risk a main-queue deadlock.
public final class VoxtProcessLifecycle: @unchecked Sendable {
    public static let shared = VoxtProcessLifecycle()
    private let lock = NSLock()
    private var _isBackground = false

    private init() {}

    public var isBackground: Bool {
        get { lock.withLock { _isBackground } }
        set { lock.withLock { _isBackground = newValue } }
    }
}
