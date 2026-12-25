import SwiftUI
import VoxtDesign
import VoxtKit

/// Compact monochrome model row used in `LocalANEModelsView` (no duplicate pickers, no footer walls, no status dots).
struct LocalModelRow: View {
    @Environment(\.voxtTheme) private var theme
    let title: String
    let badge: String
    let subtitle: String
    var actionTitle: String?
    var actionProminent = false
    var actionDisabled = false
    var actionMuted = false
    var progress: Double?
    var onAction: (() -> Void)?
    var onCancel: (() -> Void)?
    var statusText: String?
    var isWorking = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: VoxtSpacing.sp3) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(verbatim: title)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                        VoxtBadge(badge)
                    }
                    Text(subtitle)
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(2)
                }
                Spacer(minLength: 8)
                if let actionTitle, let onAction {
                    Button(actionTitle, action: onAction)
                        .buttonStyle(.voxt((actionProminent && !actionMuted) ? .primary : .secondary, size: .compact))
                        .opacity(actionMuted ? 0.45 : 1.0)
                        .disabled(actionDisabled)
                } else if let statusText {
                    Text(statusText)
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else if isWorking && progress == nil {
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                        if let onCancel {
                            Button(L("Cancel"), action: onCancel)
                                .font(.system(size: 12.5, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                }
            }
            if let progress {
                HStack(spacing: 10) {
                    ProgressView(value: progress)
                    if let onCancel {
                        Button(L("Cancel"), action: onCancel)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }
}

/// The local models' state in words, for settings and the keyboard.
enum LocalModelStatus {
    struct Stage: Equatable {
        var step: Int
        var text: String
        var fraction: Double?
    }

    /// What a take waits for, in words: recognition loading, or the cleanup coming back. "" when neither.
    static func waiting(_ readiness: LocalReadiness, _ speech: AppSettings.Speech, is17BLoadedInMemory: Bool = true) -> String {
        if speech.engine == .local {
            if readiness.preparingAgain { return L("Preparing the model again") }
            if readiness.asr == .loading || (speech.uses17B && readiness.asr != .ready && !is17BLoadedInMemory) {
                return L("Preparing recognition")
            }
            return speech.localCleanup && readiness.restoringCleanup ? L("Restoring the cleanup") : ""
        }
        if speech.uses17B && !is17BLoadedInMemory {
            return L("Preparing recognition")
        }
        return ""
    }

    /// Check the model files, prepare recognition, prepare the 4B cleanup, ready: the stage under way, or nil when
    /// nothing is under way and the models' rows say why.
    static func stage(_ readiness: LocalReadiness) -> Stage? {
        // taking turns, the recognition is out while the 4B loads: the step is still the 4B's
        let again = readiness.preparingAgain ? L("Preparing the model again") : nil
        if let share = readiness.cleanupLoaded { return Stage(step: 3, text: again ?? L("Preparing the cleanup"), fraction: share) }
        if let again { return Stage(step: readiness.asr == .loading ? 2 : 3, text: again) }
        switch readiness.asr {
        case .installing(let fraction): return Stage(step: 1, text: L("Checking the model files"), fraction: fraction)
        case .loading: return Stage(step: 2, text: L("Preparing recognition"))
        case .ready: break
        default: return nil
        }
        return switch readiness.cleanup {
        case .installing(let fraction): Stage(step: 3, text: L("Preparing the cleanup"), fraction: fraction)
        case .loading: Stage(step: 3, text: readiness.restoringCleanup ? L("Restoring the cleanup") : L("Preparing the cleanup"))
        case .ready: Stage(step: 4, text: L("Ready to use"))
        default: nil
        }
    }

    static func label(_ tag: LocalModelFacts.Tag) -> String {
        switch tag {
        case .fast: L("Fast")
        case .compact: L("Space-saving")
        case .mostAccurate: L("Most accurate")
        case .mostThorough: L("Most thorough")
        }
    }
    static func note(_ choice: LocalRecognitionChoice) -> String {
        (choice == .qwen3_17B ? L("Catches more of your words, for text that matters.") : L("Light and quick, for everyday dictation."))
            + "\n" + download(choice.facts)
    }
    static func note(_ choice: LocalCleanupChoice) -> String {
        (choice == .qwen3_4B ? L("Detailed cleanup that follows your corrections as you speak.") : L("Quick, light cleanup for everyday messages."))
            + "\n" + download(choice.facts)
    }
    private static func download(_ facts: LocalModelFacts) -> String { L("Download: %@", rounded(facts.downloadBytes)) }
    /// One decimal from 1 GB on: these are guides.
    static func rounded(_ n: Int64) -> String { LocalSetup.bytes(n < 1_000_000_000 ? n : (n + 50_000_000) / 100_000_000 * 100_000_000) }
    static var preparation: String { L("The first setup takes about a minute per model.") }

    static func name(_ mode: LocalMemoryMode) -> String {
        switch mode {
        case .onDemand: L("Unload after each use")
        case .turns: L("Load in turns")
        case .together: L("Keep both loaded")
        }
    }

    static func name(_ mode: LocalMemoryMode, dualModel: Bool) -> String {
        if !dualModel {
            return mode == .onDemand ? L("Unload after each use") : L("Keep warm briefly")
        }
        switch mode {
        case .onDemand: return L("Unload after each use")
        case .turns: return L("Keep speech warm (in turns)")
        case .together: return L("Keep both warm")
        }
    }

    static func detail(_ mode: LocalMemoryMode, dualModel: Bool, idleMinutesText: String, little: Bool = LocalEngines.littleMemory) -> String {
        if !dualModel {
            return mode == .onDemand
                ? L("Unloads immediately after each dictation. Frees background memory; next start warms up in about 0.4–1 s.")
                : L("Stays ready for %@, then unloads automatically when idle or in the background.", idleMinutesText)
        }
        switch mode {
        case .onDemand:
            return L("Runs speech and cleanup in order, then unloads both after each dictation. Lowest memory usage.")
        case .turns:
            return L("Keeps speech recognition ready and loads cleanup only after you finish speaking (~0.4 s swap), then releases cleanup.")
        case .together:
            return little
                ? L("Keeps both models loaded for instant cleanup. May exceed memory limits on this iPhone.")
                : L("Keeps both models loaded for instant cleanup. Unloads automatically when idle or under memory pressure.")
        }
    }

    /// The choice in the picker: keeping both stays selectable where iOS gives too little memory, and says so.
    static func choice(_ mode: LocalMemoryMode, little: Bool = LocalEngines.littleMemory) -> String {
        mode == .together && little ? L("Keep both loaded (not enough memory)") : name(mode)
    }
    static func effect(_ mode: LocalMemoryMode) -> String {
        switch mode {
        case .onDemand: L("Unloads right after each dictation to save memory; next dictation warms up briefly.")
        case .turns: L("In turns: uses less memory, but cleanup starts later.")
        case .together: L("Both loaded: cleanup starts sooner, but uses more memory and iOS may close Voxt.")
        }
    }
    /// What Voxt would choose and why; the choice stays the user's. `memory` 0: the system sets no limit.
    static func recommendation(_ mode: LocalMemoryMode = LocalEngines.recommendedMemory, memory: Int = LocalEngines.launchMemory) -> String {
        let name = name(mode)
        // turns although 5 GB are there (the 1.7B with the 4B): the amounts would argue against it
        return memory == 0 || (mode == .turns && !LocalEngines.littleMemory) ? L("Recommended: %@.", name)
            : L("Recommended: %@. iOS gives Voxt %@ of memory here; both models together need about %@.", name,
                LocalSetup.bytes(Int64(memory)), LocalSetup.bytes(Int64(LocalEngines.bothNeed)))
    }

    /// One model's state in a few words.
    static func describe(_ model: LocalReadiness.Model) -> String {
        switch model {
        case .notInstalled: L("Not installed")
        case .installing(let fraction): fraction.map { L("Installing… %@", "\(Int($0 * 100))%") } ?? L("Installing…")
        case .damaged(let why): PackageProblem(why).label
        case .unsupported: L("Not supported on this iPhone")
        case .loading: L("Preparing…")
        case .ready: L("Ready")
        case .released(.memory): L("Let go: low memory")
        case .released(.energy): L("Paused to save energy")
        case .released(.idle): L("Not loaded")
        case .failed: L("Failed to load")
        }
    }

    /// Under the 4B choice: what it does when ready, or why it cannot be chosen now.
    static func cleanupDetail(_ cleanup: LocalReadiness.Model) -> String {
        cleanup == .ready ? L("Qwen3-4B removes fillers and fixes punctuation, keeping what you said.")
                          : L("Not ready: %@", describe(cleanup))
    }

    /// What to do about the first model that is not ready, nil when there is nothing to do but wait.
    static func advice(_ readiness: LocalReadiness) -> String? {
        for model in [readiness.asr, readiness.cleanup] {
            switch model {
            case .notInstalled: return PackageProblem.missing.message
            case .damaged(let why), .failed(let why, _): return PackageProblem.message(why)
            case .unsupported(let why): return why
            case .released(.memory): return L("The iPhone was low on memory. The model loads again at the next recording, or tap Prepare now.")
            default: continue
            }
        }
        return readiness.refusedUpdate.map { L("New model files were not used: %@ Voxt keeps the models it has.", PackageProblem($0).message) }
    }

    /// The prepare, repair or try-again entry, apart from the choice: it loads the 4B too while recognition only is
    /// chosen. nil while a model installs or loads, or when nothing in Voxt can help (files to copy).
    static func action(_ readiness: LocalReadiness) -> String? {
        let models = [readiness.asr, readiness.cleanup]
        if models.contains(where: { if case .installing = $0 { true } else { $0 == .loading } }) { return nil }
        if models.contains(where: { if case .failed = $0 { true } else { false } }) { return L("Try again") }
        if models.contains(where: { if case .damaged = $0 { true } else { false } }) { return L("Check the models again") }
        if models.contains(where: { if case .released = $0 { true } else { false } }) { return L("Prepare now") }
        return nil
    }
}
