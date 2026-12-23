import SwiftUI
import VoxtDesign
import VoxtKit

/// Where the local models are on their way to the first recording: a bar when the share done is known, the system's
/// activity indicator otherwise (an hourglass with Reduce Motion), and the stage in words for VoiceOver.
struct LocalStageRow: View {
    let readiness: LocalReadiness
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if let stage = LocalModelStatus.stage(readiness) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    if stage.step == 4 {
                        Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    } else if stage.fraction == nil {
                        if reduceMotion { Image(systemName: "hourglass") } else { ProgressView() }
                    }
                    Text(L("Step %d of 4: %@", stage.step, stage.text))
                }
                if let fraction = stage.fraction {
                    ProgressView(value: fraction)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("speech.localStage")
        }
    }
}

/// Settings, On-device: Voxt's own models, their download and state, and whether the recognised text is cleaned up here
/// too. Shown in builds that have them.
struct LocalModelsSection: View {
    @ObservedObject var model: AppModel

    var body: some View {
        if LocalEngines.available {
            let readiness = model.localReadiness
            Section {
                Picker(L("Recognition"), selection: $model.settings.speech.localRecognition) {
                    ForEach(LocalRecognitionChoice.allCases, id: \.self) { option($0.name, runs: $0.runs()).tag($0) }
                }
                .accessibilityIdentifier("speech.localRecognition")
                Picker(L("Cleanup"), selection: Binding(get: { model.settings.speech.localCleanup ? model.settings.speech.localCleanupModel : nil },
                                                        set: choose)) {
                    Text(L("Recognition only")).tag(LocalCleanupChoice?.none)
                    ForEach(LocalCleanupChoice.allCases, id: \.self) { option($0.name, runs: $0.runs()).tag(LocalCleanupChoice?.some($0)) }
                }
                .accessibilityIdentifier("speech.localCleanup")
                if model.settings.speech.localCleanup {
                    Picker(L("Memory"), selection: Binding(get: { model.settings.speech.memoryMode }, set: { model.settings.speech.localMemory = $0 })) {
                        ForEach(LocalMemoryMode.allCases, id: \.self) { Text(LocalModelStatus.choice($0)).tag($0) }
                    }
                    .accessibilityIdentifier("speech.localMemory")
                }
                LocalSetupCard(model: model, offersCleanup: true)
                LocalStageRow(readiness: readiness)
                LabeledContent(L("Recognition: %@", model.settings.speech.localRecognition.name), value: LocalModelStatus.describe(readiness.asr))
                    .accessibilityIdentifier("speech.localASR")
                LabeledContent(L("Cleanup: %@", model.settings.speech.localCleanupModel.name), value: LocalModelStatus.describe(readiness.cleanup))
                    .accessibilityIdentifier("speech.local4B")
                if let action = LocalModelStatus.action(readiness) {
                    Button(action) { model.retryLocalModels() }
                        .accessibilityIdentifier("speech.localRetry")
                }
            } header: {
                VoxtSectionHeader(L("Voxt's models on this iPhone (experimental)")).textCase(nil)
            } footer: {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("Qwen3-4B cleans up better. Qwen3.5-0.8B is faster and uses less memory."))
                    if model.settings.speech.localCleanup {
                        Text(LocalModelStatus.effect(model.settings.speech.memoryMode))
                        Text(LocalModelStatus.recommendation(model.settings.speech.recommendedMemory))
                    }
                    // the card above says what to do while it is shown
                    if model.cleanupOffer == nil, model.localSetup == nil, let advice = LocalModelStatus.advice(readiness) { Text(advice) }
                }
            }
        }
    }

    private func option(_ name: String, runs: Bool) -> some View {
        Text(verbatim: runs ? name : "\(name) (\(L("Not supported on this iPhone")))").selectionDisabled(!runs)
    }

    /// nil: recognition only; the model chosen before stays chosen for when cleanup is turned on again.
    private func choose(_ choice: LocalCleanupChoice?) {
        var speech = model.settings.speech
        speech.localCleanup = choice != nil
        if let choice { speech.localCleanupModel = choice }
        model.settings.speech = speech
    }
}

/// The local models' state in words, for the settings and the download card.
enum LocalModelStatus {
    struct Stage: Equatable {
        var step: Int
        var text: String
        var fraction: Double?
    }

    /// What a take waits for, in words: recognition loading, or the cleanup coming back. "" when neither.
    static func waiting(_ readiness: LocalReadiness, _ speech: AppSettings.Speech) -> String {
        guard speech.engine == .local else { return "" }
        if readiness.asr == .loading { return L("Preparing recognition") }
        return speech.localCleanup && readiness.restoringCleanup ? L("Restoring the cleanup") : ""
    }

    /// Check the model files, prepare recognition, prepare the 4B cleanup, ready: the stage under way, or nil when
    /// nothing is under way and the models' rows say why.
    static func stage(_ readiness: LocalReadiness) -> Stage? {
        // taking turns, the recognition is out while the 4B loads: the step is still the 4B's
        if let share = readiness.cleanupLoaded { return Stage(step: 3, text: L("Preparing the cleanup"), fraction: share) }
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

    static func name(_ mode: LocalMemoryMode) -> String { mode == .together ? L("Keep both loaded") : L("Load in turns") }
    /// The choice in the picker: keeping both stays selectable where iOS gives too little memory, and says so.
    static func choice(_ mode: LocalMemoryMode, little: Bool = LocalEngines.littleMemory) -> String {
        mode == .together && little ? L("Keep both loaded (not enough memory)") : name(mode)
    }
    static func effect(_ mode: LocalMemoryMode) -> String {
        mode == .together ? L("Both loaded: cleanup starts sooner, but uses more memory and iOS may close Voxt.")
                          : L("In turns: uses less memory, but cleanup starts later.")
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
            case .damaged(let why), .failed(let why, _): return PackageProblem(why).message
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
