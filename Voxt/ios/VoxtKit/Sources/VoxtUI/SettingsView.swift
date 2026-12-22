import SwiftUI
import VoxtBridge
import VoxtKit

/// Settings: the models first (what the features need), then the
/// features, the languages and the dictionary.
struct SettingsView: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Form {
            Section(L("Models")) {
                NavigationLink(L("Language models")) { LanguageModelSettings(model: model) }
                    .accessibilityIdentifier("settings.languageModels")
                NavigationLink(L("Speech models")) { SpeechSettings(model: model) }
                    .accessibilityIdentifier("settings.speechModels")
            }
            Section(L("Features")) {
                NavigationLink(L("Transcribe")) {
                    FeatureSettingsView(title: L("Transcribe"), feature: $model.settings.transcribe, structure: true)
                }
                NavigationLink(L("Translate")) { TranslateSettings(model: model) }
                NavigationLink(L("Rewrite")) {
                    FeatureSettingsView(title: L("Rewrite"), feature: $model.settings.rewrite, structure: false)
                }
            }
            Section(L("Languages")) {
                Picker(L("App language"), selection: $model.settings.general.language) {
                    Text(L("Same as this iPhone")).tag("")
                    ForEach(AppLocalization.supported, id: \.self) { tag in
                        Text(AppLocalization.displayName(tag)).tag(tag)
                    }
                }
                .accessibilityIdentifier("settings.appLanguage")
                LanguagePicker(model: model, title: L("Main language"), code: $model.settings.general.mainLanguage, automatic: true)
                NavigationLink(L("Other languages I speak")) { OtherLanguages(model: model) }
            }
            Section(L("Dictionary")) {
                NavigationLink(L("Dictionary")) { DictionarySettings(model: model) }
                NavigationLink(L("Snippets")) { SnippetSettings(model: model) }
            }
            Section(L("Keyboard")) {
                NavigationLink(L("Voxt keyboard")) { KeyboardSettings(model: model) }
                    .accessibilityIdentifier("settings.keyboard")
            }
            Section {
                Text(L("With \"Only on this iPhone\" on, your speech stays on this device; turning it off lets Apple's servers help recognise it, and a remote speech model sends audio to that service. Text goes only to the language model you set up; API keys stay in this iPhone's Keychain."))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .navigationTitle(L("Settings"))
    }
}

struct LanguageModelSettings: View {
    @ObservedObject var model: AppModel
    @State private var testing = false
    @State private var testResult: String?
    @State private var testTask: Task<Void, Never>?

    var body: some View {
        let lm = $model.settings.languageModel
        let preset = model.preset
        Form {
            Section {
                Picker(L("Service"), selection: lm.preset) {
                    ForEach(model.presets) { Text($0.name).tag($0.id) }
                }
                .accessibilityIdentifier("lm.service")
                TextField(preset?.baseURL ?? L("API address, https://…/v1"), text: lm.baseURL)
                    .plainInput()
                    .accessibilityIdentifier("lm.baseURL")
                TextField(preset?.defaultModel ?? L("Model"), text: lm.model)
                    .plainInput()
                    .accessibilityIdentifier("lm.model")
                if let models = preset?.models, !models.isEmpty {
                    Picker(L("Suggested models"), selection: lm.model) {
                        Text(L("Default")).tag("")
                        ForEach(models, id: \.self) { Text($0).tag($0) }
                    }
                }
            } footer: {
                Text(L("Leave the address and the model empty to use the service's defaults."))
            }
            Section {
                KeyField(model: model, title: preset?.keyOptional == true ? L("API key (optional)") : L("API key"),
                         account: KeyAccount.languageModel(model.settings.languageModel.preset), identifier: "lm.key")
                if let url = preset?.keyURL.flatMap(URL.init(string:)) {
                    Link(L("Get an API key"), destination: url)
                }
            }
            Section {
                Button(testing ? L("Testing…") : L("Test connection")) {
                    testTask?.cancel()
                    testTask = Task { await test() }
                }
                    .disabled(testing)
                    .accessibilityIdentifier("lm.test")
                if let testResult {
                    Text(testResult).font(.callout).foregroundStyle(.secondary)
                        .accessibilityIdentifier("lm.result")
                }
            }
        }
        .navigationTitle(L("Language models"))
        .onChange(of: model.settings.languageModel.preset) { _, _ in
            testTask?.cancel()
            testTask = nil
            testing = false
            model.settings.languageModel.baseURL = ""
            model.settings.languageModel.model = ""
            testResult = nil
        }
        .onDisappear {
            testTask?.cancel()
            testTask = nil
            testing = false
        }
    }

    private func test() async {
        testing = true
        defer {
            if !Task.isCancelled {
                testing = false
            }
        }
        do {
            let result = try await model.core.testProvider(model.settings.languageModel.provider(keys: model.keys))
            guard !Task.isCancelled else { return }
            testResult = L("Connected in %d ms.", result.latencyMillis)
        } catch {
            guard !Task.isCancelled else { return }
            testResult = L("Not connected: %@", error.localizedDescription)
        }
    }
}

/// An API key field. The Keychain is read when the field appears (or its
/// account changes) and written as the key changes; a key the Keychain
/// refuses says so under the field instead of just vanishing.
struct KeyField: View {
    var model: AppModel
    var title: String
    var account: String
    var identifier: String
    @State private var key = ""
    @State private var saved = ""
    @State private var loadedAccount = ""
    @State private var refused: OSStatus?

    var body: some View {
        SecureField(title, text: $key)
            .plainInput()
            .accessibilityIdentifier(identifier)
            .task(id: account) {
                loadedAccount = account
                key = model.keys.key(account) ?? ""
                saved = key
                refused = nil
            }
            .onChange(of: key) { _, value in
                guard loadedAccount == account else { return }
                guard value != saved else {
                    refused = nil // back at the key the Keychain holds
                    return
                }
                refused = model.saveKey(value, for: account)
                if refused == nil {
                    saved = value
                }
            }
        if let refused {
            Text(L("The key could not be saved in this iPhone's Keychain (error %d).", Int(refused)))
                .font(.footnote)
                .foregroundStyle(.orange)
        }
    }
}

struct SpeechSettings: View {
    @ObservedObject var model: AppModel
    @State private var testing = false
    @State private var testResult: String?
    @State private var testTask: Task<Void, Never>?

    var body: some View {
        let speech = $model.settings.speech
        let preset = model.speechPreset
        Form {
            Section {
                Picker(L("Speech model"), selection: speech.engine) {
                    Text(L("On this iPhone")).tag(SpeechEngineKind.onDevice)
                        .accessibilityIdentifier("speech.onDevice")
                    Text(L("Remote speech service")).tag(SpeechEngineKind.remote)
                        .accessibilityIdentifier("speech.remote")
                    if LocalEngines.available || model.settings.speech.engine == .local {
                        Text(L("Voxt's models on this iPhone (experimental)")).tag(SpeechEngineKind.local)
                            .accessibilityIdentifier("speech.local")
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
            if model.localSetup != nil || model.cleanupOffer != nil {
                Section { LocalSetupCard(model: model, offersCleanup: true) }  // the Voice screen's card: the same state and action
            }
            switch model.settings.speech.engine {
            case .local:
                let readiness = model.localReadiness, wanted = model.settings.speech.localCleanup
                let unsupported = if case .unsupported = readiness.cleanup { true } else { false }
                Section {
                    choice(L("Recognition only"), detail: L("Qwen3-ASR 0.6B types what it heard."), chosen: !wanted,
                           enabled: readiness.asr == .ready, identifier: "speech.localRecognitionOnly") { model.settings.speech.localCleanup = false }
                    choice(L("Recognition and 4B cleanup"), detail: Self.cleanupDetail(readiness.cleanup), chosen: wanted,
                           enabled: readiness.cleanup == .ready, identifier: "speech.localCleanup") { model.settings.speech.localCleanup = true }
                } footer: {
                    if wanted && readiness.asr == .ready && readiness.cleanup != .ready && !unsupported {
                        Text(Self.stage(readiness) != nil
                             ? L("You can dictate; the cleanup is still getting ready. Until then recordings are typed as recognised.")
                             : L("You can dictate; recordings are typed as recognised until the 4B cleanup is ready."))
                    }
                }
                Section {
                    LocalStageRow(readiness: readiness)
                    LabeledContent(L("Recognition: Qwen3-ASR 0.6B"), value: Self.describe(readiness.asr))
                        .accessibilityIdentifier("speech.localASR")
                    LabeledContent(L("Cleanup: Qwen3-4B"), value: Self.describe(readiness.cleanup))
                        .accessibilityIdentifier("speech.local4B")
                    if let action = Self.action(readiness) {
                        Button(action) { model.retryLocalModels() }
                            .accessibilityIdentifier("speech.localRetry")
                    }
                } footer: {
                    Text(LocalEngines.available
                         ? [Self.advice(readiness), L("Transcribe runs on this iPhone: its recognition and cleanup send nothing to a server. Translate and Rewrite still use the language model in Settings. A new model is used from the next recording.")]
                            .compactMap { $0 }.joined(separator: "\n\n")
                         : L("This build of Voxt has no local models. Choose another speech model."))
                }
            case .onDevice:
                Section {
                    Toggle(L("Only on this iPhone"), isOn: speech.requireOffline)
                } footer: {
                    Text(Self.onDeviceFooter(localModels: LocalEngines.available))
                }
            case .remote:
                Section {
                    if !model.speechPresets.isEmpty {
                        Picker(L("Service"), selection: speech.preset) {
                            ForEach(model.speechPresets) { Text($0.name).tag($0.id) }
                        }
                        .accessibilityIdentifier("speech.service")
                    }
                    TextField(preset?.endpoint ?? L("Address, default https://api.openai.com/v1"), text: speech.endpoint)
                        .plainInput()
                        .accessibilityIdentifier("speech.endpoint")
                    TextField(preset?.defaultModel ?? L("Model, default gpt-4o-mini-transcribe"), text: speech.model)
                        .plainInput()
                        .accessibilityIdentifier("speech.model")
                    if let models = preset?.models, !models.isEmpty {
                        Picker(L("Suggested models"), selection: speech.model) {
                            Text(L("Default")).tag("")
                            ForEach(models, id: \.self) { Text($0).tag($0) }
                        }
                    }
                    if preset?.appID == true {
                        TextField(L("App ID (optional)"), text: speech.appID)
                            .plainInput()
                    }
                } footer: {
                    Text(L("Leave the address and the model empty to use the service's defaults."))
                }
                Section {
                    KeyField(model: model, title: L("API key"),
                             account: KeyAccount.speech(model.settings.speech.preset), identifier: "speech.key")
                    if let url = preset?.keyURL.flatMap(URL.init(string:)) {
                        Link(L("Get an API key"), destination: url)
                    }
                }
                Section {
                    Button(testing ? L("Testing…") : L("Test connection")) {
                        testTask?.cancel()
                        testTask = Task { await test() }
                    }
                    .disabled(testing)
                    .accessibilityIdentifier("speech.test")
                    if let testResult {
                        Text(testResult).font(.callout).foregroundStyle(.secondary)
                            .accessibilityIdentifier("speech.result")
                    }
                }
            }
        }
        .navigationTitle(L("Speech models"))
        .onChange(of: model.settings.speech.preset) { _, _ in
            resetTest()
            model.settings.speech.endpoint = ""
            model.settings.speech.model = ""
            model.settings.speech.appID = ""
        }
        .onChange(of: model.settings.speech.engine) { _, _ in
            resetTest()
        }
        .onDisappear {
            resetTest(clearResult: false)
        }
    }

    /// One choice of the local models: a row to tap, checked when chosen, greyed with its reason when not ready.
    private func choice(_ title: String, detail: String, chosen: Bool, enabled: Bool, identifier: String,
                        choose: @escaping () -> Void) -> some View {
        Button(action: choose) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).foregroundStyle(enabled ? .primary : .secondary)
                    Text(detail).font(.footnote).foregroundStyle(.secondary)
                }
                Spacer()
                if chosen {
                    Image(systemName: "checkmark").foregroundStyle(enabled ? Color.accentColor : .secondary)
                }
            }
        }
        .disabled(!enabled)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(chosen ? .isSelected : [])
        .accessibilityIdentifier(identifier)
    }

    private func resetTest(clearResult: Bool = true) {
        testTask?.cancel()
        testTask = nil
        testing = false
        if clearResult {
            testResult = nil
        }
    }

    private func test() async {
        testing = true
        defer {
            if !Task.isCancelled {
                testing = false
            }
        }
        do {
            let result = try await model.core.testSpeech(model.settings.speech.provider(keys: model.keys))
            guard !Task.isCancelled else { return }
            testResult = L("Connected in %d ms.", result.latencyMillis)
        } catch {
            guard !Task.isCancelled else { return }
            testResult = L("Not connected: %@", error.localizedDescription)
        }
    }
}

struct FeatureSettingsView: View {
    var title: String
    @Binding var feature: AppSettings.FeatureSettings
    var structure: Bool

    var body: some View {
        Form {
            Section {
                Toggle(L("Clean up speech"), isOn: $feature.cleanup)
                if structure {
                    Toggle(L("Lists and paragraphs"), isOn: $feature.structure)
                        .disabled(!feature.cleanup)
                }
            } footer: {
                Text(L("The language model removes fillers and false starts and fixes punctuation, without changing what you said."))
            }
            PromptSection(prompt: $feature.prompt)
        }
        .navigationTitle(title)
    }
}

struct TranslateSettings: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Form {
            Section {
                LanguagePicker(model: model, title: L("Translate into"), code: $model.settings.translate.targetLanguage, automatic: false)
                Toggle(L("Clean up speech"), isOn: $model.settings.translate.cleanup)
            }
            PromptSection(prompt: $model.settings.translate.prompt)
        }
        .navigationTitle(L("Translate"))
    }
}

struct PromptSection: View {
    @Binding var prompt: String

    var body: some View {
        Section {
            TextEditor(text: $prompt).frame(minHeight: 100)
        } header: {
            Text(L("Your rules"))
        } footer: {
            Text(L("Added to Voxt's rules for this feature, for example \"Write numbers as digits\"."))
        }
    }
}

struct LanguagePicker: View {
    @ObservedObject var model: AppModel
    var title: String
    @Binding var code: String
    var automatic: Bool

    var body: some View {
        Picker(title, selection: $code) {
            if automatic {
                Text(L("Same as this iPhone")).tag("")
            }
            ForEach(model.languages) { Text($0.displayName(chinese: showsChinese)).tag($0.code) }
        }
    }
}

struct OtherLanguages: View {
    @ObservedObject var model: AppModel
    @State private var search = ""

    var body: some View {
        let chosen = Set(model.settings.general.otherLanguages)
        List(model.languages.filter { search.isEmpty || $0.displayName(chinese: showsChinese).localizedCaseInsensitiveContains(search) }) { language in
            Button {
                if chosen.contains(language.code) {
                    model.settings.general.otherLanguages.removeAll { $0 == language.code }
                } else {
                    model.settings.general.otherLanguages.append(language.code)
                }
            } label: {
                HStack {
                    Text(language.displayName(chinese: showsChinese)).foregroundStyle(.primary)
                    Spacer()
                    if chosen.contains(language.code) {
                        Image(systemName: "checkmark").foregroundStyle(Color.accentColor)
                    }
                }
            }
        }
        .searchable(text: $search)
        .navigationTitle(L("Other languages I speak"))
    }
}

/// Where the local models are on their way to the first recording: a bar when the share done is known, the system's
/// activity indicator otherwise (an hourglass with Reduce Motion), and the stage in words for VoiceOver.
struct LocalStageRow: View {
    let readiness: LocalReadiness
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if let stage = SpeechSettings.stage(readiness) {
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

extension SpeechSettings {
    struct Stage: Equatable {
        var step: Int
        var text: String
        var fraction: Double?
    }

    /// Check the model files, prepare recognition, prepare the 4B cleanup, ready: the stage under way, or nil when
    /// nothing is under way and the models' rows say why.
    static func stage(_ readiness: LocalReadiness) -> Stage? {
        switch readiness.asr {
        case .installing(let fraction): return Stage(step: 1, text: L("Checking the model files"), fraction: fraction)
        case .loading: return Stage(step: 2, text: L("Preparing recognition"))
        case .ready: break
        default: return nil
        }
        return switch readiness.cleanup {
        case .installing(let fraction): Stage(step: 3, text: L("Preparing the 4B cleanup"), fraction: fraction)
        case .loading: Stage(step: 3, text: readiness.restoringCleanup ? L("Restoring the cleanup") : L("Preparing the 4B cleanup"))
        case .ready: Stage(step: 4, text: L("Ready to use"))
        default: nil
        }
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
    /// Apple's recognition explained; a build with Voxt's own models offers them in the card above instead of later.
    static func onDeviceFooter(localModels: Bool) -> String {
        localModels
            ? L("Uses Apple's speech recognition. With \"Only on this iPhone\" the audio never leaves the device; a language the iPhone cannot recognise offline then fails instead.")
            : L("Uses Apple's speech recognition. With \"Only on this iPhone\" the audio never leaves the device; a language the iPhone cannot recognise offline then fails instead. Voxt's own speech models on the iPhone come in a later version.")
    }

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
            case .unsupported: return L("This build has no 4B cleanup small enough for the memory this iPhone gives Voxt. Recordings are typed as recognised.")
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
