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
            switch model.settings.speech.engine {
            case .local:
                Section {
                    Picker(L("Speech model"), selection: speech.localASR) {
                        Text(verbatim: "Qwen3-ASR 0.6B").tag("qasr06am")
                        Text(verbatim: "Qwen3-ASR 1.7B").tag("qasr17x")
                    }
                    .accessibilityIdentifier("speech.localASR")
                    Toggle(L("Clean up with the 4B model"), isOn: speech.localCleanup)
                        .accessibilityIdentifier("speech.localCleanup")
                    if model.settings.speech.localCleanup {
                        Toggle(L("Keep questions and doubts the cleanup drops"), isOn: speech.localKeepMeaning)
                            .accessibilityIdentifier("speech.localKeepMeaning")
                        Toggle(L("Split English and Chinese at a full stop"), isOn: speech.localStopBeforeCJK)
                            .accessibilityIdentifier("speech.localStopBeforeCJK")
                        Toggle(L("One template for mixed languages"), isOn: speech.localFixedTemplate)
                            .accessibilityIdentifier("speech.localFixedTemplate")
                        Toggle(L("Clean each language with its own template"), isOn: speech.localPartLanguage)
                            .accessibilityIdentifier("speech.localPartLanguage")
                    }
                    TimelineView(.periodic(from: .now, by: 1)) { _ in  // the load runs in the background
                        LabeledContent(L("Models"), value: Self.text(LocalEngines.loadState, cleanup: model.settings.speech.localCleanup, phase: LocalEngines.cleanupPhase,
                                                                     installing: LocalEngines.preparing?()))
                            .accessibilityIdentifier("speech.localState")
                        if Self.canRetry(LocalEngines.loadState, cleanup: model.settings.speech.localCleanup, phase: LocalEngines.cleanupPhase) {
                            Button(L("Try loading again")) { model.retryLocalModels() }
                                .accessibilityIdentifier("speech.localRetry")
                        }
                    }
                    ForEach(LocalEngines.status?() ?? [], id: \.0) { name, state in
                        LabeledContent(name, value: Self.row(name, state))
                    }
                } footer: {
                    Text(LocalEngines.available
                         ? L("Transcribe runs on this iPhone: its recognition and cleanup send nothing to a server. Translate and Rewrite still use the language model in Settings. A new model is used from the next recording.")
                         : L("This build of Voxt has no local models. Choose another speech model."))
                }
            case .onDevice:
                Section {
                    Toggle(L("Only on this iPhone"), isOn: speech.requireOffline)
                } footer: {
                    Text(L("Uses Apple's speech recognition. With \"Only on this iPhone\" the audio never leaves the device; a language the iPhone cannot recognise offline then fails instead. Voxt's own speech models on the iPhone come in a later version."))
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

extension SpeechSettings {
    /// Item 3: a failed load, or a failed cleanup model that is wanted, offers Try again.
    static func canRetry(_ state: LocalEngines.LoadState, cleanup wanted: Bool, phase: LocalEngines.CleanupPhase) -> Bool {
        if case .failed = state { return true }
        if wanted, case .failed = phase, case .ready = state { return true }
        return false
    }

    /// Section 6: preparing, recognition only (cleanup off or its model missing), or recognition and cleanup.
    static func text(_ state: LocalEngines.LoadState, cleanup wanted: Bool, phase: LocalEngines.CleanupPhase = .none, installing: Double? = nil) -> String {
        // H3: an install from the Import folder runs; a ready recognition still says so (dictation does not wait)
        if let installing {
            let line = L("Installing the model files… %@", "\(Int(installing * 100))%")
            if case .ready = state { return text(state, cleanup: wanted, phase: phase) + ". " + line }
            return line
        }
        return switch state {
        case .notLoaded where phase == .released: L("Installed, not loaded: the models load at the next recording")
        case .notLoaded where phase == .lowMemory: L("Not loaded: the phone was low on memory; the models load at the next recording")
        case .notLoaded: L("Not loaded yet")
        case .loading: wanted ? L("Preparing recognition and cleanup… the first time after an install takes a few minutes")
                              : L("Preparing recognition… the first time after an install takes a few minutes")
        case .ready where wanted && phase == .released:
            L("Recognition ready; the cleanup model is installed, not loaded: it loads at the next recording")
        case .ready where wanted && phase == .lowMemory:
            L("Recognition only: the cleanup model was let go because the phone was low on memory; it loads again later")
        case .ready(cleanup: true): L("Recognition and cleanup ready")
        case .ready(cleanup: false) where wanted:
            switch phase {
            case .preparing: L("Recognition ready; preparing cleanup… the first time after an install takes a few minutes")
            case .ready, .released, .lowMemory: L("Recognition and cleanup ready")
            case .failed(let why): L("Recognition only: the cleanup model failed to load") + ". " + PackageProblem(why).message
            case .none: L("Recognition only: the cleanup model is missing or incomplete")
            }
        case .ready(cleanup: false): L("Recognition ready")
        case .failed(let why): PackageProblem(why).message
        }
    }

    /// A row of LocalEngines.status: a model's problem says what kind it is; the raw reason is in the trace.
    static func row(_ name: String, _ state: String) -> String {
        if state == "ready" || name.hasPrefix("switch ") { return state }
        if name == "in use" { return L("previous models; the new copy: %@", PackageProblem(state).label) }
        return PackageProblem(state).label
    }
}
