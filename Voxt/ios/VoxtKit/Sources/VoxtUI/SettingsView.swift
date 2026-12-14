import SwiftUI
import UniformTypeIdentifiers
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
            LibrarySection(model: model)
            Section {
                Text(L("With \"Only on this iPhone\" on, your speech stays on this device; turning it off lets Apple's servers help recognise it, and a remote speech model sends audio to that service. Text goes only to the language model you set up; API keys stay in this iPhone's Keychain."))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .navigationTitle(L("Settings"))
        // An exported file may hold API keys in plain text: gone once the user
        // leaves Settings (a section's own onDisappear fires on scrolling).
        .onDisappear { AppModel.removeExports() }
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
                }
                .pickerStyle(.inline)
                .labelsHidden()
            }
            switch model.settings.speech.engine {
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

/// Settings between the Mac and this iPhone, as a file sent with AirDrop
/// or Files: the Mac's Settings → Storage → Export settings comes in here,
/// and this iPhone's goes to the Mac's Import settings. API keys stay.
struct LibrarySection: View {
    @ObservedObject var model: AppModel
    @State private var includeKeys = false
    @State private var exported: URL?
    @State private var exportError: String?

    var body: some View {
        Section {
            Button(L("Import settings from a file…")) { model.choosingLibrary = true }
                .accessibilityIdentifier("settings.library.import")
            Toggle(L("Include API keys"), isOn: $includeKeys)
                .accessibilityIdentifier("settings.library.keys")
                .disabled(model.exportingLibrary) // the file being written follows the switch as it was
                .onChange(of: includeKeys) { _, _ in exported = nil } // the file made before no longer matches
            if includeKeys {
                Text(L("The file will hold your API keys in plain text. Anyone who gets it can use them, and you pay for what they use. Send it only to your own devices, and delete it once it is imported."))
                    .font(.footnote).foregroundStyle(.red)
            }
            if let exported {
                ShareLink(item: exported) { Label(L("Send the settings file…"), systemImage: "square.and.arrow.up") }
                    .accessibilityIdentifier("settings.library.share")
            } else {
                Button(L("Export settings")) {
                    exportError = nil
                    Task {
                        do {
                            exported = try await model.exportLibrary(includeKeys: includeKeys)
                        } catch {
                            exportError = error.localizedDescription
                        }
                    }
                }
                .accessibilityIdentifier("settings.library.export")
                .disabled(model.exportingLibrary)
            }
            if let exportError {
                Text(L("Could not export the settings: %@", exportError)).font(.footnote).foregroundStyle(.red)
            }
        } header: {
            Text(L("Mac and iPhone"))
        } footer: {
            Text(L("On the Mac: Settings → Storage → Export settings, then send the file here with AirDrop. Language models, prompts, dictionary and snippets come in; API keys only when \"Include API keys\" was on."))
        }
        .onAppear { // SettingsView deletes the file when the user leaves
            if let url = exported, !FileManager.default.fileExists(atPath: url.path) { exported = nil }
        }
    }
}

extension UTType {
    /// A Voxt library file (.voxtlibrary), declared in the app's Info.plist.
    static let voxtLibrary = UTType(importedAs: "io.github.sgl-project.voxt.library")
}
