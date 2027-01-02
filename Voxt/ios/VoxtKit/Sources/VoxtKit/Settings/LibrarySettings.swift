import Foundation
import VoxtBridge

/// A Voxt library file's settings as the core reads them (ios/voxtcore/
/// library.go): the macOS app's Settings → Storage export, or this app's.
/// API keys are in keys only when the file was exported with "Include API keys".
public struct Library: Codable, Equatable, Sendable {
    public struct FeatureSettings: Codable, Equatable, Sendable {
        public var cleanup = false
        public var basicCleanup: Bool? = nil
        public var structure: Bool? = nil
        public var prompt: String? = nil
        public var omitTrailingPeriod: Bool? = nil
        public var chineseSpacing: String? = nil
        public init(
            cleanup: Bool = false,
            basicCleanup: Bool? = nil,
            structure: Bool? = nil,
            prompt: String? = nil,
            omitTrailingPeriod: Bool? = nil,
            chineseSpacing: String? = nil
        ) {
            self.cleanup = cleanup
            self.basicCleanup = basicCleanup
            self.structure = structure
            self.prompt = prompt
            self.omitTrailingPeriod = omitTrailingPeriod
            self.chineseSpacing = chineseSpacing
        }
    }
    public struct Dictionary: Codable, Equatable, Sendable {
        public var enabled = true
        public var speechContext: String? = nil
        public var notes: String? = nil
        public var notesOff: Bool? = nil
        public var terms: [Term]? = nil
        public init(
            enabled: Bool = true,
            speechContext: String? = nil,
            notes: String? = nil,
            notesOff: Bool? = nil,
            terms: [Term]? = nil
        ) {
            self.enabled = enabled
            self.speechContext = speechContext
            self.notes = notes
            self.notesOff = notesOff
            self.terms = terms
        }
    }
    public var mainLanguage: String? = nil
    public var otherLanguages: [String]? = nil
    public var transcribe = FeatureSettings()
    public var translate = FeatureSettings()
    public var targetLanguage: String? = nil
    public var rewrite = FeatureSettings()
    public var languageModel: CoreProvider? = nil
    /// All usable remote language models saved on the exporting device (matches Go `Library.LanguageModels`).
    public var languageModels: [CoreProvider]? = nil
    public var speech: SpeechProvider? = nil
    /// All usable remote speech services saved on the exporting device (matches Go `Library.SpeechProviders`).
    public var speechProviders: [SpeechProvider]? = nil
    public var dictionary = Dictionary()
    public var snippets: [Snippet]? = nil
    /// What the iPhone cannot take: "local-llm", "local-asr" (a model that
    /// runs on the Mac), "sign-in-llm" (ChatGPT sign-in).
    public var skipped: [String]? = nil
    /// API keys by Keychain account ("llm.openai", "asr.remote"), only in
    /// a file exported with "Include API keys".
    public var keys: [String: String]? = nil
    public init() {}

    public static let localLanguageModel = "local-llm"
    public static let localSpeechModel = "local-asr"
    public static let signInLanguageModel = "sign-in-llm"
}

/// What an import changed, for the message after it.
public struct LibraryImport: Equatable, Sendable {
    public var terms = 0
    public var snippets = 0
    /// The Mac recognises speech with a model of its own: speech stays as set here.
    public var keptSpeech = false
    /// The Mac's language model needs a sign-in the iPhone has not got: it stays as set here.
    public var keptLanguageModel = false
    /// The language model's preset, when the file brought one.
    public var languageModel: String?
    /// API keys saved from the file (this iPhone had none for them).
    public var keys = 0
    /// The first API key the Keychain refused; the settings came in all the same.
    public var keyError: String?
}

public extension AppSettings {
    /// The settings a library file carries, from these.
    var library: Library {
        var l = Library()
        l.mainLanguage = general.mainLanguage
        l.otherLanguages = general.otherLanguages
        l.transcribe = .init(
            cleanup: transcribe.cleanup,
            basicCleanup: transcribe.basicCleanup,
            structure: transcribe.structure,
            prompt: transcribe.prompt,
            omitTrailingPeriod: transcribe.omitTrailingPeriod,
            chineseSpacing: transcribe.chineseSpacing.rawValue
        )
        l.translate = .init(cleanup: translate.cleanup, prompt: translate.prompt)
        l.targetLanguage = translate.targetLanguage
        l.rewrite = .init(cleanup: rewrite.cleanup, prompt: rewrite.prompt)

        // Export active language model plus all saved language model profiles (never export empty unconfigured preset).
        var exportedLLMs = savedLanguageModels
        let activeLM = activeLanguageModelProfile
        if !activeLM.id.isEmpty {
            l.languageModel = CoreProvider(preset: languageModel.preset, baseURL: languageModel.baseURL, model: languageModel.model)
            if let idx = exportedLLMs.firstIndex(where: { $0.id == activeLM.id }) {
                exportedLLMs[idx] = activeLM
            } else {
                exportedLLMs.append(activeLM)
            }
        }
        if !exportedLLMs.isEmpty {
            l.languageModels = exportedLLMs.map {
                CoreProvider(preset: $0.id, baseURL: $0.endpoint, model: $0.model)
            }
        }

        // Export active remote speech service plus all saved remote speech profiles.
        var exportedSpeech = savedSpeechServices
        if speech.engine == .remote {
            let activeSP = activeSpeechProfile
            l.speech = SpeechProvider(
                preset: speech.preset,
                endpoint: speech.endpoint,
                model: speech.model,
                appID: speech.appID,
                recognitionPrompt: activeSP.recognitionPrompt.isEmpty ? nil : activeSP.recognitionPrompt,
                speechTransport: activeSP.speechTransport?.wireValue
            )
            if !activeSP.id.isEmpty {
                if let idx = exportedSpeech.firstIndex(where: { $0.id == activeSP.id }) {
                    exportedSpeech[idx] = activeSP
                } else {
                    exportedSpeech.append(activeSP)
                }
            }
        }
        if !exportedSpeech.isEmpty {
            l.speechProviders = exportedSpeech.map {
                SpeechProvider(
                    preset: $0.id,
                    endpoint: $0.endpoint,
                    model: $0.model,
                    appID: $0.appID,
                    recognitionPrompt: $0.recognitionPrompt.isEmpty ? nil : $0.recognitionPrompt,
                    speechTransport: $0.speechTransport?.wireValue
                )
            }
        }

        l.dictionary = .init(
            enabled: dictionary.enabled,
            speechContext: dictionary.speechContext.isEmpty ? nil : dictionary.speechContext,
            notes: dictionary.notes,
            notesOff: dictionary.notesOff ? true : nil,
            terms: dictionary.terms
        )
        l.snippets = snippets
        return l
    }

    /// Takes l's settings. Terms and snippets are merged: new ones are
    /// added, a known term gets the spellings it lacked and a known
    /// trigger the file's text. hasKey says whether this iPhone keeps an
    /// API key for a Keychain account (KeyAccount): such a service keeps
    /// this iPhone's address, or its usual one, so a file cannot send the
    /// key elsewhere; without a key the file's address comes in.
    mutating func apply(_ l: Library, hasKey: (String) -> Bool = { _ in false }) -> LibraryImport {
        var result = LibraryImport()
        func filled(_ s: String?) -> String? { s?.isEmpty == false ? s : nil } // an empty value keeps this iPhone's
        func safeLLMBaseURL(for m: CoreProvider) -> String {
            guard hasKey(KeyAccount.languageModel(m.preset)) else { return m.baseURL ?? "" }
            if m.preset == languageModel.preset {
                return languageModel.baseURL
            }
            if let existing = savedLanguageModels.first(where: { $0.id == m.preset }) {
                return existing.endpoint
            }
            return ""
        }
        func safeLLMModel(for m: CoreProvider, resolvedBaseURL: String) -> String {
            let incomingBaseURL = (m.baseURL ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if SavedProviderProfile.isCustomID(m.preset),
               hasKey(KeyAccount.languageModel(m.preset)),
               !incomingBaseURL.isEmpty,
               incomingBaseURL != resolvedBaseURL {
                if m.preset == languageModel.preset, !languageModel.model.isEmpty {
                    return languageModel.model
                }
                if let existing = savedLanguageModels.first(where: { $0.id == m.preset }), !existing.model.isEmpty {
                    return existing.model
                }
            }
            return m.model ?? ""
        }
        func safeSpeechEndpoint(for s: SpeechProvider) -> String {
            guard hasKey(KeyAccount.speech(s.preset)) else { return s.endpoint ?? "" }
            if speech.engine == .remote && speech.preset == s.preset {
                return speech.endpoint
            }
            if let existing = savedSpeechServices.first(where: { $0.id == s.preset }) {
                return existing.endpoint
            }
            return ""
        }

        general.mainLanguage = filled(l.mainLanguage) ?? general.mainLanguage
        if let other = l.otherLanguages, !other.isEmpty { general.otherLanguages = other }
        let importedSpacing = l.transcribe.chineseSpacing.flatMap { ChineseSpacingMode.parse($0) }
        transcribe = FeatureSettings(
            cleanup: l.transcribe.cleanup,
            basicCleanup: l.transcribe.basicCleanup ?? transcribe.basicCleanup,
            structure: l.transcribe.structure ?? transcribe.structure,
            prompt: filled(l.transcribe.prompt) ?? transcribe.prompt,
            omitTrailingPeriod: l.transcribe.omitTrailingPeriod ?? transcribe.omitTrailingPeriod,
            chineseSpacing: importedSpacing ?? transcribe.chineseSpacing
        )
        translate.cleanup = l.translate.cleanup
        translate.prompt = filled(l.translate.prompt) ?? translate.prompt
        if let target = l.targetLanguage, !target.isEmpty {
            translate.targetLanguage = target
        }
        rewrite = FeatureSettings(cleanup: l.rewrite.cleanup, structure: rewrite.structure, prompt: filled(l.rewrite.prompt) ?? rewrite.prompt)

        // Import all remote LLM configs losslessly before setting the active one.
        for m in l.languageModels ?? [] where !m.preset.isEmpty {
            let baseURL = safeLLMBaseURL(for: m)
            let resolvedModel = safeLLMModel(for: m, resolvedBaseURL: baseURL)
            upsertSavedLanguageModel(
                SavedProviderProfile(id: m.preset, endpoint: baseURL, model: resolvedModel),
                activate: false
            )
        }
        if let m = l.languageModel, !m.preset.isEmpty {
            let baseURL = safeLLMBaseURL(for: m)
            let resolvedModel = safeLLMModel(for: m, resolvedBaseURL: baseURL)
            let profile = SavedProviderProfile(id: m.preset, endpoint: baseURL, model: resolvedModel)
            upsertSavedLanguageModel(profile, activate: true)
            result.languageModel = m.preset
        } else {
            result.keptLanguageModel = (l.skipped ?? []).contains(Library.signInLanguageModel)
        }

        // Import all remote ASR configs losslessly (even when Mac uses local ASR and `l.speech == nil`).
        for s in l.speechProviders ?? [] where !s.preset.isEmpty {
            let endpoint = safeSpeechEndpoint(for: s)
            upsertSavedSpeechService(
                SavedProviderProfile(
                    id: s.preset,
                    endpoint: endpoint,
                    model: s.model ?? "",
                    appID: s.appID ?? "",
                    recognitionPrompt: s.recognitionPrompt ?? "",
                    speechTransport: s.speechTransport.flatMap {
                        let t = SpeechTransport.normalized($0)
                        return t == .automatic ? nil : t
                    }
                ),
                activate: false
            )
        }
        if let s = l.speech, !s.preset.isEmpty {
            let endpoint = safeSpeechEndpoint(for: s)
            let profile = SavedProviderProfile(
                id: s.preset,
                endpoint: endpoint,
                model: s.model ?? "",
                appID: s.appID ?? "",
                recognitionPrompt: s.recognitionPrompt ?? "",
                speechTransport: s.speechTransport.flatMap {
                    let t = SpeechTransport.normalized($0)
                    return t == .automatic ? nil : t
                }
            )
            let hasImportedSpeechKey = hasKey(KeyAccount.speech(s.preset))
            if hasImportedSpeechKey {
                speech.engine = .remote
                upsertSavedSpeechService(profile, activate: true)
            } else {
                upsertSavedSpeechService(profile, activate: false)
                result.keptSpeech = true
            }
        } else {
            result.keptSpeech = (l.skipped ?? []).contains(Library.localSpeechModel)
        }

        dictionary.enabled = l.dictionary.enabled
        dictionary.speechContext = filled(l.dictionary.speechContext) ?? dictionary.speechContext
        dictionary.notes = filled(l.dictionary.notes) ?? dictionary.notes
        if let notesOff = l.dictionary.notesOff {
            dictionary.notesOff = notesOff
        }
        for t in l.dictionary.terms ?? [] {
            let key = t.term.trimmingCharacters(in: .whitespaces).lowercased()
            guard !key.isEmpty else { continue }
            if let i = dictionary.terms.firstIndex(where: { $0.term.trimmingCharacters(in: .whitespaces).lowercased() == key }) {
                let missing = t.aliases.filter { !dictionary.terms[i].aliases.contains($0) }
                if !missing.isEmpty {
                    dictionary.terms[i].aliases += missing
                    result.terms += 1
                }
            } else {
                dictionary.terms.append(Term(term: t.term, aliases: t.aliases))
                result.terms += 1
            }
        }
        for s in l.snippets ?? [] where !s.trigger.isEmpty {
            if let i = snippets.firstIndex(where: { $0.trigger == s.trigger }) {
                if snippets[i].text != s.text {
                    snippets[i].text = s.text
                    result.snippets += 1
                }
            } else {
                snippets.append(Snippet(trigger: s.trigger, text: s.text))
                result.snippets += 1
            }
        }

        // Auto-enable Advanced mode when importing multi-provider setups, speechContext, or notes.
        let hasMultiProvider = savedLanguageModels.count > 1 || savedSpeechServices.count > 1
        let hasSpeechContext = !dictionary.speechContext.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasNotes = !dictionary.notes.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if hasMultiProvider || hasSpeechContext || hasNotes {
            dictionary.advancedEnabled = true
        }
        reconcileProviderAccountsFromSavedProfiles()

        return result
    }
}
