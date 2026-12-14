import Foundation

/// A Voxt library file's settings as the core reads them (ios/voxtcore/
/// library.go): the macOS app's Settings → Storage export, or this app's.
/// API keys are in keys only when the file was exported with "Include API keys".
public struct Library: Codable, Equatable, Sendable {
    public struct FeatureSettings: Codable, Equatable, Sendable {
        public var cleanup = false
        public var structure: Bool? = nil
        public var prompt: String? = nil
        public init(cleanup: Bool = false, structure: Bool? = nil, prompt: String? = nil) {
            self.cleanup = cleanup
            self.structure = structure
            self.prompt = prompt
        }
    }
    public struct Dictionary: Codable, Equatable, Sendable {
        public var enabled = true
        public var notes: String? = nil
        public var terms: [Term]? = nil
        public init(enabled: Bool = true, notes: String? = nil, terms: [Term]? = nil) {
            self.enabled = enabled
            self.notes = notes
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
    public var speech: SpeechProvider? = nil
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
        l.transcribe = .init(cleanup: transcribe.cleanup, structure: transcribe.structure, prompt: transcribe.prompt)
        l.translate = .init(cleanup: translate.cleanup, prompt: translate.prompt)
        l.targetLanguage = translate.targetLanguage
        l.rewrite = .init(cleanup: rewrite.cleanup, prompt: rewrite.prompt)
        l.languageModel = CoreProvider(preset: languageModel.preset, baseURL: languageModel.baseURL, model: languageModel.model)
        if speech.engine == .remote {
            l.speech = SpeechProvider(preset: speech.preset, endpoint: speech.endpoint, model: speech.model, appID: speech.appID)
        }
        l.dictionary = .init(enabled: dictionary.enabled, notes: dictionary.notes, terms: dictionary.terms)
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
        general.mainLanguage = filled(l.mainLanguage) ?? general.mainLanguage
        if let other = l.otherLanguages, !other.isEmpty { general.otherLanguages = other }
        transcribe = FeatureSettings(cleanup: l.transcribe.cleanup, structure: l.transcribe.structure ?? false, prompt: filled(l.transcribe.prompt) ?? transcribe.prompt)
        translate.cleanup = l.translate.cleanup
        translate.prompt = filled(l.translate.prompt) ?? translate.prompt
        if let target = l.targetLanguage, !target.isEmpty {
            translate.targetLanguage = target
        }
        rewrite = FeatureSettings(cleanup: l.rewrite.cleanup, structure: rewrite.structure, prompt: filled(l.rewrite.prompt) ?? rewrite.prompt)
        if let m = l.languageModel, !m.preset.isEmpty {
            let baseURL = !hasKey(KeyAccount.languageModel(m.preset)) ? m.baseURL ?? ""
                : m.preset == languageModel.preset ? languageModel.baseURL : ""
            languageModel = LanguageModel(preset: m.preset, baseURL: baseURL, model: m.model ?? "")
            result.languageModel = m.preset
        } else {
            result.keptLanguageModel = (l.skipped ?? []).contains(Library.signInLanguageModel)
        }
        if let s = l.speech, !s.preset.isEmpty {
            let same = speech.engine == .remote && speech.preset == s.preset
            speech.endpoint = !hasKey(KeyAccount.speech(s.preset)) ? s.endpoint ?? "" : same ? speech.endpoint : ""
            speech.engine = .remote
            speech.preset = s.preset
            speech.model = s.model ?? ""
            speech.appID = s.appID ?? ""
        } else {
            result.keptSpeech = (l.skipped ?? []).contains(Library.localSpeechModel)
        }
        dictionary.enabled = l.dictionary.enabled
        dictionary.notes = filled(l.dictionary.notes) ?? dictionary.notes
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
        return result
    }
}
