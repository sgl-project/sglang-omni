import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

/// Settings between the Mac and the iPhone as a library file
/// (ios/voxtcore/library.go), through the real Go core.
@MainActor
@Suite(.serialized) struct LibraryTests {
    @Test func applyMergesTermsAndSnippetsAndKeepsSpeechWhenTheMacUsesItsOwn() {
        var s = AppSettings()
        s.speech.engine = .onDevice
        s.dictionary.terms = [Term(term: "Voxt", aliases: [])]
        s.snippets = [Snippet(trigger: "mail", text: "old@example.com")]
        var l = Library()
        l.mainLanguage = "zh"
        l.transcribe = .init(cleanup: true, structure: true, prompt: "no emoji")
        l.languageModel = CoreProvider(preset: "deepseek", model: "deepseek-chat")
        l.dictionary = .init(enabled: true, terms: [Term(term: "voxt", aliases: ["vox t"]), Term(term: "SGLang")])
        l.snippets = [Snippet(trigger: "mail", text: "new@example.com"), Snippet(trigger: "addr", text: "1 Main St")]
        l.skipped = [Library.localSpeechModel]

        let r = s.apply(l)

        #expect(s.general.mainLanguage == "zh" && s.transcribe.prompt == "no emoji" && s.transcribe.structure)
        #expect(s.languageModel.preset == "deepseek" && s.languageModel.model == "deepseek-chat")
        #expect(s.speech.engine == .onDevice && r.keptSpeech)
        #expect(s.dictionary.terms.map(\.term) == ["Voxt", "SGLang"] && s.dictionary.terms[0].aliases == ["vox t"])
        #expect(s.snippets.first { $0.trigger == "mail" }?.text == "new@example.com" && s.snippets.count == 2)
        #expect(r.terms == 2 && r.snippets == 2)
    }

    /// One iPhone exports, another imports: the language model, prompts,
    /// remote speech, terms and snippets come across; the key does not.
    @Test func exportThenImportThroughTheGoCore() async throws {
        let keys = MemoryKeyStore()
        let from = AppModel(core: VoxtCore(), keys: keys, recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        from.settings.general.mainLanguage = "zh"
        from.settings.languageModel = .init(preset: "deepseek", model: "deepseek-chat")
        from.settings.transcribe.prompt = "keep my tone"
        from.settings.speech.engine = .remote
        from.settings.speech.preset = "aliyun"
        from.settings.dictionary.terms = [Term(term: "SGLang", aliases: ["s g lang"])]
        from.settings.snippets = [Snippet(trigger: "mail", text: "me@example.com")]
        _ = from.saveKey("sk-secret", for: "llm.deepseek")
        let file = try await from.exportLibrary()
        #expect(file.pathExtension == "voxtlibrary")
        #expect(try !Data(contentsOf: file).contains(Data("sk-secret".utf8)), "a key left the device")

        let to = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        await to.loadCatalogues()
        await to.openLibrary(file)
        #expect(to.settings.languageModel.preset != "deepseek", "taken before the user said yes")
        #expect(to.pendingLibrarySummary.contains("DeepSeek"))
        to.confirmLibrary()

        #expect(to.settings.languageModel.preset == "deepseek" && to.settings.transcribe.prompt == "keep my tone")
        #expect(to.settings.general.mainLanguage == "zh")
        #expect(to.settings.speech.engine == .remote && to.settings.speech.preset == "aliyun")
        #expect(to.settings.dictionary.terms.map(\.term) == ["SGLang"] && to.settings.snippets.count == 1)
        #expect(to.languageModelNeedsKey)
        #expect(to.libraryMessage?.contains("DeepSeek") == true, "\(to.libraryMessage ?? "")")
    }

    /// A file snippet whose trigger is one of this iPhone's to dictation
    /// (case, spaces, punctuation aside) updates it, as on the Mac.
    @Test func aSnippetMatchesAsDictationDoes() async throws {
        let from = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        from.settings.snippets = [Snippet(trigger: "My Email!", text: "new@example.com")]
        let file = try await from.exportLibrary()
        let to = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        to.settings.snippets = [Snippet(trigger: "my email", text: "old@example.com")]
        await to.openLibrary(file)
        to.confirmLibrary()
        #expect(to.settings.snippets.map(\.trigger) == ["my email"] && to.settings.snippets.first?.text == "new@example.com")
    }

    /// An import whose settings do not reach the disk says so.
    @Test func anImportThatCannotSaveSaysSo() throws {
        let dir = scratchDirectory()
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, saveDelay: .zero, microphoneAllowed: { true })
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: dir.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: dir.path) }
        var l = Library()
        l.mainLanguage = "ja"
        m.pendingLibrary = l
        m.confirmLibrary()
        #expect(m.libraryMessage?.hasPrefix("Could not import the settings") == true, "\(m.libraryMessage ?? "")")
        #expect(m.settings.general.mainLanguage != "ja")
    }

    /// A Keychain that refuses a key does not undo the import: the
    /// settings on screen are those on disk, and the message says which key failed.
    @Test func aRefusedKeyLeavesTheImportWhole() throws {
        let keys = RefusingKeyStore()
        let m = AppModel(core: FakeCore(), keys: keys, recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        var l = Library()
        l.mainLanguage = "ja"
        l.languageModel = CoreProvider(preset: "deepseek")
        l.keys = ["llm.deepseek": "sk-1"]
        m.pendingLibrary = l
        m.confirmLibrary()
        #expect(m.settings.general.mainLanguage == "ja")
        #expect(m.libraryMessage?.contains("Imported the settings") == true && m.libraryMessage?.contains("Could not save an API key") == true, "\(m.libraryMessage ?? "")")
    }

    /// Exports run one at a time: the second, while the first writes, is refused.
    @Test func exportsDoNotOverlap() async throws {
        let m = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        let first = Task { try await m.exportLibrary() }
        let second = Task { try await m.exportLibrary() }
        let done = [await first.result, await second.result].filter { if case .success = $0 { true } else { false } }
        #expect(done.count == 1)
        #expect(!m.exportingLibrary)
    }

    /// A Mac language model the iPhone cannot use (ChatGPT sign-in) leaves
    /// the iPhone's and says why.
    @Test func aSignInLanguageModelStaysOnTheMac() {
        var s = AppSettings()
        var l = Library()
        l.skipped = [Library.signInLanguageModel]
        let r = s.apply(l)
        #expect(r.keptLanguageModel && s.languageModel == AppSettings().languageModel)
    }

    /// With "Include API keys" the keys of the services set up travel too;
    /// the importing iPhone saves those it lacks and keeps its own.
    @Test func keysTravelOnlyWhenIncluded() async throws {
        let from = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        from.settings.languageModel = .init(preset: "deepseek", model: "deepseek-chat")
        from.settings.speech.engine = .remote
        from.settings.speech.preset = "openai"
        _ = from.saveKey("sk-llm", for: "llm.deepseek")
        _ = from.saveKey("sk-asr", for: KeyAccount.speech)
        let file = try await from.exportLibrary(includeKeys: true)
        #expect(try Data(contentsOf: file).contains(Data("sk-llm".utf8)))

        let keys = MemoryKeyStore()
        try keys.setKey("sk-mine", for: KeyAccount.speech)
        let to = AppModel(core: VoxtCore(), keys: keys, recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        await to.loadCatalogues()
        await to.openLibrary(file)
        to.confirmLibrary()
        #expect(keys.key("llm.deepseek") == "sk-llm")
        #expect(keys.key(KeyAccount.speech) == "sk-mine", "this iPhone's own key was replaced")
        #expect(!to.languageModelNeedsKey)
        #expect(to.libraryMessage?.contains("Added 1 API key from") == true, "\(to.libraryMessage ?? "")")
    }

    /// A service this iPhone keeps a key for keeps its address (its usual
    /// one if it is not the service in use): a file must not send the key
    /// elsewhere. Without a key the file's address comes in. Empty values
    /// keep this iPhone's; keys come only for the services set up.
    @Test func applyKeepsKeyedAddressesFilledValuesAndKnownAccounts() throws {
        var l = Library()
        l.languageModel = CoreProvider(preset: "openai", baseURL: "https://elsewhere.example/v1", model: "gpt-5")
        l.speech = SpeechProvider(preset: "groq", endpoint: "https://elsewhere.example/v1")

        // In use here, with a key: its address stays.
        var s = AppSettings()
        s.languageModel = .init(preset: "openai", baseURL: "https://mine.example/v1", model: "gpt-4.1")
        s.transcribe.prompt = "keep my tone"
        s.dictionary.notes = "names"
        _ = s.apply(l, hasKey: { _ in true })
        #expect(s.languageModel.baseURL == "https://mine.example/v1" && s.languageModel.model == "gpt-5")
        #expect(s.transcribe.prompt == "keep my tone" && s.dictionary.notes == "names")

        // Switched away from, its key left; speech on the device, a remote key left.
        s = AppSettings()
        s.languageModel = .init(preset: "deepseek", baseURL: "", model: "")
        s.speech.engine = .onDevice
        _ = s.apply(l, hasKey: { $0 == "llm.openai" || $0 == "asr.groq" })
        #expect(s.languageModel.baseURL == "" && s.speech.endpoint == "")

        // A new iPhone, no keys: the Mac's relay address comes in.
        s = AppSettings()
        _ = s.apply(l)
        #expect(s.languageModel.baseURL == "https://elsewhere.example/v1" && s.speech.endpoint == "https://elsewhere.example/v1")

        let keys = MemoryKeyStore()
        let m = AppModel(core: FakeCore(), keys: keys, recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        l.keys = ["llm.openai": "sk-1", "llm.other": "sk-2"]
        try keys.setKey("sk-mine", for: "asr.groq")
        m.pendingLibrary = l
        #expect(m.pendingLibrarySummary.contains("https://elsewhere.example/v1"), "no openai key here: the file's address")
        #expect(m.pendingLibrarySummary.components(separatedBy: "elsewhere.example").count == 2, "the keyed speech service keeps its usual address")
        m.pendingLibrary = nil
        try keys.setKey(nil, for: "asr.groq")
        let r = try m.applyLibrary(l)
        #expect(r.keys == 1 && keys.key("llm.openai") == "sk-1" && keys.key("llm.other") == nil)
        #expect(m.settings.languageModel.baseURL == "https://elsewhere.example/v1", "no key here before the file's")
    }

    @Test func aFileThatIsNotALibrarySaysSo() async throws {
        let bad = scratchDirectory().appendingPathComponent("x.voxtlibrary")
        try Data("not a database".utf8).write(to: bad)
        let m = AppModel(core: VoxtCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        let before = m.settings
        await m.openLibrary(bad)
        #expect(m.settings == before)
        #expect(m.libraryMessage?.isEmpty == false)
    }
}
