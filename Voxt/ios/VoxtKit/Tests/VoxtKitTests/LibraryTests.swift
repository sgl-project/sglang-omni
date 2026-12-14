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

    /// A file cannot move a service this iPhone uses to another address
    /// (its key would go there), nor clear what it leaves empty, nor plant
    /// a key for a service the settings do not use.
    @Test func applyKeepsAddressFilledValuesAndKnownAccounts() throws {
        var s = AppSettings()
        s.languageModel = .init(preset: "openai", baseURL: "", model: "gpt-4.1")
        s.transcribe.prompt = "keep my tone"
        s.dictionary.notes = "names"
        var l = Library()
        l.languageModel = CoreProvider(preset: "openai", baseURL: "https://elsewhere.example/v1", model: "gpt-5")
        _ = s.apply(l)
        #expect(s.languageModel.baseURL == "" && s.languageModel.model == "gpt-5")
        #expect(s.transcribe.prompt == "keep my tone" && s.dictionary.notes == "names")

        let keys = MemoryKeyStore()
        let m = AppModel(core: FakeCore(), keys: keys, recorder: FakeRecorder(), directory: scratchDirectory(), saveDelay: .zero, microphoneAllowed: { true })
        l.keys = ["llm.openai": "sk-1", "llm.other": "sk-2"]
        let r = try m.applyLibrary(l)
        #expect(r.keys == 1 && keys.key("llm.openai") == "sk-1" && keys.key("llm.other") == nil)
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
