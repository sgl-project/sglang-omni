import Foundation
import Testing
@testable import VoxtKit

@Suite struct ChineseScriptTests {
    /// The cases of internal/lang's TestChineseScript.
    @Test(arguments: [
        ("zh", ["zh-Hans-US", "en-US"], ChineseScript.simplified),
        ("zh", ["en-US", "zh-Hant-TW"], .traditional),
        ("zh", ["zh-TW"], .traditional),
        ("zh", ["zh-HK"], .traditional),
        ("zh", ["zh-CN"], .simplified),
        ("zh", ["en-US", "zh-Hans"], .simplified),
        ("zh", ["en-US", "en"], nil),
        ("zh", [], nil),
        ("zh-Hant", ["zh-Hans-CN"], .traditional),
        ("zh-Hans", ["zh-Hant-TW"], .simplified),
        ("yue", ["zh-Hant-HK"], nil),  // as recognised
        ("en", ["zh-Hans-CN"], nil),
        ("ja", ["zh-Hant-TW"], nil),
        ("", ["zh-Hans-CN"], nil),
    ] as [(String, [String], ChineseScript?)])
    func theScriptIsTheMainLanguagesThenTheReaders(main: String, reads: [String], want: ChineseScript?) {
        #expect(ChineseScript(main: main, reads: reads) == want)
    }

    @Test func theMainLanguageKeepsTheDevicesScript() {
        var s = AppSettings()
        #expect(s.mainLanguage(preferred: ["zh-Hant-TW"]) == "zh-Hant")
        #expect(s.mainLanguage(preferred: ["zh-Hans-CN", "zh-Hant-TW"]) == "zh-Hans")
        #expect(s.mainLanguage(preferred: ["yue-Hant-HK"]) == "yue")
        #expect(s.mainLanguage(preferred: ["en-US", "zh-Hant-TW"]) == "en")
        s.general.mainLanguage = "zh"
        #expect(s.mainLanguage(preferred: ["en-US", "zh-Hant-TW"]) == "zh-Hant")
        #expect(s.mainLanguage(preferred: ["en-US"]) == "zh")
        #expect(s.chineseScript(preferred: ["en-US"]) == nil)
        s.general.language = "zh-Hans"  // an English iPhone with Voxt in Chinese
        #expect(s.chineseScript(preferred: ["en-US"]) == .simplified)
    }

    @Test func theChoiceIsStoredInTheMainLanguage() throws {
        let store = SettingsStore(directory: scratchDirectory())
        var s = AppSettings()
        s.writeChinese(in: .simplified, preferred: ["zh-Hant-TW"])
        try store.save(s)
        s = store.load()
        #expect(s.general.mainLanguage == "zh-Hans" && s.mainLanguageCode == "zh")
        #expect(s.chineseScript(preferred: ["zh-Hant-TW"]) == .simplified)

        s.writeChinese(in: .traditional, preferred: [])
        s.mainLanguageCode = "zh"
        #expect(s.general.mainLanguage == "zh-Hant")
        s.mainLanguageCode = "yue"
        #expect(s.general.mainLanguage == "yue" && s.chineseScript(preferred: ["zh-Hant-TW"]) == nil)
        s.mainLanguageCode = "en"
        #expect(s.general.mainLanguage == "en" && s.chineseScript(preferred: ["zh-Hant-TW"]) == nil)
        s.writeChinese(in: .traditional, preferred: ["zh-Hant-TW"])
        #expect(s.general.mainLanguage == "en")
        s.mainLanguageCode = ""
        #expect(s.general.mainLanguage.isEmpty)
    }

    @Test(arguments: [("zh-Hant", "zh-TW"), ("zh-Hans", "zh-CN")])
    func appleRecognisesInTheChosenScript(language: String, want: String) {
        for device in ["en_US", "zh_CN", "zh_Hant_TW"] {
            #expect(AppleSpeechEngine.localeIdentifier(language, current: Locale(identifier: device)) == want)
        }
    }

    @Test func aLocaleAppleLacksFallsBackToItsLanguage() {
        let supported: Set<Locale> = [Locale(identifier: "zh-CN"), Locale(identifier: "zh-HK"), Locale(identifier: "en-US")]
        let us = Locale(identifier: "en_US")
        #expect(AppleSpeechEngine.resolveLocale("zh-Hant", current: us, supported: supported).identifier == "zh-CN")
        #expect(AppleSpeechEngine.joinTranscriptParts(["第一段。", "第二段。"], language: "zh-Hant") == "第一段。第二段。")
    }

    @Test func aRemoteServiceIsAskedForTheScript() async throws {
        let core = FakeCore()
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.general.mainLanguage = "zh-Hant"
        let make = SessionEnvironment.speechEngine(core: core, scratch: scratchDirectory())
        let input = SpeechInput(recording: Recording(samples: [0, 0]), language: nil, terms: [])
        _ = try await make(settings, MemoryKeyStore([:])).transcribe(input)
        settings.general.mainLanguage = "en"
        _ = try await make(settings, MemoryKeyStore([:])).transcribe(input)
        #expect(core.speechRequests.map(\.script) == ["zh-Hant", nil])
    }

    @Test func theAppsOwnEnginesAreWrittenInTheScript() {
        let make = SessionEnvironment.speechEngine(core: FakeCore(), scratch: scratchDirectory())
        for engine in [SpeechEngineKind.onDevice, .localANE, .local] {
            var settings = AppSettings()
            settings.speech.engine = engine
            settings.general.mainLanguage = "zh-Hant"
            #expect((make(settings, MemoryKeyStore([:])) as? ScriptedSpeechEngine)?.script == .traditional)
            settings.general.mainLanguage = "en"
            #expect(!(make(settings, MemoryKeyStore([:])) is ScriptedSpeechEngine))
        }
    }

    /// Through the real Go core: what Apple or the local models recognised,
    /// in the batch and live, partials included.
    @Test func recognisedTextIsWrittenByTheCore() async throws {
        let live = LiveFake()
        let engine = ScriptedSpeechEngine(base: live, core: VoxtCore(), script: .traditional)
        let recording = Recording(samples: [0, 0])
        #expect(try await engine.transcribe(SpeechInput(recording: recording, language: "zh-Hant", terms: [])) == "請發報告。")
        let terms = [Term(term: "台積電")]
        live.text = "请问台积电"
        #expect(try await engine.transcribe(SpeechInput(recording: recording, language: nil, terms: terms)) == "請問台積電")

        live.text = "请发报告。"
        let session = try #require(try await engine.startStreaming(language: "zh-Hant", terms: []))
        let (partials, feed) = AsyncStream.makeStream(of: String.self)
        session.setPartialHandler { feed.yield($0) }
        var heard = partials.makeAsyncIterator()
        live.hear("请发")
        #expect(await heard.next() == "請發")
        #expect(try await session.finish() == "請發報告。")
    }

    /// Japanese in kanji alone keeps its characters when the engine tells the language.
    @Test func japaneseStaysAsRecognised() async throws {
        let live = LiveFake()
        (live.text, live.spokenLanguage) = ("日本語", "Japanese")
        let engine = ScriptedSpeechEngine(base: live, core: VoxtCore(), script: .simplified)
        #expect(try await engine.transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])) == "日本語")
        let session = try #require(try await engine.startStreaming(language: nil, terms: []))
        #expect(try await session.finish() == "日本語")
        live.spokenLanguage = "Chinese"
        #expect(try await session.finish() == "日本语")
        #expect(SpokenLanguage.common(["Japanese", "Japanese"]) == "Japanese")
        #expect(SpokenLanguage.common(["Japanese", "Chinese"]) == nil)
        #expect(SpokenLanguage.common(["Japanese", nil]) == nil)
    }

    @Test func textStaysAsRecognisedWhenTheCoreFails() async throws {
        struct Failing: CoreService {
            func writeScript(_ request: ScriptRequest) async throws -> ScriptResult { throw CoreError(code: "internal", message: "x") }
            func process(_ request: ProcessRequest) async throws -> ProcessResult { throw CoreError(code: "internal", message: "x") }
            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { throw CoreError(code: "internal", message: "x") }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 0) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 0) }
            func presets() async throws -> [Preset] { [] }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
        }
        let engine = ScriptedSpeechEngine(base: LiveFake(), core: Failing(), script: .traditional)
        #expect(try await engine.transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])) == "请发报告。")
    }

    /// The core a local-model build uses forwards the call.
    @Test func theSwitchingCoreWritesTheScript() async throws {
        let core = LocalSwitchCore(base: VoxtCore(), settings: { AppSettings() })
        #expect(try await core.writeScript(ScriptRequest(text: "發報告", script: "zh-Hans")).text == "发报告")
    }
}

/// A live engine and its session in one: hear() is what it recognised so far.
private final class LiveFake: StreamingSpeechEngine, StreamingSpeechSession, @unchecked Sendable {
    var text = "请发报告。"
    var spokenLanguage: String?
    private var onPartial: (@Sendable (String) -> Void)?

    func hear(_ partial: String) {
        onPartial?(partial)
    }

    func transcribe(_ input: SpeechInput) async throws -> String {
        input.spoken.note(spokenLanguage)
        return text
    }

    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? { self }
    func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) { self.onPartial = onPartial }
    func append(_ samples: ArraySlice<Float>) async throws {}
    func finish() async throws -> String { text }
    func cancel() async {}
}
