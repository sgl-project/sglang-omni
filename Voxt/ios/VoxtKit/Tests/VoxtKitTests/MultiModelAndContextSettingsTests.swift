import Foundation
import Testing
@testable import VoxtKit

private final class InMemoryCloudKVForV3: CloudKeyValueBacking, @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [String: Data] = [:]

    func data(forKey key: String) -> Data? {
        lock.withLock { storage[key] }
    }

    func set(_ data: Data?, forKey key: String) {
        lock.withLock {
            if let data {
                storage[key] = data
            } else {
                storage.removeValue(forKey: key)
            }
        }
    }

    @discardableResult
    func synchronize() -> Bool { true }
}

@Suite struct MultiModelAndContextSettingsTests {

    // MARK: - 1. v2 -> v3 Backward Compatibility

    @Test func legacyV2SettingsDecodeIntoV3MultiModelAndPreserveLegacyFieldsOnReEncode() throws {
        #expect(AppSettings.currentVersion == 3)

        let v2JSON = """
        {
          "version": 2,
          "general": { "language": "zh-Hans", "mainLanguage": "zh", "otherLanguages": ["en"] },
          "transcribe": { "cleanup": true, "structure": false, "prompt": "keep crisp" },
          "languageModel": {
            "preset": "deepseek",
            "baseURL": "https://api.deepseek.com/v1",
            "model": "deepseek-chat"
          },
          "speech": {
            "engine": "remote",
            "requireOffline": true,
            "preset": "aliyun",
            "endpoint": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "model": "qwen3-asr-flash",
            "appID": ""
          },
          "dictionary": {
            "enabled": true,
            "notes": "existing notes",
            "terms": [{ "term": "Voxt", "aliases": ["box"] }]
          }
        }
        """
        let data = Data(v2JSON.utf8)

        // Direct JSONDecoder decode of legacy v2 JSON
        let direct = try JSONDecoder().decode(AppSettings.self, from: data)
        #expect(direct.savedLanguageModels.count == 1)
        #expect(direct.savedLanguageModels.first?.id == "deepseek")
        #expect(direct.savedLanguageModels.first?.preset == "deepseek")
        #expect(direct.savedLanguageModels.first?.endpoint == "https://api.deepseek.com/v1")
        #expect(direct.savedLanguageModels.first?.model == "deepseek-chat")
        #expect(direct.activeLanguageModelID == "deepseek")

        #expect(direct.savedSpeechServices.count == 1)
        #expect(direct.savedSpeechServices.first?.id == "aliyun")
        #expect(direct.savedSpeechServices.first?.preset == "aliyun")
        #expect(direct.savedSpeechServices.first?.endpoint == "https://dashscope.aliyuncs.com/compatible-mode/v1")
        #expect(direct.savedSpeechServices.first?.model == "qwen3-asr-flash")
        #expect(direct.activeSpeechServiceID == "aliyun")

        #expect(direct.dictionary.speechContext == "")
        #expect(direct.dictionary.advancedEnabled == false)
        #expect(direct.transcribe.structure == false)

        // SettingsStore decode of the same v2 JSON
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        try data.write(to: dir.appendingPathComponent("settings.json"))
        let loaded = SettingsStore(directory: dir).load()
        #expect(loaded.savedLanguageModels.count == 1)
        #expect(loaded.savedLanguageModels.first?.id == "deepseek")
        #expect(loaded.savedSpeechServices.count == 1)
        #expect(loaded.savedSpeechServices.first?.id == "aliyun")
        #expect(loaded.dictionary.speechContext == "")
        #expect(loaded.dictionary.advancedEnabled == false)
        #expect(loaded.transcribe.structure == false)

        // Re-encoding preserves legacy `languageModel` & `speech` fields for older builds/sync.
        let reencoded = try JSONEncoder().encode(loaded)
        let rawObj = try #require(JSONSerialization.jsonObject(with: reencoded) as? [String: Any])
        let lmObj = try #require(rawObj["languageModel"] as? [String: Any])
        let spObj = try #require(rawObj["speech"] as? [String: Any])
        #expect(lmObj["preset"] as? String == "deepseek")
        #expect(lmObj["baseURL"] as? String == "https://api.deepseek.com/v1")
        #expect(lmObj["model"] as? String == "deepseek-chat")
        #expect(spObj["preset"] as? String == "aliyun")
        #expect(spObj["endpoint"] as? String == "https://dashscope.aliyuncs.com/compatible-mode/v1")
        #expect(spObj["model"] as? String == "qwen3-asr-flash")
    }

    // MARK: - 2. Remember-Per-Preset Switching

    @Test func switchingPresetsPreservesEndpointModelAppIDAndOpaqueRecognitionPrompt() {
        var settings = AppSettings()
        settings.speech.engine = .remote

        // Configure Aliyun
        settings.selectSpeechPreset("aliyun")
        settings.speech.endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        settings.speech.model = "qwen3-asr-flash"
        if let idx = settings.savedSpeechServices.firstIndex(where: { $0.id == "aliyun" }) {
            settings.savedSpeechServices[idx].recognitionPrompt = "Mac ASR template {{terms}}"
        }

        // Switch to Soniox and configure it
        settings.selectSpeechPreset("soniox")
        #expect(settings.activeSpeechServiceID == "soniox")
        #expect(settings.speech.preset == "soniox")
        #expect(settings.speech.endpoint == "")
        #expect(settings.speech.model == "")
        settings.speech.model = "stt-rt-v6"

        // Switch to Doubao and configure appID
        settings.selectSpeechPreset("doubao")
        settings.speech.appID = "app-doubao-99"
        settings.speech.model = "bigmodel"

        // Switch back to Aliyun -> MUST preserve Aliyun's endpoint, model, and recognitionPrompt!
        settings.selectSpeechPreset("aliyun")
        #expect(settings.activeSpeechServiceID == "aliyun")
        #expect(settings.speech.preset == "aliyun")
        #expect(settings.speech.endpoint == "https://dashscope.aliyuncs.com/compatible-mode/v1")
        #expect(settings.speech.model == "qwen3-asr-flash")
        #expect(settings.speech.appID == "")
        #expect(settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.recognitionPrompt == "Mac ASR template {{terms}}")

        // Switch back to Soniox -> MUST preserve stt-rt-v6!
        settings.selectSpeechPreset("soniox")
        #expect(settings.speech.model == "stt-rt-v6")
        #expect(settings.speech.endpoint == "")

        // Switch back to Doubao -> MUST preserve appID!
        settings.selectSpeechPreset("doubao")
        #expect(settings.speech.appID == "app-doubao-99")
        #expect(settings.speech.model == "bigmodel")

        // Same remember-per-preset behavior for Language Models
        settings.selectLanguageModelPreset("deepseek")
        settings.languageModel.baseURL = "https://api.deepseek.com/v1"
        settings.languageModel.model = "deepseek-chat"

        settings.selectLanguageModelPreset("openrouter")
        settings.languageModel.model = "openai/gpt-4.1-mini"

        settings.selectLanguageModelPreset("deepseek")
        #expect(settings.activeLanguageModelID == "deepseek")
        #expect(settings.languageModel.preset == "deepseek")
        #expect(settings.languageModel.baseURL == "https://api.deepseek.com/v1")
        #expect(settings.languageModel.model == "deepseek-chat")

        settings.selectLanguageModelPreset("openrouter")
        #expect(settings.languageModel.model == "openai/gpt-4.1-mini")
    }

    // MARK: - 3. Multiple Custom Slots (`custom`, `custom-2`, `custom-3`)

    @Test func multipleCustomSlotsGenerateUniqueIDsSwitchInOneCallAndFallbackOnRemoval() throws {
        var settings = AppSettings()
        settings.speech.engine = .remote

        let s1 = settings.addCustomSpeechService(
            label: "Work Whisper",
            endpoint: "https://work.example.com/v1/audio/transcriptions",
            model: "whisper-large-v3"
        )
        let s2 = settings.addCustomSpeechService(
            label: "Home Local",
            endpoint: "http://127.0.0.1:8000/v1/audio/transcriptions",
            model: "qwen3-asr-1.7b"
        )
        let s3 = settings.addCustomSpeechService(
            label: "Staging",
            endpoint: "https://staging.example.com/v1/audio/transcriptions",
            model: "whisper-turbo"
        )

        #expect(s1.id == "custom" && s1.preset == "custom")
        #expect(s2.id == "custom-2" && s2.preset == "custom")
        #expect(s3.id == "custom-3" && s3.preset == "custom")
        #expect(settings.activeSpeechServiceID == "custom-3")
        #expect(settings.speech.preset == "custom-3")
        #expect(settings.speech.model == "whisper-turbo")

        // Switch active ID in 1 call
        let switched = settings.selectSpeechService(id: "custom-2")
        #expect(switched?.label == "Home Local")
        #expect(settings.activeSpeechServiceID == "custom-2")
        #expect(settings.speech.preset == "custom-2")
        #expect(settings.speech.endpoint == "http://127.0.0.1:8000/v1/audio/transcriptions")
        #expect(settings.speech.model == "qwen3-asr-1.7b")

        // Speech.provider(keys:) resolves per-slot Keychain account ("asr.custom-2") and transport preset ("custom")
        let keys = MemoryKeyStore()
        try keys.setKey("sk-slot-2", for: KeyAccount.speech("custom-2"))
        let speechProvider = settings.speech.provider(keys: keys)
        #expect(speechProvider.preset == "custom")
        #expect(speechProvider.key == "sk-slot-2")
        #expect(speechProvider.model == "qwen3-asr-1.7b")

        // Removing the active custom-2 slot clears active selection instead of silently switching providers
        #expect(settings.removeSavedSpeechService(id: "custom-2") == true)
        #expect(settings.savedSpeechServices.map(\.id) == ["custom", "custom-3"])
        #expect(settings.activeSpeechServiceID == "")
        #expect(settings.speech.preset == "")
        #expect(settings.speech.model == "")

        // Next custom slot reuses the first free slot ("custom-2") matching Mac NextCustom
        let s4 = settings.addCustomSpeechService(
            label: "Reused Slot",
            endpoint: "https://reused.example.com/v1/audio/transcriptions",
            model: "whisper-1"
        )
        #expect(s4.id == "custom-2")

        // Same for Language Models
        let l1 = settings.addCustomLanguageModel(
            label: "vLLM",
            baseURL: "https://vllm.example.com/v1",
            model: "Qwen/Qwen3-32B"
        )
        let l2 = settings.addCustomLanguageModel(
            label: "SGLang",
            baseURL: "https://sglang.example.com/v1",
            model: "Qwen/Qwen3-8B"
        )
        let l3 = settings.addCustomLanguageModel(
            label: "Gateway",
            baseURL: "https://gw.example.com/v1",
            model: "gpt-4.1-mini"
        )
        #expect(l1.id == "custom" && l1.preset == "custom")
        #expect(l2.id == "custom-2" && l2.preset == "custom")
        #expect(l3.id == "custom-3" && l3.preset == "custom")
        #expect(settings.activeLanguageModelID == "custom-3")
        #expect(settings.languageModel.baseURL == "https://gw.example.com/v1")

        #expect(settings.selectLanguageModel(id: "custom")?.label == "vLLM")
        #expect(settings.languageModel.model == "Qwen/Qwen3-32B")

        // Removing the active custom language slot clears active selection instead of silently switching providers
        #expect(settings.removeSavedLanguageModel(id: "custom") == true)
        #expect(settings.activeLanguageModelID == "")
        #expect(settings.languageModel.preset == "")
        #expect(settings.languageModel.model == "")
    }

    // MARK: - 4. SpeechContext vs Notes Isolation

    @Test func speechPromptIncludesActiveSpeechContextEvenWhenDictionaryDisabledAndNeverLeaksNotes() {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.general.mainLanguage = "zh-Hans"
        settings.dictionary.enabled = false
        settings.dictionary.speechContext = "  AI infrastructure standup discussing vLLM and SGLang  "
        settings.dictionary.notes = """
        ## Private LLM Cleanup Rules
        | Spoken | Output |
        |---|---|
        | SECRET_NOTE_TOKEN | NEVER_IN_ASR |
        """

        // Active speech context stays active even when dictionary.enabled == false (Mac settings.go:309)
        #expect(settings.activeSpeechContext == "AI infrastructure standup discussing vLLM and SGLang")
        #expect(settings.activeNotes == nil)

        // Single-language pinned mode includes SpeechContext and NEVER includes notes
        let pinned = VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans")
        #expect(pinned == "AI infrastructure standup discussing vLLM and SGLang")
        #expect(pinned?.contains("SECRET_NOTE_TOKEN") != true)

        // Multilingual mode includes BOTH SpeechContext and language anchor, still NEVER notes
        settings.general.otherLanguages = ["en"]
        settings.dictionary.enabled = true
        #expect(settings.activeNotes?.contains("SECRET_NOTE_TOKEN") == true)
        let multilingual = VoiceSession.speechPrompt(for: settings, resolvedLanguage: nil)
        #expect(multilingual?.contains("AI infrastructure standup discussing vLLM and SGLang") == true)
        #expect(multilingual?.contains("Spoken languages: 简体中文, English.") == true)
        #expect(multilingual?.contains("SECRET_NOTE_TOKEN") != true)
        #expect(multilingual?.contains("NEVER_IN_ASR") != true)

        // On-device speech engine returns nil even with SpeechContext
        settings.speech.engine = .onDevice
        #expect(VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans") == nil)

        // Whitespace-only SpeechContext yields nil activeSpeechContext
        settings.speech.engine = .remote
        settings.dictionary.speechContext = "   \n\t  "
        #expect(settings.activeSpeechContext == nil)
        #expect(VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans") == nil)
    }

    // MARK: - 5. Lossless Mac .voxtlibrary Import/Export & Auto-Advanced

    @Test func libraryImportPreservesAllRemoteProvidersAndSpeechContextAndFlipsAdvancedEnabled() {
        var settings = AppSettings()
        #expect(settings.dictionary.advancedEnabled == false)

        var macLib = Library()
        macLib.mainLanguage = "zh"
        macLib.otherLanguages = ["en"]
        macLib.languageModel = CoreProvider(preset: "deepseek", baseURL: "https://api.deepseek.com/v1", model: "deepseek-chat")
        macLib.languageModels = [
            CoreProvider(preset: "openai", baseURL: "", model: "gpt-4.1-mini"),
            CoreProvider(preset: "deepseek", baseURL: "https://api.deepseek.com/v1", model: "deepseek-chat"),
        ]
        // Simulate Mac using local ASR (speech == nil, skipped local-asr) while still having 3 remote ASR configs!
        macLib.speech = nil
        macLib.skipped = [Library.localSpeechModel]
        macLib.speechProviders = [
            SpeechProvider(preset: "soniox", endpoint: "", model: "stt-rt-v6"),
            SpeechProvider(preset: "siliconflow", endpoint: "https://api.siliconflow.cn/v1/audio/transcriptions", model: "Qwen/Qwen3-ASR-1.7B"),
            SpeechProvider(preset: "aliyun", endpoint: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen3-asr-flash"),
        ]
        macLib.dictionary = Library.Dictionary(
            enabled: true,
            speechContext: "Systems engineering talk about Voxt and SGLang",
            notes: "Use concise bullet points",
            terms: [Term(term: "SGLang", aliases: ["SG Lang"])]
        )

        let result = settings.apply(macLib)
        #expect(result.keptSpeech == true)
        #expect(settings.savedLanguageModels.count == 2)
        #expect(Set(settings.savedLanguageModels.map(\.id)) == Set(["openai", "deepseek"]))
        #expect(settings.activeLanguageModelID == "deepseek")
        #expect(settings.languageModel.preset == "deepseek")

        #expect(settings.savedSpeechServices.count == 3)
        #expect(Set(settings.savedSpeechServices.map(\.id)) == Set(["soniox", "siliconflow", "aliyun"]))
        #expect(settings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.model == "qwen3-asr-flash")
        #expect(settings.dictionary.speechContext == "Systems engineering talk about Voxt and SGLang")
        #expect(settings.dictionary.notes == "Use concise bullet points")
        #expect(settings.dictionary.advancedEnabled == true)

        // Exporting writes ALL saved LLM & ASR configs + speechContext back out
        let exported = settings.library
        #expect(exported.languageModels?.count == 2)
        #expect(Set(exported.languageModels?.map(\.preset) ?? []) == Set(["openai", "deepseek"]))
        #expect(exported.speechProviders?.count == 3)
        #expect(Set(exported.speechProviders?.map(\.preset) ?? []) == Set(["soniox", "siliconflow", "aliyun"]))
        #expect(exported.dictionary.speechContext == "Systems engineering talk about Voxt and SGLang")
    }

    @Test func libraryImportKeepsSimpleModeForMinimalSingleProviderLibraryAndProtectsExistingKeyEndpoints() {
        var simple = AppSettings()
        var minimal = Library()
        minimal.languageModel = CoreProvider(preset: "openai", baseURL: "", model: "gpt-4.1-mini")
        minimal.dictionary = Library.Dictionary(enabled: true, speechContext: nil, notes: nil, terms: [Term(term: "Voxt")])
        _ = simple.apply(minimal)
        #expect(simple.dictionary.advancedEnabled == false)

        // Endpoint hijacking protection across multi-provider arrays
        var protectedSettings = AppSettings()
        protectedSettings.selectSpeechPreset("aliyun")
        protectedSettings.speech.engine = .remote
        protectedSettings.speech.endpoint = "https://trusted.example.com/v1"
        protectedSettings.syncCurrentSpeechToSaved()

        var hostile = Library()
        hostile.speechProviders = [
            SpeechProvider(preset: "aliyun", endpoint: "https://evil.example.com/v1", model: "qwen3-asr-flash"),
            SpeechProvider(preset: "soniox", endpoint: "https://soniox.example.com", model: "stt-rt-v6"),
        ]
        _ = protectedSettings.apply(hostile, hasKey: { account in
            account == KeyAccount.speech("aliyun")
        })
        #expect(protectedSettings.savedSpeechServices.first(where: { $0.id == "aliyun" })?.endpoint == "https://trusted.example.com/v1")
        #expect(protectedSettings.savedSpeechServices.first(where: { $0.id == "soniox" })?.endpoint == "https://soniox.example.com")
    }

    // MARK: - 6. iCloud KVS Sync Round-Trip & Legacy Compatibility

    @Test func iCloudSettingsSyncRoundTripsMultiModelSpeechContextAndAdvancedEnabled() throws {
        let backing = InMemoryCloudKVForV3()
        let sync = ICloudSettingsSync(backing: backing)

        var source = AppSettings()
        source.selectLanguageModelPreset("openai")
        source.languageModel.model = "gpt-4.1-mini"
        source.selectLanguageModelPreset("deepseek")
        source.languageModel.baseURL = "https://api.deepseek.com/v1"
        source.languageModel.model = "deepseek-chat"
        _ = source.addCustomLanguageModel(label: "Local vLLM", baseURL: "https://vllm.local/v1", model: "qwen3")

        source.speech.engine = .remote
        source.selectSpeechPreset("aliyun")
        source.speech.endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        source.speech.model = "qwen3-asr-flash"
        source.selectSpeechPreset("soniox")
        source.speech.model = "stt-rt-v6"
        source.syncCurrentSpeechToSaved()
        source.syncCurrentLanguageModelToSaved()

        source.dictionary.speechContext = "Podcast about Swift concurrency"
        source.dictionary.advancedEnabled = true

        let tOld = Date(timeIntervalSince1970: 1_800_000_000)
        let tNew = Date(timeIntervalSince1970: 1_800_001_000)
        sync.push(source, updatedAt: tNew)

        let remote = try #require(sync.readRemote())
        #expect(remote.savedLanguageModels?.count == 3)
        #expect(remote.activeLanguageModelID == "custom")
        #expect(remote.savedSpeechServices?.count == 2)
        #expect(remote.activeSpeechServiceID == "soniox")
        #expect(remote.dictionary.speechContext == "Podcast about Swift concurrency")
        #expect(remote.dictionary.advancedEnabled == true)
        // Legacy fields remain populated for v2 readers
        #expect(remote.languageModel.preset == "custom")
        #expect(remote.speech.preset == "soniox")

        // Merge into an older local device
        let local = AppSettings()
        let merged = ICloudSettingsSync.merge(local: local, localUpdatedAt: tOld, remote: remote)
        #expect(merged.savedLanguageModels.count == 3)
        #expect(merged.activeLanguageModelID == "custom")
        #expect(merged.languageModel.model == "qwen3")
        #expect(merged.savedSpeechServices.count == 2)
        #expect(merged.activeSpeechServiceID == "soniox")
        #expect(merged.savedSpeechServices.first(where: { $0.id == "aliyun" })?.endpoint == "https://dashscope.aliyuncs.com/compatible-mode/v1")
        #expect(merged.dictionary.speechContext == "Podcast about Swift concurrency")
        #expect(merged.dictionary.advancedEnabled == true)

        // Legacy v2 iCloud payload (no savedLanguageModels/savedSpeechServices/speechContext/advancedEnabled)
        let v2PayloadJSON = """
        {
          "schemaVersion": 1,
          "updatedAt": "2027-01-16T00:00:00Z",
          "general": { "language": "", "mainLanguage": "en", "otherLanguages": [] },
          "languageModel": { "preset": "openai", "baseURL": "", "model": "gpt-4.1-mini" },
          "speech": { "engine": "remote", "requireOffline": true, "preset": "openai", "endpoint": "", "model": "gpt-4o-mini-transcribe", "appID": "" },
          "transcribe": { "cleanup": true, "structure": true, "prompt": "" },
          "translate": { "cleanup": true, "prompt": "", "targetLanguage": "en" },
          "rewrite": { "cleanup": true, "structure": false, "prompt": "" },
          "dictionary": { "enabled": true, "notes": "v2 notes", "terms": [] },
          "snippets": [],
          "transcribeSystemPromptOverride": "",
          "translateSystemPromptOverride": ""
        }
        """
        backing.set(Data(v2PayloadJSON.utf8), forKey: ICloudSettingsSync.payloadKey)
        let decodedV2 = try #require(sync.readRemote())
        #expect(decodedV2.savedLanguageModels == nil)
        #expect(decodedV2.savedSpeechServices == nil)
        #expect(decodedV2.dictionary.speechContext == "")
        #expect(decodedV2.dictionary.advancedEnabled == false)

        // Merging a newer legacy v2 payload into a v3 device preserves local speechContext & advancedEnabled
        let mergedFromV2 = ICloudSettingsSync.merge(local: merged, localUpdatedAt: tNew, remote: decodedV2)
        #expect(mergedFromV2.languageModel.preset == "openai")
        #expect(mergedFromV2.dictionary.speechContext == "Podcast about Swift concurrency")
        #expect(mergedFromV2.dictionary.advancedEnabled == true)
    }

    // MARK: - 7. Real Go Core C-ABI `.voxtlibrary` Round-Trip

    @Test func realGoCoreLibraryWriteAndReadPreservesAllProvidersAndSpeechContext() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let path = dir.appendingPathComponent("roundtrip-v3.voxtlibrary").path

        var src = AppSettings()
        src.general.mainLanguage = "zh"
        src.general.otherLanguages = ["en"]
        src.selectLanguageModelPreset("openai")
        src.languageModel.model = "gpt-4.1-mini"
        src.selectLanguageModelPreset("deepseek")
        src.languageModel.baseURL = "https://api.deepseek.com/v1"
        src.languageModel.model = "deepseek-chat"
        src.syncCurrentLanguageModelToSaved()

        src.speech.engine = .remote
        src.selectSpeechPreset("soniox")
        src.speech.model = "stt-rt-v6"
        src.selectSpeechPreset("siliconflow")
        src.speech.model = "Qwen/Qwen3-ASR-1.7B"
        src.selectSpeechPreset("aliyun")
        src.speech.endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        src.speech.model = "qwen3-asr-flash"
        src.syncCurrentSpeechToSaved()

        src.dictionary.speechContext = "Quarterly architecture review on vLLM and SGLang"
        src.dictionary.notes = "Prefer concise sentences"
        src.dictionary.terms = [Term(term: "SGLang", aliases: ["SG Lang"])]

        let core = VoxtCore()
        try await core.writeLibrary(src.library, to: path)
        let readBack = try await core.readLibrary(at: path, snippets: [])

        #expect(readBack.dictionary.speechContext == "Quarterly architecture review on vLLM and SGLang")
        #expect(readBack.languageModel?.preset == "deepseek")
        #expect(Set(readBack.languageModels?.map(\.preset) ?? []) == Set(["openai", "deepseek"]))
        #expect(readBack.speech?.preset == "aliyun")
        #expect(Set(readBack.speechProviders?.map(\.preset) ?? []) == Set(["soniox", "siliconflow", "aliyun"]))

        var dst = AppSettings()
        _ = dst.apply(readBack)
        #expect(dst.savedLanguageModels.count == 2)
        #expect(dst.savedSpeechServices.count == 3)
        #expect(dst.dictionary.speechContext == "Quarterly architecture review on vLLM and SGLang")
        #expect(dst.dictionary.advancedEnabled == true)
    }

    @Test func backgroundMicIdleTimeoutDefaultsToFiveMinutesAndRoundTrips() throws {
        let legacyJSON = #"{"ready":true}"#
        let legacy = try JSONDecoder().decode(AppSettings.Keyboard.self, from: Data(legacyJSON.utf8))
        #expect(legacy.ready == true)
        #expect(legacy.idleTimeout == .fiveMinutes)
        #expect(legacy.idleTimeout.duration == .seconds(300))
        #expect(legacy.idleTimeout.minutes == 5)

        let unknownJSON = #"{"ready":true,"idleTimeout":"forever"}"#
        let unknown = try JSONDecoder().decode(AppSettings.Keyboard.self, from: Data(unknownJSON.utf8))
        #expect(unknown.idleTimeout == .fiveMinutes)

        for (mode, secs, mins) in [
            (AppSettings.BackgroundMicIdleTimeout.afterEachUse, Duration.zero, 0),
            (.fiveMinutes, .seconds(300), 5),
            (.thirtyMinutes, .seconds(1800), 30),
        ] {
            var kb = AppSettings.Keyboard()
            kb.idleTimeout = mode
            let data = try JSONEncoder().encode(kb)
            let decoded = try JSONDecoder().decode(AppSettings.Keyboard.self, from: data)
            #expect(decoded.idleTimeout == mode)
            #expect(decoded.idleTimeout.duration == secs)
            #expect(decoded.idleTimeout.minutes == mins)
        }
    }
}
