import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@MainActor
@Suite(.serialized) struct AppModelTests {
    func model(_ dir: URL, core: FakeCore = FakeCore(), keys: KeyStore = MemoryKeyStore(), saveDelay: Duration = .zero,
               recorder: FakeRecorder = FakeRecorder(), channel: DictationChannel? = nil) -> AppModel {
        AppModel(core: core, keys: keys, recorder: recorder, directory: dir, saveDelay: saveDelay, channel: channel,
                 microphoneAllowed: { true })
    }

    @Test func settingsAreSavedOnceTypingPausesAndReadBack() async {
        let dir = scratchDirectory()
        let typing = model(dir, saveDelay: .seconds(3600))
        typing.settings.languageModel.preset = "ollama"
        #expect(model(dir).settings.languageModel.preset == "openai", "not written on every change")
        typing.saveNow()
        #expect(model(dir).settings.languageModel.preset == "ollama", "saveNow writes at once")

        let first = model(dir)
        first.settings.languageModel.preset = "deepseek"
        first.settings.lastFeature = .rewrite
        await first.waitForSave()
        let again = model(dir)
        #expect(again.settings.languageModel.preset == "deepseek")
        #expect(again.session.feature == .rewrite, "the voice screen opens with the last feature")
    }

    @Test func openingTheAppReadiesTheKeyboard() async throws {
        let recorder = FakeRecorder()
        let channel = testChannel()
        let m = model(scratchDirectory(), recorder: recorder, channel: channel)
        let host = try #require(m.dictation)
        m.settings.keyboard.ready = false
        await m.readyKeyboard()
        #expect(!host.active && recorder.heldCount == 0)
        m.settings.keyboard.ready = true
        await m.readyKeyboard()
        #expect(host.active && channel.state()?.phase == .ready)
        #expect(model(scratchDirectory()).dictation == nil, "no App Group, no keyboard")
    }

    @Test func theKeyboardHasASessionOfItsOwn() async throws {
        let channel = testChannel()
        let m = model(scratchDirectory(), channel: channel)
        m.session.feature = .rewrite
        await m.readyKeyboard()
        try channel.send(DictationCommand(id: 1, action: .start))
        m.dictation?.handleCommand()
        await waitUntil { channel.state()?.phase == .recording }
        #expect(channel.state()?.phase == .recording)
        #expect(m.session.state == .idle && m.session.feature == .rewrite, "the Voice screen's session is left alone")
    }

    @Test func aRefusedKeyReportsTheKeychainStatus() {
        let keys = RefusingKeyStore()
        let m = model(scratchDirectory(), keys: keys)
        #expect(m.saveKey("sk-1", for: KeyAccount.speech) == -34018 && keys.key(KeyAccount.speech) == nil)
        keys.refuse = false
        #expect(m.saveKey("sk-1", for: KeyAccount.speech) == nil && keys.key(KeyAccount.speech) == "sk-1")
    }

    @Test func theSessionReadsTheCurrentSettings() async throws {
        let core = FakeCore()
        let keys = MemoryKeyStore()
        let m = model(scratchDirectory(), core: core, keys: keys)
        m.settings.languageModel = .init(preset: "deepseek", baseURL: "", model: "deepseek-chat")
        #expect(m.saveKey("sk-d", for: KeyAccount.languageModel("deepseek")) == nil)
        m.session.feature = .translate
        m.session.source = "你好"
        m.session.translateTyped()
        await m.session.settled()
        let request = try #require(core.requests.first)
        #expect(request.provider == CoreProvider(preset: "deepseek", model: "deepseek-chat", key: "sk-d"))
        #expect(keys.key("llm.deepseek") == "sk-d")
        m.reloadHistory()
        #expect(m.history.count == 1)
        m.deleteHistory([m.history[0].id])
        #expect(m.history.isEmpty)
    }

    @Test func languageNamesFallBackToTheCode() {
        let m = model(scratchDirectory())
        #expect(m.languageName("xx") == "xx")
    }

    @Test func appLanguagePersistsAndSyncsToKeyboard() async {
        let previous = UILanguage.current
        defer { UILanguage.current = previous }

        let dir = scratchDirectory()
        let channel = testChannel()
        let m = model(dir, channel: channel)
        await m.loadCatalogues()
        m.settings.general.language = "zh-Hans"
        #expect(UILanguage.current == "zh-Hans")
        #expect(m.uiLocale.identifier == "zh-Hans")
        #expect(channel.language() == "zh-Hans")
        #expect(L("App language") == "界面语言")
        await m.waitForSave()

        let reloaded = model(dir, channel: channel)
        #expect(reloaded.settings.general.language == "zh-Hans")
        reloaded.settings.general.language = "en"
        #expect(channel.language() == "en")
        #expect(L("App language") == "App language")
    }
}

/// A Keychain without the app's entitlement (errSecMissingEntitlement)
/// while refuse is set.
final class RefusingKeyStore: KeyStore, @unchecked Sendable {
    var refuse = true
    private let keys = MemoryKeyStore()

    func key(_ account: String) -> String? { keys.key(account) }

    func setKey(_ key: String?, for account: String) throws {
        if refuse {
            throw KeychainError(status: -34018)
        }
        try keys.setKey(key, for: account)
    }
}
