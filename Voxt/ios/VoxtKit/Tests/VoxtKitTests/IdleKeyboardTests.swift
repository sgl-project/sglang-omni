import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// Interactions the keyboard sees after a long idle and around a take: a double tap, an edit while the answer is
/// written, the 4B let go for idle.
extension KeyboardRecoveryTests {
    /// A double tap on a ready app: the second tap lands while the first press waits for the app's listening. One start,
    /// one recording, its answer typed once.
    @Test func aDoubleTapStartsOneTake() async {
        let k = await KeyboardAndHost()
        k.core.answer = ProcessResult(text: "Once.", latencyMillis: 1)
        k.keyboard.press()
        k.keyboard.release()
        let start = k.channel.command()
        k.keyboard.press()
        k.keyboard.release()
        #expect(start?.action == .start && k.channel.command() == start, "the second tap sent nothing")
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        #expect(k.keyboard.stage == .listening)
        k.keyboard.press()
        k.keyboard.release()  // listening: this tap finishes
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["Once."] && k.recorder.started == 1, "\(k.input.typed) started \(k.recorder.started)")
    }

    /// The user types in the field while the answer is written: the edit stays, the answer goes in at the caret after
    /// it, and Undo takes out only the answer.
    @Test func anEditWhileTheAnswerIsWrittenIsKept() async {
        let k = await KeyboardAndHost()
        k.input.text = "Dear Ann,"
        k.input.caret = 9
        await k.record("thanks.")
        k.keyboard.type(" hi")  // the keyboard's own keys, before the app answers
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.text == "Dear Ann, hi thanks.", "\(k.input.text)")
        k.keyboard.undo()
        #expect(k.input.text == "Dear Ann, hi", "\(k.input.text)")
    }
}

extension LocalEnginesTests {
    /// Voxt idle in the background let the 4B go (released:idle) with the ASR kept. The keyboard appears and the first
    /// press dictates: the 4B comes back, cleans it, and the answer is typed once.
    @MainActor @Test func theFirstPressAfterThe4BWasLetGoForIdleTypesOnce() async throws {
        let loader = GatedLoader()
        loader.open()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        LocalEngines.update { $0.asr = .ready; $0.cleanup = .released(.idle) }
        defer { LocalEngines.factory = nil; resetModels() }
        let base = NetworkLogCore(), local = settings(.local)
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { local }),
                                      speech: SessionEnvironment.speechEngine(core: base, scratch: scratchDirectory()), settings: { local })
        defer { k.host.end() }
        k.recorder.recordedSoFar = [Float](repeating: 0.1, count: 2 * Recording.sampleRate)
        appear(k)
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 5) { k.session.state == .recording }
        k.keyboard.refresh()
        #expect(k.keyboard.stage != nil && k.recorder.started == 1)
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["cleaned"] && loader.cleanup.count.value == 1, "\(k.input.typed) \(k.session.state)")
        #expect(base.calls.allSatisfy(Self.onDevice.contains), "\(base.calls)")
    }
}
