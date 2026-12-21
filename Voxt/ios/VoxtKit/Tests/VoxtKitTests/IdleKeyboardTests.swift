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

extension KeyboardRecoveryTests {
    /// A phone run's keyboard lines tell its ways off the screen apart: each keyboard says it loaded, with its process
    /// and how many keyboards that process made (a rebuild in the same process counts on, a new process starts at 1);
    /// a disappearance is logged; on screen it says so every 60 polls. Each line carries the memory footprint.
    @Test func theKeyboardLogsItsLoadsAppearancesAndMemory() async throws {
        let k = await KeyboardAndHost(diagnostics: true)
        k.keyboard.poll = .milliseconds(1)
        k.keyboard.appear()
        let url = k.channel.directory.appendingPathComponent("events-keyboard.jsonl")
        func lines(_ e: String) throws -> [[String: Any]] {
            try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
                .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }.filter { $0["e"] as? String == e }
        }
        await waitUntil(seconds: 10) { (try? lines("on_screen").isEmpty) == false }
        k.keyboard.disappear()
        _ = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        let loaded = try lines("loaded")
        try #require(loaded.count == 2, "\(loaded)")
        #expect(loaded.allSatisfy { $0["pid"] as? Int == Int(getpid()) }, "\(loaded)")
        #expect((loaded[1]["n"] as? Int ?? 0) > (loaded[0]["n"] as? Int ?? .max), "the same process counts on: \(loaded)")
        #expect(Set(loaded.compactMap { $0["s"] as? String }).count == 2, "each keyboard its own run name")
        let seen = try lines("appeared") + lines("on_screen") + lines("disappeared") + loaded
        #expect(seen.count == 5 && seen.allSatisfy { ($0["mem_mb"] as? Double ?? 0) > 0 }, "\(seen)")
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
