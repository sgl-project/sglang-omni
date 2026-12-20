import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// Finding 12: the diagnostics switch turns on both processes' event files, and each scenario that lost a take on the
/// phone leaves a request id from the press through the app's answer to the field. Never the words: the transcript,
/// the answer and the field's text are sentinels that must not appear anywhere in either file.
@MainActor
@Suite(.timeLimit(.minutes(1))) struct DiagnosticsTests {
    static let spoken = "Zephyr quartz marmalade"
    static let answer = "Zephyr quartz marmalade, cleaned."
    static let field = "Kestrel note bramble "

    struct Files {
        let app: [[String: Any]], keyboard: [[String: Any]], raw: String

        func app(_ e: String) -> [[String: Any]] { app.filter { $0["e"] as? String == e } }
        func keyboard(_ e: String) -> [[String: Any]] { keyboard.filter { $0["e"] as? String == e } }
    }

    private func diagnosed(microphone: MicrophoneHolder? = nil) async -> KeyboardAndHost {
        let k = await KeyboardAndHost(transcript: Self.spoken, microphone: microphone, diagnostics: true)
        k.input.text = Self.field
        k.input.caret = Self.field.count
        k.core.answer = ProcessResult(text: Self.answer, latencyMillis: 1)
        return k
    }

    private func files(_ k: KeyboardAndHost) throws -> Files {
        func read(_ name: String) throws -> (String, [[String: Any]]) {
            let raw = try String(contentsOf: k.channel.directory.appendingPathComponent("events-\(name).jsonl"), encoding: .utf8)
            return (raw, try raw.split(separator: "\n").map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] })
        }
        let (app, kb) = (try read("app"), try read("keyboard"))
        return Files(app: app.1, keyboard: kb.1, raw: app.0 + kb.0)
    }

    /// No word of the transcript, the answer or the field, in any line of either file, though they reached the field.
    private func expectNoText(_ f: Files, _ k: KeyboardAndHost) {
        #expect(k.input.text.hasPrefix(Self.field) && k.input.text.contains(Self.answer), "the sentinels went through: \(k.input.text)")
        for word in ["Zephyr", "quartz", "marmalade", "Kestrel", "bramble", "cleaned"] {
            #expect(!f.raw.contains(word), "\(word) leaked: \(f.raw)")
        }
    }

    /// One take, end to end under one request id: the press, the app taking it, the answer with its source, the field.
    private func expectTied(_ request: String, _ f: Files, sourceOf answer: String = "unknown") {
        #expect(f.keyboard("pressed").filter { $0["request"] as? String == request }.count == 1, "\(f.keyboard)")
        #expect(f.app("work_started").filter { $0["request"] as? String == request }.count == 1, "\(f.app)")
        let published = f.app("published").filter { $0["for"] as? String == request }
        #expect(published.count == 1 && published.first?["source"] as? String == answer, "\(f.app)")
        #expect(f.keyboard("typed").filter { $0["request"] as? String == request }.count == 1, "\(f.keyboard)")
    }

    private func pressAndRecord(_ k: KeyboardAndHost) async throws -> String {
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        k.host.handleCommand()
        await waitUntil { k.session.state == .recording }
        k.keyboard.refresh()
        return request
    }

    /// The tap that finishes a take already recording, and the keyboard reading its answer.
    private func finish(_ k: KeyboardAndHost) async {
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
    }

    /// Off by default: no file in the shared container. The switch turns the app's file on at once (with the launch
    /// line) and the keyboard's at its next load; off again, both stop.
    @Test func theSwitchTurnsBothEventFilesOnAndOff() async throws {
        let k = await KeyboardAndHost(transcript: Self.spoken)
        await k.dictate(Self.answer)
        let names = { try FileManager.default.contentsOfDirectory(atPath: k.channel.directory.path).filter { $0.hasPrefix("events-") } }
        #expect(try names().isEmpty && k.keyboard.eventStream == nil && !k.host.diagnostics)
        k.host.diagnostics = true
        #expect(k.channel.diagnostics && KeyboardModel(channel: k.channel, input: FakeInput(), openApp: { _ in }).eventStream != nil)
        let app = try String(contentsOf: k.channel.directory.appendingPathComponent("events-app.jsonl"), encoding: .utf8)
        #expect(app.split(separator: "\n").count == 1 && app.contains(#""e":"launch""#) && app.contains(#""uptime":"#), "\(app)")
        k.host.diagnostics = false
        #expect(!k.channel.diagnostics && k.host.eventStream == nil)
        #expect(KeyboardModel(channel: k.channel, input: FakeInput(), openApp: { _ in }).eventStream == nil)
    }

    /// The signals the last phone run missed: the app's launch on the device clock, each readiness change with how
    /// long the process had run, and why a chosen clean-up did not run: still loading, or let go.
    @Test func launchReadinessAndTheCleanupStateAreLogged() async throws {
        let k = await diagnosed()
        k.host.localReadinessChanged(LocalReadiness(asr: .ready, cleanup: .loading))
        k.host.localReadinessChanged(LocalReadiness(asr: .ready, cleanup: .released(.memory)))
        for state in ["loading", "released:memory"] {
            k.core.answer = ProcessResult(text: Self.answer, latencyMillis: 1,
                                          local: LocalOutcome(source: "not_attached", skip: .notLoaded, cleanup: state))
            _ = try await pressAndRecord(k)
            await finish(k)
        }
        let f = try files(k)
        let launch = try #require(f.app("launch").first?["uptime"] as? Double)
        let readiness = f.app("readiness")
        #expect(readiness.map { "\($0["asr"]!) \($0["cleanup"]!)" } == ["ready loading", "ready released:memory"], "\(readiness)")
        #expect(readiness.allSatisfy { ($0["age"] as? Double ?? -1) >= 0 && ($0["m"] as! Double) >= launch })
        #expect(f.app("published").map { $0["cleanup"] as? String } == ["loading", "released:memory"], "\(f.app)")
        expectNoText(f, k)
    }
}
