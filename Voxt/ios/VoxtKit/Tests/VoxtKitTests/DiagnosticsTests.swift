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
        await waitUntil(seconds: 10) { k.session.state == .recording }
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
        #expect(k.channel.diagnostics && testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in }).eventStream != nil)
        let app = try String(contentsOf: k.channel.directory.appendingPathComponent("events-app.jsonl"), encoding: .utf8)
        #expect(app.split(separator: "\n").count == 1 && app.contains(#""e":"launch""#) && app.contains(#""uptime":"#), "\(app)")
        #expect(["model", "memory_mb", "os", "build", "free_mb"].allSatisfy { app.contains("\"\($0)\":") }, "a shared log says which phone: \(app)")
        let shared = k.host.eventFiles.map(\.lastPathComponent)
        #expect(shared == ["events-app.jsonl", "events-keyboard.jsonl"], "the log, not the switch's marker: \(shared)")
        let loaded = try #require(testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in }).eventStream)
        loaded.append("pressed", id: 1)
        k.host.diagnostics = false
        #expect(!k.channel.diagnostics && k.host.eventStream == nil)
        #expect(testKeyboard(channel: k.channel, input: FakeInput(), openApp: { _ in }).eventStream == nil)
        // off deletes both files, and a keyboard that loaded while it was on writes nothing more
        loaded.append("pressed", id: 2)
        let left = try names()
        #expect(left.isEmpty, "\(left)")
    }

    /// Past its limit a file moves to .1 (replacing the older one) and starts again: at most twice the limit on disk,
    /// newest lines kept.
    @Test func anEventFileRotatesPastItsLimit() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        var stream = EventStream(url: dir.appendingPathComponent("events-app.jsonl"))
        stream.limit = 1_000
        for id in 1...100 { stream.append("published", id: id, ["chars": 10]) }
        let size = { (url: URL) in ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? Int) ?? 0 }
        #expect(size(stream.url) <= 1_000 && size(stream.rotated) <= 1_000 && size(stream.rotated) > 0)
        let last = try String(contentsOf: stream.url, encoding: .utf8).split(separator: "\n").last.map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        #expect(last?["id"] as? Int == 100)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted() == ["events-app.jsonl", "events-app.jsonl.1"])
    }

    /// Diagnostics go off while a writer is past the marker check and has rotated its file but not yet opened it: once
    /// both finish, neither the file nor the rotated one is left.
    @Test func turningDiagnosticsOffMidAppendLeavesNoFile() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "voxt.tests.\(UUID().uuidString)")
        channel.diagnostics = true
        var stream = try #require(channel.events("app"))
        stream.limit = 1
        stream.append("published", id: 1)
        stream.beforeOpen = { channel.diagnostics = false }
        stream.append("published", id: 2)
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).isEmpty)
    }

    /// A cancelled take is logged on both sides under its request, is never published, and the next take is whole.
    @Test func aCancelAndTheNextTake() async throws {
        let k = await diagnosed()
        let first = try await pressAndRecord(k)
        k.keyboard.release()
        k.keyboard.cancel()
        k.host.handleCommand()
        await k.session.settled()
        await k.dictate(Self.answer)
        let next = try #require(k.channel.state()?.resultFor)
        let f = try files(k)
        #expect(f.keyboard("cancelled").first?["for"] as? String == first, "\(f.keyboard)")
        #expect(f.app("cancel").first?["request"] as? String == first, "\(f.app)")
        #expect(!f.app("published").contains { $0["for"] as? String == first })
        expectTied(next, f)
        expectNoText(f, k)
    }

    /// The app stops beating under a take (iOS ended it): the keyboard names the take it gave up and how stale the
    /// app was; after the app comes back, the next take is whole.
    @Test func aLostHostAndTheNextTake() async throws {
        let k = await diagnosed()
        let first = try await pressAndRecord(k)
        var stale = try #require(k.channel.state())
        stale.aliveUntil = Date().addingTimeInterval(-60)
        try k.channel.publish(stale)
        k.keyboard.refresh()
        k.host.end()  // the app was ended; Voxt opened again
        await k.host.activate()
        k.keyboard.refresh()
        await k.dictate(Self.answer)
        let next = try #require(k.channel.state()?.resultFor)
        let f = try files(k)
        let lost = f.keyboard("host_lost")
        #expect(lost.count == 1 && lost[0]["request"] as? String == first && lost[0]["phase"] as? String == "recording", "\(f.keyboard)")
        #expect((lost.first?["stale_ms"] as? Int ?? 0) >= 60_000)
        #expect(next != first)
        expectTied(next, f)
        expectNoText(f, k)
    }

    /// The user left the field before the answer came: it is offered, not typed, and says why; the next take types.
    @Test func aFieldChangeAndTheNextTake() async throws {
        let k = await diagnosed()
        let first = try await pressAndRecord(k)
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.input.id = UUID()  // another text field, before the keyboard read the answer
        k.keyboard.refresh()
        await k.dictate(Self.answer)
        let next = try #require(k.channel.state()?.resultFor)
        let f = try files(k)
        let offered = f.keyboard("offered")
        #expect(offered.count == 1 && offered[0]["request"] as? String == first && offered[0]["reason"] as? String == "field", "\(f.keyboard)")
        #expect(f.app("published").contains { $0["for"] as? String == first })
        expectTied(next, f)
        expectNoText(f, k)
    }

    /// Every command and state notification delivered twice: each take is still taken, published and typed once.
    @Test func duplicateNotificationsAndTheNextTake() async throws {
        let k = await diagnosed()
        var requests: [String] = []
        for _ in 0..<2 {
            k.core.answer = ProcessResult(text: Self.answer, latencyMillis: 1)
            requests.append(try await pressAndRecord(k))
            k.host.handleCommand()
            k.keyboard.refresh()
            k.keyboard.release()
            k.keyboard.finish()
            k.host.handleCommand()
            k.host.handleCommand()
            await k.session.settled()
            k.keyboard.refresh()
            k.keyboard.refresh()
        }
        let f = try files(k)
        #expect(Set(requests).count == 2)
        requests.forEach { expectTied($0, f) }
        expectNoText(f, k)
    }

    /// AU2: an interruption (a call) under a take reaches the app's file from the microphone, under that take's
    /// request; the take ends with what was recorded, and the next take is whole.
    @Test func anAudioInterruptionAndTheNextTake() async throws {
        let audio = FakeAudioSessionDriver()
        let k = await diagnosed(microphone: MicRecorder(session: audio, engine: FakeAudioEngineDriver(), clock: { 0 }))
        k.core.answer = ProcessResult(text: Self.answer, latencyMillis: 1)
        let first = try await pressAndRecord(k)
        k.keyboard.release()
        audio.postInterruption(began: true, shouldResume: false)
        k.recorder.triggerInterruption()  // the session's own recorder hears it too
        audio.postInterruption(began: false, shouldResume: true)
        await k.session.settled()
        k.keyboard.refresh()
        await k.dictate(Self.answer)
        let next = try #require(k.channel.state()?.resultFor)
        let app = k.channel.directory.appendingPathComponent("events-app.jsonl")
        await eventually { ((try? String(contentsOf: app, encoding: .utf8)) ?? "").components(separatedBy: "mic_interruption").count == 3 }
        let f = try files(k)
        let interruption = f.app("mic_interruption")
        #expect(interruption.count == 2 && interruption.allSatisfy { $0["request"] as? String == first }, "\(f.app)")
        #expect(f.app("mic_started").count >= 1, "the hold at launch is traced too")
        expectTied(first, f)
        expectTied(next, f)
        expectNoText(f, k)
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

    /// A model that fails or is damaged logs the loader's reason with its state; a working one logs none.
    @Test func aFailedLoadLogsItsReason() async throws {
        let k = await diagnosed()
        k.host.localReadinessChanged(LocalReadiness(asr: .ready, cleanup: .failed("unavailable(\"load failed: E5RT\")", retryAt: nil)))
        k.host.localReadinessChanged(LocalReadiness(asr: .damaged("missing enc.mlmodelc"), cleanup: .ready))
        let raw = try String(contentsOf: k.channel.directory.appendingPathComponent("events-app.jsonl"), encoding: .utf8)
        let readiness = try raw.split(separator: "\n").map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
            .filter { $0["e"] as? String == "readiness" }
        #expect(readiness.map { $0["cleanup_why"] as? String } == ["unavailable(\"load failed: E5RT\")", nil], "\(readiness)")
        #expect(readiness.map { $0["asr_why"] as? String } == [nil, "missing enc.mlmodelc"], "\(readiness)")
    }
}
