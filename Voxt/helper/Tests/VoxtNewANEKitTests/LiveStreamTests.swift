@testable import VoxtNewANEKit
import XCTest

/// A fake model that returns one token: the audio length in tenths of a second, shown as "w<tenths>".
/// Throws when `fail` is set.
final class FakeEngine: ANEEngine {
    var window = 12.0
    var calls: [(seconds: Double, guess: [Int])] = []
    var fail = false

    func transcribe(_ audio: [Float], lang: String, guess: [Int], budget: Int) throws -> [Int] {
        struct Failed: Error {}
        if fail { throw Failed() }
        calls.append((Double(audio.count) / 16000, guess))
        return [Int((Double(audio.count) / 1600).rounded())]
    }

    func text(_ ids: [Int]) -> String { ids.map { "w\($0)" }.joined(separator: " ") }
}

func silence(_ s: Double) -> [Float] { [Float](repeating: 0, count: Int(s * 16000)) }
func speech(_ s: Double) -> [Float] { (0..<Int(s * 16000)).map { 0.1 * sin(Float($0) * 0.2) } }

final class LiveStreamTests: XCTestCase {
    var events: [ANEEvent] = []
    let engine = FakeEngine()

    func stream(_ id: Int = 1) -> LiveStream { LiveStream(id: id, lang: "en", engine: engine) { self.events.append($0) } }

    /// Feeds audio a second at a time, refreshing whenever a tick is due.
    func play(_ s: LiveStream, _ audio: [Float]) throws {
        var at = 0
        while at < audio.count {
            let n = min(16000, audio.count - at)
            s.append(Array(audio[at..<(at + n)]))
            at += n
            if s.lag >= LiveStream.tick { try s.refresh() }
        }
    }

    var pieces: [(text: String, start: Double, end: Double)] {
        events.compactMap { if case .piece(_, let t, let a, let b, _, _) = $0 { return (t, a, b) } else { return nil } }
    }

    func testAPauseEndsASentence() throws {
        let s = stream()
        try play(s, silence(1) + speech(2) + silence(1))
        XCTAssertEqual(pieces.count, 1)
        let p = try XCTUnwrap(pieces.first)
        XCTAssertEqual(p.start, 0.7, accuracy: 0.05, "the sentence starts a lead before its speech")
        XCTAssertEqual(p.end, 3.0, accuracy: 0.05, "and ends where its speech does")
        XCTAssertEqual(p.text, "w33", "the sentence's last refresh, up to the pause")
        try play(s, speech(1) + silence(1))
        XCTAssertEqual(pieces.last?.text, "w33 w23", "each piece carries the final text so far")
        try s.finish()
        XCTAssertEqual(events.last, .final(stream: 1, text: "w33 w23", lang: "en"))
    }

    func testARefreshVerifiesTheLastOne() throws {
        let s = stream()
        try play(s, silence(1) + speech(3))
        XCTAssertEqual(engine.calls.map(\.guess), [[], [13], [23]])
        XCTAssertEqual(events.last, .partial(stream: 1, text: "w33"))
    }

    func testALongSentenceIsCut() throws {
        let s = stream()
        try play(s, silence(1) + speech(25))
        try s.finish()
        let p = pieces
        XCTAssertGreaterThanOrEqual(p.count, 3)
        for (a, b) in zip(p, p.dropFirst()) { XCTAssertEqual(a.end, b.start, accuracy: 0.001, "pieces follow on") }
        for x in p { XCTAssertLessThanOrEqual(x.end - x.start, LiveStream.maxSentence + 0.001) }
        XCTAssertEqual(p.last?.end ?? 0, 26, accuracy: 0.05)
        XCTAssertLessThanOrEqual(engine.calls.map(\.seconds).max() ?? 0, LiveStream.maxSentence + 0.01)
    }

    func testAudioAtOnceSkipsItsSilence() throws {
        let s = stream()
        s.append(silence(1) + speech(3) + silence(25) + speech(3))
        try s.finish()
        XCTAssertFalse(engine.calls.contains { $0.seconds > 9 }, "no 10 s of silence is decoded: \(engine.calls.map(\.seconds))")
        XCTAssertEqual(pieces.count, 2)
        XCTAssertEqual(pieces.last?.end ?? 0, 32, accuracy: 0.05)
    }

    func testSilenceSaysNothing() throws {
        let s = stream()
        try play(s, silence(5))
        try s.finish()
        XCTAssertTrue(engine.calls.isEmpty)
        XCTAssertEqual(events, [.final(stream: 1, text: "", lang: "en")])
    }

    func testAQuietTrackIsHeard() throws {
        let s = stream()
        try play(s, silence(1) + speech(2).map { $0 / 50 } + silence(1)) // -48 dBFS
        XCTAssertEqual(pieces.count, 1)
    }

    func testTheServerRefreshesTheStreamFurthestBehind() {
        let server = ANEServer(engine: engine) { self.events.append($0) }
        server.apply(.open(stream: 1, lang: "en"))
        server.apply(.open(stream: 2, lang: "zh"))
        let pcm = Data((silence(1) + speech(2)).flatMap { v -> [UInt8] in
            let i = Int16(v * 32767)
            return [UInt8(truncatingIfNeeded: i), UInt8(truncatingIfNeeded: i >> 8)]
        })
        server.apply(.audio(stream: 1, pcm: pcm))
        server.apply(.audio(stream: 2, pcm: pcm.prefix(32000)))
        XCTAssertTrue(server.step())
        XCTAssertEqual(server.streams[1]?.lag, 0, "stream 1 was 3 s behind, stream 2 only 1 s")
        XCTAssertTrue(server.step())
        XCTAssertEqual(server.streams[2]?.lag, 0)
        XCTAssertFalse(server.step(), "nothing is due")
        server.apply(.finish(stream: 2))
        XCTAssertEqual(events.last, .final(stream: 2, text: "", lang: "zh"))
        XCTAssertNil(server.streams[2])
        server.apply(.abandon(stream: 1))
        XCTAssertTrue(server.streams.isEmpty)
    }

    func testAFailedStreamEndsWithItsError() {
        let server = ANEServer(engine: engine) { self.events.append($0) }
        server.apply(.open(stream: 3, lang: ""))
        engine.fail = true
        server.apply(.audio(stream: 3, pcm: Data(count: 64000)))
        server.apply(.audio(stream: 3, pcm: Data((speech(1)).flatMap { v -> [UInt8] in
            let i = Int16(v * 32767)
            return [UInt8(truncatingIfNeeded: i), UInt8(truncatingIfNeeded: i >> 8)]
        })))
        server.step()
        guard case .error(3, _) = events.last else { return XCTFail("no error: \(events)") }
        XCTAssertNil(server.streams[3])
    }
}

final class ANEWireTests: XCTestCase {
    func testFramesSplitAnywhere() {
        let input = ANEFrameReader.frame("O", stream: 2, Data("ja".utf8))
            + ANEFrameReader.frame("A", stream: 2, Data([1, 2, 3, 4]))
            + ANEFrameReader.frame("?", stream: 2, Data([9]))
            + ANEFrameReader.frame("F", stream: 2)
            + ANEFrameReader.frame("X", stream: 7)
        var r = ANEFrameReader()
        var got: [ANECommand] = []
        for b in input { got += r.feed(Data([b])) }
        XCTAssertEqual(got, [.open(stream: 2, lang: "ja"), .audio(stream: 2, pcm: Data([1, 2, 3, 4])), .finish(stream: 2), .abandon(stream: 7)])
    }

    func testEventLines() {
        XCTAssertEqual(String(decoding: ANEEvent.piece(stream: 1, text: "Hi.", start: 0.7, end: 3.0004).json, as: UTF8.self),
                       #"{"end":3,"ev":"piece","start":0.7,"stream":1,"text":"Hi."}"#)
        XCTAssertEqual(String(decoding: ANEEvent.ready(info: ["model": "cohere"]).json, as: UTF8.self), #"{"ev":"ready","model":"cohere"}"#)
    }

    func testJoinAndPieceText() {
        XCTAssertEqual(joinSentences("Hello.", "World."), "Hello. World.")
        XCTAssertEqual(joinSentences("你好。", "Next"), "你好。Next")
        XCTAssertEqual(pieceText([1, 2, 3, 4, 5, 6], vocab: [1: "▁Hi", 2: "<|en|>", 3: "<0xE4>", 4: "<0xBD>", 5: "<0xA0>", 6: "▁ok"]), "Hi你 ok")
    }
}

final class SpeechTrackTests: XCTestCase {
    /// A channel the meeting stops recording drops Silero's memory of its last speech, so it starts afresh
    /// when the channel comes back.
    func testASkippedChannelStartsTheDetectorAfresh() {
        var t = SpeechTrack()
        t.inSpeech = true
        t.vad.h[0] = 1
        t.append(silence(0.04), marks: .silence)
        XCTAssertFalse(t.inSpeech)
        XCTAssertEqual(t.vad.h[0], 0)
    }

    func testDroppingKeepsTheStreamsTimes() {
        var t = SpeechTrack()
        t.append(silence(1) + speech(1) + silence(1))
        XCTAssertTrue(t.hasSpeech(1, 2))
        XCTAssertEqual(t.trailingSilence(0, 3), 1, accuracy: 0.03)
        t.drop(before: 1.5)
        XCTAssertEqual(t.seconds, 3, accuracy: 0.001)
        XCTAssertTrue(t.hasSpeech(1.5, 2))
        XCTAssertFalse(t.hasSpeech(0, 1.5), "dropped audio is no longer heard")
        XCTAssertEqual(t.samples(1.5, 2).count, 8000)
        XCTAssertEqual(t.cut(2, 3, minPause: 0.3), 2.5, accuracy: 0.03)
    }
}

/// A fake Nemotron 3 step: speaker 0 holds every 10 ms frame.
final class FakeDiarStep: DiarStep {
    let length = Diarization.window
    func logits(_ frames: [[Float]]) throws -> [[Float]] {
        [[Float]](repeating: [9] + [Float](repeating: -9, count: SpeakerCache.speakers - 1), count: frames.count * Diarization.stack)
    }
}

/// A step that autoreleases an object on every call, as Core ML does with its outputs.
final class AutoreleasingDiarStep: DiarStep {
    let length = Diarization.window
    let fake = FakeDiarStep()
    weak var last: NSObject?
    var calls = 0

    func logits(_ frames: [[Float]]) throws -> [[Float]] {
        let o = NSObject()
        last = o
        calls += 1
        _ = Unmanaged.passRetained(o).autorelease()
        return try fake.logits(frames)
    }
}

final class MeetingSpeakersTests: XCTestCase {
    /// The helper's main loop never drains a pool of its own, so a step must not leave its outputs behind.
    func testADiarizationStepFreesItsOutputs() throws {
        let step = AutoreleasingDiarStep()
        let d = Diarization(step: step, embedder: [Float](repeating: 0, count: 512 * 1024), silence: [Float](repeating: 0, count: 512))
        try d.append(silence(5))
        try d.finish()
        XCTAssertGreaterThan(step.calls, 0)
        XCTAssertNil(step.last, "the step's output is still in memory")
    }

    func stereo(_ mic: [Float]) -> Data {
        Data(mic.flatMap { v -> [UInt8] in
            let i = Int16(v * 32767)
            return [UInt8(truncatingIfNeeded: i), UInt8(truncatingIfNeeded: i >> 8), 0, 0]
        })
    }

    /// Audio on the system channel only.
    func remote(_ system: [Float]) -> Data {
        Data(system.flatMap { v -> [UInt8] in
            let i = Int16(v * 32767)
            return [0, 0, UInt8(truncatingIfNeeded: i), UInt8(truncatingIfNeeded: i >> 8)]
        })
    }

    /// The microphone alone copies the mix's speech frames instead of running a detector of its own.
    func testTheMicrophoneAloneCopiesTheMix() throws {
        let server = ANEServer(engine: FakeEngine()) { _ in }
        server.apply(.open(stream: 1, lang: "en", speakers: "m1"))
        server.apply(.channels(stream: 1, mic: true, system: false))
        server.apply(.stereo(stream: 1, pcm: remote(silence(1) + speech(2))))
        XCTAssertGreaterThan(try XCTUnwrap(server.streams[1]?.mic).fraction(0, 3), 0)
    }

    /// A meeting's next stream (after a pause) starts from the speaker cache and votes its last one ended with.
    func testTheNextStreamOfAMeetingKeepsItsSpeakers() throws {
        let step = FakeDiarStep()
        var events: [ANEEvent] = []
        let server = ANEServer(engine: FakeEngine(), makeDiar: {
            Diarization(step: step, embedder: [Float](repeating: 0, count: 512 * 1024), silence: [Float](repeating: 0, count: 512))
        }) { events.append($0) }
        server.apply(.open(stream: 1, lang: "en", speakers: "m1"))
        server.apply(.stereo(stream: 1, pcm: stereo(silence(1) + speech(3) + silence(1))))
        let first = try XCTUnwrap(server.streams[1])
        while server.step() {}
        XCTAssertFalse(first.votes.isEmpty, "the piece voted")
        server.apply(.finish(stream: 1))
        let fifo = try XCTUnwrap(first.diar).cache.fifo
        XCTAssertEqual(fifo.count, 63, "Finish scores the last of the 5 s (80 ms frames)")

        server.apply(.open(stream: 2, lang: "en", speakers: "m1"))
        server.apply(.open(stream: 3, lang: "en", speakers: "m2"))
        server.apply(.stereo(stream: 2, pcm: stereo(silence(0.1))))
        server.apply(.stereo(stream: 3, pcm: stereo(silence(0.1))))
        let next = try XCTUnwrap(server.streams[2])
        XCTAssertTrue(try XCTUnwrap(next.diar).cache.fifo == fifo, "the same meeting goes on with its speakers")
        XCTAssertEqual(next.votes[0]?.mic, first.votes[0]?.mic)
        XCTAssertTrue(try XCTUnwrap(server.streams[3]?.diar).cache.fifo.isEmpty, "another meeting starts afresh")
    }

    func testOpenCarriesTheMeetingKey() {
        var r = ANEFrameReader()
        XCTAssertEqual(r.feed(ANEFrameReader.frame("O", stream: 1, Data("zh\nmeeting-1".utf8))), [.open(stream: 1, lang: "zh", speakers: "meeting-1")])
        XCTAssertEqual(r.feed(ANEFrameReader.frame("O", stream: 2, Data("en".utf8))), [.open(stream: 2, lang: "en")])
    }

    func testChannelsFrame() {
        var r = ANEFrameReader()
        XCTAssertEqual(r.feed(ANEFrameReader.frame("C", stream: 1, Data([2]))), [.channels(stream: 1, mic: false, system: true)])
        XCTAssertEqual(r.feed(ANEFrameReader.frame("C", stream: 1)), [.channels(stream: 1, mic: true, system: true)])
    }

    /// A meeting recording only the system audio (C without the microphone): the microphone's channel is not
    /// analysed and the system channel copies the mix, so speech in the stream is never the local user's.
    func testAChannelWithoutAudioIsNotAnalysed() throws {
        for mic in [true, false] {
            let step = FakeDiarStep()
            var events: [ANEEvent] = []
            let server = ANEServer(engine: FakeEngine(), makeDiar: {
                Diarization(step: step, embedder: [Float](repeating: 0, count: 512 * 1024), silence: [Float](repeating: 0, count: 512))
            }) { events.append($0) }
            server.apply(.open(stream: 1, lang: "en", speakers: "m1"))
            server.apply(.channels(stream: 1, mic: mic, system: true))
            server.apply(.stereo(stream: 1, pcm: stereo(silence(1) + speech(3) + silence(1))))
            let s = try XCTUnwrap(server.streams[1])
            // The speech is on the microphone's channel only; the system channel is silent.
            XCTAssertEqual(try XCTUnwrap(s.mic).fraction(0, 5) > 0, mic, "the microphone channel analysed: \(mic)")
            XCTAssertEqual(try XCTUnwrap(s.system).fraction(0, 5) > 0, !mic, "the system channel copies the mix without the microphone")
            while server.step() {}
            let mine = events.compactMap { if case .piece(_, _, _, _, _, let me) = $0 { return me } else { return nil } }
            XCTAssertEqual(mine, [mic], "microphone channel on: \(mic)")
        }
    }

    /// Without the system channel (the microphone alone), Nemotron 3 does not run and every piece is the local
    /// user's. When the system audio comes back, diarization starts there, from the speakers it knew.
    func testWithoutSystemAudioNoSpeakersAreTold() throws {
        let step = FakeDiarStep()
        var events: [ANEEvent] = []
        let server = ANEServer(engine: FakeEngine(), makeDiar: {
            Diarization(step: step, embedder: [Float](repeating: 0, count: 512 * 1024), silence: [Float](repeating: 0, count: 512))
        }) { events.append($0) }
        server.apply(.open(stream: 1, lang: "en", speakers: "m1"))
        server.apply(.stereo(stream: 1, pcm: stereo(silence(1) + speech(3) + silence(1))))
        let s = try XCTUnwrap(server.streams[1])
        while server.step() {}
        let first = try XCTUnwrap(s.diar)
        server.apply(.channels(stream: 1, mic: true, system: false))
        server.apply(.stereo(stream: 1, pcm: stereo(speech(3) + silence(1))))
        while server.step() {}
        XCTAssertTrue(s.diar === first && !s.diarOn, "diarization stops with the system channel")
        let pieces = events.compactMap { if case .piece(_, _, _, _, let k, let me) = $0 { return (k, me) } else { return nil } }
        XCTAssertEqual(pieces.count, 2)
        XCTAssertTrue(pieces.last.map { $0.0 == nil && $0.1 == true } ?? false, "the microphone alone: mine, with no speaker")
        server.apply(.channels(stream: 1, mic: true, system: true))
        server.apply(.stereo(stream: 1, pcm: stereo(silence(1))))
        let next = try XCTUnwrap(s.diar)
        XCTAssertFalse(next === first)
        XCTAssertEqual(next.probsBase, 900, "it starts where the system audio came back")
        XCTAssertTrue(next.cache.fifo == first.cache.fifo, "with the speakers it knew")
    }

    /// Remote speech is never the local user's for want of diarization: not when the system audio has just
    /// come back (the sentence starts a little before, with the lead), nor when it goes while a remote sentence
    /// is open.
    func testRemoteSpeechAcrossASystemChannelChange() throws {
        for back in [true, false] {
            var events: [ANEEvent] = []
            let server = ANEServer(engine: FakeEngine(), makeDiar: {
                Diarization(step: FakeDiarStep(), embedder: [Float](repeating: 0, count: 512 * 1024), silence: [Float](repeating: 0, count: 512))
            }) { events.append($0) }
            server.apply(.open(stream: 1, lang: "en", speakers: "m1"))
            if back {
                server.apply(.channels(stream: 1, mic: true, system: false))
                server.apply(.stereo(stream: 1, pcm: remote(silence(2))))
                while server.step() {}
                server.apply(.channels(stream: 1, mic: true, system: true))
                server.apply(.stereo(stream: 1, pcm: remote(speech(3) + silence(1))))
            } else {
                server.apply(.stereo(stream: 1, pcm: remote(silence(1) + speech(2))))
                while server.step() {}
                server.apply(.channels(stream: 1, mic: true, system: false))
                server.apply(.stereo(stream: 1, pcm: remote(silence(1))))
            }
            while server.step() {}
            let pieces = events.compactMap { if case .piece(_, _, _, _, let k, let me) = $0 { return (k, me) } else { return nil } }
            XCTAssertEqual(pieces.count, 1, "system audio back: \(back)")
            XCTAssertTrue(pieces.first.map { $0.0 == 0 && $0.1 == false } ?? false, "system audio back: \(back): \(pieces)")
        }
    }
}
