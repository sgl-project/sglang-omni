// voxtnew-ane: live speech recognition on the Neural Engine for Voxt's meetings,
// Cohere Transcribe 2 over standard input and output (ANEWire.swift).
//
//   voxtnew-ane serve <modelDir> [sileroDir [diarDir]]   the live streams; diarDir (Nemotron 3) for
//                                                    a meeting's merged tracks (S frames)
//   voxtnew-ane file <modelDir> <manifest.jsonl> [sileroDir]
//                                                    offline: lines {"id","wav","lang"},
//                                                    one {"id","text"} line out for each
//
// sileroDir holds the vad.silero weights. With it, Silero VAD tells speech from
// silence and noise; without it, an energy gate does.
//
// Input is read from the start, so the host need not wait for the models: the
// first load compiles them for this Mac's Neural Engine, which takes a minute.
import AVFoundation
import Foundation
import VoxtNewANEKit

func emit(_ e: ANEEvent) {
    FileHandle.standardOutput.write(e.json + Data([0x0A]))
}

func note(_ s: String) {
    FileHandle.standardError.write(Data((s + "\n").utf8))
}

/// The commands read so far, handed from the reader thread to the main loop.
final class Inbox: @unchecked Sendable {
    private let cond = NSCondition()
    private var queue: [ANECommand] = []
    private var ended = false

    func put(_ c: [ANECommand]) {
        cond.lock(); queue += c; cond.signal(); cond.unlock()
    }

    func end() {
        cond.lock(); ended = true; cond.signal(); cond.unlock()
    }

    /// Returns the queued commands. If wait is true, blocks until there is one or the input ends.
    func take(wait: Bool) -> (commands: [ANECommand], ended: Bool) {
        cond.lock()
        defer { cond.unlock() }
        while wait && queue.isEmpty && !ended { cond.wait() }
        let q = queue
        queue = []
        return (q, ended)
    }
}

let args = CommandLine.arguments
// voxtnew-ane diar <diarDir> <wav>: the wav's speaker turns as RTTM (a development check)
if args.count == 4 && args[1] == "diar" {
    do {
        let step = try NemotronStep(dir: URL(fileURLWithPath: args[2]))
        let d = Diarization(step: step, embedder: step.embedder, silence: step.silence)
        let f = try AVAudioFile(forReading: URL(fileURLWithPath: args[3]), commonFormat: .pcmFormatFloat32, interleaved: false)
        let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))!
        try f.read(into: buf)
        let x = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength)))
        let t0 = Date()
        for i in stride(from: 0, to: x.count, by: 1600) { try d.append(Array(x[i..<min(i + 1600, x.count)])) }
        try d.finish()
        let uri = URL(fileURLWithPath: args[3]).deletingPathExtension().lastPathComponent
        for k in 0..<SpeakerCache.speakers {
            var start: Int? = nil
            for t in 0...d.probs.count {
                let on = t < d.probs.count && d.probs[t][k] > 0.5
                if on, start == nil { start = t }
                if !on, let s = start {
                    print(String(format: "SPEAKER %@ 1 %.2f %.2f <NA> <NA> spk%d <NA> <NA>", uri, Double(s) / 100, Double(t - s) / 100, k))
                    start = nil
                }
            }
        }
        note(String(format: "diar: audio=%.0fs wall=%.1fs step busy=%.1fs", Double(x.count) / 16000, Date().timeIntervalSince(t0), d.busy))
        exit(0)
    } catch {
        note("voxtnew-ane diar: \(error)")
        exit(1)
    }
}
guard ((3...5).contains(args.count) && args[1] == "serve") || ((args.count == 4 || args.count == 5) && args[1] == "file") else {
    note("usage: voxtnew-ane serve <modelDir> [sileroDir [diarDir]] | voxtnew-ane file <modelDir> <manifest.jsonl> [sileroDir]")
    exit(2)
}
let sileroArg = args[1] == "serve" ? (args.count >= 4 ? args[3] : nil) : (args.count == 5 ? args[4] : nil)
let diarArg = args[1] == "serve" && args.count == 5 ? args[4] : nil

let inbox = Inbox()
if args[1] == "serve" {
    let box = inbox
    Thread.detachNewThread {
        var reader = ANEFrameReader()
        while true {
            let d = FileHandle.standardInput.availableData
            if d.isEmpty { break }
            box.put(reader.feed(d))
        }
        box.end()
    }
}

let model: CohereModel
let silero: Silero?
let diarStep: NemotronStep?
var loading = ""
do {
    loading = sileroArg ?? ""
    silero = try sileroArg.map { try Silero(dir: URL(fileURLWithPath: $0)) }
    loading = diarArg ?? ""
    diarStep = try diarArg.map { try NemotronStep(dir: URL(fileURLWithPath: $0)) }
    loading = args[2]
    model = try CohereModel(dir: URL(fileURLWithPath: args[2]))
    // The first call loads the models onto the Neural Engine.
    _ = try model.transcribe([Float](repeating: 0, count: SpeechTrack.sampleRate), lang: "en", guess: [], budget: 4)
} catch {
    note("voxtnew-ane: cannot load \(loading): \(error)")
    exit(1)
}
emit(.ready(info: model.info.merging(["vad": silero == nil ? "energy" : "silero", "diar": diarStep == nil ? "none" : "nemotron3"]) { a, _ in a }))

if args[1] == "file" {
    guard let manifest = try? String(contentsOfFile: args[3], encoding: .utf8) else {
        note("voxtnew-ane: cannot read \(args[3])")
        exit(1)
    }
    for (n, line) in manifest.split(separator: "\n").enumerated() {
        guard let m = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let id = m["id"] as? String, let wav = m["wav"] as? String else { continue }
        var out: [String: Any] = ["id": id]
        do {
            let f = try AVAudioFile(forReading: URL(fileURLWithPath: wav), commonFormat: .pcmFormatFloat32, interleaved: false)
            guard f.processingFormat.sampleRate == Double(SpeechTrack.sampleRate),
                  let buf = AVAudioPCMBuffer(pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length)) else {
                throw CocoaError(.fileReadCorruptFile)
            }
            try f.read(into: buf)
            var text = ""
            let s = LiveStream(id: n, lang: m["lang"] as? String ?? "", engine: model, silero: silero) { e in
                if case .final(_, let t, _) = e { text = t }
            }
            s.append(Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))))
            try s.finish()
            out["text"] = text
            note(s.summary.replacingOccurrences(of: "stream \(n)", with: "stream \(id)"))
        } catch {
            out["error"] = "\(error)"
        }
        if let d = try? JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]) {
            FileHandle.standardOutput.write(d + Data([0x0A]))
        }
    }
    exit(0)
}

let makeDiar: (() -> Diarization)? = diarStep.map { s in { Diarization(step: s, embedder: s.embedder, silence: s.silence) } }
let server = ANEServer(engine: model, silero: silero, makeDiar: makeDiar, emit: emit, log: note)
while true {
    // Wait for input only when no stream is due for a refresh.
    let (commands, ended) = inbox.take(wait: !server.streams.values.contains { $0.lag >= LiveStream.tick })
    commands.forEach(server.apply)
    // The host closed stdin, so it is gone: exit without finishing the open streams.
    if ended { exit(0) }
    server.step()
}
