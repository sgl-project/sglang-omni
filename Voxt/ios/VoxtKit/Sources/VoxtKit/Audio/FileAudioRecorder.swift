import Foundation

/// Deterministic file-backed audio recorder
/// for UI and integration tests driven by `VOXT_TEST_AUDIO_FILE` without touching
/// physical microphone hardware.
public final class FileAudioRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    public var url: URL  // read at each start, so a replay can feed the next file
    private let lock = NSLock()
    private var samples: [Float] = []
    private var active = false
    private var started = Date()
    /// Hands out the file at its own speed, as a microphone would (16 kHz); false hands out all of it at once.
    public var realTime = false
    /// J2.4: the most samples one read hands out (asked again on every read, so it can vary); nil hands out all heard.
    public var chunk: (@Sendable () -> Int)?

    /// Files for the recordings after the first, one per start; the last one then repeats. Two dictations in a row get
    /// two different sentences this way (VOXT_TEST_AUDIO_FILE="a.wav:b.wav").
    public var then: [URL] = []
    private var starts = 0

    public init(url: URL) {
        self.url = url
    }

    /// VOXT_TEST_AUDIO_FILE: one path, or several joined by ":" for one recording each.
    public convenience init(paths: String) {
        let urls = paths.split(separator: ":").map { URL(fileURLWithPath: String($0)) }
        self.init(url: urls[0])
        then = Array(urls.dropFirst())
    }

    public func hold(onLost: @escaping @Sendable (Error?) -> Void) async throws {}

    public func release() {}

    public func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        if starts > 0, !then.isEmpty { url = then[min(starts, then.count) - 1] }
        starts += 1
        let loaded = try Self.loadPCM16MonoWAV(from: url)
        try lock.withLock {
            if active { throw RecorderError.busy }
            active = true
            samples = loaded
            started = Date()
        }
        onLevel(MicRecorder.level(loaded))
    }

    public func samples(from index: Int) -> [Float] {
        lock.withLock {
            let heard = realTime ? min(samples.count, Int(Date().timeIntervalSince(started) * 16_000)) : samples.count
            guard active, index >= 0, index < heard else { return [] }
            return Array(samples[index..<(chunk.map { min(heard, index + max(1, $0())) } ?? heard)])
        }
    }

    public func stop() -> Recording {
        let captured = lock.withLock {
            active = false
            defer { samples = [] }
            return realTime ? Array(samples.prefix(Int(Date().timeIntervalSince(started) * 16_000))) : samples
        }
        return Recording(samples: captured)
    }

    public func cancel() {
        _ = stop()
    }

    /// Parses a standard 16-bit little-endian mono PCM WAV file into `[-1, 1]` Float samples.
    static func loadPCM16MonoWAV(from url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count >= 44,
              String(data: data.subdata(in: 0..<4), encoding: .ascii) == "RIFF",
              String(data: data.subdata(in: 8..<12), encoding: .ascii) == "WAVE" else {
            throw RecorderError.converter
        }
        var offset = 12
        var channels: UInt16 = 0
        var bitsPerSample: UInt16 = 0
        var audioFormat: UInt16 = 0
        var pcmRange: Range<Int>?

        while offset + 8 <= data.count {
            let chunkID = String(data: data.subdata(in: offset..<(offset + 4)), encoding: .ascii) ?? ""
            let chunkSize = Int(readUInt32LE(data, at: offset + 4))
            let bodyStart = offset + 8
            let bodyEnd = bodyStart + chunkSize
            guard bodyEnd <= data.count else { break }

            if chunkID == "fmt " && chunkSize >= 16 {
                audioFormat = readUInt16LE(data, at: bodyStart)
                channels = readUInt16LE(data, at: bodyStart + 2)
                bitsPerSample = readUInt16LE(data, at: bodyStart + 14)
            } else if chunkID == "data" {
                pcmRange = bodyStart..<bodyEnd
                break
            }
            offset = bodyEnd + (chunkSize & 1)
        }

        guard audioFormat == 1, channels == 1, bitsPerSample == 16, let pcmRange else {
            throw RecorderError.converter
        }
        let sampleCount = (pcmRange.upperBound - pcmRange.lowerBound) / 2
        var out = [Float]()
        out.reserveCapacity(sampleCount)
        var cursor = pcmRange.lowerBound
        for _ in 0..<sampleCount {
            let raw = Int16(bitPattern: readUInt16LE(data, at: cursor))
            out.append(Float(raw) / 32768.0)
            cursor += 2
        }
        return out
    }

    private static func readUInt16LE(_ data: Data, at offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }
}
