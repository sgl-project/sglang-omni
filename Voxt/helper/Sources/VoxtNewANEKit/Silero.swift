import Foundation

/// Silero VAD v6 (16 kHz) on the CPU.
/// Weights: vad.silero, which Voxt already installs for the speech models
/// (mlx-community/silero-vad-v6, MLX layout, conv weights [out][kernel][in]).
/// The forward pass matches sglang_omni_mlx/native/src/silero_vad. Each 512-sample chunk, with the
/// 64 samples before it, goes through a learnt STFT, four convolutions and an LSTM whose state
/// carries over between chunks. The output is the probability that the chunk is speech.
public final class Silero: @unchecked Sendable {
    public static let chunk = 512, context = 64
    static let hidden = 128, pad = 64

    let stft: [Float]            // [258][256]
    let convs: [(w: [Float], b: [Float], out: Int, inp: Int, stride: Int)]
    let wx: [Float], wh: [Float], bias: [Float] // [512][128], [512][128], [512]
    let finalW: [Float], finalB: Float

    /// One stream's carried state.
    public struct State: Sendable {
        var h = [Float](repeating: 0, count: Silero.hidden)
        var c = [Float](repeating: 0, count: Silero.hidden)
        var context = [Float](repeating: 0, count: Silero.context)
        public init() {}
    }

    public init(dir: URL) throws {
        let t = try SafeTensors(url: dir.appendingPathComponent("model.safetensors"))
        func w(_ n: String) throws -> [Float] { try t.floats("vad_16k." + n) }
        stft = try w("stft_conv.weight")
        convs = [
            (try w("conv1.weight"), try w("conv1.bias"), 128, 129, 1),
            (try w("conv2.weight"), try w("conv2.bias"), 64, 128, 2),
            (try w("conv3.weight"), try w("conv3.bias"), 64, 64, 2),
            (try w("conv4.weight"), try w("conv4.bias"), 128, 64, 1),
        ]
        wx = try w("lstm.Wx"); wh = try w("lstm.Wh"); bias = try w("lstm.bias")
        finalW = try w("final_conv.weight"); finalB = try w("final_conv.bias")[0]
    }

    /// The probability that chunk (512 samples, [-1, 1)) is speech, carrying state.
    public func probability(_ chunk: ArraySlice<Float>, _ state: inout State) -> Float {
        // context + chunk, then a right-only reflect pad of 64 (x[n-2], x[n-3], …)
        var x = state.context + Array(chunk)
        let n = x.count
        for i in stride(from: n - 2, to: n - Self.pad - 2, by: -1) { x.append(x[i]) }
        state.context = Array(chunk.suffix(Self.context))
        // learnt STFT: kernel 256, hop 128 → 4 frames of 129 magnitudes
        let frames = (x.count - 256) / 128 + 1
        var mag = [Float](repeating: 0, count: frames * 129)
        x.withUnsafeBufferPointer { xp in
            stft.withUnsafeBufferPointer { wp in
                for f in 0..<frames {
                    let base = xp.baseAddress! + f * 128
                    for k in 0..<129 {
                        var re: Float = 0, im: Float = 0
                        let wr = wp.baseAddress! + k * 256, wi = wp.baseAddress! + (k + 129) * 256
                        for j in 0..<256 { re += wr[j] * base[j]; im += wi[j] * base[j] }
                        mag[f * 129 + k] = (re * re + im * im).squareRoot()
                    }
                }
            }
        }
        // four convolutions (kernel 3, padding 1), ReLU
        var y = mag, len = frames
        for c in convs { (y, len) = Self.conv(y, len, c.w, c.b, c.out, c.inp, c.stride) }
        // the LSTM over the steps (one for a 512-sample chunk), then ReLU, 1×1 conv, sigmoid
        var sum: Float = 0
        for s in 0..<len {
            let xs = y[(s * Self.hidden)..<((s + 1) * Self.hidden)]
            step(Array(xs), &state)
            var z = finalB
            for i in 0..<Self.hidden { z += finalW[i] * max(0, state.h[i]) }
            sum += 1 / (1 + exp(-z))
        }
        return sum / Float(len)
    }

    func step(_ x: [Float], _ st: inout State) {
        let H = Self.hidden
        var g = bias
        for j in 0..<(4 * H) {
            var a: Float = 0
            let rx = j * H
            for i in 0..<H { a += wx[rx + i] * x[i] + wh[rx + i] * st.h[i] }
            g[j] += a
        }
        func sig(_ v: Float) -> Float { 1 / (1 + exp(-v)) }
        for i in 0..<H {
            let c = sig(g[H + i]) * st.c[i] + sig(g[i]) * tanh(g[2 * H + i])
            st.c[i] = c
            st.h[i] = sig(g[3 * H + i]) * tanh(c)
        }
    }

    /// Conv1d, MLX layout: x [len][inp], w [out][3][inp], padding 1.
    static func conv(_ x: [Float], _ len: Int, _ w: [Float], _ b: [Float], _ out: Int, _ inp: Int, _ s: Int) -> ([Float], Int) {
        let olen = (len + 2 - 3) / s + 1
        var y = [Float](repeating: 0, count: olen * out)
        for t in 0..<olen {
            for o in 0..<out {
                var a = b[o]
                for k in 0..<3 {
                    let src = t * s + k - 1
                    if src < 0 || src >= len { continue }
                    let wr = (o * 3 + k) * inp, xr = src * inp
                    for i in 0..<inp { a += w[wr + i] * x[xr + i] }
                }
                y[t * out + o] = max(0, a)
            }
        }
        return (y, olen)
    }
}

/// The float32 tensors of a .safetensors file.
struct SafeTensors {
    let data: Data
    let header: [String: Any]
    let base: Int

    init(url: URL) throws {
        data = try Data(contentsOf: url, options: .alwaysMapped)
        let n = data.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        header = (try JSONSerialization.jsonObject(with: data.subdata(in: 8..<(8 + n))) as? [String: Any]) ?? [:]
        base = 8 + n
    }

    func floats(_ name: String) throws -> [Float] {
        guard let e = header[name] as? [String: Any], (e["dtype"] as? String) == "F32",
              let o = e["data_offsets"] as? [Int], o.count == 2 else { throw CocoaError(.fileReadCorruptFile) }
        return data.subdata(in: (base + o[0])..<(base + o[1])).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}
