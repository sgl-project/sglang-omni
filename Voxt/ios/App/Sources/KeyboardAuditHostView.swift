#if DEBUG
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKeyboard

/// Simulator-only host view rendering the real `KeyboardView` inside the exact 248 pt
/// extension slot so `VoxtUITests` can verify iOS 26/27 rendering, blur rules, alignment,
/// zero collisions, and zero-jump orb continuity directly on the simulator.
struct KeyboardAuditHostView: View {
    let scene: String

    @StateObject private var model: KeyboardModel
    private let isDark: Bool

    @MainActor
    private final class AuditTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String? = ""
        var documentContextAfterInput: String? = nil
        var selectedText: String? = nil
        func insertText(_ text: String) {}
        func deleteBackward() {}
    }

    init(scene: String) {
        self.scene = scene
        self.isDark = !scene.hasSuffix("-light")
        let km = KeyboardModel(
            channel: nil,
            input: AuditTextInput(),
            openApp: { _ in }
        )
        let longText = "刚才检查了真机截图，顶部实时文字在系统滚动容器里被自动加了一层模糊遮罩，前两行几乎看不清。这次把边缘模糊关掉，把提示条压平，把底部文字改成绝对居中，确保每一行都清晰锐利、待机到录音主按钮零跳变。"
        switch scene {
        case "idle-dark", "idle-light":
            km.configureForVisualAudit(
                status: .ready,
                stage: nil
            )
        case "idle-notice-dark":
            km.configureForVisualAudit(
                status: .ready,
                stage: nil,
                showPausedWhileClosed: true
            )
        case "recording-short-dark":
            km.configureForVisualAudit(
                status: .recording(0.45),
                stage: .listening,
                asrStreamsPartials: true,
                liveTranscript: "今天把键盘对齐和遮罩彻底修好。",
                hadLiveTranscript: true,
                startedAt: Date().addingTimeInterval(-6)
            )
        case "recording-long-dark", "recording-long-light":
            km.configureForVisualAudit(
                status: .recording(0.55),
                stage: .listening,
                asrStreamsPartials: true,
                liveTranscript: longText,
                hadLiveTranscript: true,
                startedAt: Date().addingTimeInterval(-32)
            )
        case "processing-dark":
            km.configureForVisualAudit(
                status: .processing(translating: false),
                stage: nil,
                asrStreamsPartials: true,
                liveTranscript: longText,
                rawSpeech: longText,
                hadLiveTranscript: true
            )
        case "demo-long-stream-dark", "demo-long-stream-light":
            km.configureForVisualAudit(
                status: .ready,
                stage: nil
            )
        default:
            km.configureForVisualAudit(status: .ready, stage: nil)
        }
        _model = StateObject(wrappedValue: km)
    }

    private static let demoChunks: [String] = [
        "今天", "我们", "把键盘", "里的", "长句子", "实时",
        "流动", "效果", "完整", "跑一遍。",
        "短句", "刚出来", "的时候，", "前两行", "保持", "完全清晰，",
        "没有任何", "系统模糊", "遮挡。",
        "新到的", "词语会", "立刻落位，", "再用约", "0.18 秒",
        "柔和", "显现出来，", "不会突然", "闪一下。",
        "当内容", "超过", "两行后，", "最早的", "那一行",
        "只会", "在顶部", "轻轻", "淡出，",
        "下面", "主按钮", "始终", "稳稳停在", "正中央。"
    ]

    var body: some View {
        VStack(spacing: 0) {
            Spacer(minLength: 0)
            KeyboardView(
                model: model,
                showsNextKeyboard: false,
                nextKeyboard: {},
                returnKeyTitle: nil,
                returnKeyProminent: false
            )
            .frame(maxWidth: .infinity)
            .frame(height: 248)
            .background(isDark ? Color(red: 0.11, green: 0.11, blue: 0.118) : Color(red: 0.85, green: 0.86, blue: 0.88))
        }
        .background(isDark ? Color.black : Color(white: 0.96))
        .ignoresSafeArea(edges: .bottom)
        .preferredColorScheme(isDark ? .dark : .light)
        .task {
            guard scene.hasPrefix("demo-long-stream-") else { return }
            await runLongStreamDemo()
        }
    }

    @MainActor
    private func runLongStreamDemo() async {
        // 0.0 - 1.0 s: Idle
        try? await Task.sleep(for: .milliseconds(1000))
        guard !Task.isCancelled else { return }

        // 1.0 - ~10.0 s: Recording with natural 30 Hz speech envelope + streaming chunks
        let startDate = Date()
        let fullChunks = Self.demoChunks
        var built = ""
        let tickNS: UInt64 = 33_000_000
        let totalTicks = Int(8.8 / 0.033)
        var chunkIdx = 0

        model.configureForVisualAudit(
            status: .recording(0.22),
            stage: .listening,
            asrStreamsPartials: true,
            liveTranscript: "",
            hadLiveTranscript: true,
            startedAt: startDate
        )

        for tick in 0..<totalTicks {
            guard !Task.isCancelled else { return }
            let t = Double(tick) * 0.033
            let clauseDip = (t.truncatingRemainder(dividingBy: 2.1) > 1.85) ? 0.25 : 1.0
            let wave = 0.42 + 0.24 * sin(t * 7.3) + 0.16 * sin(t * 13.7) + 0.08 * cos(t * 3.1)
            let level = Float(min(max(wave * clauseDip, 0.08), 0.88))

            let targetChunk = min(fullChunks.count, Int((t / 8.2) * Double(fullChunks.count)) + 1)
            if t >= 0.35 && chunkIdx < targetChunk {
                while chunkIdx < targetChunk {
                    built += fullChunks[chunkIdx]
                    chunkIdx += 1
                }
            }
            model.configureForVisualAudit(
                status: .recording(level),
                stage: .listening,
                asrStreamsPartials: true,
                liveTranscript: built,
                hadLiveTranscript: true,
                startedAt: startDate
            )
            try? await Task.sleep(nanoseconds: tickNS)
        }
        while chunkIdx < fullChunks.count {
            built += fullChunks[chunkIdx]
            chunkIdx += 1
        }
        model.configureForVisualAudit(
            status: .recording(0.28),
            stage: .listening,
            asrStreamsPartials: true,
            liveTranscript: built,
            hadLiveTranscript: true,
            startedAt: startDate
        )

        // Processing stage (~1.6 s)
        model.configureForVisualAudit(
            status: .processing(translating: false),
            stage: nil,
            asrStreamsPartials: true,
            liveTranscript: built,
            rawSpeech: built,
            hadLiveTranscript: true
        )
        try? await Task.sleep(for: .milliseconds(1600))
        guard !Task.isCancelled else { return }

        // Done stage (~1.8 s) showing Undo while orb stays locked at exact same center
        model.configureForVisualAudit(
            status: .ready,
            stage: nil,
            canUndo: true
        )
        try? await Task.sleep(for: .milliseconds(1800))
    }
}
#endif
