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
        default:
            km.configureForVisualAudit(status: .ready, stage: nil)
        }
        _model = StateObject(wrappedValue: km)
    }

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
    }
}
#endif
