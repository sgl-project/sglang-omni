#if DEBUG
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKeyboard

/// Simulator-only host view rendering the real `KeyboardView` inside the exact 248 pt
/// extension slot (plus the realistic 58 pt iOS system Globe bar underneath) so
/// `VoxtUITests` can verify rendering, bottom-seam continuity, alignment, zero collisions,
/// and REAL touch interactions across every `UILabKeyboardRecordingUX` and glass style.
struct KeyboardAuditHostView: View {
    let scene: String

    @StateObject private var model: KeyboardModel
    @StateObject private var interactiveState: AuditInteractiveState
    private let isDark: Bool
    private let isInteractive: Bool

    @MainActor
    private final class AuditTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String? = ""
        var documentContextAfterInput: String? = nil
        var selectedText: String? = nil
        let onInsert: ((String) -> Void)?
        let onChange: ((String) -> Void)?

        init(onInsert: ((String) -> Void)? = nil, onChange: ((String) -> Void)? = nil) {
            self.onInsert = onInsert
            self.onChange = onChange
        }

        func insertText(_ text: String) {
            let next = (documentContextBeforeInput ?? "") + text
            documentContextBeforeInput = next
            onInsert?(text)
            onChange?(next)
        }

        func deleteBackward() {
            guard let before = documentContextBeforeInput, !before.isEmpty else { return }
            let next = String(before.dropLast())
            documentContextBeforeInput = next
            onChange?(next)
        }
    }

    @MainActor
    fileprivate final class AuditInteractiveState: ObservableObject {
        @Published var insertedCount = 0
        @Published var cancelCount = 0
        @Published var lastActionWasCancel = false
        @Published var lastInsertedText = ""
        @Published var docText = ""
    }

    @MainActor
    private final class AuditInteractiveBackend: InKeyboardVoiceBackend {
        var isAvailable = true
        private let state: AuditInteractiveState
        private let emitPartials: Bool
        private let longPartials: Bool
        private let finishDelayMs: Int
        private let degradeOnFinish: Bool
        private let streamDuringProcessing: Bool
        private var finishCallCount = 0
        private var repolishCallCount = 0
        private let inputs: [AudioInputOption] = [
            AudioInputOption(id: "builtin-iphone", name: "iPhone Microphone", portType: "MicrophoneBuiltIn", isBuiltIn: true),
            AudioInputOption(id: "bt-airpods-pro", name: "AirPods Pro", portType: "BluetoothHFP", isBuiltIn: false),
        ]
        private var activeInputName = "iPhone Microphone"
        private var partialHandler: (@MainActor (String) -> Void)?
        private var inputDeviceHandler: (@MainActor (String?) -> Void)?
        private var availableInputsHandler: (@MainActor ([AudioInputOption]) -> Void)?
        private var startedHandler: (@MainActor () -> Void)?
        private var polishDegradedHandler: (@MainActor (String) -> Void)?
        private var activeFinishTask: Task<Void, Never>?

        init(
            state: AuditInteractiveState,
            emitPartials: Bool = true,
            longPartials: Bool = false,
            finishDelayMs: Int = 120,
            degradeOnFinish: Bool = false,
            streamDuringProcessing: Bool = false
        ) {
            self.state = state
            self.emitPartials = emitPartials
            self.longPartials = longPartials
            self.finishDelayMs = finishDelayMs
            self.degradeOnFinish = degradeOnFinish
            self.streamDuringProcessing = streamDuringProcessing
        }

        func start(
            onLevel: @escaping @MainActor (Float) -> Void,
            onFailure: @escaping @MainActor (String) -> Void
        ) -> Bool {
            state.lastActionWasCancel = false
            availableInputsHandler?(inputs)
            inputDeviceHandler?(activeInputName)
            startedHandler?()
            onLevel(0.42)
            if emitPartials {
                if streamDuringProcessing {
                    partialHandler?("好的")
                } else if longPartials {
                    partialHandler?("这是一段用来测试长句溢出滚动、向上回看历史记录、回到底部按钮以及顶部和底部余弦 S 曲线渐进融化遮罩的完整测试语音。我们需要确认手指上下滑动时不会误触发结束，点击回到底部后提示会恢复，再轻点文字区域可以立刻结束并插入结果。再补两句确保总高度稳定超过一百八十四点，即使在六点九寸大屏手机上也一定会触发真正的滚动容器溢出状态，让上下两端都能看到丝带融化过渡。")
                } else {
                    partialHandler?("这是一段在真实模拟器里验证点击开始和点击结束的测试语音。")
                }
            }
            return true
        }

        func finish(
            feature: DictationFeature,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) {
            activeFinishTask?.cancel()
            finishCallCount += 1
            let delay = (finishCallCount == 1) ? finishDelayMs : 120
            activeFinishTask = Task { @MainActor in
                if streamDuringProcessing && finishCallCount == 1 {
                    try? await Task.sleep(for: .milliseconds(250))
                    guard !Task.isCancelled else { return }
                    partialHandler?("好的，这是处理中续流更新后的完整实时字幕。")
                    try? await Task.sleep(for: .milliseconds(max(0, delay - 250)))
                } else {
                    try? await Task.sleep(for: .milliseconds(delay))
                }
                guard !Task.isCancelled else { return }
                if degradeOnFinish {
                    polishDegradedHandler?("timeout")
                    onComplete(.success("原始识别文本"))
                } else {
                    onComplete(.success("模拟器交互测试完成"))
                }
            }
        }

        func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {
            polishDegradedHandler = handler
        }

        func repolishRawText(
            _ rawText: String,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) -> Bool {
            repolishCallCount += 1
            if repolishCallCount == 1 {
                struct RepolishFail: Error {}
                onComplete(.failure(RepolishFail()))
            } else {
                onComplete(.success("整理后的文本"))
            }
            return true
        }

        func transcribeInterruptedPCM(
            _ pcm16: Data,
            feature: DictationFeature,
            liveTranscript: String,
            onComplete: @escaping @MainActor (Result<String, Error>) -> Void
        ) -> Bool {
            false
        }

        func cancel() {
            activeFinishTask?.cancel()
            activeFinishTask = nil
            state.cancelCount += 1
            state.lastActionWasCancel = true
        }

        func teardown() {
            activeFinishTask?.cancel()
            activeFinishTask = nil
        }

        func setPartialHandler(_ handler: (@MainActor (String) -> Void)?) {
            partialHandler = handler
        }

        func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?) {
            inputDeviceHandler = handler
        }

        func setStartedHandler(_ handler: (@MainActor () -> Void)?) {
            startedHandler = handler
        }

        func availableAudioInputs() -> [AudioInputOption] {
            inputs
        }

        func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?) {
            availableInputsHandler = handler
            handler?(inputs)
        }

        func switchAudioInput(
            to option: AudioInputOption?,
            completion: @escaping @MainActor (Result<String?, Error>) -> Void
        ) {
            activeInputName = option?.name ?? "iPhone Microphone"
            inputDeviceHandler?(activeInputName)
            completion(.success(activeInputName))
        }
    }

    init(scene: String) {
        self.scene = scene
        self.isDark = !scene.hasSuffix("-light")
        self.isInteractive = scene.hasPrefix("interactive-")
        let iState = AuditInteractiveState()
        _interactiveState = StateObject(wrappedValue: iState)

        let longText = "刚才检查了真机截图，顶部实时文字在系统滚动容器里被自动加了一层模糊遮罩，前两行几乎看不清。这次把边缘模糊关掉，把提示条压平，把底部文字改成绝对居中，确保每一行都清晰锐利、待机到录音主按钮零跳变。"

        if scene.hasPrefix("interactive-") {
            let ux: UILabKeyboardRecordingUX
            let glass: UILabKeyboardGlassStyle
            var emitPartials = true
            var longPartials = false
            var finishDelayMs = 120
            var degradeOnFinish = false
            var streamDuringProcessing = false
            if scene == "interactive-legacy" {
                ux = .legacy
                glass = .tactile
            } else if scene == "interactive-waveOrb" {
                ux = .waveOrb
                glass = .tactile
            } else if scene == "interactive-fullPad-liquidGlass" {
                ux = .fullPad
                glass = .liquidGlass
            } else if scene == "interactive-fullPad-nonStreaming" {
                ux = .fullPad
                glass = .liquidGlass
                emitPartials = false
            } else if scene == "interactive-fullPad-longLyrics" {
                ux = .fullPad
                glass = .liquidGlass
                longPartials = true
            } else if scene == "interactive-fullPad-slowFinish" {
                ux = .fullPad
                glass = .liquidGlass
                finishDelayMs = 15000
                streamDuringProcessing = true
            } else if scene == "interactive-fullPad-polishFail" {
                ux = .fullPad
                glass = .tactile
                degradeOnFinish = true
            } else {
                ux = .fullPad
                glass = .tactile
            }

            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("voxt-ui-audit-\(UUID().uuidString)", isDirectory: true)
            try? FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            let channel = DictationChannel(directory: tempDir, name: "dev.voxt.audit.\(UUID().uuidString)")
            try? channel.setLanguage("zh-Hans")
            try? channel.setUILabConfig(UILabConfig(keyboardRecordingUX: ux, glassStyle: glass))
            if scene == "interactive-fullPad-recovery" {
                channel.savePendingInKeyboardResult(PendingInKeyboardResult(
                    text: "那就要看你觉得这个事情应该怎么安排了。",
                    documentID: nil
                ))
            }
            try? channel.publish(DictationState(
                phase: .ready,
                result: "",
                resultID: 0,
                aliveUntil: Date().addingTimeInterval(600)
            ))

            let backend = AuditInteractiveBackend(
                state: iState,
                emitPartials: emitPartials,
                longPartials: longPartials,
                finishDelayMs: finishDelayMs,
                degradeOnFinish: degradeOnFinish,
                streamDuringProcessing: streamDuringProcessing
            )
            let input = AuditTextInput(
                onInsert: { text in
                    iState.insertedCount += 1
                    iState.lastInsertedText = text
                },
                onChange: { doc in
                    iState.docText = doc
                }
            )
            let km = KeyboardModel(
                channel: channel,
                input: input,
                openApp: { _ in },
                inKeyboardBackend: backend
            )
            _model = StateObject(wrappedValue: km)
            return
        }

        let km = KeyboardModel(
            channel: nil,
            input: AuditTextInput(),
            openApp: { _ in }
        )

        if scene.hasPrefix("fullpad-tactile-") || scene.hasPrefix("fullpad-liquid-") {
            let glass: UILabKeyboardGlassStyle = scene.hasPrefix("fullpad-liquid-") ? .liquidGlass : .tactile
            let cfg = UILabConfig(keyboardRecordingUX: .fullPad, glassStyle: glass)
            let suffix = scene
                .replacingOccurrences(of: "fullpad-tactile-", with: "")
                .replacingOccurrences(of: "fullpad-liquid-", with: "")
            switch suffix {
            case "idle-dark", "idle-light":
                km.configureForVisualAudit(uiLab: cfg, status: .ready, stage: nil)
            case "recovery-dark", "recovery-light":
                km.configureForVisualAudit(
                    uiLab: cfg,
                    status: .ready,
                    stage: nil,
                    recoveryText: "那就要看你觉得这个事情应该怎么安排了。如果今晚先发出内测版，明天早上收集完反馈再决定要不要推给外部测试组。"
                )
            case "recording-long-dark", "recording-long-light":
                km.configureForVisualAudit(
                    uiLab: cfg,
                    status: .recording(0.55),
                    stage: .listening,
                    asrStreamsPartials: true,
                    liveTranscript: longText,
                    hadLiveTranscript: true,
                    startedAt: Date().addingTimeInterval(-32)
                )
            case "processing-dark":
                km.configureForVisualAudit(
                    uiLab: cfg,
                    status: .processing(translating: false),
                    stage: nil,
                    asrStreamsPartials: true,
                    liveTranscript: longText,
                    rawSpeech: longText,
                    hadLiveTranscript: true
                )
            default:
                km.configureForVisualAudit(uiLab: cfg, status: .ready, stage: nil)
            }
            _model = StateObject(wrappedValue: km)
            return
        }

        let waveOrbCfg = UILabConfig(
            keyboardRecordingUX: .waveOrb,
            glassStyle: .tactile,
            transcriptPacing: .instant,
            slowPolishSkipEnabled: true,
            polishFailRepolishEnabled: true,
            designFoundationV2: true
        )
        switch scene {
        case "idle-dark", "idle-light":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .ready,
                stage: nil
            )
        case "idle-notice-dark":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .ready,
                stage: nil,
                showPausedWhileClosed: true
            )
        case "recording-short-dark":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .recording(0.45),
                stage: .listening,
                asrStreamsPartials: true,
                liveTranscript: "今天把键盘对齐和遮罩彻底修好。",
                hadLiveTranscript: true,
                startedAt: Date().addingTimeInterval(-6)
            )
        case "recording-long-dark", "recording-long-light":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .recording(0.55),
                stage: .listening,
                asrStreamsPartials: true,
                liveTranscript: longText,
                hadLiveTranscript: true,
                startedAt: Date().addingTimeInterval(-32)
            )
        case "processing-dark":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .processing(translating: false),
                stage: nil,
                asrStreamsPartials: true,
                liveTranscript: longText,
                rawSpeech: longText,
                hadLiveTranscript: true
            )
        case "demo-long-stream-dark", "demo-long-stream-light":
            km.configureForVisualAudit(
                uiLab: waveOrbCfg,
                status: .ready,
                stage: nil
            )
        default:
            km.configureForVisualAudit(uiLab: waveOrbCfg, status: .ready, stage: nil)
        }
        _model = StateObject(wrappedValue: km)
    }

    private var systemKeyboardSurface: Color {
        isDark ? Color(red: 0.11, green: 0.11, blue: 0.118) : Color(red: 0.85, green: 0.86, blue: 0.88)
    }

    private var auditStateString: String {
        if model.stage != nil { return "recording" }
        if case .processing = model.status { return "processing" }
        if interactiveState.insertedCount > 0 && !interactiveState.lastActionWasCancel {
            return "done"
        }
        return "idle"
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
            if isInteractive {
                VStack(alignment: .leading, spacing: 6) {
                    Text(auditStateString)
                        .font(.system(size: 16, weight: .bold))
                        .accessibilityIdentifier("audit.state")
                    Text("\(interactiveState.insertedCount)")
                        .font(.system(size: 13))
                        .accessibilityIdentifier("audit.insertedCount")
                    Text("\(interactiveState.cancelCount)")
                        .font(.system(size: 13))
                        .accessibilityIdentifier("audit.cancelCount")
                    Text(model.activeInputDevice ?? "none")
                        .font(.system(size: 13))
                        .accessibilityIdentifier("audit.activeMic")
                    Text(interactiveState.lastInsertedText)
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("audit.lastText")
                    Text(interactiveState.docText.replacingOccurrences(of: "\n", with: "<NL>"))
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("audit.docText")
                    Text(model.preferredChoice.rawValue)
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("audit.feature")
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 16)
                .padding(.top, 56)
            }

            Spacer(minLength: 0)

            // Unified host keyboard surface matching UIInputViewController's system container
            // directly into the 58 pt Face ID Globe/Dictation bar below so pixel seam audits
            // immediately catch any unintended backdrop slab ending at y = 248.
            VStack(spacing: 0) {
                KeyboardView(
                    model: model,
                    showsNextKeyboard: false,
                    nextKeyboard: {},
                    returnKeyTitle: nil,
                    returnKeyProminent: false
                )
                .frame(maxWidth: .infinity)
                .frame(height: 248)
                .background(
                    Color.clear
                        .accessibilityElement()
                        .accessibilityLabel("audit.keyboardSlot")
                        .accessibilityIdentifier("audit.keyboardSlot")
                )

                HStack {
                    Image(systemName: "globe")
                        .font(.system(size: 21, weight: .regular))
                        .foregroundStyle(isDark ? Color.white.opacity(0.75) : Color.black.opacity(0.68))
                    Spacer()
                }
                .padding(.horizontal, 34)
                .padding(.top, 8)
                .frame(maxWidth: .infinity)
                .frame(height: 58, alignment: .top)
                .accessibilityIdentifier("audit.systemGlobeBar")
            }
            .background(systemKeyboardSurface)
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
        try? await Task.sleep(for: .milliseconds(1000))
        guard !Task.isCancelled else { return }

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

        model.configureForVisualAudit(
            status: .ready,
            stage: nil,
            canUndo: true
        )
        try? await Task.sleep(for: .milliseconds(1800))
    }
}
#endif
