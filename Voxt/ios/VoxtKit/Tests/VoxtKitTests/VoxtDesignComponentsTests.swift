import SwiftUI
import Testing
import VoxtBridge
@testable import VoxtDesign
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI
#if os(macOS)
import AppKit
#endif

/// Verifies all 8 selectable component families in `VoxtDesign`.
@Suite struct VoxtDesignComponentsTests {
    @Test func buttonRolesAndSizesCoverCatalogAndHIGTouchTargets() {
        #expect(VoxtButtonRole.allCases.contains(.glass))
        #expect(VoxtButtonRole.allCases.contains(.glassProminent))
        #expect(VoxtButtonSize.regular.minHeight >= VoxtSpacing.touchTarget)
        #expect(VoxtButtonSize.large.minHeight >= VoxtSpacing.touchTarget)
        #expect(VoxtButtonSize.compact.minHeight < VoxtButtonSize.regular.minHeight)
    }

    @Test func surfaceAndControlVariantsAreComplete() {
        #expect(VoxtCardSurface.allCases == [.filled, .outlined, .elevated, .glass])
        #expect(VoxtSegmentedStyle.allCases == [.pill, .glass])
        #expect(VoxtChipStyle.allCases == [.glass, .subtle, .outlined])
        #expect(VoxtIconButtonStyle.allCases == [.glass, .subtle, .elevated, .ink])
        #expect(VoxtMicOrbStyle.allCases == [.monochrome, .glassRing, .compact])
        #expect(VoxtWaveformVariant.allCases == [.bars, .mini])
        #expect(VoxtKeyStyle.allCases == [.standard, .prominent, .ink])
    }

    @Test func micOrbClampsAudioLevels() {
        #expect(VoxtMicOrbState.idle.clampedLevel == 0)
        #expect(VoxtMicOrbState.recording(level: -0.5).clampedLevel == 0)
        #expect(VoxtMicOrbState.recording(level: 0.42).clampedLevel == CGFloat(Float(0.42)))
        #expect(VoxtMicOrbState.recording(level: 2.5).clampedLevel == 1)
        #expect(VoxtMicOrbState.recording(level: 0.2).isRecording)
        #expect(!VoxtMicOrbState.busy.isRecording)
        #expect(VoxtMicOrbState.busy.isBusy)
    }

    @Test func segmentOptionUsesValueAsID() {
        let opt = VoxtSegmentOption("transcribe", title: "Transcribe", symbol: "waveform")
        #expect(opt.id == "transcribe")
        #expect(opt.title == "Transcribe")
        #expect(opt.symbol == "waveform")
    }

    @Test func aRedrawWithTheOldValueKeepsWhatWasJustTyped() {
        var sync = VoxtTextSync("one")
        // The keyboard has written "one two" into the view; the page redraws before the view reports it.
        let staleRedraw = sync.shouldWrite("one")
        sync.typed("one two")
        let ownText = sync.shouldWrite("one two")
        #expect([staleRedraw, ownText] == [false, false])
        // Paste, Clear and Undo come from the app and still replace the text.
        let cleared = sync.shouldWrite("")
        let again = sync.shouldWrite("")
        let restored = sync.shouldWrite("one two")
        #expect([cleared, again, restored] == [true, false, true])
    }

    @Test func cancelGuardRequiresSecondTapWithinWindow() {
        var guardState = VoxtCancelGuard(timeout: 3.5)
        let t0 = Date(timeIntervalSince1970: 1000)

        // First tap arms confirmation without canceling.
        #expect(guardState.tap(at: t0) == .armed)
        #expect(guardState.isArmed(at: t0.addingTimeInterval(1.0)))

        // Second tap within timeout confirms and disarms.
        #expect(guardState.tap(at: t0.addingTimeInterval(1.5)) == .confirmed)
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(1.6)))

        // Tap after timeout expires re-arms instead of canceling accidentally.
        #expect(guardState.tap(at: t0.addingTimeInterval(2.0)) == .armed)
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(6.0)))
        #expect(guardState.tap(at: t0.addingTimeInterval(6.0)) == .armed)

        // Explicit reset disarms cleanly.
        guardState.reset()
        #expect(!guardState.isArmed(at: t0.addingTimeInterval(6.1)))
    }

    #if os(macOS)
    @MainActor
    private final class PreviewTextInput: TextInput {
        var documentIdentifier: UUID? = UUID()
        var documentContextBeforeInput: String?
        var documentContextAfterInput: String?
        var selectedText: String?
        func insertText(_ text: String) {}
        func deleteBackward() {}
    }

    @Test @MainActor func keyboardViewRendersSnapshotsWhenRequested() throws {
        guard let dir = ProcessInfo.processInfo.environment["VOXT_RENDER_KEYBOARD_DIR"], !dir.isEmpty else {
            return
        }
        let outDir = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        func writeSnapshot(_ view: some View, name: String, dark: Bool) throws {
            let bg = dark ? Color(red: 0.086, green: 0.086, blue: 0.094) : Color(red: 0.922, green: 0.922, blue: 0.937)
            let wrapped = view
                .frame(width: 393, height: 258)
                .background(bg)
                .environment(\.colorScheme, dark ? .dark : .light)
            let renderer = ImageRenderer(content: wrapped)
            renderer.scale = 3.0
            guard let cgImage = renderer.cgImage else { return }
            let rep = NSBitmapImageRep(cgImage: cgImage)
            if let png = rep.representation(using: .png, properties: [:]) {
                try png.write(to: outDir.appendingPathComponent(name))
            }
        }

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("kb-snap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let channel = DictationChannel(directory: tmp, name: "test.voxt.keyboard")
        try channel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))

        let readyModel = KeyboardModel(channel: channel, input: PreviewTextInput(), openApp: { _ in })
        let offModel = KeyboardModel(channel: DictationChannel(directory: tmp.appendingPathComponent("off"), name: "test.voxt.off"), input: PreviewTextInput(), openApp: { _ in })

        try writeSnapshot(KeyboardView(model: readyModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true), name: "kb-faceid-en-light.png", dark: false)
        try writeSnapshot(KeyboardView(model: readyModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true), name: "kb-faceid-en-dark.png", dark: true)
        try writeSnapshot(KeyboardView(model: readyModel, showsNextKeyboard: true, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true), name: "kb-ready-light.png", dark: false)
        try writeSnapshot(KeyboardView(model: readyModel, showsNextKeyboard: true, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true), name: "kb-ready-dark.png", dark: true)
        try writeSnapshot(KeyboardView(model: offModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "Return", returnKeyProminent: false), name: "kb-off-light.png", dark: false)
        try writeSnapshot(KeyboardView(model: offModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "Return", returnKeyProminent: false), name: "kb-off-dark.png", dark: true)

        let zhChannel = DictationChannel(directory: tmp.appendingPathComponent("zh"), name: "test.voxt.zh")
        try zhChannel.setLanguage("zh-Hans")
        try zhChannel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
        let zhModel = KeyboardModel(channel: zhChannel, input: PreviewTextInput(), openApp: { _ in })
        try writeSnapshot(KeyboardView(model: zhModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "发送", returnKeyProminent: true), name: "kb-faceid-zh-light.png", dark: false)
        try writeSnapshot(KeyboardView(model: zhModel, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "发送", returnKeyProminent: true), name: "kb-faceid-zh-dark.png", dark: true)

        // Render edit-to-dictionary suggestion pill in Chinese + Dark/Light mode
        let learnChannel = DictationChannel(directory: tmp.appendingPathComponent("learn"), name: "test.voxt.learn")
        try learnChannel.setLanguage("zh-Hans")
        try learnChannel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
        let learnInput = PreviewTextInput()
        learnInput.documentContextBeforeInput = "我正在用 Voxt 语音输入法"
        learnChannel.saveTrackedInsertion(TrackedInsertion(text: "马克斯语音输入法", prefixAnchor: "我正在用 ", documentID: learnInput.documentIdentifier?.uuidString))
        let learnModel = KeyboardModel(channel: learnChannel, input: learnInput, openApp: { _ in })
        learnModel.checkForDictionaryCorrection()
        try writeSnapshot(KeyboardView(model: learnModel, showsNextKeyboard: true, nextKeyboard: {}, returnKeyTitle: "发送", returnKeyProminent: true), name: "kb-learn-light.png", dark: false)
        try writeSnapshot(KeyboardView(model: learnModel, showsNextKeyboard: true, nextKeyboard: {}, returnKeyTitle: "发送", returnKeyProminent: true), name: "kb-learn-dark.png", dark: true)

        let capsulePreview = VStack(spacing: 18) {
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.15), width: 184, height: 50, accessibilityLabel: "Low") {}
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.55), width: 184, height: 50, accessibilityLabel: "Mid") {}
            VoxtVoiceCaptureCapsule(mode: .recording(levels: [], level: 0.92), width: 184, height: 50, accessibilityLabel: "High") {}
        }
        try writeSnapshot(capsulePreview, name: "siri-wave-light.png", dark: false)
        try writeSnapshot(capsulePreview, name: "siri-wave-dark.png", dark: true)
    }

    @Test @MainActor func keyboardLivePreviewWrapsFourLinesInsideScrollableBoundedHeight() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("kb-live-preview-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        func makeKeyboard(transcript: String, name: String) throws -> KeyboardView {
            let directory = tmp.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let channel = DictationChannel(directory: directory, name: "test.voxt.keyboard.\(name)")
            try channel.publish(DictationState(phase: .recording, aliveUntil: Date().addingTimeInterval(60), partial: transcript))
            let model = KeyboardModel(channel: channel, input: PreviewTextInput(), openApp: { _ in })
            model.refresh()
            #expect(model.liveTranscript == transcript)
            return KeyboardView(model: model, showsNextKeyboard: false, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true)
        }

        let transcript = (1...6).map { "Transcript line \($0) with enough words to wrap at the keyboard width." }.joined(separator: "\n")
        let longHosting = NSHostingView(rootView: try makeKeyboard(transcript: transcript, name: "long").frame(width: 390).voxtThemed())
        let longHeight = longHosting.fittingSize.height
        longHosting.frame = CGRect(x: 0, y: 0, width: 390, height: longHeight)
        longHosting.layoutSubtreeIfNeeded()

        func scrollViews(in view: NSView) -> [NSScrollView] {
            view.subviews.flatMap { subview -> [NSScrollView] in
                let current = (subview as? NSScrollView).map { [$0] } ?? []
                return current + scrollViews(in: subview)
            }
        }

        #expect(scrollViews(in: longHosting).first != nil, "The multiline live transcript must be inside a scroll view")

        let singleHeight = NSHostingView(rootView: try makeKeyboard(transcript: "One line", name: "single").frame(width: 390).voxtThemed()).fittingSize.height
        let font = NSFont.systemFont(ofSize: 13, weight: .medium)
        let lineHeight = font.ascender - font.descender + font.leading
        #expect(longHeight > singleHeight + lineHeight, "A transcript spanning several lines must grow beyond the one-line preview")

        let extendedTranscript = transcript + "\n" + (7...20).map { "Transcript line \($0) with more words." }.joined(separator: "\n")
        let extendedHeight = NSHostingView(rootView: try makeKeyboard(transcript: extendedTranscript, name: "extended").frame(width: 390).voxtThemed()).fittingSize.height
        #expect(extendedHeight == longHeight, "The keyboard height must stop growing once the preview reaches its cap")
    }

    @Test @MainActor func resultCardStaysCompactWithoutLetterWrappingAcrossPhoneWidths() async {
        let harness = Harness(speech: "哈哈哈")
        harness.core.answer = ProcessResult(text: "哈哈哈", latencyMillis: 1)
        let session = harness.session(.transcribe)
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == SessionState.done && session.result == "哈哈哈")

        // Verify ResultCard height stays tight on narrow iPhone SE (375pt), iPhone 14 (390pt),
        // Pro Max (440pt), and wide iPad (834pt) in both English and Simplified Chinese.
        // Broken letter-by-letter button wrapping ("C/o/p/y") inflated height past 230pt.
        for (lang, maxExpectedHeight): (String, CGFloat) in [("en", 195), ("zh-Hans", 195)] {
            for width: CGFloat in [375, 390, 440, 834] {
                let card = ResultCard(session: session)
                    .padding(.horizontal, 16)
                    .voxtReadableColumn()
                    .frame(width: width)
                    .voxtThemed()
                    .environment(\.locale, AppLocalization.locale(for: lang))
                let hosting = NSHostingView(rootView: card)
                let size = hosting.fittingSize
                let msg = "ResultCard height \(Int(size.height))pt at width \(Int(width))pt (\(lang)) suggests broken button wrapping"
                #expect(size.height > 70 && size.height <= maxExpectedHeight, Comment(rawValue: msg))
            }
        }
    }

    @Test @MainActor func multiDeviceMatrixRendersSnapshotsWhenRequested() async throws {
        guard let dir = ProcessInfo.processInfo.environment["VOXT_RENDER_DEVICE_MATRIX_DIR"], !dir.isEmpty else {
            return
        }
        let outDir = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("matrix-snap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        func renderPNG(_ view: some View, width: CGFloat, height: CGFloat, lang: String, dark: Bool, name: String) throws {
            let bg = dark ? Color(red: 0.086, green: 0.086, blue: 0.094) : Color(red: 0.961, green: 0.961, blue: 0.969)
            let wrapped = view
                .frame(width: width, height: height)
                .background(bg)
                .voxtThemed()
                .environment(\.colorScheme, dark ? .dark : .light)
                .environment(\.locale, AppLocalization.locale(for: lang))
            let renderer = ImageRenderer(content: wrapped)
            renderer.scale = 2.0
            guard let cgImage = renderer.cgImage else { return }
            let rep = NSBitmapImageRep(cgImage: cgImage)
            if let png = rep.representation(using: .png, properties: [:]) {
                try png.write(to: outDir.appendingPathComponent(name))
            }
        }

        let devices: [(String, CGFloat, CGFloat, CGFloat)] = [
            ("iphone-se-375", 375, 667, 248),
            ("iphone-14-390", 390, 844, 248),
            ("iphone-16pm-440", 440, 956, 248),
            ("ipad-air-834", 834, 1194, 284),
        ]

        for (tag, w, h, kbH) in devices {
            for (lang, sampleText) in [("en", "哈哈哈"), ("zh-Hans", "你好")] {
                for dark in [false, true] {
                    let mode = dark ? "dark" : "light"
                    let appDir = tmp.appendingPathComponent("\(tag)-\(lang)-\(mode)")
                    try FileManager.default.createDirectory(at: appDir, withIntermediateDirectories: true)
                    let settingsStore = SettingsStore(directory: appDir)
                    var settings = AppSettings()
                    settings.general.language = lang
                    try settingsStore.save(settings)

                    let harness = Harness(speech: sampleText, history: HistoryStore(directory: appDir))
                    harness.core.answer = ProcessResult(text: sampleText, latencyMillis: 1)
                    let model = AppModel(
                        core: harness.core,
                        keys: harness.keys,
                        recorder: FakeRecorder(),
                        directory: appDir,
                        saveDelay: .zero,
                        microphoneAllowed: { true }
                    )
                    let session = harness.session(.transcribe, settings: model.settings)
                    await session.start()
                    session.stop()
                    await session.settled()

                    let cardCanvas = ZStack(alignment: .bottom) {
                        VStack(spacing: VoxtSpacing.sp4) {
                            ResultCard(session: session)
                            Spacer(minLength: 0)
                        }
                        .padding(.horizontal, 16)
                        .padding(.top, 24)
                        .voxtReadableColumn()

                        VoiceView(model: model, session: session)
                            .frame(height: 160)
                    }
                    try renderPNG(cardCanvas, width: w, height: h, lang: lang, dark: dark, name: "voice-\(tag)-\(lang)-\(mode).png")
                }
            }

            let kbDir = tmp.appendingPathComponent("kb-\(tag)")
            try FileManager.default.createDirectory(at: kbDir, withIntermediateDirectories: true)
            let channel = DictationChannel(directory: kbDir, name: "test.voxt.\(tag)")
            try channel.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
            let kbModel = KeyboardModel(channel: channel, input: PreviewTextInput(), openApp: { _ in })
            for dark in [false, true] {
                let mode = dark ? "dark" : "light"
                let kbView = KeyboardView(model: kbModel, showsNextKeyboard: true, nextKeyboard: {}, returnKeyTitle: "Send", returnKeyProminent: true)
                try renderPNG(kbView, width: w, height: kbH, lang: "en", dark: dark, name: "kb-\(tag)-\(mode).png")
            }
        }
    }

    @Test @MainActor func compactIconButtonsNeverCollapseToIconOnlyWidthInListContext() {
        // Even if a parent List sets `.labelStyle(.iconOnly)`, VoxtButtonStyle and VoxtCopyButton
        // must preserve full icon + title text width (never shrinking to a ~34pt icon stub).
        let copyButton = VoxtCopyButton(title: "复制", copiedTitle: "已复制") {}
            .voxtThemed()
            .labelStyle(.iconOnly)
        let copySize = NSHostingView(rootView: copyButton).fittingSize
        #expect(copySize.width >= 60, Comment(rawValue: "VoxtCopyButton collapsed to \(Int(copySize.width))pt"))
        #expect(copySize.height >= 34 && copySize.height <= 44)

        let retryButton = Button("重试", systemImage: "arrow.clockwise") {}
            .buttonStyle(.voxt(.secondary, size: .compact))
            .voxtThemed()
            .labelStyle(.iconOnly)
        let retrySize = NSHostingView(rootView: retryButton).fittingSize
        #expect(retrySize.width >= 60, Comment(rawValue: "Compact Label button collapsed to \(Int(retrySize.width))pt"))
        #expect(retrySize.height >= 34 && retrySize.height <= 44)
    }

    @Test @MainActor func betaBugFixesRenderSnapshotsWhenRequested() throws {
        guard let dir = ProcessInfo.processInfo.environment["VOXT_RENDER_BETA_FIXES_DIR"], !dir.isEmpty else {
            return
        }
        let outDir = URL(fileURLWithPath: dir, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        func renderPNG(_ view: some View, width: CGFloat, height: CGFloat, dark: Bool, name: String) throws {
            let bg = dark ? Color(red: 0.086, green: 0.086, blue: 0.094) : Color(red: 0.949, green: 0.949, blue: 0.969)
            let wrapped = view
                .frame(width: width, height: height)
                .background(bg)
                .voxtThemed()
                .environment(\.colorScheme, dark ? .dark : .light)
                .environment(\.locale, AppLocalization.locale(for: "zh-Hans"))
            let renderer = ImageRenderer(content: wrapped)
            renderer.scale = 2.0
            guard let cgImage = renderer.cgImage else { return }
            let rep = NSBitmapImageRep(cgImage: cgImage)
            if let png = rep.representation(using: .png, properties: [:]) {
                try png.write(to: outDir.appendingPathComponent(name))
            }
        }

        // Visual verification of fixed button row + error notice + unsent retry card at iPhone 14 width (390pt).
        let preview = VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 10) {
                Text("详情按钮（含 .iconOnly 环境）")
                    .voxtText(.sectionHeader)
                HStack(spacing: VoxtSpacing.sp2) {
                    VoxtCopyButton(title: "复制", copiedTitle: "已复制") {}
                    Button {} label: {
                        HStack(spacing: 6) {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 12, weight: .semibold))
                            Text("分享")
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    Button {} label: {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.clockwise")
                                .font(.system(size: 12, weight: .semibold))
                            Text("重试")
                        }
                    }
                    .buttonStyle(.voxt(.secondary, size: .compact))
                }
                .labelStyle(.iconOnly)
            }
            .padding(16)
            .background(RoundedRectangle(cornerRadius: 14).fill(Color.gray.opacity(0.12)))

            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                Button {} label: {
                    Text("测试连接")
                }
                .buttonStyle(.voxt(.secondary, size: .regular, fullWidth: true))

                VoxtNotice(
                    tone: .error,
                    message: "语言模型已返回 HTTP 401：You didn't provide an API key. You need to provide your API key in an Authorization header."
                )
            }
            .padding(.horizontal, 2)
        }
        .padding(16)

        try renderPNG(preview, width: 390, height: 420, dark: false, name: "beta-fixes-390-light.png")
        try renderPNG(preview, width: 390, height: 420, dark: true, name: "beta-fixes-390-dark.png")

        // Visual verification of Translate header invariance across short, medium, and long target languages.
        let translatePreview = VStack(alignment: .leading, spacing: 18) {
            ForEach(["英语", "阿拉伯语", "西班牙语（墨西哥）", "葡萄牙语（巴西）"], id: \.self) { langLabel in
                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        Text("翻译为")
                            .voxtText(.footnote)
                            .foregroundStyle(.secondary)
                        Spacer(minLength: 0)
                        VoxtActionChip(langLabel, trailingSymbol: "chevron.down", style: .outlined)
                    }
                    Text("说话或在下方写下文字，Voxt 会为你翻译。")
                        .voxtText(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(12)
                .background(RoundedRectangle(cornerRadius: 12).fill(Color.gray.opacity(0.08)))
            }
        }
        .padding(16)

        try renderPNG(translatePreview, width: 390, height: 440, dark: false, name: "translate-header-390-light.png")
        try renderPNG(translatePreview, width: 390, height: 440, dark: true, name: "translate-header-390-dark.png")
    }

    @Test @MainActor func translateHeaderHeightIsInvariantAcrossTargetLanguages() {
        // Switching target language (short vs long localized names) must never cause
        // the Translate header text to reflow onto different line counts or shift layout vertically.
        for width: CGFloat in [375, 390, 440] {
            var measuredHeights: [CGFloat] = []
            for label in ["英语", "阿拉伯语", "塞尔维亚语", "葡萄牙语（巴西）", "English", "Portuguese (Brazil)"] {
                let header = VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        Text("翻译为")
                            .voxtText(.footnote)
                        Spacer(minLength: 0)
                        VoxtActionChip(label, trailingSymbol: "chevron.down", style: .outlined)
                    }
                    Text("说话或在下方写下文字，Voxt 会为你翻译。")
                        .voxtText(.footnote)
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 16)
                .frame(width: width)
                .voxtThemed()
                let size = NSHostingView(rootView: header).fittingSize
                measuredHeights.append(size.height)
            }
            let minH = measuredHeights.min() ?? 0
            let maxH = measuredHeights.max() ?? 0
            #expect(maxH - minH < 1.0, Comment(rawValue: "Translate header height drifted (\(minH)...\(maxH)) at \(Int(width))pt"))
        }
    }
    #endif
}
