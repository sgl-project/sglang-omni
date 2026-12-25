import SwiftUI
import VoxtBridge
#if os(iOS)
import UIKit
#endif

/// The Voxt voice-first keyboard: a top mode switcher or live status pill,
/// a centered monochrome voice control with live waveform, and a minimal
/// utility dock for space, delete, and return.
public struct KeyboardView: View {
    @ObservedObject var model: KeyboardModel
    /// Whether to show the next-keyboard key (UIInputViewController's
    /// needsInputModeSwitchKey).
    let showsNextKeyboard: Bool
    let nextKeyboard: () -> Void
    @Environment(\.colorScheme) private var scheme
    @Namespace private var modePill
    /// A finger is on the hero button (one press per touch).
    @State private var touching = false
    /// Gesture-tracked press state, automatically reset by SwiftUI on system cancellation.
    @GestureState private var orbPressing = false
    /// The mode active when the current press began, so a tap without
    /// sliding keeps the selected mode while a horizontal slide switches it.
    @State private var dragBase: DictationFeature = .transcribe

    /// How far the finger slides before the side changes.
    static let sideDistance: CGFloat = 36

    public init(model: KeyboardModel, showsNextKeyboard: Bool, nextKeyboard: @escaping () -> Void) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
    }

    public var body: some View {
        VStack(spacing: 0) {
            topBar
                .frame(height: 36)
                .padding(.top, 10)
            Spacer(minLength: 6)
            centerStage
                .animation(.spring(response: 0.3, dampingFraction: 0.84), value: stageKey)
            Spacer(minLength: 6)
            dock
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .environment(\.locale, AppLocalization.locale(for: model.language, supported: AppLocalization.supportedLocales(in: Bundle.module)))
        .onAppear(perform: model.appear)
        .onDisappear {
            touching = false
            model.disappear()
        }
    }

    /// Coarse visual state key for smooth transitions between stages.
    private var stageKey: Int {
        if model.stage == .listening { return 1 }
        switch model.status {
        case .processing: return 2
        case .off: return 3
        case .needsFullAccess: return 4
        default: return 0
        }
    }

    // MARK: Top bar

    @ViewBuilder
    private var topBar: some View {
        if model.stage == .listening {
            listeningPill
        } else {
            switch model.status {
            case .processing(let translating):
                processingPill(translating: translating)
            case .off, .needsFullAccess:
                Text("Voxt")
                    .font(.system(size: 13, weight: .semibold, design: .rounded))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(pillTrackFill))
            default:
                modeSwitcher
            }
        }
    }

    private var modeSwitcher: some View {
        let active = model.stage == .choosing ? model.choice : model.preferredChoice
        return HStack(spacing: 2) {
            modeSegment(.transcribe, title: K("Transcribe"), symbol: "waveform", selected: active == .transcribe)
            modeSegment(.translate, title: K("Translate"), symbol: "character.bubble", selected: active == .translate)
        }
        .padding(3)
        .background(
            Capsule()
                .fill(pillTrackFill)
                .overlay(Capsule().stroke(hairlineColor, lineWidth: 0.5))
        )
        .animation(.spring(response: 0.26, dampingFraction: 0.82), value: active)
    }

    private func modeSegment(_ feature: DictationFeature, title: String, symbol: String, selected: Bool) -> some View {
        Button {
            guard model.stage != .choosing else { return }
            if model.preferredChoice != feature {
                Haptics.select()
                model.select(feature)
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: symbol)
                    .font(.system(size: 11.5, weight: .semibold))
                Text(title)
                    .font(.system(size: 13, weight: selected ? .semibold : .medium))
            }
            .foregroundStyle(selected ? Color.primary : Color.secondary)
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background {
                if selected {
                    Capsule()
                        .fill(pillThumbFill)
                        .shadow(color: .black.opacity(scheme == .dark ? 0.32 : 0.09), radius: 3, x: 0, y: 1)
                        .matchedGeometryEffect(id: "modeThumb", in: modePill)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private var listeningPill: some View {
        Button {
            let next: DictationFeature = model.choice == .transcribe ? .translate : .transcribe
            Haptics.select()
            model.select(next)
        } label: {
            HStack(spacing: 8) {
                RecordingDot()
                Text(model.choice == .translate ? K("Translate") : K("Transcribe"))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.primary)
                Circle()
                    .fill(Color.secondary.opacity(0.45))
                    .frame(width: 3, height: 3)
                Elapsed(since: model.startedAt)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .background(
                Capsule()
                    .fill(pillTrackFill)
                    .overlay(Capsule().stroke(hairlineColor, lineWidth: 0.5))
            )
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
    }

    private func processingPill(translating: Bool) -> some View {
        HStack(spacing: 6) {
            Image(systemName: "sparkles")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(Color.secondary)
            Text(translating ? K("Translate") : K("Transcribe"))
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(Color.secondary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(
            Capsule()
                .fill(pillTrackFill)
                .overlay(Capsule().stroke(hairlineColor, lineWidth: 0.5))
        )
    }

    // MARK: Center stage

    @ViewBuilder
    private var centerStage: some View {
        if model.stage == .listening {
            listeningStage
        } else {
            switch model.status {
            case .processing(let translating):
                processingStage(translating: translating)
            case .off:
                offStage
            case .needsFullAccess:
                fullAccessStage
            default:
                readyStage
            }
        }
    }

    /// Idle and press-to-choose: large centered monochrome hero orb and caption.
    private var readyStage: some View {
        VStack(spacing: 10) {
            HStack(spacing: 18) {
                if model.status == .waking {
                    // A tap on the orb keeps the press: this is the way to give it up.
                    roundControl(symbol: "xmark", prominent: false, label: K("Cancel")) {
                        Haptics.key()
                        model.cancel()
                    }
                } else if model.saved != nil {
                    if case .failed = model.status {
                        roundControl(symbol: "clock", prominent: false, label: K("History")) {
                            Haptics.key()
                            model.openHistory()
                        }
                    } else {
                        roundControl(symbol: "trash", prominent: false, label: K("Delete")) {
                            Haptics.key()
                            model.discardSaved()
                        }
                    }
                }
                heroOrb
                if model.status == .waking {
                    Color.clear.frame(width: 48, height: 48).accessibilityHidden(true)
                } else if model.saved != nil {
                    if case .failed = model.status {
                        roundControl(symbol: "arrow.clockwise", prominent: true, label: K("Retry")) {
                            Haptics.key()
                            model.retry()
                        }
                    } else {
                        Color.clear.frame(width: 48, height: 48).accessibilityHidden(true)
                    }
                }
            }
            captionArea
        }
        .padding(.horizontal, 16)
    }

    private var heroOrb: some View {
        let activeChoosing = model.stage == .choosing
        return ZStack {
            Circle()
                .stroke(Color.primary.opacity(scheme == .dark ? 0.13 : 0.08), lineWidth: 1)
                .frame(width: 102, height: 102)
            Circle()
                .fill(Color.primary.opacity(scheme == .dark ? 0.16 : 0.10))
                .frame(width: 88, height: 88)
                .scaleEffect(activeChoosing ? 1.12 + CGFloat(level) * 0.24 : 1)
                .opacity(activeChoosing ? 1 : 0)
                .animation(.easeOut(duration: 0.12), value: level)
            Circle()
                .fill(heroGradient)
                .overlay(
                    Circle()
                        .stroke(heroRimStroke, lineWidth: 0.75)
                )
                .shadow(
                    color: .black.opacity(touching ? (scheme == .dark ? 0.28 : 0.14) : (scheme == .dark ? 0.48 : 0.24)),
                    radius: touching ? 6 : 14,
                    x: 0,
                    y: touching ? 2 : 6
                )
                .frame(width: 86, height: 86)
            Image(systemName: "mic.fill")
                .font(.system(size: 28, weight: .medium))
                .foregroundStyle(heroForeground)
        }
        .scaleEffect(touching ? 0.93 : 1.0)
        .animation(.spring(response: 0.22, dampingFraction: 0.72), value: touching)
        .frame(width: 108, height: 108)
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .updating($orbPressing) { _, state, _ in
                    state = true
                }
                .onChanged { value in
                    if !touching {
                        touching = true
                        dragBase = model.preferredChoice
                        Haptics.press()
                        model.press()
                    }
                    let choice = Self.choice(for: value.translation, startingFrom: dragBase)
                    if model.stage == .choosing && choice != model.choice {
                        Haptics.select()
                        model.choice = choice
                    }
                }
                .onEnded { _ in
                    endOrbTouch()
                }
        )
        .onChange(of: orbPressing) { _, active in
            if !active {
                endOrbTouch()
            }
        }
        .onDisappear {
            touching = false
        }
        .accessibilityElement()
        .accessibilityLabel(K("Speak"))
        .accessibilityHint(K("Slide left to transcribe, right to translate."))
        .accessibilityAction {
            model.press()
            model.release()
        }
    }

    @ViewBuilder
    private var captionArea: some View {
        switch model.caption {
        case .choosing(let choice):
            Text(choice == .translate
                 ? K("Release to translate · slide left to transcribe")
                 : K("Release to transcribe · slide right to translate"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.secondary)
                .lineLimit(1)
                .minimumScaleFactor(0.85)
                .frame(minHeight: 24)
        case .warning(let alert, let undo):
            HStack(spacing: 6) {
                HStack(spacing: 5) {
                    Image(systemName: "exclamationmark.circle.fill")
                        .font(.system(size: 12))
                    Text(withSavedNotice(alert))
                        .font(.system(size: 12, weight: .medium))
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                }
                .foregroundStyle(Color.orange)
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(
                    Capsule()
                        .fill(Color.orange.opacity(scheme == .dark ? 0.16 : 0.11))
                )
                .frame(minHeight: 24)
                if undo {
                    undoPill
                }
            }
        case .undo:
            undoPill
        case .speak:
            Text(model.saved != nil && model.status == .ready ? K("Saved in History") : K("Tap to speak"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.secondary)
                .frame(minHeight: 24)
        case .waking:
            Text(K("Waking Voxt…"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.secondary)
                .frame(minHeight: 24)
        }
    }

    /// The pill that takes back the last answer, alone or beside a warning.
    private var undoPill: some View {
        Button {
            Haptics.key()
            model.undo()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "arrow.uturn.backward")
                    .font(.system(size: 12, weight: .semibold))
                Text(K("Undo"))
                    .font(.system(size: 12.5, weight: .medium))
            }
            .foregroundStyle(Color.primary)
            .padding(.horizontal, 12)
            .padding(.vertical, 5)
            .background(Capsule().fill(pillTrackFill).overlay(Capsule().stroke(hairlineColor, lineWidth: 0.5)))
            .frame(minHeight: 24)
        }
        .buttonStyle(.plain)
    }

    /// Recording hands-free: symmetric cancel, dead-center waveform pill, finish.
    private var listeningStage: some View {
        VStack(spacing: 14) {
            HStack(spacing: 18) {
                roundControl(symbol: "xmark", prominent: false, label: K("Cancel")) {
                    Haptics.key()
                    model.cancel()
                }
                Button {
                    Haptics.release()
                    model.finish()
                } label: {
                    ZStack {
                        Capsule()
                            .fill(Color.primary.opacity(scheme == .dark ? 0.12 : 0.08))
                            .frame(width: 174, height: 82)
                            .scaleEffect(1 + CGFloat(level) * 0.08)
                            .animation(.easeOut(duration: 0.12), value: level)
                        monochromeCapsule(shadowRadius: 14, shadowY: 6, shadowOpacity: scheme == .dark ? 0.45 : 0.22)
                        Waveform(levels: model.levels)
                            .foregroundStyle(heroForeground)
                            .frame(width: 124, height: 34)
                    }
                    .frame(width: 174, height: 82)
                }
                .buttonStyle(TactilePressStyle())
                .accessibilityLabel(K("Finish"))
                roundControl(symbol: "checkmark", prominent: true, label: K("Finish")) {
                    Haptics.release()
                    model.finish()
                }
            }
            Text(K("Tap to finish"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.secondary)
                .frame(minHeight: 20)
        }
        .padding(.horizontal, 16)
    }

    /// Processing: keeps the exact capsule geometry as recording so it never jumps.
    private func processingStage(translating: Bool) -> some View {
        VStack(spacing: 14) {
            HStack(spacing: 18) {
                roundControl(symbol: "xmark", prominent: false, label: K("Cancel")) {
                    Haptics.key()
                    model.cancelProcessing()
                }
                Button {
                    Haptics.key()
                    model.cancelProcessing()
                } label: {
                    ZStack {
                        monochromeCapsule(shadowRadius: 12, shadowY: 5, shadowOpacity: scheme == .dark ? 0.40 : 0.18)
                        HStack(spacing: 10) {
                            ProgressView()
                                .tint(heroForeground)
                            Text(model.progressMessage.isEmpty ? (translating ? K("Translating…") : K("Transcribing…")) : model.progressMessage)
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(heroForeground)
                                .lineLimit(1)
                                .minimumScaleFactor(0.85)
                        }
                        .padding(.horizontal, 18)
                        .frame(width: 164, height: 74)
                    }
                    .frame(width: 174, height: 82)
                }
                .buttonStyle(TactilePressStyle())
                .accessibilityLabel(K("Cancel"))
                Color.clear
                    .frame(width: 48, height: 48)
                    .accessibilityHidden(true)
            }
            Text(K("Tap to cancel"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(Color.secondary)
                .frame(minHeight: 20)
        }
        .padding(.horizontal, 16)
    }

    private func monochromeCapsule(shadowRadius: CGFloat, shadowY: CGFloat, shadowOpacity: Double) -> some View {
        Capsule()
            .fill(heroGradient)
            .overlay(Capsule().stroke(heroRimStroke, lineWidth: 0.75))
            .shadow(color: .black.opacity(shadowOpacity), radius: shadowRadius, x: 0, y: shadowY)
            .frame(width: 164, height: 74)
    }

    private func endOrbTouch() {
        guard touching else { return }
        touching = false
        if model.isRecording {
            Haptics.release()
        }
        model.release()
    }

    private var offStage: some View {
        VStack(spacing: 10) {
            ZStack {
                Circle()
                    .fill(pillTrackFill)
                    .overlay(Circle().stroke(hairlineColor, lineWidth: 0.5))
                    .frame(width: 46, height: 46)
                Image(systemName: "mic")
                    .font(.system(size: 19, weight: .medium))
                    .foregroundStyle(Color.secondary)
            }
            Text(model.offMessage.isEmpty ? K("Open Voxt once to keep voice input ready in any app.") : model.offMessage)
                .font(.system(size: 13))
                .foregroundStyle(Color.secondary)
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .padding(.horizontal, 24)
            Button {
                Haptics.press()
                model.activateApp()
            } label: {
                HStack(spacing: 6) {
                    Text(K("Open Voxt"))
                        .font(.system(size: 15, weight: .semibold))
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 12, weight: .bold))
                }
                .foregroundStyle(heroForeground)
                .padding(.horizontal, 22)
                .frame(height: 42)
                .background(
                    Capsule()
                        .fill(heroGradient)
                        .overlay(Capsule().stroke(heroRimStroke, lineWidth: 0.75))
                        .shadow(color: .black.opacity(scheme == .dark ? 0.35 : 0.16), radius: 8, x: 0, y: 3)
                )
            }
            .buttonStyle(TactilePressStyle())
        }
    }

    private var fullAccessStage: some View {
        VStack(spacing: 8) {
            ZStack {
                Circle()
                    .fill(Color.orange.opacity(scheme == .dark ? 0.18 : 0.12))
                    .frame(width: 46, height: 46)
                Image(systemName: "lock.fill")
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(Color.orange)
            }
            Text(K("Allow Full Access"))
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(Color.primary)
            Text(K("Settings → General → Keyboard → Keyboards → Voxt"))
                .font(.system(size: 12.5))
                .foregroundStyle(Color.secondary)
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .padding(.horizontal, 24)
        }
    }

    private func roundControl(symbol: String, prominent: Bool, label: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: prominent ? 17 : 15, weight: .semibold))
                .foregroundStyle(prominent ? Color.primary : Color.secondary)
                .frame(width: 48, height: 48)
                .background(
                    Circle()
                        .fill(prominent ? elevatedControlFill : softControlFill)
                        .overlay(Circle().stroke(hairlineColor, lineWidth: 0.5))
                        .shadow(
                            color: .black.opacity(prominent ? (scheme == .dark ? 0.32 : 0.11) : 0),
                            radius: 5,
                            x: 0,
                            y: 2
                        )
                )
                .contentShape(Circle())
        }
        .buttonStyle(TactilePressStyle())
        .accessibilityLabel(label)
    }

    // MARK: Slide selection

    /// The side a finger at translation chooses when starting from transcribe: right translates.
    static func choice(for translation: CGSize) -> DictationFeature {
        choice(for: translation, startingFrom: .transcribe)
    }

    /// Keeps base unless the finger slides past sideDistance left (transcribe) or right (translate).
    static func choice(for translation: CGSize, startingFrom base: DictationFeature) -> DictationFeature {
        if translation.width > sideDistance { return .translate }
        if translation.width < -sideDistance { return .transcribe }
        return base
    }

    // MARK: Bottom utility dock

    private var dock: some View {
        HStack(spacing: 8) {
            if showsNextKeyboard {
                DockKey(prominent: false, scheme: scheme, action: nextKeyboard) {
                    Image(systemName: "globe")
                        .font(.system(size: 17, weight: .medium))
                }
                .frame(width: 46)
                .accessibilityLabel(K("Next keyboard"))
            }
            DockKey(prominent: true, scheme: scheme, action: { model.type(" ") }) {
                Text(K("space"))
                    .font(.system(size: 15, weight: .medium))
            }
            RepeatingDockKey(scheme: scheme, action: model.deleteBackward) {
                Image(systemName: "delete.left")
                    .font(.system(size: 17, weight: .medium))
            }
            .frame(width: 54)
            .accessibilityLabel(K("Delete"))
            DockKey(prominent: false, scheme: scheme, action: { model.type("\n") }) {
                Text(K("Return"))
                    .font(.system(size: 15, weight: .medium))
            }
            .frame(width: 74)
        }
        .frame(height: 44)
    }

    // MARK: Styling tokens

    private var heroGradient: LinearGradient {
        if scheme == .dark {
            return LinearGradient(
                colors: [Color(white: 0.98), Color(white: 0.89)],
                startPoint: .top,
                endPoint: .bottom
            )
        }
        return LinearGradient(
            colors: [Color(white: 0.18), Color(white: 0.08)],
            startPoint: .top,
            endPoint: .bottom
        )
    }

    private var heroForeground: Color {
        scheme == .dark ? Color(white: 0.09) : Color.white
    }

    private var heroRimStroke: Color {
        scheme == .dark ? Color.white.opacity(0.6) : Color.white.opacity(0.16)
    }

    private var pillTrackFill: Color {
        scheme == .dark ? Color.white.opacity(0.09) : Color.black.opacity(0.06)
    }

    private var pillThumbFill: Color {
        scheme == .dark ? Color(white: 0.28) : Color.white
    }

    private var softControlFill: Color {
        scheme == .dark ? Color.white.opacity(0.10) : Color.black.opacity(0.065)
    }

    private var elevatedControlFill: Color {
        scheme == .dark ? Color.white.opacity(0.20) : Color.white.opacity(0.95)
    }

    private var hairlineColor: Color {
        scheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.06)
    }

    private var level: Float {
        if case .recording(let level) = model.status { return level }
        return 0
    }

    /// Resolves a keyboard string for an explicit or system UI language tag.
    static func localized(_ key: String, language: String) -> String {
        AppLocalization.string(key, in: Bundle.module, language: language)
    }

    /// A keyboard string resolved for the app's chosen UI language.
    private func K(_ key: String) -> String {
        Self.localized(key, language: model.language)
    }

    /// A failure that kept its take says so beside the app's words: the
    /// recording is in History, ready to retry.
    private func withSavedNotice(_ alert: String) -> String {
        if case .failed = model.status, model.saved != nil {
            return alert + " " + K("Your recording is saved.")
        }
        return alert
    }
}

/// Subtle breathing live recording indicator dot.
private struct RecordingDot: View {
    @State private var pulsing = false

    var body: some View {
        Circle()
            .fill(Color(red: 0.94, green: 0.25, blue: 0.23))
            .frame(width: 7, height: 7)
            .opacity(pulsing ? 0.35 : 1)
            .animation(.easeInOut(duration: 0.9).repeatForever(autoreverses: true), value: pulsing)
            .onAppear { pulsing = true }
    }
}

/// Centered, perceptually boosted live waveform with a gentle bell-curve taper.
struct Waveform: View {
    var levels: [Float]

    var body: some View {
        GeometryReader { geometry in
            let count = KeyboardModel.levelCount
            HStack(alignment: .center, spacing: 2.5) {
                ForEach(0..<count, id: \.self) { i in
                    let index = levels.count - count + i
                    let raw = index >= 0 ? Double(max(0, min(1, levels[index]))) : 0
                    let shaped = raw > 0.005 ? pow(raw, 0.62) : 0
                    let position = count > 1 ? Double(i) / Double(count - 1) : 0.5
                    let envelope = 0.42 + 0.58 * sin(.pi * position)
                    let barHeight = max(4, geometry.size.height * CGFloat(shaped * envelope))
                    Capsule()
                        .frame(width: 2.5, height: barHeight)
                        .opacity(0.45 + 0.55 * shaped)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        }
        .animation(.easeOut(duration: 0.11), value: levels)
    }
}

/// The time since a date, as m:ss, every second.
struct Elapsed: View {
    var since: Date?

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let seconds = max(0, Int(context.date.timeIntervalSince(since ?? context.date)))
            Text(String(format: "%d:%02d", seconds / 60, seconds % 60))
                .font(.system(size: 13, weight: .medium).monospacedDigit())
                .foregroundStyle(Color.secondary)
        }
    }
}

/// A soft rounded dock key.
struct DockKey<Label: View>: View {
    var prominent: Bool
    var scheme: ColorScheme
    var action: () -> Void
    @ViewBuilder var label: () -> Label

    var body: some View {
        Button {
            Haptics.key()
            action()
        } label: {
            label()
                .foregroundStyle(Color.primary)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(DockKeySurface(prominent: prominent, scheme: scheme))
        }
        .buttonStyle(TactilePressStyle())
    }
}

/// The delete key: once on touch, then repeating while held.
struct RepeatingDockKey<Label: View>: View {
    var scheme: ColorScheme
    var action: () -> Void
    @ViewBuilder var label: () -> Label
    @State private var repeating: Task<Void, Never>?
    @GestureState private var pressing = false

    var body: some View {
        let pressed = repeating != nil
        label()
            .foregroundStyle(Color.primary)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(DockKeySurface(prominent: false, scheme: scheme, pressed: pressed))
            .scaleEffect(pressed ? 0.96 : 1)
            .animation(.easeOut(duration: 0.12), value: pressed)
            .contentShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .gesture(
                DragGesture(minimumDistance: 0)
                    .updating($pressing) { _, state, _ in
                        state = true
                    }
                    .onChanged { _ in
                        guard repeating == nil else { return }
                        Haptics.key()
                        action()
                        repeating = Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(450))
                            while !Task.isCancelled {
                                action()
                                try? await Task.sleep(for: .milliseconds(90))
                            }
                        }
                    }
                    .onEnded { _ in
                        stopRepeating()
                    }
            )
            .onChange(of: pressing) { _, active in
                if !active {
                    stopRepeating()
                }
            }
            .onDisappear {
                stopRepeating()
            }
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { action() }
    }

    private func stopRepeating() {
        repeating?.cancel()
        repeating = nil
    }
}

struct DockKeySurface: View {
    var prominent: Bool
    var scheme: ColorScheme
    var pressed = false

    var body: some View {
        RoundedRectangle(cornerRadius: 12, style: .continuous)
            .fill(fill)
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(scheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.06), lineWidth: 0.5)
            )
            .shadow(
                color: .black.opacity(prominent ? (scheme == .dark ? 0.28 : 0.08) : 0),
                radius: 2,
                x: 0,
                y: 1
            )
    }

    private var fill: Color {
        switch (scheme, prominent, pressed) {
        case (.dark, true, false): return Color.white.opacity(0.16)
        case (.dark, true, true): return Color.white.opacity(0.26)
        case (.dark, false, false): return Color.white.opacity(0.09)
        case (.dark, false, true): return Color.white.opacity(0.19)
        case (_, true, false): return Color.white.opacity(0.92)
        case (_, true, true): return Color.white.opacity(0.68)
        case (_, false, false): return Color.black.opacity(0.065)
        case (_, false, true): return Color.black.opacity(0.14)
        }
    }
}

/// Subtle tactile scale and dim on press.
struct TactilePressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.96 : 1)
            .opacity(configuration.isPressed ? 0.85 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
}

/// The keyboard's taps (it has full access, which haptics need).
@MainActor
enum Haptics {
    static func press() { impact(.medium) }
    static func release() { impact(.light) }
    static func key() { impact(.light) }

    static func select() {
        #if os(iOS)
        UISelectionFeedbackGenerator().selectionChanged()
        #endif
    }

    #if os(iOS)
    private static func impact(_ style: UIImpactFeedbackGenerator.FeedbackStyle) {
        UIImpactFeedbackGenerator(style: style).impactOccurred()
    }
    #else
    private enum Style { case light, medium }
    private static func impact(_ style: Style) {}
    #endif
}
