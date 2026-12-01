import SwiftUI
import VoxtBridge
#if os(iOS)
import UIKit
#endif

/// A keyboard string: the English message is the key, its Simplified
/// Chinese in Resources/zh-Hans.lproj (VoxtUI's L, for this module).
func K(_ key: String) -> String {
    Bundle.module.localizedString(forKey: key, value: key, table: nil)
}

/// The Voxt keyboard, plain like the system's dictation: a hint, one
/// round button between "Transcribe" and "Translate", and the keys a
/// dictation keyboard still needs. Once the finger lifts from a press, the
/// row shows cancel, the waveform, the stop button and the time.
public struct KeyboardView: View {
    @ObservedObject var model: KeyboardModel
    /// Whether to show the next-keyboard key (UIInputViewController's
    /// needsInputModeSwitchKey).
    let showsNextKeyboard: Bool
    let nextKeyboard: () -> Void
    @Environment(\.colorScheme) private var scheme
    /// A finger is on the button (one press per touch).
    @State private var touching = false

    /// How far the finger slides before the side changes.
    static let sideDistance: CGFloat = 36

    public init(model: KeyboardModel, showsNextKeyboard: Bool, nextKeyboard: @escaping () -> Void) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
    }

    public var body: some View {
        VStack(spacing: 0) {
            Text(hint)
                .font(.system(size: 13))
                .foregroundStyle(isProblem ? Color.orange : Color.secondary)
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .frame(maxWidth: .infinity, minHeight: 32)
                .padding(.horizontal, 16)
                .animation(.easeInOut(duration: 0.15), value: hint)
            ZStack {
                if model.stage == .listening {
                    listeningRow
                } else {
                    choosingRow
                }
            }
            .frame(height: 104)
            .animation(.easeInOut(duration: 0.18), value: model.stage)
            keys
        }
        .padding(.horizontal, 4)
        .padding(.top, 4)
        .padding(.bottom, 4)
        .onAppear(perform: model.appear)
        .onDisappear(perform: model.disappear)
    }

    // MARK: Rows

    /// Idle, and while the finger chooses: the two sides around the button.
    private var choosingRow: some View {
        HStack(spacing: 0) {
            side(.transcribe)
            button
            side(.translate)
        }
    }

    /// Recording after the finger lifted: cancel, waveform, stop, time.
    private var listeningRow: some View {
        HStack(spacing: 12) {
            Button(action: model.cancel) {
                Image(systemName: "xmark")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(Color.secondary)
                    .frame(width: 34, height: 34)
                    .background(Circle().fill(Color.secondary.opacity(0.15)))
            }
            .buttonStyle(.plain)
            .accessibilityLabel(K("Cancel"))
            Waveform(levels: model.levels)
                .foregroundStyle(Color.accentColor)
                .frame(maxWidth: .infinity, maxHeight: 34)
            button
            Elapsed(since: model.startedAt)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 14)
    }

    private func side(_ choice: DictationFeature) -> some View {
        let lit = model.stage == .choosing && model.choice == choice
        let left = choice == .transcribe
        return HStack(spacing: 4) {
            if !left {
                Image(systemName: "chevron.right").font(.system(size: 11, weight: .semibold))
            }
            Text(left ? K("Transcribe") : K("Translate"))
            if left {
                Image(systemName: "chevron.left").font(.system(size: 11, weight: .semibold))
            }
        }
        .font(.system(size: 15, weight: lit ? .semibold : .regular))
        .foregroundStyle(lit ? Color.accentColor : Color.secondary)
        .opacity(sidesShown ? (model.stage == .choosing && !lit ? 0.45 : 1) : 0)
        .frame(maxWidth: .infinity)
        .animation(.easeOut(duration: 0.12), value: lit)
        .accessibilityHidden(true)
    }

    // MARK: The button

    private var button: some View {
        ZStack {
            Circle()
                .fill(Color.accentColor.opacity(0.18))
                .frame(width: 66, height: 66)
                .scaleEffect(model.isRecording ? 1.12 + CGFloat(level) * 0.3 : 1)
                .opacity(model.isRecording ? 1 : 0)
                .animation(.easeOut(duration: 0.12), value: level)
            Circle()
                .fill(filled ? AnyShapeStyle(Color.accentColor) : AnyShapeStyle(KeyBackground.fill(function: false, scheme: scheme)))
                .shadow(color: .black.opacity(filled ? 0 : (scheme == .dark ? 0.5 : 0.25)), radius: 0, x: 0, y: 1)
                .frame(width: 62, height: 62)
            face
        }
        .frame(width: 84, height: 84)
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { value in
                    if !touching {
                        touching = true
                        Haptics.press()
                        model.press()
                    }
                    let choice = Self.choice(for: value.translation)
                    if model.stage == .choosing && choice != model.choice {
                        Haptics.select()
                        model.choice = choice
                    }
                }
                .onEnded { _ in
                    touching = false
                    if model.isRecording {
                        Haptics.release()
                    }
                    model.release()
                }
        )
        .accessibilityElement()
        .accessibilityLabel(model.stage == .listening ? K("Finish") : K("Speak"))
        .accessibilityHint(model.stage == .listening ? "" : K("Slide left to transcribe, right to translate."))
        .accessibilityAction {
            model.press()
            model.release()
        }
    }

    @ViewBuilder private var face: some View {
        switch model.status {
        case .processing:
            ProgressView()
        case .off, .needsFullAccess:
            Image(systemName: "arrow.up.forward.app")
                .font(.system(size: 22, weight: .medium))
                .foregroundStyle(Color.secondary)
        default:
            if model.stage == .listening {
                RoundedRectangle(cornerRadius: 4)
                    .fill(Color.white)
                    .frame(width: 18, height: 18)
            } else {
                Image(systemName: "mic.fill")
                    .font(.system(size: 24, weight: .medium))
                    .foregroundStyle(filled ? Color.white : Color.accentColor)
            }
        }
    }

    /// The side a finger at translation chooses: right translates.
    static func choice(for translation: CGSize) -> DictationFeature {
        translation.width > sideDistance ? .translate : .transcribe
    }

    private var filled: Bool { model.isRecording }

    private var sidesShown: Bool {
        switch model.status {
        case .ready, .recording, .failed: return true
        default: return false
        }
    }

    // MARK: The keys

    private var keys: some View {
        HStack(spacing: 6) {
            if showsNextKeyboard {
                KeyCap(function: true, scheme: scheme, action: nextKeyboard) {
                    Image(systemName: "globe")
                }
                .frame(width: 44)
                .accessibilityLabel(K("Next keyboard"))
            }
            KeyCap(function: false, scheme: scheme, action: { model.type(" ") }) {
                Text(K("space"))
            }
            RepeatingKeyCap(scheme: scheme, action: model.deleteBackward) {
                Image(systemName: "delete.left")
            }
            .frame(width: 52)
            .accessibilityLabel(K("Delete"))
            KeyCap(function: true, scheme: scheme, action: { model.type("\n") }) {
                Text(K("Return"))
            }
            .frame(width: 76)
        }
        .frame(height: 44)
        .padding(.horizontal, 2)
    }

    // MARK: Texts

    private var level: Float {
        if case .recording(let level) = model.status { return level }
        return 0
    }

    private var isProblem: Bool {
        switch model.status {
        case .failed, .needsFullAccess: return true
        case .ready: return !model.note.isEmpty
        default: return false
        }
    }

    private var hint: String {
        switch model.stage {
        case .choosing:
            return model.choice == .translate ? K("Let go to translate · slide left to transcribe") : K("Let go to transcribe · slide right to translate")
        case .listening:
            return model.choice == .translate ? K("Translate · tap again when you finish") : K("Transcribe · tap again when you finish")
        case nil:
            break
        }
        switch model.status {
        case .needsFullAccess:
            return K("Allow Full Access for the Voxt keyboard (Settings → General → Keyboard → Keyboards → Voxt), so that it can reach the app.")
        case .off:
            return K("Open Voxt once: it keeps the microphone ready, and this keyboard then works in any app. Tap the button to open it.")
        case .ready, .recording:
            return model.note.isEmpty ? K("Hold, slide left or right to choose, then let go") : model.note
        case .processing(let translating):
            return translating ? K("Translating… tap to cancel") : K("Transcribing… tap to cancel")
        case .failed(let message):
            return message
        }
    }
}

/// The recent levels as bars, newest on the right.
struct Waveform: View {
    var levels: [Float]

    var body: some View {
        GeometryReader { geometry in
            HStack(alignment: .center, spacing: 3) {
                ForEach(0..<KeyboardModel.levelCount, id: \.self) { i in
                    let index = levels.count - KeyboardModel.levelCount + i
                    let level = index >= 0 ? CGFloat(levels[index]) : 0
                    Capsule()
                        .frame(width: 3, height: max(3, geometry.size.height * level))
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .trailing)
        }
        .animation(.easeOut(duration: 0.1), value: levels)
    }
}

/// The time since a date, as m:ss, every second.
struct Elapsed: View {
    var since: Date?

    var body: some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let seconds = max(0, Int(context.date.timeIntervalSince(since ?? context.date)))
            Text(String(format: "%d:%02d", seconds / 60, seconds % 60))
                .font(.system(size: 15).monospacedDigit())
                .foregroundStyle(Color.secondary)
        }
    }
}

/// A key drawn like the system keyboard's: a letter key or a function key.
struct KeyCap<Label: View>: View {
    var function: Bool
    var scheme: ColorScheme
    var action: () -> Void
    @ViewBuilder var label: () -> Label

    var body: some View {
        Button(action: {
            Haptics.key()
            action()
        }) {
            label()
                .font(.system(size: 16))
                .foregroundStyle(Color.primary)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(KeyBackground(function: function, scheme: scheme))
        }
        .buttonStyle(KeyPress())
    }
}

/// The delete key: once on touch, then again and again while held.
struct RepeatingKeyCap<Label: View>: View {
    var scheme: ColorScheme
    var action: () -> Void
    @ViewBuilder var label: () -> Label
    @State private var repeating: Task<Void, Never>?

    var body: some View {
        label()
            .font(.system(size: 17))
            .foregroundStyle(Color.primary)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(KeyBackground(function: true, scheme: scheme, pressed: repeating != nil))
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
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
                        repeating?.cancel()
                        repeating = nil
                    }
            )
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { action() }
    }
}

struct KeyBackground: View {
    var function: Bool
    var scheme: ColorScheme
    var pressed = false

    var body: some View {
        RoundedRectangle(cornerRadius: 7, style: .continuous)
            .fill(Self.fill(function: function != pressed, scheme: scheme)) // a pressed key takes the other shade
            .shadow(color: .black.opacity(scheme == .dark ? 0.5 : 0.25), radius: 0, x: 0, y: 1)
    }

    /// The system keyboard's shades: gray function keys, light letter keys.
    static func fill(function: Bool, scheme: ColorScheme) -> Color {
        switch scheme {
        case .dark: return function ? Color(white: 0.27) : Color(white: 0.42)
        default: return function ? Color(red: 0.67, green: 0.70, blue: 0.74) : Color.white
        }
    }
}

/// A pressed key dims a little.
struct KeyPress: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .opacity(configuration.isPressed ? 0.7 : 1)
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
