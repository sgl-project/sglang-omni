import SwiftUI

/// Selectable style for `VoxtWaveform`.
public enum VoxtWaveformVariant: Equatable, Sendable, CaseIterable {
    /// 24-bar bell-curve monochrome live voice waveform (recording capsule).
    case bars
    /// 5-bar compact monochrome equalizer (inline strips and compact status).
    case mini
}

/// High-performance single-pass `Canvas` monochrome audio waveform shared between
/// `VoiceView` and `KeyboardView`.
public struct VoxtWaveform: View {
    public let levels: [Float]
    public var variant: VoxtWaveformVariant
    public var foregroundColor: Color?

    @Environment(\.voxtTheme) private var theme

    private static let barCount24 = 24
    private static let barCount5 = 5
    private static let envelopes24: [CGFloat] = (0..<barCount24).map { index in
        let distance = abs((CGFloat(index) + 0.5) / CGFloat(barCount24) - 0.5) * 2
        return max(0.32, 1 - distance * distance * 0.62)
    }
    private static let envelopes5: [CGFloat] = [0.55, 0.85, 1.0, 0.85, 0.55]

    public init(
        levels: [Float],
        variant: VoxtWaveformVariant = .bars,
        foregroundColor: Color? = nil
    ) {
        self.levels = levels
        self.variant = variant
        self.foregroundColor = foregroundColor
    }

    public var body: some View {
        let count = variant == .bars ? Self.barCount24 : Self.barCount5
        let barWidth: CGFloat = variant == .bars ? 3.2 : 2.5
        let envelopes = variant == .bars ? Self.envelopes24 : Self.envelopes5
        let fillColor = foregroundColor ?? theme.colors.onInk.color

        Canvas { context, size in
            guard count > 0, size.width > 0, size.height > 0 else { return }
            let spacing = count > 1 ? max(1.5, (size.width - CGFloat(count) * barWidth) / CGFloat(count - 1)) : 0
            let totalWidth = CGFloat(count) * barWidth + CGFloat(max(0, count - 1)) * spacing
            let startX = (size.width - totalWidth) / 2
            let minHeight: CGFloat = variant == .bars ? 4.5 : 3.5
            let maxHeight = max(minHeight, size.height)
            let radius = barWidth / 2

            for index in 0..<count {
                let sampleIndex = index - (count - levels.count)
                let raw: CGFloat = sampleIndex >= 0 && sampleIndex < levels.count
                    ? CGFloat(min(max(levels[sampleIndex], 0), 1))
                    : 0
                let boosted = pow(raw, 0.62)
                let shaped = boosted * envelopes[index]
                let barHeight = minHeight + (maxHeight - minHeight) * shaped
                let x = startX + CGFloat(index) * (barWidth + spacing)
                let rect = CGRect(x: x, y: (size.height - barHeight) / 2, width: barWidth, height: barHeight)
                context.opacity = 0.42 + 0.58 * shaped
                context.fill(Path(roundedRect: rect, cornerRadius: radius), with: .color(fillColor))
            }
        }
        .accessibilityHidden(true)
    }
}

/// Restrained monochrome breathing dot indicating active capture.
public struct VoxtRecordingDot: View {
    public var diameter: CGFloat

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pulse = false

    public init(diameter: CGFloat = 7) {
        self.diameter = diameter
    }

    public var body: some View {
        Circle()
            .fill(theme.colors.ink.color)
            .frame(width: diameter, height: diameter)
            .opacity(pulse ? 0.35 : 1.0)
            .onAppear {
                guard !reduceMotion else { return }
                withAnimation(.easeInOut(duration: 0.75).repeatForever(autoreverses: true)) {
                    pulse = true
                }
            }
            .accessibilityHidden(true)
    }
}

/// Monospaced `m:ss` elapsed recording timer updating once per second.
public struct VoxtElapsedTimer: View {
    public let since: Date?

    @Environment(\.voxtTheme) private var theme

    public init(since: Date?) {
        self.since = since
    }

    public var body: some View {
        TimelineView(.periodic(from: since ?? .now, by: 1)) { context in
            let seconds = max(0, Int(context.date.timeIntervalSince(since ?? context.date)))
            Text(String(format: "%d:%02d", seconds / 60, seconds % 60))
                .font(.system(size: 12.5, weight: .semibold, design: .rounded).monospacedDigit())
                .foregroundStyle(theme.colors.textSecondary.color)
        }
    }
}

/// Silky 60/120 fps Apple sci-fi optical light-field wave driven by
/// `TimelineView(.animation)` and single-pass `Canvas` (zero filled blobs or kinks).
/// Native SwiftUI Gaussian-tapered harmonic wave filament (CoreAnimation-backed,
/// guaranteed visible in iOS Keyboard Extensions and Low Power Mode — never blank).
private struct VoxtHarmonicWaveShape: Shape {
    var phase: Double
    var amplitude: CGFloat
    var frequency: Double

    var animatableData: AnimatablePair<Double, CGFloat> {
        get { AnimatablePair(phase, amplitude) }
        set {
            phase = newValue.first
            amplitude = newValue.second
        }
    }

    func path(in rect: CGRect) -> Path {
        var path = Path()
        guard rect.width > 4, rect.height > 4 else { return path }
        let steps = 64
        let midY = rect.midY
        let twoPi = Double.pi * 2.0
        for i in 0...steps {
            let u = Double(i) / Double(steps)
            let x = CGFloat(u) * rect.width
            let centered = u - 0.5
            // Seamless Gaussian bell taper to zero at both capsule edges.
            let envelope = exp(-13.5 * centered * centered)
            let yOffset = envelope * Double(amplitude) * sin(u * twoPi * frequency + phase)
            let pt = CGPoint(x: x, y: midY + CGFloat(yOffset))
            if i == 0 {
                path.move(to: pt)
            } else {
                path.addLine(to: pt)
            }
        }
        return path
    }
}

/// Sleek monochrome 3-filament harmonic Siri wave rendered strictly with native
/// SwiftUI `Shape` strokes (zero `Canvas` / `drawLayer(.plusLighter)`), so it stays
/// razor-sharp and live in iOS Keyboard Extensions, Dark/Light Mode, and Low Power Mode.
public struct VoxtSiriWave: View {
    public let level: Float
    public var foregroundColor: Color?
    public var useAdditiveBlending: Bool

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var smoother = LevelSmoother()

    public init(level: Float, foregroundColor: Color? = nil, useAdditiveBlending: Bool = true) {
        self.level = level
        self.foregroundColor = foregroundColor
        self.useAdditiveBlending = useAdditiveBlending
    }

    public var body: some View {
        let baseColor = foregroundColor ?? theme.colors.onInk.color
        let target = level.isFinite ? Double(min(max(level, 0), 1)) : 0

        TimelineView(.periodic(from: .now, by: reduceMotion ? 1.0 : (1.0 / 30.0))) { timeline in
            let t = reduceMotion ? 0.65 : timeline.date.timeIntervalSinceReferenceDate
            let smooth = smoother.advance(target: target, time: reduceMotion ? 0 : t)
            let active = pow(smooth, 0.55)

            GeometryReader { geo in
                let w = max(geo.size.width, 1)
                let h = max(geo.size.height, 1)
                let amp = h * 0.30 * CGFloat(0.14 + 0.86 * active)

                ZStack {
                    // Subtle monochrome core aura behind the filaments.
                    Ellipse()
                        .fill(
                            RadialGradient(
                                colors: [
                                    baseColor.opacity(0.12 + 0.14 * active),
                                    baseColor.opacity(0.03),
                                    Color.clear,
                                ],
                                center: .center,
                                startRadius: 1,
                                endRadius: min(w * 0.36, h * 0.45)
                            )
                        )
                        .frame(width: w * 0.72, height: h * 0.78)
                        .blur(radius: 6)

                    // Precision optical horizon thread (stays calm and sleek during pauses).
                    Rectangle()
                        .fill(
                            LinearGradient(
                                colors: [
                                    baseColor.opacity(0.0),
                                    baseColor.opacity(0.22),
                                    baseColor.opacity(0.32),
                                    baseColor.opacity(0.22),
                                    baseColor.opacity(0.0),
                                ],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(width: w, height: 0.75)

                    // 3 Gaussian-tapered harmonic light filaments (pure native SwiftUI Shapes).
                    Self.filamentLayer(
                        baseColor: baseColor,
                        phase: t * 2.6,
                        amplitude: amp * 0.76,
                        frequency: 1.5,
                        coreOpacity: 0.48,
                        glowOpacity: 0.18,
                        coreWidth: 1.1,
                        glowWidth: 4.5
                    )
                    Self.filamentLayer(
                        baseColor: baseColor,
                        phase: -t * 3.4 + 2.1,
                        amplitude: amp * 0.92,
                        frequency: 2.2,
                        coreOpacity: 0.74,
                        glowOpacity: 0.24,
                        coreWidth: 1.35,
                        glowWidth: 5.0
                    )
                    Self.filamentLayer(
                        baseColor: baseColor,
                        phase: t * 3.9 + 4.2,
                        amplitude: amp,
                        frequency: 1.85,
                        coreOpacity: 0.96,
                        glowOpacity: 0.30,
                        coreWidth: 1.55,
                        glowWidth: 5.5
                    )
                }
                .frame(width: w, height: h)
            }
        }
        .accessibilityHidden(true)
    }

    private static func filamentLayer(
        baseColor: Color,
        phase: Double,
        amplitude: CGFloat,
        frequency: Double,
        coreOpacity: Double,
        glowOpacity: Double,
        coreWidth: CGFloat,
        glowWidth: CGFloat
    ) -> some View {
        let shape = VoxtHarmonicWaveShape(phase: phase, amplitude: amplitude, frequency: frequency)
        return ZStack {
            shape
                .stroke(
                    LinearGradient(
                        colors: [
                            baseColor.opacity(0.0),
                            baseColor.opacity(glowOpacity),
                            baseColor.opacity(glowOpacity * 1.15),
                            baseColor.opacity(glowOpacity),
                            baseColor.opacity(0.0),
                        ],
                        startPoint: .leading,
                        endPoint: .trailing
                    ),
                    style: StrokeStyle(lineWidth: glowWidth, lineCap: .round, lineJoin: .round)
                )
                .blur(radius: 2.2)
            shape
                .stroke(
                    LinearGradient(
                        colors: [
                            baseColor.opacity(0.0),
                            baseColor.opacity(coreOpacity * 0.75),
                            baseColor.opacity(coreOpacity),
                            baseColor.opacity(coreOpacity * 0.75),
                            baseColor.opacity(0.0),
                        ],
                        startPoint: .leading,
                        endPoint: .trailing
                    ),
                    style: StrokeStyle(lineWidth: coreWidth, lineCap: .round, lineJoin: .round)
                )
        }
    }

    private final class LevelSmoother {
        private var current: Double = 0
        private var lastTime: Double = 0

        func advance(target: Double, time: Double) -> Double {
            guard time > 0 else {
                current = target
                return current
            }
            let dt = lastTime == 0 ? 1.0 / 60.0 : min(max(time - lastTime, 0.001), 0.08)
            lastTime = time
            // Fast attack on voice onset, silky exponential decay between syllables.
            let rate = target > current ? 18.0 : 8.5
            let alpha = 1.0 - exp(-rate * dt)
            current += (target - current) * alpha
            return current
        }
    }
}

/// Pure two-tap confirmation state machine preventing accidental recording loss.
public struct VoxtCancelGuard: Equatable, Sendable {
    public enum Outcome: Equatable, Sendable {
        case armed
        case confirmed
    }

    public var timeout: TimeInterval
    private var armedAt: Date?

    public init(timeout: TimeInterval = 3.5) {
        self.timeout = timeout
    }

    public func isArmed(at now: Date = Date()) -> Bool {
        guard let armedAt else { return false }
        return now.timeIntervalSince(armedAt) < timeout
    }

    @discardableResult
    public mutating func tap(at now: Date = Date()) -> Outcome {
        if isArmed(at: now) {
            armedAt = nil
            return .confirmed
        }
        armedAt = now
        return .armed
    }

    public mutating func reset() {
        armedAt = nil
    }
}

/// Inline two-tap cancel button for active recordings: 1st tap morphs `✕` into a
/// compact monochrome confirm pill (`"Discard?"` / `"放弃？"`), 2nd tap within 3.5 s cancels.
/// Works identically in both the main app and keyboard extension (no blocking modal alert).
public struct VoxtCancelConfirmButton: View {
    public let cancelAccessibilityLabel: String
    public let confirmTitle: String
    public var height: CGFloat
    public let onConfirm: () -> Void

    @State private var guardState = VoxtCancelGuard()
    @State private var armed = false
    @State private var disarmTask: Task<Void, Never>?
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        cancelAccessibilityLabel: String,
        confirmTitle: String,
        height: CGFloat = 44,
        onConfirm: @escaping () -> Void
    ) {
        self.cancelAccessibilityLabel = cancelAccessibilityLabel
        self.confirmTitle = confirmTitle
        self.height = height
        self.onConfirm = onConfirm
    }

    public var body: some View {
        Button {
            switch guardState.tap() {
            case .armed:
                VoxtHaptics.lightImpact()
                withAnimation(VoxtMotion.resolved(.spring(response: 0.24, dampingFraction: 0.82), reduceMotion: reduceMotion)) {
                    armed = true
                }
                disarmTask?.cancel()
                let wait = guardState.timeout
                disarmTask = Task {
                    try? await Task.sleep(for: .seconds(wait))
                    guard !Task.isCancelled else { return }
                    await MainActor.run {
                        guardState.reset()
                        withAnimation(VoxtMotion.resolved(.easeOut(duration: 0.2), reduceMotion: reduceMotion)) {
                            armed = false
                        }
                    }
                }
            case .confirmed:
                disarmTask?.cancel()
                disarmTask = nil
                armed = false
                VoxtHaptics.mediumImpact()
                onConfirm()
            }
        } label: {
            Group {
                if armed {
                    HStack(spacing: 4) {
                        Image(systemName: "xmark")
                            .font(.system(size: 11, weight: .bold))
                        Text(confirmTitle)
                            .font(.system(size: 12.5, weight: .semibold))
                            .lineLimit(1)
                    }
                    .foregroundStyle(theme.colors.onInk.color)
                    .padding(.horizontal, 12)
                    .frame(height: height)
                    .background(Capsule().fill(theme.colors.ink.color))
                } else {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .medium))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(width: height, height: height)
                        .voxtGlass(.regular, in: Circle())
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(armed ? confirmTitle : cancelAccessibilityLabel)
        .onDisappear {
            disarmTask?.cancel()
            disarmTask = nil
            guardState.reset()
            armed = false
        }
    }
}

/// Signature monochrome live-recording / processing capsule shared by `VoiceView` and `KeyboardView`.
///
/// Renders a crisp monochrome pearl-glass ink capsule with a 60/120 fps Siri-style fluid
/// silver-pearl wave and GPU-scaled breathing halo (zero SwiftUI layout thrashing).
public struct VoxtVoiceCaptureCapsule: View {
    public enum Mode: Equatable, Sendable {
        case recording(levels: [Float], level: Float)
        case processing(label: String)
    }

    public let mode: Mode
    public var width: CGFloat
    public var height: CGFloat
    public var accessibilityLabel: String
    public var action: () -> Void

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        mode: Mode,
        width: CGFloat = 192,
        height: CGFloat = 72,
        accessibilityLabel: String,
        action: @escaping () -> Void
    ) {
        self.mode = mode
        self.width = width
        self.height = height
        self.accessibilityLabel = accessibilityLabel
        self.action = action
    }

    public var body: some View {
        let liveLevel: Float = {
            if case .recording(_, let value) = mode, value.isFinite {
                return min(max(value, 0), 1)
            }
            return 0
        }()
        // Flat, weightless monochrome capsule with a single hairline border
        // (no heavy double-bezel or thick drop shadow) and our clean 3-filament wave.
        let capsuleFill = theme.isDark ? Color(white: 0.08) : Color(white: 0.09)
        let capsuleForeground = Color.white

        Button(action: action) {
            ZStack {
                Capsule()
                    .fill(capsuleFill)
                    .frame(width: width, height: height)
                    .overlay(
                        Capsule().strokeBorder(
                            Color.white.opacity(theme.isDark ? 0.14 : 0.10),
                            lineWidth: 0.75
                        )
                    )
                    .shadow(
                        color: Color.black.opacity(theme.isDark ? 0.18 : 0.08),
                        radius: 3,
                        y: 1
                    )

                switch mode {
                case .recording:
                    VoxtSiriWave(level: liveLevel, foregroundColor: capsuleForeground, useAdditiveBlending: true)
                        .frame(width: width - 16, height: height - 4)
                        .clipShape(Capsule())
                case .processing(let label):
                    HStack(spacing: VoxtSpacing.sp2) {
                        ProgressView()
                            .tint(capsuleForeground)
                            .controlSize(.small)
                        Text(label)
                            .font(.system(size: 13.5, weight: .semibold))
                            .foregroundStyle(capsuleForeground)
                            .lineLimit(1)
                    }
                    .padding(.horizontal, VoxtSpacing.sp3)
                }
            }
            .frame(width: width, height: height)
            .scaleEffect(x: reduceMotion ? 1.0 : 1.0 + CGFloat(liveLevel) * 0.012, y: 1.0)
            .animation(.interactiveSpring(response: 0.22, dampingFraction: 0.85), value: liveLevel)
            .contentShape(Capsule())
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
    }
}
