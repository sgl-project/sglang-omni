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

/// O(1) bounded trailing preview for streaming live transcripts so CoreText never lays out
/// multi-kilobyte (5–15 min) transcripts during head-truncation or live preview ticks.
public enum LiveTranscriptWindow {
    public static func tailDisplay(_ text: String, maxChars: Int = 180) -> String {
        guard maxChars > 0, !text.isEmpty else { return "" }
        guard let limitIndex = text.index(text.endIndex, offsetBy: -maxChars, limitedBy: text.startIndex),
              limitIndex > text.startIndex else {
            return text
        }
        guard maxChars > 1 else { return "…" }
        let tailStart = text.index(after: limitIndex)
        return "…" + text[tailStart...]
    }
}

/// Native CoreAnimation-backed SwiftUI `Shape` for a single unidirectional flowing liquid ribbon.
/// Rendered strictly without `Canvas` so it stays razor-sharp and live in iOS Keyboard Extensions,
/// Dark/Light Mode, and Low Power Mode.
private struct PrecomputedPathShape: Shape {
    let path: Path

    func path(in _: CGRect) -> Path {
        path
    }
}

/// Silky 60 FPS Unidirectional Flowing Liquid Ribbon wave rendered strictly with native
/// SwiftUI `Shape` fills & strokes (zero `Canvas` / zero offscreen `.blur()` / zero `.plusLighter`),
/// so it stays razor-sharp and live in iOS Keyboard Extensions, Dark/Light Mode, and Low Power Mode
/// while all 3 layers glide smoothly left → right with parallax depth.
public struct VoxtSiriWave: View {
    /// Bounded, finite rendering parameters derived from a raw microphone level sample.
    public struct WaveParameters: Equatable, Sendable {
        public let clampedLevel: Double
        public let activeEnergy: Double
        public let amplitude: CGFloat
        public let capsuleScaleX: CGFloat
        public let timelinePaused: Bool
    }

    private struct RibbonLayer: Sendable {
        let frequency: Double
        let speed: Double // strictly positive -> travels cleanly left to right (k*x - w*t)
        let phaseOffset: Double
        let amplitudeScale: Double
        let lineWidth: CGFloat
        let strokeOpacity: Double
        let fillOpacity: Double
        let hasHalo: Bool
    }

    /// 3 wide graceful spatial frequencies (1.6–2.5 full crests across capsule — readable liquid wave, never zig-zag).
    public static let filamentFrequencies: [Double] = [1.6, 2.1, 2.5]

    /// Strictly positive parallax speeds so all ribbon layers travel smoothly left → right without standing-wave cancellation.
    public static let filamentSpeeds: [Double] = [4.2, 5.4, 6.8]

    /// Smooth sinusoidal edge window exponent so crests glide cleanly into and out of both capsule endpoints.
    public static let envelopeFalloff: Double = 1.15

    private static let ribbonSteps = 72
    private static let envelopeTable: [Double] = (0...ribbonSteps).map {
        let u = Double($0) / Double(ribbonSteps)
        return pow(sin(Double.pi * u), envelopeFalloff)
    }

    private static let layers: [RibbonLayer] = [
        RibbonLayer(frequency: 1.6, speed: 4.2, phaseOffset: 0.0, amplitudeScale: 0.70, lineWidth: 1.25, strokeOpacity: 0.38, fillOpacity: 0.10, hasHalo: false),
        RibbonLayer(frequency: 2.1, speed: 5.4, phaseOffset: 1.8, amplitudeScale: 0.88, lineWidth: 1.55, strokeOpacity: 0.66, fillOpacity: 0.13, hasHalo: false),
        RibbonLayer(frequency: 2.5, speed: 6.8, phaseOffset: 3.3, amplitudeScale: 1.00, lineWidth: 2.00, strokeOpacity: 0.96, fillOpacity: 0.17, hasHalo: true),
    ]

    /// Computes the exact unidirectional flowing ribbon fill and top-crest stroke paths for one layer.
    /// Shared by `VoxtFlowRibbonShape` and the waveform rendering evaluation suite.
    public static func ribbonPaths(
        in rect: CGRect,
        layerIndex: Int,
        elapsed: Double,
        active: Double
    ) -> (stroke: Path, fill: Path) {
        let w = rect.width
        let h = rect.height
        guard w > 4, h > 4, layers.indices.contains(layerIndex) else {
            return (Path(), Path())
        }
        let layer = layers[layerIndex]
        let midY = rect.midY
        let clampedActive = active.isFinite ? min(max(active, 0), 1) : 0
        let safeElapsed = elapsed.isFinite ? elapsed : 0
        let baseAmp = Double(h) * 0.38 * (0.20 + 0.80 * clampedActive)
        let amp = baseAmp * layer.amplitudeScale
        let steps = Self.ribbonSteps
        let twoPi = Double.pi * 2.0

        var topPath = Path()
        var ribbonPath = Path()
        var lowerPts: [CGPoint] = []
        lowerPts.reserveCapacity(steps + 1)

        for i in 0...steps {
            let u = Double(i) / Double(steps)
            let x = rect.minX + CGFloat(u) * w
            let env = Self.envelopeTable[i]
            // Slow traveling wave-packet envelope gliding left -> right alongside the carrier.
            let packet = 0.72 + 0.28 * sin(u * twoPi * 0.85 - safeElapsed * 2.6 + layer.phaseOffset)
            let yOff = env * packet * amp * sin(u * twoPi * layer.frequency - safeElapsed * layer.speed + layer.phaseOffset)
            let topPt = CGPoint(x: x, y: midY + CGFloat(yOff))
            let botPt = CGPoint(x: x, y: midY - CGFloat(yOff * 0.35))
            if i == 0 {
                topPath.move(to: topPt)
                ribbonPath.move(to: topPt)
            } else {
                topPath.addLine(to: topPt)
                ribbonPath.addLine(to: topPt)
            }
            lowerPts.append(botPt)
        }
        for pt in lowerPts.reversed() {
            ribbonPath.addLine(to: pt)
        }
        ribbonPath.closeSubpath()
        return (topPath, ribbonPath)
    }

    public let level: Float
    public var foregroundColor: Color?
    public var useAdditiveBlending: Bool
    public var isActive: Bool
    public var observeScenePhase: Bool

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var smoother = LevelSmoother()
    @State private var startDate = Date()

    public init(
        level: Float,
        foregroundColor: Color? = nil,
        useAdditiveBlending: Bool = true,
        isActive: Bool = true,
        observeScenePhase: Bool = true
    ) {
        self.level = level
        self.foregroundColor = foregroundColor
        self.useAdditiveBlending = useAdditiveBlending
        self.isActive = isActive
        self.observeScenePhase = observeScenePhase
    }

    /// Smooth 60 FPS animation cadence for the native flowing liquid ribbon wave.
    public static let frameInterval: TimeInterval = 1.0 / 60.0

    public static func shouldPauseTimeline(
        isActive: Bool,
        reduceMotion: Bool,
        isBackground: Bool
    ) -> Bool {
        shouldPauseTimeline(
            isActive: isActive,
            reduceMotion: reduceMotion,
            isBackground: isBackground,
            observeScenePhase: true
        )
    }

    public static func shouldPauseTimeline(
        isActive: Bool,
        reduceMotion: Bool,
        isBackground: Bool,
        observeScenePhase: Bool
    ) -> Bool {
        !isActive || reduceMotion || (observeScenePhase && isBackground)
    }

    public static func parameters(
        level: Float,
        height: CGFloat,
        isActive: Bool,
        reduceMotion: Bool,
        isBackground: Bool = false
    ) -> WaveParameters {
        let clamped = level.isFinite ? Double(min(max(level, 0), 1)) : 0
        let active = pow(clamped, 0.55)
        let safeHeight = height.isFinite ? max(height, 1) : 1
        let amp = safeHeight * 0.30 * CGFloat(0.14 + 0.86 * active)
        let scaleX: CGFloat = reduceMotion ? 1.0 : 1.0 + CGFloat(clamped) * 0.012
        let paused = shouldPauseTimeline(
            isActive: isActive,
            reduceMotion: reduceMotion,
            isBackground: isBackground
        )
        return WaveParameters(
            clampedLevel: clamped,
            activeEnergy: active,
            amplitude: amp,
            capsuleScaleX: scaleX,
            timelinePaused: paused
        )
    }

    public var body: some View {
        let baseColor = foregroundColor ?? theme.colors.onInk.color
        let target = level.isFinite ? Double(min(max(level, 0), 1)) : 0
        let paused = Self.shouldPauseTimeline(
            isActive: isActive,
            reduceMotion: reduceMotion,
            isBackground: scenePhase == .background,
            observeScenePhase: observeScenePhase
        )

        TimelineView(.animation(minimumInterval: Self.frameInterval, paused: paused)) { timeline in
            let elapsed = paused ? 0.85 : max(0, timeline.date.timeIntervalSince(startDate))
            let smooth = smoother.advance(target: target, time: paused ? 0 : elapsed)
            let active = pow(smooth, 0.55)

            ZStack {
                // 1. Subtle optical horizon thread grounding the flowing ribbons.
                Rectangle()
                    .fill(
                        LinearGradient(
                            stops: [
                                .init(color: baseColor.opacity(0.0), location: 0.0),
                                .init(color: baseColor.opacity(0.18), location: 0.5),
                                .init(color: baseColor.opacity(0.0), location: 1.0),
                            ],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(height: 0.6)

                // 2. Three unidirectional flowing liquid silk ribbons (native Shape fills & strokes).
                // Compute each layer's fill/stroke path once per frame instead of once per modifier.
                GeometryReader { geo in
                    let bounds = CGRect(origin: .zero, size: geo.size)
                    ZStack {
                        ForEach(Array(Self.layers.enumerated()), id: \.offset) { idx, layer in
                            let fillOp = layer.fillOpacity * (0.55 + 0.45 * active)
                            let coreOp = layer.strokeOpacity * (0.72 + 0.28 * active)
                            let paths = Self.ribbonPaths(in: bounds, layerIndex: idx, elapsed: elapsed, active: active)
                            let strokeShape = PrecomputedPathShape(path: paths.stroke)

                            PrecomputedPathShape(path: paths.fill)
                                .fill(
                                    LinearGradient(
                                        stops: [
                                            .init(color: baseColor.opacity(0.0), location: 0.0),
                                            .init(color: baseColor.opacity(fillOp * 0.85), location: 0.22),
                                            .init(color: baseColor.opacity(fillOp), location: 0.5),
                                            .init(color: baseColor.opacity(fillOp * 0.85), location: 0.78),
                                            .init(color: baseColor.opacity(0.0), location: 1.0),
                                        ],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    )
                                )

                            if layer.hasHalo {
                                strokeShape
                                    .stroke(
                                        LinearGradient(
                                            stops: [
                                                .init(color: baseColor.opacity(0.0), location: 0.0),
                                                .init(color: baseColor.opacity(0.14 + 0.08 * active), location: 0.5),
                                                .init(color: baseColor.opacity(0.0), location: 1.0),
                                            ],
                                            startPoint: .leading,
                                            endPoint: .trailing
                                        ),
                                        style: StrokeStyle(lineWidth: layer.lineWidth + 2.8, lineCap: .round, lineJoin: .round)
                                    )
                            }

                            strokeShape
                                .stroke(
                                    LinearGradient(
                                        stops: [
                                            .init(color: baseColor.opacity(0.0), location: 0.0),
                                            .init(color: baseColor.opacity(coreOp * 0.80), location: 0.20),
                                            .init(color: baseColor.opacity(coreOp), location: 0.5),
                                            .init(color: baseColor.opacity(coreOp * 0.80), location: 0.80),
                                            .init(color: baseColor.opacity(0.0), location: 1.0),
                                        ],
                                        startPoint: .leading,
                                        endPoint: .trailing
                                    ),
                                    style: StrokeStyle(lineWidth: layer.lineWidth, lineCap: .round, lineJoin: .round)
                                )
                        }
                    }
                }
            }
        }
        .accessibilityHidden(true)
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
    public var observeScenePhase: Bool
    public var action: () -> Void

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        mode: Mode,
        width: CGFloat = 192,
        height: CGFloat = 72,
        accessibilityLabel: String,
        observeScenePhase: Bool = true,
        action: @escaping () -> Void
    ) {
        self.mode = mode
        self.width = width
        self.height = height
        self.accessibilityLabel = accessibilityLabel
        self.observeScenePhase = observeScenePhase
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
        let capsuleFill: Color = {
            if theme.isDark {
                return theme.foundationV2
                    ? Color(.sRGB, red: 46.0 / 255.0, green: 46.0 / 255.0, blue: 50.0 / 255.0, opacity: 1.0)
                    : theme.colors.elevatedCard.color
            }
            return Color(white: 0.09)
        }()
        let capsuleBorderOpacity = theme.isDark ? (theme.foundationV2 ? 0.18 : 0.14) : 0.10
        let capsuleForeground = Color.white

        Button(action: action) {
            ZStack {
                Capsule()
                    .fill(capsuleFill)
                    .frame(width: width, height: height)
                    .overlay(
                        Capsule().strokeBorder(
                            Color.white.opacity(capsuleBorderOpacity),
                            lineWidth: 0.75
                        )
                    )
                    .shadow(
                        color: Color.black.opacity(theme.isDark ? 0.18 : 0.08),
                        radius: 3,
                        y: 1
                    )
                    .scaleEffect(x: reduceMotion ? 1.0 : 1.0 + CGFloat(liveLevel) * 0.012, y: 1.0)
                    .animation(.easeOut(duration: 0.12), value: liveLevel)

                switch mode {
                case .recording:
                    VoxtSiriWave(
                        level: liveLevel,
                        foregroundColor: capsuleForeground,
                        useAdditiveBlending: true,
                        isActive: true,
                        observeScenePhase: observeScenePhase
                    )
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
                            .minimumScaleFactor(0.8)
                    }
                    .padding(.horizontal, VoxtSpacing.sp3)
                }
            }
            .frame(width: width, height: height)
            .contentShape(Capsule())
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
    }
}
