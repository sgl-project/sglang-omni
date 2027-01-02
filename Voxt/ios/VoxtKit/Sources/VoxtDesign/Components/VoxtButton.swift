import SwiftUI

/// Selectable visual hierarchy for buttons in `VoxtDesign`.
///
/// Each screen uses at most one `.primary` (or `.glassProminent`) ink action;
/// secondary actions step down to `.glass`, `.secondary`, `.subtle`, or `.ghost`.
public enum VoxtButtonRole: Equatable, Sendable, CaseIterable {
    /// Filled monochrome ink pill (`#111111` light / `#f2f2f2` dark). One per screen.
    case primary
    /// Transparent fill with crisp hairline outline (`border`).
    case secondary
    /// Quiet filled neutral surface (`control`), no border.
    case subtle
    /// Plain text/icon control with no chrome until pressed.
    case ghost
    /// Floating Liquid Glass capsule control (native iOS 26+ glass / specular fallback).
    case glass
    /// Prominent monochrome-tinted Liquid Glass primary capsule.
    case glassProminent
    /// Semantic red destructive pill for irreversible actions.
    case destructive
}

public enum VoxtButtonSize: Equatable, Sendable, CaseIterable {
    /// Compact inline pill (34 pt min height) for secondary toolbars and banners.
    case compact
    /// Standard interactive pill (44 pt min height, Apple HIG touch target).
    case regular
    /// Full-width primary action pill (50 pt min height).
    case large

    var minHeight: CGFloat {
        switch self {
        case .compact: return 34
        case .regular: return VoxtSpacing.touchTarget
        case .large: return 50
        }
    }

    var horizontalPadding: CGFloat {
        switch self {
        case .compact: return VoxtSpacing.sp3
        case .regular: return VoxtSpacing.sp4
        case .large: return VoxtSpacing.sp5
        }
    }

    var font: Font {
        switch self {
        case .compact: return .system(.footnote, design: .default).weight(.medium)
        case .regular: return .system(.callout, design: .default).weight(.semibold)
        case .large: return .system(.body, design: .default).weight(.semibold)
        }
    }
}

/// Monochrome + Liquid Glass pill button style backed by `VoxtTheme`.
public struct VoxtButtonStyle: ButtonStyle {
    public var role: VoxtButtonRole
    public var size: VoxtButtonSize
    public var fullWidth: Bool

    @Environment(\.voxtTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        _ role: VoxtButtonRole = .secondary,
        size: VoxtButtonSize = .regular,
        fullWidth: Bool = false
    ) {
        self.role = role
        self.size = size
        self.fullWidth = fullWidth
    }

    public func makeBody(configuration: Configuration) -> some View {
        let pressed = configuration.isPressed
        let base = configuration.label
            .labelStyle(.titleAndIcon)
            .font(size.font)
            .lineLimit(1)
            .minimumScaleFactor(0.85)
            .fixedSize(horizontal: !fullWidth, vertical: true)
            .foregroundStyle(foreground)
            .padding(.horizontal, size.horizontalPadding)
            .frame(minHeight: size.minHeight)
            .frame(maxWidth: fullWidth ? .infinity : nil)
            .contentShape(Capsule())

        styledSurface(base, pressed: pressed)
            .opacity(isEnabled ? 1.0 : 0.42)
            .scaleEffect(pressed && !reduceMotion ? 0.97 : 1.0)
            .animation(VoxtMotion.resolved(VoxtMotion.press, reduceMotion: reduceMotion), value: pressed)
    }

    private var foreground: Color {
        switch role {
        case .primary, .glassProminent:
            return theme.colors.onInk.color
        case .destructive:
            return theme.foundationV2 ? theme.colors.onDanger.color : Color.white
        case .secondary, .subtle, .ghost, .glass:
            return theme.colors.textPrimary.color
        }
    }

    @ViewBuilder
    private func styledSurface<V: View>(_ view: V, pressed: Bool) -> some View {
        switch role {
        case .primary:
            view.background(
                Capsule().fill(pressed ? theme.colors.inkPressed.color : theme.colors.ink.color)
            )
        case .destructive:
            let fill = theme.foundationV2
                ? (pressed ? theme.colors.dangerPressed.color : theme.colors.danger.color)
                : (pressed ? Color.red.opacity(0.82) : Color.red)
            view.background(
                Capsule().fill(fill)
            )
        case .secondary:
            view
                .background(Capsule().fill(pressed ? theme.colors.control.color : Color.clear))
                .overlay(Capsule().strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.standard))
        case .subtle:
            view.background(
                Capsule().fill(pressed ? theme.colors.controlPressed.color : theme.colors.control.color)
            )
        case .ghost:
            view.background(
                Capsule().fill(pressed ? theme.colors.control.color : Color.clear)
            )
        case .glass:
            view.voxtGlass(.regular, interactive: true, in: Capsule())
        case .glassProminent:
            view.voxtGlass(.regular, tint: theme.colors.ink.color, interactive: true, in: Capsule())
        }
    }
}

/// Selectable circular icon button surface.
public enum VoxtIconButtonStyle: Equatable, Sendable, CaseIterable {
    /// Floating Liquid Glass circle (floating docks, cancel/done chrome).
    case glass
    /// Quiet neutral filled circle (`control`).
    case subtle
    /// Crisp hairline-outlined circle on elevated card ground.
    case elevated
    /// Filled monochrome primary ink circle.
    case ink
}

/// Tactile circular icon button shared across `VoiceView`, `HistoryView`, and `KeyboardView`.
public struct VoxtIconButton: View {
    public let symbol: String
    public var style: VoxtIconButtonStyle
    public var diameter: CGFloat
    public var symbolSize: CGFloat
    public var accessibilityLabel: String
    public var action: () -> Void

    @Environment(\.voxtTheme) private var theme

    public init(
        symbol: String,
        style: VoxtIconButtonStyle = .glass,
        diameter: CGFloat = 46,
        symbolSize: CGFloat = 17,
        accessibilityLabel: String,
        action: @escaping () -> Void
    ) {
        self.symbol = symbol
        self.style = style
        self.diameter = diameter
        self.symbolSize = symbolSize
        self.accessibilityLabel = accessibilityLabel
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            let icon = Image(systemName: symbol)
                .font(.system(size: symbolSize, weight: .semibold))
                .foregroundStyle(style == .ink ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                .frame(width: diameter, height: diameter)
                .contentShape(Circle())
            surface(icon)
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
    }

    @ViewBuilder
    private func surface<V: View>(_ content: V) -> some View {
        switch style {
        case .glass:
            content.voxtGlass(.regular, interactive: true, in: Circle())
        case .subtle:
            content.background(Circle().fill(theme.colors.control.color))
        case .elevated:
            content
                .background(Circle().fill(theme.colors.elevatedCard.color))
                .overlay(Circle().strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.standard))
        case .ink:
            content.background(Circle().fill(theme.colors.ink.color))
        }
    }
}

/// Copy button that confirms success inline (`doc.on.doc` -> `checkmark` for 1.6s) with light haptic.
public struct VoxtCopyButton: View {
    public let title: String
    public let copiedTitle: String
    public var role: VoxtButtonRole
    public var size: VoxtButtonSize
    public let onCopy: () -> Void

    @State private var copied = false
    @State private var resetTask: Task<Void, Never>?

    public init(
        title: String,
        copiedTitle: String,
        role: VoxtButtonRole = .secondary,
        size: VoxtButtonSize = .compact,
        onCopy: @escaping () -> Void
    ) {
        self.title = title
        self.copiedTitle = copiedTitle
        self.role = role
        self.size = size
        self.onCopy = onCopy
    }

    public var body: some View {
        Button {
            onCopy()
            VoxtHaptics.lightImpact()
            copied = true
            resetTask?.cancel()
            resetTask = Task {
                try? await Task.sleep(for: .milliseconds(1600))
                guard !Task.isCancelled else { return }
                copied = false
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: size == .compact ? 12 : 14, weight: .semibold))
                Text(copied ? copiedTitle : title)
            }
        }
        .buttonStyle(.voxt(role, size: size))
        .onDisappear { resetTask?.cancel() }
    }
}

/// Subtle tactile press feedback shared by dock keys and icon buttons.
public struct VoxtTactilePressStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init() {}

    public func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.96 : 1.0)
            .opacity(configuration.isPressed ? 0.85 : 1.0)
            .animation(VoxtMotion.resolved(VoxtMotion.press, reduceMotion: reduceMotion), value: configuration.isPressed)
    }
}

public extension ButtonStyle where Self == VoxtButtonStyle {
    static func voxt(
        _ role: VoxtButtonRole = .secondary,
        size: VoxtButtonSize = .regular,
        fullWidth: Bool = false
    ) -> VoxtButtonStyle {
        VoxtButtonStyle(role, size: size, fullWidth: fullWidth)
    }
}
