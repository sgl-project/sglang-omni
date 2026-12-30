import SwiftUI
#if os(iOS)
import UIKit
#endif

/// Shared pre-warmed tactile haptics & system input click feedback across App and Keyboard.
@MainActor
public enum VoxtHaptics {
    #if os(iOS)
    private static let lightGenerator: UIImpactFeedbackGenerator = {
        let g = UIImpactFeedbackGenerator(style: .light)
        g.prepare()
        return g
    }()

    private static let mediumGenerator: UIImpactFeedbackGenerator = {
        let g = UIImpactFeedbackGenerator(style: .medium)
        g.prepare()
        return g
    }()

    private static let selectionGenerator: UISelectionFeedbackGenerator = {
        let g = UISelectionFeedbackGenerator()
        g.prepare()
        return g
    }()

    private static let notificationGenerator: UINotificationFeedbackGenerator = {
        let g = UINotificationFeedbackGenerator()
        g.prepare()
        return g
    }()

    private static let rigidGenerator: UIImpactFeedbackGenerator = {
        let g = UIImpactFeedbackGenerator(style: .rigid)
        g.prepare()
        return g
    }()

    private static let softGenerator: UIImpactFeedbackGenerator = {
        let g = UIImpactFeedbackGenerator(style: .soft)
        g.prepare()
        return g
    }()
    #endif

    public static func lightImpact() {
        #if os(iOS)
        lightGenerator.impactOccurred()
        lightGenerator.prepare()
        #endif
    }

    public static func mediumImpact() {
        #if os(iOS)
        mediumGenerator.impactOccurred()
        mediumGenerator.prepare()
        #endif
    }

    public static func selection() {
        #if os(iOS)
        selectionGenerator.selectionChanged()
        selectionGenerator.prepare()
        #endif
    }

    public static func success() {
        #if os(iOS)
        notificationGenerator.notificationOccurred(.success)
        notificationGenerator.prepare()
        #endif
    }

    public static func warning() {
        #if os(iOS)
        notificationGenerator.notificationOccurred(.warning)
        notificationGenerator.prepare()
        #endif
    }

    public static func keyClick() {
        #if os(iOS)
        UIDevice.current.playInputClick()
        #endif
    }

    public static func padPressDown() {
        #if os(iOS)
        rigidGenerator.impactOccurred(intensity: 0.72)
        rigidGenerator.prepare()
        #endif
    }

    public static func padSpringUp() {
        #if os(iOS)
        softGenerator.impactOccurred(intensity: 0.48)
        softGenerator.prepare()
        #endif
    }
}

/// Selectable visual treatment for keyboard dock keys.
public enum VoxtKeyStyle: Equatable, Sendable, CaseIterable {
    /// Standard utility key (globe, backspace, default return) with Liquid Glass / subtle key surface.
    case standard
    /// Prominent primary typing bar (space bar).
    case prominent
    /// Monochrome high-contrast ink key (contextual Send / Search / Go return key).
    case ink
}

/// Tactile Liquid Glass / monochrome keyboard dock key shared by `VoxtKeyboard`.
public struct VoxtDockKey<Label: View>: View {
    public var style: VoxtKeyStyle
    public var width: CGFloat?
    public var height: CGFloat
    public var isCapsule: Bool
    public var accessibilityLabel: String
    public var action: () -> Void
    @ViewBuilder public var label: () -> Label

    @Environment(\.voxtTheme) private var theme

    public init(
        style: VoxtKeyStyle = .standard,
        width: CGFloat? = nil,
        height: CGFloat = 46,
        isCapsule: Bool = false,
        accessibilityLabel: String,
        action: @escaping () -> Void,
        @ViewBuilder label: @escaping () -> Label
    ) {
        self.style = style
        self.width = width
        self.height = height
        self.isCapsule = isCapsule
        self.accessibilityLabel = accessibilityLabel
        self.action = action
        self.label = label
    }

    public var body: some View {
        let radius = isCapsule ? height / 2 : VoxtRadius.key
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        Button {
            VoxtHaptics.keyClick()
            VoxtHaptics.lightImpact()
            action()
        } label: {
            let content = label()
                .foregroundStyle(style == .ink ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                .frame(maxWidth: width == nil ? .infinity : width, minHeight: height, maxHeight: height)
                .contentShape(shape)

            switch style {
            case .standard:
                let fill = theme.foundationV2
                    ? theme.colors.keySurface.color
                    : (theme.isDark ? Color(white: 0.16, opacity: 0.92) : Color.white.opacity(0.94))
                content
                    .background(shape.fill(fill))
                    .shadow(color: Color.black.opacity(theme.isDark ? 0.28 : 0.06), radius: 4, y: 1.5)
            case .prominent:
                content
                    .background(shape.fill(theme.colors.keyProminent.color))
                    .shadow(color: Color.black.opacity(theme.isDark ? 0.25 : 0.08), radius: 2, y: 1)
            case .ink:
                content
                    .background(shape.fill(theme.colors.ink.color))
                    .shadow(color: Color.black.opacity(theme.isDark ? 0.34 : 0.14), radius: 6, y: 2)
            }
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
    }
}

/// Repeating backspace/delete key with accelerated hold-to-repeat, Liquid Glass surface,
/// system key click, and prepared light haptic.
public struct VoxtRepeatingDockKey: View {
    public var symbol: String
    public var width: CGFloat
    public var height: CGFloat
    public var isCapsule: Bool
    public var accessibilityLabel: String
    public var action: () -> Void

    @State private var repeating: Task<Void, Never>?
    @State private var pressed = false
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        symbol: String = "delete.left",
        width: CGFloat = 54,
        height: CGFloat = 46,
        isCapsule: Bool = false,
        accessibilityLabel: String,
        action: @escaping () -> Void
    ) {
        self.symbol = symbol
        self.width = width
        self.height = height
        self.isCapsule = isCapsule
        self.accessibilityLabel = accessibilityLabel
        self.action = action
    }

    public var body: some View {
        let radius = isCapsule ? height / 2 : VoxtRadius.key
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        let fill = theme.foundationV2
            ? theme.colors.keySurface.color
            : (theme.isDark ? Color(white: 0.16, opacity: 0.92) : Color.white.opacity(0.94))
        Image(systemName: symbol)
            .font(.system(size: isCapsule ? 15.5 : 17, weight: .medium))
            .foregroundStyle(theme.colors.textPrimary.color)
            .frame(width: width, height: height)
            .background(shape.fill(fill))
            .shadow(color: Color.black.opacity(theme.isDark ? 0.28 : 0.06), radius: 4, y: 1.5)
            .scaleEffect(pressed && !reduceMotion ? 0.95 : 1.0)
            .animation(VoxtMotion.resolved(VoxtMotion.press, reduceMotion: reduceMotion), value: pressed)
            .contentShape(shape)
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        guard repeating == nil else { return }
                        pressed = true
                        VoxtHaptics.keyClick()
                        VoxtHaptics.lightImpact()
                        action()
                        repeating = Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(360))
                            while !Task.isCancelled {
                                VoxtHaptics.keyClick()
                                action()
                                try? await Task.sleep(for: .milliseconds(75))
                            }
                        }
                    }
                    .onEnded { _ in
                        pressed = false
                        repeating?.cancel()
                        repeating = nil
                    }
            )
            .onDisappear {
                pressed = false
                repeating?.cancel()
                repeating = nil
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(accessibilityLabel)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { action() }
    }
}

/// Compact Liquid Glass action pill used in keyboard captions (Undo, quick shortcuts).
public struct VoxtKeyPill: View {
    public let title: String
    public var symbol: String?
    public let action: () -> Void

    @Environment(\.voxtTheme) private var theme

    public init(_ title: String, symbol: String? = nil, action: @escaping () -> Void) {
        self.title = title
        self.symbol = symbol
        self.action = action
    }

    public var body: some View {
        Button {
            VoxtHaptics.lightImpact()
            action()
        } label: {
            HStack(spacing: 5) {
                if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: 11.5, weight: .semibold))
                }
                Text(title)
                    .font(.system(size: 12.5, weight: .semibold))
                    .lineLimit(1)
            }
            .foregroundStyle(theme.colors.textPrimary.color)
            .padding(.horizontal, 12)
            .frame(minHeight: 30)
            .voxtGlass(.regular, interactive: true, in: Capsule())
        }
        .buttonStyle(VoxtTactilePressStyle())
    }
}
