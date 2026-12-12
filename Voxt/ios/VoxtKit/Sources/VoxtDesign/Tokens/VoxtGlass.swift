import SwiftUI

/// Selectable Liquid Glass material variant for floating control chrome.
///
/// Follows Apple's iOS 26/27 Liquid Glass HIG:
/// - Apply Liquid Glass ONLY to floating navigation/control layers (docks, floating orbs,
///   status pills, segmented mode rails, keyboard controls).
/// - Keep content layers (lists, transcript cards, settings rows) on opaque paper/grey surfaces.
/// - Never stack glass-on-glass; group sibling glass controls inside `VoxtGlassContainer`.
public enum VoxtGlassVariant: Equatable, Sendable {
    /// Standard refractive Liquid Glass that adapts luminance for legibility.
    case regular
    /// Higher-translucency Liquid Glass over high-contrast stages.
    case clear
}

/// Groups sibling Liquid Glass controls so adjacent elements merge and morph fluidly
/// on iOS 26+ via `GlassEffectContainer`, degrading cleanly to a passthrough on iOS 17–25.
public struct VoxtGlassContainer<Content: View>: View {
    private let spacing: CGFloat?
    private let content: () -> Content

    public init(spacing: CGFloat? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.spacing = spacing
        self.content = content
    }

    public var body: some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) {
                content()
            }
        } else {
            content()
        }
    }
}

private struct VoxtGlassFallbackModifier<S: InsettableShape>: ViewModifier {
    let shape: S
    let tint: Color?
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.voxtTheme) private var theme

    func body(content: Content) -> some View {
        content
            .background {
                if reduceTransparency {
                    shape.fill(theme.colors.elevatedCard.color)
                } else {
                    shape.fill(.ultraThinMaterial)
                }
            }
            .overlay {
                if let tint {
                    shape.fill(tint.opacity(theme.isDark ? 0.20 : 0.12))
                        .allowsHitTesting(false)
                }
            }
            .overlay {
                shape.strokeBorder(
                    LinearGradient(
                        colors: [
                            Color.white.opacity(theme.isDark ? 0.26 : 0.72),
                            Color.white.opacity(theme.isDark ? 0.05 : 0.14),
                        ],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    ),
                    lineWidth: 0.75
                )
                .allowsHitTesting(false)
            }
            .shadow(color: Color.black.opacity(theme.isDark ? 0.34 : 0.09), radius: 12, y: 4)
    }
}

public extension View {
    /// Applies native iOS 26/27 `.glassEffect(_:in:)` with an ultra-thin specular material fallback on iOS 17–25.
    @ViewBuilder
    func voxtGlass<S: InsettableShape>(
        _ variant: VoxtGlassVariant = .regular,
        tint: Color? = nil,
        interactive: Bool = false,
        in shape: S = Capsule()
    ) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            let base: Glass = (variant == .clear ? .clear : .regular)
            let tinted = tint.map { base.tint($0) } ?? base
            let configured = interactive ? tinted.interactive() : tinted
            self.glassEffect(configured, in: shape)
        } else {
            self.modifier(VoxtGlassFallbackModifier(shape: shape, tint: tint))
        }
    }

    /// Associates a morphing Liquid Glass identity inside a `VoxtGlassContainer` on iOS 26+.
    @ViewBuilder
    func voxtGlassID<ID: Hashable & Sendable>(_ id: ID?, in namespace: Namespace.ID) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            self.glassEffectID(id, in: namespace)
        } else {
            self
        }
    }

    /// Merges sibling glass controls into one optical union inside a `VoxtGlassContainer` on iOS 26+.
    @ViewBuilder
    func voxtGlassUnion<ID: Hashable & Sendable>(id: ID?, namespace: Namespace.ID) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            self.glassEffectUnion(id: id, namespace: namespace)
        } else {
            self
        }
    }

    /// Native `.glass` / `.glassProminent` button style on iOS 26+, with crisp monochrome fallback on iOS 17–25.
    @ViewBuilder
    func voxtGlassButton(prominent: Bool = false) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            if prominent {
                self.buttonStyle(.glassProminent)
            } else {
                self.buttonStyle(.glass)
            }
        } else {
            self.buttonStyle(.voxt(prominent ? .primary : .secondary, size: .compact))
        }
    }

    /// Collapses the floating Liquid Glass tab bar smoothly when scrolling content down on iOS 26+.
    @ViewBuilder
    func voxtTabBarMinimizeOnScrollDown() -> some View {
        #if os(iOS)
        if #available(iOS 26.0, *) {
            self.tabBarMinimizeBehavior(.onScrollDown)
        } else {
            self
        }
        #else
        self
        #endif
    }

    /// Applies soft optical feathering at scroll edges beneath floating Liquid Glass controls on iOS 26+.
    @ViewBuilder
    func voxtScrollEdgeSoft(_ edges: Edge.Set = .bottom) -> some View {
        if #available(iOS 26.0, macOS 26.0, *) {
            self.scrollEdgeEffectStyle(.soft, for: edges)
        } else {
            self
        }
    }
}
