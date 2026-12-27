import SwiftUI

/// An option rendered inside `VoxtSegmentedControl`.
public struct VoxtSegmentOption<Value: Hashable & Sendable>: Identifiable, Sendable {
    public let value: Value
    public let title: String
    public let symbol: String?
    public let accessibilityIdentifier: String?

    public var id: Value { value }

    public init(_ value: Value, title: String, symbol: String? = nil, accessibilityIdentifier: String? = nil) {
        self.value = value
        self.title = title
        self.symbol = symbol
        self.accessibilityIdentifier = accessibilityIdentifier
    }
}

/// Selectable visual treatment for `VoxtSegmentedControl`.
public enum VoxtSegmentedStyle: Equatable, Sendable, CaseIterable {
    /// Quiet opaque monochrome track (`pillTrack` + `pillThumb`).
    case pill
    /// Floating iOS 26/27 Liquid Glass capsule rail with crisp monochrome thumb.
    case glass
}

/// Monochrome + Liquid Glass segmented mode switcher (e.g., Transcribe / Translate / Rewrite).
public struct VoxtSegmentedControl<Value: Hashable & Sendable>: View {
    public let options: [VoxtSegmentOption<Value>]
    @Binding public var selection: Value
    public var style: VoxtSegmentedStyle
    public var isEnabled: Bool
    public var fillsWidth: Bool
    public var onSelect: ((Value) -> Void)?

    @Namespace private var thumbNamespace
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public init(
        options: [VoxtSegmentOption<Value>],
        selection: Binding<Value>,
        style: VoxtSegmentedStyle = .pill,
        isEnabled: Bool = true,
        fillsWidth: Bool = false,
        onSelect: ((Value) -> Void)? = nil
    ) {
        self.options = options
        self._selection = selection
        self.style = style
        self.isEnabled = isEnabled
        self.fillsWidth = fillsWidth
        self.onSelect = onSelect
    }

    public var body: some View {
        let track = HStack(spacing: 2) {
            ForEach(options) { option in
                segmentButton(option)
            }
        }
        .padding(4.5)

        Group {
            switch style {
            case .pill:
                track
                    .background(Capsule().fill(theme.colors.pillTrack.color))
                    .overlay(Capsule().strokeBorder(theme.colors.chromeHairline.color, lineWidth: VoxtBorder.hairline))
            case .glass:
                track
                    .background(
                        Capsule()
                            .fill(theme.isDark ? Color(white: 0.12, opacity: 0.88) : Color.white.opacity(0.92))
                    )
                    .overlay(
                        Capsule()
                            .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    )
                    .shadow(
                        color: Color.black.opacity(theme.isDark ? 0.34 : 0.06),
                        radius: 10,
                        y: 3
                    )
            }
        }
        .opacity(isEnabled ? 1.0 : 0.48)
        .disabled(!isEnabled)
    }

    private func segmentButton(_ option: VoxtSegmentOption<Value>) -> some View {
        let active = selection == option.value
        let isGlass = style == .glass
        return Button {
            guard selection != option.value else { return }
            VoxtHaptics.selection()
            withAnimation(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: reduceMotion)) {
                selection = option.value
            }
            onSelect?(option.value)
        } label: {
            HStack(spacing: 5) {
                if let symbol = option.symbol {
                    Image(systemName: symbol)
                        .font(.system(size: 11.5, weight: .semibold))
                }
                Text(option.title)
                    .font(.system(size: isGlass ? 12.5 : 13, weight: active ? .semibold : .medium))
                    .lineLimit(1)
                    .minimumScaleFactor(0.78)
            }
            .foregroundStyle(
                active
                    ? (isGlass ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                    : theme.colors.textSecondary.color
            )
            .padding(.horizontal, isGlass ? 13 : 12)
            .padding(.vertical, 6)
            .frame(maxWidth: fillsWidth ? .infinity : nil, minHeight: isGlass ? 31 : 30)
            .background {
                if active {
                    Capsule()
                        .fill(isGlass ? theme.colors.ink.color : theme.colors.pillThumb.color)
                        .shadow(color: Color.black.opacity(theme.isDark ? 0.25 : 0.08), radius: 2, y: 1)
                        .matchedGeometryEffect(id: "voxt.segment.thumb", in: thumbNamespace)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(option.accessibilityIdentifier ?? "")
        .accessibilityAddTraits(active ? .isSelected : [])
    }
}

/// Selectable chip surface style.
public enum VoxtChipStyle: Equatable, Sendable, CaseIterable {
    /// Floating Liquid Glass interactive capsule.
    case glass
    /// Quiet neutral filled capsule (`control`).
    case subtle
    /// Hairline-outlined monochrome capsule.
    case outlined
}

/// Compact interactive capsule chip for pipeline status, language pickers, and quick handoffs.
public struct VoxtActionChip: View {
    public let title: String
    public var symbol: String?
    public var trailingSymbol: String?
    public var style: VoxtChipStyle
    public var statusActive: Bool?

    @Environment(\.voxtTheme) private var theme

    public init(
        _ title: String,
        symbol: String? = nil,
        trailingSymbol: String? = nil,
        style: VoxtChipStyle = .subtle,
        statusActive: Bool? = nil
    ) {
        self.title = title
        self.symbol = symbol
        self.trailingSymbol = trailingSymbol
        self.style = style
        self.statusActive = statusActive
    }

    public var body: some View {
        let label = HStack(spacing: 6) {
            if let statusActive {
                VoxtStatusDot(active: statusActive)
            } else if let symbol {
                Image(systemName: symbol)
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
            Text(title)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
            if let trailingSymbol {
                Image(systemName: trailingSymbol)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
            }
        }
        .padding(.horizontal, 11)
        .frame(minHeight: 30)
        .contentShape(Capsule())

        switch style {
        case .glass:
            label.voxtGlass(.regular, interactive: true, in: Capsule())
        case .subtle:
            label.background(Capsule().fill(theme.colors.control.color))
        case .outlined:
            label
                .background(Capsule().fill(theme.colors.canvas.color))
                .overlay(Capsule().strokeBorder(theme.colors.border.color, lineWidth: VoxtBorder.standard))
        }
    }
}
