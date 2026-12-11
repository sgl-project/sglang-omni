import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// First-open walkthrough persisted locally in pure monochrome + Liquid Glass:
/// 1. Welcome (concrete before/after example)
/// 2. Add the Voxt keyboard (animated miniature iOS Settings diagram)
/// 3. Allow Full Access (miniature confirmation dialog + plain privacy explanation)
/// 4. Try it (pure keyboard test box with zero competing in-app mic)
struct OnboardingView: View {
    @ObservedObject var model: AppModel
    let step: OnboardingProgress.Step
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if step != .welcome {
                OnboardingProgressBar(filled: step.rawValue + 1, total: OnboardingProgress.Step.allCases.count)
                    .padding(.horizontal, VoxtSpacing.gutter)
                    .padding(.top, VoxtSpacing.sp3)
            }
            switch step {
            case .welcome:
                WelcomeStep(model: model)
            case .addKeyboard:
                AddKeyboardStep(model: model)
            case .fullAccess:
                FullAccessStep(model: model)
            case .tryIt:
                TryItStep(model: model)
            }
        }
        .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
        .foregroundStyle(theme.colors.textPrimary.color)
        .animation(VoxtMotion.snappy, value: step)
    }
}

private struct OnboardingProgressBar: View {
    let filled: Int
    let total: Int
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            ForEach(0..<total, id: \.self) { index in
                Capsule()
                    .fill(index < filled ? theme.colors.ink.color : theme.colors.divider.color)
                    .frame(height: 4)
            }
        }
        .accessibilityElement()
        .accessibilityLabel(L("Step %d of %d", filled, total))
    }
}

/// Shared monochrome frame for every onboarding step: bold title, content, and bottom primary ink pill.
private struct OnboardingPage<Content: View>: View {
    let title: String
    var button: String?
    var secondaryButton: String?
    var buttonID = "onboarding.next"
    var action: () -> Void = {}
    var secondaryAction: () -> Void = {}
    @ViewBuilder var content: Content

    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp5) {
                    Text(title)
                        .font(.system(size: 30, weight: .bold))
                        .tracking(-0.5)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityAddTraits(.isHeader)
                        .accessibilityIdentifier("onboarding.title")

                    content
                }
                .padding(.horizontal, VoxtSpacing.gutter)
                .padding(.top, VoxtSpacing.sp5)
                .padding(.bottom, VoxtSpacing.sp6)
            }

            VStack(spacing: VoxtSpacing.sp2) {
                if let button {
                    Button(button, action: action)
                        .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                        .accessibilityIdentifier(buttonID)
                }
                if let secondaryButton {
                    Button(secondaryButton, action: secondaryAction)
                        .buttonStyle(.voxt(.ghost, size: .compact))
                        .accessibilityIdentifier("onboarding.skip")
                }
            }
            .frame(maxWidth: .infinity)
            .padding(.horizontal, VoxtSpacing.gutter)
            .padding(.bottom, VoxtSpacing.sp4)
        }
    }
}

// MARK: - Step 1: Welcome (concrete before/after example, zero marketing fluff)

private struct WelcomeStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        OnboardingPage(
            title: L("Voxt"),
            button: L("Get started"),
            secondaryButton: L("Skip for now"),
            action: { model.advanceOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            VoxtCard(surface: .elevated, padding: VoxtSpacing.sp5) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                    Text(L("You say"))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)

                    Text(L("“hi karen um the heater in 4B stopped working on tuesday, uh, can you send someone this week? thanks”"))
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)

                    HStack(spacing: VoxtSpacing.sp3) {
                        Image(systemName: "mic.fill")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(width: 42, height: 26)
                            .background(theme.colors.ink.color, in: Capsule())
                        Rectangle()
                            .fill(theme.colors.divider.color)
                            .frame(height: 1)
                    }
                    .padding(.vertical, 2)
                    .accessibilityHidden(true)

                    Text(L("Voxt writes"))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)

                    VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                        Text(L("Hi Karen,"))
                        Text(L("The heater in Unit 4B stopped working on Tuesday. Could you send someone this week?"))
                        Text(L("Thanks"))
                    }
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .fixedSize(horizontal: false, vertical: true)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

// MARK: - Step 2: Add the Voxt keyboard (looping miniature iOS Settings mockup)

private struct AddKeyboardStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tapStage = 0

    var body: some View {
        OnboardingPage(
            title: L("Add the Voxt keyboard"),
            button: L("Continue"),
            secondaryButton: L("Skip for now"),
            action: { model.advanceOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            Text(L("Settings opens on Voxt. Tap Keyboards, then turn on Voxt."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)

            HStack(alignment: .top, spacing: VoxtSpacing.sp2) {
                MiniSettingsPage(back: L("Apps"), title: "Voxt") {
                    MiniSettingsRow(title: L("Microphone"))
                    MiniSettingsRow(title: L("Keyboards"), chevron: true, highlighted: tapStage == 0)
                }
                MiniSettingsPage(back: "Voxt", title: L("Keyboards")) {
                    MiniSettingsRow(title: "Voxt", toggle: tapStage >= 1, highlighted: tapStage == 1)
                    MiniSettingsRow(title: L("Full Access"), toggle: false)
                }
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L("Settings opens on Voxt. Tap Keyboards, then turn on Voxt."))
        }
        .task {
            guard !reduceMotion else { tapStage = 1; return }
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1.4))
                withAnimation(.easeInOut(duration: 0.28)) {
                    tapStage = (tapStage + 1) % 3
                }
            }
        }
    }
}

// MARK: - Step 3: Allow Full Access

private struct FullAccessStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @State private var explained = false

    var body: some View {
        OnboardingPage(
            title: L("Then allow Full Access"),
            button: L("Open Settings"),
            secondaryButton: L("Skip for now"),
            action: openSettings,
            secondaryAction: { model.finishOnboarding() }
        ) {
            Text(L("The keyboard needs it to talk to the Voxt app on this iPhone. Nothing is sent anywhere except the model you choose."))
                .voxtText(.callout)
                .foregroundStyle(theme.colors.textSecondary.color)
                .fixedSize(horizontal: false, vertical: true)

            if explained {
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("iOS asks this of every keyboard that works with its own app. Voxt uses it only to pass audio to this app and return the finished text."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .fixedSize(horizontal: false, vertical: true)
                }
            } else {
                Button(L("What's Full Access?")) {
                    withAnimation(VoxtMotion.snappy) { explained = true }
                }
                .voxtText(.footnote)
                .foregroundStyle(theme.colors.textPrimary.color)
            }

            ZStack {
                MiniSettingsPage(back: "Voxt", title: L("Keyboards")) {
                    MiniSettingsRow(title: "Voxt", toggle: true)
                    MiniSettingsRow(title: L("Full Access"), toggle: true, highlighted: true)
                    Color.clear.frame(height: 120)
                }
                .overlay(Color.black.opacity(0.22).clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous)))

                VStack(spacing: 10) {
                    Text(L("Allow Full Access for “Voxt” Keyboards?"))
                        .font(.system(size: 14, weight: .semibold))
                        .multilineTextAlignment(.center)
                    Text(L("iOS shows this warning for every keyboard with Full Access."))
                        .font(.system(size: 11.5))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .multilineTextAlignment(.center)
                    HStack(spacing: 8) {
                        Text(L("Don't Allow"))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(theme.colors.control.color, in: Capsule())
                        Text(L("Allow"))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(theme.colors.ink.color, in: Capsule())
                    }
                    .font(.system(size: 13, weight: .semibold))
                }
                .padding(14)
                .frame(maxWidth: 256)
                .voxtGlass(.regular, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
                .offset(y: 44)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(L("Then allow Full Access"))
        }
    }

    private func openSettings() {
        model.advanceOnboarding()
        #if os(iOS)
        if let url = URL(string: UIApplication.openSettingsURLString) {
            UIApplication.shared.open(url)
        }
        #endif
    }
}

// MARK: - Step 4: Try it (pure keyboard test field, ZERO competing in-app mic)

private struct TryItStep: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme
    @Environment(\.scenePhase) private var scenePhase
    @State private var text = ""
    @State private var progress = TryItProgress(startHistoryCount: 0)
    @FocusState private var focused: Bool

    var body: some View {
        let card = progress.card(
            keyboardEnabled: model.isKeyboardAddedInSystem,
            keyboardActive: model.keyboardActive,
            historyCount: model.history.count
        )
        OnboardingPage(
            title: L("Try it"),
            button: card == .done ? L("Done") : nil,
            secondaryButton: card == .done ? nil : L("Skip for now"),
            action: { model.finishOnboarding() },
            secondaryAction: { model.finishOnboarding() }
        ) {
            VoxtTextArea(
                text: $text,
                placeholder: L("Say anything"),
                isFocused: focused,
                minHeight: 112
            )
            .focused($focused)
            .accessibilityIdentifier("onboarding.tryItField")

            switch card {
            case .switchKeyboard:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    HStack(alignment: .top, spacing: VoxtSpacing.sp3) {
                        Image(systemName: "globe")
                            .font(.system(size: 18, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .accessibilityHidden(true)
                        Text(L("Hold the globe key and choose Voxt."))
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }

            case .ready:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("Tap the microphone on the Voxt keyboard and say anything."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

            case .done:
                VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
                    Text(L("That's it. Use it in any app."))
                        .voxtText(.cardTitle)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .onAppear {
            progress = TryItProgress(startHistoryCount: model.history.count)
            model.refreshKeyboardInstallation()
            focused = true
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                model.refreshKeyboardInstallation()
            }
        }
        #if os(iOS)
        .onReceive(NotificationCenter.default.publisher(for: UITextInputMode.currentInputModeDidChangeNotification)) { _ in
            progress.keyboardChanged(at: Date())
            model.refreshKeyboardInstallation()
        }
        .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardWillShowNotification)) { _ in
            progress.keyboardChanged(at: Date())
        }
        #endif
    }
}

// MARK: - Monochrome Miniature iOS Settings Illustrations

private struct MiniSettingsPage<Rows: View>: View {
    let back: String
    let title: String
    @ViewBuilder var rows: Rows
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 4) {
                Text("‹ \(back)")
                    .foregroundStyle(theme.colors.textSecondary.color)
                Text(title)
                    .fontWeight(.semibold)
                    .foregroundStyle(theme.colors.textPrimary.color)
            }
            .font(.system(size: 12))
            .lineLimit(1)

            VStack(spacing: 0) { rows }
                .background(theme.colors.elevatedCard.color, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(theme.colors.groupedCanvas.color, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }
}

private struct MiniSettingsRow: View {
    let title: String
    var chevron = false
    var toggle: Bool?
    var highlighted = false
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 12, weight: highlighted ? .semibold : .regular))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(2)
                .minimumScaleFactor(0.75)
            Spacer(minLength: 4)
            if let toggle {
                Capsule()
                    .fill(toggle ? theme.colors.ink.color : theme.colors.control.color)
                    .frame(width: 32, height: 19)
                    .overlay(alignment: toggle ? .trailing : .leading) {
                        Circle()
                            .fill(toggle ? theme.colors.onInk.color : theme.colors.elevatedCard.color)
                            .padding(2)
                    }
            }
            if chevron {
                Image(systemName: "chevron.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.colors.textMuted.color)
            }
        }
        .padding(.horizontal, 9)
        .frame(minHeight: 34)
        .background(highlighted ? theme.colors.ink.color.opacity(theme.isDark ? 0.14 : 0.07) : Color.clear)
    }
}
