import SwiftUI
import VoxtDesign
import VoxtKit
#if os(iOS)
import UIKit
#endif

/// Lightweight one-time prompt (used in Onboarding and on the main Voice screen for
/// existing users) offering optional experimental in-keyboard recording with clear
/// trade-offs so users can decide for themselves.
struct InKeyboardMicPromptCard: View {
    @ObservedObject var model: AppModel
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VoxtCard(surface: .elevated, padding: VoxtSpacing.sp4) {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                HStack(alignment: .center, spacing: VoxtSpacing.sp2) {
                    Text(L("Record right in the keyboard"))
                        .font(.system(size: 14.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(L("Experimental"))
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(theme.colors.control.color))
                    Spacer(minLength: 0)
                }

                VStack(alignment: .leading, spacing: 6) {
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "checkmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.top, 1.5)
                        Text(L("No app switching and no persistent background mic indicator."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    HStack(alignment: .top, spacing: 7) {
                        Image(systemName: "exclamationmark.circle")
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.top, 1.5)
                        Text(L("Noise reduction is weaker in loud places, and closing the keyboard or locking the screen ends the current recording. Change anytime in Settings."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }

                HStack(spacing: VoxtSpacing.sp2) {
                    Button(L("Turn on")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.enableExperimentalInKeyboardMicFromPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.enableInKeyboardMic")

                    Button(L("Keep default")) {
                        VoxtHaptics.lightImpact()
                        withAnimation(VoxtMotion.snappy) {
                            model.dismissInKeyboardMicPrompt()
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .accessibilityIdentifier("keyboard.prompt.dismissInKeyboardMic")

                    Spacer(minLength: 0)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("keyboard.inKeyboardMicPrompt")
    }
}

/// Above every tab while the keyboard's session is on: the app holds the
/// microphone for the keyboard in every app.
struct KeyboardBanner: View {
    @ObservedObject var host: DictationHost
    var language = ""
    var onTurnOff: () -> Void = {}

    var body: some View {
        if host.active {
            VoxtLiveStrip(
                label: L("Voxt keyboard is ready"),
                actionTitle: L("Turn off"),
                actionIdentifier: "keyboard.turnOff",
                onAction: onTurnOff
            )
        }
    }
}

/// How to turn the Voxt keyboard on, and what it does: live status card,
/// scannable numbered steps, auto-ready switch, and one primary Settings button.
struct KeyboardSettings: View {
    @ObservedObject var model: AppModel
    var focusMicToggle: Bool = false
    @State private var highlightMicToggle = false
    @Environment(\.voxtTheme) private var theme

    private var inKeyboardMicActive: Bool {
        model.canSupportInKeyboardMic && model.settings.developer.experimentalInKeyboardMic
    }

    var body: some View {
        ScrollViewReader { proxy in
            Form {
                Section {
                    VStack(alignment: .leading, spacing: VoxtSpacing.sp1) {
                        HStack(spacing: 6) {
                            if model.keyboardActive || inKeyboardMicActive {
                                VoxtStatusDot(active: true)
                            }
                            Text(inKeyboardMicActive
                                 ? L("In-keyboard mic")
                                 : (model.keyboardActive ? L("Voxt keyboard is ready") : L("Voxt keyboard")))
                                .voxtText(.cardTitle)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            if model.keyboardActive {
                                Button(L("Turn off")) {
                                    model.turnOffKeyboard()
                                }
                                .buttonStyle(.voxt(.subtle, size: .compact))
                                .accessibilityIdentifier("keyboard.turnOff")
                            }
                        }
                        Text(L("Speak in any app: the Voxt keyboard types what you say, cleaned up or translated by your language model, like the Voice screen."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.vertical, 4)
                }

                Section {
                    Toggle(
                        L("Record right in the keyboard"),
                        isOn: Binding(
                            get: { model.canSupportInKeyboardMic && model.settings.developer.experimentalInKeyboardMic },
                            set: { model.settings.developer.experimentalInKeyboardMic = $0 }
                        )
                    )
                    .voxtText(.body)
                    .disabled(!model.canSupportInKeyboardMic)
                    .accessibilityIdentifier("keyboard.experimentalInKeyboardMic")
                    .padding(.vertical, 2)
                    .listRowBackground(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(theme.colors.elevatedCard.color)
                            .overlay(
                                RoundedRectangle(cornerRadius: 12, style: .continuous)
                                    .strokeBorder(
                                        highlightMicToggle ? theme.colors.ink.color : Color.clear,
                                        lineWidth: highlightMicToggle ? 1.5 : 0
                                    )
                            )
                    )
                } footer: {
                    Text(
                        model.canSupportInKeyboardMic
                            ? L("No switching back to Voxt and no persistent mic indicator. Pauses when the keyboard closes or screen locks. Turn off if you want recording to continue while closed.")
                            : L("Requires a remote speech service. With an on-device speech model, Voxt uses the background mic instead. Closing the keyboard or locking the screen stops in-keyboard recording.")
                    )
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                }
                .id("keyboard.micToggle")

                if !inKeyboardMicActive {
                    Section {
                        Toggle(L("Prepare background mic on launch"), isOn: $model.settings.keyboard.ready)
                            .voxtText(.body)
                            .accessibilityIdentifier("keyboard.ready")
                    } footer: {
                        Text(L("Off: Voxt only starts background mic the first time you tap the keyboard mic."))
                            .voxtText(.footnote)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }

                Section {
                    VoxtStepRow(
                        step: 1,
                        text: L("1. In Settings → General → Keyboard → Keyboards, add Voxt and allow Full Access (the keyboard reaches this app through it; it sends nothing elsewhere).")
                    )
                    VoxtStepRow(
                        step: 2,
                        text: L("2. Open Voxt once. It keeps the microphone ready in the background (the microphone indicator shows), so the keyboard then works in any app without coming back here.")
                    )
                    VoxtStepRow(
                        step: 3,
                        text: L("3. Turn off ends it. If iOS closes Voxt (a restart, or you close it), open Voxt once again.")
                    )
                }

                Section {
                    Button(L("Set up again")) {
                        model.setUpOnboardingAgain()
                    }
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                }

                #if os(iOS)
                Section {
                    Button {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Open Settings"))
                            Image(systemName: "arrow.up.right")
                                .font(.system(size: 12, weight: .semibold))
                        }
                    }
                    .buttonStyle(.voxt(.primary, size: .regular, fullWidth: true))
                    .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 6, trailing: 0))
                    .listRowBackground(Color.clear)
                }
                #endif
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Voxt keyboard"))
            .onAppear {
                if focusMicToggle {
                    triggerMicToggleFocus(proxy: proxy)
                }
            }
            .onChange(of: model.keyboardMicFocusNonce) { _, _ in
                triggerMicToggleFocus(proxy: proxy)
            }
        }
    }

    private func triggerMicToggleFocus(proxy: ScrollViewProxy) {
        withAnimation(VoxtMotion.snappy) {
            proxy.scrollTo("keyboard.micToggle", anchor: .center)
            highlightMicToggle = true
        }
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(2.2))
            withAnimation(.easeOut(duration: 0.35)) {
                highlightMicToggle = false
            }
        }
    }
}
