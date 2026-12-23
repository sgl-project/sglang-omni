import ActivityKit
import AppIntents
import KotoLiveActivityKit
import SwiftUI
import VoxtBridge
import VoxtDesign
import WidgetKit

/// Pure-Swift, zero-Go Dynamic Island & Lock Screen Live Activity powered by
/// KotoCore's `KotoLiveActivityKit` and styled strictly with `VoxtDesign` monochrome tokens.
@available(iOS 17.0, *)
struct VoxtLiveActivityWidget: Widget {
    var body: some WidgetConfiguration {
        ActivityConfiguration(for: KotoSessionAttributes.self) { context in
            VoxtLockScreenBanner(state: context.state)
                .activityBackgroundTint(.clear)
                .activitySystemActionForegroundColor(.primary)
                .widgetURL(DictationChannel.recordingURL)
        } dynamicIsland: { context in
            let isFinishing = context.state.state == "finishing"
            let isPaused = context.state.state == "paused"
            return DynamicIsland {
                DynamicIslandExpandedRegion(.leading) {
                    HStack(spacing: 6) {
                        if isFinishing {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(.white)
                        } else if isPaused {
                            Image(systemName: "pause.fill")
                                .font(.system(size: 10, weight: .bold))
                                .foregroundStyle(.white.opacity(0.85))
                        } else {
                            Circle()
                                .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                                .frame(width: 7, height: 7)
                        }
                        Text("Voxt")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(.white)
                        Text(expandedStatusLabel(state: context.state))
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.white.opacity(0.75))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Capsule().fill(.white.opacity(0.14)))
                    }
                    .padding(.leading, 4)
                }
                DynamicIslandExpandedRegion(.trailing) {
                    if let startedAt = context.state.startedAt, !isFinishing, !isPaused {
                        Text(startedAt, style: .timer)
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.white)
                            .frame(minWidth: 44, alignment: .trailing)
                            .padding(.trailing, 4)
                    } else if isPaused {
                        Text(formattedElapsed(context.state.elapsedSeconds))
                            .font(.system(size: 14, weight: .semibold, design: .rounded))
                            .monospacedDigit()
                            .foregroundStyle(.white.opacity(0.85))
                            .frame(minWidth: 44, alignment: .trailing)
                            .padding(.trailing, 4)
                    } else if isFinishing {
                        Text(transcribingLabel(stage: context.state.stage))
                            .font(.system(size: 12, weight: .medium))
                            .foregroundStyle(.white.opacity(0.72))
                            .padding(.trailing, 4)
                    }
                }
                DynamicIslandExpandedRegion(.center) {
                    if !context.state.primaryLine.isEmpty {
                        Text(context.state.primaryLine)
                            .font(.system(size: 13, weight: .regular))
                            .foregroundStyle(.white.opacity(0.86))
                            .lineLimit(2)
                            .truncationMode(.head)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 4)
                    }
                }
                DynamicIslandExpandedRegion(.bottom) {
                    if !isFinishing {
                        HStack(spacing: 10) {
                            Button(intent: CancelVoxtLiveActivityIntent()) {
                                Text(isChineseLocale ? "取消" : "Cancel")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(.white)
                                    .frame(maxWidth: .infinity)
                                    .frame(height: 36)
                                    .background(Capsule().fill(.white.opacity(0.16)))
                            }
                            .buttonStyle(.plain)

                            Button(intent: StopVoxtLiveActivityIntent()) {
                                HStack(spacing: 6) {
                                    Image(systemName: "stop.fill")
                                        .font(.system(size: 10, weight: .bold))
                                    Text(isChineseLocale ? "停止并转写" : "Stop & Transcribe")
                                        .font(.system(size: 13, weight: .semibold))
                                }
                                .foregroundStyle(.black)
                                .frame(maxWidth: .infinity)
                                .frame(height: 36)
                                .background(Capsule().fill(.white))
                            }
                            .buttonStyle(.plain)
                        }
                        .padding(.horizontal, 4)
                        .padding(.top, 4)
                    }
                }
            } compactLeading: {
                HStack(spacing: 5) {
                    if isFinishing {
                        Image(systemName: "waveform")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                    } else if isPaused {
                        Image(systemName: "pause.fill")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(.white.opacity(0.85))
                    } else {
                        Circle()
                            .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                            .frame(width: 6, height: 6)
                        Image(systemName: "mic.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(.white)
                    }
                }
                .padding(.leading, 4)
            } compactTrailing: {
                if let startedAt = context.state.startedAt, !isFinishing, !isPaused {
                    Text(startedAt, style: .timer)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.white)
                        .frame(maxWidth: 48, alignment: .trailing)
                        .padding(.trailing, 4)
                } else if isPaused {
                    Text(formattedElapsed(context.state.elapsedSeconds))
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(.white.opacity(0.85))
                        .frame(maxWidth: 48, alignment: .trailing)
                        .padding(.trailing, 4)
                } else {
                    Text("…")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.8))
                        .padding(.trailing, 4)
                }
            } minimal: {
                if isFinishing {
                    Image(systemName: "waveform")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white)
                } else if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white)
                } else {
                    Circle()
                        .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                        .frame(width: 8, height: 8)
                }
            }
            .widgetURL(DictationChannel.recordingURL)
        }
    }
}

@available(iOS 17.0, *)
private struct VoxtLockScreenBanner: View {
    let state: KotoLiveState
    @Environment(\.colorScheme) private var colorScheme

    private var isFinishing: Bool {
        state.state == "finishing"
    }

    private var isPaused: Bool {
        state.state == "paused"
    }

    var body: some View {
        let isDark = colorScheme == .dark
        let fgPrimary: Color = isDark ? .white : .black
        let fgSecondary: Color = isDark ? .white.opacity(0.66) : .black.opacity(0.58)
        let chipBG: Color = isDark ? .white.opacity(0.12) : .black.opacity(0.06)

        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                if isFinishing {
                    ProgressView()
                        .controlSize(.mini)
                } else if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(fgSecondary)
                } else {
                    Circle()
                        .fill(Color(red: 1.0, green: 0.23, blue: 0.19))
                        .frame(width: 7, height: 7)
                }
                Text(lockTitle(state: state))
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundStyle(fgPrimary)

                if !state.secondaryLine.isEmpty {
                    Text(state.secondaryLine)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(fgSecondary)
                        .lineLimit(1)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(chipBG))
                }

                Spacer(minLength: 4)

                if let startedAt = state.startedAt, !isFinishing, !isPaused {
                    Text(startedAt, style: .timer)
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(fgPrimary)
                        .frame(minWidth: 44, alignment: .trailing)
                } else if isPaused {
                    Text(formattedElapsed(state.elapsedSeconds))
                        .font(.system(size: 14, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(fgSecondary)
                        .frame(minWidth: 44, alignment: .trailing)
                }
            }

            if !state.primaryLine.isEmpty {
                Text(state.primaryLine)
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(fgSecondary)
                    .lineLimit(1)
                    .truncationMode(.head)
            }

            HStack {
                HStack(spacing: 5) {
                    Image(systemName: "waveform")
                        .font(.system(size: 11, weight: .medium))
                    Text(isChineseLocale ? "主 App 后台录音" : "Background recording")
                        .font(.system(size: 12, weight: .medium))
                }
                .foregroundStyle(fgSecondary)

                Spacer()

                if !isFinishing {
                    Button(intent: StopVoxtLiveActivityIntent()) {
                        HStack(spacing: 5) {
                            Image(systemName: "stop.fill")
                                .font(.system(size: 9.5, weight: .bold))
                            Text(isChineseLocale ? "停止" : "Stop")
                                .font(.system(size: 12.5, weight: .semibold))
                        }
                        .foregroundStyle(isDark ? .black : .white)
                        .padding(.horizontal, 14)
                        .frame(height: 30)
                        .background(Capsule().fill(isDark ? .white : .black))
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .background(isDark ? Color(white: 0.10) : Color(white: 0.98))
    }
}

private var isChineseLocale: Bool {
    Locale.preferredLanguages.first?.lowercased().hasPrefix("zh") == true
}

private func expandedStatusLabel(state: KotoLiveState) -> String {
    if state.state == "finishing" {
        return transcribingLabel(stage: state.stage)
    }
    if state.state == "paused" {
        return isChineseLocale ? "已暂停" : "Paused"
    }
    return isChineseLocale ? "录音中" : "Recording"
}

private func lockTitle(state: KotoLiveState) -> String {
    if state.state == "finishing" {
        return isChineseLocale ? "Voxt \(transcribingLabel(stage: state.stage))" : "Voxt \(transcribingLabel(stage: state.stage))"
    }
    if state.state == "paused" {
        return isChineseLocale ? "Voxt 录音已暂停" : "Voxt Paused"
    }
    return isChineseLocale ? "Voxt 正在录音" : "Voxt Recording"
}

private func formattedElapsed(_ seconds: Int) -> String {
    let clamped = max(0, seconds)
    let m = clamped / 60
    let s = clamped % 60
    return String(format: "%d:%02d", m, s)
}

private func transcribingLabel(stage: String) -> String {
    if stage == "translate" {
        return isChineseLocale ? "正在翻译…" : "Translating…"
    }
    return isChineseLocale ? "正在转录…" : "Transcribing…"
}
