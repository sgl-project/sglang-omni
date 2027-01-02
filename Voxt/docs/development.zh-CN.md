# 构建和开发 Voxt

[English](development.md) · **简体中文**

怎么从源码构建 Voxt、在开发时签名、运行测试。安装和使用见 [README](../README.zh-CN.md)；提交改动见 [CONTRIBUTING.md](../CONTRIBUTING.md#参与贡献)。

## 里面有什么

- **语音识别**和**声音检测**跑在 sglang-omni 的原生 MLX 服务上（[`sglang_omni_mlx/native`](../../sglang_omni_mlx/native)，C++，不用 Python），每个模型一个进程，用到时启动，10 分钟不用就停（语音识别模型页的“高级”里可以改）。
- 一个小的 Swift 辅助进程负责要用苹果框架的事：麦克风、全局快捷键、辅助功能、粘贴。

## 从源码构建

需要 Go 1.27.5（`GOTOOLCHAIN=auto` 会自动下载）；构建 app 需要 Apple 芯片、macOS 15 及以上的 Mac，Xcode（编译辅助进程），以及 [uv](https://docs.astral.sh/uv/) 或 Python 3（Omni 运行时的构建工具：`scripts/build-omni.sh` 编译 `sglang_omni_mlx/native`，第一次还会编译它固定的 MLX commit；git 和 CMake 会从 GitHub 下载 MLX 和 C++ 依赖，从 developer.apple.com 下载 metal-cpp，需要时走 shell 的 `https_proxy`）。在 `Voxt/` 下执行：

```sh
scripts/build-helper.sh              # Swift 辅助进程，输出到 resources/darwin-arm64/helper/
scripts/build-omni.sh                # Omni 运行时（语音识别模型），输出到 resources/darwin-arm64/omni/
scripts/build-sglive.sh              # 可选：SGLive 网关和它自己的 Python，输出到 resources/darwin-arm64/sglive/
go tool mygo dev                     # 热重载运行
go tool mygo build                   # 生成 build/darwin-arm64/Voxt.app 和 dmg
```

`go tool mygo build` 和 `mygo dev` 之前必须先编好辅助进程：`mygo.json` 给它指定了 entitlement，缺了就会失败。没有 Omni 运行时 app 也能运行，但不能识别语音（也可以把 `VOXTNEW_OMNI_RUNTIME` 指向 `scripts/build-omni.sh --out DIR` 编出的运行时）。

**发布版本**在 Mac 上用一条命令构建：`scripts/release.sh` 编译辅助进程和 Omni 运行时，打包、签名 app 并检查结果（`--runtimes DIR` 直接用编好的运行时；有 Developer ID 时，`--notarize` 做公证；ssh 里经 `scripts/mac-gui.sh` 运行）。正式版就是在 GitHub 上跑这个构建：推一个 `voxt-vX.Y.Z` tag，Voxt Release 工作流用 RY2TQTYSKQ 团队的 Developer ID 签名、公证，把磁盘映像和签名的更新文件放进 GitHub 的草稿 Release。没有更新源的本地构建保留 GitHub 更新检查。见 [docs/release.md](release.md)。

在 Linux 上，`scripts/mac.sh <命令>` 会把项目同步到 Mac（`MAC_HOST` 默认 `mac-air`，`MAC_DIR` 默认 `code/VoxtNew`）并在那里执行，例如 `scripts/mac.sh 'scripts/build-helper.sh && go tool mygo build'`。

<details>
<summary>开发时的签名（重新构建后保留权限）</summary>

macOS 按签名记住麦克风和辅助功能的授权。ad hoc 签名的构建（默认）每次重新构建签名都会变，所以重建以后 macOS 会忘掉授权：麦克风变成**拒绝且不再询问**，辅助功能在系统设置里看着是开的，却不起作用。辅助进程的授权就是 app 的（macOS 把 Voxt.app 当作它的责任进程），所以它也一样。解决办法：

- **只改辅助进程时**：保留一个构建好的 app，用 bundle 外面的辅助进程运行它。辅助进程放在哪里都继承 app 的授权，重编它不受影响：
  ```sh
  scripts/build-helper.sh --out ~/voxtnew-dev
  open --env VOXTNEW_HELPER=$HOME/voxtnew-dev/voxtnew-helper build/darwin-arm64/Voxt.app
  ```
- **重新开始**：`tccutil reset Microphone dev.hehehai.voxtnew`（`Accessibility` 同理），再打开 app 重新授权。如果旧的辅助功能记录开着却不起作用，在系统设置里用 − 删掉再重新授权。
- **用固定的身份签名**：Apple Development 证书能让授权在重建后保留：`go tool mygo build -sign "Apple Development: …"`（或者在本地的 mygo.json 里写 `macos.signingIdentity`；`scripts/build-helper.sh` 用 `VOXTNEW_SIGN_IDENTITY`）。通过 ssh 时，`codesign` 会报 `errSecInternalComponent`，直到允许不经图形界面使用私钥：在 Mac 的“终端”里执行一次 `security set-key-partition-list -S apple-tool:,apple: -s ~/Library/Keychains/login.keychain-db`。

在自己编的版本和发布版（Developer ID）之间切换，也要这样 reset 一次（[docs/release.md](release.md) §4）。下载好的模型会保留。

</details>

## 开发

Voxt 是基于 [MyGo](https://github.com/egoist/mygo) 的 Go 应用（用 Go 写原生 macOS 界面，不用 cgo）。由 Go 做决定；辅助进程和模型运行时照指令办事，通过 stdin/stdout 上的 JSON 行（辅助进程）或回环地址上的 HTTP（Omni 服务）通信。除了 Swift 代码，全部是普通的 Go，在 Linux 上用辅助进程和运行时的假实现测试。在 `Voxt/` 下执行：

```sh
CGO_ENABLED=0 go test ./...          # 全部测试，Linux 上可跑
go tool mygo vet ./app                   # go vet 和 MyGo 的 UI 生命周期检查
VOXTNEW_SNAPSHOTS=/tmp/shots go test -run TestSnapshots ./app   # 每个页面截图，浅色/深色、英文/简体中文
cd helper && swift test              # Swift 辅助进程的测试（在 Mac 上），用同一套协议 fixture
scripts/mac.sh scripts/mac-e2e.sh    # Mac 上的无界面测试：真实的辅助进程，假的模型
scripts/mac.sh scripts/mac-regress.sh   # Mac 上的真实模型：运行时、评测、打包好的 app
```

存储的测试用 MyGo 的 SQLite 插件，它会下载一次自己的库（按 SHA-256 校验），或者用 `MYGO_SQLITE_LIBRARY`。在 Linux 上，浮窗中文文字的像素检查需要 CJK 字体（Ubuntu：`fonts-noto-cjk`）。

Voxt CI 也在 Windows 上跑同一套测试（`go-windows`），Windows 辅助进程的测试和 App 里的 Windows 分支都在那里运行。还按 Mac 写的测试在 Windows 上会失败，`testdata/windows-known-failures.txt` 列出了它们：出现清单之外的失败，或清单里的测试通过了，这个任务都会失败。你的改动让清单里的某个测试在 Windows 上通过时，删掉那一行，并把 `internal/archtest` 里的 `windowsKnownFailuresSize` 减小；新的失败要修好，不要加进清单。清单以 CI 的运行机为准，它可以创建符号链接；在没开开发者模式的 Windows 上，创建符号链接的测试也会失败。在 Windows 上，从 `Voxt/` 运行同样的检查：

```sh
CGO_ENABLED=0 go test -json -count=1 ./... > go-test.json; go run ./internal/tools/knownfailures testdata/windows-known-failures.txt < go-test.json
```

## 环境变量

Go 代码、Swift helper 和 `scripts/` 读取的每个 `VOXTNEW_*` 变量，用途和默认值都列在[英文版的环境变量表](development.md#environment-variables)里。哪个变量没有对应的行，`TestDocsEnvironmentVariables` 就失败。

## 修改 fixture 驱动的 view state 和 actions

[UI 开发指南](ui-development.zh-CN.md) 说明了如何在不使用辅助进程和模型的情况下渲染 fixture、修改会议、历史、会话浮窗、更新、首页、引导、应用增强、词典、笔记、语言模型、模型、功能页、设置或 shell 视图。功能侧改动遵守同一条边界：

1. 把显示数据加入会议构造器、历史构造器、`session_overlay_state.go`、`session_overlay_card_state.go`、`session_overlay_menu_state.go` 中会话构造器、`buildUpdatesViewState` 和 `buildReleaseViewState`、`buildHomeViewState`、`buildOnboardingViewState`、`buildAppEnhancementViewState`、词典和笔记构造器、`buildRemotePageViewState`、`buildRemoteDialogViewState`、`buildLLMDebugViewState`、`buildModelsViewState`、`feature_view_state.go`、`feature_shortcut_view_state.go`、`feature_prompt_view_state.go`、`feature_page_view_state.go`、`try_view_state.go` 中功能构造器、设置分节构造器，或 `shell_nav_view_state.go`、`shell_notices_view_state.go`、`shell_logs_view_state.go`、`shell_commands_view_state.go`、`shell_announcement_view_state.go`、`shell_view_state.go` 中 shell 构造器的输入和结果。view state 里不放领域类型，也不做 I/O。
2. 在 `meeting_fixture_scenarios_test.go`、`history_fixture_scenarios_test.go`、`session_fixture_scenarios_test.go`、`updates_fixture_scenarios_test.go`、`home_fixture_scenarios_test.go`、`onboarding_fixture_scenarios_test.go`、`appenhance_fixture_scenarios_test.go`、`dictionary_fixture_scenarios_test.go`、`remote_fixture_scenarios_test.go`、`models_fixture_scenarios_test.go`、`feature_fixture_scenarios_test.go`、`settings_fixture_scenarios_test.go` 或 `shell_fixture_test.go` 中加入场景，然后执行 `VOXTNEW_UPDATE_GOLDEN=1 go test -count=1 -run '^TestMeetingViewStateGolden$' ./app` 重新生成 fixture。
3. 新增用户意图时，在 `meeting_actions.go`、`history_actions.go`、`sessionOverlayActions`、`updates_actions.go`、`home_actions.go`、`onboarding_actions.go`、`appenhance_actions.go`、`dictionary_actions.go`、`remote_actions.go`、`models_actions.go`、`feature_actions.go`、`try_actions.go`、`settings_actions.go`、`settings_dialog_actions.go`、`settings_about_actions.go`、`permissions.go` 或 `shell_actions.go` 中加入所属区域的 action，在 `app` 上实现，并在 `meetingDemoHost` 上记录。视图只调用一个意图，不在视图里拼装业务流程。
4. 在 `TestMeetingDemoActionControls`、`TestHistoryDemoActionControls`、`TestSessionDemoActionControls`、`TestUpdatesDemoActionControls`、`TestHomeDemoActionControls`、`TestOnboardingDemoActionControls`、`TestAppEnhancementDemoActionControls`、`TestDictionaryDemoActionControls`、`TestRemoteDemoActionControls`、`TestModelsDemoActionControls`、`TestFeatureDemoActionControls`、`TestSettingsDemoActionControls` 或 `TestShellDemoActionControls` 中加入点击测试，然后运行 `go test ./internal/archtest` 和 `go test -run '^(TestMeeting(ViewStateGolden|FixtureCoverage)|TestHistoryFixtureCoverage|TestSessionFixtureCoverage|TestUpdatesFixtureCoverage|TestHomeFixtureCoverage|TestOnboardingFixtureCoverage|TestAppEnhancementFixtureCoverage|TestDictionaryFixtureCoverage|TestRemoteFixtureCoverage|TestModelsFixtureCoverage|TestFeatureFixtureCoverage|TestSettingsFixtureCoverage|TestShellFixtureCoverage)$' ./app`。

- [docs/architecture.md](architecture.md)：包结构、线程、会话、运行时、磁盘上的数据、测试。
- [docs/plan.md](plan.md)：这个 app 是什么，以及里程碑。
- [docs/behavior.md](behavior.md)：这个 app 和 Swift 版 Voxt（[hehehai/voxt](https://github.com/hehehai/voxt)）行为上的不同，以及原因。
- [docs/llm-models.md](llm-models.md)：已退役的本地语言模型、它们的参数和实测（历史记录）。
- [docs/eval.md](eval.md)：模型在评测集上的质量，以及由此做的决定。
- [docs/helper-protocol.md](helper-protocol.md)：辅助进程的协议。
- [docs/history-access.md](history-access.md)：让这台 Mac 上的脚本和 agent 读取听写历史（默认关闭）。
- [docs/manual-test.md](manual-test.md)：在 Mac 上手动验证的清单，以及自动的真机测试。
- [docs/release.md](release.md)：构建、签名、公证和发布，以及更新。
- [AGENTS.md](../AGENTS.md)：改动规则（文字、线程、协议）。
- [CHANGELOG.md](../CHANGELOG.md)：各版本的变化。[CONTRIBUTING.md](../CONTRIBUTING.md)：怎么提交改动。

Voxt 取代了本仓在 2.0.0 之前的 Swift 版 Voxt（1.x）：装上它会替换“应用程序”里那个 Voxt.app，两者的数据互不相干；Voxt 可以把旧版的词典、历史、下载好的语音识别模型，以及语言模型服务和语音服务的配置导入过来（[docs/voxt-migration.md](voxt-migration.md)）。内部有些名字仍叫 VoxtNew（Swift 包、进程、bundle id 和数据目录）。它由 [Auralink](https://github.com/hehehai/Auralink) 复制而来。Auralink 是同一作者基于远程模型的应用，它用 Go 和 MyGo 以 [AudioSmith](https://github.com/hehehai/AudioSmith) 的界面重写了 [Voxt](https://github.com/hehehai/voxt)；VoxtNew 的本地模型运行时和请求策略沿用 Voxt 的做法。
