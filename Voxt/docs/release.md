# 发布与更新

Voxt（内部名 VoxtNew）是 sglang-omni 仓库里的开源 app（Apache-2.0），ActNow 家族的一员。**从 2.0.0 起，正式版在 sglang-omni 的 GitHub Release 发布**：推一个 `voxt-vX.Y.Z` tag，[Voxt Release](../../.github/workflows/voxt-release.yaml) 工作流在 GitHub 的 macos-26 runner 上构建，用 `voxt-release` 环境里的 Developer ID（Xiaofeng Cao，Team **RY2TQTYSKQ**，和 Swift 版 Voxt 1.x 同一个）签名并公证，把 dmg 放进草稿 Release（见下面的“从 tag 发布”，2026-11-06 定）。§0 起写的是之前的方案：在 mac-air 上用 wei guan（779M533DL5）的 Developer ID 签名、用 york@actnow.dev 公证、发到官网 actnow.dev（产品页 <https://actnow.dev/voxtnew>，更新源 `https://actnow.dev/updates/voxtnew`，VoxtNew 自己的更新密钥见 §1.3），留到有了更新通道时参考。

> **还差官网这一边**：VoxtNew 的产品页已经上线，ingest token 已经发（`RELEASE_INGEST_TOKEN_VOXTNEW`）。还要 ActNow 项目在面板 /panel/releases 的 voxtnew 设置里填上公钥 `MbROqANE8pK8IQ8hdtUtR/m5SqUY2nTgzHwrQt04Zps=`（已在 `notices/from-voxtnew.md` 里请他们填）：填了以后后台才校验更新包的签名。

发布版本在一台 Apple 芯片的 Mac 上用一条命令构建：[scripts/release.sh](../scripts/release.sh)。它编译辅助进程和 Omni 运行时（语音识别），把两者放进 app，`go tool mygo build` 打包、签名、（可选）公证，[scripts/release-verify.sh](../scripts/release-verify.sh) 检查结果，最后用官网的发布脚本 [scripts/actnow-publish.sh](../scripts/actnow-publish.sh)（`https://actnow.dev/actnow-publish.sh` 的原样副本，见 §2.3）把文件交给官网后台，或者只做 `--dry-run`。

```
scripts/mac-gui.sh scripts/release.sh（在 Mac 上，ssh 里经 mac-gui.sh 进图形会话；VOXTNEW_SIGN_IDENTITY = 779M533DL5 的 Developer ID）
   │  先试签一个文件（ssh 里钥匙串锁着就立刻停下）；更新私钥和 release/mygo.release.json 的公钥配对
   │  检查版本号（mygo.json、helper 的 Info.plist）、CHANGELOG
   ├─ build-helper.sh              → resources/darwin-arm64/helper/voxtnew-helper
   ├─ build-omni.sh --clean        → resources/darwin-arm64/omni/bin/（qwen3_asr_server、silero_vad_server、MLX 的库、mlx.metallib）
   │     （--runtimes DIR：直接用 DIR/omni，不重新编译）
   ├─ release-config.sh            合并 release/mygo.release.json（公钥、url、prereleases）、签名身份、公证配置、
   │                               更新私钥的文件（updates.privateKey）
   ├─ go tool mygo build           签名每个嵌套的可执行文件、库和 framework（hardened runtime、时间戳），
   │                               dmg；--notarize 时公证并 staple；有更新私钥时还有更新包、增量、清单（不加 -upload）
   ├─ release-verify.sh            签名、entitlement、运行时都在而且能从 app 里启动、hardened runtime、Team、
   │                               （公证后）Gatekeeper、staple、清单
   └─ actnow-publish.sh --app voxtnew --dir build/darwin-arm64 --changelog CHANGELOG.md --min-macos 15.0
                                   --publish 时上传（ACTNOW_INGEST_TOKEN）；否则有更新文件就 --dry-run
   结束时 mygo.json 恢复原样，暂存的运行时删掉（--keep-runtimes 保留）
```

只发 Apple 芯片（darwin/arm64），macOS 15 起：辅助进程和 Omni 运行时都只编 arm64，MLX 只支持 Apple 芯片。

**app 里有什么**（0.1.0-beta.1：app 280 MB，dmg 45 MB；见文末“实测记录”）：

| 路径（`VoxtNew.app/Contents/…`） | 是什么 | 签名 |
|---|---|---|
| `MacOS/VoxtNew` | Go + MyGo 的 app | `helper/Support/app.entitlements`（`audio-input`） |
| `Resources/helper/voxtnew-helper` | Swift 辅助进程：麦克风、快捷键、辅助功能、粘贴 | `helper/Support/helper.entitlements`（`audio-input`） |
| `Resources/omni/bin/qwen3_asr_server`、`silero_vad_server`（它的副本，给 Silero VAD 用，活动监视器里能分开）、`*.dylib`、`mlx.metallib` | Omni 原生运行时（sglang_omni_mlx/native）：Qwen3-ASR 和 Silero VAD | 保留原 entitlement（没有） |

`mlx.metallib` 不是代码，是资源，由 app 的签名封住。模型本身不在 app 里，用户在 app 里下载到模型库 `$HUB`（默认 `~/Library/Application Support/SGLang Omni/models`；家族设置了 `models.root` 时用它，和家族其他 app 共用；见 [architecture.md](architecture.md)）。

更新用的是 MyGo 官方方案（`mygo.Updater` + updater 插件的 `native.Plugin` 窗口），说明见 MyGo 的 `docs/updates.md`、`docs/plugins/updater.md`；beta 通道是我们的补丁 0006（`third_party/mygo-patches/`，和 Auralink 的同一个）。

## 从 tag 发布（GitHub Actions）

1. 说明写在 [CHANGELOG.md](../CHANGELOG.md) 最上面一节（格式见 §2.1 第 2 步）：发布时用这个版本的一节，没有就用 `## [Unreleased]`。要在 main 上留下版本号，就在发布前的提交里把 `## [Unreleased]` 改成 `## [X.Y.Z] - 日期`，mygo.json 和两个 Info.plist 也改成 X.Y.Z（§2.1 第 1 步）；不改也可以，发布的版本号由 tag 决定。
2. 在 main 上推 tag：`git tag -a voxt-vX.Y.Z -m "Voxt X.Y.Z" && git push origin voxt-vX.Y.Z`。版本号只能往上走：要比所有 `voxt-v` tag 都新（包括 Swift 版 Voxt 1.x 的 `voxt-v1.16.x`），只能是 `X.Y.Z`，没有 beta。失败了可以删掉 tag，修好再推同一个。
3. 工作流把 tag 的版本号写进 mygo.json 和两个 Info.plist，导入 `voxt-release` 环境的 Developer ID（[scripts/release-identity.sh](../scripts/release-identity.sh) 检查它是 RY2TQTYSKQ 的），用 App Store Connect API key 建 notarytool 配置，跑 `scripts/release.sh --notarize voxt-notary --keychain …`（`EXPECT_TEAM=RY2TQTYSKQ`，`release-verify.sh developer-id` 全部通过才继续），再把 `Voxt-X.Y.Z-arm64.dmg`、app 的 ZIP `Voxt-X.Y.Z-macOS.zip`（给 Voxt 1.x 的应用内更新和 Homebrew）、Voxt 2 自己更新用的签名 tar.gz、delta 和 `update-darwin-arm64.json`，以及它们的 `.sha256` 传到草稿 Release “Voxt vX.Y.Z”。说明依次是要求、安装、CHANGELOG 里的那一节和构建来源。
4. 在 Release 页面检查说明后发布（默认标成 Latest）。用户下载 dmg，把 Voxt 拖进“应用程序”，会替换 Swift 版 Voxt 1.x 的 Voxt.app。之后的版本在 app 里检查、下载、安装并重新启动。
   **点“发布”就是推送给所有 Voxt 2 用户**：更新源是 GitHub Release 本身，没有另一步。发布以后，每个装着带这个更新源的版本的用户，下次检查更新就会收到它。发布前先在一台装着上一版的 Mac 上验证更新（见下面“验证应用内更新”）。
   发布会触发 [Voxt Update Feed Check](../../.github/workflows/voxt-update-feed-check.yaml)：它按 app 的规则解析更新源，确认解析到的就是刚发布的版本，清单是这个版本的签名清单，tar.gz 能下载且大小和清单一致。它失败说明已安装的 app 看不到这个版本，要马上处理。
   Homebrew 自己跟上：tap 仓库 `zhaochenyang20/voxt`（名字没有 `homebrew-` 前缀，所以安装命令带上仓库地址：`brew tap zhaochenyang20/voxt https://github.com/zhaochenyang20/voxt && brew install --cask zhaochenyang20/voxt/voxt`）的 Bump Voxt 工作流每小时查一次本仓库，发现比 `Casks/voxt.rb` 新的正式版 `voxt-vX.Y.Z`，就用那个 tag 的 [scripts/homebrew-cask.sh](../scripts/homebrew-cask.sh) 按 Release 上 dmg 的 digest 和 `Voxt-X.Y.Z-arm64.dmg.sha256` 写出 cask（两者不一致、或者版本不是 X.Y.Z 就失败），跑 `brew style` 和 `brew audit`，再在 tap 里开 PR，有 tap 写权限的人合并。beta 不进 Homebrew。它只用 tap 自己的 `GITHUB_TOKEN`，本仓库不需要任何 secret，发布流程也不用多做一步。tap 的工作流和 README 的源文件在 [release/homebrew-tap](../release/homebrew-tap)，先在这里改、过测试（`homebrew_cask_test.go`），再复制到 tap。cask 带 `auto_updates true`，装好以后 app 自己更新。Voxt Appcast 的 stable 一步照旧更新 1.x 用的 `hehehai/homebrew-tap`。
   **撤回**：把 Release 改回草稿（`gh release edit voxt-vX.Y.Z --draft`）或删除它，更新源立刻退回上一个正式版。已经装上新版的用户不会降级，要再发一个版本号更高的版本修复。
   发布后按第 6 步更新所有文档的 DMG 直链，确认它们直接下载本版的 `Voxt-X.Y.Z-arm64.dmg`。
5. 推给 Voxt 1.x 的用户和 Homebrew：发布后手动运行 Voxt Appcast 工作流，先放进 1.x 的 beta 通道，在真机上测通后再发到 stable，只给 Apple 芯片上的 1.x，见 [Voxt 1.x 的应用内更新和 Homebrew](#voxt-1x-的应用内更新和-homebrew)。
6. 下载链接：README.md、Voxt/README.md、Voxt/README.zh-CN.md、docs/get_started/voxt.md 和两份教程的安装页（docs/get_started/voxt-tutorials/start.md、en/start.md，它们另外可以链到本版的 Release 页，给下载没开始的人）的下载链接都直接下载 dmg（`https://github.com/sgl-project/sglang-omni/releases/download/voxt-vX.Y.Z/Voxt-X.Y.Z-arm64.dmg`），不指向 Release 搜索（GitHub 的搜索列不出最新的几个版本）。准备 X.Y.Z 时只改 mygo.json，文档继续链接上一个已发布的正式版，避免公开按钮在构建和发布期间返回 404。Release 发布并确认 `Voxt-X.Y.Z-arm64.dmg` 已上传后，再在同一提交里更新这六个页面和 `download_links_test.go` 的 `publishedStableVersion`；`TestDownloadLinks` 检查它们都指向这个已发布版本，发布前的 `scripts/release-preflight.sh` 检查六个页面保持一致、链接版本已有 `voxt-vX.Y.Z` 正式 tag，且不是即将发布的 `$version`，防止文档和测试常量一起提前 bump。

`voxt-release` 环境是 Swift 版 Voxt 1.x 发版时建的，部署规则放行 `main` 和 `voxt-v*` tag，没有审批。这个工作流（tag 发布，main 上或手动运行的 nightly 和 beta）用到它的这些 secret。从别的分支手动运行 nightly 或 beta 也签名，要先在仓库 Settings → Environments → voxt-release 的部署规则里放行那个分支，否则 job 一开始就失败：

| Secret | 内容 |
|---|---|
| `DEVELOPER_ID_APP_CERT_P12`、`DEVELOPER_ID_APP_CERT_PASSWORD` | RY2TQTYSKQ 的 Developer ID Application 证书（.p12 的 base64）和它的密码。证书到 2027-02-01 过期（签它的 Developer ID Certification Authority 同一天到期），之后签不了名，要在这之前换一张新证书 |
| `APPLE_NOTARIZATION_KEY`、`APPLE_NOTARIZATION_KEY_ID`、`APPLE_NOTARIZATION_ISSUER` | 同一个 Team 的 App Store Connect API key（.p8 的内容）、key id 和 issuer id，用来公证 |
| `ACTNOW_SOUNDS_TOKEN`（可选） | 能读 hehehai/actnow-sounds 的 token，官方构建的提示音库从那里来（[scripts/sync-sounds.sh](../scripts/sync-sounds.sh)）。没有它构建照常，提示音用 macOS 的系统声音，工作流给出 warning |
| `MYGO_UPDATER_PRIVATE_KEY` | Voxt 2 的 MyGo 更新私钥，和 `updates.publicKey` 配对，给 tar.gz 和 delta 签名；只在 `voxt-release` 环境里，工作流不打印它 |

其他不带 tag 的运行（改了这个工作流、`scripts/release*.sh` 或 `scripts/build-*.sh` 的 PR，或者手动运行这个工作流本身）做同样的构建和 `release-verify.sh ad-hoc`，不签名、不公证，dmg 作为 artifact 保留 14 天：打开时要在 系统设置 → 隐私与安全性 里点“仍要打开”。

## Nightly（GitHub Actions）

[voxt-nightly.yaml](../../.github/workflows/voxt-nightly.yaml) 每天 12:34 UTC（北京时间 20:34）在 main 上先跑 Voxt CI（[voxtnew-ci.yaml](../../.github/workflows/voxtnew-ci.yaml)，Go 测试）和 Mac CI（[mac-ci.yaml](../../.github/workflows/mac-ci.yaml)，原生运行时和 Swift 测试），两个都通过才跑上面的工作流，版本号是 mygo.json 的版本加 `-nightly.YYYYMMDD`（UTC 日期）。它和 tag 发布一样进 `voxt-release` 环境，用 Developer ID 签名、公证，`release-verify.sh developer-id` 全部通过，只是不建 Release。改了 voxt-nightly.yaml 的 PR 也跑它：挂 `run-mac-ci` 才跑 Mac 测试，挂 `run-lint-only` 跳过 Mac 测试，不挂 CI 标签则 Mac CI 报红、不构建；构建进不了环境，做的是 ad hoc 构建。从别的分支手动运行时和 main 上一样签名、公证（环境要放行那个分支，见上）。GitHub 不保证定时任务准点开始，负载高时会晚一些；漏掉的一次可以在 Actions 页面从 main 手动运行。

dmg 和它的 `.sha256` 是运行的 artifact `Voxt-X.Y.Z-nightly.YYYYMMDD-arm64`，保留 14 天（app 的 ZIP 只有 tag 的 Release 才有）。漏洞扫描失败不会阻止打包，所以一次运行的整体结果可能是失败，但 dmg 已经生成。先列出 main 上已完成的定时运行，再确认 `nightly / Voxt release package` 成功。`--event schedule` 会排除 PR 的 ad-hoc 构建，包括 fork 的 main 分支发起的构建。手动在 main 上补跑时，把它改成 `--event workflow_dispatch`：

```bash
gh run list --repo sgl-project/sglang-omni --workflow voxt-nightly.yaml --branch main --event schedule --status completed --limit 10
gh run view RUN_ID --repo sgl-project/sglang-omni --json jobs --jq '.jobs[] | select(.name == "nightly / Voxt release package" and .conclusion == "success")'
gh run download RUN_ID --repo sgl-project/sglang-omni
```

它和正式版是同一个 app（同一个 bundle ID、同一个 Team），拖进“应用程序”会替换已装的版本，麦克风和辅助功能的授权保留（§4）。回到正式版时重新装正式版的 dmg。

## 1.x → 2.x 升级测试（GitHub Actions）

[Voxt Upgrade Test](../../.github/workflows/voxt-upgrade-test.yaml) 在 GitHub 的一台全新的 macOS runner 上，让 Swift 版 Voxt 1.x 用它自己的 Sparkle 从 beta 通道更新到 Voxt 2，再检查装好的 app 和导入。它不在开发用的 Mac 上跑：1.x 是沙盒 app，数据在 `~/Library/Containers/com.voxt.Voxt`，假 HOME 隔离不了，会碰到真实的 1.x 数据。每一步都在 [scripts/upgrade-test.sh](../scripts/upgrade-test.sh) 里。

**什么时候跑**：版本发到 1.x 的 beta 通道以后（Voxt Appcast 工作流，channel 选 beta），发到 stable 之前。只能手动运行，Actions → Voxt Upgrade Test → Run workflow，或者：

```sh
gh workflow run voxt-upgrade-test.yaml --repo sgl-project/sglang-omni -f from_tag=voxt-v1.16.3 -f to_version=X.Y.Z
```

`from_tag` 是起点的 1.x Release（默认 `voxt-v1.16.3`），`to_version` 是 beta 通道上的 Voxt 2 版本。

**它做什么**：

1. 从 `from_tag` 的 Release 下载 1.x 的 dmg，用 `.sha256` 校验，拷进 `/Applications`，用 `spctl` 检查。
2. 用 `open -g` 启动一次 1.x，让 macOS 建好它的沙盒容器，再退出；把 `testdata/legacy/real`（1.16.3 写的数据库，3 个词条，只在 WAL 里）放进容器。
3. 先确认 beta 通道的 appcast 里有 `to_version`，没有就停下。在容器的偏好里把 `SUEnableAutomaticChecks`、`SUAutomaticallyUpdate`、`betaUpdatesEnabled` 设成 YES，`SULastCheckTime` 设成 2020 年，用 `open -g --env VOXT_UPDATE_CHANNEL=beta --env VOXT_ENABLE_BETA_UPDATES=1` 启动 1.x（1.x 只在两个变量都设了时才直接用 beta 通道，只设前一个等于没设，会退回 `betaUpdatesEnabled` 偏好），等 Sparkle 下载好（最多 20 分钟），再让 1.x 退出、安装（见下面的两种装法）。
4. 检查 `/Applications/Voxt.app`：bundle id 是 `dev.hehehai.voxtnew`，版本是 `to_version`，`codesign -dv` 的 Team 是 RY2TQTYSKQ，`codesign --verify --deep --strict` 通过，`spctl` 认它是公证过的 Developer ID，`stapler validate` 通过。
5. 用 `open` 启动装好的 app：`VOXTNEW_SMOKE_LEGACY=1`，`Voxt --smoke <dir>`。它不弹选择文件夹的窗口，直接读 1.x 的数据库（`legacyReadable`），像侧栏的导入卡片一样导入到 `<dir>` 自己的数据文件夹，打印那里的词条和历史条数，要是 `3 terms, 0 history entries`（`TestSmokeLegacy` 在 Linux 上对同一个数据库断言同一行）。这一步同时验证 #3593 还没验证的一项：Developer ID 构建不弹窗就能读 1.x 的数据。
6. 不管成败，都把证据传成 artifact `voxt-upgrade-test`，保留 30 天。

**看结果**：这次运行的 Summary 里有一张表，每项是 ✅、❌ 或 ℹ️，❌ 那一行写卡在哪一步。artifact 里有：

| 文件 | 内容 |
|---|---|
| `results.md` | 同一张表 |
| `sparkle.log` | 运行期间 Sparkle、它的安装进程、1.x 的系统日志，以及提到 Voxt 的 TCC 日志 |
| `voxt-1x-logs/` | 1.x 自己的日志：`current.log` 里有 `Sparkle found update`、`Sparkle finished downloading update` 这些行 |
| `shots/` | `screencapture` 的截图：启动后、下载完、点按钮时、装好后、结束时 |
| `appcast-beta.xml` | 当时 beta 通道的 appcast |
| `codesign.txt`、`spctl.txt`、`stapler.txt` | 第 4 步的原始输出 |
| `smoke.txt` | 第 5 步打印的行 |

**第一次跑之前不知道的两件事**。第 3 步依次试两种装法，表里写哪一种装上了、另一种卡在哪：

- **装法 1**（开着自动更新的用户就是这样装的）：让 1.x 退出，Sparkle 在退出时安装。先用 AppleScript 让它退出，runner 上这可能要“自动化”授权；60 秒没退出就发 SIGTERM，但 Sparkle 可能不把 SIGTERM 当成退出，也就不安装。
- **装法 2**（点界面的用户）：把 `SUAutomaticallyUpdate` 改成 NO，再启动 1.x，通过 System Events 在 Sparkle 的窗口里点 “Install Update” 和 “Install and Relaunch”。这要 runner 上的 `osascript` 有辅助功能权限：步骤先检查，没有就停下并写明。

两种都不行时，看 ❌ 那一行和截图，再决定改工作流，还是在真机上补测（manual-test.md）。

**只有之后的版本能查导入**：第 5 步用的是装好的 app 自己的 `--smoke`，2.0.1 和更早的版本没有 `VOXTNEW_SMOKE_LEGACY`，表里会写 “it predates VOXTNEW_SMOKE_LEGACY, so the import is not checked”。

## Beta（GitHub Actions）

[voxt-beta.yaml](../../.github/workflows/voxt-beta.yaml) 在 main 每合入一次 Voxt、MLX 或它们 CI 的改动就跑一次上面的工作流：改了 `Voxt/`、`sglang_omni_mlx/`（只改 Markdown 的不算），或者改了 `.github/workflows/` 里的 `voxt*.yaml`（voxt-beta、voxt-release、voxt-appcast、voxt-nightly、voxt-upgrade-test、voxtnew-ci）或 `mac-ci.yaml`。凡是可能改变 app 或它发布流程的合入，都用一次签名的 beta 试一遍；Omni 运行时的缓存键只看 `sglang_omni_mlx/native/` 和 `build-omni.sh`，只改 `sglang_omni_mlx/` 里 app 不带的部分时照样命中缓存（11-20 的一次 beta 打包约 6 分钟）。版本号是 mygo.json 的版本把补丁号加一，再加 `-beta.YYYYMMDD.N`（UTC 日期，N 是 voxt-beta.yaml 的运行序号，区分同一天的几次）：发完 2.0.3 后的 beta 是 `2.0.4-beta.…`，比 2.0.3 新、比 2.0.4 旧，app 的“Beta 更新”才会提供它（#3850）。MyGo 只用 CHANGELOG 里版本号完全对上的一节给更新包签名，beta 的版本号只在 CI 里才有，所以工作流先用 `scripts/release-appcast.sh beta-changelog` 在 CI 的工作区里给它加一节（内容取 Unreleased，没有就写一句“从 main 的某个提交构建”），仓库里的 CHANGELOG 不变。签名、公证和 `release-verify.sh developer-id` 都和 nightly 一样，dmg 和它的 `.sha256` 是运行的 artifact `Voxt-X.Y.Z-beta.YYYYMMDD.N-arm64`，保留 14 天。main 上的 beta 还发成 GitHub 的 prerelease `voxt-vX.Y.Z-beta.YYYYMMDD.N`（附 dmg 和 `.sha256`，说明是 CHANGELOG 的 Unreleased 一节，不设为 Latest），只留最新的 5 个，更早的连同 tag 一起删掉；Voxt Release 随后调用 Voxt Appcast 的 Voxt 2 job 发布签名清单，打开“Beta 更新”的 app 在应用内下载并安装，不用登录 GitHub。这个 tag 由工作流的 token 创建，不会触发正式版的构建；正式版检查“比所有 voxt-v tag 新”时只看 X.Y.Z 形式的 tag。合入的改动在 PR 里已经跑过 Voxt CI，beta 不再跑测试；新的合入会取消还没构建完的上一个 beta。改了 voxt-beta.yaml 的 PR 也跑它，构建进不了环境，做的是 ad hoc 构建。从别的分支手动运行（Actions → Voxt Beta → Run workflow，选那个分支）时和 main 上一样签名、公证，版本号用那个分支 mygo.json 的版本（环境要放行那个分支，见上）。

和正式版、nightly 不同（它们每次从头编），beta 用 GitHub Actions 的缓存复用 Omni 运行时，再交给 `release.sh --runtimes`：缓存的是 `build-omni.sh --out` 编出来的成品，缓存键是 `sglang_omni_mlx/native/`、`build-omni.sh` 和 runner 上 Xcode 版本的哈希。成品和 app 的版本号、签名身份无关（它自己是 ad hoc 签名，mygo build 给 app 里的那份重新签名），源码没变就直接用，变了就从头编。

main 的缓存只有 main 上的运行能写，PR 的运行只能读它、自己存的只在那个 PR 里用，所以签名构建用到的缓存出自 main，或者（从别的分支手动运行时）出自那个分支自己的运行。要让 beta 从头编，在仓库 Actions 页面的 Caches 里删掉 `voxt-omni-` 开头的缓存。

```bash
gh run list --repo sgl-project/sglang-omni --workflow voxt-beta.yaml --status success --limit 1
gh run download RUN_ID --repo sgl-project/sglang-omni
```

## 0. 两个通道

**Voxt 2 有独立的 MyGo 更新通道**：Voxt Release 工作流在构建 tag 正式版和 beta 时把 `updates`（公钥、`url`、`prereleases`）写进 `release/mygo.release.json`，用 `MYGO_UPDATER_PRIVATE_KEY` 签 tar.gz 和 delta，把它们和 `update-darwin-arm64.json` 附到 GitHub Release。清单里当前版本的文件地址改成这个 Release 的下载地址；`previous` 里旧版本的地址不变。更新源就是这些 GitHub Release，不经过更新服务，发版后不用再推清单：app 里的 MyGo 更新器通过 GitHub API 找到版本最高的 `voxt-v` Release，读它的清单，再下载、校验、安装并重新启动（MyGo 补丁 0021 加了 beta 通道）。没有更新源的构建仍走 `updates_github.go` 的 GitHub 检查回退，开发构建没有更新器。

| | 正式版 | beta 版 |
|---|---|---|
| 版本号 | `2.1.0` | `2.1.0-beta.1`（版本号里有 `-`） |
| 更新源 | `https://github.com/sgl-project/sglang-omni/releases/download/voxt-v{version}/update-darwin-arm64.json`：版本最高的正式版 Release | 同一地址的 `voxt-v{version}/beta/update-darwin-arm64.json`：正式版和 prerelease 中版本最高的那个 |
| 清单里文件的地址 | 这个版本的 GitHub Release | 这个版本的 GitHub Release |
| 谁会收到 | 所有人 | 只有打开了 设置 → 诊断与关于 → **Beta 更新** 的人 |

- **Beta 更新开关**：打开时检查更新读 beta 通道的清单（MyGo 取 beta 和正式版中较新的那个），比当前版本新就提示；读不到时退回正式版的清单。关闭时只读正式版的清单。
- **默认值**：用户没动过开关时，当前运行的是 beta 就默认打开，是正式版就默认关闭。用户拨过一次就以用户为准。
- **取版本最高的，不看发布时间**：两个通道都在 Release 列表的第一页（100 个）里取版本号最高的那个。给旧版本线补发一个修复（例如 2.2.0 之后发 2.1.3）不会把 2.2.0 藏起来，2.1.x 的用户仍然更新到 2.2.0。
- **检查更新会调 GitHub API**：每次一到两个请求（beta 读不到时退回正式版），未登录的上限是每个 IP 每小时 60 次，每天的后台检查和手动检查都远低于它。
- **不降级**：只会更新到比当前更新的版本。beta 用户关掉开关后，要等到比当前 beta 新的正式版才会更新。
- **还没有正式版时**，正式版通道的清单是 404，关着开关检查更新显示“已是最新”，不报错（`mygo.ErrNotPublished`）。

**2.1.2 及更早的 2.x** 写死的更新源是 `https://voxt.actnow.dev/updates/voxt2/...`，那个服务没有这两个清单（404），所以它们的检查更新一直显示“已是最新”。这些用户要手动下载一次换了更新源的版本，之后的更新走 GitHub。

**验证应用内更新**：

- 每次发布自动跑：`scripts/release-appcast.sh feed-check <stable|beta> <版本> sgl-project/sglang-omni`（beta 在 Voxt Release 里发完 prerelease 后跑，正式版由 Voxt Update Feed Check 跑）。也可以在本地对任何已发布的版本跑。
- 真的装一次：[scripts/mac-update-feed-e2e.sh](../scripts/mac-update-feed-e2e.sh) 构建一个比所有发布都旧的 2.0.0（发布用的公钥和 GitHub 更新源，自己的 bundle ID，不开窗口，不需要任何 secret），让它的更新器从真实的 GitHub Release 检查、下载、验签、安装，正式版通道和 beta 通道各一次，然后确认磁盘上的 app 是该通道应得的版本、代码签名有效。Voxt Update Feed Check 在每次发布后也跑它，也可以手动运行这个工作流。
- 发布前：`scripts/release-verify.sh` 在每个签名构建（正式版和 beta）上传之前检查 app 的二进制里就是发布的两个更新地址和公钥，不是就失败。更新地址或公钥不对的版本发出去以后再也收不到更新（2.1.1、2.1.2 就是这样），所以这一条挡在发布之前。
- 每次发 beta 自动跑：Voxt Release 发完 prerelease 后，下载上一个 beta 自己的安装包，让它（不开窗口，`--update-check`，beta 构建带 `-tags updatecheck`，正式版不带）检查更新、下载、验签、安装刚发的这个 beta（`scripts/mac-update-feed-e2e.sh --from <上一个 beta 的 tag>`）。失败时这一步变红并打印更新器的报告：检查到了什么、错在哪一步。上一个 beta 没有这个入口或更新源不同时跳过，所以第一个带 GitHub 更新源的 beta 不测，从第二个起测。更新器不带 token 读 GitHub API 的 release 列表，GitHub 会把这种回答缓存最多 60 秒，所以脚本等这个 beta 发布满 75 秒才让旧版检查，否则旧版可能拿到发布前的列表、以为已是最新（12-01 运行 46547307736）；脚本自己读列表时带 `GH_TOKEN`，避开 runner 共享 IP 上未登录 60 次/小时的限流（curl 返回 403、exit 56）。
- 真机上，用相邻的两个 beta 测，不用等正式版。每次合入 main 都会发一个 beta，所以两次合入就够：
  1. 从 GitHub 的 prerelease 下载并安装较早的 beta（A），打开一次。
  2. 等下一次合入发出 beta（B）；Voxt Release 里的 feed-check 通过说明更新源已经给出 B。
  3. 在 A 里点 Voxt → 检查更新…：应当显示 B 的版本号和更新说明。点安装，下载并装好后窗口显示“可以重启”，点“立即重启”（不点的话侧边栏有“已安装更新 / 重启 Voxt”的卡片）；重启后“关于”里是 B。
  4. 自动检查：再装回 A，不点检查更新，启动 1 分钟后侧边栏应出现新版本的卡片（上次检查超过一天时）。
  正式版发布前，A → B 这一步必须在真机上通过一次。

## 1. 一次性准备

都在发布用的 Mac（mac-air）上做。下面的命令都不含秘密值：要输入的地方由命令提示，或者从文件读。

### 1.1 Developer ID 证书

签名用 **Developer ID Application: wei guan (779M533DL5)**：york@actnow.dev 的个人账号，家族其他 app（Auralink 等）也用它（用户 10-19 决定，推翻了家族规范 §17 Q1 原来给 VoxtNew 定的 RY2TQTYSKQ / Xiaofeng Cao，§9）。mac-air 上 779M533DL5 只有**一张**有效证书，`security find-identity -v -p codesigning` 却列出 4 次：它同时在登录钥匙串和 `~/.cache/herenow-signing/herenow-signing.keychain-db` 里（10-19 查过）：

| SHA-1 | 生效 | 到期 |
|---|---|---|
| `EBCFF160A0270A61E62504F924CC65A4FF309AFB` | 2026-10-16 03:01:32 GMT | 2027-02-01 22:12:15 GMT |

它由 Developer ID Certification Authority（旧的 G1 中间证书）签发。codesign 遇到同名的不同证书会报 “ambiguous”，所以**按 SHA-1 签**，用 [scripts/release-identity.sh](../scripts/release-identity.sh) 选：它只看 `find-identity -v` 列出的（没过期、没吊销、有私钥），同一张证书出现几次只算一次；同一个 Team 有几张时取**最新**的（生效时间最晚，再比到期时间，再比 SHA-1），和钥匙串的顺序无关，现在是 `EBCFF160…`。以后证书续期了，脚本自动选新的。

```sh
scripts/release-identity.sh 779M533DL5          # 打印 <SHA-1><Tab>Developer ID Application: wei guan (779M533DL5)，几张时候选和日期在 stderr
export VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)"
```

**这张证书 2027-02-01 到期**（G1 中间证书的到期日）。带时间戳签的版本到期后照样能装、能运行、能更新；到期前要在 developer.apple.com 用 779M533DL5 再申请一张（G2 中间证书），导入钥匙串，`release-identity.sh` 会选它。家族其他 app 用的是同一张，续期一次大家都用新的。同一个 Team 换证书，TCC 授权保留（§4）。

**还没用它签过 VoxtNew**（10-19）：同一张证书在 herenow-signing 钥匙串里的那一份排在搜索列表前面，ssh 里是锁着的。如果图形会话里 codesign 因此报 “ambiguous”、弹出解锁那个钥匙串的窗口或 `errSecInternalComponent`，`release.sh` 一开始的试签就会停下；那时按下面 “用不了时” 的办法在终端里跑，或者问用户 herenow-signing 钥匙串怎么处理（不要自己改钥匙串的搜索列表，别的项目在用）。

**ssh 里怎么签**：ssh 会话里登录钥匙串是锁着的，codesign 报 `errSecInternalComponent`（`release.sh` 一开始先试签一个文件，签不了就停下，不会白编 3 分钟）。不需要密码的办法：[scripts/mac-gui.sh](../scripts/mac-gui.sh) 把命令当成一次性的 LaunchAgent 放进**登录在屏幕上的那个用户的图形会话**（`launchctl bootstrap gui/<uid>`）里跑，那里钥匙串是解锁的，codesign 不弹窗（10-17 在 mac-air 上用当时 RY2TQTYSKQ 的两张证书都签成功，带 Apple 的时间戳）。输出实时传回 ssh，退出码照传，Ctrl-C 会停掉它；环境变量（签名身份、更新私钥的路径、`ACTNOW_INGEST_TOKEN` 等，脚本头部列着）经一个 0700 临时目录里的文件交给它，任务一开始就删掉。条件是 mac-air 上这个用户登录着（锁屏也可以）。

```sh
scripts/mac.sh 'scripts/mac-gui.sh scripts/release.sh --runtimes $HOME/voxtnew-runtime'
```

用不了时（没有人登录、换了机器）有两个办法：
- 在 Mac 的“终端”里运行 `scripts/release.sh`；第一次使用时系统可能会问是否允许 codesign 使用这把私钥，选“始终允许”。
- 或者一次性地在 ssh 里解锁钥匙串，并允许 codesign 不弹窗使用私钥（两条都会提示输入**登录密码**，由用户自己输入）：
  ```sh
  security unlock-keychain ~/Library/Keychains/login.keychain-db
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s -t private ~/Library/Keychains/login.keychain-db
  ```
  之后 ssh 里直接跑 `scripts/release.sh`，直到钥匙串再次锁上（睡眠、超时）。

### 1.2 公证凭据（notarytool）

公证用 Apple ID **york@actnow.dev**、Team **779M533DL5** 和一个 **App 专用密码**（用户 10-19 决定，和 Auralink 一样；york@actnow.dev 就是 779M533DL5 这个个人账号本身，签名证书也是它的），存进登录钥匙串的 notarytool 配置 `voxtnew-notary`。**mac-air 上还没有**任何 notarytool 配置（10-17 查过：`voxtnew-notary`、`auralink-notary`、`notary`、`AC_PASSWORD` 都没有；10-19 登录钥匙串里仍没有 notarytool 的条目）。

york@actnow.dev 要开启双重认证（App 专用密码需要）。也可以改用 779M533DL5 的 App Store Connect API key（`store-credentials --key … --key-id … --issuer …`）。Auralink 的配置 `auralink-notary` 是同一个 Apple ID 和 Team，但 VoxtNew 用自己的配置名（可以用同一个 App 专用密码，也可以单独生成一个）。

1. 打开 [account.apple.com](https://account.apple.com)，用 york@actnow.dev 登录 → **登录与安全** → **App 专用密码** → 生成，名称写 `VoxtNew notarization`；复制显示的密码（只显示一次），存进密码管理器。
2. 在 Mac 的终端里存成配置（不加 `--password`，notarytool 会提示输入，密码不进 shell 历史）：
   ```sh
   xcrun notarytool store-credentials voxtnew-notary --apple-id york@actnow.dev --team-id 779M533DL5
   ```
   成功会显示 “Validating your credentials… Success”。检查（不提交任何东西）：`xcrun notarytool history --keychain-profile voxtnew-notary`（ssh 里经 `scripts/mac-gui.sh`）。
3. 以后改了 Apple ID 的密码，App 专用密码全部失效，重新生成，再执行一次第 2 步。

### 1.3 更新签名密钥

Voxt 2 有**自己的**一对密钥（用 `go tool mygo keygen` 生成，取代了 10-17 给 VoxtNew 生成的那一对；2.1.1 之前没有 Voxt 2 构建用过旧的那对）：

- 公钥 `PPX1glcG71+Xyk/V2veU1p0QeyX1RKRFPeAG2++lUEE=`，Voxt Release 工作流写进构建时的 `updates.publicKey`；旧的 actnow.dev 发布流程仍用 VoxtNew 原来的那对密钥，和这里无关。
- 私钥在发布用的 Mac 上：`~/.config/voxtnew-release/update-keys/mygo-update.key`（600，目录 700；同目录的 `mygo-update.pub` 是公钥），GitHub 正式版和 beta 构建用 `voxt-release` 环境里的同一把 `MYGO_UPDATER_PRIVATE_KEY`，**不进仓库**、不进日志。

`release.sh` 有身份签名时自己找私钥：环境变量 `MYGO_UPDATER_PRIVATE_KEY`（密钥本身），否则 `VOXTNEW_UPDATE_KEY` 指的文件（默认就是上面那个路径），交给 MyGo 的是文件路径（`updates.privateKey`），密钥不进命令行和环境。开始前它核对私钥和 `release/mygo.release.json` 的公钥是一对，不是就停下。

**要做（用户）**：把 `mygo-update.key` 的内容存进密码管理器（例如 `cat` 后复制，别贴进聊天或日志）。已安装的 VoxtNew 只接受这把私钥签的更新，丢了就再也收不到自动更新（§7）。

### 1.4 官网的 ingest token

`ACTNOW_INGEST_TOKEN`：官网给 VoxtNew 的发布 token，只能操作 voxtnew 的版本，只在 `--publish` 时用。它的值是 `~/.config/actnow/ingest-tokens.env` 里 `RELEASE_INGEST_TOKEN_VOXTNEW` 那一行；这个文件在**开发用的 Linux 机器**上，mac-air 上没有。不写进仓库、命令行或日志：

- 从 Linux 发布时，[scripts/mac.sh](../scripts/mac.sh) 把本地环境里的 `ACTNOW_INGEST_TOKEN` 经 ssh 的标准输入交给远端命令（不出现在 Mac 的 `ps` 里），`mac-gui.sh` 再经 0700 的临时文件交给图形会话里的 `release.sh`：
  ```sh
  ACTNOW_INGEST_TOKEN="$(sed -n 's/^RELEASE_INGEST_TOKEN_VOXTNEW=//p' ~/.config/actnow/ingest-tokens.env)" \
    scripts/mac.sh 'scripts/mac-gui.sh scripts/release.sh --notarize voxtnew-notary --publish'
  ```
- 在 Mac 的终端里发布时，自己 `export ACTNOW_INGEST_TOKEN=…`（从密码管理器粘贴，命令前加空格不进历史）。

### 1.5 第一次试跑

先做一个不公证、不发布的签名构建，确认签名和检查都通过（用 `--runtimes ~/voxtnew-runtime` 约 2 分钟，编运行时约 10 分钟）。在 Linux 上：

```sh
MAC_DIR=code/VoxtNew-rel scripts/mac.sh 'export VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)" https_proxy=http://127.0.0.1:7897;
  scripts/mac-gui.sh scripts/release.sh --runtimes $HOME/voxtnew-runtime'
```

（mac-air 上要 `https_proxy`：MyGo 读官网上已发布的清单来做增量，actnow-publish.sh 上传也要连官网；不设时增量那一步会超时，只打印警告。）

`release-verify.sh` 这时的模式是 `signed`：每段代码（app、辅助进程、qwen3_asr_server、每个 dylib、libmygo-sqlite3）都要通过 `codesign --verify --strict`，带 hardened runtime、时间戳和同一个 Team（779M533DL5）；Omni 服务要能从 app 里启动（hardened runtime 的库验证要求同一个 Team 签名的库），app 里不能再有 voxtnew-llm。Gatekeeper 这时会拒绝（“Unnotarized Developer ID”），脚本只把结论打印出来。最后 `actnow-publish.sh --dry-run` 检查更新文件、清单地址和更新说明。再加上 `--notarize voxtnew-notary` 跑一次，模式变成 `developer-id`，Gatekeeper 必须接受（`source=Notarized Developer ID`），app 和 dmg 都要 staple。

## 2. 发一个版本

### 2.1 步骤（beta 和正式版一样）

1. **改版本号**，两处要一致（`release.sh`、`build-helper.sh` 都会检查）。beta 用 `2.x.y-beta.n`，正式版用 `2.x.y`（2.0.0 是第一个公开版本，接在 Swift 版 Voxt 1.16.3 之后；0.1.0-beta.1 只给内部测试的人发过）：
   ```sh
   v=2.0.1-beta.1        # 或 2.0.1
   jq --arg v "$v" '.version = $v' mygo.json > mygo.json.tmp && mv mygo.json.tmp mygo.json
   /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString $v" helper/Support/Info.plist   # macOS
   ```
   app 的 `CFBundleShortVersionString` 是完整版本号（更新比较用它）；`CFBundleVersion` 由 MyGo 写成数字部分（`2.0.1-beta.1` 写成 `2.0.1`，补丁 0007），`release.sh` 的构建再改成 Voxt 1.x 的构建号（见 [Voxt 1.x 的应用内更新和 Homebrew](#voxt-1x-的应用内更新和-homebrew)）。
2. **写 CHANGELOG.md**：把最上面的 `## [Unreleased]` 改成 `## [2.0.1] - 2026-11-20`（版本号和 mygo.json 完全一样），英文在前（`### Added`、`### Fixed`…），然后是 `### 中文`，下面用 `####` 小标题（`#### 新增`、`#### 修复`…）。更新窗口显示整节；官网用同一节：发布脚本从第一个含汉字的 `###` 标题（`### 中文`，这个标题本身去掉）分成 `notes`（英文）和 `notesZh`，后台还要求清单里的 notes（整节）包含英文部分。`--publish` 时没有这一节就失败。
3. 提交、推到 main，等 CI（[voxtnew-ci.yaml](../../.github/workflows/voxtnew-ci.yaml)）通过。正式版打 tag 之前做三件事，beta 不用：
   - 跑 `scripts/release-preflight.sh 2.0.1`（只读，不构建、不签名、不上传、不打 tag）：检查两处版本号、CHANGELOG 里这个版本的一节有英文和中文、六个页面的下载链接一致、有正式 tag 且不指向即将发布的版本，列出上一个正式版以来 CHANGELOG 没提到的 `[Voxt]` PR，并报 Developer ID 证书的到期日。有 `FAIL` 的行就先改掉。
   - 在 Mac 上跑一遍回归 `scripts/mac-regress.sh`（[manual-test.md](manual-test.md) §10）和 `scripts/mac-e2e.sh`。
   - 列出不在每个 PR 上自动检查的行为：`awk -F'\t' 'NR>1 && ($2!="L" || $4!="none")' testdata/behaviours.tsv`。按每行的 check（脚本、测试或 manual-test.md 的步骤）在 Mac 上过一遍，gap 一列写的是还要用手看的部分。
   - 把 preflight 的输出、两个脚本结尾的结果表和上面这张表的结果贴进发版 PR。
4. 从 Linux 同步到发布用的 checkout 并构建（§1.1 的 `mac-gui.sh`；更新私钥 `release.sh` 自己从 `~/.config/voxtnew-release/` 读，§1.3）：
   ```sh
   # 先不发布：构建、公证、检查、actnow-publish.sh --dry-run
   MAC_DIR=code/VoxtNew-rel scripts/mac.sh 'export VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)" https_proxy=http://127.0.0.1:7897;
     scripts/mac-gui.sh scripts/release.sh --notarize voxtnew-notary'
   # 发布（会重新构建；或者见下面“只发布”）：token 经 ssh 的标准输入过去（§1.4）
   ACTNOW_INGEST_TOKEN="$(sed -n 's/^RELEASE_INGEST_TOKEN_VOXTNEW=//p' ~/.config/actnow/ingest-tokens.env)" \
     MAC_DIR=code/VoxtNew-rel scripts/mac.sh 'export VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)" https_proxy=http://127.0.0.1:7897;
     scripts/mac-gui.sh scripts/release.sh --notarize voxtnew-notary --publish'
   ```
   在 Mac 的终端里也可以直接跑 `scripts/release.sh …`（`ACTNOW_INGEST_TOKEN` 自己 export）。构建时**不加 `-upload`**：文件都经 `actnow-publish.sh` 交给官网后台，它校验后写进 R2，最后才写公开清单。频道由版本号决定：带 `-` 的是 beta，清单和更新包的地址在 `…/updates/voxtnew/beta/` 下（MyGo 的 `updates.prereleases`：`updates.url` 保持 `…/updates/voxtnew`，beta 版本自动放进它的 `beta/`；后台会检查）。公证通常几分钟。增量来自官网两个通道上已发布的版本（§5.2）；第一个版本没有增量。
5. 打 tag 记下发布的提交：`git tag -a "voxtnew-v$v" -m "VoxtNew $v" && git push origin "voxtnew-v$v"`（加前缀，不和 sglang-omni 自己的 tag 混在一起；`voxt-v` tag 会触发 GitHub 上的正式版构建，见“从 tag 发布”）。
6. 检查：
   ```sh
   curl -s https://actnow.dev/updates/voxtnew/beta/update-darwin-arm64.json | jq '{version, deltas: [.deltas[]?.from]}'
   curl -s https://actnow.dev/updates/voxtnew/update-darwin-arm64.json | jq .version    # 正式版
   ```
   从官网下载页装一遍 dmg：`spctl -a -vv /Applications/VoxtNew.app` 应显示 `accepted` 和 `source=Notarized Developer ID`。给用户装在 mac-air 上时，第一次从 RY2TQTYSKQ 签的版本换过来要先 reset 授权（§4.1）。

**只发布**（构建已经做好、检查过，在同一个 checkout 里；不需要钥匙串，ssh 里直接跑）：
```sh
ACTNOW_INGEST_TOKEN="$(sed -n 's/^RELEASE_INGEST_TOKEN_VOXTNEW=//p' ~/.config/actnow/ingest-tokens.env)" \
  MAC_DIR=code/VoxtNew-rel scripts/mac.sh 'export https_proxy=http://127.0.0.1:7897;
  bash scripts/actnow-publish.sh --app voxtnew --dir build/darwin-arm64 --changelog CHANGELOG.md --min-macos 15.0'
```
（`MAC_DIR` 的同步不碰 `build/`。）

**发布失败**：脚本打印官网的错误（不含 token）并中止这次会话。常见的：

| 官网回复 | 意思 | 处理 |
|---|---|---|
| 401 / 403 | token 缺失、不对，或是别的 app 的 | 换 `ACTNOW_INGEST_TOKEN` |
| 404 / 422 未知 app | 官网不认识 voxtnew | 问 ActNow 项目（产品和 token 10-16 已经有了） |
| 409 `version_exists` | 这个版本号已经有了 | 发一个新版本号 |
| 422 `version_not_newer` | 不比这个通道发布过的版本高 | 改版本号 |
| 422 `invalid_artifacts` / `verification_failed` | 文件名、大小、sha256、清单地址、签名或 notes 不对（`details.errors` 逐条列出） | 看是哪一条；清单地址不对多半是没走 `release-config.sh` |

### 2.2 不签名的发布式构建（测试用）

不设 `VOXTNEW_SIGN_IDENTITY` 时，`release.sh` 做一个 ad hoc 签名、**没有更新源**的构建，其他步骤一样（运行时都在里面、检查通过）。用来在发版前确认打包没问题，也是 mac-air 上回归用的构建：

```sh
MAC_DIR=code/VoxtNew-rel scripts/mac.sh 'export PATH=/opt/homebrew/bin:$PATH; scripts/release.sh --runtimes $HOME/voxtnew-runtime'
```

签名这一路不用证书也能测：[scripts/mac-sign-e2e.sh](../scripts/mac-sign-e2e.sh) 在一个临时钥匙串里造一个自签的代码签名身份，用它跑 `release.sh`（`release-verify.sh signed`：每段代码都带 hardened runtime、时间戳），结束时删掉钥匙串、恢复钥匙串搜索列表。自签证书没有 Team ID，库验证不让运行时加载它们的库，所以“从 app 里启动”这两项只报告、不算失败：

```sh
MAC_DIR=code/VoxtNew-sign scripts/mac.sh scripts/mac-sign-e2e.sh
```

（2.1 之后的版本不再带 voxtnew-llm 和 llama.framework：本地语言模型退役后它们被移除。之前的 ad hoc 构建里它们不带 hardened runtime，因为库验证要求库和进程是同一个 Team 签的。）

### 2.3 发布脚本（actnow-publish.sh）

`scripts/actnow-publish.sh` 是官网脚本 `https://actnow.dev/actnow-publish.sh` 的**原样副本**，不在发布时下载最新的：发布用的代码在仓库里、经过审阅，而且 mac-air 连官网要走代理。10-17 对过一次：官网的版本只在注释里多了 `voxtnew`（`--app` 的取值），已同步。官网改了脚本时同步：

```sh
curl -fsSL https://actnow.dev/actnow-publish.sh -o scripts/actnow-publish.sh
git diff scripts/actnow-publish.sh        # 看改了什么，再提交
```

### 2.4 以后在 GitHub Actions 上发布（自托管的 Mac runner）

（这是之前的草稿。2.0.0 起的正式版已经在 GitHub Actions 上构建，见“从 tag 发布”：GitHub 托管的 macos-26 runner、`voxt-release` 环境、`voxt-v*` tag、Team RY2TQTYSKQ。）

现在不用（§9）。以后在仓库的自托管 Apple 芯片 runner 上发布时，照 `release.sh` 写一个根目录的工作流（例如 `.github/workflows/voxtnew-release.yaml`，tag `voxtnew-v*` 触发）。Secret 只有这几个，**不要**在 sglang-omni 的 fork 上 `gh secret set`，等用户决定用哪个仓库：

| Secret | 内容 |
|---|---|
| `ACTNOW_INGEST_TOKEN` | `RELEASE_INGEST_TOKEN_VOXTNEW` 的值（§1.4） |
| `MYGO_UPDATER_PRIVATE_KEY` | `mygo-update.key` 的内容（§1.3） |
| `APPLE_TEAM_ID` | `779M533DL5` |
| Developer ID 证书 | 779M533DL5 的 .p12 和它的密码（Auralink 的 CI 也用这个 Team 的）：自托管 runner 上也可以直接用机器的钥匙串 |
| 公证凭据 | york@actnow.dev 的 App 专用密码（或 779M533DL5 的 App Store Connect API key） |

```yaml
      - name: Build, sign, notarize, check (no -upload)
        working-directory: VoxtNew
        env:
          MYGO_UPDATER_PRIVATE_KEY: ${{ secrets.MYGO_UPDATER_PRIVATE_KEY }}
        run: |
          export VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)"
          scripts/release.sh --runtimes "$HOME/voxtnew-runtime" --notarize voxtnew-notary
      - name: Publish to actnow.dev
        if: github.event_name == 'push'          # a voxtnew-v* tag
        working-directory: VoxtNew
        env:
          ACTNOW_INGEST_TOKEN: ${{ secrets.ACTNOW_INGEST_TOKEN }}
        run: |
          bash scripts/actnow-publish.sh --app voxtnew --dir build/darwin-arm64 \
            --changelog CHANGELOG.md --min-macos 15.0
```

runner 以图形会话里的用户运行（LaunchAgent），钥匙串就是解锁的；以 LaunchDaemon 运行时要先 `security unlock-keychain`。

## 3. 签名细节

- **谁签什么**：`build-helper.sh` 用 `VOXTNEW_SIGN_IDENTITY`（没有就 ad hoc）签它的产物，供 app 外单独使用；`build-omni.sh` 总是 ad hoc。打包时 `mygo build` 用真实身份把 `Contents/Resources` 里**每个** Mach-O 文件和 framework 重新签一遍（由内向外，hardened runtime + 时间戳；`codesign --deep` 碰不到 Resources，所以 MyGo 自己遍历：补丁之外的 `signNestedCode`），再签整个 app。`macos.helperEntitlements` 给辅助进程指定 entitlement，其余代码保留签名时的 entitlement（都没有）。
- **ad hoc** 时 MyGo 只给没有有效签名的代码补签，已有签名的保持原样，指定了 entitlement 的（辅助进程）重签。
- **app 里不再有 voxtnew-llm**：`helperEntitlements` 只有辅助进程；以前的 checkout 在 `resources/darwin-arm64/llm` 留下的 voxtnew-llm 会被 mygo 打进 app，所以 `release.sh` 打包前删掉它，`release-verify.sh` 也检查 app 里没有 `llm/`。
- **不开沙箱**：app 要启动子进程（辅助进程、qwen3_asr_server）。
- **公证**由 MyGo 做：`macos.notarize = {keychainProfile}`（`release-config.sh --notary-profile`）时，`mygo build` 把签好的 dmg 交给 `notarytool submit --wait`，通过后 staple dmg 和 app（更新包里的 app 是 staple 过的）。被拒时看 `xcrun notarytool log <id> --keychain-profile voxtnew-notary`。

## 4. 从 ad-hoc 换到 Developer ID：授权（TCC）

macOS 按 bundle ID + 代码签名的要求记住麦克风和辅助功能授权。ad-hoc 签名的要求就是那次构建的哈希，Developer ID 的是“Apple 签发、Team ID 为 779M533DL5、标识为 dev.hehehai.voxtnew”。所以：

- **第一次从自己编的 ad-hoc 版本换到发布版**，旧授权对不上：麦克风变成“拒绝且不再弹窗”，辅助功能开关看着开着但不起作用。换之前执行一次，再打开发布版重新授权：
  ```sh
  tccutil reset Microphone dev.hehehai.voxtnew
  tccutil reset Accessibility dev.hehehai.voxtnew
  ```
- **之后的更新**（同一个 Team ID、同一个 bundle ID）授权保留，beta 和正式版之间也一样。`identifier` 发布后就不能再改。
- 开发时用 Apple Development 证书签名的构建，与发布版之间切换也要 reset 一次。
- **换 Team 也要 reset 一次**：10-19 起从 RY2TQTYSKQ 换成 779M533DL5（§1.1）。用户在 mac-air 上装着的版本（37a3063d，10-17 23:12 装的）是 RY2TQTYSKQ 签的，装上第一个 779M533DL5 签的版本后，麦克风和辅助功能的授权都对不上。还没有发布过版本（0.1.0-beta.1 没发出去），第一个公开版本就是 779M533DL5 签的，别的用户不受影响。
- 下载好的模型（`$HUB`，默认 `~/Library/Application Support/SGLang Omni/models`）不受签名影响，换版本、更新都保留。2.0.0 的模型在 `~/Library/Application Support/ActNow/models/hub`，新版本第一次启动时硬链接过来。

### 4.1 给用户装新构建（mac-air，换 Team 那一次）

1. 退出 VoxtNew（菜单栏 → 退出），确认 `pgrep -fl /Applications/VoxtNew.app/` 没有输出。
2. 只在第一次装 779M533DL5 签的构建时：
   ```sh
   tccutil reset Microphone dev.hehehai.voxtnew
   tccutil reset Accessibility dev.hehehai.voxtnew
   ```
3. 换掉 `/Applications/VoxtNew.app`（只留一份这个 bundle ID 的 app），打开它，按提示重新允许麦克风，在 系统设置 → 隐私与安全性 → 辅助功能 里重新打开 VoxtNew：用户要动手授权一次。
4. 检查：`codesign -dvv /Applications/VoxtNew.app 2>&1 | grep -E 'Authority=Developer|TeamIdentifier'` 显示 wei guan (779M533DL5)；录一段、粘贴一次。

之后同一个 Team 的构建和更新都保留授权，不用再做第 2 步。

## 5. 更新怎么工作

### 5.1 检查和安装，以及“装好但还没重启”

- 插件每天在后台检查一次官网的更新源（启动后 10 秒起），有新版本时弹出更新窗口（不抢正在打字的 App 的焦点），显示更新说明，提供 **安装更新 / 稍后提醒 / 跳过这个版本**。窗口语言跟随 VoxtNew 的界面语言。
- 手动入口：应用菜单、菜单栏图标的菜单、⌘K、设置 → 诊断与关于 → 更新。
- 安装时先下载增量，校验签名，用已安装的 app 拼出新版本、逐个文件核对 SHA-256；任何一步不对就改下载完整包。app 里有约 260 MB 的运行时，增量只含变了的文件：只改 Go 代码的版本，增量只有几 MB。
- 装好后插件提示重启（`App.Relaunch`：先走 VoxtNew 的退出流程，停掉辅助进程和模型进程，再启动新版本）。
- **“自动安装更新”默认关**。开着时后台装好的更新不会自动重启；supervisor 发现磁盘上的版本变了，就不再启动磁盘上的新辅助进程（`helper.FailUpdated`），侧边栏出现“已安装更新 / 重启 VoxtNew 以完成更新”。

### 5.2 增量在两个通道之间

补丁 0006 的 `updates.prereleases`（[release/mygo.release.json](../release/mygo.release.json) 里打开）让构建同时读**两个通道的清单**：先放两个通道各自的版本，再按版本号从高到低放它们清单里列的旧版本，去重、只取比当前低的，最多 3 个。增量文件和这个版本的更新包放在同一个目录，清单里是完整的 URL，所以正式版的清单复制到 beta 通道以后照样指向 `voxtnew/` 下的文件。两个通道最新版本的用户总能拿到增量；更旧的、或者改过 app 的，下完整包。

## 6. 不用证书测试更新

两个脚本在 Mac 上用一把**测试**密钥和 ad-hoc 签名把整条更新链跑一遍：按发布配置构建（`url` 换成测试的），每个构建先用 `actnow-publish.sh --dry-run` 检查，再由 [scripts/update-server](../scripts/update-server/main.go) `-publish` 像官网后台那样摆进一个代表 R2 桶的目录，`-site` 在本机回环地址上用 HTTPS 模拟 actnow.dev 的 `/updates/voxtnew[/beta]/`。不开窗口、不抢焦点、不启动辅助进程、不碰钥匙串；构建里不带模型运行时（更新器不关心 bundle 里是什么）。

```sh
MAC_DIR=code/VoxtNew-upd scripts/mac.sh scripts/mac-update-e2e.sh   # 增量、完整包、增量失败后改完整包、已最新
MAC_DIR=code/VoxtNew-upd scripts/mac.sh scripts/mac-beta-e2e.sh     # 两个通道：0.1.0-beta.1 … 0.1.1，Beta 更新开 / 关 / 默认
```

## 7. 回滚、密钥和证书出问题时

- **发布后发现问题**：在官网面板下架这个版本，或者对上一个版本 Roll back。已经装了新版本的不会降级；修好后发一个**更高**的版本。急需回退的人可以从官网下载旧版本的 dmg 覆盖安装（同一 Developer ID，授权和模型都保留）。
- **更新私钥丢失**：已安装的 VoxtNew 再也收不到自动更新，只能换公钥发新版本，请所有用户手动安装一次。（密钥是 VoxtNew 自己的，Auralink 不受影响。）
- **更新私钥泄漏**：立即用旧私钥签发只换了公钥的新版本，官网面板里 voxtnew 的公钥也要换。
- **ingest token 泄漏**：请官网换掉 VoxtNew 的 token；文件仍要过后台的签名校验，推送不了恶意更新。
- **Developer ID 证书**：779M533DL5 现在的那张 2027-02-01 到期（§1.1），过期后带时间戳签的旧版本仍能运行；换新证书（同一 Team）后授权保留。换 Team 则授权全部失效（§4）。

## 8. 只能用真证书、真官网验证的

1. 公证通过；`release-verify.sh developer-id` 全部通过。如果公证因为 `Contents/Resources` 里的可执行文件被拒，看 `notarytool log`（MyGo 支持这种布局，预期能过）。
2. hardened runtime 下：Omni 服务从 app 里启动、加载模型、出结果（10-17 用旧 Team RY2TQTYSKQ 签的构建做过 `--smoke`，见实测记录；779M533DL5 签的还要再做一次；还要按 [manual-test.md](manual-test.md) 各点一遍）。MLX 只用 Metal，不需要 JIT 一类的 entitlement；万一某个运行时被系统拒绝，`log show --predicate 'subsystem == "com.apple.securityd"' --last 5m` 里能看到原因。
3. reset TCC 后授权麦克风和辅助功能，录音、粘贴、读浏览器网址都正常。
4. 第一次真实发布：后台校验通过、两个通道的清单对、dmg 能从下载页下载、更新日志显示中英文说明。
5. 发下一个版本后：“安装更新 → 重启”，授权和下载好的模型都还在；增量和完整包各走一次。

## 9. 为什么这样做

- **在 Mac 上用脚本发布，不用 GitHub Actions**：发布要编 Omni 运行时（CMake、固定版本的 MLX）和 voxtnew-llm（xcodebuild、Metal 着色器），GitHub 的 macOS runner 上每次要 15 分钟以上，还要把 Developer ID、公证凭据、更新私钥和官网 token 放进 sglang-omni 这个公开仓库的 Secret。发布用的 Mac 上这些都在钥匙串和 `~/.config` 里。CI（`voxtnew-ci.yaml`）只做 Linux 上的测试。以后要在 CI 里发布，见 §2.4。2.0.0 起改了：正式版由 GitHub Actions 从 `voxt-v` tag 构建（见“从 tag 发布”），Developer ID 和公证 key 用 Swift 版 Voxt 1.x 发版时就放在 `voxt-release` 环境里的那一套，没有更新私钥和官网 token。
- **`updates` 不写进仓库的 mygo.json**，只在签名的发布构建里由 [scripts/release-config.sh](../scripts/release-config.sh) 合并：任何带 `updates` 的 `go tool mygo build`（包括 mac-air 上各线程的测试构建）都会链接更新源，放在可写目录里就会每天去检查，发布后甚至会用正式版替换掉测试构建。
- **自己的更新密钥**：家族规范要求每个 app 一对（M4 时曾和 Auralink 共用）；密钥出事只影响 VoxtNew（§7）。
- **签名 Team 是 779M533DL5，和家族其他 app 一样**：用户 10-19 决定（之前按家族规范 §17 Q1 用 RY2TQTYSKQ / Xiaofeng Cao，不再用）。结果：VoxtNew 可以加入家族第三期的钥匙串访问组、App Group 和共享 engine（家族规范 §8.5、§11.3），这些都要求同一个 Team；第一、二期不受影响。代价只有一次：用户已装的 RY2TQTYSKQ 版本换过来时要重新授权（§4）。公证也简单了：york@actnow.dev 就是这个 Team 的账号，不用再加入别人的团队。2.0.0 起正式版改用 RY2TQTYSKQ（Swift 版 Voxt 1.x 的 Team，证书在 `voxt-release` 环境里），2026-11-06 定；以后再换 Team，用户要重新授权（§4）。
- **ssh 里经 `mac-gui.sh` 签名**：不需要密码、不改钥匙串的设置（分区列表），只借用已经登录的图形会话。
- **两个更新源，beta 取较新的**：官网的约定，和 Auralink 一样；打开 Beta 更新时 app 读 beta 清单，失败时退回正式版。beta 的地址不单独配置：`updates.url` 是正式版的，MyGo（补丁 0006 的 `prereleases`）按版本号把 beta 放进它的 `beta/`，所以 `release/mygo.release.json` 只有一个 url。
- **按 SHA-1 选签名身份**：codesign 遇到两张同名证书会报 “ambiguous”，按哈希签不会。

## Voxt 1.x 的应用内更新和 Homebrew

Swift 版 Voxt 1.x 用 Sparkle 2.10 更新：读 `https://voxt.actnow.dev/updates/stable/appcast.xml`，1.x 的 设置 → 关于 里打开 **Beta 更新**（Beta Updates）时读 `…/beta/appcast.xml`。[Voxt Appcast](../../.github/workflows/voxt-appcast.yaml) 工作流把一个已发布的 Release 放进其中一个通道：用 Sparkle 私钥给 `Voxt-X.Y.Z-macOS.zip` 签名，把 ZIP 和 dmg 传到 Voxt 的更新服务，设成这个通道的最新一项，再等 appcast 里出现它的构建号。通道是 stable 时，它还把 `hehehai/homebrew-tap` 的 `Casks/voxt.rb` 指向这个 ZIP。beta 和 stable 都只能手动运行：先发 beta，在真机上测通 1.x → 2.x 以后再发 stable（见下面“发一个版本给 1.x 用户”）。它是 1.x 的同名工作流（#3043 合并时删掉了）移植过来的，构建号、条目、更新说明和 cask 由 [scripts/release-appcast.sh](../scripts/release-appcast.sh) 生成（测试：`go test -run TestReleaseAppcast .`）。

Sparkle 要满足下面几条才装 2.x（Sparkle 2.10 的 `SUPlainInstaller.m`、`SUUpdateValidator.m`、`SUInstaller.m`）：

- **appcast 里的 `sparkle:version` 比 1.x 的 `CFBundleVersion` 大**，Sparkle 才提示更新。1.x 的构建号是 主×10⁸ + 次×10⁵ + 补丁×100 + 99，1.16.3 是 101600399，2.0.1 是 200000199。
- **新 app 的 `CFBundleVersion` 不比 1.x 的小**，否则 Sparkle 当成降级，拒绝安装。MyGo 默认把 2.0.1 的 `CFBundleVersion` 写成 `2.0.1`，按 Sparkle 的比较方法比 101600399 小，所以 `release.sh` 把每个发布构建的 `CFBundleVersion` 写成同一个构建号（预发布版本，比如 nightly，末两位是 00，排在正式版前面）。`CFBundleShortVersionString` 还是 `2.0.1`，2.x 的界面和更新比较都只看它。
- **新 app 的 Info.plist 有 EdDSA 公钥**（`SUPublicEDKey`）：1.x 有公钥，新 app 没有的话 Sparkle 拒绝。`release.sh` 写进 1.x 的公钥 `iMt1voRd…`。2.x 自己不用 Sparkle，这个键只给 1.x 的 Sparkle 看。
- **ZIP 里是 `Voxt.app`**：Sparkle 按文件名找要装的 app，和 1.x 同名。
- **appcast 里这一项有 `<sparkle:hardwareRequirements>arm64</sparkle:hardwareRequirements>`**，Intel Mac 上的 Sparkle 才会跳过它（`SPUAppcastItemStateResolver.m`、`SUAppcastDriver.m`；Rosetta 下照常提示）。1.x 也支持 Intel，2.x 只有 arm64，没有这个元素的话，Intel 上的 1.x 会装上一个打不开的 2.x。
- **ZIP 的 EdDSA 签名用 1.x 的公钥验证通过**。通过以后，Sparkle 只要求新 app 的代码签名有效，不要求它和 1.x 的代码签名一致。1.x 的 bundle id 是 `com.voxt.Voxt`，2.x 是 `dev.hehehai.voxtnew`，代码签名的要求对不上，所以从源码看，换 bundle id 不影响安装，只是还没在真机上测过。macOS 会把 2.x 当成另一个 app，麦克风和辅助功能要重新授权。

工作流检查 ZIP 里的 app：版本号、`CFBundleVersion` 和 `SUPublicEDKey` 不对就停下，不上传。只有带 ZIP 的 Release 能发：2.0.1 和更早的 Release 没有 ZIP，第一个能发的是 2.0.2。

它用 `voxt-release` 环境里 1.x 留下的这些 secret：

| Secret | 内容 |
|---|---|
| `SPARKLE_PRIVATE_KEY` | Sparkle 的 EdDSA 私钥，和 1.x 的 `SUPublicEDKey` 配对，给 ZIP 签名 |
| `VOXT_UPDATE_API_BASE`、`VOXT_RELEASE_API_KEY` | Voxt 更新服务的地址和发布用的 key |
| `HOMEBREW_TAP_TOKEN` | 能推 `hehehai/homebrew-tap` 的 token，只在 stable 时用 |

### 只给 Apple 芯片

appcast 的 XML 由更新服务生成，这个仓库只往 `/api/pkg/update` 发条目。工作流在条目里发 `"hardwareRequirements": "arm64"`（`scripts/release-appcast.sh entry`）。设成最新一项（`replace-latest`）之前，它检查更新服务会把这个要求写进 appcast（`scripts/release-appcast.sh hardware-kept`）。下面两种情况算通过：beta / stable 的 appcast 里这个构建号的那一项已经有 `<sparkle:hardwareRequirements>arm64</sparkle:hardwareRequirements>`；或者 `/api/pkg/update` 的返回留下了 `hardwareRequirements: arm64`，并且 appcast 里已经有别的条目带这个元素。一个版本在设成最新之前还不在 appcast 里，所以第一次发它时走的是后一种。API 返回留下了这个字段、appcast 里却没有一项带这个元素，不算，因为 1.x 读的是 XML。两种都不满足就停下，什么都不会推给 1.x 用户，日志写“the update service does not output hardwareRequirements yet…”。设成最新以后，它还要求这个通道 appcast 的第一项既是这个构建号，又有这个元素。

更新服务已经输出这个元素：beta 的 appcast 里 2.1.0 那一项（构建号 200100099）带 `arm64`（1.x 和 2.x 都要求 macOS 15，不用加 `sparkle:minimumSystemVersion`）。2.1.1 那次运行在 `replace-latest` 之前停下，是因为当时的检查只认这个构建号自己的那一项，而它在设成最新之前还不在 appcast 里；#4212 把通过条件改成了上面两种。

想让 Release 发布时自动发 beta，在 voxt-appcast.yaml 里改回 1.x 的做法：`on:` 里加回 `release: types: [published]`；`appcast` job 加 `if: github.event_name == 'workflow_dispatch' || (startsWith(github.event.release.tag_name, 'voxt-v') && !github.event.release.prerelease)`；`TAG` 改成 `${{ github.event.release.tag_name || inputs.tag }}`，`CHANNEL` 改成 `${{ inputs.channel || 'beta' }}`（发布事件没有 inputs，只发 beta）。拦截那一步不用动。

### 发一个版本给 1.x 用户

1. **发到 beta**：Release 发布后（上面“从 tag 发布”的第 4 步），手动运行 Voxt Appcast：Actions → Voxt Appcast → Run workflow，或者
   ```sh
   gh workflow run voxt-appcast.yaml --repo sgl-project/sglang-omni -f tag=voxt-vX.Y.Z -f channel=beta
   ```
   成功时最后一步写“The beta appcast offers Voxt X.Y.Z (构建号) for arm64”。在 `Voxt/` 里跑 `curl -s https://voxt.actnow.dev/updates/beta/appcast.xml | scripts/release-appcast.sh items`，第一行应该是“构建号 arm64”。更新服务没留下这个要求时，它在设成最新之前停下（上一节）。
2. **在真机上测 1.x → 2.x**：按 [manual-test.md](manual-test.md) §11 在一台装着 1.x 的 Mac 上更新一次。
3. **发到 stable**：测通以后先在群里告诉 1.x 的维护者，再用同一个工作流，channel 选 `stable`：
   ```sh
   gh workflow run voxt-appcast.yaml --repo sgl-project/sglang-omni -f tag=voxt-vX.Y.Z -f channel=stable
   ```
   它把 stable 的最新一项换成这个版本，Apple 芯片上的 1.x 用户都会收到，Intel 上的看不到，继续用 1.x；然后更新 Homebrew 的 cask（`brew install --cask hehehai/tap/voxt`）：URL 指向这个 ZIP，`depends_on arch: :arm64`（只给 Apple 芯片），写 `auto_updates true`（2.x 自己更新，`brew upgrade` 不再替换它）。

某一步失败时，修好后对同一个 tag 和通道再跑一次。1.x 的工作流也是这样重发的。

## 实测记录

mac-air（M4 / 24 GB，macOS 26.7），10-16，运行时用 `~/voxtnew-runtime`（`--runtimes`）：

- **ad hoc**（`scripts/release.sh --runtimes ~/voxtnew-runtime`，约 3 分钟，大半是辅助进程的 `swift build`）：`VoxtNew.app` 280 MB，dmg 45 MB；`release-verify.sh ad-hoc` 全部通过：8 段代码（app、辅助进程、qwen3_asr_server、libmlx、libjaccl、voxtnew-llm、llama.framework、MyGo 的 libmygo-sqlite3）都签好，Omni 服务和 voxtnew-llm 能从 app 里启动。
- **签名**（`scripts/mac-sign-e2e.sh`：临时自签的代码签名身份代替 Developer ID）：8 段代码都带 hardened runtime 和 Apple 的时间戳，`codesign --verify --deep --strict` 通过；Gatekeeper 拒绝（自签，预期）。Omni 服务和 voxtnew-llm 从 app 里**启动不了**：`libmlx.dylib … not valid for use in process: mapping process and mapped file (non-platform) have different Team IDs`。这是库验证在比较 Team ID，自签证书没有 Team；Developer ID 签的进程和库是同一个 Team，能加载：10-17 用当时的 Team RY2TQTYSKQ 确认了（下面）。
- **启动**（10-17，合并后的 ad hoc 发布式构建）：`VoxtNew.app/Contents/MacOS/VoxtNew --smoke <dir>`（自己的数据目录，链接快速语音识别模型、VAD 和快速语言模型）：辅助进程就绪，asr.fast 0.8 s 回答，llm.fast 6.8 s（冷启动，机器上同时有其他线程的模型进程）回答“OK”，退出后没有留下 `qwen3_asr_server`、`voxtnew-llm`、`voxtnew-helper`。`open -g` 正常启动：窗口“VoxtNew”出现、辅助进程就绪；`quit` 后同样一个进程都不剩。
- **Developer ID**（10-16）：在 ssh 里签不了（`errSecInternalComponent`，钥匙串锁着）；10-17 起经 `scripts/mac-gui.sh` 在图形会话里签（§1.1）。
- **公证**：mac-air 上没有 notarytool 的配置（§1.2，10-17 再查过），没有提交过。
- **RY2TQTYSKQ 签名**（10-17，用的是旧 Team，10-19 起改用 779M533DL5，还没用它签过；`scripts/mac-gui.sh scripts/release.sh --runtimes ~/voxtnew-runtime`，身份 `DE35317B…`，更新私钥从 `~/.config/voxtnew-release/` 读）：约 2 分钟；app 280 MB，dmg 45 MB，更新包 87 MB；`release-verify.sh signed` 全部通过：8 段代码都带 hardened runtime、Apple 的时间戳、`TeamIdentifier=RY2TQTYSKQ`，**Omni 服务和 voxtnew-llm 从 app 里启动了**（库验证按 Team 比对，同一 Team 能加载，M4 自签身份时的 “different Team IDs” 没有了）。`codesign -dvv` 显示 `Authority=Developer ID Application: Xiaofeng Cao (RY2TQTYSKQ)`、`TeamIdentifier=RY2TQTYSKQ`、`flags=0x10000(runtime)`。Gatekeeper 拒绝（Unnotarized Developer ID，预期）。`--smoke`（真实的快速语音识别模型、VAD、快速语言模型）：辅助进程就绪，asr.fast 0.72 s、llm.fast 1.9 s 回答 “OK”，退出后没有留下进程。清单 `url` 是 `https://actnow.dev/updates/voxtnew/beta/voxtnew-0.1.0-beta.1-darwin-arm64.tar.gz`；`actnow-publish.sh --dry-run` 通过（beta，3 个文件，notes 和 notesZh 分开），没有发送。增量那一步没有代理时超时（只是警告：还没有已发布的版本）。同一次在 ssh 里直接跑：一开始的试签报 `errSecInternalComponent`，立刻停下。
- **与 Auralink 同时运行**（10-17，`scripts/mac-hotkey-coexist.sh`，Auralink 在跑、用 fn）：见 [manual-test.md](manual-test.md) §2.14。
