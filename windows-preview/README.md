# Voxt Preview 2.2.1-preview.725.1 试用说明

这是面向 Windows x64 的非官方社区预览版。它和现有 Voxt 可以并排安装，程序目录、设置、凭据和资料库各自独立。使用全局快捷键前，请退出其他版本的 Voxt，以免多个程序同时响应。

## 下载与核对

发布附件可用后，请将 [Windows x64 安装包](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe) 和 [SHA-256 校验文件](https://github.com/fcranzhou/sglang-omni/releases/download/voxt-windows-v2.2.1-preview.725.1/Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe.sha256) 下载到同一文件夹。安装包约 630 MiB，**未签名**。Windows 可能显示“未知发布者”。校验值可以核对文件是否完整，不能证明发布者身份。

在下载目录打开 PowerShell，运行以下命令。若文件名或校验值不符，请停止安装并核对来源。

```powershell
$file = 'Voxt-2.2.1-preview.725.1-windows-amd64-setup.exe'
$expected = 'af5c0bf461deb3d8aa23c61b57e1ae0448a8e25f1746f5f3b7013dc95d5bbd07'
$record = (Get-Content -LiteralPath "$file.sha256" -Raw -ErrorAction Stop).Trim()
$actual = (Get-FileHash -LiteralPath $file -Algorithm SHA256 -ErrorAction Stop).Hash
if ($record -ne "$expected  $file" -or $actual -ne $expected) { throw 'SHA-256 mismatch' }
'OK'
```

## 安装与首次启动

1. 保存工作并退出正在运行的 Voxt Preview。确认来源可信后，双击安装包，按提示安装。默认目录为 `%LOCALAPPDATA%\Programs\Voxt Preview`。
2. 从开始菜单打开 **Voxt Preview**。在「关于」核对版本号 `2.2.1-preview.725.1`。
3. 打开设置，选择并下载语音识别模型，或自行配置语音识别服务。**语音识别模型权重需单独下载**。安装包内含语音程序及 Silero 语音活动检测文件。预览版不会自动沿用原版密钥。使用在线服务时，相应语音或文字将发送给所选服务商。启用 SGLive 屏幕交互前，请确认屏幕内容适合与所选模型服务共享。

本次 CUDA 组件针对 `sm_89` 构建，测试显卡为 NVIDIA GeForce RTX 4060。其他显卡的兼容性尚未验证。可按需选择 CPU 识别或自行配置在线服务。涉及第三方组件的说明见 [NOTICE](../Voxt/NOTICE) 和 [许可证目录](../Voxt/LICENSES)。

## 试用建议

- **听写和改写**　使用空白文档和不含隐私的短句。切换输入框后若没有自动填入，请重新确认选区。使用 Cohere 识别中文时请明确选择中文。
- **浮卡**　分别试用 90%、100%、110% 和 125% 缩放，核对默认位置、边距和按钮。拖动卡片后调整缩放，检查手动位置是否保留。
- **会议**　使用获准录制的测试内容，核对转写文字，保存后重新打开。录音需要麦克风权限。
- **文档任务**　首次试用时只选择放有测试副本的文件夹。查看本次任务生成或改动的 PNG、JPEG 或 GIF。需要 DeepSeek Harness 等外部工具时请另行准备。

这些是建议试用的场景。已完成的检查与尚未覆盖的设备和操作见[验证记录](验证记录.md)。

## 更新和移除

更新前退出预览版及其模型服务，再运行新版安装包。遇到文件变化或额外文件提示时，请先备份并核对，不要直接清空目录。移除前请备份需要保留的预览版资料。在 Windows「设置 → 应用 → 已安装的应用」中选择 **Voxt Preview**，确认名称后卸载。

[更新说明](更新说明.md) · [验证记录](验证记录.md) · [构建说明](构建说明.md)
