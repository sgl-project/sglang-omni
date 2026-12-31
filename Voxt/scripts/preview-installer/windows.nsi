; Local, per-user preview. /S /SANDBOX /D=...\Voxt Preview skips all
; registration. The Go helper also checks the path and the receipt's mode.
Unicode true
RequestExecutionLevel user
ManifestDPIAware true
!include "MUI2.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
Name "Voxt Preview ${VERSION}"
OutFile "${RESULT}"
InstallDir "$LOCALAPPDATA\Programs\Voxt Preview"
SetCompressor /SOLID lzma
SetCompressorDictSize 32
SetDatablockOptimize on
ShowInstDetails show
ShowUninstDetails show
BrandingText "Voxt Preview  ·  ${VERSION}"
VIProductVersion "${FILEVERSION}"
VIAddVersionKey "ProductName" "Voxt Preview"
VIAddVersionKey "FileDescription" "Voxt Preview ${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "Copyright 2026 SGLang-Omni contributors. Apache License 2.0."
!define UNKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\dev.hehehai.voxtnew.localpreview"
!define SCHEME "Software\Classes\voxtpreview"
!define LINK "$SMPROGRAMS\Voxt Preview.lnk"
!define PROGRAM "$INSTDIR\app\Voxt Preview.exe"
!define REMOVE "$INSTDIR\app\Uninstall.exe"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TEXT "$(Welcome)"
!define MUI_FINISHPAGE_TEXT "$(Ready)"
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_INSTFILES
; MUI checks Run by default and calls the handler only on Finish.
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "$(Launch)"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchPreview
!define MUI_PAGE_CUSTOMFUNCTION_SHOW ConfigureFinish
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
!insertmacro MUI_LANGUAGE "SimpChinese"

LangString Welcome ${LANG_ENGLISH} "This local preview uses its own app, library and credentials. Quit Voxt Preview before updating it. Your current Voxt installation stays in place.$\r$\n$\r$\nLocation: $INSTDIR"
LangString Welcome ${LANG_SIMPCHINESE} "本地预览版使用独立的程序目录、资料库和凭据。升级前请先退出 Voxt Preview。已安装的 Voxt 会保留。$\r$\n$\r$\n安装位置为 $INSTDIR"
LangString Ready ${LANG_ENGLISH} "Voxt Preview is installed. You can also open it later from Start. Quit other copies of Voxt before using global shortcuts."
LangString Ready ${LANG_SIMPCHINESE} "Voxt Preview 已安装。你也可以稍后从开始菜单打开它。在使用全局快捷键前，请先退出其他版本的 Voxt。"
LangString Launch ${LANG_ENGLISH} "Launch Voxt Preview after installation"
LangString Launch ${LANG_SIMPCHINESE} "安装完成后启动 Voxt Preview"
LangString LaunchFailed ${LANG_ENGLISH} "Voxt Preview was installed but could not start. Try opening it from Start."
LangString LaunchFailed ${LANG_SIMPCHINESE} "Voxt Preview 已安装，但未能启动。请尝试从开始菜单打开。"
LangString Locked ${LANG_ENGLISH} "Quit Voxt Preview and its local models, then try again."
LangString Locked ${LANG_SIMPCHINESE} "请先退出 Voxt Preview 和本地模型，再试一次。"
LangString Files ${LANG_ENGLISH} "The preview location is unrecognised or contains changed files. Keep a copy of your changes before trying again."
LangString Files ${LANG_SIMPCHINESE} "无法识别预览版目录，或其中有额外或改动过的文件。请先备份自己的文件，检查目录后重试。"
LangString Failure ${LANG_ENGLISH} "Could not complete the operation. Check disk space, folder permissions and installer integrity. Code $0."
LangString Failure ${LANG_SIMPCHINESE} "操作未完成，请检查磁盘空间、目录权限和安装包完整性。错误代码 $0。"
LangString Platform ${LANG_ENGLISH} "This preview needs 64-bit Windows."
LangString Platform ${LANG_SIMPCHINESE} "此预览版需要 64 位 Windows。"
LangString Verify ${LANG_ENGLISH} "Checking and installing the application files"
LangString Verify ${LANG_SIMPCHINESE} "正在验证并安装程序文件"
Var Mode

Function ConfigureFinish
  ; A sandbox must never open the user's Preview profile.
  ${If} $Mode != "user"
    ${NSD_Uncheck} $mui.FinishPage.Run
    ShowWindow $mui.FinishPage.Run ${SW_HIDE}
  ${EndIf}
FunctionEnd

Function LaunchPreview
  ${If} $Mode == "user"
  ${AndIfNot} ${Silent}
    ClearErrors
    Exec '"${PROGRAM}"'
    ${If} ${Errors}
      MessageBox MB_OK|MB_ICONEXCLAMATION "$(LaunchFailed)"
    ${EndIf}
  ${EndIf}
FunctionEnd

!macro Init PREFIX
Function ${PREFIX}.onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "$(Platform)" /SD IDOK
    SetErrorLevel 26
    Abort
  ${EndIf}
  SetShellVarContext current
  SetRegView 64
  StrCpy $Mode "user"
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/SANDBOX" $1
  ${IfNot} ${Errors}
    StrCpy $Mode "test"
  ${EndIf}
  ClearErrors
FunctionEnd
!macroend
!insertmacro Init ""
!insertmacro Init "un"

!macro Check
  ${If} ${Errors}
    StrCpy $0 "25"
  ${EndIf}
  ${If} $0 != 0
    ${If} $0 == 23
      MessageBox MB_OK|MB_ICONSTOP "$(Locked)" /SD IDOK
    ${ElseIf} $0 == 20
    ${OrIf} $0 == 21
    ${OrIf} $0 == 22
      MessageBox MB_OK|MB_ICONSTOP "$(Files)" /SD IDOK
    ${Else}
      MessageBox MB_OK|MB_ICONSTOP "$(Failure)" /SD IDOK
    ${EndIf}
    SetErrorLevel $0
    Abort
  ${EndIf}
!macroend

Section "Voxt Preview"
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  SetOverwrite on
  File /oname=guard.exe "${GUARD}"
  File /oname=payload.zip "${PAYLOAD}"
  WriteUninstaller "$PLUGINSDIR\Uninstall.exe"
  DetailPrint "$(Verify)"
  ClearErrors
  ExecWait '"$PLUGINSDIR\guard.exe" install "$INSTDIR" $Mode "$PLUGINSDIR\payload.zip" ${HASH} "$PLUGINSDIR\Uninstall.exe"' $0
  !insertmacro Check
  ${If} $Mode == "user"
    ClearErrors
    SetOutPath "$INSTDIR\app"
    CreateShortCut "${LINK}" "${PROGRAM}"
    WriteRegStr HKCU "${UNKEY}" "DisplayName" "Voxt Preview"
    WriteRegStr HKCU "${UNKEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${UNKEY}" "DisplayIcon" "${PROGRAM}"
    WriteRegStr HKCU "${UNKEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${UNKEY}" "UninstallString" '"${REMOVE}"'
    WriteRegStr HKCU "${UNKEY}" "QuietUninstallString" '"${REMOVE}" /S'
    WriteRegDWORD HKCU "${UNKEY}" "EstimatedSize" ${KIB}
    WriteRegDWORD HKCU "${UNKEY}" "NoModify" 1
    WriteRegDWORD HKCU "${UNKEY}" "NoRepair" 1
    WriteRegStr HKCU "${SCHEME}" "" "URL:Voxt Preview"
    WriteRegStr HKCU "${SCHEME}" "URL Protocol" ""
    WriteRegStr HKCU "${SCHEME}\shell\open\command" "" '"${PROGRAM}" "%1"'
    !insertmacro Check
  ${EndIf}
  SetErrorLevel 0
SectionEnd

Section "Uninstall"
  ${GetParent} "$INSTDIR" $INSTDIR
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  File /oname=guard.exe "${GUARD}"
  ClearErrors
  ExecWait '"$PLUGINSDIR\guard.exe" remove "$INSTDIR" $Mode' $0
  !insertmacro Check
  ${If} $Mode == "user"
    ReadRegStr $1 HKCU "${SCHEME}\shell\open\command" ""
    ${If} $1 == '"${PROGRAM}" "%1"'
      DeleteRegKey HKCU "${SCHEME}"
    ${EndIf}
    ReadRegStr $1 HKCU "${UNKEY}" "InstallLocation"
    ${If} $1 == "$INSTDIR"
      Delete "${LINK}"
      DeleteRegKey HKCU "${UNKEY}"
    ${EndIf}
  ${EndIf}
  RMDir "$INSTDIR"
  SetErrorLevel 0
SectionEnd
