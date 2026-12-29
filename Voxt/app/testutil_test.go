package main

// Test helpers shared by the view tests: a test app over a temporary
// library and a fake helper supervisor (in process), and the test binary
// as the helper's fake process for the tests that start a real one.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/hehehai/actnowkit/sounds"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/egoist/mygo/audio"
	"github.com/egoist/mygo/ui"
	"github.com/hehehai/actnowkit/family"
	"github.com/hehehai/actnowkit/registry"
	"github.com/sgl-project/sglang-omni/Voxt/internal/actnow"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/permission"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/uitext"
)

// The test binary is also the fake helper (helpertest) and the fake
// Omni server (omnitest).
// failListModels stands for runListModels in tests: no dialog asks a
// real server on this Mac which models it has.
func failListModels(context.Context, settings.Provider, string, *http.Client) ([]string, error) {
	return nil, errors.New("no model servers in tests")
}

func TestMain(m *testing.M) {
	// Install this before any test or helper process can build an app: the
	// real Keychain has no login keychain in the tests' temporary HOME.
	newKeyring = func() keyring { return &memKeys{m: map[string]string{}} }
	// The tests read testdata/, docs/ and scripts/ by their paths from the
	// module root, one level up; a test process started from there stays.
	if _, err := os.Stat("go.mod"); err != nil {
		if err := os.Chdir(".."); err != nil {
			panic(err)
		}
	}
	// Nothing a test does is heard: not the cues, nor a meeting's recording.
	cueOutput = sounds.Silent{}
	audio.SetVolume(0)
	if helpertest.Enabled() {
		helpertest.Main()
	}
	if omnitest.Enabled() {
		omnitest.Main()
	}
	sglivetest.GatewayMain()
	if dir := os.Getenv(crashDirEnv); dir != "" {
		crashInTest(dir) // shell_crash_test.go
	}
	runListModels = failListModels
	meetingFixtureAdapt = adaptMeetingFixtureTestdata
	omniRuns = func(string) bool { return true } // the tests are of every model, as on macOS
	omniWarmOnInstall = false                    // and a model loads at its first use, as there
	tasksRunHere = func() bool { return true }   // and of Vocode, as on a Mac with Apple silicon
	os.Exit(runIsolated(m))
}

// runIsolated runs the tests away from the user's ActNow family and
// Hugging Face cache: each app's family directory and model library are
// in its data folder (familyConfig), and the environment points
// elsewhere too, for what resolves the defaults.
func runIsolated(m *testing.M) int {
	// A Unix socket's path holds at most 104 bytes on macOS, and the tests
	// bind sockets in their temporary folders: keep those short however
	// long TMPDIR is (the system temp is short enough on Windows).
	base := ""
	if runtime.GOOS != "windows" {
		base = "/tmp"
	}
	short, err := os.MkdirTemp(base, "vx")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(short)
	os.Setenv("TMPDIR", short)
	tmp, err := os.MkdirTemp("", "voxtnew-family-")
	if err != nil {
		panic(err)
	}
	realHub = models.Hub()
	realCache, _ := os.UserCacheDir()
	// LegacyHubs always considers ~/.cache/huggingface/hub; point HOME away so
	// unit tests do not import catalogue models from the developer machine.
	os.Setenv("HOME", tmp)
	taskSystemApplications = filepath.Join(tmp, "system", "Applications")
	os.Setenv("XDG_CONFIG_HOME", tmp)
	os.Setenv("APPDATA", tmp)
	os.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, "cache"))
	// mygo's sqlite plugin finds its dylib only under UserCacheDir; keep the
	// real one so each run does not download it from GitHub again.
	if cache, err := os.UserCacheDir(); err == nil && realCache != "" && cache != realCache {
		if _, err := os.Stat(filepath.Join(realCache, "mygo")); err == nil && os.MkdirAll(cache, 0o755) == nil {
			os.Symlink(filepath.Join(realCache, "mygo"), filepath.Join(cache, "mygo"))
		}
	}
	os.Setenv(family.EnvDir, filepath.Join(tmp, "ActNow"))
	os.Setenv("HF_HUB_CACHE", filepath.Join(tmp, "hub"))
	os.Unsetenv("HF_HOME")
	os.Unsetenv("HF_ENDPOINT")
	familyConfig = func(a *app) actnow.Config {
		d := a.dataDir()
		hub := filepath.Join(d, "hub")
		if h, ok := testHubs.Load(d); ok {
			hub = h.(string)
		}
		return actnow.Config{Dir: family.At(filepath.Join(d, "ActNow")), Hub: hub,
			BundleID: "dev.hehehai.voxtnew", Version: "0.1.0-test", System: noApps{}}
	}
	code := m.Run()
	// A test that leaves undeletable files in the tests' HOME (a read-only
	// Go module cache, say) fills the disk one run at a time: fail the run.
	if err := os.RemoveAll(tmp); err != nil && code == 0 {
		fmt.Fprintln(os.Stderr, "the tests' HOME could not be removed:", err)
		code = 1
	}
	return code
}

func TestIsolatedHomeDoesNotLinkAMissingMyGoCache(t *testing.T) {
	if os.Getenv("VOXT_TEST_EMPTY_MYGO_CACHE") == "1" {
		cache, err := os.UserCacheDir()
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Lstat(filepath.Join(cache, "mygo")); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("the isolated cache must not link a missing real cache: %v", err)
		}
		return
	}
	home := t.TempDir()
	cmd := exec.Command(os.Args[0], "-test.run=^TestIsolatedHomeDoesNotLinkAMissingMyGoCache$")
	cmd.Env = append(os.Environ(), "HOME="+home, "XDG_CACHE_HOME="+filepath.Join(home, "cache"), "VOXT_TEST_EMPTY_MYGO_CACHE=1")
	if runtime.GOOS == "windows" {
		// os.UserCacheDir reads %LocalAppData%, not XDG_CACHE_HOME, on Windows.
		cmd.Env = append(cmd.Env, "LOCALAPPDATA="+filepath.Join(home, "localappdata"))
	}
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("clean-cache test run: %v\n%s", err, output)
	}
}

// testHubs are the model libraries of test apps that use another than
// their data folder's (a real one), by data folder.
var testHubs sync.Map

// realHub is the user's model library, before runIsolated moved the
// environment's: the Mac's tests of the real models read it (eval_test.go).
var realHub string

// noApps is a registry.System that finds no installed or running app.
type noApps struct{}

func (noApps) AppPaths(string) []string                { return nil }
func (noApps) Running(string) []registry.Process       { return nil }
func (noApps) BundleID(appPath string) (string, error) { return registry.BundleIDAt(appPath) }

// fakeSupervisor is a helper.Supervisor in process: Start makes it ready
// (publishing StatusChanged), and Call answers from handlers, by default
// permissions.* (the microphone not asked yet, Accessibility not allowed)
// and capture.devices (the fake helper's inputs).
type fakeSupervisor struct {
	bus *core.Bus

	mu       sync.Mutex
	status   helper.Status
	calls    []proto.Message
	handlers map[string]func(json.RawMessage) (any, error)
	// asked are the permissions permissions.request asked for, in turn.
	asked []string
	// out answers output.*: pretend speakers (the default) and AirPods,
	// with the Swift helper's rules (helpertest.OutputHelper).
	out *helpertest.OutputHelper
}

func newFakeSupervisor(bus *core.Bus) *fakeSupervisor {
	f := &fakeSupervisor{bus: bus, status: helper.Status{State: helper.Stopped}, handlers: map[string]func(json.RawMessage) (any, error){}}
	perms := proto.PermissionsResult{Microphone: proto.PermNotDetermined, SpeechRecognition: proto.PermNotDetermined}
	f.handlers[proto.MethodPermissionsStatus] = func(json.RawMessage) (any, error) { return perms, nil }
	f.handlers[proto.MethodCaptureDevices] = func(json.RawMessage) (any, error) {
		return proto.DevicesResult{Devices: helpertest.Devices()}, nil
	}
	f.handlers[proto.MethodMicWatch] = func(json.RawMessage) (any, error) { return proto.MicUsers{Apps: []proto.App{}}, nil }
	f.out = &helpertest.OutputHelper{Sys: helpertest.NewOutputSystem(), PID: 4242}
	output := func(method string, fn func(raw json.RawMessage) (any, error)) { f.handlers[method] = fn }
	output(proto.MethodOutputWatch, func(raw json.RawMessage) (any, error) {
		var p proto.OutputWatchParams
		json.Unmarshal(raw, &p)
		return f.out.Watch(context.Background(), p.On)
	})
	output(proto.MethodOutputMute, func(raw json.RawMessage) (any, error) {
		var p proto.OutputMuteParams
		json.Unmarshal(raw, &p)
		return f.out.Mute(context.Background(), p)
	})
	output(proto.MethodOutputRelease, func(raw json.RawMessage) (any, error) {
		var p proto.OutputReleaseParams
		json.Unmarshal(raw, &p)
		return f.out.Release(context.Background(), p)
	})
	output(proto.MethodOutputRecover, func(raw json.RawMessage) (any, error) {
		var p proto.OutputRecoverParams
		json.Unmarshal(raw, &p)
		return f.out.Recover(context.Background(), p)
	})
	f.handlers[proto.MethodPermissionsRequest] = func(raw json.RawMessage) (any, error) {
		var p proto.PermissionsRequestParams
		json.Unmarshal(raw, &p)
		f.mu.Lock()
		f.asked = append(f.asked, p.Permission)
		f.mu.Unlock()
		switch p.Permission {
		case proto.PermissionMicrophone:
			perms.Microphone = proto.PermGranted
		case proto.PermissionSpeechRecognition:
			perms.SpeechRecognition = proto.PermGranted
		}
		return perms, nil
	}
	return f
}

// set changes the status and publishes it.
func (f *fakeSupervisor) set(st helper.Status) {
	f.mu.Lock()
	f.status = st
	f.mu.Unlock()
	f.bus.Publish(helper.StatusChanged{Status: st})
}

func (f *fakeSupervisor) Start(context.Context) error {
	f.set(helper.Status{State: helper.Ready, PID: 4242, Since: time.Now(),
		Hello: &proto.HelloResult{Protocol: proto.Version, Version: "0.1.0", PID: 4242, Methods: helpertest.Methods()}})
	return nil
}

func (f *fakeSupervisor) Call(ctx context.Context, id, method string, params any, notify func(proto.Message)) (json.RawMessage, error) {
	req, _ := proto.NewRequest(id, method, params)
	f.mu.Lock()
	f.calls = append(f.calls, req)
	h, ready := f.handlers[method], f.status.State == helper.Ready
	f.mu.Unlock()
	if !ready {
		return nil, helper.ErrExited
	}
	if h == nil {
		return nil, proto.Errorf(proto.CodeMethodNotFound, "Unknown method %s", method)
	}
	v, err := h(req.Params)
	if err != nil {
		return nil, err
	}
	return json.Marshal(v)
}

func (f *fakeSupervisor) Status() helper.Status {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.status
}

func (f *fakeSupervisor) Restart() error { return f.Start(context.Background()) }

func (f *fakeSupervisor) Stop() { f.set(helper.Status{State: helper.Stopped}) }

// methods are the methods called so far.
func (f *fakeSupervisor) methods() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []string
	for _, m := range f.calls {
		out = append(out, m.Method)
	}
	return out
}

// newTestApp is the app over a new library in a temporary directory, with
// the fake supervisor started and fake permissions (microphone allowed,
// Accessibility not).
func newTestApp(t *testing.T) (*app, *fakeSupervisor, *ui.Tester) {
	t.Helper()
	return newTestAppIn(t, testDir(t))
}

// newTestAppIn is newTestApp over the library in dir, which may hold one
// from an earlier "run".
func newTestAppIn(t *testing.T, dir string) (*app, *fakeSupervisor, *ui.Tester) {
	t.Helper()
	i18n.SetLocale("en")
	t.Cleanup(func() { i18n.SetLocale("en") })
	lib, err := openLibrary(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(lib.close)
	fs := newFakeSupervisor(lib.bus)
	a := newApp(lib, &helperHost{sup: fs})
	a.permSys = &permission.Fake{Mic: permission.Granted, Grant: true}
	useTestSounds(t, a)                  // sounds_fixture_test.go
	a.playSound = func(sounds.Target) {} // tests that listen replace it
	a.measureHook = guessText            // the overlay's texts, without its view
	a.connectHelper()
	a.upd = newFakeUpdates() // updates_test.go
	a.connectUpdates()
	a.startHelper()
	t.Cleanup(a.quit)
	tester := ui.NewTester(a.view, windowWidth, windowHeight)
	a.copyText = func(text string) error { tester.SetClipboard(text); return nil }
	return a, fs, tester
}

// requireCJKFont fails a test that measures Chinese text's pixels when
// Linux has no font for it: Pango then draws nothing ("no ink"), which
// reads as a layout bug. CI installs fonts-noto-cjk (the root .github/workflows/voxtnew-ci.yaml);
// a Mac always has one.
func requireCJKFont(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "linux" {
		return
	}
	if _, err := exec.LookPath("fc-list"); err != nil {
		return // no fontconfig tools to ask: the ink check tells
	}
	out, err := exec.Command("fc-list", ":lang=zh", "family").Output()
	if err == nil && len(strings.TrimSpace(string(out))) == 0 {
		t.Fatal("no font for Chinese (fc-list :lang=zh finds none): install one, e.g. fonts-noto-cjk, as CI does")
	}
}

func shellWithFakeBin(shell, dir string, args ...string) *exec.Cmd {
	if runtime.GOOS != "windows" {
		cmd := exec.Command(shell, args...)
		cmd.Env = append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"))
		return cmd
	}
	path := filepath.ToSlash(dir)
	volume := filepath.VolumeName(path)
	if len(volume) >= 2 && volume[1] == ':' {
		path = "/" + strings.ToLower(volume[:1]) + strings.TrimPrefix(path, volume)
	}
	prefix := "PATH='" + strings.ReplaceAll(path, "'", "'\\''") + "':$PATH; "
	if len(args) > 1 && args[0] == "-c" {
		cmd := exec.Command(shell, "-c", prefix+"bash -s")
		cmd.Stdin = strings.NewReader(args[1])
		cmd.Env = os.Environ()
		return cmd
	}
	command := prefix
	for i, arg := range args {
		if i > 0 {
			command += " "
		}
		command += "'" + strings.ReplaceAll(arg, "'", "'\\''") + "'"
	}
	cmd := exec.Command(shell, "-c", command)
	cmd.Env = os.Environ()
	return cmd
}

// frames runs the tester a few frames, so state set in one shows.
func frames(tt *ui.Tester) {
	for range 3 {
		tt.Frame()
	}
}

var windowsHotkeyExpectation = strings.NewReplacer(
	"Optional for a server on this Mac. Saved in this Mac's Keychain.", "Optional for a server on this PC. Saved in this PC's Credential Manager.",
	"Saved in this Mac's Keychain.", "Saved in this PC's Credential Manager.",
	"The sign-in is kept only in this Mac's Keychain. Signing out deletes it.", "The sign-in is kept only in this PC's Credential Manager. Signing out deletes it.",
	"Right ⌥ ⇧", "Right Alt Shift",
	"⌃ Right ⌥", "Ctrl Right Alt",
	"⇧ Right ⌘", "Shift Right Win",
	"⌥ Right ⌘", "Alt Right Win",
	"⇧ 右 ⌘", "Shift 右 Win",
	"⌥ 右 ⌘", "Alt 右 Win",
	"⌃ 右 ⌥", "Ctrl 右 Alt",
	"⌃⌥Space", "Ctrl Alt Space",
	"⌃⌥S", "Ctrl Alt S",
	"⌃⌥V", "Ctrl Alt V",
	"⌃⌥J", "Ctrl Alt J",
	"Check in System Settings", "Check in Windows Settings",
	"Open System Settings", "Open Windows Settings",
	"请在系统设置中查看", "请在 Windows 设置中查看",
	"打开系统设置", "打开 Windows 设置",
	"⌃⌥M", "Ctrl Alt M",
	"Used by macOS", "Used by Windows",
	"Add ⌃, ⌥, ⇧ or ⌘", "Add Ctrl, Alt, Shift or Win",
	"⌃⌘V", "Ctrl Win V",
	"⌃⇧⌘K", "Ctrl Shift Win K",
	"⌃⇧Return", "Ctrl Shift Return",
	"⇧Return", "Shift Return",
	"⌃Return", "Ctrl Return",
	"⌥Return", "Alt Return",
	"⌘Return", "Win Return",
	"⌃⇧回车", "Ctrl Shift 回车",
	"⇧回车", "Shift 回车",
	"⌃回车", "Ctrl 回车",
	"⌥回车", "Alt 回车",
	"⌘回车", "Win 回车",
	"⇧⌘L", "Shift Win L",
	"⌘,", "Win ,",
	"⌘[", "Win [",
	"⌘]", "Win ]",
	"⌘1", "Win 1",
	"⌘2", "Win 2",
	"⌘3", "Win 3",
	"⌘4", "Win 4",
	"⌘5", "Win 5",
	"⌘6", "Win 6",
	"⌃⌥K", "Ctrl Alt K",
	"⌃⌥A", "Ctrl Alt A",
	"⌃⌥4", "Ctrl Alt 4",
	"Built into macOS", "Built into Windows",
	"macOS 自带", "Windows 自带",
	"The languages of macOS dictation that this Mac recognises on device (System Settings → Keyboard → Dictation)", "Languages supported by the offline speech recognition packs installed on this PC",
	"这台 Mac 可在本机识别的 macOS 听写语言（系统设置 → 键盘 → 听写）", "这台电脑已安装的离线语音识别包支持的语言",
	"macOS 已把这组按键用于", "Windows 已把这组按键用于",
	"⌘Space", "Win Space",
	"macOS uses these keys", "Windows uses these keys",
	"macOS asks for the microphone", "Windows asks for the microphone",
	"⇧⌘K", "Shift Win K",
	"Right ⌥", "Right Alt",
	"Right ⇧", "Right Shift",
	"Left ⌘", "Left Win",
	"Left ⌥", "Left Alt",
	"Left ⇧", "Left Shift",
	"Left ⌃", "Left Ctrl",
	"⌘C", "Win C",
	"⌘V", "Win V",
	"⌘K", "Win K",
	"⌘Tab", "Win Tab",
	"⌘`", "Win `",
	"⌃Space", "Ctrl Space",
	"⌃C", "Ctrl C",
	"⌃空格", "Ctrl 空格",
	"⌃⌥空格", "Ctrl Alt 空格",
	"⌘空格", "Win 空格",
	"⌥⌘Space", "Alt Win Space",
	"⌥⌘空格", "Alt Win 空格",
	"Right ⌘", "Right Win",
	"⌥Tab", "Alt Tab",
	"⌥Space", "Alt Space",
	"⌥ Mouse button 4", "Alt Mouse button 4",
	"⌥⇧", "Alt Shift",
	"fn ⇧", "fn Shift",
	"fn ⌃", "fn Ctrl",
	"右 ⌘", "右 Win",
	"右 ⌥ ⇧", "右 Alt Shift",
	"右 ⌥", "右 Alt",
	"右 ⇧", "右 Shift",
	"登录信息只保存在这台 Mac 的钥匙串里，退出登录会删除它", "登录信息只保存在这台电脑的凭据管理器中，退出登录即删除",
	"保存在这台 Mac 的钥匙串里", "保存在本机的凭据管理器中",
	"密码保存在钥匙串里", "密码保存在凭据管理器中",
	"macOS 会请求麦克风权限", "Windows 会请求麦克风权限",
	"⌥空格", "Alt 空格",
	"stay on this Mac.", "stay on this PC.",
	"already on this Mac", "already on this PC",
	"this Mac's network settings", "this PC's network settings",
	"this Mac's Keychain.", "this PC's Credential Manager.",
	"the Keychain.", "the Credential Manager.",
	// strings.Replacer takes the first match. Keep these broad prefixes last.
	"this Mac's", "this PC's",
	"this Mac", "this PC",
	"这台 Mac", "这台电脑",
)

func platformText(text string) string {
	if runtime.GOOS == "windows" {
		// Match only whole controls. A fixture's keys like "hideDock"
		// and paths containing Dock are independent of the display label.
		switch text {
		case "Menu bar":
			return "Tray"
		case "Dock":
			return "Taskbar"
		case "dock":
			return "taskbar"
		case "程序坞":
			return "任务栏"
		case "菜单栏":
			return "托盘"
		case "Spotlight":
			return "switching the input language"
		}
		// The replacer makes one pass, so the space a zh-Hans "Mac" left
		// behind (这台 Mac 上 → 这台电脑 上) is cleaned in a second one;
		// no real zh-Hans text has a space after 电脑.
		return strings.ReplaceAll(windowsHotkeyExpectation.Replace(text), "电脑 ", "电脑")
	}
	return text
}

// adaptMeetingFixtureTestdata rewrites the checked-in macOS fixture
// captures for the platform the tests run on: the platform's own glyphs
// and system names. Set as meetingFixtureAdapt in TestMain, so both the
// demo host and the fixture readers see it.
func adaptMeetingFixtureTestdata(data []byte) []byte {
	if runtime.GOOS != "windows" {
		return data
	}
	return []byte(platformText(string(data)))
}

// click clicks a label and runs the frames after it.
func click(t *testing.T, tt *ui.Tester, label string) {
	t.Helper()
	label = platformText(label)
	frames(tt)
	if err := tt.Click(label); err != nil {
		t.Fatalf("click %q: %v (texts: %q)", label, err, firstTexts(tt))
	}
	frames(tt)
}

func firstTexts(tt *ui.Tester) []string {
	texts := tt.Texts()
	return texts[:min(len(texts), 40)]
}

// has reports whether the view shows s.
func has(tt *ui.Tester, s string) bool {
	s = platformText(s)
	frames(tt)
	return tt.HasText(s) || slices.Contains(tt.Texts(), s)
}

// hasExact reports whether the view shows a text that is s.
func hasExact(tt *ui.Tester, s string) bool {
	s = platformText(s)
	frames(tt)
	return slices.Contains(tt.Texts(), s)
}

// hasPrefix reports whether a text on screen starts with s.
func hasPrefix(tt *ui.Tester, s string) bool {
	s = platformText(s)
	for _, x := range tt.Texts() {
		if strings.HasPrefix(x, s) {
			return true
		}
	}
	return false
}

// queuePosts makes a's posts wait in a queue that the returned drain runs
// on the test's goroutine: for view tests that start real sessions, whose
// goroutines would otherwise call into the app while the test reads it.
func queuePosts(a *app) (drain func()) {
	q := make(chan func(), 4096)
	a.postQueue = func(fn func()) { q <- fn }
	return func() {
		for {
			select {
			case fn := <-q:
				fn()
			case <-time.After(20 * time.Millisecond):
				return
			}
		}
	}
}

// fakeTimers stands for the clock of app.later: tests move it on by hand
// (advance) and the timers due run, in order, on the test's goroutine.
type fakeTimers struct {
	now    time.Duration
	seq    int
	timers []fakeTimer
	added  int // timers set so far
}

type fakeTimer struct {
	at  time.Duration
	seq int
	fn  func()
}

// install makes a's timers run on f.
func (f *fakeTimers) install(a *app) *fakeTimers {
	a.laterHook = func(d time.Duration, fn func()) {
		f.seq++
		f.added++
		f.timers = append(f.timers, fakeTimer{at: f.now + d, seq: f.seq, fn: fn})
	}
	return f
}

// clock is f's now as a time.Time, for a.now: only advance moves it, so
// wall-clock time a test takes changes nothing.
func (f *fakeTimers) clock() time.Time { return fakeClockBase.Add(f.now) }

var fakeClockBase = time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

// advance moves the clock on by d, running the timers due (and those
// they set that are due too).
func (f *fakeTimers) advance(d time.Duration) {
	end := f.now + d
	for {
		next := -1
		for i, t := range f.timers {
			if t.at <= end && (next < 0 || t.at < f.timers[next].at || t.at == f.timers[next].at && t.seq < f.timers[next].seq) {
				next = i
			}
		}
		if next < 0 {
			break
		}
		t := f.timers[next]
		f.timers = append(f.timers[:next], f.timers[next+1:]...)
		f.now = t.at
		t.fn()
	}
	f.now = end
}

// guessWidth is how wide the overlay's texts are in tests that build no
// overlay view (measureHook is guessText).
func guessWidth(k ovSized) float32 { w, _ := guessText(k); return w }

func (a *app) ovTextHeight(key ovSized) (float32, bool) {
	measured, ok := a.ovText(key)
	return measured.h, ok
}

func recordingPillFaceW(snapshot session.Snapshot) int {
	pill := sessionPillViewState{Title: uitext.KindTitle(snapshot.Kind), Starting: snapshot.Waiting != session.WaitNone}
	if snapshot.Switchable && snapshot.State == session.Recording { // a test's first recordings: the Tab hint shows
		pill.TabHint = i18n.T("Tab to switch mode")
	}
	scene := float32(0)
	if name := uitext.SceneShort(snapshot); name != "" {
		scene = float32(textWidth(name, float64(layout.SceneSize)))
	}
	row, _ := recordingPillRow(&pill, scene, func(key ovSized) (float32, bool) {
		return float32(textWidth(key.text, float64(key.size))), true
	})
	return row + 2*layout.PillPadX
}

func (a *app) cardBodyHeight(card *sessionCardViewState) (int, bool) {
	body, streamHeight, exact := sessionOverlayCardBodyHeight(a.ov.projection.view.SessionID, card, a.ovTextHeight, a.sessionOverlayPreviewHeights(&a.ov.projection.view), a.cardBodyMax(card), a.ov.stream.h, cardWidthForTest(a, card), a.prefs.Overlay.Dark, settings.ResolveFont(a.prefs.Appearance.Font))
	a.ov.stream.h = streamHeight
	return body, exact
}

func (a *app) cardBodyMax(card *sessionCardViewState) int {
	return sessionOverlayCardBodyMax(card, a.ov.area.Height, a.prefs.Overlay.Margin)
}

func (a *app) cachedCard() sessionCardViewState {
	a.refreshSessionOverlay(time.Now())
	if a.ov.projection.view.Card == nil {
		return sessionCardViewState{}
	}
	return *a.ov.projection.view.Card
}

func (a *app) cachedCardRef() *sessionCardViewState {
	a.refreshSessionOverlay(time.Now())
	return a.ov.projection.view.Card
}

func cardTextForTest(card sessionCardViewState) string {
	if len(card.Blocks) > 0 && card.Blocks[0].Kind == sessionCardBody {
		return card.Blocks[0].Text
	}
	for index := sessionCardBlockCount(&card) - 1; index >= 0; index-- {
		block := sessionCardBlockAt(&card, index)
		if block.Kind == sessionCardBody || block.Kind == sessionCardBubble && !block.User {
			return block.Text
		}
	}
	return ""
}

type cardBubbleForTest struct {
	user        bool
	title, text string
	live        bool
	quote       string
	cut, open   bool
	turn        int
}

func cardBubblesForTest(card sessionCardViewState) []cardBubbleForTest {
	blocks := make([]cardBubbleForTest, 0, sessionCardBlockCount(&card))
	for index := 0; index < sessionCardBlockCount(&card); index++ {
		block := sessionCardBlockAt(&card, index)
		blocks = append(blocks, cardBubbleForTest{user: block.User, title: block.Title, text: block.Text,
			live: block.Live, quote: block.Quote, cut: block.Cut, open: block.Open, turn: block.Turn})
	}
	return blocks
}

func (a *app) overlayView(context *ui.Context) {
	previousCopy := a.copyText
	a.copyText = func(text string) error { context.Services().WriteClipboard(text); return nil }
	defer func() { a.copyText = previousCopy }()
	a.overlayBenchmarkView(context)
}

// overlayBenchmarkView skips the interactive HUD clipboard adapter so the
// timed path matches the production content closure.
func (a *app) overlayBenchmarkView(context *ui.Context) {
	a.refreshSessionOverlay(time.Now())
	scaledCardView(a.prefs.Appearance.Scale, func(context *ui.Context) {
		sessionOverlayView(context, a.ov.projection.drawn(), a.currentSessionOverlayLayout(), a,
			sessionOverlayLocal{Overlay: &a.ov.ui, Card: &a.answer.ui},
			sessionOverlayAnimation{Motion: a.overlayMotion(), Phase: a.overlayPhase()},
			a.postSessionOverlayMeasurements, func() { a.ov.reveal = false; a.post(a.revealOverlay) })
	})(context)
}

func (a *app) langMenuView(context *ui.Context) {
	a.refreshSessionOverlay(time.Now())
	if a.ov.projection.view.Menu == nil {
		sessionLanguageMenuView(context, sessionMenuViewState{SelectedIndex: -1}, a.prefs.Appearance.Palette, a.prefs.Overlay.Dark, a, &a.ov.ui)
		return
	}
	sessionLanguageMenuView(context, *a.ov.projection.view.Menu, a.prefs.Appearance.Palette, a.prefs.Overlay.Dark, a, &a.ov.ui)
}

// hudTester tests a view of a floating window (floating.go), whose text
// is drawn as hudContent draws it.
func hudTester(view func(*ui.Context), w, h int) *ui.Tester {
	tt := ui.NewTester(view, w, h)
	tt.SetFontSmoothing(hudSmoothing)
	return tt
}

// cardTester is a tester of the overlay's window as large as the
// highest answer card on a short screen (shortScreen), which it makes the
// work area.
func cardTester(t *testing.T, a *app) *ui.Tester {
	shortScreen(t, a)
	return hudTester(a.overlayView, layout.AnswerW+2*layout.Pad, layout.CardMaxH+2*layout.Pad)
}

// shortScreen makes the tests' work area just high enough for a card of
// layout.CardBodyMax text, as a short screen's: there a long answer
// scrolls, as the tests of the card's scroll and images want.
func shortScreen(t *testing.T, a *app) {
	saved := ovTestArea
	t.Cleanup(func() { ovTestArea = saved })
	ovTestArea.Height = layout.CardBodyMax + int(math.Round(a.prefs.Overlay.Margin)) + layout.Pad + layout.CardChrome
	a.ov.area = ovTestArea
}

// testCardNow is the answer card's view state in the field names of the
// tests written before the card moved to view state (#4063's tests).
type testCardNow struct {
	kind                                              store.Kind
	text, lang                                        string
	writing, canStopAnswer, canUseTranscript, canCopy bool
	canInsert                                         bool
}

func (a *app) cardNow() testCardNow {
	v := a.cachedCard()
	return testCardNow{kind: store.Kind(v.Kind), text: cardTextForTest(v), lang: v.Language, writing: v.Writing,
		canStopAnswer: v.CanStopAnswer, canUseTranscript: v.CanUseTranscript, canCopy: v.CanCopy, canInsert: v.CanInsert}
}
