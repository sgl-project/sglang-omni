package main

// The process of the SGLive in this app: its permissions, its start, the keys
// that it holds, and the pauses while Voxt records for itself (docs/sglive.md).

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

// A start waits this long for each permission, and reads it this often. Tests
// shorten them.
var permissionWait, permissionPause = 5 * time.Minute, 2 * time.Second

var (
	errSGLiveUpdated = errors.New("another version of Voxt is on the disk")
	errSGLiveUnread  = errors.New("the permissions of SGLive are not known")
	errSGLiveKey     = errors.New("the key of SGLive's model could not be read")
	errSGLiveWasOpen = errors.New("the bar was open")
)

// gatewayInApp looks for SGLive once: views ask at each build. Tests replace it.
var gatewayInApp = sync.OnceValues(func() (sglive.Gateway, bool) {
	resources, err := mygo.App.Path(mygo.PathResources)
	if err != nil || !slices.Contains([]string{"darwin/arm64", "windows/amd64"}, runtime.GOOS+"/"+runtime.GOARCH) {
		return sglive.Gateway{}, false
	}
	return sglive.FindGateway(resources)
})

// sgliveShipped reports whether this Voxt contains SGLive. VOXTNEW_SGLIVE names
// another one, and then Voxt starts none. Tests replace it.
var sgliveShipped = func() bool {
	_, ok := gatewayInApp()
	return ok && os.Getenv(sgliveEnv) == ""
}

// sgliveStyle reads the bar size and appearance when SGLive opens.
func (a *app) sgliveStyle() sglive.BarStyle {
	style := sglive.BarStyle{Theme: settings.ThemeLight, Font: cmp.Or(settings.NormalizeFont(a.prefs.Appearance.Font), "system")}
	style.Large = a.prefs.Features.SGLive.LargeBar
	switch {
	case a.prefs.Appearance.Theme == settings.ThemeBlack:
		style.Theme = settings.ThemeBlack
	case settings.OverlayDark(a.prefs, a.systemDark):
		style.Theme = settings.ThemeDark
	}
	if a.prefs.Appearance.Palette != settings.DefaultPalette {
		ink := paletteTokensMode(a.prefs.Appearance.Palette, style.Theme != settings.ThemeLight, style.Theme == settings.ThemeBlack).AccentInk
		style.Accent = fmt.Sprintf("#%02x%02x%02x", ink.R, ink.G, ink.B)
	}
	return style
}

// runSGLive opens the bar and returns when it is gone, with the reason. ctx ends it.
func (a *app) runSGLive(ctx context.Context, start int, setup sgliveSetup, style sglive.BarStyle) error {
	gateway, _ := gatewayInApp()
	gateway.MaxSteps, gateway.ApproveAll, gateway.Polish = setup.steps, setup.approveAll, setup.polish
	gateway.Style = style
	gateway.Log = a.logSGLive
	if a.logDir != "" {
		gateway.LogDir = filepath.Join(a.logDir, "sglive")
	}
	gateway.Started = func(pid int) { a.followSGLive(pid, true) }
	gateway.Ended = func(pid int) { a.followSGLive(pid, false) }
	gateway.Mic = func(on bool) { a.post(func() { a.sgliveMicIs(start, on) }) }
	gateway.Typing = func(on bool) { a.post(func() { a.sgliveTyping(start, on) }) }
	err := a.runGateway(ctx, start, gateway, setup.model)
	if err != nil && ctx.Err() == nil && !errors.Is(err, sglive.ErrClosed) {
		a.logSGLive("warning", err.Error())
	}
	return err
}

func (a *app) runGateway(ctx context.Context, start int, gateway sglive.Gateway, m settings.TaskModel) error {
	if a.host.stale != nil && a.host.stale() {
		return errSGLiveUpdated
	}
	if err := a.askForSGLive(ctx, start, gateway); err != nil {
		return err
	}
	model, err := a.sgliveModel(ctx, m)
	if err != nil {
		return err
	}
	ears, err := sglive.Listen(a.hearOrTell(ctx), a.polishForSGLive, a.logSGLive)
	if err != nil {
		return err
	}
	defer ears.Close()
	a.checkSGLiveModel(ctx, m, model.Key)
	process, err := gateway.Start(ctx, model, ears.Address)
	if err != nil {
		return err
	}
	a.sgliveHolds.follow(process)
	defer a.sgliveHolds.follow(nil)
	defer context.AfterFunc(ctx, process.Stop)()
	a.post(func() { a.sgliveOpened(start, process) })
	if err := process.Wait(); err != nil && !errors.Is(err, sglive.ErrClosed) {
		return errors.Join(errSGLiveWasOpen, err)
	} else {
		return err
	}
}

// sgliveModel reads the key of m, whose address was checked before. macOS can ask
// the user before it gives the key, and closing or quitting does not wait for that.
func (a *app) sgliveModel(ctx context.Context, m settings.TaskModel) (sglive.Model, error) {
	model := sglive.Model{BaseURL: m.BaseURL, Name: m.Model}
	if a.keys != nil {
		read := make(chan error, 1)
		key := ""
		go func() {
			var err error
			key, err = a.keys.Get(providers.Account(local.LLM, m.Provider))
			read <- err
		}()
		select {
		case err := <-read:
			if err != nil {
				return model, fmt.Errorf("%w: %w", errSGLiveKey, err)
			}
			model.Key = key
		case <-ctx.Done():
			return model, ctx.Err()
		}
	}
	preset, err := providers.Config(pictureProvider(m)).Resolve()
	if err != nil {
		return model, err
	}
	if field, patch, ok := preset.Shape(m.Model); ok {
		model.Request = &sglive.RequestShape{MaxTokensField: field, ExtraBody: patch}
	}
	return model, nil
}

// sgliveMissing is the permission that a start ended without, as the helper calls it.
type sgliveMissing string

func (m sgliveMissing) Error() string { return "Voxt does not have the permission " + string(m) }

func (m sgliveMissing) trouble() *sgliveTrouble {
	name, short := sglivePermissionName(string(m))
	return &sgliveTrouble{missing: string(m), action: actionSGLive, short: short,
		text: i18n.T("SGLive did not start, because Voxt does not have the permission “%s”. Allow Voxt in System Settings → Privacy & Security, then try again. If that does not help, quit and reopen Voxt.", name)}
}

// sgliveWaits is the word while a start waits for a permission.
func sgliveWaits(permission string) *sgliveTrouble {
	name, short := sglivePermissionName(permission)
	return &sgliveTrouble{missing: permission, action: actionSGLive, short: short,
		text: i18n.T("SGLive needs the permission “%s”. Allow Voxt in System Settings → Privacy & Security, and SGLive goes on by itself.", name)}
}

// sglivePermissionName is what System Settings calls it, and that it is needed.
func sglivePermissionName(permission string) (name, short string) {
	name = buildSGLivePermission(i18n.CurrentTranslator(), sgliveView{Missing: permission}).Title
	return name, i18n.T("SGLive needs the permission “%s”.", name)
}

// sglivePermissions are those that the system asks the user for. Windows asks for
// none of the others. Tests replace it.
var sglivePermissions = func() []string {
	if runtime.GOOS == "windows" {
		return []string{proto.PermissionMicrophone}
	}
	return []string{proto.PermissionMicrophone, proto.PermissionAccessibility, proto.PermissionScreenRecording, proto.PermissionInputMonitoring}
}()

// askForSGLive gets the permissions that are missing, one after the other: macOS
// shows one question at a time, and for most of them the user has to go to
// System Settings. With Accessibility, Voxt can have Input Monitoring too, so
// that one is last.
func (a *app) askForSGLive(ctx context.Context, start int, gateway sglive.Gateway) error {
	var permissions sglive.Permissions
	for _, name := range sglivePermissions {
		var has bool
		var err error
		if name == proto.PermissionMicrophone {
			has, err = a.sgliveHas(ctx, gateway, name)
		} else {
			if name == proto.PermissionAccessibility {
				got, probeErr := gateway.Permissions(ctx)
				if probeErr != nil {
					return fmt.Errorf("%w: %w", errSGLiveUnread, probeErr)
				}
				permissions = got
			}
			has = map[string]bool{
				proto.PermissionAccessibility:   permissions.Accessibility,
				proto.PermissionScreenRecording: permissions.ScreenRecording,
				proto.PermissionInputMonitoring: permissions.InputMonitoring,
			}[name]
		}
		if err != nil {
			return err
		} else if has {
			continue
		}
		show := func(view sgliveView, then func()) {
			a.post(func() {
				if start == a.bar.start {
					a.showSGLive(view)
					then()
				}
			})
		}
		waits := sgliveWaits(name)
		show(sgliveView{Phase: sgliveStarting, Problem: waits.text, Missing: name}, func() { a.showSGLiveStartNotice(waits.notice()) })
		if err := a.waitForPermission(ctx, gateway, name, &permissions); err != nil {
			return err
		}
		show(sgliveView{Phase: sgliveStarting}, a.showSGLiveStarting)
	}
	return nil
}

// waitForPermission has macOS ask the user, and returns once Voxt has it.
func (a *app) waitForPermission(ctx context.Context, gateway sglive.Gateway, name string, permissions *sglive.Permissions) error {
	until, done := context.WithTimeout(ctx, permissionWait)
	defer done()
	// Without the question, the word in view still names it.
	_ = a.askHelper(until, proto.MethodPermissionsRequest, proto.PermissionsRequestParams{Permission: name}, nil)
	for {
		var has bool
		var err error
		if name == proto.PermissionMicrophone {
			has, err = a.sgliveHas(until, gateway, name)
		} else {
			var got sglive.Permissions
			got, err = gateway.Permissions(until)
			if err == nil {
				*permissions = got
				has = map[string]bool{
					proto.PermissionAccessibility:   got.Accessibility,
					proto.PermissionScreenRecording: got.ScreenRecording,
					proto.PermissionInputMonitoring: got.InputMonitoring,
				}[name]
			} else {
				err = fmt.Errorf("%w: %w", errSGLiveUnread, err)
			}
		}
		if has {
			return nil
		} else if err != nil && until.Err() == nil {
			return err
		}
		select {
		case <-time.After(permissionPause):
		case <-until.Done():
			return sgliveMissing(name)
		}
	}
}

// sgliveHas reads a permission. The gateway reads its own, because macOS can judge
// it apart from Voxt. Its microphone program asks in the name of Voxt.
func (a *app) sgliveHas(ctx context.Context, gateway sglive.Gateway, name string) (bool, error) {
	if name == proto.PermissionMicrophone {
		var got proto.PermissionsResult
		call, done := context.WithTimeout(ctx, sgliveAskWait)
		defer done()
		if err := a.askHelper(call, proto.MethodPermissionsStatus, proto.Empty{}, &got); err != nil {
			return false, fmt.Errorf("%w: %w", errSGLiveUnread, err)
		}
		return got.Microphone == proto.PermGranted, nil
	}
	got, err := gateway.Permissions(ctx)
	if err != nil {
		return false, fmt.Errorf("%w: %w", errSGLiveUnread, err)
	}
	return map[string]bool{
		proto.PermissionAccessibility: got.Accessibility, proto.PermissionScreenRecording: got.ScreenRecording, proto.PermissionInputMonitoring: got.InputMonitoring,
	}[name], nil
}

// sgliveFollow has the helper follow what the running gateway holds down.
type sgliveFollow struct {
	mu  sync.Mutex // held during the calls, so that they arrive in order
	pid int        // 0 without a gateway
}

func (a *app) screenFollow(pid int, on bool) (released int, err error) {
	ctx, done := context.WithTimeout(context.Background(), sgliveAskWait)
	defer done()
	var got proto.ScreenFollowResult
	err = a.askHelper(ctx, proto.MethodScreenFollow, proto.ScreenFollowParams{PID: pid, On: on}, &got)
	return got.Released, err
}

// followSGLive has the helper follow process pid until on is false, and then
// release what the process left down.
func (a *app) followSGLive(pid int, on bool) {
	f := &a.sgliveFollow
	f.mu.Lock()
	defer f.mu.Unlock()
	f.pid = 0
	if on {
		f.pid = pid
	}
	if released, err := a.screenFollow(pid, on); err != nil {
		a.logSGLive("warning", "keys that SGLive holds stay down if it crashes: "+err.Error())
	} else if released > 0 {
		a.logSGLive("warning", fmt.Sprintf("SGLive left %d keys or mouse buttons down, which are released now", released))
	}
}

// followSGLiveAgain tells a new helper of the gateway that runs.
func (a *app) followSGLiveAgain() {
	a.async(func() {
		f := &a.sgliveFollow
		f.mu.Lock()
		defer f.mu.Unlock()
		if f.pid != 0 {
			_, _ = a.screenFollow(f.pid, true) // the end of the gateway logs what is wrong
		}
	})
}

// sgliveHolds keeps all sound from SGLive while Voxt records words for itself.
type sgliveHolds struct {
	mu         sync.Mutex // held during the write, so that the lines are in order
	recordings int
	process    *sglive.Run
}

func (h *sgliveHolds) held() bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.recordings > 0
}

// follow tells process, if there is one, of the recordings from now on.
func (h *sgliveHolds) follow(process *sglive.Run) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.process = process
	if process != nil && h.recordings > 0 {
		process.SetHold(true)
	}
}

func (h *sgliveHolds) count(change int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	before := h.recordings > 0
	h.recordings += change
	if now := h.recordings > 0; now != before && h.process != nil {
		h.process.SetHold(now)
	}
}

// heldAudio is the microphone of dictations and the like, also within a meeting. A
// hold lasts as long as Record, so also a failure or a new helper ends it.
type heldAudio struct {
	session.Audio
	holds *sgliveHolds
}

func (h heldAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	h.holds.count(1)
	defer h.holds.count(-1)
	return h.Audio.Record(ctx, id, p, fn)
}

// meetingAudio is the microphone of meetings, subtitles and voice memos. They last
// too long to keep SGLive from hearing: its microphone only goes off as one begins,
// and the user can turn it on again.
type meetingAudio struct {
	session.Audio
	began func()
	last  atomic.Value // the meeting that recorded last
}

func (m *meetingAudio) Record(ctx context.Context, id string, p proto.CaptureParams, fn func(session.AudioEvent)) (proto.CaptureResult, error) {
	// The job is meeting/track/number: a pause or a new helper starts another one.
	if meeting, _, _ := strings.Cut(id, "/"); m.last.Swap(meeting) != meeting {
		m.began()
	}
	return m.Audio.Record(ctx, id, p, fn)
}
