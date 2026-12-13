//go:build linux

package main

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type appTracker struct {
	srv *server
}

func newAppTracker(srv *server) *appTracker {
	return &appTracker{srv: srv}
}

func (a *appTracker) frontmost() proto.App {
	// Query GNOME Shell's window-calls-extended extension when available.
	if app, ok := gnomeFocusedApp(); ok {
		return app
	}
	return proto.App{
		PID:      1,
		BundleID: "org.gnome.Shell",
		Name:     "Desktop",
	}
}

func gnomeFocusedApp() (proto.App, bool) {
	cls, ok := gdbusCall("FocusClass")
	if !ok || cls == "" {
		return proto.App{}, false
	}
	pid := 1
	if pidStr, ok := gdbusCall("FocusPID"); ok {
		if n, err := strconv.Atoi(strings.TrimSpace(pidStr)); err == nil && n > 0 {
			pid = n
		}
	}
	return proto.App{
		PID:      pid,
		BundleID: cls,
		Name:     cls,
	}, true
}

func gdbusCall(method string) (string, bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(
		ctx,
		"gdbus", "call", "--session",
		"--dest", "org.gnome.Shell",
		"--object-path", "/org/gnome/Shell/Extensions/WindowsExt",
		"--method", "org.gnome.Shell.Extensions.WindowsExt."+method,
	).Output()
	if err != nil {
		return "", false
	}
	// gdbus prints tuples like: ('org.gnome.Ptyxis',) or (uint32 1234,)
	s := strings.TrimSpace(string(out))
	s = strings.TrimPrefix(s, "(")
	s = strings.TrimSuffix(s, ")")
	s = strings.TrimSuffix(s, ",")
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "uint32 ")
	s = strings.TrimPrefix(s, "int32 ")
	s = strings.Trim(s, "'\"")
	return strings.TrimSpace(s), true
}

func (s *server) permissionsStatus() proto.PermissionsResult {
	mic := proto.PermDenied
	if _, err := exec.LookPath("pw-record"); err == nil {
		mic = proto.PermGranted
	} else if _, err := exec.LookPath("arecord"); err == nil {
		mic = proto.PermGranted
	}
	access := canReadInputEvents() && canOpenUinput()
	return proto.PermissionsResult{
		Microphone:    mic,
		Accessibility: access,
	}
}

func canOpenUinput() bool {
	f, err := os.OpenFile("/dev/uinput", os.O_WRONLY, 0)
	if err != nil {
		return false
	}
	_ = f.Close()
	return true
}

func (s *server) handlePermissionsRequest(m proto.Message) {
	var p proto.PermissionsRequestParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad permissions.request params: %v", err))
		return
	}
	res := s.permissionsStatus()
	if p.Permission == proto.PermissionSystemAudio {
		if defaultPulseSink() != "" {
			res.SystemAudio = proto.PermGranted
		} else {
			res.SystemAudio = proto.PermDenied
		}
	}
	s.reply(m.ID, res)
}

func (s *server) handleAppList(m proto.Message) {
	var p proto.AppListParams
	_ = m.DecodeParams(&p)
	apps := []proto.AppInfo{}
	if p.Installed {
		apps = scanDesktopApps()
	}
	s.reply(m.ID, proto.AppListResult{Apps: apps})
}

func (s *server) handleAppIcons(m proto.Message) {
	var p proto.AppIconsParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad app.icons params: %v", err))
		return
	}
	icons := make([]proto.AppIcon, len(p.Apps))
	for i, a := range p.Apps {
		icons[i] = proto.AppIcon{BundleID: a.BundleID}
	}
	s.reply(m.ID, proto.AppIconsResult{Icons: icons})
}

func (s *server) handleBrowserURL(m proto.Message) {
	var p proto.BrowserURLParams
	_ = m.DecodeParams(&p)
	s.reply(m.ID, proto.BrowserURLResult{
		BundleID: p.BundleID,
		Via:      "none",
	})
}

func (s *server) handleMicWatch(m proto.Message) {
	var p proto.MicWatchParams
	_ = m.DecodeParams(&p)
	s.reply(m.ID, proto.MicUsers{Apps: []proto.App{}})
}

func scanDesktopApps() []proto.AppInfo {
	home, _ := os.UserHomeDir()
	dirs := []string{
		"/usr/share/applications",
		filepath.Join(home, ".local", "share", "applications"),
	}
	seen := map[string]bool{}
	var out []proto.AppInfo
	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !strings.HasSuffix(e.Name(), ".desktop") {
				continue
			}
			id := strings.TrimSuffix(e.Name(), ".desktop")
			if seen[id] {
				continue
			}
			full := filepath.Join(dir, e.Name())
			name, noDisplay := parseDesktopEntry(full)
			if noDisplay || name == "" {
				continue
			}
			seen[id] = true
			out = append(out, proto.AppInfo{
				BundleID: id,
				Name:     name,
				Path:     full,
			})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func parseDesktopEntry(path string) (name string, noDisplay bool) {
	f, err := os.Open(path)
	if err != nil {
		return "", true
	}
	defer f.Close()
	inMain := false
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "[") {
			inMain = line == "[Desktop Entry]"
			continue
		}
		if !inMain {
			continue
		}
		if v, ok := strings.CutPrefix(line, "Name="); ok && name == "" {
			name = v
		}
		if v, ok := strings.CutPrefix(line, "NoDisplay="); ok && strings.EqualFold(v, "true") {
			noDisplay = true
		}
	}
	return name, noDisplay
}
