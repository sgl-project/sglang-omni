//go:build linux

package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// suppressNonInteractiveOverlay reports whether the compositor lacks a
// non-focus-stealing overlay protocol (GNOME Wayland/Mutter ignores
// accept_focus=false on xdg_toplevel and does not support layer-shell).
// Skipping transient recording HUD windows keeps keyboard focus in the
// user's target app so pasting works reliably.
func suppressNonInteractiveOverlay() bool {
	if strings.EqualFold(os.Getenv("GDK_BACKEND"), "x11") {
		return false
	}
	return (os.Getenv("XDG_SESSION_TYPE") == "wayland" || os.Getenv("WAYLAND_DISPLAY") != "") &&
		strings.Contains(strings.ToUpper(os.Getenv("XDG_CURRENT_DESKTOP")), "GNOME")
}

// Keep answer cards from automatically taking the editor's caret. An
// explicit action requiring keyboard input can still focus the card.
func preserveOverlayFocus() bool { return true }

var waylandStatus = struct {
	mu      sync.Mutex
	last    overlayMode
	notifID uint32
}{}

// syncWaylandStatus shows a non-focus-stealing transient GNOME desktop
// banner while recording/recognizing and closes it immediately when done.
func syncWaylandStatus(mode overlayMode) {
	waylandStatus.mu.Lock()
	if mode == waylandStatus.last {
		waylandStatus.mu.Unlock()
		return
	}
	waylandStatus.last = mode
	waylandStatus.mu.Unlock()

	go func(m overlayMode) {
		waylandStatus.mu.Lock()
		defer waylandStatus.mu.Unlock()
		switch m {
		case ovRecording:
			waylandStatus.notifID = gnomeTransientNotify(waylandStatus.notifID, "Voxt 正在录音...", "再按一次快捷键停止并自动输入")
		case ovWorking:
			waylandStatus.notifID = gnomeTransientNotify(waylandStatus.notifID, "Voxt 正在识别...", "正在本地 GPU 语音识别")
		default:
			if waylandStatus.notifID != 0 {
				gnomeCloseNotify(waylandStatus.notifID)
				waylandStatus.notifID = 0
			}
		}
	}(mode)
}

func gnomeTransientNotify(replacesID uint32, summary, body string) uint32 {
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	out, err := exec.CommandContext(
		ctx,
		"gdbus", "call", "--session",
		"--dest", "org.freedesktop.Notifications",
		"--object-path", "/org/freedesktop/Notifications",
		"--method", "org.freedesktop.Notifications.Notify",
		"Voxt",
		fmt.Sprint(replacesID),
		"audio-input-microphone-symbolic",
		summary,
		body,
		"[]",
		"{'transient': <true>, 'suppress-sound': <true>}",
		"0",
	).Output()
	if err != nil {
		return replacesID
	}
	s := strings.TrimSpace(string(out))
	s = strings.TrimPrefix(s, "(uint32 ")
	s = strings.TrimSuffix(s, ",)")
	if n, err := strconv.ParseUint(strings.TrimSpace(s), 10, 32); err == nil {
		return uint32(n)
	}
	return replacesID
}

func gnomeCloseNotify(id uint32) {
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	_ = exec.CommandContext(
		ctx,
		"gdbus", "call", "--session",
		"--dest", "org.freedesktop.Notifications",
		"--object-path", "/org/freedesktop/Notifications",
		"--method", "org.freedesktop.Notifications.CloseNotification",
		fmt.Sprint(id),
	).Run()
}
