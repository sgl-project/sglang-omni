//go:build linux

package main

import "testing"

func TestGNOMEOverlayFromUserService(t *testing.T) {
	t.Setenv("XDG_CURRENT_DESKTOP", "GNOME")
	t.Setenv("XDG_SESSION_TYPE", "tty")
	t.Setenv("WAYLAND_DISPLAY", "wayland-0")
	t.Setenv("GDK_BACKEND", "")
	if !suppressNonInteractiveOverlay() {
		t.Fatal("native Wayland must keep focus in the target editor")
	}
	t.Setenv("GDK_BACKEND", "x11")
	if suppressNonInteractiveOverlay() {
		t.Fatal("XWayland should show the recording overlay")
	}
	t.Setenv("GDK_BACKEND", "")
	t.Setenv("WAYLAND_DISPLAY", "")
	if suppressNonInteractiveOverlay() {
		t.Fatal("a tty alone does not indicate Wayland")
	}
}
