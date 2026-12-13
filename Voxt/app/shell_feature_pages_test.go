package main

import (
	"slices"
	"testing"
)

// TestFeaturePagesInSidebar: Transcribe, Translate and Rewrite are pages of
// the sidebar with ⌘3–⌘5 (Settings sections in 2.1.4, #4478). The old
// sections' paths and deep links open the pages, with Settings closed.
func TestFeaturePagesInSidebar(t *testing.T) {
	a, _, tt := newTestApp(t)
	for i, path := range []string{"/transcribe", "/translate", "/rewrite"} {
		if !slices.ContainsFunc(pages, func(p navPage) bool { return p.path == path }) {
			t.Errorf("%s is not a page of the sidebar", path)
		}
		if shortcutPages[i+2] != path {
			t.Errorf("⌘%d opens %s, want %s", i+3, shortcutPages[i+2], path)
		}
		for _, open := range []func(){
			func() { a.navigate("/settings" + path) },
			func() { a.openURL("voxtnew://settings" + path) },
		} {
			a.navigate("/home")
			open()
			frames(tt)
			if a.settingsOpen || a.router.Path() != path {
				t.Errorf("/settings%s: settings open %v, page %s", path, a.settingsOpen, a.router.Path())
			}
		}
	}
}
