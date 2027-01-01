//go:build windows

package main

import "testing"

// TestHelperVersion: hello reports the version build-windows.sh stamps (the
// app's), else a real module version, else "dev". A release build is not
// given a module version: Go records "(devel)" for it.
func TestHelperVersion(t *testing.T) {
	for _, c := range []struct{ stamped, build, want string }{
		{"2.2.1-beta.20261224.4", "(devel)", "2.2.1-beta.20261224.4"},
		{"2.2.1", "", "2.2.1"},
		{"", "v2.3.0", "v2.3.0"},
		{"", "(devel)", "dev"},
		{"", "", "dev"},
	} {
		if got := helperVersion(c.stamped, c.build); got != c.want {
			t.Errorf("helperVersion(%q, %q) = %q, want %q", c.stamped, c.build, got, c.want)
		}
	}
}
