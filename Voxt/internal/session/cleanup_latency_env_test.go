package session

import (
	"os"
	"testing"
	"time"
)

func TestCleanupLatencyEnvironment(t *testing.T) {
	t.Run("unset", func(t *testing.T) {
		previous, present := os.LookupEnv(CleanupFallbackEnvironment)
		if err := os.Unsetenv(CleanupFallbackEnvironment); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if present {
				_ = os.Setenv(CleanupFallbackEnvironment, previous)
			} else {
				_ = os.Unsetenv(CleanupFallbackEnvironment)
			}
		})
		policy, diagnostic := CleanupLatencyFromEnv()
		if policy.AutoFallbackAfter != 0 || diagnostic != "" {
			t.Fatalf("unset environment: policy %+v, diagnostic %q", policy, diagnostic)
		}
	})

	for _, tc := range []struct {
		name       string
		value      string
		want       time.Duration
		wantNotice bool
	}{
		{name: "positive", value: "1500", want: 1500 * time.Millisecond},
		{name: "zero", value: "0"},
		{name: "invalid", value: "fast", wantNotice: true},
		{name: "negative", value: "-1", wantNotice: true},
		{name: "overflow", value: "9223372036854775808", wantNotice: true},
		{name: "unreasonable", value: "60001", wantNotice: true},
		{name: "empty", value: "", wantNotice: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(CleanupFallbackEnvironment, tc.value)
			policy, diagnostic := CleanupLatencyFromEnv()
			if policy.AutoFallbackAfter != tc.want || (diagnostic != "") != tc.wantNotice {
				t.Fatalf("value %q: policy %+v, diagnostic %q", tc.value, policy, diagnostic)
			}
		})
	}
}
