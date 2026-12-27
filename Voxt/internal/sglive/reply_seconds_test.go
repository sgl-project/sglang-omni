package sglive

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
)

func TestGatewayReplySecondsArgument(t *testing.T) {
	for _, tc := range []struct {
		name    string
		seconds int
	}{{"default", 0}, {"custom", 10}} {
		t.Run(tc.name, func(t *testing.T) {
			fake := sglivetest.NewGateway(t, "")
			startGateway(t, Gateway{Program: fake.Program, ReplySeconds: tc.seconds}).Stop()
			runs := fake.Runs(t)
			if len(runs) != 1 {
				t.Fatalf("%d runs", len(runs))
			}
			args := runs[0].Args
			if tc.seconds == 0 {
				if slices.Contains(args, "--reply-seconds") {
					t.Fatalf("default arguments include reply seconds: %q", args)
				}
			} else if !slices.Equal(args[len(args)-2:], []string{"--reply-seconds", "10"}) {
				t.Fatalf("custom arguments = %q", args)
			}
		})
	}
}
