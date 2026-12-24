package helper

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// A stop reaches a press that runs, and the caller hears what it came to.
func TestCancelScreenAct(t *testing.T) {
	h := start(t, helpertest.Opt("screen-act", "hang"))
	call := func(ctx context.Context, method string, params, out any) {
		t.Helper()
		raw, err := h.sup.Call(ctx, "", method, params, nil)
		if err == nil && out != nil {
			err = json.Unmarshal(raw, out)
		}
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
	}
	var look proto.ScreenLookResult
	var target proto.ScreenTargetResult
	call(t.Context(), proto.MethodScreenWatch, proto.ScreenWatchParams{On: true}, nil)
	call(t.Context(), proto.MethodScreenLook, proto.ScreenLookParams{}, &look)
	call(t.Context(), proto.MethodScreenTarget, proto.ScreenTargetParams{View: look.View, Action: proto.ScreenClick, Control: 3}, &target)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	var got proto.ScreenActResult
	call(ctx, proto.MethodScreenAct, proto.ScreenActParams{Target: target.Target}, &got)
	if got.Result != proto.ScreenRefused || got.Reason != proto.ScreenCancelled {
		t.Fatalf("a cancelled act: %+v", got)
	}
}
