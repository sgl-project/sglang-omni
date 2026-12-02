package helper

import (
	"context"
	"errors"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestCaptureOthersLevelsOnly: capture.others runs beside capture.system,
// sends levels and never audio, and answers with no frames; without an
// app to leave out it is a bad request.
func TestCaptureOthersLevelsOnly(t *testing.T) {
	sysPath, _ := recordingWAV(t, "system.wav", 8000, -7)
	othersPath, _ := recordingWAV(t, "others.wav", 8000, 5)
	h := start(t, "frame-ms=5,"+helpertest.Opt("system", sysPath)+","+helpertest.Opt("others", othersPath))
	h.ready(t)
	ctx := context.Background()
	sys := startRecording(ctx, h, proto.MethodCaptureSystem, "Y1", proto.SystemParams{})
	oth := startRecording(ctx, h, proto.MethodCaptureOthers, "O1", proto.OthersParams{Exclude: []string{"us.zoom.xos"}, LevelHz: 10})
	wait(t, "both", func() bool {
		oth.mu.Lock()
		defer oth.mu.Unlock()
		return sys.frames() >= 5 && oth.levels >= 5
	})
	for _, job := range []string{"O1", "Y1"} {
		request[proto.CaptureStopResult](t, h, proto.MethodCaptureStop, proto.CaptureStopParams{Job: job})
	}
	<-oth.done
	<-sys.done
	if oth.err != nil || len(oth.pcm) != 0 || oth.res.Frames != 0 || oth.res.Samples != 0 || oth.res.Reason != proto.CaptureStopped {
		t.Fatalf("others: %+v %v, %d bytes of audio", oth.res, oth.err, len(oth.pcm))
	}
	if sys.err != nil || len(sys.pcm) == 0 {
		t.Fatalf("system beside it: %+v %v", sys.res, sys.err)
	}
	bad := &proto.Error{Code: proto.CodeBadRequest}
	if _, err := request[proto.CaptureResult](t, h, proto.MethodCaptureOthers, proto.OthersParams{}); !errors.Is(err, bad) {
		t.Errorf("no app to leave out: %v", err)
	}
}
