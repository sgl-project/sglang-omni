package sglive

import (
	"context"
	"os/exec"
	"time"
)

// The pipe also closes if Voxt exits unexpectedly. Gaze never needs the model credentials.
func (g Gateway) StartGaze(ctx context.Context) (func(), error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cmd := exec.Command(g.GazeProgram, "--voxt")
	cmd.Env = g.command(ctx).Env
	pipe, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		pipe.Close()
		return nil, err
	}
	done := make(chan struct{})
	go func() { cmd.Wait(); close(done) }()
	closeOnCancel := context.AfterFunc(ctx, func() { pipe.Close() })
	return func() {
		closeOnCancel()
		pipe.Close()
		select {
		case <-done:
		case <-time.After(time.Second):
			cmd.Process.Kill()
			<-done
		}
	}, nil
}
