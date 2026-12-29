package main

import (
	"context"

	"github.com/sgl-project/sglang-omni/Voxt/internal/winsound"
)

func sayAloud(ctx context.Context, text string) error {
	return winsound.Speak(ctx, text)
}
