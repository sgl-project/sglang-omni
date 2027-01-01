package main

import "github.com/sgl-project/sglang-omni/Voxt/internal/store"

func sessionCardAttachment(input sessionCardProjectionInput) (string, int) {
	if input.Answer.open {
		// A window screenshot is Rewrite's input. Other cards have no
		// preview to open for it, so do not present it as a button.
		if input.Answer.attach == "window" && input.Answer.kind != store.KindRewrite {
			return "", 0
		}
		return input.Answer.attach, len(input.Answer.ui.thumbs)
	}
	if input.Writing {
		if input.Snapshot.ID == input.BoxSessionID && input.Snapshot.ImageHint == "box" {
			return "box", input.BoxThumbnailCount
		}
		if input.Snapshot.ImageHint == "window" && input.Snapshot.Kind != store.KindRewrite {
			return "", 0
		}
		return input.Snapshot.ImageHint, 0
	}
	return "", 0
}
