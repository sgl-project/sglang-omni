package i18n

import (
	"slices"
	"strings"
	"testing"
)

// ellipsisMessages say that something is still going on, or prompt an empty
// field. No button, menu item or title ends in "…".
var ellipsisMessages = []string{
	"Answering…",
	"Ask Voxt…",
	"Checking for updates…",
	"Checking speaker labels on this Mac…",
	"Checking speaker labels on this PC…",
	"Checking the file location…",
	"Checking whether %s can see pictures…",
	"Checking…",
	"Cleaning up…",
	"Correcting the transcript with the language model…",
	"DeepSeek does not answer. Trying again…",
	"Downloading Nemotron 3, which tells the speakers apart (%s)…",
	"Downloading in %s…",
	"Downloading…",
	"Finishing the meeting…",
	"Inserting…",
	"Listening…",
	"Loading the speech model…",
	"Loading thumbnail…",
	"Loading…",
	"Looking for apps…",
	"Measuring…",
	"Reading the selection…",
	"Reading…",
	"Recognising…",
	"Rewriting the selection…",
	"SGLive is starting…",
	"Setting up DeepSeek Harness…",
	"Starting the microphone…",
	"Starting…",
	"Stopping…",
	"Testing…",
	"The model is not responding. Trying again…",
	"Transcribing…",
	"Translating the selection…",
	"Translating…",
	"Type a command or a page…",
	"Type shortcut…",
	"Waiting for the answer…",
	"Waiting for the browser…",
	"Working out how to do it…",
	"Writing…",
}

func TestOnlyProgressEndsInAnEllipsis(t *testing.T) {
	keys, _, _ := sourceKeys(t)
	for key, at := range keys {
		if strings.HasSuffix(key, "…") && !slices.Contains(ellipsisMessages, key) {
			t.Errorf("%s: %q ends in an ellipsis; buttons and menu items do not", at, key)
		}
	}
}
