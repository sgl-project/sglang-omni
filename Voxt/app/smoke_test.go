package main

import (
	"strings"
	"testing"
)

// TestSmokeOpenedTheModel: --smoke fails when the library opened another
// speech model than the one asked for (the system recognizer, when the
// model asked for is not installed), and says which one it opened.
func TestSmokeOpenedTheModel(t *testing.T) {
	if err := smokeOpenedTheModel("asr.fast", "asr.fast", "/hub"); err != nil {
		t.Errorf("the model asked for: %v", err)
	}
	err := smokeOpenedTheModel("asr.fast", "asr.system", "/hub")
	if err == nil || !strings.Contains(err.Error(), "the library opened asr.system") {
		t.Errorf("another model: %v, want it to name asr.system", err)
	}
}
