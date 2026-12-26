package session

import (
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	// CleanupFallbackEnvironment holds the experiment's deadline in
	// milliseconds: after it, a clean-up still running gives way to the
	// recognised text.
	CleanupFallbackEnvironment = "VOXT_EXPERIMENT_CLEANUP_FALLBACK_MS"
	maxCleanupFallbackMS       = int64(60_000)
)

// CleanupLatencyFromEnv reads CleanupFallbackEnvironment: the policy, and
// a notice when the value is ignored.
func CleanupLatencyFromEnv() (CleanupLatencyPolicy, string) {
	raw, present := os.LookupEnv(CleanupFallbackEnvironment)
	if !present {
		return CleanupLatencyPolicy{}, ""
	}
	return parseCleanupLatency(raw)
}

func parseCleanupLatency(raw string) (CleanupLatencyPolicy, string) {
	milliseconds, err := strconv.ParseInt(strings.TrimSpace(raw), 10, 64)
	if err != nil || milliseconds < 0 || milliseconds > maxCleanupFallbackMS {
		return CleanupLatencyPolicy{}, CleanupFallbackEnvironment + " ignored; expected an integer from 0 to 60000 ms, experiment disabled"
	}
	if milliseconds == 0 {
		return CleanupLatencyPolicy{}, ""
	}
	return CleanupLatencyPolicy{AutoFallbackAfter: time.Duration(milliseconds) * time.Millisecond}, ""
}
