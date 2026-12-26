package harness

import (
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"time"
)

// balanceURL tells about the account of a key. A request of dsh's is long,
// and with a wrong key the gateway before DeepSeek's service often ends it
// with a 550 or an empty 400 and not with a 401: this one has no body.
var balanceURL = "https://api.deepseek.com/user/balance"

// account is what is wrong with the key in env or with its account; ""
// when nothing is, or it cannot be told.
func account(env []string) Reason {
	i := slices.IndexFunc(env, func(kv string) bool { return strings.HasPrefix(kv, "DEEPSEEK_API_KEY=") })
	if i < 0 {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ask, err := http.NewRequestWithContext(ctx, http.MethodGet, balanceURL, nil)
	if err != nil {
		return ""
	}
	_, key, _ := strings.Cut(env[i], "=")
	ask.Header.Set("Authorization", "Bearer "+key)
	answer, err := http.DefaultClient.Do(ask)
	if err != nil {
		return ""
	}
	defer answer.Body.Close()
	var balance struct {
		Available *bool `json:"is_available"`
	}
	_ = json.NewDecoder(answer.Body).Decode(&balance) // an answer of another shape tells nothing
	switch {
	case answer.StatusCode == http.StatusUnauthorized:
		return ReasonKey
	case balance.Available != nil && !*balance.Available:
		return ReasonBalance
	}
	return ""
}
