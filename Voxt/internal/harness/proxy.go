package harness

import (
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

// Finder launches don't inherit shell proxy settings. Read macOS's manual
// web proxies for each task process, without changing Voxt's environment.
func taskProxyEnv(env []string, system macx.Proxies) []string {
	names := map[string]bool{}
	for _, entry := range env {
		name, _, _ := strings.Cut(entry, "=")
		names[strings.ToUpper(name)] = true
	}
	// A user-supplied proxy policy takes precedence over system defaults.
	if !names["HTTP_PROXY"] && !names["HTTPS_PROXY"] && !names["ALL_PROXY"] {
		if system.HTTP != "" {
			env = append(env, "HTTP_PROXY=http://"+system.HTTP)
		}
		if system.HTTPS != "" {
			env = append(env, "HTTPS_PROXY=http://"+system.HTTPS)
		}
		if system.HTTP == "" && system.HTTPS == "" {
			return env
		}
		if !names["NO_PROXY"] {
			bypass := []string{"localhost", "127.0.0.1", "::1", "[::1]"}
			for _, host := range system.Exceptions {
				host = strings.TrimSpace(host)
				if host != "" && host != "<local>" && !slices.Contains(bypass, host) {
					bypass = append(bypass, host)
				}
			}
			env = append(env, "NO_PROXY="+strings.Join(bypass, ","))
		}
	} else if !names["HTTP_PROXY"] && !names["HTTPS_PROXY"] {
		return env
	}
	// Node's fetch ignores HTTP(S)_PROXY without this opt-in.
	if !names["NODE_USE_ENV_PROXY"] {
		env = append(env, "NODE_USE_ENV_PROXY=1")
	}
	return env
}
