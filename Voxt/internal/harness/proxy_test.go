package harness

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

func TestTaskProxyEnv(t *testing.T) {
	sys := macx.Proxies{HTTP: "localhost:8000", HTTPS: "[::1]:8001", Exceptions: []string{"localhost", "*.local", "10.0.0.0/8", "<local>"}}
	for _, tt := range []struct {
		name  string
		input []string
		proxy macx.Proxies
		want  []string
	}{
		{"none", nil, macx.Proxies{}, nil},
		{"system", nil, sys, []string{"HTTP_PROXY=http://localhost:8000", "HTTPS_PROXY=http://[::1]:8001", "NO_PROXY=localhost,127.0.0.1,::1,[::1],*.local,10.0.0.0/8", "NODE_USE_ENV_PROXY=1"}},
		{"explicit", []string{"https_proxy=http://own", "no_proxy=localhost"}, sys, []string{"https_proxy=http://own", "no_proxy=localhost", "NODE_USE_ENV_PROXY=1"}},
		{"no override", []string{"HTTP_PROXY=http://own", "NODE_USE_ENV_PROXY=0"}, sys, []string{"HTTP_PROXY=http://own", "NODE_USE_ENV_PROXY=0"}},
		{"only HTTPS", []string{"NO_PROXY=*"}, macx.Proxies{HTTPS: "proxy:443"}, []string{"NO_PROXY=*", "HTTPS_PROXY=http://proxy:443", "NODE_USE_ENV_PROXY=1"}},
		{"socks only", []string{"ALL_PROXY=socks5://localhost:9000"}, sys, []string{"ALL_PROXY=socks5://localhost:9000"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := taskProxyEnv(tt.input, tt.proxy); !slices.Equal(got, tt.want) {
				t.Fatalf("got %q want %q", got, tt.want)
			}
		})
	}
}
