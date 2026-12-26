package appctxapi

import (
	"bytes"
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

// serve starts a Server at a short socket path and returns the path.
func serve(t *testing.T, s *Server) string {
	t.Helper()
	dir, err := os.MkdirTemp(sockTempBase(), "acapi")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	path := filepath.Join(dir, SocketName)
	ln, err := historyapi.Listen(path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go s.Serve(ctx, ln)
	return path
}

func TestRulesAreReadReplacedAndMerged(t *testing.T) {
	stored := []byte(`{"version":1,"groups":[]}` + "\n")
	var gotMerge bool
	path := serve(t, &Server{
		Rules: func(context.Context) ([]byte, error) {
			return append([]byte(nil), stored...), nil
		},
		SetRules: func(_ context.Context, data []byte, merge bool) (SetResult, error) {
			gotMerge = merge
			stored = append([]byte(nil), data...)
			if merge {
				return SetResult{Groups: 2, Added: 1, Updated: 1, Merged: true}, nil
			}
			return SetResult{Groups: 1}, nil
		},
	})

	got, err := Rules(path)
	if err != nil || string(got) != string(stored) {
		t.Fatalf("Rules = %q, %v, want %q", got, err, stored)
	}

	replaced := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"WeChat","enabled":true,"features":{"transcribe":true,"translate":false,"rewrite":true}}]}` + "\n")
	res, err := SetRules(path, replaced, false)
	if err != nil || gotMerge || res != (SetResult{Groups: 1}) {
		t.Fatalf("SetRules(replace) = %+v, %v, merge=%v", res, err, gotMerge)
	}
	if got, err := Rules(path); err != nil || string(got) != string(replaced) {
		t.Errorf("after replace: %q, %v", got, err)
	}

	patch := []byte(`{"version":1,"groups":[{"id":"g-safari","name":"Safari","enabled":true,"features":{"transcribe":true,"translate":false,"rewrite":true}}]}` + "\n")
	res, err = SetRules(path, patch, true)
	if err != nil || !gotMerge || res != (SetResult{Groups: 2, Added: 1, Updated: 1, Merged: true}) {
		t.Fatalf("SetRules(merge) = %+v, %v, merge=%v", res, err, gotMerge)
	}
}

func TestRulesFailures(t *testing.T) {
	missing := filepath.Join(t.TempDir(), SocketName)
	if _, err := Rules(missing); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("Rules without app: %v, want ErrUnavailable", err)
	}
	if _, err := SetRules(missing, []byte("{}"), false); !errors.Is(err, ErrUnavailable) {
		t.Fatalf("SetRules without app: %v, want ErrUnavailable", err)
	}

	called := false
	path := serve(t, &Server{
		Rules: func(context.Context) ([]byte, error) { return nil, errors.New("could not read rules") },
		SetRules: func(context.Context, []byte, bool) (SetResult, error) {
			called = true
			return SetResult{}, errors.New("App enhancement is being edited in Voxt")
		},
	})
	if _, err := Rules(path); err == nil || err.Error() != "could not read rules" || errors.Is(err, ErrUnavailable) {
		t.Errorf("Rules app error: %v", err)
	}
	if _, err := SetRules(path, make([]byte, MaxBytes+1), false); err == nil || !strings.Contains(err.Error(), "larger than 1 MB") {
		t.Errorf("oversize: %v", err)
	}
	if called {
		t.Error("oversize payload reached the server")
	}
	if _, err := SetRules(path, []byte(`{"version":1,"groups":[]}`), false); err == nil || err.Error() != "App enhancement is being edited in Voxt" || errors.Is(err, ErrUnavailable) {
		t.Errorf("SetRules app error: %v", err)
	}

	// A server without handlers refuses both ops.
	emptySrv := serve(t, &Server{})
	if _, err := Rules(emptySrv); err == nil || err.Error() != "bad request" {
		t.Errorf("Rules on empty server: %v", err)
	}
	if _, err := SetRules(emptySrv, []byte(`{}`), false); err == nil || err.Error() != "bad request" {
		t.Errorf("SetRules on empty server: %v", err)
	}
}

func TestServerRefusesBadRequests(t *testing.T) {
	path := serve(t, &Server{
		Rules: func(context.Context) ([]byte, error) {
			t.Error("Rules called for a bad request")
			return nil, nil
		},
		SetRules: func(context.Context, []byte, bool) (SetResult, error) {
			t.Error("SetRules called for a bad request")
			return SetResult{}, nil
		},
	})
	cases := []struct {
		payload string
		want    string
	}{
		{"not json\n", "bad request"},
		{`{"op":"unknown","bytes":0}` + "\n", "bad request"},
		{`{"op":"rules","bytes":1}` + "\n", "bad request"},
		{`{"op":"rules","bytes":0,"merge":true}` + "\n", "bad request"},
		{`{"op":"set-rules","bytes":-1}` + "\n", "bad request"},
		{`{"op":"set-rules","bytes":99999999}` + "\n", "larger than 1 MB"},
		{`{"op":"set-rules","bytes":50}` + "\n" + "short", "ended early"},
	}
	for _, tc := range cases {
		conn, err := historyapi.Dial(path)
		if err != nil {
			t.Fatal(err)
		}
		conn.Write([]byte(tc.payload))
		switch c := conn.(type) {
		case *net.UnixConn:
			c.CloseWrite()
		case *net.TCPConn:
			c.CloseWrite()
		}
		var b bytes.Buffer
		b.ReadFrom(conn)
		conn.Close()
		if !strings.Contains(b.String(), tc.want) {
			t.Errorf("%q: reply %q, want %q", tc.payload, b.String(), tc.want)
		}
	}
}
