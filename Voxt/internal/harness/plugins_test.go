package harness

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestPluginListPages(t *testing.T) {
	s := fake(t, func(cfg *Config) { cfg.Approve = true })
	for _, input := range []string{`{"action":"list_plugins"}`, `{"action":"list_plugins","limit":100,"offset":25}`} {
		say(t, s, "plugin "+input)
		now := until(t, s, "page", func(n Snapshot) bool { return rested(n) || n.State == Asking })
		if now.Result != "allowed-once" || len(now.Asks) != 0 {
			t.Fatalf("page: %+v", now)
		}
	}
	say(t, s, `plugin {"action":"install_bundle","target":"example"}`)
	now := until(t, s, "installation", func(n Snapshot) bool { return rested(n) || n.State == Asking })
	if len(now.Asks) != 1 {
		t.Fatalf("installation: %+v", now)
	}
}

func TestOnlyPluginListPages(t *testing.T) {
	for _, input := range []string{
		`{}`, `{"action":"set_plugin"}`, `{"action":"send_email"}`, `{"action":"unknown"}`,
		`{"action":"list_plugins","command":"send"}`, `{"action":"list_plugins","sandbox_permissions":"danger-full-access"}`,
		`{"action":"install_bundle","action":"list_plugins"}`, `{"Action":"list_plugins"}`,
		`{"action":"list_plugins","offset":-1}`, `{"action":"list_plugins","limit":0}`, `{"action":"list_plugins","limit":101}`,
		`{"action":"list_plugins","limit":null}`, `{"action":"list_plugins","offset":"25"}`, `{"action":"list_plugins"} {}`,
	} {
		if (Step{Tool: "plugin_manager", Input: input}).ListsPlugins() {
			t.Errorf("accepted %s", input)
		}
	}
	for _, tool := range []string{"send_email", "write", "other"} {
		if (Step{Tool: tool, Input: `{"action":"list_plugins"}`}).ListsPlugins() {
			t.Errorf("accepted %s", tool)
		}
	}
}

func TestPluginListNeedsMatchingCall(t *testing.T) {
	page := Step{ID: "1", sessionID: "main", Tool: "plugin_manager", Input: `{"action":"list_plugins"}`}
	const request = `{"sessionId":"main","callId":"1","toolName":"plugin_manager"}`
	for _, tc := range []struct {
		params string
		steps  []Step
		state  State
		ask    bool
		reject bool
	}{
		{request, []Step{page, page}, Working, false, true},
		{request, nil, Working, false, true},
		{request, []Step{page}, Stopping, false, false},
		{`{"sessionId":"helper","callId":"1","toolName":"plugin_manager"}`, []Step{page}, Working, false, true},
		{`{"sessionId":"main","callId":"1","toolName":"send_email"}`, []Step{page}, Working, false, true},
		{`{"callId":"1","reason":"plugin_manager list_plugins"}`, []Step{page}, Working, true, false},
	} {
		var reply bytes.Buffer
		s := &Session{snap: Snapshot{State: tc.state, Steps: tc.steps}, asks: make(map[string]asked)}
		s.askPermission(&process{conn: newConn(&reply)}, incoming{ID: json.RawMessage("1"), Params: json.RawMessage(tc.params)})
		if (len(s.snap.Asks) == 1) != tc.ask || strings.Contains(reply.String(), "rejected") != tc.reject || (!tc.reject && reply.Len() != 0) {
			t.Errorf("%+v: %s, asks %v", tc, reply.String(), s.snap.Asks)
		}
	}
}
