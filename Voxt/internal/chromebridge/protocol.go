// Package chromebridge lets the tasks that the user approved use pages in
// their own Chrome. The extension starts the host, which listens on a local
// socket for two kinds of connection: Voxt says which task may use which
// site, and the task's plugin works on the pages of that one site.
package chromebridge

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

const (
	// version is that of the messages. The extension says its own.
	version    = 2
	maxRequest = 512 << 10
	maxReply   = 4 << 20

	socketFile = "bridge.sock"
	// controlFile holds the word that a control connection starts with. Tasks
	// cannot read this folder.
	controlFile = "control"
)

var (
	errInvalid = errors.New("invalid Chrome bridge message")
	extension  = regexp.MustCompile(`^[a-p]{32}$`)
	name       = regexp.MustCompile(`^[\w-]{8,64}$`) // of a session or an account
	// What changes or tells what a page holds needs a grant that has not
	// ended. The rest only serves the next question to the user.
	granted = []string{"read", "act"}
	helping = []string{"probe", "settled", "forget", "facts", "preview"}
)

// order is a line of a control connection.
type order struct {
	Token   string `json:"token"`
	Method  string `json:"method"` // "status", "grant", "end" or "revoke"
	Session string `json:"session,omitempty"`
	Origin  string `json:"origin,omitempty"`
	Account string `json:"account,omitempty"`
}

// request is a line of a work connection, whose first one names the session
// and the origin, and what the extension gets of it.
type request struct {
	ID      string          `json:"id,omitempty"`
	Session string          `json:"session,omitempty"`
	Origin  string          `json:"origin,omitempty"`
	Action  string          `json:"action,omitempty"` // "open", "where", "show", "call" or, to the extension only, "close"
	URL     string          `json:"url,omitempty"`
	Name    string          `json:"name,omitempty"` // a function of browser-world.js
	Args    json.RawMessage `json:"args,omitempty"`
}

// reply answers both kinds of line. From the extension it has the ID of the
// request, and its first message has Version and Account only.
type reply struct {
	ID      string          `json:"id,omitempty"`
	OK      bool            `json:"ok"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   string          `json:"error,omitempty"`
	Account string          `json:"account,omitempty"`
	Version int             `json:"version,omitempty"`
}

func parse(line []byte, into any) error {
	d := json.NewDecoder(bytes.NewReader(line))
	d.DisallowUnknownFields()
	if d.Decode(into) != nil || d.Decode(&struct{}{}) != io.EOF {
		return errInvalid
	}
	return nil
}

func validOrigin(origin string) bool {
	u, err := url.Parse(origin)
	return err == nil && u.Scheme == "https" && u.Hostname() != "" && origin == "https://"+strings.ToLower(u.Host)
}

// check tells whether the extension may get r for a page of origin, and
// whether that needs a grant that has not ended.
func (r request) check(origin string) (needsGrant bool, err error) {
	switch {
	case r.ID != "" || r.Session != "" || r.Origin != "":
	case r.Action == "where" && r.URL == "" && r.Name == "" && r.Args == nil:
		return false, nil
	case r.Action == "show" && r.URL == "" && r.Name == "" && r.Args == nil:
		return true, nil
	case r.Action == "open" && r.Name == "" && r.Args == nil && len(r.URL) <= 8192 && !strings.ContainsAny(r.URL, "\\\t\r\n "):
		if u, err := url.Parse(r.URL); err == nil && u.User == nil && u.Scheme+"://"+u.Host == origin {
			return true, nil
		}
	case r.Action == "call" && r.URL == "":
		if slices.Contains(granted, r.Name) {
			return true, nil
		} else if slices.Contains(helping, r.Name) {
			return false, nil
		}
	}
	return false, errInvalid
}

// Chrome's frames have the length in the byte order of the machine.
func readFrame(in io.Reader) ([]byte, error) {
	var n uint32
	if err := binary.Read(in, binary.NativeEndian, &n); err != nil {
		return nil, err
	}
	if n == 0 || n > maxReply {
		return nil, errInvalid
	}
	b := make([]byte, n)
	_, err := io.ReadFull(in, b)
	return b, err
}

func writeFrame(out io.Writer, r request) error {
	b, err := json.Marshal(r)
	if err != nil {
		return err
	}
	_, err = out.Write(append(binary.NativeEndian.AppendUint32(nil, uint32(len(b))), b...))
	return err
}

// NewSession is a name for the pages of one task that nobody can guess.
func NewSession() string { return rand.Text() }

// Dir is where the host keeps its socket.
func Dir() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil || !filepath.IsAbs(home) || home == "/" {
		return "", errors.New("missing user directory")
	}
	return filepath.Join(home, "Library", "Application Support", "Voxt", "ChromeBridge"), nil
}
