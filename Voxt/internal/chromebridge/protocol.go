// Package chromebridge relays a single read-only task to a Chrome extension.
package chromebridge

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	maxRequest = 16 << 10
	maxReply   = 64 << 10
)

var (
	invalid   = errors.New("invalid Chrome bridge message")
	uuid      = regexp.MustCompile(`^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$`)
	extension = regexp.MustCompile(`^[a-p]{32}$`)
)

func requestID() string {
	var b [16]byte
	rand.Read(b[:])
	b[6] = b[6]&15 | 64
	b[8] = b[8]&63 | 128
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}

type request struct {
	ID      string `json:"id"`
	Session string `json:"session"`
	Action  string `json:"action"`
	URL     string `json:"url,omitempty"`
}

type reply struct {
	ID      string  `json:"id"`
	Session string  `json:"session"`
	OK      bool    `json:"ok"`
	Result  *string `json:"result,omitempty"`
	Error   *string `json:"error,omitempty"`
}

// Accept only a flat object. encoding/json alone permits repeated and
// case-insensitive field names, and null where a string was expected.
func fields(b []byte) (map[string]any, error) {
	if !utf8.Valid(b) {
		return nil, invalid
	}
	d := json.NewDecoder(bytes.NewReader(b))
	if tok, _ := d.Token(); tok != json.Delim('{') {
		return nil, invalid
	}
	f := map[string]any{}
	for d.More() {
		tok, err := d.Token()
		k, ok := tok.(string)
		if err != nil || !ok || f[k] != nil || len(f) >= 4 {
			return nil, invalid
		}
		v, err := d.Token()
		if err != nil {
			return nil, invalid
		}
		switch v.(type) {
		case string, bool:
			f[k] = v
		default:
			return nil, invalid
		}
	}
	if tok, _ := d.Token(); tok != json.Delim('}') {
		return nil, invalid
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, invalid
	}
	return f, nil
}

func parse(b []byte) (request, string, error) {
	f, err := fields(b)
	if err != nil {
		return request{}, "", err
	}
	var r request
	r.Session, _ = f["session"].(string)
	r.ID, _ = f["id"].(string)
	r.Action, _ = f["action"].(string)
	if !uuid.MatchString(r.Session) || !uuid.MatchString(r.ID) {
		return request{}, "", invalid
	}
	if r.Action == "close" && len(f) == 3 {
		return r, "", nil
	}
	if r.Action != "open" && r.Action != "read" {
		return request{}, "", invalid
	}
	r.URL, _ = f["url"].(string)
	if len(r.URL) > 4096 || strings.ContainsAny(r.URL, "\\\t\r\n ") {
		return request{}, "", invalid
	}
	u, err := url.Parse(r.URL)
	if err != nil || u.Scheme != "https" || u.User != nil || u.Hostname() == "" || u.Port() != "" && u.Port() != "443" {
		return request{}, "", invalid
	}
	return r, strings.ToLower(u.Hostname()), nil
}

func readReply(in io.Reader) (reply, error) {
	var n uint32
	if err := binary.Read(in, binary.NativeEndian, &n); err != nil {
		return reply{}, err
	}
	if n == 0 || n > maxReply {
		return reply{}, invalid
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(in, b); err != nil {
		return reply{}, err
	}
	f, err := fields(b)
	if err != nil || len(f) != 4 {
		return reply{}, invalid
	}
	var r reply
	r.Session, _ = f["session"].(string)
	r.ID, _ = f["id"].(string)
	ok, valid := f["ok"].(bool)
	if !uuid.MatchString(r.Session) || !uuid.MatchString(r.ID) || !valid {
		return reply{}, invalid
	}
	r.OK = ok
	if ok {
		s, ok := f["result"].(string)
		if !ok {
			return reply{}, invalid
		}
		r.Result = &s
	} else {
		s, ok := f["error"].(string)
		if !ok || len(s) > 1024 {
			return reply{}, invalid
		}
		r.Error = &s
	}
	return r, nil
}

func writeRequest(out io.Writer, r request) error {
	b, err := json.Marshal(r)
	if err != nil || len(b) > maxRequest {
		return invalid
	}
	if err := binary.Write(out, binary.NativeEndian, uint32(len(b))); err != nil {
		return err
	}
	n, err := out.Write(b)
	if err == nil && n != len(b) {
		return io.ErrShortWrite
	}
	return err
}
