// Package appctxapi is the socket of `Voxt app-enhancement rules`
// (docs/app-enhancement-cli.md): the command reads the App enhancement
// rules document as JSON from the running app, or sends a file to replace
// or merge groups without restarting Voxt. The command reads the file
// itself, so the app needs no access to the user's folders; this package
// only carries the request and the answer.
//
// Imports: historyapi.
package appctxapi

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

// SocketName is the socket's name in the default data folder.
const SocketName = "app-enhancement.sock"

// The ops of a request: OpRules answers with the App enhancement rules JSON;
// OpSetRules replaces (or, with Merge, merges) them with the bytes that follow.
const (
	OpRules    = "rules"
	OpSetRules = "set-rules"
)

// MaxBytes bounds an App enhancement rules file: group prompts go into
// language model prompts and the document stays in memory.
const MaxBytes = 1 << 20

const (
	lineTimeout = 30 * time.Second
	clientWait  = 30 * time.Second
	maxRequest  = 4 << 10
)

// ErrUnavailable: no socket to reach (Voxt is not running).
var ErrUnavailable = errors.New("appctxapi: unavailable")

// Request is the command's one JSON line; Bytes of the file follow it.
type Request struct {
	Op    string `json:"op"`
	Bytes int64  `json:"bytes"`
	Merge bool   `json:"merge,omitempty"`
}

// SetResult summarizes a saved App enhancement rules update.
type SetResult struct {
	Groups  int  `json:"groups"`
	Added   int  `json:"added,omitempty"`
	Updated int  `json:"updated,omitempty"`
	Merged  bool `json:"merged,omitempty"`
}

type reply struct {
	Rules  *string    `json:"rules,omitempty"`
	Result *SetResult `json:"result,omitempty"`
	Error  string     `json:"error,omitempty"`
}

// Server answers one connection at a time, in the app's process: two
// command-line updates never race.
type Server struct {
	// Rules returns the current App enhancement rules as formatted JSON.
	Rules func(ctx context.Context) ([]byte, error)
	// SetRules replaces (or, with merge, merges) the App enhancement rules.
	SetRules func(ctx context.Context, data []byte, merge bool) (SetResult, error)
}

// Serve answers connections until ctx ends; ln closes then.
func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	stop := context.AfterFunc(ctx, func() { _ = ln.Close() }) // closing listener wakes Accept on shutdown
	defer stop()
	for {
		conn, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return err
		}
		s.handle(ctx, conn)
	}
}

func (s *Server) handle(ctx context.Context, conn net.Conn) {
	defer conn.Close()
	ctx, cancel := context.WithTimeout(ctx, clientWait)
	defer cancel()
	stop := context.AfterFunc(ctx, func() { _ = conn.Close() }) // closing conn unblocks reads on shutdown
	defer stop()
	_ = conn.SetDeadline(time.Now().Add(lineTimeout)) // deadline is best-effort on closed connections
	send := func(r reply) {
		_ = conn.SetWriteDeadline(time.Now().Add(lineTimeout)) // write failure is caught by Encode below
		enc := json.NewEncoder(conn)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(r) // the client reports a missing or partial response as a connection failure
	}
	// sendAndDrain writes an early error reply and half-closes before draining
	// any unread request body so Windows TCP loopback does not reset the
	// connection before the client reads the error line.
	sendAndDrain := func(r reply) {
		send(r)
		closeWrite(conn)
		_ = conn.SetReadDeadline(time.Now().Add(200 * time.Millisecond))
		_, _ = io.Copy(io.Discard, io.LimitReader(conn, MaxBytes))
	}
	br := bufio.NewReaderSize(conn, maxRequest)
	line, err := br.ReadSlice('\n')
	if err != nil {
		return
	}
	var req Request
	if json.Unmarshal(line, &req) != nil || req.Bytes < 0 {
		sendAndDrain(reply{Error: "bad request"})
		return
	}
	switch {
	case req.Op == OpRules && s.Rules != nil && req.Bytes == 0 && !req.Merge:
		data, err := s.Rules(ctx)
		if err != nil {
			send(reply{Error: err.Error()})
			return
		}
		text := string(data)
		send(reply{Rules: &text})
		return
	case req.Op == OpSetRules && s.SetRules != nil:
	default:
		sendAndDrain(reply{Error: "bad request"})
		return
	}
	if req.Bytes > MaxBytes {
		sendAndDrain(reply{Error: tooLarge(MaxBytes)})
		return
	}
	data := make([]byte, req.Bytes)
	if _, err := io.ReadFull(br, data); err != nil {
		send(reply{Error: "the file ended early"})
		return
	}
	res, err := s.SetRules(ctx, data, req.Merge)
	if err != nil {
		send(reply{Error: err.Error()})
		return
	}
	send(reply{Result: &res})
}

func tooLarge(limit int64) string {
	if limit < 1<<20 {
		return fmt.Sprintf("the file is larger than %d KB", limit>>10)
	}
	return fmt.Sprintf("the file is larger than %d MB", limit>>20)
}

// Rules returns the App enhancement rules JSON from the app at path.
func Rules(path string) ([]byte, error) {
	r, err := exchange(path, Request{Op: OpRules}, nil)
	switch {
	case err != nil:
		return nil, err
	case r.Rules == nil:
		return nil, errors.New("unexpected answer from Voxt: no rules")
	}
	return []byte(*r.Rules), nil
}

// SetRules replaces (or, with merge, merges) the App enhancement rules in
// the app at path.
func SetRules(path string, data []byte, merge bool) (SetResult, error) {
	if len(data) > MaxBytes {
		return SetResult{}, errors.New(tooLarge(MaxBytes))
	}
	r, err := exchange(path, Request{Op: OpSetRules, Merge: merge}, data)
	switch {
	case err != nil:
		return SetResult{}, err
	case r.Result == nil:
		return SetResult{}, errors.New("unexpected answer from Voxt: no result")
	}
	return *r.Result, nil
}

// exchange sends req and the data after it to the app at path and returns
// its answer; the app's error comes back as the error.
func exchange(path string, req Request, data []byte) (reply, error) {
	conn, err := historyapi.Dial(path)
	if err != nil {
		return reply{}, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	defer conn.Close()
	req.Bytes = int64(len(data))
	head, err := json.Marshal(req)
	if err != nil {
		return reply{}, err
	}
	_ = conn.SetDeadline(time.Now().Add(clientWait)) // subsequent read/write catches transport failures
	if _, err := conn.Write(append(head, '\n')); err != nil {
		return reply{}, fmt.Errorf("the connection to Voxt broke: %v", err)
	}
	if len(data) > 0 {
		if _, err := conn.Write(data); err != nil {
			return reply{}, fmt.Errorf("the connection to Voxt broke: %v", err)
		}
	}
	closeWrite(conn)
	line, err := bufio.NewReader(conn).ReadBytes('\n')
	if err != nil {
		return reply{}, fmt.Errorf("the connection to Voxt broke: %v", err)
	}
	var r reply
	if err := json.Unmarshal(line, &r); err != nil {
		return reply{}, fmt.Errorf("unexpected answer from Voxt: %v", err)
	}
	if r.Error != "" {
		return reply{}, errors.New(r.Error)
	}
	return r, nil
}

func closeWrite(conn net.Conn) {
	if cw, ok := conn.(interface{ CloseWrite() error }); ok {
		_ = cw.CloseWrite()
	}
}
