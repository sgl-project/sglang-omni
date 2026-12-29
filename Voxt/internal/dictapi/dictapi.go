// Package dictapi is the socket of `Voxt dictionary import`
// (docs/dictionary-import.md): the command sends a dictionary file's
// name and bytes to the running app, which merges its terms as
// Dictionary → Import… does and answers with the counts. The command
// reads the file itself, so the app needs no access to the user's
// folders; this package only carries the request and the answer.
// `Voxt dictionary notes` reads and replaces the personal dictionary's
// Markdown the same way.
package dictapi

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

// SocketName names the private socket or Windows endpoint file in the data folder.
const SocketName = "dictionary.sock"

// The ops of a request: OpImport merges a file's terms, OpNotes answers
// with the personal dictionary's Markdown, OpSetNotes replaces it with
// the bytes that follow.
const (
	OpImport   = "import"
	OpNotes    = "notes"
	OpSetNotes = "set-notes"
)

// MaxBytes bounds a file: dict.MaxImportRows terms of a few hundred
// bytes each fit well within it.
const MaxBytes = 8 << 20

// MaxNotesBytes bounds the personal dictionary: it goes into every
// language model prompt.
const MaxNotesBytes = 1 << 20

// lineTimeout bounds reading the request line and the file, and writing
// the answer; clientWait how long the command waits for the answer (an
// import of the largest file takes well under it).
const (
	lineTimeout = 30 * time.Second
	clientWait  = 2 * time.Minute
	maxRequest  = 4 << 10
)

// ErrUnavailable: no socket to reach (Voxt is not running).
var ErrUnavailable = errors.New("dictapi: unavailable")

// Request is the command's one line; Bytes of the file follow it.
type Request struct {
	Op string `json:"op"`
	// Name is the file's base name: its extension picks the format, as
	// in Dictionary → Import… (.json a Voxt 1.x export, .txt text, else CSV).
	Name   string `json:"name"`
	Bytes  int64  `json:"bytes"`
	DryRun bool   `json:"dry_run,omitempty"` // count, save nothing
}

// Result is what an import did, or would do with DryRun.
type Result struct {
	Added   int  `json:"added"`
	Updated int  `json:"updated"`
	Skipped int  `json:"skipped"` // rows without a usable term
	DryRun  bool `json:"dry_run,omitempty"`
}

type reply struct {
	Result *Result `json:"result,omitempty"`
	// Notes answers OpNotes with the Markdown and OpSetNotes with what was saved.
	Notes *string `json:"notes,omitempty"`
	Error string  `json:"error,omitempty"`
}

// Server answers one connection at a time, in the app's process: two
// imports never merge at once.
type Server struct {
	// Import merges the file's terms (or counts them, with dryRun).
	Import func(ctx context.Context, name string, data []byte, dryRun bool) (Result, error)
	// Notes returns the personal dictionary's Markdown; SetNotes replaces it.
	Notes    func(ctx context.Context) (string, error)
	SetNotes func(ctx context.Context, text string) error
}

// Serve answers connections until ctx ends; ln closes then.
func (s *Server) Serve(ctx context.Context, ln net.Listener) error {
	stop := context.AfterFunc(ctx, func() { ln.Close() })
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
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(ctx, func() { conn.Close() })
	defer stop()
	conn.SetDeadline(time.Now().Add(lineTimeout))
	send := func(r reply) {
		conn.SetWriteDeadline(time.Now().Add(lineTimeout))
		enc := json.NewEncoder(conn)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(r) // the client reports a missing or partial response as a connection failure
	}
	br := bufio.NewReaderSize(conn, maxRequest)
	line, err := br.ReadSlice('\n')
	if err != nil {
		return
	}
	var req Request
	if json.Unmarshal(line, &req) != nil || req.Bytes < 0 {
		send(reply{Error: "bad request"})
		return
	}
	limit := int64(MaxBytes)
	switch {
	case req.Op == OpImport && s.Import != nil:
	case req.Op == OpSetNotes && s.SetNotes != nil:
		limit = MaxNotesBytes
	case req.Op == OpNotes && s.Notes != nil && req.Bytes == 0:
		text, err := s.Notes(ctx)
		if err != nil {
			send(reply{Error: err.Error()})
			return
		}
		send(reply{Notes: &text})
		return
	default:
		send(reply{Error: "bad request"})
		return
	}
	if req.Bytes > limit {
		send(reply{Error: tooLarge(limit)})
		return
	}
	data := make([]byte, req.Bytes)
	if _, err := io.ReadFull(br, data); err != nil {
		send(reply{Error: "the file ended early"})
		return
	}
	if req.Op == OpSetNotes {
		text := string(data)
		if err := s.SetNotes(ctx, text); err != nil {
			send(reply{Error: err.Error()})
			return
		}
		send(reply{Notes: &text})
		return
	}
	res, err := s.Import(ctx, req.Name, data, req.DryRun)
	if err != nil {
		send(reply{Error: err.Error()})
		return
	}
	res.DryRun = req.DryRun
	send(reply{Result: &res})
}

func tooLarge(limit int64) string {
	if limit < 1<<20 {
		return fmt.Sprintf("the file is larger than %d KB", limit>>10)
	}
	return fmt.Sprintf("the file is larger than %d MB", limit>>20)
}

// Import sends the file name and data to the app at path and returns
// what the import did.
func Import(path, name string, data []byte, dryRun bool) (Result, error) {
	if len(data) > MaxBytes {
		return Result{}, errors.New(tooLarge(MaxBytes))
	}
	r, err := exchange(path, Request{Op: OpImport, Name: name, DryRun: dryRun}, data)
	switch {
	case err != nil:
		return Result{}, err
	case r.Result == nil:
		return Result{}, errors.New("unexpected answer from Voxt: no result")
	}
	return *r.Result, nil
}

// Notes returns the personal dictionary's Markdown from the app at path.
func Notes(path string) (string, error) {
	return notes(path, Request{Op: OpNotes}, nil)
}

// SetNotes replaces the personal dictionary's Markdown in the app at path.
func SetNotes(path string, data []byte) error {
	if len(data) > MaxNotesBytes {
		return errors.New(tooLarge(MaxNotesBytes))
	}
	_, err := notes(path, Request{Op: OpSetNotes}, data)
	return err
}

func notes(path string, req Request, data []byte) (string, error) {
	r, err := exchange(path, req, data)
	switch {
	case err != nil:
		return "", err
	case r.Notes == nil:
		return "", errors.New("unexpected answer from Voxt: no notes")
	}
	return *r.Notes, nil
}

// exchange sends req and the data after it to the app at path and
// returns its answer; the app's error comes back as the error.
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
	conn.SetDeadline(time.Now().Add(clientWait))
	if _, err := conn.Write(append(head, '\n')); err != nil {
		return reply{}, fmt.Errorf("the connection to Voxt broke: %v", err)
	}
	// An empty file has no body to send: the app may answer and close after
	// the header, and a write to the closed socket fails with a broken pipe.
	if len(data) > 0 {
		if _, err := conn.Write(data); err != nil {
			return reply{}, fmt.Errorf("the connection to Voxt broke: %v", err)
		}
	}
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
