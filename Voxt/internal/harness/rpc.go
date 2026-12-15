package harness

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync"
)

// maxLine bounds one message: a tool's whole output is in one.
const maxLine = 16 << 20

var errClosed = errors.New("the connection to DeepSeek Harness ended")

// message is a JSON-RPC 2.0 message: a request has an ID and a Method, an
// answer an ID only, a notification a Method only.
type message struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  any             `json:"params,omitempty"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

// incoming is a message as it is read.
type incoming struct {
	ID     json.RawMessage `json:"id"`
	Method string          `json:"method"`
	Params json.RawMessage `json:"params"`
	Error  *rpcError       `json:"error"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

func (e *rpcError) Error() string { return e.Message }

// conn speaks JSON-RPC, one message a line.
type conn struct {
	mu      sync.Mutex
	w       io.Writer
	next    int
	pending map[string]chan error // nil once the connection ended
}

func newConn(w io.Writer) *conn { return &conn{w: w, pending: map[string]chan error{}} }

// read serves r until it ends; handle gets the requests and the
// notifications in order, and must not wait for an answer.
func (c *conn) read(r io.Reader, handle func(incoming)) error {
	lines := bufio.NewScanner(r)
	lines.Buffer(make([]byte, 64<<10), maxLine)
	for lines.Scan() {
		var m incoming
		if json.Unmarshal(lines.Bytes(), &m) != nil {
			continue // a stray line on stdout
		}
		if m.Method != "" {
			handle(m)
			continue
		}
		c.mu.Lock()
		if answered := c.pending[string(m.ID)]; answered != nil {
			delete(c.pending, string(m.ID))
			if m.Error != nil {
				answered <- m.Error
			} else {
				answered <- nil
			}
		}
		c.mu.Unlock()
	}
	c.mu.Lock()
	for _, answered := range c.pending {
		answered <- errClosed
	}
	c.pending = nil
	c.mu.Unlock()
	return lines.Err()
}

func (c *conn) write(m message) error {
	m.JSONRPC = "2.0"
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	_, err = c.w.Write(append(b, '\n'))
	return err
}

// call sends a request and waits for its answer, whose result nobody
// here needs.
func (c *conn) call(ctx context.Context, method string, params any) error {
	answered := make(chan error, 1)
	c.mu.Lock()
	if c.pending == nil {
		c.mu.Unlock()
		return errClosed
	}
	c.next++
	id := strconv.Itoa(c.next)
	c.pending[id] = answered
	err := c.write(message{ID: json.RawMessage(id), Method: method, Params: params})
	c.mu.Unlock()
	if err == nil {
		select {
		case err = <-answered:
		case <-ctx.Done():
			err = context.Cause(ctx)
		}
	}
	if err != nil {
		return fmt.Errorf("%s: %w", method, err)
	}
	return nil
}

// reply answers the request id. A failed write ends the connection, which
// its reader tells.
func (c *conn) reply(id json.RawMessage, result any) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.write(message{ID: id, Result: result})
}

func (c *conn) refuse(id json.RawMessage) {
	c.mu.Lock()
	defer c.mu.Unlock()
	_ = c.write(message{ID: id, Error: &rpcError{Code: -32601, Message: "method not found"}})
}
