// Package sglive is a client of the SGLive gateway (examples/sglive), which
// runs next to the screen it works on and takes one connection at /ws.
package sglive

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/coder/websocket"
)

// Older gateways still send frames, and one may arrive before hello is read.
// A base64 JPEG of a whole screen can exceed the default of 32 KiB.
const readLimit = 32 << 20

const (
	dialTimeout  = 5 * time.Second
	writeTimeout = 5 * time.Second
)

// ErrConfirming refuses a request while the gateway waits for an answer: the
// gateway would read the text as that answer.
var ErrConfirming = errors.New("sglive: answer the confirmation first")

// ErrNotConfirming refuses an answer to a confirmation that is no longer open.
var ErrNotConfirming = errors.New("sglive: this confirmation is not open")

// Update is one event and the state it leads to.
type Update struct {
	Event Event
	State State
	// Ended: the event ended the request sent last.
	Ended bool
	// Resumed: that request did not start, and the task before it runs on.
	Resumed bool
}

// Client is one connection to a gateway.
type Client struct {
	conn    *websocket.Conn
	updates chan Update
	cancel  context.CancelFunc

	mu    sync.Mutex // guards state, and keeps it in step with the order of the writes
	state State
	err   error
}

// Dial connects to a gateway on this computer, for example
// ws://127.0.0.1:8900/ws. It refuses other hosts: the gateway acts on a
// screen, so it belongs beside that screen.
func Dial(ctx context.Context, endpoint string) (*Client, error) {
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, fmt.Errorf("sglive: %q is not a ws:// address on this computer: %w", endpoint, err)
	}
	if ip := net.ParseIP(u.Hostname()); u.Scheme != "ws" || (u.Hostname() != "localhost" && (ip == nil || !ip.IsLoopback())) {
		return nil, fmt.Errorf("sglive: %q is not a ws:// address on this computer", endpoint)
	}
	hctx, done := context.WithTimeout(ctx, dialTimeout)
	defer done()
	conn, _, err := websocket.Dial(hctx, endpoint, &websocket.DialOptions{HTTPClient: &http.Client{
		// Its own transport: a system proxy must not see a loopback connection.
		Transport: &http.Transport{},
		// A redirect could lead to another host.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}})
	if err != nil {
		return nil, fmt.Errorf("sglive: %w", err)
	}
	conn.SetReadLimit(readLimit)
	rctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	c := &Client{conn: conn, updates: make(chan Update, 64), cancel: cancel}
	// On the desktop a click stops the task, except a click on this process's
	// windows while a confirmation is open: that is how the user answers it.
	if err := c.write(ctx, map[string]any{"type": "hello", "pid": os.Getpid(), "frames": false}); err != nil {
		_ = c.Close() // err is the one to report
		return nil, fmt.Errorf("sglive: %w", err)
	}
	go c.read(rctx)
	return c, nil
}

// Updates gives the gateway's events in order, without the frames. It closes
// when the connection ends; Err then says why. The caller must keep reading.
func (c *Client) Updates() <-chan Update { return c.updates }

// State is where the request sent last stands now. An Update still in the
// channel carries an older state.
func (c *Client) State() State {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.state
}

// Err is why the connection ended, nil after Close.
func (c *Client) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}

// SendText sends one request. A request sent while a task runs replaces it.
func (c *Client) SendText(ctx context.Context, text string) error {
	text = strings.TrimSpace(text)
	if text == "" {
		return errors.New("sglive: empty request")
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state.Phase == Confirming {
		return ErrConfirming
	}
	if err := c.write(ctx, map[string]any{"type": "text", "text": text}); err != nil {
		return err
	}
	c.state.sent()
	return nil
}

// Confirm answers the open confirmation; id is its State.ConfirmID, so an
// answer to an earlier question never approves a later action.
func (c *Client) Confirm(ctx context.Context, id int, ok bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.state.Phase != Confirming || c.state.ConfirmID != id {
		return ErrNotConfirming
	}
	if err := c.write(ctx, map[string]any{"type": "confirm", "id": id, "ok": ok}); err != nil {
		return err
	}
	c.state.enter(task{phase: Running})
	return nil
}

// Stop stops everything, in any state. The gateway answers with a stopped
// event.
func (c *Client) Stop(ctx context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.write(ctx, map[string]any{"type": "stop"}); err != nil {
		return err
	}
	c.state.stops++
	return nil
}

// Close ends the connection. A gateway that works on the desktop then stops
// its task; one that works in its own browser lets it run, so call Stop first.
func (c *Client) Close() error {
	c.cancel()
	return c.conn.CloseNow()
}

func (c *Client) write(ctx context.Context, message map[string]any) error {
	data, err := json.Marshal(message)
	if err != nil {
		return err
	}
	ctx, done := context.WithTimeout(ctx, writeTimeout)
	defer done()
	return c.conn.Write(ctx, websocket.MessageText, data)
}

func (c *Client) read(ctx context.Context) {
	defer close(c.updates)
	for {
		_, data, err := c.conn.Read(ctx)
		if err == nil {
			var e Event
			if err = json.Unmarshal(data, &e); err == nil {
				if e.Type == "frame" {
					continue
				}
				c.mu.Lock()
				routing := c.state.Phase == Routing
				u := Update{Event: e, Ended: c.state.Apply(e)}
				u.State = c.state
				u.Resumed = routing && e.Type != "task" && (u.State.Phase == Running || u.State.Phase == Confirming)
				c.mu.Unlock()
				select {
				case c.updates <- u:
					continue
				case <-ctx.Done():
					return
				}
			}
			err = fmt.Errorf("sglive: unreadable event: %w", err)
		}
		if ctx.Err() == nil {
			c.mu.Lock()
			c.err = err
			c.mu.Unlock()
			_ = c.conn.CloseNow() // the read error is the one to report
		}
		return
	}
}
