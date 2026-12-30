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

// While another client holds the desktop, the gateway closes a new connection
// with this code. After a disconnect it cleans up before it frees the place.
const (
	placeTaken websocket.StatusCode = 4001
	placeWait                       = 2 * time.Second
)

var placeRetryWait = 100 * time.Millisecond // tests change it

// What Dial returns for a gateway that runs and does not serve this client.
var (
	ErrTooOld = errors.New("this gateway is too old for this client: update the gateway")
	ErrInUse  = errors.New("another client uses this gateway")
)

// Client is one connection to a gateway.
type Client struct {
	conn   *websocket.Conn
	events chan Event
	cancel context.CancelFunc
	calls  bool // the gateway uses this client's screen

	mu  sync.Mutex // guards err
	err error
}

// Dial connects to a gateway on this computer, for example
// ws://127.0.0.1:8900/ws. It refuses other hosts: the gateway acts on a
// screen, so it belongs beside that screen. calls: the caller answers call events,
// which a gateway sends if it has no screen of its own.
func Dial(ctx context.Context, endpoint string, calls bool) (*Client, error) {
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, fmt.Errorf("sglive: %q is not a ws:// address on this computer: %w", endpoint, err)
	}
	if ip := net.ParseIP(u.Hostname()); u.Scheme != "ws" || (u.Hostname() != "localhost" && (ip == nil || !ip.IsLoopback())) {
		return nil, fmt.Errorf("sglive: %q is not a ws:// address on this computer", endpoint)
	}
	hctx, done := context.WithTimeout(ctx, dialTimeout)
	defer done()
	for start := time.Now(); ; {
		c, err := open(ctx, hctx, endpoint, calls)
		if err == nil {
			return c, nil
		}
		if websocket.CloseStatus(err) != placeTaken {
			return nil, fmt.Errorf("sglive: %w", err)
		}
		if time.Since(start) > placeWait {
			return nil, fmt.Errorf("sglive: %w", ErrInUse)
		}
		select {
		case <-time.After(placeRetryWait):
		case <-hctx.Done():
			return nil, fmt.Errorf("sglive: %w", hctx.Err())
		}
	}
}

// open connects once. The handshake ends with hctx, the connection does not.
func open(ctx, hctx context.Context, endpoint string, calls bool) (*Client, error) {
	conn, _, err := websocket.Dial(hctx, endpoint, &websocket.DialOptions{HTTPClient: &http.Client{
		// Its own transport: a system proxy must not see a loopback connection.
		Transport: &http.Transport{},
		// A redirect could lead to another host.
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}})
	if err != nil {
		return nil, err
	}
	conn.SetReadLimit(readLimit)
	rctx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	c := &Client{conn: conn, events: make(chan Event, 64), cancel: cancel}
	first, err := c.next(hctx)
	if err == nil && first.Type != "ready" {
		// Without ready it does not send ended either, and no request would end.
		err = ErrTooOld
	}
	if err == nil {
		// On the desktop a click stops the task, except a click on this process's
		// windows while a confirmation is open: that is how the user answers it.
		hello := map[string]any{"type": "hello", "pid": os.Getpid(), "frames": false}
		if c.calls = calls && first.Screen == "client"; c.calls {
			hello["screen"] = true
		}
		err = c.write(hctx, hello)
	}
	if err != nil {
		_ = c.Close() // err is the one to report
		return nil, err
	}
	go c.read(rctx)
	return c, nil
}

// Calls reports whether the gateway uses this client's screen, through call events.
func (c *Client) Calls() bool { return c.calls }

// Events gives the gateway's events in order, without the frames. It closes when
// the connection ends; Err then says why. The caller must keep reading.
func (c *Client) Events() <-chan Event { return c.events }

// Err is why the connection ended, nil after Close.
func (c *Client) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}

// SendText sends one request. Its events carry id, and the last one is ended. A
// request sent while a task runs replaces it. app is where the user made it: a
// gateway without a screen of its own does not see that. The gateway remembers
// only what was said and done under the same conversation.
func (c *Client) SendText(ctx context.Context, id, text, app, conversation string) error {
	message := map[string]any{"type": "text", "id": id, "text": text}
	if conversation != "" {
		message["conversation"] = conversation
	}
	if c.calls {
		message["app"] = app
	}
	return c.write(ctx, message)
}

// CallResult answers the call callID, once.
func (c *Client) CallResult(ctx context.Context, callID string, output any) error {
	message := map[string]any{"type": "call_result", "call_id": callID, "output": output}
	if look, ok := output.(Look); ok {
		message["image"] = look.JPEG
	}
	return c.write(ctx, message)
}

// Confirm answers the confirmation id (Ask.ID), so an answer to an earlier one
// never approves a later action.
func (c *Client) Confirm(ctx context.Context, id int, ok bool) error {
	return c.write(ctx, map[string]any{"type": "confirm", "id": id, "ok": ok})
}

// Answer answers the question id (Ask.ID). If the text replaces the task
// ("new task: ..."), it is a request with the id request (Turn.Answered).
func (c *Client) Answer(ctx context.Context, id int, request, text string) error {
	return c.write(ctx, map[string]any{"type": "question_response", "id": id, "request": request, "text": text})
}

// Composing says whether the user speaks or types the next request. The running
// task does nothing meanwhile.
func (c *Client) Composing(ctx context.Context, on bool) error {
	return c.write(ctx, map[string]any{"type": "composing", "on": on})
}

// Stop stops everything, in any state.
func (c *Client) Stop(ctx context.Context) error {
	return c.write(ctx, map[string]any{"type": "stop"})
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

func (c *Client) next(ctx context.Context) (Event, error) {
	// A model_call names the model request with a string, unrelated to the card's numeric event IDs.
	var message struct {
		Event
		ID json.RawMessage `json:"id"`
	}
	_, data, err := c.conn.Read(ctx)
	if err == nil {
		if err = json.Unmarshal(data, &message); err == nil && message.ID != nil && message.Type != "model_call" {
			err = json.Unmarshal(message.ID, &message.Event.ID)
		}
		if err != nil {
			err = fmt.Errorf("sglive: unreadable event: %w", err)
		}
	}
	return message.Event, err
}

func (c *Client) read(ctx context.Context) {
	defer close(c.events)
	for {
		e, err := c.next(ctx)
		if err != nil {
			if ctx.Err() == nil {
				c.mu.Lock()
				c.err = err
				c.mu.Unlock()
				_ = c.conn.CloseNow() // the read error is the one to report
			}
			return
		}
		if e.Type == "frame" || e.Type == "model_call" {
			continue
		}
		select {
		case c.events <- e:
		case <-ctx.Done():
			return
		}
	}
}
