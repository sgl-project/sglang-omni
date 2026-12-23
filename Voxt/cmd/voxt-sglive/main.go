// Command voxt-sglive sends requests to an SGLive gateway on this computer
// and prints what it does. The app uses the same client (docs/sglive.md).
package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

func main() {
	url := flag.String("url", "ws://127.0.0.1:8900/ws", "the gateway's WebSocket")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "voxt-sglive [-url ws://127.0.0.1:8900/ws]\nOne request a line. y or n answers a confirmation, stop or Ctrl-C stops the task.")
		flag.PrintDefaults()
	}
	flag.Parse()
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	if err := run(context.Background(), *url, os.Stdin, os.Stdout, interrupts); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// run reads commands until the input ends and the last request is over. A
// request sent while a task runs replaces it. An interrupt stops the task and
// quits.
func run(ctx context.Context, url string, in io.Reader, out io.Writer, interrupts <-chan os.Signal) error {
	client, err := sglive.Dial(ctx, url)
	if err != nil {
		return err
	}
	defer client.Close()
	quit := make(chan struct{})
	defer close(quit)
	lines := make(chan string)
	go func() {
		defer close(lines)
		for scan := bufio.NewScanner(in); scan.Scan(); {
			select {
			case lines <- strings.TrimSpace(scan.Text()):
			case <-quit:
				return
			}
		}
	}()
	quitting, ended := false, 0 // ended: the last request whose end was printed
	for {
		state := client.State()
		if lines == nil && state.Phase == sglive.Confirming { // nobody is left to answer
			if err := client.Confirm(ctx, state.ConfirmID, false); err != nil {
				return err
			}
		}
		if lines == nil && state.Request == ended {
			return nil
		}
		select {
		case line, ok := <-lines:
			if !ok {
				lines = nil
				continue
			}
			if err := command(ctx, client, line); errors.Is(err, sglive.ErrConfirming) {
				fmt.Fprintln(out, "answer y or n, or stop")
			} else if err != nil {
				return err
			}
		case <-interrupts:
			quitting = true
			if err := client.Stop(ctx); err != nil {
				return err
			}
		case update, ok := <-client.Updates():
			if !ok {
				return fmt.Errorf("the gateway closed the connection: %w", client.Err())
			}
			print(out, update)
			if update.Ended {
				ended = update.State.Request
			}
			if quitting && update.Event.Type == "stopped" {
				return nil
			}
		}
	}
}

func command(ctx context.Context, client *sglive.Client, line string) error {
	state := client.State()
	switch {
	case line == "":
		return nil
	case line == "stop":
		return client.Stop(ctx)
	case state.Phase == sglive.Confirming && (line == "y" || line == "n"):
		return client.Confirm(ctx, state.ConfirmID, line == "y")
	default:
		return client.SendText(ctx, line)
	}
}

func print(out io.Writer, u sglive.Update) {
	e := u.Event
	var detail string
	switch e.Type {
	case "task":
		detail = e.Route + ": " + e.Text
	case "action", "declined":
		detail = e.ActionText()
	case "confirm_request":
		detail = e.ActionText() + "? y or n"
	case "done":
		detail = e.Answer
	case "error":
		detail = e.Message
	case "stopped":
		detail = e.Reason
	case "dictation":
		detail = map[bool]string{true: "on", false: "off"}[e.On]
	default:
		if e.Text == "" && !u.Ended {
			return // for the page: phase, action_started and others
		}
		detail = e.Text
	}
	fmt.Fprintf(out, "%s %s\n", e.Type, detail)
	if u.Ended {
		fmt.Fprintln(out, "-- ended")
	}
}
