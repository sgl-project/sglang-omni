package sglive

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"time"
)

// mostSpeech is far more than one utterance: 16 MB are 8 minutes.
const mostSpeech = 16 << 20

// mostWords is far more than one spoken request.
const mostWords = 64 << 10

// earsLimit is a little less than the gateway waits (ModelClient of
// gateway/session/gateway.py), so that it gets an answer. Tests replace it.
var earsLimit = 55 * time.Second

// Recognize turns the WAV file of an utterance into its text; "" when nobody
// speaks. words are what the gateway wants to be spelled right.
type Recognize func(ctx context.Context, wav []byte, words string) (string, error)

// Polish cleans up the words of a spoken request.
type Polish func(ctx context.Context, words string) (string, error)

// Ears is the transcription address of one gateway. The path of the address is a
// secret, so that no other program on this Mac can use the recognizer.
type Ears struct {
	Address string
	server  *http.Server
}

// Listen opens an address on this Mac only. log takes what went wrong.
func Listen(recognize Recognize, polish Polish, log func(level, message string)) (*Ears, error) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return nil, fmt.Errorf("sglive: listen for speech: %w", err)
	}
	base := "/" + rand.Text() + rand.Text() + "/v1"
	mux := http.NewServeMux()
	mux.HandleFunc("POST "+base+"/audio/transcriptions", func(w http.ResponseWriter, r *http.Request) {
		wav, words, err := readSpeech(w, r)
		if err != nil {
			log("warning", "SGLive sent speech that Voxt cannot read: "+err.Error())
			http.Error(w, "unreadable", http.StatusBadRequest)
			return
		}
		ctx, done := context.WithTimeout(r.Context(), earsLimit)
		defer done()
		text, err := recognize(ctx, wav, words)
		switch {
		case r.Context().Err() != nil: // the gateway does not want it any more
		case err != nil:
			log("warning", "speech for SGLive was not recognized: "+err.Error())
			status := http.StatusServiceUnavailable
			if ctx.Err() != nil {
				status = http.StatusGatewayTimeout // the gateway sends any other 5xx twice more
			}
			http.Error(w, "not recognized", status)
		default:
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]string{"text": text}) // the gateway can be gone
		}
	})
	mux.HandleFunc("POST "+base+"/polish", func(w http.ResponseWriter, r *http.Request) {
		var said struct {
			Text string `json:"text"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, mostWords)).Decode(&said); err != nil {
			http.Error(w, "unreadable", http.StatusBadRequest)
			return
		}
		ctx, done := context.WithTimeout(r.Context(), earsLimit)
		defer done()
		text, err := polish(ctx, said.Text)
		if err != nil {
			if r.Context().Err() == nil {
				log("warning", "a request for SGLive was not polished") // the error can quote the words
			}
			text = said.Text
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]string{"text": text}) // the gateway can be gone
	})
	e := &Ears{Address: "http://" + listener.Addr().String() + base, server: &http.Server{Handler: mux, ReadHeaderTimeout: earsLimit}}
	go func() { _ = e.server.Serve(listener) }() // until Close
	return e, nil
}

// Close ends the address and what is being recognized.
func (e *Ears) Close() { _ = e.server.Close() }

func readSpeech(w http.ResponseWriter, r *http.Request) (wav []byte, words string, err error) {
	r.Body = http.MaxBytesReader(w, r.Body, mostSpeech)
	if err := r.ParseMultipartForm(mostSpeech); err != nil { // all in memory, never in a file
		return nil, "", err
	}
	file, _, err := r.FormFile("file")
	if err != nil {
		return nil, "", err
	}
	defer file.Close()
	wav, err = io.ReadAll(file)
	return wav, r.FormValue("prompt"), err
}
