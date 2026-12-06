package omni

import (
	"bytes"
	"context"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestFinalMultipartWireAndReplay(t *testing.T) {
	for _, pcmBytes := range []int{0, 1, 65536, bufferedUploadPCMBytes, bufferedUploadPCMBytes + 1} {
		pcm := make([]byte, pcmBytes)
		for i := range pcm {
			pcm[i] = byte(i)
		}
		form, contentType := (finalRequest{
			pcm: pcm, language: "zh", context: "domain terms", maxTokens: 99,
			layout: "flat", preview: true, known: prior{text: "verified text", session: "reuse"}, pieceEnd: 123,
		}).body("model")
		request, err := form.request(context.Background(), "http://localhost/upload", contentType)
		if err != nil {
			t.Fatal(err)
		}
		wire, err := io.ReadAll(request.Body)
		if err != nil {
			t.Fatal(err)
		}
		if request.ContentLength != int64(len(wire)) || form.Len() != len(wire) {
			t.Fatalf("content length %d, body size %d, read %d", request.ContentLength, form.Len(), len(wire))
		}
		for range 2 {
			replay, err := request.GetBody()
			if err != nil {
				t.Fatal(err)
			}
			got, err := io.ReadAll(replay)
			_ = replay.Close() // The replay contains only byte readers.
			if err != nil || !bytes.Equal(got, wire) {
				t.Fatalf("replay differs: %v", err)
			}
		}
		_, params, err := mime.ParseMediaType(contentType)
		if err != nil {
			t.Fatal(err)
		}
		reader := multipart.NewReader(bytes.NewReader(wire), params["boundary"])
		fields := map[string]string{}
		files := 0
		for {
			part, err := reader.NextPart()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			data, err := io.ReadAll(part)
			if err != nil {
				t.Fatal(err)
			}
			if part.FormName() == "file" {
				files++
				if part.FileName() != "audio.wav" || !bytes.Equal(data, asr.WAV(pcm, sampleRate)) {
					t.Fatalf("changed WAV payload for %d PCM bytes", pcmBytes)
				}
			} else {
				fields[part.FormName()] = string(data)
			}
		}
		want := map[string]string{
			"model": "model", "stream": "true", "response_format": "json", "language": "zh",
			"prompt": "domain terms", "max_new_tokens": "99", "stop_at_end_of_text": "true",
			"stop_on_token_loop": "true", "include_generation_metadata": "true", "preview": "true",
			"audio_layout": "flat", "guessed_text": "verified text", "realtime_session": "reuse", "realtime_piece_end": "123",
		}
		if files != 1 || !reflect.DeepEqual(fields, want) {
			t.Fatalf("files %d, fields %#v, want %#v", files, fields, want)
		}
	}
}

func TestPCMUploadRedirect(t *testing.T) {
	pcm := bytes.Repeat([]byte{1, 2, 3, 4}, bufferedUploadPCMBytes/4+1)
	form, contentType := (finalRequest{pcm: pcm}).body("model")
	recorded := make(chan []byte, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
		data, err := io.ReadAll(request.Body)
		if err != nil || request.ContentLength != int64(len(data)) || len(request.TransferEncoding) != 0 {
			http.Error(w, "invalid upload", http.StatusBadRequest)
			return
		}
		recorded <- data
		if request.URL.Path == "/redirect" {
			http.Redirect(w, request, "/received", http.StatusTemporaryRedirect)
		} else {
			w.WriteHeader(http.StatusNoContent)
		}
	}))
	defer server.Close()
	defer loopback.CloseIdleConnections()
	request, err := form.request(context.Background(), server.URL+"/redirect", contentType)
	if err != nil {
		t.Fatal(err)
	}
	response, err := loopback.Do(request)
	if err != nil {
		t.Fatal(err)
	}
	_ = response.Body.Close() // The successful response has no body.
	if response.StatusCode != http.StatusNoContent || len(recorded) != 2 {
		t.Fatalf("status %d, uploads %d", response.StatusCode, len(recorded))
	}
	first, second := <-recorded, <-recorded
	if !bytes.Equal(first, second) {
		t.Fatal("redirect replay changed the multipart upload")
	}
}
