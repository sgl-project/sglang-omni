package omni

import (
	"bytes"
	"context"
	"io"
	"mime/multipart"
	"net/http"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

type pcmMultipart struct {
	parts [4][]byte
	size  int
}

// net/http flushes headers early for an unrecognized body reader; short uploads keep its in-memory path.
const bufferedUploadPCMBytes = 512 << 10

// pcmMultipartBody buffers short uploads once; long uploads read the caller's immutable PCM until the request ends.
func pcmMultipartBody(buffer *bytes.Buffer, writer *multipart.Writer, pcm []byte) (*pcmMultipart, string) {
	file, _ := writer.CreateFormFile("file", "audio.wav") // The destination is a bytes.Buffer.
	header := asr.WAVHeader(len(pcm), sampleRate)
	if len(pcm) <= bufferedUploadPCMBytes {
		_, _ = file.Write(header) // The multipart destination is a bytes.Buffer.
		_, _ = file.Write(pcm)    // The multipart destination is a bytes.Buffer.
		_ = writer.Close()        // The destination is a bytes.Buffer.
		return &pcmMultipart{parts: [4][]byte{buffer.Bytes()}, size: buffer.Len()}, writer.FormDataContentType()
	}
	prefixBytes := buffer.Len()
	_ = writer.Close() // The destination is a bytes.Buffer.
	form := buffer.Bytes()
	return &pcmMultipart{
		parts: [4][]byte{form[:prefixBytes], header, pcm, form[prefixBytes:]},
		size:  len(form) + len(header) + len(pcm),
	}, writer.FormDataContentType()
}

func (body *pcmMultipart) Len() int { return body.size }

func (body *pcmMultipart) reader() io.Reader {
	if body.parts[1] == nil {
		return bytes.NewReader(body.parts[0])
	}
	return io.MultiReader(
		bytes.NewReader(body.parts[0]), bytes.NewReader(body.parts[1]),
		bytes.NewReader(body.parts[2]), bytes.NewReader(body.parts[3]),
	)
}

func (body *pcmMultipart) request(ctx context.Context, url, contentType string) (*http.Request, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, url, body.reader())
	if err != nil {
		return nil, err
	}
	request.ContentLength = int64(body.size)
	request.Header.Set("Content-Type", contentType)
	request.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(body.reader()), nil }
	return request, nil
}
