package llm

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"math/rand/v2"
	"slices"
	"strings"
	"time"
	"unicode"
)

// CodeNoImages: the model does not see pictures. Only Sight returns it.
const CodeNoImages = "llm.no_images"

// SightTimeout bounds a Sight.
const SightTimeout = 45 * time.Second

// sightColors are far apart, so that no model that sees takes one for another.
var sightColors = []struct {
	name string
	rgb  color.RGBA
}{
	{"red", color.RGBA{220, 0, 0, 255}},
	{"green", color.RGBA{0, 150, 0, 255}},
	{"blue", color.RGBA{0, 0, 220, 255}},
	{"yellow", color.RGBA{255, 230, 0, 255}},
	{"black", color.RGBA{0, 0, 0, 255}},
	{"white", color.RGBA{255, 255, 255, 255}},
}

// Sight checks that b's model sees pictures: it must name the two random
// colours of one small picture. It returns how long the answer took. The error
// has CodeNoImages only if the model itself is the problem.
func Sight(ctx context.Context, b Backend) (time.Duration, error) {
	ctx, cancel := context.WithTimeout(ctx, SightTimeout)
	defer cancel()
	picked := rand.Perm(len(sightColors))[:2]
	picture := image.NewRGBA(image.Rect(0, 0, 256, 128))
	var names, shown []string
	for side, i := range picked {
		draw.Draw(picture, image.Rect(side*128, 0, side*128+128, 128), image.NewUniform(sightColors[i].rgb), image.Point{}, draw.Src)
		shown = append(shown, sightColors[i].name)
	}
	for _, c := range sightColors {
		names = append(names, c.name)
	}
	var encoded bytes.Buffer
	if err := jpeg.Encode(&encoded, picture, nil); err != nil {
		return 0, err
	}
	client := &Client{Backend: b, Retry: RetryPolicy{MaxAttempts: 1}}
	start := time.Now()
	resp, err := client.Chat(ctx, Request{
		Messages: []Message{{Role: User, Content: "This picture has two halves, each in one colour. Name the two colours. Choose from: " +
			strings.Join(names, ", ") + ". Reply with the two words only."}},
		Images: [][]byte{encoded.Bytes()},
		// Note (Jiaxin Deng): room for a model that thinks before it answers.
		MaxTokens: 1024,
		Timeout:   SightTimeout,
	})
	took := time.Since(start)
	provider := b.Info().ID
	if err != nil {
		return took, sightError(ctxErr(ctx, provider, err, SightTimeout))
	}
	// Note (Jiaxin Deng): a server that took the same words without the picture refused the picture.
	if resp.ImagesDropped || !namesOnly(resp.Text, names, shown) {
		return took, newErr(CodeNoImages, "provider", provider)
	}
	return took, nil
}

// namesOnly reports whether text names shown and no other of names, as a list of all of them would.
func namesOnly(text string, names, shown []string) bool {
	words := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) })
	return !slices.ContainsFunc(names, func(name string) bool {
		return slices.Contains(words, name) != slices.Contains(shown, name)
	})
}

// sightError tells a refused key or picture apart where a service answers with another status.
func sightError(err *Error) error {
	detail := strings.ToLower(err.Params["detail"])
	var code string
	switch {
	case err.Code == CodeBadRequest && strings.Contains(detail, "api key"): // Gemini, xAI
		code = CodeAuth
	case err.Status == 404 && strings.Contains(detail, "image"): // OpenRouter
		code = CodeNoImages
	default:
		return err
	}
	out := newErr(code, "provider", err.Params["provider"], "detail", err.Params["detail"])
	out.Status, out.Err = err.Status, err.Err
	return out
}
