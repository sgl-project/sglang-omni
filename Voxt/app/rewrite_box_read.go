package main

// Pictures and files on their way into the Ask card: read off the main
// thread, and put into the card in the order they were added.

import (
	"bytes"
	"context"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/imgconv"
	"github.com/sgl-project/sglang-omni/Voxt/internal/macx"
)

var boxReadPDF = macx.ReadPDF
var boxReadPicture = macx.PictureJPEG          // what Go cannot decode: HEIC
var boxReadPasteboard = macx.PasteboardPicture // what MyGo refuses: over 64 MB

// boxInput is a picture or a file to read.
type boxInput struct {
	Path   string
	Data   []byte // a copied picture's, without a file
	Source string
	Copied bool                                  // from the clipboard as the card opened: its failure says nothing
	Card   int                                   // the file's card (boxTextSegment.ID), 0 for a picture
	helper func(context.Context) ([]byte, error) // reads what Data did not give
}

// boxRead is an input being read, until it lands.
type boxRead struct {
	boxInput
	stop context.CancelFunc
}

// boxPicture is a picture as the model gets it, with what the card shows.
type boxPicture struct {
	data  []byte
	thumb *boxBitmap
	info  boxImageInfo
}

// boxLanding is one input that was read, waiting for its turn in boxHeld;
// without a picture, a card or an error it only gives up its place.
type boxLanding struct {
	gen     int
	copied  bool
	errText string
	source  string
	picture boxPicture
	// card is the file's card; text, pages (those without text) and
	// pageCount are what the file holds.
	card      int
	text      string
	pages     [][]byte
	pageCount int
}

// boxReserve takes an input's place: the send waits for it (boxPending), and
// it lands after every earlier one, whatever is read first.
func (a *app) boxReserve() int {
	// A new input replaces an earlier failure's hint; a failure within its
	// own batch then stays when a later file of the batch lands.
	a.box.err, a.box.unread = "", nil
	a.boxShare.clearError()
	a.boxPending++
	a.boxShare.start()
	seq := a.boxSeq
	a.boxSeq++
	return seq
}

// boxAddFiles takes picture files and .pdf, .txt and .md files, however they
// came: dropped, chosen or copied (copied: as the card opened).
func (a *app) boxAddFiles(paths []string, copied bool) {
	inputs := make([]boxInput, len(paths))
	for i, path := range paths {
		inputs[i] = boxInput{Path: path, Source: filepath.Base(path), Copied: copied}
	}
	a.boxTake(inputs)
}

// boxTake reads the inputs one after another. A file's card shows at once.
func (a *app) boxTake(inputs []boxInput) {
	if !a.box.open || len(inputs) == 0 {
		return
	}
	a.box.ui.previewImage, a.box.ui.previewFile = 0, 0
	if a.boxReads == nil {
		a.boxReads = map[int]*boxRead{}
	}
	ctxs := make([]context.Context, len(inputs))
	first, gen := a.boxSeq, a.boxGen
	for i := range inputs {
		in := &inputs[i]
		if in.Card == 0 && slices.Contains(boxTextFileExtensions, boxFileExtension(in.Path)) {
			in.Card = a.boxAddFileCard(in.Source, in.Copied)
		}
		read := &boxRead{boxInput: *in}
		ctxs[i], read.stop = context.WithCancel(context.Background())
		a.boxReads[a.boxReserve()] = read
	}
	a.boxSync()
	a.async(func() {
		for i, in := range inputs {
			// A file on a server or in iCloud may never open: one that is
			// taken out does not hold up the rest.
			done := make(chan boxLanding, 1)
			a.async(func() { done <- in.read(ctxs[i]) })
			select {
			case land := <-done:
				a.post(func() { a.boxConvertedLanding(gen, first+i, land) })
			case <-ctxs[i].Done():
			}
		}
	})
}

// boxStopReading gives up the inputs that match: their places are free at
// once, and what is read of them later is dropped.
func (a *app) boxStopReading(match func(*boxRead) bool) {
	for _, seq := range slices.Sorted(maps.Keys(a.boxReads)) {
		if read := a.boxReads[seq]; read != nil && match(read) {
			read.stop()
			a.boxConvertedLanding(a.boxGen, seq, boxLanding{})
		}
	}
}

// boxUnread are the inputs that did not land yet, in order.
func (a *app) boxUnread() []boxInput {
	var inputs []boxInput
	for _, seq := range slices.Sorted(maps.Keys(a.boxReads)) {
		inputs = append(inputs, a.boxReads[seq].boxInput)
	}
	return inputs
}

// readBoxPicture reads a picture, off the main thread; what Go cannot decode
// the system may.
func readBoxPicture(data []byte, source string) (boxPicture, error) {
	p, err := imgconv.Read(data)
	if err != nil {
		jpeg, systemErr := boxReadPicture(data, imgconv.Quality)
		if systemErr != nil {
			return boxPicture{}, systemErr
		}
		if p, err = imgconv.Read(jpeg); err != nil {
			return boxPicture{}, err
		}
	}
	return boxPicture{data: p.Data, thumb: newBoxBitmap(p.Thumb), info: boxImageInfo{Source: source, Width: p.Width, Height: p.Height}}, nil
}

// read reads the input, off the main thread.
func (in boxInput) read(ctx context.Context) boxLanding {
	l := boxLanding{copied: in.Copied, source: in.Source, card: in.Card}
	extension := boxFileExtension(in.Path)
	var err error
	switch {
	case in.Path == "" || boxIsPicture(in.Path):
		data := in.Data
		if in.Path != "" {
			data, err = os.ReadFile(in.Path)
		}
		if err == nil {
			l.picture, err = readBoxPicture(data, in.Source)
		}
		if err != nil && in.helper != nil {
			if data, err = in.helper(ctx); err == nil {
				l.picture, err = readBoxPicture(data, in.Source)
			}
		}
		l.picture.info.Copied = in.Copied
		if errors.Is(err, errors.ErrUnsupported) && strings.HasPrefix(extension, "hei") {
			l.errText = i18n.T("%s cannot be added from a file. Copy it by itself, then paste it (%s).", in.Source, i18n.Keys("⌘V"))
			return l
		}
	case extension == "pdf" && in.Card != 0:
		l.text, l.pages, l.pageCount, err = boxReadPDF(ctx, in.Path)
		l.text = strings.TrimSpace(strings.ReplaceAll(l.text, "\f", "\n"))
		l.pages = slices.DeleteFunc(l.pages, imgconv.Blank)
	case in.Card != 0:
		var data []byte
		if data, err = os.ReadFile(in.Path); err == nil && !utf8.Valid(data) {
			err = errors.New("not UTF-8")
		}
		l.text = string(data)
	default:
		l.errText = i18n.T("This file type is not supported: %s", in.Source)
		return l
	}
	switch {
	case errors.Is(err, macx.ErrPDFLocked):
		l.errText = i18n.T("This PDF is protected by a password: %s", in.Source)
	case err != nil && in.Path == "":
		l.errText = i18n.T("This image could not be read.")
	case err != nil:
		l.errText = i18n.T("This file could not be read: %s", in.Source)
	case in.Card != 0 && strings.TrimSpace(l.text) == "" && len(l.pages) == 0:
		l.errText = i18n.T("This file has no text: %s", in.Source)
	}
	return l
}

// boxInsertSegment adds a pasted block or a file, what was copied before the
// card opened ahead of what the user added.
func (a *app) boxInsertSegment(segment boxTextSegment) {
	at := len(a.box.textSegments)
	if segment.Copied {
		at = 0
		for at < len(a.box.textSegments) && a.box.textSegments[at].Copied {
			at++
		}
	}
	a.box.textSegments = slices.Insert(a.box.textSegments, at, segment)
	a.box.textSegmentsDirty = true
	a.boxSync()
}

// boxAddFileCard adds the card of a file that is being read.
func (a *app) boxAddFileCard(source string, copied bool) int {
	segment := a.newBoxTextSegment("", source, true)
	segment.File, segment.Reading, segment.Copied = true, true, copied
	a.boxInsertSegment(segment)
	return segment.ID
}

// boxLandFile finishes the card at index, whose file was read.
func (a *app) boxLandFile(index int, land boxLanding) {
	segment := newBoxTextSegment(land.text, land.source, true)
	segment.ID, segment.File, segment.Copied, segment.Pages = land.card, true, land.copied, land.pageCount
	a.box.textSegments[index] = segment
	a.box.textSegmentsDirty = true
	for _, page := range land.pages {
		// No thumbnail: the card stands for its pages.
		a.boxAddPicture(boxPicture{data: page, info: boxImageInfo{Source: land.source, File: land.card, Copied: land.copied}})
	}
}

// boxHolds says whether the card has the picture or file already. One that it
// took from the clipboard by itself is the user's own once they paste it too.
func (a *app) boxHolds(land boxLanding) bool {
	if land.card == 0 {
		i := slices.IndexFunc(a.box.images, func(data []byte) bool { return bytes.Equal(data, land.picture.data) })
		if i < 0 || !land.copied && !a.box.imageInfo[i].Copied {
			return false
		}
		a.box.imageInfo[i].Copied = land.copied && a.box.imageInfo[i].Copied
		return true
	}
	i := slices.IndexFunc(a.box.textSegments, func(s boxTextSegment) bool {
		return s.File && !s.Reading && s.Source == land.source && s.Text == land.text && s.Pages == land.pageCount
	})
	if i < 0 || !land.copied && !a.box.textSegments[i].Copied {
		return false
	}
	file := &a.box.textSegments[i]
	file.Copied = land.copied && file.Copied
	for j := range a.box.imageInfo { // its pages
		if a.box.imageInfo[j].File == file.ID {
			a.box.imageInfo[j].Copied = file.Copied
		}
	}
	return true
}

func (a *app) boxAddPicture(picture boxPicture) {
	b := &a.box
	b.images, b.thumbs, b.imageInfo = append(b.images, picture.data), append(b.thumbs, picture.thumb), append(b.imageInfo, picture.info)
}

// boxUnreadText adds a file to those the card says it could not take: the
// files with the same reason in one sentence, each by its name.
func (a *app) boxUnreadText(land boxLanding) string {
	reason, name := land.errText, land.source
	if name != "" {
		reason = strings.Replace(reason, name, "%s", 1)
	}
	i := slices.IndexFunc(a.box.unread, func(u boxUnreadFiles) bool { return u.reason == reason })
	if i < 0 {
		i = len(a.box.unread)
		a.box.unread = append(a.box.unread, boxUnreadFiles{reason: reason})
	}
	a.box.unread[i].names = append(a.box.unread[i].names, name)
	var lines []string
	for _, u := range a.box.unread {
		lines = append(lines, strings.Replace(u.reason, "%s", strings.Join(u.names, ", "), 1))
	}
	return strings.Join(lines, " ")
}

type boxUnreadFiles struct {
	reason string // its message, %s for the names
	names  []string
}

// boxConvertedLanding applies an input that was read only in its own box life
// and reservation order. A send queued behind it runs after it lands.
func (a *app) boxConvertedLanding(gen, seq int, landing boxLanding) {
	if _, held := a.boxHeld[seq]; held || seq < a.boxNext {
		return // given up (boxStopReading)
	}
	var conversionErr error
	landing.gen = gen
	if a.boxHeld == nil {
		a.boxHeld = map[int]boxLanding{}
	}
	a.boxHeld[seq] = landing
	for {
		land, ok := a.boxHeld[a.boxNext]
		if !ok {
			break
		}
		delete(a.boxHeld, a.boxNext)
		delete(a.boxReads, a.boxNext)
		a.boxPending--
		a.boxNext++
		if land.gen != a.boxGen || !a.box.open {
			continue
		}
		index := slices.IndexFunc(a.box.textSegments, func(s boxTextSegment) bool { return s.ID == land.card })
		switch {
		case land.card != 0 && index < 0: // taken out while it was read
		case land.errText != "":
			a.boxRemoveText(index)
			if !land.copied {
				a.box.err = a.boxUnreadText(land)
				conversionErr = errors.New(a.box.err)
				a.boxSendQueued, a.boxAskSend = false, false
				a.boxShare.takeSend() // nor does what is being said go without it
			}
		case len(land.picture.data)+land.card > 0 && a.boxHolds(land): // the draft that came back has it, or the user pasted the copy
			a.boxRemoveText(index)
		case land.card != 0:
			a.boxLandFile(index, land)
		case len(land.picture.data) > 0:
			a.boxAddPicture(land.picture)
		}
		a.boxSync()
	}
	// Wake the session only after boxSync has stored every landed input.
	a.boxShare.done(conversionErr)
	if a.boxPending == 0 && a.boxSendQueued {
		a.boxSendQueued = false
		a.boxSendNow()
	}
}
