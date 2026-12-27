//go:build darwin

package lang

import (
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/ebitengine/purego"
)

const (
	chineseCFStringEncodingUTF8 = 0x08000100
	chineseCFTokenizerUnitWord  = 0
	// CFStringTransform's kCFStringTransformMandarinLatin maps to ICU's "Han-Latin".
	mandarinPinyinTransformID = "Han-Latin; Latin-ASCII"
)

type chineseCFRange struct {
	location int
	length   int
}

var chineseCF struct {
	once sync.Once
	err  error

	create            func(allocator uintptr, text string, encoding uint32) uintptr
	createMutableCopy func(allocator uintptr, maxLength int, text uintptr) uintptr
	transform         func(text, rangePointer, transformID uintptr, reverse bool) uint8
	length            func(text uintptr) int
	maximumSize       func(length int, encoding uint32) int
	getCString        func(text uintptr, buffer *byte, size int, encoding uint32) uint8
	tokenizerCreate   func(allocator, text uintptr, r chineseCFRange, options, locale uintptr) uintptr
	tokenizerGoTo     func(tokenizer uintptr, index int) uintptr
	tokenizerRange    func(tokenizer uintptr) chineseCFRange
	release           func(uintptr)
}

func loadChineseCF() error {
	chineseCF.once.Do(func() {
		foundation, err := purego.Dlopen("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation", purego.RTLD_GLOBAL|purego.RTLD_NOW)
		if err != nil {
			chineseCF.err = err
			return
		}
		purego.RegisterLibFunc(&chineseCF.create, foundation, "CFStringCreateWithCString")
		purego.RegisterLibFunc(&chineseCF.createMutableCopy, foundation, "CFStringCreateMutableCopy")
		purego.RegisterLibFunc(&chineseCF.transform, foundation, "CFStringTransform")
		purego.RegisterLibFunc(&chineseCF.length, foundation, "CFStringGetLength")
		purego.RegisterLibFunc(&chineseCF.maximumSize, foundation, "CFStringGetMaximumSizeForEncoding")
		purego.RegisterLibFunc(&chineseCF.getCString, foundation, "CFStringGetCString")
		purego.RegisterLibFunc(&chineseCF.tokenizerCreate, foundation, "CFStringTokenizerCreate")
		purego.RegisterLibFunc(&chineseCF.tokenizerGoTo, foundation, "CFStringTokenizerGoToTokenAtIndex")
		purego.RegisterLibFunc(&chineseCF.tokenizerRange, foundation, "CFStringTokenizerGetCurrentTokenRange")
		purego.RegisterLibFunc(&chineseCF.release, foundation, "CFRelease")
	})
	return chineseCF.err
}

func convertChineseScript(text, transformID string) (string, bool) {
	if text == "" {
		return text, true
	}
	if loadChineseCF() != nil {
		return "", false
	}
	source := chineseCF.create(0, text, chineseCFStringEncodingUTF8)
	if source == 0 {
		return "", false
	}
	defer chineseCF.release(source)
	mutable := chineseCF.createMutableCopy(0, 0, source)
	if mutable == 0 {
		return "", false
	}
	defer chineseCF.release(mutable)
	identifier := chineseCF.create(0, transformID, chineseCFStringEncodingUTF8)
	if identifier == 0 {
		return "", false
	}
	defer chineseCF.release(identifier)
	if chineseCF.transform(mutable, 0, identifier, false) == 0 {
		return text, true
	}
	buffer := make([]byte, chineseCF.maximumSize(chineseCF.length(mutable), chineseCFStringEncodingUTF8)+1)
	if len(buffer) == 0 || chineseCF.getCString(mutable, &buffer[0], len(buffer), chineseCFStringEncodingUTF8) == 0 {
		return "", false
	}
	for index, value := range buffer {
		if value == 0 {
			return string(buffer[:index]), true
		}
	}
	return "", false
}

// MandarinPinyin returns tone-free Mandarin syllables separated by spaces.
func MandarinPinyin(text string) string {
	converted, ok := convertChineseScript(text, mandarinPinyinTransformID)
	if !ok {
		return ""
	}
	return strings.ToLower(strings.Join(strings.Fields(converted), " "))
}

// ChineseWord finds the single word containing [start, end) in rune indices.
func ChineseWord(text string, start, end int) (lo, hi int, ok bool) {
	utf16Offsets := runeUTF16Offsets(text)
	if start < 0 || start >= end || end >= len(utf16Offsets) {
		return 0, 0, false
	}
	if loadChineseCF() != nil {
		return 0, 0, false
	}
	source := chineseCF.create(0, text, chineseCFStringEncodingUTF8)
	if source == 0 {
		return 0, 0, false
	}
	defer chineseCF.release(source)

	totalUTF16 := utf16Offsets[len(utf16Offsets)-1]
	if chineseCF.length(source) != totalUTF16 {
		return 0, 0, false
	}

	tokenizer := chineseCF.tokenizerCreate(0, source, chineseCFRange{location: 0, length: totalUTF16}, chineseCFTokenizerUnitWord, 0)
	if tokenizer == 0 {
		return 0, 0, false
	}
	defer chineseCF.release(tokenizer)

	uStart, uEnd := utf16Offsets[start], utf16Offsets[end]
	if chineseCF.tokenizerGoTo(tokenizer, uStart) == 0 {
		return 0, 0, false
	}
	token := chineseCF.tokenizerRange(tokenizer)
	tokStart, tokEnd := token.location, token.location+token.length
	if tokStart < 0 || tokStart > uStart || tokEnd < uEnd {
		return 0, 0, false
	}
	lo, loOK := slices.BinarySearch(utf16Offsets, tokStart)
	hi, hiOK := slices.BinarySearch(utf16Offsets, tokEnd)
	if !loOK || !hiOK || lo >= hi {
		return 0, 0, false
	}
	return lo, hi, true
}

func runeUTF16Offsets(text string) []int {
	offsets := make([]int, 1, utf8.RuneCountInString(text)+1)
	total := 0
	for _, r := range text {
		if r > 0xFFFF {
			total += 2
		} else {
			total++
		}
		offsets = append(offsets, total)
	}
	return offsets
}
