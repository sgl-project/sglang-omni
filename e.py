def edit(p,rs):
    s=open(p).read()
    for a,b in rs:
        assert s.count(a)==1,(p,s.count(a),a); s=s.replace(a,b)
    open(p,'w').write(s)
edit('internal/settings/features.go',[('''	CleanAfterStop bool `json:"cleanAfterStop,omitempty"`
''','''	CleanAfterStop bool `json:"cleanAfterStop,omitempty"`
	// CleanAskOnPunctuation, with the head start, asks about the Final again
	// when it has the words of the text asked about but other commas or full
	// stops within. Off by default: the early answer is taken.
	CleanAskOnPunctuation bool `json:"cleanAskOnPunctuation,omitempty"`
''')])
edit('internal/session/headmatch.go',[('''// abbreviated says''','''// sameBreaks says whether text is broken where oldText is: in every gap
// between two words that both have, a sentence ends in both or in neither,
// and so with a comma. Where a space parts the words, a comma may be left
// out. The mark that ends a text does not count.
func sameBreaks(oldText, text string) bool {
	old, now := spokenWords(oldText), spokenWords(text)
	spans, ok := differences(old, now)
	if !ok {
		return false
	}
	i, j := 0, 0
	for _, s := range append(spans, span{len(old), len(old), len(now), len(now)}) {
		for ; i+1 < s.i1; i, j = i+1, j+1 {
			if !sameBreak(oldText[old[i].end:old[i+1].start], text[now[j].end:now[j+1].start]) {
				return false
			}
		}
		i, j = s.i2, s.j2
	}
	return true
}

// sameBreak compares what two texts have between the same two words.
func sameBreak(a, b string) bool {
	const stops, commas = "。！.!…", "，、；：,;:"
	if strings.ContainsAny(a, stops) || strings.ContainsAny(b, stops) {
		return strings.ContainsAny(a, stops) && strings.ContainsAny(b, stops)
	}
	x, y := strings.ContainsAny(a, commas), strings.ContainsAny(b, commas)
	if x == y {
		return true
	}
	other := a
	if x {
		other = b
	}
	return strings.ContainsFunc(other, unicode.IsSpace)
}

// abbreviated says''')])
s=open('internal/session/headmatch.go').read()
if '\t"unicode"\n' not in s:
    s=s.replace('\t"unicode/utf8"\n','\t"unicode"\n\t"unicode/utf8"\n',1); open('internal/session/headmatch.go','w').write(s)
edit('internal/session/headstart.go',[('''		changes, ok := headChanges(old, c.text, text)
		if !ok {''','''		changes, ok := headChanges(old, c.text, text)
		if !ok || h.r.settings.Features.Transcribe.CleanAskOnPunctuation && !sameBreaks(c.text, text) {''')])
edit('internal/session/headstart_test.go',[('''// TestHeadStart: a pause''','''// TestSameBreaks: what Transcribe.CleanAskOnPunctuation counts as other
// punctuation.
func TestSameBreaks(t *testing.T) {
	for _, c := range []struct {
		old, text string
		same      bool
	}{
		{"我不同意。他去", "我不同意他去", false},
		{"评审里提过，对旧版的优化都得保留", "评审里提过对旧版的优化，都得保留", false},
		{"这个界面挺好的，点叉是关闭点，问号是帮助", "这个界面挺好的，点叉是关闭，点问号是帮助", false},
		{"我们走吧。他不来", "我们走吧，他不来", false},
		{"I didn't. Go home", "I didn't go home", false},
		{"我们周三开会", "我们周三开会。", true},
		{"我们周三开会 地点在二楼", "我们周三开会，地点在二楼", true},
		{"We ship the new build on friday", "We ship the new build, on Friday.", true},
		{"版本是 1.2，发了", "版本是 1.2，发了", true},
		{"呃，我们走，他来", "我们走，他来", true},
		{"我们周三开会，地点在二楼", "我们周四开会，地点在二楼", true},
		{"我们周三开会，地点在二楼", "我们周四开会地点在二楼", false},
	} {
		if got := sameBreaks(c.old, c.text); got != c.same {
			t.Errorf("%q and %q: %v, want %v", c.old, c.text, got, c.same)
		}
	}
}

// TestHeadStart: a pause''')])
