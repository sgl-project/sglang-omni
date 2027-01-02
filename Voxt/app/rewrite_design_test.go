package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo"
	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/overlay/layout"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// The design of the Rewrite window, approved by the project lead on
// 2026-12-30, its layout (a low composer under empty room) on 2026-12-31.
// Ask the lead before changing any of these.

const (
	dSelected = "各位好，原定周五下午的评审改到下周二，地点不变。"
	dCopied   = "会议室：三楼 301\n时间：下周二 15:00"
	dShort    = "把语气改得更正式一点"
	dTyped    = "会议时间：下周二 15:00，三楼 301"
	dMore     = "再短一点，只留时间和地点"
	dDraft    = "各位同事：原定于本周五下午举行的评审会议，现调整至下周二 15:00，"
	dAnswer   = dDraft + "地点不变，仍为三楼 301 会议室。请各位提前安排好时间，如有冲突，请于周一下班前告知。"
	dReport   = "第三季度经营报告\n\n一、总体情况\n本季度收入 330，同比增长 27%，成本下降 4%。"

	// The parts every state has. A row's items stand side by side, "---" starts
	// what lies over the card.
	dHead  = "改写|更多|关闭"
	dField = "为改写补充的文字"
	dSaid  = "关掉麦克风|说的指令|"
	dLevel = "输入音量"
	dSend  = "添加|发送|KEYS"
	dIdle  = "添加|说话|发送|KEYS"
	dStop  = "添加|停止并发送"
	dPDF   = "|PDF|季度报告.pdf|PDF，12 页|移除这个文件"
)

var (
	dLong = strings.Repeat("把语气改得更正式一点，补上会议时间和地点，然后在最后加一句，如果有同事时间冲突，请告诉我。", 6)
	dNote = strings.TrimSpace(strings.Repeat("请每个小组提前把材料放到共享文件夹。\n", 9))
)

type designState struct {
	name        string // its number and what it shows
	selection   string
	field       string // typed
	placeholder string // "" is Ask Voxt…
	s           session.Snapshot
	answered    bool
	do          func(*testing.T, *app)
	sent        func(*testing.T) *app // the app after a real send, in place of the above
	rows        []string              // all the card shows, from its top to its foot
	scrolled    []string              // in the list, out of view
	off         bool                  // Send is there and cannot be clicked
	check       func(*testing.T, *app, *ui.Tester)
}

func designPictures(n int) func(*testing.T, *app) {
	return func(t *testing.T, a *app) {
		for i := range n {
			designPicture(t, a, fmt.Sprint("图", i+1), 900, 560, false)
		}
	}
}

func designCopy(_ *testing.T, a *app) {
	s := a.newBoxTextSegment(dCopied, "剪贴板", true)
	s.Copied = true
	a.box.textSegments = append(a.box.textSegments, s)
}

func designSize(a *app) {
	a.prefs.Features.CardFrames = map[string]settings.CardFrame{string(store.KindRewrite): {W: 720, H: 520}}
}

// designBox checks one element's size and where it starts from the left.
func designBox(t *testing.T, tt *ui.Tester, label string, x, w, h float32) {
	t.Helper()
	if r, ok := tt.Find(label); !ok || abs32(r.X-x) > 1 || abs32(r.W-w) > 1 || abs32(r.H-h) > 1 {
		t.Errorf("%q is at %+v (%v), want %v by %v at x %v", label, r, ok, w, h, x)
	}
}

// designLines checks that a text shows this many whole lines.
func designLines(t *testing.T, a *app, tt *ui.Tester, label string, lines float32) {
	t.Helper()
	one := hudTester(func(c *ui.Context) {
		readingFont(ui.Text(c, "Ag").FontSize(layout.CardTextSize), a.boxViewState().ReadingFont)
	}, 100, 100)
	frames(one)
	line, _ := one.Find("Ag")
	if r, _ := tt.Find(label); line.H == 0 || abs32(r.H-lines*line.H) > 1 {
		t.Errorf("%.12q is %v high, want %v lines of %v", label, r.H, lines, line.H)
	}
}

func designFace(t *testing.T, a *app, width, height int) {
	t.Helper()
	if w, h := a.boxFace(); w != width || h != height {
		t.Errorf("the window is %d by %d, want %d by %d", w, h, width, height)
	}
}

// designRoom checks the window's size and the empty room under its header,
// down to top.
func designRoom(t *testing.T, a *app, tt *ui.Tester, top string, width, height int, room float32) {
	t.Helper()
	designFace(t, a, width, height)
	head, _ := tt.Find("关闭")
	if r, ok := tt.Find(top); !ok || r.Y-head.Y-head.H < room {
		t.Errorf("%q starts at %v (%v), want %v under the header's %v", top, r.Y, ok, room, head.Y+head.H)
	}
}

// designAbove checks that label is right above the composer.
func designAbove(t *testing.T, tt *ui.Tester, label string) {
	t.Helper()
	r, _ := tt.Find(label)
	field, _ := tt.Find(dField)
	if gap := field.Y - r.Y - r.H; gap < 0 || gap > 45 {
		t.Errorf("%q at %+v is %v over the field %+v", label, r, gap, field)
	}
}

// designScrolls checks that the wheel over label brings to into the space
// above below, and moves nothing else.
func designScrolls(t *testing.T, tt *ui.Tester, over, to, below string) {
	t.Helper()
	r, _ := tt.Find(over)
	was, _ := tt.Find(below)
	tt.Scroll(r.X+20, r.Y+20, 0, 3000)
	frames(tt)
	got, ok := tt.Find(to)
	if now, _ := tt.Find(below); !ok || got.Y+got.H > now.Y || now != was {
		t.Errorf("after the wheel %q is at %+v (%v), above %q at %+v, was %+v", to, got, ok, below, now, was)
	}
}

func rewriteDesign() []designState {
	rec := func(partial string) session.Snapshot {
		return session.Snapshot{State: session.Recording, Partial: partial}
	}
	writing := func(raw, draft string) session.Snapshot {
		return session.Snapshot{State: session.Composing, Raw: raw, Draft: draft}
	}
	refused := func(code string, params map[string]string) func(*testing.T, *app) {
		return func(_ *testing.T, a *app) {
			a.box.err = designProblem(&session.Problem{Code: session.ProblemLLM, Err: &llm.Error{Code: code, Params: params}})
		}
	}
	all := func(steps ...func(*testing.T, *app)) func(*testing.T, *app) {
		return func(t *testing.T, a *app) {
			for _, step := range steps {
				step(t, a)
			}
		}
	}
	pic := func(name string, w, h int, copied bool) func(*testing.T, *app) {
		return func(t *testing.T, a *app) { designPicture(t, a, name, w, h, copied) }
	}
	file := func(name string, pages int, copied bool) func(*testing.T, *app) {
		return func(_ *testing.T, a *app) { designFile(a, name, dReport, pages, copied) }
	}
	chart, room := pic("粘贴的图片", 900, 560, false), pic("会议室.jpg", 960, 720, false)
	// Two rows of the pictures; the third's top shows under them.
	sixPictures := []string{"预览 图1|移除这张图片|预览 图2|预览 图3", "预览 图4|预览 图5|预览 图6"}
	said := func(words string) []string { return []string{dSaid + words, dLevel} }
	quote := []string{dSelected + "|删除选中的文字", "选中的文字，21 个词"}
	quotes := []string{dSelected + "|选中的文字|删除选中的文字", "会议室：三楼 301 时间：下周二 15:00|剪贴板|删除粘贴的文字"}
	bubble := []string{dHead, dShort, dSelected}
	rows := func(parts ...any) (out []string) {
		for _, part := range parts {
			switch part := part.(type) {
			case string:
				out = append(out, part)
			case []string:
				out = append(out, part...)
			}
		}
		return out
	}
	names := func(from, to int) (out []string) {
		for i := from; i <= to; i++ {
			out = append(out, fmt.Sprint("预览 图", i))
		}
		return out
	}
	thumb := func(t *testing.T, _ *app, tt *ui.Tester) {
		designBox(t, tt, "预览 粘贴的图片", 46, 72*900./560, 72)
	}

	return []designState{
		{name: "A1 nothing selected, nothing copied", s: rec(""), rows: rows(dHead, dField, said("正在听"), dStop),
			check: func(t *testing.T, a *app, tt *ui.Tester) { designRoom(t, a, tt, dField, 508, 400, 230) }},
		{name: "A2 selected text above, with its cross", selection: dSelected, s: rec(dShort), rows: rows(dHead, quote, dField, said(dShort), dStop)},
		{name: "A3 copied text above, with its cross", s: rec(dShort), do: designCopy,
			rows: rows(dHead, dCopied+"|删除粘贴的文字", "剪贴板，13 个词", dField, said(dShort), dSend)},
		{name: "A4 selected and copied text, a cross each", selection: dSelected, s: rec(dShort), do: designCopy,
			rows: rows(dHead, quotes, dField, said(dShort), dSend)},
		{name: "A5 a copied picture above the field", s: rec(dShort), do: pic("剪贴板", 900, 560, true),
			rows: rows(dHead, "预览 剪贴板|移除这张图片|剪贴板里的图片|点一下看原图", dField, said(dShort), dSend),
			check: func(t *testing.T, _ *app, tt *ui.Tester) {
				designBox(t, tt, "预览 剪贴板", 36, 72*900./560, 72)
				designAbove(t, tt, "预览 剪贴板")
			}},
		{name: "A6 a copied file above the field", s: rec(dShort), do: file("季度报告.pdf", 12, true),
			rows: rows(dHead, "预览 季度报告.pdf"+dPDF+"|剪贴板里的文件|点一下看内容", dField, said(dShort), dSend),
			check: func(t *testing.T, _ *app, tt *ui.Tester) {
				designBox(t, tt, "预览 季度报告.pdf", 36, 206, 72)
				designAbove(t, tt, "预览 季度报告.pdf")
			}},

		{name: "B1 typing while speaking", field: dTyped, s: rec(dShort), rows: rows(dHead, dField, said(dShort), dSend)},
		{name: "B2 long speech shows six lines and its newest words", field: dTyped, s: rec(dLong), rows: rows(dHead, dField, said(dLong), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designLines(t, a, tt, dLong, 6)
				if s := a.box.ui.heardScroll; s.MaxY <= 0 || s.Y < s.MaxY-1 {
					t.Errorf("the speech is at %v of %v", s.Y, s.MaxY)
				}
			}},
		{name: "B3 speech over, being cleaned up", field: dTyped, s: session.Snapshot{State: session.Recognizing, Polishing: true, Partial: dShort},
			rows: rows(dHead, dField, "说的指令|正在整理", dSend)},
		{name: "B4 cleaned up, waiting for Send", field: dTyped, do: func(_ *testing.T, a *app) { a.box.held = dShort + "。" },
			rows: rows(dHead, dField, "说的指令|"+dShort+"。", dSend)},
		{name: "B5 more speech goes after the first", field: dTyped, s: rec("最后落款写项目组"), do: func(_ *testing.T, a *app) { a.box.held = dShort + "。" },
			rows: rows(dHead, dField, said(dShort+"。\n最后落款写项目组"), dSend)},
		{name: "B6 heard nothing", placeholder: "输入要做什么", do: func(_ *testing.T, a *app) { a.box.quiet = true }, off: true,
			rows: rows(dHead, dField, dIdle)},

		{name: "C1 a pasted picture in the field", s: rec(dShort), do: chart, check: thumb,
			rows: rows(dHead, "预览 粘贴的图片|移除这张图片", dField, said(dShort), dSend)},
		{name: "C2 one entry for pictures and files, and paste", s: rec(""), do: func(_ *testing.T, a *app) { a.box.ui.addOpen = true },
			rows: rows(dHead, dField, said("正在听"), dStop, "---", "上传图片或文件", "粘贴剪贴板内容")},
		{name: "C3 files over the window", s: rec(""), rows: rows(dHead, dField, said("正在听"), dStop),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				before, _ := tt.Find(dField)
				designDrag(tt)
				dragged := rows(dHead, dField, said("正在听"), dStop, "---", "松开就添加", "图片、PDF、文本文件都可以，能一次拖好几个")
				designRows(t, tt, dragged, nil)
				designPaint(t, a, tt, dragged)
				if words, ok := tt.Find("松开就添加"); !ok || words.Y < before.Y {
					t.Errorf("the words are at %+v, the field's box from %+v", words, before)
				}
			}},
		{name: "C4 pictures and files together, a cross each", s: rec(dShort), do: all(chart, room, file("季度报告.pdf", 12, false), file("会议记录.md", 0, false)),
			rows: rows(dHead, "预览 粘贴的图片|移除这张图片|预览 会议室.jpg",
				"预览 季度报告.pdf"+dPDF+"|预览 会议记录.md|MD|会议记录.md|MD，"+fmt.Sprint(len([]rune(dReport)))+" 字", dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				thumb(t, a, tt)
				designBox(t, tt, "预览 会议室.jpg", 46+72*900./560+22, 96, 72)
				designBox(t, tt, "预览 会议记录.md", 262, 206, 72)
				for label, n := range map[string]int{"移除这张图片": 2, "移除这个文件": 2} {
					if got := designCount(tt, label); got != n {
						t.Errorf("%d times %q, want %d", got, label, n)
					}
				}
			}},
		{name: "C5 a file being read", s: rec(dShort), do: func(_ *testing.T, a *app) { designReading(a, "季度报告.pdf") },
			rows: rows(dHead, "预览 季度报告.pdf|PDF|季度报告.pdf|正在读取…|移除这个文件", dField, said(dShort), dStop)},
		{name: "C6 a long narrow picture is 48 wide", s: rec(dShort), do: all(chart, pic("长截图.png", 700, 2600, false)),
			rows: rows(dHead, "预览 粘贴的图片|移除这张图片|预览 长截图.png", dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designBox(t, tt, "预览 长截图.png", 46+72*900./560+22, 48, 72)
			}},

		{name: "D1 a picture opened", s: rec(""), do: all(pic("剪贴板", 900, 560, true), func(_ *testing.T, a *app) { a.box.ui.previewImage = 1 }),
			rows: rows(dHead, "返回输入框|剪贴板|900 × 560", "整张图片"),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designFace(t, a, 508, 460)
				designBox(t, tt, "整张图片", 36, 472, 472*560/900.)
			}},
		{name: "D2 a long picture opened, as wide as the card", s: rec(""), do: all(pic("长截图.png", 700, 2600, false), func(_ *testing.T, a *app) { a.box.ui.previewImage = 1 }),
			rows: rows(dHead, "返回输入框|长截图.png|700 × 2600", "整张图片"),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designFace(t, a, 508, 460)
				if s := a.box.ui.previewScroll; abs32(s.MaxY-(472*2600/700.-370)) > 3 || s.MaxX > 0 {
					t.Errorf("the picture scrolls by %v and %v", s.MaxX, s.MaxY)
				}
			}},
		{name: "D3 a file opened, its text", s: rec(""), do: all(file("季度报告.pdf", 12, false), designOpenFile),
			rows:  rows(dHead, "返回输入框|季度报告.pdf|12 页", dReport),
			check: func(t *testing.T, a *app, _ *ui.Tester) { designFace(t, a, 508, 460) }},

		{name: "E1 any number of pictures, in a list that scrolls", s: rec(dShort), do: designPictures(12), scrolled: names(7, 12),
			rows: rows(dHead, sixPictures, dField, said(dShort), dSend),
			check: func(t *testing.T, _ *app, tt *ui.Tester) {
				first, _ := tt.Find("预览 图1")
				if field, _ := tt.Find(dField); abs32(field.Y-(first.Y-12+196+6)) > 1 || designCount(tt, "移除这张图片") != 12 {
					t.Errorf("the list is not 196 high: %+v, the field %+v", first, field)
				}
				designScrolls(t, tt, "预览 图1", "预览 图12", dField)
			}},
		{name: "E2 more than the model takes", field: "总结这份报告", do: all(file("季度报告.pdf", 12, false), refused(llm.CodeContextLength, map[string]string{"detail": "最多 20 万字"})),
			rows: rows(dHead, "模型收不下这么多内容（最多 20 万字），请去掉一些再发", "预览 季度报告.pdf"+dPDF, dField, dIdle)},
		{name: "E3 a file type Voxt does not read", s: rec(dShort), do: func(_ *testing.T, a *app) { designAdd(a, "/tmp/预算.xlsx") },
			rows: rows(dHead, "不支持这种文件类型：预算.xlsx", dField, said(dShort), dStop)},
		{name: "E4 a model that takes no pictures", field: dTyped, do: all(chart, refused(llm.CodeNoImages, nil)), check: thumb,
			rows: rows(dHead, "当前模型看不了图片，请在设置里换一个模型", "预览 粘贴的图片|移除这张图片", dField, dIdle)},
		{name: "E5 a failed send keeps the speech, with Try again", selection: dSelected,
			do:   all(refused(llm.CodeNetwork, nil), func(_ *testing.T, a *app) { a.box.failed, a.box.instruction = true, dShort }),
			rows: rows("改写|重试|更多|关闭", "无法连接所选模型，请检查网络后重试", quote, dField, "说的指令|"+dShort, dSend)},

		{name: "F1 just sent", selection: dSelected, s: writing(dShort, ""), rows: rows(bubble, "写作中", dField, "停止")},
		{name: "F2 the answer being written", selection: dSelected, s: writing(dShort, dDraft), rows: rows(bubble, dDraft, dField, "停止")},
		{name: "F3 typing during the answer", selection: dSelected, field: dMore, s: writing(dShort, dDraft), rows: rows(bubble, dDraft, dField, "停止|发送|KEYS")},
		{name: "F4 speaking during the answer", selection: dSelected, s: rec(dMore), do: func(_ *testing.T, a *app) {
			bg := session.Snapshot{ID: "r1", Kind: store.KindRewrite, Card: true, HeardAt: time.Now(), Selection: dSelected, State: session.Composing, Raw: dShort, Draft: dDraft}
			snap(a, bg)
			a.bgID, a.bgSess, a.bgSlot = "r1", bg, a.slot
			a.boxDictationID, a.boxDictationAsk = "d1", true
		}, rows: rows(bubble, dDraft, dField, said(dMore), "停止|发送|KEYS")},
		{name: "F5 the answer, to copy, insert or ask about", answered: true, off: true, rows: rows(bubble, dAnswer, "复制|插入", dField, "添加|就此提问|发送|KEYS")},
		{name: "F6 asking on, the answer above", answered: true, s: rec("再加一句，可以线上参加"), rows: rows(bubble, dAnswer, dField, said("再加一句，可以线上参加"), dStop)},

		{name: "G1 all six together", selection: dSelected, field: "第二段写得短一点", s: rec(dShort), do: all(designCopy, chart, room, file("季度报告.pdf", 12, false)),
			rows: rows(dHead, quotes, "预览 粘贴的图片|移除这张图片|预览 会议室.jpg", "预览 季度报告.pdf"+dPDF, dField, said(dShort), dSend)},
		{name: "G2 all six sent, the answer being written", sent: func(t *testing.T) *app {
			return designSent(t, all(designCopy, chart, room, file("季度报告.pdf", 12, false)))
		}, rows: rows(dHead, "粘贴的图片|会议室.jpg|PDF|季度报告.pdf|PDF，12 页", dShort, dSelected, dDraft, dField, "停止")},

		{name: "H1 the usual size", selection: dSelected, field: dTyped, s: rec(dShort), rows: rows(dHead, quote, dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designRoom(t, a, tt, dSelected, 508, 400, 170)
				designAbove(t, tt, dSelected)
			}},
		{name: "H1 the field grows with the text, the window stays", field: "通知\n时间：下周二 15:00\n地点：三楼 301\n语气正式", s: rec(""), rows: rows(dHead, dField, said("正在听"), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designRoom(t, a, tt, dField, 508, 400, 190)
				if field, _ := tt.Find(dField); field.H < 60 || field.H > 90 {
					t.Errorf("four lines are %v high", field.H)
				}
			}},
		{name: "H2 dragged larger, long text takes a third and scrolls", field: dNote + "\n" + dNote, s: rec(""), do: func(_ *testing.T, a *app) { designSize(a) },
			rows: rows(dHead, dField, said("正在听"), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designRoom(t, a, tt, dField, 720, 520, 200)
				if field, _ := tt.Find(dField); field.H < 520*.3 || field.H > 520*.36 {
					t.Errorf("long text is %v high in a window of 520", field.H)
				}
			}},
		{name: "H2 dragged larger, the room stays empty", selection: dSelected, field: dTyped, s: rec(dShort), do: func(_ *testing.T, a *app) { designSize(a) },
			rows: rows(dHead, quote, dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designRoom(t, a, tt, dSelected, 720, 520, 290)
				designAbove(t, tt, dSelected)
				designLines(t, a, tt, dField, 2)
			}},
		{name: "H2 dragged larger, long text beside pictures takes four lines", field: dNote, s: rec(""), do: all(chart, func(_ *testing.T, a *app) { designSize(a) }),
			rows: rows(dHead, "预览 粘贴的图片|移除这张图片", dField, said("正在听"), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				if field, _ := tt.Find(dField); field.H < 60 || field.H > 90 {
					t.Errorf("the text beside a picture is %v high", field.H)
				}
			}},
		{name: "H3 dragged larger, long text leaves the answer its room", answered: true, field: dNote, do: func(_ *testing.T, a *app) { designSize(a) },
			rows: rows(bubble, dAnswer, "复制|插入", dField, "添加|就此提问|发送|KEYS"),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				if field, _ := tt.Find(dField); field.H < 90 || field.H > 130 {
					t.Errorf("the text under an answer is %v high", field.H)
				}
			}},
		{name: "H3 dragged larger, Copy and Insert under the answer", answered: true, off: true, do: func(_ *testing.T, a *app) { designSize(a) },
			rows: rows(bubble, dAnswer, "复制|插入", dField, "添加|就此提问|发送|KEYS"),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designFace(t, a, 720, 520)
				answer, _ := tt.Find(dAnswer)
				buttons, _ := tt.Find("复制")
				field, _ := tt.Find(dField)
				if gap := buttons.Y - answer.Y - answer.H; gap < 0 || gap > 16 || field.Y-buttons.Y < 150 {
					t.Errorf("the answer %+v, its buttons %+v, the field %+v", answer, buttons, field)
				}
			}},
		{name: "H4 dragged larger, more pictures at once", s: rec(dShort), do: all(func(_ *testing.T, a *app) { designSize(a) }, designPictures(8)),
			rows:  rows(dHead, "预览 图1|移除这张图片|预览 图2|预览 图3|预览 图4", "预览 图5|预览 图6|预览 图7|预览 图8", dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, _ *ui.Tester) { designFace(t, a, 720, 520) }},

		{name: "I1 many pictures scroll by themselves", s: rec(dShort), do: designPictures(12), scrolled: names(7, 12),
			rows:  rows(dHead, sixPictures, dField, said(dShort), dSend),
			check: func(t *testing.T, _ *app, tt *ui.Tester) { designScrolls(t, tt, "预览 图4", "预览 图12", dField) }},
		{name: "I2 long text shows six lines", field: dNote, s: rec(dShort), rows: rows(dHead, dField, said(dShort), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designLines(t, a, tt, dField, 6)
				field, _ := tt.Find(dField)
				if words, _ := tt.Find(dShort); abs32(words.Y-field.Y-field.H-8) > 1.5 {
					t.Errorf("the text %+v does not end at the line over the speech %+v", field, words)
				}
			}},
		{name: "I3 long speech shows six lines and scrolls up", field: dTyped, s: rec(dLong), rows: rows(dHead, dField, said(dLong), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designLines(t, a, tt, dLong, 6)
				r, _ := tt.Find(dLong)
				tt.Scroll(r.X+20, r.Y+20, 0, -3000)
				frames(tt)
				if y := a.box.ui.heardScroll.Y; y != 0 {
					t.Errorf("scrolled up, the speech is at %v", y)
				}
			}},
		{name: "I4 all three long, four lines each, Send in view", field: dNote, s: rec(dLong), do: designPictures(12), scrolled: names(7, 12),
			rows: rows(dHead, sixPictures, dField, said(dLong), dSend),
			check: func(t *testing.T, a *app, tt *ui.Tester) {
				designLines(t, a, tt, dField, 4)
				designLines(t, a, tt, dLong, 4)
				send, _ := tt.Find("发送")
				if _, h := a.boxFace(); send.Y+send.H > float32(layout.Pad+h) {
					t.Errorf("Send %+v is outside a face %d high", send, h)
				}
			}},
	}
}

func designCount(tt *ui.Tester, label string) (n int) {
	for _, text := range tt.Texts() {
		if text == label {
			n++
		}
	}
	return n
}

// designRows checks that the card shows these rows and nothing else: each
// under the one before it, a row's items side by side.
func designRows(t *testing.T, tt *ui.Tester, rows, scrolled []string) {
	t.Helper()
	known := append([]string{"调整卡片大小"}, scrolled...)
	foot := float32(0)
	for _, row := range rows {
		if row == "---" {
			foot = 0
			continue
		}
		var first ui.Rect
		bottom, x := float32(0), float32(0)
		for i, label := range strings.Split(strings.ReplaceAll(row, "KEYS", i18n.Keys("⌘↵")), "|") {
			known = append(known, label)
			r, ok := tt.Find(label)
			if !ok {
				t.Errorf("no %q in %q", label, tt.Texts())
				continue
			}
			if i == 0 {
				first = r
			}
			if r.W <= 0 || r.H <= 0 || r.Y < foot-1 || r.X < x-1 || r.Y >= first.Y+first.H || first.Y >= r.Y+r.H {
				t.Errorf("%q is at %+v, not in the row of %+v under %v", label, r, first, foot)
			}
			x, bottom = r.X, max(bottom, r.Y+r.H)
		}
		foot = bottom
	}
	for _, text := range tt.Texts() {
		if !slices.Contains(known, text) {
			t.Errorf("the card shows %q too", text)
		}
	}
}

func TestRewriteDesign(t *testing.T) {
	for _, x := range rewriteDesign() {
		t.Run(x.name, func(t *testing.T) {
			if x.sent != nil {
				a := x.sent(t)
				tt := hudTester(a.boxView, boxWinW, boxWinH)
				fitBox(a, tt)
				designRows(t, tt, x.rows, nil)
				designPaint(t, a, tt, x.rows)
				return
			}
			a, _, _ := newTestApp(t)
			setGeometryLanguage("zh-Hans")(t, a)
			a.box = rewriteBox{open: true, shown: true, session: "r1", selection: x.selection, area: mygo.Rectangle{Width: 1512, Height: 900}}
			if x.answered {
				a.answer = answerCard{open: true, id: "r0", kind: store.KindRewrite, text: dAnswer, conversation: true,
					turns: []compose.Turn{{Instruction: dShort, Selection: dSelected, Answer: compose.Answer{Content: dAnswer}}}}
				a.followUp = "r0"
			}
			if x.do != nil {
				x.do(t, a)
			}
			s := x.s
			if s.State == (session.Snapshot{}).State {
				a.box.session = ""
			} else {
				s.ID, s.Kind, s.Card, s.HeardAt, s.Selection = "r1", store.KindRewrite, true, time.Now(), x.selection
				if a.boxDictationID != "" {
					s.ID, s.Kind, s.Card, s.Selection = a.boxDictationID, store.KindTranscribe, false, ""
				}
				snap(a, s)
			}
			a.boxActions().textChanged(x.field)
			a.box.text = x.field
			tt := hudTester(a.boxView, boxWinW, boxWinH)
			fitBox(a, tt)
			designRows(t, tt, x.rows, x.scrolled)
			designPaint(t, a, tt, x.rows)
			state := a.boxViewState()
			placeholder := x.placeholder
			if placeholder == "" {
				placeholder = "问问 Voxt…"
			}
			if a.box.ui.text != x.field || state.EditorPlaceholder != placeholder {
				t.Errorf("the field holds %q, or says %q", a.box.ui.text, state.EditorPlaceholder)
			}
			if off := !state.CanSend && !state.CanInterrupt; slices.Contains(tt.Texts(), "发送") && off != x.off {
				t.Errorf("Send is off: %v, want %v", off, x.off)
			}
			if x.check != nil {
				x.check(t, a, tt)
			}
		})
	}
}
