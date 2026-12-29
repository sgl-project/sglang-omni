package main

import (
	"reflect"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestMeetingNamePartsColourSpeakers(t *testing.T) {
	names := map[string]string{"s1": "王芳", "s2": "王芳芳", "s3": "李", "me": "Alex"}
	got := meetingNameParts("王芳芳和王芳确认了时间，Alex 会跟进，李负责测试。", names)
	want := []meetingTextPart{{Text: "王芳芳", Speaker: "s2"}, {Text: "和"}, {Text: "王芳", Speaker: "s1"}, {Text: "确认了时间，Alex 会跟进，李负责测试。"}}
	if !slices.Equal(got, want) {
		t.Fatalf("parts %+v", got)
	}
	if got := meetingNameParts("没有提到任何人。", names); got != nil {
		t.Fatalf("no names, parts %+v", got)
	}
}

// TestMeetingSummaryListsColourSpeakers: a name in the takeaways or the
// to-dos is a part of its own, with its speaker; a list that names nobody has
// no parts.
func TestMeetingSummaryListsColourSpeakers(t *testing.T) {
	summary := func(takeaways, todos []string) meetingSummaryViewState {
		t.Helper()
		blob, err := meeting.Summary{Title: "周会", Body: "讨论了发布。", Takeaways: takeaways, Todos: todos}.EncodeJSON()
		if err != nil {
			t.Fatal(err)
		}
		return buildMeetingDetailViewState(i18n.NewTranslator("en"), meetingDetailStateInput{
			Meeting: store.Meeting{Summary: blob, Speakers: `{"s1":"王芳"}`},
		}).Summary
	}
	named, plain := []string{"周五发布", "王芳负责测试"}, []string{"发会议纪要"}
	parts := [][]meetingTextPart{nil, {{Text: "王芳", Speaker: "s1"}, {Text: "负责测试"}}}
	if got := summary(named, plain); !slices.Equal(got.Takeaways, named) || !reflect.DeepEqual(got.TakeawayParts, parts) || got.TodoParts != nil {
		t.Errorf("a name in the takeaways: %+v", got)
	}
	if got := summary(plain, named); !slices.Equal(got.Todos, named) || !reflect.DeepEqual(got.TodoParts, parts) || got.TakeawayParts != nil {
		t.Errorf("a name in the to-dos: %+v", got)
	}
}
