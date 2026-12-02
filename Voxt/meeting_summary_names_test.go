package main

import (
	"slices"
	"testing"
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
