package voxtcore

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
)

type captureChatter struct {
	fn func(ctx context.Context, req llm.Request) (llm.Response, error)
}

func (f captureChatter) Chat(ctx context.Context, req llm.Request) (llm.Response, error) {
	return f.fn(ctx, req)
}

func TestTranscribeUsesChinesePromptForChineseDictationOnEnglishDevice(t *testing.T) {
	var captured llm.Request
	backend := captureChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		captured = req
		return llm.Response{Text: "<output>第一点明天开会，第二点发周报。</output>"}, nil
	}}
	res, err := transcribe(context.Background(), backend, nil, ProcessRequest{
		Task:         "transcribe",
		Text:         "嗯，第一点我们明天开会，不对，后天开会，第二点把周报发给小李。",
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true, Structure: true},
	}, false)
	if err != nil {
		t.Fatalf("transcribe failed: %v", err)
	}
	if res.Text != "第一点明天开会，第二点发周报。" {
		t.Fatalf("unexpected text %q", res.Text)
	}
	var sys string
	for _, m := range captured.Messages {
		if m.Role == "system" {
			sys = m.Content
		}
	}
	if !strings.Contains(sys, "基础清理") || !strings.Contains(sys, "结构整理") || !strings.Contains(sys, "篇幅自适应") {
		t.Fatalf("expected shared compose zh-Hans cleanup+structure rules, got: %q", sys)
	}
}

func TestTranscribeTraditionalChineseDoesNotForceSimplified(t *testing.T) {
	var sys string
	backend := captureChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		for _, m := range req.Messages {
			if m.Role == "system" {
				sys = m.Content
			}
		}
		return llm.Response{Text: "<output>這個方案不錯，但是介面需要微調。</output>"}, nil
	}}
	res, err := transcribe(context.Background(), backend, nil, ProcessRequest{
		Task:         "transcribe",
		Text:         "嗯，這個方案不錯，但是介面需要微調。",
		MainLanguage: "en",
		Feature:      Feature{Cleanup: true, Structure: true},
	}, false)
	if err != nil {
		t.Fatalf("transcribe failed: %v", err)
	}
	if res.Text != "這個方案不錯，但是介面需要微調。" {
		t.Fatalf("expected Traditional Chinese preserved, got %q", res.Text)
	}
	if strings.Contains(sys, "简体中文") {
		t.Fatalf("system prompt must not ask for Simplified Chinese when auto-selecting zh: %q", sys)
	}
}

func TestTranscribeSharedStructureRulesRespectFlagAndUserRulesOrder(t *testing.T) {
	captureSystem := func(text, mainLang string, structure bool, rules string) string {
		var sys string
		backend := captureChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
			for _, m := range req.Messages {
				if m.Role == "system" {
					sys = m.Content
				}
			}
			return llm.Response{Text: "<output>ok</output>"}, nil
		}}
		if _, err := transcribe(context.Background(), backend, nil, ProcessRequest{
			Task:         "transcribe",
			Text:         text,
			MainLanguage: mainLang,
			Feature:      Feature{Cleanup: true, Structure: structure, Prompt: rules},
		}, false); err != nil {
			t.Fatalf("transcribe failed: %v", err)
		}
		return sys
	}

	zhOn := captureSystem("首先界面很简洁，其次分段自然。", "en", true, "口吻更亲切")
	if !strings.Contains(zhOn, "篇幅自适应") || strings.Index(zhOn, "篇幅自适应") > strings.Index(zhOn, "附加规则：") {
		t.Fatalf("expected user rules after shared compose structure rules")
	}
	zhOff := captureSystem("首先界面很简洁。", "zh", false, "")
	if strings.Contains(zhOff, "篇幅自适应") || strings.Contains(zhOff, "结构整理") {
		t.Fatalf("did not expect structure rules when Structure=false")
	}
	enOn := captureSystem("First the UI is clean. Second paragraphing feels natural.", "en", true, "")
	if !strings.Contains(enOn, "Adapt structure to length") || !strings.Contains(enOn, "blank lines") {
		t.Fatalf("expected shared compose English structure rules, got: %q", enOn)
	}
}

func TestTranscribeStructureRulesAreCacheStableAcrossInputLengths(t *testing.T) {
	var systems []string
	backend := captureChatter{fn: func(ctx context.Context, req llm.Request) (llm.Response, error) {
		for _, m := range req.Messages {
			if m.Role == "system" {
				systems = append(systems, m.Content)
			}
		}
		return llm.Response{Text: "<output>ok</output>"}, nil
	}}
	for _, sample := range []string{
		"明天见。",
		"今天讨论了三件事：第一是界面简洁度，第二是长短文自适应分段，第三是保留说话人原本的语气，最后确认一下周五上线时间。",
	} {
		if _, err := transcribe(context.Background(), backend, nil, ProcessRequest{
			Task:         "transcribe",
			Text:         sample,
			MainLanguage: "zh",
			Feature:      Feature{Cleanup: true, Structure: true},
		}, false); err != nil {
			t.Fatalf("transcribe failed: %v", err)
		}
	}
	if len(systems) != 2 || systems[0] != systems[1] {
		t.Fatalf("expected byte-identical system prompt across inputs for KV prompt cache reuse")
	}
}
