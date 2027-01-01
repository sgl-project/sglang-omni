package uitext

import (
	"fmt"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
)

func TestResponsesOnlyText(t *testing.T) {
	msg, more := ModelErrorText(&llm.Error{Code: llm.CodeResponsesOnly, Status: 404})
	if !strings.Contains(msg, "API format") || !strings.Contains(more, llm.CodeResponsesOnly) {
		t.Errorf("%q, %q", msg, more)
	}
}

func TestModelErrorTextForTranslator(t *testing.T) {
	translator := i18n.NewTranslator("zh-Hans")
	msg, more := ModelErrorTextFor(translator, local.ErrNotInstalled)
	if msg != translator.T("The model is not installed.") || more != local.ErrNotInstalled.Error() {
		t.Fatalf("translator error text: %q, %q", msg, more)
	}
}

func TestPlanErrorTexts(t *testing.T) {
	for code, want := range map[string]string{
		llm.CodeSignIn:      "Sign in again",
		llm.CodeUsageLimit:  "usage limit",
		llm.CodeNotEligible: "cannot use Codex",
	} {
		if msg, _ := ModelErrorText(&llm.Error{Code: code}); !strings.Contains(msg, want) {
			t.Errorf("%s: %q", code, msg)
		}
	}
}

// TestNoGPUText: a local server that found no GPU to run on says so, not
// "try again".
func TestInvalidJSONErrorText(t *testing.T) {
	err := &llm.Error{Code: llm.CodeInvalidJSON}
	for _, tc := range []struct{ locale, want string }{
		{"en", "The language model returned a response that is not valid JSON, so Voxt could not use it. Check the model's settings, then try again."},
		{"zh-Hans", "语言模型返回的内容不是有效 JSON，Voxt 无法使用。请检查模型设置，然后重试。"},
	} {
		msg, more := ModelErrorTextFor(i18n.NewTranslator(tc.locale), err)
		if msg != tc.want {
			t.Errorf("%s: got %q, want %q", tc.locale, msg, tc.want)
		}
		if !strings.Contains(more, llm.CodeInvalidJSON) {
			t.Errorf("%s: technical detail %q omits %s", tc.locale, more, llm.CodeInvalidJSON)
		}
	}
}

func TestNoGPUText(t *testing.T) {
	err := &asr.Error{Kind: asr.KindServer, Detail: "the local speech model did not start", Err: fmt.Errorf("%w: no usable NVIDIA GPU", asr.ErrNoGPU)}
	for _, tc := range []struct{ locale, want string }{{"en", "NVIDIA GeForce RTX 20"}, {"zh-Hans", "RTX 20 系列"}} {
		if msg, _ := ModelErrorTextFor(i18n.NewTranslator(tc.locale), err); !strings.Contains(msg, tc.want) {
			t.Errorf("%s: %q", tc.locale, msg)
		}
	}
}
