package providers

import (
	"math"
	"net/url"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Approximate USD per minute at public pay-as-you-go rates.
// https://developers.openai.com/api/docs/models/gpt-transcribe
// https://ai.google.dev/gemini-api/docs/pricing
// https://elevenlabs.io/pricing/api
// https://soniox.com/pricing and https://groq.com/pricing
var speechRates = map[string]float64{
	// https://www.volcengine.com/docs/6561/1359370 (pay-as-you-go)
	"doubao/volc.seedasr.sauc.duration": core.USDPerYuan / 60,
	"doubao/volc.bigasr.sauc.duration":  4.5 * core.USDPerYuan / 60,
	"doubao/volc.bigasr.auc_turbo":      4.5 * core.USDPerYuan / 60,
	// https://docs.bigmodel.cn/cn/guide/start/pricing
	"zhipu/glm-asr-2512": .0002 * 60 * core.USDPerYuan,
	// https://platform.stepfun.com/docs/zh/guides/pricing/details
	"stepfun/step-asr":     .9 * core.USDPerYuan / 60,
	"stepfun/step-asr-1.1": 2.2 * core.USDPerYuan / 60,
	// https://www.siliconflow.cn/pricing
	"siliconflow/Qwen/Qwen3-ASR-1.7B":         .00022 * 60 * core.USDPerYuan,
	"siliconflow/FunAudioLLM/SenseVoiceSmall": 0,
	// https://platform.moss.cn/pricing
	"moss/moss-transcribe-diarize-pro": 2 * core.USDPerYuan / 60,
	// https://dev.meta.ai/models/muse-voice-transcribe
	"muse/muse-voice-transcribe-1.0": .18 / 60,
	// https://fireworks.ai/models (Whisper V3 Turbo)
	"fireworks/whisper-v3-turbo": .0009,
	// https://mimo.mi.com/docs/price/pay-as-you-go (overseas)
	"mimo/mimo-v2.5-asr": .074 / 60,
	// https://help.aliyun.com/zh/model-studio/model-pricing (Beijing)
	"aliyun/qwen3-asr-flash":                    .00022 * 60 * core.USDPerYuan,
	"aliyun/qwen-audio-3.0-asr-flash-streaming": .00033 * 60 * core.USDPerYuan,
	"aliyun/qwen3-asr-flash-realtime":           .00033 * 60 * core.USDPerYuan,
	"aliyun/fun-asr-realtime":                   .00033 * 60 * core.USDPerYuan,
	"aliyun/paraformer-realtime-v2":             .00024 * 60 * core.USDPerYuan,
	// https://platform.minimaxi.com/docs/guides/pricing-paygo
	"minimax/asr-1.0": 2.5 * core.USDPerYuan / 60,
	// https://openrouter.ai/api/v1/models?output_modalities=transcription
	"openrouter/qwen/qwen3-asr-1.7b":           .0000075 * 60,
	"openrouter/stepfun/stepaudio-3-asr-max":   .0001667 * 60,
	"openrouter/deepgram/nova-3":               .0000716666666667 * 60,
	"openrouter/elevenlabs/scribe-v2":          .22 / 60,
	"openrouter/openai/whisper-large-v3-turbo": .00000333 * 60,

	// https://docs.mistral.ai/models/model-cards/voxtral-mini-transcribe-26-02
	"mistral/voxtral-mini-latest":       .003,
	"openai/gpt-live-transcribe":        .017,
	"openai/gpt-4o-transcribe-diarize":  .006,
	"soniox/stt-rt-v4":                  .12 / 60,
	"soniox/stt-rt-preview":             .12 / 60,
	"elevenlabs/scribe_v3":              .20 / 60,
	"elevenlabs/scribe_v2":              .20 / 60,
	"openai/gpt-transcribe":             .0045,
	"openai/whisper-1":                  .006,
	"openai/gpt-4o-mini-transcribe":     .003,
	"openai/gpt-4o-transcribe":          .006,
	"gemini/gemini-transcribe-live-1":   .0064,
	"gemini/gemini-transcribe-1":        .0032,
	"gemini/gemini-3.5-transcribe-live": .009,
	"gemini/gemini-3.5-transcribe":      .005,
	"soniox/stt-rt-v6":                  .12 / 60,
	"groq/whisper-large-v3-turbo":       .04 / 60,
	"groq/whisper-large-v3":             .111 / 60,
}

// USD per million audio input and transcript output tokens.
var speechTokenRates = map[string]struct{ input, output float64 }{
	"openrouter/qwen/qwen-audio-3.1-asr-flash": {.15, .47},
	"gemini/gemini-3.5-transcribe":             {2, 12},
	"gemini/gemini-3.5-transcribe-live":        {3.5, 21},
	"gemini/gemini-transcribe-1":               {1.25, 7.5},
	"gemini/gemini-transcribe-live-1":          {2.5, 15},
}

// SpeechPrice keeps a returned charge distinct from the reference value.
type SpeechPrice struct {
	Spend, Value      int64
	Known, ValueKnown bool
}

func SpeechCost(p settings.Provider, audio time.Duration, u asr.Usage) SpeechPrice {
	if p.ID == "" {
		return SpeechPrice{Known: true, ValueKnown: true}
	}
	if endpoint, err := url.Parse(p.Endpoint); err == nil && core.IsLoopback(endpoint.Hostname()) {
		return SpeechPrice{Known: true, ValueKnown: true}
	}
	if len(u.Parts) == 0 {
		return speechRequestCost(p, audio.Seconds(), u)
	}
	total := SpeechPrice{Known: true, ValueKnown: true}
	for _, part := range u.Parts {
		price := speechRequestCost(p, part.Seconds, part)
		total.Spend += price.Spend
		total.Value += price.Value
		total.Known = total.Known && price.Known
		total.ValueKnown = total.ValueKnown && price.ValueKnown
	}
	return total
}

func speechRequestCost(p settings.Provider, seconds float64, u asr.Usage) SpeechPrice {
	if u.Seconds > 0 {
		seconds = u.Seconds
	}
	model := SpeechModel(p)
	key := p.ID + "/" + model
	if p.ID == OpenRouterASR {
		if strings.HasPrefix(model, "openai/gpt-") {
			key = model
		}
		if model == "google/gemini-3.5-transcribe" {
			key = "gemini/gemini-3.5-transcribe"
		}
	}
	if (p.ID == "aliyun" || strings.HasPrefix(key, "openai/")) && len(key) > 11 && key[len(key)-11] == '-' {
		if _, err := time.Parse(time.DateOnly, key[len(key)-10:]); err == nil {
			key = key[:len(key)-11]
		}
	}
	value, ok := speechReference(key, p, seconds, u)
	price := SpeechPrice{Spend: value, Value: value, Known: ok, ValueKnown: ok}
	if usd := u.ReportedUSD; usd != nil && *usd >= 0 && *usd < 1e6 {
		price.Spend = int64(math.Round(*usd * 1e6))
		price.Known = true
	}
	return price
}

func speechReference(key string, p settings.Provider, seconds float64, u asr.Usage) (int64, bool) {
	if key == "zhipu/glm-asr-2512" && u.Input > 0 {
		return int64(math.Round(float64(u.Input) * 16 * core.USDPerYuan)), true
	}
	if u.Input > 0 && u.Output > 0 {
		if rates, ok := speechTokenRates[key]; ok {
			return int64(math.Round(float64(u.Input)*rates.input + float64(u.Output)*rates.output)), true
		}
	}
	// OpenAI reports audio, text input and output separately on token-billed models.
	in := u.InputDetails
	if in.Audio > 0 && in.Text >= 0 && u.Output >= 0 {
		switch key {
		case "openai/gpt-4o-mini-transcribe", "openai/gpt-4o-transcribe", "openai/gpt-4o-transcribe-diarize":
			units := float64(in.Audio)*3 + float64(in.Text)*1.25 + float64(u.Output)*5
			if key != "openai/gpt-4o-mini-transcribe" {
				units *= 2
			}
			return int64(math.Round(units)), true
		}
	}

	if seconds <= 0 {
		return 0, false
	}
	rate, known := speechRates[key]
	if p.ID == "soniox" && known && !SpeechStreaming(p) {
		rate = .10 / 60
	}
	if p.ID == "groq" {
		seconds = max(seconds, 10)
	}
	return int64(math.Round(seconds / 60 * rate * 1e6)), known
}
