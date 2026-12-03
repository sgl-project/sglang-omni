// C wrapper around WebRTC's audio processing module with only its echo
// canceller (AEC3) on: helper/Sources/CWebRTCAEC/voxt_aec.h.
#include "voxt_aec.h"

#include <webrtc/modules/audio_processing/include/audio_processing.h>

#include <mutex>

struct VoxtAEC {
    rtc::scoped_refptr<webrtc::AudioProcessing> apm;
    webrtc::StreamConfig stream;
    int latency;
};

static rtc::scoped_refptr<webrtc::AudioProcessing> make_apm() {
    rtc::scoped_refptr<webrtc::AudioProcessing> apm = webrtc::AudioProcessingBuilder().Create();
    if (!apm) return apm;
    webrtc::AudioProcessing::Config config;
    config.echo_canceller.enabled = true;
    config.echo_canceller.mobile_mode = false;
    apm->ApplyConfig(config);
    return apm;
}

// AEC3 reblocks the audio internally, so its output is its input from a
// fixed number of samples earlier (128 at 16 kHz). Measured with a click
// through a separate canceller with nothing played; the click comes after
// half a second of silence because one at the very first sample comes out
// early and does not show the steady-state latency.
static int measure_latency(int sample_rate) {
    rtc::scoped_refptr<webrtc::AudioProcessing> apm = make_apm();
    if (!apm) return 0;
    webrtc::StreamConfig stream(sample_rate, 1);
    const int n = sample_rate / 100;
    float silence[480] = {0}, played[480], block[480];
    const int warm = 50, click = warm * n;
    int best = 0;
    float peak = 0;
    for (int b = 0; b < warm + 10; b++) {
        const float *render_in[1] = {silence};
        float *render_out[1] = {played};
        apm->ProcessReverseStream(render_in, stream, stream, render_out);
        for (int i = 0; i < n; i++) block[i] = b * n + i == click ? 0.5f : 0.f;
        const float *capture_in[1] = {block};
        float *capture_out[1] = {block};
        apm->ProcessStream(capture_in, stream, stream, capture_out);
        for (int i = 0; i < n; i++) {
            if (b >= warm && block[i] > peak) { peak = block[i]; best = b * n + i - click; }
        }
    }
    return best;
}

// The same for every canceller at a rate: measured once.
static int latency_at(int sample_rate) {
    static std::mutex lock;
    static int known[4] = {-1, -1, -1, -1};
    const int i = sample_rate == 8000 ? 0 : sample_rate == 16000 ? 1 : sample_rate == 32000 ? 2 : 3;
    std::lock_guard<std::mutex> hold(lock);
    if (known[i] < 0) known[i] = measure_latency(sample_rate);
    return known[i];
}

VoxtAEC *voxt_aec_new(int sample_rate) {
    if (sample_rate != 8000 && sample_rate != 16000 && sample_rate != 32000 && sample_rate != 48000) return nullptr;
    rtc::scoped_refptr<webrtc::AudioProcessing> apm = make_apm();
    if (!apm) return nullptr;
    return new VoxtAEC{apm, webrtc::StreamConfig(sample_rate, 1), latency_at(sample_rate)};
}

void voxt_aec_free(VoxtAEC *aec) { delete aec; }

int voxt_aec_process(VoxtAEC *aec, const float *reference, float *capture) {
    float played[480];
    const float *render_in[1] = {reference};
    float *render_out[1] = {played};
    int err = aec->apm->ProcessReverseStream(render_in, aec->stream, aec->stream, render_out);
    if (err != 0) return err;
    const float *capture_in[1] = {capture};
    float *capture_out[1] = {capture};
    return aec->apm->ProcessStream(capture_in, aec->stream, aec->stream, capture_out);
}

int voxt_aec_delay_ms(VoxtAEC *aec) {
    webrtc::AudioProcessingStats stats = aec->apm->GetStatistics();
    return stats.delay_ms ? *stats.delay_ms : -1;
}

int voxt_aec_latency(VoxtAEC *aec) { return aec->latency; }
