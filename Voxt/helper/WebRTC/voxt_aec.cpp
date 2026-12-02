// The C face of WebRTC's audio processing module with only its echo
// canceller (AEC3) on: helper/Sources/CWebRTCAEC/voxt_aec.h.
#include "voxt_aec.h"

#include <webrtc/modules/audio_processing/include/audio_processing.h>

struct VoxtAEC {
    rtc::scoped_refptr<webrtc::AudioProcessing> apm;
    webrtc::StreamConfig stream;
    int samples;
};

VoxtAEC *voxt_aec_new(int sample_rate) {
    if (sample_rate != 8000 && sample_rate != 16000 && sample_rate != 32000 && sample_rate != 48000) return nullptr;
    rtc::scoped_refptr<webrtc::AudioProcessing> apm = webrtc::AudioProcessingBuilder().Create();
    if (!apm) return nullptr;
    webrtc::AudioProcessing::Config config;
    config.echo_canceller.enabled = true;
    config.echo_canceller.mobile_mode = false;
    apm->ApplyConfig(config);
    return new VoxtAEC{apm, webrtc::StreamConfig(sample_rate, 1), sample_rate / 100};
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
