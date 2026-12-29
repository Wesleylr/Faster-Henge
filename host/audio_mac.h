#ifndef HENGEVM_AUDIO_MAC_H
#define HENGEVM_AUDIO_MAC_H

#include "virtio_snd.h"

/* Play the guest's virtio-snd output (and capture input when HV_SND_INPUT=1). */
void hv_audio_attach(HvVirtioSnd *d);
/* Stops and disposes the output/input units, waiting for their last callbacks. */
void hv_audio_detach(void);
/* Optional host hook (iOS) invoked on audio_q to lazily switch AVAudioSession
   to .playAndRecord (active=1, return 0 if mic permission granted) or back to
   .playback (active=0). */
void hv_audio_set_input_session_cb(int (*cb)(int active));

#endif
