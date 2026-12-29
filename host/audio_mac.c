/* The guest's sound on the host (Mac or iOS): the default output device through an AudioUnit
   whose render callback pulls PCM straight from the virtio-snd ring. The unit
   is set to the stream's own format, and CoreAudio converts to the device. */
#include "audio_mac.h"

#include <AudioToolbox/AudioToolbox.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdlib.h>

/* The Mac's default output device, or the iOS app's own output (the app sets its audio session to playback). */
#if TARGET_OS_IPHONE
#define HV_OUTPUT_UNIT kAudioUnitSubType_RemoteIO
#define HV_INPUT_UNIT  kAudioUnitSubType_RemoteIO
#else
#include <CoreAudio/CoreAudio.h>
#define HV_OUTPUT_UNIT kAudioUnitSubType_DefaultOutput
#define HV_INPUT_UNIT  kAudioUnitSubType_HALOutput
#endif
#include <stdio.h>

/* CoreAudio RemoteIO creation/init/start/stop can block for hundreds of milliseconds
   on iOS; keep all AudioUnit calls off the guest CPU thread and dev_mu. */
static dispatch_queue_t audio_q;
static dispatch_once_t queue_once;
static _Atomic int queue_ready;
static os_unfair_lock state_lock = OS_UNFAIR_LOCK_INIT;
static uint64_t want_gen;
static int want_run, want_dirty, apply_pending;
static HvVirtioSnd *want_dev;
static unsigned want_ch, want_fmt, want_rate;
static _Atomic int start_failed;

/* Capture state (stream 1, HV_SND_INPUT=1). */
static uint64_t cap_want_gen;
static int cap_want_run;
static HvVirtioSnd *cap_want_dev;
static unsigned cap_want_ch, cap_want_fmt, cap_want_rate;
static _Atomic int cap_start_failed;
static int (* _Atomic input_session_cb)(int active);

/* Owned exclusively by audio_q. */
static AudioComponentInstance unit;
static int unit_running;
static HvVirtioSnd *cur_dev;
static unsigned cur_channels, cur_format, cur_rate;

static AudioComponentInstance cap_unit;
static int cap_unit_running, cap_session_active;
static HvVirtioSnd *cap_cur_dev;
static unsigned cap_cur_channels, cap_cur_format, cap_cur_rate;
static uint8_t *cap_buf;
static uint32_t cap_buf_bytes;

static void ensure_queue(void) {
    dispatch_once(&queue_once, ^{
        audio_q = dispatch_queue_create("hengevm.audio",
                                        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        atomic_store(&queue_ready, 1);
    });
}

static OSStatus render(void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts, UInt32 bus,
                       UInt32 frames, AudioBufferList *io) {
    (void)flags, (void)ts, (void)bus, (void)frames;
    HvVirtioSnd *d = ref;
    for (UInt32 i = 0; i < io->mNumberBuffers; i++)
        hv_virtio_snd_pull(d, io->mBuffers[i].mData, io->mBuffers[i].mDataByteSize);
    return noErr;
}

static OSStatus capture_cb(void *ref, AudioUnitRenderActionFlags *flags, const AudioTimeStamp *ts, UInt32 bus,
                           UInt32 frames, AudioBufferList *io) {
    (void)io;
    HvVirtioSnd *d = ref;
    if (!cap_unit || !cap_buf || !d->cap_frame_bytes) return noErr;
    uint32_t bytes = frames * cap_cur_channels * (cap_cur_format == HV_VSND_FMT_S16 ? 2u : 4u);
    if (bytes > cap_buf_bytes) return noErr;
    AudioBufferList abl;
    abl.mNumberBuffers = 1;
    abl.mBuffers[0].mNumberChannels = cap_cur_channels;
    abl.mBuffers[0].mDataByteSize = bytes;
    abl.mBuffers[0].mData = cap_buf;
    if (AudioUnitRender(cap_unit, flags, ts, bus, frames, &abl) == noErr)
        hv_virtio_snd_push(d, cap_buf, abl.mBuffers[0].mDataByteSize);
    return noErr;
}

static void dispose_unit(void) {
    if (unit) {
        AudioOutputUnitStop(unit);
        AudioUnitUninitialize(unit);
        AudioComponentInstanceDispose(unit);
        unit = NULL;
    }
    unit_running = 0;
    cur_dev = NULL;
    cur_channels = cur_format = cur_rate = 0;
}

static void dispose_cap_unit(void) {
    if (cap_unit) {
        AudioOutputUnitStop(cap_unit);
        AudioUnitUninitialize(cap_unit);
        AudioComponentInstanceDispose(cap_unit);
        cap_unit = NULL;
    }
    free(cap_buf);
    cap_buf = NULL;
    cap_buf_bytes = 0;
    cap_unit_running = 0;
    cap_cur_dev = NULL;
    cap_cur_channels = cap_cur_format = cap_cur_rate = 0;
    if (cap_session_active) {
        int (*cb)(int) = atomic_load(&input_session_cb);
        if (cb) cb(0);
        cap_session_active = 0;
    }
}

static void apply_capture(int run, HvVirtioSnd *d, unsigned channels, unsigned format, unsigned rate_hz, uint64_t gen) {
    if (!run || !d) {
        if (cap_unit && cap_unit_running) AudioOutputUnitStop(cap_unit);
        cap_unit_running = 0;
        if (!d) dispose_cap_unit();
        else if (cap_session_active) {
            dispose_cap_unit(); /* release mic & switch iOS AVAudioSession back to .playback */
        }
        return;
    }
    if (cap_unit && (d != cap_cur_dev || channels != cap_cur_channels || format != cap_cur_format || rate_hz != cap_cur_rate))
        dispose_cap_unit();
    if (!cap_unit) {
        if (!cap_session_active) {
            int (*cb)(int) = atomic_load(&input_session_cb);
            if (cb) {
                if (cb(1) != 0) {
                    os_unfair_lock_lock(&state_lock);
                    if (cap_want_gen == gen) atomic_store(&cap_start_failed, 1);
                    os_unfair_lock_unlock(&state_lock);
                    return;
                }
                cap_session_active = 1;
            }
        }
        AudioComponentDescription desc = {kAudioUnitType_Output, HV_INPUT_UNIT,
                                          kAudioUnitManufacturer_Apple, 0, 0};
        AudioComponent comp = AudioComponentFindNext(NULL, &desc);
        if (!comp || AudioComponentInstanceNew(comp, &cap_unit) != noErr) {
            cap_unit = NULL;
            dispose_cap_unit();
            os_unfair_lock_lock(&state_lock);
            if (cap_want_gen == gen) atomic_store(&cap_start_failed, 1);
            os_unfair_lock_unlock(&state_lock);
            return;
        }
        UInt32 enable_in = 1, enable_out = 0;
        AudioUnitSetProperty(cap_unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &enable_in, sizeof enable_in);
        AudioUnitSetProperty(cap_unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &enable_out, sizeof enable_out);
#if !TARGET_OS_IPHONE
        AudioDeviceID dev = kAudioObjectUnknown;
        UInt32 dsz = sizeof dev;
        AudioObjectPropertyAddress addr = {kAudioHardwarePropertyDefaultInputDevice,
                                           kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
        if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, NULL, &dsz, &dev) != noErr ||
            dev == kAudioObjectUnknown ||
            AudioUnitSetProperty(cap_unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0, &dev, sizeof dev) != noErr) {
            fprintf(stderr, "hengevm: sound: no default input device available\n");
            dispose_cap_unit();
            os_unfair_lock_lock(&state_lock);
            if (cap_want_gen == gen) atomic_store(&cap_start_failed, 1);
            os_unfair_lock_unlock(&state_lock);
            return;
        }
#endif
        unsigned bytes = format == HV_VSND_FMT_S16 ? 2 : 4;
        AudioStreamBasicDescription f = {0};
        f.mSampleRate = rate_hz;
        f.mFormatID = kAudioFormatLinearPCM;
        f.mFormatFlags = (format == HV_VSND_FMT_FLOAT ? kAudioFormatFlagIsFloat : kAudioFormatFlagIsSignedInteger) |
                         kAudioFormatFlagIsPacked;
        f.mBytesPerPacket = f.mBytesPerFrame = bytes * channels;
        f.mFramesPerPacket = 1;
        f.mChannelsPerFrame = channels;
        f.mBitsPerChannel = bytes * 8;
        AURenderCallbackStruct cb = {capture_cb, d};
        UInt32 max_frames = 4096;
        AudioUnitSetProperty(cap_unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &max_frames, sizeof max_frames);
        cap_buf_bytes = max_frames * bytes * channels;
        cap_buf = calloc(1, cap_buf_bytes);
        cap_cur_dev = d;
        cap_cur_channels = channels, cap_cur_format = format, cap_cur_rate = rate_hz;
        if (!cap_buf ||
            AudioUnitSetProperty(cap_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &f, sizeof f) != noErr ||
            AudioUnitSetProperty(cap_unit, kAudioOutputUnitProperty_SetInputCallback, kAudioUnitScope_Global, 0, &cb, sizeof cb) != noErr ||
            AudioUnitInitialize(cap_unit) != noErr) {
            fprintf(stderr, "hengevm: sound: the input device refused %u ch, format %u, %u Hz\n", channels, format, rate_hz);
            dispose_cap_unit();
            os_unfair_lock_lock(&state_lock);
            if (cap_want_gen == gen) atomic_store(&cap_start_failed, 1);
            os_unfair_lock_unlock(&state_lock);
            return;
        }
    }
    os_unfair_lock_lock(&state_lock);
    int still_want = cap_want_run && cap_want_dev == d && cap_want_gen == gen;
    os_unfair_lock_unlock(&state_lock);
    if (!still_want) {
        dispose_cap_unit();
        return;
    }
    if (!cap_unit_running) {
        if (AudioOutputUnitStart(cap_unit) == noErr) {
            cap_unit_running = 1;
        } else {
            fprintf(stderr, "hengevm: sound: could not start input (%u ch, format %u, %u Hz)\n", channels, format, rate_hz);
            dispose_cap_unit();
            os_unfair_lock_lock(&state_lock);
            if (cap_want_gen == gen) atomic_store(&cap_start_failed, 1);
            os_unfair_lock_unlock(&state_lock);
        }
    }
}

static void apply_loop(void) {
    for (;;) {
        os_unfair_lock_lock(&state_lock);
        if (!want_dirty) {
            apply_pending = 0;
            os_unfair_lock_unlock(&state_lock);
            return;
        }
        want_dirty = 0;
        int run = want_run;
        HvVirtioSnd *d = want_dev;
        unsigned channels = want_ch, format = want_fmt, rate_hz = want_rate;
        uint64_t gen = want_gen;
        int crun = cap_want_run;
        HvVirtioSnd *cd = cap_want_dev;
        unsigned cch = cap_want_ch, cfmt = cap_want_fmt, crate = cap_want_rate;
        uint64_t cgen = cap_want_gen;
        os_unfair_lock_unlock(&state_lock);

        apply_capture(crun, cd, cch, cfmt, crate, cgen);

        if (!run || !d) {
            if (unit && unit_running) AudioOutputUnitStop(unit);
            unit_running = 0;
            if (!d) dispose_unit();
            continue;
        }
        if (unit && (d != cur_dev || channels != cur_channels || format != cur_format || rate_hz != cur_rate)) {
            dispose_unit();
        }
        if (!unit) {
            AudioComponentDescription desc = {kAudioUnitType_Output, HV_OUTPUT_UNIT,
                                              kAudioUnitManufacturer_Apple, 0, 0};
            AudioComponent comp = AudioComponentFindNext(NULL, &desc);
            if (!comp || AudioComponentInstanceNew(comp, &unit) != noErr) {
                unit = NULL;
                os_unfair_lock_lock(&state_lock);
                if (want_gen == gen) atomic_store(&start_failed, 1);
                os_unfair_lock_unlock(&state_lock);
                continue;
            }
            unsigned bytes = format == HV_VSND_FMT_S16 ? 2 : 4;
            AudioStreamBasicDescription f = {0};
            f.mSampleRate = rate_hz;
            f.mFormatID = kAudioFormatLinearPCM;
            f.mFormatFlags = (format == HV_VSND_FMT_FLOAT ? kAudioFormatFlagIsFloat : kAudioFormatFlagIsSignedInteger) |
                             kAudioFormatFlagIsPacked;
            f.mBytesPerPacket = f.mBytesPerFrame = bytes * channels;
            f.mFramesPerPacket = 1;
            f.mChannelsPerFrame = channels;
            f.mBitsPerChannel = bytes * 8;
            AURenderCallbackStruct cb = {render, d};
            if (AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &f, sizeof f) != noErr ||
                AudioUnitSetProperty(unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb) != noErr ||
                AudioUnitInitialize(unit) != noErr) {
                fprintf(stderr, "hengevm: sound: the output device refused %u ch, format %u, %u Hz\n", channels, format, rate_hz);
                AudioComponentInstanceDispose(unit);
                unit = NULL;
                os_unfair_lock_lock(&state_lock);
                if (want_gen == gen) atomic_store(&start_failed, 1);
                os_unfair_lock_unlock(&state_lock);
                continue;
            }
            cur_dev = d;
            cur_channels = channels, cur_format = format, cur_rate = rate_hz;
        }
        os_unfair_lock_lock(&state_lock);
        int still_want = want_run && want_dev == d && want_gen == gen;
        os_unfair_lock_unlock(&state_lock);
        if (!still_want) {
            if (unit && unit_running) AudioOutputUnitStop(unit);
            unit_running = 0;
            continue;
        }
        if (!unit_running) {
            if (AudioOutputUnitStart(unit) == noErr) {
                unit_running = 1;
            } else {
                fprintf(stderr, "hengevm: sound: could not start output (%u ch, format %u, %u Hz)\n", channels, format, rate_hz);
                os_unfair_lock_lock(&state_lock);
                if (want_gen == gen) atomic_store(&start_failed, 1);
                os_unfair_lock_unlock(&state_lock);
            }
        }
    }
}

static void schedule_locked(void) {
    want_dirty = 1;
    if (!apply_pending) {
        apply_pending = 1;
        dispatch_async(audio_q, ^{ apply_loop(); });
    }
}

static int start(void *opaque, unsigned channels, unsigned format, unsigned rate_hz) {
    ensure_queue();
    os_unfair_lock_lock(&state_lock);
    want_run = 1;
    want_dev = opaque;
    want_ch = channels;
    want_fmt = format;
    want_rate = rate_hz;
    want_gen++;
    atomic_store(&start_failed, 0);
    schedule_locked();
    os_unfair_lock_unlock(&state_lock);
    return 0;
}

static void stop(void *opaque) {
    (void)opaque;
    if (!atomic_load(&queue_ready)) return;
    os_unfair_lock_lock(&state_lock);
    want_run = 0;
    want_gen++;
    schedule_locked();
    os_unfair_lock_unlock(&state_lock);
}

static int failed(void *opaque) {
    (void)opaque;
    return atomic_load(&start_failed);
}

static int cap_start(void *opaque, unsigned channels, unsigned format, unsigned rate_hz) {
    ensure_queue();
    os_unfair_lock_lock(&state_lock);
    cap_want_run = 1;
    cap_want_dev = opaque;
    cap_want_ch = channels;
    cap_want_fmt = format;
    cap_want_rate = rate_hz;
    cap_want_gen++;
    atomic_store(&cap_start_failed, 0);
    schedule_locked();
    os_unfair_lock_unlock(&state_lock);
    return 0;
}

static void cap_stop(void *opaque) {
    (void)opaque;
    if (!atomic_load(&queue_ready)) return;
    os_unfair_lock_lock(&state_lock);
    cap_want_run = 0;
    cap_want_gen++;
    schedule_locked();
    os_unfair_lock_unlock(&state_lock);
}

static int cap_failed(void *opaque) {
    (void)opaque;
    return atomic_load(&cap_start_failed);
}

void hv_audio_set_input_session_cb(int (*cb)(int active)) {
    atomic_store(&input_session_cb, cb);
}

void hv_audio_attach(HvVirtioSnd *d) {
    d->backend = (HvVirtioSndBackend){start, stop, d, failed, cap_start, cap_stop, cap_failed};
}

void hv_audio_detach(void) {
    if (!atomic_load(&queue_ready)) return;
    os_unfair_lock_lock(&state_lock);
    want_run = 0;
    want_dev = NULL;
    want_gen++;
    cap_want_run = 0;
    cap_want_dev = NULL;
    cap_want_gen++;
    want_dirty = 0;
    os_unfair_lock_unlock(&state_lock);
    dispatch_sync(audio_q, ^{
        dispose_cap_unit();
        dispose_unit();
    });
    os_unfair_lock_lock(&state_lock);
    apply_pending = 0;
    want_dirty = 0;
    atomic_store(&start_failed, 0);
    atomic_store(&cap_start_failed, 0);
    os_unfair_lock_unlock(&state_lock);
}
