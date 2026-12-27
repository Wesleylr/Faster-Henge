/* The guest's sound on the host (Mac or iOS): the default output device through an AudioUnit
   whose render callback pulls PCM straight from the virtio-snd ring. The unit
   is set to the stream's own format, and CoreAudio converts to the device. */
#include "audio_mac.h"

#include <AudioToolbox/AudioToolbox.h>
#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <os/lock.h>
#include <stdatomic.h>

/* The Mac's default output device, or the iOS app's own output (the app sets its audio session to playback). */
#if TARGET_OS_IPHONE
#define HV_OUTPUT_UNIT kAudioUnitSubType_RemoteIO
#else
#define HV_OUTPUT_UNIT kAudioUnitSubType_DefaultOutput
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

/* Owned exclusively by audio_q. */
static AudioComponentInstance unit;
static int unit_running;
static HvVirtioSnd *cur_dev;
static unsigned cur_channels, cur_format, cur_rate;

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
        os_unfair_lock_unlock(&state_lock);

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

void hv_audio_attach(HvVirtioSnd *d) {
    d->backend = (HvVirtioSndBackend){start, stop, d, failed};
}

void hv_audio_detach(void) {
    if (!atomic_load(&queue_ready)) return;
    os_unfair_lock_lock(&state_lock);
    want_run = 0;
    want_dev = NULL;
    want_gen++;
    want_dirty = 0;
    os_unfair_lock_unlock(&state_lock);
    dispatch_sync(audio_q, ^{
        dispose_unit();
    });
    os_unfair_lock_lock(&state_lock);
    apply_pending = 0;
    want_dirty = 0;
    atomic_store(&start_failed, 0);
    os_unfair_lock_unlock(&state_lock);
}
