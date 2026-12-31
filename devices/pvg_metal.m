/* Runs the guest's GPU commands on the host's Metal, on any Apple platform.
   The guest driver serializes Metal calls: an exec names command buffers in a
   task's memory, each a segment holding {tag, size} records, one per call, in
   the formats worked out from the guest driver and listed by the decoders
   below. Objects are named by a number (a ref); the task's object list says
   what each is, and they are made the first time they are used. */

#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <stdatomic.h>
#include <os/lock.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <TargetConditionals.h>
#import <IOSurface/IOSurfaceRef.h>
#import <CoreVideo/CVMetalTextureCache.h>
#include <CommonCrypto/CommonDigest.h>
#include <stdarg.h>
#include <string.h>
#include <arpa/inet.h>
#include <sys/utsname.h>
#include <sys/sysctl.h>

/* 1080p shrunk onto a phone would make a normal pointer a few dots across; an iPad's screen needs less. */
static int cursor_scale(void) {
#if TARGET_OS_IPHONE
    NSInteger saved = [[NSUserDefaults standardUserDefaults] integerForKey:@"henge.cursor.scale"];
    if (saved >= 1 && saved <= 3) return (int)saved;
    static int defaultScale;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        struct utsname u;
        uname(&u);
        defaultScale = strncmp(u.machine, "iPad", 4) ? 3 : 1;
    });
    return defaultScale;
#else
    return 1;
#endif
}

#include <mach/mach.h>
#include <stdatomic.h>
#include <mach/vm_map.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pvg_lite.h"
#include "metallib.h"
#include "pvg_hash.h"
#include "pvg_page_runs.h"
#include "pvg_command_copy.h"
#define HV_PVG_DEFINE_OBJECT_TABLE
#include "pvg_object_table.h"

#if !TARGET_OS_IPHONE
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#endif

/* Metal's own pipeline serialization, on _MTLDevice. The guest's Metal wrote the data. */
@protocol HvMetalSPI
- (id)newRenderPipelineDescriptorWithSerializedData:(dispatch_data_t)d deserializationContext:(id)c;
- (id)newTileRenderPipelineDescriptorWithSerializedData:(dispatch_data_t)d deserializationContext:(id)c;
- (id)newComputePipelineDescriptorWithSerializedData:(dispatch_data_t)d deserializationContext:(id)c;
@end

enum { OBJ_BUFFER = 1, OBJ_TEXTURE = 2, OBJ_FUNCTION = 6, OBJ_SERIALIZED = 7, OBJ_LINEAR_TEXTURE = 8, OBJ_MAPPED_TEXTURE = 0xb };

/* Aliases share the ordinary upload state even when the retained native image is evicted. */
@interface HvPlaneState : NSObject {
@public
    os_unfair_lock sync_lock;
    uint64_t hashes[4];
    uint64_t write_gen;
    BOOL guest_stale;
    BOOL video_pending, exported_texture_id;
}
@end
@implementation HvPlaneState
@end

/* Freed private guest textures, kept for reuse by a matching descriptor. Reusing one
   avoids allocating a fresh MTLTexture, which is what makes the next command buffer using
   it wait in Metal's scheduler (20-840 ms seen on the iPad while a probe queue runs). */
@interface HvTexturePoolEntry : NSObject {
@public
    NSData *key;
    id<MTLTexture> texture;
    uint64_t bytes;
    uint64_t put_ns, put_seq;
    uint32_t w, h, fmt;
    BOOL is_volatile;
    BOOL vol_checked;
}
@end
@implementation HvTexturePoolEntry
@end
typedef struct {
    uint32_t w, h, fmt, count;
    uint64_t bytes;
} HvTexEvictSlot;
static NSMutableArray<HvTexturePoolEntry *> *hv_tex_pool_big;
static NSMutableArray<HvTexturePoolEntry *> *hv_tex_pool_small;
static NSMutableArray<HvTexturePoolEntry *> *hv_tex_jumbo_pool;
static uint64_t hv_tex_pool_big_bytes, hv_tex_pool_small_bytes, hv_tex_jumbo_bytes;
static uint64_t hv_tex_pool_vol_bytes;
static uint64_t hv_tex_pool_purged, hv_tex_pool_purged_bytes;
static _Atomic uint64_t hv_tex_jumbo_hits, hv_tex_jumbo_new, hv_tex_jumbo_evicts;
static uint64_t hv_tex_pool_big_evicts, hv_tex_pool_small_evicts;
static uint64_t hv_tex_pool_big_evict_bytes, hv_tex_pool_small_evict_bytes;
static uint64_t hv_tex_pool_big_hits, hv_tex_pool_small_hits;
static _Atomic uint64_t hv_tex_pool_big_new, hv_tex_pool_small_new;
static uint64_t hv_tex_pool_evicts;
static uint64_t hv_tex_pool_skips;
static _Atomic uint64_t hv_tex_fps_big_ev, hv_tex_fps_big_ev_bytes;
static _Atomic uint64_t hv_tex_pool_pressure_until_ns;
static HvTexEvictSlot hv_tex_ev_hist[16];
static os_unfair_lock hv_tex_pool_lock = OS_UNFAIR_LOCK_INIT;
#define HV_TEX_POOL_MAX_BYTES (384ull << 20)
#define HV_TEX_POOL_BIG_THRESH (16ull << 20)
#define HV_TEX_POOL_BIG_BYTES (256ull << 20)
#define HV_TEX_POOL_SMALL_BYTES (128ull << 20)
#define HV_TEX_POOL_MAX_SINGLE (48ull << 20)
#define HV_TEX_POOL_MAX_ENTRIES 280
#define HV_TEX_POOL_BIG_ENTRIES 24
#define HV_TEX_POOL_SMALL_ENTRIES 256
/* Dedicated GPU-idle cache for jumbo transient textures (> 48 MiB, e.g. 2680x8192 f115/f55):
   independent of HV_TEX_POOL so < 48 MiB pool=0 stays off on iPadOS 27.3, only reuses once
   put_seq <= done_seq (zero hazard stall), and auto-evicts entries idle for > 4 s. */
#define HV_TEX_JUMBO_MAX_SINGLE (256ull << 20)
#define HV_TEX_JUMBO_MAX_BYTES (320ull << 20)
#define HV_TEX_JUMBO_MAX_ENTRIES 4
#define HV_TEX_JUMBO_TTL_NS 4000000000ull
static _Atomic int hv_tex_pool_on = -1;
static _Atomic int hv_tex_jumbo_on = -1;
static _Atomic int hv_tex_pool_purgeable_on = -1;
static _Atomic int hv_tex_pool_guard_ms = -1;
static _Atomic int hv_tex_pool_wait_done = -1;
static _Atomic uint64_t hv_global_enc_seq, hv_global_commit_seq, hv_global_done_seq;
static int hv_tex_pool_purgeable_enabled(void) {
    int v = atomic_load_explicit(&hv_tex_pool_purgeable_on, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("HV_TEX_POOL_PURGEABLE");
        v = !(e && e[0] == '0' && e[1] == '\0');
        atomic_store_explicit(&hv_tex_pool_purgeable_on, v, memory_order_relaxed);
    }
    return v;
}
static uint64_t hv_tex_pool_cap_mb(const char *name, uint64_t def_mb) {
    const char *e = getenv(name);
    if (!e || !*e) return def_mb;
    long v = strtol(e, NULL, 10);
    return v >= 0 ? (uint64_t)v : def_mb;
}
static uint64_t hv_tex_pool_big_cap(uint64_t now) {
    static int64_t cfg = -1;
    if (cfg < 0) cfg = (int64_t)(hv_tex_pool_cap_mb("HV_TEX_POOL_BIG_MB", HV_TEX_POOL_BIG_BYTES >> 20) << 20);
    uint64_t cap = (uint64_t)cfg;
    uint64_t until = atomic_load_explicit(&hv_tex_pool_pressure_until_ns, memory_order_relaxed);
    if (until && now < until) cap = MIN(cap / 2, 96ull << 20);
    return cap;
}
static uint64_t hv_tex_pool_small_cap(uint64_t now) {
    static int64_t cfg = -1;
    if (cfg < 0) cfg = (int64_t)(hv_tex_pool_cap_mb("HV_TEX_POOL_SMALL_MB", HV_TEX_POOL_SMALL_BYTES >> 20) << 20);
    uint64_t cap = (uint64_t)cfg;
    uint64_t until = atomic_load_explicit(&hv_tex_pool_pressure_until_ns, memory_order_relaxed);
    if (until && now < until) cap = MIN(cap / 2, 48ull << 20);
    return cap;
}
static uint64_t hv_tex_jumbo_cap(uint64_t now) {
    static int64_t cfg = -1;
    if (cfg < 0) cfg = (int64_t)(hv_tex_pool_cap_mb("HV_TEX_JUMBO_MB", HV_TEX_JUMBO_MAX_BYTES >> 20) << 20);
    uint64_t cap = (uint64_t)cfg;
    uint64_t until = atomic_load_explicit(&hv_tex_pool_pressure_until_ns, memory_order_relaxed);
    if (until && now < until) return 0;
    return cap;
}
static int hv_tex_jumbo_enabled(void) {
    int v = atomic_load_explicit(&hv_tex_jumbo_on, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("HV_TEX_JUMBO_POOL");
        v = !(e && e[0] == '0' && e[1] == '\0');
        atomic_store_explicit(&hv_tex_jumbo_on, v, memory_order_relaxed);
    }
    return v;
}
static int hv_tex_pool_enabled(void) {
    int v = atomic_load_explicit(&hv_tex_pool_on, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("HV_TEX_POOL");
        v = !(e && e[0] == '0' && e[1] == '\0');
        atomic_store_explicit(&hv_tex_pool_on, v, memory_order_relaxed);
    }
    return v;
}
static int hv_tex_pool_guard_val(void) {
    int v = atomic_load_explicit(&hv_tex_pool_guard_ms, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("HV_TEX_POOL_GUARD_MS");
        v = e ? MAX(0, atoi(e)) : 0;
        atomic_store_explicit(&hv_tex_pool_guard_ms, v, memory_order_relaxed);
    }
    return v;
}
static int hv_tex_pool_wait_done_val(void) {
    int v = atomic_load_explicit(&hv_tex_pool_wait_done, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("HV_TEX_POOL_WAIT_DONE");
        v = (e && atoi(e) != 0) ? 1 : 0;
        atomic_store_explicit(&hv_tex_pool_wait_done, v, memory_order_relaxed);
    }
    return v;
}
static uint64_t hv_tex_pool_clear(void);
static int hv_tex_pool_split_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("HV_TEX_POOL_SPLIT");
        on = !(e && e[0] == '0' && e[1] == '\0');
    }
    return on;
}
static id<MTLTexture> hv_tex_pool_take_info(NSData *key, uint64_t bytes, uint64_t *age_us_out, BOOL *infl_out);
static void hv_tex_pool_put(NSData *key, id<MTLTexture> texture);

/* What is known about a made object, so a reused ref is noticed. */
@interface HvObject : NSObject {
@public
    id object;
    /* A guest private texture made through the texture pool: its descriptor key, and
       whether a view keeps the texture alive (views hold it, so it cannot be reused). */
    NSData *pool_key;
    BOOL has_views;
    MTLComputePipelineDescriptor *compute_descriptor;
    NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *compute_variants;
    MTLTileRenderPipelineDescriptor *tile_descriptor;
    NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *tile_variants;
    /* A pipeline being compiled on the compile queue (tag 0xe render, 0x33 tile, 0xb compute).
       `pipeline_state` is 0 for other objects, 1 while queued/running, 2 when done, 3 on failure.
       object: waits on pipeline_gate before anyone reads the result. */
    id pipeline_descriptor;
    uint32_t pipeline_tag;
    _Atomic int pipeline_state;
    dispatch_semaphore_t pipeline_gate;
    uint32_t entry[3];
    /* A buffer's guest pages, mapped contiguously. */
    uint8_t *mapped;
    BOOL mapping_in_buffer; /* the buffer over them frees them */
    BOOL plain_buffer; /* the object is that buffer */
    uint32_t generation; /* a new mapping since: what was made from it is out of date */
    HvObject *follows; /* made from this one's buffer */
    uint32_t follows_generation;
    uint64_t length;
    uint32_t vpage;
    uint32_t *pages;
    /* A texture's layout in guest memory. */
    uint32_t tex_mips, tex_slices;
    uint64_t tex_base, tex_stride;
    uint8_t tex_block_h;
    uint8_t *tex_layout; /* the mip table, 36 bytes each */
    BOOL guest_backed;
    uint32_t retries; /* a mapped texture made before its surface was described: tried again on later uses */
    uint8_t described[0x30]; /* a surface: the older driver's compact description it was made from */
    uint64_t on_mapping; /* a mapped texture: the surface id it is over */
    uint16_t video_plane;
    BOOL video_sampleable;
    /* A surface: */
    HvObject *surface;
    uint64_t row;
    uint32_t first;
    uint32_t surface_w, surface_h, fourcc; /* its own, whatever views the guest makes of it */
    id<MTLTexture> scanout; /* the same pixels, as the display reads them */
    /* Multi-plane surfaces cannot sit on a buffer: a real IOSurface, kept up to date from the guest's pages. */
    IOSurfaceRef iosurface;
    uint64_t alloc, content_hash;
    /* Source layout for a multi-plane video surface. */
    uint32_t plane_count;
    uint64_t plane_from[4], plane_row[4], plane_h[4];
    /* Each plane's sampled guest bytes when last copied: only the planes the guest changed are copied, so a CPU
       write to one plane (a decoder refilling luma) does not wipe what the GPU drew into another (chroma, alpha). */
    uint64_t plane_hash[4];
    /* For a host IOSurface shared by several mappings (see planar): the same four hashes, kept once for all of
       them, since they describe what the one host surface holds. */
    HvPlaneState *plane_state;
    /* A heap: private memory, a buffer over all of it. */
    id<MTLBuffer> heap_whole;
    /* A heap's or a private texture's copy in guest memory, and which side has the newest bytes. */
    id<MTLBuffer> guest_copy;
    os_unfair_lock sync_lock; /* IOSurface sync when not sharing a plane_state */
    BOOL host_valid, guest_stale, unmapped;
    uint64_t write_gen; /* IOSurface: latest GPU write generation, protects readback from stale copies */
    /* What this one is made from, kept for as long as it lives. */
    HvObject *parent;
    /* A multi-plane surface's key in the replay's planar table, while it counts as one of its users. */
    NSString *planar_key;
}
@end

@implementation HvObject
- (void)dealloc {
    if (pool_key && !has_views && object) hv_tex_pool_put(pool_key, (id<MTLTexture>)object);
    if (mapped && !mapping_in_buffer) vm_deallocate(mach_task_self(), (vm_address_t)mapped, (length + 0x3fff) & ~0x3fffull);
    if (iosurface) CFRelease(iosurface);
    free(pages);
    free(tex_layout);
}
@end

/* Bounded across the worker queue, cached frames and in-flight GPU work. */
@interface HvVideoBudget : NSObject { @public _Atomic size_t bytes; }
@end
@implementation HvVideoBudget
@end

@interface HvVideoFrame : NSObject {
@public
    HvVideoBudget *budget;
    size_t charge;
    CVPixelBufferRef buffer;
    CVMetalTextureRef planes[2];
    IOSurfaceRef destination;
    uint64_t hashes[2], offsets[2], rows[2], heights[2];
    uint64_t validated_exec;
    __weak HvObject *validated_surface;
    NSString *planar_key;
    uint32_t source_mapping;
}
@end
@implementation HvVideoFrame
- (void)dealloc {
    for (unsigned i = 0; i < 2; i++) if (planes[i]) CFRelease(planes[i]);
    if (destination) CFRelease(destination);
    if (buffer) CVPixelBufferRelease(buffer);
    if (budget) atomic_fetch_sub_explicit(&budget->bytes, charge, memory_order_relaxed);
}
@end

/* One guest-queue stamp on its way back. Every command's completion is put in one list in
   commit order; a later stamp cannot be given back before an earlier one that is still
   waiting for an async pipeline compile, which would tell the guest that work it has not
   seen finish is done. remaining counts the GPU completion and any compile jobs the command
   started. */
@interface HvStampGate : NSObject {
@public
    _Atomic int remaining;
    uint32_t channel, stamp;
    uint64_t seq;
    BOOL complete, ready;
}
@end
@implementation HvStampGate
@end

/* One HvObject waiting for a shared pipeline compile.  Each caller still has its own object,
   semaphore and stamp gate, so success or failure is delivered to every user independently. */
@interface HvPipelineWaiter : NSObject {
@public
    HvObject *object;
    HvStampGate *gate;
}
@end
@implementation HvPipelineWaiter
@end

/* In-flight single-flight job: one compile per pipeline key, however many objects ask for it. */
@interface HvPipelineJob : NSObject {
@public
    NSData *key;
    uint32_t tag;
    id descriptor;          /* passed to pipelineState: (may carry binaryArchives) */
    id template_descriptor; /* retained by HvObjects / cache for later tile/compute variants */
    NSMutableArray<HvPipelineWaiter *> *waiters;
}
@end
@implementation HvPipelineJob
@end

@interface HvPipelineCacheEntry : NSObject {
@public
    id state;
    id descriptor;
    uint32_t tag;
    NSData *lru_key;
    HvPipelineCacheEntry *__unsafe_unretained lru_prev;
    HvPipelineCacheEntry *__unsafe_unretained lru_next;
}
@end
@implementation HvPipelineCacheEntry
@end

/* Remember how a serialized pipeline's function refs resolved, so a repeat with the same
   bytes can be verified without asking Metal's SPI deserializer to parse the whole record. */
@interface HvPipelinePrekey : NSObject {
@public
    NSData *key;
    NSArray<NSNumber *> *refs;
    NSArray *tokens;
}
@end
@implementation HvPipelinePrekey
@end

/* Diagnostics attached to one committed command buffer, printed only when it stalls.
   Worker-only until commit:, which captures a copy for the completion handler. */
typedef struct {
    uint64_t submit_seq;
    uint32_t task, nres, nbuf;
    uint32_t draws, computes, blits, passes, rt_w, rt_h;
    uint32_t new_surf, remaps, compiled, hit, new_obj;
    uint16_t nb_buf, nb_tex, nb_map, nb_fn, nb_pipe, nb_heap, nb_other;
    uint32_t new_tex, pooled_tex; /* private textures allocated / reused from the pool */
    uint64_t new_tex_bytes;
    uint32_t pool_infl, pool_min_age_us, sync_page_n;
    uint64_t sync_page_bytes;
    char new_types[48]; /* raw guest object types created: "2:1,12:1" */
    char tex_info[200]; /* type 9 / pooled texture details for slow CBs */
    char pipe_info[160]; /* first/last pipeline bound during exec */
    char pass_info[96]; /* largest/last render pass summary */
} HvCbStats;

/* One encoded command buffer (or ordering fence) waiting for a GPU-queue slot.
   The worker encodes and appends in guest submit order; a serial commit queue
   commits items in the same order while inflight remains within the limit, so
   the worker never blocks on GPU completions. */
@interface HvCommitItem : NSObject {
@public
    id<MTLCommandBuffer> cb;
    HvStampGate *gate;
    HvCbStats cs;
    uint32_t channel, stamp;
    BOOL complete, signalEvent, fenceOnly;
    NSArray *surface_readback; /* IOSurface surfaces to copy back after this CB completes */
    uint64_t submitSeq;
    uint64_t enqueued_ns;
    uint64_t enc_seq;
    uint64_t tex_bytes; /* transient allocated/jumbo-reused texture bytes retained by this CB */
    void (^onDone)(void);
}
@end
@implementation HvCommitItem
@end

/* A command buffer currently in flight on r->queue, snapshotted by pvg-watchdog. */
@interface HvInflightEntry : NSObject {
@public
    uint64_t seq, submit_seq, commit_ns;
    _Atomic uint64_t sched_ns;
    uint32_t ch, stamp, task, draws, computes, blits, passes, rt_w, rt_h, new_obj, new_tex, rb_count;
    uint64_t new_tex_bytes;
    uint32_t pool_infl, pool_min_age_us;
    char tex_info[200];
    char pipe_info[160];
    char pass_info[96];
    int qdepth;
}
@end
@implementation HvInflightEntry
@end

/* A swap fence waiting for the GPU command buffers committed before it to complete.
   Signalled from their completion handlers, so no empty signalling CB goes on the queue. */
@interface HvFenceRecord : NSObject {
@public
    uint64_t upto_cb, value;
    HvStampGate *gate;
    BOOL is_unmap;
    void (^onDone)(void);
}
@end
@implementation HvFenceRecord
@end

@class HvContext;

@interface HvReplay : NSObject {
@public
    HvPvgLite *lite;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandQueue> present_queue; /* the presenter's own queue: never behind guest work */
    dispatch_queue_t worker;
    dispatch_queue_t display;  /* swap/cursor control: never behind GPU encoding */
    dispatch_queue_t compile;  /* serial archive-state queue (also test fallback for compile jobs) */
    NSArray<dispatch_queue_t> *compile_workers; /* bounded parallel pipeline compile workers */
    _Atomic unsigned compile_next; /* round-robin selection */
    HvTaskObjectTable *task_tables[512];
    NSMutableDictionary<NSNumber *, HvTaskObjectTable *> *extra_tasks;
    NSMutableData *command_cache; /* serial worker only */
    /* mapping -> (tag/plane/description key -> texture view).  Worker-only. */
    NSMutableDictionary<NSNumber *, NSMutableDictionary<NSData *, id<MTLTexture>> *> *mapped_textures;
    NSMutableDictionary<NSNumber *, HvObject *> *surfaces;
    /* The display queue's snapshot of surfaces the worker has made, guarded by screen_lock.
       It never touches the worker's `surfaces` dictionary itself. */
    NSMutableDictionary<NSNumber *, HvObject *> *display_surfaces;
    /* Multi-plane surfaces' host IOSurfaces by the guest memory they stand for: each process maps a surface
       under its own mapping id, and what one draws (macOS 27's WebKit draws pages into b3a8 tiles in its GPU
       process) has to be what another reads (WindowServer). */
    NSMutableDictionary<NSString *, id> *planar;
    NSMutableDictionary<NSString *, NSNumber *> *planar_uses; /* mappings using each: the entry goes with the last one */
    NSMutableDictionary<NSString *, HvPlaneState *> *planar_hashes; /* and what its planes held when last copied */
    NSMutableSet<NSString *> *complaints;
    HvVideoBudget *video_budget;
    CVMetalTextureCacheRef video_textures;
    NSMutableArray<HvVideoFrame *> *video_frames; /* oldest first; keyed by shared host IOSurface */
    NSMutableDictionary<NSNumber *, HvObject *> *video_read_refs; /* resource refs eligible during this exec */
    NSMutableSet<HvVideoFrame *> *video_in_exec; /* retained through this command buffer */
    uint64_t video_candidates, video_imported, video_sampled, video_fallback;
    uint64_t video_epoch;
    double video_import_seconds, video_validate_seconds;
    uint64_t execs, draws, skipped_compute, heap_bytes, synced, remaps, surfaces_created;
    _Atomic uint64_t failed;
    uint64_t objects_created;
    double stall_ms;
    BOOL lazy_scanout; /* HV_PVG_LAZY_SCANOUT=0: make scanout views eagerly as before */
    HvCbStats pending_cb_stats; /* worker: set just before commit: */
    uint32_t exec_computes, exec_blits, exec_passes, exec_rt_w, exec_rt_h; /* worker: current exec diagnostics */
    uint32_t exec_tex_tag, exec_pool_infl, exec_pool_min_age_us, exec_sync_page_n;
    uint64_t exec_tex_bytes; /* worker: allocated + jumbo-reused texture bytes in current exec */
    uint64_t exec_sync_page_bytes;
    size_t exec_tex_len;
    char exec_tex_info[200];
    char exec_first_pipe[96], exec_last_pipe[96], exec_pass_info[96];
    _Atomic uint64_t scanout_views_created, scanout_lazy_created, mapper_idle, mapper_fences;
    double stats_t0, stats_t_last; /* exec statistics: start of the run and of the current report span */
    /* Cache the diagnostic switches read on hot paths: getenv() in every draw/resource is
       a linear scan of the environment. HV_PVG_DETAIL=0 turns the per-resource and
       per-command timers off; with HV_STALL_MS set they are on by default. */
    BOOL tally, detail_timing, gpu_test;
    /* HV_PVG_PRESENT_CPUWAIT: the presenter waits for the swap's drawing on the CPU instead
       of parking an event-wait command buffer (and a drawable behind it) on the GPU queue. */
    BOOL present_cpuwait;
    _Atomic uint64_t present_wait_ns;
    _Atomic uint32_t present_wait_n, present_wait_superseded;
    _Atomic uint32_t obj_created[32]; /* first-seen guest objects by type, for stall diagnosis */
    double last_swap_t;
    /* Work the GPU has not finished. Stamps are given back in the order they came: the
       GPU's completion handlers run in the order of commit. */
    _Atomic int inflight;
    _Atomic int inflight_limit; /* HV_PVG_MAX_INFLIGHT: most guest command buffers in flight at once */
    dispatch_semaphore_t inflight_wake;
    /* Decoupled encode/commit queue. The worker appends HvCommitItem in guest order;
       commit_queue drains it while inflight stays under inflight_limit.  The worker
       waits only when this bounded queue itself is full, never for GPU completion. */
    os_unfair_lock commit_lock;
    NSMutableArray *pending_commits;
    NSUInteger pending_head;
    int pending_max;
    uint64_t pending_tex_budget, active_tex_budget; /* HV_PVG_PENDING_MB / HV_PVG_ACTIVE_TEX_MB */
    _Atomic uint64_t pending_tex_bytes, active_tex_bytes;
    dispatch_queue_t commit_queue;
    dispatch_queue_t readback_queue; /* serial IOSurface readback queue, off commit_queue */
    dispatch_semaphore_t pending_wake;
    _Atomic int pending_count, pending_peak, inflight_peak, commit_busy;
    _Atomic uint64_t pending_waits, pending_tex_waits;
    _Atomic uint64_t rb_count, rb_bytes, rb_sum_us, rb_max_us;
    os_unfair_lock inflight_lock;
    NSMutableArray<HvInflightEntry *> *inflight_list;
    /* Stamps in commit order, and the lock protecting the list and its ready prefix. */
    os_unfair_lock stamp_lock;
    NSMutableArray<HvStampGate *> *stamp_gates;
    NSUInteger stamp_head; /* first ungiven stamp in stamp_gates; compacted when it gets large */
    HvStampGate *open_gate; /* on worker: the exec being encoded; new pipelines count against its stamp */
    os_unfair_lock complaint_lock;
    /* Every guest submit gets a monotonically increasing number. Commits signal gpu_event
       with it; the presenter waits on it so its separate queue still samples after the
       drawing that came before the swap. */
    _Atomic uint64_t submit_seq;
    id<MTLSharedEvent> gpu_event;
    _Atomic uint64_t guest_cb_seq; /* guest-queue CBs committed (present CBs use cb_seq only for logging) */
    _Atomic uint64_t cb_done_seq; /* highest committed-CB sequence whose completion handler ran */
    os_unfair_lock fence_lock;
    NSMutableArray<HvFenceRecord *> *fence_waits;
    NSMutableArray<NSNumber *> *rb_pending_seqs;
    _Atomic int rb_pending_count;
    uint64_t event_signaled; /* guarded by fence_lock: keeps gpu_event monotonic */
    _Atomic int stopping;
    dispatch_group_t completions;
    id<MTLCommandBuffer> last_cb;
    double encode_time, gpu_wait_time;
    BOOL pipeline_set; /* in the open encoder */
    HvObject *bound_compute;
    id<MTLComputePipelineState> active_compute;
    HvObject *bound_tile;
    id<MTLRenderPipelineState> active_tile;
    BOOL tess_factors; /* so is a tessellation factor buffer */
    uint32_t pre_raster_samples, pre_imageblock, pre_threadgroup, pre_tile_w, pre_tile_h; /* for the next pass */
    BOOL tracing; /* HV_PVG_TRACE_FILE exists: say what each exec draws */
    /* The newest frame, BGRA, for hv_pvg_metal_frame, and the same without the pointer on it. */
    uint8_t *frame, *base;
    NSMutableArray<NSValue *> *retired_frames;
    uint32_t frame_w, frame_h;
    /* The pointer: macOS sends it apart from the screen, for the display hardware to overlay. */
    uint8_t *cursor;
    uint32_t cursor_w, cursor_h, cursor_stride;
    int cursor_hot_x, cursor_hot_y;
    BOOL cursor_shown;
    int drawn_x, drawn_y, drawn_w, drawn_h; /* where it is on the frame now */
    double last_capture;
    /* A frame that came too soon after the last: shown shortly, for it may be the last for a long while. */
    uint64_t late_mapping;
    BOOL late, late_queued;
    uint64_t frames, frames_shot;
    /* Showing frames with the GPU: a layer the app gave us. No copies, no conversion on a CPU. */
    CAMetalLayer *layer; /* screen_lock protects the target and its generation */
    uint64_t layer_generation;
    __weak CAMetalLayer *prepared_layer; /* presenter only: each target needs its own setup */
    id<MTLRenderPipelineState> screen_pipe, linear_pipe, linear_pow_pipe, cursor_pipe;
    id<MTLTexture> srgb_lut;
    id<MTLFunction> stand_in; /* computeStandIn */
    /* Compiled pipelines kept across sessions (pipelineState:descriptor:). iOS clears its own shader cache between
       launches, so without this every boot compiles each of macOS's pipelines again, about half a second apiece. */
    id<MTLBinaryArchive> archive; /* being filled */
    NSArray<id<MTLBinaryArchive>> *archives; /* saved: earlier boots' files, and this session's saves */
    NSMutableDictionary<NSNumber *, id<MTLBinaryArchive>> *archive_by_file; /* file number -> loaded archive */
    NSMutableDictionary<NSString *, NSNumber *> *archive_index; /* pipeline key -> archive file number */
    os_unfair_lock archive_lock; /* protects archives / archive_by_file / archive_index snapshots */
    dispatch_queue_t archive_io; /* serial background I/O queue so serializeToURL never stalls worker */
    NSURL *archive_dir;
    NSString *archive_prefix;
    int archive_next; /* the next file's number */
    unsigned long long archive_bytes;
    BOOL archive_dirty, archive_full;
    uint32_t archive_save_seq; /* the save scheduled last: earlier ones see a newer one and leave it to that */
    _Atomic int archive_backfill_busy; /* one background index backfill at a time */
    _Atomic uint64_t pipes_hit, pipes_compiled, pipes_unsaved, pipes_unsaveable;
    _Atomic uint64_t pipelines_queued; /* async compiles started, for diagnostics */
    _Atomic uint64_t pipes_mem_hit, pipes_join, pipes_prekey_hit, pipes_desc_builds;
    _Atomic uint64_t compile_us, hit_us;
    /* Pipeline state cache / single-flight, guarded by cache_lock. */
    os_unfair_lock cache_lock;
    NSMutableDictionary<NSData *, HvPipelineCacheEntry *> *pipeline_ready;
    NSMutableArray<NSData *> *pipeline_ready_order; /* kept for test ivar compatibility */
    HvPipelineCacheEntry *__unsafe_unretained pipeline_lru_head; /* oldest */
    HvPipelineCacheEntry *__unsafe_unretained pipeline_lru_tail; /* newest */
    NSMutableDictionary<NSData *, HvPipelineJob *> *pipeline_inflight;
    NSMutableDictionary<NSData *, HvPipelinePrekey *> *pipeline_prekeys;
    NSCache<NSData *, id> *function_cache; /* library content digest -> MTLFunction */
    _Atomic uint64_t func_cache_hit, func_cache_miss, mapped_cache_hit, mapped_cache_miss;
    BOOL pipe_cache_on, pipe_prekey_on, func_cache_on, mapped_cache_on, archive_index_on;
    unsigned pipeline_cache_max, pipeline_prekey_max;
    id<MTLTexture> cursor_tex;
    id<MTLSamplerState> screen_sampler, cursor_sampler;
    uint64_t on_screen; /* the mapping showing */
    _Atomic uint64_t gpu_frames;
    dispatch_queue_t presenter;
    os_unfair_lock screen_lock; /* what to show, and the pointer as the presenter reads it */
    /* Serializes layer switches with the presenter's final target check + commit, without
       making the worker wait for a present commit while it needs screen_lock for a surface. */
    os_unfair_lock present_commit_lock;
    id<MTLTexture> screen_tex;
    BOOL screen_half, screen_dirty, presenter_running;
    BOOL drawable_retry_pending;
    double drawable_retry_cooldown; /* fresh work coalesces one wake at its expiry */
    uint64_t screen_requests; /* fresh frames/cursor changes, not automatic retries */
    double drawable_retry_deadline; /* at most two seconds of retrying an unavailable target */
    uint32_t screen_w, screen_h;
    id<MTLBuffer> test_readback; /* HV_PVG_GPU_TEST: the drawable's pixels for screenshots */
    id<MTLBuffer> readback;
    const char *shot;
    unsigned shots;
    dispatch_source_t shot_timer;
    /* HV_STALL_MS diagnostics: a separate timer reports a stuck worker or completion path. */
    dispatch_source_t watchdog_timer;
    _Atomic uint64_t wd_last_submit_ns, wd_worker_start_ns, wd_worker_end_ns;
    _Atomic uint64_t wd_last_commit_ns, wd_last_complete_ns, wd_backlog_start_ns;
    _Atomic uint64_t wd_commits, wd_completions;
    _Atomic uint64_t fps_execs, fps_draws, fps_gpu_ns, fps_enc_ns;
    _Atomic uint64_t fps_max_gpu_us, fps_max_wall_us, fps_max_sw_us;
    _Atomic uint64_t fps_new_tex, fps_new_tex_bytes, fps_synced;
    _Atomic uint64_t fps_sync_page_n, fps_sync_page_bytes, fps_new_tex_max_bytes;
    _Atomic uint64_t tex_pool_fresh_reuses;
    _Atomic int fps_inf_max, fps_pend_max;
    int orig_main_prio, orig_present_prio, live_prio, compq_on;
    NSString *ab_control_path;
    NSString *ab_last_text;
    uint64_t wd_fps_last_ns, wd_fps_last_frames; /* watchdog queue only */
    double wd_last_report_s; /* watchdog queue only */
    int wd_peak;             /* watchdog queue only */
    /* Cross-queue probes: are our command buffers blocked, or is the GPU unavailable to everyone? */
    _Atomic uint64_t cb_seq; /* commit order on r->queue (guest execs and present buffers) */
    id<MTLCommandQueue> probe_queue;
    id<MTLBuffer> probe_buf;
    _Atomic uint64_t probe_seq, probe_count, probe_inflight;
    _Atomic uint64_t probe_last_submit_ns, probe_last_done_ns;
    _Atomic uint64_t probe_last_wait_us, probe_max_wait_us, probe_last_gpu_us;
    _Atomic uint64_t gpu_busy_ns; /* sum of guest command buffers' GPU run time, for utilisation */
    /* Texture pool counters and commit-to-scheduled latency by frame kind. */
    _Atomic uint64_t tex_new_allocs, tex_new_bytes, tex_pool_hits, tex_pool_hit_bytes;
    _Atomic uint64_t sched_n[4], sched_sum_us[4], sched_max_us[4]; /* all, newObj, no-newObj, newTex */
    /* HV_PVG_KEEPWARM_MS: when the guest queue is idle, submit a tiny blit on its own
       queue so the iPad GPU does not go cold between UI input and the first guest frame. */
    int keepwarm_ms;
    dispatch_queue_t completion_q; /* dedicated high-QoS completion queue for the guest/present queues */
    _Atomic uint64_t last_swap_ns; /* monotonic time of the latest swap, for idle-wake diagnosis */
    id<MTLCommandQueue> keep_queue;
    id<MTLBuffer> keep_buf;
    dispatch_queue_t keep_timer_q;
    dispatch_source_t keep_timer;
    dispatch_source_t mem_pressure_src;
    _Atomic int keep_inflight;
    _Atomic uint64_t keep_fired;
    /* screen_lock: the newest swap seq applied, and the guest submit seq the presenter must
       let finish before sampling that screen. */
    uint64_t screen_swap_seq, screen_wait_seq;
}
- (void)complain:(NSString *)what;
- (id<MTLTexture>)newPooledTexture:(MTLTextureDescriptor *)t key:(NSData *__strong *)keyOut;
- (HvObject *)object:(uint32_t)ref task:(uint32_t)task;
- (void)drawCursor;
- (BOOL)hasDisplayLayer;
- (void)kickPresenter:(BOOL)fresh;
- (void)present:(uint64_t)mapping;
- (void)present:(uint64_t)mapping waitSeq:(uint64_t)seq;
- (void)displaySwap:(uint64_t)mapping seq:(uint64_t)seq;
- (id<MTLTexture>)makeScanoutForSurface:(HvObject *)surface;
- (void)publishSurface:(HvObject *)surface mapping:(uint64_t)mapping;
- (void)showOnLayer:(uint64_t)mapping waitSeq:(uint64_t)seq;
- (void)waitForPipeline:(HvObject *)o;
- (id)pipelineState:(uint32_t)tag descriptor:(id)descriptor key:(NSData *)key error:(NSError **)err;
- (void)backfillArchiveIndexForKey:(NSData *)key tag:(uint32_t)tag descriptor:(id)descriptor;
- (void)startPipeline:(HvObject *)o tag:(uint32_t)tag descriptor:(id)descriptor key:(NSData *)key;
- (void)finishChannel:(uint32_t)ch stamp:(uint32_t)stamp seq:(uint64_t)seq signal:(BOOL)signalEvent;
- (void)startCommitQueue;
- (void)enqueueCommitItem:(HvCommitItem *)item;
- (void)drainPendingCommits;
- (void)waitForPendingCommits;
- (void)gateDone:(HvStampGate *)gate;
- (void)fireFencesUpTo:(uint64_t)done;
- (void)registerGate:(HvStampGate *)gate ready:(BOOL)readyNow;
- (void)drainStamps;
- (void)screenChanged;
@end

/* What Metal asks while it reads a serialized pipeline. */
@interface HvContext : NSObject {
@public
    __unsafe_unretained HvReplay *replay;
    uint32_t task;
    NSString *failure;
    id standIn; /* what a failed function lookup returns: nil, except for compute pipelines (makeSerialized) */
    NSMutableArray<NSNumber *> *function_refs; /* in callback order, for the pipeline prekey */
    NSMutableArray *function_tokens;          /* matching hv_function_token() values, or NSNull */
}
@end

/* Bytes a pixel takes in the uncompressed formats a surface gets viewed as; 0 for one not listed. */
static NSUInteger pixel_bytes(MTLPixelFormat f) {
    switch (f) {
    case MTLPixelFormatA8Unorm: case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Unorm_sRGB: case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: return 1;
    case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint: case MTLPixelFormatR16Float:
    case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Unorm_sRGB: case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
    case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatA1BGR5Unorm: case MTLPixelFormatABGR4Unorm: case MTLPixelFormatBGR5A1Unorm: return 2;
    case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float: case MTLPixelFormatRG16Unorm: case MTLPixelFormatRG16Snorm:
    case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float: case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Snorm: case MTLPixelFormatRGBA8Uint: case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatRGB10A2Uint: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float:
    case MTLPixelFormatBGR10A2Unorm: return 4;
    case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Snorm:
    case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatBGRA10_XR: case MTLPixelFormatBGRA10_XR_sRGB: return 8;
    case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGBA32Float: return 16;
    default: return 0;
    }
}

/* framebufferOnly is set through a selector and is not declared on every SDK's descriptor. */
static BOOL hv_desc_framebuffer_only(MTLTextureDescriptor *t) {
    SEL sel = sel_registerName("framebufferOnly");
    if (![t respondsToSelector:sel]) return NO;
    return ((BOOL (*)(id, SEL))objc_msgSend)(t, sel);
}

/* Everything that makes two private textures interchangeable, packed into a key. */
static NSData *hv_tex_pool_key(MTLTextureDescriptor *t) {
    struct {
        uint64_t w, h, depth, mips, samples, array;
        uint64_t usage, options, storage, cpu, hazard;
        uint32_t fmt, type;
        uint8_t fb, opt, swz[4];
    } __attribute__((packed)) k;
    memset(&k, 0, sizeof k);
    k.w = t.width, k.h = t.height, k.depth = t.depth;
    k.mips = t.mipmapLevelCount, k.samples = t.sampleCount, k.array = t.arrayLength;
    k.usage = t.usage, k.options = t.resourceOptions, k.storage = t.storageMode;
    k.cpu = t.cpuCacheMode, k.hazard = t.hazardTrackingMode;
    k.fmt = (uint32_t)t.pixelFormat, k.type = (uint32_t)t.textureType;
    k.fb = hv_desc_framebuffer_only(t) ? 1 : 0;
    k.opt = t.allowGPUOptimizedContents ? 1 : 0;
    MTLTextureSwizzleChannels sw = t.swizzle;
    k.swz[0] = sw.red, k.swz[1] = sw.green, k.swz[2] = sw.blue, k.swz[3] = sw.alpha;
    return [NSData dataWithBytes:&k length:sizeof k];
}

static uint64_t hv_tex_bytes_checked(MTLPixelFormat fmt, MTLTextureType type, NSUInteger width, NSUInteger height,
                                     NSUInteger depth, NSUInteger arrayLen, NSUInteger samples, NSUInteger mips) {
    uint64_t bpp = fmt == MTLPixelFormatDepth32Float_Stencil8 ? 8 : pixel_bytes(fmt);
    if (!bpp) bpp = 4;
    uint64_t h = height ? (uint64_t)height : 1;
    uint64_t d = depth ? (uint64_t)depth : 1;
    uint64_t a = arrayLen ? (uint64_t)arrayLen : 1;
    uint64_t faces = (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray) ? 6 : 1;
    uint64_t n = 0;
    if (__builtin_mul_overflow((uint64_t)width, h, &n) ||
        __builtin_mul_overflow(n, d, &n) ||
        __builtin_mul_overflow(n, a, &n) ||
        __builtin_mul_overflow(n, faces, &n) ||
        (samples > 1 && __builtin_mul_overflow(n, (uint64_t)samples, &n)) ||
        __builtin_mul_overflow(n, bpp, &n))
        return UINT64_MAX;
    if (mips > 1) {
        uint64_t extra = n / 3;
        if (__builtin_add_overflow(n, extra, &n)) return UINT64_MAX;
    }
    return n;
}

static uint64_t hv_tex_desc_bytes(MTLTextureDescriptor *t) {
    return hv_tex_bytes_checked(t.pixelFormat, t.textureType, t.width, t.height, t.depth,
                                t.arrayLength, t.sampleCount, t.mipmapLevelCount);
}

static uint64_t hv_tex_bytes(id<MTLTexture> t) {
    return hv_tex_bytes_checked(t.pixelFormat, t.textureType, t.width, t.height, t.depth,
                                t.arrayLength, t.sampleCount, t.mipmapLevelCount);
}

static void hv_tex_ev_record_locked(const HvTexturePoolEntry *old) {
    int empty = -1, min_i = 0;
    uint32_t min_c = UINT32_MAX;
    for (int i = 0; i < 16; i++) {
        HvTexEvictSlot *s = &hv_tex_ev_hist[i];
        if (s->count && s->w == old->w && s->h == old->h && s->fmt == old->fmt) {
            s->count++;
            s->bytes += old->bytes;
            return;
        }
        if (!s->count && empty < 0) empty = i;
        if (s->count < min_c) { min_c = s->count; min_i = i; }
    }
    HvTexEvictSlot *dst = &hv_tex_ev_hist[empty >= 0 ? empty : min_i];
    dst->w = old->w; dst->h = old->h; dst->fmt = old->fmt;
    dst->count = 1; dst->bytes = old->bytes;
}

static void hv_tex_entry_unaccount_locked(HvTexturePoolEntry *e) {
    if (e->is_volatile) {
        hv_tex_pool_vol_bytes = hv_tex_pool_vol_bytes >= e->bytes ? hv_tex_pool_vol_bytes - e->bytes : 0;
        e->is_volatile = NO;
    }
}

/* Marks GPU-idle pooled textures as MTLPurgeableStateVolatile so iOS deducts them from
   phys_footprint and discards them cleanly under pressure instead of compressing or swapping.
   Only called once e->put_seq <= done_seq (all CBs encoded before the texture entered the pool
   have completed on the GPU). Entries are appended in non-decreasing put_seq order. */
static BOOL hv_tex_try_mark_volatile(id<MTLTexture> tex, BOOL *emptied) {
    if (emptied) *emptied = NO;
    if (!tex) return NO;
    MTLPurgeableState prev = [tex setPurgeableState:MTLPurgeableStateVolatile];
    if (prev == MTLPurgeableStateEmpty) {
        if (emptied) *emptied = YES;
        return NO;
    }
    if (prev == MTLPurgeableStateVolatile) return YES;
    MTLPurgeableState cur = [tex setPurgeableState:MTLPurgeableStateKeepCurrent];
    if (cur == MTLPurgeableStateEmpty) {
        if (emptied) *emptied = YES;
        return NO;
    }
    return cur == MTLPurgeableStateVolatile;
}

static void hv_tex_pool_mark_volatile_locked(NSMutableArray<HvTexturePoolEntry *> *pool, uint64_t *pbytes,
                                             uint64_t done_seq, NSMutableArray<HvTexturePoolEntry *> **dropped) {
    if (!pool.count || !hv_tex_pool_purgeable_enabled()) return;
    for (NSUInteger i = 0; i < pool.count; ) {
        HvTexturePoolEntry *e = pool[i];
        if (e->put_seq > done_seq) { i++; continue; }
        if (e->is_volatile || e->vol_checked || !e->texture) { i++; continue; }
        e->vol_checked = YES;
        BOOL emptied = NO;
        if (hv_tex_try_mark_volatile(e->texture, &emptied)) {
            e->is_volatile = YES;
            hv_tex_pool_vol_bytes += e->bytes;
            i++;
            continue;
        }
        if (emptied) {
            *pbytes -= e->bytes;
            hv_tex_pool_purged++;
            hv_tex_pool_purged_bytes += e->bytes;
            if (!*dropped) *dropped = [NSMutableArray new];
            [*dropped addObject:e];
            [pool removeObjectAtIndex:i];
            continue;
        }
        i++;
    }
}

static void hv_tex_pool_sweep_volatile(void) {
    if (!hv_tex_pool_purgeable_enabled()) return;
    uint64_t done_seq = atomic_load_explicit(&hv_global_done_seq, memory_order_acquire);
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    hv_tex_pool_mark_volatile_locked(hv_tex_pool_big, &hv_tex_pool_big_bytes, done_seq, &dropped);
    hv_tex_pool_mark_volatile_locked(hv_tex_pool_small, &hv_tex_pool_small_bytes, done_seq, &dropped);
    hv_tex_pool_mark_volatile_locked(hv_tex_jumbo_pool, &hv_tex_jumbo_bytes, done_seq, &dropped);
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped;
}

static uint64_t now_ns(void);
static void hv_tex_jumbo_sweep_locked(uint64_t now, NSMutableArray<HvTexturePoolEntry *> **dropped) {
    if (!hv_tex_jumbo_pool.count) return;
    for (NSInteger i = (NSInteger)hv_tex_jumbo_pool.count - 1; i >= 0; i--) {
        HvTexturePoolEntry *e = hv_tex_jumbo_pool[(NSUInteger)i];
        if (!e->put_ns || now <= e->put_ns || now - e->put_ns < HV_TEX_JUMBO_TTL_NS) continue;
        hv_tex_entry_unaccount_locked(e);
        hv_tex_jumbo_bytes -= e->bytes;
        hv_tex_jumbo_evicts++;
        if (!*dropped) *dropped = [NSMutableArray new];
        [*dropped addObject:e];
        [hv_tex_jumbo_pool removeObjectAtIndex:(NSUInteger)i];
    }
}

static void hv_tex_jumbo_sweep(uint64_t now) {
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    hv_tex_jumbo_sweep_locked(now, &dropped);
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped; /* release outside lock */
}

static id<MTLTexture> hv_tex_jumbo_take(NSData *key, uint64_t bytes) {
    if (!key || !hv_tex_jumbo_enabled() || bytes <= HV_TEX_POOL_MAX_SINGLE ||
        bytes > HV_TEX_JUMBO_MAX_SINGLE)
        return nil;
    uint64_t now = now_ns();
    uint64_t done_seq = atomic_load_explicit(&hv_global_done_seq, memory_order_acquire);
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    id<MTLTexture> out = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    hv_tex_jumbo_sweep_locked(now, &dropped);
    for (NSUInteger i = 0; i < hv_tex_jumbo_pool.count; ) {
        HvTexturePoolEntry *e = hv_tex_jumbo_pool[i];
        if (![e->key isEqualToData:key]) { i++; continue; }
        if (e->put_seq > done_seq) { i++; continue; } /* GPU still using it */
        BOOL was_vol = e->is_volatile;
        hv_tex_entry_unaccount_locked(e);
        hv_tex_jumbo_bytes -= e->bytes;
        [hv_tex_jumbo_pool removeObjectAtIndex:i];
        if (was_vol && [e->texture setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty) {
            hv_tex_pool_purged++;
            hv_tex_pool_purged_bytes += e->bytes;
            if (!dropped) dropped = [NSMutableArray new];
            [dropped addObject:e];
            continue;
        }
        out = e->texture;
        hv_tex_jumbo_hits++;
        break;
    }
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped;
    return out;
}

static void hv_tex_jumbo_put(NSData *key, id<MTLTexture> texture, uint64_t bytes) {
    if (!key || !texture || !hv_tex_jumbo_enabled() || bytes <= HV_TEX_POOL_MAX_SINGLE ||
        bytes > HV_TEX_JUMBO_MAX_SINGLE)
        return;
    uint64_t now = now_ns();
    uint64_t max_bytes = hv_tex_jumbo_cap(now);
    if (!max_bytes || bytes > max_bytes) return;
    uint64_t put_seq = atomic_load_explicit(&hv_global_enc_seq, memory_order_acquire);
    uint64_t done_seq = atomic_load_explicit(&hv_global_done_seq, memory_order_acquire);
    BOOL is_vol = NO, vol_checked = NO;
    if (hv_tex_pool_purgeable_enabled() && put_seq <= done_seq) {
        BOOL emptied = NO;
        vol_checked = YES;
        is_vol = hv_tex_try_mark_volatile(texture, &emptied);
        if (emptied) return;
    }
    HvTexturePoolEntry *e = [HvTexturePoolEntry new];
    e->key = key, e->texture = texture, e->bytes = bytes;
    e->put_ns = now;
    e->put_seq = put_seq;
    e->is_volatile = is_vol;
    e->vol_checked = vol_checked;
    e->w = (uint32_t)texture.width, e->h = (uint32_t)texture.height, e->fmt = (uint32_t)texture.pixelFormat;
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    uint64_t put_seq_locked = atomic_load_explicit(&hv_global_enc_seq, memory_order_acquire);
    e->put_seq = put_seq_locked;
    hv_tex_jumbo_sweep_locked(now, &dropped);
    if (!hv_tex_jumbo_pool) hv_tex_jumbo_pool = [NSMutableArray new];
    while (hv_tex_jumbo_pool.count &&
           (hv_tex_jumbo_pool.count >= HV_TEX_JUMBO_MAX_ENTRIES ||
            hv_tex_jumbo_bytes + bytes > max_bytes)) {
        HvTexturePoolEntry *old = hv_tex_jumbo_pool.firstObject;
        hv_tex_entry_unaccount_locked(old);
        hv_tex_jumbo_bytes -= old->bytes;
        hv_tex_jumbo_evicts++;
        if (!dropped) dropped = [NSMutableArray new];
        [dropped addObject:old];
        [hv_tex_jumbo_pool removeObjectAtIndex:0];
    }
    if (hv_tex_jumbo_bytes + bytes <= max_bytes) {
        [hv_tex_jumbo_pool addObject:e];
        hv_tex_jumbo_bytes += bytes;
        if (e->is_volatile) hv_tex_pool_vol_bytes += bytes;
    }
    hv_tex_pool_mark_volatile_locked(hv_tex_jumbo_pool, &hv_tex_jumbo_bytes, done_seq, &dropped);
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped;
}

static uint64_t hv_tex_pool_clear(void) {
    NSMutableArray<HvTexturePoolEntry *> *b = nil, *s = nil, *j = nil;
    uint64_t freed = 0;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    b = hv_tex_pool_big; s = hv_tex_pool_small; j = hv_tex_jumbo_pool;
    freed = hv_tex_pool_big_bytes + hv_tex_pool_small_bytes + hv_tex_jumbo_bytes;
    hv_tex_pool_big = nil; hv_tex_pool_small = nil; hv_tex_jumbo_pool = nil;
    hv_tex_pool_big_bytes = hv_tex_pool_small_bytes = hv_tex_jumbo_bytes = hv_tex_pool_vol_bytes = 0;
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)b; (void)s; (void)j;
    return freed;
}

static id<MTLTexture> hv_tex_pool_take_info(NSData *key, uint64_t bytes, uint64_t *age_us_out, BOOL *infl_out) {
    if (age_us_out) *age_us_out = 0;
    if (infl_out) *infl_out = NO;
    if (!key || !hv_tex_pool_enabled()) return nil;
    int split = hv_tex_pool_split_on();
    int guard_ms = hv_tex_pool_guard_val();
    int wait_done = hv_tex_pool_wait_done_val();
    uint64_t now = now_ns();
    uint64_t guard_ns = guard_ms > 0 ? (uint64_t)guard_ms * 1000000ull : 0;
    uint64_t done_seq = atomic_load_explicit(&hv_global_done_seq, memory_order_acquire);
    BOOL big = split && bytes >= HV_TEX_POOL_BIG_THRESH;
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    id<MTLTexture> out = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    NSMutableArray<HvTexturePoolEntry *> *pool = big ? hv_tex_pool_big : hv_tex_pool_small;
    uint64_t *pbytes = big ? &hv_tex_pool_big_bytes : &hv_tex_pool_small_bytes;
    for (NSUInteger i = 0; i < pool.count; ) {
        HvTexturePoolEntry *e = pool[i];
        if (![e->key isEqualToData:key]) { i++; continue; }
        if (guard_ns && e->put_ns && (now <= e->put_ns || now - e->put_ns < guard_ns)) { i++; continue; }
        if (wait_done && e->put_seq > done_seq) { i++; continue; }
        BOOL was_vol = e->is_volatile;
        hv_tex_entry_unaccount_locked(e);
        *pbytes -= e->bytes;
        [pool removeObjectAtIndex:i];
        if (was_vol && [e->texture setPurgeableState:MTLPurgeableStateNonVolatile] == MTLPurgeableStateEmpty) {
            hv_tex_pool_purged++;
            hv_tex_pool_purged_bytes += e->bytes;
            if (!dropped) dropped = [NSMutableArray new];
            [dropped addObject:e];
            continue;
        }
        out = e->texture;
        if (age_us_out && e->put_ns && now > e->put_ns) *age_us_out = (now - e->put_ns) / 1000ull;
        if (infl_out && e->put_seq > done_seq) *infl_out = YES;
        if (bytes >= HV_TEX_POOL_BIG_THRESH) hv_tex_pool_big_hits++;
        else hv_tex_pool_small_hits++;
        break;
    }
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped;
    return out;
}

static void hv_tex_pool_put(NSData *key, id<MTLTexture> texture) {
    if (!key || !texture) return;
    uint64_t bytes = hv_tex_bytes(texture);
    if (bytes > HV_TEX_POOL_MAX_SINGLE) {
        if (bytes <= HV_TEX_JUMBO_MAX_SINGLE && hv_tex_jumbo_enabled()) {
            hv_tex_jumbo_put(key, texture, bytes);
            return;
        }
        if (hv_tex_pool_enabled()) {
            os_unfair_lock_lock(&hv_tex_pool_lock);
            hv_tex_pool_skips++;
            os_unfair_lock_unlock(&hv_tex_pool_lock);
        }
        return;
    }
    if (!hv_tex_pool_enabled()) return;
    int split = hv_tex_pool_split_on();
    BOOL big = split && bytes >= HV_TEX_POOL_BIG_THRESH;
    uint64_t now = now_ns();
    uint64_t big_cap = hv_tex_pool_big_cap(now);
    uint64_t sml_cap = hv_tex_pool_small_cap(now);
    uint64_t max_bytes = split ? (big ? big_cap : sml_cap) : (big_cap + sml_cap);
    NSUInteger max_entries = split ? (big ? HV_TEX_POOL_BIG_ENTRIES : HV_TEX_POOL_SMALL_ENTRIES) : HV_TEX_POOL_MAX_ENTRIES;
    if (!max_bytes || bytes > max_bytes) return;
    uint64_t put_seq = atomic_load_explicit(&hv_global_enc_seq, memory_order_acquire);
    uint64_t done_seq = atomic_load_explicit(&hv_global_done_seq, memory_order_acquire);
    BOOL is_vol = NO, vol_checked = NO;
    if (hv_tex_pool_purgeable_enabled() && put_seq <= done_seq) {
        BOOL emptied = NO;
        vol_checked = YES;
        is_vol = hv_tex_try_mark_volatile(texture, &emptied);
        if (emptied) return;
    }
    HvTexturePoolEntry *e = [HvTexturePoolEntry new];
    e->key = key, e->texture = texture, e->bytes = bytes;
    e->put_ns = now;
    e->put_seq = put_seq;
    e->is_volatile = is_vol;
    e->vol_checked = vol_checked;
    e->w = (uint32_t)texture.width, e->h = (uint32_t)texture.height, e->fmt = (uint32_t)texture.pixelFormat;
    NSMutableArray<HvTexturePoolEntry *> *dropped = nil;
    os_unfair_lock_lock(&hv_tex_pool_lock);
    uint64_t put_seq_locked = atomic_load_explicit(&hv_global_enc_seq, memory_order_acquire);
    e->put_seq = put_seq_locked;
    NSMutableArray<HvTexturePoolEntry *> *pool = big ? hv_tex_pool_big : hv_tex_pool_small;
    if (!pool) {
        pool = [NSMutableArray new];
        if (big) hv_tex_pool_big = pool;
        else hv_tex_pool_small = pool;
    }
    uint64_t *pbytes = big ? &hv_tex_pool_big_bytes : &hv_tex_pool_small_bytes;
    while (pool.count && (pool.count >= max_entries || *pbytes + bytes > max_bytes)) {
        HvTexturePoolEntry *old = pool.firstObject;
        hv_tex_entry_unaccount_locked(old);
        *pbytes -= old->bytes;
        hv_tex_pool_evicts++;
        if (old->bytes >= HV_TEX_POOL_BIG_THRESH) {
            hv_tex_pool_big_evicts++;
            hv_tex_pool_big_evict_bytes += old->bytes;
            atomic_fetch_add_explicit(&hv_tex_fps_big_ev, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&hv_tex_fps_big_ev_bytes, old->bytes, memory_order_relaxed);
        } else {
            hv_tex_pool_small_evicts++;
            hv_tex_pool_small_evict_bytes += old->bytes;
        }
        hv_tex_ev_record_locked(old);
        if (!dropped) dropped = [NSMutableArray new];
        [dropped addObject:old];
        [pool removeObjectAtIndex:0];
    }
    if (*pbytes + bytes <= max_bytes) {
        [pool addObject:e];
        *pbytes += bytes;
        if (e->is_volatile) hv_tex_pool_vol_bytes += bytes;
    }
    hv_tex_pool_mark_volatile_locked(pool, pbytes, done_seq, &dropped);
    os_unfair_lock_unlock(&hv_tex_pool_lock);
    (void)dropped;
}

/* Metal aborts the app, rather than failing, on a linear texture whose rows don't hold its width or don't fit the buffer.
   A view the guest makes in another format, or a surface read with the wrong description, can ask for one. */
static BOOL linear_texture_fits(id<MTLDevice> device, MTLTextureDescriptor *t, uint64_t offset, uint64_t row, NSUInteger length) {
    if (!t || !t.width || !t.height || t.textureType != MTLTextureType2D ||
        t.depth > 1 || t.mipmapLevelCount > 1 || t.arrayLength > 1 || t.sampleCount > 1)
        return NO;
    NSUInteger bpp = pixel_bytes(t.pixelFormat);
    if (!bpp) return YES; /* not checked: keep compatibility for unlisted formats */
    NSUInteger align = [device minimumLinearTextureAlignmentForPixelFormat:t.pixelFormat];
    uint64_t min_row = 0, total = 0, end = 0;
    BOOL ok = !__builtin_mul_overflow((uint64_t)t.width, (uint64_t)bpp, &min_row) &&
              row >= min_row &&
              (!align || (row % align == 0 && offset % align == 0)) &&
              !__builtin_mul_overflow(row, (uint64_t)t.height, &total) &&
              !__builtin_add_overflow(offset, total, &end) &&
              end <= (uint64_t)length;
    if (!ok) {
        static int told;
        if (told++ < 8) fprintf(stderr, "hengevm: pvg-metal: a %lux%lu format %lu texture can't sit on rows of %llu bytes at %llu in %lu: left empty\n",
                                (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat, row, offset, (unsigned long)length);
    }
    return ok;
}

static double now_seconds(void) {
    return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC) * 1e-9;
}

static uint64_t now_ns(void) {
    return (uint64_t)clock_gettime_nsec_np(CLOCK_MONOTONIC);
}

/* MTLCommandQueueSPI (private): 0 is the highest GPU priority, 2 the lowest; a queue's
   foreground value is what its command buffers are scheduled with. Best effort. */
static void hv_queue_set_prio_ex(id<MTLCommandQueue> q, int prio, const char *name, int *out_before) {
    SEL g = sel_registerName("getGPUPriority"), s = sel_registerName("setGPUPriority:offset:");
    if (!q || ![q respondsToSelector:s]) {
        fprintf(stderr, "hengevm: pvg-metal: queue priority %s: SPI absent\n", name);
        return;
    }
    int before = [q respondsToSelector:g] ? ((int (*)(id, SEL))objc_msgSend)(q, g) : -1;
    if (out_before && *out_before < 0) *out_before = before;
    BOOL ok = ((BOOL (*)(id, SEL, int, int))objc_msgSend)(q, s, prio, 0);
    int after = [q respondsToSelector:g] ? ((int (*)(id, SEL))objc_msgSend)(q, g) : -1;
    fprintf(stderr, "hengevm: pvg-metal: queue priority %s %d -> %d (%s)\n", name, before, after, ok ? "ok" : "refused");
}
static void hv_queue_set_prio(id<MTLCommandQueue> q, int prio, const char *name) {
    hv_queue_set_prio_ex(q, prio, name, NULL);
}

/* Content addresses for the in-process pipeline/function caches and the archive index.  SHA-256
   avoids a guest-chosen collision turning one pipeline or library into another. */
static NSData *hv_sha256(const void *bytes, size_t length) {
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes, (CC_LONG)length, out);
    return [NSData dataWithBytes:out length:sizeof out];
}

static NSData *hv_pipeline_payload_digest(uint32_t tag, const void *payload, uint32_t length) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t t = htonl(tag), n = htonl(length);
    CC_SHA256_Update(&ctx, &t, sizeof t);
    CC_SHA256_Update(&ctx, &n, sizeof n);
    if (length) CC_SHA256_Update(&ctx, payload, length);
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(out, &ctx);
    return [NSData dataWithBytes:out length:sizeof out];
}

static NSData *hv_pipeline_key_digest(uint32_t tag, const void *payload, uint32_t length, NSArray *tokens) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint32_t t = htonl(tag), n = htonl(length);
    CC_SHA256_Update(&ctx, &t, sizeof t);
    CC_SHA256_Update(&ctx, &n, sizeof n);
    if (length) CC_SHA256_Update(&ctx, payload, length);
    uint32_t count = htonl((uint32_t)tokens.count);
    CC_SHA256_Update(&ctx, &count, sizeof count);
    for (id token in tokens) {
        if ([token isKindOfClass:[NSData class]]) {
            NSData *d = token;
            uint32_t dl = htonl((uint32_t)d.length);
            CC_SHA256_Update(&ctx, &dl, sizeof dl);
            CC_SHA256_Update(&ctx, d.bytes, d.length);
        } else {
            uint32_t zero = 0;
            CC_SHA256_Update(&ctx, &zero, sizeof zero);
        }
    }
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(out, &ctx);
    return [NSData dataWithBytes:out length:sizeof out];
}

static NSString *hv_key_hex(NSData *digest) {
    if (!digest) return nil;
    static const char hex[] = "0123456789abcdef";
    const uint8_t *b = digest.bytes;
    char out[CC_SHA256_DIGEST_LENGTH * 2 + 1];
    for (NSUInteger i = 0; i < digest.length && i < CC_SHA256_DIGEST_LENGTH; i++) {
        out[i * 2] = hex[b[i] >> 4];
        out[i * 2 + 1] = hex[b[i] & 15];
    }
    out[MIN(digest.length, (NSUInteger)CC_SHA256_DIGEST_LENGTH) * 2] = 0;
    return [NSString stringWithUTF8String:out];
}

static char hv_function_key_assoc;
static NSData *hv_function_token(id fn) {
    if (!fn) return nil;
    NSData *token = objc_getAssociatedObject(fn, &hv_function_key_assoc);
    if (token) return token;
    /* A function not made by makeFunction (the compute stand-in) has no content digest; its
       pointer still makes a safe per-replay token, at the cost of a miss if it is recreated. */
    uintptr_t p = (uintptr_t)(__bridge void *)fn;
    return [NSData dataWithBytes:&p length:sizeof p];
}

static void pvg_stall_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void pvg_stall_log(const char *fmt, ...) {
    static double t0;
    if (!t0) t0 = now_seconds();
    static _Atomic int lines;
    static int all = -1;
    if (all < 0) all = getenv("HV_STALL_ALL") != NULL;
    int n = atomic_fetch_add_explicit(&lines, 1, memory_order_relaxed);
    if (!all && n >= 400) {
        if (n == 400) fprintf(stderr, "[stall] pvg-metal: quiet after 400 lines (HV_STALL_ALL=1 logs all)\n");
        return;
    }
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fprintf(stderr, "[stall %7.2fs] %s\n", now_seconds() - t0, buf);
}

/* How the half-float display surface is shown. WindowServer writes DISPLAY-ENCODED values there (extended sRGB: the guest's gray 128 is
   0.502, measured with the colour probe), so mode 0 passes them through. Mode 1 treats them as LINEAR light and applies the sRGB encode,
   which is what this code did before (and was only right for a linear display profile such as ACES CG Linear: with every other profile
   it encodes twice and the screen looks pale). HV_PVG_HALF=linear selects mode 1 at start; with the colour probe on, a file named
   mode-linear or mode-encoded in its folder switches it while running. */
static _Atomic int hv_half_mode = -1;
static int hv_half_mode_get(void) {
    int m = atomic_load(&hv_half_mode);
    if (m < 0) {
        const char *e = getenv("HV_PVG_HALF");
        m = e && !strcmp(e, "linear") ? 1 : 0;
        atomic_store(&hv_half_mode, m);
    }
    return m;
}
static float hv_half_shown(float v, int mode) { /* what the screen shows for a half-float component */
    v = v < 0 ? 0 : v > 1 ? 1 : v;
    return mode == 1 ? (v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f) : v;
}

#include "pvg_colorprobe.h" /* HV_COLOR_PROBE: what the display is told and shown, for chasing colour problems */

/* A contiguous view of a task's guest pages; holes are left as zero pages. */
/* A range of task memory at one address, page by page. Metal pins a buffer's
   pages when the buffer is made, so a mapping never changes under a buffer: when
   the guest's pages change there is a new mapping and a new buffer. (A GPU still
   writing to pages the guest has freed and used again would corrupt its memory.) */
static BOOL map_pages(HvReplay *r, uint32_t task, HvObject *o) {
    uint64_t n = (o->length + 0x3fff) >> 14;
    vm_address_t base = 0;
    if (vm_allocate(mach_task_self(), &base, n << 14, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) return NO;
    uint32_t *pages = calloc(n, 4);
    if (!pages) {
        vm_deallocate(mach_task_self(), base, n << 14);
        return NO;
    }
    hv_pvg_lite_task_pages(r->lite, task, o->vpage, n, pages);
    HvPvgPageRun run = {0};
    kern_return_t kr = KERN_SUCCESS;
    for (uint64_t i = 0; i < n; i++) {
        uint8_t *src = pages[i] ? hv_pvg_lite_page(r->lite, pages[i]) : NULL;
        if (!src) {
            pages[i] = 0;
            continue;
        }
        kr = hv_pvg_queue_page(&run, base + (i << 14), (vm_address_t)src, hv_pvg_remap);
        if (kr != KERN_SUCCESS) break;
    }
    if (kr == KERN_SUCCESS) kr = hv_pvg_flush_run(&run, hv_pvg_remap);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "hengevm: pvg-metal: vm_remap failed: %d\n", kr);
        vm_deallocate(mach_task_self(), base, n << 14);
        free(pages);
        return NO;
    }
    free(o->pages);
    o->pages = pages;
    o->mapped = (uint8_t *)base;
    return YES;
}

/* A buffer over the mapping, that frees it when the last user is done. */
static id<MTLBuffer> buffer_over_mapping(HvReplay *r, HvObject *o) {
    uint8_t *base = o->mapped;
    NSUInteger bytes = (NSUInteger)((o->length + 0x3fff) & ~0x3fffull);
    id<MTLBuffer> b = [r->device newBufferWithBytesNoCopy:base length:bytes options:MTLResourceStorageModeShared
                                              deallocator:^(void *at, NSUInteger size) { vm_deallocate(mach_task_self(), (vm_address_t)at, size); }];
    if (b) o->mapping_in_buffer = YES;
    return b;
}

/* The guest's table for this range against what is mapped: a change means a new mapping. */
static void refresh_pages(HvReplay *r, uint32_t task, HvObject *o) {
    if (!o || !o->mapped) return;
    uint64_t n = (o->length + 0x3fff) >> 14;
    if (hv_pvg_lite_pages_match(r->lite, task, o->vpage, n, o->pages)) return;
    double t0 = r->stall_ms > 0 ? now_seconds() : 0;
    uint8_t *old = o->mapped;
    BOOL old_in_buffer = o->mapping_in_buffer;
    if (!map_pages(r, task, o)) return;
    if (!old_in_buffer) vm_deallocate(mach_task_self(), (vm_address_t)old, n << 14);
    o->mapping_in_buffer = NO;
    o->generation++;
    o->guest_copy = nil;
    if (o->plain_buffer) o->object = buffer_over_mapping(r, o);
    r->remaps++;
    if (r->stall_ms > 0) {
        double dt = (now_seconds() - t0) * 1e3;
        if (dt >= r->stall_ms)
            pvg_stall_log("pvg-remap %.1f ms task=%u pages=%llu len=%lluKB", dt, task,
                          (unsigned long long)n, (unsigned long long)(o->length >> 10));
    }
}

static void set_framebuffer_only(MTLTextureDescriptor *t, BOOL on) {
    SEL sel = sel_registerName("setFramebufferOnly:");
    if ([t respondsToSelector:sel]) ((void (*)(id, SEL, BOOL))objc_msgSend)(t, sel, on);
}

/* What Apple's host takes from both serialized forms: flags (framebuffer only bit 4, GPU
   optimized bit 6) and resource options, of which iOS has no managed memory. */
static void descriptor_common(MTLTextureDescriptor *t, uint8_t flags, uint16_t options) {
    set_framebuffer_only(t, (flags >> 4) & 1);
    t.allowGPUOptimizedContents = (flags >> 6) & 1;
    MTLResourceOptions o = options & 0x3ff;
#if TARGET_OS_IPHONE
    if ((o & 0xf0) == 0x10) o = (o & ~(MTLResourceOptions)0xf0) | MTLResourceStorageModeShared;
#endif
    t.resourceOptions = o;
}

/* Metal aborts the whole app on a swizzle channel outside 0...5 (seen as 193 when a surface's description was
   read short, see makeMappedTexture), so an unknown one falls back to the identity, logged a few times. */
static MTLTextureSwizzleChannels safe_swizzle(const uint8_t *sw, const uint8_t *desc, size_t desc_len, const char *what) {
    if (!(sw[0] | sw[1] | sw[2] | sw[3])) /* all Zero: never meant, it would draw nothing; an unread field */
        return MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    for (int i = 0; i < 4; i++) {
        if (sw[i] > MTLTextureSwizzleAlpha) {
            static int told;
            if (told++ < 3) {
                fprintf(stderr, "hengevm: pvg-metal: %s swizzle %u %u %u %u is not a Metal swizzle; using RGBA. desc:", what, sw[0], sw[1], sw[2], sw[3]);
                for (size_t j = 0; j < desc_len; j++) fprintf(stderr, " %02x", desc[j]);
                fputc('\n', stderr);
            }
            return MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
        }
    }
    return MTLTextureSwizzleChannelsMake(sw[0], sw[1], sw[2], sw[3]);
}

/* The two serialized forms of a texture description. */
static MTLTextureDescriptor *descriptor_v1(const uint8_t *d) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor new];
    t.textureType = (MTLTextureType)(d[0] & 0xf);
    t.usage = d[1];
    t.pixelFormat = (MTLPixelFormat)(d[2] | d[3] << 8);
    t.width = *(const uint32_t *)(d + 4);
    t.height = *(const uint32_t *)(d + 8);
    t.depth = *(const uint32_t *)(d + 12);
    t.mipmapLevelCount = *(const uint16_t *)(d + 16);
    t.sampleCount = *(const uint16_t *)(d + 18);
    t.arrayLength = *(const uint16_t *)(d + 20);
    descriptor_common(t, d[0], *(const uint16_t *)(d + 22));
    return t;
}

static MTLTextureDescriptor *descriptor_v2(const uint8_t *d) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor new];
    uint32_t usage, w, h, depth;
    uint16_t mips, samples, array, options;
    memcpy(&usage, d + 3, 4), memcpy(&w, d + 7, 4), memcpy(&h, d + 11, 4), memcpy(&depth, d + 15, 4);
    memcpy(&mips, d + 19, 2), memcpy(&samples, d + 21, 2), memcpy(&array, d + 23, 2), memcpy(&options, d + 25, 2);
    t.textureType = (MTLTextureType)(d[0] & 0xf);
    t.pixelFormat = (MTLPixelFormat)(d[1] | d[2] << 8);
    t.usage = usage;
    t.width = w, t.height = h, t.depth = depth;
    t.mipmapLevelCount = mips, t.sampleCount = samples, t.arrayLength = array;
    descriptor_common(t, d[0], options);
    t.swizzle = safe_swizzle(d + 0x23, d, 0x27, "texture");
    if (t.usage & MTLTextureUsageRenderTarget) /* Metal aborts on a swizzled render target */
        t.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    return t;
}

@implementation HvContext
- (void)resetFailureState { failure = nil; }
- (BOOL)hadLookupFailure { return failure != nil; }
- (NSString *)firstFailureReason { return failure; }
/* As Apple's host does: ref 0 is no function (not a failure), and only an object-list entry of type 6 is one. Any other
   object handed to Metal as a function is read as one by the GPU driver. A compute pipeline still gets the stand-in, as
   Metal's deserializer aborts on a nil compute function. */
- (id)functionWithFunctionRef:(unsigned long long)ref {
    if (!ref) {
        if (standIn && !failure) failure = @"function ref 0 in a compute pipeline";
        if (!function_refs) {
            function_refs = [NSMutableArray new];
            function_tokens = [NSMutableArray new];
        }
        [function_refs addObject:@(0)];
        [function_tokens addObject:[NSNull null]];
        return standIn;
    }
    HvObject *o = [replay object:(uint32_t)ref task:task];
    if (!o || !o->object || (o->entry[0] & 0xff) != OBJ_FUNCTION) {
        if (!failure) failure = o && o->object ? [NSString stringWithFormat:@"function %llu is an object of type %u", ref, o->entry[0] & 0xff]
                                               : [NSString stringWithFormat:@"function %llu", ref];
        return standIn;
    }
    if (!function_refs) {
        function_refs = [NSMutableArray new];
        function_tokens = [NSMutableArray new];
    }
    [function_refs addObject:@((uint32_t)ref)];
    NSData *token = hv_function_token(o->object);
    [function_tokens addObject:token ?: [NSNull null]];
    return o->object;
}
@end

@implementation HvReplay

- (void)notePipeName:(id)state {
    if (stall_ms <= 0 || !state) return;
    NSString *nm = objc_getAssociatedObject(state, "hvname");
    const char *s = nm.UTF8String;
    if (!s || !s[0]) return;
    if (!exec_first_pipe[0]) snprintf(exec_first_pipe, sizeof exec_first_pipe, "%s", s);
    snprintf(exec_last_pipe, sizeof exec_last_pipe, "%s", s);
}

- (void)pollAbControl {
    if (!ab_control_path) return;
    NSError *err = nil;
    NSString *text = [NSString stringWithContentsOfFile:ab_control_path encoding:NSUTF8StringEncoding error:&err];
    if (!text) {
        if (ab_last_text) ab_last_text = nil;
        return;
    }
    if (ab_last_text && [text isEqualToString:ab_last_text]) return;
    ab_last_text = [text copy];
    int changed = 0, want_drain = 0, want_prio = live_prio;
    NSString *marker = nil;
    NSArray<NSString *> *parts = [text componentsSeparatedByCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    for (NSString *tok in parts) {
        if (!tok.length || [tok hasPrefix:@"#"]) continue;
        NSRange eq = [tok rangeOfString:@"="];
        if (eq.location == NSNotFound) continue;
        NSString *k = [tok substringToIndex:eq.location];
        NSString *v = [tok substringFromIndex:eq.location + 1];
        if ([k isEqualToString:@"pool"]) {
            int nv = v.intValue ? 1 : 0;
            int old = atomic_exchange_explicit(&hv_tex_pool_on, nv, memory_order_relaxed);
            if (!nv) want_drain = 1;
            if (old != nv) changed++;
        } else if ([k isEqualToString:@"guard_ms"]) {
            int nv = MAX(0, v.intValue);
            if (atomic_exchange_explicit(&hv_tex_pool_guard_ms, nv, memory_order_relaxed) != nv) changed++;
        } else if ([k isEqualToString:@"wait_done"]) {
            int nv = v.intValue ? 1 : 0;
            if (atomic_exchange_explicit(&hv_tex_pool_wait_done, nv, memory_order_relaxed) != nv) changed++;
        } else if ([k isEqualToString:@"pool_drain"] && v.intValue) {
            want_drain = 1;
            changed++;
        } else if ([k isEqualToString:@"prio"]) {
            want_prio = v.intValue ? 1 : 0;
        } else if ([k isEqualToString:@"marker"]) {
            marker = v;
            changed++;
        }
    }
    if (want_drain) hv_tex_pool_clear();
    if (want_prio != live_prio && queue) {
        int mp = want_prio ? 0 : (orig_main_prio >= 0 ? orig_main_prio : 1);
        int pp = want_prio ? 0 : (orig_present_prio >= 0 ? orig_present_prio : 1);
        hv_queue_set_prio_ex(queue, mp, "main-live", &orig_main_prio);
        if (present_queue) hv_queue_set_prio_ex(present_queue, pp, "present-live", &orig_present_prio);
        live_prio = want_prio;
        changed++;
    }
    if (changed || marker) {
        pvg_stall_log("pvg-ab: applied marker=%s pool=%d guard_ms=%d wait_done=%d prio=%d compq=%d drain=%d",
                      marker ? marker.UTF8String : "-",
                      hv_tex_pool_enabled(), hv_tex_pool_guard_val(), hv_tex_pool_wait_done_val(),
                      live_prio, compq_on, want_drain);
    }
}

- (id<MTLTexture>)newPooledTexture:(MTLTextureDescriptor *)t key:(NSData *__strong *)keyOut {
    int pool_on = hv_tex_pool_enabled();
    int jumbo_on = hv_tex_jumbo_enabled();
    uint64_t bytes = hv_tex_desc_bytes(t);
    BOOL use_jumbo = jumbo_on && bytes > HV_TEX_POOL_MAX_SINGLE && bytes <= HV_TEX_JUMBO_MAX_SINGLE;
    BOOL use_pool = use_jumbo || (pool_on && bytes <= HV_TEX_POOL_MAX_SINGLE);
    NSData *key = use_pool ? hv_tex_pool_key(t) : nil;
    BOOL big = stall_ms > 0 && bytes >= (16ull << 20);
    double t0 = (big || stall_ms > 0) ? now_seconds() : 0;
    uint64_t age_us = 0;
    BOOL infl = NO;
    id<MTLTexture> tex = use_jumbo ? hv_tex_jumbo_take(key, bytes)
                                   : (use_pool ? hv_tex_pool_take_info(key, bytes, &age_us, &infl) : nil);
    BOOL hit = tex != nil;
    if (tex) {
        atomic_fetch_add(&tex_pool_hits, 1);
        atomic_fetch_add(&tex_pool_hit_bytes, bytes);
        if (infl) atomic_fetch_add_explicit(&tex_pool_fresh_reuses, 1, memory_order_relaxed);
    } else if ((tex = [device newTextureWithDescriptor:t])) {
        atomic_fetch_add(&tex_new_allocs, 1);
        atomic_fetch_add(&tex_new_bytes, bytes);
        if (stall_ms > 0) {
            atomic_fetch_add_explicit(&fps_new_tex, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&fps_new_tex_bytes, bytes, memory_order_relaxed);
            uint64_t prev = atomic_load_explicit(&fps_new_tex_max_bytes, memory_order_relaxed);
            while (bytes > prev && !atomic_compare_exchange_weak_explicit(&fps_new_tex_max_bytes, &prev, bytes, memory_order_relaxed, memory_order_relaxed)) {}
        }
        if (use_jumbo) atomic_fetch_add_explicit(&hv_tex_jumbo_new, 1, memory_order_relaxed);
        else if (bytes >= HV_TEX_POOL_BIG_THRESH) atomic_fetch_add_explicit(&hv_tex_pool_big_new, 1, memory_order_relaxed);
        else atomic_fetch_add_explicit(&hv_tex_pool_small_new, 1, memory_order_relaxed);
    }
    if (tex && (!hit || use_jumbo) && bytes != UINT64_MAX) exec_tex_bytes += bytes;
    if (stall_ms > 0) {
        if (hit) {
            if (infl) exec_pool_infl++;
            if (age_us < exec_pool_min_age_us) exec_pool_min_age_us = (uint32_t)MIN(age_us, 0xfffffffeu);
        }
        if (exec_tex_len + 16 < sizeof exec_tex_info) {
            exec_tex_len += (size_t)snprintf(exec_tex_info + exec_tex_len, sizeof exec_tex_info - exec_tex_len,
                "%s%c:%#x:%lux%luf%lu/u%#lx/s%lu/hz%lu/fb%d/o%d/%lluK/a%.1f/i%d",
                exec_tex_len ? "," : "", hit ? 'h' : (tex ? 'm' : 'f'), exec_tex_tag,
                (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat,
                (unsigned long)t.usage, (unsigned long)t.storageMode, (unsigned long)t.hazardTrackingMode,
                hv_desc_framebuffer_only(t) ? 1 : 0, t.allowGPUOptimizedContents ? 1 : 0,
                (unsigned long long)(bytes >> 10), (double)age_us / 1000.0, infl ? 1 : 0);
        }
    }
    if (big || (stall_ms > 0 && t0 && (now_seconds() - t0) * 1e3 >= 2.0)) {
        double dt_ms = (now_seconds() - t0) * 1e3;
        static _Atomic uint32_t big_logged, infl_logged;
        uint32_t n = big ? atomic_fetch_add_explicit(&big_logged, 1, memory_order_relaxed) : 999u;
        uint32_t ni = infl ? atomic_fetch_add_explicit(&infl_logged, 1, memory_order_relaxed) : 999u;
        if (n < 48 || dt_ms >= 2.0 || (big && ni < 64)) {
            uint64_t pbytes = 0, pevict = 0, pskip = 0;
            NSUInteger pcnt = 0;
            os_unfair_lock_lock(&hv_tex_pool_lock);
            pbytes = hv_tex_pool_big_bytes + hv_tex_pool_small_bytes;
            pcnt = hv_tex_pool_big.count + hv_tex_pool_small.count;
            pevict = hv_tex_pool_evicts;
            pskip = hv_tex_pool_skips;
            os_unfair_lock_unlock(&hv_tex_pool_lock);
            pvg_stall_log("pvg-bigtex %s %.1fms tag=%#x %lux%lu fmt=%lu kb=%llu usage=%#lx st=%lu hz=%lu age=%.1fms infl=%d pool=%d/%.1fMB(%lu) ev=%llu skip=%llu",
                          hit ? "hit" : (tex ? "miss" : "fail"), dt_ms, exec_tex_tag,
                          (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat,
                          (unsigned long long)(bytes >> 10), (unsigned long)t.usage, (unsigned long)t.storageMode,
                          (unsigned long)t.hazardTrackingMode, (double)age_us / 1000.0, infl ? 1 : 0,
                          pool_on, (double)pbytes / 1048576.0, (unsigned long)pcnt,
                          (unsigned long long)pevict, (unsigned long long)pskip);
        }
    }
    if (keyOut) *keyOut = (tex && use_pool) ? key : nil;
    return tex;
}

- (void)complain:(NSString *)what {
    os_unfair_lock_lock(&complaint_lock);
    if ([complaints containsObject:what]) { os_unfair_lock_unlock(&complaint_lock); return; }
    [complaints addObject:what];
    os_unfair_lock_unlock(&complaint_lock);
    fprintf(stderr, "hengevm: pvg-metal: %s\n", what.UTF8String);
}

/* A kernel that does nothing. Metal's deserializer aborts the whole app when a compute pipeline's function is nil, which
   happens when this OS cannot load the library macOS sent ("This library format is not supported on this platform", seen on
   iPadOS 17 with macOS 15). The lookup has failed either way, so makeSerialized drops the pipeline: a missing effect, not a
   crash. */
- (id)computeStandIn {
    if (!stand_in) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@"#include <metal_stdlib>\nkernel void hv_stand_in() {}\n" options:nil error:&err];
        stand_in = [lib newFunctionWithName:@"hv_stand_in"];
        if (!stand_in) [self complain:[NSString stringWithFormat:@"stand-in kernel: %@", err.localizedDescription]];
    }
    return stand_in;
}

- (id)makeFunction:(uint64_t)at task:(uint32_t)task {
    if (getenv("HV_PVG_FAIL_LIBS")) { /* testing: every library refused, as an OS that cannot load them does */
        [self complain:@"library: refused (HV_PVG_FAIL_LIBS)"];
        return nil;
    }
    struct __attribute__((packed)) { uint64_t off; uint32_t len; uint32_t tag, size; } h;
    if (hv_pvg_lite_task_read(lite, task, at, &h, sizeof h)) return nil;
    if (h.tag != 0xf) { /* Apple's host takes only this record as a function */
        [self complain:[NSString stringWithFormat:@"function record tag %u, not 15", h.tag]];
        return nil;
    }
    NSMutableData *lib = [NSMutableData dataWithLength:h.len];
    if (hv_pvg_lite_task_read(lite, task, h.off, lib.mutableBytes, h.len)) return nil;
    const char *trace_file = getenv("HV_PVG_TRACE_FILE"), *shader_dump = getenv("HV_SHADER_DUMP");
    /* HV_PVG_TRACE_FILE alone only makes the first relabelled libraries get written for
       inspection; that happens on the first load before caching.  Only an explicit
       HV_SHADER_DUMP asks for every load to bypass the content cache. */
    BOOL keep_trace = shader_dump && atoi(shader_dump) != 0;
    NSData *lib_digest = (func_cache_on || pipe_cache_on || pipe_prekey_on) ? hv_sha256(lib.bytes, lib.length) : nil;
    if (func_cache_on && !keep_trace && lib_digest && function_cache) {
        id cached = [function_cache objectForKey:lib_digest];
        if (cached) {
            atomic_fetch_add(&func_cache_hit, 1);
            return cached;
        }
        atomic_fetch_add(&func_cache_miss, 1);
    }
    /* iOS 17 refuses macOS's libraries as they are (a macOS 15 build, AIR 2.7): relabelled as iOS 17 ones
       (devices/metallib.c), header and the bitcode's target, it loads them. Stage 1 (the header alone) is not
       tried after the library as sent: iOS 17 loads such a library, but every pipeline made from it then fails
       "Target OS is incompatible", the module still saying macOS (issue 44). The stage that worked is tried first
       from then on. Stage 3 (the version metadata too) only when asked for: HV_PVG_RELABEL=3. HV_PVG_NO_RELABEL:
       never. */
    static int start_stage = -1; /* 0: as sent; 1, 2, 3: relabelled */
    static int no_relabel = -1;
    if (no_relabel < 0) no_relabel = getenv("HV_PVG_NO_RELABEL") != NULL;
    if (start_stage < 0) { /* HV_PVG_RELABEL=N (testing): every library relabelled at stage N from the start */
        const char *f = getenv("HV_PVG_RELABEL");
        start_stage = f && atoi(f) >= 1 && atoi(f) <= 3 ? atoi(f) : 0;
    }
    NSError *err = nil, *first_err = nil;
    id<MTLLibrary> library = nil;
    int last_stage = no_relabel ? 0 : start_stage >= 3 ? 3 : 2, loaded_at = -1;
    for (int stage = no_relabel ? 0 : start_stage; stage <= last_stage && !library; stage = stage ? stage + 1 : 2) {
        NSMutableData *try = lib;
        if (stage) {
            try = [lib mutableCopy];
            const char *why = NULL;
            if (hv_metallib_relabel(try.mutableBytes, try.length, stage, &why) <= 0) continue;
            if (why) [self complain:[NSString stringWithFormat:@"library: relabelled (stage %d) only in part: %s", stage, why]];
        }
        dispatch_data_t data = dispatch_data_create(try.bytes, try.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        err = nil;
        library = [device newLibraryWithData:data error:&err];
        if (library) loaded_at = stage;
        if (!library && !first_err) first_err = err;
        if (library && (stage != start_stage || (stage && first_err == nil && !getenv("HV_PVG_RELABEL_QUIET")))) {
            [self complain:[NSString stringWithFormat:@"library: loaded relabelled for iOS 17 (stage %d; as sent: %@)", stage,
                                                      first_err.localizedDescription ?: @"not tried"]];
            start_stage = stage;
        } else if (!library && stage) {
            [self complain:[NSString stringWithFormat:@"library: relabelled (stage %d): %@", stage, err.localizedDescription]];
        }
    }
    if (!library) {
        [self complain:[NSString stringWithFormat:@"library: %@", (first_err ?: err).localizedDescription]];
        return nil;
    }
    {   /* m4 fork: while tracing, keep each library macOS sends, to read its shaders on a Mac. Also, unless
           HV_SHADER_DUMP=0, the first 48 that had to be relabelled (Documents/shaders, as sent): what an OS that
           refuses them was sent, for relabelling to be checked against on a Mac. */
        static int relabelled_kept = 0;
        const char *tf = trace_file, *sd = shader_dump;
        int keep = sd ? atoi(sd) != 0 : loaded_at > 0 && relabelled_kept < 48;
        if (keep && !sd) relabelled_kept++;
        if (tf && keep) {
            NSString *dir = [[[NSString stringWithUTF8String:tf] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"shaders"];
            [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
            NSString *name = [NSString stringWithFormat:@"%@-%llx.metallib", library.functionNames.firstObject ?: @"lib", (unsigned long long)at];
            [lib writeToFile:[dir stringByAppendingPathComponent:name] atomically:NO];
        }
    }
    if (library.functionNames.count != 1) { /* Apple's host: "Unexpected function count in library" */
        [self complain:[NSString stringWithFormat:@"library with %lu functions", (unsigned long)library.functionNames.count]];
        return nil;
    }
    id fn = [library newFunctionWithName:library.functionNames.firstObject];
    if (fn && lib_digest) objc_setAssociatedObject(fn, &hv_function_key_assoc, lib_digest, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    if (fn && func_cache_on && !keep_trace && lib_digest && function_cache)
        [function_cache setObject:fn forKey:lib_digest cost:lib.length];
    return fn;
}

/* A pipeline's descriptor from the guest's serialized form, as Apple's host makes it: a failed function lookup or a
   missing vertex, tile or compute function and there is no pipeline.  refs/tokens are the function refs in callback
   order and their content tokens, for the repeat-pipeline prekey. */
- (id)pipelineDescriptor:(uint32_t)tag data:(NSData *)all task:(uint32_t)task refs:(NSArray **)outRefs tokens:(NSArray **)outTokens {
    const uint32_t *w = all.bytes;
    id<HvMetalSPI> spi = (id)device;
    HvContext *ctx = [HvContext new];
    ctx->replay = self, ctx->task = task;
    if (tag == 0xb) ctx->standIn = [self computeStandIn];
    dispatch_data_t data = dispatch_data_create((const uint8_t *)all.bytes + 16, w[3], NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id descriptor = tag == 0xe ? [spi newRenderPipelineDescriptorWithSerializedData:data deserializationContext:ctx]
                  : tag == 0x33 ? [spi newTileRenderPipelineDescriptorWithSerializedData:data deserializationContext:ctx]
                                : [spi newComputePipelineDescriptorWithSerializedData:data deserializationContext:ctx];
    if (!descriptor || ctx->failure) {
        [self complain:[NSString stringWithFormat:@"%@ descriptor %u: %@", tag == 0xb ? @"compute" : @"pipeline", tag, ctx->failure]];
        return nil;
    }
    id function = tag == 0xe ? [(MTLRenderPipelineDescriptor *)descriptor vertexFunction]
                : tag == 0x33 ? [(MTLTileRenderPipelineDescriptor *)descriptor tileFunction]
                              : [(MTLComputePipelineDescriptor *)descriptor computeFunction];
    if (!function) {
        [self complain:[NSString stringWithFormat:@"pipeline %u without its %s function", tag, tag == 0xe ? "vertex" : tag == 0x33 ? "tile" : "compute"]];
        return nil;
    }
    if (outRefs) *outRefs = ctx->function_refs ?: @[];
    if (outTokens) *outTokens = ctx->function_tokens ?: @[];
    return descriptor;
}

/* Saved pipelines. iOS empties its own Metal shader cache between launches, so every boot compiled each of macOS's
   pipelines again (420 to 550 ms apiece on the Duo). They are kept in binary archives instead, in Application Support
   (iOS purges Caches), named for the OS build and GPU: a compiled pipeline is only good for the compiler and GPU that
   made it, and archives from another build are removed rather than loaded.
   Each save writes a new file holding only the pipelines added since the last save, and every file is loaded at start:
   on the Duo, serializing an archive that was loaded from a file wrote only what had been added to it, so one file
   rewritten in place kept losing the earlier boots' pipelines. Past 512 files or the size cap nothing more is added.
   HV_PVG_ARCHIVE=0: none (for A/B); HV_PVG_ARCHIVE=reset: start again. HV_PVG_ARCHIVE_MB: the cap (default 768). */
#define HV_PVG_ARCHIVE_MAX_FILES 512

static unsigned long long archive_cap(void) {
    const char *mb = getenv("HV_PVG_ARCHIVE_MB");
    return (mb && atoi(mb) > 0 ? (unsigned long long)atoi(mb) : 768ull) << 20;
}

- (id<MTLBinaryArchive>)emptyArchive {
    NSError *err = nil;
    id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    if (!a) fprintf(stderr, "hengevm: pvg-metal: saved pipelines unavailable: %s\n", err.localizedDescription.UTF8String ?: "?");
    return a;
}

- (void)openArchive {
    const char *opt = getenv("HV_PVG_ARCHIVE");
    if (opt && !strcmp(opt, "0")) {
        fprintf(stderr, "hengevm: pvg-metal: saved pipelines off (HV_PVG_ARCHIVE=0)\n");
        return;
    }
    NSFileManager *fm = NSFileManager.defaultManager;
    NSURL *dir = [[fm URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask].firstObject
        URLByAppendingPathComponent:@"Henge/Pipelines" isDirectory:YES];
    NSError *err = nil;
    if (!dir || ![fm createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        fprintf(stderr, "hengevm: pvg-metal: saved pipelines: no folder: %s\n", err.localizedDescription.UTF8String ?: "?");
        return;
    }
    [dir setResourceValue:@YES forKey:NSURLIsExcludedFromBackupKey error:nil]; /* rebuilt by any boot: not worth a backup */
    char build[64] = "unknown";
    size_t len = sizeof build;
    sysctlbyname("kern.osversion", build, &len, NULL, 0);
    NSString *gpu = [[device.name componentsSeparatedByCharactersInSet:NSCharacterSet.alphanumericCharacterSet.invertedSet]
        componentsJoinedByString:@"-"];
    archive_dir = dir;
    archive_prefix = [NSString stringWithFormat:@"pipelines-%s-%@-", build, gpu];
    NSMutableArray<id<MTLBinaryArchive>> *loaded = [NSMutableArray new];
    archive_by_file = [NSMutableDictionary new];
    archive_index = [NSMutableDictionary new];
    unsigned long long bytes = 0;
    unsigned unreadable = 0;
    NSString *index_name = [archive_prefix stringByAppendingString:@"index.plist"];
    NSArray<NSURL *> *files = [[fm contentsOfDirectoryAtURL:dir includingPropertiesForKeys:nil options:0 error:nil]
        sortedArrayUsingComparator:^NSComparisonResult(NSURL *a, NSURL *b) { return [a.lastPathComponent compare:b.lastPathComponent options:NSNumericSearch]; }];
    for (NSURL *u in files) {
        NSString *name = u.lastPathComponent;
        if ([name isEqualToString:index_name]) {
            if (opt && !strcmp(opt, "reset")) {
                [fm removeItemAtURL:u error:nil];
            } else {
                id plist = [NSDictionary dictionaryWithContentsOfURL:u];
                if ([plist isKindOfClass:[NSDictionary class]]) archive_index = [plist mutableCopy];
            }
            continue;
        }
        int n = 0;
        BOOL ours = [name hasPrefix:archive_prefix] && [name hasSuffix:@".bin"] &&
                    sscanf(name.UTF8String + archive_prefix.length, "%d.bin", &n) == 1 && !(opt && !strcmp(opt, "reset"));
        if (!ours) { /* another build, an unfinished save, or a reset */
            [fm removeItemAtURL:u error:nil];
            continue;
        }
        MTLBinaryArchiveDescriptor *d = [MTLBinaryArchiveDescriptor new];
        d.url = u;
        err = nil;
        id<MTLBinaryArchive> a = [device newBinaryArchiveWithDescriptor:d error:&err];
        if (!a) {
            fprintf(stderr, "hengevm: pvg-metal: saved pipelines: %s unreadable, removed: %s\n", name.UTF8String, err.localizedDescription.UTF8String ?: "?");
            [fm removeItemAtURL:u error:nil];
            unreadable++;
            continue;
        }
        [loaded addObject:a];
        archive_by_file[@(n)] = a;
        bytes += [[fm attributesOfItemAtPath:u.path error:nil] fileSize];
        if (n >= archive_next) archive_next = n + 1;
    }
    archive = [self emptyArchive];
    if (!archive) return;
    archives = loaded;
    archive_bytes = bytes;
    archive_full = loaded.count >= HV_PVG_ARCHIVE_MAX_FILES || bytes > archive_cap();
    if (archive_index_on) {
        NSMutableArray<NSString *> *drop = [NSMutableArray new];
        for (NSString *k in archive_index) {
            NSNumber *fn = archive_index[k];
            if (![fn isKindOfClass:[NSNumber class]] || !archive_by_file[fn]) [drop addObject:k];
        }
        [archive_index removeObjectsForKeys:drop];
    } else {
        archive_index = nil;
    }
    fprintf(stderr, "hengevm: pvg-metal: saved pipelines: %lu files, %.1f MB, %lu index entries%s%s\n", (unsigned long)loaded.count, bytes / 1048576.0,
            (unsigned long)archive_index.count, unreadable ? " (some unreadable, removed)" : "", archive_full ? " (full: nothing more is added)" : "");
}

- (id)newState:(uint32_t)tag descriptor:(id)descriptor options:(MTLPipelineOption)options error:(NSError **)err {
    if (tag == 0xe) return [device newRenderPipelineStateWithDescriptor:descriptor options:options reflection:nil error:err];
    if (tag == 0x33) return [device newRenderPipelineStateWithTileDescriptor:descriptor options:options reflection:nil error:err];
    return [device newComputePipelineStateWithDescriptor:descriptor options:options reflection:nil error:err];
}

- (void)dispatchCompileBlock:(dispatch_block_t)block {
    if (compile_workers.count) {
        unsigned n = (unsigned)compile_workers.count;
        unsigned i = atomic_fetch_add(&compile_next, 1) % n;
        dispatch_async(compile_workers[i], block);
    } else if (compile) {
        dispatch_async(compile, block);
    } else {
        block();
    }
}

- (void)bindPipelineEntry:(HvPipelineCacheEntry *)entry toObject:(HvObject *)o {
    o->object = entry->state;
    o->pipeline_descriptor = entry->descriptor;
    if (entry->tag == 0x33) o->tile_descriptor = entry->descriptor;
    else if (entry->tag == 0xb) o->compute_descriptor = entry->descriptor;
    int prev = atomic_exchange(&o->pipeline_state, 2);
    if (prev == 1 && o->pipeline_gate) dispatch_semaphore_signal(o->pipeline_gate);
}

static inline void hv_pipe_lru_unlink(HvReplay *r, HvPipelineCacheEntry *e) {
    if (e->lru_prev) e->lru_prev->lru_next = e->lru_next;
    else if (r->pipeline_lru_head == e) r->pipeline_lru_head = e->lru_next;
    if (e->lru_next) e->lru_next->lru_prev = e->lru_prev;
    else if (r->pipeline_lru_tail == e) r->pipeline_lru_tail = e->lru_prev;
    e->lru_prev = nil;
    e->lru_next = nil;
}

static inline void hv_pipe_lru_push_tail(HvReplay *r, HvPipelineCacheEntry *e) {
    e->lru_prev = r->pipeline_lru_tail;
    e->lru_next = nil;
    if (r->pipeline_lru_tail) r->pipeline_lru_tail->lru_next = e;
    else r->pipeline_lru_head = e;
    r->pipeline_lru_tail = e;
}

/* Try a ready in-memory pipeline, or join an in-flight job with the same key.  Called before
   Metal's SPI deserializer when a prekey validated the function refs; also called after the
   descriptor was built so two callers racing on one new pipeline still share one compile. */
- (BOOL)joinOrHitPipelineForKey:(NSData *)key tag:(uint32_t)tag object:(HvObject *)o {
    if (!key || !pipe_cache_on || !pipeline_ready) return NO;
    os_unfair_lock_lock(&cache_lock);
    HvPipelineCacheEntry *entry = pipeline_ready[key];
    if (entry) {
        if (pipeline_lru_tail != entry) {
            hv_pipe_lru_unlink(self, entry);
            hv_pipe_lru_push_tail(self, entry);
        }
        os_unfair_lock_unlock(&cache_lock);
        atomic_fetch_add(&pipes_mem_hit, 1);
        [self bindPipelineEntry:entry toObject:o];
        return YES;
    }
    HvPipelineJob *job = pipeline_inflight[key];
    if (job) {
        o->pipeline_tag = tag;
        o->pipeline_gate = dispatch_semaphore_create(0);
        atomic_store(&o->pipeline_state, 1);
        HvPipelineWaiter *w = [HvPipelineWaiter new];
        w->object = o;
        w->gate = open_gate;
        if (w->gate) atomic_fetch_add(&w->gate->remaining, 1);
        if (completions) dispatch_group_enter(completions);
        [job->waiters addObject:w];
        atomic_fetch_add(&pipes_join, 1);
        os_unfair_lock_unlock(&cache_lock);
        return YES;
    }
    os_unfair_lock_unlock(&cache_lock);
    return NO;
}

- (void)finishPipelineJob:(HvPipelineJob *)job state:(id)state error:(NSError *)err {
    if (!state) {
        NSString *why = err.localizedDescription ?: @"?";
        if (job->tag == 0xb) [self complain:[NSString stringWithFormat:@"compute pipeline: %@", why]];
        else [self complain:[NSString stringWithFormat:@"pipeline %u: %@", job->tag, why]];
    } else if (stall_ms > 0 || getenv("HV_PVG_TRACE_FILE")) {
        if (job->tag == 0xe) {
            MTLRenderPipelineDescriptor *rp = job->template_descriptor;
            objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"%@ / %@ -> fmt %lu blend %d", rp.vertexFunction.name,
                                                       rp.fragmentFunction.name, (unsigned long)rp.colorAttachments[0].pixelFormat,
                                                       (int)rp.colorAttachments[0].blendingEnabled], OBJC_ASSOCIATION_RETAIN);
        } else if (job->tag == 0x33) {
            MTLTileRenderPipelineDescriptor *tp = job->template_descriptor;
            objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"tile %@", tp.tileFunction.name], OBJC_ASSOCIATION_RETAIN);
        } else if (job->tag == 0xb) {
            objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"compute %@", [(MTLComputePipelineDescriptor *)job->template_descriptor computeFunction].name],
                                     OBJC_ASSOCIATION_RETAIN);
        }
    }
    if (state && pipeline_ready) {
        HvPipelineCacheEntry *entry = [HvPipelineCacheEntry new];
        entry->state = state;
        entry->descriptor = job->template_descriptor;
        entry->tag = job->tag;
        entry->lru_key = job->key;
        os_unfair_lock_lock(&cache_lock);
        if (pipeline_inflight[job->key] == job) [pipeline_inflight removeObjectForKey:job->key];
        HvPipelineCacheEntry *prev = pipeline_ready[job->key];
        if (prev) hv_pipe_lru_unlink(self, prev);
        pipeline_ready[job->key] = entry;
        hv_pipe_lru_push_tail(self, entry);
        while (pipeline_ready.count > pipeline_cache_max && pipeline_lru_head) {
            HvPipelineCacheEntry *old = pipeline_lru_head;
            hv_pipe_lru_unlink(self, old);
            if (old->lru_key) [pipeline_ready removeObjectForKey:old->lru_key];
            else break;
        }
        os_unfair_lock_unlock(&cache_lock);
    } else if (pipeline_inflight) {
        os_unfair_lock_lock(&cache_lock);
        if (pipeline_inflight[job->key] == job) [pipeline_inflight removeObjectForKey:job->key];
        os_unfair_lock_unlock(&cache_lock);
    }
    for (HvPipelineWaiter *w in job->waiters) {
        HvObject *o = w->object;
        if (state) {
            o->object = state;
            o->pipeline_descriptor = job->template_descriptor;
            if (job->tag == 0x33) o->tile_descriptor = job->template_descriptor;
            else if (job->tag == 0xb) o->compute_descriptor = job->template_descriptor;
        }
        atomic_store(&o->pipeline_state, state ? 2 : 3);
        dispatch_semaphore_signal(o->pipeline_gate);
        if (w->gate) [self gateDone:w->gate];
        if (completions) dispatch_group_leave(completions);
    }
}

/* A render (0xe), tile (0x33) or compute (0xb) pipeline.  Saved archives (or, when the
   persistent index has a match, just the one archive that holds this key) are tried first;
   a miss compiles directly and adds the descriptor to the archive-state queue for persistence.
   A render pipeline with no fragment function (depth only, or rasterization off) is made but
   not saved: Metal refuses to add one ("expecting 'fragment' stage"). */
- (id)pipelineState:(uint32_t)tag descriptor:(id)descriptor key:(NSData *)key error:(NSError **)err {
    double t0 = now_seconds();
    NSArray<id<MTLBinaryArchive>> *saved = nil;
    NSNumber *indexedFile = nil;
    id<MTLBinaryArchive> indexedArchive = nil;
    os_unfair_lock_lock(&archive_lock);
    if (archives.count) saved = archives;
    if (archive_index_on && key && archive_index) {
        indexedFile = archive_index[hv_key_hex(key)];
        if (indexedFile) indexedArchive = archive_by_file[indexedFile];
    }
    os_unfair_lock_unlock(&archive_lock);
    BOOL usedIndex = indexedArchive != nil;
    if (saved.count) {
        NSArray *tryArchives = usedIndex ? @[indexedArchive] : saved;
        [descriptor setBinaryArchives:tryArchives];
        id state = [self newState:tag descriptor:descriptor options:MTLPipelineOptionFailOnBinaryArchiveMiss error:nil];
        if (!state && usedIndex && saved.count > 1) {
            [descriptor setBinaryArchives:saved];
            state = [self newState:tag descriptor:descriptor options:MTLPipelineOptionFailOnBinaryArchiveMiss error:nil];
            tryArchives = saved;
            usedIndex = NO;
        }
        if (state) {
            double dt = (now_seconds() - t0) * 1e3;
            atomic_fetch_add(&pipes_hit, 1);
            atomic_fetch_add(&hit_us, (uint64_t)(dt * 1000.0));
            if (stall_ms > 0 && dt >= stall_ms)
                pvg_stall_log("pvg-pipeline %.1f ms tag=%#x archive-hit archives=%lu indexed=%d",
                              dt, tag, (unsigned long)tryArchives.count, usedIndex ? 1 : 0);
            if (!usedIndex && key && archive_index_on && archive_index && saved.count > 1)
                [self backfillArchiveIndexForKey:key tag:tag descriptor:descriptor];
            return state;
        }
    }
    id state = [self newState:tag descriptor:descriptor options:MTLPipelineOptionNone error:err];
    if (state) {
        double dt = (now_seconds() - t0) * 1e3;
        uint64_t compiled = atomic_fetch_add(&pipes_compiled, 1) + 1;
        atomic_fetch_add(&compile_us, (uint64_t)(dt * 1000.0));
        if (stall_ms > 0 && dt >= stall_ms) {
            if (tag == 0xe) {
                MTLRenderPipelineDescriptor *rp = descriptor;
                pvg_stall_log("pvg-pipeline %.1f ms tag=%#x compiled unsaved=%llu archives=%lu v=%s f=%s",
                              dt, tag, (unsigned long long)atomic_load(&pipes_unsaved), (unsigned long)saved.count,
                              rp.vertexFunction.name.UTF8String ?: "?", rp.fragmentFunction.name.UTF8String ?: "(none)");
            } else if (tag == 0x33) {
                MTLTileRenderPipelineDescriptor *tp = descriptor;
                pvg_stall_log("pvg-pipeline %.1f ms tag=%#x compiled unsaved=%llu archives=%lu tile=%s",
                              dt, tag, (unsigned long long)atomic_load(&pipes_unsaved), (unsigned long)saved.count,
                              tp.tileFunction.name.UTF8String ?: "?");
            } else {
                MTLComputePipelineDescriptor *cp = descriptor;
                pvg_stall_log("pvg-pipeline %.1f ms tag=%#x compiled unsaved=%llu archives=%lu compute=%s",
                              dt, tag, (unsigned long long)atomic_load(&pipes_unsaved), (unsigned long)saved.count,
                              cp.computeFunction.name.UTF8String ?: "?");
            }
        }
        if (compiled == 1 || compiled % 100 == 0) {
            uint64_t hit = atomic_load(&pipes_hit);
            fprintf(stderr, "hengevm: pvg-metal: pipelines: %llu compiled (%.0f ms each), %llu from the saved archives (%.1f ms each), %llu not saveable\n",
                    (unsigned long long)compiled,
                    (double)atomic_load(&compile_us) / 1000.0 / (double)compiled,
                    (unsigned long long)hit,
                    hit ? (double)atomic_load(&hit_us) / 1000.0 / (double)hit : 0.0,
                    (unsigned long long)atomic_load(&pipes_unsaveable));
        }
        if (archive) {
            /* The descriptor may be the caller's retained one; add on the serial archive queue so
               it never delays a compile worker or races another add/save. */
            id addDesc = descriptor;
            HvReplay *keep = self;
            dispatch_async(compile, ^{ @autoreleasepool {
                if (!keep->archive || keep->archive_full) return;
                if (tag == 0xe && ![(MTLRenderPipelineDescriptor *)addDesc fragmentFunction]) {
                    atomic_fetch_add(&keep->pipes_unsaveable, 1);
                    return;
                }
                NSError *e = nil;
                BOOL added = tag == 0xe    ? [keep->archive addRenderPipelineFunctionsWithDescriptor:addDesc error:&e]
                             : tag == 0x33 ? [keep->archive addTileRenderPipelineFunctionsWithDescriptor:addDesc error:&e]
                                           : [keep->archive addComputePipelineFunctionsWithDescriptor:addDesc error:&e];
                if (added) {
                    keep->archive_dirty = YES;
                    atomic_fetch_add(&keep->pipes_unsaved, 1);
                    NSString *kh = (key && archive_index_on && keep->archive_index) ? hv_key_hex(key) : nil;
                    if (kh) {
                        os_unfair_lock_lock(&keep->archive_lock);
                        keep->archive_index[kh] = @(keep->archive_next);
                        os_unfair_lock_unlock(&keep->archive_lock);
                    }
                    [keep scheduleArchiveSave];
                } else {
                    atomic_fetch_add(&keep->pipes_unsaveable, 1);
                    [keep complain:[NSString stringWithFormat:@"saved pipelines: pipeline %u not added: %@", tag, e.localizedDescription]];
                }
            } });
        }
    }
    return state;
}

/* A pipeline found by trying every saved archive (its key was not in the persistent
   index, e.g. the archives predate the index): find the one archive that holds it in the
   background and record it, so a later boot can look there first. One at a time. */
- (void)backfillArchiveIndexForKey:(NSData *)key tag:(uint32_t)tag descriptor:(id)descriptor {
    if (!key || !archive_index_on || !archive_index || !archive_dir || !archive_prefix) return;
    if (![descriptor conformsToProtocol:@protocol(NSCopying)]) return;
    id desc = [descriptor copy];
    if (!desc) return;
    NSArray<NSNumber *> *files = nil;
    os_unfair_lock_lock(&archive_lock);
    if (archive_by_file.count > 1) files = [archive_by_file.allKeys sortedArrayUsingSelector:@selector(compare:)];
    os_unfair_lock_unlock(&archive_lock);
    if (!files) return;
    if (atomic_exchange(&archive_backfill_busy, 1)) return;
    NSString *kh = hv_key_hex(key);
    HvReplay *__weak weak = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
        HvReplay *r = weak;
        if (!r || atomic_load(&r->stopping)) return;
        for (NSNumber *fn in files.reverseObjectEnumerator) {
            id<MTLBinaryArchive> a = nil;
            os_unfair_lock_lock(&r->archive_lock);
            a = r->archive_by_file[fn];
            os_unfair_lock_unlock(&r->archive_lock);
            if (!a) continue;
            [desc setBinaryArchives:@[a]];
            if ([r newState:tag descriptor:desc options:MTLPipelineOptionFailOnBinaryArchiveMiss error:nil]) {
                NSDictionary *snap = nil;
                NSURL *dir = nil;
                NSString *prefix = nil;
                os_unfair_lock_lock(&r->archive_lock);
                if (r->archive_index && !r->archive_index[kh]) r->archive_index[kh] = fn;
                snap = [r->archive_index copy];
                dir = r->archive_dir, prefix = r->archive_prefix;
                os_unfair_lock_unlock(&r->archive_lock);
                if (snap && dir && prefix && r->archive_io) {
                    dispatch_async(r->archive_io, ^{ @autoreleasepool {
                        NSData *data = [NSPropertyListSerialization dataWithPropertyList:snap format:NSPropertyListBinaryFormat_v1_0 options:0 error:nil];
                        NSURL *url = [dir URLByAppendingPathComponent:[prefix stringByAppendingString:@"index.plist"]];
                        if (data) [data writeToURL:url atomically:YES];
                    } });
                }
                break;
            }
        }
        atomic_store(&r->archive_backfill_busy, 0);
    } });
}

- (id)pipelineState:(uint32_t)tag descriptor:(id)descriptor error:(NSError **)err {
    return [self pipelineState:tag descriptor:descriptor key:nil error:err];
}

/* Start a render, tile or compute pipeline on a compile worker.  The worker only made the
   descriptor (which reads the task's object list, so it has to stay on the worker); archive
   lookup and the Metal compile take hundreds of milliseconds on a miss and must not hold up
   other channels' submits.  With a key the job is single-flight and a ready state is reused
   in-process; the key-less overload is the old serial path (tests and diagnostics). */
- (void)startPipeline:(HvObject *)o tag:(uint32_t)tag descriptor:(id)descriptor key:(NSData *)key {
    if (key && pipe_cache_on && pipeline_ready) {
        if ([self joinOrHitPipelineForKey:key tag:tag object:o]) return;
        id template = [descriptor copy]; /* keep render (0xe) isolated from async archive add */
        HvPipelineJob *job = [HvPipelineJob new];
        job->key = key;
        job->tag = tag;
        job->descriptor = descriptor;
        job->template_descriptor = template;
        job->waiters = [NSMutableArray new];
        HvPipelineWaiter *w = [HvPipelineWaiter new];
        w->object = o;
        w->gate = open_gate;
        if (w->gate) atomic_fetch_add(&w->gate->remaining, 1);
        o->pipeline_tag = tag;
        o->pipeline_gate = dispatch_semaphore_create(0);
        atomic_store(&o->pipeline_state, 1);
        [job->waiters addObject:w];
        if (completions) dispatch_group_enter(completions);
        os_unfair_lock_lock(&cache_lock);
        HvPipelineCacheEntry *raced = pipeline_ready[key];
        HvPipelineJob *existing = pipeline_inflight[key];
        if (raced) {
            os_unfair_lock_unlock(&cache_lock);
            if (w->gate) [self gateDone:w->gate];
            if (completions) dispatch_group_leave(completions);
            atomic_fetch_add(&pipes_mem_hit, 1);
            [self bindPipelineEntry:raced toObject:o];
            return;
        }
        if (existing) {
            [existing->waiters addObject:w];
            atomic_fetch_add(&pipes_join, 1);
            os_unfair_lock_unlock(&cache_lock);
            return;
        }
        pipeline_inflight[key] = job;
        atomic_fetch_add(&pipelines_queued, 1);
        os_unfair_lock_unlock(&cache_lock);
        double queuedAt = stall_ms > 0 ? now_seconds() : 0;
        [self dispatchCompileBlock:^{ @autoreleasepool {
            if (queuedAt) {
                double qw = (now_seconds() - queuedAt) * 1e3;
                if (qw >= self->stall_ms)
                    pvg_stall_log("pvg-pipeline-queue %.1f ms tag=%#x", qw, tag);
            }
            NSError *err = nil;
            id state = [self pipelineState:tag descriptor:descriptor key:key error:&err];
            [self finishPipelineJob:job state:state error:err];
        } }];
        return;
    }
    /* Legacy serial path: no cache key (direct tests, or HV_PVG_PIPE_CACHE=0). */
    o->pipeline_descriptor = descriptor;
    o->pipeline_tag = tag;
    o->pipeline_gate = dispatch_semaphore_create(0);
    atomic_store(&o->pipeline_state, 1);
    HvStampGate *gate = open_gate;
    if (gate) atomic_fetch_add(&gate->remaining, 1);
    atomic_fetch_add(&pipelines_queued, 1);
    if (completions) dispatch_group_enter(completions);
    double queuedAt = stall_ms > 0 ? now_seconds() : 0;
    [self dispatchCompileBlock:^{ @autoreleasepool {
        if (queuedAt) {
            double qw = (now_seconds() - queuedAt) * 1e3;
            if (qw >= self->stall_ms)
                pvg_stall_log("pvg-pipeline-queue %.1f ms tag=%#x", qw, tag);
        }
        NSError *err = nil;
        id state = [self pipelineState:tag descriptor:descriptor error:&err];
        if (state) {
            if (tag == 0xe) {
                if (stall_ms > 0 || getenv("HV_PVG_TRACE_FILE")) {
                    MTLRenderPipelineDescriptor *rp = descriptor;
                    objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"%@ / %@ -> fmt %lu blend %d", rp.vertexFunction.name,
                                                               rp.fragmentFunction.name, (unsigned long)rp.colorAttachments[0].pixelFormat,
                                                               (int)rp.colorAttachments[0].blendingEnabled], OBJC_ASSOCIATION_RETAIN);
                }
            } else if (tag == 0x33) {
                o->tile_descriptor = descriptor;
                if (stall_ms > 0 || getenv("HV_PVG_TRACE_FILE")) {
                    MTLTileRenderPipelineDescriptor *tp = descriptor;
                    objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"tile %@", tp.tileFunction.name], OBJC_ASSOCIATION_RETAIN);
                }
            } else {
                o->compute_descriptor = descriptor;
                objc_setAssociatedObject(state, "hvname", [NSString stringWithFormat:@"compute %@", [(MTLComputePipelineDescriptor *)descriptor computeFunction].name],
                                         OBJC_ASSOCIATION_RETAIN);
            }
            o->object = state;
        } else if (tag == 0xb) {
            [self complain:[NSString stringWithFormat:@"compute pipeline: %@", err.localizedDescription]];
        } else {
            [self complain:[NSString stringWithFormat:@"pipeline %u: %@", tag, err.localizedDescription]];
        }
        atomic_store(&o->pipeline_state, state ? 2 : 3);
        dispatch_semaphore_signal(o->pipeline_gate);
        if (gate) [self gateDone:gate];
        if (self->completions) dispatch_group_leave(self->completions);
    } }];
}

- (void)startPipeline:(HvObject *)o tag:(uint32_t)tag descriptor:(id)descriptor {
    [self startPipeline:o tag:tag descriptor:descriptor key:nil];
}

- (void)waitForPipeline:(HvObject *)o {
    if (atomic_load(&o->pipeline_state) != 1) return;
    double t0 = stall_ms > 0 ? now_seconds() : 0;
    dispatch_semaphore_wait(o->pipeline_gate, DISPATCH_TIME_FOREVER);
    if (stall_ms > 0) {
        double dt = (now_seconds() - t0) * 1e3;
        if (dt >= stall_ms) pvg_stall_log("pvg-pipeline-wait %.1f ms tag=%#x", dt, o->pipeline_tag);
    }
}

/* Written once compiling has been quiet for a few seconds (a boot or an app launch compiles in bursts), or after 400
   new ones in a long burst, and when the Mac stops or is suspended. Called on the compile queue (all archive state
   lives there now); runtime saves swap in a fresh archive immediately (< 0.1 ms) and serialize on archive_io so GPU
   replay never stalls for 200-300 ms. */
- (void)scheduleArchiveSave {
    uint64_t unsaved = atomic_load(&pipes_unsaved);
    if (unsaved >= 400) {
        [self saveArchiveSync:NO];
        return;
    }
    uint32_t seq = ++archive_save_seq;
    int64_t delay_s = unsaved >= 32 ? 8 : 30;
    HvReplay *__weak weak = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delay_s * (int64_t)NSEC_PER_SEC), compile, ^{
        HvReplay *r = weak;
        if (r && r->archive_save_seq == seq && !atomic_load(&r->stopping)) [r saveArchiveSync:NO];
    });
}

/* The archive being filled goes to a new file of its own, then joins the saved ones and an empty one takes its place. */
- (void)saveArchiveSync:(BOOL)sync {
    if (!archive || !archive_dirty) {
        if (sync && archive_io) dispatch_sync(archive_io, ^{}); /* drain any in-flight async save */
        return;
    }
    id<MTLBinaryArchive> next = [self emptyArchive];
    if (!next) {
        if (sync && archive_io) dispatch_sync(archive_io, ^{});
        return; /* keeps filling the same one, and a later save writes it again in full under a new number */
    }
    id<MTLBinaryArchive> pending = archive;
    archive = next;
    archive_dirty = NO;
    int file_no = archive_next++;
    uint64_t added = atomic_exchange(&pipes_unsaved, 0);
    NSURL *to = [archive_dir URLByAppendingPathComponent:[NSString stringWithFormat:@"%@%d.bin", archive_prefix, file_no]];
    NSURL *tmp = [to URLByAppendingPathExtension:@"new"];
    NSURL *index_url = [archive_dir URLByAppendingPathComponent:[archive_prefix stringByAppendingString:@"index.plist"]];
    NSDictionary *index_snapshot = nil;
    if (archive_index_on && archive_index) {
        os_unfair_lock_lock(&archive_lock);
        index_snapshot = [archive_index copy];
        os_unfair_lock_unlock(&archive_lock);
    }
    double t0 = now_seconds();

    __block BOOL ok = NO;
    __block unsigned long long bytes = 0;
    __block NSString *errMsg = nil;
    void (^writeBlock)(void) = ^{
        NSFileManager *fm = NSFileManager.defaultManager;
        [fm removeItemAtURL:tmp error:nil];
        NSError *err = nil;
        if (![pending serializeToURL:tmp error:&err] || rename(tmp.fileSystemRepresentation, to.fileSystemRepresentation) != 0) {
            errMsg = err ? err.localizedDescription : @(strerror(errno));
            [fm removeItemAtURL:tmp error:nil];
            return;
        }
        bytes = [[fm attributesOfItemAtPath:to.path error:nil] fileSize];
        if (index_snapshot) {
            NSError *ie = nil;
            NSData *data = [NSPropertyListSerialization dataWithPropertyList:index_snapshot format:NSPropertyListBinaryFormat_v1_0 options:0 error:&ie];
            if (data) [data writeToURL:index_url atomically:YES];
        }
        ok = YES;
    };

    void (^finishOnWorker)(HvReplay *) = ^(HvReplay *r) {
        if (!ok) {
            [r complain:[NSString stringWithFormat:@"saved pipelines: not written: %@", errMsg ?: @"?"]];
            os_unfair_lock_lock(&r->archive_lock);
            r->archives = [r->archives arrayByAddingObject:pending];
            os_unfair_lock_unlock(&r->archive_lock);
            return;
        }
        os_unfair_lock_lock(&r->archive_lock);
        r->archive_bytes += bytes;
        r->archives = [r->archives arrayByAddingObject:pending];
        if (r->archive_by_file) r->archive_by_file[@(file_no)] = pending;
        NSUInteger nfiles = r->archives.count;
        unsigned long long total_bytes = r->archive_bytes;
        if (r->archives.count >= HV_PVG_ARCHIVE_MAX_FILES || r->archive_bytes > archive_cap()) r->archive_full = YES;
        BOOL full = r->archive_full;
        os_unfair_lock_unlock(&r->archive_lock);
        fprintf(stderr, "hengevm: pvg-metal: saved pipelines: %llu added in file %d (%.1f MB, %.1f MB in %lu files) in %.0f ms%s; this session %llu from the "
                        "archives (%.1f ms each), %llu compiled (%.0f ms each), %llu not saveable\n",
                added, file_no, bytes / 1048576.0, total_bytes / 1048576.0, (unsigned long)nfiles,
                (now_seconds() - t0) * 1e3, full ? " (now full)" : "",
                (unsigned long long)atomic_load(&r->pipes_hit),
                atomic_load(&r->pipes_hit) ? (double)atomic_load(&r->hit_us) / 1000.0 / (double)atomic_load(&r->pipes_hit) : 0.0,
                (unsigned long long)atomic_load(&r->pipes_compiled),
                atomic_load(&r->pipes_compiled) ? (double)atomic_load(&r->compile_us) / 1000.0 / (double)atomic_load(&r->pipes_compiled) : 0.0,
                (unsigned long long)atomic_load(&r->pipes_unsaveable));
    };

    if (sync || !archive_io) {
        if (archive_io) dispatch_sync(archive_io, writeBlock);
        else writeBlock();
        finishOnWorker(self);
    } else {
        HvReplay *__weak weak = self;
        dispatch_async(archive_io, ^{
            writeBlock();
            dispatch_async(compile, ^{
                HvReplay *r = weak;
                if (r && !atomic_load(&r->stopping)) finishOnWorker(r);
            });
        });
    }
}

- (BOOL)prekeyMatches:(HvPipelinePrekey *)pk task:(uint32_t)task {
    if (!pk || pk->refs.count != pk->tokens.count) return NO;
    for (NSUInteger i = 0; i < pk->refs.count; i++) {
        uint32_t ref = pk->refs[i].unsignedIntValue;
        id expected = pk->tokens[i];
        if (!ref) {
            if (![expected isKindOfClass:[NSNull class]]) return NO;
            continue;
        }
        HvObject *fo = [self object:ref task:task];
        if (!fo || !fo->object || (fo->entry[0] & 0xff) != OBJ_FUNCTION) return NO;
        NSData *now = hv_function_token(fo->object);
        if (!now || ![now isEqualToData:expected]) return NO;
    }
    return YES;
}

- (void)rememberPrekey:(HvPipelinePrekey *)pk digest:(NSData *)digest {
    if (!digest || !pk || !pipeline_prekeys) return;
    os_unfair_lock_lock(&cache_lock);
    if (pipeline_prekeys.count >= pipeline_prekey_max) [pipeline_prekeys removeAllObjects];
    pipeline_prekeys[digest] = pk;
    os_unfair_lock_unlock(&cache_lock);
}

- (id)makeSerialized:(uint64_t)at length:(uint32_t)size task:(uint32_t)task object:(HvObject *)o {
    NSMutableData *all = [NSMutableData dataWithLength:size];
    if (hv_pvg_lite_task_read(lite, task, at, all.mutableBytes, size)) return nil;
    const uint32_t *w = all.bytes;
    uint32_t tag = w[0];
    if ((tag == 0xe || tag == 0x33 || tag == 0xb) && (size < 16 || w[3] > size - 16)) { /* Apple's host checks this too */
        [self complain:[NSString stringWithFormat:@"pipeline %u: %u bytes of data in a %u-byte record", tag, size >= 16 ? w[3] : 0, size]];
        return nil;
    }
    BOOL pipeline_tag = tag == 0xe || tag == 0x33 || tag == 0xb;
    const uint8_t *payload = pipeline_tag ? (const uint8_t *)all.bytes + 16 : NULL;
    uint32_t payload_len = pipeline_tag ? w[3] : 0;
    NSData *payload_digest = (pipeline_tag && (pipe_cache_on || pipe_prekey_on)) ? hv_pipeline_payload_digest(tag, payload, payload_len) : nil;
    NSData *pipeline_key = nil;
    if (pipe_cache_on && pipe_prekey_on && payload_digest && pipeline_prekeys) {
        HvPipelinePrekey *pk = nil;
        os_unfair_lock_lock(&cache_lock);
        pk = pipeline_prekeys[payload_digest];
        os_unfair_lock_unlock(&cache_lock);
        if (pk && [self prekeyMatches:pk task:task]) {
            if ([self joinOrHitPipelineForKey:pk->key tag:tag object:o]) {
                atomic_fetch_add(&pipes_prekey_hit, 1);
                return nil; /* ready state bound, or joined an in-flight job */
            }
            pipeline_key = pk->key; /* cache entry was evicted, but the key is still valid */
        } else if (pk) {
            os_unfair_lock_lock(&cache_lock);
            if (pipeline_prekeys[payload_digest] == pk) [pipeline_prekeys removeObjectForKey:payload_digest];
            os_unfair_lock_unlock(&cache_lock);
        }
    }
    if (tag == 0xe || tag == 0x33) { /* render or tile pipeline: {tag, size, ref, length, data} */
        NSArray *refs = nil, *tokens = nil;
        id descriptor = [self pipelineDescriptor:tag data:all task:task refs:&refs tokens:&tokens];
        if (!descriptor) return nil;
        if (tag == 0xe && getenv("HV_SHADER_DUMP") && atoi(getenv("HV_SHADER_DUMP"))) { /* m4 fork: blend state as this iOS read it */
            MTLRenderPipelineDescriptor *rp = descriptor;
            for (int i = 0; i < 4; i++) {
                MTLRenderPipelineColorAttachmentDescriptor *c = rp.colorAttachments[i];
                if (c.pixelFormat == MTLPixelFormatInvalid) continue;
                fprintf(stderr, "hvpipe: %s c%d fmt %lu blend %d rgb %lu*src %lu %lu*dst alpha %lu*src %lu %lu*dst mask %lx\n",
                        rp.fragmentFunction.name.UTF8String ?: "?", i, (unsigned long)c.pixelFormat, (int)c.blendingEnabled,
                        (unsigned long)c.sourceRGBBlendFactor, (unsigned long)c.rgbBlendOperation, (unsigned long)c.destinationRGBBlendFactor,
                        (unsigned long)c.sourceAlphaBlendFactor, (unsigned long)c.alphaBlendOperation, (unsigned long)c.destinationAlphaBlendFactor,
                        (unsigned long)c.writeMask);
            }
        }
        if (pipe_cache_on) {
            atomic_fetch_add(&pipes_desc_builds, 1);
            if (!pipeline_key) pipeline_key = hv_pipeline_key_digest(tag, payload, payload_len, tokens);
            if (pipe_prekey_on && payload_digest) {
                HvPipelinePrekey *pk = [HvPipelinePrekey new];
                pk->key = pipeline_key;
                pk->refs = refs;
                pk->tokens = tokens;
                [self rememberPrekey:pk digest:payload_digest];
            }
            if ([self joinOrHitPipelineForKey:pipeline_key tag:tag object:o]) return nil;
            [self startPipeline:o tag:tag descriptor:descriptor key:pipeline_key];
        } else {
            [self startPipeline:o tag:tag descriptor:descriptor];
        }
        return nil; /* the compile queue fills o->object; object: waits for it */
    }
    if (tag == 0xb) { /* compute pipeline: {tag, size, ref, length, data} */
        NSArray *refs = nil, *tokens = nil;
        id descriptor = [self pipelineDescriptor:tag data:all task:task refs:&refs tokens:&tokens];
        if (!descriptor) return nil;
        if (pipe_cache_on) {
            atomic_fetch_add(&pipes_desc_builds, 1);
            if (!pipeline_key) pipeline_key = hv_pipeline_key_digest(tag, payload, payload_len, tokens);
            if (pipe_prekey_on && payload_digest) {
                HvPipelinePrekey *pk = [HvPipelinePrekey new];
                pk->key = pipeline_key;
                pk->refs = refs;
                pk->tokens = tokens;
                [self rememberPrekey:pk digest:payload_digest];
            }
            if ([self joinOrHitPipelineForKey:pipeline_key tag:tag object:o]) return nil;
            [self startPipeline:o tag:tag descriptor:descriptor key:pipeline_key];
        } else {
            [self startPipeline:o tag:tag descriptor:descriptor];
        }
        return nil;
    }
    if (tag == 3) { /* sampler: {tag, size, ref, bits, lod min, lod max, ...} */
        uint64_t bits;
        memcpy(&bits, w + 3, 8);
        MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
        d.minFilter = (MTLSamplerMinMagFilter)(bits & 3);
        d.magFilter = (MTLSamplerMinMagFilter)((bits >> 2) & 3);
        d.lodAverage = (bits >> 4) & 1;
        d.compareFunction = (MTLCompareFunction)((bits >> 5) & 7);
        d.sAddressMode = (MTLSamplerAddressMode)((bits >> 8) & 15);
        d.tAddressMode = (MTLSamplerAddressMode)((bits >> 12) & 15);
        d.rAddressMode = (MTLSamplerAddressMode)((bits >> 16) & 15);
        d.borderColor = (MTLSamplerBorderColor)((bits >> 20) & 15);
        d.mipFilter = (MTLSamplerMipFilter)((bits >> 24) & 3);
        NSUInteger aniso = (bits >> 26) & 31;
        d.maxAnisotropy = aniso ? aniso : 1;
        d.normalizedCoordinates = (bits >> 31) & 1;
        d.supportArgumentBuffers = (bits >> 32) & 1;
        float lod[2];
        memcpy(lod, w + 5, 8);
        d.lodMinClamp = lod[0], d.lodMaxClamp = lod[1];
        id s = [device newSamplerStateWithDescriptor:d];
        if (!s) [self complain:@"sampler failed"];
        return s;
    }
    if (tag == 0xd) return [device newFence];
    if (tag == 4) { /* depth and stencil: {tag, size, ref, flags, front {ops, read, write}, back {...}} */
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        uint32_t f = w[3];
        d.depthCompareFunction = (MTLCompareFunction)(f & 7);
        d.depthWriteEnabled = (f >> 3) & 1;
        for (int side = 0; side < 2; side++) {
            if (!((f >> (4 + side)) & 1)) continue;
            const uint32_t *t = w + 4 + side * 3;
            MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
            sd.stencilCompareFunction = (MTLCompareFunction)(t[0] & 7);
            sd.stencilFailureOperation = (MTLStencilOperation)((t[0] >> 3) & 7);
            sd.depthFailureOperation = (MTLStencilOperation)((t[0] >> 6) & 7);
            sd.depthStencilPassOperation = (MTLStencilOperation)((t[0] >> 9) & 7);
            sd.readMask = t[1], sd.writeMask = t[2];
            if (side == 0) d.frontFaceStencil = sd;
            else d.backFaceStencil = sd;
        }
        return [device newDepthStencilStateWithDescriptor:d];
    }
    [self complain:[NSString stringWithFormat:@"serialized object tag %u", tag]];
    return nil;
}

/* A heap: {guest page, length, flags}. As on Apple's host its memory is the GPU's
   own, filled from the guest's pages when the guest says those changed. */
- (void)makeHeap:(HvObject *)o at:(uint64_t)at task:(uint32_t)task {
    struct __attribute__((packed)) { uint32_t vpage; uint64_t length; uint8_t flags; } h;
    if (hv_pvg_lite_task_read(lite, task, at, &h, sizeof h)) return;
    MTLHeapDescriptor *d = [MTLHeapDescriptor new];
    d.size = (NSUInteger)h.length;
    d.type = MTLHeapTypePlacement;
    d.storageMode = MTLStorageModePrivate;
    d.hazardTrackingMode = h.flags & 2 ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeDefault;
    id<MTLHeap> heap = [device newHeapWithDescriptor:d];
    if (!heap && d.hazardTrackingMode == MTLHazardTrackingModeTracked) { /* not every GPU tracks placement heaps */
        d.hazardTrackingMode = MTLHazardTrackingModeDefault;
        heap = [device newHeapWithDescriptor:d];
        [self complain:@"placement heaps here cannot be tracked"];
    }
    if (!heap) { [self complain:[NSString stringWithFormat:@"heap of %llu bytes failed", h.length]]; return; }
    o->object = heap;
    o->heap_whole = [heap newBufferWithLength:(NSUInteger)h.length options:MTLResourceStorageModePrivate offset:0];
    o->length = (h.length + 0x3fff) & ~0x3fffull;
    o->vpage = h.vpage;
    o->guest_backed = YES;
    heap_bytes += h.length;
    if (getenv("HV_PVG_HEAP_LOG")) fprintf(stderr, "hengevm: pvg-metal: heap %llu KB at page %u, flags %x, now %llu MB of heaps\n", h.length >> 10, h.vpage, h.flags, heap_bytes >> 20);
}

/* A buffer in a heap: {heap, offset, length}. */
- (void)makeHeapBuffer:(HvObject *)o at:(uint64_t)at task:(uint32_t)task {
    struct __attribute__((packed)) { uint32_t heap; uint64_t offset, length; } h;
    if (hv_pvg_lite_task_read(lite, task, at, &h, sizeof h)) return;
    HvObject *parent = [self object:h.heap task:task];
    id<MTLHeap> heap = parent ? parent->object : nil;
    o->parent = parent;
    o->object = [heap newBufferWithLength:(NSUInteger)h.length options:MTLResourceStorageModePrivate offset:(NSUInteger)h.offset];
    if (!o->object) {
        [self complain:[NSString stringWithFormat:@"heap buffer: %llu bytes at %llu of ref %u failed", h.length, h.offset, h.heap]];
        o->object = [device newBufferWithLength:(NSUInteger)h.length options:MTLResourceStorageModePrivate];
    }
}

- (void)makeBuffer:(HvObject *)o at:(uint64_t)at task:(uint32_t)task {
    struct __attribute__((packed)) { uint64_t length; uint32_t vpage; uint32_t flags; } h;
    if (hv_pvg_lite_task_read(lite, task, at, &h, sizeof h)) return;
    o->length = (h.length + 0x3fff) & ~0x3fffull;
    o->vpage = h.vpage;
    if (!map_pages(self, task, o)) return;
    o->plain_buffer = YES;
    o->object = buffer_over_mapping(self, o);
    if (!o->object) [self complain:@"buffer failed"];
}

- (void)makeTexture:(HvObject *)o at:(uint64_t)at size:(uint32_t)size task:(uint32_t)task {
    NSMutableData *all = [NSMutableData dataWithLength:size];
    if (hv_pvg_lite_task_read(lite, task, at, all.mutableBytes, size)) return;
    const uint8_t *d = all.bytes;
    /* {length, page}, a layout table, {tag, size, ref}, the description. */
    if (size < 12 + 0x18) { [self complain:@"texture entry too small"]; return; }
    memcpy(&o->length, d, 8);
    memcpy(&o->vpage, d + 8, 4);
    const uint8_t *layout = d + 12;
    o->tex_mips = *(const uint16_t *)layout & 0x3fff;
    o->tex_slices = *(const uint16_t *)(layout + 2);
    memcpy(&o->tex_base, layout + 4, 8);
    memcpy(&o->tex_stride, layout + 12, 8);
    o->tex_block_h = layout[0x15];
    uint32_t table = o->tex_mips * 36;
    if (12 + 0x18 + table + 12 > size) { [self complain:@"texture entry too small"]; return; }
    const uint8_t *rec = layout + 0x18 + table;
    uint32_t tag = *(const uint32_t *)rec;
    BOOL is_v2 = (tag == 0x34 || tag == 0x39);
    uint64_t desc_need = is_v2 ? 0x27ull : 0x18ull;
    if (12 + 0x18 + (uint64_t)table + 12 + desc_need > size) { [self complain:@"texture descriptor too small"]; return; }
    o->tex_layout = malloc(table);
    memcpy(o->tex_layout, layout + 0x18, table);
    MTLTextureDescriptor *t = is_v2 ? descriptor_v2(rec + 12) : descriptor_v1(rec + 12);
    t.storageMode = MTLStorageModePrivate;
    t.usage |= MTLTextureUsageShaderRead;
    o->object = [self newPooledTexture:t key:&o->pool_key];
    o->guest_backed = YES;
    if (!o->object) [self complain:[NSString stringWithFormat:@"texture format %lu %lux%lu failed", (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height]];
}

/* Dual-plane texture (type 12, e.g. Depth32Float_Stencil8): {length, page}, two {layout, mip table}
   blocks (depth then stencil), {tag, size, ref}, and the texture descriptor. Left GPU-private
   (guest_backed = NO) because the guest uses StorageModePrivate and page:toGuest: copies without
   MTLBlitOptionDepthFromDepthStencil / StencilFromDepthStencil. */
- (void)makeDualPlaneTexture:(HvObject *)o at:(uint64_t)at size:(uint32_t)size task:(uint32_t)task {
    if (size < 12 + 0x18 + 0x18 + 12 + 0x18) { [self complain:@"dual-plane texture entry too small"]; return; }
    NSMutableData *all = [NSMutableData dataWithLength:size];
    if (hv_pvg_lite_task_read(lite, task, at, all.mutableBytes, size)) return;
    const uint8_t *d = all.bytes;
    memcpy(&o->length, d, 8);
    memcpy(&o->vpage, d + 8, 4);
    uint16_t mips1 = 0, mips2 = 0;
    memcpy(&mips1, d + 12, 2);
    mips1 &= 0x3fff;
    uint64_t off2 = 12ull + 0x18ull + (uint64_t)mips1 * 36ull;
    if (!mips1 || off2 + 0x18ull > size) { [self complain:@"dual-plane texture layout 1 invalid"]; return; }
    memcpy(&mips2, d + off2, 2);
    mips2 &= 0x3fff;
    uint64_t rec_off = off2 + 0x18ull + (uint64_t)mips2 * 36ull;
    if (!mips2 || rec_off + 12ull > size) { [self complain:@"dual-plane texture layout 2 invalid"]; return; }
    const uint8_t *rec = d + rec_off;
    uint32_t tag = 0;
    memcpy(&tag, rec, 4);
    BOOL is_v2 = (tag == 0x34 || tag == 0x39);
    uint64_t desc_need = is_v2 ? 0x27ull : 0x18ull;
    if (rec_off + 12ull + desc_need > size) { [self complain:@"dual-plane texture descriptor too small"]; return; }
    MTLTextureDescriptor *t = is_v2 ? descriptor_v2(rec + 12) : descriptor_v1(rec + 12);
    t.storageMode = MTLStorageModePrivate;
    t.usage |= MTLTextureUsageShaderRead;
    o->object = [self newPooledTexture:t key:&o->pool_key];
    if (!o->object)
        [self complain:[NSString stringWithFormat:@"dual-plane texture format %lu %lux%lu mips %lu failed",
                        (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.mipmapLevelCount]];
}

/* A texture over a buffer: {tag 9, size, ref, buffer ref, offset, bytes per row, description}. */
- (void)makeLinearTexture:(HvObject *)o at:(uint64_t)at size:(uint32_t)size task:(uint32_t)task {
    struct __attribute__((packed)) { uint32_t tag, size, ref, buffer; uint64_t offset, row; uint8_t d[64]; } h;
    memset(&h, 0, sizeof h);
    if (hv_pvg_lite_task_read(lite, task, at, &h, MIN(size, (uint32_t)sizeof h))) return;
    if (h.tag == 0x34 || h.tag == 0x14 || h.tag == 1) { /* no guest memory at all: {tag, size, ref, description} */
        const uint8_t *desc = (const uint8_t *)&h.buffer;
        MTLTextureDescriptor *t = h.tag == 0x34 ? descriptor_v2(desc) : descriptor_v1(desc);
        t.storageMode = MTLStorageModePrivate;
        exec_tex_tag = h.tag;
        o->object = [self newPooledTexture:t key:&o->pool_key];
        exec_tex_tag = 0;
        if (!o->object) [self complain:[NSString stringWithFormat:@"texture format %lu %lux%lu samples %lu failed", (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.sampleCount]];
        return;
    }
    if (h.tag == 0x15 || h.tag == 0x38) { /* in a heap: {tag, size, ref, heap, description, offset after 0x24 or 0x2c} */
        const uint8_t *desc = (const uint8_t *)&h.offset;
        uint64_t offset;
        memcpy(&offset, desc + (h.tag == 0x38 ? 0x2c : 0x24), 8);
        HvObject *parent = [self object:h.buffer task:task];
        id<MTLHeap> heap = parent ? parent->object : nil;
        MTLTextureDescriptor *t = h.tag == 0x38 ? descriptor_v2(desc) : descriptor_v1(desc);
        t.resourceOptions = heap ? heap.resourceOptions : MTLResourceStorageModePrivate;
        o->parent = parent;
        o->object = [heap newTextureWithDescriptor:t offset:(NSUInteger)offset];
        if (stall_ms > 0 && exec_tex_len + 16 < sizeof exec_tex_info) {
            exec_tex_len += (size_t)snprintf(exec_tex_info + exec_tex_len, sizeof exec_tex_info - exec_tex_len,
                "%sheap:%#x:%lux%luf%lu", exec_tex_len ? "," : "", h.tag,
                (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat);
        }
        if (!o->object) {
            [self complain:[NSString stringWithFormat:@"heap texture format %lu %lux%lu at %llu of ref %u failed", (unsigned long)t.pixelFormat, (unsigned long)t.width, (unsigned long)t.height, offset, h.buffer]];
            t.storageMode = MTLStorageModePrivate;
            exec_tex_tag = h.tag;
            o->object = [self newPooledTexture:t key:&o->pool_key];
            exec_tex_tag = 0;
        }
        return;
    }
    if (h.tag == 7 || h.tag == 8 || h.tag == 0x1b) { /* a view: {tag, size, ref, parent, format u16, type u16, levels, slices, swizzle} */
        struct __attribute__((packed)) { uint16_t format, type; uint64_t levels[2], slices[2]; uint8_t swizzle[4]; } v;
        memcpy(&v, &h.offset, sizeof v);
        HvObject *parent = [self object:h.buffer task:task];
        id<MTLTexture> from = parent ? parent->object : nil;
        if (!from) { [self complain:[NSString stringWithFormat:@"view of nothing (tag %u, ref %u)", h.tag, h.buffer]]; return; }
        parent->has_views = YES; /* a view retains this texture: it cannot be pooled */
        o->parent = parent;
        o->surface = parent->surface;
        NSRange levels = NSMakeRange((NSUInteger)v.levels[0], (NSUInteger)v.levels[1]), slices = NSMakeRange((NSUInteger)v.slices[0], (NSUInteger)v.slices[1]);
        if (h.tag == 7) o->object = [from newTextureViewWithPixelFormat:(MTLPixelFormat)v.format];
        else if (h.tag == 8) o->object = [from newTextureViewWithPixelFormat:(MTLPixelFormat)v.format textureType:(MTLTextureType)v.type levels:levels slices:slices];
        else o->object = [from newTextureViewWithPixelFormat:(MTLPixelFormat)v.format textureType:(MTLTextureType)v.type levels:levels slices:slices
                                                     swizzle:safe_swizzle(v.swizzle, (const uint8_t *)&v, sizeof v, "view")];
        if (!o->object) [self complain:[NSString stringWithFormat:@"view tag %u of format %lu as %u failed", h.tag, (unsigned long)from.pixelFormat, v.format]];
        return;
    }
    if (h.tag != 9 && h.tag != 0x37) {
        uint32_t w[24] = {0};
        hv_pvg_lite_task_read(lite, task, at, w, sizeof w);
        NSMutableString *m = [NSMutableString stringWithFormat:@"serialized texture tag %u:", h.tag];
        for (int i = 0; i < 24; i++) [m appendFormat:@" %08x", w[i]];
        [self complain:m];
        return;
    }
    HvObject *b = [self object:h.buffer task:task];
    id<MTLBuffer> buffer = b ? b->object : nil;
    if (!buffer || ![buffer conformsToProtocol:@protocol(MTLBuffer)]) { [self complain:@"linear texture without a buffer"]; return; }
    MTLTextureDescriptor *t = h.tag == 0x37 ? descriptor_v2(h.d) : descriptor_v1(h.d);
    t.resourceOptions = buffer.resourceOptions;
    set_framebuffer_only(t, NO);
    t.usage |= MTLTextureUsageShaderRead;
    o->parent = b;
    o->follows = b, o->follows_generation = b->generation;
    if (linear_texture_fits(device, t, h.offset, h.row, buffer.length)) o->object = [buffer newTextureWithDescriptor:t offset:h.offset bytesPerRow:h.row];
    if (!o->object) [self complain:[NSString stringWithFormat:@"linear texture format %lu row %llu failed", (unsigned long)t.pixelFormat, h.row]];
}

/* A multi-plane surface as a real IOSurface, laid out as the guest laid it out.
   Planes are in the descriptor from +0x80, 0x80 apart: offset +8, size +0x18,
   width +0x20, height +0x28, row +0x30, bytes per element +0x38. */
/* compact: macOS 14's description, 0x40 bytes of header then 0x40 a plane: offset +0x0c, size +0x10, width and height
   << 8 at +0x14 and +0x18, row +0x1c, bytes per element +0x20 (x420 3840x2160: luma at 0x200, 8000-byte rows, 2 bytes;
   chroma at 0x1194400, 1920x1080, 4 bytes). The plane count is the u32 at +0x24. */
static IOSurfaceRef make_iosurface(HvObject *to, const uint8_t *desc, uint64_t alloc, BOOL compact) {
    uint32_t fourcc, planes = desc[0x3e];
    uint64_t width, height;
    memcpy(&fourcc, desc + 4, 4), memcpy(&width, desc + 0x20, 8), memcpy(&height, desc + 0x28, 8);
    if (compact) {
        uint32_t w32, h32;
        memcpy(&w32, desc + 0x14, 4), memcpy(&h32, desc + 0x18, 4), memcpy(&planes, desc + 0x24, 4);
        width = w32 >> 8, height = h32 >> 8;
    }
    NSMutableArray *info = [NSMutableArray new], *plain = [NSMutableArray new];
    uint64_t at = 0;
    for (uint32_t i = 0; i < planes && i < 4; i++) {
        const uint8_t *pl = desc + 0x80 + i * 0x80;
        uint64_t off, size, w, h, row;
        uint16_t bpe;
        if (compact) {
            const uint8_t *cp = desc + 0x40 + i * 0x40;
            uint32_t v[6], base;
            memcpy(v, cp + 0x0c, sizeof v); /* offset, size, width << 8, height << 8, row, bytes per element */
            off = v[0], size = v[1], w = v[2] >> 8, h = v[3] >> 8, row = v[4], bpe = (uint16_t)v[5];
            /* +0x08: where the plane's first visible pixel is. A video decoder's buffers carry extended pixels
               around the picture (Sonoma's 10-bit HEVC: 96 columns and 71 rows before it), and the guest's
               GPU reads the plane from there; from the allocation's start, every converted frame came out
               moved right and down with a green band at the top and left (the menu bar and left strip). */
            memcpy(&base, cp + 0x08, 4);
            if (base > off && base - off < size) size -= base - off, off = base;
        } else
        memcpy(&off, pl + 8, 8), memcpy(&size, pl + 0x18, 8), memcpy(&w, pl + 0x20, 8), memcpy(&h, pl + 0x28, 8), memcpy(&row, pl + 0x30, 8), memcpy(&bpe, pl + 0x38, 2);
        [info addObject:@{(__bridge id)kIOSurfacePlaneWidth: @(w), (__bridge id)kIOSurfacePlaneHeight: @(h), (__bridge id)kIOSurfacePlaneBytesPerRow: @(row),
                          (__bridge id)kIOSurfacePlaneOffset: @(off), (__bridge id)kIOSurfacePlaneSize: @(size), (__bridge id)kIOSurfacePlaneBytesPerElement: @(bpe),
                          (__bridge id)kIOSurfacePlaneElementWidth: @1, (__bridge id)kIOSurfacePlaneElementHeight: @1}];
        [plain addObject:@{(__bridge id)kIOSurfacePlaneWidth: @(w), (__bridge id)kIOSurfacePlaneHeight: @(h), (__bridge id)kIOSurfacePlaneBytesPerRow: @(row),
                           (__bridge id)kIOSurfacePlaneOffset: @(at), (__bridge id)kIOSurfacePlaneSize: @(row * h), (__bridge id)kIOSurfacePlaneBytesPerElement: @(bpe),
                           (__bridge id)kIOSurfacePlaneElementWidth: @1, (__bridge id)kIOSurfacePlaneElementHeight: @1}];
        to->plane_from[i] = off, to->plane_row[i] = row, to->plane_h[i] = h;
        at += row * h;
    }
    NSDictionary *props = @{(__bridge id)kIOSurfaceWidth: @(width), (__bridge id)kIOSurfaceHeight: @(height), (__bridge id)kIOSurfacePixelFormat: @(fourcc),
                            (__bridge id)kIOSurfaceAllocSize: @(alloc), (__bridge id)kIOSurfacePlaneInfo: info};
    IOSurfaceRef made = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!made) {
        /* Video formats can refuse the guest's padding: request packed planes instead. */
        NSDictionary *plain_props = @{(__bridge id)kIOSurfaceWidth: @(width), (__bridge id)kIOSurfaceHeight: @(height), (__bridge id)kIOSurfacePixelFormat: @(fourcc), (__bridge id)kIOSurfacePlaneInfo: plain};
        made = IOSurfaceCreate((__bridge CFDictionaryRef)plain_props);
    }
    if (made) {
        to->plane_count = planes;
        static int logged;
        if (planes >= 2 && logged++ < 4)
            for (uint32_t i = 0; i < planes && i < IOSurfaceGetPlaneCount(made) && i < 4; i++)
                fprintf(stderr, "hengevm: video plane %u guest off %llu row %llu h %llu; host row %zu h %zu\n",
                        i, (unsigned long long)to->plane_from[i], (unsigned long long)to->plane_row[i],
                        (unsigned long long)to->plane_h[i], IOSurfaceGetBytesPerRowOfPlane(made, i),
                        IOSurfaceGetHeightOfPlane(made, i));
    }
    return made;
}

static uint64_t guest_hash(HvObject *s) { return hv_pvg_hash_bytes(s->mapped + s->first, s->alloc); }

/* Plane i of a multi-plane surface in the guest's memory, or 0 bytes if its layout does not fit the allocation. */
static uint64_t plane_bytes(HvObject *s, uint32_t i) {
    uint64_t row = s->plane_row[i], off = s->plane_from[i];
    if (!row || off > s->alloc || s->plane_h[i] > (s->alloc - off) / row) return 0;
    return row * s->plane_h[i];
}

/* Guest pixels into its IOSurface, when they changed. Optionally says how much went into
   hashing and how much into the copy, for pvg-newSurface's breakdown. */
static inline os_unfair_lock *pvg_surface_lock_ptr(HvObject *s) {
    return s->plane_state ? &s->plane_state->sync_lock : &s->sync_lock;
}
static inline BOOL pvg_surface_stale_locked(HvObject *s) {
    return s->plane_state ? s->plane_state->guest_stale : s->guest_stale;
}
static inline uint64_t pvg_surface_gen_locked(HvObject *s) {
    return s->plane_state ? s->plane_state->write_gen : s->write_gen;
}
static inline uint64_t pvg_surface_mark_dirty(HvObject *s) {
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    os_unfair_lock_lock(lk);
    uint64_t gen;
    if (s->plane_state) {
        s->plane_state->guest_stale = YES;
        gen = ++s->plane_state->write_gen;
    } else {
        s->guest_stale = YES;
        gen = ++s->write_gen;
    }
    os_unfair_lock_unlock(lk);
    return gen;
}
static inline void pvg_surface_clear_stale_bump(HvObject *s) {
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    os_unfair_lock_lock(lk);
    if (s->plane_state) {
        s->plane_state->guest_stale = NO;
        s->plane_state->write_gen++;
    } else {
        s->guest_stale = NO;
        s->write_gen++;
    }
    os_unfair_lock_unlock(lk);
}
static inline void pvg_surface_mark_unmapped(HvObject *s) {
    if (!s) return;
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    os_unfair_lock_lock(lk);
    s->unmapped = YES;
    os_unfair_lock_unlock(lk);
}

/* Host IOSurface pixels back into guest memory after GPU rendering completes. */
static size_t readback_iosurface(HvObject *s, uint64_t gen) {
    if (!s || !s->iosurface || !s->mapped) return 0;
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    os_unfair_lock_lock(lk);
    if (s->unmapped || !pvg_surface_stale_locked(s) || pvg_surface_gen_locked(s) != gen) {
        os_unfair_lock_unlock(lk);
        return 0;
    }
    uint8_t *to = s->mapped + s->first;
    BOOL by_plane = s->plane_count && IOSurfaceGetPlaneCount(s->iosurface) >= s->plane_count;
    uint64_t *have = s->plane_state ? s->plane_state->hashes : s->plane_hash;
    size_t copied = 0;
    IOSurfaceLock(s->iosurface, kIOSurfaceLockReadOnly, NULL);
    if (by_plane) {
        for (uint32_t i = 0; i < s->plane_count && i < 4; i++) {
            const uint8_t *src = IOSurfaceGetBaseAddressOfPlane(s->iosurface, i);
            size_t src_row = IOSurfaceGetBytesPerRowOfPlane(s->iosurface, i);
            size_t rows = MIN((size_t)s->plane_h[i], IOSurfaceGetHeightOfPlane(s->iosurface, i));
            uint64_t dst_row = s->plane_row[i], dst_off = s->plane_from[i];
            if (!src || !dst_row || dst_off > s->alloc || rows > (s->alloc - dst_off) / dst_row) continue;
            size_t bytes = MIN((size_t)dst_row, src_row);
            for (size_t y = 0; y < rows; y++)
                memcpy(to + dst_off + y * dst_row, src + y * src_row, bytes);
            copied += bytes * rows;
            uint64_t pbytes = plane_bytes(s, i);
            if (pbytes) have[i] = hv_pvg_hash_bytes(to + dst_off, pbytes);
        }
    } else {
        const uint8_t *base = IOSurfaceGetBaseAddress(s->iosurface);
        if (base) {
            size_t bytes = MIN(s->alloc, IOSurfaceGetAllocSize(s->iosurface));
            memcpy(to, base, bytes);
            copied += bytes;
        }
        s->content_hash = guest_hash(s);
    }
    IOSurfaceUnlock(s->iosurface, kIOSurfaceLockReadOnly, NULL);
    if (pvg_surface_gen_locked(s) == gen) {
        if (s->plane_state) s->plane_state->guest_stale = NO;
        else s->guest_stale = NO;
    }
    os_unfair_lock_unlock(lk);
    return copied;
}

static void sync_iosurface_timed(HvObject *s, double *hash_s, double *copy_s) {
    if (!s || !s->iosurface || !s->mapped) return;
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    os_unfair_lock_lock(lk);
    if (pvg_surface_stale_locked(s)) { /* the GPU has newer pixels; a later readback brings them back */
        os_unfair_lock_unlock(lk);
        return;
    }
    const uint8_t *from = s->mapped + s->first;
    BOOL by_plane = s->plane_count && IOSurfaceGetPlaneCount(s->iosurface) >= s->plane_count;
    uint64_t hashes[4] = {0};
    uint32_t changed = 0;
    uint64_t *have = s->plane_state ? s->plane_state->hashes : s->plane_hash;
    if (s->plane_state) s->plane_state->video_pending = NO;
    double th0 = hash_s ? now_seconds() : 0;
    if (by_plane) {
        for (uint32_t i = 0; i < s->plane_count && i < 4; i++) {
            uint64_t pbytes = plane_bytes(s, i);
            if (!pbytes) continue;
            hashes[i] = hv_pvg_hash_bytes(from + s->plane_from[i], pbytes);
            if (hashes[i] != have[i]) changed |= 1u << i;
        }
        if (!changed) {
            if (hash_s) *hash_s += now_seconds() - th0;
            os_unfair_lock_unlock(lk);
            return;
        }
    } else {
        uint64_t hash = guest_hash(s);
        if (hash == s->content_hash) {
            if (hash_s) *hash_s += now_seconds() - th0;
            os_unfair_lock_unlock(lk);
            return;
        }
        s->content_hash = hash;
    }
    if (hash_s) *hash_s += now_seconds() - th0;
    double tc0 = copy_s ? now_seconds() : 0;
    IOSurfaceLock(s->iosurface, 0, NULL);
    /* HV_PVG_HOST_DUMP=prefix (debugging): the host surface as it is just before the guest's pixels go over it,
       for the first few multi-plane surfaces, with its layout in a .txt beside it: did the GPU draw something here
       that this copy throws away? */
    const char *host_dump = getenv("HV_PVG_HOST_DUMP");
    static int host_dumped;
    if (host_dump && s->plane_count && host_dumped < 12) {
        char path[1100];
        snprintf(path, sizeof path, "%s-%d.bin", host_dump, host_dumped);
        FILE *f = fopen(path, "wb");
        if (f) fwrite(IOSurfaceGetBaseAddress(s->iosurface), 1, IOSurfaceGetAllocSize(s->iosurface), f), fclose(f);
        snprintf(path, sizeof path, "%s-%d.txt", host_dump, host_dumped++);
        f = fopen(path, "w");
        if (f) {
            fprintf(f, "fourcc %08x w %zu h %zu alloc %zu guest %llu\n", IOSurfaceGetPixelFormat(s->iosurface), IOSurfaceGetWidth(s->iosurface),
                    IOSurfaceGetHeight(s->iosurface), IOSurfaceGetAllocSize(s->iosurface), (unsigned long long)s->alloc);
            for (size_t i = 0; i < IOSurfaceGetPlaneCount(s->iosurface); i++)
                fprintf(f, "plane %zu off %ld row %zu h %zu w %zu bpe %zu\n", i,
                        (long)((uint8_t *)IOSurfaceGetBaseAddressOfPlane(s->iosurface, i) - (uint8_t *)IOSurfaceGetBaseAddress(s->iosurface)),
                        IOSurfaceGetBytesPerRowOfPlane(s->iosurface, i), IOSurfaceGetHeightOfPlane(s->iosurface, i),
                        IOSurfaceGetWidthOfPlane(s->iosurface, i), IOSurfaceGetBytesPerElementOfPlane(s->iosurface, i));
            fclose(f);
        }
    }
    if (by_plane) {
        /* IOSurface can choose different offsets and row strides from those
           requested. Copy each changed video plane through its actual host layout. */
        for (uint32_t i = 0; i < s->plane_count && i < 4; i++) {
            if (!(changed & 1u << i)) continue;
            uint8_t *dst = IOSurfaceGetBaseAddressOfPlane(s->iosurface, i);
            size_t dst_row = IOSurfaceGetBytesPerRowOfPlane(s->iosurface, i);
            size_t rows = MIN((size_t)s->plane_h[i], IOSurfaceGetHeightOfPlane(s->iosurface, i));
            uint64_t src_row = s->plane_row[i], src_off = s->plane_from[i];
            if (!dst || !src_row || src_off > s->alloc || rows > (s->alloc - src_off) / src_row) continue;
            have[i] = hashes[i];
            size_t bytes = MIN((size_t)src_row, dst_row);
            for (size_t y = 0; y < rows; y++)
                memcpy(dst + y * dst_row, from + src_off + y * src_row, bytes);
        }
    } else {
        uint8_t *base = IOSurfaceGetBaseAddress(s->iosurface);
        memcpy(base, from, MIN(s->alloc, IOSurfaceGetAllocSize(s->iosurface)));
    }
    IOSurfaceUnlock(s->iosurface, 0, NULL);
    os_unfair_lock_unlock(lk);
    if (copy_s) *copy_s += now_seconds() - tc0;
    const char *dump = getenv("HV_PVG_SURFACE_DUMP");
    static int dumped;
    if (dump && s->plane_count && dumped < 6) {
        char path[1100];
        snprintf(path, sizeof path, "%s-%d.bin", dump, dumped++);
        FILE *f = fopen(path, "wb");
        if (f) fwrite(from, 1, s->alloc, f), fclose(f);
    }
}
static void sync_iosurface(HvObject *s) { sync_iosurface_timed(s, NULL, NULL); }

static const size_t video_total_limit = 96u << 20, video_cache_limit = 48u << 20;

static HvVideoFrame *reserve_video_frame(HvVideoBudget *budget, CVPixelBufferRef buffer) {
    IOSurfaceRef io = buffer ? CVPixelBufferGetIOSurface(buffer) : NULL;
    if (!budget || !io) return nil;
    size_t bytes = IOSurfaceGetAllocSize(io);
    if (!bytes || bytes > video_cache_limit) return nil;
    size_t used = atomic_load_explicit(&budget->bytes, memory_order_relaxed);
    do {
        if (bytes > video_total_limit - used) return nil;
    } while (!atomic_compare_exchange_weak_explicit(&budget->bytes, &used, used + bytes,
                                                     memory_order_relaxed, memory_order_relaxed));
    HvVideoFrame *frame = [HvVideoFrame new];
    frame->budget = budget;
    frame->charge = bytes;
    frame->buffer = CVPixelBufferRetain(buffer);
    return frame;
}

static HvVideoFrame *find_video_frame(HvReplay *r, HvObject *s) {
    if (!s || !s->iosurface) return nil;
    for (HvVideoFrame *video in r->video_frames)
        if (video->destination == s->iosurface) return video;
    return nil;
}

/* Restore the ordinary texture before access outside the read-only shader path. All its guest
   pages were written already. Dropping the cached image also prevents a later GPU read from
   bypassing a write to the ordinary texture. */
static void materialize_video_frame(HvReplay *r, HvObject *s) {
    if (!s || !s->plane_state || !s->plane_state->video_pending) return;
    HvVideoFrame *video = find_video_frame(r, s);
    if (video) [r->video_frames removeObjectIdenticalTo:video];
    sync_iosurface(s);
    r->video_fallback++;
}

static HvVideoFrame *pending_video_frame(HvReplay *r, NSString *key) {
    if (!key) return nil;
    for (HvVideoFrame *v in r->video_frames)
        if (!v->destination && [v->planar_key isEqualToString:key]) return v;
    return nil;
}

static void cache_video_frame(HvReplay *r, HvVideoFrame *video) {
    [r->video_frames removeObjectIdenticalTo:video];
    size_t bytes = video->charge;
    for (HvVideoFrame *other in r->video_frames) bytes += other->charge;
    while (r->video_frames.count && (r->video_frames.count >= 6 || bytes > video_cache_limit)) {
        bytes -= r->video_frames.firstObject->charge;
        [r->video_frames removeObjectAtIndex:0];
    }
    [r->video_frames addObject:video];
}

/* The original IOSurface deliberately preserves GPU changes in planes the CPU did not change.
   Import only if both planes are replaced, and verify their visible bytes before publishing the
   immutable decoder image. This also catches a guest writer or re-used mapper slot between the
   decoder's DMA and the renderer job. Compare/hash each plane only once on publication. */
static BOOL try_import_video_frame(HvReplay *r, HvVideoFrame *video, HvObject *s) {
    if (!video || !s || !s->iosurface || !s->mapped || !s->plane_state || s->plane_count != 2 ||
        s->plane_state->exported_texture_id || !r->video_textures || s->fourcc != CVPixelBufferGetPixelFormatType(video->buffer) ||
        s->surface_w != CVPixelBufferGetWidth(video->buffer) || s->surface_h != CVPixelBufferGetHeight(video->buffer) ||
        CVPixelBufferGetPlaneCount(video->buffer) != 2 || IOSurfaceGetPlaneCount(s->iosurface) != 2) return NO;
    MTLPixelFormat fmt[2];
    size_t unit;
    switch (s->fourcc) {
    case '420f': case '420v': case '444f': case '444v':
        fmt[0] = MTLPixelFormatR8Unorm; fmt[1] = MTLPixelFormatRG8Unorm; unit = 1; break;
    case 'x420': case 'xf20':
        fmt[0] = MTLPixelFormatR16Unorm; fmt[1] = MTLPixelFormatRG16Unorm; unit = 2; break;
    default: return NO;
    }
    size_t left, right, top, bottom;
    CVPixelBufferGetExtendedPixels(video->buffer, &left, &right, &top, &bottom);
    if (left || top) return NO; /* shifted visible origins are not interchangeable with the guest's texture */
    if (CVPixelBufferLockBaseAddress(video->buffer, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return NO;
    os_unfair_lock *lk = pvg_surface_lock_ptr(s);
    @try {
        os_unfair_lock_lock(lk);
        BOOL stale = pvg_surface_stale_locked(s);
        const uint64_t *previous = s->plane_state->hashes;
        uint64_t prev_snap[4] = {previous[0], previous[1], previous[2], previous[3]};
        os_unfair_lock_unlock(lk);
        if (stale) return NO;
        for (uint32_t i = 0; i < 2; i++) {
            size_t width = CVPixelBufferGetWidthOfPlane(video->buffer, i);
            size_t height = CVPixelBufferGetHeightOfPlane(video->buffer, i);
            size_t visible = width * unit * (i + 1), pitch = CVPixelBufferGetBytesPerRowOfPlane(video->buffer, i);
            uint64_t size = plane_bytes(s, i);
            const uint8_t *src = CVPixelBufferGetBaseAddressOfPlane(video->buffer, i);
            if (!width || !height || !src || !size || height != s->plane_h[i] ||
                width != IOSurfaceGetWidthOfPlane(s->iosurface, i) || height != IOSurfaceGetHeightOfPlane(s->iosurface, i) ||
                visible > pitch || visible > s->plane_row[i]) return NO;
            const uint8_t *from = s->mapped + s->first + s->plane_from[i];
            video->hashes[i] = hv_pvg_hash_bytes(from, size);
            if (prev_snap[i] == video->hashes[i]) return NO;
            for (size_t y = 0; y < height; y++)
                if (memcmp(from + y * s->plane_row[i], src + y * pitch, visible)) return NO;
            video->offsets[i] = s->plane_from[i];
            video->rows[i] = s->plane_row[i];
            video->heights[i] = height;
        }
    } @finally {
        CVPixelBufferUnlockBaseAddress(video->buffer, kCVPixelBufferLock_ReadOnly);
    }
    for (uint32_t i = 0; i < 2; i++) {
        if (CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, r->video_textures, video->buffer, NULL, fmt[i],
                CVPixelBufferGetWidthOfPlane(video->buffer, i), CVPixelBufferGetHeightOfPlane(video->buffer, i),
                i, &video->planes[i]) != kCVReturnSuccess || !video->planes[i] || !CVMetalTextureGetTexture(video->planes[i])) return NO;
    }
    os_unfair_lock_lock(lk);
    if (pvg_surface_stale_locked(s)) {
        os_unfair_lock_unlock(lk);
        return NO;
    }
    s->plane_state->video_pending = YES;
    os_unfair_lock_unlock(lk);
    video->destination = (IOSurfaceRef)CFRetain(s->iosurface);
    HvVideoFrame *old = find_video_frame(r, s);
    if (old) [r->video_frames removeObjectIdenticalTo:old];
    cache_video_frame(r, video);
    r->video_imported++;
    return YES;
}

static BOOL import_video_frame(HvReplay *r, HvVideoFrame *video, HvObject *s) {
    if (!video) return NO;
    double start = now_seconds();
    BOOL imported = try_import_video_frame(r, video, s);
    r->video_import_seconds += now_seconds() - start;
    return imported;
}

static BOOL validate_video_frame(HvReplay *r, HvVideoFrame *video, HvObject *s) {
    if (s->plane_count != 2 || !s->mapped || !s->plane_state || s->plane_state->exported_texture_id ||
        !s->plane_state->video_pending) return NO;
    for (uint32_t i = 0; i < 2; i++)
        if (video->offsets[i] != s->plane_from[i] || video->rows[i] != s->plane_row[i] || video->heights[i] != s->plane_h[i]) return NO;
    if (video->validated_exec == r->video_epoch && video->validated_surface == s) return YES;
    double start = now_seconds();
    BOOL same = YES;
    for (uint32_t i = 0; i < 2; i++) {
        const uint8_t *from = s->mapped + s->first + s->plane_from[i];
        uint64_t bytes = plane_bytes(s, i);
        if (!bytes || video->hashes[i] != hv_pvg_hash_bytes(from, bytes)) { same = NO; break; }
    }
    r->video_validate_seconds += now_seconds() - start;
    if (!same) return NO;
    video->validated_exec = r->video_epoch;
    video->validated_surface = s;
    return YES;
}

static id<MTLTexture> video_texture(HvReplay *r, HvObject *o) {
    if (!o || !o->video_sampleable || !o->surface) return nil;
    HvVideoFrame *video = find_video_frame(r, o->surface);
    if (!video || video->validated_exec != r->video_epoch) return nil;
    id<MTLTexture> native = CVMetalTextureGetTexture(video->planes[o->video_plane]);
    id<MTLTexture> regular = o->object;
    if (native.pixelFormat != regular.pixelFormat || native.width != regular.width || native.height != regular.height) return nil;
    if (![r->video_in_exec containsObject:video]) {
        [r->video_in_exec addObject:video];
        r->video_sampled++;
    }
    return native;
}

/* A surface (IOSurface in the guest): a texture over its guest pages, so the
   guest's CPU and the GPU see the same pixels, as they do through a real one.
   {mapping id, tag, size, ref, description}. Its descriptor: page list at +0
   (physical >> 12, bit 0 present, one per 16 KB), first-page offset +0x60,
   allocation +0x18, bytes per row +0x30. */
/* A surface's page entries, one per 16 KB page (malloc'd; 0 where none), or NULL. The descriptor's list names
   (physical >> 12, bit 0 present) a page of 32-bit entries. One list page holds 4096 of them (64 MB of surface);
   a bigger surface (4608x4608 RGBA is 5184 pages, 4896x4896 5853) has a two-level list: the descriptor names a
   directory whose entries (bits 0 and 1 set) name list pages of 4096 entries each, the rest of it zero. Read as one
   flat list, everything past the directory's first 16 KB is whatever memory follows it, and those words, taken
   for page numbers, put random guest pages (kernel code among them) under a surface the GPU draws over. */
static uint32_t *surface_pages(HvPvgLite *lite, uint32_t list, uint64_t n) {
    if (!(list & 1) || !n) return NULL;
    uint32_t *out = calloc(n, 4);
    if (!out) return NULL;
    uint64_t at = (uint64_t)(list & ~1u) << 12;
    if (n <= 4096) {
        const uint32_t *p = hv_pvg_lite_phys(lite, at, n * 4);
        if (!p) {
            free(out);
            return NULL;
        }
        memcpy(out, p, n * 4);
        return out;
    }
    uint64_t lists = (n + 4095) / 4096;
    const uint32_t *dir = hv_pvg_lite_phys(lite, at, lists * 4);
    if (!dir) {
        free(out);
        return NULL;
    }
    for (uint64_t k = 0; k < lists; k++) {
        uint32_t d = dir[k];
        if ((d & 3) != 3) continue; /* none (or not a list page): those pages stay absent */
        uint64_t count = n - k * 4096 < 4096 ? n - k * 4096 : 4096;
        const uint32_t *p = hv_pvg_lite_phys(lite, (uint64_t)(d & ~3u) << 12, count * 4);
        if (p) memcpy(out + k * 4096, p, count * 4);
    }
    return out;
}

/* How far the contiguous run of guest pages starting at entry i reaches. Each list entry is
   a 4 KB page frame (PA >> 12, bit0 present) that names the start of a 16 KB surface chunk,
   so a 16 KB-aligned contiguous run advances by 4 per entry. Non-aligned entries are never
   merged: one page at a time keeps the old behaviour for them. */
static uint64_t surface_page_run(const uint32_t *pages, uint64_t n, uint64_t i) {
    uint32_t start = pages[i] & ~1u;
    uint64_t j = i + 1;
    if (!(start & 3u))
        while (j < n && (pages[j] & 1) && (pages[j] & ~1u) == start + (uint32_t)(4 * (j - i))) j++;
    return j;
}

static NSString *video_backing_key(uint32_t page, uint32_t format, uint64_t w, uint64_t h, uint64_t bytes) {
    if (!(page & 1)) return nil;
    return [NSString stringWithFormat:@"%x/%08x/%llux%llu/%llu", page & ~1u, format,
            (unsigned long long)w, (unsigned long long)h, (unsigned long long)bytes];
}

/* A decoder can lend an IOSurface before the renderer creates a texture from it, or under a
   different mapping ID. Hold a bounded buffer by the existing shared guest-memory key. */
static NSString *video_mapping_key(HvPvgLite *lite, uint32_t mapping, CVPixelBufferRef buffer) {
    const uint8_t *desc = hv_pvg_lite_surface(lite, mapping);
    if (!desc) return nil;
    uint32_t list, first, format, planes;
    uint64_t alloc, w, h;
    memcpy(&list, desc, 4);
    memcpy(&format, desc + 4, 4);
    if (hv_pvg_lite_old_driver(lite)) {
        uint32_t a, sw, sh;
        memcpy(&a, desc + 0x10, 4);
        memcpy(&sw, desc + 0x14, 4);
        memcpy(&sh, desc + 0x18, 4);
        memcpy(&planes, desc + 0x24, 4);
        alloc = a; w = sw >> 8; h = sh >> 8; first = 0;
    } else {
        memcpy(&alloc, desc + 0x18, 8);
        memcpy(&w, desc + 0x20, 8);
        memcpy(&h, desc + 0x28, 8);
        memcpy(&first, desc + 0x60, 4);
        planes = desc[0x3e];
    }
    if (planes != 2 || !alloc || alloc > (256u << 20) || first >= 0x4000 ||
        format != CVPixelBufferGetPixelFormatType(buffer) || w != CVPixelBufferGetWidth(buffer) || h != CVPixelBufferGetHeight(buffer)) return nil;
    uint32_t *pages = surface_pages(lite, list, (alloc + first + 0x3fff) >> 14);
    if (!pages) return nil;
    NSString *key = video_backing_key(pages[0], format, w, h, alloc);
    free(pages);
    return key;
}

/* A guest surface (IOSurface) from its description: its pages in one host buffer (or a real IOSurface for planes). */
- (HvObject *)newSurface:(uint64_t)mapping {
    double t0 = stall_ms > 0 ? now_seconds() : 0;
    double t_desc = 0, t_pages = 0, t_remap = 0, t_buf = 0, t_io = 0, t_hash = 0, t_copy = 0, t_import = 0, t_scan = 0;
    NSNumber *key = @(mapping);
    HvObject *surface = nil;
    const uint8_t *desc = hv_pvg_lite_surface(lite, (uint32_t)mapping);
    if (!desc) { [self complain:[NSString stringWithFormat:@"surface %llu has no descriptor", mapping]]; return nil; }
    uint32_t list, first;
    uint64_t alloc, row;
    /* macOS 15 and later: u64 allocation, width, height and row at 0x18..0x30, plane count at 0x3e, first byte at 0x60.
       macOS 14's driver writes a compact one: u32 allocation at 0x10, width and height << 8 at 0x14 and 0x18, u32 row
       at 0x1c, bytes per pixel at 0x20 (BGRA 1920x1080: 007ec000 00078080 00043880 00001e00 00000004); one plane. */
    BOOL compact = hv_pvg_lite_old_driver(lite) != 0;
    if (getenv("HV_PVG_DESC_DUMP")) {
        fprintf(stderr, "surface-desc %llu:", mapping);
        for (int i = 0; i < 0x200; i += 4) fprintf(stderr, "%s%08x", i % 32 ? " " : "\n  ", *(const uint32_t *)(desc + i));
        fprintf(stderr, "\n");
    }
    uint32_t compact_planes = 1;
    if (compact) memcpy(&compact_planes, desc + 0x24, 4);
    uint8_t planes = compact ? (uint8_t)MIN(MAX(compact_planes, 1u), 4u) : desc[0x3e];
    memcpy(&list, desc, 4), memcpy(&alloc, desc + 0x18, 8), memcpy(&row, desc + 0x30, 8), memcpy(&first, desc + 0x60, 4);
    if (compact) {
        uint32_t a32, r32;
        memcpy(&a32, desc + 0x10, 4), memcpy(&r32, desc + 0x1c, 4);
        alloc = a32, row = r32, first = 0;
    }
    uint64_t end_raw = 0, total_len = 0;
    if (!alloc || alloc > (256ull << 20) ||
        __builtin_add_overflow(alloc, (uint64_t)first, &end_raw) ||
        __builtin_add_overflow(end_raw, 0x3fffull, &total_len)) {
        [self complain:[NSString stringWithFormat:@"surface %llu has invalid size alloc=%llu first=%u", mapping, (unsigned long long)alloc, first]];
        return nil;
    }
    surface = [HvObject new];
    if (compact) memcpy(surface->described, desc, sizeof surface->described);
    surface->length = total_len & ~0x3fffull;
    surface->row = row;
    surface->first = first;
    uint64_t sw, sh;
    memcpy(&sw, desc + 0x20, 8), memcpy(&sh, desc + 0x28, 8), memcpy(&surface->fourcc, desc + 4, 4);
    if (compact) {
        uint32_t w32, h32;
        memcpy(&w32, desc + 0x14, 4), memcpy(&h32, desc + 0x18, 4);
        sw = w32 >> 8, sh = h32 >> 8;
    }
    surface->surface_w = (uint32_t)sw, surface->surface_h = (uint32_t)sh;
    if (stall_ms > 0) t_desc = now_seconds() - t0;
    uint64_t n = surface->length >> 14;
    vm_address_t base_addr = 0;
    double p0 = stall_ms > 0 ? now_seconds() : 0;
    uint32_t *pages = surface_pages(lite, list, n);
    if (!pages || vm_allocate(mach_task_self(), &base_addr, surface->length, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) {
        free(pages);
        [self complain:[NSString stringWithFormat:@"surface %llu has no pages", mapping]];
        return nil;
    }
    if (stall_ms > 0) t_pages = now_seconds() - p0;
    surface->mapped = (uint8_t *)base_addr;
    double m0 = stall_ms > 0 ? now_seconds() : 0;
    /* Guest surfaces usually come from one contiguous allocator run: remap each run of
       consecutive guest pages in one call instead of one vm_remap per 16 KB page. A large
       surface is thousands of pages. Each list entry is a 4 KB page frame (PA >> 12) naming
       the start of a 16 KB chunk, so consecutive chunks differ by 4, not 1. Runs that cross
       a RAM region fall back to page by page. */
    for (uint64_t i = 0; i < n; ) {
        if (!(pages[i] & 1)) { i++; continue; }
        uint32_t start = pages[i] & ~1u;
        uint64_t j = surface_page_run(pages, n, i);
        BOOL done = NO;
        uint64_t run = j - i;
        if (run > 1) {
            uint64_t bytes = run << 14;
            uint8_t *src = hv_pvg_lite_phys(lite, (uint64_t)start << 12, bytes);
            if (src) {
                vm_address_t to = base_addr + (i << 14);
                vm_prot_t cur, max;
                if (vm_remap(mach_task_self(), &to, bytes, 0, VM_FLAGS_OVERWRITE, mach_task_self(), (vm_address_t)src,
                             FALSE, &cur, &max, VM_INHERIT_NONE) == KERN_SUCCESS) done = YES;
            }
        }
        if (!done) {
            for (uint64_t k = i; k < j; k++) {
                uint32_t pf = pages[k] & ~1u;
                if (pf & 3u) {
                    static int told_align;
                    if (told_align++ < 8) fprintf(stderr, "hengevm: pvg-metal: surface %llu page %llu frame %#x is not 16 KB aligned; left unmapped\n", mapping, (unsigned long long)k, pf);
                    continue;
                }
                uint8_t *src = hv_pvg_lite_phys(lite, (uint64_t)pf << 12, 0x4000);
                if (!src) continue;
                vm_address_t to = base_addr + (k << 14);
                vm_prot_t cur, max;
                kern_return_t kr = vm_remap(mach_task_self(), &to, 0x4000, 0, VM_FLAGS_OVERWRITE, mach_task_self(), (vm_address_t)src, FALSE, &cur, &max, VM_INHERIT_NONE);
                if (kr != KERN_SUCCESS) {
                    static int told_kr;
                    if (told_kr++ < 8) fprintf(stderr, "hengevm: pvg-metal: surface %llu vm_remap page %llu failed: %d\n", mapping, (unsigned long long)k, kr);
                }
            }
        }
        i = j;
    }
    if (stall_ms > 0) t_remap = now_seconds() - m0;
    double b0 = stall_ms > 0 ? now_seconds() : 0;
    surface->object = [device newBufferWithBytesNoCopy:surface->mapped length:surface->length options:MTLResourceStorageModeShared
                                           deallocator:^(void *at, NSUInteger size) { vm_deallocate(mach_task_self(), (vm_address_t)at, size); }];
    if (stall_ms > 0) t_buf = now_seconds() - b0;
    surface->mapping_in_buffer = surface->object != nil;
    if (!surface->object && !planes) {
        vm_deallocate(mach_task_self(), (vm_address_t)surface->mapped, surface->length);
        surface->mapped = NULL;
        free(pages);
        [self complain:[NSString stringWithFormat:@"surface %llu: host buffer allocation failed (%llu bytes)", mapping, (unsigned long long)surface->length]];
        return nil;
    }
    surfaces[key] = surface;
    [mapped_textures removeObjectForKey:key];
    if (planes >= 2) {
        surface->alloc = alloc;
        double io0 = stall_ms > 0 ? now_seconds() : 0;
        IOSurfaceRef made = make_iosurface(surface, desc, alloc, compact);
        if (stall_ms > 0) t_io = now_seconds() - io0;
        /* The same guest memory, format and size under another mapping id (another process): the same host
           IOSurface, or what that process drew is not what this one sees. Whether its pixels are there is in
           the hashes it shares: a video decoder's process writes frames with the CPU and never uses the GPU, so
           nothing had copied them, and the first process to draw with one (the wallpaper's lock-screen image
           during Setup) read an empty frame: solid green. */
        NSString *pk = (n && (pages[0] & 1)) ? [NSString stringWithFormat:@"%x/%08x/%llux%llu/%llu", pages[0] & ~1u, surface->fourcc,
                        (unsigned long long)sw, (unsigned long long)sh, (unsigned long long)alloc] : nil;
        id shared = pk ? planar[pk] : nil;
        if (shared && made) {
            CFRelease(made);
            surface->iosurface = (IOSurfaceRef)CFRetain((__bridge CFTypeRef)shared);
            double h0 = stall_ms > 0 ? now_seconds() : 0;
            surface->content_hash = guest_hash(surface);
            if (stall_ms > 0) t_hash += now_seconds() - h0;
            surface->plane_state = planar_hashes[pk];
            surface->planar_key = pk;
            planar_uses[pk] = @(planar_uses[pk].unsignedIntValue + 1);
            static int told;
            if (told++ < 8) fprintf(stderr, "hengevm: pvg-metal: surface %llu shares the host surface of the same guest memory (%s)\n", mapping, pk.UTF8String);
        } else {
            surface->iosurface = made;
            if (made && pk) {
                if (planar.count >= 512) [planar removeAllObjects], [planar_uses removeAllObjects], [planar_hashes removeAllObjects]; /* old ones only lose their sharing */
                planar[pk] = (__bridge id)made;
                planar_uses[pk] = @1;
                surface->plane_state = [HvPlaneState new];
                planar_hashes[pk] = surface->plane_state;
                surface->planar_key = pk;
            }
            if (!surface->iosurface) {
                NSMutableString *m = [NSMutableString stringWithFormat:@"surface %llu: no IOSurface for its planes (alloc %llu):", mapping, alloc];
                for (int i = 0; i < 96; i++) [m appendFormat:@" %08x", ((const uint32_t *)desc)[i]];
                [self complain:m];
            }
        }
        double vi0 = stall_ms > 0 ? now_seconds() : 0;
        HvVideoFrame *pending = (pk && video_frames.count) ? pending_video_frame(self, pk) : nil;
        BOOL imported = pending && import_video_frame(self, pending, surface);
        if (pending && !imported) {
            [video_frames removeObjectIdenticalTo:pending];
            video_fallback++;
        }
        if (stall_ms > 0) t_import = now_seconds() - vi0;
        if (!imported && (!shared || pending)) {
            double hs = 0, cp = 0;
            sync_iosurface_timed(surface, stall_ms > 0 ? &hs : NULL, stall_ms > 0 ? &cp : NULL);
            t_hash += hs, t_copy += cp;
        }
    }
    free(pages);
    surfaces_created++;
    double sc0 = stall_ms > 0 ? now_seconds() : 0;
    [self publishSurface:surface mapping:mapping];
    if (stall_ms > 0) t_scan = now_seconds() - sc0;
    if (stall_ms > 0) {
        double dt = (now_seconds() - t0) * 1e3;
        if (dt >= stall_ms)
            pvg_stall_log("pvg-newSurface %.1f ms id=%llu %llux%llu alloc=%lluKB pages=%llu fourcc=%c%c%c%c planes=%u: desc=%.1f pages=%.1f remap=%.1f buf=%.1f io=%.1f hash=%.1f copy=%.1f import=%.1f publish=%.1f",
                          dt, mapping, (unsigned long long)sw, (unsigned long long)sh, alloc >> 10,
                          (unsigned long long)n, desc[7], desc[6], desc[5], desc[4], planes,
                          t_desc * 1e3, t_pages * 1e3, t_remap * 1e3, t_buf * 1e3, t_io * 1e3,
                          t_hash * 1e3, t_copy * 1e3, t_import * 1e3, t_scan * 1e3);
    }
    double tl0 = stall_ms > 0 ? now_seconds() : 0;
    fprintf(stderr, "hengevm: pvg-metal: surface %llu: %llux%llu, row %llu, %llu KB, fourcc %c%c%c%c planes %u\n", mapping, (unsigned long long)sw, (unsigned long long)sh, row, alloc >> 10, desc[7], desc[6], desc[5], desc[4], planes);
    if (tl0) {
        double dt_log = (now_seconds() - tl0) * 1e3;
        if (dt_log >= stall_ms)
            pvg_stall_log("pvg-surface-log %.1f ms id=%llu", dt_log, mapping);
    }
        return surface;
}

/* A BGRA8/RGhA surface's view for the display, made on first use unless eager scanouts are asked for. */
- (id<MTLTexture>)makeScanoutForSurface:(HvObject *)surface {
    if (!surface || !surface->object || (surface->fourcc != 'BGRA' && surface->fourcc != 'RGhA')) return nil;
    BOOL half = surface->fourcc == 'RGhA';
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:half ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm
                                                                                 width:surface->surface_w height:surface->surface_h mipmapped:NO];
    t.storageMode = MTLStorageModeShared;
    t.usage = MTLTextureUsageShaderRead;
    if (!linear_texture_fits(device, t, surface->first, surface->row, ((id<MTLBuffer>)surface->object).length)) return nil;
    return [(id<MTLBuffer>)surface->object newTextureWithDescriptor:t offset:surface->first bytesPerRow:surface->row];
}

/* Worker: publish the surface for the display queue's swap path. The display queue never
   reads the worker's surfaces dictionary; it only looks at this snapshot under screen_lock.
   The scanout view is made lazily on the first swap (displaySwap:) unless HV_PVG_LAZY_SCANOUT=0
   restores the eager views, so surfaces that are never displayed do not make Metal textures. */
- (void)publishSurface:(HvObject *)surface mapping:(uint64_t)mapping {
    if (!surface) return;
    if (!lazy_scanout && !surface->scanout) {
        id<MTLTexture> view = [self makeScanoutForSurface:surface];
        if (view) {
            surface->scanout = view;
            atomic_fetch_add(&scanout_views_created, 1);
        }
    }
    os_unfair_lock_lock(&screen_lock);
    if (!display_surfaces) display_surfaces = [NSMutableDictionary new];
    display_surfaces[@(mapping)] = surface;
    os_unfair_lock_unlock(&screen_lock);
}

/* The surface under a mapping id as the guest describes it now. macOS 14's driver reuses ids for new surfaces
   without saying the old one went: a different description under the same id is a new surface (a 1920x48 BGRA
   strip, then the 1920x1080 half-float screen). */
static void hv_defer_release(id first, id second) {
    if (!first && !second) return;
    /* Releasing a big MTLBuffer-backed surface or a set of texture views can wait on Metal
       teardown.  The mapping is already detached, so let the last references go on a utility
       thread after the worker has answered the guest. */
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool {
        (void)first;
        (void)second;
    } });
}

- (HvObject *)currentSurface:(uint64_t)mapping {
    double t0 = stall_ms > 0 ? now_seconds() : 0;
    double t_check = 0, t_remove = 0, t_lock = 0, t_new = 0;
    BOOL replaced = NO;
    HvObject *surface = surfaces[@(mapping)];
    if (surface && hv_pvg_lite_old_driver(lite)) {
        double p0 = stall_ms > 0 ? now_seconds() : 0;
        const uint8_t *now = hv_pvg_lite_surface(lite, (uint32_t)mapping);
        if (stall_ms > 0) t_check = now_seconds() - p0;
        if (now && (now[0] | now[0x10]) && memcmp(surface->described, now, sizeof surface->described)) {
            replaced = YES;
            double r0 = stall_ms > 0 ? now_seconds() : 0;
            HvObject *old_surface = surface;
            id old_views = mapped_textures[@(mapping)];
            pvg_surface_mark_unmapped(old_surface);
            if (video_frames.count) {
                HvVideoFrame *video = find_video_frame(self, old_surface);
                if (video) {
                    if (old_surface->plane_state) {
                        os_unfair_lock_lock(&old_surface->plane_state->sync_lock);
                        old_surface->plane_state->video_pending = NO;
                        os_unfair_lock_unlock(&old_surface->plane_state->sync_lock);
                    }
                    [video_frames removeObjectIdenticalTo:video];
                }
            }
            NSString *pk = old_surface->planar_key;
            if (pk) {
                old_surface->planar_key = nil;
                if ((__bridge IOSurfaceRef)planar[pk] == old_surface->iosurface) {
                    unsigned uses = planar_uses[pk].unsignedIntValue;
                    if (uses > 1) planar_uses[pk] = @(uses - 1);
                    else {
                        [planar removeObjectForKey:pk];
                        [planar_uses removeObjectForKey:pk];
                        [planar_hashes removeObjectForKey:pk];
                    }
                }
            }
            [surfaces removeObjectForKey:@(mapping)];
            [mapped_textures removeObjectForKey:@(mapping)];
            if (stall_ms > 0) t_remove = now_seconds() - r0;
            double l0 = stall_ms > 0 ? now_seconds() : 0;
            os_unfair_lock_lock(&screen_lock);
            [display_surfaces removeObjectForKey:@(mapping)];
            os_unfair_lock_unlock(&screen_lock);
            if (stall_ms > 0) t_lock = now_seconds() - l0;
            surface = nil;
            hv_defer_release(old_surface, old_views);
        }
    }
    if (!surface) {
        double n0 = stall_ms > 0 ? now_seconds() : 0;
        surface = [self newSurface:mapping];
        if (stall_ms > 0) t_new = now_seconds() - n0;
    }
    if (stall_ms > 0) {
        double dt = (now_seconds() - t0) * 1e3;
        if (dt >= stall_ms)
            pvg_stall_log("pvg-currentSurface %.1f ms id=%llu replaced=%d check=%.1f remove=%.1f lock=%.1f new=%.1f",
                          dt, (unsigned long long)mapping, replaced ? 1 : 0,
                          t_check * 1e3, t_remove * 1e3, t_lock * 1e3, t_new * 1e3);
    }
    return surface;
}

- (void)makeMappedTexture:(HvObject *)o at:(uint64_t)at task:(uint32_t)task {
    double t_start = stall_ms > 0 ? now_seconds() : 0;
    double t_desc = 0, t_surf = 0, t_view = 0;
    /* d holds a v2 description (tag 0x39, 0x38 bytes) whose swizzle sits at +0x23..0x26: with only 32 bytes
       read those came from the stack, and macOS 27.2's first surface made Metal abort Henge (swizzle 193). */
    struct __attribute__((packed)) { uint64_t mapping; uint32_t tag, size, ref; uint8_t d[64]; } h;
    memset(&h, 0, sizeof h);
    const uint32_t head = (uint32_t)offsetof(__typeof__(h), d);
    if (hv_pvg_lite_task_read(lite, task, at, &h, head + 32)) return;
    /* size is the description's own length (0x38 for a v2 one), after the header */
    if (h.size > 32 && hv_pvg_lite_task_read(lite, task, at, &h, head + MIN(h.size, (uint32_t)sizeof h.d))) {
        memset(h.d + 32, 0, sizeof h.d - 32); /* past the end of the task: keep what the first read had */
    }
    double p0 = stall_ms > 0 ? now_seconds() : 0;
    HvObject *surface = [self currentSurface:h.mapping];
    if (stall_ms > 0) t_surf += now_seconds() - p0;
    o->on_mapping = h.mapping;
    if (hv_pvg_trace_on()) {
        fprintf(stderr, "trace: mapped texture ref %u tag %#x size %u mapping %llu:", h.ref, h.tag, h.size, h.mapping);
        for (int i = 0; i < 64; i += 4) fprintf(stderr, " %08x", *(uint32_t *)(h.d + i));
        fprintf(stderr, "\n");
    }
    p0 = stall_ms > 0 ? now_seconds() : 0;
    MTLTextureDescriptor *t = h.tag == 0x39 ? descriptor_v2(h.d) : descriptor_v1(h.d);
    if (stall_ms > 0) t_desc = now_seconds() - p0;
    if (!surface) return;
    t.storageMode = MTLStorageModeShared;
    set_framebuffer_only(t, NO);
    BOOL shader_writable = (t.usage & MTLTextureUsageShaderWrite) != 0;
    t.usage |= MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    /* Metal aborts on a swizzled render target, and a surface is always drawn into here: views over it
       (tags 7/8/0x1b) can still swizzle. */
    MTLTextureSwizzleChannels sw = t.swizzle;
    if (sw.red != MTLTextureSwizzleRed || sw.green != MTLTextureSwizzleGreen || sw.blue != MTLTextureSwizzleBlue || sw.alpha != MTLTextureSwizzleAlpha) {
        static int told;
        if (told++ < 3) fprintf(stderr, "hengevm: pvg-metal: surface %llu asked for swizzle %u %u %u %u; drawing it unswizzled\n", h.mapping, sw.red, sw.green, sw.blue, sw.alpha);
        t.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    }
    o->surface = surface;
    /* The plane the texture is over, after the description in the guest's record (PGSerializedTextureDescriptor
       then plane and rotation, 16 bits each: record +0x24 for v1, +0x2c for v2, the record starting at ref).
       macOS draws video and Safari's page tiles one plane at a time (R8 luma, RG8 chroma, R8 alpha): every view
       made over plane 0 left plane 1 empty, so chroma read back as zero (all green) and alpha as zero (blank pages). */
    uint16_t plane;
    memcpy(&plane, h.d + (h.tag == 0x39 ? 0x28 : 0x20), 2);
    static int plane0 = -1; /* HV_PVG_PLANE0 (testing): every view on plane 0, as before this was read */
    if (plane0 < 0) plane0 = getenv("HV_PVG_PLANE0") != NULL;
    if (plane0) plane = 0;
    if (surface->iosurface && plane >= IOSurfaceGetPlaneCount(surface->iosurface)) {
        [self complain:[NSString stringWithFormat:@"surface %llu: texture on plane %u of %zu; using plane 0", h.mapping, plane,
                        IOSurfaceGetPlaneCount(surface->iosurface)]];
        plane = 0;
    }
    if (plane) {
        static int told;
        if (told++ < 8) fprintf(stderr, "hengevm: pvg-metal: surface %llu: texture %lux%lu format %lu on plane %u\n", h.mapping,
                                (unsigned long)t.width, (unsigned long)t.height, (unsigned long)t.pixelFormat, plane);
    }
    struct __attribute__((packed)) { uint32_t tag, size; uint16_t plane, pad; uint8_t d[64]; } mk;
    memset(&mk, 0, sizeof mk);
    mk.tag = h.tag, mk.size = h.size, mk.plane = plane;
    size_t copy_d = MIN((size_t)h.size, sizeof h.d);
    memcpy(mk.d, h.d, copy_d);
    NSData *view_key = [NSData dataWithBytes:&mk length:sizeof mk];
    id<MTLTexture> reused = nil;
    NSMutableDictionary<NSData *, id<MTLTexture>> *views = nil;
    if (mapped_cache_on && self->mapped_textures) {
        if (self->mapped_textures.count > 512) [self->mapped_textures removeAllObjects];
        views = self->mapped_textures[@(h.mapping)];
        reused = views[view_key];
    }
    p0 = stall_ms > 0 ? now_seconds() : 0;
    if (reused) {
        o->object = reused;
        o->video_plane = plane;
        if (surface->iosurface)
            o->video_sampleable = plane < 2 && t.textureType == MTLTextureType2D &&
                                   t.mipmapLevelCount == 1 && t.arrayLength == 1 && t.sampleCount == 1 && !shader_writable;
        atomic_fetch_add(&mapped_cache_hit, 1);
    } else {
        if (mapped_cache_on) atomic_fetch_add(&mapped_cache_miss, 1);
        if (surface->iosurface) {
            o->video_plane = plane;
            o->object = [device newTextureWithDescriptor:t iosurface:surface->iosurface plane:plane];
            if (!o->object) { /* video formats cannot be drawn into */
                t.usage = MTLTextureUsageShaderRead;
                o->object = [device newTextureWithDescriptor:t iosurface:surface->iosurface plane:plane];
            }
            o->video_sampleable = o->object && plane < 2 && t.textureType == MTLTextureType2D &&
                                   t.mipmapLevelCount == 1 && t.arrayLength == 1 && t.sampleCount == 1 && !shader_writable;
        }
        else if (linear_texture_fits(device, t, surface->first, surface->row, ((id<MTLBuffer>)surface->object).length))
            o->object = [(id<MTLBuffer>)surface->object newTextureWithDescriptor:t offset:surface->first bytesPerRow:surface->row];
        BOOL is_fallback = NO;
        if (!o->object) {
            is_fallback = YES;
            [self complain:[NSString stringWithFormat:@"surface %llu: format %lu row %llu not possible", h.mapping, (unsigned long)t.pixelFormat, surface->row]];
            t.storageMode = MTLStorageModePrivate;
            o->object = [device newTextureWithDescriptor:t]; /* something to bind: it stays empty */
        }
        if (o->object && !is_fallback && mapped_cache_on && self->mapped_textures) {
            if (!views) {
                views = [NSMutableDictionary new];
                self->mapped_textures[@(h.mapping)] = views;
            }
            if (views.count >= 64) [views removeAllObjects];
            views[view_key] = o->object;
        }
    }
    if (stall_ms > 0) {
        t_view = now_seconds() - p0;
        double dt = now_seconds() - t_start;
        if (dt * 1e3 >= stall_ms || t_view * 1e3 >= stall_ms)
            pvg_stall_log("pvg-mappedTexture %.1f ms task=%u ref=%u mapping=%llu cache=%s desc=%.1f surf=%.1f view=%.1f",
                          dt * 1e3, task, h.ref, (unsigned long long)h.mapping, reused ? "hit" : "miss",
                          t_desc * 1e3, t_surf * 1e3, t_view * 1e3);
    }
}

- (HvTaskObjectTable *)taskTable:(uint32_t)task {
    if (task < 512) {
        HvTaskObjectTable *t = task_tables[task];
        if (!t) task_tables[task] = t = [HvTaskObjectTable new];
        return t;
    }
    if (!extra_tasks) extra_tasks = [NSMutableDictionary new];
    NSNumber *key = @(task);
    HvTaskObjectTable *t = extra_tasks[key];
    if (!t) extra_tasks[key] = t = [HvTaskObjectTable new];
    return t;
}

- (HvTaskObjectTable *)existingTaskTable:(uint32_t)task {
    return task < 512 ? task_tables[task] : extra_tasks[@(task)];
}

- (void)removeTask:(uint32_t)task {
    if (task < 512) {
        [task_tables[task] removeAllObjects];
        task_tables[task] = nil;
    } else {
        [extra_tasks[@(task)] removeAllObjects];
        [extra_tasks removeObjectForKey:@(task)];
    }
}

- (HvObject *)object:(uint32_t)ref task:(uint32_t)task {
    if (!ref) return nil;
    uint64_t list = hv_pvg_lite_task_objects(lite, task);
    uint32_t e[3];
    if (!list || hv_pvg_lite_task_read(lite, task, list + (uint64_t)ref * 12, e, 12)) return nil;
    HvTaskObjectTable *objs = [self taskTable:task];
    HvObject *o = [objs objectForRef:ref];
    if (o && !memcmp(o->entry, e, 12)) {
        /* macOS 14's driver names a surface before it writes the surface's description: try again a while.
           And it reuses surface ids: a texture over a surface that has since been replaced is made again. */
        HvObject *cur = (o->object && (e[0] & 0xff) == OBJ_MAPPED_TEXTURE && hv_pvg_lite_old_driver(lite))
                            ? [self currentSurface:o->on_mapping] : o->surface;
        BOOL replaced = o->object && (e[0] & 0xff) == OBJ_MAPPED_TEXTURE && hv_pvg_lite_old_driver(lite) &&
                        cur && o->surface != cur;
        if (replaced) o->retries = 0;
        if ((!o->object || replaced) && (e[0] & 0xff) == OBJ_MAPPED_TEXTURE && o->retries < 600) {
            uint32_t tries = o->retries + 1;
            o = nil;
            HvObject *again = [HvObject new];
            objects_created++;
            atomic_fetch_add(&obj_created[e[0] & 31], 1);
            memcpy(again->entry, e, 12);
            again->retries = tries;
            [objs setObject:again forRef:ref];
            uint64_t at = (uint64_t)e[2] << 32 | e[1];
            double c0 = stall_ms > 0 ? now_seconds() : 0;
            [self makeMappedTexture:again at:at task:task];
            if (stall_ms > 0) {
                double dt = (now_seconds() - c0) * 1e3;
                if (dt >= stall_ms)
                    pvg_stall_log("pvg-newObj %.1f ms task=%u ref=%u type=%u size=%u at=%llu retry=%u",
                                  dt, task, ref, e[0] & 0xff, e[0] >> 8, (unsigned long long)at, tries);
            }
            static int told;
            if (again->object && told++ < 30) fprintf(stderr, "hengevm: pvg-metal: task %u ref %u: texture made on try %u%s\n", task, ref, tries, replaced ? " (surface replaced)" : "");
            return again;
        }
        if (atomic_load(&o->pipeline_state) == 1) [self waitForPipeline:o];
        if (!o->follows) return o;
        if (o->follows->mapped) refresh_pages(self, task, o->follows);
        if (o->follows->generation == o->follows_generation) return o;
    }
    o = [HvObject new];
    objects_created++;
    atomic_fetch_add(&obj_created[e[0] & 31], 1);
    memcpy(o->entry, e, 12);
    [objs setObject:o forRef:ref];
    uint32_t type = e[0] & 0xff, size = e[0] >> 8;
    uint64_t at = (uint64_t)e[2] << 32 | e[1];
    double c0 = stall_ms > 0 ? now_seconds() : 0;
    switch (type) {
    case OBJ_BUFFER: [self makeBuffer:o at:at task:task]; break;
    case OBJ_TEXTURE: case 3: /* 3: macOS 13's driver, the same {length, page, layout, mips, record} entry */
        [self makeTexture:o at:at size:size task:task]; break;
    case OBJ_FUNCTION: o->object = [self makeFunction:at task:task]; break;
    case OBJ_SERIALIZED: {
        id made = [self makeSerialized:at length:size task:task object:o];
        if (atomic_load(&o->pipeline_state) == 0) o->object = made; /* a pipeline job fills it in later */
        break;
    }
    case OBJ_LINEAR_TEXTURE: case 9: [self makeLinearTexture:o at:at size:size task:task]; break;
    case 12: [self makeDualPlaneTexture:o at:at size:size task:task]; break;
    case 13: [self makeHeap:o at:at task:task]; break;
    case 14: [self makeHeapBuffer:o at:at task:task]; break;
    case 19: /* macOS 27: a buffer, with the same {length, page, flags} entry as type 1 (16 KB ones seen). The guest
                has object info (tags 450...) written into these, so leaving them out broke its argument buffers:
                black layers, and "info 450 ... no buffer" over and over */
        [self makeBuffer:o at:at task:task];
        break;
    case 0: break; /* an empty slot */
    case OBJ_MAPPED_TEXTURE: [self makeMappedTexture:o at:at task:task]; break;
    default: {
        uint32_t dump_bytes = size > 512 ? 512 : size;
        if (dump_bytes < 96) dump_bytes = 96;
        uint32_t nw = (dump_bytes + 3) / 4;
        uint32_t w[128] = {0};
        hv_pvg_lite_task_read(lite, task, at, w, nw * 4);
        NSMutableString *m = [NSMutableString stringWithFormat:@"object type %u size %u:", type, size];
        for (uint32_t i = 0; i < 24 && i < nw; i++) [m appendFormat:@" %08x", w[i]];
        [self complain:m];
        if (nw > 24) {
            for (uint32_t off = 24; off < nw; off += 16) {
                NSMutableString *more = [NSMutableString stringWithFormat:@"object type %u +%03x:", type, off * 4];
                for (uint32_t i = off; i < off + 16 && i < nw; i++) [more appendFormat:@" %08x", w[i]];
                fprintf(stderr, "hengevm: pvg-metal: %s\n", more.UTF8String);
            }
        }
        break;
    }
    }
    if (stall_ms > 0) {
        double dt = (now_seconds() - c0) * 1e3;
        if (dt >= stall_ms)
            pvg_stall_log("pvg-newObj %.1f ms task=%u ref=%u type=%u size=%u at=%llu",
                          dt, task, ref, type, size, (unsigned long long)at);
    }
    return o;
}

- (id)get:(uint32_t)ref task:(uint32_t)task {
    HvObject *o = [self object:ref task:task];
    /* First use of an asynchronously compiled pipeline: object: only waits on a cache hit. */
    if (o && atomic_load(&o->pipeline_state) == 1) [self waitForPipeline:o];
    if (video_budget && o && o->surface) materialize_video_frame(self, o->surface);
    return o ? o->object : nil;
}

- (id)sampleTexture:(uint32_t)ref task:(uint32_t)task {
    if (!video_read_refs) return [self get:ref task:task];
    HvObject *o = [self object:ref task:task];
    id texture = o && video_read_refs[@(ref)] == o ? video_texture(self, o) : nil;
    if (texture) return texture;
    if (o && o->surface) materialize_video_frame(self, o->surface);
    return o ? o->object : nil;
}

/* The object's guest memory as a buffer, once it has some. */
static id<MTLBuffer> guest_copy(HvReplay *r, uint32_t task, HvObject *o) {
    if (!o->vpage || !o->length) return nil;
    if (!o->mapped && !map_pages(r, task, o)) return nil;
    refresh_pages(r, task, o);
    if (!o->guest_copy) o->guest_copy = buffer_over_mapping(r, o);
    return o->guest_copy;
}

static BOOL has_guest_pages(HvObject *o) {
    uint64_t n = (o->length + 0x3fff) >> 14;
    for (uint64_t i = 0; o->pages && i < n; i++)
        if (o->pages[i]) return YES;
    return NO;
}

/* Between guest memory and the GPU's own copy, in the layout the guest was told. */
- (void)page:(HvObject *)o toGuest:(BOOL)down task:(uint32_t)task blit:(id<MTLBlitCommandEncoder> *)blit commandBuffer:(id<MTLCommandBuffer>)cb {
    id<MTLBuffer> copy = guest_copy(self, task, o);
    if (!copy || !has_guest_pages(o)) return;
    if (o->heap_whole) {
        if (!*blit) *blit = [cb blitCommandEncoder];
        NSUInteger bytes = MIN(copy.length, o->heap_whole.length);
        if (down) [*blit copyFromBuffer:o->heap_whole sourceOffset:0 toBuffer:copy destinationOffset:0 size:bytes];
        else [*blit copyFromBuffer:copy sourceOffset:0 toBuffer:o->heap_whole destinationOffset:0 size:bytes];
        if (down && stall_ms > 0) {
            exec_sync_page_n++;
            exec_sync_page_bytes += bytes;
            atomic_fetch_add_explicit(&fps_sync_page_n, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&fps_sync_page_bytes, bytes, memory_order_relaxed);
        }
        return;
    }
    id<MTLTexture> tex = o->object;
    if (!tex || !o->tex_layout || tex.sampleCount > 1 || tex.isFramebufferOnly) return;
    NSUInteger faces = tex.textureType == MTLTextureTypeCube || tex.textureType == MTLTextureTypeCubeArray ? 6 : 1;
    if (!*blit) *blit = [cb blitCommandEncoder];
    uint64_t down_bytes = 0;
    for (uint32_t s = 0; s < o->tex_slices * faces; s++)
        for (uint32_t m = 0; m < o->tex_mips; m++) {
            const uint8_t *mip = o->tex_layout + m * 36;
            uint64_t off, row;
            uint32_t w, h, d;
            memcpy(&off, mip, 8), memcpy(&row, mip + 0x10, 8), memcpy(&w, mip + 0x18, 4), memcpy(&h, mip + 0x1c, 4), memcpy(&d, mip + 0x20, 4);
            uint32_t bh = o->tex_block_h ? o->tex_block_h : 1;
            uint64_t from = o->tex_base + o->tex_stride * s + off;
            uint64_t image = row * ((h + bh - 1) / bh);
            if (from + image * d > o->length) continue;
            if (down) {
                down_bytes += image * d;
                [*blit copyFromTexture:tex sourceSlice:s sourceLevel:m sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
                              toBuffer:copy destinationOffset:from destinationBytesPerRow:row destinationBytesPerImage:image];
            } else
                [*blit copyFromBuffer:copy sourceOffset:from sourceBytesPerRow:row sourceBytesPerImage:image
                           sourceSize:MTLSizeMake(w, h, d) toTexture:tex destinationSlice:s destinationLevel:m destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    if (down && down_bytes && stall_ms > 0) {
        exec_sync_page_n++;
        exec_sync_page_bytes += down_bytes;
        atomic_fetch_add_explicit(&fps_sync_page_n, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&fps_sync_page_bytes, down_bytes, memory_order_relaxed);
    }
}

/* The guest asks to see what the GPU made: {task, count, refs}. */
- (void)synchronize:(const uint32_t *)a length:(uint32_t)n {
    if (n < 8) return;
    double t0 = stall_ms > 0 ? now_seconds() : 0;
    uint32_t task = a[0], count = a[1];
    if (n < 8 + count * 4ull) return;
    HvTaskObjectTable *objs = [self existingTaskTable:task];
    if (!objs) return;
    id<MTLCommandBuffer> cb = nil;
    id<MTLBlitCommandEncoder> blit = nil;
    NSMutableArray *surface_readback = nil;
    for (uint32_t i = 0; i < count; i++) {
        HvObject *o = [objs objectForRef:a[2 + i]];
        if (!o) continue;
        HvObject *s = (o->surface && o->surface->iosurface) ? o->surface : (o->iosurface ? o : nil);
        if (s) {
            os_unfair_lock *lk = pvg_surface_lock_ptr(s);
            os_unfair_lock_lock(lk);
            BOOL dirty = pvg_surface_stale_locked(s);
            uint64_t gen = pvg_surface_gen_locked(s);
            os_unfair_lock_unlock(lk);
            if (dirty) {
                if (!surface_readback) surface_readback = [NSMutableArray new];
                [surface_readback addObject:@[s, @(gen)]];
            }
        }
        if (!o->guest_backed || !o->host_valid) continue;
        if (!cb) cb = [queue commandBuffer];
        [self page:o toGuest:YES task:task blit:&blit commandBuffer:cb];
        o->guest_stale = NO;
    }
    [blit endEncoding];
    if (surface_readback && !cb) cb = [queue commandBuffer];
    if (!cb && surface_readback) {
        for (NSArray *pair in surface_readback) readback_iosurface(pair[0], [pair[1] unsignedLongLongValue]);
        surface_readback = nil;
    }
    if (cb) {
        HvStampGate *gate = [HvStampGate new];
        atomic_store(&gate->remaining, 1);
        HvCbStats cs = {0};
        cs.task = 0xfffffffeu; /* synchronize readback */
        pending_cb_stats = cs;
        [self commit:cb channel:0 stamp:0 complete:NO gate:gate seq:0 signal:NO readback:surface_readback];
        synced++;
        if (stall_ms > 0) atomic_fetch_add_explicit(&fps_synced, 1, memory_order_relaxed);
    }
    if (stall_ms > 0) {
        double dt = (now_seconds() - t0) * 1e3;
        if (dt >= stall_ms) pvg_stall_log("pvg-sync %.1f ms task=%u count=%u", dt, task, count);
    }
}

/* {task, count, {ref, host invalid, host valid, guest invalid, guest valid}}. */
- (void)invalidate:(const uint32_t *)a length:(uint32_t)n {
    if (n < 8 || n < 8 + a[1] * 8ull) return;
    HvTaskObjectTable *objs = [self existingTaskTable:a[0]];
    if (!objs) return;
    const uint8_t *e = (const uint8_t *)(a + 2);
    for (uint32_t i = 0; i < a[1]; i++, e += 8) {
        HvObject *o = [objs objectForRef:*(const uint32_t *)e];
        if (!o) continue;
        HvObject *s = (o->surface && o->surface->iosurface) ? o->surface : (o->iosurface ? o : nil);
        if (e[6]) {
            o->guest_stale = YES;
            if (s) pvg_surface_mark_dirty(s);
        }
        if (e[7]) {
            o->guest_stale = NO;
            if (s) pvg_surface_clear_stale_bump(s);
        }
        if (e[4]) o->host_valid = NO;
        if (e[5]) o->host_valid = YES;
    }
}

/* A record's bytes, as a pointer into the buffer's private copy. */
typedef struct {
    const uint8_t *p;
    uint32_t size;
} Rec;

#define U32(off) (*(const uint32_t *)(r.p + (off)))
#define U16(off) (*(const uint16_t *)(r.p + (off)))
#define U64(off) ({ uint64_t _v; memcpy(&_v, r.p + (off), 8); _v; })

- (id<MTLRenderCommandEncoder>)beginPass:(Rec)r task:(uint32_t)task commandBuffer:(id<MTLCommandBuffer>)cb {
    MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
#define ATTACH(a, o)                                                 \
    do {                                                             \
        a.texture = [self get:U32((o)) task:task];                   \
        a.resolveTexture = [self get:U32((o) + 4) task:task];        \
        a.level = U16((o) + 8), a.slice = U16((o) + 10);             \
        a.depthPlane = U16((o) + 12), a.resolveLevel = U16((o) + 14); \
        a.resolveSlice = U16((o) + 16), a.resolveDepthPlane = U16((o) + 18); \
        a.loadAction = (MTLLoadAction)U16((o) + 20);                 \
        a.storeAction = (MTLStoreAction)U16((o) + 22);               \
        a.storeActionOptions = U16((o) + 24);                        \
    } while (0)
    ATTACH(d.depthAttachment, 0);
    double clear_depth;
    memcpy(&clear_depth, r.p + 0x1c, 8);
    d.depthAttachment.clearDepth = clear_depth;
    ATTACH(d.stencilAttachment, 0x28);
    d.stencilAttachment.clearStencil = U32(0x44);
    for (int i = 0; i < 8; i++) {
        uint32_t o = 0x4c + (uint32_t)i * 0x3c;
        if (o + 0x3c > r.size) break;
        MTLRenderPassColorAttachmentDescriptor *c = d.colorAttachments[i];
        ATTACH(c, o);
        double col[4];
        memcpy(col, r.p + o + 0x1c, sizeof col);
        c.clearColor = MTLClearColorMake(col[0], col[1], col[2], col[3]);
    }
    /* Memoryless and resolve store actions want the matching textures; a pass with none stays dontCare. */
    for (int i = 0; i < 8; i++) {
        MTLRenderPassColorAttachmentDescriptor *c = d.colorAttachments[i];
        if (!c.texture) c.storeAction = MTLStoreActionDontCare, c.loadAction = MTLLoadActionDontCare;
        else if (!c.resolveTexture && (c.storeAction == MTLStoreActionMultisampleResolve || c.storeAction == MTLStoreActionStoreAndMultisampleResolve))
            c.storeAction = MTLStoreActionStore;
    }
    if (!d.depthAttachment.texture) d.depthAttachment.loadAction = MTLLoadActionDontCare, d.depthAttachment.storeAction = MTLStoreActionDontCare;
    if (!d.stencilAttachment.texture) d.stencilAttachment.loadAction = MTLLoadActionDontCare, d.stencilAttachment.storeAction = MTLStoreActionDontCare;
    /* After the attachments: the visibility buffer and the render target's size. */
    if (r.size >= 0x248) {
        if (U32(0x22c)) d.visibilityResultBuffer = [self get:U32(0x22c) task:task];
        uint64_t layers = U64(0x230), rw = U64(0x238), rh = U64(0x240);
        if (layers) d.renderTargetArrayLength = (NSUInteger)layers;
        if (rw) d.renderTargetWidth = (NSUInteger)rw;
        if (rh) d.renderTargetHeight = (NSUInteger)rh;
    }
    /* What came before the pass itself. */
    if (pre_raster_samples) d.defaultRasterSampleCount = pre_raster_samples;
    if (pre_imageblock) d.imageblockSampleLength = pre_imageblock;
    if (pre_threadgroup) d.threadgroupMemoryLength = pre_threadgroup;
    if (pre_tile_w) d.tileWidth = pre_tile_w, d.tileHeight = pre_tile_h;
    {   /* HV_PVG_PASSDUMP=N: the first N render pass records, raw and as read (for a guest driver whose layout differs) */
        static int left = -1;
        if (left < 0) left = getenv("HV_PVG_PASSDUMP") ? atoi(getenv("HV_PVG_PASSDUMP")) : 0;
        if (left > 0) {
            left--;
            fprintf(stderr, "passdump: size 0x%x samples %lu imageblock %lu threadgroup %lu tile %lux%lu layers %lu rt %lux%lu\n", r.size,
                    (unsigned long)d.defaultRasterSampleCount, (unsigned long)d.imageblockSampleLength, (unsigned long)d.threadgroupMemoryLength,
                    (unsigned long)d.tileWidth, (unsigned long)d.tileHeight, (unsigned long)d.renderTargetArrayLength,
                    (unsigned long)d.renderTargetWidth, (unsigned long)d.renderTargetHeight);
            for (int i = -2; i < 8; i++) {
                MTLRenderPassAttachmentDescriptor *a = i == -2 ? (MTLRenderPassAttachmentDescriptor *)d.depthAttachment
                                                      : i == -1 ? (MTLRenderPassAttachmentDescriptor *)d.stencilAttachment : d.colorAttachments[i];
                if (!a.texture) continue;
                fprintf(stderr, "passdump:   %s%d tex %lux%lu fmt %lu samples %lu type %lu usage %lu storage %lu level %lu slice %lu load %lu store %lu opts %lu resolve %s\n",
                        i == -2 ? "depth" : i == -1 ? "stencil" : "c", i < 0 ? 0 : i, (unsigned long)a.texture.width, (unsigned long)a.texture.height,
                        (unsigned long)a.texture.pixelFormat, (unsigned long)a.texture.sampleCount, (unsigned long)a.texture.textureType,
                        (unsigned long)a.texture.usage, (unsigned long)a.texture.storageMode, (unsigned long)a.level, (unsigned long)a.slice,
                        (unsigned long)a.loadAction, (unsigned long)a.storeAction, (unsigned long)a.storeActionOptions, a.resolveTexture ? "yes" : "no");
            }
            for (int i = -2; i < 8; i++) { /* a named attachment Henge has no texture for: its object table entry */
                uint32_t o = i == -2 ? 0 : i == -1 ? 0x28 : 0x4c + (uint32_t)i * 0x3c, ref = o + 4 <= r.size ? U32(o) : 0;
                if (!ref || [self get:ref task:task]) continue;
                uint64_t list = hv_pvg_lite_task_objects(lite, task);
                uint32_t e[3] = {0}, w[24] = {0};
                if (list) hv_pvg_lite_task_read(lite, task, list + (uint64_t)ref * 12, e, 12);
                uint64_t at = (uint64_t)e[2] << 32 | e[1];
                if (at) hv_pvg_lite_task_read(lite, task, at, w, sizeof w);
                fprintf(stderr, "passdump:   missing ref %u (slot %d): type %u size %u at 0x%llx:", ref, i, e[0] & 0xff, e[0] >> 8, (unsigned long long)at);
                for (int k = 0; k < 24; k++) fprintf(stderr, " %08x", w[k]);
                fprintf(stderr, "\n");
            }
            for (uint32_t o = 0; o < r.size && o < 0x260; o += 32) {
                fprintf(stderr, "passdump:   %03x:", o);
                for (uint32_t k = o; k < o + 32 && k < r.size; k += 4) fprintf(stderr, " %08x", U32(k));
                fprintf(stderr, "\n");
            }
        }
    }
    pre_raster_samples = pre_imageblock = pre_threadgroup = pre_tile_w = pre_tile_h = 0;
    /* An attachment the guest names but Henge never made (a texture from a record it doesn't know) leaves a pass with
       no attachments; with a render size and no sample count, the GPU driver aborts the whole app building it. Skip it. */
    int named = 0, made = 0;
    uint32_t rt_w = (uint32_t)d.renderTargetWidth, rt_h = (uint32_t)d.renderTargetHeight;
    for (int i = -2; i < 8; i++) {
        uint32_t o = i == -2 ? 0 : i == -1 ? 0x28 : 0x4c + (uint32_t)i * 0x3c;
        if (o + 4 > r.size || !U32(o)) continue;
        named++;
        id<MTLTexture> tex = i == -2 ? d.depthAttachment.texture : i == -1 ? d.stencilAttachment.texture : d.colorAttachments[i].texture;
        made += tex != nil;
        if (tex) {
            if (tex.width > rt_w) rt_w = (uint32_t)tex.width;
            if (tex.height > rt_h) rt_h = (uint32_t)tex.height;
        }
    }
    if (named && stall_ms > 0) {
        if (rt_w > exec_rt_w) exec_rt_w = rt_w;
        if (rt_h > exec_rt_h) exec_rt_h = rt_h;
        id<MTLTexture> c0 = d.colorAttachments[0].texture;
        if (c0) {
            snprintf(exec_pass_info, sizeof exec_pass_info, "c0:%lux%lu/f%lu/l%lu/s%lu/st%lu/u%#lx/d%d",
                     (unsigned long)c0.width, (unsigned long)c0.height, (unsigned long)c0.pixelFormat,
                     (unsigned long)d.colorAttachments[0].loadAction, (unsigned long)d.colorAttachments[0].storeAction,
                     (unsigned long)c0.storageMode, (unsigned long)c0.usage, d.depthAttachment.texture != nil);
        }
    }
    if (named && made < named) {
        static int told;
        if (told++ < 20) fprintf(stderr, "hengevm: pvg-metal: pass skipped: %d of its %d attachments were never made\n", named - made, named);
        return nil;
    }
    if (!named && !d.defaultRasterSampleCount) d.defaultRasterSampleCount = 1;
    if (tracing) {
        id<MTLTexture> c0 = d.colorAttachments[0].texture;
        MTLClearColor cc = d.colorAttachments[0].clearColor;
        HvObject *co = [self object:U32(0x4c) task:task];
        fprintf(stderr, "trace: pass c0 ref %u %lux%lu fmt %lu load %lu store %lu clear %.2f %.2f %.2f %.2f surface %s heap %d\n", U32(0x4c), (unsigned long)c0.width, (unsigned long)c0.height, (unsigned long)c0.pixelFormat, (unsigned long)d.colorAttachments[0].loadAction, (unsigned long)d.colorAttachments[0].storeAction, cc.red, cc.green, cc.blue, cc.alpha, co && co->surface ? "yes" : "no", c0.heap != nil);
    }
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
    if (!e) {
        NSMutableString *m = [NSMutableString stringWithString:@"no render encoder:"];
        for (int i = 0; i < 8; i++) {
            MTLRenderPassColorAttachmentDescriptor *c = d.colorAttachments[i];
            uint32_t ref = U32(0x4c + (uint32_t)i * 0x3c);
            if (ref) [m appendFormat:@" c%d ref %u %s %lux%lu fmt %lu load %lu store %lu usage %lu", i, ref, c.texture ? "ok" : "MISSING", (unsigned long)c.texture.width, (unsigned long)c.texture.height, (unsigned long)c.texture.pixelFormat, (unsigned long)c.loadAction, (unsigned long)c.storeAction, (unsigned long)c.texture.usage];
        }
        [m appendFormat:@" depth ref %u stencil ref %u", U32(0), U32(0x28)];
        [self complain:m];
    }
    return e;
}

/* One serialized call. Tags are the guest's. */
- (void)useHeaps:(const uint32_t *)refs count:(uint32_t)n task:(uint32_t)task encoder:(id)e stages:(int)stages {
    for (uint32_t start = 0; start < n; ) {
        id<MTLHeap> __unsafe_unretained list[64];
        NSMutableArray *keep = [NSMutableArray new];
        uint32_t have = 0;
        while (start < n && have < 64) {
            id heap = [self get:refs[start++] task:task];
            if (!heap || ![heap conformsToProtocol:@protocol(MTLHeap)]) continue;
            [keep addObject:heap];
            list[have++] = heap;
        }
        if (!have) continue;
        if (stages >= 0) [(id<MTLRenderCommandEncoder>)e useHeaps:list count:have stages:(MTLRenderStages)stages];
        else if ([e conformsToProtocol:@protocol(MTLRenderCommandEncoder)]) [(id<MTLRenderCommandEncoder>)e useHeaps:list count:have];
        else [(id<MTLComputeCommandEncoder>)e useHeaps:list count:have];
    }
}

- (void)render:(id<MTLRenderCommandEncoder>)e tag:(uint32_t)tag rec:(Rec)r task:(uint32_t)task {
    BOOL draw = tag <= 19 || tag == 28 || tag == 29 || tag == 155 || tag == 162;
    if (!pipeline_set && draw) return;
    if (tracing && draw) fprintf(stderr, "trace:  draw tag %u\n", tag);
    switch (tag) {
    case 24: { /* {fence, stages} */
        id f = [self get:U32(0) task:task];
        if (f) [e updateFence:f afterStages:(MTLRenderStages)(U32(4) & 0xffff)];
        break;
    }
    case 25: {
        id f = [self get:U32(0) task:task];
        if (f) [e waitForFence:f beforeStages:(MTLRenderStages)(U32(4) & 0xffff)];
        break;
    }
    case 27: /* {count, stages}, the heaps */
        if (r.size >= 8 + U32(0) * 4ull) [self useHeaps:(const uint32_t *)(r.p + 8) count:U32(0) task:task encoder:e stages:U32(4) & 0xffff];
        break;
    case 134: /* {count}, the heaps */
        if (r.size >= 4 + U32(0) * 4ull) [self useHeaps:(const uint32_t *)(r.p + 4) count:U32(0) task:task encoder:e stages:-1];
        break;
    case 116: { /* Metal crashes on a missing pipeline, and on drawing without one */
        HvObject *po = [self object:U32(0) task:task];
        if (po && atomic_load(&po->pipeline_state) == 1) [self waitForPipeline:po];
        id state = po ? po->object : nil;
        bound_tile = (po && po->tile_descriptor) ? po : nil;
        active_tile = bound_tile ? state : nil;
        if (state) { [e setRenderPipelineState:state]; [self notePipeName:state]; }
        pipeline_set = state != nil;
        if (tracing) fprintf(stderr, "trace:  pipeline %u %s\n", U32(0), [objc_getAssociatedObject(state, "hvname") UTF8String]);
        break;
    }
    case 125: case 110: case 157: { /* vertex, fragment, tile buffers: {index, count}, {ref, offset}... */
        uint32_t index = U32(0), count = U32(4);
        if (count > 31) break;
        __unsafe_unretained id<MTLBuffer> buffers[31];
        id strong[31];
        NSUInteger offsets[31];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 12) task:task];
            buffers[i] = strong[i];
            offsets[i] = (NSUInteger)U64(12 + i * 12);
        }
        NSRange range = NSMakeRange(index, count);
        if (tracing) for (uint32_t i = 0; i < count; i++) { /* m4 fork: what the shaders are given */
            id<MTLBuffer> bb = strong[i];
            fprintf(stderr, "trace:  %s buf %u ref %u off %lu len %lu:", tag == 125 ? "vtx" : tag == 110 ? "frag" : "tile", index + i, U32(8 + i * 12),
                    (unsigned long)offsets[i], (unsigned long)bb.length);
            if (bb && bb.storageMode != MTLStorageModePrivate && offsets[i] < bb.length) {
                const float *f = (const float *)((const uint8_t *)bb.contents + offsets[i]);
                NSUInteger nf = MIN((bb.length - offsets[i]) / 4, (NSUInteger)96);
                for (NSUInteger k = 0; k < nf; k++) fprintf(stderr, " %g", f[k]);
            }
            fprintf(stderr, "\n");
        }
        if (tag == 125) [e setVertexBuffers:buffers offsets:offsets withRange:range];
        else if (tag == 110) [e setFragmentBuffers:buffers offsets:offsets withRange:range];
        else [e setTileBuffers:buffers offsets:offsets withRange:range];
        break;
    }
    case 126: [e setVertexBufferOffset:(NSUInteger)U64(4) atIndex:U32(0)]; break;
    case 111: [e setFragmentBufferOffset:(NSUInteger)U64(4) atIndex:U32(0)]; break;
    case 114: case 161: { /* fragment, tile textures */
        uint32_t index = U32(0), count = U32(4);
        if (count > 128) break;
        __unsafe_unretained id<MTLTexture> items[128];
        id strong[128];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self sampleTexture:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        if (tracing) for (uint32_t i = 0; i < count; i++) {
            id<MTLTexture> x = strong[i];
            HvObject *xo = [self object:U32(8 + i * 4) task:task];
            fprintf(stderr, "trace:  tex %u ref %u %lux%lu fmt %lu type %u swz %d%d%d%d surface %s heap %d valid %d\n", index + i, U32(8 + i * 4), (unsigned long)x.width, (unsigned long)x.height, (unsigned long)x.pixelFormat, xo ? xo->entry[0] & 0xff : 0, x.swizzle.red, x.swizzle.green, x.swizzle.blue, x.swizzle.alpha, xo && xo->surface ? "yes" : "no", x.heap != nil, xo ? xo->host_valid : 0);
        }
        if (tag == 114) [e setFragmentTextures:items withRange:NSMakeRange(index, count)];
        else [e setTileTextures:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 112: { /* fragment samplers */
        uint32_t index = U32(0), count = U32(4);
        if (count > 16) break;
        __unsafe_unretained id<MTLSamplerState> items[16];
        id strong[16];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        [e setFragmentSamplerStates:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 117: {
        MTLScissorRect s;
        memcpy(&s, r.p, sizeof s);
        [e setScissorRect:s];
        if (tracing) fprintf(stderr, "trace:  scissor %lu %lu %lu %lu\n", (unsigned long)s.x, (unsigned long)s.y, (unsigned long)s.width, (unsigned long)s.height);
        break;
    }
    case 130: {
        MTLViewport v;
        memcpy(&v, r.p, sizeof v);
        [e setViewport:v];
        break;
    }
    case 122: { /* {ref, offset, stride} */
        id<MTLBuffer> b = [self get:U32(0) task:task];
        [e setTessellationFactorBuffer:b offset:(NSUInteger)U64(4) instanceStride:(NSUInteger)U64(12)];
        tess_factors = b != nil;
        break;
    }
    case 123: {
        float f;
        memcpy(&f, r.p, 4);
        [e setTessellationFactorScale:f];
        break;
    }
    case 104: {
        id state = [self get:U32(0) task:task];
        [e setDepthStencilState:state];
        break;
    }
    case 107: [e setCullMode:(MTLCullMode)U32(0)]; break;
    case 108: {
        float f[3];
        memcpy(f, r.p, sizeof f);
        [e setDepthBias:f[0] slopeScale:f[1] clamp:f[2]];
        break;
    }
    case 109: [e setDepthClipMode:(MTLDepthClipMode)U32(0)]; break;
    case 115: [e setFrontFacingWinding:(MTLWinding)U32(0)]; break;
    case 124: [e setTriangleFillMode:(MTLTriangleFillMode)U32(0)]; break;
    case 119: [e setStencilFrontReferenceValue:U32(0) backReferenceValue:U32(4)]; break;
    case 118: { /* a header, then the rectangles */
        uint32_t head = r.size % sizeof(MTLScissorRect), n = (r.size - head) / sizeof(MTLScissorRect);
        if (n) [e setScissorRects:(const MTLScissorRect *)(r.p + head) count:n];
        break;
    }
    case 131: {
        uint32_t head = r.size % sizeof(MTLViewport), n = (r.size - head) / sizeof(MTLViewport);
        if (n) [e setViewports:(const MTLViewport *)(r.p + head) count:n];
        break;
    }
    case 129: { /* vertex textures: {index, count}, refs */
        uint32_t index = U32(0), count = U32(4);
        if (count > 128) break;
        __unsafe_unretained id<MTLTexture> items[128];
        id strong[128];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self sampleTexture:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        [e setVertexTextures:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 127: { /* vertex samplers */
        uint32_t index = U32(0), count = U32(4);
        if (count > 16) break;
        __unsafe_unretained id<MTLSamplerState> items[16];
        id strong[16];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        [e setVertexSamplerStates:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 113: case 128: { /* samplers with LOD clamps: {index, count}, refs, minimums, maximums */
        uint32_t index = U32(0), count = U32(4);
        if (count > 16 || r.size < 8 + count * 12ull) break;
        __unsafe_unretained id<MTLSamplerState> items[16];
        id strong[16];
        float lo[16], hi[16];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 4) task:task];
            items[i] = strong[i];
            memcpy(&lo[i], r.p + 8 + count * 4 + i * 4, 4);
            memcpy(&hi[i], r.p + 8 + count * 8 + i * 4, 4);
        }
        if (tag == 113) [e setFragmentSamplerStates:items lodMinClamps:lo lodMaxClamps:hi withRange:NSMakeRange(index, count)];
        else [e setVertexSamplerStates:items lodMinClamps:lo lodMaxClamps:hi withRange:NSMakeRange(index, count)];
        break;
    }
    case 135: case 137: { /* {count, usage}, or {count, usage 16, stages 16}, then the resources */
        if (r.size < 8) break;
        uint32_t count = U32(0);
        if (r.size < 8 + (uint64_t)count * 4ull) break;
        for (uint32_t start = 0; start < count; ) {
            __unsafe_unretained id<MTLResource> items[256];
            NSMutableArray *keep = [NSMutableArray new];
            uint32_t have = 0;
            while (start < count && have < 256) {
                id x = [self get:U32(8 + start++ * 4) task:task];
                if (!x || [x conformsToProtocol:@protocol(MTLHeap)] || ![x conformsToProtocol:@protocol(MTLResource)]) continue;
                [keep addObject:x];
                items[have++] = x;
            }
            if (!have) continue;
            if (tag == 135) [e useResources:items count:have usage:(MTLResourceUsage)U32(4)];
            else [e useResources:items count:have usage:(MTLResourceUsage)U16(4) stages:(MTLRenderStages)U16(6)];
        }
        break;
    }
    case 165: { /* vertex buffers with stride: {index, count}, {ref, offset, stride}... */
        uint32_t index = U32(0), count = U32(4);
        if (count > 31 || r.size < 8 + count * 20ull) break;
        __unsafe_unretained id<MTLBuffer> buffers[31];
        id strong[31];
        NSUInteger offsets[31], strides[31];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 20) task:task];
            buffers[i] = strong[i];
            offsets[i] = (NSUInteger)U64(12 + i * 20);
            strides[i] = (NSUInteger)U64(20 + i * 20);
        }
        [e setVertexBuffers:buffers offsets:offsets attributeStrides:strides withRange:NSMakeRange(index, count)];
        break;
    }
    case 166: [e setVertexBufferOffset:(NSUInteger)U64(4) attributeStride:(NSUInteger)U64(12) atIndex:U32(0)]; break;
    case 101: {
        float c[4];
        memcpy(c, r.p, sizeof c);
        [e setBlendColorRed:c[0] green:c[1] blue:c[2] alpha:c[3]];
        break;
    }
    case 13: { /* {start 16, count 16, index ref, offset 16, instances 16, base instance 16, control points 16} */
        if (!tess_factors) break; /* Metal crashes without a factor buffer */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        [e drawPatches:U16(14) patchStart:U16(0) patchCount:U16(2) patchIndexBuffer:b patchIndexBufferOffset:U16(8) instanceCount:U16(10) baseInstance:U16(12)];
        draws++;
        break;
    }
    case 12: { /* {start 64, count 64, index ref, offset 64, instances 64, base instance 64, control points 16} */
        if (!tess_factors) break;
        id<MTLBuffer> b = [self get:U32(16) task:task];
        [e drawPatches:U16(44) patchStart:(NSUInteger)U64(0) patchCount:(NSUInteger)U64(8) patchIndexBuffer:b patchIndexBufferOffset:(NSUInteger)U64(20)
         instanceCount:(NSUInteger)U64(28) baseInstance:(NSUInteger)U64(36)];
        draws++;
        break;
    }
    case 14: { /* {start 64, count 64, patch index ref, offset 64, control point index ref, offset 64, instances 64, base instance 64, control points 16} */
        if (!tess_factors) break;
        id<MTLBuffer> patches = [self get:U32(16) task:task], points = [self get:U32(28) task:task];
        if (points) [e drawIndexedPatches:U16(56) patchStart:(NSUInteger)U64(0) patchCount:(NSUInteger)U64(8) patchIndexBuffer:patches patchIndexBufferOffset:(NSUInteger)U64(20)
                  controlPointIndexBuffer:points controlPointIndexBufferOffset:(NSUInteger)U64(32) instanceCount:(NSUInteger)U64(40) baseInstance:(NSUInteger)U64(48)];
        draws++;
        break;
    }
    case 15: { /* {start 16, count 16, patch index ref, offset 16, control point index ref, offset 16, instances 16, base instance 16, control points 16} */
        if (!tess_factors) break;
        id<MTLBuffer> patches = [self get:U32(4) task:task], points = [self get:U32(10) task:task];
        if (points) [e drawIndexedPatches:U16(20) patchStart:U16(0) patchCount:U16(2) patchIndexBuffer:patches patchIndexBufferOffset:U16(8)
                  controlPointIndexBuffer:points controlPointIndexBufferOffset:U16(14) instanceCount:U16(16) baseInstance:U16(18)];
        draws++;
        break;
    }
    case 18: { /* {patch index ref, indirect ref, patch index offset 64, indirect offset 64, control points 16} */
        if (!tess_factors) break;
        id<MTLBuffer> patches = [self get:U32(0) task:task], indirect = [self get:U32(4) task:task];
        if (indirect) [e drawPatches:U16(24) patchIndexBuffer:patches patchIndexBufferOffset:(NSUInteger)U64(8) indirectBuffer:indirect indirectBufferOffset:(NSUInteger)U64(16)];
        draws++;
        break;
    }
    case 19: { /* {patch index ref, control point index ref, indirect ref, then their three offsets, 64, and control points 16} */
        if (!tess_factors) break;
        id<MTLBuffer> patches = [self get:U32(0) task:task], points = [self get:U32(4) task:task], indirect = [self get:U32(8) task:task];
        if (points && indirect) [e drawIndexedPatches:U16(36) patchIndexBuffer:patches patchIndexBufferOffset:(NSUInteger)U64(12) controlPointIndexBuffer:points
                                controlPointIndexBufferOffset:(NSUInteger)U64(20) indirectBuffer:indirect indirectBufferOffset:(NSUInteger)U64(28)];
        draws++;
        break;
    }
    case 1: /* {primitive, start 16, count 16} */
        [e drawPrimitives:(MTLPrimitiveType)U32(0) vertexStart:U16(4) vertexCount:U16(6)];
        draws++;
        break;
    case 3: /* {start, count, instances, primitive} */
        [e drawPrimitives:(MTLPrimitiveType)U16(6) vertexStart:U16(0) vertexCount:U16(2) instanceCount:U16(4)];
        draws++;
        break;
    case 7: { /* {primitive, index type, ref, count, offset} */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:U16(8) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:U16(10)];
        draws++;
        break;
    }
    case 6: {
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:(NSUInteger)U64(8) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:(NSUInteger)U64(16)];
        draws++;
        break;
    }
    case 9: { /* {primitive, index type, ref, count 16, offset 16, instances 16} */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:U16(8) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:U16(10) instanceCount:U16(12)];
        draws++;
        break;
    }
    case 8: { /* {primitive, index type, ref, count 64, offset 64, instances 64} */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:(NSUInteger)U64(8) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:(NSUInteger)U64(16) instanceCount:(NSUInteger)U64(24)];
        draws++;
        break;
    }
    case 0: /* {primitive 32, start 64, count 64} */
        [e drawPrimitives:(MTLPrimitiveType)U32(0) vertexStart:(NSUInteger)U64(4) vertexCount:(NSUInteger)U64(12)];
        draws++;
        break;
    case 2: /* {start 64, count 64, instances 64, primitive} */
        [e drawPrimitives:(MTLPrimitiveType)U16(24) vertexStart:(NSUInteger)U64(0) vertexCount:(NSUInteger)U64(8) instanceCount:(NSUInteger)U64(16)];
        draws++;
        break;
    case 4: /* {start 64, count 64, instances 64, base instance 64, primitive} */
        [e drawPrimitives:(MTLPrimitiveType)U16(32) vertexStart:(NSUInteger)U64(0) vertexCount:(NSUInteger)U64(8) instanceCount:(NSUInteger)U64(16) baseInstance:(NSUInteger)U64(24)];
        draws++;
        break;
    case 5: /* {start, count, instances, base instance, primitive}, all 16 */
        [e drawPrimitives:(MTLPrimitiveType)U16(8) vertexStart:U16(0) vertexCount:U16(2) instanceCount:U16(4) baseInstance:U16(6)];
        draws++;
        break;
    case 10: case 28: { /* {primitive, index type, ref, offset 64, count 64, instances 64, base vertex 64, base instance 64} */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:(NSUInteger)U64(16) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:(NSUInteger)U64(8)
                          instanceCount:(NSUInteger)U64(24) baseVertex:(NSInteger)U64(32) baseInstance:(NSUInteger)U64(40)];
        draws++;
        break;
    }
    case 11: case 29: { /* {primitive, index type, ref, offset 16, count 16, instances 16, base vertex 16, base instance 16}; 29's base vertex can be negative */
        id<MTLBuffer> b = [self get:U32(4) task:task];
        NSInteger base_vertex = tag == 29 ? (NSInteger)(int16_t)U16(14) : (NSInteger)U16(14);
        if (b) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexCount:U16(10) indexType:(MTLIndexType)U16(2) indexBuffer:b indexBufferOffset:U16(8)
                          instanceCount:U16(12) baseVertex:base_vertex baseInstance:U16(16)];
        draws++;
        break;
    }
    case 16: { /* {ref, primitive 16, 2 unused, offset 64} */
        id<MTLBuffer> b = [self get:U32(0) task:task];
        if (b) [e drawPrimitives:(MTLPrimitiveType)U16(4) indirectBuffer:b indirectBufferOffset:(NSUInteger)U64(8)];
        draws++;
        break;
    }
    case 17: { /* {primitive, index type, index ref, indirect ref, index offset 64, indirect offset 64} */
        id<MTLBuffer> index = [self get:U32(4) task:task], indirect = [self get:U32(8) task:task];
        if (index && indirect) [e drawIndexedPrimitives:(MTLPrimitiveType)U16(0) indexType:(MTLIndexType)U16(2) indexBuffer:index indexBufferOffset:(NSUInteger)U64(12)
                                          indirectBuffer:indirect indirectBufferOffset:(NSUInteger)U64(20)];
        draws++;
        break;
    }
    case 154: { /* {count, then a viewport and a render target offset for each view} */
        uint32_t count = U32(0);
        MTLVertexAmplificationViewMapping views[8];
        if (count == 0 || count > 8 || r.size < 4 + count * 8ull || ![e.device supportsVertexAmplificationCount:count]) break;
        for (uint32_t i = 0; i < count; i++) {
            views[i].viewportArrayIndexOffset = U32(4 + i * 8);
            views[i].renderTargetArrayIndexOffset = U32(8 + i * 8);
        }
        [e setVertexAmplificationCount:count viewMappings:views];
        break;
    }
    case 155: {
        MTLSize s;
        memcpy(&s, r.p, sizeof s);
        if (![self prepareTileGroup:s encoder:e]) break;
        [e dispatchThreadsPerTile:s];
        break;
    }
    case 162: { /* threads per tile, then a tile region */
        MTLSize s;
        MTLRegion region;
        memcpy(&s, r.p, sizeof s);
        memcpy(&region, r.p + sizeof s, sizeof region);
        if (![self prepareTileGroup:s encoder:e]) break;
        SEL sel = sel_registerName("dispatchThreadsPerTile:inRegion:");
        if ([(id)e respondsToSelector:sel]) ((void (*)(id, SEL, MTLSize, MTLRegion))objc_msgSend)(e, sel, s, region);
        else [e dispatchThreadsPerTile:s];
        break;
    }
    case 164: { /* where to write the tile size: {buffer ref, offset} */
        if (r.size < 12) break;
        HvObject *o = [self object:U32(0) task:task];
        if (o) refresh_pages(self, task, o);
        uint64_t off = U64(4);
        if (o && o->mapped && off <= o->length && o->length - off >= 4) {
            uint16_t dims[2] = {(uint16_t)e.tileWidth, (uint16_t)e.tileHeight};
            memcpy(o->mapped + off, dims, 4);
        }
        break;
    }
    default:
        [self complain:[NSString stringWithFormat:@"render command %u (%u bytes) skipped", tag, r.size]];
        break;
    }
}

/* Same as prepareComputeGroup, for tile render pipelines (e.g. QuartzCore's
   tile_simd_blur_15/19/23 on M1): the default compiled tile pipeline can have
   a maxTotalThreadsPerThreadgroup of 448-640 while the guest dispatches 32x32
   (1024) threads per tile, causing the blur pass to be silently skipped and
   leaving unblurred text ghosting in the menu bar shadow. */
- (BOOL)prepareTileGroup:(MTLSize)group encoder:(id<MTLRenderCommandEncoder>)encoder {
    if (!bound_tile) return YES;
    NSUInteger xy, threads;
    if (__builtin_mul_overflow(group.width, group.height, &xy) ||
        __builtin_mul_overflow(xy, group.depth, &threads) || !threads) return NO;
    id<MTLRenderPipelineState> state = bound_tile->object;
    if (threads > state.maxTotalThreadsPerThreadgroup) {
        MTLTileRenderPipelineDescriptor *original = bound_tile->tile_descriptor;
        MTLSize limit = device.maxThreadsPerThreadgroup;
        if (!original || group.width > limit.width || group.height > limit.height || group.depth > limit.depth ||
            (original.maxTotalThreadsPerThreadgroup && threads > original.maxTotalThreadsPerThreadgroup)) return NO;
        NSNumber *key = @(threads);
        state = bound_tile->tile_variants[key];
        if (!state) {
            MTLTileRenderPipelineDescriptor *desc = [original copy];
            desc.maxTotalThreadsPerThreadgroup = threads;
            NSError *error = nil;
            state = [device newRenderPipelineStateWithTileDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
            if (!state || state.maxTotalThreadsPerThreadgroup < threads)
                [self complain:[NSString stringWithFormat:@"tile %@ cannot run %lu threads per tile: %@",
                                desc.tileFunction.name, (unsigned long)threads, error.localizedDescription ?: @"host pipeline limit"]];
            if (!state) return NO;
            if (!bound_tile->tile_variants) bound_tile->tile_variants = [NSMutableDictionary dictionary];
            bound_tile->tile_variants[key] = state;
        }
        if (state.maxTotalThreadsPerThreadgroup < threads) return NO;
    }
    if (state != active_tile) {
        [encoder setRenderPipelineState:state];
        active_tile = state;
    }
    return YES;
}

/* The guest can dispatch a legal 32x32 group even when the host compiler's
   default register allocation only allows a smaller group for this function.
   The M1 then leaves the target untouched. Request the actual group size
   from the compiler, preserving the guest kernel, constants and grid. */
- (BOOL)prepareComputeGroup:(MTLSize)group encoder:(id<MTLComputeCommandEncoder>)encoder {
    NSUInteger xy, threads;
    if (!bound_compute || __builtin_mul_overflow(group.width, group.height, &xy) ||
        __builtin_mul_overflow(xy, group.depth, &threads) || !threads) return NO;
    id<MTLComputePipelineState> state = bound_compute->object;
    if (threads > state.maxTotalThreadsPerThreadgroup) {
        MTLComputePipelineDescriptor *original = bound_compute->compute_descriptor;
        MTLSize limit = device.maxThreadsPerThreadgroup;
        if (!original || group.width > limit.width || group.height > limit.height || group.depth > limit.depth ||
            (original.maxTotalThreadsPerThreadgroup && threads > original.maxTotalThreadsPerThreadgroup)) return NO;

        NSNumber *key = @(threads);
        state = bound_compute->compute_variants[key];
        if (!state) {
            MTLComputePipelineDescriptor *desc = [original copy];
            desc.maxTotalThreadsPerThreadgroup = threads;
            NSError *error = nil;
            state = [device newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&error];
            if (!state || state.maxTotalThreadsPerThreadgroup < threads)
                [self complain:[NSString stringWithFormat:@"compute %@ cannot run %lu threads per group: %@",
                                desc.computeFunction.name, (unsigned long)threads, error.localizedDescription ?: @"host pipeline limit"]];
            if (!state) return NO; /* A compiler error can be transient. Retry on the next dispatch. */
            if (!bound_compute->compute_variants) bound_compute->compute_variants = [NSMutableDictionary dictionary];
            bound_compute->compute_variants[key] = state;
        }
        if (state.maxTotalThreadsPerThreadgroup < threads) return NO;
    }
    if (state != active_compute) {
        [encoder setComputePipelineState:state];
        active_compute = state;
    }
    return YES;
}

/* Compute calls. Tags start at 200. */
- (void)compute:(id<MTLComputeCommandEncoder>)e tag:(uint32_t)tag rec:(Rec)r task:(uint32_t)task {
    if (!pipeline_set && (tag == 200 || tag == 202)) return;
    switch (tag) {
    case 209: {
        MTLRegion region;
        if (r.size >= sizeof region) {
            memcpy(&region, r.p, sizeof region);
            [e setStageInRegion:region];
        }
        break;
    }
    case 214: /* barriers: encoders here are in order, and each exec is waited for */
    case 215:
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        break;
    case 212: {
        id f = [self get:U32(0) task:task];
        if (f) [e updateFence:f];
        break;
    }
    case 213: {
        id f = [self get:U32(0) task:task];
        if (f) [e waitForFence:f];
        break;
    }
    case 208: {
        bound_compute = [self object:U32(0) task:task];
        if (bound_compute && atomic_load(&bound_compute->pipeline_state) == 1) [self waitForPipeline:bound_compute];
        id state = bound_compute ? bound_compute->object : nil;
        active_compute = state;
        if (state) { [e setComputePipelineState:state]; [self notePipeName:state]; }
        pipeline_set = state != nil;
        if (tracing) fprintf(stderr, "trace:  pipeline %u %s\n", U32(0), [objc_getAssociatedObject(state, "hvname") UTF8String]);
        break;
    }
    case 203: {
        uint32_t index = U32(0), count = U32(4);
        if (count > 31) break;
        __unsafe_unretained id<MTLBuffer> buffers[31];
        id strong[31];
        NSUInteger offsets[31];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 12) task:task];
            buffers[i] = strong[i];
            offsets[i] = (NSUInteger)U64(12 + i * 12);
        }
        if (tracing) for (uint32_t i = 0; i < count; i++) {
            id<MTLBuffer> x = strong[i];
            fprintf(stderr, "trace:  cbuf %u ref %u off %lu len %lu:", index + i, U32(8 + i * 12), (unsigned long)offsets[i], (unsigned long)x.length);
            if (x && x.storageMode != MTLStorageModePrivate && offsets[i] < x.length)
                for (NSUInteger k = 0; k < 96 && offsets[i] + k + 4 <= x.length; k += 4)
                    fprintf(stderr, " %08x", *(uint32_t *)((uint8_t *)x.contents + offsets[i] + k));
            fprintf(stderr, "\n");
        }
        [e setBuffers:buffers offsets:offsets withRange:NSMakeRange(index, count)];
        break;
    }
    case 207:
        if (tracing) fprintf(stderr, "trace:  cbuf %u offset now %llu\n", U32(0), (unsigned long long)U64(4));
        [e setBufferOffset:(NSUInteger)U64(4) atIndex:U32(0)];
        break;
    case 206: {
        uint32_t index = U32(0), count = U32(4);
        if (count > 128) break;
        __unsafe_unretained id<MTLTexture> items[128];
        id strong[128];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self sampleTexture:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        if (tracing) for (uint32_t i = 0; i < count; i++) {
            id<MTLTexture> x = strong[i];
            HvObject *xo = [self object:U32(8 + i * 4) task:task];
            fprintf(stderr, "trace:  ctex %u ref %u %lux%lu fmt %lu type %u surface %s\n", index + i, U32(8 + i * 4), (unsigned long)x.width,
                    (unsigned long)x.height, (unsigned long)x.pixelFormat, xo ? xo->entry[0] & 0xff : 0, xo && xo->surface ? "yes" : "no");
        }
        [e setTextures:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 204: {
        uint32_t index = U32(0), count = U32(4);
        if (count > 16) break;
        __unsafe_unretained id<MTLSamplerState> items[16];
        id strong[16];
        for (uint32_t i = 0; i < count; i++) {
            strong[i] = [self get:U32(8 + i * 4) task:task];
            items[i] = strong[i];
        }
        [e setSamplerStates:items withRange:NSMakeRange(index, count)];
        break;
    }
    case 211: [e setThreadgroupMemoryLength:(NSUInteger)U64(0) atIndex:U32(8)]; break;
    case 200: case 202: {
        MTLSize a, b;
        if (r.size < sizeof a + sizeof b) { skipped_compute++; break; }
        memcpy(&a, r.p, sizeof a), memcpy(&b, r.p + sizeof a, sizeof b);
        if (![self prepareComputeGroup:b encoder:e]) { skipped_compute++; break; }
        if (tracing) fprintf(stderr, "trace:  dispatch %u %lux%lux%lu by %lux%lux%lu\n", tag, (unsigned long)a.width, (unsigned long)a.height,
                             (unsigned long)a.depth, (unsigned long)b.width, (unsigned long)b.height, (unsigned long)b.depth);
        if (tag == 200) [e dispatchThreadgroups:a threadsPerThreadgroup:b];
        else [e dispatchThreads:a threadsPerThreadgroup:b];
        if (stall_ms > 0) exec_computes++;
        break;
    }
    case 216: /* {width, height} of the imageblock, 32x32 from macOS 27's glass and blur kernels: without it their
                 imageblock memory is undefined, and toolbars came out black with coloured blocks */
        if (r.size >= 8 && U32(0) && U32(4) && U32(0) <= 256 && U32(4) <= 256) [e setImageblockWidth:U32(0) height:U32(4)];
        break;
    case 219: /* not a command the framework knows either, though the guest sends it */
        break;
    default:
        [self complain:[NSString stringWithFormat:@"compute command %u (%u bytes) skipped", tag, r.size]];
        break;
    }
}

/* Blit calls. Tags start at 300. */
- (void)blit:(id<MTLBlitCommandEncoder>)e tag:(uint32_t)tag rec:(Rec)r task:(uint32_t)task {
    switch (tag) {
    case 316: {
        id f = [self get:U32(0) task:task];
        if (f) [e updateFence:f];
        break;
    }
    case 317: {
        id f = [self get:U32(0) task:task];
        if (f) [e waitForFence:f];
        break;
    }
    case 300: { /* buffer to texture */
        id<MTLBuffer> b = [self get:U32(0) task:task];
        id<MTLTexture> t = [self get:U32(4) task:task];
        if (!b || !t) break;
        MTLSize size;
        MTLOrigin origin;
        memcpy(&size, r.p + 0x20, sizeof size), memcpy(&origin, r.p + 0x38, sizeof origin);
        [e copyFromBuffer:b sourceOffset:(NSUInteger)U64(8) sourceBytesPerRow:(NSUInteger)U64(0x10) sourceBytesPerImage:(NSUInteger)U64(0x18) sourceSize:size
                toTexture:t destinationSlice:U16(0x50) destinationLevel:U16(0x52) destinationOrigin:origin options:(MTLBlitOption)U32(0x54)];
        break;
    }
    case 301: { /* buffer to buffer */
        id<MTLBuffer> a = [self get:U32(0) task:task], b = [self get:U32(4) task:task];
        if (a && b) [e copyFromBuffer:a sourceOffset:(NSUInteger)U64(8) toBuffer:b destinationOffset:(NSUInteger)U64(0x10) size:(NSUInteger)U64(0x18)];
        break;
    }
    case 302: { /* texture to buffer */
        id<MTLTexture> t = [self get:U32(0) task:task];
        id<MTLBuffer> b = [self get:U32(4) task:task];
        if (!b || !t) break;
        MTLOrigin origin;
        MTLSize size;
        memcpy(&origin, r.p + 8, sizeof origin), memcpy(&size, r.p + 0x20, sizeof size);
        [e copyFromTexture:t sourceSlice:U16(0x50) sourceLevel:U16(0x52) sourceOrigin:origin sourceSize:size toBuffer:b
            destinationOffset:(NSUInteger)U64(0x38) destinationBytesPerRow:(NSUInteger)U64(0x40) destinationBytesPerImage:(NSUInteger)U64(0x48) options:(MTLBlitOption)U16(0x54)];
        break;
    }
    case 303: { /* texture to texture */
        id<MTLTexture> a = [self get:U32(0) task:task], b = [self get:U32(4) task:task];
        if (!a || !b) break;
        MTLOrigin from, to;
        MTLSize size;
        memcpy(&from, r.p + 8, sizeof from), memcpy(&size, r.p + 0x20, sizeof size), memcpy(&to, r.p + 0x38, sizeof to);
        [e copyFromTexture:a sourceSlice:U16(0x50) sourceLevel:U16(0x52) sourceOrigin:from sourceSize:size
                 toTexture:b destinationSlice:U16(0x54) destinationLevel:U16(0x56) destinationOrigin:to];
        break;
    }
    case 306: { /* fill: {ref, location, length, value} */
        id<MTLBuffer> b = [self get:U32(0) task:task];
        if (b) [e fillBuffer:b range:NSMakeRange((NSUInteger)U64(4), (NSUInteger)U64(12)) value:r.p[20]];
        break;
    }
    case 307: {
        id<MTLTexture> t = [self get:U32(0) task:task];
        if (t) [e generateMipmapsForTexture:t];
        break;
    }
    case 308: case 309: case 310: case 311: case 314: case 315: /* hints, and syncing memory Apple GPUs share */
        break;
    default:
        [self complain:[NSString stringWithFormat:@"blit command %u (%u bytes) skipped", tag, r.size]];
        break;
    }
}

/* What the guest asks about objects, answered in its own buffers: tags start at
   450, {ref, buffer ref, offset}. The guest's Metal puts these real host values
   into its argument buffers. */
- (void)info:(uint32_t)tag rec:(Rec)r task:(uint32_t)task {
    if (r.size < 16) return;
    uint32_t ref = U32(0), bufref = U32(4);
    uint64_t off = U64(8);
    if (tag == 451 || tag == 469) { /* how big a texture would be in a heap: {description, buffer ref, offset} */
        uint32_t at = tag == 451 ? 0x20 : 0x28;
        if (r.size < at + 12) return;
        MTLTextureDescriptor *t = tag == 451 ? descriptor_v1(r.p) : descriptor_v2(r.p);
        HvObject *to = [self object:U32(at) task:task];
        if (to) refresh_pages(self, task, to);
        uint64_t where = U64(at + 4);
        if (!to || !to->mapped || where > to->length || to->length - where < 16) { [self complain:@"heap size query: no buffer"]; return; }
        MTLSizeAndAlign sa = [device heapTextureSizeAndAlignWithDescriptor:t];
        uint64_t v[2] = {sa.size, sa.align};
        memcpy(to->mapped + where, v, 16);
        return;
    }
    if (tag == 460) { /* an object's identifier: {ref, kind, buffer ref, offset} */
        if (r.size < 20) return;
        bufref = U32(8);
        off = U64(12);
    }
    HvObject *to = [self object:bufref task:task];
    if (to) refresh_pages(self, task, to);
    uint8_t *out = to && to->mapped && off <= to->length && to->length - off >= 28 ? to->mapped + off : NULL;
    id obj = [self get:ref task:task];
    if (!out || !obj) {
        [self complain:[NSString stringWithFormat:@"info %u: ref %u buffer %u (%s, %llu bytes) offset %llu: %s", tag, ref, bufref,
                        !to ? "unknown" : to->mapped ? "mapped" : "not mapped", to ? to->length : 0, off, out ? "no object" : "no buffer"]];
        return;
    }
    SEL index_sel = sel_registerName("resourceIndex");
    uint64_t index = [obj respondsToSelector:index_sel] ? ((uint64_t (*)(id, SEL))objc_msgSend)(obj, index_sel) : 0;
    switch (tag) {
    case 460: {
        SEL sel = sel_registerName("uniqueIdentifier");
        uint64_t v = [obj respondsToSelector:sel] ? ((uint64_t (*)(id, SEL))objc_msgSend)(obj, sel) : (uint64_t)(uintptr_t)obj;
        memcpy(out, &v, 8);
        break;
    }
    case 457: { /* render pipeline: {max threads, imageblock length, tile match, indirect} */
        id<MTLRenderPipelineState> p = obj;
        uint32_t v[2] = {(uint32_t)p.maxTotalThreadsPerThreadgroup, (uint32_t)p.imageblockSampleLength};
        memcpy(out, v, 8);
        out[8] = p.threadgroupSizeMatchesTileSize, out[9] = p.supportIndirectCommandBuffers;
        break;
    }
    case 450: { /* compute pipeline */
        id<MTLComputePipelineState> p = obj;
        uint64_t v[3] = {p.maxTotalThreadsPerThreadgroup, p.threadExecutionWidth, p.staticThreadgroupMemoryLength};
        memcpy(out, v, 24);
        out[24] = p.supportIndirectCommandBuffers;
        break;
    }
    case 463: { /* heap: where the whole of it is */
        id<MTLHeap> h = obj;
        HvObject *ho = [self object:ref task:task];
        uint64_t a = ho && ho->heap_whole ? ho->heap_whole.gpuAddress : 0;
        (void)h;
        memcpy(out, &a, 8);
        break;
    }
    case 461: { /* buffer */
        uint64_t a = [(id<MTLBuffer>)obj gpuAddress];
        memcpy(out, &a, 8);
        break;
    }
    case 462: case 464: case 466: case 467: case 468: { /* texture, sampler, render, compute, depth-stencil */
        if (tag == 462 && video_budget) {
            HvObject *texture = [self object:ref task:task];
            HvObject *surface = texture ? texture->surface : nil;
            /* Argument buffers can refer to the original Metal texture without a direct bind. */
            if (surface && surface->plane_state) surface->plane_state->exported_texture_id = YES;
        }
        MTLResourceID id_ = ((MTLResourceID (*)(id, SEL))objc_msgSend)(obj, @selector(gpuResourceID));
        memcpy(out, &id_, 8);
        memcpy(out + 8, &index, 8);
        break;
    }
    default:
        [self complain:[NSString stringWithFormat:@"info command %u (%u bytes) skipped", tag, r.size]];
        break;
    }
}

/* One exec: {task, resources, buffers}, {ref, flags} per resource, {offset, length} per buffer. */
/* Give back the ready prefix of the commit-order stamp list. */
- (void)drainStamps {
    os_unfair_lock_lock(&stamp_lock);
    HvPvgLite *l = lite;
    /* Deliver while holding the lock: two threads that each popped a ready prefix could
       otherwise store a later stamp and then an earlier one, and the guest would think the
       later work is undone. A head index keeps a long queue O(1) per stamp; the array is
       emptied or compacted once its ready prefix grows. */
    NSUInteger n = stamp_gates.count;
    while (stamp_head < n && stamp_gates[stamp_head]->ready) {
        HvStampGate *g = stamp_gates[stamp_head++];
        if (g->complete && l) hv_pvg_lite_complete(l, g->channel, g->stamp);
    }
    if (stamp_head == n) {
        [stamp_gates removeAllObjects];
        stamp_head = 0;
    } else if (stamp_head >= 256) {
        [stamp_gates removeObjectsInRange:NSMakeRange(0, stamp_head)];
        stamp_head = 0;
    }
    os_unfair_lock_unlock(&stamp_lock);
}

- (void)gateDone:(HvStampGate *)g {
    if (atomic_fetch_sub(&g->remaining, 1) - 1 != 0) return;
    os_unfair_lock_lock(&stamp_lock);
    g->ready = YES;
    os_unfair_lock_unlock(&stamp_lock);
    [self drainStamps];
}

static BOOL hv_has_seq_le(NSArray<NSNumber *> *seqs, uint64_t upto) {
    for (NSNumber *n in seqs)
        if (n.unsignedLongLongValue <= upto) return YES;
    return NO;
}

- (void)signalGpuEventLocked:(uint64_t)value {
    if (!gpu_event || !value || value <= event_signaled) return;
    event_signaled = value;
    [gpu_event setSignaledValue:value];
}

- (void)signalGpuEvent:(uint64_t)value {
    if (!gpu_event || !value) return;
    os_unfair_lock_lock(&fence_lock);
    [self signalGpuEventLocked:value];
    os_unfair_lock_unlock(&fence_lock);
}

/* Swap and unmap fences wait for the GPU command buffers (and for unmap, any IOSurface
   readbacks) committed before them. Fired from completion handlers and readback completion. */
- (void)fireFencesUpTo:(uint64_t)done {
    NSMutableArray<HvFenceRecord *> *fire = nil;
    os_unfair_lock_lock(&fence_lock);
    for (NSUInteger i = 0; i < fence_waits.count; ) {
        HvFenceRecord *f = fence_waits[i];
        BOOL ready = f->upto_cb <= done && (!f->is_unmap || !hv_has_seq_le(rb_pending_seqs, f->upto_cb));
        if (ready) {
            if (!fire) fire = [NSMutableArray new];
            [fire addObject:f];
            [fence_waits removeObjectAtIndex:i];
        } else {
            i++;
        }
    }
    for (HvFenceRecord *f in fire) {
        if (!f->is_unmap && f->value) [self signalGpuEventLocked:f->value];
    }
    os_unfair_lock_unlock(&fence_lock);
    for (HvFenceRecord *f in fire) {
        if (f->is_unmap) {
            if (f->onDone) f->onDone();
            continue;
        }
        if (f->gate) [self gateDone:f->gate];
        if (completions) dispatch_group_leave(completions);
    }
}

/* ready: the command never had GPU work of its own (a stamp behind an empty queue), so it
   only waits for earlier list entries. */
- (void)registerGate:(HvStampGate *)g ready:(BOOL)readyNow {
    os_unfair_lock_lock(&stamp_lock);
    if (!stamp_gates) stamp_gates = [NSMutableArray new];
    g->ready = readyNow;
    [stamp_gates addObject:g];
    os_unfair_lock_unlock(&stamp_lock);
    if (readyNow) [self drainStamps];
}

- (void)startCommitQueue {
    if (commit_queue) return;
    commit_lock = OS_UNFAIR_LOCK_INIT;
    fence_lock = OS_UNFAIR_LOCK_INIT;
    if (!pending_commits) pending_commits = [NSMutableArray new];
    if (!rb_pending_seqs) rb_pending_seqs = [NSMutableArray new];
    pending_head = 0;
    if (!pending_wake) pending_wake = dispatch_semaphore_create(0);
    if (!inflight_wake) inflight_wake = dispatch_semaphore_create(0);
    if (pending_max <= 0) pending_max = 64;
    commit_queue = dispatch_queue_create("hengevm.pvg.commit",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
}

/* Append an already-encoded item to the commit FIFO. The worker only waits here when the
   bounded encoded-backlog queue itself is full; it never waits for a GPU completion slot. */
- (void)enqueueCommitItem:(HvCommitItem *)item {
    [self startCommitQueue];
    if (!item->fenceOnly && completions) dispatch_group_enter(completions);
    double wait0 = stall_ms > 0 ? now_seconds() : 0;
    int max = pending_max;
    uint64_t pbudget = item->cb ? pending_tex_budget : 0;
    uint64_t abudget = item->cb ? active_tex_budget : 0;
    if (max > 0 || pbudget || abudget) {
        int waited_tex = 0;
        while (!atomic_load(&stopping)) {
            int over_cnt = max > 0 && atomic_load(&pending_count) >= max;
            int over_pbytes = pbudget && atomic_load(&pending_count) > 0 &&
                              atomic_load(&pending_tex_bytes) >= pbudget;
            int over_abytes = abudget && atomic_load(&inflight) >= 2 &&
                              atomic_load(&active_tex_bytes) >= abudget;
            if (!over_cnt && !over_pbytes && !over_abytes) break;
            if (over_pbytes || over_abytes) waited_tex = 1;
            dispatch_semaphore_wait(pending_wake, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_MSEC));
        }
        if (waited_tex) atomic_fetch_add_explicit(&pending_tex_waits, 1, memory_order_relaxed);
        if (wait0) {
            double dt = (now_seconds() - wait0) * 1e3;
            if (dt >= stall_ms) {
                atomic_fetch_add(&pending_waits, 1);
                pvg_stall_log("pvg-encode-wait %.1f ms ch=%u stamp=%u pending=%d limit=%d ptex=%.0fM atex=%.0fM",
                              dt, item->channel, item->stamp, atomic_load(&pending_count), max,
                              (double)atomic_load(&pending_tex_bytes) / 1048576.0,
                              (double)atomic_load(&active_tex_bytes) / 1048576.0);
            }
        }
    }
    item->enqueued_ns = now_ns();
    os_unfair_lock_lock(&commit_lock);
    if (item->cb)
        item->enc_seq = atomic_fetch_add_explicit(&hv_global_enc_seq, 1, memory_order_release) + 1;
    [pending_commits addObject:item];
    int pc = atomic_fetch_add(&pending_count, 1) + 1;
    if (item->tex_bytes) {
        atomic_fetch_add(&pending_tex_bytes, item->tex_bytes);
        atomic_fetch_add(&active_tex_bytes, item->tex_bytes);
    }
    int peak = atomic_load(&pending_peak);
    while (pc > peak && !atomic_compare_exchange_weak(&pending_peak, &peak, pc)) {}
    if (stall_ms > 0) {
        int fp = atomic_load_explicit(&fps_pend_max, memory_order_relaxed);
        while (pc > fp && !atomic_compare_exchange_weak_explicit(&fps_pend_max, &fp, pc, memory_order_relaxed, memory_order_relaxed)) {}
    }
    os_unfair_lock_unlock(&commit_lock);
    dispatch_async(commit_queue, ^{ [self drainPendingCommits]; });
}

/* Runs only on commit_queue. Commits FIFO items while inflight is below the configured
   limit, and resolves ordering-only fences once all earlier committed work has finished. */
- (void)drainPendingCommits {
    if (!commit_queue) return;
    atomic_fetch_add(&commit_busy, 1);
    for (;;) { @autoreleasepool {
        HvCommitItem *it = nil;
        int qdepth = 0;
        BOOL noGpu = NO, fenceOnly = NO, fence = NO;
        os_unfair_lock_lock(&commit_lock);
        if (pending_head >= pending_commits.count) {
            if (pending_head) { [pending_commits removeAllObjects]; pending_head = 0; }
            os_unfair_lock_unlock(&commit_lock);
            break;
        }
        HvCommitItem *head = pending_commits[pending_head];
        if (head->fenceOnly) {
            fenceOnly = YES; /* waits only for upto_cb and earlier readbacks, never stalls newer CBs */
        } else if (head->cb == nil && head->signalEvent) {
            fence = YES; /* shared-event signal after all earlier CBs finish */
        } else if (head->cb == nil && !head->signalEvent) {
            noGpu = YES;
        } else {
            int limit = atomic_load(&inflight_limit);
            if (limit > 0 && atomic_load(&inflight) >= limit) {
                os_unfair_lock_unlock(&commit_lock);
                break;
            }
            qdepth = atomic_fetch_add(&inflight, 1) + 1;
            int peak = atomic_load(&inflight_peak);
            while (qdepth > peak && !atomic_compare_exchange_weak(&inflight_peak, &peak, qdepth)) {}
            if (stall_ms > 0) {
                int fi = atomic_load_explicit(&fps_inf_max, memory_order_relaxed);
                while (qdepth > fi && !atomic_compare_exchange_weak_explicit(&fps_inf_max, &fi, qdepth, memory_order_relaxed, memory_order_relaxed)) {}
            }
        }
        it = head;
        pending_commits[pending_head] = (id)[NSNull null];
        pending_head++;
        atomic_fetch_sub(&pending_count, 1);
        if (head->tex_bytes) atomic_fetch_sub(&pending_tex_bytes, head->tex_bytes);
        if (pending_head == pending_commits.count) {
            [pending_commits removeAllObjects];
            pending_head = 0;
        } else if (pending_head >= 128) {
            [pending_commits removeObjectsInRange:NSMakeRange(0, pending_head)];
            pending_head = 0;
        }
        os_unfair_lock_unlock(&commit_lock);
        dispatch_semaphore_signal(pending_wake);
        if (fenceOnly) {
            if (it->tex_bytes) atomic_fetch_sub(&active_tex_bytes, it->tex_bytes);
            uint64_t upto = atomic_load(&guest_cb_seq);
            BOOL ready = NO;
            os_unfair_lock_lock(&fence_lock);
            ready = upto <= atomic_load(&cb_done_seq) && !hv_has_seq_le(rb_pending_seqs, upto);
            if (!ready) {
                HvFenceRecord *f = [HvFenceRecord new];
                f->upto_cb = upto;
                f->is_unmap = YES;
                f->onDone = it->onDone;
                if (!fence_waits) fence_waits = [NSMutableArray new];
                [fence_waits addObject:f];
            }
            os_unfair_lock_unlock(&fence_lock);
            if (ready) {
                if (it->onDone) it->onDone();
            } else {
                [self fireFencesUpTo:atomic_load(&cb_done_seq)];
            }
            continue;
        }
        if (fence) {
            if (it->tex_bytes) atomic_fetch_sub(&active_tex_bytes, it->tex_bytes);
            uint64_t upto = atomic_load(&guest_cb_seq);
            if (upto <= atomic_load(&cb_done_seq) || atomic_load(&inflight) == 0) {
                if (it->signalEvent && it->submitSeq && gpu_event) [self signalGpuEvent:it->submitSeq];
                if (it->gate) [self gateDone:it->gate];
                if (completions) dispatch_group_leave(completions);
            } else {
                HvFenceRecord *f = [HvFenceRecord new];
                f->upto_cb = upto, f->value = it->submitSeq, f->gate = it->gate;
                os_unfair_lock_lock(&fence_lock);
                if (!fence_waits) fence_waits = [NSMutableArray new];
                [fence_waits addObject:f];
                BOOL ready = f->upto_cb <= atomic_load(&cb_done_seq) || atomic_load(&inflight) == 0;
                os_unfair_lock_unlock(&fence_lock);
                if (ready) [self fireFencesUpTo:atomic_load(&cb_done_seq)];
            }
            continue;
        }
        if (noGpu) {
            if (it->tex_bytes) atomic_fetch_sub(&active_tex_bytes, it->tex_bytes);
            if (it->signalEvent && it->submitSeq && gpu_event) [self signalGpuEvent:it->submitSeq];
            if (it->gate) [self gateDone:it->gate];
            if (completions) dispatch_group_leave(completions);
            continue;
        }
        id<MTLCommandBuffer> cb = it->cb;
        if (!cb) cb = [queue commandBuffer];
        if (!cb) {
            if (it->tex_bytes) atomic_fetch_sub(&active_tex_bytes, it->tex_bytes);
            if (it->signalEvent && it->submitSeq && gpu_event) [self signalGpuEvent:it->submitSeq];
            atomic_fetch_sub(&inflight, 1);
            if (pending_wake) dispatch_semaphore_signal(pending_wake);
            if (it->gate) [self gateDone:it->gate];
            if (completions) dispatch_group_leave(completions);
            continue;
        }
        double t_commit = stall_ms > 0 ? CACurrentMediaTime() : 0;
        double idle_ms = 0;
        double swapago_ms = -1;
        if (t_commit) {
            uint64_t nn = now_ns();
            atomic_fetch_add(&wd_commits, 1);
            atomic_store(&wd_last_commit_ns, nn);
            uint64_t lc = atomic_load(&wd_last_complete_ns);
            if (lc && nn > lc) idle_ms = (double)(nn - lc) / 1e6;
            uint64_t ls = atomic_load(&last_swap_ns);
            if (ls && nn > ls) swapago_ms = (double)(nn - ls) / 1e6;
            if (qdepth == 1) atomic_store(&wd_backlog_start_ns, nn);
        }
        double pend_ms = 0;
        if (it->enqueued_ns) {
            uint64_t nn = now_ns();
            if (nn > it->enqueued_ns) pend_ms = (double)(nn - it->enqueued_ns) / 1e6;
        }
        __block double commit_ms = 0;
        __block uint64_t seq = 0;
        uint64_t enc_seq = it->enc_seq;
        uint64_t gseq = atomic_fetch_add(&guest_cb_seq, 1) + 1;
        uint64_t cb_tex_bytes = it->tex_bytes;
        uint32_t ch = it->channel, stamp = it->stamp;
        HvStampGate *gate = it->gate;
        HvCbStats cs = it->cs;
        NSArray *surface_readback = it->surface_readback;
        NSNumber *rb_seq_token = nil;
        if (surface_readback.count) {
            rb_seq_token = @(gseq);
            os_unfair_lock_lock(&fence_lock);
            if (!rb_pending_seqs) rb_pending_seqs = [NSMutableArray new];
            [rb_pending_seqs addObject:rb_seq_token];
            atomic_fetch_add(&rb_pending_count, 1);
            os_unfair_lock_unlock(&fence_lock);
        }
        uint64_t commit_ns_val = t_commit ? now_ns() : 0;
        if (it->signalEvent && it->submitSeq && gpu_event) [cb encodeSignalEvent:gpu_event value:it->submitSeq];
        HvInflightEntry *wd_entry = nil;
        if (t_commit) {
            wd_entry = [HvInflightEntry new];
            wd_entry->submit_seq = cs.submit_seq;
            wd_entry->ch = ch;
            wd_entry->stamp = stamp;
            wd_entry->task = cs.task;
            wd_entry->draws = cs.draws;
            wd_entry->computes = cs.computes;
            wd_entry->blits = cs.blits;
            wd_entry->passes = cs.passes;
            wd_entry->rt_w = cs.rt_w;
            wd_entry->rt_h = cs.rt_h;
            wd_entry->new_obj = cs.new_obj;
            wd_entry->new_tex = cs.new_tex;
            wd_entry->new_tex_bytes = cs.new_tex_bytes;
            wd_entry->pool_infl = cs.pool_infl;
            wd_entry->pool_min_age_us = cs.pool_min_age_us;
            memcpy(wd_entry->tex_info, cs.tex_info, sizeof wd_entry->tex_info);
            memcpy(wd_entry->pipe_info, cs.pipe_info, sizeof wd_entry->pipe_info);
            memcpy(wd_entry->pass_info, cs.pass_info, sizeof wd_entry->pass_info);
            wd_entry->rb_count = (uint32_t)surface_readback.count;
            wd_entry->qdepth = qdepth;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> done) {
                (void)done;
                atomic_store(&wd_entry->sched_ns, now_ns());
            }];
        }
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (wd_entry) {
                os_unfair_lock_lock(&self->inflight_lock);
                [self->inflight_list removeObjectIdenticalTo:wd_entry];
                os_unfair_lock_unlock(&self->inflight_lock);
            }
            int depth_now = atomic_fetch_sub(&self->inflight, 1) - 1;
            if (cb_tex_bytes) atomic_fetch_sub(&self->active_tex_bytes, cb_tex_bytes);
            if (self->pending_wake) dispatch_semaphore_signal(self->pending_wake);
            if (t_commit && done.GPUStartTime > 0) {
                double sw = (done.GPUStartTime - t_commit) * 1e3;
                if (sw >= 0 && sw < 60000) {
                    uint64_t us = (uint64_t)(sw * 1000.0);
                    int cats[4], nc = 0;
                    cats[nc++] = 0;
                    cats[nc++] = cs.new_obj ? 1 : 2;
                    if (cs.new_tex) cats[nc++] = 3;
                    for (int ci = 0; ci < nc; ci++) {
                        int k = cats[ci];
                        atomic_fetch_add(&self->sched_n[k], 1);
                        atomic_fetch_add(&self->sched_sum_us[k], us);
                        uint64_t prev = atomic_load(&self->sched_max_us[k]);
                        while (us > prev && !atomic_compare_exchange_weak(&self->sched_max_us[k], &prev, us)) {}
                    }
                }
            }
            if (gseq) {
                uint64_t prev = atomic_load(&self->cb_done_seq);
                while (gseq > prev && !atomic_compare_exchange_weak(&self->cb_done_seq, &prev, gseq)) {}
                uint64_t done_now = atomic_load(&self->cb_done_seq);
                [self fireFencesUpTo:done_now];
            }
            if (enc_seq) {
                uint64_t gprev = atomic_load_explicit(&hv_global_done_seq, memory_order_relaxed);
                while (enc_seq > gprev && !atomic_compare_exchange_weak_explicit(&hv_global_done_seq, &gprev, enc_seq, memory_order_release, memory_order_relaxed)) {}
            }
            if (self->inflight_wake) dispatch_semaphore_signal(self->inflight_wake);
            dispatch_async(self->commit_queue, ^{
                if (done.error) {
                    atomic_fetch_add(&self->failed, 1);
                    fprintf(stderr, "hengevm: pvg-metal: command buffer: %s\n", done.error.localizedDescription.UTF8String);
                }
                double gpu_dt = done.GPUEndTime > done.GPUStartTime ? done.GPUEndTime - done.GPUStartTime : 0;
                if (gpu_dt > 0) atomic_fetch_add(&self->gpu_busy_ns, (uint64_t)(gpu_dt * 1e9));
                atomic_store(&self->wd_last_complete_ns, now_ns());
                atomic_fetch_add(&self->wd_completions, 1);
                if (t_commit) {
                    double now_s = CACurrentMediaTime();
                    double wall_ms = (now_s - t_commit) * 1e3;
                    double gpu_ms = gpu_dt * 1e3;
                    double startwait_ms = done.GPUStartTime > 0 ? (done.GPUStartTime - t_commit) * 1e3 : -1;
                    double tail_ms = done.GPUEndTime > 0 ? (now_s - done.GPUEndTime) * 1e3 : -1;
                    if (gpu_dt > 0) atomic_fetch_add_explicit(&self->fps_gpu_ns, (uint64_t)(gpu_dt * 1e9), memory_order_relaxed);
                    uint64_t g_us = gpu_ms > 0 ? (uint64_t)(gpu_ms * 1000.0) : 0;
                    uint64_t w_us = wall_ms > 0 ? (uint64_t)(wall_ms * 1000.0) : 0;
                    uint64_t sw_us = startwait_ms > 0 ? (uint64_t)(startwait_ms * 1000.0) : 0;
                    uint64_t prev;
                    prev = atomic_load_explicit(&self->fps_max_gpu_us, memory_order_relaxed);
                    while (g_us > prev && !atomic_compare_exchange_weak_explicit(&self->fps_max_gpu_us, &prev, g_us, memory_order_relaxed, memory_order_relaxed)) {}
                    prev = atomic_load_explicit(&self->fps_max_wall_us, memory_order_relaxed);
                    while (w_us > prev && !atomic_compare_exchange_weak_explicit(&self->fps_max_wall_us, &prev, w_us, memory_order_relaxed, memory_order_relaxed)) {}
                    prev = atomic_load_explicit(&self->fps_max_sw_us, memory_order_relaxed);
                    while (sw_us > prev && !atomic_compare_exchange_weak_explicit(&self->fps_max_sw_us, &prev, sw_us, memory_order_relaxed, memory_order_relaxed)) {}
                    if (wall_ms >= self->stall_ms || gpu_ms >= self->stall_ms) {
                        uint64_t sns = wd_entry ? atomic_load(&wd_entry->sched_ns) : 0;
                        double sched_ms = (sns && commit_ns_val && sns >= commit_ns_val) ? (double)(sns - commit_ns_val) / 1e6 : -1.0;
                        pvg_stall_log("pvg-gpu seq=%llu submit=%llu ch=%u stamp=%u wall=%.1fms gpu=%.1fms inflight=%d commit=%.2fms pend=%.1fms startwait=%.1fms sched=%.1fms tail=%.1fms depth_now=%d idle=%.1fms swapago=%.0fms task=%u nres=%u nbuf=%u draws=%u cmp=%u blits=%u passes=%u rt=%ux%u newSurf=%u compiled=%u hit=%u newObj=%u(b%u t%u m%u f%u p%u h%u o%u) newTex=%u(%lluKB) pool=%u types=%s",
                                      (unsigned long long)seq, (unsigned long long)cs.submit_seq, ch, stamp, wall_ms, gpu_ms, qdepth,
                                      commit_ms, pend_ms, startwait_ms, sched_ms, tail_ms, depth_now, idle_ms, swapago_ms,
                                      cs.task, cs.nres, cs.nbuf, cs.draws, cs.computes, cs.blits, cs.passes,
                                      cs.rt_w, cs.rt_h, cs.new_surf, cs.compiled, cs.hit, cs.new_obj,
                                      cs.nb_buf, cs.nb_tex, cs.nb_map, cs.nb_fn, cs.nb_pipe, cs.nb_heap, cs.nb_other,
                                      cs.new_tex, (unsigned long long)(cs.new_tex_bytes >> 10), cs.pooled_tex, cs.new_types);
                        if (wall_ms >= 40.0 || gpu_ms >= 20.0 || (cs.draws == 1 && gpu_ms >= 10.0) || cs.pool_infl > 0)
                            pvg_stall_log("pvg-gpu-detail seq=%llu mode=p%d/g%d/w%d/pr%d/cq%d pinfl=%u pmin=%.2fms tex=[%s] pipe=[%s] pass=[%s] syncp=%u(%.1fMB)",
                                          (unsigned long long)seq, hv_tex_pool_enabled(), hv_tex_pool_guard_val(), hv_tex_pool_wait_done_val(),
                                          self->live_prio, self->compq_on, cs.pool_infl,
                                          cs.pool_min_age_us == UINT32_MAX ? -1.0 : (double)cs.pool_min_age_us / 1000.0,
                                          cs.tex_info, cs.pipe_info, cs.pass_info,
                                          cs.sync_page_n, (double)cs.sync_page_bytes / 1048576.0);
                    }
                }
                /* IOSurface pixels must be in guest memory before this command's stamp is returned,
                   so gateDone and completions stay after readback; running the CPU copy on its own
                   serial queue keeps commit_queue free to dispatch subsequent GPU command buffers. */
                if (surface_readback.count && self->readback_queue) {
                    uint64_t rb_seq = seq;
                    HvStampGate *rb_gate = gate;
                    dispatch_group_t rb_group = self->completions;
                    dispatch_async(self->readback_queue, ^{
                        double rb0 = now_seconds();
                        uint64_t bytes = 0;
                        for (NSArray *pair in surface_readback)
                            bytes += readback_iosurface(pair[0], [pair[1] unsignedLongLongValue]);
                        double rb_ms = (now_seconds() - rb0) * 1e3;
                        uint64_t rb_us = rb_ms > 0 ? (uint64_t)(rb_ms * 1000.0) : 0;
                        atomic_fetch_add(&self->rb_count, 1);
                        atomic_fetch_add(&self->rb_bytes, bytes);
                        atomic_fetch_add(&self->rb_sum_us, rb_us);
                        uint64_t prev = atomic_load(&self->rb_max_us);
                        while (rb_us > prev && !atomic_compare_exchange_weak(&self->rb_max_us, &prev, rb_us)) {}
                        if (self->stall_ms > 0 && rb_ms >= self->stall_ms)
                            pvg_stall_log("pvg-readback %.1f ms seq=%llu n=%lu kb=%llu",
                                          rb_ms, (unsigned long long)rb_seq, (unsigned long)surface_readback.count,
                                          (unsigned long long)(bytes >> 10));
                        if (rb_seq_token) {
                            os_unfair_lock_lock(&self->fence_lock);
                            [self->rb_pending_seqs removeObjectIdenticalTo:rb_seq_token];
                            atomic_fetch_sub(&self->rb_pending_count, 1);
                            os_unfair_lock_unlock(&self->fence_lock);
                            [self fireFencesUpTo:atomic_load(&self->cb_done_seq)];
                        }
                        if (rb_gate) [self gateDone:rb_gate];
                        if (rb_group) dispatch_group_leave(rb_group);
                    });
                    [self drainPendingCommits];
                } else {
                    for (NSArray *pair in surface_readback) readback_iosurface(pair[0], [pair[1] unsignedLongLongValue]);
                    if (rb_seq_token) {
                        os_unfair_lock_lock(&self->fence_lock);
                        [self->rb_pending_seqs removeObjectIdenticalTo:rb_seq_token];
                        atomic_fetch_sub(&self->rb_pending_count, 1);
                        os_unfair_lock_unlock(&self->fence_lock);
                        [self fireFencesUpTo:atomic_load(&self->cb_done_seq)];
                    }
                    if (gate) [self gateDone:gate];
                    [self drainPendingCommits];
                    if (self->completions) dispatch_group_leave(self->completions);
                }
            });
        }];
        double c0 = t_commit ? CACurrentMediaTime() : 0;
        seq = atomic_fetch_add(&cb_seq, 1) + 1;
        uint64_t gp = atomic_load_explicit(&hv_global_commit_seq, memory_order_relaxed);
        while (gseq > gp && !atomic_compare_exchange_weak_explicit(&hv_global_commit_seq, &gp, gseq, memory_order_release, memory_order_relaxed)) {}
        if (wd_entry) {
            wd_entry->seq = seq;
            wd_entry->commit_ns = now_ns();
            os_unfair_lock_lock(&inflight_lock);
            if (!inflight_list) inflight_list = [NSMutableArray new];
            [inflight_list addObject:wd_entry];
            os_unfair_lock_unlock(&inflight_lock);
        }
        [cb commit];
        if (c0) commit_ms = (CACurrentMediaTime() - c0) * 1e3;
        last_cb = cb;
    } }
    atomic_fetch_sub(&commit_busy, 1);
}

/* Wait until every encoded item has been committed and its GPU work has completed.
   Only lifecycle operations (present capture, quiesce, destroy, HV_PVG_SYNC) call this;
   the normal worker never does. */
- (void)waitForPendingCommits {
    [self startCommitQueue];
    for (;;) {
        if (inflight_wake) {
            while (dispatch_semaphore_wait(inflight_wake, DISPATCH_TIME_NOW) == 0) {}
        }
        dispatch_sync(commit_queue, ^{ [self drainPendingCommits]; });
        if (atomic_load(&pending_count) == 0 && atomic_load(&inflight) == 0) {
            dispatch_sync(commit_queue, ^{});
            if (atomic_load(&pending_count) == 0 && atomic_load(&inflight) == 0) break;
        }
        if (inflight_wake) dispatch_semaphore_wait(inflight_wake, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_MSEC));
        else usleep(1000);
    }
}

/* Enqueue a prepared command buffer (or a swap fence when cb is nil). Ordering and stamp
   registration happen here, on the worker, so later gates cannot overtake earlier ones. */
- (void)commit:(id<MTLCommandBuffer>)cb channel:(uint32_t)ch stamp:(uint32_t)stamp complete:(BOOL)complete gate:(HvStampGate *)gate seq:(uint64_t)submitSeq signal:(BOOL)signalEvent {
    [self commit:cb channel:ch stamp:stamp complete:complete gate:gate seq:submitSeq signal:signalEvent readback:nil];
}

- (void)commit:(id<MTLCommandBuffer>)cb channel:(uint32_t)ch stamp:(uint32_t)stamp complete:(BOOL)complete gate:(HvStampGate *)gate seq:(uint64_t)submitSeq signal:(BOOL)signalEvent readback:(NSArray *)surfaceReadback {
    HvCbStats cs = pending_cb_stats;
    pending_cb_stats = (HvCbStats){0};
    static int sync = -1; /* HV_PVG_SYNC: wait after every logical submit (diagnostic only) */
    if (sync < 0) sync = getenv("HV_PVG_SYNC") != NULL;
    if (!gate) {
        gate = [HvStampGate new];
        atomic_store(&gate->remaining, 1);
    }
    gate->channel = ch, gate->stamp = stamp, gate->complete = complete, gate->seq = submitSeq;
    [self registerGate:gate ready:NO];
    HvCommitItem *item = [HvCommitItem new];
    item->cb = cb;
    item->gate = gate;
    item->cs = cs;
    item->channel = ch;
    item->stamp = stamp;
    item->complete = complete;
    item->signalEvent = signalEvent;
    item->surface_readback = surfaceReadback;
    item->submitSeq = submitSeq;
    item->tex_bytes = exec_tex_bytes;
    exec_tex_bytes = 0;
    [self enqueueCommitItem:item];
    if (sync) [self waitForPendingCommits];
}

/* A command that used the GPU not at all, or only waited for earlier work: its stamp goes
   back after everything before it. No command buffer is committed for it: the ordered stamp
   list already releases the ready prefix in commit order, so this token waits behind the
   earlier GPU gates and pipeline jobs on its own. The one exception is a swap sequence:
   the presenter waits on gpu_event for it, and that signal has to come from the GPU queue
   after the work submitted before the swap. Commit the old empty fence only for a swap
   while GPU work is in flight (otherwise set the event from here). */
- (void)finishChannel:(uint32_t)ch stamp:(uint32_t)stamp seq:(uint64_t)submitSeq signal:(BOOL)signalEvent {
    if (signalEvent && submitSeq) {
        HvStampGate *gate = [HvStampGate new];
        atomic_store(&gate->remaining, 1);
        HvCbStats cs = {0};
        cs.task = 0xffffffffu; /* swap fence, no guest exec behind it */
        cs.submit_seq = submitSeq;
        pending_cb_stats = cs;
        /* Enqueue the fence in order; if no earlier GPU work is pending it is completed
           immediately by the commit queue, otherwise it becomes an empty signalling CB. */
        [self commit:nil channel:ch stamp:stamp complete:YES gate:gate seq:submitSeq signal:YES];
        return;
    }
    HvStampGate *gate = [HvStampGate new];
    atomic_store(&gate->remaining, 0);
    gate->channel = ch, gate->stamp = stamp, gate->complete = YES, gate->seq = submitSeq;
    if (signalEvent && submitSeq && gpu_event) [gpu_event setSignaledValue:submitSeq];
    [self registerGate:gate ready:YES];
}

/* Returns YES if the GPU's completion gives the stamp back. */
- (BOOL)exec:(const uint32_t *)a length:(uint32_t)len channel:(uint32_t)ch stamp:(uint32_t)stamp seq:(uint64_t)submitSeq {
    uint32_t task = a[0], nres = a[1], nbuf = a[2];
    if (12 + nres * 8ull + nbuf * 16ull > len) { /* never quietly: a lost job is a frame that never gets drawn */
        [self complain:[NSString stringWithFormat:@"exec of %u bytes dropped: task %u, %u resources, %u buffers", len, task, nres, nbuf]];
        return NO;
    }
    const uint32_t *res = a + 3;
    const uint8_t *bufs = (const uint8_t *)(res + nres * 2);
    tracing = hv_pvg_trace_on() != 0;
    if (tracing) fprintf(stderr, "trace: t=%.3f exec task %u, %u resources, %u buffers\n", now_seconds(), task, nres, nbuf);
    uint64_t draws0 = draws, surf0 = surfaces_created, remaps0 = remaps, objects0 = objects_created;
    uint64_t comp0 = atomic_load(&pipes_compiled), hit0 = atomic_load(&pipes_hit);
    uint32_t obj_by0[32];
    if (stall_ms > 0) for (int k = 0; k < 32; k++) obj_by0[k] = atomic_load(&obj_created[k]);
    uint64_t tex_new0 = 0, tex_pool0 = 0, tex_bytes0 = 0;
    if (stall_ms > 0) {
        tex_new0 = atomic_load(&tex_new_allocs);
        tex_pool0 = atomic_load(&tex_pool_hits);
        tex_bytes0 = atomic_load(&tex_new_bytes);
    }
    exec_tex_bytes = 0;
    BOOL prof = stall_ms > 0;
    BOOL detail = prof && detail_timing; /* per-resource/per-tag timers: HV_PVG_DETAIL=1 */
    if (prof) {
        exec_computes = exec_blits = exec_passes = exec_rt_w = exec_rt_h = 0;
        exec_tex_tag = exec_pool_infl = exec_sync_page_n = 0;
        exec_pool_min_age_us = UINT32_MAX;
        exec_sync_page_bytes = 0;
        exec_tex_len = 0;
        exec_tex_info[0] = exec_first_pipe[0] = exec_last_pipe[0] = exec_pass_info[0] = '\0';
        pending_cb_stats = (HvCbStats){0};
    }
    double t_begin = now_seconds();
    double t_obj = 0, t_sync = 0, t_page = 0, t_info = 0, t_pass = 0, t_ren = 0, t_cmp = 0, t_blt = 0, t_back = 0;
    double t_cbc = 0, t_vid = 0, t_read = 0, t_enc = 0;
    double top_obj_ms[3] = {0};
    uint32_t top_obj_ref[3] = {0}, top_obj_type[3] = {0};
    HvStampGate *gate = [HvStampGate new];
    atomic_store(&gate->remaining, 1); /* this exec's GPU completion; jobs add to it */
    open_gate = gate;
    double tc0 = prof ? now_seconds() : 0;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    if (tc0) {
        t_cbc = now_seconds() - tc0;
        if (t_cbc * 1e3 >= stall_ms) pvg_stall_log("pvg-queue-cb %.1f ms", t_cbc * 1e3);
    }
    if (!cb) { /* out of command buffers: this job cannot be encoded */
        [self complain:@"command buffer unavailable from the guest queue"];
        open_gate = nil;
        return NO;
    }
    id<MTLBlitCommandEncoder> blit = nil;
    BOOL sync_after = NO;
    if (video_frames.count) {
        double tv0 = prof ? now_seconds() : 0;
        video_epoch++;
        video_read_refs = [NSMutableDictionary new];
        video_in_exec = [NSMutableSet new];
        /* Resolve all writes/aliases before enabling any direct shader bindings this exec. */
        for (uint32_t i = 0; i < nres; i++) {
            HvObject *o = [self object:res[i * 2] task:task];
            if (!o || !o->surface) continue;
            if ((res[i * 2 + 1] & 7) || !o->video_sampleable) {
                HvVideoFrame *pending = pending_video_frame(self, o->surface->planar_key);
                if (pending) [video_frames removeObjectIdenticalTo:pending];
                materialize_video_frame(self, o->surface);
            }
        }
        if (tv0) t_vid = now_seconds() - tv0;
    }
    /* Retain resource objects across the exec so mid-exec table replacements cannot UAF ro[i];
       always released and freed at exec exit (fixing the nres > 64 leak). */
    CFTypeRef ro_stack[64] = {0};
    CFTypeRef *ro = NULL;
    if (nres) {
        if (nres <= 64) ro = ro_stack;
        else ro = (CFTypeRef *)calloc((size_t)nres, sizeof *ro);
    }
    NSMutableArray *surface_readback = nil;
    id e = nil; /* the open encoder */
    uint32_t etype = 0;
    @try {
    for (uint32_t i = 0; i < nres; i++) {
        double ts0 = detail ? now_seconds() : 0;
        HvObject *o = [self object:res[i * 2] task:task];
        if (ro && o) ro[i] = CFBridgingRetain(o);
        if (detail) {
            double dt = now_seconds() - ts0;
            t_obj += dt;
            /* the three slowest object lookups/makes: what a newSurf's 166 ms really was */
            if (dt > top_obj_ms[2]) {
                int at = dt > top_obj_ms[0] ? 0 : dt > top_obj_ms[1] ? 1 : 2;
                for (int k = 2; k > at; k--) {
                    top_obj_ms[k] = top_obj_ms[k - 1];
                    top_obj_ref[k] = top_obj_ref[k - 1];
                    top_obj_type[k] = top_obj_type[k - 1];
                }
                top_obj_ms[at] = dt, top_obj_ref[at] = res[i * 2];
                top_obj_type[at] = o ? (o->entry[0] & 0xff) : 0xff;
            }
        }
        if (!o) continue;
        if (o->mapped) {
            double tp0 = detail ? now_seconds() : 0;
            refresh_pages(self, task, o);
            if (detail) t_page += now_seconds() - tp0;
        }
        if (o->surface) {
            double ty0 = detail ? now_seconds() : 0;
            HvVideoFrame *video = nil;
            if (video_read_refs && o->video_sampleable && !(res[i * 2 + 1] & 7)) {
                HvVideoFrame *pending = pending_video_frame(self, o->surface->planar_key);
                if (pending && !import_video_frame(self, pending, o->surface)) {
                    [video_frames removeObjectIdenticalTo:pending];
                    video_fallback++;
                }
                video = find_video_frame(self, o->surface);
            }
            if (video && validate_video_frame(self, video, o->surface))
                video_read_refs[@(res[i * 2])] = o;
            else if (video) materialize_video_frame(self, o->surface);
            else if (o->surface->plane_state && o->surface->plane_state->video_pending)
                materialize_video_frame(self, o->surface);
            else sync_iosurface(o->surface);
            if (detail) t_sync += now_seconds() - ty0;
        }
        if (tally && (o->entry[0] & 0xff) == OBJ_MAPPED_TEXTURE) {
            static uint32_t seen[256];
            uint32_t f = res[i * 2 + 1] & 0xff, key = res[i * 2] & 0xff;
            if (seen[key] != f + 1) {
                seen[key] = f + 1;
                fprintf(stderr, "pvgres task %u ref %u mapped flags %x\n", task, res[i * 2], res[i * 2 + 1]);
            }
        }
        if (res[i * 2 + 1] & 1) { /* the guest wrote it */
            o->guest_stale = NO, o->host_valid = NO;
            if (o->surface && o->surface->iosurface)
                pvg_surface_clear_stale_bump(o->surface);
        }
        if (o->guest_backed && !o->host_valid) {
            if (!o->guest_stale) {
                double tp0 = detail ? now_seconds() : 0;
                [self page:o toGuest:NO task:task blit:&blit commandBuffer:cb];
                if (detail) t_page += now_seconds() - tp0;
            }
            o->host_valid = YES;
        }
        if (res[i * 2 + 1] & 4) sync_after = YES;
    }
    {
        double te0 = prof ? now_seconds() : 0;
        [blit endEncoding];
        if (te0) t_enc += now_seconds() - te0;
    }
    /* Bit 1: this exec writes it, so the guest's copy is out of date from here on. Never
       upload that over what the GPU drew: mostly zeros, which show as black boxes. */
    for (uint32_t i = 0; i < nres; i++)
        if (res[i * 2 + 1] & 2) { /* and what it is made from: a texture in a heap is the heap's bytes */
            HvObject *o = ro ? (__bridge HvObject *)ro[i] : [self object:res[i * 2] task:task];
            HvObject *s = o ? ((o->surface && o->surface->iosurface) ? o->surface : (o->iosurface ? o : nil)) : nil;
            if (s) {
                uint64_t gen = pvg_surface_mark_dirty(s);
                if (!surface_readback) surface_readback = [NSMutableArray new];
                BOOL replaced_rb = NO;
                for (NSUInteger k = 0; k < surface_readback.count; k++) {
                    if (surface_readback[k][0] == s) {
                        surface_readback[k] = @[s, @(gen)];
                        replaced_rb = YES;
                        break;
                    }
                }
                if (!replaced_rb) [surface_readback addObject:@[s, @(gen)]];
            }
            for (; o; o = o->parent) o->guest_stale = YES;
        }
    for (uint32_t b = 0; b < nbuf; b++) {
        uint64_t off, blen;
        memcpy(&off, bufs + b * 16, 8);
        memcpy(&blen, bufs + b * 16 + 8, 8);
        if (blen > (64u << 20) || blen < 8) continue;
        double tr0 = prof ? now_seconds() : 0;
        __attribute__((objc_precise_lifetime)) NSMutableData *copy = hv_pvg_command_storage(&command_cache, (NSUInteger)blen);
        if (!copy) { [self complain:@"command buffer storage unavailable"]; continue; }
        if (hv_pvg_lite_task_read(lite, task, off, copy.mutableBytes, (uint32_t)blen)) { [self complain:@"command buffer unreadable"]; continue; }
        if (tr0) t_read += now_seconds() - tr0;
        const uint8_t *p = copy.bytes, *end = p + blen;
        uint32_t seglen, info;
        memcpy(&seglen, p, 4), memcpy(&info, p + 4, 4);
        p += 8;
        if ((info & 0xff) == 5) { /* protection options, then the real header */
            p += 8;
            if (p + 8 > end) continue;
            memcpy(&seglen, p, 4), memcpy(&info, p + 4, 4);
            p += 8;
        }
        uint32_t type = info & 0xff, cont = (info >> 8) & 0xff, more = (info >> 16) & 0xff;
        if (seglen < (size_t)(end - p)) end = p + seglen;
        if (e && (!cont || type != etype)) { [e endEncoding]; e = nil; }
        if (type > 2) {
            double ti0 = detail ? now_seconds() : 0;
            const uint8_t *q = p;
            while (q + 8 <= end) {
                uint32_t tag = *(const uint32_t *)q, sz = *(const uint32_t *)(q + 4);
                if (sz < 8 || q + sz > end) break;
                Rec r = {q + 8, sz - 8};
                if (type == 4) {
                    @try { [self info:tag rec:r task:task]; }
                    @catch (NSException *x) {
                        atomic_fetch_add(&self->failed, 1);
                        [self complain:[NSString stringWithFormat:@"info %u failed: %@", tag, x.reason]];
                    }
                } else [self complain:[NSString stringWithFormat:@"encoder type %u command %u (%u bytes) skipped", type, tag, sz]];
                q += sz;
            }
            if (detail) t_info += now_seconds() - ti0;
            continue;
        }
        if (!e && (type == 1 || type == 2)) {
            double te0 = prof ? now_seconds() : 0;
            if (type == 1) e = [cb computeCommandEncoder], pipeline_set = NO;
            else e = [cb blitCommandEncoder];
            if (te0) t_enc += now_seconds() - te0;
        }
        etype = type;
        @try {
            while (p + 8 <= end) {
                uint32_t tag, size;
                memcpy(&tag, p, 4), memcpy(&size, p + 4, 4);
                if (size < 8 || p + size > end) break;
                Rec r = {p + 8, size - 8};
                if (etype == 0 && tag >= 30 && tag <= 36) { /* these describe the pass that follows */
                    if (tag == 30 && size >= 12) pre_raster_samples = U32(0);
                    else if (tag == 34 && size >= 12) pre_imageblock = U32(0);
                    else if (tag == 35 && size >= 12) pre_threadgroup = U32(0);
                    else if (tag == 36 && size >= 12) pre_tile_w = U32(0) & 0xffff, pre_tile_h = U32(0) >> 16;
                    else if (tag == 33 || tag == 32) [self complain:[NSString stringWithFormat:@"pass description %u (%u bytes) not done", tag, size]];
                } else if (etype == 0 && tag == 26) {
                    double tp0 = (detail || stall_ms > 0) ? now_seconds() : 0;
                    if (e) {
                        double te0 = prof ? now_seconds() : 0;
                        [e endEncoding];
                        if (te0) t_enc += now_seconds() - te0;
                    }
                    e = [self beginPass:r task:task commandBuffer:cb];
                    if (e && stall_ms > 0) exec_passes++;
                    if (tp0) {
                        double dt_pass = now_seconds() - tp0;
                        if (detail) t_pass += dt_pass;
                        if (stall_ms > 0 && dt_pass * 1e3 >= stall_ms)
                            pvg_stall_log("pvg-beginPass %.1f ms task=%u rt=%ux%u", dt_pass * 1e3, task, exec_rt_w, exec_rt_h);
                    }
                    pipeline_set = NO, tess_factors = NO;
                    bound_tile = nil, active_tile = nil;
                } else if (e) {
                    double te0 = detail ? now_seconds() : 0;
                    if (etype == 0) [self render:e tag:tag rec:r task:task];
                    else if (etype == 1) [self compute:e tag:tag rec:r task:task];
                    else {
                        if (stall_ms > 0) exec_blits++;
                        [self blit:e tag:tag rec:r task:task];
                    }
                    if (detail) {
                        double dt_e = now_seconds() - te0;
                        if (etype == 0) t_ren += dt_e;
                        else if (etype == 1) t_cmp += dt_e;
                        else t_blt += dt_e;
                    }
                }
                p += size;
            }
        } @catch (NSException *x) {
            [self complain:[NSString stringWithFormat:@"exception: %@", x.reason]];
            failed++;
        }
        if (!more && e) {
            double te0 = prof ? now_seconds() : 0;
            [e endEncoding];
            if (te0) t_enc += now_seconds() - te0;
            e = nil;
        }
    }
    if (e) {
        double te0 = prof ? now_seconds() : 0;
        [e endEncoding];
        if (te0) t_enc += now_seconds() - te0;
    }
    if (sync_after) { /* the guest wants these back as soon as this is done */
        double tb0 = detail ? now_seconds() : 0;
        id<MTLBlitCommandEncoder> back = nil;
        for (uint32_t i = 0; i < nres; i++) {
            if (!(res[i * 2 + 1] & 4)) continue;
            HvObject *o = ro ? (__bridge HvObject *)ro[i] : [self object:res[i * 2] task:task];
            if (!o) continue;
            HvObject *s = (o->surface && o->surface->iosurface) ? o->surface : (o->iosurface ? o : nil);
            if (s) {
                os_unfair_lock *lk = pvg_surface_lock_ptr(s);
                os_unfair_lock_lock(lk);
                BOOL dirty = pvg_surface_stale_locked(s);
                uint64_t gen = pvg_surface_gen_locked(s);
                os_unfair_lock_unlock(lk);
                if (dirty) {
                    if (!surface_readback) surface_readback = [NSMutableArray new];
                    BOOL seen_rb = NO;
                    for (NSUInteger k = 0; k < surface_readback.count; k++) {
                        if (surface_readback[k][0] == s) {
                            if ([surface_readback[k][1] unsignedLongLongValue] < gen)
                                surface_readback[k] = @[s, @(gen)];
                            seen_rb = YES;
                            break;
                        }
                    }
                    if (!seen_rb) [surface_readback addObject:@[s, @(gen)]];
                }
            }
            if (!o->guest_backed) continue;
            [self page:o toGuest:YES task:task blit:&back commandBuffer:cb];
            o->guest_stale = NO;
        }
        double te0 = prof ? now_seconds() : 0;
        [back endEncoding];
        if (te0) t_enc += now_seconds() - te0;
        if (detail) t_back += now_seconds() - tb0;
    }
    } @finally {
        if (e) { [e endEncoding]; e = nil; }
        if (ro) {
            for (uint32_t i = 0; i < nres; i++)
                if (ro[i]) CFRelease(ro[i]);
            if (ro != ro_stack) free(ro);
            ro = NULL;
        }
    }
    if (video_in_exec.count) {
        NSSet<HvVideoFrame *> *keep = video_in_exec;
        [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> done) { (void)keep.count; }];
    }
    video_read_refs = nil;
    video_in_exec = nil;
    bound_compute = nil;
    active_compute = nil;
    bound_tile = nil;
    active_tile = nil;
    open_gate = nil;
    if (prof) {
        HvCbStats cs = {0};
        cs.submit_seq = submitSeq;
        cs.task = task, cs.nres = nres, cs.nbuf = nbuf;
        cs.draws = (uint32_t)(draws - draws0);
        cs.computes = exec_computes;
        cs.blits = exec_blits;
        cs.passes = exec_passes;
        cs.rt_w = exec_rt_w, cs.rt_h = exec_rt_h;
        cs.new_surf = (uint32_t)(surfaces_created - surf0);
        cs.remaps = (uint32_t)(remaps - remaps0);
        cs.compiled = (uint32_t)(atomic_load(&pipes_compiled) - comp0);
        cs.hit = (uint32_t)(atomic_load(&pipes_hit) - hit0);
        cs.new_obj = (uint32_t)(objects_created - objects0);
        uint16_t nb_buf = 0, nb_tex = 0, nb_map = 0, nb_fn = 0, nb_pipe = 0, nb_heap = 0, nb_other = 0;
        size_t nt_off = 0;
        for (int k = 0; k < 32; k++) {
            uint32_t d = atomic_load(&obj_created[k]) - obj_by0[k];
            if (!d) continue;
            if (nt_off + 10 < sizeof cs.new_types)
                nt_off += (size_t)snprintf(cs.new_types + nt_off, sizeof cs.new_types - nt_off, "%s%u:%u", nt_off ? "," : "", k, d);
            switch (k) {
            case OBJ_BUFFER: case 19: case 14: nb_buf += (uint16_t)MIN(d, 65535u); break;
            case OBJ_TEXTURE: case 3: case OBJ_LINEAR_TEXTURE: case 9: case 12: nb_tex += (uint16_t)MIN(d, 65535u); break;
            case OBJ_MAPPED_TEXTURE: nb_map += (uint16_t)MIN(d, 65535u); break;
            case OBJ_FUNCTION: nb_fn += (uint16_t)MIN(d, 65535u); break;
            case OBJ_SERIALIZED: nb_pipe += (uint16_t)MIN(d, 65535u); break;
            case 13: nb_heap += (uint16_t)MIN(d, 65535u); break;
            default: nb_other += (uint16_t)MIN(d, 65535u); break;
            }
        }
        cs.nb_buf = nb_buf, cs.nb_tex = nb_tex, cs.nb_map = nb_map, cs.nb_fn = nb_fn;
        cs.nb_pipe = nb_pipe, cs.nb_heap = nb_heap, cs.nb_other = nb_other;
        cs.new_tex = (uint32_t)(atomic_load(&tex_new_allocs) - tex_new0);
        cs.pooled_tex = (uint32_t)(atomic_load(&tex_pool_hits) - tex_pool0);
        cs.new_tex_bytes = atomic_load(&tex_new_bytes) - tex_bytes0;
        cs.pool_infl = exec_pool_infl;
        cs.pool_min_age_us = exec_pool_min_age_us;
        cs.sync_page_n = exec_sync_page_n;
        cs.sync_page_bytes = exec_sync_page_bytes;
        memcpy(cs.tex_info, exec_tex_info, sizeof cs.tex_info);
        memcpy(cs.pass_info, exec_pass_info, sizeof cs.pass_info);
        if (exec_first_pipe[0] && strcmp(exec_first_pipe, exec_last_pipe) != 0)
            snprintf(cs.pipe_info, sizeof cs.pipe_info, "%s -> %s", exec_first_pipe, exec_last_pipe);
        else if (exec_last_pipe[0])
            snprintf(cs.pipe_info, sizeof cs.pipe_info, "%s", exec_last_pipe);
        pending_cb_stats = cs;
    }
    double t1 = now_seconds();
    [self commit:cb channel:ch stamp:stamp complete:YES gate:gate seq:submitSeq signal:NO readback:surface_readback];
    double t2 = now_seconds();
    encode_time += t1 - t_begin, gpu_wait_time += t2 - t1;
    if (stall_ms > 0) {
        atomic_fetch_add_explicit(&fps_execs, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&fps_draws, draws - draws0, memory_order_relaxed);
        if (t1 > t_begin)
            atomic_fetch_add_explicit(&fps_enc_ns, (uint64_t)((t1 - t_begin) * 1e9), memory_order_relaxed);
    }
    if (stall_ms > 0) {
        double dt = (t2 - t_begin) * 1e3;
        if (dt >= stall_ms)
            pvg_stall_log("pvg-exec %.1f ms (obj %.1f sync %.1f page %.1f info %.1f pass %.1f ren %.1f cmp %.1f blt %.1f back %.1f cbc %.1f vid %.1f read %.1f enc %.1f gw %.1f rest %.1f) task=%u nres=%u nbuf=%u draws=%llu newSurf=%llu remaps=%llu compiled=%llu hit=%llu newObj=%llu top=%u:%u:%.1f,%u:%u:%.1f,%u:%u:%.1f",
                          dt, t_obj * 1e3, t_sync * 1e3, t_page * 1e3, t_info * 1e3, t_pass * 1e3,
                          t_ren * 1e3, t_cmp * 1e3, t_blt * 1e3, t_back * 1e3,
                          t_cbc * 1e3, t_vid * 1e3, t_read * 1e3, t_enc * 1e3, (t2 - t1) * 1e3,
                          MAX(0.0, dt - (t_obj + t_sync + t_page + t_info + t_pass + t_ren + t_cmp + t_blt + t_back +
                                         t_cbc + t_vid + t_read + t_enc + (t2 - t1)) * 1e3),
                          task, nres, nbuf,
                          (unsigned long long)(draws - draws0), (unsigned long long)(surfaces_created - surf0),
                          (unsigned long long)(remaps - remaps0), (unsigned long long)(atomic_load(&pipes_compiled) - comp0),
                          (unsigned long long)(atomic_load(&pipes_hit) - hit0), (unsigned long long)(objects_created - objects0),
                          top_obj_ref[0], top_obj_type[0], top_obj_ms[0] * 1e3,
                          top_obj_ref[1], top_obj_type[1], top_obj_ms[1] * 1e3,
                          top_obj_ref[2], top_obj_type[2], top_obj_ms[2] * 1e3);
    }
    if (++execs % 2000 == 0) {
        double now_s = now_seconds();
        if (!stats_t0) stats_t0 = stats_t_last = now_s;
        double span = now_s - stats_t_last;
        stats_t_last = now_s;
        double busy_s = (double)atomic_exchange(&gpu_busy_ns, 0) / 1e9;
        fprintf(stderr, "hengevm: pvg-metal: %llu execs, %llu draws, %llu failed, %llu synced, %llu remaps, %llu compute dispatches skipped, %.0f s; encoding %.2f s, waiting for the GPU %.2f s, gpu busy %.2f s of %.2f s (%.0f%%); scanout views %llu of %llu surfaces (lazy %llu), mapper idle %llu fence %llu, keepwarm %llu, pending peak %d wait %llu inflight peak %d\n",
                (unsigned long long)execs, (unsigned long long)draws, (unsigned long long)failed, (unsigned long long)synced,
                (unsigned long long)remaps, (unsigned long long)skipped_compute, now_s - stats_t0, encode_time, gpu_wait_time,
                busy_s, span, span > 0 ? busy_s / span * 100 : 0,
                (unsigned long long)atomic_load(&scanout_views_created), (unsigned long long)surfaces_created,
                (unsigned long long)atomic_load(&scanout_lazy_created),
                (unsigned long long)atomic_load(&mapper_idle), (unsigned long long)atomic_load(&mapper_fences),
                (unsigned long long)atomic_load(&keep_fired),
                atomic_load(&pending_peak), (unsigned long long)atomic_load(&pending_waits),
                atomic_load(&inflight_peak));
        uint32_t n_index = 0;
        os_unfair_lock_lock(&archive_lock);
        if (archive_index) n_index = (uint32_t)archive_index.count;
        os_unfair_lock_unlock(&archive_lock);
        fprintf(stderr, "hengevm: pvg-metal: caches: pipeline mem-hit %llu join %llu prekey %llu desc-build %llu archive-hit %llu compiled %llu; function %llu/%llu mapped-view %llu/%llu; archive entries %u; present cpu-wait %u (%.1f s) superseded %u\n",
                (unsigned long long)atomic_load(&pipes_mem_hit), (unsigned long long)atomic_load(&pipes_join),
                (unsigned long long)atomic_load(&pipes_prekey_hit), (unsigned long long)atomic_load(&pipes_desc_builds),
                (unsigned long long)atomic_load(&pipes_hit), (unsigned long long)atomic_load(&pipes_compiled),
                (unsigned long long)atomic_load(&func_cache_hit), (unsigned long long)atomic_load(&func_cache_miss),
                (unsigned long long)atomic_load(&mapped_cache_hit), (unsigned long long)atomic_load(&mapped_cache_miss),
                n_index, atomic_load(&present_wait_n), (double)atomic_load(&present_wait_ns) / 1e9,
                atomic_load(&present_wait_superseded));
        {
            uint64_t sn[4], ss[4], sm[4];
            for (int k = 0; k < 4; k++) {
                sn[k] = atomic_exchange(&sched_n[k], 0);
                ss[k] = atomic_exchange(&sched_sum_us[k], 0);
                sm[k] = atomic_exchange(&sched_max_us[k], 0);
            }
            uint64_t tn = atomic_exchange(&tex_new_allocs, 0), tb = atomic_exchange(&tex_new_bytes, 0);
            uint64_t ph = atomic_exchange(&tex_pool_hits, 0), pb = atomic_exchange(&tex_pool_hit_bytes, 0);
            uint64_t rbn = atomic_exchange(&rb_count, 0), rbb = atomic_exchange(&rb_bytes, 0);
            uint64_t rbs = atomic_exchange(&rb_sum_us, 0), rbm = atomic_exchange(&rb_max_us, 0);
            uint64_t pbytes = 0, pevict = 0, pskip = 0, pvol = 0, ppurged = 0, ppurged_b = 0;
            uint64_t big_b = 0, sml_b = 0, big_ev = 0, sml_ev = 0, big_evb = 0, sml_evb = 0;
            uint64_t big_h = 0, sml_h = 0, big_n = 0, sml_n = 0;
            NSUInteger pcnt = 0, big_c = 0, sml_c = 0;
            HvTexEvictSlot ev_snap[16];
            os_unfair_lock_lock(&hv_tex_pool_lock);
            big_b = hv_tex_pool_big_bytes; big_c = hv_tex_pool_big.count;
            sml_b = hv_tex_pool_small_bytes; sml_c = hv_tex_pool_small.count;
            pvol = hv_tex_pool_vol_bytes;
            ppurged = hv_tex_pool_purged;
            ppurged_b = hv_tex_pool_purged_bytes;
            pbytes = big_b + sml_b + hv_tex_jumbo_bytes;
            pcnt = big_c + sml_c + hv_tex_jumbo_pool.count;
            pevict = hv_tex_pool_evicts;
            pskip = hv_tex_pool_skips;
            big_ev = hv_tex_pool_big_evicts; sml_ev = hv_tex_pool_small_evicts;
            big_evb = hv_tex_pool_big_evict_bytes; sml_evb = hv_tex_pool_small_evict_bytes;
            big_h = hv_tex_pool_big_hits; sml_h = hv_tex_pool_small_hits;
            big_n = atomic_exchange_explicit(&hv_tex_pool_big_new, 0, memory_order_relaxed);
            sml_n = atomic_exchange_explicit(&hv_tex_pool_small_new, 0, memory_order_relaxed);
            atomic_exchange_explicit(&hv_tex_jumbo_new, 0, memory_order_relaxed);
            memcpy(ev_snap, hv_tex_ev_hist, sizeof ev_snap);
            memset(hv_tex_ev_hist, 0, sizeof hv_tex_ev_hist);
            hv_tex_pool_evicts = 0;
            hv_tex_pool_skips = 0;
            hv_tex_pool_purged = 0;
            hv_tex_pool_purged_bytes = 0;
            hv_tex_pool_big_evicts = hv_tex_pool_small_evicts = 0;
            hv_tex_pool_big_evict_bytes = hv_tex_pool_small_evict_bytes = 0;
            hv_tex_pool_big_hits = hv_tex_pool_small_hits = 0;
            os_unfair_lock_unlock(&hv_tex_pool_lock);
            char ev_top[160] = "";
            size_t ev_pos = 0;
            for (int top = 0; top < 4; top++) {
                int best = -1;
                for (int i = 0; i < 16; i++)
                    if (ev_snap[i].count && (best < 0 || ev_snap[i].bytes > ev_snap[best].bytes)) best = i;
                if (best < 0) break;
                int wrote = snprintf(ev_top + ev_pos, sizeof ev_top - ev_pos, "%s%ux%u/f%u:%u",
                                     ev_pos ? "," : "", ev_snap[best].w, ev_snap[best].h, ev_snap[best].fmt, ev_snap[best].count);
                if (wrote > 0 && (size_t)wrote < sizeof ev_top - ev_pos) ev_pos += (size_t)wrote;
                ev_snap[best].count = 0;
            }
            fprintf(stderr, "hengevm: pvg-metal: sched: all %llu avg %.1f max %.1f ms; newObj>0 %llu avg %.1f max %.1f ms; newObj=0 %llu avg %.1f max %.1f ms; newTex>0 %llu avg %.1f max %.1f ms; tex new %llu (%.1f MB) pool %llu (%.1f MB saved) pool_now=%.1fMB(%lu) vol=%.1fMB purged=%llu(%.1fMB) ev=%llu skip=%llu; split=%d big=%.1fMB(%lu) h=%llu/%llu ev=%llu(%.1fMB) sml=%.1fMB(%lu) h=%llu/%llu ev=%llu(%.1fMB) ev_top=[%s]; rb %llu %.1f/%.1fms %.1fMB\n",
                    (unsigned long long)sn[0], sn[0] ? (double)ss[0] / sn[0] / 1000.0 : 0.0, sm[0] / 1000.0,
                    (unsigned long long)sn[1], sn[1] ? (double)ss[1] / sn[1] / 1000.0 : 0.0, sm[1] / 1000.0,
                    (unsigned long long)sn[2], sn[2] ? (double)ss[2] / sn[2] / 1000.0 : 0.0, sm[2] / 1000.0,
                    (unsigned long long)sn[3], sn[3] ? (double)ss[3] / sn[3] / 1000.0 : 0.0, sm[3] / 1000.0,
                    (unsigned long long)tn, (double)tb / 1048576.0, (unsigned long long)ph, (double)pb / 1048576.0,
                    (double)pbytes / 1048576.0, (unsigned long)pcnt,
                    (double)pvol / 1048576.0, (unsigned long long)ppurged, (double)ppurged_b / 1048576.0,
                    (unsigned long long)pevict, (unsigned long long)pskip,
                    hv_tex_pool_split_on(),
                    (double)big_b / 1048576.0, (unsigned long)big_c, (unsigned long long)big_h, (unsigned long long)(big_h + big_n),
                    (unsigned long long)big_ev, (double)big_evb / 1048576.0,
                    (double)sml_b / 1048576.0, (unsigned long)sml_c, (unsigned long long)sml_h, (unsigned long long)(sml_h + sml_n),
                    (unsigned long long)sml_ev, (double)sml_evb / 1048576.0, ev_top,
                    (unsigned long long)rbn, rbn ? (double)rbs / rbn / 1000.0 : 0.0, (double)rbm / 1000.0,
                    (double)rbb / 1048576.0);
        }
        if (video_budget)
            fprintf(stderr, "hengevm: vtdec Metal: %llu candidates, %llu imported, %llu frame bindings, %llu fallbacks; "
                            "%.3f s import, %.3f s validation, %zu KiB held (cumulative)\n",
                    (unsigned long long)video_candidates, (unsigned long long)video_imported, (unsigned long long)video_sampled,
                    (unsigned long long)video_fallback, video_import_seconds, video_validate_seconds,
                    atomic_load_explicit(&video_budget->bytes, memory_order_relaxed) >> 10);
        encode_time = gpu_wait_time = 0;
    }
    return YES;
}

/* Every possible half-float value to a display byte, as the screen would show it in the current mode (see hv_half_mode). */
static const uint8_t *half_to_byte(void) {
    static uint8_t *tables[2];
    int mode = hv_half_mode_get();
    if (tables[mode]) return tables[mode];
    uint8_t *t = malloc(65536);
    for (uint32_t i = 0; i < 65536; i++) {
        uint16_t bits = (uint16_t)i;
        __fp16 h;
        memcpy(&h, &bits, 2);
        float v = h;
        t[i] = !(v > 0) ? 0 : v >= 1 ? 255 : (uint8_t)(hv_half_shown(v, mode) * 255.0f + 0.5f);
    }
    tables[mode] = t;
    return t;
}

/* Op 4: a new pointer image in the kernel task's memory, premultiplied BGRA:
   {port, 0, offset, mapped length, stride, width, height, hot x, hot y, sum}. */
- (void)cursorGlyph:(const uint32_t *)a length:(uint32_t)n {
    if (n < 0x2c) return;
    uint64_t off, stride;
    memcpy(&off, a + 2, 8), memcpy(&stride, a + 6, 8);
    uint16_t w, h, hx, hy;
    memcpy(&w, (const uint8_t *)a + 0x20, 2), memcpy(&h, (const uint8_t *)a + 0x22, 2);
    memcpy(&hx, (const uint8_t *)a + 0x24, 2), memcpy(&hy, (const uint8_t *)a + 0x26, 2);
    if (!w || !h || w > 512 || h > 512 || stride < (uint64_t)w * 4 || stride > 8192) return;
    uint8_t *bits = malloc((size_t)stride * h);
    if (!bits) return;
    if (hv_pvg_lite_task_read(lite, 0, off, bits, (uint32_t)stride * h)) {
        free(bits);
        [self complain:@"pointer image unreadable"];
        return;
    }
    MTLTextureDescriptor *ct = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    ct.storageMode = MTLStorageModeShared;
    id<MTLTexture> glyph = [device newTextureWithDescriptor:ct];
    if (!glyph) {
        free(bits);
        return;
    }
    [glyph replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:bits bytesPerRow:(NSUInteger)stride];
    os_unfair_lock_lock(&screen_lock);
    uint8_t *old_cursor = cursor;
    cursor = bits, cursor_w = w, cursor_h = h, cursor_stride = (uint32_t)stride, cursor_hot_x = hx, cursor_hot_y = hy;
    cursor_tex = glyph;
    os_unfair_lock_unlock(&screen_lock);
    free(old_cursor);
    if (getenv("HV_PVG_CURSOR_LOG")) fprintf(stderr, "pvgcursor glyph %ux%u hot %d,%d stride %u first alpha %u\n", w, h, hx, hy, (uint32_t)stride, bits[(size_t)(h / 2) * stride + (size_t)(w / 2) * 4 + 3]);
}

- (BOOL)hasDisplayLayer {
    os_unfair_lock_lock(&screen_lock);
    BOOL attached = layer != nil;
    os_unfair_lock_unlock(&screen_lock);
    return attached;
}

/* Puts back what the pointer covered, and draws it where the shared page says it is now. */
- (void)drawCursor {
    if ([self hasDisplayLayer]) {
        [self screenChanged];
        return;
    }
    if (!frame || !base) return;
    uint32_t w = frame_w, h = frame_h;
    for (int y = drawn_y; y < drawn_y + drawn_h; y++) memcpy(frame + (size_t)y * w * 4 + (size_t)drawn_x * 4, base + (size_t)y * w * 4 + (size_t)drawn_x * 4, (size_t)drawn_w * 4);
    drawn_w = drawn_h = 0;
    const uint8_t *page = hv_pvg_lite_display_page(lite);
    if (!page) return;
    os_unfair_lock_lock(&screen_lock);
    BOOL c_shown = cursor_shown;
    uint32_t c_w = cursor_w, c_h = cursor_h, c_stride = cursor_stride;
    int c_hx = cursor_hot_x, c_hy = cursor_hot_y;
    uint8_t *c_copy = NULL;
    if (cursor && c_w && c_h && c_stride && (c_shown || page[0xe04])) {
        size_t cbytes = (size_t)c_stride * c_h;
        c_copy = malloc(cbytes);
        if (c_copy) memcpy(c_copy, cursor, cbytes);
    }
    os_unfair_lock_unlock(&screen_lock);
    if (!c_copy) return;
    uint32_t where = __atomic_load_n((const uint32_t *)(page + 0xe00), __ATOMIC_ACQUIRE);
    if (getenv("HV_PVG_CURSOR_LOG")) {
        static uint32_t last;
        if (where != last) fprintf(stderr, "pvgcursor at %u,%u shown %d flag %d\n", where & 0xffff, where >> 16, c_shown, page[0xe04]);
        last = where;
    }
    if (where == 0xffffffff) { free(c_copy); return; }
    /* Bigger than the guest draws it. The hot spot stays where it points. */
    const int scale = cursor_scale();
    int x = (int)(where & 0xffff) - c_hx * scale, y = (int)(where >> 16) - c_hy * scale;
    int cw = (int)c_w * scale, ch = (int)c_h * scale;
    int x0 = x < 0 ? 0 : x, y0 = y < 0 ? 0 : y;
    int x1 = x + cw > (int)w ? (int)w : x + cw, y1 = y + ch > (int)h ? (int)h : y + ch;
    if (x1 <= x0 || y1 <= y0) { free(c_copy); return; }
    for (int py = y0; py < y1; py++) {
        const uint8_t *row = c_copy + (size_t)((py - y) / scale) * c_stride;
        uint8_t *dst = frame + (size_t)py * w * 4 + (size_t)x0 * 4;
        for (int px = x0; px < x1; px++, dst += 4) {
            const uint8_t *src = row + (size_t)((px - x) / scale) * 4;
            uint32_t keep = 255u - src[3];
            dst[0] = (uint8_t)(src[0] + (dst[0] * keep + 127) / 255);
            dst[1] = (uint8_t)(src[1] + (dst[1] * keep + 127) / 255);
            dst[2] = (uint8_t)(src[2] + (dst[2] * keep + 127) / 255);
        }
    }
    free(c_copy);
    drawn_x = x0, drawn_y = y0, drawn_w = x1 - x0, drawn_h = y1 - y0;
}

static NSString *const screen_shaders = @"#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 at [[position]]; float2 uv; };\n"
    "vertex V screen_v(uint i [[vertex_id]], constant float4 &rect [[buffer(0)]]) {\n"
    "  float2 c = float2(i & 1, (i >> 1) & 1);\n"
    "  V o; o.at = float4(rect.xy + c * rect.zw, 0, 1); o.uv = float2(c.x, 1 - c.y); return o; }\n"
    /* The drawable is always screen_w x screen_h, so the screen texture is read 1:1: a
       single texel read instead of a linear sample (four filtered texels) per pixel. */
    "fragment float4 screen_plain(float4 at [[position]], texture2d<float, access::read> t [[texture(0)]]) {\n"
    "  return float4(t.read(uint2(at.xy)).rgb, 1); }\n"
    "fragment float4 screen_linear(float4 at [[position]], texture2d<float, access::read> t [[texture(0)]], texture2d<float, access::read> lut [[texture(1)]], constant uint &mode [[buffer(0)]]) {\n"
    "  float3 c = saturate(t.read(uint2(at.xy)).rgb);\n"
    "  if (mode == 1) c = float3(lut.read(uint2(uint(c.r * 16383.0 + 0.5), 0)).r, lut.read(uint2(uint(c.g * 16383.0 + 0.5), 0)).r, lut.read(uint2(uint(c.b * 16383.0 + 0.5), 0)).r);\n"
    "  return float4(c, 1); }\n"
    "fragment float4 screen_linear_pow(V v [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], constant uint &mode [[buffer(0)]]) {\n"
    "  float3 c = saturate(t.sample(s, v.uv).rgb);\n"
    "  if (mode == 1) c = select(1.055 * powr(c, 1.0 / 2.4) - 0.055, c * 12.92, c <= 0.0031308);\n"
    "  return float4(c, 1); }\n"
    "fragment float4 screen_cursor(V v [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
    "  return t.sample(s, v.uv); }\n";

- (BOOL)prepareScreenForLayer:(CAMetalLayer *)target {
    if (!screen_pipe || !linear_pipe || !cursor_pipe) {
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:screen_shaders options:nil error:&err];
        if (!lib) { [self complain:[NSString stringWithFormat:@"screen shaders: %@", err.localizedDescription]]; return NO; }
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"screen_v"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        d.fragmentFunction = [lib newFunctionWithName:@"screen_plain"];
        screen_pipe = [device newRenderPipelineStateWithDescriptor:d error:&err];
        d.fragmentFunction = [lib newFunctionWithName:@"screen_linear"];
        linear_pipe = [device newRenderPipelineStateWithDescriptor:d error:&err];
        d.fragmentFunction = [lib newFunctionWithName:@"screen_linear_pow"];
        linear_pow_pipe = [device newRenderPipelineStateWithDescriptor:d error:&err];
        d.fragmentFunction = [lib newFunctionWithName:@"screen_cursor"];
        d.colorAttachments[0].blendingEnabled = YES;
        d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        cursor_pipe = [device newRenderPipelineStateWithDescriptor:d error:&err];
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
        screen_sampler = [device newSamplerStateWithDescriptor:sd];
        sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
        cursor_sampler = [device newSamplerStateWithDescriptor:sd];
        if (!srgb_lut) {
            enum { LUT_N = 16384 };
            MTLTextureDescriptor *ld = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                                         width:LUT_N height:1 mipmapped:NO];
            ld.storageMode = MTLStorageModeShared;
            ld.usage = MTLTextureUsageShaderRead;
            srgb_lut = [device newTextureWithDescriptor:ld];
            if (srgb_lut) {
                float *v = malloc(LUT_N * sizeof(float));
                for (int i = 0; i < LUT_N; i++) {
                    float x = (float)i / (LUT_N - 1);
                    v[i] = x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1.0f / 2.4f) - 0.055f;
                }
                [srgb_lut replaceRegion:MTLRegionMake2D(0, 0, LUT_N, 1) mipmapLevel:0 withBytes:v bytesPerRow:LUT_N * sizeof(float)];
                free(v);
            } else {
                [self complain:@"sRGB lookup texture failed"];
            }
        }
        if (!screen_pipe || !linear_pipe || !linear_pow_pipe || !cursor_pipe || !screen_sampler || !cursor_sampler) { [self complain:[NSString stringWithFormat:@"screen pipelines: %@", err.localizedDescription]]; return NO; }
    }
    // Pipelines are shared, but a newly connected monitor has a fresh layer.
    if (prepared_layer != target) {
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        target.device = device;
        target.pixelFormat = MTLPixelFormatBGRA8Unorm;
        target.framebufferOnly = !(gpu_test || cp.on); /* the probe copies the drawable out */
        target.allowsNextDrawableTimeout = YES;
        int drawables = 3;
        { /* HV_PVG_DRAWABLES=2..6: how many drawables the layer keeps in flight. */
            const char *dv = getenv("HV_PVG_DRAWABLES");
            if (dv) { int v = atoi(dv); if (v >= 2 && v <= 6) drawables = v; }
        }
        target.maximumDrawableCount = drawables;
        if (drawables != 3) fprintf(stderr, "hengevm: pvg-metal: maximumDrawableCount %d (HV_PVG_DRAWABLES)\n", drawables);
        { /* private CAMetalLayer knobs, opt-in only (power/latency trade-off) */
            const char *ll = getenv("HV_PVG_LAYER_LOWLATENCY");
            if (ll && atoi(ll) && [target respondsToSelector:sel_registerName("setLowLatency:")])
                ((void (*)(id, SEL, BOOL))objc_msgSend)(target, sel_registerName("setLowLatency:"), YES);
        }
        [CATransaction commit];
        prepared_layer = target;
        fprintf(stderr, "hengevm: pvg-metal: half-float display surfaces are shown %s (HV_PVG_HALF=%s)\n",
                hv_half_mode_get() == 1 ? "as LINEAR light with an sRGB encode" : "as display-encoded values, passed through", hv_half_mode_get() == 1 ? "linear" : "encoded/default");
        if (cp.on) cp_log_layer(self, target);
    }
    return YES;
}

/* The display, drawn by the GPU. Waiting for a drawable can take until the screen's next
   refresh, so that happens on a thread of its own and never holds up the guest's GPU work:
   this only says what to show next. Whatever is newest when a drawable comes is what is shown. */
- (void)kickPresenter:(BOOL)fresh {
    /* screen_lock held */
    if (atomic_load(&stopping)) return;
    if (fresh) screen_requests++;
    if (presenter_running || !layer || !screen_tex || drawable_retry_pending) return;
    if (drawable_retry_cooldown) {
        double delay = drawable_retry_cooldown - now_seconds();
        if (delay > 0) {
            if (!fresh) return;
            // Coalesce fresh work arriving during cooldown; it may be the guest's
            // last update. Automatic retries alone never reopen an exhausted budget.
            drawable_retry_pending = YES;
            uint64_t generation = layer_generation;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay * NSEC_PER_SEC)), presenter, ^{
                os_unfair_lock_lock(&self->screen_lock);
                if (self->layer_generation == generation) {
                    self->drawable_retry_pending = NO;
                    self->drawable_retry_cooldown = self->drawable_retry_deadline = 0;
                    [self kickPresenter:NO];
                }
                os_unfair_lock_unlock(&self->screen_lock);
            });
            return;
        }
        drawable_retry_cooldown = drawable_retry_deadline = 0;
    }
    presenter_running = YES;
    dispatch_async(presenter, ^{ [self presentLoop]; });
}

- (void)showOnLayer:(uint64_t)mapping waitSeq:(uint64_t)seq {
    if (seq) {
        os_unfair_lock_lock(&screen_lock);
        BOOL stale = seq < screen_swap_seq;
        os_unfair_lock_unlock(&screen_lock);
        if (stale) return; /* a newer swap has already been put on screen */
    }
    HvObject *surface = hv_pvg_lite_old_driver(lite) ? [self currentSurface:mapping] : (surfaces[@(mapping)] ?: [self newSurface:mapping]); /* not met yet: a resumed machine's screen */
    if (!surface) { [self complain:[NSString stringWithFormat:@"swap to unknown surface %llu", mapping]]; return; }
    BOOL half = surface->fourcc == 'RGhA';
    os_unfair_lock_lock(&screen_lock);
    id<MTLTexture> existing_scanout = surface->scanout;
    os_unfair_lock_unlock(&screen_lock);
    id<MTLTexture> made_scanout = nil;
    if (!existing_scanout) {
        MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:half ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm
                                                                                     width:surface->surface_w height:surface->surface_h mipmapped:NO];
        t.storageMode = MTLStorageModeShared;
        t.usage = MTLTextureUsageShaderRead;
        if (linear_texture_fits(device, t, surface->first, surface->row, ((id<MTLBuffer>)surface->object).length))
            made_scanout = [(id<MTLBuffer>)surface->object newTextureWithDescriptor:t offset:surface->first bytesPerRow:surface->row];
        if (!made_scanout) { [self complain:[NSString stringWithFormat:@"no scanout for surface %llu, row %llu", mapping, surface->row]]; return; }
    }
    os_unfair_lock_lock(&screen_lock);
    if (seq && seq < screen_swap_seq) { os_unfair_lock_unlock(&screen_lock); return; }
    if (!surface->scanout) {
        surface->scanout = made_scanout; /* the display queue reads it under this lock */
        atomic_fetch_add(&scanout_views_created, 1);
    }
    if (!screen_tex) fprintf(stderr, "hengevm: display scanout format %s (%ux%u)\n",
                             half ? "RGBA16Float" : "BGRA8Unorm", surface->surface_w, surface->surface_h);
    on_screen = mapping;
    if (seq) screen_swap_seq = seq;
    screen_tex = surface->scanout, screen_half = half, screen_w = surface->surface_w, screen_h = surface->surface_h;
    /* seq 0 is a re-show (layer attach / resume): wait for the last swap already on screen.
       Only swaps carry an event signal now; do not borrow an arbitrary latest submit seq. */
    if (seq && seq > screen_wait_seq) screen_wait_seq = seq;
    screen_dirty = YES;
    [self kickPresenter:YES];
    os_unfair_lock_unlock(&screen_lock);
}

/* The visible half of a swap, on the display queue. The worker published the surface in
   display_surfaces, so no guest state is touched here. Its scanout view is made here on the
   first use (off screen_lock), not for every surface the guest creates. If the surface is not
   known yet (first frame after a resume, old driver, strange format) the worker makes it the
   old way and shows it after; that is the only path that queues behind GPU work. */
- (void)displaySwap:(uint64_t)mapping seq:(uint64_t)seq {
    /* macOS 14's driver reuses mapping ids for new surfaces without saying so; currentSurface
       notices by comparing descriptions, and that check belongs to the worker. Keep it there. */
    if (!hv_pvg_lite_old_driver(lite) && [self hasDisplayLayer]) {
        HvObject *surface = nil;
        id<MTLTexture> existing_scanout = nil;
        BOOL stale = NO;
        os_unfair_lock_lock(&screen_lock);
        if (seq < screen_swap_seq) stale = YES;
        else {
            surface = display_surfaces[@(mapping)];
            existing_scanout = surface ? surface->scanout : nil;
        }
        os_unfair_lock_unlock(&screen_lock);
        if (stale) return;
        if (surface && !existing_scanout && lazy_scanout) {
            id<MTLTexture> made = [self makeScanoutForSurface:surface];
            if (made) {
                os_unfair_lock_lock(&screen_lock);
                BOOL current = seq >= screen_swap_seq && display_surfaces[@(mapping)] == surface;
                if (current && !surface->scanout) {
                    surface->scanout = made;
                    atomic_fetch_add(&scanout_views_created, 1);
                    atomic_fetch_add(&scanout_lazy_created, 1);
                }
                os_unfair_lock_unlock(&screen_lock);
                if (!current) return;
            }
        }
        os_unfair_lock_lock(&screen_lock);
        if (seq < screen_swap_seq) { os_unfair_lock_unlock(&screen_lock); return; }
        if (surface && display_surfaces[@(mapping)] == surface && surface->scanout) {
            BOOL half = surface->fourcc == 'RGhA';
            if (!screen_tex) fprintf(stderr, "hengevm: display scanout format %s (%ux%u)\n",
                                     half ? "RGBA16Float" : "BGRA8Unorm", surface->surface_w, surface->surface_h);
            on_screen = mapping;
            screen_swap_seq = seq;
            screen_tex = surface->scanout, screen_half = half, screen_w = surface->surface_w, screen_h = surface->surface_h;
            if (seq > screen_wait_seq) screen_wait_seq = seq;
            screen_dirty = YES;
            [self kickPresenter:YES];
            os_unfair_lock_unlock(&screen_lock);
            return;
        }
        os_unfair_lock_unlock(&screen_lock);
    }
    dispatch_async(worker, ^{ [self present:mapping waitSeq:seq]; });
}

/* The pointer moved or changed: the screen again, with no need to go through the GPU queue's worker. */
- (void)screenChanged {
    os_unfair_lock_lock(&screen_lock);
    if (screen_tex) {
        screen_dirty = YES;
        [self kickPresenter:YES];
    }
    os_unfair_lock_unlock(&screen_lock);
}

- (void)presentLoop {
    for (;;) @autoreleasepool {
        os_unfair_lock_lock(&screen_lock);
        if (!screen_dirty || !layer) {
            presenter_running = NO;
            os_unfair_lock_unlock(&screen_lock);
            return;
        }
        screen_dirty = NO;
        CAMetalLayer *target = layer; // retained across nextDrawable and a concurrent disconnect
        uint64_t generation = layer_generation, requests = screen_requests;
        id<MTLTexture> tex = screen_tex, ctex = cursor_tex;
        BOOL half = screen_half, shown = cursor_shown;
        uint32_t W = screen_w, H = screen_h, cw0 = cursor_w, ch0 = cursor_h;
        int hx = cursor_hot_x, hy = cursor_hot_y;
        uint64_t wait = screen_wait_seq;
        os_unfair_lock_unlock(&screen_lock);
        if (![self prepareScreenForLayer:target]) {
            os_unfair_lock_lock(&screen_lock);
            BOOL changed = layer_generation != generation;
            if (!changed) presenter_running = NO;
            os_unfair_lock_unlock(&screen_lock);
            if (changed) continue;
            return;
        }
        /* Wait for the swap's drawing BEFORE acquiring nextDrawable so a stalled guest
           worker/GPU never pins one of the layer's 3 drawables. */
        if (present_cpuwait && wait && gpu_event) {
            double w0 = stall_ms > 0 ? now_seconds() : 0;
            BOOL superseded = NO;
            while (!atomic_load(&stopping) && gpu_event.signaledValue < wait) {
                if ([gpu_event waitUntilSignaledValue:wait timeoutMS:2]) break;
                os_unfair_lock_lock(&screen_lock);
                BOOL changed = layer_generation != generation || layer != target;
                BOOL newer = screen_wait_seq > wait;
                if (newer) screen_dirty = YES;
                os_unfair_lock_unlock(&screen_lock);
                if (changed || newer || atomic_load(&stopping)) { superseded = YES; break; }
            }
            if (w0) {
                double dt = (now_seconds() - w0) * 1e3;
                if (dt >= 0.5) {
                    atomic_fetch_add(&present_wait_n, 1);
                    atomic_fetch_add(&present_wait_ns, (uint64_t)(dt * 1e6));
                }
                if (dt >= stall_ms)
                    pvg_stall_log("pvg-present-wait %.1f ms waitseq=%llu superseded=%d",
                                  dt, (unsigned long long)wait, superseded ? 1 : 0);
            }
            if (superseded || atomic_load(&stopping)) {
                if (superseded) atomic_fetch_add(&present_wait_superseded, 1);
                if (atomic_load(&stopping)) {
                    os_unfair_lock_lock(&screen_lock);
                    presenter_running = NO;
                    os_unfair_lock_unlock(&screen_lock);
                    return;
                }
                continue;
            }
        }
        CGSize want = CGSizeMake(W, H);
        if (!CGSizeEqualToSize(target.drawableSize, want)) {
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            target.drawableSize = want;
            [CATransaction commit];
        }
        double dwait_ms = 0;
        double d0 = stall_ms > 0 ? now_seconds() : 0;
        id<CAMetalDrawable> drawable = [target nextDrawable]; /* the wait is here */
        if (stall_ms > 0) {
            double dt = (now_seconds() - d0) * 1e3;
            dwait_ms = dt;
            if (!drawable) pvg_stall_log("pvg-drawable nil %.1f ms %ux%u", dt, W, H);
            else if (dt >= stall_ms) pvg_stall_log("pvg-drawable %.1f ms %ux%u", dt, W, H);
        }
        if (!drawable) {
            os_unfair_lock_lock(&screen_lock);
            screen_dirty = YES;
            BOOL changed = layer_generation != generation;
            if (!changed) {
                presenter_running = NO;
                double now = now_seconds();
                if (!drawable_retry_deadline) drawable_retry_deadline = now + 2;
                BOOL exhausted = now >= drawable_retry_deadline;
                if (exhausted) {
                    drawable_retry_cooldown = now + 1;
                    // A fresh frame/cursor event received while nextDrawable waited
                    // must not lose its wakeup at the transition into cooldown.
                    if (screen_requests != requests) [self kickPresenter:YES];
                } else {
                    // A monitor can connect before its first drawable is available.
                    // Retry even if the guest is idle, but never poll a hidden target forever.
                    drawable_retry_pending = YES;
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 16 * NSEC_PER_MSEC), presenter, ^{
                        os_unfair_lock_lock(&self->screen_lock);
                        if (self->layer_generation == generation) {
                            self->drawable_retry_pending = NO;
                            [self kickPresenter:NO];
                        }
                        os_unfair_lock_unlock(&self->screen_lock);
                    });
                }
            }
            os_unfair_lock_unlock(&screen_lock);
            if (changed) continue;
            return;
        }
        /* Something newer came during the wait? Then that is the frame to show. */
        os_unfair_lock_lock(&screen_lock);
        tex = screen_tex, half = screen_half, ctex = cursor_tex, shown = cursor_shown;
        cw0 = cursor_w, ch0 = cursor_h, hx = cursor_hot_x, hy = cursor_hot_y;
        wait = screen_wait_seq;
        BOOL same_target = layer_generation == generation && layer == target;
        BOOL same_size = screen_w == W && screen_h == H;
        if (same_target && same_size) {
            screen_dirty = NO;
            drawable_retry_deadline = 0;
        }
        os_unfair_lock_unlock(&screen_lock);
        if (!same_target || !same_size) { /* a target or mode change during nextDrawable */
            os_unfair_lock_lock(&screen_lock);
            screen_dirty = YES;
            os_unfair_lock_unlock(&screen_lock);
            continue;
        }
        if (atomic_load(&stopping)) {
            os_unfair_lock_lock(&screen_lock);
            presenter_running = NO;
            os_unfair_lock_unlock(&screen_lock);
            return;
        }
        if (present_cpuwait && wait && gpu_event) {
            /* If a newer swap arrived while waiting in nextDrawable, make sure its event is ready too. */
            while (!atomic_load(&stopping) && gpu_event.signaledValue < wait) {
                if ([gpu_event waitUntilSignaledValue:wait timeoutMS:2]) break;
                os_unfair_lock_lock(&screen_lock);
                BOOL changed = layer_generation != generation || layer != target;
                BOOL newer = screen_wait_seq > wait;
                if (newer) screen_dirty = YES;
                os_unfair_lock_unlock(&screen_lock);
                if (changed || newer || atomic_load(&stopping)) {
                    os_unfair_lock_lock(&screen_lock);
                    screen_dirty = YES;
                    os_unfair_lock_unlock(&screen_lock);
                    wait = 0;
                    break;
                }
            }
            if (!wait && screen_dirty) continue;
        }
        id<MTLCommandBuffer> cb = [present_queue commandBuffer];
        if (!cb) {
            os_unfair_lock_lock(&screen_lock);
            screen_dirty = YES;
            presenter_running = NO;
            os_unfair_lock_unlock(&screen_lock);
            return;
        }
        if (!present_cpuwait && wait && gpu_event) [cb encodeWaitForEvent:gpu_event value:wait];
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
        BOOL use_lut = half && srgb_lut != nil;
        [e setRenderPipelineState:half ? (use_lut ? linear_pipe : linear_pow_pipe) : screen_pipe];
        float rect[4] = {-1, -1, 2, 2};
        [e setVertexBytes:rect length:sizeof rect atIndex:0];
        [e setFragmentTexture:tex atIndex:0];
        [e setFragmentSamplerState:screen_sampler atIndex:0];
        if (half) {
            uint32_t half_mode = (uint32_t)hv_half_mode_get();
            [e setFragmentBytes:&half_mode length:sizeof half_mode atIndex:0];
            if (use_lut) [e setFragmentTexture:srgb_lut atIndex:1];
        }
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        const uint8_t *page = hv_pvg_lite_display_page(lite);
        uint32_t where = page ? __atomic_load_n((const uint32_t *)(page + 0xe00), __ATOMIC_ACQUIRE) : 0xffffffff;
        if (ctex && W && H && where != 0xffffffff && (shown || page[0xe04])) {
            const float scale = cursor_scale();
            float x = (float)(where & 0xffff) - hx * scale, y = (float)(where >> 16) - hy * scale;
            float cw = cw0 * scale, ch = ch0 * scale;
            float r[4] = {x / W * 2 - 1, 1 - (y + ch) / H * 2, cw / W * 2, ch / H * 2};
            [e setRenderPipelineState:cursor_pipe];
            [e setVertexBytes:r length:sizeof r atIndex:0];
            [e setFragmentTexture:ctex atIndex:0];
            static _Atomic uint64_t sharp_next_ns;
            static _Atomic int sharp_cached = 1;
            uint64_t sn = now_ns();
            if (sn >= atomic_load_explicit(&sharp_next_ns, memory_order_relaxed)) {
                NSNumber *sharpSetting = [[NSUserDefaults standardUserDefaults] objectForKey:@"henge.cursor.sharp"];
                atomic_store_explicit(&sharp_cached, !(sharpSetting && !sharpSetting.boolValue), memory_order_relaxed);
                atomic_store_explicit(&sharp_next_ns, sn + 1000000000ull, memory_order_relaxed);
            }
            [e setFragmentSamplerState:atomic_load_explicit(&sharp_cached, memory_order_relaxed) ? cursor_sampler : screen_sampler atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
        [e endEncoding];
        if (cp.on) cp_capture_post(self, drawable.texture, W, H, cb);
#if !TARGET_OS_IPHONE
        if (gpu_test) { /* the same pixels for a screenshot: this is the path a phone runs */
            NSUInteger bytes = (NSUInteger)W * H * 4;
            if (!test_readback || test_readback.length < bytes) test_readback = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> rb = test_readback;
            id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
            [b copyFromTexture:drawable.texture sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1)
                      toBuffer:rb destinationOffset:0 destinationBytesPerRow:(NSUInteger)W * 4 destinationBytesPerImage:bytes];
            [b endEncoding];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                (void)done;
                dispatch_async(self->worker, ^{
                    if (!self->frame || self->frame_w != W || self->frame_h != H) {
                        self->frame = malloc((size_t)W * H * 4), self->frame_w = W, self->frame_h = H;
                    }
                    memcpy(self->frame, rb.contents, (size_t)W * H * 4);
                    self->frames++;
                });
            }];
        }
#endif
        // Serialize the final check and commit with set_layer: a switch that has
        // returned must not be followed by a commit to its old target.
        double p_commit = 0;
        __block uint64_t pseq = 0;
        os_unfair_lock_lock(&present_commit_lock);
        os_unfair_lock_lock(&screen_lock);
        BOOL target_current = layer_generation == generation && layer == target;
        os_unfair_lock_unlock(&screen_lock);
        if (target_current) {
            if (stall_ms > 0) {
                p_commit = CACurrentMediaTime();
                double sm = stall_ms;
                uint32_t pw = W, ph = H;
                double pdwait = dwait_ms;
                [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    double now_s = CACurrentMediaTime();
                    double wall_ms = (now_s - p_commit) * 1e3;
                    double gpu_ms = done.GPUEndTime > done.GPUStartTime ? (done.GPUEndTime - done.GPUStartTime) * 1e3 : 0;
                    double startwait_ms = done.GPUStartTime > 0 ? (done.GPUStartTime - p_commit) * 1e3 : -1;
                    double tail_ms = done.GPUEndTime > 0 ? (now_s - done.GPUEndTime) * 1e3 : -1;
                    if (wall_ms >= sm || gpu_ms >= sm)
                        pvg_stall_log("pvg-present-gpu seq=%llu wall=%.1fms gpu=%.1fms startwait=%.1fms tail=%.1fms dwait=%.1fms %ux%u waitseq=%llu",
                                      (unsigned long long)pseq, wall_ms, gpu_ms, startwait_ms, tail_ms, pdwait, pw, ph,
                                      (unsigned long long)wait);
                }];
            }
            [cb presentDrawable:drawable];
            pseq = atomic_fetch_add(&cb_seq, 1) + 1;
            double pc0 = stall_ms > 0 ? CACurrentMediaTime() : 0;
            [cb commit];
            if (pc0) {
                double pcommit_ms = (CACurrentMediaTime() - pc0) * 1e3;
                if (pcommit_ms >= stall_ms)
                    pvg_stall_log("pvg-present-commit %.2f ms seq=%llu %ux%u", pcommit_ms, (unsigned long long)pseq, W, H);
            }
            gpu_frames++;
        } else {
            os_unfair_lock_lock(&screen_lock);
            screen_dirty = YES;
            os_unfair_lock_unlock(&screen_lock);
        }
        os_unfair_lock_unlock(&present_commit_lock);
    }
}

/* What the display should show: at most a few times a second by CPU, for tests and the boot's first frames. */
- (void)present:(uint64_t)mapping {
    [self present:mapping waitSeq:0];
}

- (void)present:(uint64_t)mapping waitSeq:(uint64_t)seq {
    if (atomic_load(&stopping)) return;
    double now = now_seconds();
    if (seq) {
        os_unfair_lock_lock(&screen_lock);
        BOOL stale = seq < screen_swap_seq;
        os_unfair_lock_unlock(&screen_lock);
        if (stale) return;
    }
    os_unfair_lock_lock(&screen_lock);
    on_screen = mapping;
    if (seq > screen_swap_seq) screen_swap_seq = seq; /* also makes a late fallback from before a detach stale */
    if (seq > screen_wait_seq) screen_wait_seq = seq; /* the swap's event signal exists even on the CPU path */
    os_unfair_lock_unlock(&screen_lock);
    if ([self hasDisplayLayer]) {
        late = NO;
        [self showOnLayer:mapping waitSeq:seq];
        return;
    }
    if (now - last_capture < 0.066) { /* 15 a second is plenty until this is GPU work */
        late_mapping = mapping, late = YES;
        if (!late_queued) {
            late_queued = YES;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 70 * NSEC_PER_MSEC), worker, ^{
                self->late_queued = NO;
                if (self->late) [self present:self->late_mapping];
            });
        }
        return;
    }
    late = NO;
    HvObject *surface = hv_pvg_lite_old_driver(lite) ? [self currentSurface:mapping] : (surfaces[@(mapping)] ?: [self newSurface:mapping]); /* not met yet: a resumed machine's screen */
    if (!surface) { [self complain:[NSString stringWithFormat:@"swap to unknown surface %llu", mapping]]; return; }
    last_capture = now;
    [self waitForPendingCommits]; /* the CPU copies the pixels here, so the GPU must be done with them */
    NSUInteger bpp = surface->fourcc == 'RGhA' ? 8 : 4, row = surface->row;
    uint32_t w = surface->surface_w, h = surface->surface_h;
    if (!frame || !base || frame_w != w || frame_h != h) {
        uint8_t *new_base = malloc((size_t)w * h * 4);
        uint8_t *new_frame = calloc((size_t)w * h, 4); /* the old one may be on screen for a moment yet: a small leak beats a crash */
        if (!new_base || !new_frame) { free(new_base); free(new_frame); return; }
        free(base);
        base = new_base;
        os_unfair_lock_lock(&screen_lock);
        uint8_t *old = frame;
        frame = new_frame;
        frame_w = w, frame_h = h;
        os_unfair_lock_unlock(&screen_lock);
        if (old) {
            if (!retired_frames) retired_frames = [NSMutableArray new];
            [retired_frames addObject:[NSValue valueWithPointer:old]];
        }
        drawn_w = drawn_h = 0;
    }
    uint8_t *out = base;
    const uint8_t *src = surface->mapped + surface->first;
    const uint8_t *lut = half_to_byte();
    if (bpp == 8) {
        for (uint32_t y = 0; y < h; y++) {
            const uint16_t *in = (const uint16_t *)(src + y * row);
            uint8_t *o = out + (size_t)y * w * 4;
            for (uint32_t x = 0; x < w; x++, in += 4, o += 4) {
                o[0] = lut[in[2]], o[1] = lut[in[1]], o[2] = lut[in[0]], o[3] = 255;
            }
        }
    } else {
        for (uint32_t y = 0; y < h; y++) memcpy(out + (size_t)y * w * 4, src + y * row, (size_t)w * 4);
    }
    memcpy(frame, base, (size_t)w * h * 4);
    drawn_w = drawn_h = 0;
    [self drawCursor];
    frames++;
}

#if !TARGET_OS_IPHONE
/* Debugging: HV_PVG_SHOT=prefix keeps what is on the display, every HV_PVG_SHOT_SECS seconds it has changed. */
- (void)saveShot {
    if (!frame || frames == frames_shot) return;
    frames_shot = frames;
    char path[1100];
    snprintf(path, sizeof path, "%s-%04u.png", shot, shots++);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(frame, frame_w, frame_h, 8, (size_t)frame_w * 4, cs, (CGBitmapInfo)kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    if (dest) {
        CGImageDestinationAddImage(dest, img, NULL);
        CGImageDestinationFinalize(dest);
        CFRelease(dest);
    }
    CFRelease(url), CGImageRelease(img), CGContextRelease(ctx), CGColorSpaceRelease(cs);
}
#endif

@end

/* A tiny draw on a queue of its own, run only while the watchdog thinks the main queue is stuck.
   A small startwait here says the GPU can still schedule work, so our own queue is head-of-line
   blocked; the same startwait on both queues says the GPU itself is not available. */
static void hv_pvg_probe_submit(HvReplay *r) {
    if (!r || !r->probe_queue || !r->probe_buf || atomic_load(&r->stopping)) return;
    if (atomic_load(&r->probe_inflight) >= 4) return;
    uint64_t now = now_ns();
    uint64_t last = atomic_load(&r->probe_last_submit_ns);
    if (last && now - last < 200000000ull) return; /* at most five probes a second */
    atomic_store(&r->probe_last_submit_ns, now);
    atomic_fetch_add(&r->probe_inflight, 1);
    id<MTLCommandBuffer> cb = [r->probe_queue commandBuffer];
    if (!cb) { atomic_fetch_sub(&r->probe_inflight, 1); return; }
    uint64_t pseq = atomic_fetch_add(&r->probe_seq, 1) + 1;
    double t0 = CACurrentMediaTime();
    __block double commit_ms = 0;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        double now_s = CACurrentMediaTime();
        double wall_ms = (now_s - t0) * 1e3;
        double gpu_ms = done.GPUEndTime > done.GPUStartTime ? (done.GPUEndTime - done.GPUStartTime) * 1e3 : 0;
        double startwait_ms = done.GPUStartTime > 0 ? (done.GPUStartTime - t0) * 1e3 : -1;
        double tail_ms = done.GPUEndTime > 0 ? (now_s - done.GPUEndTime) * 1e3 : -1;
        uint64_t wait_us = startwait_ms > 0 ? (uint64_t)(startwait_ms * 1000.0) : 0;
        atomic_store(&r->probe_last_wait_us, wait_us);
        atomic_store(&r->probe_last_gpu_us, gpu_ms > 0 ? (uint64_t)(gpu_ms * 1000.0) : 0);
        atomic_store(&r->probe_last_done_ns, now_ns());
        atomic_fetch_add(&r->probe_count, 1);
        uint64_t prev = atomic_load(&r->probe_max_wait_us);
        while (wait_us > prev && !atomic_compare_exchange_weak(&r->probe_max_wait_us, &prev, wait_us)) {}
        pvg_stall_log("pvg-probe seq=%llu wall=%.1fms gpu=%.1fms startwait=%.1fms tail=%.1fms commit=%.2fms",
                      (unsigned long long)pseq, wall_ms, gpu_ms, startwait_ms, tail_ms, commit_ms);
        atomic_fetch_sub(&r->probe_inflight, 1);
    }];
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b fillBuffer:r->probe_buf range:NSMakeRange(0, 16) value:0];
    [b endEncoding];
    double c0 = CACurrentMediaTime();
    [cb commit];
    commit_ms = (CACurrentMediaTime() - c0) * 1e3;
}

HvPvgMetal *hv_pvg_metal_create(HvPvgLite *lite) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        { /* Let Metal compile more than one pipeline at a time (cold first-use compiles only). */
            SEL sm = sel_registerName("setShouldMaximizeConcurrentCompilation:");
            if ([dev respondsToSelector:sm] && !(getenv("HV_PVG_MAXCOMP") && atoi(getenv("HV_PVG_MAXCOMP")) == 0)) {
                ((void (*)(id, SEL, BOOL))objc_msgSend)(dev, sm, YES);
            }
        }
        if (![dev respondsToSelector:@selector(newRenderPipelineDescriptorWithSerializedData:deserializationContext:)]) {
            fprintf(stderr, "hengevm: pvg-metal: this Metal cannot read serialized pipelines; no drawing\n");
            return NULL;
        }
        Protocol *proto = objc_getProtocol("MTLDeserializationContext");
        if (proto) class_addProtocol([HvContext class], proto);
        HvReplay *r = [HvReplay new];
        r->lite = lite;
        r->completions = dispatch_group_create();
        r->device = dev;
        /* Uncommitted command buffers count against this limit and commandBuffer blocks at
           it. Keep room for the pending commit FIFO on top of the in-flight guest work. */
        int queue_max_cb = 256;
        r->queue = [dev newCommandQueueWithMaxCommandBufferCount:256];
        if (!r->queue) { r->queue = [dev newCommandQueueWithMaxCommandBufferCount:64]; queue_max_cb = 64; }
        r->present_queue = [dev newCommandQueueWithMaxCommandBufferCount:8];
        r->orig_main_prio = -1;
        r->orig_present_prio = -1;
        r->stall_ms = getenv("HV_STALL_MS") ? atof(getenv("HV_STALL_MS")) : 0.0;
        if (r->stall_ms < 0) r->stall_ms = 0.0;
        {
            const char *tf = getenv("HV_PVG_TRACE_FILE");
            NSString *docs = tf ? [[NSString stringWithUTF8String:tf] stringByDeletingLastPathComponent]
                                : [NSHomeDirectory() stringByAppendingPathComponent:@"Documents"];
            r->ab_control_path = [docs stringByAppendingPathComponent:@"pvg-ab.txt"];
        }
        {
            /* HV_PVG_QUEUE_PRIO=0 turns the private queue-priority experiment off. */
            const char *qp = getenv("HV_PVG_QUEUE_PRIO");
            r->live_prio = !(qp && atoi(qp) == 0);
            /* HV_PVG_COMPLETION_Q=0 keeps Metal's default completion queue. */
            const char *cq = getenv("HV_PVG_COMPLETION_Q");
            r->compq_on = !(cq && atoi(cq) == 0);
            [r pollAbControl];
            if (r->live_prio) {
                hv_queue_set_prio_ex(r->queue, 0, "main", &r->orig_main_prio);
                hv_queue_set_prio_ex(r->present_queue, 0, "present", &r->orig_present_prio);
            }
            if (r->compq_on) {
                r->completion_q = dispatch_queue_create("hengevm.pvg.complete",
                    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
                SEL sc = sel_registerName("setCompletionQueue:");
                BOOL a = NO, b = NO;
                if ([r->queue respondsToSelector:sc]) { ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(r->queue, sc, r->completion_q); a = YES; }
                if ([r->present_queue respondsToSelector:sc]) { ((void (*)(id, SEL, dispatch_queue_t))objc_msgSend)(r->present_queue, sc, r->completion_q); b = YES; }
                fprintf(stderr, "hengevm: pvg-metal: completion queue main=%d present=%d\n", a, b);
            }
        }
        r->gpu_event = [dev newSharedEvent];
        r->worker = dispatch_queue_create("hengevm.pvg", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        r->display = dispatch_queue_create("hengevm.pvg.display", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        r->compile = dispatch_queue_create("hengevm.pvg.archive-state", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        {
            const char *cw = getenv("HV_PVG_COMPILE_WORKERS");
            int n = cw ? atoi(cw) : 2;
            if (n < 1) n = 1;
            if (n > 4) n = 4;
            NSMutableArray<dispatch_queue_t> *workers = [NSMutableArray arrayWithCapacity:(NSUInteger)n];
            for (int i = 0; i < n; i++)
                [workers addObject:dispatch_queue_create([[NSString stringWithFormat:@"hengevm.pvg.compile.%d", i] UTF8String],
                    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0))];
            r->compile_workers = workers;
        }
        r->presenter = dispatch_queue_create("hengevm.present", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
        r->archive_io = dispatch_queue_create("hengevm.pvg.archive", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
        r->screen_lock = OS_UNFAIR_LOCK_INIT;
        r->present_commit_lock = OS_UNFAIR_LOCK_INIT;
        r->stamp_lock = OS_UNFAIR_LOCK_INIT;
        r->complaint_lock = OS_UNFAIR_LOCK_INIT;
        r->archive_lock = OS_UNFAIR_LOCK_INIT;
        r->cache_lock = OS_UNFAIR_LOCK_INIT;
        r->stamp_gates = [NSMutableArray new];
        r->stamp_head = 0;
        r->stats_t0 = r->stats_t_last = now_seconds();
        r->display_surfaces = [NSMutableDictionary new];
        const char *max_inflight = getenv("HV_PVG_MAX_INFLIGHT");
        int inflight_limit = max_inflight ? atoi(max_inflight) : 6;
        r->inflight_limit = inflight_limit > 0 ? MIN(inflight_limit, 64) : 0;
        r->inflight_wake = dispatch_semaphore_create(0);
        const char *max_pending = getenv("HV_PVG_PENDING_MAX");
        int pending_limit = max_pending ? atoi(max_pending) : 64;
        if (pending_limit > 0) {
            int room = queue_max_cb - (inflight_limit > 0 ? inflight_limit : 0);
            if (room < 1) room = 1;
            if (pending_limit > room) pending_limit = room;
        }
        r->pending_max = pending_limit > 0 ? MIN(pending_limit, 256) : 64;
        {
            const char *pmb = getenv("HV_PVG_PENDING_MB");
            int pmv = pmb ? atoi(pmb) : 256;
            r->pending_tex_budget = pmv > 0 ? (uint64_t)pmv << 20 : 0;
            const char *amb = getenv("HV_PVG_ACTIVE_TEX_MB");
            int amv = amb ? atoi(amb) : 512;
            r->active_tex_budget = amv > 0 ? (uint64_t)amv << 20 : 0;
        }
        [r startCommitQueue];
        r->mapped_textures = [NSMutableDictionary new];
        {
            const char *v = NULL;
            r->pipe_cache_on = !(v = getenv("HV_PVG_PIPE_CACHE")) || strcmp(v, "0") != 0;
            r->pipe_prekey_on = r->pipe_cache_on && (!(v = getenv("HV_PVG_PIPE_PREKEY")) || strcmp(v, "0") != 0);
            r->func_cache_on = !(v = getenv("HV_PVG_FUNC_CACHE")) || strcmp(v, "0") != 0;
            r->mapped_cache_on = !(v = getenv("HV_PVG_MAPPED_CACHE")) || strcmp(v, "0") != 0;
            r->archive_index_on = !(v = getenv("HV_PVG_ARCHIVE_INDEX")) || strcmp(v, "0") != 0;
            int pm = (v = getenv("HV_PVG_PIPE_CACHE_MAX")) ? atoi(v) : 1024;
            if (pm < 64) pm = 64;
            if (pm > 8192) pm = 8192;
            r->pipeline_cache_max = (unsigned)pm;
            int pk = (v = getenv("HV_PVG_PIPE_PREKEY_MAX")) ? atoi(v) : 512;
            if (pk < 32) pk = 32;
            if (pk > 4096) pk = 4096;
            r->pipeline_prekey_max = (unsigned)pk;
        }
        if (r->pipe_cache_on) {
            r->pipeline_ready = [NSMutableDictionary new];
            r->pipeline_ready_order = [NSMutableArray new];
            r->pipeline_inflight = [NSMutableDictionary new];
            r->pipeline_prekeys = [NSMutableDictionary new];
        }
        if (r->func_cache_on) {
            r->function_cache = [NSCache new];
            r->function_cache.countLimit = 256;
            r->function_cache.totalCostLimit = 64u << 20;
        }
        r->surfaces = [NSMutableDictionary new];
        r->planar = [NSMutableDictionary new];
        r->planar_uses = [NSMutableDictionary new];
        r->planar_hashes = [NSMutableDictionary new];
        r->complaints = [NSMutableSet new];
        r->inflight_lock = OS_UNFAIR_LOCK_INIT;
        r->inflight_list = [NSMutableArray new];
        r->readback_queue = dispatch_queue_create("hengevm.pvg.readback",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        const char *lazy = getenv("HV_PVG_LAZY_SCANOUT");
        r->lazy_scanout = !lazy || strcmp(lazy, "0") != 0;
        r->tally = getenv("HV_PVG_TALLY") != NULL;
        /* Per-record timers used to need HV_PVG_DETAIL=1; with HV_STALL_MS set a slow exec
           is rare enough that its breakdown is worth a clock read per record by default. */
        const char *v = NULL;
        r->detail_timing = (v = getenv("HV_PVG_DETAIL")) ? atoi(v) != 0 : (r->stall_ms > 0);
        r->present_cpuwait = !(v = getenv("HV_PVG_PRESENT_CPUWAIT")) || strcmp(v, "0") != 0;
        r->gpu_test = getenv("HV_PVG_GPU_TEST") != NULL;
        const char *keepwarm = getenv("HV_PVG_KEEPWARM_MS");
        r->keepwarm_ms = keepwarm ? atoi(keepwarm) : 0;
        if (r->keepwarm_ms < 0) r->keepwarm_ms = 0;
        const char *video = getenv("HV_VTDEC_METAL");
        if (video && !strcmp(video, "1") && !getenv("HV_PVG_SURFACE_DUMP") && !getenv("HV_PVG_HOST_DUMP") &&
            CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, dev, NULL, &r->video_textures) == kCVReturnSuccess) {
            r->video_budget = [HvVideoBudget new];
            r->video_frames = [NSMutableArray new];
        }
        r->shot = getenv("HV_PVG_SHOT");
        cp_start(r);
        [r openArchive];
        {
            uint64_t t0 = now_ns();
            atomic_store(&r->wd_last_submit_ns, t0);
            atomic_store(&r->wd_worker_start_ns, t0);
            atomic_store(&r->wd_worker_end_ns, t0);
            atomic_store(&r->wd_last_commit_ns, t0);
            atomic_store(&r->wd_backlog_start_ns, t0);
            atomic_store(&r->wd_last_complete_ns, t0);
            r->wd_fps_last_ns = t0;
        }
        if (r->stall_ms > 0) {
            r->probe_queue = [dev newCommandQueueWithMaxCommandBufferCount:8];
            if (!(getenv("HV_PVG_QUEUE_PRIO") && atoi(getenv("HV_PVG_QUEUE_PRIO")) == 0)) hv_queue_set_prio(r->probe_queue, 2, "probe");
            r->probe_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
            dispatch_queue_t wdq = dispatch_queue_create("hengevm.pvg.watchdog", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
            dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, wdq);
            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC), 25 * NSEC_PER_MSEC, 5 * NSEC_PER_MSEC);
            HvReplay *__weak weak = r;
            dispatch_source_set_event_handler(timer, ^{
                HvReplay *w = weak;
                if (!w || atomic_load(&w->stopping)) return;
                uint64_t ls = atomic_load(&w->wd_last_submit_ns);
                uint64_t lws = atomic_load(&w->wd_worker_start_ns);
                uint64_t lwe = atomic_load(&w->wd_worker_end_ns);
                uint64_t lc = atomic_load(&w->wd_last_complete_ns);
                uint64_t lb = atomic_load(&w->wd_backlog_start_ns);
                uint64_t now = now_ns(); /* sample AFTER timestamp loads to prevent unsigned underflow */
                int inf = atomic_load(&w->inflight);
                if (inf > w->wd_peak) w->wd_peak = inf;
                double pending_ms = (ls > lws && now > ls) ? (double)(now - ls) / 1e6 : 0.0;
                double worker_busy_ms = (lws > lwe && now > lws) ? (double)(now - lws) / 1e6 : 0.0;
                uint64_t progress = lc > lb ? lc : lb;
                double silent_ms = (inf > 0 && now > progress) ? (double)(now - progress) / 1e6 : 0.0;
                double thresh_ms = w->stall_ms * 1.5;
                if (thresh_ms < 30.0) thresh_ms = 30.0;
                int bad = pending_ms >= thresh_ms || worker_busy_ms >= thresh_ms || (inf > 0 && silent_ms >= thresh_ms);
                if (bad) hv_pvg_probe_submit(w);
                double now_s = (double)now / 1e9;
                if (bad && (w->wd_last_report_s == 0.0 || now_s - w->wd_last_report_s >= 0.5)) {
                    w->wd_last_report_s = now_s;
                    uint64_t pwait = atomic_load(&w->probe_last_wait_us);
                    uint64_t pgpu = atomic_load(&w->probe_last_gpu_us);
                    uint64_t pdone = atomic_load(&w->probe_last_done_ns);
                    uint64_t pmax = atomic_load(&w->probe_max_wait_us);
                    now = now_ns();
                    double page = pdone ? (now > pdone ? (double)(now - pdone) / 1e6 : 0.0) : -1.0;
                    double ws_ago = lws ? (now > lws ? (double)(now - lws) / 1e6 : 0.0) : -1.0;
                    double we_ago = lwe ? (now > lwe ? (double)(now - lwe) / 1e6 : 0.0) : -1.0;
                    NSProcessInfo *pi = [NSProcessInfo processInfo];
                    long therm = (long)pi.thermalState;
                    int lowp = 0;
#if TARGET_OS_IPHONE
                    lowp = pi.isLowPowerModeEnabled ? 1 : 0;
#endif
                    pvg_stall_log("pvg-watchdog pending=%.1fms silent=%.1fms inflight=%d pending=%d commit_busy=%d peak=%d commits=%llu completions=%llu worker_start_ago=%.1fms worker_end_ago=%.1fms probe_last=%.1fms probe_gpu=%.1fms probe_age=%.1fms probe_peak=%.1fms probe_n=%llu probe_inflight=%llu thermal=%ld lowpower=%d",
                                  pending_ms, silent_ms, inf, atomic_load(&w->pending_count),
                                  atomic_load(&w->commit_busy), w->wd_peak,
                                  (unsigned long long)atomic_load(&w->wd_commits),
                                  (unsigned long long)atomic_load(&w->wd_completions),
                                  ws_ago, we_ago,
                                  (double)pwait / 1000.0, (double)pgpu / 1000.0, page, (double)pmax / 1000.0,
                                  (unsigned long long)atomic_load(&w->probe_count),
                                  (unsigned long long)atomic_load(&w->probe_inflight), therm, lowp);
                    NSArray<HvInflightEntry *> *snap = nil;
                    os_unfair_lock_lock(&w->inflight_lock);
                    if (w->inflight_list.count) snap = [w->inflight_list copy];
                    os_unfair_lock_unlock(&w->inflight_lock);
                    NSUInteger shown = 0;
                    for (HvInflightEntry *e in snap) {
                        if (shown++ >= 8) break;
                        double age_ms = e->commit_ns && now > e->commit_ns ? (double)(now - e->commit_ns) / 1e6 : 0.0;
                        uint64_t sn = atomic_load(&e->sched_ns);
                        char sbuf[24];
                        if (sn && e->commit_ns && sn >= e->commit_ns)
                            snprintf(sbuf, sizeof sbuf, "%.1fms", (double)(sn - e->commit_ns) / 1e6);
                        else
                            snprintf(sbuf, sizeof sbuf, "wait");
                        pvg_stall_log("pvg-wd-cb: seq=%llu submit=%llu age=%.1fms sched=%s qd=%d ch=%u stamp=%u task=%u d/c/b/p=%u/%u/%u/%u rt=%ux%u newObj=%u newTex=%u(%lluKB) rb=%u pinfl=%u pmin=%.2fms tex=[%s] pipe=[%s] pass=[%s]",
                                      (unsigned long long)e->seq, (unsigned long long)e->submit_seq,
                                      age_ms, sbuf, e->qdepth, e->ch, e->stamp, e->task,
                                      e->draws, e->computes, e->blits, e->passes, e->rt_w, e->rt_h,
                                      e->new_obj, e->new_tex, (unsigned long long)(e->new_tex_bytes >> 10), e->rb_count,
                                      e->pool_infl, e->pool_min_age_us == UINT32_MAX ? -1.0 : (double)e->pool_min_age_us / 1000.0,
                                      e->tex_info, e->pipe_info, e->pass_info);
                    }
                } else if (!bad) {
                    w->wd_last_report_s = 0.0;
                    w->wd_peak = inf;
                }
                if (w->wd_fps_last_ns && now - w->wd_fps_last_ns >= 1000000000ull) {
                    [w pollAbControl];
                    double dt_ms = (double)(now - w->wd_fps_last_ns) / 1e6;
                    w->wd_fps_last_ns = now;
                    uint64_t gf = atomic_load_explicit(&w->gpu_frames, memory_order_relaxed);
                    uint64_t d_frames = gf - w->wd_fps_last_frames;
                    w->wd_fps_last_frames = gf;
                    uint64_t d_execs = atomic_exchange_explicit(&w->fps_execs, 0, memory_order_relaxed);
                    uint64_t d_draws = atomic_exchange_explicit(&w->fps_draws, 0, memory_order_relaxed);
                    uint64_t d_gpu_ns = atomic_exchange_explicit(&w->fps_gpu_ns, 0, memory_order_relaxed);
                    uint64_t d_enc_ns = atomic_exchange_explicit(&w->fps_enc_ns, 0, memory_order_relaxed);
                    uint64_t mgpu = atomic_exchange_explicit(&w->fps_max_gpu_us, 0, memory_order_relaxed);
                    uint64_t mwall = atomic_exchange_explicit(&w->fps_max_wall_us, 0, memory_order_relaxed);
                    uint64_t msw = atomic_exchange_explicit(&w->fps_max_sw_us, 0, memory_order_relaxed);
                    uint64_t nt = atomic_exchange_explicit(&w->fps_new_tex, 0, memory_order_relaxed);
                    uint64_t ntb = atomic_exchange_explicit(&w->fps_new_tex_bytes, 0, memory_order_relaxed);
                    uint64_t bev = atomic_exchange_explicit(&hv_tex_fps_big_ev, 0, memory_order_relaxed);
                    uint64_t bevb = atomic_exchange_explicit(&hv_tex_fps_big_ev_bytes, 0, memory_order_relaxed);
                    uint64_t ds = atomic_exchange_explicit(&w->fps_synced, 0, memory_order_relaxed);
                    uint64_t spn = atomic_exchange_explicit(&w->fps_sync_page_n, 0, memory_order_relaxed);
                    uint64_t spb = atomic_exchange_explicit(&w->fps_sync_page_bytes, 0, memory_order_relaxed);
                    uint64_t ntmax = atomic_exchange_explicit(&w->fps_new_tex_max_bytes, 0, memory_order_relaxed);
                    uint64_t freuse = atomic_exchange_explicit(&w->tex_pool_fresh_reuses, 0, memory_order_relaxed);
                    int imax = atomic_exchange_explicit(&w->fps_inf_max, 0, memory_order_relaxed);
                    int pmax = atomic_exchange_explicit(&w->fps_pend_max, 0, memory_order_relaxed);
                    hv_tex_jumbo_sweep(now_ns());
                    hv_tex_pool_sweep_volatile();
                    uint64_t jhit = 0, jbytes = 0, jev = 0;
                    os_unfair_lock_lock(&hv_tex_pool_lock);
                    jhit = hv_tex_jumbo_hits;
                    jbytes = hv_tex_jumbo_bytes;
                    jev = hv_tex_jumbo_evicts;
                    os_unfair_lock_unlock(&hv_tex_pool_lock);
                    uint64_t twait = atomic_exchange_explicit(&w->pending_tex_waits, 0, memory_order_relaxed);
                    double gpu_ms = (double)d_gpu_ns / 1e6;
                    if (d_execs >= 10 || d_draws >= 50 || gpu_ms >= 20.0 || ntb >= (1ull << 20)) {
                        pvg_stall_log("pvg-fps: fps=%llu execs=%llu draws=%llu gpu=%.1fms(%.0f%%) max_gpu=%.1fms max_wall=%.1fms max_sw=%.1fms newTex=%llu(%.1fMB max=%.1fMB) big_ev=%llu(%.1fMB) synced=%llu sp=%llu(%.1fMB) freuse=%llu inf_max=%d pend_max=%d enc=%.1fms jhit=%llu jb=%.0fM jev=%llu twait=%llu mode=p%d/g%d/w%d/pr%d/cq%d",
                                      (unsigned long long)d_frames, (unsigned long long)d_execs, (unsigned long long)d_draws,
                                      gpu_ms, dt_ms > 0 ? gpu_ms / dt_ms * 100.0 : 0.0,
                                      (double)mgpu / 1000.0, (double)mwall / 1000.0, (double)msw / 1000.0,
                                      (unsigned long long)nt, (double)ntb / 1048576.0, (double)ntmax / 1048576.0,
                                      (unsigned long long)bev, (double)bevb / 1048576.0,
                                      (unsigned long long)ds, (unsigned long long)spn, (double)spb / 1048576.0,
                                      (unsigned long long)freuse, imax, pmax, (double)d_enc_ns / 1e6,
                                      (unsigned long long)jhit, (double)jbytes / 1048576.0,
                                      (unsigned long long)jev, (unsigned long long)twait,
                                      hv_tex_pool_enabled(), hv_tex_pool_guard_val(), hv_tex_pool_wait_done_val(),
                                      w->live_prio, w->compq_on);
                    }
                }
            });
            r->watchdog_timer = timer;
            dispatch_resume(timer);
        }
        if (r->keepwarm_ms > 0) {
            r->keep_queue = [dev newCommandQueueWithMaxCommandBufferCount:8];
            if (!(getenv("HV_PVG_QUEUE_PRIO") && atoi(getenv("HV_PVG_QUEUE_PRIO")) == 0)) hv_queue_set_prio(r->keep_queue, 2, "keep");
            r->keep_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
            r->keep_timer_q = dispatch_queue_create("hengevm.pvg.keepwarm",
                dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
            dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, r->keep_timer_q);
            uint64_t interval = (uint64_t)r->keepwarm_ms * NSEC_PER_MSEC;
            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)interval), interval,
                                      interval / 4 ? interval / 4 : 1);
            HvReplay *__weak weak = r;
            dispatch_source_set_event_handler(timer, ^{
                HvReplay *w = weak;
                if (!w || atomic_load(&w->stopping)) return;
                if (atomic_load(&w->inflight) != 0) return; /* guest GPU work is keeping it warm */
                if (atomic_exchange(&w->keep_inflight, 1)) return;
                id<MTLCommandBuffer> cb = [w->keep_queue commandBuffer];
                if (!cb) { atomic_store(&w->keep_inflight, 0); return; }
                id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
                [b fillBuffer:w->keep_buf range:NSMakeRange(0, 16) value:0];
                [b endEncoding];
                atomic_fetch_add(&w->keep_fired, 1);
                [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    (void)done;
                    atomic_store(&w->keep_inflight, 0);
                }];
                [cb commit];
            });
            r->keep_timer = timer;
            dispatch_resume(timer);
        }
#if !TARGET_OS_IPHONE
        if (r->gpu_test) r->layer = [CAMetalLayer layer];
#endif
#if !TARGET_OS_IPHONE
        if (r->shot) {
            double every = getenv("HV_PVG_SHOT_SECS") ? atof(getenv("HV_PVG_SHOT_SECS")) : 5;
            dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, r->worker);
            dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(every * NSEC_PER_SEC)), (uint64_t)(every * NSEC_PER_SEC), NSEC_PER_SEC / 10);
            HvReplay *__weak weak = r;
            dispatch_source_set_event_handler(timer, ^{ [weak saveShot]; });
            dispatch_resume(timer);
            r->shot_timer = timer;
        }
#endif
        dispatch_source_t mps = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
                                                       DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
                                                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
        if (mps) {
            __weak dispatch_source_t wmps = mps;
            dispatch_source_set_event_handler(mps, ^{
                dispatch_source_t src = wmps;
                if (!src) return;
                unsigned long flags = dispatch_source_get_data(src);
                BOOL critical = (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0;
                static _Atomic uint64_t last_warn_ns;
                uint64_t now = now_ns();
                if (!critical) {
                    uint64_t prev = atomic_load_explicit(&last_warn_ns, memory_order_relaxed);
                    if (prev && now - prev < 5000000000ull) return;
                    atomic_store_explicit(&last_warn_ns, now, memory_order_relaxed);
                }
                atomic_store_explicit(&hv_tex_pool_pressure_until_ns, now + 30000000000ull, memory_order_relaxed);
                uint64_t freed = hv_tex_pool_clear();
                fprintf(stderr, "hengevm: pvg-metal: memory pressure %s; cleared tex pool (%.1f MB, shrunk caps for 30s)\n",
                        critical ? "critical" : "warn", (double)freed / (1024.0 * 1024.0));
            });
            dispatch_resume(mps);
            r->mem_pressure_src = mps;
        }
        fprintf(stderr, "hengevm: pvg-metal: drawing on %s\n", dev.name.UTF8String);
        if (r->inflight_limit)
            fprintf(stderr, "hengevm: pvg-metal: at most %d guest command buffers in flight (HV_PVG_MAX_INFLIGHT)\n", r->inflight_limit);
        fprintf(stderr, "hengevm: pvg-metal: encoded commit backlog up to %d items (HV_PVG_PENDING_MAX)\n", r->pending_max);
        if (r->keepwarm_ms > 0)
            fprintf(stderr, "hengevm: pvg-metal: keep-warm every %d ms (HV_PVG_KEEPWARM_MS)\n", r->keepwarm_ms);
        return (HvPvgMetal *)CFBridgingRetain(r);
    }
}

void hv_pvg_metal_destroy(HvPvgMetal *m) {
    if (!m) return;
    @autoreleasepool {
        HvReplay *r = CFBridgingRelease(m);
        atomic_store(&r->stopping, 1);
        if (r->watchdog_timer) { dispatch_source_cancel(r->watchdog_timer); r->watchdog_timer = nil; }
        if (r->mem_pressure_src) { dispatch_source_cancel(r->mem_pressure_src); r->mem_pressure_src = nil; }
        if (r->shot_timer) { dispatch_source_cancel(r->shot_timer); r->shot_timer = nil; }
        if (cp.timer) { dispatch_source_cancel(cp.timer); cp.timer = nil; }
        if (r->keep_timer) { dispatch_source_cancel(r->keep_timer); r->keep_timer = nil; }
        if (r->keep_timer_q) dispatch_sync(r->keep_timer_q, ^{});
        if (r->keep_queue) {
            id<MTLCommandBuffer> kfb = [r->keep_queue commandBuffer];
            [kfb commit];
            [kfb waitUntilCompleted];
        }
        os_unfair_lock_lock(&r->present_commit_lock);
        os_unfair_lock_lock(&r->screen_lock);
        r->layer = nil;
        r->layer_generation++;
        r->screen_dirty = NO;
        os_unfair_lock_unlock(&r->screen_lock);
        os_unfair_lock_unlock(&r->present_commit_lock);
        /* No CPU can enqueue more work. Delayed presentation blocks see
           stopping before touching guest memory; already queued work drains. */
        dispatch_sync(r->worker, ^{ r->late = NO; });
        dispatch_sync(r->display, ^{});
        dispatch_sync(r->presenter, ^{});
        [r waitForPendingCommits];
        if (r->present_queue) { id<MTLCommandBuffer> pfb = [r->present_queue commandBuffer]; [pfb commit]; [pfb waitUntilCompleted]; }
        id<MTLCommandBuffer> fence = [r->queue commandBuffer];
        [fence commit];
        [fence waitUntilCompleted];
        dispatch_group_wait(r->completions, DISPATCH_TIME_FOREVER);
        if (r->commit_queue) dispatch_sync(r->commit_queue, ^{});
        if (r->readback_queue) dispatch_sync(r->readback_queue, ^{});
        dispatch_sync(r->compile, ^{ [r saveArchiveSync:YES]; });
        /* GPU completions may have enqueued a final readback on the worker. */
        dispatch_sync(r->worker, ^{
            r->lite = NULL;
            for (int i = 0; i < 512; i++) {
                [r->task_tables[i] removeAllObjects];
                r->task_tables[i] = nil;
            }
            for (NSNumber *task in r->extra_tasks) [r->extra_tasks[task] removeAllObjects];
            r->extra_tasks = nil;
            r->surfaces = nil;
            os_unfair_lock_lock(&r->screen_lock);
            r->display_surfaces = nil;
            os_unfair_lock_unlock(&r->screen_lock);
            r->mapped_textures = nil;
            [r->video_frames removeAllObjects];
            if (r->video_textures) CFRelease(r->video_textures), r->video_textures = NULL;
            r->planar = nil;
            r->screen_tex = nil;
            r->cursor_tex = nil;
            r->last_cb = nil;
            r->command_cache = nil;
            r->readback = r->test_readback = nil;
            free(r->frame); r->frame = NULL;
            free(r->base); r->base = NULL;
            free(r->cursor); r->cursor = NULL;
            for (NSValue *old in r->retired_frames) free(old.pointerValue);
            r->retired_frames = nil;
            free(cp.pend_src); cp.pend_src = NULL;
            cp.on = 0;
        });
    }
}

typedef struct {
    BOOL valid;
    uint64_t shown;
    uint32_t n;
    uint32_t a[10];
} HvSwapNote;

void hv_pvg_metal_submit(HvPvgMetal *m, HvPvgLite *lite, uint32_t ch, uint32_t *cmd, uint32_t len) {
    HvReplay *r = (__bridge HvReplay *)m;
    double enq = r->stall_ms > 0 ? now_seconds() : 0;
    uint64_t seq = atomic_fetch_add(&r->submit_seq, 1) + 1;
    if (r->stall_ms > 0) atomic_store(&r->wd_last_submit_ns, now_ns());
    uint32_t op = cmd[0] & 0xffff, skip = (cmd[0] >> 16) * 8; /* the barriers come first */
    uint32_t stamp = cmd[2];
    const uint32_t *args = (const uint32_t *)((const uint8_t *)cmd + 12 + skip);
    uint32_t n = len > 12 + skip ? len - 12 - skip : 0;
    /* Swap, display page control and cursor updates have their own queue while a layer is
       attached: a pipeline compile or a long encode on the worker must not delay the pointer
       or the next frame's swap by hundreds of milliseconds. Without a layer the CPU capture
       path still owns the frame buffer and the old worker order stays as it was. */
    BOOL on_display = [r hasDisplayLayer] && (op == 1 || op == 2 || op == 8 || op == 4 || (op == 5 && n >= 8));
    if (on_display) {
        HvSwapNote note = {0};
        if (op == 8 && n >= 16) {
            note.valid = YES;
            note.shown = (uint64_t)args[3] << 32 | args[2];
            note.n = n;
            for (int i = 0; i < 10 && (uint32_t)(i * 4 + 4) <= n; i++) note.a[i] = args[i];
        }
        dispatch_semaphore_t display_done = dispatch_semaphore_create(0);
        dispatch_async(r->display, ^{ @autoreleasepool {
            double t0 = r->stall_ms > 0 ? now_seconds() : 0;
            if (hv_pvg_trace_on())
                fprintf(stderr, "trace: t=%.3f submit op=%#x ch=%u len=%u stamp=%u qwait=%.1fms\n",
                        now_seconds(), op, ch, len, stamp, (t0 - enq) * 1e3);
            @try {
                if (!atomic_load(&r->stopping)) {
                    if (op == 1 || op == 2) {
                        hv_pvg_lite_command(lite, cmd, len);
                    } else if (op == 8) {
                        hv_pvg_lite_command(lite, cmd, len);
                        if (note.valid) {
                            if (hv_pvg_trace_on()) fprintf(stderr, "trace: t=%.3f swap to %llu\n", now_seconds(), (unsigned long long)note.shown);
                            [r displaySwap:note.shown seq:seq];
                        }
                    } else if (op == 4) {
                        [r cursorGlyph:args length:n];
                        if ([r hasDisplayLayer]) [r screenChanged];
                    } else if (op == 5) {
                        os_unfair_lock_lock(&r->screen_lock);
                        r->cursor_shown = args[1] & 1;
                        os_unfair_lock_unlock(&r->screen_lock);
                        if (getenv("HV_PVG_CURSOR_LOG")) fprintf(stderr, "pvgcursor show %u\n", args[1]);
                        if ([r hasDisplayLayer]) [r screenChanged];
                    }
                }
            } @catch (NSException *x) {
                [r complain:[NSString stringWithFormat:@"exception: %@", x.reason]];
            }
            if (r->stall_ms > 0) {
                double t1 = now_seconds();
                double qw = (t0 - enq) * 1e3, run = (t1 - t0) * 1e3;
                if (qw >= r->stall_ms || run >= r->stall_ms)
                    pvg_stall_log("pvg-display op=%#x ch=%u len=%u qwait=%.1fms run=%.1fms", op, ch, len, qw, run);
            }
            dispatch_semaphore_signal(display_done);
            free(cmd);
        } });
        /* The stamp, and the swap diagnostics that read worker-owned tables, stay at this
           point in the guest worker's order: behind every GPU command submitted before it.
           The visible side is already on the display queue, so this fence never waits for
           the presenter or a drawable. */
        dispatch_async(r->worker, ^{ @autoreleasepool {
            double t0 = r->stall_ms > 0 ? now_seconds() : 0;
            if (r->stall_ms > 0) atomic_store(&r->wd_worker_start_ns, now_ns());
            dispatch_semaphore_wait(display_done, DISPATCH_TIME_FOREVER);
            /* If the layer went away between the submit and the display queue, the CPU
               frame buffer belongs to this worker: redraw the cursor here, not there. */
            if (!atomic_load(&r->stopping) && (op == 4 || op == 5) && ![r hasDisplayLayer]) [r drawCursor];
            if (note.valid && !atomic_load(&r->stopping)) {
                if (r->stall_ms > 0) {
                    double now_s = now_seconds();
                    if (r->last_swap_t > 0) {
                        double gap_ms = (now_s - r->last_swap_t) * 1e3;
                        if (gap_ms >= 1500.0) {
                            pvg_stall_log("pvg-swap-gap %.1f ms surf=%llu qwait=%.1fms inflight=%d",
                                          gap_ms, (unsigned long long)note.shown, (now_s - enq) * 1e3, atomic_load(&r->inflight));
                            if (r->lite) hv_pvg_lite_debug(r->lite, stderr);
                        }
                    }
                    r->last_swap_t = now_s;
                    atomic_store(&r->last_swap_ns, now_ns());
                }
                cp_note_swap(r, note.shown, note.a, note.n);
            }
            /* even while stopping: the presenter's event wait needs every submitted seq */
            [r finishChannel:ch stamp:stamp seq:seq signal:note.valid];
            if (r->stall_ms > 0) {
                double t1 = now_seconds();
                double qw = (t0 - enq) * 1e3, run = (t1 - t0) * 1e3;
                if (qw >= r->stall_ms || run >= r->stall_ms)
                    pvg_stall_log("pvg-submit op=%#x ch=%u len=%u qwait=%.1fms run=%.1fms", op, ch, len, qw, run);
            }
            if (r->stall_ms > 0) atomic_store(&r->wd_worker_end_ns, now_ns());
        } });
        return;
    }
    dispatch_async(r->worker, ^{
        @autoreleasepool {
            double t0 = r->stall_ms > 0 ? now_seconds() : 0;
            if (r->stall_ms > 0) atomic_store(&r->wd_worker_start_ns, now_ns());
            if (hv_pvg_trace_on())
                fprintf(stderr, "trace: t=%.3f submit op=%#x ch=%u len=%u stamp=%u qwait=%.1fms\n",
                        now_seconds(), op, ch, len, stamp, (t0 - enq) * 1e3);
            BOOL gpu_completes = NO;
            @try {
                if ((op == 0x43 || op == 0x45) && n >= 12) {
                    gpu_completes = [r exec:args length:n channel:ch stamp:stamp seq:seq];
                } else if (op == 0x37 && n >= 12) {
                    /* macOS 13's driver: the same work with 24-byte resource entries ({ref, flags} and four more words)
                       before the 16-byte buffers. Put it in 0x43's shape: {task, resources, buffers, {ref, flags}..., buffers...}. */
                    uint32_t nres = args[1], nbuf = args[2];
                    if (12 + nres * 24ull + nbuf * 16ull <= n && nres < 65536 && nbuf < 65536) {
                        uint32_t len43 = 12 + nres * 8 + nbuf * 16, *a43 = malloc(len43);
                        if (a43) {
                            a43[0] = args[0], a43[1] = nres, a43[2] = nbuf;
                            for (uint32_t i = 0; i < nres; i++) a43[3 + i * 2] = args[3 + i * 6], a43[4 + i * 2] = args[4 + i * 6];
                            memcpy(a43 + 3 + nres * 2, args + 3 + nres * 6, nbuf * 16ull);
                            gpu_completes = [r exec:a43 length:len43 channel:ch stamp:stamp seq:seq];
                            free(a43);
                        }
                    } else [r complain:[NSString stringWithFormat:@"command 0x37 of %u bytes: %u resources, %u buffers do not fit", n, nres, nbuf]];
                } else if ((op == 0x25 || op == 0x28) && n >= 8) { /* {task, ref} or {task, tag, size, ref} */
                    uint32_t ref = op == 0x25 ? args[1] : (n >= 16 ? args[3] : 0);
                    HvTaskObjectTable *objs = [r existingTaskTable:args[0]];
                    if (objs) [objs removeObjectForRef:ref];
                } else if (op == 0x35 || op == 0x3e) {
                    [r synchronize:args length:n];
                } else if (op == 0x34) {
                    [r invalidate:args length:n];
                } else if (op == 0x3f) {
                    /* "May be thrown away": Apple's host marks it purgeable, and the bytes stay
                       until the system needs the memory. Log the wire payload before mutating
                       purgeable state so we never discard a live object with the wrong layout. */
                    static _Atomic uint32_t purge_logged;
                    static int purge_all = -1;
                    if (purge_all < 0) purge_all = getenv("HV_PVG_PURGE_LOG") != NULL;
                    uint32_t idx = atomic_fetch_add_explicit(&purge_logged, 1, memory_order_relaxed);
                    if (purge_all || idx < 24) {
                        char hex[192] = "";
                        size_t pos = 0;
                        uint32_t nw = n / 4;
                        for (uint32_t i = 0; i < nw && i < 16; i++) {
                            int w = snprintf(hex + pos, sizeof hex - pos, "%s%08x", i ? " " : "", args[i]);
                            if (w > 0 && (size_t)w < sizeof hex - pos) pos += (size_t)w;
                        }
                        NSString *obj_desc = @"-";
                        if (n >= 8) {
                            HvTaskObjectTable *objs = [r existingTaskTable:args[0]];
                            HvObject *o = objs ? [objs objectForRef:args[1]] : nil;
                            if (o)
                                obj_desc = [NSString stringWithFormat:@"cls=%s len=%llu gb=%d",
                                            o->object ? object_getClassName(o->object) : "nil",
                                            (unsigned long long)o->length, (int)o->guest_backed];
                        }
                        fprintf(stderr, "hengevm: pvg-metal: op 0x3f #%u ch=%u n=%u args=[%s] obj={%s}\n",
                                idx, ch, n, hex, obj_desc.UTF8String);
                    }
                } else if (op == 0x38 && n >= 16) {
                    /* Applied on r->worker in submission order so a reused task ID cannot overwrite
                       task_root while an earlier task's exec/removeTask is still queued. */
                    uint32_t tid = args[0] >> 1;
                    if (hv_pvg_lite_set_task_root(lite, tid, args[3])) [r removeTask:tid];
                } else if (op == 0x44 && n >= 28) {
                    if (args[0] < 512)
                        hv_pvg_lite_set_task_objects(lite, args[0], (uint64_t)args[2] << 32 | args[1],
                                                     (uint64_t)args[4] << 32 | args[3]);
                } else if (op == 0x20 && n >= 4) {
                    /* Delete task: the id as every other command names it. Only define task (0x38) sends it shifted left with a
                       flag in bit 0 (Apple's host: -[PGFIFO CmdDeleteTask] passes p[0] to deleteTaskID: as it is). Shifted here,
                    an ended process kept its objects and the next one given its id got its functions wherever an object-list
                    entry read the same: a vertex function in a fragment slot, and the GPU driver died (issue 102). */
                    [r removeTask:args[0]];
                } else {
                    hv_pvg_lite_command(lite, cmd, len);
                    if (op == 8 && n >= 16) { /* no display layer: the CPU capture path */
                        uint64_t shown = (uint64_t)args[3] << 32 | args[2];
                        if (r->stall_ms > 0) {
                            double now_s = now_seconds();
                            if (r->last_swap_t > 0) {
                                double gap_ms = (now_s - r->last_swap_t) * 1e3;
                                if (gap_ms >= 1500.0) {
                                    pvg_stall_log("pvg-swap-gap %.1f ms surf=%llu qwait=%.1fms inflight=%d",
                                                  gap_ms, (unsigned long long)shown, (t0 - enq) * 1e3, atomic_load(&r->inflight));
                                    if (r->lite) hv_pvg_lite_debug(r->lite, stderr);
                                }
                            }
                            r->last_swap_t = now_s;
                            atomic_store(&r->last_swap_ns, now_ns());
                        }
                        if (r->tracing) fprintf(stderr, "trace: t=%.3f swap to %llu\n", now_seconds(), shown);
                        cp_note_swap(r, shown, args, n);
                        [r present:shown waitSeq:seq];
                    }
                    if (op == 4) { [r cursorGlyph:args length:n]; [r drawCursor]; }
                    if (op == 5 && n >= 8) {
                        os_unfair_lock_lock(&r->screen_lock);
                        r->cursor_shown = args[1] & 1;
                        os_unfair_lock_unlock(&r->screen_lock);
                        if (getenv("HV_PVG_CURSOR_LOG")) fprintf(stderr, "pvgcursor show %u\n", args[1]);
                        [r drawCursor];
                    }
                }
            } @catch (NSException *x) {
                [r complain:[NSString stringWithFormat:@"exception: %@", x.reason]];
            } @finally {
                r->open_gate = nil; /* an exception out of exec must not leave its gate open */
            }
            if (!gpu_completes) [r finishChannel:ch stamp:stamp seq:seq signal:(op == 8 && n >= 16)];
            if (r->stall_ms > 0) {
                double t1 = now_seconds();
                double qw = (t0 - enq) * 1e3, run = (t1 - t0) * 1e3;
                if (qw >= r->stall_ms || run >= r->stall_ms)
                    pvg_stall_log("pvg-submit op=%#x ch=%u len=%u qwait=%.1fms run=%.1fms", op, ch, len, qw, run);
            }
            if (r->stall_ms > 0) atomic_store(&r->wd_worker_end_ns, now_ns());
            free(cmd);
        }
    });
}

void hv_pvg_metal_set_layer(HvPvgMetal *m, void *layer) {
    if (!m) return;
    HvReplay *r = (__bridge HvReplay *)m;
    CAMetalLayer *l = (__bridge CAMetalLayer *)layer;
    // Invalidate immediately, even when the guest GPU worker has a backlog.
    os_unfair_lock_lock(&r->present_commit_lock);
    os_unfair_lock_lock(&r->screen_lock);
    r->layer_generation++; /* reattaching the same layer also wakes a stopped presenter */
    r->layer = l;
    r->drawable_retry_pending = NO;
    r->drawable_retry_deadline = r->drawable_retry_cooldown = 0;
    r->screen_dirty = YES;
    [r kickPresenter:YES];
    uint64_t on_screen = r->on_screen;
    uint64_t on_screen_seq = r->screen_swap_seq;
    os_unfair_lock_unlock(&r->screen_lock);
    os_unfair_lock_unlock(&r->present_commit_lock);
    if (l && on_screen) {
        dispatch_async(r->worker, ^{
            [r present:on_screen waitSeq:on_screen_seq];
        });
    }
}

uint64_t hv_pvg_metal_gpu_frames(HvPvgMetal *m) {
    return m ? ((__bridge HvReplay *)m)->gpu_frames : 0;
}

void hv_pvg_metal_cursor_moved(HvPvgMetal *m) {
    if (!m) return;
    HvReplay *r = (__bridge HvReplay *)m;
    if ([r hasDisplayLayer]) { /* no need to queue behind the guest's GPU work */
        [r screenChanged];
        return;
    }
    static _Atomic int queued;
    if (atomic_exchange(&queued, 1)) return; /* one is already on its way, and it will read the newest position */
    dispatch_async(r->worker, ^{
        atomic_store(&queued, 0);
        [r drawCursor];
    });
}

void hv_pvg_metal_unmap(HvPvgMetal *m, uint32_t mapping) {
    HvReplay *r = (__bridge HvReplay *)m;
    double enq = r->stall_ms > 0 ? now_seconds() : 0;
    dispatch_async(r->worker, ^{
        double t0 = r->stall_ms > 0 ? now_seconds() : 0;
        /* The last mapping of a shared multi-plane surface takes its table entry along: the entry holds the host
           IOSurface (4K video frames are 27-65 MB of Henge's own memory), and the guest reuses its memory for others. */
        HvObject *s = r->surfaces[@(mapping)];
        pvg_surface_mark_unmapped(s);
        if (r->video_frames.count) {
            HvVideoFrame *video = find_video_frame(r, s);
            if (video) {
                if (s && s->plane_state) {
                    os_unfair_lock_lock(&s->plane_state->sync_lock);
                    s->plane_state->video_pending = NO;
                    os_unfair_lock_unlock(&s->plane_state->sync_lock);
                }
                [r->video_frames removeObjectIdenticalTo:video];
            }
            for (HvVideoFrame *pending in [r->video_frames reverseObjectEnumerator]) {
                if (!pending->destination && pending->source_mapping == mapping) {
                    [r->video_frames removeObjectIdenticalTo:pending];
                    break;
                }
            }
        }
        NSString *pk = s ? s->planar_key : nil;
        if (pk) {
            s->planar_key = nil;
            if ((__bridge IOSurfaceRef)r->planar[pk] == s->iosurface) { /* still this one's entry (the table may have been emptied since) */
                unsigned uses = r->planar_uses[pk].unsignedIntValue;
                if (uses > 1) r->planar_uses[pk] = @(uses - 1);
                else {
                    [r->planar removeObjectForKey:pk];
                    [r->planar_uses removeObjectForKey:pk];
                    [r->planar_hashes removeObjectForKey:pk];
                }
            }
        }
        [r->surfaces removeObjectForKey:@(mapping)];
        os_unfair_lock_lock(&r->screen_lock);
        [r->display_surfaces removeObjectForKey:@(mapping)];
        if (r->on_screen == mapping) r->on_screen = 0;
        os_unfair_lock_unlock(&r->screen_lock);
        [r->mapped_textures removeObjectForKey:@(mapping)];
        if (r->stall_ms > 0) {
            double dt = (now_seconds() - t0) * 1e3, qw = (t0 - enq) * 1e3;
            if (dt >= r->stall_ms || qw >= r->stall_ms)
                pvg_stall_log("pvg-unmap %.1f ms id=%u (qwait %.1f)", dt, mapping, qw);
        }
    });
}

void hv_pvg_metal_surface_written(HvPvgMetal *m, uint32_t mapping, CVPixelBufferRef buffer) {
    if (!m) return;
    HvReplay *r = (__bridge HvReplay *)m;
    BOOL candidate = buffer != NULL;
    HvVideoFrame *video = reserve_video_frame(r->video_budget, buffer);
    double enq = r->stall_ms > 0 ? now_seconds() : 0;
    dispatch_async(r->worker, ^{ @autoreleasepool {
        double t0 = r->stall_ms > 0 ? now_seconds() : 0;
        if (candidate) r->video_candidates++;
        HvObject *s = r->surfaces[@(mapping)];
        if (s && s->iosurface) {
            if (import_video_frame(r, video, s)) goto done;
            HvVideoFrame *old = find_video_frame(r, s);
            if (old) [r->video_frames removeObjectIdenticalTo:old];
            sync_iosurface(s);
        } else if (video) {
            video->planar_key = video_mapping_key(r->lite, mapping, video->buffer);
            if (video->planar_key) {
                video->source_mapping = mapping;
                HvVideoFrame *pending = pending_video_frame(r, video->planar_key);
                if (pending) [r->video_frames removeObjectIdenticalTo:pending];
                cache_video_frame(r, video);
                goto done;
            }
        }
        if (candidate) r->video_fallback++;
    done:
        if (r->stall_ms > 0) {
            double dt = (now_seconds() - t0) * 1e3, qw = (t0 - enq) * 1e3;
            if (dt >= r->stall_ms || qw >= r->stall_ms)
                pvg_stall_log("pvg-written %.1f ms id=%u cand=%d (qwait %.1f)", dt, mapping, candidate, qw);
        }
    } });
}

void hv_pvg_metal_after_gpu(HvPvgMetal *m, HvPvgLite *lite, uint64_t index) {
    HvReplay *r = (__bridge HvReplay *)m;
    dispatch_group_enter(r->completions); /* so a quiesce waits for it too */
    dispatch_async(r->worker, ^{
        /* Everything before this on the worker has been encoded and queued by now. An ordering-only
           item in the same FIFO waits until every earlier item has been committed and the GPU has
           finished it; when nothing at all is outstanding, answer without a command buffer. */
        @autoreleasepool {
            [r startCommitQueue];
            if (atomic_load(&r->pending_count) == 0 && atomic_load(&r->inflight) == 0 &&
                atomic_load(&r->commit_busy) == 0 && atomic_load(&r->rb_pending_count) == 0) {
                atomic_fetch_add(&r->mapper_idle, 1);
                hv_pvg_lite_mapper_done(lite, index);
                dispatch_group_leave(r->completions);
                return;
            }
            atomic_fetch_add(&r->mapper_fences, 1);
            double u = r->stall_ms > 0 ? now_seconds() : 0;
            HvCommitItem *item = [HvCommitItem new];
            item->fenceOnly = YES;
            item->onDone = ^{
                if (u) {
                    double wall_ms = (now_seconds() - u) * 1e3;
                    if (wall_ms >= r->stall_ms)
                        pvg_stall_log("pvg-unmap-gpu idx=%llu wall=%.1fms",
                                      (unsigned long long)index, wall_ms);
                }
                hv_pvg_lite_mapper_done(lite, index);
                dispatch_group_leave(r->completions);
            };
            [r enqueueCommitItem:item];
        }
    });
}

/* A small picture of what the display shows, BGRA with no padding, for the app's home screen.
   Read straight from the surface's memory, nearest pixel: it may catch a frame being drawn, which
   does not matter at this size. -1 before anything has been shown. */
int hv_pvg_metal_snapshot(HvPvgMetal *m, uint8_t *bgra, uint32_t w, uint32_t h) {
    if (!m || !w || !h) return -1;
    HvReplay *r = (__bridge HvReplay *)m;
    os_unfair_lock_lock(&r->screen_lock);
    id<MTLTexture> tex = r->screen_tex;
    BOOL half = r->screen_half;
    uint32_t W = r->screen_w, H = r->screen_h;
    os_unfair_lock_unlock(&r->screen_lock);
    id<MTLBuffer> buffer = tex.buffer;
    if (!buffer || !W || !H || buffer.storageMode == MTLStorageModePrivate) return -1;
    const uint8_t *base = (const uint8_t *)buffer.contents + tex.bufferOffset;
    size_t row = tex.bufferBytesPerRow;
    /* Four samples to a pixel: one makes text look broken at this size. */
    for (uint32_t y = 0; y < h; y++) {
        uint8_t *out = bgra + (size_t)y * w * 4;
        for (uint32_t x = 0; x < w; x++, out += 4) {
            uint32_t sum[3] = {0, 0, 0};
            for (uint32_t k = 0; k < 4; k++) {
                size_t sx = (2 * x + (k & 1)) * (uint64_t)W / (2 * w), sy = (2 * y + (k >> 1)) * (uint64_t)H / (2 * h);
                const uint8_t *src = base + sy * row;
                if (!half) {
                    for (int c = 0; c < 3; c++) sum[c] += src[sx * 4 + c];
                    continue;
                }
                const __fp16 *p = (const __fp16 *)(src + sx * 8);
                for (int c = 0; c < 3; c++) {
                    float v = hv_half_shown((float)p[c], hv_half_mode_get()); /* as the screen shows it */
                    sum[2 - c] += (uint32_t)(v * 255 + 0.5f);
                }
            }
            for (int c = 0; c < 3; c++) out[c] = (uint8_t)((sum[c] + 2) / 4);
            out[3] = 255;
        }
    }
    return 0;
}

int hv_pvg_metal_frame(HvPvgMetal *m, const uint8_t **pixels, uint32_t *w, uint32_t *h) {
    if (!m) return -1;
    HvReplay *r = (__bridge HvReplay *)m;
    os_unfair_lock_lock(&r->screen_lock);
    const uint8_t *f = r->frame;
    uint32_t fw = r->frame_w, fh = r->frame_h;
    os_unfair_lock_unlock(&r->screen_lock);
    if (!f) return -1;
    *pixels = f, *w = fw, *h = fh;
    return 0;
}

@interface HvReplay (Resume)
- (void)page:(HvObject *)o toGuest:(BOOL)down task:(uint32_t)task blit:(id<MTLBlitCommandEncoder> *)blit commandBuffer:(id<MTLCommandBuffer>)cb;
@end

/* Instant resume: the CPUs are stopped. Finish what the guest handed over, then copy what only the GPU holds (it drew
   into private memory and the guest has not asked for it back) into guest memory, where a replay made after a restore
   reads it from. A texture in a heap goes with its heap's bytes, as the heap is what is made again from guest memory. */
void hv_pvg_metal_quiesce(HvPvgMetal *m) {
    if (!m) return;
    HvReplay *r = (__bridge HvReplay *)m;
    @autoreleasepool {
        dispatch_sync(r->display, ^{});
        dispatch_sync(r->worker, ^{});
        [r waitForPendingCommits];
        dispatch_group_wait(r->completions, DISPATCH_TIME_FOREVER);
        dispatch_sync(r->compile, ^{ [r saveArchiveSync:YES]; }); /* a suspended app may not come back */
        dispatch_sync(r->worker, ^{
            [r->video_frames removeAllObjects]; /* decoded pixels are already in guest RAM */
            if (r->video_textures) CVMetalTextureCacheFlush(r->video_textures, 0);
            __block id<MTLCommandBuffer> cb = nil;
            __block id<MTLBlitCommandEncoder> blit = nil;
            __block unsigned copied = 0;
            for (uint32_t t = 0; t < 512; t++) {
                HvTaskObjectTable *objs = r->task_tables[t];
                if (!objs) continue;
                [objs forEachObject:^(id obj) {
                    HvObject *o = obj;
                    if (!o->guest_backed || !o->host_valid || !o->guest_stale) return;
                    if (o->parent && o->parent->heap_whole) return;
                    if (!cb) cb = [r->queue commandBuffer];
                    id<MTLBlitCommandEncoder> b = blit;
                    [r page:o toGuest:YES task:t blit:&b commandBuffer:cb];
                    blit = b;
                    o->guest_stale = NO;
                    copied++;
                }];
            }
            for (NSNumber *task in r->extra_tasks) {
                HvTaskObjectTable *objs = r->extra_tasks[task];
                uint32_t t = task.unsignedIntValue;
                [objs forEachObject:^(id obj) {
                    HvObject *o = obj;
                    if (!o->guest_backed || !o->host_valid || !o->guest_stale) return;
                    if (o->parent && o->parent->heap_whole) return;
                    if (!cb) cb = [r->queue commandBuffer];
                    id<MTLBlitCommandEncoder> b = blit;
                    [r page:o toGuest:YES task:t blit:&b commandBuffer:cb];
                    blit = b;
                    o->guest_stale = NO;
                    copied++;
                }];
            }
            [blit endEncoding];
            if (cb) {
                [cb commit];
                [cb waitUntilCompleted];
            }
            fprintf(stderr, "hengevm: pvg-metal: quiesced, %u GPU-only objects copied to guest memory\n", copied);
        });
        uint64_t freed = hv_tex_pool_clear();
        if (freed)
            fprintf(stderr, "hengevm: pvg-metal: quiesce cleared tex pool (%.1f MB)\n",
                    (double)freed / (1024.0 * 1024.0));
        dispatch_group_wait(r->completions, DISPATCH_TIME_FOREVER);
    }
}

typedef struct DisplayState {
    uint64_t on_screen;
    uint32_t cursor_w, cursor_h, cursor_stride, cursor_shown;
    int32_t hot_x, hot_y;
} DisplayState;

size_t hv_pvg_metal_display_state(HvPvgMetal *m, void *out, size_t cap) {
    HvReplay *r = (__bridge HvReplay *)m;
    __block size_t need = 0;
    dispatch_sync(r->display, ^{});
    dispatch_sync(r->worker, ^{
        os_unfair_lock_lock(&r->screen_lock);
        size_t bits = r->cursor ? (size_t)r->cursor_stride * r->cursor_h : 0;
        need = sizeof(DisplayState) + bits;
        if (out && cap >= need) {
            DisplayState d = {.on_screen = r->on_screen, .cursor_w = bits ? r->cursor_w : 0, .cursor_h = bits ? r->cursor_h : 0,
                              .cursor_stride = bits ? r->cursor_stride : 0, .cursor_shown = r->cursor_shown,
                              .hot_x = r->cursor_hot_x, .hot_y = r->cursor_hot_y};
            memcpy(out, &d, sizeof d);
            if (bits) memcpy((uint8_t *)out + sizeof d, r->cursor, bits);
        }
        os_unfair_lock_unlock(&r->screen_lock);
    });
    return need;
}

void hv_pvg_metal_set_display_state(HvPvgMetal *m, const void *in, size_t len) {
    if (!m || len < sizeof(DisplayState)) return;
    HvReplay *r = (__bridge HvReplay *)m;
    DisplayState d;
    memcpy(&d, in, sizeof d);
    size_t bits = (size_t)d.cursor_stride * d.cursor_h;
    if (len < sizeof d + bits || !d.cursor_w || !d.cursor_h || d.cursor_w > 512 || d.cursor_h > 512 || d.cursor_stride > 8192 || (bits && d.cursor_stride < d.cursor_w * 4)) bits = 0;
    uint8_t *copy = bits ? malloc(bits) : NULL;
    if (copy) memcpy(copy, (const uint8_t *)in + sizeof d, bits);
    if (r->display) dispatch_sync(r->display, ^{}); /* ensure no concurrent cursorGlyph: free */
    dispatch_sync(r->worker, ^{
        @autoreleasepool {
            id<MTLTexture> glyph = nil;
            if (copy) {
                MTLTextureDescriptor *ct = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:d.cursor_w height:d.cursor_h mipmapped:NO];
                ct.storageMode = MTLStorageModeShared;
                glyph = [r->device newTextureWithDescriptor:ct];
                [glyph replaceRegion:MTLRegionMake2D(0, 0, d.cursor_w, d.cursor_h) mipmapLevel:0 withBytes:copy bytesPerRow:d.cursor_stride];
            }
            uint8_t *old_cursor = NULL;
            os_unfair_lock_lock(&r->screen_lock);
            if (copy) {
                old_cursor = r->cursor;
                r->cursor = copy, r->cursor_w = d.cursor_w, r->cursor_h = d.cursor_h, r->cursor_stride = d.cursor_stride;
                r->cursor_hot_x = d.hot_x, r->cursor_hot_y = d.hot_y;
                r->cursor_tex = glyph;
            }
            r->cursor_shown = d.cursor_shown != 0;
            r->on_screen = d.on_screen;
            os_unfair_lock_unlock(&r->screen_lock);
            free(old_cursor);
            if (d.on_screen) [r present:d.on_screen];
            [r drawCursor];
        }
    });
    fprintf(stderr, "hengevm: pvg-metal: screen %llu and a %ux%u pointer restored\n", (unsigned long long)d.on_screen, d.cursor_w, d.cursor_h);
}
