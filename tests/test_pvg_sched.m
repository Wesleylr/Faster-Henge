/* The ordering machinery behind async pipeline compiles. No guest or GPU needed: a fake
   device blocks a compile until the test lets it go, and the stamp list is checked to hold
   later completions behind it. Also checks that waiting for a pipeline is a real wait and
   that the compile job attaches to the exec's gate. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import "../devices/pvg_metal.m"
#include <assert.h>
#include <unistd.h>

@interface HvSchedTestState : NSObject
@property NSUInteger maxTotalThreadsPerThreadgroup, threadExecutionWidth, staticThreadgroupMemoryLength;
@property BOOL supportIndirectCommandBuffers;
@end
@implementation HvSchedTestState
@end

@interface HvSchedTestDevice : NSObject
@property (strong) dispatch_semaphore_t unblock;
@property (atomic) int calls;
@end
@implementation HvSchedTestDevice
- (id)madeState {
    HvSchedTestState *s = [HvSchedTestState new];
    s.maxTotalThreadsPerThreadgroup = 1024;
    s.threadExecutionWidth = 32;
    s.staticThreadgroupMemoryLength = 4096;
    s.supportIndirectCommandBuffers = YES;
    return s;
}
- (id)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options
                                reflection:(MTLRenderPipelineReflection **)reflection error:(NSError **)error {
    self.calls++;
    dispatch_semaphore_wait(self.unblock, DISPATCH_TIME_FOREVER);
    return [self madeState];
}
- (id)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)descriptor options:(MTLPipelineOption)options
                                 reflection:(MTLComputePipelineReflection **)reflection error:(NSError **)error {
    self.calls++;
    dispatch_semaphore_wait(self.unblock, DISPATCH_TIME_FOREVER);
    return [self madeState];
}
- (id)newRenderPipelineStateWithTileDescriptor:(MTLRenderPipelineDescriptor *)descriptor options:(MTLPipelineOption)options
                                     reflection:(MTLRenderPipelineReflection **)reflection error:(NSError **)error {
    self.calls++;
    dispatch_semaphore_wait(self.unblock, DISPATCH_TIME_FOREVER);
    return [self madeState];
}
@end

/* A replay whose object lookup returns an object that exists but whose pipeline is still
   compiling, the state a first use of a render/tile/compute pipeline is in. */
@interface HvSchedPendingReplay : HvReplay
@property (strong) HvObject *pipeline, *buffer;
@end
@implementation HvSchedPendingReplay
- (HvObject *)object:(uint32_t)ref task:(uint32_t)task {
    return ref == 2 ? self.buffer : self.pipeline;
}
@end

@interface HvSchedTestEncoder : NSObject
@property (strong) id bound;
@property int binds;
@end
@implementation HvSchedTestEncoder
- (void)setComputePipelineState:(id)state { self.bound = state; self.binds++; }
- (void)setRenderPipelineState:(id)state { self.bound = state; self.binds++; }
@end

static HvReplay *schedReplay(HvSchedTestDevice *device) {
    HvReplay *r = [HvReplay new];
    r->device = (id)device;
    r->completions = dispatch_group_create();
    r->compile = dispatch_queue_create("hengevm.test.compile", DISPATCH_QUEUE_SERIAL);
    r->complaints = [NSMutableSet new];
    r->complaint_lock = OS_UNFAIR_LOCK_INIT;
    r->stamp_lock = OS_UNFAIR_LOCK_INIT;
    r->stamp_gates = [NSMutableArray new];
    return r;
}

int main(void) { @autoreleasepool {
    /* A contiguous 16 KB surface run is PFNs +4 apart (PA >> 12); only aligned runs merge. */
    uint32_t pages[] = {0x1001, 0x1005, 0x1009, 0x2001, 0, 0x3001, 0x3005};
    assert(surface_page_run(pages, 7, 0) == 3);
    assert(surface_page_run(pages, 7, 3) == 4);
    assert(surface_page_run(pages, 7, 5) == 7);
    uint32_t unaligned[] = {0x1003, 0x1007};
    assert(surface_page_run(unaligned, 2, 0) == 1);

    /* 1. A later, already-ready stamp is not given back while an earlier one is pending. */
    HvReplay *r = [HvReplay new];
    r->stamp_lock = OS_UNFAIR_LOCK_INIT;
    r->stamp_gates = [NSMutableArray new];
    HvStampGate *a = [HvStampGate new], *b = [HvStampGate new];
    atomic_store(&a->remaining, 2);
    a->complete = YES;
    atomic_store(&b->remaining, 0);
    b->complete = YES;
    [r registerGate:a ready:NO];
    [r registerGate:b ready:YES];
    assert(r->stamp_gates.count == 2); /* b is behind a, even though b was ready first */
    assert(!a->ready && b->ready);
    [r gateDone:a]; /* one of a's two gates (say the compile) done; its GPU half is still out */
    assert(!a->ready && r->stamp_gates.count == 2);
    [r gateDone:a]; /* a is ready: both leave, in order */
    assert(a->ready && b->ready && r->stamp_gates.count == 0);

    /* 2. A pipeline compile runs on the compile queue, holds the exec's gate, and makes a
          later user of the pipeline wait until the state exists. */
    HvSchedTestDevice *device = [HvSchedTestDevice new];
    device.unblock = dispatch_semaphore_create(0);
    HvReplay *pr = schedReplay(device);
    HvObject *o = [HvObject new];
    HvStampGate *gate = [HvStampGate new];
    atomic_store(&gate->remaining, 1); /* the exec's GPU completion */
    pr->open_gate = gate;
    [pr startPipeline:o tag:0xe descriptor:[MTLRenderPipelineDescriptor new]];
    pr->open_gate = nil;
    assert(atomic_load(&o->pipeline_state) == 1);
    assert(atomic_load(&gate->remaining) == 2); /* GPU + the compile job */
    assert(dispatch_group_wait(pr->completions, DISPATCH_TIME_NOW) != 0);
    uint64_t queued = atomic_load(&pr->pipelines_queued);
    assert(queued == 1);

    dispatch_semaphore_t entered = dispatch_semaphore_create(0), waited = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(entered);
        [pr waitForPipeline:o];
        dispatch_semaphore_signal(waited);
    });
    assert(dispatch_semaphore_wait(entered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    usleep(50000);
    assert(dispatch_semaphore_wait(waited, DISPATCH_TIME_NOW) != 0); /* still compiling */
    assert(device.calls == 1);

    [pr gateDone:gate]; /* the exec's empty command buffer finished; the compile has not */
    assert(atomic_load(&gate->remaining) == 1 && !gate->ready);
    dispatch_semaphore_signal(device.unblock);
    assert(dispatch_semaphore_wait(waited, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(atomic_load(&o->pipeline_state) == 2 && o->object != nil);
    assert(device.calls == 1);
    dispatch_group_wait(pr->completions, DISPATCH_TIME_FOREVER);
    assert(atomic_load(&gate->remaining) == 0 && gate->ready);
    assert(pr->stamp_gates.count == 0);

    [pr waitForPipeline:o]; /* already done: returns without blocking */

    /* 2b. First use through get: / info 450 / render 116 / compute 208 must wait for the
          compile instead of returning nil. The guest asks info 450 for a compute pipeline's
          thread group properties right after creating it (WindowServer's shadow blur). */
    HvSchedTestDevice *d2 = [HvSchedTestDevice new];
    d2.unblock = dispatch_semaphore_create(0);
    HvSchedPendingReplay *pg = [HvSchedPendingReplay new];
    pg->device = (id)d2;
    pg->completions = dispatch_group_create();
    pg->compile = dispatch_queue_create("hengevm.test.compile", DISPATCH_QUEUE_SERIAL);
    pg->complaints = [NSMutableSet new];
    pg->complaint_lock = OS_UNFAIR_LOCK_INIT;
    pg->stamp_lock = OS_UNFAIR_LOCK_INIT;
    pg->stamp_gates = [NSMutableArray new];
    HvMachine *fake_machine = calloc(1, sizeof *fake_machine);
    pg->lite = hv_pvg_lite_create(fake_machine, NULL, 0, 0, 0, 0);

    pg.pipeline = [HvObject new];
    [pg startPipeline:pg.pipeline tag:0xb descriptor:[MTLComputePipelineDescriptor new]];
    assert(atomic_load(&pg.pipeline->pipeline_state) == 1);
    dispatch_semaphore_t getEntered = dispatch_semaphore_create(0), getDone = dispatch_semaphore_create(0);
    __block id first = nil;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(getEntered);
        first = [pg get:1 task:1];
        dispatch_semaphore_signal(getDone);
    });
    assert(dispatch_semaphore_wait(getEntered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    usleep(50000);
    assert(dispatch_semaphore_wait(getDone, DISPATCH_TIME_NOW) != 0); /* waiting on the compile */
    assert(d2.calls == 1);
    dispatch_semaphore_signal(d2.unblock);
    assert(dispatch_semaphore_wait(getDone, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(first != nil && atomic_load(&pg.pipeline->pipeline_state) == 2);
    assert(pg->complaints.count == 0);

    HvObject *outbuf = [HvObject new];
    vm_address_t outaddr = 0;
    assert(vm_allocate(mach_task_self(), &outaddr, 0x4000, VM_FLAGS_ANYWHERE) == KERN_SUCCESS);
    outbuf->mapped = (uint8_t *)outaddr;
    outbuf->length = 64;
    outbuf->pages = calloc(1, 4);
    pg.buffer = outbuf;
    pg.pipeline = [HvObject new];
    [pg startPipeline:pg.pipeline tag:0xb descriptor:[MTLComputePipelineDescriptor new]];
    dispatch_semaphore_t infoEntered = dispatch_semaphore_create(0), infoDone = dispatch_semaphore_create(0);
    uint32_t irec[4] = {1, 2, 0, 0}; /* {pipeline ref, output buffer ref, offset} */
    const uint8_t *irecp = (const uint8_t *)irec;
    uint32_t ireclen = (uint32_t)sizeof irec;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(infoEntered);
        [pg info:450 rec:(Rec){irecp, ireclen} task:1];
        dispatch_semaphore_signal(infoDone);
    });
    assert(dispatch_semaphore_wait(infoEntered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    usleep(50000);
    assert(dispatch_semaphore_wait(infoDone, DISPATCH_TIME_NOW) != 0); /* info 450 waits, not "no object" */
    dispatch_semaphore_signal(d2.unblock);
    assert(dispatch_semaphore_wait(infoDone, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    uint64_t info_out[3];
    memcpy(info_out, outbuf->mapped, 24);
    assert(info_out[0] == 1024 && info_out[1] == 32 && info_out[2] == 4096 && outbuf->mapped[24] == 1);
    assert(pg->complaints.count == 0);

    HvSchedTestEncoder *enc = [HvSchedTestEncoder new];
    uint32_t rref = 1;
    Rec rrec = {(const uint8_t *)&rref, sizeof rref};
    pg.pipeline = [HvObject new];
    [pg startPipeline:pg.pipeline tag:0xe descriptor:[MTLRenderPipelineDescriptor new]];
    dispatch_semaphore_t renEntered = dispatch_semaphore_create(0), renDone = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(renEntered);
        [pg render:(id)enc tag:116 rec:rrec task:1];
        dispatch_semaphore_signal(renDone);
    });
    assert(dispatch_semaphore_wait(renEntered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    usleep(50000);
    assert(dispatch_semaphore_wait(renDone, DISPATCH_TIME_NOW) != 0);
    dispatch_semaphore_signal(d2.unblock);
    assert(dispatch_semaphore_wait(renDone, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(enc.bound != nil && enc.binds == 1 && pg->pipeline_set);

    enc.bound = nil, enc.binds = 0;
    pg.pipeline = [HvObject new];
    [pg startPipeline:pg.pipeline tag:0xb descriptor:[MTLComputePipelineDescriptor new]];
    dispatch_semaphore_t cmpEntered = dispatch_semaphore_create(0), cmpDone = dispatch_semaphore_create(0);
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        dispatch_semaphore_signal(cmpEntered);
        [pg compute:(id)enc tag:208 rec:rrec task:1];
        dispatch_semaphore_signal(cmpDone);
    });
    assert(dispatch_semaphore_wait(cmpEntered, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    usleep(50000);
    assert(dispatch_semaphore_wait(cmpDone, DISPATCH_TIME_NOW) != 0);
    dispatch_semaphore_signal(d2.unblock);
    assert(dispatch_semaphore_wait(cmpDone, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(enc.bound != nil && enc.binds == 1 && pg->pipeline_set);
    dispatch_group_wait(pg->completions, DISPATCH_TIME_FOREVER);
    assert(pg->complaints.count == 0);
    hv_pvg_lite_destroy(pg->lite);
    free(fake_machine);

    /* 2c. Keyed pipelines: two objects asking for the same key share one compile job,
          and a later object gets the ready state without touching the device again. */
    HvSchedTestDevice *d3 = [HvSchedTestDevice new];
    d3.unblock = dispatch_semaphore_create(0);
    HvReplay *pc = schedReplay(d3);
    pc->archive_lock = OS_UNFAIR_LOCK_INIT;
    pc->cache_lock = OS_UNFAIR_LOCK_INIT;
    pc->pipe_cache_on = YES;
    pc->pipeline_cache_max = 16;
    pc->pipeline_ready = [NSMutableDictionary new];
    pc->pipeline_ready_order = [NSMutableArray new];
    pc->pipeline_inflight = [NSMutableDictionary new];
    pc->pipeline_prekeys = [NSMutableDictionary new];
    NSData *key = [NSData dataWithBytes:"same-pipeline" length:13];
    HvObject *o1 = [HvObject new], *o2 = [HvObject new];
    [pc startPipeline:o1 tag:0xb descriptor:[MTLComputePipelineDescriptor new] key:key];
    [pc startPipeline:o2 tag:0xb descriptor:[MTLComputePipelineDescriptor new] key:key];
    for (int i = 0; i < 100 && !d3.calls; i++) usleep(1000);
    assert(d3.calls == 1 && atomic_load(&pc->pipelines_queued) == 1);
    assert(atomic_load(&o1->pipeline_state) == 1 && atomic_load(&o2->pipeline_state) == 1);
    assert(atomic_load(&pc->pipes_join) == 1 && pc->pipeline_inflight.count == 1);
    dispatch_semaphore_signal(d3.unblock);
    assert(dispatch_semaphore_wait(o1->pipeline_gate, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(dispatch_semaphore_wait(o2->pipeline_gate, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
    assert(atomic_load(&o1->pipeline_state) == 2 && atomic_load(&o2->pipeline_state) == 2);
    assert(o1->object != nil && o2->object == o1->object && d3.calls == 1);
    dispatch_group_wait(pc->completions, DISPATCH_TIME_FOREVER);
    HvObject *o3 = [HvObject new];
    [pc startPipeline:o3 tag:0xb descriptor:[MTLComputePipelineDescriptor new] key:key];
    assert(atomic_load(&o3->pipeline_state) == 2 && o3->object == o1->object);
    assert(d3.calls == 1 && atomic_load(&pc->pipes_mem_hit) == 1);

    /* 3. With a real queue, the number of guest command buffers committed but unfinished
          never rises above inflight_limit. */
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev) {
        HvReplay *cr = [HvReplay new];
        cr->device = dev;
        cr->queue = [dev newCommandQueueWithMaxCommandBufferCount:64];
        cr->completions = dispatch_group_create();
        cr->stamp_lock = OS_UNFAIR_LOCK_INIT;
        cr->stamp_gates = [NSMutableArray new];
        cr->inflight_limit = 3;
        cr->inflight_wake = dispatch_semaphore_create(0);
        cr->gpu_event = [dev newSharedEvent];
        int peak = 0;
        for (int i = 0; i < 24; i++) {
            id<MTLCommandBuffer> cb = [cr->queue commandBuffer];
            HvStampGate *g = [HvStampGate new];
            atomic_store(&g->remaining, 1);
            [cr commit:cb channel:0 stamp:0 complete:NO gate:g seq:(uint64_t)i + 1 signal:NO];
            int now = atomic_load(&cr->inflight);
            if (now > peak) peak = now;
        }
        assert(peak <= 3);
        dispatch_group_wait(cr->completions, DISPATCH_TIME_FOREVER);
        assert(atomic_load(&cr->inflight) == 0 && cr->stamp_gates.count == 0);
        assert(atomic_load(&cr->inflight_peak) <= 3 && atomic_load(&cr->inflight_peak) >= 1);
        assert(atomic_load(&cr->pending_peak) >= 1);

        /* 4. A command with no GPU work takes no in-flight slot and commits no command
              buffer; a swap still gets its event-signalling fence while work is in flight. */
        atomic_store(&cr->inflight, 2); /* pretend two GPU buffers are outstanding */
        [cr finishChannel:1 stamp:7 seq:99 signal:NO];
        assert(atomic_load(&cr->inflight) == 2); /* finishChannel did not commit anything */
        [cr finishChannel:1 stamp:8 seq:100 signal:YES];
        dispatch_group_wait(cr->completions, DISPATCH_TIME_FOREVER);
        assert(atomic_load(&cr->inflight) == 2 && cr->stamp_gates.count == 0);
        atomic_store(&cr->inflight, 0);
    }
    puts("PVG sched: ordered stamps, async pipeline compile, first-use get/info/bind waits, inflight cap and fenceless non-GPU stamps passed");
    return 0;
}}
