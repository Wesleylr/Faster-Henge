/* Real Metal sampling of a decoder-style CoreVideo buffer, without a guest image. */
#import "../devices/pvg_metal.m"
#include <assert.h>

@interface VideoReplayFixture : HvReplay
@property (strong) HvObject *fixture;
@end
@implementation VideoReplayFixture
- (HvObject *)object:(uint32_t)ref task:(uint32_t)task { return ref == 1 ? self.fixture : nil; }
@end

static CVPixelBufferRef make_buffer(OSType format, size_t w, size_t h) {
    NSDictionary *attrs = @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey: @{},
                            (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey: @YES};
    CVPixelBufferRef pb = NULL;
    assert(CVPixelBufferCreate(kCFAllocatorDefault, w, h, format, (__bridge CFDictionaryRef)attrs, &pb) == kCVReturnSuccess);
    assert(pb && CVPixelBufferGetIOSurface(pb));
    return pb;
}

static HvObject *make_surface(CVPixelBufferRef ordinary, uint8_t luma, uint8_t chroma) {
    HvObject *s = [HvObject new];
    s->plane_count = 2;
    s->surface_w = (uint32_t)CVPixelBufferGetWidth(ordinary);
    s->surface_h = (uint32_t)CVPixelBufferGetHeight(ordinary);
    s->fourcc = CVPixelBufferGetPixelFormatType(ordinary);
    s->iosurface = (IOSurfaceRef)CFRetain(CVPixelBufferGetIOSurface(ordinary));
    s->plane_state = [HvPlaneState new];
    for (unsigned i = 0; i < 2; i++) {
        s->plane_from[i] = s->alloc;
        s->plane_row[i] = CVPixelBufferGetBytesPerRowOfPlane(ordinary, i);
        s->plane_h[i] = CVPixelBufferGetHeightOfPlane(ordinary, i);
        s->alloc += s->plane_row[i] * s->plane_h[i];
    }
    s->length = (s->alloc + 0x3fff) & ~0x3fffull;
    vm_address_t addr = 0;
    assert(vm_allocate(mach_task_self(), &addr, s->length, VM_FLAGS_ANYWHERE) == KERN_SUCCESS);
    s->mapped = (uint8_t *)addr;
    memset(s->mapped, luma, s->plane_from[1]);
    memset(s->mapped + s->plane_from[1], chroma, s->alloc - s->plane_from[1]);
    return s;
}

static void check_gpu(id<MTLDevice> dev, id<MTLTexture> y, id<MTLTexture> uv, unsigned luma, unsigned chroma) {
    NSError *error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void read_frame(texture2d<float, access::read> y [[texture(0)]],"
        "texture2d<float, access::read> uv [[texture(1)]], device uint *out [[buffer(0)]]) {"
        "out[0] = uint(round(y.read(uint2(5,9)).r * 255.0f));"
        "out[1] = uint(round(uv.read(uint2(2,4)).g * 255.0f)); }" options:nil error:&error];
    if (!lib) fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    assert(lib);
    id<MTLComputePipelineState> pipeline = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read_frame"] error:&error];
    assert(pipeline);
    id<MTLBuffer> out = [dev newBufferWithLength:2 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setTexture:y atIndex:0];
    [enc setTexture:uv atIndex:1];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    const uint32_t *results = out.contents;
    assert(results[0] == luma && results[1] == chroma);
}

int main(void) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { puts("SKIP pvg video: Metal is not available"); return 0; }
    VideoReplayFixture *r = [VideoReplayFixture new];
    r->device = dev;
    r->video_budget = [HvVideoBudget new];
    r->video_frames = [NSMutableArray new];
    r->video_in_exec = [NSMutableSet new];
    r->video_read_refs = [NSMutableDictionary new];
    r->video_epoch = 1;
    assert(CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, dev, NULL, &r->video_textures) == kCVReturnSuccess);
    CVPixelBufferRef source = make_buffer(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, 128, 64);
    CVPixelBufferRef ordinary = make_buffer(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, 128, 64);
    const uint8_t values[] = {83, 147};
    assert(CVPixelBufferLockBaseAddress(source, 0) == kCVReturnSuccess);
    for (unsigned i = 0; i < 2; i++) {
        size_t bytes = CVPixelBufferGetBytesPerRowOfPlane(source, i) * CVPixelBufferGetHeightOfPlane(source, i);
        memset(CVPixelBufferGetBaseAddressOfPlane(source, i), values[i], bytes);
    }
    assert(CVPixelBufferUnlockBaseAddress(source, 0) == kCVReturnSuccess);
    HvObject *s = make_surface(ordinary, values[0], values[1]);
    HvVideoFrame *video = reserve_video_frame(r->video_budget, source);
    assert(video && import_video_frame(r, video, s));
    assert(s->plane_state->video_pending && validate_video_frame(r, video, s));

    HvObject *alias = make_surface(ordinary, values[0], values[1]);
    alias->plane_state = s->plane_state;
    assert(find_video_frame(r, alias) == video && validate_video_frame(r, video, alias));
    id<MTLTexture> native[2], legacy[2];
    for (uint16_t i = 0; i < 2; i++) {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:i ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm
                width:CVPixelBufferGetWidthOfPlane(ordinary, i) height:CVPixelBufferGetHeightOfPlane(ordinary, i) mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        legacy[i] = [dev newTextureWithDescriptor:desc iosurface:s->iosurface plane:i];
        assert(legacy[i]);
        HvObject *texture = [HvObject new];
        texture->surface = alias;
        texture->object = legacy[i];
        texture->video_sampleable = YES;
        texture->video_plane = i;
        r.fixture = texture;
        r->video_read_refs[@1] = texture;
        native[i] = [r sampleTexture:1 task:1];
        assert(native[i] && native[i] != legacy[i]);
    }
    assert(r->video_sampled == 1 && r->video_in_exec.count == 1);
    check_gpu(dev, native[0], native[1], values[0], values[1]);

    /* CPU edits in this alias must go back through the ordinary IOSurface. The other plane stays intact. */
    memset(alias->mapped, 57, alias->plane_from[1]);
    r->video_epoch++;
    assert(!validate_video_frame(r, video, alias));
    assert([r sampleTexture:1 task:1] == legacy[1]);
    assert(!alias->plane_state->video_pending && !find_video_frame(r, alias));
    check_gpu(dev, legacy[0], legacy[1], 57, values[1]);
    assert(!import_video_frame(r, reserve_video_frame(r->video_budget, source), alias));

    /* Cache eviction preserves the fallback upload even for accesses outside the resource list. */
    HvObject *fresh = make_surface(ordinary, values[0], values[1]);
    HvVideoFrame *again = reserve_video_frame(r->video_budget, source);
    assert(import_video_frame(r, again, fresh));
    [r->video_frames removeAllObjects];
    r.fixture->surface = fresh;
    assert([r get:1 task:1] == legacy[1]);
    assert(!fresh->plane_state->video_pending);
    check_gpu(dev, legacy[0], legacy[1], values[0], values[1]);
    CFRelease(r->video_textures);
    CVPixelBufferRelease(ordinary);
    CVPixelBufferRelease(source);
    puts("PASS pvg video: native Metal pixels, aliasing, CPU writes and eviction fallback");
    return 0;
} }
