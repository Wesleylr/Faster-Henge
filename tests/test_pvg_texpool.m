/* The private-texture pool: a freed texture is kept for a matching descriptor, a
   texture a view still holds is not recycled, and the replay's counters see reuse. */
#import "../devices/pvg_metal.m"
#include <assert.h>
#include <stdlib.h>

static void check(BOOL ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "test_pvg_texpool: FAIL: %s\n", what);
        exit(1);
    }
}

static id<MTLTexture> test_take(NSData *key, uint64_t bytes) {
    return hv_tex_pool_take_info(key, bytes, NULL, NULL);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "test_pvg_texpool: no Metal device\n");
            return 1;
        }
        MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:32 mipmapped:NO];
        t.storageMode = MTLStorageModePrivate;
        t.usage = MTLTextureUsageShaderRead;
        NSData *key = hv_tex_pool_key(t);
        uint64_t tbytes = hv_tex_desc_bytes(t);

        id<MTLTexture> a = [dev newTextureWithDescriptor:t];
        check(a != nil, "texture created");
        __weak id<MTLTexture> weak_a = a;
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = a;
            o->pool_key = key;
            a = nil;
            check(weak_a != nil, "held by its object until it dies");
        }
        check(weak_a != nil, "the pool keeps the freed texture");
        id<MTLTexture> got = test_take(key, tbytes);
        check(got != nil && got == weak_a, "a matching descriptor takes it back");
        check(test_take(key, tbytes) == nil, "one take consumes the entry");

        /* Standalone private texture (512x512, 1 MiB) transitions to volatile while idle and back on take. */
        MTLTextureDescriptor *tl = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:512 height:512 mipmapped:NO];
        tl.storageMode = MTLStorageModePrivate;
        tl.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        NSData *keyl = hv_tex_pool_key(tl);
        uint64_t lbytes = hv_tex_desc_bytes(tl);
        id<MTLTexture> la = [dev newTextureWithDescriptor:tl];
        __weak id<MTLTexture> weak_la = la;
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = la;
            o->pool_key = keyl;
            la = nil;
        }
        check(weak_la != nil, "large pooled texture kept");
        check([weak_la setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateVolatile,
              "idle GPU-done large pooled texture is marked volatile");
        check(hv_tex_pool_vol_bytes == lbytes, "volatile byte gauge tracks idle large texture");
        id<MTLTexture> got_l = test_take(keyl, lbytes);
        check(got_l != nil && got_l == weak_la, "large pooled texture reused");
        check([got_l setPurgeableState:MTLPurgeableStateKeepCurrent] == MTLPurgeableStateNonVolatile,
              "taken large texture is restored to non-volatile");
        check(hv_tex_pool_vol_bytes == 0, "volatile byte gauge decremented on take");
        got_l = nil;

        id<MTLTexture> b = [dev newTextureWithDescriptor:t];
        __weak id<MTLTexture> weak_b = b;
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = b;
            o->pool_key = key;
            o->has_views = YES;
            b = nil;
        }
        check(weak_b == nil, "a texture with a live view is not pooled");

        MTLTextureDescriptor *t2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:32 mipmapped:NO];
        t2.storageMode = MTLStorageModePrivate;
        t2.usage = MTLTextureUsageShaderRead;
        NSData *key2 = hv_tex_pool_key(t2);
        check(![key isEqualToData:key2], "keys differ by pixel format");

        id<MTLTexture> c = [dev newTextureWithDescriptor:t];
        __weak id<MTLTexture> weak_c = c;
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = c;
            o->pool_key = key;
            c = nil;
        }
        check(test_take(key2, hv_tex_desc_bytes(t2)) == nil, "a different descriptor misses");
        check(test_take(key, tbytes) == weak_c, "the same descriptor takes it");

        /* Simulated memory pressure shrinks caps and marks volatile accounting back to 0. */
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = [dev newTextureWithDescriptor:tl];
            o->pool_key = keyl;
        }
        check(hv_tex_pool_vol_bytes == lbytes, "volatile byte gauge tracks idle textures");
        hv_tex_pool_clear();
        check(hv_tex_pool_vol_bytes == 0, "clear resets volatile byte gauge");

        /* Simulated emptied volatile texture is discarded instead of returned. */
        @autoreleasepool {
            HvObject *o = [HvObject new];
            id<MTLTexture> e = [dev newTextureWithDescriptor:tl];
            o->object = e;
            o->pool_key = keyl;
            e = nil;
        }
        os_unfair_lock_lock(&hv_tex_pool_lock);
        HvTexturePoolEntry *ent = hv_tex_pool_small.firstObject;
        if (ent && ent->texture) [ent->texture setPurgeableState:MTLPurgeableStateEmpty];
        os_unfair_lock_unlock(&hv_tex_pool_lock);
        check(test_take(keyl, lbytes) == nil, "purged volatile texture is dropped on take");
        check(hv_tex_pool_vol_bytes == 0 && hv_tex_pool_small_bytes == 0 && hv_tex_pool_purged == 1,
              "purged texture accounting updated");

        HvReplay *r = [HvReplay new];
        r->device = dev;
        @autoreleasepool {
            HvObject *o = [HvObject new];
            id<MTLTexture> d = [dev newTextureWithDescriptor:t];
            o->object = d;
            o->pool_key = key;
            d = nil;
        }
        NSData *k = nil;
        id<MTLTexture> reused = [r newPooledTexture:t key:&k];
        check(reused != nil && k != nil, "the replay gets a texture and its key");
        check(atomic_load(&r->tex_pool_hits) == 1 && atomic_load(&r->tex_new_allocs) == 0, "reuse is counted as a pool hit");
        @autoreleasepool {
            HvObject *o = [HvObject new];
            o->object = reused;
            o->pool_key = k;
            reused = nil;
        }
        id<MTLTexture> fresh = nil;
        check((fresh = [r newPooledTexture:t key:&k]) != nil, "second replay request succeeds");
        check(atomic_load(&r->tex_new_allocs) == 0 && atomic_load(&r->tex_pool_hits) == 2, "second request is also a pool hit");
        printf("test_pvg_texpool: ok\n");
    }
    return 0;
}
