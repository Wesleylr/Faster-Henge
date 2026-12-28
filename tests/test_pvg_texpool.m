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
        id<MTLTexture> got = hv_tex_pool_take(key);
        check(got != nil && got == weak_a, "a matching descriptor takes it back");
        check(hv_tex_pool_take(key) == nil, "one take consumes the entry");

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
        check(hv_tex_pool_take(key2) == nil, "a different descriptor misses");
        check(hv_tex_pool_take(key) == weak_c, "the same descriptor takes it");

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
