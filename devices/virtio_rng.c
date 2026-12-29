#include "virtio_rng.h"

#include <stdlib.h>

#define REQUESTQ 0
#define RNG_CHUNK 4096u

static void notify(HvVirtio *v, int q) {
    HvVirtioRng *r = v->dev;
    if (q != REQUESTQ || !(v->status & 4)) return;
    static HvVirtqElem e;
    static uint8_t buf[RNG_CHUNK];
    int any = 0;
    while (hv_virtq_pop(v, q, &e) > 0) {
        uint32_t want = hv_virtq_writable(&e);
        uint32_t off = 0;
        while (off < want) {
            uint32_t n = want - off;
            if (n > RNG_CHUNK) n = RNG_CHUNK;
            arc4random_buf(buf, n);
            uint32_t w = hv_virtq_write(v, &e, off, buf, n);
            if (!w) break;
            off += w;
        }
        r->bytes += off;
        r->reqs++;
        hv_virtq_push(v, q, &e, off);
        any = 1;
    }
    if (any) hv_virtio_interrupt(v);
}

HvVirtioRng *hv_virtio_rng_create(HvMachine *m, HvPcie *bus) {
    HvVirtioRng *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    HvVirtio *v = &r->vio;
    hv_virtio_init(v, m, 4, 0x00ff00, 1, 0); /* virtio-rng (device ID 4, AppleVirtIOEntropy) */
    v->dev = r;
    v->notify = notify;
    v->config_len = 0;
    if (hv_pcie_attach(bus, &v->pci) < 0) {
        free(r);
        return NULL;
    }
    return r;
}
