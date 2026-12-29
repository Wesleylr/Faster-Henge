#ifndef HENGEVM_VIRTIO_RNG_H
#define HENGEVM_VIRTIO_RNG_H

#include "virtio.h"

/* virtio-rng (virtio 1.2 section 5.4, device ID 4 -> AppleVirtIOEntropy 0x00041af4).
   A single request virtqueue filled from the host CSPRNG (arc4random_buf). */
typedef struct HvVirtioRng {
    HvVirtio vio;
    uint64_t bytes;
    uint64_t reqs;
} HvVirtioRng;

HvVirtioRng *hv_virtio_rng_create(HvMachine *m, HvPcie *bus);

#endif
