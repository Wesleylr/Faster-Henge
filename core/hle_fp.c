#include "hle.h"

#include <compression.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#include "machine.h"
#include "mmu.h"

/* FP/SIMD-safe EL0 HLE implementations: libz (crc32/adler32/uncompress/compress2),
   libcompression (LZ4/LZFSE/ZLIB one-shot buffers), and libsystem_m common math.
   Invoked from host/enter.S after guest Q0..Q31 have been saved to cpu->v[0..31];
   FPCR/FPSR remain live in host registers, and FPSR is saved/restored around
   host math calls so guest sticky flags are not polluted. Any special input,
   host errno error, unmapped page, or oversized buffer bails untouched (1). */

#define PAGE_SIZE (1ull << HV_TLB_PAGE_BITS)
#define PAGE_MASK (PAGE_SIZE - 1ull)

static inline uint8_t *resolve_el0_page(HvCpu *cpu, uint64_t page_va, int write) {
    if ((page_va >> 55) & 1ull) return NULL;
    uint32_t slot = (uint32_t)(page_va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1u);
    const HvL1TlbEntry *l1 = &cpu->l1_tlb[write ? 1 : 0][slot & (HV_L1_TLB_SIZE - 1u)];
    uint64_t tag = __atomic_load_n(&l1->tag, __ATOMIC_ACQUIRE);
    if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == page_va) {
        return (uint8_t *)(uintptr_t)(page_va + (uint64_t)l1->addend);
    }
    const HvTlbEntry *l2 = hv_tlb_ent(cpu, slot, 0);
    tag = __atomic_load_n(write ? &l2->write_tag : &l2->read_tag, __ATOMIC_ACQUIRE);
    if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == page_va) {
        return (uint8_t *)(uintptr_t)(page_va + (uint64_t)l2->addend);
    }
    return NULL;
}

/* Resolve [va, va + len) to a single contiguous host pointer. */
static int resolve_contig(HvCpu *cpu, uint64_t va, uint64_t len, int write, uint8_t **out_host) {
    if (!len) {
        *out_host = NULL;
        return 1;
    }
    if (len > ~0ull - va) return 0;
    uint64_t start_pg = va & ~PAGE_MASK;
    uint64_t end_pg = (va + len - 1ull) & ~PAGE_MASK;
    uint64_t np = ((end_pg - start_pg) >> HV_TLB_PAGE_BITS) + 1ull;
    uint8_t *first = NULL;
    for (uint64_t i = 0; i < np; i++) {
        uint8_t *p = resolve_el0_page(cpu, start_pg + (i << HV_TLB_PAGE_BITS), write);
        if (!p) return 0;
        if (i == 0) first = p;
        else if (p != first + (i << HV_TLB_PAGE_BITS)) return 0;
    }
    *out_host = first + (va & PAGE_MASK);
    return 1;
}

/* Validate every page in [va, va+len) and copy through it page by page.  Unlike
   resolve_contig this does not require the guest pages to be physically
   contiguous, so large buffers can use our host library even when guest RAM is
   fragmented. */
static int check_range(HvCpu *cpu, uint64_t va, uint64_t len, int write) {
    if (!len) return 1;
    if (len > ~0ull - va) return 0;
    uint64_t start = va & ~PAGE_MASK;
    uint64_t end = (va + len - 1ull) & ~PAGE_MASK;
    for (uint64_t pg = start;; pg += PAGE_SIZE) {
        if (!resolve_el0_page(cpu, pg, write)) return 0;
        if (pg == end) break;
    }
    return 1;
}

static int copy_from_guest(HvCpu *cpu, uint64_t va, uint8_t *dst, uint64_t len) {
    uint64_t rem = len, cur = va;
    while (rem) {
        uint64_t pg = cur & ~PAGE_MASK;
        uint8_t *hp = resolve_el0_page(cpu, pg, 0);
        if (!hp) return 0;
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        memcpy(dst, hp + off, chunk);
        dst += chunk;
        cur += chunk;
        rem -= chunk;
    }
    return 1;
}

static int copy_to_guest(HvCpu *cpu, uint64_t va, const uint8_t *src, uint64_t len) {
    uint64_t rem = len, cur = va;
    while (rem) {
        uint64_t pg = cur & ~PAGE_MASK;
        uint8_t *hp = resolve_el0_page(cpu, pg, 1);
        if (!hp) return 0;
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        memcpy(hp + off, src, chunk);
        src += chunk;
        cur += chunk;
        rem -= chunk;
    }
    return 1;
}

static int read_guest_u64(HvCpu *cpu, uint64_t va, uint64_t *out) {
    uint8_t tmp[8];
    if (!check_range(cpu, va, 8, 0) || !copy_from_guest(cpu, va, tmp, 8)) return 0;
    memcpy(out, tmp, 8);
    return 1;
}

/* Pre-resolve the up-to-two host pages of an 8-byte output before a host
   library runs, so committing the result later cannot fail. */
typedef struct {
    uint8_t *p0, *p1;
    uint32_t n0, n1;
} GuestU64Write;

static int prepare_guest_u64_write(HvCpu *cpu, uint64_t va, GuestU64Write *w) {
    w->p0 = w->p1 = NULL;
    w->n0 = w->n1 = 0;
    if (!check_range(cpu, va, 8, 1)) return 0;
    uint64_t off = va & PAGE_MASK;
    uint32_t n0 = (uint32_t)(PAGE_SIZE - off);
    if (n0 > 8) n0 = 8;
    uint8_t *hp = resolve_el0_page(cpu, va & ~PAGE_MASK, 1);
    if (!hp) return 0;
    w->p0 = hp + off;
    w->n0 = n0;
    if (n0 < 8) {
        hp = resolve_el0_page(cpu, (va + n0) & ~PAGE_MASK, 1);
        if (!hp) return 0;
        w->p1 = hp;
        w->n1 = 8 - n0;
    }
    return 1;
}

static void commit_guest_u64(GuestU64Write *w, uint64_t v) {
    uint8_t tmp[8];
    memcpy(tmp, &v, 8);
    memcpy(w->p0, tmp, w->n0);
    if (w->n1) memcpy(w->p1, tmp + w->n0, w->n1);
}

/* Map [va, va+len) for a host library.  A contiguous range is used in place;
   otherwise a heap staging buffer is filled (read) or returned empty (write). */
static int map_guest_buf(HvCpu *cpu, uint64_t va, uint64_t len, int write, uint8_t **buf, uint8_t **allocated) {
    *buf = NULL;
    *allocated = NULL;
    if (!check_range(cpu, va, len, write)) return 0;
    if (!len) return 1;
    if (resolve_contig(cpu, va, len, write, buf)) return 1;
    uint8_t *tmp = malloc((size_t)len);
    if (!tmp) return 0;
    if (!write && !copy_from_guest(cpu, va, tmp, len)) {
        free(tmp);
        return 0;
    }
    *buf = tmp;
    *allocated = tmp;
    return 1;
}

static int hle_crc_adler(HvCpu *cpu, uint64_t va, uint64_t len, uint32_t id) {
    int is_adler = (id == HV_HLE_ADLER32 || id == HV_HLE_ADLER32_Z);
    uLong v = (uLong)cpu->x[0];
    if (!len) {
        const uint8_t dummy = 0;
        const uint8_t *p = va ? &dummy : NULL;
        cpu->x[0] = (uint64_t)(is_adler ? adler32_z(v, p, 0) : crc32_z(v, p, 0));
        return 0;
    }
    if (len > ~0ull - va) return 1;
    uint64_t cur = va, rem = len;
    uint64_t pg = ~0ull;
    uint8_t *hp = NULL;
    while (rem) {
        if (cur == ~0ull) return 1;
        uint64_t cpg = cur & ~PAGE_MASK;
        if (cpg != pg) {
            hp = resolve_el0_page(cpu, cpg, 0);
            if (!hp) return 1;
            pg = cpg;
        }
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        v = is_adler ? adler32_z(v, hp + off, (z_size_t)chunk) : crc32_z(v, hp + off, (z_size_t)chunk);
        cur += chunk;
        rem -= chunk;
    }
    cpu->x[0] = (uint64_t)v;
    return 0;
}

static int hle_uncompress(HvCpu *cpu, uint64_t max_bytes) {
    uint64_t dst = cpu->x[0], dlen_ptr = cpu->x[1], src = cpu->x[2], srclen64 = cpu->x[3];
    uint64_t dlen = 0;
    if (!read_guest_u64(cpu, dlen_ptr, &dlen)) return 1;
    if (dlen > max_bytes || srclen64 > max_bytes) return 1;
    /* Prevalidate every writable byte (including the output length) before the
       host library can touch anything. */
    GuestU64Write dlen_out;
    if (!prepare_guest_u64_write(cpu, dlen_ptr, &dlen_out)) return 1;
    uint8_t *dh = NULL, *dh_alloc = NULL, *sh = NULL, *sh_alloc = NULL;
    if (!map_guest_buf(cpu, dst, dlen, 1, &dh, &dh_alloc)) return 1;
    if (!map_guest_buf(cpu, src, srclen64, 0, &sh, &sh_alloc)) {
        free(dh_alloc);
        return 1;
    }
    uLongf dl = (uLongf)dlen;
    int rc = uncompress(dh, &dl, sh, (uLong)srclen64);
    if (dh_alloc && rc == Z_OK && dl > 0) {
        uint64_t n = (uint64_t)dl > dlen ? dlen : (uint64_t)dl;
        if (!copy_to_guest(cpu, dst, dh_alloc, n)) rc = Z_MEM_ERROR;
    }
    free(dh_alloc);
    free(sh_alloc);
    commit_guest_u64(&dlen_out, (uint64_t)dl);
    cpu->x[0] = (uint32_t)rc;
    return 0;
}

static int hle_compress2(HvCpu *cpu, uint64_t max_bytes) {
    uint64_t dst = cpu->x[0], dlen_ptr = cpu->x[1], src = cpu->x[2], srclen64 = cpu->x[3];
    int level = (int)(uint32_t)cpu->x[4];
    uint64_t dlen = 0;
    if (!read_guest_u64(cpu, dlen_ptr, &dlen)) return 1;
    if (dlen > max_bytes || srclen64 > max_bytes) return 1;
    GuestU64Write dlen_out;
    if (!prepare_guest_u64_write(cpu, dlen_ptr, &dlen_out)) return 1;
    uint8_t *dh = NULL, *dh_alloc = NULL, *sh = NULL, *sh_alloc = NULL;
    if (!map_guest_buf(cpu, dst, dlen, 1, &dh, &dh_alloc)) return 1;
    if (!map_guest_buf(cpu, src, srclen64, 0, &sh, &sh_alloc)) {
        free(dh_alloc);
        return 1;
    }
    uLongf dl = (uLongf)dlen;
    int rc = compress2(dh, &dl, sh, (uLong)srclen64, level);
    if (dh_alloc && rc == Z_OK && dl > 0) {
        uint64_t n = (uint64_t)dl > dlen ? dlen : (uint64_t)dl;
        if (!copy_to_guest(cpu, dst, dh_alloc, n)) rc = Z_MEM_ERROR;
    }
    free(dh_alloc);
    free(sh_alloc);
    commit_guest_u64(&dlen_out, (uint64_t)dl);
    cpu->x[0] = (uint32_t)rc;
    return 0;
}

static int hle_comp_buffer(HvCpu *cpu, uint64_t max_bytes, int encode) {
    uint64_t dst = cpu->x[0], dstlen = cpu->x[1], src = cpu->x[2], srclen = cpu->x[3];
    compression_algorithm alg = (compression_algorithm)(uint32_t)cpu->x[5];
    if (dstlen > max_bytes || srclen > max_bytes) return 1;
    uint8_t *dh = NULL, *dh_alloc = NULL, *sh = NULL, *sh_alloc = NULL;
    if (!map_guest_buf(cpu, dst, dstlen, 1, &dh, &dh_alloc)) return 1;
    if (!map_guest_buf(cpu, src, srclen, 0, &sh, &sh_alloc)) {
        free(dh_alloc);
        return 1;
    }
    size_t n = encode ? compression_encode_buffer(dh, (size_t)dstlen, sh, (size_t)srclen, NULL, alg)
                      : compression_decode_buffer(dh, (size_t)dstlen, sh, (size_t)srclen, NULL, alg);
    if (dh_alloc && n > 0) {
        uint64_t len = (uint64_t)n > dstlen ? dstlen : (uint64_t)n;
        if (!copy_to_guest(cpu, dst, dh_alloc, len)) n = 0;
    }
    free(dh_alloc);
    free(sh_alloc);
    cpu->x[0] = (uint64_t)n;
    return 0;
}

static int hle_math(HvCpu *cpu, uint32_t id) {
    uint64_t saved_fpsr;
    __asm__ volatile("mrs %0, fpsr" : "=r"(saved_fpsr));
    int saved_errno = errno;
    errno = 0;
    int ok = 1;
    if (id < HV_HLE_SINF) {
        double x = 0.0, y = 0.0, r = 0.0;
        memcpy(&x, &cpu->v[0], sizeof(double));
        if (!isfinite(x)) ok = 0;
        if (ok && (id == HV_HLE_POW || id == HV_HLE_ATAN2 || id == HV_HLE_FMOD)) {
            memcpy(&y, &cpu->v[1], sizeof(double));
            if (!isfinite(y)) ok = 0;
        }
        if (ok) {
            switch (id) {
            case HV_HLE_SIN: r = sin(x); break;
            case HV_HLE_COS: r = cos(x); break;
            case HV_HLE_TAN: r = tan(x); break;
            case HV_HLE_EXP: r = exp(x); break;
            case HV_HLE_LOG: r = log(x); break;
            case HV_HLE_POW: r = pow(x, y); break;
            case HV_HLE_ATAN2: r = atan2(x, y); break;
            case HV_HLE_FMOD: r = fmod(x, y); break;
            default: ok = 0; break;
            }
        }
        if (ok && errno == 0 && isfinite(r)) {
            cpu->v[0] = 0;
            memcpy(&cpu->v[0], &r, sizeof(double));
        } else {
            ok = 0;
        }
    } else {
        float x = 0.0f, y = 0.0f, r = 0.0f;
        memcpy(&x, &cpu->v[0], sizeof(float));
        if (!isfinite(x)) ok = 0;
        if (ok && id == HV_HLE_POWF) {
            memcpy(&y, &cpu->v[1], sizeof(float));
            if (!isfinite(y)) ok = 0;
        }
        if (ok) {
            switch (id) {
            case HV_HLE_SINF: r = sinf(x); break;
            case HV_HLE_COSF: r = cosf(x); break;
            case HV_HLE_EXPF: r = expf(x); break;
            case HV_HLE_LOGF: r = logf(x); break;
            case HV_HLE_POWF: r = powf(x, y); break;
            default: ok = 0; break;
            }
        }
        if (ok && errno == 0 && isfinite(r)) {
            cpu->v[0] = 0;
            memcpy(&cpu->v[0], &r, sizeof(float));
        } else {
            ok = 0;
        }
    }
    errno = saved_errno;
    __asm__ volatile("msr fpsr, %0" :: "r"(saved_fpsr));
    return ok ? 0 : 1;
}

int hv_hle_fast_fp(HvCpu *cpu, uint32_t id) {
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa || m->log >= 3 || cpu->el != 0 || (cpu->sctlr_el1 & (3u << 24)))
        goto bail;
    uint64_t max_bytes = hv_hle_max_bytes();
    int r = 1;
    switch (id) {
    case HV_HLE_CRC32:
    case HV_HLE_CRC32_Z:
    case HV_HLE_ADLER32:
    case HV_HLE_ADLER32_Z:
        r = hle_crc_adler(cpu, cpu->x[1], (id == HV_HLE_CRC32 || id == HV_HLE_ADLER32) ? (uint32_t)cpu->x[2] : cpu->x[2], id);
        break;
    case HV_HLE_UNCOMPRESS:
        r = hle_uncompress(cpu, max_bytes);
        break;
    case HV_HLE_COMPRESS2:
        r = hle_compress2(cpu, max_bytes);
        break;
    case HV_HLE_COMP_DECODE:
        r = hle_comp_buffer(cpu, max_bytes, 0);
        break;
    case HV_HLE_COMP_ENCODE:
        r = hle_comp_buffer(cpu, max_bytes, 1);
        break;
    case HV_HLE_SIN:
    case HV_HLE_COS:
    case HV_HLE_TAN:
    case HV_HLE_EXP:
    case HV_HLE_LOG:
    case HV_HLE_POW:
    case HV_HLE_ATAN2:
    case HV_HLE_FMOD:
    case HV_HLE_SINF:
    case HV_HLE_COSF:
    case HV_HLE_EXPF:
    case HV_HLE_LOGF:
    case HV_HLE_POWF:
        r = hle_math(cpu, id);
        break;
    default:
        break;
    }
    if (r == 0) {
        if (m->stats_interval) {
            __atomic_add_fetch(&m->stats.hle_hits, 1, __ATOMIC_RELAXED);
            if (id < HV_HLE_COUNT) __atomic_add_fetch(&m->stats.hle_hits_id[id], 1, __ATOMIC_RELAXED);
        }
        return 0;
    }
bail:
    if (m && m->stats_interval) __atomic_add_fetch(&m->stats.hle_bails, 1, __ATOMIC_RELAXED);
    return 1;
}
