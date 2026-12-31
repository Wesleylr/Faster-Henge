#include "hle.h"

#include "machine.h"
#include "mmu.h"

/* No-SIMD, no-libc EL0 HLE implementations invoked directly from _hv_helper_thunk.
   Compiled with -mgeneral-regs-only so guest Q0..Q31 stay live untouched.
   Every routine validates all touched pages in the EL0 TLB (table 0) before any
   write, so any unmapped page, CoW page, read-only page, MMIO page, code page,
   watchpoint, or oversized buffer bails untouched (return 1) to the original code. */

#define PAGE_SIZE (1ull << HV_TLB_PAGE_BITS)
#define PAGE_MASK (PAGE_SIZE - 1ull)
#define MAX_PAGES 66 /* covers HV_HLE_DEFAULT_MAX_BYTES (1 MB) + 2 */

typedef uint64_t __attribute__((aligned(1))) u64_u;

static inline uint64_t zero_byte_mask(uint64_t v) {
    return (v - 0x0101010101010101ull) & ~v & 0x8080808080808080ull;
}

static inline uint8_t *resolve_el0_page(HvCpu *cpu, uint64_t page_va, int write) {
    if ((page_va >> 55) & 1ull) return NULL; /* EL0 never accesses kernel canonical half */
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

static inline int resolve_range(HvCpu *cpu, uint64_t va, uint64_t len, int write, uint8_t **pages, uint32_t *out_npages) {
    if (len > ~0ull - va) return 0;
    uint64_t start_pg = va & ~PAGE_MASK;
    uint64_t end_pg = (va + len - 1ull) & ~PAGE_MASK;
    uint64_t np = ((end_pg - start_pg) >> HV_TLB_PAGE_BITS) + 1ull;
    if (np > MAX_PAGES) return 0;
    for (uint32_t i = 0; i < (uint32_t)np; i++) {
        uint8_t *hp = resolve_el0_page(cpu, start_pg + ((uint64_t)i << HV_TLB_PAGE_BITS), write);
        if (!hp) return 0;
        pages[i] = hp;
    }
    *out_npages = (uint32_t)np;
    return 1;
}

static int host_zva_is_64(void) {
    static int known = -1;
    if (known < 0) {
        uint64_t dczid;
        __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
        known = (dczid & 0x1full) == 4u;
    }
    return known;
}

static inline void fill_bytes(uint8_t *dst, uint8_t val, uint64_t n) {
    uint64_t word = (uint64_t)val * 0x0101010101010101ull;
    if (val == 0 && n >= 128 && host_zva_is_64()) {
        while (((uintptr_t)dst & 63u) && n) {
            *dst++ = 0;
            n--;
        }
        while (n >= 64) {
            __asm__ volatile("dc zva, %0" ::"r"(dst) : "memory");
            dst += 64;
            n -= 64;
        }
    }
    while (n >= 64) {
        __asm__ volatile(
            "stp %0, %0, [%1]\n\t"
            "stp %0, %0, [%1, #16]\n\t"
            "stp %0, %0, [%1, #32]\n\t"
            "stp %0, %0, [%1, #48]"
            :: "r"(word), "r"(dst)
            : "memory");
        dst += 64;
        n -= 64;
    }
    while (n >= 16) {
        __asm__ volatile("stp %0, %0, [%1]" :: "r"(word), "r"(dst) : "memory");
        dst += 16;
        n -= 16;
    }
    while (n >= 8) {
        *(u64_u *)dst = word;
        dst += 8;
        n -= 8;
    }
    while (n--) *dst++ = val;
}

static inline void copy_fwd(uint8_t *dst, const uint8_t *src, uint64_t n) {
    while (n >= 64) {
        uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
        __asm__ volatile(
            "ldp %0, %1, [%8]\n\t"
            "ldp %2, %3, [%8, #16]\n\t"
            "ldp %4, %5, [%8, #32]\n\t"
            "ldp %6, %7, [%8, #48]\n\t"
            "stp %0, %1, [%9]\n\t"
            "stp %2, %3, [%9, #16]\n\t"
            "stp %4, %5, [%9, #32]\n\t"
            "stp %6, %7, [%9, #48]"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),
              "=&r"(a4), "=&r"(a5), "=&r"(a6), "=&r"(a7)
            : "r"(src), "r"(dst)
            : "memory");
        src += 64;
        dst += 64;
        n -= 64;
    }
    while (n >= 16) {
        uint64_t a0, a1;
        __asm__ volatile(
            "ldp %0, %1, [%2]\n\t"
            "stp %0, %1, [%3]"
            : "=&r"(a0), "=&r"(a1)
            : "r"(src), "r"(dst)
            : "memory");
        src += 16;
        dst += 16;
        n -= 16;
    }
    while (n >= 8) {
        *(u64_u *)dst = *(const u64_u *)src;
        src += 8;
        dst += 8;
        n -= 8;
    }
    while (n--) *dst++ = *src++;
}

static inline void copy_bwd(uint8_t *dst, const uint8_t *src, uint64_t n) {
    dst += n;
    src += n;
    while (n >= 64) {
        dst -= 64;
        src -= 64;
        uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
        __asm__ volatile(
            "ldp %0, %1, [%8]\n\t"
            "ldp %2, %3, [%8, #16]\n\t"
            "ldp %4, %5, [%8, #32]\n\t"
            "ldp %6, %7, [%8, #48]\n\t"
            "stp %0, %1, [%9]\n\t"
            "stp %2, %3, [%9, #16]\n\t"
            "stp %4, %5, [%9, #32]\n\t"
            "stp %6, %7, [%9, #48]"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(a3),
              "=&r"(a4), "=&r"(a5), "=&r"(a6), "=&r"(a7)
            : "r"(src), "r"(dst)
            : "memory");
        n -= 64;
    }
    while (n >= 16) {
        dst -= 16;
        src -= 16;
        uint64_t a0, a1;
        __asm__ volatile(
            "ldp %0, %1, [%2]\n\t"
            "stp %0, %1, [%3]"
            : "=&r"(a0), "=&r"(a1)
            : "r"(src), "r"(dst)
            : "memory");
        n -= 16;
    }
    while (n >= 8) {
        dst -= 8;
        src -= 8;
        *(u64_u *)dst = *(const u64_u *)src;
        n -= 8;
    }
    while (n--) *--dst = *--src;
}

static int hle_fill(HvCpu *cpu, uint64_t dst, uint8_t val, uint64_t len) {
    if (!len) return 0;
    uint8_t *dp[MAX_PAGES];
    uint32_t nd = 0;
    if (!resolve_range(cpu, dst, len, 1, dp, &nd)) return 1;
    uint64_t off = dst & PAGE_MASK;
    uint64_t rem = len;
    for (uint32_t i = 0; i < nd && rem; i++) {
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        fill_bytes(dp[i] + off, val, chunk);
        off = 0;
        rem -= chunk;
    }
    return 0;
}

static int hle_memmove(HvCpu *cpu, uint64_t dst, uint64_t src, uint64_t len) {
    if (!len) return 0;
    uint8_t *dp[MAX_PAGES], *sp[MAX_PAGES];
    uint32_t nd = 0, ns = 0;
    if (!resolve_range(cpu, dst, len, 1, dp, &nd)) return 1;
    if (!resolve_range(cpu, src, len, 0, sp, &ns)) return 1;

    uint64_t doff = dst & PAGE_MASK;
    uint64_t soff = src & PAGE_MASK;
    if (nd == 1 && ns == 1) {
        uint8_t *hd = dp[0] + doff;
        const uint8_t *hs = sp[0] + soff;
        if (hd == hs) return 0;
        if (hd > hs && (uint64_t)(hd - hs) < len) copy_bwd(hd, hs, len);
        else copy_fwd(hd, hs, len);
        return 0;
    }
    /* Multi-page: verify no destination host page overlaps any source host page.
       Aliasing or overlapping multi-page moves bail cleanly to the original code. */
    for (uint32_t i = 0; i < nd; i++) {
        uintptr_t d0 = (uintptr_t)dp[i] + (i == 0 ? doff : 0);
        uint64_t dlen = PAGE_SIZE - (i == 0 ? doff : 0);
        if (i + 1 == nd) {
            uint64_t end = (dst + len) & PAGE_MASK;
            if (end) dlen = (i == 0 ? len : end);
        }
        uintptr_t d1 = d0 + dlen;
        for (uint32_t j = 0; j < ns; j++) {
            uintptr_t s0 = (uintptr_t)sp[j] + (j == 0 ? soff : 0);
            uint64_t slen = PAGE_SIZE - (j == 0 ? soff : 0);
            if (j + 1 == ns) {
                uint64_t end = (src + len) & PAGE_MASK;
                if (end) slen = (j == 0 ? len : end);
            }
            uintptr_t s1 = s0 + slen;
            if (d0 < s1 && s0 < d1) return 1;
        }
    }
    uint64_t di = 0, si = 0, rem = len;
    while (rem) {
        uint64_t dc = PAGE_SIZE - doff;
        uint64_t sc = PAGE_SIZE - soff;
        uint64_t chunk = rem;
        if (chunk > dc) chunk = dc;
        if (chunk > sc) chunk = sc;
        copy_fwd(dp[di] + doff, sp[si] + soff, chunk);
        rem -= chunk;
        doff += chunk;
        soff += chunk;
        if (doff == PAGE_SIZE) doff = 0, di++;
        if (soff == PAGE_SIZE) soff = 0, si++;
    }
    return 0;
}

static inline int diff_u64(uint64_t va, uint64_t vb, const uint8_t *pa, const uint8_t *pb) {
    (void)pa; (void)pb;
    int shift = __builtin_ctzll(va ^ vb) & ~7;
    return (int)((va >> shift) & 0xffu) - (int)((vb >> shift) & 0xffu);
}

static inline int str_diff_u64(uint64_t va, uint64_t vb, uint64_t z, const uint8_t *pa, const uint8_t *pb) {
    (void)pa; (void)pb;
    if (va == vb) return 0;
    int d = __builtin_ctzll(va ^ vb) >> 3;
    if (z) {
        int zi = __builtin_ctzll(z) >> 3;
        if (zi < d) return 0;
    }
    int shift = d * 8;
    return (int)((va >> shift) & 0xffu) - (int)((vb >> shift) & 0xffu);
}

static int hle_memcmp(HvCpu *cpu, uint64_t a, uint64_t b, uint64_t len) {
    if (!len) {
        cpu->x[0] = 0;
        return 0;
    }
    if (len > ~0ull - a || len > ~0ull - b) return 1;
    uint64_t apg = ~0ull, bpg = ~0ull;
    const uint8_t *ah = NULL, *bh = NULL;
    uint64_t rem = len;
    while (rem) {
        uint64_t cur_apg = a & ~PAGE_MASK;
        uint64_t cur_bpg = b & ~PAGE_MASK;
        if (cur_apg != apg) {
            ah = resolve_el0_page(cpu, cur_apg, 0);
            if (!ah) return 1;
            apg = cur_apg;
        }
        if (cur_bpg != bpg) {
            bh = resolve_el0_page(cpu, cur_bpg, 0);
            if (!bh) return 1;
            bpg = cur_bpg;
        }
        uint64_t aoff = a & PAGE_MASK;
        uint64_t boff = b & PAGE_MASK;
        uint64_t chunk = rem;
        if (chunk > PAGE_SIZE - aoff) chunk = PAGE_SIZE - aoff;
        if (chunk > PAGE_SIZE - boff) chunk = PAGE_SIZE - boff;
        const uint8_t *pa = ah + aoff;
        const uint8_t *pb = bh + boff;
        while (chunk >= 16) {
            uint64_t va0, va1, vb0, vb1;
            __asm__("ldp %0, %1, [%2]" : "=r"(va0), "=r"(va1) : "r"(pa));
            __asm__("ldp %0, %1, [%2]" : "=r"(vb0), "=r"(vb1) : "r"(pb));
            if (va0 != vb0) {
                cpu->x[0] = (uint64_t)(int64_t)diff_u64(va0, vb0, pa, pb);
                return 0;
            }
            if (va1 != vb1) {
                cpu->x[0] = (uint64_t)(int64_t)diff_u64(va1, vb1, pa + 8, pb + 8);
                return 0;
            }
            pa += 16;
            pb += 16;
            chunk -= 16;
            a += 16;
            b += 16;
            rem -= 16;
        }
        while (chunk >= 8) {
            uint64_t va = *(const u64_u *)pa;
            uint64_t vb = *(const u64_u *)pb;
            if (va != vb) {
                cpu->x[0] = (uint64_t)(int64_t)diff_u64(va, vb, pa, pb);
                return 0;
            }
            pa += 8;
            pb += 8;
            chunk -= 8;
            a += 8;
            b += 8;
            rem -= 8;
        }
        while (chunk) {
            if (*pa != *pb) {
                cpu->x[0] = (uint64_t)(int64_t)((int)*pa - (int)*pb);
                return 0;
            }
            pa++;
            pb++;
            chunk--;
            a++;
            b++;
            rem--;
        }
    }
    cpu->x[0] = 0;
    return 0;
}

static int hle_strcmp_n(HvCpu *cpu, uint64_t a, uint64_t b, uint64_t n, uint64_t max_bytes, int bounded) {
    if (bounded && n == 0) {
        cpu->x[0] = 0;
        return 0;
    }
    uint64_t rem = (!bounded || n > max_bytes) ? max_bytes : n;
    int complete_on_end = bounded && (n <= max_bytes);
    uint64_t apg = ~0ull, bpg = ~0ull;
    const uint8_t *ah = NULL, *bh = NULL;
    while (rem) {
        if (a == ~0ull || b == ~0ull) return 1;
        uint64_t cur_apg = a & ~PAGE_MASK;
        uint64_t cur_bpg = b & ~PAGE_MASK;
        if (cur_apg != apg) {
            ah = resolve_el0_page(cpu, cur_apg, 0);
            if (!ah) return 1;
            apg = cur_apg;
        }
        if (cur_bpg != bpg) {
            bh = resolve_el0_page(cpu, cur_bpg, 0);
            if (!bh) return 1;
            bpg = cur_bpg;
        }
        uint64_t aoff = a & PAGE_MASK;
        uint64_t boff = b & PAGE_MASK;
        uint64_t chunk = rem;
        if (chunk > PAGE_SIZE - aoff) chunk = PAGE_SIZE - aoff;
        if (chunk > PAGE_SIZE - boff) chunk = PAGE_SIZE - boff;
        const uint8_t *pa = ah + aoff;
        const uint8_t *pb = bh + boff;
        while (chunk >= 16) {
            uint64_t va0, va1, vb0, vb1;
            __asm__("ldp %0, %1, [%2]" : "=r"(va0), "=r"(va1) : "r"(pa));
            __asm__("ldp %0, %1, [%2]" : "=r"(vb0), "=r"(vb1) : "r"(pb));
            uint64_t z0 = zero_byte_mask(va0);
            if (va0 != vb0 || z0) {
                cpu->x[0] = (uint64_t)(int64_t)str_diff_u64(va0, vb0, z0, pa, pb);
                return 0;
            }
            uint64_t z1 = zero_byte_mask(va1);
            if (va1 != vb1 || z1) {
                cpu->x[0] = (uint64_t)(int64_t)str_diff_u64(va1, vb1, z1, pa + 8, pb + 8);
                return 0;
            }
            pa += 16;
            pb += 16;
            chunk -= 16;
            a += 16;
            b += 16;
            rem -= 16;
        }
        while (chunk >= 8) {
            uint64_t va = *(const u64_u *)pa;
            uint64_t vb = *(const u64_u *)pb;
            uint64_t z = zero_byte_mask(va);
            if (va != vb || z) {
                cpu->x[0] = (uint64_t)(int64_t)str_diff_u64(va, vb, z, pa, pb);
                return 0;
            }
            pa += 8;
            pb += 8;
            chunk -= 8;
            a += 8;
            b += 8;
            rem -= 8;
        }
        while (chunk) {
            uint8_t ca = *pa, cb = *pb;
            if (ca != cb || ca == 0) {
                cpu->x[0] = (uint64_t)(int64_t)((int)ca - (int)cb);
                return 0;
            }
            pa++;
            pb++;
            chunk--;
            a++;
            b++;
            rem--;
        }
    }
    if (complete_on_end) {
        cpu->x[0] = 0;
        return 0;
    }
    return 1;
}

static int hle_strlen_n(HvCpu *cpu, uint64_t s, uint64_t n, uint64_t max_bytes, int bounded) {
    if (bounded && n == 0) {
        cpu->x[0] = 0;
        return 0;
    }
    uint64_t left = (!bounded || n > max_bytes) ? max_bytes : n;
    int complete_on_end = bounded && (n <= max_bytes);
    uint64_t cur = s;
    uint64_t pg = ~0ull;
    const uint8_t *hp = NULL;
    while (left) {
        if (cur == ~0ull) return 1;
        uint64_t cur_pg = cur & ~PAGE_MASK;
        if (cur_pg != pg) {
            hp = resolve_el0_page(cpu, cur_pg, 0);
            if (!hp) return 1;
            pg = cur_pg;
        }
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > left) chunk = left;
        const uint8_t *p = hp + off;
        while (chunk >= 16) {
            uint64_t v0, v1;
            __asm__("ldp %0, %1, [%2]" : "=r"(v0), "=r"(v1) : "r"(p));
            uint64_t z0 = zero_byte_mask(v0);
            if (z0) {
                cpu->x[0] = (cur - s) + (uint64_t)(__builtin_ctzll(z0) >> 3);
                return 0;
            }
            uint64_t z1 = zero_byte_mask(v1);
            if (z1) {
                cpu->x[0] = (cur - s) + 8u + (uint64_t)(__builtin_ctzll(z1) >> 3);
                return 0;
            }
            p += 16;
            cur += 16;
            chunk -= 16;
            left -= 16;
        }
        while (chunk >= 8) {
            uint64_t v = *(const u64_u *)p;
            uint64_t z = zero_byte_mask(v);
            if (z) {
                cpu->x[0] = (cur - s) + (uint64_t)(__builtin_ctzll(z) >> 3);
                return 0;
            }
            p += 8;
            cur += 8;
            chunk -= 8;
            left -= 8;
        }
        while (chunk) {
            if (*p == 0) {
                cpu->x[0] = cur - s;
                return 0;
            }
            p++;
            cur++;
            chunk--;
            left--;
        }
    }
    if (complete_on_end) {
        cpu->x[0] = n;
        return 0;
    }
    return 1;
}

static int hle_memchr(HvCpu *cpu, uint64_t s, uint8_t target, uint64_t n, uint64_t max_bytes) {
    if (n == 0) {
        cpu->x[0] = 0;
        return 0;
    }
    uint64_t left = n > max_bytes ? max_bytes : n;
    int complete_on_end = n <= max_bytes;
    uint64_t pat = (uint64_t)target * 0x0101010101010101ull;
    uint64_t cur = s;
    uint64_t pg = ~0ull;
    const uint8_t *hp = NULL;
    while (left) {
        if (cur == ~0ull) return 1;
        uint64_t cur_pg = cur & ~PAGE_MASK;
        if (cur_pg != pg) {
            hp = resolve_el0_page(cpu, cur_pg, 0);
            if (!hp) return 1;
            pg = cur_pg;
        }
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > left) chunk = left;
        const uint8_t *p = hp + off;
        while (chunk >= 16) {
            uint64_t v0, v1;
            __asm__("ldp %0, %1, [%2]" : "=r"(v0), "=r"(v1) : "r"(p));
            uint64_t z0 = zero_byte_mask(v0 ^ pat);
            if (z0) {
                cpu->x[0] = cur + (uint64_t)(__builtin_ctzll(z0) >> 3);
                return 0;
            }
            uint64_t z1 = zero_byte_mask(v1 ^ pat);
            if (z1) {
                cpu->x[0] = cur + 8u + (uint64_t)(__builtin_ctzll(z1) >> 3);
                return 0;
            }
            p += 16;
            cur += 16;
            chunk -= 16;
            left -= 16;
        }
        while (chunk >= 8) {
            uint64_t v = *(const u64_u *)p;
            uint64_t z = zero_byte_mask(v ^ pat);
            if (z) {
                cpu->x[0] = cur + (uint64_t)(__builtin_ctzll(z) >> 3);
                return 0;
            }
            p += 8;
            cur += 8;
            chunk -= 8;
            left -= 8;
        }
        while (chunk) {
            if (*p == target) {
                cpu->x[0] = cur;
                return 0;
            }
            p++;
            cur++;
            chunk--;
            left--;
        }
    }
    if (complete_on_end) {
        cpu->x[0] = 0;
        return 0;
    }
    return 1;
}

static int read_guest_bytes(HvCpu *cpu, uint64_t va, uint8_t *out, uint64_t len) {
    uint64_t pg = ~0ull;
    const uint8_t *hp = NULL;
    for (uint64_t i = 0; i < len; i++) {
        uint64_t cur = va + i;
        if (cur < va) return 0;
        uint64_t cpg = cur & ~PAGE_MASK;
        if (cpg != pg) {
            hp = resolve_el0_page(cpu, cpg, 0);
            if (!hp) return 0;
            pg = cpg;
        }
        out[i] = hp[cur & PAGE_MASK];
    }
    return 1;
}

static void fill_pattern_bytes(uint8_t *dst, const uint8_t *pat, uint32_t pat_len, uint64_t n) {
    if (pat_len == 4 || pat_len == 8) {
        uint64_t w = 0;
        for (uint32_t i = 0; i < 8; i++) w |= (uint64_t)pat[i % pat_len] << (8 * i);
        while (n >= 16) {
            __asm__ volatile("stp %0, %0, [%1]" :: "r"(w), "r"(dst) : "memory");
            dst += 16;
            n -= 16;
        }
        while (n >= 8) {
            __asm__ volatile("str %0, [%1]" :: "r"(w), "r"(dst) : "memory");
            dst += 8;
            n -= 8;
        }
        for (uint64_t i = 0; i < n; i++) dst[i] = pat[i % pat_len];
        return;
    }
    uint64_t w0 = 0, w1 = 0;
    for (uint32_t i = 0; i < 8; i++) w0 |= (uint64_t)pat[i] << (8 * i);
    for (uint32_t i = 0; i < 8; i++) w1 |= (uint64_t)pat[8 + i] << (8 * i);
    while (n >= 16) {
        __asm__ volatile("stp %0, %1, [%2]" :: "r"(w0), "r"(w1), "r"(dst) : "memory");
        dst += 16;
        n -= 16;
    }
    for (uint64_t i = 0; i < n; i++) dst[i] = pat[i & 15u];
}

static int hle_memset_pattern(HvCpu *cpu, uint64_t dst, uint64_t pat_va, uint64_t len,
                              uint32_t pat_len, uint64_t max_bytes) {
    if (!len) return 0;
    if (len > max_bytes) return 1;
    uint8_t pat[16];
    if (!read_guest_bytes(cpu, pat_va, pat, pat_len)) return 1;
    uint8_t *dp[MAX_PAGES];
    uint32_t nd = 0;
    if (!resolve_range(cpu, dst, len, 1, dp, &nd)) return 1;
    uint64_t off = dst & PAGE_MASK;
    uint64_t rem = len;
    uint32_t phase = 0;
    for (uint32_t i = 0; i < nd && rem; i++) {
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > rem) chunk = rem;
        uint8_t rot[16];
        for (uint32_t k = 0; k < pat_len; k++) rot[k] = pat[(phase + k) & (pat_len - 1)];
        fill_pattern_bytes(dp[i] + off, rot, pat_len, chunk);
        phase = (phase + (uint32_t)(chunk & (pat_len - 1))) & (pat_len - 1);
        off = 0;
        rem -= chunk;
    }
    return 0;
}

static int scan_strlen_raw(HvCpu *cpu, uint64_t s, uint64_t max_bytes, uint64_t *out_len) {
    uint64_t cur = s, left = max_bytes;
    uint64_t pg = ~0ull;
    const uint8_t *hp = NULL;
    while (left) {
        if (cur == ~0ull) return 0;
        uint64_t cur_pg = cur & ~PAGE_MASK;
        if (cur_pg != pg) {
            hp = resolve_el0_page(cpu, cur_pg, 0);
            if (!hp) return 0;
            pg = cur_pg;
        }
        uint64_t off = cur & PAGE_MASK;
        uint64_t chunk = PAGE_SIZE - off;
        if (chunk > left) chunk = left;
        const uint8_t *p = hp + off;
        while (chunk >= 16) {
            uint64_t v0, v1;
            __asm__("ldp %0, %1, [%2]" : "=r"(v0), "=r"(v1) : "r"(p));
            uint64_t z0 = zero_byte_mask(v0);
            if (z0) {
                *out_len = (cur - s) + (uint64_t)(__builtin_ctzll(z0) >> 3);
                return 1;
            }
            uint64_t z1 = zero_byte_mask(v1);
            if (z1) {
                *out_len = (cur - s) + 8u + (uint64_t)(__builtin_ctzll(z1) >> 3);
                return 1;
            }
            p += 16;
            cur += 16;
            chunk -= 16;
            left -= 16;
        }
        while (chunk >= 8) {
            uint64_t v = *(const u64_u *)p;
            uint64_t z = zero_byte_mask(v);
            if (z) {
                *out_len = (cur - s) + (uint64_t)(__builtin_ctzll(z) >> 3);
                return 1;
            }
            p += 8;
            cur += 8;
            chunk -= 8;
            left -= 8;
        }
        while (chunk) {
            if (*p == 0) {
                *out_len = cur - s;
                return 1;
            }
            p++;
            cur++;
            chunk--;
            left--;
        }
    }
    return 0;
}

static int hle_strlcpy(HvCpu *cpu, uint64_t dst, uint64_t src, uint64_t size, uint64_t max_bytes) {
    uint64_t slen = 0;
    if (!scan_strlen_raw(cpu, src, max_bytes, &slen)) return 1;
    if (!size) {
        cpu->x[0] = slen;
        return 0;
    }
    uint64_t copy_n = slen < size - 1 ? slen : size - 1;
    if (copy_n) {
        uint8_t *sp[MAX_PAGES];
        uint32_t ns = 0;
        if (!resolve_range(cpu, src, copy_n, 0, sp, &ns)) return 1;
        uint8_t *dp[MAX_PAGES];
        uint32_t nd = 0;
        uint64_t dst_len = copy_n + 1;
        if (dst_len < copy_n) return 1;
        if (!resolve_range(cpu, dst, dst_len, 1, dp, &nd)) return 1;
        uint64_t soff = src & PAGE_MASK, doff = dst & PAGE_MASK, rem = copy_n;
        uint32_t si = 0, di = 0;
        while (rem) {
            uint64_t sc = PAGE_SIZE - soff, dc = PAGE_SIZE - doff;
            uint64_t chunk = rem;
            if (chunk > sc) chunk = sc;
            if (chunk > dc) chunk = dc;
            copy_fwd(dp[di] + doff, sp[si] + soff, chunk);
            rem -= chunk;
            soff += chunk;
            doff += chunk;
            if (soff == PAGE_SIZE) soff = 0, si++;
            if (doff == PAGE_SIZE) {
                doff = 0;
                di++;
                if (!rem && di < nd) dp[di][0] = 0;
            }
        }
        if (di < nd) dp[di][doff] = 0;
    } else {
        uint8_t *dp[1];
        uint32_t f = 0;
        if (!resolve_range(cpu, dst, 1, 1, dp, &f)) return 1;
        dp[0][dst & PAGE_MASK] = 0;
    }
    cpu->x[0] = slen;
    return 0;
}

int hv_hle_fast(HvCpu *cpu, uint32_t id) {
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa || m->log >= 3 || cpu->el != 0 || (cpu->sctlr_el1 & (3u << 24)))
        goto bail;
    uint64_t max_bytes = hv_hle_max_bytes();
    int r = 1;
    switch (id) {
    case HV_HLE_MEMMOVE:
        if (cpu->x[2] <= max_bytes) r = hle_memmove(cpu, cpu->x[0], cpu->x[1], cpu->x[2]);
        break;
    case HV_HLE_BZERO:
        if (cpu->x[1] <= max_bytes) r = hle_fill(cpu, cpu->x[0], 0, cpu->x[1]);
        break;
    case HV_HLE_MEMSET:
        if (cpu->x[2] <= max_bytes) r = hle_fill(cpu, cpu->x[0], (uint8_t)cpu->x[1], cpu->x[2]);
        break;
    case HV_HLE_MEMCMP:
        if (cpu->x[2] <= max_bytes) r = hle_memcmp(cpu, cpu->x[0], cpu->x[1], cpu->x[2]);
        break;
    case HV_HLE_STRLEN:
        r = hle_strlen_n(cpu, cpu->x[0], 0, max_bytes, 0);
        break;
    case HV_HLE_STRCMP:
        r = hle_strcmp_n(cpu, cpu->x[0], cpu->x[1], 0, max_bytes, 0);
        break;
    case HV_HLE_STRNCMP:
        r = hle_strcmp_n(cpu, cpu->x[0], cpu->x[1], cpu->x[2], max_bytes, 1);
        break;
    case HV_HLE_STRNLEN:
        r = hle_strlen_n(cpu, cpu->x[0], cpu->x[1], max_bytes, 1);
        break;
    case HV_HLE_MEMCHR:
        r = hle_memchr(cpu, cpu->x[0], (uint8_t)cpu->x[1], cpu->x[2], max_bytes);
        break;
    case HV_HLE_MEMSET_PAT4:
        r = hle_memset_pattern(cpu, cpu->x[0], cpu->x[1], cpu->x[2], 4, max_bytes);
        break;
    case HV_HLE_MEMSET_PAT8:
        r = hle_memset_pattern(cpu, cpu->x[0], cpu->x[1], cpu->x[2], 8, max_bytes);
        break;
    case HV_HLE_MEMSET_PAT16:
        r = hle_memset_pattern(cpu, cpu->x[0], cpu->x[1], cpu->x[2], 16, max_bytes);
        break;
    case HV_HLE_STRLCPY:
        r = hle_strlcpy(cpu, cpu->x[0], cpu->x[1], cpu->x[2], max_bytes);
        break;
    case HV_HLE_BCOPY:
        if (cpu->x[2] <= max_bytes) {
            r = hle_memmove(cpu, cpu->x[1], cpu->x[0], cpu->x[2]);
            if (r == 0) cpu->x[0] = cpu->x[1]; /* bcopy tail-calls memmove, which returns dst in x0 */
        }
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
