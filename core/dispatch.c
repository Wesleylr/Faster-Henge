#include "dispatch.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "exception.h"
#include "hle.h"
#include "memop.h"
#include "mmu.h"
#include "sysreg.h"
#include "translate.h"

/* Was this code translated before? (hashed, approximate). Cleared on a full flush so the diagnostic
   counts retranslations in the current cache window rather than saturating. */
static uint64_t seen_va[1 << 18], seen_vapa[1 << 18];
static void reset_retrans(void) { memset(seen_va, 0, sizeof seen_va); memset(seen_vapa, 0, sizeof seen_vapa); }

_Static_assert(HV_EXIT_GROUP_SLOW == 10, "enter.S HV_EXIT_GROUP_SLOW");

static size_t meta_advise_range(void *base, size_t alloc_bytes, size_t lo_bytes, size_t hi_bytes, int advice) {
    if (!base || !alloc_bytes || lo_bytes >= hi_bytes) return 0;
    static uintptr_t pg = 0;
    if (!pg) pg = (uintptr_t)getpagesize();
    if (hi_bytes > alloc_bytes) hi_bytes = alloc_bytes;
    uintptr_t addr = (uintptr_t)base;
    uintptr_t alloc_end = (addr + alloc_bytes) & ~(pg - 1);
    uintptr_t start, end;
    if (advice == MADV_FREE_REUSABLE) {
        start = (addr + lo_bytes + pg - 1) & ~(pg - 1);
        /* Round end DOWN so a ring part's trailing partial page never discards live part p+1 metadata. */
        end = (addr + hi_bytes) & ~(pg - 1);
    } else {
        start = (addr + lo_bytes) & ~(pg - 1);
        uintptr_t alloc_start = (addr + pg - 1) & ~(pg - 1);
        if (start < alloc_start) start = alloc_start;
        end = (addr + hi_bytes + pg - 1) & ~(pg - 1);
    }
    if (end > alloc_end) end = alloc_end;
    if (end <= start) return 0;
    madvise((void *)start, end - start, advice);
    return end - start;
}

static size_t meta_advise_slots(HvMachine *m, uint32_t lo_slots, uint32_t hi_slots, int advice) {
    if (lo_slots >= hi_slots) return 0;
    size_t max_s = m->max_slots;
    size_t me = hv_jit_metadata_entry_bytes(m);
    size_t tot = 0;
    tot += meta_advise_range(m->slots, max_s * sizeof *m->slots, (size_t)lo_slots * sizeof *m->slots, (size_t)hi_slots * sizeof *m->slots, advice);
    tot += meta_advise_range(m->slot_info, max_s * sizeof *m->slot_info, (size_t)lo_slots * sizeof *m->slot_info, (size_t)hi_slots * sizeof *m->slot_info, advice);
    tot += meta_advise_range(m->slot_site.entries, max_s * me, (size_t)lo_slots * me, (size_t)hi_slots * me, advice);
    tot += meta_advise_range(m->slot_stub.entries, max_s * me, (size_t)lo_slots * me, (size_t)hi_slots * me, advice);
    tot += meta_advise_range(m->slot_cond.entries, max_s * me, (size_t)lo_slots * me, (size_t)hi_slots * me, advice);
    return tot;
}

void hv_jit_meta_reuse_blocks_gen(HvMachine *m, uint32_t need, int tenured) {
    if (!m->jit_gen_on || tenured) {
        if (need <= m->blocks_reuse_hi) return;
        uint32_t limit = m->young_block_base;
        uint32_t hi = (need + 65535u) & ~65535u;
        if (hi > limit) hi = limit;
        meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                          (size_t)m->blocks_reuse_hi * sizeof(HvBlock),
                          (size_t)hi * sizeof(HvBlock), MADV_FREE_REUSE);
        m->blocks_reuse_hi = hi;
        return;
    }
    if (need <= m->young_blocks_reuse_hi) return;
    uint32_t hi = m->young_block_base + (((need - m->young_block_base) + 65535u) & ~65535u);
    if (hi > m->max_blocks) hi = m->max_blocks;
    meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                      (size_t)m->young_blocks_reuse_hi * sizeof(HvBlock),
                      (size_t)hi * sizeof(HvBlock), MADV_FREE_REUSE);
    m->young_blocks_reuse_hi = hi;
}

void hv_jit_meta_reuse_blocks(HvMachine *m, uint32_t need) {
    hv_jit_meta_reuse_blocks_gen(m, need, 1);
}

void hv_jit_meta_reuse_slots_gen(HvMachine *m, uint32_t need, int tenured) {
    int use_tenured = (!m->jit_gen_on || tenured);
    uint32_t *hi_ptr = use_tenured ? &m->slots_reuse_hi : &m->young_slots_reuse_hi;
    if (__atomic_load_n(hi_ptr, __ATOMIC_ACQUIRE) >= need) return;
    uint32_t expected = 0;
    while (!__atomic_compare_exchange_n(&m->slots_reuse_lock, &expected, 1u, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        expected = 0;
        sched_yield();
    }
    uint32_t cur = __atomic_load_n(hi_ptr, __ATOMIC_RELAXED);
    if (need > cur) {
        uint32_t base = use_tenured ? 0u : m->young_slot_base;
        uint32_t limit = use_tenured ? m->young_slot_base : m->max_slots;
        uint32_t hi = base + (((need - base) + 65535u) & ~65535u);
        if (hi > limit) hi = limit;
        meta_advise_slots(m, cur, hi, MADV_FREE_REUSE);
        __atomic_store_n(hi_ptr, hi, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&m->slots_reuse_lock, 0u, __ATOMIC_RELEASE);
}

void hv_jit_meta_reuse_slots(HvMachine *m, uint32_t need) {
    hv_jit_meta_reuse_slots_gen(m, need, 1);
}

void hv_jit_meta_reuse_blocks_ring(HvMachine *m, uint32_t part, uint32_t need_rel) {
    HvRingPart *rp = &m->ring.parts[part];
    if (need_rel <= rp->reuse_blk_hi) return;
    uint32_t limit = m->ring.blk_stride;
    uint32_t hi = (need_rel + 4095u) & ~4095u;
    if (hi > limit) hi = limit;
    size_t base = (size_t)part * m->ring.blk_stride;
    meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                      (base + rp->reuse_blk_hi) * sizeof(HvBlock),
                      (base + hi) * sizeof(HvBlock), MADV_FREE_REUSE);
    rp->reuse_blk_hi = hi;
}

void hv_jit_meta_reuse_slots_ring(HvMachine *m, uint32_t part, uint32_t need_rel) {
    HvRingPart *rp = &m->ring.parts[part];
    if (__atomic_load_n(&rp->reuse_slot_hi, __ATOMIC_ACQUIRE) >= need_rel) return;
    uint32_t expected = 0;
    while (!__atomic_compare_exchange_n(&m->slots_reuse_lock, &expected, 1u, 0, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        expected = 0;
        sched_yield();
    }
    uint32_t cur = __atomic_load_n(&rp->reuse_slot_hi, __ATOMIC_RELAXED);
    if (need_rel > cur) {
        uint32_t limit = m->ring.slot_stride;
        uint32_t hi = (need_rel + 8191u) & ~8191u;
        if (hi > limit) hi = limit;
        uint32_t sbase = part * m->ring.slot_stride;
        meta_advise_slots(m, sbase + cur, sbase + hi, MADV_FREE_REUSE);
        __atomic_store_n(&rp->reuse_slot_hi, hi, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&m->slots_reuse_lock, 0u, __ATOMIC_RELEASE);
}

static int ring_open_free_locked(HvMachine *m, uint32_t gi, uint8_t *part_out, uint64_t *part_gen_out) {
    for (uint32_t p = 0; p < m->ring.nparts; p++) {
        HvRingPart *rp = &m->ring.parts[p];
        if (rp->state != HV_RING_FREE) continue;
        rp->state = HV_RING_OPEN;
        rp->gen_kind = (uint8_t)gi;
        __atomic_store_n(&rp->used, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&rp->nblocks, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&rp->nslots, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&rp->dead_blocks, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&rp->entries, 0ull, __ATOMIC_RELAXED);
        rp->open_seq = ++m->ring.ring_seq;
        rp->full_seq = 0;
        uint64_t g = __atomic_add_fetch(&rp->part_gen, 1ull, __ATOMIC_SEQ_CST);
        __atomic_store_n(&m->ring.open_part[gi], (uint8_t)p, __ATOMIC_RELEASE);
        if (part_out) *part_out = (uint8_t)p;
        if (part_gen_out) *part_gen_out = g;
        return 0;
    }
    return -1;
}

int hv_ring_open_part(HvMachine *m, uint32_t gi, uint8_t *part_out, uint64_t *part_gen_out) {
    uint8_t p = __atomic_load_n(&m->ring.open_part[gi], __ATOMIC_ACQUIRE);
    if (p < m->ring.nparts) {
        HvRingPart *rp = &m->ring.parts[p];
        if (__atomic_load_n(&rp->state, __ATOMIC_ACQUIRE) == HV_RING_OPEN &&
            __atomic_load_n(&rp->nblocks, __ATOMIC_RELAXED) < m->ring.blk_stride &&
            __atomic_load_n(&rp->used, __ATOMIC_RELAXED) < m->ring.part_words) {
            if (part_out) *part_out = p;
            if (part_gen_out) *part_gen_out = __atomic_load_n(&rp->part_gen, __ATOMIC_ACQUIRE);
            return 0;
        }
    }
    pthread_mutex_lock(&m->tr_mu);
    p = m->ring.open_part[gi];
    if (p < m->ring.nparts) {
        HvRingPart *rp = &m->ring.parts[p];
        if (rp->state == HV_RING_OPEN && rp->nblocks < m->ring.blk_stride && rp->used < m->ring.part_words) {
            *part_out = p;
            *part_gen_out = rp->part_gen;
            pthread_mutex_unlock(&m->tr_mu);
            return 0;
        }
        if (rp->state == HV_RING_OPEN) {
            rp->state = HV_RING_FULL;
            rp->full_seq = ++m->ring.ring_seq;
        }
        m->ring.open_part[gi] = 0xff;
    }
    int rc = ring_open_free_locked(m, gi, part_out, part_gen_out);
    pthread_mutex_unlock(&m->tr_mu);
    return rc;
}

static int ring_seal_and_open(HvMachine *m, uint32_t gi, uint8_t full_part, uint64_t full_pgen) {
    pthread_mutex_lock(&m->tr_mu);
    if (full_part < m->ring.nparts) {
        HvRingPart *rp = &m->ring.parts[full_part];
        if (rp->state == HV_RING_OPEN && rp->part_gen == full_pgen) {
            rp->state = HV_RING_FULL;
            rp->full_seq = ++m->ring.ring_seq;
            if (m->ring.open_part[gi] == full_part) m->ring.open_part[gi] = 0xff;
        }
    }
    int rc = 0;
    uint8_t cur = m->ring.open_part[gi];
    if (cur >= m->ring.nparts || m->ring.parts[cur].state != HV_RING_OPEN)
        rc = ring_open_free_locked(m, gi, NULL, NULL);
    pthread_mutex_unlock(&m->tr_mu);
    return rc;
}

uint32_t *hv_ring_reserve_part_chunk(HvMachine *m, uint8_t part, uint64_t part_gen, size_t words) {
    if (part >= m->ring.nparts) return NULL;
    HvRingPart *rp = &m->ring.parts[part];
    if (__atomic_load_n(&rp->part_gen, __ATOMIC_ACQUIRE) != part_gen) return NULL;
    words = (words + 1) & ~(size_t)1;
    uint32_t at = __atomic_load_n(&rp->used, __ATOMIC_RELAXED);
    for (;;) {
        if ((size_t)at + words > m->ring.part_words) return NULL;
        if (__atomic_compare_exchange_n(&rp->used, &at, at + (uint32_t)words, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return m->jit.base + (size_t)part * m->ring.part_words + at;
    }
}

uint32_t hv_ring_pick_victim(HvMachine *m, uint32_t avoid_gi) {
    uint32_t nparts = m->ring.nparts;
    uint32_t young_full = 0, ten_full = 0;
    uint32_t best_hole = nparts, best_age = nparts, best_young = nparts, best_lru = nparts, best_any = nparts;
    double best_hole_ratio = 0.0;
    uint32_t best_age_seq = UINT32_MAX, best_young_seq = UINT32_MAX, best_any_seq = UINT32_MAX;
    uint64_t best_lru_ent = UINT64_MAX;
    uint32_t best_lru_seq = UINT32_MAX;
    for (uint32_t p = 0; p < nparts; p++) {
        HvRingPart *rp = &m->ring.parts[p];
        if (rp->state != HV_RING_FULL) continue;
        if (rp->gen_kind == HV_RING_YOUNG) young_full++;
        else ten_full++;
        if (rp->open_seq < best_any_seq) { best_any_seq = rp->open_seq; best_any = p; }
        /* 1. IC IVAU hole parts (>= 75% dead, at least 64 blocks). */
        if (rp->nblocks >= HV_RING_HOLE_BLOCKS && rp->dead_blocks * 4u >= rp->nblocks * HV_RING_HOLE_QUARTERS) {
            double ratio = (double)rp->dead_blocks / (double)rp->nblocks;
            if (ratio > best_hole_ratio || (ratio == best_hole_ratio && (best_hole >= nparts || rp->open_seq < m->ring.parts[best_hole].open_seq))) {
                best_hole_ratio = ratio;
                best_hole = p;
            }
        }
        /* 2. Aged tenured parts. */
        if (rp->gen_kind == HV_RING_TENURED && (uint32_t)(m->ring.ring_seq - rp->open_seq) >= HV_RING_AGE_TURNS * nparts) {
            if (rp->open_seq < best_age_seq) { best_age_seq = rp->open_seq; best_age = p; }
        }
        /* 3. Oldest young part (FIFO). */
        if (rp->gen_kind == HV_RING_YOUNG && rp->open_seq < best_young_seq) {
            best_young_seq = rp->open_seq;
            best_young = p;
        }
        /* 4. Least-entered tenured part. */
        if (rp->gen_kind == HV_RING_TENURED &&
            (rp->entries < best_lru_ent || (rp->entries == best_lru_ent && rp->open_seq < best_lru_seq))) {
            best_lru_ent = rp->entries;
            best_lru_seq = rp->open_seq;
            best_lru = p;
        }
    }
    if (best_hole < nparts) { m->stats.ring_evict_hole++; return best_hole; }
    if (best_age < nparts) { m->stats.ring_evict_age++; return best_age; }
    if (best_young < nparts && (young_full > m->ring.young_parts || ten_full == 0)) {
        m->stats.ring_evict_young++;
        return best_young;
    }
    if (best_lru < nparts) {
        m->stats.ring_evict_lru++;
        for (uint32_t p = 0; p < nparts; p++)
            if (m->ring.parts[p].gen_kind == HV_RING_TENURED)
                m->ring.parts[p].entries >>= 1;
        return best_lru;
    }
    if (best_any < nparts) { m->stats.ring_evict_young++; return best_any; }
    /* Extreme fallback (tiny ring with no FULL parts): pick an OPEN part not matching avoid_gi. */
    for (uint32_t p = 0; p < nparts; p++)
        if (m->ring.parts[p].state == HV_RING_OPEN && m->ring.parts[p].gen_kind != avoid_gi) return p;
    return 0;
}

static uint32_t last_ring_evict_part;
static uint8_t last_ring_evict_kind;
static uint32_t last_ring_evict_blocks, last_ring_evict_dead;
static double last_ring_evict_mb;
static double last_ring_ms[4]; /* blk, ref, xs, madv */

static void ring_unchain_incoming_slot(HvMachine *m, uint32_t p, uint32_t s,
                                       uint64_t lo_addr, uint64_t hi_addr,
                                       uint32_t **flush_sites, size_t *nflush) {
    uint32_t sp = hv_ring_part_of_slot(m, s);
    if (sp >= m->ring.nparts || sp == p) return;
    HvRingPart *srp = &m->ring.parts[sp];
    if (srp->state == HV_RING_FREE) return;
    uint32_t sbase = sp * m->ring.slot_stride;
    if (s - sbase >= srp->nslots) return;
    uint64_t tgt = m->slots[s];
    if (tgt < lo_addr || tgt >= hi_addr) return;
    __atomic_store_n(&m->slots[s], 0, __ATOMIC_RELEASE);
    if (hv_slot_is_xpage(m, s)) {
        HvXSlot *xs = hv_xslot_find_locked(m, s, NULL);
        if (xs && xs->xpa > 1ull) {
            uint64_t page_pa = xs->xpa & ~1ull;
            HvRam *xr = hv_ram_lookup(m, page_pa);
            if (xr) {
                uint64_t pg = (page_pa - xr->pa) >> HV_TLB_PAGE_BITS;
                int young = hv_xslot_is_young(m, s) && xr->young_xhead != NULL;
                hv_xslot_xlist_unlink(m, young,
                                      young ? &xr->young_xhead[pg] : &xr->xhead[pg],
                                      young ? &m->nyoung_xchained : &m->nxchained,
                                      xs);
            }
            xs->xpa = 0;
        }
    }
    uint32_t *s_lo = m->jit.base + (size_t)sp * m->ring.part_words;
    uint32_t *s_hi = s_lo + m->ring.part_words;
    uint32_t *site = hv_jit_metadata_get(m, &m->slot_site, s);
    uint32_t *stub = hv_jit_metadata_get(m, &m->slot_stub, s);
    if (site && stub && site >= s_lo && site < s_hi && stub >= s_lo && stub < s_hi) {
        uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff);
        hv_jit_write(&m->jit, site, &insn, 4);
        flush_sites[(*nflush)++] = site;
        if (*nflush == 64) {
            hv_jit_finish_sites(&m->jit, flush_sites, *nflush);
            *nflush = 0;
        }
    }
    uint32_t *cond = hv_jit_metadata_get(m, &m->slot_cond, s);
    if (cond && stub && cond >= s_lo && cond < s_hi && stub >= s_lo && stub < s_hi) {
        uint32_t insn = *cond;
        if (hv_branch_retarget(&insn, stub - cond)) {
            hv_jit_write(&m->jit, cond, &insn, 4);
            flush_sites[(*nflush)++] = cond;
            if (*nflush == 64) {
                hv_jit_finish_sites(&m->jit, flush_sites, *nflush);
                *nflush = 0;
            }
        }
    }
}

void hv_ring_evict_part(HvMachine *m, uint32_t p) {
    if (!m->jit_ring_on || p >= m->ring.nparts) return;
    uint64_t t0 = mach_absolute_time();
    HvRingPart *rp = &m->ring.parts[p];
    last_ring_evict_part = p;
    last_ring_evict_kind = rp->gen_kind;
    last_ring_evict_blocks = rp->nblocks;
    last_ring_evict_dead = rp->dead_blocks;
    last_ring_evict_mb = (double)rp->used * 4.0 / (1 << 20);
    m->stats.block_flushes++;
    m->stats.ring_evicts++;
    uint32_t seq = ++m->ring.ring_seq;
    (void)seq;
    __atomic_add_fetch(&rp->part_gen, 1ull, __ATOMIC_SEQ_CST);
    reset_retrans();
    for (int i = 0; i < m->ncpus; i++) {
        if (m->cpus[i]) {
            hv_ijc_reset(m->cpus[i], 0);
            hv_ijc_reset(m->cpus[i], 1);
            hv_ret_clear(m->cpus[i]);
            memset(m->percpu[i].jc, 0, sizeof m->percpu[i].jc);
            memset(m->percpu[i].gs_seen, 0, sizeof m->percpu[i].gs_seen);
        }
    }
    uint32_t blk_base = p * m->ring.blk_stride;
    uint32_t slot_base = p * m->ring.slot_stride;
    uint32_t *p_lo = m->jit.base + (size_t)p * m->ring.part_words;
    uint32_t *p_hi = p_lo + m->ring.part_words;
    /* 1. Record churn ghosts & unlink only this part's blocks from m->hash. */
    for (uint32_t i = 0; i < rp->nblocks; i++) {
        HvBlock *b = &m->blocks[blk_base + i];
        const HvRam *bram = hv_block_ram(m, b);
        int live = bram->page_gen[b->pg] == b->gen;
        hv_churn_record(m, b->va, b->pa, b->flags, b->gen & 0xfu, live ? HV_CHURN_RING : HV_CHURN_SMC);
        uint32_t h = hv_block_hash(b->va, b->pa, b->flags);
        HvBlock **pp = &m->hash[h];
        while (*pp) {
            if (*pp == b) { *pp = b->next; break; }
            pp = &(*pp)->next;
        }
    }
    uint64_t t1 = mach_absolute_time();
    /* 2. Unchain incoming slots from other parts using exact in_slots (falling back to in_refs
       scan only if in_slots hit cap or OOM). Cross-page xslots unlink in O(1) via xprev. */
    uint32_t *flush_sites[64];
    size_t nflush = 0;
    uint64_t lo_addr = (uint64_t)(uintptr_t)p_lo;
    uint64_t hi_addr = (uint64_t)(uintptr_t)p_hi;
    if (!rp->in_overflow) {
        for (uint32_t i = 0; i < rp->n_in_slots; i++)
            ring_unchain_incoming_slot(m, p, rp->in_slots[i], lo_addr, hi_addr, flush_sites, &nflush);
    } else {
        uint64_t refs = rp->in_refs;
        for (uint32_t sp = 0; sp < m->ring.nparts; sp++) {
            if (sp == p || !((refs >> sp) & 1ull)) continue;
            HvRingPart *srp = &m->ring.parts[sp];
            if (srp->state == HV_RING_FREE) continue;
            uint32_t sbase = sp * m->ring.slot_stride;
            uint32_t lim = srp->nslots < m->ring.slot_stride ? srp->nslots : m->ring.slot_stride;
            for (uint32_t i = 0; i < lim; i++)
                ring_unchain_incoming_slot(m, p, sbase + i, lo_addr, hi_addr, flush_sites, &nflush);
        }
    }
    if (nflush) hv_jit_finish_sites(&m->jit, flush_sites, nflush);
    free(rp->in_slots);
    rp->in_slots = NULL;
    rp->n_in_slots = rp->in_slots_cap = 0;
    rp->in_overflow = 0;
    rp->in_lock = 0;
    rp->in_refs = 0;
    for (uint32_t q = 0; q < m->ring.nparts; q++)
        m->ring.parts[q].in_refs &= ~(1ull << p);
    uint64_t t2 = mach_absolute_time();
    /* 3. Unlink only this part's outgoing cross-page xslots in O(1) per entry via xprev. */
    if (rp->nxids) {
        for (uint32_t i = 0; i < rp->nxids; i++) {
            uint32_t xid = rp->xids[i];
            HvXSlot *xs = hv_xslot_at(m, xid);
            if (xs->slot == ~0u) continue;
            if (xs->xpa > 1ull) {
                uint64_t page_pa = xs->xpa & ~1ull;
                HvRam *xr = hv_ram_lookup(m, page_pa);
                if (xr) {
                    uint64_t pg = (page_pa - xr->pa) >> HV_TLB_PAGE_BITS;
                    hv_xslot_xlist_unlink(m, 0, &xr->xhead[pg], &m->nxchained, xs);
                }
            }
            if (m->xslot_hash && m->xslot_hash_cap) {
                uint32_t h = (xs->slot * 2654435761u) & (m->xslot_hash_cap - 1u);
                uint32_t *pp = &m->xslot_hash[h];
                while (*pp) {
                    if (*pp == xid + 1u) { *pp = xs->hnext; break; }
                    pp = &hv_xslot_at(m, *pp - 1u)->hnext;
                }
            }
            xs->slot = ~0u;
            xs->xa = 0;
            xs->xpa = 0;
            xs->hnext = m->xslot_free_head;
            m->xslot_free_head = xid + 1u;
        }
    }
    free(rp->xids);
    rp->xids = NULL;
    rp->nxids = rp->xids_cap = 0;
    if (m->slot_xbit) {
        size_t lo = slot_base >> 6;
        size_t hi = (slot_base + m->ring.slot_stride) >> 6;
        if (hi > lo) memset(m->slot_xbit + lo, 0, (hi - lo) * sizeof(uint64_t));
    }
    uint64_t t3 = mach_absolute_time();
    /* 4. Zero evicted slot metadata (prevents stale SLOT_BATCH tails from corrupting live parts
       after this part is reopened before the kernel reclaims MADV_FREE_REUSABLE pages). */
    size_t rec = 0;
    if (rp->nblocks) {
        rec += meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                                 (size_t)blk_base * sizeof(HvBlock),
                                 (size_t)(blk_base + rp->nblocks) * sizeof(HvBlock),
                                 MADV_FREE_REUSABLE);
        rp->reuse_blk_hi = 0;
    }
    if (rp->nslots) {
        uint32_t ns = rp->nslots < m->ring.slot_stride ? rp->nslots : m->ring.slot_stride;
        size_t me = hv_jit_metadata_entry_bytes(m);
        memset(m->slots + slot_base, 0, (size_t)ns * sizeof *m->slots);
        memset((uint8_t *)m->slot_site.entries + (size_t)slot_base * me, 0, (size_t)ns * me);
        memset((uint8_t *)m->slot_stub.entries + (size_t)slot_base * me, 0, (size_t)ns * me);
        memset((uint8_t *)m->slot_cond.entries + (size_t)slot_base * me, 0, (size_t)ns * me);
        rec += meta_advise_slots(m, slot_base, slot_base + ns, MADV_FREE_REUSABLE);
        __atomic_store_n(&rp->reuse_slot_hi, 0u, __ATOMIC_RELEASE);
    }
    if (m->cold_va) {
        uint32_t c0 = p * m->ring.part_chunks;
        uint32_t c1 = c0 + m->ring.part_chunks;
        if (c1 > m->cold_va_nchunks) c1 = m->cold_va_nchunks;
        for (uint32_t i = c0; i < c1; i++) {
            for (uint32_t sl = 0; sl < HV_COLD_VA_SLABS; sl++) {
                if (m->cold_va[i].slabs[sl]) {
                    free(m->cold_va[i].slabs[sl]);
                    m->cold_va[i].slabs[sl] = NULL;
                    rec += (size_t)HV_COLD_VA_SLAB * sizeof(uint64_t);
                }
            }
            m->cold_va[i].count = 0;
            m->cold_va[i].end = NULL;
        }
    }
    for (uint32_t s = 0; s < HV_JIT_MAX_SLABS; s++) {
        if (m->demote_relay_base[s] >= p_lo && m->demote_relay_base[s] < p_hi) {
            m->demote_relay_base[s] = NULL;
            m->demote_relay_used[s] = 0;
        }
    }
    uint64_t t4 = mach_absolute_time();
    last_ring_ms[0] = hv_ticks_to_ms(t1 - t0);
    last_ring_ms[1] = hv_ticks_to_ms(t2 - t1);
    last_ring_ms[2] = hv_ticks_to_ms(t3 - t2);
    last_ring_ms[3] = hv_ticks_to_ms(t4 - t3);
    m->meta_reclaimed_bytes = rec;
    if (m->ring.open_part[rp->gen_kind] == p) m->ring.open_part[rp->gen_kind] = 0xff;
    rp->state = HV_RING_FREE;
    rp->used = 0;
    rp->nblocks = 0;
    rp->nslots = 0;
    rp->dead_blocks = 0;
    rp->entries = 0;
    rp->open_seq = 0;
    rp->full_seq = 0;
}

static void evicted_filter_bits(uint64_t va, uint64_t pa, uint32_t flags, uint32_t *b1, uint32_t *b2) {
    uint64_t h = (va >> 2) * 0xbf58476d1ce4e5b9ull ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ (uint64_t)flags * 0x94d049bb133111ebull;
    const uint32_t mask = (HV_EVICTED_FILTER_BYTES * 8u) - 1u;
    *b1 = (uint32_t)(h >> 41) & mask;
    *b2 = (uint32_t)((h ^ (h >> 23)) >> 17) & mask;
}

static inline void evicted_filter_add(HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    uint32_t b1, b2;
    evicted_filter_bits(va, pa, flags, &b1, &b2);
    m->evicted_filter[b1 >> 3] |= (uint8_t)(1u << (b1 & 7u));
    m->evicted_filter[b2 >> 3] |= (uint8_t)(1u << (b2 & 7u));
}

static inline int evicted_filter_test(const HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    if (!m->evicted_filter) return 0;
    uint32_t b1, b2;
    evicted_filter_bits(va, pa, flags, &b1, &b2);
    return ((m->evicted_filter[b1 >> 3] >> (b1 & 7u)) & 1u) &&
           ((m->evicted_filter[b2 >> 3] >> (b2 & 7u)) & 1u);
}

static void maybe_poison_jit(HvMachine *m) {
    /* HV_JIT_POISON: nothing old is left to run, so a stale pointer faults where it is used. */
    static int poison = -1;
    if (poison < 0) poison = getenv("HV_JIT_POISON") != NULL;
    m->gen_checks = poison;
    if (poison) {
        size_t bytes = (size_t)m->jit.capacity * 4;
        uint32_t *rw = (uint32_t *)((uint8_t *)m->jit.base + m->jit.rw_diff);
        for (size_t i = 0; i < bytes / 4; i++) rw[i] = 0;
        hv_jit_finish(&m->jit, m->jit.base, m->jit.capacity);
    }
}

#define HV_TENURED_FULL_MINOR_LIMIT 3u
#define HV_TENURED_FULL_WINDOW_MS   5000.0

void hv_flush_nursery(HvMachine *m) {
    if (!m->jit_gen_on) {
        hv_flush_blocks(m);
        return;
    }
    if (hv_tenured_is_full(m)) {
        uint64_t now = mach_absolute_time();
        if (m->last_minor_ticks && hv_ticks_to_ms(now - m->last_minor_ticks) < HV_TENURED_FULL_WINDOW_MS)
            m->tenured_full_minors++;
        else
            m->tenured_full_minors = 1;
        m->last_minor_ticks = now;
        if (m->tenured_full_minors >= HV_TENURED_FULL_MINOR_LIMIT) {
            hv_flush_blocks(m);
            return;
        }
    } else {
        m->tenured_full_minors = 0;
        m->last_minor_ticks = 0;
    }
    uint64_t t0 = mach_absolute_time();
    uint32_t prev_young_blocks = m->young_nblocks;
    uint32_t prev_young_slots = m->young_nslots > m->young_slot_base ? m->young_nslots - m->young_slot_base : 0;
    m->stats.block_flushes++;
    m->stats.minor_flushes++;
    m->stats.minor_dropped_blocks += prev_young_blocks;
    __atomic_add_fetch(&m->nursery_gen, 1, __ATOMIC_SEQ_CST);
    reset_retrans();
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) {
            hv_tlb_flush(m->cpus[i]); /* drops stale write traps and resets ijc */
            hv_ret_clear(m->cpus[i]);
            memset(m->percpu[i].jc, 0, sizeof m->percpu[i].jc);
            memset(m->percpu[i].gs_seen, 0, sizeof m->percpu[i].gs_seen);
        }
    uint64_t t1 = mach_absolute_time();
    /* Record still-valid evicted young blocks in the 1 MB Bloom filter so blocks
       needed again in the next cycle promote straight to tenured (stambha idea). */
    if (m->evicted_filter) {
        memset(m->evicted_filter, 0, HV_EVICTED_FILTER_BYTES);
        for (uint32_t i = 0; i < prev_young_blocks; i++) {
            const HvBlock *b = &m->blocks[m->young_block_base + i];
            const HvRam *bram = hv_block_ram(m, b);
            if (bram->page_gen[b->pg] == b->gen)
                evicted_filter_add(m, b->va, b->pa, b->flags);
        }
    }
    uint64_t t2 = mach_absolute_time();
    /* Drop all young blocks and young cross-page exits in O(young) without touching tenured chains. */
    memset(m->young_hash, 0, sizeof m->young_hash);
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (r->young_xhead) memset(r->young_xhead, 0, r->npages * sizeof *r->young_xhead);
    }
    if (m->young_xslot_hash && m->young_xslot_hash_cap)
        memset(m->young_xslot_hash, 0, (size_t)m->young_xslot_hash_cap * sizeof(uint32_t));
    size_t rec = 0;
    {
        uint32_t nchunks = (m->nyoung_xslots + HV_XSLOT_CHUNK - 1u) >> HV_XSLOT_CHUNK_SHIFT;
        if (nchunks > HV_XSLOT_MAX_CHUNKS) nchunks = HV_XSLOT_MAX_CHUNKS;
        for (uint32_t c = 0; c < nchunks; c++) {
            if (m->young_xslot_chunks[c]) {
                free(m->young_xslot_chunks[c]);
                m->young_xslot_chunks[c] = NULL;
                rec += (size_t)HV_XSLOT_CHUNK * sizeof(HvXSlot);
            }
        }
        m->nyoung_xslots = 0;
        m->nyoung_xchained = 0;
    }
    if (m->slot_xbit && m->max_slots) {
        size_t lo = m->young_slot_base >> 6; /* young_slot_base is a multiple of 64 */
        size_t hi = ((size_t)m->max_slots + 63u) >> 6;
        if (hi > lo) memset(m->slot_xbit + lo, 0, (hi - lo) * sizeof(uint64_t));
    }
    uint64_t t3 = mach_absolute_time();
    if (prev_young_blocks) {
        rec += meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                                 (size_t)m->young_block_base * sizeof(HvBlock),
                                 (size_t)(m->young_block_base + prev_young_blocks) * sizeof(HvBlock),
                                 MADV_FREE_REUSABLE);
        m->young_blocks_reuse_hi = m->young_block_base;
    }
    if (prev_young_slots) {
        rec += meta_advise_slots(m, m->young_slot_base, m->young_slot_base + prev_young_slots, MADV_FREE_REUSABLE);
        __atomic_store_n(&m->young_slots_reuse_hi, m->young_slot_base, __ATOMIC_RELEASE);
    }
    if (m->cold_va) {
        uint32_t n0 = (uint32_t)(m->jit.nursery_base / HV_JIT_CHUNK_WORDS);
        for (uint32_t i = n0; i < m->cold_va_nchunks; i++) {
            for (uint32_t sl = 0; sl < HV_COLD_VA_SLABS; sl++) {
                if (m->cold_va[i].slabs[sl]) {
                    free(m->cold_va[i].slabs[sl]);
                    m->cold_va[i].slabs[sl] = NULL;
                    rec += (size_t)HV_COLD_VA_SLAB * sizeof(uint64_t);
                }
            }
            m->cold_va[i].count = 0;
            m->cold_va[i].end = NULL;
        }
    }
    uint64_t t4 = mach_absolute_time();
    m->meta_reclaimed_bytes = rec;
    m->young_nblocks = 0;
    m->young_nslots = m->young_slot_base;
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (r->tenured_code_pages) memcpy(r->code_pages, r->tenured_code_pages, r->npages);
        if (r->tenured_smc_mask && r->smc_mask) memcpy(r->smc_mask, r->tenured_smc_mask, r->npages * sizeof *r->smc_mask);
    }
    uint32_t *nursery_ptr = m->jit.base + m->jit.nursery_base;
    for (uint32_t s = 0; s < HV_JIT_MAX_SLABS; s++) {
        if (m->demote_relay_base[s] && m->demote_relay_base[s] >= nursery_ptr) {
            m->demote_relay_base[s] = NULL;
            m->demote_relay_used[s] = 0;
        }
    }
    hv_jit_reset_nursery(&m->jit);
    if (m->gen_checks) {
        size_t bytes = m->jit.nursery_cap * 4;
        uint32_t *rw = (uint32_t *)((uint8_t *)nursery_ptr + m->jit.rw_diff);
        for (size_t i = 0; i < bytes / 4; i++) rw[i] = 0;
        hv_jit_finish(&m->jit, nursery_ptr, m->jit.nursery_cap);
    }
    uint64_t t5 = mach_absolute_time();
    m->minor_us[0] = (uint32_t)(hv_ticks_to_ms(t1 - t0) * 1000.0);
    m->minor_us[1] = (uint32_t)(hv_ticks_to_ms(t2 - t1) * 1000.0);
    m->minor_us[2] = (uint32_t)(hv_ticks_to_ms(t3 - t2) * 1000.0);
    m->minor_us[3] = (uint32_t)(hv_ticks_to_ms(t4 - t3) * 1000.0);
    m->minor_us[4] = (uint32_t)(hv_ticks_to_ms(t5 - t4) * 1000.0);
}

void hv_flush_blocks(HvMachine *m) {
    /* Every other CPU is parked (stop_the_world): the one moment the TLB layout can change. */
    if ((hv_knob[HV_K_TLBT] != 0) != hv_tlb_tmajor) {
        hv_tlb_tmajor = hv_knob[HV_K_TLBT] != 0;
        for (int i = 0; i < m->ncpus; i++)
            if (m->cpus[i]) {
                m->cpus[i]->nkernel_fills = HV_KERNEL_FILLS + 1; /* the logs hold slots of the old layout: clear it all */
                hv_tlb_flush(m->cpus[i]);
            }
    }
    if (m->main_ram && m->main_ram->code_hash) hv_code_check_all(m);
    m->stats.block_flushes++;
    if (m->jit_gen_on) m->stats.major_flushes++;
    __atomic_add_fetch(&m->jit_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&m->nursery_gen, 1, __ATOMIC_SEQ_CST);
    reset_retrans();
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) {
            hv_tlb_flush(m->cpus[i]); /* drop write_tag=INVALID left over from cleared code_pages (also resets ijc) */
            hv_ret_clear(m->cpus[i]); /* they point at code that is going */
            memset(m->percpu[i].jc, 0, sizeof m->percpu[i].jc);
            memset(m->percpu[i].gs_seen, 0, sizeof m->percpu[i].gs_seen);
        }
    memset(m->hash, 0, sizeof m->hash);
    if (m->jit_gen_on) memset(m->young_hash, 0, sizeof m->young_hash);
    if (m->churn) memset(m->churn, 0, HV_CHURN_SIZE * sizeof *m->churn);
    m->tenured_full_minors = 0;
    m->last_minor_ticks = 0;
    if (m->jit_ring_on) {
        m->ring.open_part[0] = 0xff;
        m->ring.open_part[1] = 0xff;
        m->xslot_free_head = 0;
        for (uint32_t p = 0; p < m->ring.nparts; p++) {
            HvRingPart *rp = &m->ring.parts[p];
            rp->state = HV_RING_FREE;
            rp->used = 0;
            rp->nblocks = 0;
            rp->nslots = 0;
            rp->dead_blocks = 0;
            rp->entries = 0;
            rp->in_refs = 0;
            rp->in_lock = 0;
            rp->in_overflow = 0;
            free(rp->in_slots);
            rp->in_slots = NULL;
            rp->n_in_slots = rp->in_slots_cap = 0;
            rp->open_seq = 0;
            rp->full_seq = 0;
            rp->reuse_blk_hi = 0;
            rp->reuse_slot_hi = 0;
            __atomic_add_fetch(&rp->part_gen, 1ull, __ATOMIC_SEQ_CST);
            free(rp->xids);
            rp->xids = NULL;
            rp->nxids = rp->xids_cap = 0;
        }
    }
    if (m->evicted_filter) memset(m->evicted_filter, 0, HV_EVICTED_FILTER_BYTES);
    memset(m->nogroup_va, 0, sizeof m->nogroup_va);
    memset(m->demote_relay_base, 0, sizeof m->demote_relay_base);
    memset(m->demote_relay_used, 0, sizeof m->demote_relay_used);
    uint32_t prev_blocks = m->nblocks > 0 ? (uint32_t)m->nblocks : 0;
    uint32_t prev_young_blocks = m->young_nblocks;
    uint32_t prev_slots = m->nslots;
    uint32_t prev_young_slots = m->young_nslots > m->young_slot_base ? m->young_nslots - m->young_slot_base : 0;
    m->nblocks = 0;
    m->young_nblocks = 0;
    m->nslots = 0;
    m->young_nslots = m->young_slot_base;
    m->nxchained = 0;
    m->nyoung_xchained = 0;
    {
        size_t rec = 0;
        if (prev_blocks) {
            rec += meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock), 0,
                                     (size_t)prev_blocks * sizeof(HvBlock), MADV_FREE_REUSABLE);
            m->blocks_reuse_hi = 0;
        }
        if (prev_young_blocks) {
            rec += meta_advise_range(m->blocks, (size_t)m->max_blocks * sizeof(HvBlock),
                                     (size_t)m->young_block_base * sizeof(HvBlock),
                                     (size_t)(m->young_block_base + prev_young_blocks) * sizeof(HvBlock),
                                     MADV_FREE_REUSABLE);
            m->young_blocks_reuse_hi = m->young_block_base;
        }
        if (prev_slots) {
            rec += meta_advise_slots(m, 0, prev_slots, MADV_FREE_REUSABLE);
            __atomic_store_n(&m->slots_reuse_hi, 0u, __ATOMIC_RELEASE);
        }
        if (prev_young_slots) {
            rec += meta_advise_slots(m, m->young_slot_base, m->young_slot_base + prev_young_slots, MADV_FREE_REUSABLE);
            __atomic_store_n(&m->young_slots_reuse_hi, m->young_slot_base, __ATOMIC_RELEASE);
        }
        m->meta_reclaimed_bytes = rec;
    }
    if (m->slot_xbit && m->max_slots) {
        size_t xbit_words = ((size_t)m->max_slots + 63u) >> 6;
        memset(m->slot_xbit, 0, xbit_words * sizeof(uint64_t));
    }
    if (m->xslot_hash && m->xslot_hash_cap)
        memset(m->xslot_hash, 0, (size_t)m->xslot_hash_cap * sizeof(uint32_t));
    if (m->young_xslot_hash && m->young_xslot_hash_cap)
        memset(m->young_xslot_hash, 0, (size_t)m->young_xslot_hash_cap * sizeof(uint32_t));
    {
        size_t xslot_freed = 0;
        uint32_t nchunks = (m->nxslots + HV_XSLOT_CHUNK - 1u) >> HV_XSLOT_CHUNK_SHIFT;
        if (nchunks > HV_XSLOT_MAX_CHUNKS) nchunks = HV_XSLOT_MAX_CHUNKS;
        for (uint32_t c = 0; c < HV_XSLOT_MAX_CHUNKS; c++) {
            if (m->xslot_chunks[c]) {
                free(m->xslot_chunks[c]);
                m->xslot_chunks[c] = NULL;
                xslot_freed += (size_t)HV_XSLOT_CHUNK * sizeof(HvXSlot);
            }
            if (m->young_xslot_chunks[c]) {
                free(m->young_xslot_chunks[c]);
                m->young_xslot_chunks[c] = NULL;
                xslot_freed += (size_t)HV_XSLOT_CHUNK * sizeof(HvXSlot);
            }
        }
        (void)nchunks;
        m->nxslots = 0;
        m->nyoung_xslots = 0;
        m->meta_reclaimed_bytes += xslot_freed;
    }
    if (m->cold_va) {
        size_t cold_freed = 0;
        for (uint32_t i = 0; i < m->cold_va_nchunks; i++) {
            for (uint32_t sl = 0; sl < HV_COLD_VA_SLABS; sl++) {
                if (m->cold_va[i].slabs[sl]) {
                    free(m->cold_va[i].slabs[sl]);
                    m->cold_va[i].slabs[sl] = NULL;
                    cold_freed += (size_t)HV_COLD_VA_SLAB * sizeof(uint64_t);
                }
            }
            m->cold_va[i].count = 0;
            m->cold_va[i].end = NULL;
        }
        m->meta_reclaimed_bytes += cold_freed;
    }
    for (int i = 0; i < m->nram; i++) {
        memset(m->ram[i].xhead, 0, m->ram[i].npages * sizeof *m->ram[i].xhead); /* slots restart from 0 */
        if (m->ram[i].young_xhead)
            memset(m->ram[i].young_xhead, 0, m->ram[i].npages * sizeof *m->ram[i].young_xhead);
        if (m->ram[i].smc_mask) memset(m->ram[i].smc_mask, 0, m->ram[i].npages * sizeof *m->ram[i].smc_mask); /* no blocks left to depend on them */
        if (m->ram[i].tenured_smc_mask) memset(m->ram[i].tenured_smc_mask, 0, m->ram[i].npages * sizeof *m->ram[i].tenured_smc_mask);
        if (m->ram[i].code_pages) memset(m->ram[i].code_pages, 0, m->ram[i].npages); /* no blocks left: stale pages must not trap stores forever */
        if (m->ram[i].tenured_code_pages) memset(m->ram[i].tenured_code_pages, 0, m->ram[i].npages);
    }
    hv_jit_reset(&m->jit);
    m->jit.limit = hv_knob[HV_K_JITCAP] > 0 ? ((size_t)hv_knob[HV_K_JITCAP] << 20) / sizeof(uint32_t) : 0; /* MB of it to use (testing) */
    maybe_poison_jit(m);
}

/* Parked: not running guest code, nor using its TLB, so other CPUs need not
   wait for it (TLBIs, a flush). It catches up with requests on the way back. */
static void park(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    __atomic_store_n(&p->tlb_live, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->active, 0, __ATOMIC_SEQ_CST);
    hv_cpu_ack_wake(cpu); /* a CPU asleep waiting for this one's acknowledgement need not wait any more */
}

static void unpark(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    /* A flush rewrites every CPU's branch caches and their salts, taking "parked"
       to mean nobody is using them. So not back while one runs: hv_cpu_process_requests
       below may reach them, and a salt read before the flush and stored after it
       brings the entries of dropped translations back to life. */
    for (;;) {
        __atomic_store_n(&p->active, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST)) break;
        __atomic_store_n(&p->active, 0, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&m->stw_mu);
        while (m->stw_active) pthread_cond_wait(&m->stw_cv, &m->stw_mu);
        pthread_mutex_unlock(&m->stw_mu);
    }
    __atomic_store_n(&p->tlb_live, 1, __ATOMIC_SEQ_CST);
    hv_cpu_process_requests(cpu); /* what came in while it was parked */
}

static uint32_t block_flags(HvCpu *cpu) {
    uint32_t flags = cpu->el ? HV_BLOCK_EL1 : 0;
    if (cpu->el && cpu->spsel) flags |= HV_BLOCK_SPX;
    if (cpu->el && (cpu->pstate_extra & HV_PSTATE_PAN)) flags |= HV_BLOCK_PAN;
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    if (fpen == 0 || fpen == 2 || (fpen == 1 && cpu->el == 0)) flags |= HV_BLOCK_FPOFF;
    return flags;
}


/* Finding a block is lock-free (blocks are only ever added, with a release
   store, until a flush, which stops every CPU); making one takes the
   translation lock. Returns NULL if the translations must all be dropped first
   (m->flush_pending is set: the dispatcher does that, then tries again). */
#define hash_of hv_block_hash
#define find hv_block_find
/* HV_BLOCK_DUMP=file: every 64th (HV_BLOCK_DUMP_EVERY) translated block (guest and host words) for
   bench/hvdis.py, to see what the translator makes of real code. */
static void block_dump(HvMachine *m, const HvBlock *b, const uint32_t *code) {
    static FILE *f;
    static int on = -1;
    static uint32_t count, every = 64; /* HV_BLOCK_DUMP_EVERY: the sampling */
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (on < 0) {
        const char *path = getenv("HV_BLOCK_DUMP");
        on = path && (f = fopen(path, "wb")) != NULL;
        if (getenv("HV_BLOCK_DUMP_EVERY")) every = (uint32_t)atoi(getenv("HV_BLOCK_DUMP_EVERY"));
        if (!every) every = 1;
    }
    if (!on || __atomic_add_fetch(&count, 1, __ATOMIC_RELAXED) % every) return;
    uint64_t head[3] = {b->va, b->ninsns, 0};
    const uint32_t *w = hv_block_code(m, b);
    uint32_t n = hv_translate_last_words();
    head[2] = n;
    pthread_mutex_lock(&mu);
    fwrite(head, 8, 3, f);
    fwrite(code, 4, b->ninsns, f);
    fwrite(w, 4, n, f);
    fflush(f);
    pthread_mutex_unlock(&mu);
}

static HvBlock *lookup(HvCpu *cpu, uint64_t va, uint64_t pa, uint32_t flags, const uint32_t *code, uint32_t avail) {
    HvMachine *m = cpu->m;
    uint32_t j = (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    __typeof__(cpu->pc_state->jc[0]) *jc = cpu->pc_state->jc;
    HvBlock *c = jc[j].va == va ? jc[j].b : NULL;
    if (c && c->pa == pa && c->flags == flags && hv_block_ram(m, c)->page_gen[c->pg] == c->gen) return c;
    uint32_t h = hash_of(va, pa, flags);
    HvRam *ram = hv_ram_lookup(m, pa);
    uint64_t pg = (pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint32_t gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    HvBlock *b = find(m, h, va, pa, flags, gen);
    if (b) {
        if (m->jit_ring_on) {
            uint32_t bp = hv_ring_part_of_block(m, b);
            if (bp < m->ring.nparts) __atomic_fetch_add(&m->ring.parts[bp].entries, 1ull, __ATOMIC_RELAXED);
        }
        jc[j].va = va, jc[j].b = b;
        return b;
    }
    HvPerCpu *pcs = cpu->pc_state;
    if (pcs) pcs->xlate_retry = 0;
    int fine = hv_knob[HV_K_SMCFINE] && ram->smc_mask && ram->xlating && pcs;
    uint64_t page_pa = ram->pa + (pg << HV_TLB_PAGE_BITS);
    int to_tenured = m->jit_ring_on ? hv_churn_promotes(m, va, pa, flags)
                   : (m->jit_gen_on && !hv_tenured_is_full(m) && evicted_filter_test(m, va, pa, flags));
    int flush_bit = m->jit_ring_on ? HV_FLUSH_RING
                  : ((!m->jit_gen_on || to_tenured) ? HV_FLUSH_MAJOR : HV_FLUSH_MINOR);
    uint8_t ring_part = 0xff;
    uint64_t ring_pgen = 0;
    for (int attempt = 0; ; attempt++) {
        if (m->flush_pending) {
            if (pcs) pcs->xlate_retry = 1;
            hv_machine_kick_all(m);
            return NULL;
        }
        if (m->jit_ring_on) {
            if (hv_ring_open_part(m, to_tenured ? HV_RING_TENURED : HV_RING_YOUNG, &ring_part, &ring_pgen) != 0) {
                flush_bit = HV_FLUSH_RING;
                goto flush_unlocked;
            }
            hv_translate_set_part(ring_part, ring_pgen, to_tenured);
        }
        /* Writes to this page must take the slow path from now on so we notice them:
           before its code is read (so a write after that, or the IC IVAU after it,
           invalidates what we make), and without the lock (it may scan every CPU's
           TLB; two CPUs doing it at once is harmless). */
        if (to_tenured && ram->tenured_code_pages && !__atomic_load_n(&ram->tenured_code_pages[pg], __ATOMIC_RELAXED))
            __atomic_store_n(&ram->tenured_code_pages[pg], 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) {
            __atomic_store_n(&ram->code_pages[pg], 1, __ATOMIC_SEQ_CST); /* before the TLBs: see the end of tlb_fill */
            m->stats.code_protects++;
            for (int i = 0; i < m->ncpus; i++) /* in every CPU's TLB, or a write from another CPU goes unnoticed */
                if (m->cpus[i]) hv_tlb_protect_code_page(m->cpus[i], ram, pg);
            if (ram->code_hash) hv_code_check_note(ram, pg);
        }
        if (fine) {
            /* Register this translation before its code is read: writers targeting this page
               record their chunk mask in pcs->xlate_wmask (Dekker pair with smc_mask below)
               so writes to untouched chunks neither drop the page nor race this block. */
            __atomic_store_n(&pcs->xlate_wmask, 0, __ATOMIC_RELAXED);
            __atomic_store_n(&pcs->xlate_page, page_pa | 1ull, __ATOMIC_SEQ_CST);
            __atomic_add_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
        gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
        /* Close code_pages[pg] TOCTOU AFTER reading gen: if hv_invalidate_code() cleared
           code_pages[pg] and bumped page_gen[pg] before the load above, restore protection
           for the new generation so we never publish a block on an unprotected page. */
        if (to_tenured && ram->tenured_code_pages && !__atomic_load_n(&ram->tenured_code_pages[pg], __ATOMIC_SEQ_CST))
            __atomic_store_n(&ram->tenured_code_pages[pg], 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&ram->code_pages[pg], __ATOMIC_SEQ_CST)) {
            __atomic_store_n(&ram->code_pages[pg], 1, __ATOMIC_SEQ_CST);
            m->stats.code_protects++;
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i]) hv_tlb_protect_code_page(m->cpus[i], ram, pg);
            if (ram->code_hash) hv_code_check_note(ram, pg);
        }
        b = find(m, h, va, pa, flags, gen); /* another CPU may have just made one for this generation */
        if (b) {
            if (fine) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            }
            jc[j].va = va, jc[j].b = b;
            return b;
        }
        /* Translate without the lock, into this thread's buffer... */
        uint16_t maker = hv_block_maker_pack(cpu->index + 1, m, ram) | (to_tenured ? HV_BLOCK_TENURED_BIT : 0u);
        HvBlock nb = {.va = va, .pa = pa, .flags = (uint16_t)flags, .gen = gen, .pg = (uint32_t)pg, .maker = maker, .jit_gen = __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)};
        uint64_t t0 = m->stats_interval ? mach_absolute_time() : 0;
        uint8_t phase0 = pcs ? pcs->phase : 0;
        if (pcs) __atomic_store_n(&pcs->phase, HV_PHASE_TRANSLATE, __ATOMIC_RELAXED);
        int failed = hv_translate_emit(m, &nb, code, avail) != 0;
        if (failed && avail > 1) {
            /* Retry as a single-instruction block before ever considering a full flush. */
            failed = hv_translate_emit(m, &nb, code, 1) != 0;
            if (!failed) m->stats.flush_cause[5]++;
        }
        if (pcs) __atomic_store_n(&pcs->phase, phase0, __ATOMIC_RELAXED);
        if (failed) {
            if (fine) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            }
            if (m->jit_ring_on && attempt < 4 &&
                ring_seal_and_open(m, to_tenured ? HV_RING_TENURED : HV_RING_YOUNG, ring_part, ring_pgen) == 0)
                continue;
            m->stats.flush_cause[2]++;
            flush_bit = m->jit_ring_on ? HV_FLUSH_RING
                      : ((!to_tenured && m->jit_gen_on && __atomic_load_n(&m->young_nslots, __ATOMIC_RELAXED) >= m->max_slots)
                             ? HV_FLUSH_MINOR : HV_FLUSH_MAJOR);
            goto flush_unlocked;
        }
        uint64_t bmask = fine ? hv_translate_smc_chunks() : 0;
        if (fine) {
            /* Publish chunk dependency BEFORE reading xlate_wmask (Dekker pair with smc_page_dirty).
               Checking overlap before hv_translate_place also avoids wasting JIT space on races. */
            if (to_tenured && ram->tenured_smc_mask) __atomic_fetch_or(&ram->tenured_smc_mask[pg], bmask, __ATOMIC_SEQ_CST);
            __atomic_fetch_or(&ram->smc_mask[pg], bmask, __ATOMIC_SEQ_CST);
            uint64_t w_hit = __atomic_exchange_n(&pcs->xlate_wmask, 0, __ATOMIC_SEQ_CST);
            if ((w_hit & bmask) || __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE) != gen) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
                m->stats.smc_xlate_races++;
                if (attempt < 7) continue;
                /* Never nuke the whole 1 GB JIT cache for a hot SMC page: yield and retry via run_loop. */
                m->stats.smc_race_bails++;
                pcs->xlate_retry = 1;
                sched_yield();
                return NULL;
            }
        }
        if (m->stats_interval) {
            m->stats.translate_ticks += mach_absolute_time() - t0;
            m->stats.translated_insns += nb.ninsns;
        }
        /* ...and place it in the region (space is reserved atomically, so no lock either)... */
        size_t used0 = m->jit_ring_on ? __atomic_load_n(&m->ring.parts[ring_part].used, __ATOMIC_RELAXED)
                     : ((!m->jit_gen_on || to_tenured) ? m->jit.used : m->jit.nursery_used);
        if (hv_translate_place(m, &nb) != 0) { /* JIT part/generation full */
            if (fine) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            }
            if (m->jit_ring_on && attempt < 4 &&
                ring_seal_and_open(m, to_tenured ? HV_RING_TENURED : HV_RING_YOUNG, ring_part, ring_pgen) == 0)
                continue;
            pthread_mutex_lock(&m->tr_mu);
            m->stats.flush_full++;
            size_t u = m->jit_ring_on ? m->ring.parts[ring_part].used
                     : ((!m->jit_gen_on || to_tenured) ? m->jit.used : m->jit.nursery_used);
            size_t c_lim = m->jit_ring_on ? m->ring.part_words
                         : ((!m->jit_gen_on || to_tenured)
                                ? (m->jit.tenured_cap ? m->jit.tenured_cap : (m->jit.limit ? m->jit.limit : m->jit.capacity))
                                : m->jit.nursery_cap);
            m->stats.flush_cause[u + HV_JIT_CHUNK_WORDS >= c_lim ? 0 : 3]++;
            flush_bit = m->jit_ring_on ? HV_FLUSH_RING
                      : ((!m->jit_gen_on || to_tenured) ? HV_FLUSH_MAJOR : HV_FLUSH_MINOR);
            goto flush;
        }
        if (m->gen_checks && nb.jit_gen != __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST))
            fprintf(stderr, "hengevm: cpu %u translated across a flush: gen %u to %u, placed at rx+%llx, used %llx, active %d\n", cpu->index, nb.jit_gen, m->jit_gen, (unsigned long long)(hv_block_code(m, &nb) - m->jit.base) * 4, (unsigned long long)m->jit.used * 4, cpu->pc_state->active);
        block_dump(m, &nb, code);
        /* ...then take the lock only to publish it. */
        if (pthread_mutex_trylock(&m->tr_mu) != 0) {
            uint64_t w0 = m->stats_interval ? mach_absolute_time() : 0;
            int got = 0;
            /* Brief user-space spin before falling back to syscalls when another CPU is mid-publish. */
            for (int spin = 1; spin <= 128 && !got; spin++) {
#if defined(__aarch64__)
                __asm__ volatile("yield");
#endif
                if ((spin & 7) == 0) got = pthread_mutex_trylock(&m->tr_mu) == 0;
            }
            for (int y = 0; y < 8 && !got; y++) {
                sched_yield();
                got = pthread_mutex_trylock(&m->tr_mu) == 0;
            }
            if (!got) pthread_mutex_lock(&m->tr_mu);
            if (m->stats_interval) {
                m->stats.tr_waits++;
                m->stats.tr_wait_ticks += mach_absolute_time() - w0;
            }
        }
        if (fine && __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE) != gen) {
            /* A write hit bmask while placing/waiting for tr_mu: do not publish a stale block. */
            __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
            __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&m->tr_mu);
            m->stats.smc_xlate_races++;
            if (attempt < 7) continue;
            m->stats.smc_race_bails++;
            pcs->xlate_retry = 1;
            sched_yield();
            return NULL;
        }
        b = find(m, h, va, pa, flags, gen); /* another CPU may have just made it: ours is dropped (its space stays used until a flush) */
        if (b) {
            if (fine) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            }
            pthread_mutex_unlock(&m->tr_mu);
            jc[j].va = va, jc[j].b = b;
            return b;
        }
        int ring_stale = m->jit_ring_on && m->ring.parts[ring_part].part_gen != ring_pgen;
        int blk_full = m->jit_ring_on ? (m->ring.parts[ring_part].nblocks >= m->ring.blk_stride)
                     : ((!m->jit_gen_on || to_tenured)
                            ? ((uint32_t)m->nblocks >= m->young_block_base)
                            : (m->young_block_base + m->young_nblocks >= m->max_blocks));
        if (ring_stale || blk_full || m->flush_pending) {
            if (fine) {
                __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
                __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            }
            if (m->jit_ring_on && !m->flush_pending && attempt < 4) {
                if (blk_full && m->ring.parts[ring_part].state == HV_RING_OPEN &&
                    m->ring.parts[ring_part].part_gen == ring_pgen) {
                    m->ring.parts[ring_part].state = HV_RING_FULL;
                    m->ring.parts[ring_part].full_seq = ++m->ring.ring_seq;
                    if (m->ring.open_part[to_tenured ? HV_RING_TENURED : HV_RING_YOUNG] == ring_part)
                        m->ring.open_part[to_tenured ? HV_RING_TENURED : HV_RING_YOUNG] = 0xff;
                }
                pthread_mutex_unlock(&m->tr_mu);
                continue;
            }
            m->stats.flush_full++;
            m->stats.flush_cause[blk_full ? 1 : 4]++;
            flush_bit = blk_full ? (m->jit_ring_on ? HV_FLUSH_RING
                                    : ((!m->jit_gen_on || to_tenured) ? HV_FLUSH_MAJOR : HV_FLUSH_MINOR)) : 0;
            goto flush;
        }
        if (m->jit_ring_on) {
            HvRingPart *rp = &m->ring.parts[ring_part];
            uint32_t rel = rp->nblocks++;
            hv_jit_meta_reuse_blocks_ring(m, ring_part, rel + 1u);
            b = &m->blocks[(size_t)ring_part * m->ring.blk_stride + rel];
            if (to_tenured) m->stats.promoted_blocks++;
        } else if (!m->jit_gen_on || to_tenured) {
            hv_jit_meta_reuse_blocks_gen(m, (uint32_t)m->nblocks + 1, 1);
            b = &m->blocks[m->nblocks++];
            if (to_tenured) m->stats.promoted_blocks++;
        } else {
            uint32_t idx = m->young_block_base + m->young_nblocks++;
            hv_jit_meta_reuse_blocks_gen(m, idx + 1, 0);
            b = &m->blocks[idx];
        }
        *b = nb;
        m->stats.translations++;
        if (m->stats_interval) {
            size_t used1 = m->jit_ring_on ? __atomic_load_n(&m->ring.parts[ring_part].used, __ATOMIC_RELAXED)
                         : ((!m->jit_gen_on || to_tenured) ? m->jit.used : m->jit.nursery_used);
            m->stats.translated_words += used1 - used0;
            uint32_t hv = (uint32_t)(((va >> 2) ^ flags) * 0x9e3779b97f4a7c15ull >> 40);
            uint32_t hp = (uint32_t)((((va >> 2) ^ flags) * 0x9e3779b97f4a7c15ull ^ pa * 0xc2b2ae3d27d4eb4full) >> 40);
            if (seen_va[hv >> 6] >> (hv & 63) & 1) m->stats.retrans_va++;
            if (seen_vapa[hp >> 6] >> (hp & 63) & 1) m->stats.retrans_vapa++;
            seen_va[hv >> 6] |= 1ull << (hv & 63);
            seen_vapa[hp >> 6] |= 1ull << (hp & 63);
        }
        /* Lock-free stale block pruning under tr_mu: HvBlock storage lives until STW flush,
           so bypassing stale nodes without mutating cur->next keeps concurrent hv_block_find
           traversals safe while preventing JSC recompilation from building deep hash chains. */
        HvBlock **bucket = (m->jit_ring_on || !m->jit_gen_on || to_tenured)
                               ? &m->hash[h]
                               : &m->young_hash[hv_young_block_hash(va, pa, flags)];
        HvBlock **pp = bucket;
        while (*pp) {
            HvBlock *cur = *pp;
            HvRam *cram = hv_block_ram(m, cur);
            if (__atomic_load_n(&cram->page_gen[cur->pg], __ATOMIC_RELAXED) != cur->gen) {
                if (m->jit_ring_on) {
                    uint32_t cp = hv_ring_part_of_block(m, cur);
                    if (cp < m->ring.nparts) __atomic_fetch_add(&m->ring.parts[cp].dead_blocks, 1u, __ATOMIC_RELAXED);
                    hv_churn_record(m, cur->va, cur->pa, cur->flags, cur->gen & 0xfu, HV_CHURN_SMC);
                }
                __atomic_store_n(pp, cur->next, __ATOMIC_RELEASE);
            } else {
                pp = &cur->next;
            }
        }
        b->next = *bucket;
        __atomic_store_n(bucket, b, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&m->tr_mu);
        if (fine) {
            __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
            __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE) != gen) {
                /* A write hit bmask right as we unlocked: b is already stale in hash, retry fresh. */
                m->stats.smc_xlate_races++;
                if (attempt < 7) continue;
                m->stats.smc_race_bails++;
                pcs->xlate_retry = 1;
                sched_yield();
                return NULL;
            }
        }
        return b;
    }
flush_unlocked:
    pthread_mutex_lock(&m->tr_mu);
flush:
    if (pcs) pcs->xlate_retry = 1;
    if (flush_bit) __atomic_fetch_or(&m->flush_pending, flush_bit, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&m->tr_mu);
    hv_machine_kick_all(m);
    return NULL;
}

/* WFE. xnu's spin loops arm the exclusive monitor on the lock word (LDAXR)
   and wait for it to change; leaving for the dispatcher every time made a
   waiting CPU spin through it (a hundred thousand times a second). Wait here
   instead: the host core sleeps in its own WFE on the host copy of the word,
   which wakes when another core writes it (or at the event stream, about every
   microsecond). A request for this CPU (an interrupt, a TLBI) ends the wait, and
   so does a short timeout, so its timer and devices are seen to. Without a
   monitor to watch it leaves at once, as before. HV_WFE_SPIN: always that. */
static uint32_t wfe(HvCpu *cpu) {
    static int spin = -1;
    if (spin < 0) spin = getenv("HV_WFE_SPIN") != NULL;
    uint64_t va = cpu->excl_addr;
    uint32_t size = cpu->excl_size;
    const HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, cpu->el));
    uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    if (spin || va == ~0ull || (size != 1 && size != 2 && size != 4 && size != 8) || (va & (size - 1)) ||
        e->read_tag == HV_TLB_INVALID || e->read_tag + HV_TLB_ADJ != page) {
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED); /* let another CPU run: the dispatcher's way */
        return 0;
    }
    const void *host = (const void *)(uintptr_t)(va + (uint64_t)e->addend);
    uint64_t want = cpu->excl_val[0] & (size == 8 ? ~0ull : (1ull << (8 * size)) - 1);
    /* The host's WFE wakes at its event stream (about every microsecond on the
       Mac); if it does not come back that soon (no event stream), spin instead. */
    static int sleep_ok = -1;
    if (sleep_ok < 0) {
        __asm__ volatile("sevl; wfe" ::: "memory"); /* clear the event register */
        uint64_t t0 = mach_absolute_time();
        __asm__ volatile("wfe" ::: "memory");
        sleep_ok = mach_absolute_time() - t0 < 24 * 20;
    }
    uint64_t deadline = mach_absolute_time() + 24 * 50; /* 50 us at 24 MHz */
    if (cpu->m->stats_interval) cpu->m->stats.wfe_waits++;
    for (;;) {
        uint64_t v;
        switch (size) { /* LDAXR arms the host monitor too, so the WFE below wakes on a write */
        case 1: { uint32_t w; __asm__ volatile("ldaxrb %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        case 2: { uint32_t w; __asm__ volatile("ldaxrh %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        case 4: { uint32_t w; __asm__ volatile("ldaxr %w0, [%1]" : "=r"(w) : "r"(host) : "memory"); v = w; break; }
        default: __asm__ volatile("ldaxr %0, [%1]" : "=r"(v) : "r"(host) : "memory"); break;
        }
        if (v != want || __atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED)) break;
        if (mach_absolute_time() >= deadline) {
            __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
            break;
        }
        if (sleep_ok) __asm__ volatile("wfe" ::: "memory");
        else __asm__ volatile("yield" ::: "memory");
    }
    __asm__ volatile("clrex" ::: "memory");
    return 0;
}

/* After an SVC or ERET, the block the CPU goes to next, if the dispatcher has
   nothing to do first: no request, interrupt or timer due, no flush, and the
   block in this CPU's indirect-branch cache for the new state. hv_helper then
   resumes there instead of leaving (a hundred thousand round trips a second). */
static void *fast_resume(HvCpu *cpu) {
    static int off = -1; /* HV_NO_FAST_RESUME: every exception and return goes through the dispatcher */
    if (off < 0) off = getenv("HV_NO_FAST_RESUME") != NULL;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (off || !m->chain || m->trace || m->log >= 2 || !p || cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2 || cpu->halted || cpu->off) { if (m->stats_interval) m->stats.fr_fail[0]++; return NULL; }
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) || __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED)) {
        if (m->stats_interval) m->stats.fr_fail[1]++;
        return NULL;
    }
    uint64_t due = __atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED);
    if (due && mach_absolute_time() >= due) {
        if (m->timer_tick) {
            __atomic_store_n(&cpu->timer_due, m->timer_tick(m, cpu), __ATOMIC_RELAXED);
        } else {
            if (m->stats_interval) m->stats.fr_fail[3]++;
            return NULL;
        }
    }
    if ((p->irq_line && !(cpu->daif & HV_PSTATE_I)) || (p->fiq_line && !(cpu->daif & HV_PSTATE_F))) { if (m->stats_interval) m->stats.fr_fail[2]++; return NULL; }
    uint32_t flags = block_flags(cpu);
    int kernel = flags & HV_BLOCK_EL1;
    uint64_t va = cpu->pc;
    if ((int)((va >> 55) & 1) != kernel || (va & 3)) return NULL;
    uint64_t tag = va ^ hv_ijc_salt_for(cpu, va, kernel);
    uint64_t *ent = p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
    void *code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    if (!code) code = hv_ijc_resolve(cpu, va, flags); /* made already but not cached: cache it */
    if (code) {
        cpu->exit_reason = HV_EXIT_BRANCH;
        if (m->stats_interval) m->stats.fast_resumes++;
    } else if (m->stats_interval) m->stats.fr_fail[4]++;
    return code;
}

/* Blocks call this through hv_helper_entry. Returns 1 to leave the block. */
static uint64_t reg_hist[65536]; /* --stats: MRS/MSR/SYS by op0:op1:CRn:CRm:op2; reads low, writes high 32 bits */

/* Could this TLBI (just done) change the mapping of pc's page? A page or range
   containing it, anything wider than one address space, or one address space's
   all when pc is a user address. */
static int tlbi_may_hit(HvCpu *cpu, uint32_t insn, uint64_t pc) {
    uint32_t op1 = (insn >> 16) & 7, crm = (insn >> 8) & 0xf, op2 = (insn >> 5) & 7;
    int rt = insn & 0x1f;
    uint64_t xt = rt == 31 ? 0 : cpu->x[rt];
    uint64_t page = pc & 0x00ffffffffffc000ull;
    if (op1 != 0) return 1;
    if ((crm == 1 || crm == 3 || crm == 7) && (op2 & 1)) { /* one page */
        uint64_t va = (uint64_t)((int64_t)((xt & 0xfffffffffffull) << 20) >> 8);
        return (va & 0x00ffffffffffc000ull) == page;
    }
    if ((crm == 2 || crm == 5 || crm == 6) && (op2 & 1)) { /* a range */
        uint32_t tg = (xt >> 46) & 3;
        int shift = tg == 1 ? 12 : tg == 2 ? 14 : tg == 3 ? 16 : 0;
        if (!shift) return 1;
        uint64_t pages = (((xt >> 39) & 31) + 1) << (5 * ((xt >> 44) & 3) + 1);
        uint64_t va = (uint64_t)((int64_t)((xt & 0x1fffffffffull) << (64 - 37)) >> (64 - 37 - shift)) & 0x00ffffffffffffffull;
        uint64_t len = pages << shift;
        return page + (1ull << HV_TLB_PAGE_BITS) > va && page < va + len;
    }
    if ((crm == 1 || crm == 3 || crm == 7) && op2 == 2) return !((pc >> 55) & 1); /* ASIDE1: user pages */
    return 1; /* VMALLE1 and the rest */
}

static uint32_t helper(HvCpu *cpu, const HvHelperInfo *info_in);

uint32_t hv_helper(HvCpu *cpu, const HvHelperInfo *info_in) {
    HvPerCpu *pcs = cpu->pc_state;
    if (pcs) __atomic_store_n(&pcs->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED);
    uint32_t r = helper(cpu, info_in);
    if (pcs) __atomic_store_n(&pcs->phase, HV_PHASE_RUN, __ATOMIC_RELAXED);
    /* An exception just taken (an abort, an undefined instruction, a trap): its
       vector's block, as after an SVC. */
    if (r && cpu->exit_reason == HV_EXIT_EXCEPTION) {
        void *code = fast_resume(cpu);
        if (code) {
            cpu->helper_ret = (uint64_t)(uintptr_t)code;
            return 0;
        }
    }
    return r;
}

static uint32_t helper(HvCpu *cpu, const HvHelperInfo *info_in) {
    HvHelperInfo info_copy = *info_in;
    info_copy.op &= 0x0f; /* bits 7..4: thunk recheck delta; bits 31..8: refill flags + back */
    const HvHelperInfo *info = &info_copy;
    if (info->op < 12 && cpu->m->stats_interval) cpu->m->stats.helper[info->op]++;
    if (cpu->m->stats_interval && (info->op == HV_OP_MRS || info->op == HV_OP_MSR || info->op == HV_OP_SYS))
        reg_hist[(info->insn >> 5) & 0xffff] += info->op == HV_OP_MRS ? 1 : 1ull << 32;
    switch (info->op) {
    case HV_OP_MEM:
        if (cpu->pc_state) cpu->pc_state->slow_mem++;
        else cpu->m->stat_slow_mem++;
        if (cpu->m->stats_interval) { /* --stats: which kinds of access take the slow path */
            HvMemOp op;
            if (hv_mem_decode(info->insn, &op) == 0 && op.kind < 12) cpu->m->stats.slow_kind[op.kind]++;
        }
        return hv_mem_emulate(cpu, info->insn, info->pc);
    case HV_OP_MRS:
        return hv_sysreg_mrs(cpu, info->insn, info->pc);
    case HV_OP_MSR:
        return hv_sysreg_msr(cpu, info->insn, info->pc);
    case HV_OP_SYS: {
        uint32_t r = hv_sysreg_sys(cpu, info->insn, info->pc);
        if (!r && ((info->insn >> 12) & 0xf) == 8 && tlbi_may_hit(cpu, info->insn, info->pc)) {
            cpu->pc = info->pc + 4; /* the block carries on otherwise: leave, to fetch the rest anew */
            return 1;
        }
        return r;
    }
    case HV_OP_EXCEPTION: {
        return hv_exception_insn(cpu, info->insn, info->pc); /* SVC: see hv_helper */
    }
    case HV_OP_COMPAT:
        cpu->x[8] = (cpu->nzcv & (1u << 30)) == 0;
        if (cpu->m->compat_apply) cpu->m->compat_apply(cpu);
        return 0;
    case HV_OP_ERET: {
        hv_eret(cpu);
        void *code = fast_resume(cpu);
        if (code) {
            cpu->helper_ret = (uint64_t)(uintptr_t)code;
            return 0;
        }
        return 1;
    }
    case HV_OP_FPTRAP:
        hv_raise_sync(cpu, HV_EC_FP_ACCESS, 1u << 24 | 0xeu << 20, 0, info->pc);
        return 1;
    case HV_OP_CLREX:
        cpu->excl_addr = ~0ull;
        return 0;
    case HV_OP_WFI:
        cpu->pc = info->pc + 4;
        cpu->exit_reason = HV_EXIT_WFI;
        return 1;
    case HV_OP_WFE:
        return wfe(cpu);
    case HV_OP_UNDEF:
    default:
        hv_raise_undef(cpu, info->pc);
        return 1;
    }
}

/* Debugging: EL0 is running a block translated from kernel code. Which block, and how did we get here? */
void hv_debug_el0_in_kernel(HvCpu *cpu, const char *what) {
    {
        {
            HvMachine *m = cpu->m;
            uint32_t *host = (uint32_t *)(uintptr_t)cpu->helper_ret; /* the block's blr into hv_helper_entry */
            int lo = 0, hi = m->nblocks - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) / 2;
                if (hv_block_code(m, &m->blocks[mid]) <= host) lo = mid;
                else hi = mid - 1;
            }
            HvBlock *b = m->nblocks ? &m->blocks[lo] : NULL;
            fprintf(stderr, "hengevm: el0 runs kernel code: block %llx flags %u (index %d of %d), flushes %llu, last stub %llx, "
                            "miss site %llx\n  recent:", b ? (unsigned long long)b->va : 0ull, b ? b->flags : 0, lo, m->nblocks,
                    (unsigned long long)m->stats.block_flushes, (unsigned long long)cpu->last_stub,
                    (unsigned long long)cpu->miss_site);
            for (int k = 15; k >= 0; k--) fprintf(stderr, " %llx", (unsigned long long)m->stats.recent[(m->stats.nrecent - 1 - k) & 15]);
            fprintf(stderr, "\n  (%s) el changes, oldest first:\n", what);
            for (int k = 15; k >= 0; k--) {
                uint32_t i = (m->stats.nelchg - 1 - k) & 15;
                if (m->stats.elchg[i].kind == 9)
                    fprintf(stderr, "    eret at %llx from el%u to %llx spsr %llx\n", (unsigned long long)m->stats.elchg[i].from,
                            m->stats.elchg[i].el, (unsigned long long)m->stats.elchg[i].to, (unsigned long long)m->stats.elchg[i].spsr);
                else
                    fprintf(stderr, "    exception type %u esr %llx from el%u pc %llx (spsr %llx)\n", m->stats.elchg[i].kind,
                            (unsigned long long)m->stats.elchg[i].to, m->stats.elchg[i].el,
                            (unsigned long long)m->stats.elchg[i].from, (unsigned long long)m->stats.elchg[i].spsr);
            }
        }
    }
}

/* WFI: sleep until an interrupt is pending (masked or not) or the next timer
   event, at most 10 ms. WFI may complete early, so the guest just runs again
   if nothing happened. */
static int wait_for_interrupt(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    uint64_t deadline = m->tick ? m->tick(m, cpu) : 0;
    HvPerCpu *p = cpu->pc_state;
    if (p->irq_line || p->fiq_line) return 0;
    if (!m->tick) return -1; /* nothing could ever wake us */
    uint64_t now = mach_absolute_time();
    uint64_t wait_ticks = deadline && deadline > now ? deadline - now : 240000; /* the counter runs at 24 MHz */
    if (wait_ticks > 240000) wait_ticks = 240000;
    uint64_t t0 = mach_absolute_time();
    /* Sleep until the next timer event or until a device thread has work for us. */
    hv_big_unlock(m); /* let the other CPUs run while this one sleeps */
    park(cpu);
    /* Dekker check: a lock-free SGI fast path sets irq_line/fiq_line with SEQ_CST before checking active. */
    if (__atomic_load_n(&p->irq_line, __ATOMIC_SEQ_CST) || __atomic_load_n(&p->fiq_line, __ATOMIC_SEQ_CST)) {
        unpark(cpu);
        hv_big_lock(m);
        m->tick(m, cpu);
        return 0;
    }
    /* A thread on another CPU often has something for this one microseconds later
       (a pipe, a Mach message: macOS is made of these), and waking a sleeping host
       thread takes far longer than that: watch for it a little first. HV_WFI_SPIN: microseconds. */
    int spin_us = hv_knob[HV_K_WFI_SPIN];
    if (spin_us) {
        static int sleep_ok = -1; /* does the host's WFE come back soon by itself? (see wfe()) */
        if (sleep_ok < 0) {
            __asm__ volatile("sevl; wfe" ::: "memory");
            uint64_t t = mach_absolute_time();
            __asm__ volatile("wfe" ::: "memory");
            sleep_ok = mach_absolute_time() - t < 24 * 20;
        }
        uint64_t until = mach_absolute_time() + (uint64_t)spin_us * 24;
        for (;;) {
            uint32_t v;
            __asm__ volatile("ldaxr %w0, [%1]" : "=r"(v) : "r"(&p->wake_pending) : "memory"); /* a store to it wakes the WFE */
            if (v || mach_absolute_time() >= until) break;
            if (sleep_ok) __asm__ volatile("wfe" ::: "memory");
            else __asm__ volatile("yield" ::: "memory");
        }
        __asm__ volatile("clrex" ::: "memory");
    }
    pthread_mutex_lock(&p->wake_mu);
    if (!p->wake_pending) {
        struct timespec ts = {(time_t)(wait_ticks / 24000000), (long)(wait_ticks % 24000000) * 1000 / 24};
        pthread_cond_timedwait_relative_np(&p->wake_cv, &p->wake_mu, &ts);
    }
    p->wake_pending = 0;
    pthread_mutex_unlock(&p->wake_mu);
    unpark(cpu);
    hv_qos_check(cpu);
    hv_big_lock(m);
    m->stats.wfi++;
    uint64_t wfi_dt = mach_absolute_time() - t0;
    m->stats.wfi_ticks += wfi_dt;
    __atomic_fetch_add(&p->wfi_ticks, wfi_dt, __ATOMIC_RELAXED);
    m->tick(m, cpu);
    return 0;
}

/* --profile: which guest blocks the sampled host PCs were in. Blocks are laid
   out in the JIT region in the order they were made, so a binary search over
   m->blocks finds the one holding a PC. */
static void print_profile(HvMachine *m) {
    enum { SLOTS = 4096 };
    static struct { uint64_t va; uint32_t flags, n, ninsns; } top[SLOTS];
    memset(top, 0, sizeof top);
    uint32_t total = 0, outside = 0;
    static struct { const char *name; uint32_t n; } fn[64];
    static struct { uint32_t off, n; } run_off[256];
    int nfn = 0, nrun = 0;
    uint32_t head = __atomic_load_n(&m->prof_head, __ATOMIC_ACQUIRE);
    if (head - m->prof_tail > HV_PROF_RING) m->prof_tail = head - HV_PROF_RING;
    for (; m->prof_tail != head; m->prof_tail++) {
        uint32_t *pc = (uint32_t *)(uintptr_t)m->prof[m->prof_tail & (HV_PROF_RING - 1)];
        total++;
        if (pc < m->jit.base || pc >= m->jit.base + m->jit.used || !m->nblocks) {
            outside++;
            Dl_info di;
            const char *name = dladdr(pc, &di) && di.dli_sname ? di.dli_sname : "?";
            static const char *detail;
            if (!detail) detail = getenv("HV_PROF_FN") ? getenv("HV_PROF_FN") : "run";
            if (!strcmp(name, detail)) { /* per-offset detail for one function (HV_PROF_FN, default the dispatcher loop) */
                uint32_t off = (uint32_t)((uint8_t *)pc - (uint8_t *)di.dli_saddr);
                int r = 0;
                while (r < nrun && run_off[r].off != off) r++;
                if (r == nrun && nrun < 256) { run_off[nrun].off = off; run_off[nrun++].n = 0; }
                if (r < nrun) run_off[r].n++;
            }
            int k = 0;
            while (k < nfn && strcmp(fn[k].name, name)) k++;
            if (k == nfn && nfn < 64) { fn[nfn].name = name; fn[nfn++].n = 0; }
            if (k < nfn) fn[k].n++;
            continue;
        }
        int lo = 0, hi = m->nblocks - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (hv_block_code(m, &m->blocks[mid]) <= pc) lo = mid;
            else hi = mid - 1;
        }
        HvBlock *b = &m->blocks[lo];
        uint32_t h = (uint32_t)((b->va >> 2) ^ b->flags) & (SLOTS - 1);
        int probes = 0;
        while (top[h].n && (top[h].va != b->va || top[h].flags != b->flags) && ++probes < 64) h = (h + 1) & (SLOTS - 1);
        if (probes == 64) continue; /* table full: the block is too cold to make the list anyway */
        top[h].va = b->va;
        top[h].flags = b->flags;
        top[h].ninsns = b->ninsns;
        top[h].n++;
    }
    if (!total) return;
    fprintf(stderr, "  profile: %u samples, %.0f%% outside translated code:", total, 100.0 * outside / total);
    for (int k = 0; k < 10; k++) {
        int best = -1;
        for (int i = 0; i < nfn; i++)
            if (fn[i].n && (best < 0 || fn[i].n > fn[best].n)) best = i;
        if (best < 0) break;
        fprintf(stderr, " %s %.1f%%", fn[best].name, 100.0 * fn[best].n / total);
        fn[best].n = 0;
    }
    fprintf(stderr, "\n  %s+:", getenv("HV_PROF_FN") ? getenv("HV_PROF_FN") : "run");
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (int i = 0; i < nrun; i++)
            if (run_off[i].n && (best < 0 || run_off[i].n > run_off[best].n)) best = i;
        if (best < 0) break;
        fprintf(stderr, " %#x:%.1f%%", run_off[best].off, 100.0 * run_off[best].n / total);
        run_off[best].n = 0;
    }
    fprintf(stderr, "\n");
    for (int k = 0; k < 12; k++) {
        int best = -1;
        for (int i = 0; i < SLOTS; i++)
            if (top[i].n && (best < 0 || top[i].n > top[best].n)) best = i;
        if (best < 0 || top[best].n * 200 < total) break;
        fprintf(stderr, "    %5.1f%%  %llx el%u (%u insns)\n", 100.0 * top[best].n / total,
                (unsigned long long)top[best].va, top[best].flags & HV_BLOCK_EL1, top[best].ninsns);
        top[best].n = 0;
    }
}

static int guest_read_el0(HvCpu *cpu, uint64_t va, void *out, size_t n) {
    HvMachine *m = cpu->m;
    uint8_t *dst = out;
    while (n) {
        size_t chunk = 4096u - (size_t)(va & 4095u);
        if (chunk > n) chunk = n;
        HvWalk w;
        hv_mmu_walk(cpu, va, HV_ACC_READ, 0, &w);
        HvRam *r = !w.fsc ? hv_ram_lookup(m, w.pa) : NULL;
        if (!r || (w.pa - r->pa) + chunk > r->size) return 0;
        memcpy(dst, r->host + (w.pa - r->pa), chunk);
        dst += chunk;
        va += chunk;
        n -= chunk;
    }
    return 1;
}

/* Returns: 1 = cache contains sel_name and its IMP starts with bare RET (0xd65f03c0),
            0 = cache contains sel_name with non-RET IMP (must NOT treat as no-op),
           -1 = cache unmapped or sel_name not currently cached. */
static int objc_cls_cache_is_noop_ret(HvCpu *cpu, uint64_t cls_va, const char *sel_name) {
    if (cls_va < 0x180000000ull || cls_va >= 0x300000000ull || (cls_va & 7)) return -1;
    uint64_t bval = 0;
    if (!guest_read_el0(cpu, cls_va + 0x10, &bval, 8)) return -1;
    uint64_t mask = bval >> 48;
    uint64_t bptr = bval & 0x00007fffffffffffULL;
    if (!mask || mask > 255 || (bptr & 0xf) || bptr < 0x100000000ull) return -1;
    size_t want_len = strlen(sel_name) + 1;
    for (uint64_t i = 0; i <= mask; i++) {
        uint64_t bucket[2];
        if (!guest_read_el0(cpu, bptr + i * 16u, bucket, 16)) return -1;
        uint64_t imp = bucket[0] & 0x00007fffffffffffULL;
        uint64_t sel = bucket[1];
        if (!sel || sel == ~0ull || sel < 0x100000000ull || sel >= 0x800000000000ull) continue;
        char sbuf[16];
        if (want_len > sizeof sbuf || !guest_read_el0(cpu, sel, sbuf, want_len)) continue;
        if (memcmp(sbuf, sel_name, want_len) != 0) continue;
        if (imp < 0x180000000ull || imp >= 0x300000000ull || (imp & 3)) return 0;
        uint32_t insn0 = 0;
        if (!guest_read_el0(cpu, imp, &insn0, 4)) return -1;
        return insn0 == 0xd65f03c0u ? 1 : 0;
    }
    return -1;
}

static void objc_cls_name_el0(HvCpu *cpu, uint64_t cls_va, char out[32]) {
    out[0] = 0;
    if (cls_va <= 0x100000000ull || cls_va >= 0x800000000000ull) return;
    uint64_t bits = 0;
    if (!guest_read_el0(cpu, cls_va + 0x20, &bits, 8)) return;
    uint64_t ro_va = bits & 0x00007ffffffffff8ull;
    if (ro_va <= 0x100000000ull || ro_va >= 0x800000000000ull) return;
    uint32_t rw_flags = 0;
    if (guest_read_el0(cpu, ro_va, &rw_flags, 4) && (rw_flags & 0x80000000u)) {
        uint64_t ro_ext = 0;
        if (!guest_read_el0(cpu, ro_va + 8, &ro_ext, 8)) return;
        if (ro_ext & 1) {
            if (!guest_read_el0(cpu, ro_ext & ~1ull, &ro_va, 8)) return;
        } else {
            ro_va = ro_ext;
        }
        ro_va &= 0x00007ffffffffff8ull;
    }
    uint64_t name_va = 0;
    if (ro_va <= 0x100000000ull || ro_va >= 0x800000000000ull || !guest_read_el0(cpu, ro_va + 0x18, &name_va, 8)) return;
    if (name_va <= 0x100000000ull || name_va >= 0x800000000000ull) return;
    int ci = 0;
    for (; ci < 31; ci++) {
        unsigned char ch = 0;
        if (!guest_read_el0(cpu, name_va + (uint64_t)ci, &ch, 1) || !ch) break;
        out[ci] = (ch >= 32 && ch < 127) ? (char)ch : '?';
    }
    out[ci] = 0;
}

static uint64_t rt_noop_ticks_for_ms(uint64_t ms) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (ms * 1000000ull * tb.denom) / tb.numer;
}

static int rt_noop_enabled(void) {
    /* Cross-process raw-ISA noop cache is opt-in (HV_HLE_RT_NOOP=1) because it is keyed
       by VA without TTBR0/ASID scoping across processes or swizzled methods. */
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("HV_HLE_RT_NOOP");
        on = e && atoi(e) != 0;
    }
    return on;
}

static void rt_noop_try_learn(HvCpu *cpu, int is_rel, uint64_t isa) {
    if (!rt_noop_enabled()) return;
    if (!isa || (isa & 1)) return;
    HvStats *s = &cpu->m->stats;
    int free_slot = -1;
    for (int ns = 0; ns < 8; ns++) {
        uint64_t v = __atomic_load_n(&s->rt_noop_cls[is_rel][ns], __ATOMIC_RELAXED);
        if (v == isa) return;
        if (!v && free_slot < 0) free_slot = ns;
    }
    if (free_slot < 0) return;
    const char *sname = is_rel ? "release" : "retain";
    if (objc_cls_cache_is_noop_ret(cpu, isa, sname) == 1)
        __atomic_store_n(&s->rt_noop_cls[is_rel][free_slot], isa, __ATOMIC_RELEASE);
}

static int rt_noop_reverify(HvCpu *cpu) {
    HvStats *s = &cpu->m->stats;
    int any_noop = 0;
    for (int is_rel = 0; is_rel < 2; is_rel++) {
        const char *sname = is_rel ? "release" : "retain";
        for (int ns = 0; ns < 8; ns++) {
            uint64_t v = __atomic_load_n(&s->rt_noop_cls[is_rel][ns], __ATOMIC_RELAXED);
            if (!v) continue;
            if (objc_cls_cache_is_noop_ret(cpu, v, sname) == 0) {
                __atomic_store_n(&s->rt_noop_cls[is_rel][ns], 0, __ATOMIC_RELEASE);
                continue;
            }
            any_noop = 1;
        }
    }
    return any_noop;
}

static void rt_noop_maintain(HvCpu *cpu) {
    if (!rt_noop_enabled()) return;
    HvStats *s = &cpu->m->stats;
    uint64_t now = mach_absolute_time();
    if (s->rt_noop_last_t && now - s->rt_noop_last_t < rt_noop_ticks_for_ms(500)) return;
    s->rt_noop_last_t = now;
    for (int is_rel = 0; is_rel < 2; is_rel++) {
        int b = is_rel ? 2 : 0;
        uint64_t seen[16];
        int nseen = 0;
        for (int k = 0; k < 16; k++) {
            uint64_t isa = __atomic_exchange_n(&s->rt_bail_samp[b][k].isa, 0, __ATOMIC_RELAXED);
            if (!isa || (isa & 1)) continue;
            int dup = 0;
            for (int j = 0; j < nseen; j++)
                if (seen[j] == isa) { dup = 1; break; }
            if (dup) continue;
            seen[nseen++] = isa;
            rt_noop_try_learn(cpu, is_rel, isa);
        }
    }
    if (!s->rt_noop_verify_t || now - s->rt_noop_verify_t >= rt_noop_ticks_for_ms(5000)) {
        s->rt_noop_verify_t = now;
        (void)rt_noop_reverify(cpu);
    }
}

static void print_stats(HvCpu *cpu, int force) {
    static HvMachine *last_m;
    static uint64_t last_t, start_t;
    /* This uses floating point, and the host FP registers hold the guest's state. */
    hv_fp_leave(cpu);
    uint64_t zero = 0;
    __asm__ volatile("msr fpcr, %0" ::"r"(zero));
    static HvStats last;
    static uint64_t last_rt_hits[5], last_rt_bails[5], last_rt_bail_why[5][8];
    static double last_cpu_u[HV_MAX_CPUS], last_cpu_s[HV_MAX_CPUS];
    static uint64_t last_cpu_wfi[HV_MAX_CPUS];
    HvMachine *m = cpu->m;
    uint64_t now = mach_absolute_time();
    uint64_t total_blocks = hv_machine_blocks(m);
    if (!start_t || last_m != m || total_blocks < last.blocks) {
        last_m = m;
        memset(&last, 0, sizeof last);
        memset(last_rt_hits, 0, sizeof last_rt_hits);
        memset(last_rt_bails, 0, sizeof last_rt_bails);
        memset(last_rt_bail_why, 0, sizeof last_rt_bail_why);
        memset(last_cpu_u, 0, sizeof last_cpu_u);
        memset(last_cpu_s, 0, sizeof last_cpu_s);
        memset(last_cpu_wfi, 0, sizeof last_cpu_wfi);
        start_t = last_t = now;
    }
    if (!force && now - last_t < (uint64_t)m->stats_interval * 24000000ull) {
        hv_fp_enter(cpu);
        return;
    }
    double dt = (double)(now - last_t) / 24e6;
    HvStats *s = &m->stats;
#define RATE(f) ((double)(s->f - last.f) / dt)
    fprintf(stderr,
            "stats %5.0fs: blocks %.2fM/s, translated %.0f/s (again: va %.0f%% va+pa %.0f%%; %.0f%% of time, %.1f insns, %.1fx), slow mem %.0fK/s, mrs %.0fK/s msr %.0fK/s sys %.0fK/s, "
            "exc %.0f/s irq %.0f/s, tlb flush %.0f/s, fetch walks %.0fK/s, wfi %.0f/s (%.0f%% idle), flushes %.0f/s (smc %.0f ic %.0f full %.0f), blocks held %d (%.0f MB, %llu full flushes), chained %.0f/s ijc fills %.0fK/s resets %.0f/s, el%u pc %llx\n",
            (double)(now - start_t) / 24e6, (double)(total_blocks - last.blocks) / dt / 1e6, RATE(translations), 100.0 * RATE(retrans_va) / (RATE(translations) + 1e-9), 100.0 * RATE(retrans_vapa) / (RATE(translations) + 1e-9), 100.0 * (double)(s->translate_ticks - last.translate_ticks) / (double)(now - last_t), RATE(translated_insns) / (RATE(translations) + 1e-9), RATE(translated_words) / (RATE(translated_insns) + 1e-9), RATE(helper[HV_OP_MEM]) / 1e3,
            RATE(helper[HV_OP_MRS]) / 1e3, RATE(helper[HV_OP_MSR]) / 1e3, RATE(helper[HV_OP_SYS]) / 1e3,
            RATE(exceptions), RATE(interrupts), RATE(tlb_flushes), RATE(fetch_walks) / 1e3, RATE(wfi),
            100.0 * (double)(s->wfi_ticks - last.wfi_ticks) / (double)(now - last_t), RATE(block_flushes), RATE(flush_smc),
            RATE(flush_ic), RATE(flush_full), m->nblocks, (double)m->jit.used * 4 / (1 << 20), (unsigned long long)s->flush_full, RATE(chained), RATE(ijc_fills) / 1e3, RATE(ijc_resets), cpu->el,
            (unsigned long long)cpu->pc);
    {
        uint32_t nslots_now = __atomic_load_n(&m->nslots, __ATOMIC_RELAXED);
        uint32_t nxslots_now = __atomic_load_n(&m->nxslots, __ATOMIC_RELAXED);
        uint32_t nyoung_xslots_now = __atomic_load_n(&m->nyoung_xslots, __ATOMIC_RELAXED);
        size_t slot_eb = sizeof(*m->slots) + sizeof(*m->slot_info) + 3 * hv_jit_metadata_entry_bytes(m);
        double cold_mb = 0;
        if (m->cold_va) {
            size_t slabs = 0;
            for (uint32_t i = 0; i < m->cold_va_nchunks; i++)
                for (uint32_t sl = 0; sl < HV_COLD_VA_SLABS; sl++)
                    if (m->cold_va[i].slabs[sl]) slabs++;
            cold_mb = (double)slabs * HV_COLD_VA_SLAB * sizeof(uint64_t) / (1 << 20);
        }
        double xslot_mb = (double)(nxslots_now + nyoung_xslots_now) * sizeof(HvXSlot) / (1 << 20);
        fprintf(stderr, "  meta: blocks %d+%u/%u (%.1f MB), slots %u+%u/%u (%.1f MB), xslots %u+%u (%.1f MB), cold_va %.1f MB, last_reclaim %.1f MB, jit %.1f+%.1f/%.1f MB, gen=%d(min=%llu maj=%llu prom=%llu), ijc_tabs=%d/%d/%d/%d\n",
                m->nblocks, m->young_nblocks, m->max_blocks, (double)(m->nblocks + (int)m->young_nblocks) * sizeof(HvBlock) / (1 << 20),
                nslots_now, m->young_nslots > m->young_slot_base ? m->young_nslots - m->young_slot_base : 0u, m->max_slots,
                (double)(nslots_now + (m->young_nslots > m->young_slot_base ? m->young_nslots - m->young_slot_base : 0u)) * slot_eb / (1 << 20),
                nxslots_now, nyoung_xslots_now, xslot_mb,
                cold_mb, (double)m->meta_reclaimed_bytes / (1 << 20),
                (double)m->jit.used * 4 / (1 << 20), (double)m->jit.nursery_used * 4 / (1 << 20), (double)m->jit.capacity * 4 / (1 << 20),
                m->jit_gen_on, (unsigned long long)s->minor_flushes, (unsigned long long)s->major_flushes, (unsigned long long)s->promoted_blocks,
                __builtin_popcount(m->percpu[0].ijc_tables_used),
                __builtin_popcount(m->percpu[1].ijc_tables_used),
                __builtin_popcount(m->percpu[2].ijc_tables_used),
                __builtin_popcount(m->percpu[3].ijc_tables_used));
        static int mem_diag = -1;
        if (mem_diag < 0) {
            const char *e = getenv("HV_MEM_DIAG");
            mem_diag = (e && atoi(e) != 0) ? 1 : 0;
        }
        static int vm_probe_tick;
        if (mem_diag && (++vm_probe_tick == 6 || vm_probe_tick == 12 || vm_probe_tick == 18)) {
            double pg_mb = (double)vm_page_size / 1048576.0;
            double sum_ds = 0, sum_res = 0, sum_ru = 0;
            char vbuf[1536];
            int voff = 0;
            const size_t me = hv_jit_metadata_entry_bytes(m);
            const size_t ms = m->max_slots;
            struct { const char *n; const void *p; size_t sz; int excl; } items[] = {
                {"jit_rx", m->jit.base, (size_t)m->jit.capacity * 4, 0},
                {"jit_rw", (const uint8_t *)m->jit.base + m->jit.rw_diff, (size_t)m->jit.capacity * 4, 1},
                {"blocks", m->blocks, (size_t)m->max_blocks * sizeof(HvBlock), 0},
                {"slots", m->slots, ms * sizeof *m->slots, 0},
                {"info", m->slot_info, ms * sizeof *m->slot_info, 0},
                {"site", m->slot_site.entries, ms * me, 0},
                {"stub", m->slot_stub.entries, ms * me, 0},
                {"cond", m->slot_cond.entries, ms * me, 0},
                {"xbit", m->slot_xbit, ((ms + 63u) >> 6) * sizeof *m->slot_xbit, 0},
                {"xhash", m->xslot_hash, (size_t)m->xslot_hash_cap * sizeof *m->xslot_hash, 0},
                {"yxhash", m->young_xslot_hash, (size_t)m->young_xslot_hash_cap * sizeof *m->young_xslot_hash, 0},
                {"hash", m->hash, sizeof m->hash, 0},
                {"yhash", m->young_hash, sizeof m->young_hash, 0},
                {"whint", m->nram ? m->ram[0].whint : NULL, m->nram ? m->ram[0].npages * HV_MAX_CPUS * sizeof *m->ram[0].whint : 0, 0},
                {"ijc0", m->percpu[0].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES, 0},
                {"ijc1", m->percpu[1].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES, 0},
                {"ijc2", m->percpu[2].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES, 0},
                {"ijc3", m->percpu[3].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES, 0},
                {"ijc4", m->percpu[4].ijc, (size_t)HV_IJC_TABLES * HV_IJC_TABLE_BYTES, 0},
                {"ram0", m->nram ? m->ram[0].host : NULL, m->nram ? m->ram[0].size : 0, 1},
            };
            for (size_t k = 0; k < sizeof(items) / sizeof(items[0]); k++) {
                if (!items[k].p || !items[k].sz) continue;
                vm_address_t a = (vm_address_t)items[k].p;
                vm_address_t end = a + items[k].sz;
                uint64_t ds = 0, rs = 0, ru = 0;
                uint64_t span = 0;
                uint32_t frags = 0, iters = 0;
                unsigned tg = 0;
                natural_t depth = 0;
                vm_address_t qa = a;
                while (qa < end && iters++ < 65536) {
                    vm_address_t qstart = qa;
                    vm_size_t qsz = 0;
                    vm_region_submap_info_data_64_t si;
                    mach_msg_type_number_t sc = VM_REGION_SUBMAP_INFO_COUNT_64;
                    if (vm_region_recurse_64(mach_task_self(), &qa, &qsz, &depth,
                                             (vm_region_recurse_info_t)&si, &sc) != KERN_SUCCESS || !qsz) break;
                    if (si.is_submap) { if (++depth > 8) break; continue; }
                    if (qa >= end) break;
                    if (!frags) tg = si.user_tag;
                    ds += (uint64_t)si.pages_dirtied + (uint64_t)si.pages_swapped_out;
                    rs += (uint64_t)si.pages_resident;
                    ru += (uint64_t)si.pages_reusable;
                    span += qsz;
                    frags++;
                    if (qa + qsz <= qstart) break;
                    qa += qsz;
                }
                double dmb = ds * pg_mb, rmb = rs * pg_mb, rumb = ru * pg_mb;
                if (!items[k].excl) { sum_ds += dmb; sum_res += rmb; sum_ru += rumb; }
                if (voff < (int)sizeof(vbuf) - 96)
                    voff += snprintf(vbuf + voff, sizeof(vbuf) - (size_t)voff,
                                     "%s=%.1f(r%.0f/ru%.0f/s%.0f/t%u/f%u) ",
                                     items[k].n, dmb, rmb, rumb, span / 1048576.0, tg, frags);
            }
            fprintf(stderr, "  meta-vm[%d]: %sSUM=%.1f(r%.0f/ru%.0f)\n", vm_probe_tick, vbuf, sum_ds, sum_res, sum_ru);
        }
        static int ptrs_logged;
        if (mem_diag && !ptrs_logged) {
            ptrs_logged = 1;
            fprintf(stderr, "  meta-ptrs: jit_rx=%p jit_rw=%p blocks=%p slots=%p info=%p site=%p stub=%p cond=%p xbit=%p xhash=%p hash=%p yhash=%p ram0=%p whint=%p ijc0=%p ijc1=%p ijc2=%p ijc3=%p\n",
                    (void *)m->jit.base, (void *)((uint8_t *)m->jit.base + m->jit.rw_diff),
                    (void *)m->blocks, (void *)m->slots, (void *)m->slot_info,
                    (void *)m->slot_site.entries, (void *)m->slot_stub.entries, (void *)m->slot_cond.entries,
                    (void *)m->slot_xbit, (void *)m->xslot_hash,
                    (void *)m->hash, (void *)m->young_hash,
                    m->nram ? (void *)m->ram[0].host : NULL,
                    m->nram ? (void *)m->ram[0].whint : NULL,
                    (void *)m->percpu[0].ijc, (void *)m->percpu[1].ijc,
                    (void *)m->percpu[2].ijc, (void *)m->percpu[3].ijc);
        }
    }
    {
        double tot = 0;
        for (int k = 0; k < 6; k++) tot += RATE(why[k]);
        /* How much of the interval the CPU thread actually ran: below 100% means the host took it away. */
        static double last_busy;
        thread_basic_info_data_t ti;
        mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
        mach_port_t self = mach_thread_self();
        if (thread_info(self, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS) {
            double busy = ti.user_time.seconds + ti.user_time.microseconds / 1e6 + ti.system_time.seconds +
                          ti.system_time.microseconds / 1e6;
            fprintf(stderr, "  cpu thread ran %.0f%% of the interval\n", 100 * (busy - last_busy) / dt);
            last_busy = busy;
        }
        {
            extern int hv_qos_base;
            double sum_pct = 0;
            fprintf(stderr, "  per-cpu host%%:");
            for (int i = 0; i < m->ncpus && i < HV_MAX_CPUS; i++) {
                mach_port_t t = i == 0 ? self : (mach_port_t)m->percpu[i].thread;
                uint64_t wfi_now = __atomic_load_n(&m->percpu[i].wfi_ticks, __ATOMIC_RELAXED);
                double wfi_pct = 100.0 * (double)(wfi_now - last_cpu_wfi[i]) / (double)(now - last_t);
                last_cpu_wfi[i] = wfi_now;
                if (!t) {
                    fprintf(stderr, " [%d] none(wfi%.0f%%)", i, wfi_pct);
                    continue;
                }
                thread_basic_info_data_t cti;
                mach_msg_type_number_t ccnt = THREAD_BASIC_INFO_COUNT;
                if (thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&cti, &ccnt) != KERN_SUCCESS) {
                    fprintf(stderr, " [%d] err(wfi%.0f%%)", i, wfi_pct);
                    continue;
                }
                double ut = cti.user_time.seconds + cti.user_time.microseconds / 1e6;
                double st = cti.system_time.seconds + cti.system_time.microseconds / 1e6;
                double du = last_cpu_u[i] > 0 || last_cpu_s[i] > 0 ? ut - last_cpu_u[i] : 0;
                double ds = last_cpu_u[i] > 0 || last_cpu_s[i] > 0 ? st - last_cpu_s[i] : 0;
                last_cpu_u[i] = ut;
                last_cpu_s[i] = st;
                double pct = 100.0 * (du + ds) / dt;
                sum_pct += pct;
                fprintf(stderr, " [%d] %.0f%%(u%.0f/s%.0f wfi%.0f%% r%d cu%d slp%d)",
                        i, pct, 100.0 * du / dt, 100.0 * ds / dt, wfi_pct,
                        (int)cti.run_state, (int)cti.cpu_usage, (int)cti.sleep_time);
            }
            fprintf(stderr, " sum=%.0f%% qos=%#x(base=%#x want=%d on=%d) thermal=%d\n",
                    sum_pct, (unsigned)qos_class_self(), (unsigned)hv_qos_base,
                    m->qos.apply, m->qos.on, hv_get_host_thermal_pressure());
        }
        if (m->ncpus > 1) {
            fprintf(stderr, "  cpus:");
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i])
                    fprintf(stderr, " [%d] %s el%u pc %llx", i, m->cpus[i]->off ? "off" : "on", m->cpus[i]->el,
                            (unsigned long long)m->cpus[i]->pc);
            fprintf(stderr, "\n");
        }
        mach_port_deallocate(mach_task_self(), self);
        fprintf(stderr, "  whole-TLB flushes/s: TLBI all here %.0f, TLBI all shared %.0f, SCTLR %.0f, TTBR1 %.0f, TCR %.0f, MAIR %.0f, range of all %.0f, requests overflowed %.0f\n",
                RATE(flush_why[0]), RATE(flush_why[1]), RATE(flush_why[2]), RATE(flush_why[3]), RATE(flush_why[4]), RATE(flush_why[5]),
                RATE(flush_why[6]), RATE(flush_why[7]));
        fprintf(stderr, "  TLBI all here/s by time since a TTBR0 change: <2us %.0f, <20us %.0f, <200us %.0f, later %.0f; left out %.0f (%.0f of them late); at",
                RATE(flush_after_switch[0]), RATE(flush_after_switch[1]), RATE(flush_after_switch[2]), RATE(flush_after_switch[3]), RATE(flush_skipped),
                RATE(flush_skipped_late));
        for (int i = 0; i < 8 && s->flush_pc[i].pc; i++) fprintf(stderr, " %llx x%llu", (unsigned long long)s->flush_pc[i].pc, (unsigned long long)s->flush_pc[i].n);
        fprintf(stderr, "\n");
        if (s->flush_checked)
            fprintf(stderr, "  switch-flush checks/s: %.0f, entries walked %.0f, found out of date %.0f (flushed), access flag only %.0f\n",
                    RATE(flush_checked), RATE(flush_check_entries), RATE(flush_check_bad), RATE(flush_check_af));
        fprintf(stderr, "  cache drops/s: full %.0f, ASID %.0f, user VA %.0f, kernel VA %.0f, code %.0f (whole user half %.0f [va_nlog %.0f rng_nlog %.0f rng_big %.0f rng_hits %.0f], filter full %.0f, big user range %.0f)\n", RATE(reset_why[0]),
                RATE(reset_why[1]), RATE(reset_why[2]), RATE(reset_why[3]), RATE(reset_why[4]), RATE(reset_why[5]),
                RATE(reset5_why[0]), RATE(reset5_why[1]), RATE(reset5_why[2]), RATE(reset5_why[3]), RATE(reset_why[6]), RATE(reset_why[7]));
        { /* block hash health + PA-alias duplication probe (informs share_aliases ROI) */
            uint64_t used = 0, stale = 0, maxlen = 0, sumsq = 0, total_blocks = 0;
            uint32_t worst = 0;
            int worst_young = 0;
            if (m->jit_ring_on) {
                for (uint32_t p = 0; p < m->ring.nparts; p++)
                    if (m->ring.parts[p].state != HV_RING_FREE) total_blocks += m->ring.parts[p].nblocks;
            } else {
                total_blocks = (uint64_t)(m->nblocks > 0 ? m->nblocks : 0);
            }
            for (uint32_t h = 0; h < HV_BLOCK_HASH; h++) {
                uint64_t len = 0;
                for (HvBlock *b = m->hash[h]; b; b = b->next) {
                    len++;
                    if (hv_block_ram(m, b)->page_gen[b->pg] != b->gen) stale++;
                }
                if (len) used++;
                sumsq += len * len;
                if (len > maxlen) maxlen = len, worst = h, worst_young = 0;
            }
            if (m->jit_gen_on) {
                total_blocks += m->young_nblocks;
                for (uint32_t h = 0; h < HV_YOUNG_BLOCK_HASH; h++) {
                    uint64_t len = 0;
                    for (HvBlock *b = m->young_hash[h]; b; b = b->next) {
                        len++;
                        if (hv_block_ram(m, b)->page_gen[b->pg] != b->gen) stale++;
                    }
                    if (len) used++;
                    sumsq += len * len;
                    if (len > maxlen) maxlen = len, worst = h, worst_young = 1;
                }
            }
            fprintf(stderr, "  block hash: %llu buckets used, %llu stale blocks, max chain %llu, mean walk %.1f\n",
                    (unsigned long long)used, (unsigned long long)stale, (unsigned long long)maxlen,
                    total_blocks ? (double)sumsq / total_blocks : 0.0);
            if (m->jit_ring_on) {
                uint64_t ring_used = 0, ring_live_parts = 0, ring_young = 0, ring_ten = 0, ring_dead = 0;
                for (uint32_t p = 0; p < m->ring.nparts; p++) {
                    const HvRingPart *rp = &m->ring.parts[p];
                    if (rp->state == HV_RING_FREE) continue;
                    ring_live_parts++;
                    ring_used += rp->used;
                    ring_dead += rp->dead_blocks;
                    if (rp->gen_kind == HV_RING_YOUNG) ring_young++;
                    else ring_ten++;
                }
                fprintf(stderr, "  ring: %llu/%u parts live (%llu young, %llu tenured), %.1f/%u MB, dead %llu, evicts=%llu(hole=%llu age=%llu young=%llu lru=%llu) prom=%llu churn_ovw=%llu\n",
                        (unsigned long long)ring_live_parts, m->ring.nparts,
                        (unsigned long long)ring_young, (unsigned long long)ring_ten,
                        (double)ring_used * 4.0 / (1 << 20), m->ring.nparts * m->ring.part_chunks,
                        (unsigned long long)ring_dead,
                        (unsigned long long)s->ring_evicts, (unsigned long long)s->ring_evict_hole,
                        (unsigned long long)s->ring_evict_age, (unsigned long long)s->ring_evict_young,
                        (unsigned long long)s->ring_evict_lru, (unsigned long long)s->promoted_blocks,
                        (unsigned long long)s->churn_overwritten);
            }
            { /* Measure how many live blocks share the same (pa, flags) under different VAs. */
                enum { ALIAS_BITS = 21, ALIAS_SZ = 1u << ALIAS_BITS };
                uint64_t *seen_pf = calloc(ALIAS_SZ, sizeof *seen_pf);
                if (seen_pf) {
                    uint64_t live_cnt = 0, dup_cnt = 0;
                    for (uint32_t h = 0; h < HV_BLOCK_HASH; h++) {
                        for (HvBlock *b = m->hash[h]; b; b = b->next) {
                            if (hv_block_ram(m, b)->page_gen[b->pg] != b->gen) continue;
                            live_cnt++;
                            uint64_t key = ((b->pa >> 2) << 8) | (uint64_t)(b->flags & 0xffu) | (1ull << 63);
                            uint32_t slot = (uint32_t)(((b->pa >> 2) * 0x9e3779b97f4a7c15ull ^ (uint64_t)b->flags * 0xbf58476d1ce4e5b9ull) >> (64 - ALIAS_BITS));
                            for (uint32_t k = 0; k < 16; k++) {
                                uint32_t idx = (slot + k) & (ALIAS_SZ - 1u);
                                if (!seen_pf[idx]) { seen_pf[idx] = key; break; }
                                if (seen_pf[idx] == key) { dup_cnt++; break; }
                            }
                        }
                    }
                    if (live_cnt)
                        fprintf(stderr, "  alias-probe: %llu live blocks, %llu dup (pa,flags) (%.1f%%)\n",
                                (unsigned long long)live_cnt, (unsigned long long)dup_cnt,
                                100.0 * (double)dup_cnt / (double)live_cnt);
                    free(seen_pf);
                }
            }
            int k = 0;
            for (HvBlock *b = worst_young ? m->young_hash[worst] : m->hash[worst]; b && k < 6; b = b->next, k++)
                fprintf(stderr, "    worst: va %llx pa %llx flags %x gen %u/%u\n", (unsigned long long)b->va,
                        (unsigned long long)b->pa, b->flags, b->gen, hv_block_ram(m, b)->page_gen[b->pg]);
        }
        {
            double tw = RATE(words_inline) + RATE(words_ool) + RATE(words_pool) + 1e-9;
            fprintf(stderr, "  code words: inline %.0f%% out of line %.0f%% literals %.0f%%\n", 100 * RATE(words_inline) / tw,
                    100 * RATE(words_ool) / tw, 100 * RATE(words_pool) / tw);
            double ow = RATE(ool_words[0]) + RATE(ool_words[1]) + RATE(ool_words[2]) +
                        RATE(ool_words[3]) + RATE(ool_words[4]) + RATE(ool_words[5]);
            if (ow > 0)
                fprintf(stderr, "  ool words: group_copy %.0f%% ool_group %.0f%% ool_slow %.0f%% ool_exit %.0f%% ool_sys %.0f%% inline_cold %.0f%% (group slow exits %.0f/s)\n",
                        100 * RATE(ool_words[0]) / ow, 100 * RATE(ool_words[1]) / ow, 100 * RATE(ool_words[2]) / ow,
                        100 * RATE(ool_words[3]) / ow, 100 * RATE(ool_words[4]) / ow, 100 * RATE(ool_words[5]) / ow,
                        RATE(group_slow_exits));
            if (s->group_slow_exits != last.group_slow_exits || s->group_demoted[0] != last.group_demoted[0] ||
                s->group_demoted[1] != last.group_demoted[1] || s->group_demoted[2] != last.group_demoted[2]) {
                fprintf(stderr, "  group slow/s: cross_page %.0f last_15B %.0f walk_fault %.0f tag_invalid %.0f no_refill %.0f (demoted: %.0f patched, %.0f relay, %.0f hash-only)\n",
                        RATE(group_slow_why[0]), RATE(group_slow_why[1]), RATE(group_slow_why[2]),
                        RATE(group_slow_why[3]), RATE(group_slow_why[4]),
                        RATE(group_demoted[0]), RATE(group_demoted[1]), RATE(group_demoted[2]));
                if (s->group_slow_at[0].pc) {
                    static const char *const gs_why_name[5] = {"xpage", "end15", "fault", "tag", "noref"};
                    fprintf(stderr, "  group slow sample:");
                    for (int i = 0; i < 8 && s->group_slow_at[i].pc; i++)
                        fprintf(stderr, " pc=0x%llx(EL%u) span=%u why=%s x%llu",
                                (unsigned long long)s->group_slow_at[i].pc,
                                (unsigned)s->group_slow_at[i].el,
                                (unsigned)s->group_slow_at[i].span,
                                gs_why_name[s->group_slow_at[i].why < 5 ? s->group_slow_at[i].why : 4],
                                (unsigned long long)s->group_slow_at[i].hits);
                    fprintf(stderr, "\n");
                    memset(s->group_slow_at, 0, sizeof s->group_slow_at);
                }
            }
            double iw = RATE(icold_words[0]) + RATE(icold_words[1]) + RATE(icold_words[2]) + RATE(icold_words[3]);
            if (iw > 0)
                fprintf(stderr, "  inline_cold: branch_stub %.0f%% ijc_miss %.0f%% ret_miss %.0f%% hoist %.0f%%\n",
                        100 * RATE(icold_words[0]) / iw, 100 * RATE(icold_words[1]) / iw,
                        100 * RATE(icold_words[2]) / iw, 100 * RATE(icold_words[3]) / iw);
            double ncw = RATE(ool_slow_nc[0]) + RATE(ool_slow_nc[1]) + RATE(ool_slow_nc[2]) +
                         RATE(ool_slow_nc[3]) + RATE(ool_slow_nc[4]);
            if (ncw > 0)
                fprintf(stderr, "  ool_slow nc: %.0f/s (%.0f%% of ool_slow) no_refill %.0f%% addr_reload %.0f%% delta_join %.0f%% rflags_mm %.0f%% other %.0f%%\n",
                        ncw, 100 * ncw / (RATE(ool_words[2]) + 1e-9),
                        100 * RATE(ool_slow_nc[0]) / ncw, 100 * RATE(ool_slow_nc[1]) / ncw,
                        100 * RATE(ool_slow_nc[2]) / ncw, 100 * RATE(ool_slow_nc[3]) / ncw,
                        100 * RATE(ool_slow_nc[4]) / ncw);
        }
        fprintf(stderr, "  new code pages %.0f/s; waits: tlbi acks %.0f/s %.1f%%, device lock %.0f/s %.1f%%, translation lock %.0f/s %.1f%% (of one CPU)\n",
                RATE(code_protects), RATE(syncs), RATE(sync_ticks) / 240000.0, RATE(dev_waits), RATE(dev_wait_ticks) / 240000.0,
                RATE(tr_waits), RATE(tr_wait_ticks) / 240000.0);
        fprintf(stderr, "  smc fine/s: writes skipped %.0f, page invalidations %.0f, translations discarded (raced a write) %.0f, race bails %.0f\n",
                RATE(smc_fine_skips), RATE(smc_fine_hits), RATE(smc_xlate_races), RATE(smc_race_bails));
        if (s->smc_skip_at[0].pa_chunk) {
            fprintf(stderr, "  smc skip sample (1/256):");
            for (int i = 0; i < 8 && s->smc_skip_at[i].pa_chunk; i++) {
                fprintf(stderr, " pa=0x%llx(+0x%llx) mask=0x%llx pc=0x%llx(EL%u) x%llu",
                        (unsigned long long)(s->smc_skip_at[i].pa_chunk & ~0x3fffull),
                        (unsigned long long)(s->smc_skip_at[i].pa_chunk & 0x3fffu),
                        (unsigned long long)s->smc_skip_at[i].mask,
                        (unsigned long long)s->smc_skip_at[i].pc,
                        (unsigned)s->smc_skip_at[i].el,
                        (unsigned long long)s->smc_skip_at[i].hits);
            }
            fprintf(stderr, "\n");
            memset(s->smc_skip_at, 0, sizeof s->smc_skip_at);
        }
        {
            double l = RATE(syncs) + 1e-9;
            fprintf(stderr, "  tlbi ack waits by length/s: <10us %.0f (%.1f%%), <100us %.0f (%.1f%%), <1ms %.0f (%.1f%%), longer %.0f (%.1f%%); "
                            "at 100 us the CPU waited for was: off a core %.0f, on one %.0f (mid walk %.0f, mid cache fill %.0f)\n",
                    RATE(sync_len[0]), RATE(sync_len_ticks[0]) / 240000.0, RATE(sync_len[1]), RATE(sync_len_ticks[1]) / 240000.0,
                    RATE(sync_len[2]), RATE(sync_len_ticks[2]) / 240000.0, RATE(sync_len[3]), RATE(sync_len_ticks[3]) / 240000.0,
                    RATE(sync_probe[0]), RATE(sync_probe[1]), RATE(sync_probe[2]), RATE(sync_probe[3]));
            fprintf(stderr, "  at 1 ms the CPU waited for was/s: running %.1f, translating %.1f, in a helper %.1f, waiting for acks %.1f, at the flush barrier %.1f, off a core %.1f\n",
                    RATE(sync_phase[0]), RATE(sync_phase[1]), RATE(sync_phase[2]), RATE(sync_phase[3]), RATE(sync_phase[4]), RATE(sync_phase[5]));
            (void)l;
        }
        fprintf(stderr, "  light lookups failed/s: odd %.0f, filters full %.0f, no mapping %.0f, no block yet %.0f; walked %.0fK/s\n",
                RATE(light_fail[0]), RATE(light_fail[1]), RATE(light_fail[2]), RATE(light_fail[3]), RATE(light_walks) / 1e3);
        fprintf(stderr, "  big user-range TLBIs/s: %.0f TLB only in the range, %.0f with no cached targets to drop; big kernel ranges %.0f\n",
                RATE(tlb_range_flushes), RATE(range_spared), RATE(kernel_ranges));
        fprintf(stderr, "  whole branch-cache drops/s: user half %.0f, kernel half %.0f, a process's by TLBI ASID %.0f, by a range of 64 MB+ %.0f\n",
                RATE(ijc_reset_kind[0]), RATE(ijc_reset_kind[1]), RATE(ijc_reset_kind[2]), RATE(ijc_reset_kind[3]));
        fprintf(stderr, "  code changes/s: no cached target into the page %.0f, that VA page's targets dropped %.0f, all dropped %.0f\n",
                RATE(code_ijc[0]), RATE(code_ijc[1]), RATE(code_ijc[2]));
        fprintf(stderr, "  TLBIs left to other CPUs/s: raced %.0f, every address space's cached targets %.0f, big range %.0f, ASID or all %.0f\n",
                RATE(posted_kind[0]), RATE(posted_kind[3]), RATE(posted_kind[1]), RATE(posted_kind[2]));
        fprintf(stderr, "  remote drop races/s: walking %.0f, filling %.0f, during %.0f; walks of other pages let through %.0f\n", RATE(race_kind[0]), RATE(race_kind[1]), RATE(race_kind[2]),
                RATE(race_other_page));
        {
            static const char *kn[16] = {"copy", "pcrel", "branch", "branch-reg", "eret", "literal", "memory", "prefetch",
                                         "exception", "sysreg", "sys", "barrier", "wait", "pac", "undef", "?"};
            uint64_t ti = 0, tw = 0;
            for (int k = 0; k < 16; k++) ti += s->kind_insns[k] - last.kind_insns[k], tw += s->kind_words[k] - last.kind_words[k];
            if (ti) {
                fprintf(stderr, "  inline words per insn %.2f:", (double)tw / ti);
                for (int k = 0; k < 16; k++) {
                    uint64_t i = s->kind_insns[k] - last.kind_insns[k], w = s->kind_words[k] - last.kind_words[k];
                    if (i * 200 >= ti) fprintf(stderr, " %s %.0f%%x%.1f", kn[k], 100.0 * i / ti, (double)w / i);
                }
                fprintf(stderr, "\n");
            }
        }
        fprintf(stderr, "  user light fills: shared region %.0fK/s, elsewhere %.0fK/s\n", RATE(light_region[0]) / 1e3, RATE(light_region[1]) / 1e3);
        fprintf(stderr, "  code-page protects/s: none %.0f, one entry %.0f, whole-TLB scans %.0f\n", RATE(protect_kind[0]),
                RATE(protect_kind[1]), RATE(protect_kind[2]));
        fprintf(stderr, "  fast resume refused/s: state %.0f, exit request %.0f, interrupt %.0f, timer %.0f, not cached %.0f\n", RATE(fr_fail[0]),
                RATE(fr_fail[1]), RATE(fr_fail[2]), RATE(fr_fail[3]), RATE(fr_fail[4]));
        fprintf(stderr, "  WFE waits in place %.0f/s; exits chained as placed %.0f/s; SVC/ERET resumed in place %.0f/s\n", RATE(wfe_waits),
                RATE(chained_early), RATE(fast_resumes));
        if (s->hle_matched || s->hle_hits || s->hle_bails) {
            double hle_hit_rate = 0;
            for (int k = 0; k < HV_HLE_COUNT; k++) hle_hit_rate += RATE(hle_hits_id[k]);
            fprintf(stderr, "  HLE: %llu matched, %llu installed, hits %.0f/s (mm %.0f bz %.0f ms %.0f mc %.0f sl %.0f sc %.0f sn %.0f sln %.0f mch %.0f pat %.0f lc %.0f bc %.0f crc %.0f adl %.0f z %.0f comp %.0f math %.0f), bails %.0f/s\n",
                    (unsigned long long)s->hle_matched, (unsigned long long)s->hle_installed, hle_hit_rate,
                    RATE(hle_hits_id[0]), RATE(hle_hits_id[1]), RATE(hle_hits_id[2]), RATE(hle_hits_id[3]), RATE(hle_hits_id[4]),
                    RATE(hle_hits_id[5]), RATE(hle_hits_id[6]), RATE(hle_hits_id[7]), RATE(hle_hits_id[8]),
                    RATE(hle_hits_id[9]) + RATE(hle_hits_id[10]) + RATE(hle_hits_id[11]),
                    RATE(hle_hits_id[12]),
                    RATE(hle_hits_id[13]),
                    RATE(hle_hits_id[14]) + RATE(hle_hits_id[15]),
                    RATE(hle_hits_id[16]) + RATE(hle_hits_id[17]),
                    RATE(hle_hits_id[18]) + RATE(hle_hits_id[19]),
                    RATE(hle_hits_id[20]) + RATE(hle_hits_id[21]),
                    RATE(hle_hits_id[22]) + RATE(hle_hits_id[23]) + RATE(hle_hits_id[24]) + RATE(hle_hits_id[25]) +
                    RATE(hle_hits_id[26]) + RATE(hle_hits_id[27]) + RATE(hle_hits_id[28]) + RATE(hle_hits_id[29]) +
                    RATE(hle_hits_id[30]) + RATE(hle_hits_id[31]) + RATE(hle_hits_id[32]) + RATE(hle_hits_id[33]) + RATE(hle_hits_id[34]),
                    RATE(hle_bails));
            if (s->hle_rt_mem_installed[0] || s->hle_rt_mem_installed[1] || s->hle_rt_mem_installed[2] ||
                s->hle_rt_mem_installed[3] || s->hle_rt_mem_installed[4])
                fprintf(stderr, "  HLE inline installed: mm %llu, bz %llu, ms %llu, mc %llu, sl %llu\n",
                        (unsigned long long)s->hle_rt_mem_installed[0], (unsigned long long)s->hle_rt_mem_installed[1],
                        (unsigned long long)s->hle_rt_mem_installed[2], (unsigned long long)s->hle_rt_mem_installed[3],
                        (unsigned long long)s->hle_rt_mem_installed[4]);
        }
        {
            uint64_t rh[5] = {0}, rb[5] = {0};
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i])
                    for (int j = 0; j < 5; j++) {
                        rh[j] += m->cpus[i]->rt_hits[j];
                        rb[j] += m->cpus[i]->rt_bails[j];
                    }
            if (s->hle_rt_installed[0] || s->hle_rt_installed[1] || s->hle_rt_installed[2] || s->hle_rt_installed[3] || s->hle_rt_installed[4] ||
                rh[0] || rh[1] || rh[2] || rh[3] || rh[4] || rb[0] || rb[1] || rb[2] || rb[3] || rb[4])
                fprintf(stderr, "  runtime inline installed: msgSend %llu, objc_retain %llu, objc_release %llu, swift_retain %llu, swift_release %llu; "
                                "hits/s: msgSend %.0f, objc_retain %.0f, objc_release %.0f, swift_retain %.0f, swift_release %.0f; "
                                "bails/s: msgSend %.0f, objc_retain %.0f, objc_release %.0f, swift_retain %.0f, swift_release %.0f\n",
                        (unsigned long long)s->hle_rt_installed[0], (unsigned long long)s->hle_rt_installed[1],
                        (unsigned long long)s->hle_rt_installed[2], (unsigned long long)s->hle_rt_installed[3],
                        (unsigned long long)s->hle_rt_installed[4],
                        (double)(rh[0] - last_rt_hits[0]) / dt, (double)(rh[1] - last_rt_hits[1]) / dt,
                        (double)(rh[2] - last_rt_hits[2]) / dt, (double)(rh[3] - last_rt_hits[3]) / dt,
                        (double)(rh[4] - last_rt_hits[4]) / dt,
                        (double)(rb[0] - last_rt_bails[0]) / dt, (double)(rb[1] - last_rt_bails[1]) / dt,
                        (double)(rb[2] - last_rt_bails[2]) / dt, (double)(rb[3] - last_rt_bails[3]) / dt,
                        (double)(rb[4] - last_rt_bails[4]) / dt);
            for (int j = 0; j < 5; j++) last_rt_hits[j] = rh[j], last_rt_bails[j] = rb[j];
            if (m->hle_rt_stats) {
                static const char *const slot_name[5] = {"msgSend", "objc_retain", "objc_release", "swift_retain", "swift_release"};
                static const char *const why_name[5][8] = {
                    {"nil", "tagged", "tlb", "isa", "bad_bkt", "empty", "full", "bad_imp"},
                    {"tlb_obj", "raw_isa", "side", "rc0", "rc_ovf", "tlb_cls", "no_drr", "cas"},
                    {"tlb_obj", "raw_isa", "side", "rc<2", "r4", "tlb_cls", "no_drr", "cas"},
                    {"swiz", "tlb_sw", "bad_ptr", "tlb_rc", "slow_rc", "rc_lim", "cas", "r7"},
                    {"swiz", "tlb_sw", "bad_ptr", "tlb_rc", "slow_rc", "rc_lim", "cas", "r7"},
                };
                int any = 0;
                for (int j = 0; j < 5; j++)
                    for (int w = 0; w < 8; w++)
                        if (s->rt_bail_why[j][w] != last_rt_bail_why[j][w]) any = 1;
                if (any) {
                    fprintf(stderr, "  runtime bail why/s:");
                    for (int j = 0; j < 5; j++) {
                        int first = 1;
                        for (int w = 0; w < 8; w++) {
                            uint64_t d = s->rt_bail_why[j][w] - last_rt_bail_why[j][w];
                            if (!d) continue;
                            if (first) fprintf(stderr, " %s[", slot_name[j]), first = 0;
                            else fprintf(stderr, " ");
                            fprintf(stderr, "%s=%.0f", why_name[j][w], (double)d / dt);
                            last_rt_bail_why[j][w] = s->rt_bail_why[j][w];
                        }
                        if (!first) fprintf(stderr, "]");
                    }
                    fprintf(stderr, "\n");
                }
                static const char *const samp_name[4] = {"ret.raw", "ret.nodrr", "rel.raw", "rel.nodrr"};
                for (int b = 0; b < 4; b++) {
                    struct { uint64_t isa, aux, obj, lr; uint32_t n; char cls[32]; } agg[16];
                    int nagg = 0;
                    for (int k = 0; k < 16; k++) {
                        uint64_t isa = s->rt_bail_samp[b][k].isa;
                        uint64_t aux = s->rt_bail_samp[b][k].aux;
                        uint64_t obj = s->rt_bail_samp[b][k].obj;
                        uint64_t lr = s->rt_bail_samp[b][k].lr;
                        if (!isa && !obj && !lr) continue;
                        s->rt_bail_samp[b][k].isa = 0;
                        s->rt_bail_samp[b][k].aux = 0;
                        s->rt_bail_samp[b][k].obj = 0;
                        s->rt_bail_samp[b][k].lr = 0;
                        int found = -1;
                        uint64_t cls_key = (isa & 1) ? (((isa >> 3) & ((1ull << 44) - 1)) << 3) : (isa & 0x00007ffffffffff8ull);
                        uint64_t key_isa = (b & 1) ? cls_key : isa;
                        for (int a = 0; a < nagg; a++) {
                            uint64_t a_cls = (agg[a].isa & 1) ? (((agg[a].isa >> 3) & ((1ull << 44) - 1)) << 3) : (agg[a].isa & 0x00007ffffffffff8ull);
                            uint64_t a_isa = (b & 1) ? a_cls : agg[a].isa;
                            if (a_isa == key_isa && agg[a].aux == aux) { found = a; break; }
                        }
                        if (found >= 0) { agg[found].n++; continue; }
                        agg[nagg].isa = isa; agg[nagg].aux = aux; agg[nagg].obj = obj; agg[nagg].lr = lr; agg[nagg].n = 1;
                        objc_cls_name_el0(cpu, cls_key, agg[nagg].cls);
                        /* Learn verified bare-RET raw_isa classes for objc_retain (b==0) / objc_release (b==2). */
                        if ((b == 0 || b == 2) && (isa & 1) == 0)
                            rt_noop_try_learn(cpu, b == 2 ? 1 : 0, isa);
                        nagg++;
                    }
                    if (!nagg) continue;
                    fprintf(stderr, "  rt bail samp %s:", samp_name[b]);
                    for (int a = 0; a < nagg && a < 8; a++) {
                        uint64_t cls_va = (agg[a].isa & 1) ? (((agg[a].isa >> 3) & ((1ull << 44) - 1)) << 3) : (agg[a].isa & 0x00007ffffffffff8ull);
                        fprintf(stderr, " [x%u isa=%#llx cls=%#llx",
                                agg[a].n, (unsigned long long)agg[a].isa, (unsigned long long)cls_va);
                        if (agg[a].cls[0]) fprintf(stderr, "(%s)", agg[a].cls);
                        fprintf(stderr, " aux=%#llx lr=%#llx]",
                                (unsigned long long)agg[a].aux, (unsigned long long)agg[a].lr);
                    }
                    fprintf(stderr, "\n");
                }
                /* Re-verify learned no-op classes if still in cpu0's cache; log active entries. */
                int any_noop = rt_noop_reverify(cpu);
                if (any_noop) {
                    fprintf(stderr, "  rt noop cls:");
                    for (int is_rel = 0; is_rel < 2; is_rel++) {
                        fprintf(stderr, " %s=[", is_rel ? "rel" : "ret");
                        int first = 1;
                        for (int ns = 0; ns < 8; ns++) {
                            uint64_t v = __atomic_load_n(&s->rt_noop_cls[is_rel][ns], __ATOMIC_RELAXED);
                            if (!v) continue;
                            char cname[32];
                            objc_cls_name_el0(cpu, v, cname);
                            fprintf(stderr, "%s%#llx(%s)", first ? "" : " ", (unsigned long long)v, cname[0] ? cname : "?");
                            first = 0;
                        }
                        fprintf(stderr, "]");
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
        fprintf(stderr, "  exit requests/s: TLBI posts %.0f, wakes %.0f (of them device work %.0f), kick all %.0f, own %.0f\n",
                RATE(kick_src[0]), RATE(kick_src[1]), RATE(kick_src[3]), RATE(kick_src[2]), RATE(kick_src[4]));
        fprintf(stderr, "  light refills %.0fK/s (L1->L2 %.0fK/s), light branch-cache fills %.0fK/s, chained to other pages %.0f/s\n", RATE(refills) / 1e3,
                RATE(l1_l2_hits) / 1e3, RATE(ijc_light) / 1e3, RATE(xchained));
        fprintf(stderr, "  process switches: %.0f/s saved, %.0f/s restored, %.0f/s dropped by a TLBI (%.0f entries each)\n", RATE(stash_saves), RATE(stash_hits), RATE(stash_stale),
                s->stash_hits - last.stash_hits ? (double)(s->stash_entries - last.stash_entries) / (s->stash_hits - last.stash_hits) : 0.0);
        if (s->shared_keeps != last.shared_keeps || s->shared_bad != last.shared_bad || s->shared_stash_restores != last.shared_stash_restores)
            fprintf(stderr, "  shared tables kept live: %.0f switches/s (%.0f entries each), stash restored %.0f/s (%.0f entries each), %.0f checks found one stale\n", RATE(shared_keeps),
                    s->shared_keeps - last.shared_keeps ? (double)(s->shared_kept - last.shared_kept) / (s->shared_keeps - last.shared_keeps) : 0.0,
                    RATE(shared_stash_restores),
                    s->shared_stash_restores - last.shared_stash_restores ? (double)(s->shared_stash_entries - last.shared_stash_entries) / (s->shared_stash_restores - last.shared_stash_restores) : 0.0,
                    (double)(s->shared_bad - last.shared_bad));
        if (s->shared_ijc_hits != last.shared_ijc_hits || s->shared_ijc_misses != last.shared_ijc_misses) {
            int priv_chunks = 0, conf_chunks = 0, active_groups = 0;
            if (m->ncpus && m->cpus[0] && m->cpus[0]->pc_state) {
                HvPerCpu *p0 = m->cpus[0]->pc_state;
                for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++)
                    if (p0->shared_ijc[g].valid) {
                        active_groups++;
                        priv_chunks += __builtin_popcountll(p0->shared_ijc[g].priv[0]) + __builtin_popcountll(p0->shared_ijc[g].priv[1]);
                        conf_chunks += __builtin_popcountll(p0->shared_ijc[g].confirmed[0]) + __builtin_popcountll(p0->shared_ijc[g].confirmed[1]);
                    }
            }
            fprintf(stderr, "  shared IJC switches: %.0f/s shared, %.0f/s private fallback (priv skips %.0f/s, range drops %.0f/s, sr skipped %.0f/s; cpu0: %d groups, %d conf/%d priv chunks)\n",
                    RATE(shared_ijc_hits), RATE(shared_ijc_misses), RATE(shared_ijc_priv_skips), RATE(shared_ijc_range_drops), RATE(sr_flush_skipped),
                    active_groups, conf_chunks, priv_chunks);
        }
        fprintf(stderr, "  tlb misses K/s: el0 empty %.0f el0 conflict %.0f el1 empty %.0f el1 conflict %.0f\n",
                RATE(tlb_miss_kind[0]) / 1e3, RATE(tlb_miss_kind[1]) / 1e3, RATE(tlb_miss_kind[2]) / 1e3, RATE(tlb_miss_kind[3]) / 1e3);
        fprintf(stderr, "  slow mem causes K/s: mmio %.0f code-page write %.0f page end %.0f tlb miss %.0f other %.0f entry-but-tag %.0f\n",
                RATE(slow_why[0]) / 1e3, RATE(slow_why[1]) / 1e3, RATE(slow_why[2]) / 1e3, RATE(slow_why[3]) / 1e3,
                RATE(slow_why[4]) / 1e3, RATE(slow_why[5]) / 1e3);
        fprintf(stderr, "  slow mem on pages mapped under 16 KB: %.0fK/s; at (MB, el)", RATE(small_pages) / 1e3);
        for (int i = 0; i < 8 && s->small_at[i].mb; i++)
            fprintf(stderr, " %llx/%d x%llu", (unsigned long long)(s->small_at[i].mb >> 1), (int)(s->small_at[i].mb & 1), (unsigned long long)s->small_at[i].n);
        fprintf(stderr, "\n");
        fprintf(stderr, "  slow mem K/s: single %.0f pair %.0f literal %.0f ldra %.0f ordered %.0f excl %.0f cas %.0f casp %.0f atomic %.0f vec %.0f/%.0f\n",
                RATE(slow_kind[0]) / 1e3, RATE(slow_kind[1]) / 1e3, RATE(slow_kind[2]) / 1e3, RATE(slow_kind[3]) / 1e3,
                RATE(slow_kind[4]) / 1e3, RATE(slow_kind[5]) / 1e3, RATE(slow_kind[6]) / 1e3, RATE(slow_kind[7]) / 1e3,
                RATE(slow_kind[8]) / 1e3, RATE(slow_kind[9]) / 1e3, RATE(slow_kind[10]) / 1e3);
        fprintf(stderr, "  ijc fills into: empty %.0fK/s, live other salt %.0fK/s, dead salt %.0fK/s, same salt %.0fK/s (dead_w0: drop %.0fK/s, kept_w1 %.0fK/s)\n",
                RATE(fill_kind[0]) / 1e3, RATE(fill_kind[1]) / 1e3, RATE(fill_kind[3]) / 1e3, RATE(fill_kind[2]) / 1e3,
                RATE(ijc_dead_w0[0]) / 1e3, RATE(ijc_dead_w0[1]) / 1e3);
        fprintf(stderr, "  light fills into: empty %.0fK/s, live other salt %.0fK/s, dead salt %.0fK/s, same salt %.0fK/s\n",
                RATE(light_kind[0]) / 1e3, RATE(light_kind[1]) / 1e3, RATE(light_kind[3]) / 1e3, RATE(light_kind[2]) / 1e3);
        if (m->cpus[0] && m->percpu[0].ijc) {
            HvPerCpu *p0 = &m->percpu[0];
            HvCpu *c0 = m->cpus[0];
            uint32_t used = __atomic_load_n(&p0->ijc_tables_used, __ATOMIC_RELAXED);
            const uint32_t sets = 1u << (HV_IJC_BITS - 1);
            const uint32_t step = 32u;
            const uint32_t samples = sets / step;
            fprintf(stderr, "  ijc0 occ (non-empty/live w0/w1):");
            for (int t = 0; t < HV_IJC_TABLES; t++) {
                if (!(used & (1u << t))) continue;
                const uint64_t *tab = p0->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
                uint32_t n0 = 0, n1 = 0, l0 = 0, l1 = 0;
                int kern = t & 1;
                uint64_t kgen = __atomic_load_n(&c0->kernel_gen, __ATOMIC_RELAXED);
                for (uint32_t s_i = 0; s_i < sets; s_i += step) {
                    uint64_t t0 = __atomic_load_n(&tab[s_i * 4], __ATOMIC_RELAXED);
                    uint64_t t1 = __atomic_load_n(&tab[s_i * 4 + 2], __ATOMIC_RELAXED);
                    if (t0) {
                        n0++;
                        uint32_t cid = (uint32_t)(t0 >> 48);
                        int live = kern ? (cid ^ 0xffffu) == kgen : (cid && __atomic_load_n(&c0->asid_cid[__atomic_load_n(&c0->cid_asid[cid], __ATOMIC_RELAXED)], __ATOMIC_RELAXED) == cid);
                        if (!kern && !live && cid)
                            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                                uint16_t scid = __atomic_load_n(&p0->shared_ijc[g].cid, __ATOMIC_RELAXED);
                                if (scid && cid == scid) { live = 1; break; }
                            }
                        if (live) l0++;
                    }
                    if (t1) {
                        n1++;
                        uint32_t cid = (uint32_t)(t1 >> 48);
                        int live = kern ? (cid ^ 0xffffu) == kgen : (cid && __atomic_load_n(&c0->asid_cid[__atomic_load_n(&c0->cid_asid[cid], __ATOMIC_RELAXED)], __ATOMIC_RELAXED) == cid);
                        if (!kern && !live && cid)
                            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                                uint16_t scid = __atomic_load_n(&p0->shared_ijc[g].cid, __ATOMIC_RELAXED);
                                if (scid && cid == scid) { live = 1; break; }
                            }
                        if (live) l1++;
                    }
                }
                fprintf(stderr, " t%d=%.0f/%.0f%%(live %.0f/%.0f%%)", t,
                        100.0 * n0 / samples, 100.0 * n1 / samples,
                        100.0 * l0 / samples, 100.0 * l1 / samples);
            }
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "  misses at: RET %.0fK/s, BR/BLR %.0fK/s, B/BL %.0fK/s, conditional %.0fK/s, MSR %.0fK/s, other %.0fK/s, unknown %.0fK/s\n",
                RATE(miss_kind[0]) / 1e3, RATE(miss_kind[1]) / 1e3, RATE(miss_kind[2]) / 1e3, RATE(miss_kind[3]) / 1e3,
                RATE(miss_kind[4]) / 1e3, RATE(miss_kind[5]) / 1e3, RATE(miss_kind[6]) / 1e3);
        fprintf(stderr, "  entries %.2fM/s: chain fill %.0f%%, kick %.0f%%, exception/sysreg %.0f%%, interrupt %.0f%%, cached target %.0f%%, cache miss %.0f%%\n",
                tot / 1e6, 100 * RATE(why[0]) / tot, 100 * RATE(why[1]) / tot, 100 * RATE(why[2]) / tot,
                100 * RATE(why[3]) / tot, 100 * RATE(why[4]) / tot, 100 * RATE(why[5]) / tot);
    }
#undef RATE
    if (m->prof) print_profile(m);
    /* The five busiest system registers or SYS operations (reads + writes) this interval. */
    for (int k = 0; k < 14; k++) {
        uint64_t best = 0;
        uint32_t bi = 0;
        for (uint32_t r = 0; r < 65536; r++) {
            uint64_t n = (reg_hist[r] & 0xffffffff) + (reg_hist[r] >> 32);
            if (n > best) best = n, bi = r;
        }
        if (!best) break;
        fprintf(stderr, "   S%u_%u_C%u_C%u_%u: %.0f reads %.0f writes/sys per s\n", bi >> 14, (bi >> 11) & 7, (bi >> 7) & 15,
                (bi >> 3) & 15, bi & 7, (double)(reg_hist[bi] & 0xffffffff) / dt, (double)(reg_hist[bi] >> 32) / dt);
        reg_hist[bi] = 0;
    }
    memset(reg_hist, 0, sizeof reg_hist);
    last = *s;
    last.blocks = total_blocks;
    last_t = now;
    hv_fp_enter(cpu);
}

/* Fill the slot of the chainable exit a block just left through, so it jumps
   straight to b next time. Chains never need undoing: both blocks are in the
   same 16 KB page, so when that page's code is invalidated the stale blocks are
   only reachable from each other, and the exit_req check before every chained
   jump gets a block that just wrote its own page back to the dispatcher. */
static inline int jit_ptr_in_use(const HvMachine *m, const uint32_t *p) {
    if (!p || p < m->jit.base) return 0;
    size_t off = (size_t)(p - m->jit.base);
    if (off < m->jit.used) return 1;
    return m->jit_gen_on && off >= m->jit.nursery_base && off < m->jit.nursery_base + m->jit.nursery_used;
}

static void chain(HvMachine *m, uint64_t *slot, HvBlock *b) {
    uint32_t idx = (uint32_t)(slot - m->slots);
    uint32_t *bcode = hv_block_code(m, b);
    uint32_t src_p = 0, dst_p = 0;
    int cross_part = 0;
    /* One-way chaining invariant in legacy 2-gen mode; in ring mode record incoming cross-part edge. */
    if (m->jit_ring_on) {
        src_p = hv_ring_part_of_slot(m, idx);
        dst_p = hv_ring_part_of_code(m, bcode);
        cross_part = (src_p < m->ring.nparts && dst_p < m->ring.nparts && src_p != dst_p);
    } else if (m->jit_gen_on && hv_slot_is_tenured(m, idx) && !hv_block_is_tenured(b)) {
        return;
    }
    uint32_t *site = hv_jit_metadata_get(m, &m->slot_site, idx);
    if (m->gen_checks && (b->jit_gen != m->jit_gen || (site && !jit_ptr_in_use(m, site))))
        fprintf(stderr, "hengevm: chain slot %u site %p to rx+%llx va %llx: block gen %u now %u\n", idx, (void *)site, (unsigned long long)(bcode - m->jit.base) * 4, (unsigned long long)b->va, b->jit_gen, m->jit_gen);
    if (hv_slot_is_xpage(m, idx)) {
        /* From another page: only to the block in the physical page the exit's
           check names, and not a stale one (see hv_invalidate_code). */
        pthread_mutex_lock(&m->tr_mu);
        uint32_t xid = 0;
        HvXSlot *xs = hv_xslot_find_locked(m, idx, &xid);
        if (!xs || !xs->xa) {
            pthread_mutex_unlock(&m->tr_mu);
            return;
        }
        HvRam *bram = hv_block_ram(m, b);
        uint64_t page_pa = b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1);
        uint64_t host = (uint64_t)(uintptr_t)(bram->host + (page_pa - bram->pa));
        if (host - (b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1)) != xs->xa ||
            __atomic_load_n(&bram->page_gen[b->pg], __ATOMIC_ACQUIRE) != b->gen || xs->xpa) {
            pthread_mutex_unlock(&m->tr_mu);
            return;
        }
        xs->xpa = page_pa | 1;
        if (hv_xslot_is_young(m, idx) && bram->young_xhead)
            hv_xslot_xlist_push(m, 1, &bram->young_xhead[b->pg], &m->nyoung_xchained, xid, xs);
        else
            hv_xslot_xlist_push(m, 0, &bram->xhead[b->pg], &m->nxchained, xid, xs); /* on the target page's list (hv_invalidate_code) */
        if (cross_part) hv_ring_record_in_edge(m, dst_p, src_p, idx);
        __atomic_store_n(slot, (uint64_t)(uintptr_t)bcode, __ATOMIC_RELEASE);
        int64_t off = site ? bcode - site : 0;
        if (site && off >= -(1 << 25) && off < (1 << 25)) {
            uint32_t insn = 0x14000000u | (uint32_t)(off & 0x3ffffff);
            hv_jit_write(&m->jit, site, &insn, 4);
            hv_jit_finish_branch(&m->jit, site); /* B to B; the stub follows the slot meanwhile */
        }
        m->stats.chained++;
        if (m->stats_interval) m->stats.xchained++;
        pthread_mutex_unlock(&m->tr_mu);
        return;
    }
    if (cross_part) {
        pthread_mutex_lock(&m->tr_mu);
        HvRam *ram_c = hv_block_ram(m, b);
        if (!ram_c || __atomic_load_n(&ram_c->page_gen[(b->pa - ram_c->pa) >> HV_TLB_PAGE_BITS], __ATOMIC_ACQUIRE) != b->gen ||
            hv_ring_part_of_code(m, bcode) != dst_p || hv_ring_part_of_slot(m, idx) != src_p ||
            __atomic_load_n(&m->ring.parts[dst_p].state, __ATOMIC_ACQUIRE) == HV_RING_FREE ||
            __atomic_load_n(&m->ring.parts[src_p].state, __ATOMIC_ACQUIRE) == HV_RING_FREE) {
            pthread_mutex_unlock(&m->tr_mu);
            return;
        }
        hv_ring_record_in_edge(m, dst_p, src_p, idx);
        __atomic_store_n(slot, (uint64_t)(uintptr_t)bcode, __ATOMIC_RELEASE);
        int64_t off = site ? bcode - site : 0;
        if (site && off >= -(1 << 25) && off < (1 << 25)) {
            uint32_t insn = 0x14000000u | (uint32_t)(off & 0x3ffffff);
            hv_jit_write(&m->jit, site, &insn, 4);
            hv_jit_finish_branch(&m->jit, site);
        }
        uint32_t *cond = hv_jit_metadata_get(m, &m->slot_cond, idx);
        if (cond) {
            uint32_t insn = __atomic_load_n(cond, __ATOMIC_RELAXED);
            if (hv_branch_retarget(&insn, bcode - cond)) {
                hv_jit_write(&m->jit, cond, &insn, 4);
                hv_jit_finish(&m->jit, cond, 1);
            }
        }
        m->stats.chained++;
        pthread_mutex_unlock(&m->tr_mu);
        return;
    }
    __atomic_store_n(slot, (uint64_t)(uintptr_t)bcode, __ATOMIC_RELEASE);
    /* And the stub's B, when the target is in its range: a direct branch, no load. */
    int64_t off = site ? bcode - site : 0;
    if (site && off >= -(1 << 25) && off < (1 << 25)) {
        uint32_t insn = 0x14000000u | (uint32_t)(off & 0x3ffffff);
        hv_jit_write(&m->jit, site, &insn, 4);
        hv_jit_finish_branch(&m->jit, site); /* B to B; the stub follows the slot meanwhile */
    }
    uint32_t *cond = hv_jit_metadata_get(m, &m->slot_cond, idx);
    if (cond) { /* the conditional branch to that stub, too */
        uint32_t insn = __atomic_load_n(cond, __ATOMIC_RELAXED);
        if (hv_branch_retarget(&insn, bcode - cond)) {
            hv_jit_write(&m->jit, cond, &insn, 4);
            hv_jit_finish(&m->jit, cond, 1);
        }
    }
    m->stats.chained++;
}

static void demote_group_block(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    if (!pcs || hv_nogroup_marked(m, va)) return;
    HvWalk w;
    hv_mmu_walk(cpu, va, HV_ACC_EXEC, cpu->el, &w);
    if (w.fsc) return;
    HvRam *ram = hv_ram_lookup(m, w.pa);
    if (!ram) return;
    uint64_t pg = (w.pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint32_t page_left = (1u << HV_TLB_PAGE_BITS) - (uint32_t)(w.pa & ((1u << HV_TLB_PAGE_BITS) - 1));
    uint32_t avail = page_left >> 2;
    const uint32_t *code = (const uint32_t *)(ram->host + (w.pa - ram->pa));
    if (!avail) return;
    uint32_t h = hash_of(va, w.pa, flags);
    uint32_t gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    HvBlock *old_b = find(m, h, va, w.pa, flags, gen);
    if (!old_b || (old_b->flags & HV_BLOCK_NOGROUP)) return;

    int ring_p = m->jit_ring_on ? (int)hv_ring_part_of_block(m, old_b) : 0;
    if (m->jit_ring_on && __atomic_load_n(&m->ring.parts[ring_p].state, __ATOMIC_ACQUIRE) != HV_RING_OPEN) return;
    uint64_t ring_pgen = m->jit_ring_on ? __atomic_load_n(&m->ring.parts[ring_p].part_gen, __ATOMIC_ACQUIRE) : 0;
    int tenured = m->jit_ring_on ? (m->ring.parts[ring_p].gen_kind == HV_RING_TENURED)
                : (m->jit_gen_on && hv_block_is_tenured(old_b));
    if (m->jit_ring_on) hv_translate_set_part((uint8_t)ring_p, ring_pgen, tenured);
    int fine = hv_knob[HV_K_SMCFINE] && ram->smc_mask && ram->xlating;
    uint64_t page_pa = ram->pa + (pg << HV_TLB_PAGE_BITS);
    if (tenured && ram->tenured_code_pages && !__atomic_load_n(&ram->tenured_code_pages[pg], __ATOMIC_RELAXED))
        __atomic_store_n(&ram->tenured_code_pages[pg], 1, __ATOMIC_SEQ_CST);
    if (fine) {
        __atomic_store_n(&pcs->xlate_wmask, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pcs->xlate_page, page_pa | 1ull, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
    }
    gen = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    /* Close code_pages[pg] TOCTOU AFTER reading gen (mirrors lookup()). */
    if (tenured && ram->tenured_code_pages && !__atomic_load_n(&ram->tenured_code_pages[pg], __ATOMIC_SEQ_CST))
        __atomic_store_n(&ram->tenured_code_pages[pg], 1, __ATOMIC_SEQ_CST);
    if (!__atomic_load_n(&ram->code_pages[pg], __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&ram->code_pages[pg], 1, __ATOMIC_SEQ_CST);
        m->stats.code_protects++;
        for (int i = 0; i < m->ncpus; i++)
            if (m->cpus[i]) hv_tlb_protect_code_page(m->cpus[i], ram, pg);
        if (ram->code_hash) hv_code_check_note(ram, pg);
    }
    uint16_t maker = hv_block_maker_pack(cpu->index + 1, m, ram) | (tenured ? HV_BLOCK_TENURED_BIT : 0u);
    HvBlock nb = {.va = va, .pa = w.pa, .flags = (uint16_t)(flags | HV_BLOCK_NOGROUP), .gen = gen, .pg = (uint32_t)pg,
                  .maker = maker, .jit_gen = __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)};
    int failed = hv_translate_emit(m, &nb, code, avail) != 0;
    if (failed && avail > 1) failed = hv_translate_emit(m, &nb, code, 1) != 0;
    nb.flags = flags; /* publish under the original flags so hash/IJC/chains resolve to the plain block */
    if (failed) goto out_unlock_fine;
    uint64_t bmask = fine ? hv_translate_smc_chunks() : 0;
    if (fine) {
        if (tenured && ram->tenured_smc_mask) __atomic_fetch_or(&ram->tenured_smc_mask[pg], bmask, __ATOMIC_SEQ_CST);
        __atomic_fetch_or(&ram->smc_mask[pg], bmask, __ATOMIC_SEQ_CST);
        uint64_t w_hit = __atomic_exchange_n(&pcs->xlate_wmask, 0, __ATOMIC_SEQ_CST);
        if ((w_hit & bmask) || __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE) != gen) goto out_unlock_fine;
    }
    if (hv_translate_place(m, &nb) != 0) goto out_unlock_fine;
    pthread_mutex_lock(&m->tr_mu);
    int blk_full = m->jit_ring_on
                       ? (m->ring.parts[ring_p].part_gen != ring_pgen || m->ring.parts[ring_p].nblocks >= m->ring.blk_stride)
                       : ((!m->jit_gen_on || tenured)
                              ? ((uint32_t)m->nblocks >= m->young_block_base)
                              : (m->young_block_base + m->young_nblocks >= m->max_blocks));
    if (m->flush_pending || blk_full ||
        nb.jit_gen != __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST) ||
        __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE) != gen ||
        hv_nogroup_marked(m, va)) {
        pthread_mutex_unlock(&m->tr_mu);
        goto out_unlock_fine;
    }
    old_b = find(m, h, va, w.pa, flags, gen);
    if (!old_b || (old_b->flags & HV_BLOCK_NOGROUP)) {
        pthread_mutex_unlock(&m->tr_mu);
        goto out_unlock_fine;
    }
    HvBlock *new_b;
    if (m->jit_ring_on) {
        uint32_t rel = m->ring.parts[ring_p].nblocks++;
        hv_jit_meta_reuse_blocks_ring(m, (uint32_t)ring_p, rel + 1u);
        new_b = &m->blocks[(size_t)ring_p * m->ring.blk_stride + rel];
    } else if (!m->jit_gen_on || tenured) {
        hv_jit_meta_reuse_blocks_gen(m, (uint32_t)m->nblocks + 1, 1);
        new_b = &m->blocks[m->nblocks++];
    } else {
        uint32_t idx = m->young_block_base + m->young_nblocks++;
        hv_jit_meta_reuse_blocks_gen(m, idx + 1, 0);
        new_b = &m->blocks[idx];
    }
    *new_b = nb;
    if (m->jit_ring_on || !m->jit_gen_on || tenured) {
        new_b->next = m->hash[h];
        __atomic_store_n(&m->hash[h], new_b, __ATOMIC_RELEASE);
    } else {
        uint32_t yh = hv_young_block_hash(va, w.pa, flags);
        new_b->next = m->young_hash[yh];
        __atomic_store_n(&m->young_hash[yh], new_b, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&m->nogroup_va[((va >> 2) ^ (va >> 14)) & (HV_NOGROUP_SIZE - 1u)], va | 1ull, __ATOMIC_RELEASE);
    uint32_t *old_code = hv_block_code(m, old_b);
    uint32_t *new_code = hv_block_code(m, new_b);
    int64_t off = new_code - old_code;
    if (off >= -(1 << 25) && off < (1 << 25)) {
        uint32_t insn = 0x14000000u | (uint32_t)(off & 0x3ffffff);
        hv_jit_write(&m->jit, old_code, &insn, 4);
        hv_jit_finish_branch(&m->jit, old_code);
        m->stats.group_demoted[0]++;
    } else if (!hv_knob[HV_K_TEST3]) {
        uint32_t slab = (uint32_t)((size_t)(old_code - m->jit.base) >> HV_JIT_SLAB_SHIFT);
        uint32_t *rbase = slab < HV_JIT_MAX_SLABS ? __atomic_load_n(&m->demote_relay_base[slab], __ATOMIC_ACQUIRE) : NULL;
        uint32_t ridx = slab < HV_JIT_MAX_SLABS ? m->demote_relay_used[slab] : HV_RELAY_COUNT;
        if (rbase && ridx < HV_RELAY_COUNT) {
            uint32_t *relay = rbase + ridx * 4u;
            int64_t roff = relay - old_code;
            if (roff >= -(1 << 25) && roff < (1 << 25)) {
                uint64_t tgt = (uint64_t)(uintptr_t)new_code;
                uint32_t rcode[4] = {
                    0x5800004fu, /* ldr x15, #8 */
                    0xd61f01e0u, /* br  x15 */
                    (uint32_t)(tgt & 0xffffffffu),
                    (uint32_t)(tgt >> 32),
                };
                hv_jit_write(&m->jit, relay, rcode, sizeof rcode);
                hv_jit_finish(&m->jit, relay, 4);
                m->demote_relay_used[slab] = ridx + 1;
                uint32_t insn = 0x14000000u | (uint32_t)(roff & 0x3ffffff);
                hv_jit_write(&m->jit, old_code, &insn, 4);
                hv_jit_finish_branch(&m->jit, old_code);
                m->stats.group_demoted[1]++;
            } else {
                m->stats.group_demoted[2]++;
            }
        } else {
            m->stats.group_demoted[2]++;
        }
    } else {
        m->stats.group_demoted[2]++;
    }
    pthread_mutex_unlock(&m->tr_mu);
    uint32_t j = (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    pcs->jc[j].va = va, pcs->jc[j].b = new_b;
    int kernel = new_b->flags & HV_BLOCK_EL1;
    if (m->chain && new_b->va != m->stop_pc && new_b->va != m->stop_pc2 && (int)((new_b->va >> 55) & 1) == kernel)
        hv_ijc_fill_checked(cpu, new_b);
out_unlock_fine:
    if (fine) {
        __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
        __atomic_sub_fetch(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
    }
}

static int run_loop(HvCpu *cpu, int one);

static int run(HvCpu *cpu, int one) {
    int r = run_loop(cpu, one);
    park(cpu);
    hv_self = NULL;
    return r;
}

/* A powered-off CPU waits here, without the big lock, for PSCI CPU_ON. */
static void wait_while_off(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    hv_big_unlock(m);
    park(cpu);
    pthread_mutex_lock(&p->wake_mu);
    __atomic_store_n(&cpu->parked_off, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&cpu->off, __ATOMIC_ACQUIRE) && !cpu->halted) {
        p->wake_pending = 0;
        pthread_cond_wait(&p->wake_cv, &p->wake_mu);
    }
    __atomic_store_n(&cpu->parked_off, 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&p->wake_mu);
    unpark(cpu);
    hv_big_lock(m);
}

/* Dropping every translation: the CPU that finds a flush pending waits until
   all the others have parked (at this barrier, asleep or off), flushes, and
   lets them go. Nobody holds a lock while waiting here. */
static void stop_the_world(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    pthread_mutex_lock(&m->stw_mu);
    if (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) && !m->stw_active) {
        /* Publish stw_active before clearing flush_pending so concurrent readers never observe
           (flush_pending == 0, stw_active == 0) before the STW actually begins. */
        __atomic_store_n(&m->stw_active, 1, __ATOMIC_SEQ_CST);
        int pending = __atomic_exchange_n(&m->flush_pending, 0, __ATOMIC_SEQ_CST);
        int do_ring = m->jit_ring_on && (pending & HV_FLUSH_MAJOR) == 0;
        int do_major = (!m->jit_ring_on && !m->jit_gen_on) || (pending & HV_FLUSH_MAJOR) != 0;
        int empty = 0;
        if (do_ring) {
            int any = 0;
            for (uint32_t p = 0; p < m->ring.nparts; p++)
                if (m->ring.parts[p].state != HV_RING_FREE) { any = 1; break; }
            empty = !any;
        } else if (do_major) {
            empty = !m->jit_ring_on &&
                    !__atomic_load_n(&m->nblocks, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->young_nblocks, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->jit.used, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->jit.nursery_used, __ATOMIC_ACQUIRE);
        } else {
            empty = !__atomic_load_n(&m->young_nblocks, __ATOMIC_ACQUIRE) &&
                    !__atomic_load_n(&m->jit.nursery_used, __ATOMIC_ACQUIRE);
        }
        if (empty) {
            __atomic_store_n(&m->stw_active, 0, __ATOMIC_SEQ_CST);
            pthread_cond_broadcast(&m->stw_cv);
            pthread_mutex_unlock(&m->stw_mu);
            return;
        }
        pthread_mutex_unlock(&m->stw_mu);
        uint64_t t_stw = m->stall_ticks ? mach_absolute_time() : 0;
        int ten_before = m->nblocks;
        uint32_t young_before = m->young_nblocks;
        double ten_mb = (double)m->jit.used * 4 / (1 << 20);
        double young_mb = (double)m->jit.nursery_used * 4 / (1 << 20);
        hv_machine_kick_all(m);
        if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_FLUSH, __ATOMIC_RELAXED);
        for (uint32_t spins = 0;; spins++) {
            int busy = 0;
            for (int i = 0; i < m->ncpus; i++)
                if (m->cpus[i] && m->cpus[i] != cpu && __atomic_load_n(&m->cpus[i]->pc_state->active, __ATOMIC_SEQ_CST)) busy = 1;
            if (!busy) break;
            hv_cpu_process_requests(cpu); /* one of them may be waiting on a TLBI of ours */
            if (spins > 100) sched_yield();
        }
        if (m->gen_checks) for (int i = 0; i < m->ncpus; i++) if (m->cpus[i] && m->cpus[i] != cpu && m->cpus[i]->pc_state->active) fprintf(stderr, "hengevm: flush while cpu %d is active\n", i);
        uint64_t maj_before = m->stats.major_flushes;
        pthread_mutex_lock(&m->tr_mu);
        if (do_ring) {
            uint32_t victim = hv_ring_pick_victim(m, 0xff);
            hv_ring_evict_part(m, victim);
        } else if (do_major) {
            hv_flush_blocks(m);
        } else {
            hv_flush_nursery(m);
        }
        int escalated = !do_ring && !do_major && m->stats.major_flushes != maj_before;
        pthread_mutex_unlock(&m->tr_mu);
        if (cpu->pc_state) __atomic_store_n(&cpu->pc_state->phase, HV_PHASE_RUN, __ATOMIC_RELAXED);
        pthread_mutex_lock(&m->stw_mu);
        __atomic_store_n(&m->stw_active, 0, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&m->stw_cv);
        pthread_mutex_unlock(&m->stw_mu);
        if (t_stw) {
            if (do_ring) {
                hv_stall_log("jit-ring-evict %.1f ms (cpu %d, part %u %s, drop %u blk/%.0f MB dead %u, reclaimed %.1f MB, ev=%llu h=%llu a=%llu y=%llu l=%llu prom=%llu, blk=%.1f ref=%.1f xs=%.1f madv=%.1f ms)",
                             hv_ticks_to_ms(mach_absolute_time() - t_stw), (int)cpu->index,
                             last_ring_evict_part, last_ring_evict_kind == HV_RING_YOUNG ? "young" : "tenured",
                             last_ring_evict_blocks, last_ring_evict_mb, last_ring_evict_dead,
                             (double)m->meta_reclaimed_bytes / (1 << 20),
                             (unsigned long long)m->stats.ring_evicts,
                             (unsigned long long)m->stats.ring_evict_hole,
                             (unsigned long long)m->stats.ring_evict_age,
                             (unsigned long long)m->stats.ring_evict_young,
                             (unsigned long long)m->stats.ring_evict_lru,
                             (unsigned long long)m->stats.promoted_blocks,
                             last_ring_ms[0], last_ring_ms[1], last_ring_ms[2], last_ring_ms[3]);
            } else if (!m->jit_gen_on) {
                hv_stall_log("jit-full-flush %.1f ms (cpu %d, blocks %d, %.0f MB, reclaimed %.1f MB, count %llu, cap=%llu blk=%llu emit=%llu place=%llu ext=%llu emit1=%llu)",
                             hv_ticks_to_ms(mach_absolute_time() - t_stw), (int)cpu->index,
                             ten_before, ten_mb, (double)m->meta_reclaimed_bytes / (1 << 20), (unsigned long long)m->stats.block_flushes,
                             (unsigned long long)m->stats.flush_cause[0], (unsigned long long)m->stats.flush_cause[1],
                             (unsigned long long)m->stats.flush_cause[2], (unsigned long long)m->stats.flush_cause[3],
                             (unsigned long long)m->stats.flush_cause[4], (unsigned long long)m->stats.flush_cause[5]);
            } else if (do_major || escalated) {
                hv_stall_log("jit-major-flush %.1f ms (cpu %d, %stenured %d/%.0f MB + young %u/%.0f MB, reclaimed %.1f MB, major=%llu minor=%llu prom=%llu, cap=%llu blk=%llu emit=%llu place=%llu ext=%llu emit1=%llu)",
                             hv_ticks_to_ms(mach_absolute_time() - t_stw), (int)cpu->index,
                             escalated ? "escalated, " : "",
                             ten_before, ten_mb, young_before, young_mb, (double)m->meta_reclaimed_bytes / (1 << 20),
                             (unsigned long long)m->stats.major_flushes, (unsigned long long)m->stats.minor_flushes,
                             (unsigned long long)m->stats.promoted_blocks,
                             (unsigned long long)m->stats.flush_cause[0], (unsigned long long)m->stats.flush_cause[1],
                             (unsigned long long)m->stats.flush_cause[2], (unsigned long long)m->stats.flush_cause[3],
                             (unsigned long long)m->stats.flush_cause[4], (unsigned long long)m->stats.flush_cause[5]);
            } else {
                hv_stall_log("jit-minor-flush %.1f ms (cpu %d, drop %u young/%.0f MB, keep %d tenured/%.0f MB, reclaimed %.1f MB, minor=%llu major=%llu prom=%llu, tlb=%.1f filt=%.1f xs=%.1f madv=%.1f tail=%.1f ms)",
                             hv_ticks_to_ms(mach_absolute_time() - t_stw), (int)cpu->index,
                             young_before, young_mb, ten_before, ten_mb, (double)m->meta_reclaimed_bytes / (1 << 20),
                             (unsigned long long)m->stats.minor_flushes, (unsigned long long)m->stats.major_flushes,
                             (unsigned long long)m->stats.promoted_blocks,
                             m->minor_us[0] / 1000.0, m->minor_us[1] / 1000.0,
                             m->minor_us[2] / 1000.0, m->minor_us[3] / 1000.0, m->minor_us[4] / 1000.0);
            }
        }
    } else if (m->stw_active) {
        park(cpu);
        while (m->stw_active) pthread_cond_wait(&m->stw_cv, &m->stw_mu);
        pthread_mutex_unlock(&m->stw_mu);
        unpark(cpu);
    } else {
        pthread_mutex_unlock(&m->stw_mu);
    }
}

int hv_run(HvCpu *cpu) {
    if (cpu->pc_state) cpu->pc_state->thread = mach_thread_self();
    hv_big_lock(cpu->m);
    hv_fp_enter(cpu);
    int r = run(cpu, 0);
    hv_fp_leave(cpu);
    hv_big_unlock(cpu->m);
    return r;
}

int hv_run_one(HvCpu *cpu) {
    hv_big_lock(cpu->m);
    hv_fp_enter(cpu);
    int r = run(cpu, 1);
    hv_fp_leave(cpu);
    hv_big_unlock(cpu->m);
    return r;
}

/* Bring-up aid (log >= 4): report the first block entered with a host address
   in a guest register, which means the translator leaked one. */
static int host_pointer_check(HvCpu *cpu, uint64_t prev_pc) {
    HvMachine *m = cpu->m;
    for (int r = 0; r < 31; r++) {
        uint64_t v = cpu->x[r];
        const char *what = NULL;
        for (int i = 0; i < m->nram && !what; i++)
            if (v - (uint64_t)(uintptr_t)m->ram[i].host < m->ram[i].size && m->ram[i].pa != (uint64_t)(uintptr_t)m->ram[i].host)
                what = "host copy of guest RAM";
        if (v - (uint64_t)(uintptr_t)m->jit.base < m->jit.capacity * 4) what = "JIT region";
        if (v - (uint64_t)(uintptr_t)cpu < sizeof *cpu) what = "HvCpu";
        if (what) {
            fprintf(stderr, "host pointer: x%d = %llx (%s) entering %llx, previous block %llx\n", r,
                    (unsigned long long)v, what, (unsigned long long)cpu->pc, (unsigned long long)prev_pc);
            return 1;
        }
    }
    return 0;
}

static int run_loop(HvCpu *cpu, int one) {
    HvMachine *m = cpu->m;
    uint32_t since_tick = 0;
    uint64_t next_due = 0; /* host time of this CPU's next timer event, from its last tick (0: none armed) */
    uint64_t last_fault = ~0ull, prev_pc = 0;
    HvBlock *prev_b = NULL;
    uint64_t *pending_chain = NULL;
    uint64_t chain_pc = 0;    /* where that exit was going, and in which state */
    uint32_t chain_flags = 0;
    uint32_t last_reason = HV_EXIT_BRANCH;
    hv_self = cpu;
    unpark(cpu);
    for (;;) {
        if (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) || __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST)) {
            stop_the_world(cpu);
            pending_chain = NULL;
            prev_b = NULL;
            continue;
        }
        hv_cpu_process_requests(cpu);
        if (cpu->halted) return HV_EXIT_HALT;
        if (cpu->off) {
            wait_while_off(cpu); /* comes back after CPU_ON, reset to its entry point */
            pending_chain = NULL;
            last_reason = HV_EXIT_EXCEPTION;
            continue;
        }
        /* Someone asked the CPU to leave (the 1 ms kicker, a device, an invalidation): service devices now. */
        int kicked = __atomic_exchange_n(&cpu->exit_req, 0, __ATOMIC_RELAXED) != 0;
        if (kicked && (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) ||
                       __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST)))
            continue;
        if (kicked && m->big_lock_on) {
            /* Give another CPU its turn. Whatever it does in between may touch
               what this CPU's exclusive monitor watches, so the monitor clears. */
            cpu->excl_addr = ~0ull;
            hv_big_yield(m);
        }
        /* Ticks take the device lock, so not every few blocks: on a kick (the 1 ms
           kicker, a device with work for CPU 0, an interrupt raised for this
           CPU) or once this CPU's own timer is due. */
        if (m->tick && (kicked || (++since_tick >= 64 && (since_tick = 0, (next_due = __atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED)) && mach_absolute_time() >= next_due)))) {
            since_tick = 0;
            /* m->tick only touches devices and guest RAM by PA, never cpu->tlb
               or cpu->ijc. Drop tlb_live so other CPUs do not stall waiting on
               TLBI acks while CPU 0 polls devices (seen up to 71 ms in logs). */
            HvPerCpu *pcs = cpu->pc_state;
            if (pcs) {
                __atomic_store_n(&pcs->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED);
                __atomic_store_n(&pcs->tlb_live, 0, __ATOMIC_SEQ_CST);
                hv_cpu_ack_wake(cpu);
            }
            next_due = m->tick(m, cpu);
            if (pcs) {
                __atomic_store_n(&pcs->tlb_live, 1, __ATOMIC_SEQ_CST);
                hv_cpu_process_requests(cpu);
                __atomic_store_n(&pcs->phase, HV_PHASE_RUN, __ATOMIC_RELAXED);
            }
            __atomic_store_n(&cpu->timer_due, next_due, __ATOMIC_RELAXED);
            hv_qos_check(cpu);
        }
        int why = pending_chain ? 0 : kicked ? 1 : last_reason != HV_EXIT_BRANCH ? 2 : 5;
        int irq_taken = hv_check_interrupts(cpu);
        if (irq_taken) {
            pending_chain = NULL;
            why = 3;
        }
        if (cpu->pc == m->stop_pc || cpu->pc == m->stop_pc2) {
            if (!m->stop_hook) return HV_EXIT_HALT;
            m->stop_hook(cpu);
            pending_chain = NULL; /* every call must come back through here */
        }

        if ((m->log || m->gen_checks) && cpu->el && (cpu->sctlr_el1 & 1) && !((cpu->pc >> 55) & 1) && cpu->pc >= 0x100000000ull) { /* EL1 at a user address: how did we get here? */
            static int reported;
            if (reported++ < 4) {
                fprintf(stderr, "hengevm: el1 at user pc %llx: previous block %llx flags %x (%u insns), exit reason %u, why %d, "
                                "miss site %llx, elr %llx spsr %llx x30 %llx, fast resumes %llu\n  recent:",
                        (unsigned long long)cpu->pc, (unsigned long long)prev_pc, prev_b ? prev_b->flags : 0, prev_b ? prev_b->ninsns : 0,
                        last_reason, why, (unsigned long long)cpu->miss_site, (unsigned long long)cpu->elr_el1,
                        (unsigned long long)cpu->spsr_el1, (unsigned long long)cpu->x[30], (unsigned long long)m->stats.fast_resumes);
                for (int k = 0; k < 16; k++)
                    fprintf(stderr, " %llx", (unsigned long long)m->stats.recent[(m->stats.nrecent + k) & 15]);
                fprintf(stderr, "\n");
            }
        }
        if (m->log && !cpu->el && ((cpu->pc >> 55) & 1)) { /* EL0 can never run kernel code: say how we got here */
            static int reported;
            if (reported++ < 4)
                fprintf(stderr, "hengevm: el0 at kernel pc %llx: previous block %llx, exit reason %u, why %d, miss site %llx, "
                                "elr %llx spsr %llx x30 %llx\n",
                        (unsigned long long)cpu->pc, (unsigned long long)prev_pc, last_reason, why,
                        (unsigned long long)cpu->miss_site, (unsigned long long)cpu->elr_el1,
                        (unsigned long long)cpu->spsr_el1, (unsigned long long)cpu->x[30]);
        }
        uint64_t pa;
        uint32_t avail;
        const uint32_t *code = hv_mmu_fetch(cpu, cpu->pc, &pa, &avail);
        if (!code) { /* the instruction abort was taken */
            /* The pc is the vector now, not the branch target: the exit that got
               here must not be chained to whatever runs next (that put EL0 code
               on a path straight into the kernel's vector code). */
            pending_chain = NULL;
            if (cpu->pc == last_fault) return HV_EXIT_FAULT_LOOP;
            last_fault = cpu->pc;
            continue;
        }
        last_fault = ~0ull;
        uint64_t flushes = m->stats.block_flushes;
        uint32_t bflags = block_flags(cpu);
        if (last_reason == HV_EXIT_GROUP_SLOW && !irq_taken) bflags |= HV_BLOCK_NOGROUP;
        HvBlock *b = lookup(cpu, cpu->pc, pa, bflags, code, avail);
        /* A full flush while translating freed the slot the last exit came through,
           and new blocks may have it now: chaining it would rewrite one of theirs. */
        if (m->stats.block_flushes != flushes) pending_chain = NULL;
        if (!b) {
            if (cpu->pc_state && cpu->pc_state->xlate_retry) {
                cpu->pc_state->xlate_retry = 0;
                pending_chain = NULL;
                continue;
            }
            /* Everything is about to be dropped, or just was (another CPU may have
               done the flush this lookup asked for): try again after. */
            if (__atomic_load_n(&m->flush_pending, __ATOMIC_SEQ_CST) ||
                __atomic_load_n(&m->stw_active, __ATOMIC_SEQ_CST) ||
                m->stats.block_flushes != flushes) continue;
            fprintf(stderr, "hengevm: cannot translate block at %llx\n", (unsigned long long)cpu->pc);
            park(cpu);
            return HV_EXIT_UNSUPPORTED;
        }
        /* Remember it for indirect branches (not the tests' stop PC: that must reach us). */
        /* EL0 tables only hold user VAs and EL1 tables kernel VAs, so each half has its own salt. */
        int kernel = b->flags & HV_BLOCK_EL1;
        if (m->chain && !(b->flags & HV_BLOCK_NOGROUP) && b->va != m->stop_pc && b->va != m->stop_pc2 && (int)((b->va >> 55) & 1) == kernel) {
            HvPerCpu *pcs = cpu->pc_state;
            uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
            uint64_t tag = b->va ^ hv_ijc_salt_for(cpu, b->va, kernel);
            uint64_t *ent = t + (size_t)hv_ijc_index(tag) * 2;
            if (why == 5 && (ent[0] == tag || ent[2] == tag)) {
                why = 4; /* it was cached: not a miss */
                static int dbg = -1, shown;
                if (dbg < 0) dbg = getenv("HV_IJC_DEBUG") != NULL;
                if (dbg) { /* what instruction came just before the target (put_exit leaves with pc + 4) */
                    static uint64_t hist[4], total;
                    uint32_t before = 0;
                    HvRam *bram = hv_block_ram(m, b);
                    uint64_t off = b->pa - bram->pa;
                    if (off & 0x3fff) memcpy(&before, bram->host + off - 4, 4);
                    int k = cpu->miss_site ? 0 : before == 0xd5033fdf ? 1 : (before & 0xfff00000u) == 0xd5100000u ? 2 : 3;
                    hist[k]++;
                    if (++total % 200000 == 0)
                        fprintf(stderr, "ijc cached-miss kinds: ijc site %llu, after ISB %llu, after MSR %llu, other %llu\n",
                                (unsigned long long)hist[0], (unsigned long long)hist[1], (unsigned long long)hist[2],
                                (unsigned long long)hist[3]);
                    static uint64_t msrs;
                    if (k == 2 && ++msrs % 20000 == 0)
                        fprintf(stderr, "ijc cached-miss msr: S%u_%u_C%u_C%u_%u\n", 2 + ((before >> 19) & 1), (before >> 16) & 7,
                                (before >> 12) & 15, (before >> 8) & 15, (before >> 5) & 7);
                    static uint64_t others;
                    if (k == 3 && ++others % 50000 == 0 && shown < 60) {
                        shown++;
                        fprintf(stderr, "ijc cached-miss other: target %llx el%u reason %u, insn before %08x\n", (unsigned long long)b->va, cpu->el, last_reason, before);
                    }
                }
                if (0) {
                    shown++;
                    uint32_t last = 0;
                    if (prev_b && prev_b->ninsns) {
                        HvRam *pram = hv_block_ram(m, prev_b);
                        memcpy(&last, pram->host + (prev_b->pa - pram->pa) + 4 * (prev_b->ninsns - 1), 4);
                    }
                    fprintf(stderr, "ijc cached-miss: target %llx flags %x from site %llx (prev block %llx flags %x, %u insns, last %08x, reason %u)\n",
                            (unsigned long long)b->va, b->flags, (unsigned long long)cpu->miss_site,
                            (unsigned long long)prev_pc, prev_b ? prev_b->flags : 0, prev_b ? prev_b->ninsns : 0, last, last_reason);
                }
            }
            if (m->stats_interval) { /* what the fill replaces: nothing (cold), another salt's entry, or another target */
                uint64_t old = ent[0];
                int kind = !old ? 0 : (old >> 48) != (tag >> 48) ? 1 : 2;
                if (kind == 1) { /* another salt: is it still in use, or dead (dropped address space, reset)? */
                    uint32_t c = (uint32_t)(old >> 48);
                    int alive = kernel ? (c ^ 0xffff) == cpu->kernel_gen : cpu->asid_cid[cpu->cid_asid[c]] == c;
                    if (!alive) kind = 3;
                }
                m->stats.fill_kind[kind]++;
            }
            if (hv_ijc_fill_checked(cpu, b) && m->stats_interval) m->stats.ijc_fills++;
        }
        /* The block before left through a chainable direct branch to this one: link them. */
        /* Only if nothing in between (an abort, an interrupt) sent the CPU elsewhere. */
        if (pending_chain && !m->trace && b->va == chain_pc && b->flags == chain_flags) chain(m, pending_chain, b);
        pending_chain = NULL;
        if (m->trace) fprintf(stderr, "block %llx el%u\n", (unsigned long long)cpu->pc, cpu->el);
        if (m->log >= 4 && host_pointer_check(cpu, prev_pc)) return HV_EXIT_UNSUPPORTED;
        prev_pc = cpu->pc;
        prev_b = b;
        if (m->stats_interval) m->stats.why[why]++;
        m->stats.recent[m->stats.nrecent++ & 15] = cpu->pc | cpu->el;
        if (why == 5 && m->stats_interval) {
            int kind = 6;
            /* A plain walk: fetching could raise an abort in the guest. */
            HvWalk w;
            uint32_t i = 0;
            if (cpu->miss_site) hv_mmu_walk(cpu, cpu->miss_site, HV_ACC_EXEC, cpu->el, &w);
            if (cpu->miss_site && !w.fsc && hv_phys_read(m, w.pa, &i, 4) == 0) {
                if ((i & 0xfffffc1fu) == 0xd65f0000u || (i & 0xfffffbffu) == 0xd65f0bffu) kind = 0;         /* RET, RETAA/AB */
                else if ((i & 0xfe9f0000u) == 0xd61f0000u) kind = 1; /* BR, BLR and their PAC forms (bit 24) */
                else if ((i & 0x7c000000u) == 0x14000000u) kind = 2;                                         /* B, BL */
                else if ((i & 0xff000010u) == 0x54000000u || (i & 0x7e000000u) == 0x34000000u ||
                         (i & 0x7e000000u) == 0x36000000u) kind = 3;                                        /* B.cond, CB(N)Z, TB(N)Z */
                else if ((i & 0xfff8f01fu) == 0xd500401fu) kind = 4;                                         /* MSR (immediate) */
                else kind = 5;
            }
            m->stats.miss_kind[kind]++;
        }
        cpu->miss_site = 0; /* only the next lookup miss sets it again */
        cpu->exit_reason = HV_EXIT_BRANCH;
        cpu->last_stub = 0;
        cpu->icount++;
        uint64_t cb = ++cpu->pc_state->blocks;
        if (cpu->index == 0 && (cb & 0xffff) == 0) {
            if (m->stats_interval) print_stats(cpu, 0);
            if (m->hle_rt && (!m->stats_interval || !m->hle_rt_stats))
                rt_noop_maintain(cpu);
        }
        uint32_t *bcode = hv_block_code(m, b);
        if (m->gen_checks && (!jit_ptr_in_use(m, bcode) || b->jit_gen != __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)))
            fprintf(stderr, "hengevm: cpu %u entering %p (rx+%llx, used %llx) for va %llx: block gen %u, now %u, maker %u\n", cpu->index, (void *)bcode, (unsigned long long)(bcode - m->jit.base) * 4, (unsigned long long)m->jit.used * 4, (unsigned long long)b->va, b->jit_gen, m->jit_gen, hv_block_maker(b));
        if (hv_knob[HV_K_GROUPS] && cpu->pc_state) {
            cpu->pc_state->gs_why = 4;
            cpu->pc_state->gs_span = 0;
            cpu->pc_state->gs_first = 0;
        }
        hv_enter(cpu, bcode);

        if (cpu->exit_reason == HV_EXIT_BRANCH && cpu->last_stub && m->chain) {
            pending_chain = (uint64_t *)cpu->last_stub;
            chain_pc = cpu->pc;
            chain_flags = block_flags(cpu); /* the exiting block's state (a block ends where its state changes) */
        }
        last_reason = cpu->exit_reason;
        switch (cpu->exit_reason) {
        case HV_EXIT_BRANCH:
        case HV_EXIT_EXCEPTION:
        case HV_EXIT_SYSREG:
        case HV_EXIT_FLUSH:
            break;
        case HV_EXIT_WFI:
            if (wait_for_interrupt(cpu) != 0) return HV_EXIT_WFI;
            break;
        case HV_EXIT_GROUP_SLOW: {
            pending_chain = NULL;
            HvPerCpu *pcs = cpu->pc_state;
            uint8_t why = pcs && pcs->gs_why < 5 ? pcs->gs_why : 4;
            uint16_t span = pcs ? pcs->gs_span : 0;
            uint8_t first = pcs ? pcs->gs_first : 0;
            if (m->stats_interval) {
                uint64_t seq = ++m->stats.group_slow_exits;
                m->stats.group_slow_why[why]++;
                uint64_t gpc = cpu->pc;
                int matched = 0, min_k = 0;
                uint64_t min_h = ~0ull;
                for (int k = 0; k < 8; k++) {
                    if (m->stats.group_slow_at[k].pc == gpc) {
                        m->stats.group_slow_at[k].hits++;
                        m->stats.group_slow_at[k].span = span;
                        m->stats.group_slow_at[k].why = why;
                        matched = 1;
                        break;
                    }
                    if (!m->stats.group_slow_at[k].pc) {
                        m->stats.group_slow_at[k].pc = gpc;
                        m->stats.group_slow_at[k].hits = 1;
                        m->stats.group_slow_at[k].span = span;
                        m->stats.group_slow_at[k].why = why;
                        m->stats.group_slow_at[k].el = (uint8_t)cpu->el;
                        matched = 1;
                        break;
                    }
                    if (m->stats.group_slow_at[k].hits < min_h) {
                        min_h = m->stats.group_slow_at[k].hits;
                        min_k = k;
                    }
                }
                if (!matched && !(seq & 63u)) {
                    m->stats.group_slow_at[min_k].pc = gpc;
                    m->stats.group_slow_at[min_k].hits = 1;
                    m->stats.group_slow_at[min_k].span = span;
                    m->stats.group_slow_at[min_k].why = why;
                    m->stats.group_slow_at[min_k].el = (uint8_t)cpu->el;
                }
            }
            if (hv_knob[HV_K_GROUPS] && pcs && why != 2) {
                uint64_t bva = cpu->pc - 4ull * first;
                if ((bva & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == (cpu->pc & ~((1ull << HV_TLB_PAGE_BITS) - 1))) {
                    uint32_t si = (uint32_t)((bva >> 2) ^ (bva >> 14)) & 1023u;
                    if (pcs->gs_seen[si].va == bva) {
                        if (++pcs->gs_seen[si].hits == 16u) demote_group_block(cpu, bva, block_flags(cpu));
                    } else {
                        pcs->gs_seen[si].va = bva;
                        pcs->gs_seen[si].hits = 1;
                    }
                }
            }
            break;
        }
        default:
            return (int)cpu->exit_reason;
        }
        if (one && cpu->exit_reason != HV_EXIT_GROUP_SLOW) return HV_EXIT_BRANCH;
    }
}
