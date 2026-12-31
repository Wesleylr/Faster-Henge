#include "mmu.h"

#include <stdlib.h>
#include <string.h>

#include "exception.h"
#include "machine.h"
#include "translate.h"

/* VMSAv8-64 stage 1 translation for the EL1&0 regime, 4 KB, 16 KB and 64 KB
   granules, 48-bit VA and PA. There is no stage 2: HengeVM is the hypervisor. */

#define PAGE_MASK ((1ull << HV_TLB_PAGE_BITS) - 1)
#define OA_MASK 0x0000ffffffffffffull

static int granule_bits(uint32_t tg, int ttbr1) {
    if (ttbr1) return tg == 1 ? 14 : tg == 3 ? 16 : 12; /* TG1: 01 16K, 10 4K, 11 64K */
    return tg == 2 ? 14 : tg == 1 ? 16 : 12;            /* TG0: 00 4K, 01 64K, 10 16K */
}

/* This file is built with -mgeneral-regs-only, and the walk and the TLB fill
   call nothing in libc: hv_tlb_refill runs them from translated code without
   saving the guest's SIMD registers, which libc's memory routines would use. */
static HvRam *ram_of(HvMachine *m, uint64_t pa) {
    HvRam *mr = m->main_ram;
    if (mr && pa - mr->pa < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if (pa - m->ram[i].pa < m->ram[i].size) return &m->ram[i];
    return NULL;
}

static inline void tlb_ent_clear(HvTlbEntry *e) {
    __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    __atomic_store_n(&e->addend, (int64_t)HV_TLB_INVALID, __ATOMIC_RELAXED);
}

static inline void copy_u64_noreg(uint64_t *dst, const uint64_t *src, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) __atomic_store_n(&dst[i], src[i], __ATOMIC_RELAXED);
}

static inline void pwc_clear_all(HvPerCpu *p) {
    if (!p) return;
    __atomic_add_fetch(&p->pwc_gen, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < HV_PWC_SIZE; i++) __atomic_store_n(&p->pwc[i].tag_ttbr, 0, __ATOMIC_RELEASE);
}

static inline void pwc_drop_va(HvPerCpu *p, uint64_t va) {
    if (!p) return;
    __atomic_add_fetch(&p->pwc_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&p->pwc[(va >> 25) & (HV_PWC_SIZE - 1)].tag_ttbr, 0, __ATOMIC_RELEASE);
}

static inline void pwc_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages) {
    if (!p || !npages) return;
    __atomic_add_fetch(&p->pwc_gen, 1, __ATOMIC_SEQ_CST);
    uint64_t c0 = va >> 25, c1 = (va + (npages << HV_TLB_PAGE_BITS) - 1) >> 25;
    if (c1 - c0 + 1 >= HV_PWC_SIZE) {
        for (int i = 0; i < HV_PWC_SIZE; i++) __atomic_store_n(&p->pwc[i].tag_ttbr, 0, __ATOMIC_RELEASE);
    } else {
        for (uint64_t c = c0; c <= c1; c++)
            __atomic_store_n(&p->pwc[c & (HV_PWC_SIZE - 1)].tag_ttbr, 0, __ATOMIC_RELEASE);
    }
}

/* A descriptor: RAM, 8 bytes, aligned. Device memory as a page table is not supported. */
static int read_desc(HvMachine *m, uint64_t pa, uint64_t *out) {
    HvRam *r = ram_of(m, pa);
    if (!r || pa + 8 - r->pa > r->size) return -1;
    *out = __atomic_load_n((const uint64_t *)(const void *)(r->host + (pa - r->pa)), __ATOMIC_RELAXED);
    return 0;
}

static void mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out, int use_pwc) {
    *out = (HvWalk){0};
    uint64_t sctlr = cpu->sctlr_el1;
    if (!(sctlr & 1)) {
        /* MMU off: flat, everything allowed. Data is Device-nGnRnE, fetches Normal. */
        out->pa = va;
        out->r = out->w = out->x = 1;
        out->block_size = 1ull << 30;
        out->attr = acc == HV_ACC_EXEC ? 0xff : 0x00;
        return;
    }

    uint64_t tcr = cpu->tcr_el1;
    int hi = (va >> 55) & 1;
    int tbi = hi ? (tcr >> 38) & 1 : (tcr >> 37) & 1;
    int tbid = hi ? (tcr >> 52) & 1 : (tcr >> 51) & 1;
    if (acc == HV_ACC_EXEC && tbid) tbi = 0;
    uint32_t tsz = hi ? (tcr >> 16) & 63 : tcr & 63;
    int epd = hi ? (tcr >> 23) & 1 : (tcr >> 7) & 1;
    int hpd = hi ? (tcr >> 42) & 1 : (tcr >> 41) & 1;
    int g = granule_bits(hi ? (tcr >> 30) & 3 : (tcr >> 14) & 3, hi);
    if (tsz < 16) tsz = 16;
    if (tsz > 39) tsz = 39;
    int inputsize = 64 - (int)tsz;

    /* Bits above the input size must all match bit 55 (or bit 63 without TBI). */
    int top = tbi ? 55 : 63;
    uint64_t mask = (top - inputsize + 1 >= 64 ? ~0ull : ((1ull << (top - inputsize + 1)) - 1)) << inputsize;
    if ((va & mask) != (hi ? mask : 0) || epd) {
        out->fsc = HV_FSC_TRANSLATION(0);
        return;
    }

    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    int level = 4 - levels;
    uint64_t base = (hi ? cpu->ttbr1_el1 : cpu->ttbr0_el1) & OA_MASK & ~1ull;
    int ap_table = 0, pxn_table = 0, uxn_table = 0;

    HvPerCpu *pcs = use_pwc && g == 14 && level < 3 ? cpu->pc_state : NULL;
    uint64_t pwc_ttbr = 0, pwc_va = 0;
    uint32_t pwc_idx = 0, pwc_g0 = 0;
    if (pcs) {
        pwc_ttbr = base | ((uint64_t)tsz << 48) | ((uint64_t)hpd << 54) | ((uint64_t)hi << 55) | 1ull;
        pwc_va = va & ~((1ull << 25) - 1);
        pwc_idx = (uint32_t)(va >> 25) & (HV_PWC_SIZE - 1);
        pwc_g0 = __atomic_load_n(&pcs->pwc_gen, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&pcs->pwc[pwc_idx].tag_ttbr, __ATOMIC_ACQUIRE) == pwc_ttbr &&
            pcs->pwc[pwc_idx].tag_va == pwc_va) {
            base = pcs->pwc[pwc_idx].l3_base;
            pxn_table = pcs->pwc[pwc_idx].pxn_t;
            uxn_table = pcs->pwc[pwc_idx].uxn_t;
            ap_table = pcs->pwc[pwc_idx].ap_t;
            level = 3;
            pcs = NULL; /* already hit */
        }
    }

    for (;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t idx = (va >> shift) & ((1ull << idx_bits) - 1);
        uint64_t desc;
        if (read_desc(cpu->m, base + idx * 8, &desc) != 0) {
            out->fsc = 0x14 + level; /* synchronous external abort on a table walk */
            out->s1ptw = 1;
            return;
        }
        if (!(desc & 1)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3 && (desc & 2)) { /* table */
            base = desc & OA_MASK & ~((1ull << g) - 1);
            if (!hpd) {
                pxn_table |= (desc >> 59) & 1;
                uxn_table |= (desc >> 60) & 1;
                ap_table |= (desc >> 61) & 3;
            }
            if (level == 2 && pcs) {
                __atomic_store_n(&pcs->pwc[pwc_idx].tag_ttbr, 0, __ATOMIC_RELAXED);
                pcs->pwc[pwc_idx].tag_va = pwc_va;
                pcs->pwc[pwc_idx].l3_base = base;
                pcs->pwc[pwc_idx].pxn_t = (uint8_t)pxn_table;
                pcs->pwc[pwc_idx].uxn_t = (uint8_t)uxn_table;
                pcs->pwc[pwc_idx].ap_t = (uint8_t)ap_table;
                __atomic_store_n(&pcs->pwc[pwc_idx].tag_ttbr, pwc_ttbr, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&pcs->pwc_gen, __ATOMIC_SEQ_CST) != pwc_g0)
                    __atomic_store_n(&pcs->pwc[pwc_idx].tag_ttbr, 0, __ATOMIC_RELEASE);
            }
            continue;
        }
        if (level == 3 && !(desc & 2)) {
            out->fsc = HV_FSC_TRANSLATION(level);
            return;
        }
        if (level < 3) { /* block: 4K at levels 1-2, 16K and 64K at level 2 */
            if (level == 0 || (g != 12 && level == 1)) {
                out->fsc = HV_FSC_TRANSLATION(level);
                return;
            }
        }
        uint64_t size = 1ull << shift;
        out->block_size = size;
        out->pa = (desc & OA_MASK & ~(size - 1)) | (va & (size - 1));
        out->attr = (cpu->mair_el1 >> (((desc >> 2) & 7) * 8)) & 0xff;
        if (!(desc & (1u << 10))) {
            out->fsc = HV_FSC_ACCESS(level);
            return;
        }
        int ap = (desc >> 6) & 3;
        int uxn = ((desc >> 54) & 1) | uxn_table;
        int pxn = ((desc >> 53) & 1) | pxn_table;
        int el0_access = (ap & 1) && !(ap_table & 1);
        int read_only = (ap & 2) || (ap_table & 2);
        if (el == 0) {
            out->r = el0_access;
            out->w = el0_access && !read_only;
            out->x = !uxn;
        } else {
            int pan = (cpu->pstate_extra & HV_PSTATE_PAN) && el0_access;
            out->r = !pan;
            out->w = !pan && !read_only;
            /* EL1 never executes what EL0 can write. */
            out->x = !pxn && !(el0_access && !read_only);
        }
        if ((sctlr >> 19) & 1 && !read_only && (el == 0 ? el0_access : 1)) out->x = 0; /* WXN */
        int ok = acc == HV_ACC_READ ? out->r : acc == HV_ACC_WRITE ? out->w : out->x;
        if (!ok) out->fsc = HV_FSC_PERMISSION(level);
        return;
    }
}

void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out) {
    mmu_walk(cpu, va, acc, el, out, 0);
}

int hv_tlb_tmajor;

static inline void hv_zero_u64s(uint64_t *p, size_t n) {
    /* Volatile/barrier prevents clang from lowering this to libc _bzero (NEON q0 clobber). */
    for (size_t i = 0; i < n; i++) {
        p[i] = 0;
        __asm__ volatile("" ::: "memory");
    }
}

static inline void l1_fill_entry(HvCpu *cpu, uint32_t l2_slot, int table, const HvTlbEntry *e) {
    uint32_t s = l2_slot & (HV_L1_TLB_SIZE - 1);
    HvL1TlbEntry *lr = &cpu->l1_tlb[table * 2][s];
    uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_ACQUIRE);
    uint64_t add = e->addend;
    if (rt != HV_TLB_INVALID) {
        lr->addend = add;
        __atomic_store_n(&lr->tag, rt, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&lr->tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    }
    HvL1TlbEntry *lw = &cpu->l1_tlb[table * 2 + 1][s];
    uint64_t wt = __atomic_load_n(&e->write_tag, __ATOMIC_ACQUIRE);
    if (wt != HV_TLB_INVALID) {
        lw->addend = add;
        __atomic_store_n(&lw->tag, wt, __ATOMIC_SEQ_CST);
        /* Dekker check against concurrent hv_tlb_protect_code_page clearing e->write_tag. */
        if (__atomic_load_n(&e->write_tag, __ATOMIC_SEQ_CST) == HV_TLB_INVALID)
            __atomic_store_n(&lw->tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
    } else {
        __atomic_store_n(&lw->tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    }
}

static inline void l1_drop_code(HvCpu *cpu, uint16_t code) {
    uint32_t l2s = hv_tlb_tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
    int tbl = hv_tlb_tmajor ? (code >> HV_TLB_BITS) : (code & 3);
    if (tbl < 3) {
        cpu->l1_tlb[tbl * 2][l2s].tag = HV_TLB_INVALID;
        cpu->l1_tlb[tbl * 2 + 1][l2s].tag = HV_TLB_INVALID;
    }
}

static inline void l1_drop_slot(HvCpu *cpu, uint32_t l1_slot) {
    for (int t = 0; t < 6; t++)
        __atomic_store_n(&cpu->l1_tlb[t][l1_slot].tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
}

static void l1_drop_user(HvCpu *cpu) {
    memset(cpu->l1_tlb[0], 0x80, sizeof cpu->l1_tlb[0] * 2);
    for (int t = 2; t < 6; t++)
        for (uint32_t i = 0; i < HV_L1_TLB_SIZE; i++) {
            uint64_t tag = cpu->l1_tlb[t][i].tag;
            if (tag != HV_TLB_INVALID && !(((tag + HV_TLB_ADJ) >> 55) & 1))
                cpu->l1_tlb[t][i].tag = HV_TLB_INVALID;
        }
}

void hv_tlb_flush(HvCpu *cpu) {
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    pwc_clear_all(cpu->pc_state);
    memset(cpu->l1_tlb, 0x80, sizeof cpu->l1_tlb);
    if (cpu->m) cpu->m->stats.reset_why[0]++;
    hv_ijc_reset(cpu, 0); /* mappings changed: branch targets cached by VA are no longer trusted */
    hv_ijc_reset(cpu, 1);
    /* Only the entries filled since the last flush can be valid (both logs, unless one ran over). */
    uint32_t nu = cpu->nuser_fills, nk = cpu->nkernel_fills;
    if (!hv_knob[HV_K_FLUSHALL] && nu <= HV_USER_FILLS && nk <= HV_KERNEL_FILLS) {
        for (uint32_t k = 0; k < nu; k++) memset(&cpu->tlb[cpu->user_fills[k]], 0x80, sizeof cpu->tlb[0]);
        for (uint32_t k = 0; k < nk; k++) memset(&cpu->tlb[cpu->kernel_fills[k]], 0x80, sizeof cpu->tlb[0]);
    } else {
        memset(cpu->tlb, 0x80, sizeof cpu->tlb);
    }
    cpu->nuser_fills = 0;
    cpu->nkernel_fills = 0;
    hv_tlb_stash_drop(cpu, -1);
}

/* Clear the tables of one half (user tables are the even flags values, kernel ones odd). */
static uint32_t hint_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 52);
}

static void ijc_clear(HvCpu *cpu, int kernel) {
    if (!cpu->pc_state) return;
    memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    uint32_t used = cpu->pc_state->ijc_tables_used;
    for (int t = kernel; t < HV_IJC_TABLES; t += 2) {
        if (!(used >> t & 1)) continue;
        memset(cpu->pc_state->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8), 0, HV_IJC_TABLE_BYTES);
        cpu->pc_state->ijc_tables_used &= ~(1u << t);
    }
}

/* ASIDs live in TTBR0 unless TCR.A1 puts them in TTBR1; then every process looks alike to us. */
static int current_asid(HvCpu *cpu) {
    return (cpu->tcr_el1 >> 22) & 1 ? -1 : (int)(cpu->ttbr0_el1 >> 48);
}

#define SHARED_IJC_LO     0x180000000ull
#define SHARED_IJC_CHUNKS 128u /* 4 GB: [0x180000000, 0x280000000) */

static uint64_t user_l2_table(HvCpu *cpu, uint64_t ttbr0, uint64_t *attrs);

/* ---- the (user id, page) set ---- */

static uint64_t ucode_key(uint32_t cid, uint64_t va) {
    return ((uint64_t)cid << 40 | ((va >> HV_TLB_PAGE_BITS) & 0xffffffffffull)) + 1; /* never 0, the empty slot */
}

static uint32_t ucode_slot(uint64_t key) {
    return (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> (64 - HV_UCODE_BITS));
}

static void ucode_clear(HvPerCpu *m) {
    if (m) m->last_fill[0] = 0;
    if (m && m->ucode) memset(m->ucode, 0, (sizeof *m->ucode) << HV_UCODE_BITS);
    if (m) m->ucode_count = 0;
}

static inline void meta_begin(HvPerCpu *p) {
    if (p && p->ijc_meta_depth++ == 0) __atomic_add_fetch(&p->ijc_meta_seq, 1, __ATOMIC_SEQ_CST);
}

static inline void meta_end(HvPerCpu *p) {
    if (p && --p->ijc_meta_depth == 0) __atomic_add_fetch(&p->ijc_meta_seq, 1, __ATOMIC_RELEASE);
}

static int ucode_has(HvPerCpu *m, uint32_t cid, uint64_t va) {
    uint64_t key = ucode_key(cid, va);
    for (uint32_t i = ucode_slot(key);; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1)) {
        uint64_t v = __atomic_load_n(&m->ucode[i], __ATOMIC_ACQUIRE);
        if (v == key) return 1;
        if (!v) return 0;
    }
}

void hv_ucode_add(HvCpu *cpu, uint64_t va) {
    HvPerCpu *m = cpu->pc_state;
    uint32_t cid = (uint32_t)(hv_ijc_salt_for(cpu, va, 0) >> 48);
    if (!m || !cid) return;
    uint64_t key = ucode_key(cid, va);
    uint32_t i = ucode_slot(key);
    for (; m->ucode[i]; i = (i + 1) & ((1u << HV_UCODE_BITS) - 1))
        if (m->ucode[i] == key) return;
    if (m->ucode_count >= (1u << HV_UCODE_BITS) / 2) { /* half full: start the user half over */
        meta_begin(m);
        ucode_clear(m);
        hv_ijc_reset(cpu, 0);
        hv_ijc_switch(cpu);
        meta_end(m);
        cid = (uint32_t)(hv_ijc_salt_for(cpu, va, 0) >> 48);
        key = ucode_key(cid, va);
        i = ucode_slot(key);
    }
    __atomic_store_n(&m->ucode[i], key, __ATOMIC_RELEASE);
    m->ucode_count++;
}

/* A user id no tag in the tables uses yet; when they run out, empty the user tables and start over. */
static uint16_t fresh_cid(HvCpu *cpu) {
    if (cpu->next_cid == 0 || cpu->next_cid > 0xffff) {
        if (cpu->pc_state && cpu->pc_state->cid_chunks) memset(cpu->pc_state->cid_chunks, 0, 65536 * sizeof *cpu->pc_state->cid_chunks);
        if (cpu->pc_state) {
            cpu->pc_state->last_fill[0] = cpu->pc_state->last_fill[1] = 0;
            memset(cpu->pc_state->shared_ijc, 0, sizeof cpu->pc_state->shared_ijc);
            cpu->pc_state->shared_ijc_miss_streak = 0;
        }
        ijc_clear(cpu, 0);
        ucode_clear(cpu->pc_state);
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
        cpu->nasid_log = 0;
        cpu->next_cid = 1;
    }
    if (cpu->pc_state && cpu->pc_state->cid_chunks) {
        uint64_t *cc = cpu->pc_state->cid_chunks[cpu->next_cid];
        for (int i = 0; i < 4; i++) __atomic_store_n(&cc[i], 0, __ATOMIC_RELAXED);
    }
    return (uint16_t)cpu->next_cid++;
}

/* Empty a half of the return tables by giving it a new salt. From the CPU's own thread;
   the salts run out here, and it is the only one that may clear the tables. */
static void ret_new(HvCpu *cpu, int kernel) {
    if (cpu->ret_salt[kernel] >> 48 >= 0xf000) {
        hv_ret_clear(cpu); /* both halves: nothing is left under any salt */
        return;
    }
    __atomic_add_fetch(&cpu->ret_salt[kernel], 1ull << 48, __ATOMIC_RELAXED);
}

/* The same from another CPU's thread. 0 if it is too near running out to do it here. */
static int ret_new_remote(HvCpu *cpu, int kernel) {
    if (__atomic_load_n(&cpu->ret_salt[kernel], __ATOMIC_RELAXED) >> 48 >= 0xff00) return 0;
    __atomic_add_fetch(&cpu->ret_salt[kernel], 1ull << 48, __ATOMIC_RELAXED);
    return 1;
}

/* Update cpu->ijc_shared_salt for the current TTBR0. Processes whose 4 GB
   [0x180000000, 0x280000000) L2 descriptors (and L1 table attributes) match
   the snapshot byte-for-byte share cpu->shared_cid; any other process falls
   back seamlessly to its own private ijc_salt[0]. */
static void ijc_clear_page(HvCpu *cpu, uint64_t page, int kernel, uint64_t salt, int local);

static void ijc_drop_shared_chunk(HvCpu *cpu, uint32_t scid, uint32_t chunk) {
    HvPerCpu *pcs = cpu->pc_state;
    if (!pcs || !scid) return;
    uint64_t c = (SHARED_IJC_LO >> 25) + chunk;
    if (!(pcs->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1)) return;
    uint64_t ssalt = (uint64_t)scid << 48;
    uint64_t base = SHARED_IJC_LO + ((uint64_t)chunk << 25);
    for (uint64_t p = 0; p < (1ull << 11); p++) {
        uint64_t pg = base + (p << HV_TLB_PAGE_BITS);
        if (ucode_has(pcs, scid, pg)) ijc_clear_page(cpu, pg, 0, ssalt, 1);
    }
}

/* Update cpu->ijc_shared_salt for the current TTBR0. Up to HV_SHARED_IJC_GROUPS
   distinct shared-region groups (e.g. arm64e system daemons vs arm64 apps) can
   coexist without thrashing; any chunk whose L2 descriptor differs within a
   group (such as COW __DATA) is marked in priv, cleared from that group's cid,
   and never cached under it again. If 16 consecutive switches miss all groups,
   the LRU group is re-seeded from the current process. */
static void ijc_update_shared(HvCpu *cpu) {
    HvPerCpu *pcs = cpu->pc_state;
    if (!hv_knob[HV_K_SHAREDIJC] || current_asid(cpu) < 0 || !cpu->m || !pcs) {
        cpu->ijc_shared_salt = cpu->ijc_salt[0];
        return;
    }
    uint64_t attrs = 0, l2 = user_l2_table(cpu, cpu->ttbr0_el1, &attrs);
    const uint64_t base_off = (SHARED_IJC_LO >> 25) * 8;
    const uint64_t bytes = (uint64_t)SHARED_IJC_CHUNKS * 8;
    HvRam *r = l2 ? ram_of(cpu->m, l2 + base_off) : NULL;
    if (!r || l2 + base_off + bytes - r->pa > r->size) {
        cpu->ijc_shared_salt = cpu->ijc_salt[0];
        return;
    }
    const uint64_t *p = (const uint64_t *)(const void *)(r->host + (l2 + base_off - r->pa));
    uint64_t cur[SHARED_IJC_CHUNKS];
    int any = 0;
    for (uint32_t i = 0; i < SHARED_IJC_CHUNKS; i++) {
        uint64_t d = __atomic_load_n(&p[i], __ATOMIC_RELAXED);
        cur[i] = d;
        if (d & 1) any = 1;
    }
    if (!any) {
        cpu->ijc_shared_salt = cpu->ijc_salt[0];
        return;
    }
    int best = -1, best_matched = 0, best_mismatched = 0x7fffffff;
    uint64_t best_priv[2] = {0, 0};
    int empty = -1;
    for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
        if (!pcs->shared_ijc[g].valid) {
            if (empty < 0) empty = g;
            continue;
        }
        if (pcs->shared_ijc[g].l1_attrs != attrs) continue;
        int matched = 0, mismatched = 0, code_conflict = 0;
        uint16_t scid = pcs->shared_ijc[g].cid;
        uint64_t new_priv[2] = {0, 0};
        for (uint32_t i = 0; i < SHARED_IJC_CHUNKS; i++) {
            if (pcs->shared_ijc[g].priv[i >> 6] & (1ull << (i & 63))) continue;
            uint64_t a = pcs->shared_ijc[g].l2[i], b = cur[i];
            if ((a & 1) && (b & 1)) {
                if (a == b) matched++;
                else {
                    uint64_t c = (SHARED_IJC_LO >> 25) + i;
                    int has_code = (scid && (pcs->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1)) ||
                                   ((pcs->shared_code_chunks[i >> 6] >> (i & 63)) & 1);
                    if (has_code) {
                        code_conflict = 1;
                        break;
                    }
                    mismatched++;
                    new_priv[i >> 6] |= 1ull << (i & 63);
                }
            }
        }
        if (code_conflict || !matched || mismatched > matched * 2) continue;
        if (matched > best_matched || (matched == best_matched && mismatched < best_mismatched)) {
            best = g;
            best_matched = matched;
            best_mismatched = mismatched;
            best_priv[0] = new_priv[0];
            best_priv[1] = new_priv[1];
        }
    }
    int slot = best;
    if (slot >= 0) {
        if (best_priv[0] | best_priv[1]) {
            pcs->shared_ijc[slot].priv[0] |= best_priv[0];
            pcs->shared_ijc[slot].priv[1] |= best_priv[1];
            pcs->shared_ijc[slot].confirmed[0] &= ~best_priv[0];
            pcs->shared_ijc[slot].confirmed[1] &= ~best_priv[1];
            for (uint32_t i = 0; i < SHARED_IJC_CHUNKS; i++)
                if (best_priv[i >> 6] & (1ull << (i & 63))) ijc_drop_shared_chunk(cpu, pcs->shared_ijc[slot].cid, i);
        }
        int distinct_l2 = l2 != pcs->shared_ijc[slot].seed_l2;
        for (uint32_t i = 0; i < SHARED_IJC_CHUNKS; i++) {
            if (pcs->shared_ijc[slot].priv[i >> 6] & (1ull << (i & 63))) continue;
            uint64_t a = pcs->shared_ijc[slot].l2[i], b = cur[i];
            if (!(a & 1) && (b & 1)) pcs->shared_ijc[slot].l2[i] = b;
            else if (distinct_l2 && (a & 1) && a == b)
                pcs->shared_ijc[slot].confirmed[i >> 6] |= 1ull << (i & 63);
        }
        pcs->shared_ijc_miss_streak = 0;
    } else if (empty >= 0) {
        slot = empty;
        copy_u64_noreg(pcs->shared_ijc[slot].l2, cur, SHARED_IJC_CHUNKS);
        pcs->shared_ijc[slot].l1_attrs = attrs;
        pcs->shared_ijc[slot].seed_l2 = l2;
        pcs->shared_ijc[slot].priv[0] = pcs->shared_ijc[slot].priv[1] = 0;
        pcs->shared_ijc[slot].confirmed[0] = pcs->shared_ijc[slot].confirmed[1] = 0;
        pcs->shared_ijc[slot].valid = 1;
        pcs->shared_ijc[slot].cid = 0;
        pcs->shared_ijc_miss_streak = 0;
    } else if (++pcs->shared_ijc_miss_streak >= 16) {
        slot = 0;
        for (int g = 1; g < HV_SHARED_IJC_GROUPS; g++)
            if (pcs->shared_ijc[g].used < pcs->shared_ijc[slot].used) slot = g;
        copy_u64_noreg(pcs->shared_ijc[slot].l2, cur, SHARED_IJC_CHUNKS);
        pcs->shared_ijc[slot].l1_attrs = attrs;
        pcs->shared_ijc[slot].seed_l2 = l2;
        pcs->shared_ijc[slot].priv[0] = pcs->shared_ijc[slot].priv[1] = 0;
        pcs->shared_ijc[slot].confirmed[0] = pcs->shared_ijc[slot].confirmed[1] = 0;
        pcs->shared_ijc[slot].valid = 1;
        pcs->shared_ijc[slot].cid = 0;
        pcs->shared_ijc_miss_streak = 0;
    } else {
        if (cpu->m->stats_interval) cpu->m->stats.shared_ijc_misses++;
        cpu->ijc_shared_salt = cpu->ijc_salt[0];
        return;
    }
    if (!pcs->shared_ijc[slot].cid) {
        uint16_t scid = fresh_cid(cpu);
        /* If fresh_cid wrapped and cleared asid_cid/shared_ijc, restore current ASID and re-seed slot 0. */
        int asid = current_asid(cpu);
        if (asid >= 0 && !cpu->asid_cid[asid]) {
            uint64_t base = cpu->ttbr0_el1 & OA_MASK & ~1ull;
            cpu->asid_cid[asid] = fresh_cid(cpu);
            cpu->asid_base[asid] = base;
            cpu->cid_asid[cpu->asid_cid[asid]] = (uint16_t)asid;
            cpu->asid_log[cpu->nasid_log++] = (uint16_t)asid;
            cpu->ijc_salt[0] = (uint64_t)cpu->asid_cid[asid] << 48;
            slot = 0;
            copy_u64_noreg(pcs->shared_ijc[slot].l2, cur, SHARED_IJC_CHUNKS);
            pcs->shared_ijc[slot].l1_attrs = attrs;
            pcs->shared_ijc[slot].seed_l2 = l2;
            pcs->shared_ijc[slot].priv[0] = pcs->shared_ijc[slot].priv[1] = 0;
            pcs->shared_ijc[slot].confirmed[0] = pcs->shared_ijc[slot].confirmed[1] = 0;
            pcs->shared_ijc[slot].valid = 1;
        }
        pcs->shared_ijc[slot].cid = scid;
    }
    pcs->shared_ijc[slot].used = ++pcs->shared_ijc_clock;
    if (cpu->m->stats_interval) cpu->m->stats.shared_ijc_hits++;
    cpu->ijc_shared_salt = (uint64_t)pcs->shared_ijc[slot].cid << 48;
}

/* Must run inside meta_begin/meta_end and only when nasid_log == HV_ASID_LOG.
   Drops dead ASIDs (cleared by hv_ijc_drop_asid) and duplicates in place without libc
   so normal churn never overflows HV_ASID_LOG and triggers whole-user-half IJC resets. */
static void asid_log_compact(HvCpu *cpu) {
    uint32_t n = cpu->nasid_log;
    if (n > HV_ASID_LOG) return;
    uint32_t out = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint16_t a = cpu->asid_log[i];
        if (!cpu->asid_cid[a]) continue;
        int dup = 0;
        for (uint32_t j = 0; j < out; j++)
            if (cpu->asid_log[j] == a) { dup = 1; break; }
        if (!dup) cpu->asid_log[out++] = a;
    }
    cpu->nasid_log = out;
}

void hv_ijc_switch(HvCpu *cpu) {
    meta_begin(cpu->pc_state);
    int asid = current_asid(cpu);
    ret_new(cpu, 0); /* a switch forgets the old process's returns: its frames miss once at worst */
    if (asid < 0) { /* no ASIDs to tell processes apart: a switch forgets the old one */
        cpu->ijc_salt[0] = (uint64_t)fresh_cid(cpu) << 48;
        cpu->ijc_shared_salt = cpu->ijc_salt[0];
        meta_end(cpu->pc_state);
        return;
    }
    uint64_t base = cpu->ttbr0_el1 & OA_MASK & ~1ull;
    uint16_t had = cpu->asid_cid[asid];
    if (!had || cpu->asid_base[asid] != base) {
        if (!had && cpu->nasid_log == HV_ASID_LOG) asid_log_compact(cpu);
        uint16_t ncid = fresh_cid(cpu);
        cpu->asid_cid[asid] = ncid;
        cpu->asid_base[asid] = base;
        cpu->cid_asid[ncid] = (uint16_t)asid;
        if (!had || !cpu->nasid_log) {
            if (cpu->nasid_log < HV_ASID_LOG) cpu->asid_log[cpu->nasid_log] = (uint16_t)asid;
            if (cpu->nasid_log <= HV_ASID_LOG) cpu->nasid_log++;
        }
    }
    cpu->ijc_salt[0] = (uint64_t)cpu->asid_cid[asid] << 48;
    ijc_update_shared(cpu);
    meta_end(cpu->pc_state);
}

void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid) {
    meta_begin(cpu->pc_state);
    if (cpu->m) cpu->m->stats.ijc_resets++;
    cpu->asid_cid[asid] = 0;
    /* ASIDE1IS may precede freeing/recycling an L3 table page shared in shared_ijc;
       invalidate shared_ijc entries so a later process cannot inherit stale blocks. */
    HvPerCpu *pcs = cpu->pc_state;
    int had_shared = 0;
    if (pcs) {
        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
            if (pcs->shared_ijc[g].valid || pcs->shared_ijc[g].cid) {
                pcs->shared_ijc[g].valid = 0;
                pcs->shared_ijc[g].l1_attrs = 0;
                pcs->shared_ijc[g].seed_l2 = 0;
                pcs->shared_ijc[g].cid = 0;
                pcs->shared_ijc[g].confirmed[0] = pcs->shared_ijc[g].confirmed[1] = 0;
                pcs->shared_ijc[g].priv[0] = pcs->shared_ijc[g].priv[1] = 0;
                had_shared = 1;
            }
        }
    }
    int cur = current_asid(cpu);
    if (had_shared) hv_ijc_reset(cpu, 0);
    if (cur == asid || cur < 0 || had_shared) hv_ijc_switch(cpu); /* without ASIDs or after shared drop, refresh current */
    meta_end(cpu->pc_state);
}

void hv_ijc_reset(HvCpu *cpu, int kernel) {
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.ijc_reset_kind[kernel ? 1 : 0]++;
    ret_new(cpu, kernel);
    if (cpu->pc_state) cpu->pc_state->last_fill[0] = cpu->pc_state->last_fill[1] = 0;
    /* Every entry of the half is dead now (new ids or kernel generation): so are their hints. */
    if (cpu->pc_state) memset(cpu->pc_state->ijc_hint[kernel], 0, sizeof cpu->pc_state->ijc_hint[kernel]);
    if (cpu->m) {
        cpu->m->stats.ijc_resets++;
        memset(cpu->pc_state->ijc_pages[kernel], 0, sizeof cpu->pc_state->ijc_pages[kernel]);
    }
    if (kernel) {
        /* Kernel VAs have 0xffff in bits 63..48, so the salt must not make that 0 (the empty tag). */
        if (++cpu->kernel_gen >= 0xffff) {
            ijc_clear(cpu, 1);
            cpu->kernel_gen = 1;
        }
        cpu->ijc_salt[1] = (uint64_t)cpu->kernel_gen << 48;
        return;
    }
    meta_begin(cpu->pc_state);
    /* Every process gets a new user id: clear the ids given since the last time (all, if the log ran over).
       The (id, page) set keeps the dead ids' pages (no live id matches them) until it is half full. */
    if (cpu->nasid_log <= HV_ASID_LOG)
        for (uint32_t k = 0; k < cpu->nasid_log; k++) cpu->asid_cid[cpu->asid_log[k]] = 0;
    else
        memset(cpu->asid_cid, 0, sizeof cpu->asid_cid);
    cpu->nasid_log = 0;
    if (cpu->pc_state) {
        memset(cpu->pc_state->shared_ijc, 0, sizeof cpu->pc_state->shared_ijc);
        cpu->pc_state->shared_ijc_miss_streak = 0;
        cpu->pc_state->last_fill[0] = 0;
    }
    hv_ijc_switch(cpu);
    meta_end(cpu->pc_state);
}

/* TTBR0 changed or an ASID was dropped: only user-half (TTBR0) translations go;
   the kernel's TTBR1 entries stay. */
void hv_tlb_flush_user(HvCpu *cpu) {
    if (cpu->m) cpu->m->stats.tlb_flushes++;
    pwc_clear_all(cpu->pc_state);
    uint32_t n = cpu->nuser_fills;
    cpu->nuser_fills = 0;
    if (n <= HV_USER_FILLS) {
        for (uint32_t k = 0; k < n; k++) {
            uint16_t code = cpu->user_fills[k];
            HvTlbEntry *e = &cpu->tlb[0] + code;
            uint64_t tag = e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
            if (e->read_tag != HV_TLB_INVALID || e->exec_tag != HV_TLB_INVALID || e->write_tag != HV_TLB_INVALID)
                if (!((tag >> 55) & 1)) memset(e, 0x80, sizeof *e), l1_drop_code(cpu, code);
        }
        return;
    }
    l1_drop_user(cpu);
    for (int t = 0; t < 3; t++)
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            uint64_t tag = e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
            if (e->read_tag != HV_TLB_INVALID || e->exec_tag != HV_TLB_INVALID || e->write_tag != HV_TLB_INVALID) if (!((tag >> 55) & 1)) memset(e, 0x80, sizeof *e);
        }
}

/* A TLBI for a big user range: only the user entries filled since the last
   flush that fall in it (all of them if there were too many to list). */
void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    pwc_drop_range(cpu->pc_state, va, (len + PAGE_MASK) >> HV_TLB_PAGE_BITS);
    uint32_t n = cpu->nuser_fills;
    if (n > HV_USER_FILLS) {
        hv_tlb_flush_user(cpu);
        return;
    }
    if (cpu->m) if (cpu->m->stats_interval) cpu->m->stats.tlb_range_flushes++;
    uint64_t lo = va & 0x00ffffffffffffffull;
    for (uint32_t k = 0; k < n; k++) {
        uint16_t code = cpu->user_fills[k];
        HvTlbEntry *e = &cpu->tlb[0] + code;
        if (e->read_tag == HV_TLB_INVALID && e->exec_tag == HV_TLB_INVALID && e->write_tag == HV_TLB_INVALID) continue;
        uint64_t tag = e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
        if ((tag >> 55) & 1) continue; /* the slot holds a kernel page by now */
        /* Any overlap (a 4 KB-granule range may start inside the page); tagged addresses: by the low 56 bits. */
        uint64_t pg = tag & 0x00ffffffffffffffull;
        if (pg < lo + len && pg + PAGE_MASK + 1 > lo) memset(e, 0x80, sizeof *e), l1_drop_code(cpu, code);
    }
}

/* A big range of kernel VAs. A full flush here also dropped every process's entries and both halves of the branch
   caches, and macOS 27 sends ranges like this hundreds of times a second (a phone running it did 120-260 full flushes a
   second, Sequoia none). Up to 64 MB page by page, as small ranges are; past that, a scan for kernel entries in the range
   and the kernel half of the branch caches. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len) {
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.kernel_ranges++;
    pwc_drop_range(cpu->pc_state, va, (len + PAGE_MASK) >> HV_TLB_PAGE_BITS);
    uint64_t first = va & ~(uint64_t)PAGE_MASK;
    if (len <= (4096ull << HV_TLB_PAGE_BITS)) {
        for (uint64_t p = first; p < va + len; p += 1ull << HV_TLB_PAGE_BITS) hv_tlb_flush_va_asid(cpu, p, -1);
        return;
    }
    uint64_t lo = first & 0x00ffffffffffffffull, hi = (va + len) & 0x00ffffffffffffffull; /* tagged addresses: by the low 56 bits */
    for (int t = 0; t < 3; t++)
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            if (e->read_tag == HV_TLB_INVALID && e->exec_tag == HV_TLB_INVALID && e->write_tag == HV_TLB_INVALID) continue;
            uint64_t tag = e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
            if (!((tag >> 55) & 1)) continue; /* a process's page */
            uint64_t pg = tag & 0x00ffffffffffffffull;
            if (pg < hi && pg + PAGE_MASK + 1 > lo) memset(e, 0x80, sizeof *e);
        }
    for (int t = 0; t < 6; t++)
        for (uint32_t i = 0; i < HV_L1_TLB_SIZE; i++) {
            uint64_t tag = cpu->l1_tlb[t][i].tag;
            if (tag == HV_TLB_INVALID) continue;
            uint64_t va_pg = tag + HV_TLB_ADJ;
            if (!((va_pg >> 55) & 1)) continue;
            uint64_t pg = va_pg & 0x00ffffffffffffffull;
            if (pg < hi && pg + PAGE_MASK + 1 > lo) cpu->l1_tlb[t][i].tag = HV_TLB_INVALID;
        }
    hv_ijc_reset(cpu, 1);
}

/* A page just got translated code: writes to it must take the slow path from now
   on, so drop just the write permission of the entries that map it. */
static int maps_writable(const HvTlbEntry *e, const uint8_t *host_page) {
    return e->write_tag != HV_TLB_INVALID && (const uint8_t *)(uintptr_t)(e->write_tag + HV_TLB_ADJ + e->addend) == host_page;
}

/* RAM page pg just became code: drop write permission from cpu's entries for it. */
void hv_tlb_protect_code_page(HvCpu *cpu, HvRam *ram, uint64_t pg) {
    uint64_t *hint = &ram->whint[(size_t)cpu->index * ram->npages + pg];
    uint64_t h = __atomic_exchange_n(hint, 0, __ATOMIC_SEQ_CST);
    const uint8_t *host_page = ram->host + (pg << HV_TLB_PAGE_BITS);
    if (cpu->m) if (cpu->m->stats_interval) cpu->m->stats.protect_kind[h & HV_WHINT_MANY ? 2 : h ? 1 : 0]++;
    if (h & HV_WHINT_MANY) {
        hv_tlb_protect_code(cpu, host_page);
        return;
    }
    for (int k = 0; k < 3; k++) {
        uint64_t c = h >> (16 * k) & 0xffff;
        if (!c) continue;
        uint32_t code = (uint32_t)(c - 1);
        HvTlbEntry *e = &cpu->tlb[0] + code;
        if (maps_writable(e, host_page)) {
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
            uint32_t l1s = (hv_tlb_tmajor ? code : (code >> 2)) & (HV_L1_TLB_SIZE - 1);
            int tbl = hv_tlb_tmajor ? (int)(code >> HV_TLB_BITS) : (int)(code & 3);
            if (tbl < 3) __atomic_store_n(&cpu->l1_tlb[tbl * 2 + 1][l1s].tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
        }
    }
}

void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page) {
    for (int t = 0; t < 3; t++)
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++) {
            HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
            if (__atomic_load_n(&e->write_tag, __ATOMIC_RELAXED) != HV_TLB_INVALID &&
                (const uint8_t *)(uintptr_t)(e->write_tag + HV_TLB_ADJ + e->addend) == host_page)
                __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
        }
    for (int t = 1; t < 6; t += 2)
        for (uint32_t i = 0; i < HV_L1_TLB_SIZE; i++) {
            HvL1TlbEntry *l1 = &cpu->l1_tlb[t][i];
            if (__atomic_load_n(&l1->tag, __ATOMIC_RELAXED) != HV_TLB_INVALID &&
                (const uint8_t *)(uintptr_t)(l1->tag + HV_TLB_ADJ + l1->addend) == host_page)
                __atomic_store_n(&l1->tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
        }
}

/* Forget one salt's cached targets in one 16 KB page. A page's 4096 possible
   targets have 4096 known slots in each table, so only those are looked at. */
/* local: cpu itself (it may empty the page's hint slot afterwards). */
static void ijc_clear_page(HvCpu *cpu, uint64_t page, int kernel, uint64_t salt, int local) {
    HvPerCpu *m = cpu->pc_state;
    uint64_t key = (page ^ salt) | 1;
    __typeof__(m->ijc_hint[0][0]) *h = &m->ijc_hint[kernel][hint_slot(key)];
    uint64_t hk = __atomic_load_n(&h->key, __ATOMIC_ACQUIRE);
    /* Another key's slot means this one has filled nothing since its own drop or the last reset. */
    uint64_t bits = hk == key ? __atomic_load_n(&h->bits, __ATOMIC_RELAXED) : hk == ~0ull ? ~0ull : 0;
    if (!bits) return;
    for (int t = kernel; t < HV_IJC_TABLES; t += 2) {
        if (!(m->ijc_tables_used >> t & 1)) continue;
        uint64_t *tab = m->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8);
        for (uint32_t piece = 0; piece < 64; piece++) {
            if (!(bits >> piece & 1)) continue;
            for (uint32_t o = piece * 64; o < piece * 64 + 64; o++) {
                uint64_t tag = (page | (uint64_t)o << 2) ^ salt;
                uint64_t *ent = tab + (size_t)hv_ijc_index(tag) * 2;
                if (ent[0] == tag) ent[0] = 0;
                if (ent[2] == tag) ent[2] = 0;
            }
        }
    }
    if (local && hk == key) h->key = 0, h->bits = 0;
}

/* The page may hold cached branch targets even if its TLB entry is gone: forget
   them, if the filters say it has any. */
/* remote: another CPU doing it (hv_tlbi_drop_remote_va): returns 1 if done,
   0 if raced with a metadata switch/reset (caller retries), -1 if only cpu itself can do it. */
static int ijc_drop_va(HvCpu *cpu, uint64_t va, int asid, int remote, int fetched_hint) {
    int kernel = (va >> 55) & 1;
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    {   /* A return may lead into the page. For the kernel only if it is code the CPU has run;
           xnu remaps data all the time and its code hardly ever. For a process only if it is the
           one running: a switch forgets the returns of the others anyway. */
        uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
        uint32_t sl = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        const HvTlbEntry *t1 = hv_tlb_ent(cpu, sl, 1), *t2 = hv_tlb_ent(cpu, sl, 2);
        int some = kernel ? (fetched_hint || t1->exec_tag == hv_exec_key(page, t1->addend) || t2->exec_tag == hv_exec_key(page, t2->addend))
                          : (asid < 0 || asid == current_asid(cpu) || current_asid(cpu) < 0);
        if (some) {
            if (!remote) ret_new(cpu, kernel);
            else if (!ret_new_remote(cpu, kernel)) return -1;
        }
    }
    if (m && p) {
        int drop = 0;
        if (kernel) {
            uint32_t k = hv_ijc_key(va, cpu->ijc_salt[1]);
            drop = p->ijc_keyed[k >> 6] >> (k & 63) & 1;
        } else if (asid < 0) { /* every address space: any process's targets in the page count */
            uint32_t h = (uint32_t)(va >> HV_TLB_PAGE_BITS) & 0xffff;
            drop = p->ijc_pages[0][h >> 6] >> (h & 63) & 1;
        } else {
            uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
            drop = (salt >> 48) && ucode_has(p, (uint32_t)(salt >> 48), va);
        }
        if (drop) {
            uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            if (kernel) {
                m->stats.reset_why[3]++;
                ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], !remote);
            } else if (asid < 0) {
                /* Drop just this page from every live user cid (and shared_cid) instead of resetting the whole user half.
                   Remotely, bracket with ijc_meta_seq so a concurrent switch/reset is detected and retried cleanly. */
                uint32_t m1 = 0;
                if (remote) {
                    m1 = __atomic_load_n(&p->ijc_meta_seq, __ATOMIC_SEQ_CST);
                    if (m1 & 1) return 0;
                }
                int cur_asid = current_asid(cpu);
                if (cur_asid < 0) {
                    m->stats.reset_why[2]++;
                    ijc_clear_page(cpu, page, 0, __atomic_load_n(&cpu->ijc_salt[0], __ATOMIC_RELAXED), !remote);
                } else {
                    uint32_t nlog = __atomic_load_n(&cpu->nasid_log, __ATOMIC_ACQUIRE);
                    if (nlog > HV_ASID_LOG) {
                        if (remote) return -1;
                        if (m->stats_interval) m->stats.reset5_why[0]++;
                        m->stats.reset_why[5]++;
                        hv_ijc_reset(cpu, 0);
                    } else {
                        m->stats.reset_why[2]++;
                        for (uint32_t k = 0; k < nlog; k++) {
                            uint16_t a = __atomic_load_n(&cpu->asid_log[k], __ATOMIC_RELAXED);
                            uint32_t cid = __atomic_load_n(&cpu->asid_cid[a], __ATOMIC_RELAXED);
                            if (cid && ucode_has(p, cid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, !remote);
                        }
                        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                            uint16_t scid = __atomic_load_n(&p->shared_ijc[g].cid, __ATOMIC_RELAXED);
                            if (scid && ucode_has(p, scid, page))
                                ijc_clear_page(cpu, page, 0, (uint64_t)scid << 48, !remote);
                        }
                    }
                }
                if (remote && __atomic_load_n(&p->ijc_meta_seq, __ATOMIC_SEQ_CST) != m1) return 0;
            } else {
                m->stats.reset_why[2]++;
                ijc_clear_page(cpu, page, 0, current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48, !remote);
            }
        }
        /* A shared-region VA may also live under a shared_ijc group's cid. */
        if (!kernel && asid >= 0 && hv_va_in_shared_ijc(va)) {
            uint64_t page = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                uint16_t scid = __atomic_load_n(&p->shared_ijc[g].cid, __ATOMIC_RELAXED);
                if (scid && ucode_has(p, scid, va)) {
                    m->stats.reset_why[2]++;
                    ijc_clear_page(cpu, page, 0, (uint64_t)scid << 48, !remote);
                }
            }
        }
    }
    return 1;
}

void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid) {
    ijc_drop_va(cpu, va, asid, 0, 0);
}

static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid);

void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid) {
    /* Tagged addresses may sit in any slot's tag byte, so check by the low 56 bits. */
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    pwc_drop_va(cpu->pc_state, va);
    hv_ijc_drop_va(cpu, va, asid);
    /* The stashes are the callers': this runs once per page of a range TLBI, and a
       whole-stash drop here made every multi-page unmap of a switched-out process
       cost it its entire stash -- the next time the process ran, it refilled its
       whole TLB (the "dropped by a TLBI" stat, 125-155 entries each). A range's
       pages go in one pass (hv_tlb_stash_drop_range, sysreg.c), a single page goes
       through hv_tlb_flush_va_page, and the kernel-range flusher that loops this
       for kernel pages has no stash to touch: the stashes hold the user half. */
    for (int el = 0; el < 3; el++) {
        HvTlbEntry *e = hv_tlb_ent(cpu, idx, el);
        tlb_ent_clear(e);
    }
    l1_drop_slot(cpu, idx & (HV_L1_TLB_SIZE - 1));
}

/* One page (a TLBI by VA): as hv_tlb_flush_va_asid, but in the stashes only that page's entries go,
   not every entry of the address space (macOS 27 sends tens of thousands a second, and each made a
   process refill its whole TLB the next time it ran). */
void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid) {
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    pwc_drop_va(cpu->pc_state, va);
    hv_ijc_drop_va(cpu, va, asid);
    if (!((va >> 55) & 1) && cpu->pc_state) stash_drop_va(cpu->pc_state, va, asid);
    for (int el = 0; el < 3; el++) {
        HvTlbEntry *e = hv_tlb_ent(cpu, idx, el);
        tlb_ent_clear(e);
    }
    l1_drop_slot(cpu, idx & (HV_L1_TLB_SIZE - 1));
}

/* A TLBI by range too big to do page by page in the TLB (which then drops its
   user half): forget cached branch targets only in the range's code pages. */
void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid) {
    HvMachine *m = cpu->m;
    if (!m) return;
    if (asid < 0) { /* every address space */
        ret_new(cpu, 0);
        if (!len || va + len < va) return;
        uint64_t first = va >> HV_TLB_PAGE_BITS, last = (va + len - 1) >> HV_TLB_PAGE_BITS;
        uint64_t npages = last - first + 1;
        if (cpu->pc_state && current_asid(cpu) >= 0 && cpu->nasid_log <= HV_ASID_LOG) {
            HvPerCpu *pcs = cpu->pc_state;
            if (npages <= 4096) {
                uint32_t hits = 0;
                for (uint64_t p = first; p <= last && hits <= 64; p++) {
                    uint32_t h = (uint32_t)p & 0xffff;
                    if (pcs->ijc_pages[0][h >> 6] >> (h & 63) & 1) hits++;
                }
                if (hits == 0) {
                    if (m->stats_interval) m->stats.range_spared++;
                    return;
                }
                if (hits <= 64) {
                    for (uint64_t p = first; p <= last; p++) {
                        uint32_t h = (uint32_t)p & 0xffff;
                        if (!(pcs->ijc_pages[0][h >> 6] >> (h & 63) & 1)) continue;
                        uint64_t pg = p << HV_TLB_PAGE_BITS;
                        for (uint32_t k = 0; k < cpu->nasid_log; k++) {
                            uint32_t cid = cpu->asid_cid[cpu->asid_log[k]];
                            if (cid && ucode_has(pcs, cid, pg)) {
                                m->stats.reset_why[2]++;
                                ijc_clear_page(cpu, pg, 0, (uint64_t)cid << 48, 1);
                            }
                        }
                        if (hv_va_in_shared_ijc(pg)) {
                            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                                uint16_t scid = pcs->shared_ijc[g].cid;
                                if (scid && ucode_has(pcs, scid, pg)) {
                                    m->stats.reset_why[2]++;
                                    ijc_clear_page(cpu, pg, 0, (uint64_t)scid << 48, 1);
                                }
                            }
                        }
                    }
                    return;
                }
                if (m->stats_interval) m->stats.reset5_why[3]++;
            } else {
                /* Range > 64 MB: check each live cid and shared_ijc group via cid_chunks[]
                   (32 MB granularity mod 8 GB) instead of wiping the whole user IJC + shared_ijc. */
                uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25;
                if (c1 - c0 < 255) {
                    uint64_t rmask[4] = {0, 0, 0, 0};
                    for (uint64_t c = c0; c <= c1; c++)
                        rmask[(c & 255) >> 6] |= 1ull << (c & 63);
                    int cur_asid = current_asid(cpu);
                    int need_switch = 0;
                    uint32_t dropped_p = 0, dropped_s = 0, cleared_p = 0;
                    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
                        uint16_t a = cpu->asid_log[k];
                        uint32_t cid = cpu->asid_cid[a];
                        if (!cid) continue;
                        const uint64_t *cc = pcs->cid_chunks[cid];
                        if (!((cc[0] & rmask[0]) | (cc[1] & rmask[1]) | (cc[2] & rmask[2]) | (cc[3] & rmask[3])))
                            continue;
                        uint64_t sn = 0;
                        for (uint64_t c = c0; c <= c1 && sn < 2048; c++)
                            if (cc[(c & 255) >> 6] >> (c & 63) & 1) {
                                uint64_t pa = c << 11 > first ? c << 11 : first;
                                uint64_t pb = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
                                sn += pb - pa + 1;
                            }
                        if (sn >= 2048) {
                            meta_begin(pcs);
                            cpu->asid_cid[a] = 0;
                            meta_end(pcs);
                            if (m->stats_interval) m->stats.ijc_reset_kind[3]++;
                            dropped_p++;
                            if (a == cur_asid) need_switch = 1;
                        } else if (sn > 0) {
                            uint64_t psalt = (uint64_t)cid << 48;
                            for (uint64_t c = c0; c <= c1; c++) {
                                if (!(cc[(c & 255) >> 6] >> (c & 63) & 1)) continue;
                                uint64_t pa = c << 11 > first ? c << 11 : first;
                                uint64_t pb = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
                                for (uint64_t p = pa; p <= pb; p++)
                                    if (ucode_has(pcs, cid, p << HV_TLB_PAGE_BITS)) {
                                        m->stats.reset_why[2]++;
                                        ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, psalt, 1);
                                        cleared_p++;
                                    }
                            }
                        }
                    }
                    uint64_t sh_lo = SHARED_IJC_LO;
                    uint64_t sh_hi = SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25);
                    if (va < sh_hi && va + len > sh_lo) {
                        uint64_t lo = va > sh_lo ? va : sh_lo;
                        uint64_t hi = va + len < sh_hi ? va + len : sh_hi;
                        uint64_t sfirst = lo >> HV_TLB_PAGE_BITS, slast = (hi - 1) >> HV_TLB_PAGE_BITS;
                        uint64_t sc0 = lo >> 25, sc1 = (hi - 1) >> 25;
                        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                            uint32_t scid = pcs->shared_ijc[g].cid;
                            if (!scid) continue;
                            const uint64_t *cc = pcs->cid_chunks[scid];
                            uint64_t sn = 0;
                            for (uint64_t c = sc0; c <= sc1 && sn < 4096; c++)
                                if (cc[(c & 255) >> 6] >> (c & 63) & 1) {
                                    uint64_t pa = c << 11 > sfirst ? c << 11 : sfirst;
                                    uint64_t pb = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                                    sn += pb - pa + 1;
                                }
                            if (sn >= 4096) {
                                uint64_t ssalt = (uint64_t)scid << 48;
                                meta_begin(pcs);
                                /* Drop only cid (invalidates all cached targets in this group); keep valid/l2/confirmed/priv
                                   intact so shared_tlb and the next switch don't lose all 114 confirmed chunks. */
                                pcs->shared_ijc[g].cid = 0;
                                meta_end(pcs);
                                if (m->stats_interval) m->stats.shared_ijc_range_drops++;
                                dropped_s++;
                                if (ssalt == cpu->ijc_shared_salt) need_switch = 1;
                            } else if (sn > 0) {
                                uint64_t ssalt = (uint64_t)scid << 48;
                                for (uint64_t c = sc0; c <= sc1; c++) {
                                    if (!(cc[(c & 255) >> 6] >> (c & 63) & 1)) continue;
                                    uint64_t pa = c << 11 > sfirst ? c << 11 : sfirst;
                                    uint64_t pb = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                                    for (uint64_t p = pa; p <= pb; p++)
                                        if (ucode_has(pcs, scid, p << HV_TLB_PAGE_BITS)) {
                                            m->stats.reset_why[2]++;
                                            ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, ssalt, 1);
                                            cleared_p++;
                                        }
                                }
                            }
                        }
                    }
                    if (need_switch) hv_ijc_switch(cpu);
                    if (!dropped_p && !dropped_s && !cleared_p && m->stats_interval)
                        m->stats.range_spared++;
                    return;
                }
                if (m->stats_interval) m->stats.reset5_why[2]++;
            }
        } else if (m->stats_interval) {
            m->stats.reset5_why[cpu->nasid_log > HV_ASID_LOG ? 1 : 2]++;
        }
        m->stats.reset_why[5]++;
        hv_ijc_reset(cpu, 0);
        return;
    }
    if (asid == current_asid(cpu) || current_asid(cpu) < 0) ret_new(cpu, 0);
    /* Also drop any unconfirmed shared-region entries if the range overlaps [SHARED_IJC_LO, SHARED_IJC_LO + 4 GB).
       Confirmed chunks are nested across >= 2 distinct L2 tables: by ARM64 rules, modifying PTEs inside a
       shared L3 table requires an all-ASID TLBI (asid < 0, handled above), whereas a per-ASID range TLBI
       only tears down or unnests that single process's own L2 view. */
    if (cpu->pc_state && va < SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25) && va + len > SHARED_IJC_LO) {
        HvPerCpu *pcs = cpu->pc_state;
        uint64_t lo = va > SHARED_IJC_LO ? va : SHARED_IJC_LO;
        uint64_t hi = va + len < SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25) ? va + len : SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25);
        uint64_t sfirst = lo >> HV_TLB_PAGE_BITS, slast = (hi - 1) >> HV_TLB_PAGE_BITS;
        uint64_t sc0 = lo >> 25, sc1 = (hi - 1) >> 25;
        int need_update = (asid == current_asid(cpu));
        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
            uint32_t scid = pcs->shared_ijc[g].cid;
            if (!scid) continue;
            uint64_t sn = 0;
            for (uint64_t c = sc0; c <= sc1 && sn < 4096; c++) {
                uint32_t ci = (uint32_t)(c - (SHARED_IJC_LO >> 25));
                if (ci < SHARED_IJC_CHUNKS && (pcs->shared_ijc[g].confirmed[ci >> 6] & (1ull << (ci & 63)))) continue;
                if (pcs->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1) {
                    uint64_t a = c << 11 > sfirst ? c << 11 : sfirst, b = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                    sn += b - a + 1;
                }
            }
            if (sn >= 4096) {
                meta_begin(pcs);
                pcs->shared_ijc[g].cid = 0;
                pcs->shared_ijc[g].valid = 0;
                meta_end(pcs);
                if (m->stats_interval) m->stats.shared_ijc_range_drops++;
                need_update = 1;
            } else if (sn > 0) {
                uint64_t ssalt = (uint64_t)scid << 48;
                for (uint64_t c = sc0; c <= sc1; c++) {
                    uint32_t ci = (uint32_t)(c - (SHARED_IJC_LO >> 25));
                    if (ci < SHARED_IJC_CHUNKS && (pcs->shared_ijc[g].confirmed[ci >> 6] & (1ull << (ci & 63)))) continue;
                    if (!(pcs->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
                    uint64_t a = c << 11 > sfirst ? c << 11 : sfirst, b = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                    for (uint64_t p = a; p <= b; p++)
                        if (ucode_has(pcs, scid, p << HV_TLB_PAGE_BITS)) {
                            m->stats.reset_why[2]++;
                            ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, ssalt, 1);
                        }
                }
            }
        }
        if (need_update) {
            meta_begin(pcs);
            ijc_update_shared(cpu);
            meta_end(pcs);
        }
    }
    uint64_t salt = current_asid(cpu) < 0 ? cpu->ijc_salt[0] : (uint64_t)cpu->asid_cid[asid] << 48;
    uint32_t cid = (uint32_t)(salt >> 48);
    if (!cid) return; /* nothing cached for it */
    uint64_t first = va >> HV_TLB_PAGE_BITS, last = (va + len - 1) >> HV_TLB_PAGE_BITS;
    {   /* nothing cached in the chunks the range covers: nothing to drop */
        uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25;
        int any = c1 - c0 >= 255;
        for (uint64_t c = c0; !any && c <= c1; c++)
            any = cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1;
        if (!any) {
            if (m->stats_interval) m->stats.range_spared++;
            return;
        }
    }
    /* Page by page, but only in the range's 32 MB chunks that hold cached targets (a big unmapping, a heap or a
       file, mostly holds none); past 4096 such pages, scanning costs more than the cold start: drop the address space. */
    uint64_t c0 = va >> 25, c1 = (va + len - 1) >> 25, n = 0;
    int wide = c1 - c0 >= 255; /* the chunk bits wrap at 8 GB */
    for (uint64_t c = c0; !wide && c <= c1 && n < 4096; c++)
        if (cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1) {
            uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
            n += b - a + 1;
        }
    if (wide || n >= 4096) {
        if (m->stats_interval) m->stats.ijc_reset_kind[3]++;
        hv_ijc_drop_asid(cpu, (uint16_t)asid);
        return;
    }
    for (uint64_t c = c0; c <= c1; c++) {
        if (!(cpu->pc_state->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
        uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
        for (uint64_t p = a; p <= b; p++)
            if (ucode_has(cpu->pc_state, cid, p << HV_TLB_PAGE_BITS)) {
                m->stats.reset_why[2]++;
                ijc_clear_page(cpu, p << HV_TLB_PAGE_BITS, 0, salt, 1);
            }
    }
}

void hv_tlb_flush_va(HvCpu *cpu, uint64_t va) {
    hv_tlb_flush_va_asid(cpu, va, -1);
    if (!((va >> 55) & 1) && cpu->pc_state) stash_drop_va(cpu->pc_state, va, -1);
}

/* A writable entry just went into the TLB at code (slot << 2 | table) for RAM
   page pg. Another CPU may have just translated code from the page, setting
   code_pages and then dropping write tags in every TLB: if that came before
   this entry was there, it must not stay writable. */
static void stash_drop(HvPerCpu *p, int asid);

/* Say where, so that the page becoming code drops just this entry (or, if
   this CPU now maps it writable twice, makes the protector scan). The check
   that must follow, after a full fence, is write_guard's last two lines. */
static inline void write_hint_at(HvCpu *cpu, HvRam *ram, uint64_t pg, uint32_t code, uint64_t *hint) {
    uint64_t old = __atomic_load_n(hint, __ATOMIC_RELAXED);
    if (old & HV_WHINT_MANY) return;
    uint64_t mine = (uint64_t)code + 1;
    uint64_t c0 = old & 0xffffu;
    uint64_t c1 = (old >> 16) & 0xffffu;
    uint64_t c2 = (old >> 32) & 0xffffu;
    if (c0 == mine || c1 == mine || c2 == mine) return;
    uint64_t now;
    if (!c0) now = old | mine;
    else if (!c1) now = old | (mine << 16);
    else if (!c2) now = old | (mine << 32);
    else {
        const uint8_t *host_page = ram->host + (pg << HV_TLB_PAGE_BITS);
        if (!maps_writable(&cpu->tlb[0] + (c0 - 1), host_page))
            now = (old & ~0xffffull) | mine;
        else if (!maps_writable(&cpu->tlb[0] + (c1 - 1), host_page))
            now = (old & ~0xffff0000ull) | (mine << 16);
        else if (!maps_writable(&cpu->tlb[0] + (c2 - 1), host_page))
            now = (old & ~0xffff00000000ull) | (mine << 32);
        else
            now = HV_WHINT_MANY;
    }
    __atomic_store_n(hint, now, __ATOMIC_RELAXED);
}

static void write_hint(HvCpu *cpu, HvRam *ram, uint64_t pg, uint32_t code) {
    write_hint_at(cpu, ram, pg, code, &ram->whint[(size_t)cpu->index * ram->npages + pg]);
}

static void write_guard(HvCpu *cpu, HvRam *ram, uint64_t pg, uint32_t code, HvTlbEntry *e) {
    write_hint(cpu, ram, pg, code);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (__atomic_load_n(&ram->code_pages[pg], __ATOMIC_RELAXED)) e->write_tag = HV_TLB_INVALID;
}

/* HV_KVA_HIST (measuring, for a kernel fastmem window): which kernel VAs get TLB fills, per GB from the bottom of xnu's
   kernel VA space, and how many distinct 16 KB pages. hv_kva_hist_dump writes it out. */
#define KVA_GBS 2048 /* buckets: 2048 of 1 GB from 0xfffffe0000000000 by default; HV_KVA_BASE (hex) and HV_KVA_SHIFT move and widen them */
static uint64_t KVA_BASE = 0xfffffe0000000000ull;
static int kva_shift = 30;
static uint64_t kva_fills[KVA_GBS], kva_pages_n[KVA_GBS], kva_below, kva_above;
static uint8_t *kva_seen; /* one bit per page */
static int kva_on = 0; /* avoid calling libc getenv/strtoull/atoi/calloc inside no-SIMD tlb_fill */
static void kva_note(uint64_t va) {
    if (!kva_on) return;
    if (!kva_seen) kva_seen = calloc((size_t)KVA_GBS << (kva_shift - HV_TLB_PAGE_BITS - 3), 1);
    if (va < KVA_BASE) { __atomic_add_fetch(&kva_below, 1, __ATOMIC_RELAXED); return; }
    uint64_t off = va - KVA_BASE, gb = off >> kva_shift;
    if (gb >= KVA_GBS) { __atomic_add_fetch(&kva_above, 1, __ATOMIC_RELAXED); return; }
    __atomic_add_fetch(&kva_fills[gb], 1, __ATOMIC_RELAXED);
    uint64_t pg = off >> HV_TLB_PAGE_BITS;
    uint8_t bit = (uint8_t)(1u << (pg & 7));
    if (!(__atomic_fetch_or(&kva_seen[pg >> 3], bit, __ATOMIC_RELAXED) & bit)) __atomic_add_fetch(&kva_pages_n[gb], 1, __ATOMIC_RELAXED);
}

void hv_kva_hist_dump(FILE *f) {
    if (kva_on <= 0) return;
    fprintf(f, "kva below %llu above %llu (outside %d buckets of 2^%d bytes from %llx)\n", (unsigned long long)kva_below, (unsigned long long)kva_above, KVA_GBS, kva_shift, (unsigned long long)KVA_BASE);
    for (int g = 0; g < KVA_GBS; g++)
        if (kva_fills[g]) fprintf(f, "kva gb %d fills %llu pages %llu\n", g, (unsigned long long)kva_fills[g], (unsigned long long)kva_pages_n[g]);
}

static int user_entry(const HvTlbEntry *e);

static void tlb_fill(HvCpu *cpu, uint64_t va, int el, const HvWalk *w) {
    if ((va >> 55) & 1) kva_note(va & ~(uint64_t)PAGE_MASK);
    if (w->block_size < (1ull << HV_TLB_PAGE_BITS)) return; /* smaller guest pages: slow path only */
    HvRam *ram = ram_of(cpu->m, w->pa);
    if (!ram) return;
    uint64_t page_pa = w->pa & ~PAGE_MASK;
    if (page_pa < ram->pa || page_pa + PAGE_MASK + 1 - ram->pa > ram->size) return;
    uint64_t pg = (page_pa - ram->pa) >> HV_TLB_PAGE_BITS;
    uint64_t page_va = va & ~PAGE_MASK;
    int table = hv_tlb_table(cpu, el);
    uint32_t slot = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    HvTlbEntry *e = hv_tlb_ent(cpu, slot, table);
    if (!((page_va >> 55) & 1)) {
        if (!user_entry(e)) {
            if (cpu->nuser_fills < HV_USER_FILLS) cpu->user_fills[cpu->nuser_fills] = (uint16_t)hv_tlb_code(slot, table);
            if (cpu->nuser_fills <= HV_USER_FILLS) cpu->nuser_fills++;
        }
    } else {
        if (cpu->nkernel_fills < HV_KERNEL_FILLS) cpu->kernel_fills[cpu->nkernel_fills] = (uint16_t)hv_tlb_code(slot, table);
        if (cpu->nkernel_fills <= HV_KERNEL_FILLS) cpu->nkernel_fills++;
    }
    e->addend = (int64_t)((uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - page_va);
    e->read_tag = w->r ? page_va - HV_TLB_ADJ : HV_TLB_INVALID;
    /* Writes to ROM or to pages we translated from take the slow path. */
    e->write_tag = w->w && !ram->readonly && !ram->code_pages[pg] ? page_va - HV_TLB_ADJ : HV_TLB_INVALID;
    /* A watched page takes the slow path for every write. */
    if (cpu->m->watch_va && (cpu->m->watch_va & ~PAGE_MASK & 0x00ffffffffffffffull) == (page_va & 0x00ffffffffffffffull))
        e->write_tag = HV_TLB_INVALID;
    if (cpu->m->watch_pa && (cpu->m->watch_pa & ~PAGE_MASK) == page_pa) e->write_tag = HV_TLB_INVALID;
    e->exec_tag = w->x ? hv_exec_key(page_va, e->addend) : HV_TLB_INVALID;
    if (e->write_tag != HV_TLB_INVALID) write_guard(cpu, ram, pg, hv_tlb_code(slot, table), e);
    l1_fill_entry(cpu, slot, table, e);
}

/* Walks that may fill the TLB are bracketed by the CPU's walk_seq (odd while
   one runs), so another CPU's TLBI can drop entries here itself and know no
   fill from an old page table raced it (hv_tlbi_drop_remote_va).
   Each walk logs the page it may fill first (walk_page), so a TLBI of another page need not count it as a race.
   HV_WALK_ANY: a process switch, which saves and restores many entries and the stashes. */
#define HV_WALK_ANY      (~0ull)
#define HV_WALK_USER_ANY (~1ull) /* process switch: only touches user VAs (!((va >> 55) & 1)) */
#define WALK_LOG 16
#define IJC_LOG 8
_Static_assert(WALK_LOG == (int)(sizeof(((HvPerCpu *)0)->walk_page) / sizeof(((HvPerCpu *)0)->walk_page[0])), "WALK_LOG mismatch");
_Static_assert(IJC_LOG == (int)(sizeof(((HvPerCpu *)0)->ijc_va) / sizeof(((HvPerCpu *)0)->ijc_va[0])), "IJC_LOG mismatch");
#define WALK_PAGE_BITS 0x00ffffffffffc000ull /* by the low 56 bits, as drops compare tagged addresses */

static void walk_begin(HvCpu *cpu, uint64_t va) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) return;
    uint32_t k = p->walk_seq >> 1; /* only this CPU moves it */
    /* The entry is walk k - WALK_LOG's too: a reader that sees it rewritten must also see walk_seq at 2k or past it.
       A release store (walks_elsewhere's acquire fence pairs with it; walk_end's release does not order a later store). */
    uint64_t entry = (va == HV_WALK_ANY || va == HV_WALK_USER_ANY) ? va : (va & WALK_PAGE_BITS);
    __atomic_store_n(&p->walk_page[k & (WALK_LOG - 1)], entry, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->walk_seq, 1, __ATOMIC_SEQ_CST); /* after the log entry, as its release */
}

static void walk_end(HvCpu *cpu) {
    if (cpu->pc_state) __atomic_add_fetch(&cpu->pc_state->walk_seq, 1, __ATOMIC_RELEASE);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host);

uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa) {
    /* The TLB entry first, as translated code trusts it: slow paths that are slow for another reason (a page's
       last bytes, the access kind) need no walk (macOS 27: 100-250K a second). */
    if (acc != HV_ACC_EXEC && cpu->m) {
        const HvTlbEntry *e = hv_tlb_ent(cpu, (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, el));
        uint64_t tag = acc == HV_ACC_WRITE ? e->write_tag : e->read_tag;
        if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == (va & ~(uint64_t)PAGE_MASK)) {
            const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
            HvRam *ram = ram_of_host(cpu->m, host);
            if (ram) {
                *pa = ram->pa + (uint64_t)(host - ram->host);
                return 0;
            }
        }
    }
    HvWalk w;
    walk_begin(cpu, va);
    mmu_walk(cpu, va, acc, el, &w, 1);
    if (!w.fsc) tlb_fill(cpu, va, el, &w);
    walk_end(cpu);
    if (w.fsc) return w.fsc;
    *pa = w.pa;
    return 0;
}

/* HV_WALK_LOG: whether target's walks that ran (or were running) while walk_seq went from s1 to s2 all filled pages
   outside the npages from va, so none can have refilled one of them from the old page tables. By its log of the last
   WALK_LOG walks (a process switch counts as every page). Without the knob, only "no walk at all" passes. */
static int walks_elsewhere(HvCpu *target, uint32_t s1, uint32_t s2, uint64_t va, uint64_t npages) {
    if (s1 == s2 && !(s1 & 1)) return 1;
    if (!hv_knob[HV_K_WALKLOG]) return 0;
    HvPerCpu *p = target->pc_state;
    uint32_t k1 = s1 >> 1, k2 = (s2 + 1) >> 1; /* walks k1 .. k2 - 1 */
    if (k2 - k1 > WALK_LOG) return 0;
    uint64_t lo = va & WALK_PAGE_BITS, span = npages << HV_TLB_PAGE_BITS;
    int kernel_va = (int)((va >> 55) & 1);
    for (uint32_t k = k1; k != k2; k++) {
        uint64_t pg = __atomic_load_n(&p->walk_page[k & (WALK_LOG - 1)], __ATOMIC_RELAXED);
        if (pg == HV_WALK_ANY) return 0;
        if (pg == HV_WALK_USER_ANY) {
            if (!kernel_va) return 0;
            continue;
        }
        if (((pg - lo) & 0x00ffffffffffffffull) < span) return 0;
    }
    /* and no later walk wrote over an entry while it was read: walk k1 + WALK_LOG writes k1's entry once walk_seq is
       2 (k1 + WALK_LOG), before it goes odd */
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t s3 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s3 >> 1) - k1 >= WALK_LOG) return 0;
    if (target->m->stats_interval) target->m->stats.race_other_page++;
    return 1;
}

static int ijc_fills_elsewhere(HvCpu *target, uint32_t c1, uint32_t c2, uint64_t va, uint64_t npages) {
    if (c1 == c2 && !(c1 & 1)) return 1;
    if (!hv_knob[HV_K_WALKLOG]) return 0;
    HvPerCpu *p = target->pc_state;
    uint32_t k1 = c1 >> 1, k2 = (c2 + 1) >> 1; /* fills k1 .. k2 - 1 */
    if (k2 - k1 > IJC_LOG) return 0;
    uint64_t lo = va & WALK_PAGE_BITS, span = npages << HV_TLB_PAGE_BITS;
    const uint64_t page_sz = 1ull << HV_TLB_PAGE_BITS;
    for (uint32_t k = k1; k != k2; k++) {
        uint64_t pg = __atomic_load_n(&p->ijc_va[k & (IJC_LOG - 1)], __ATOMIC_RELAXED) & WALK_PAGE_BITS;
        if (((pg - lo) & 0x00ffffffffffffffull) < span ||
            (((pg + page_sz) - lo) & 0x00ffffffffffffffull) < span)
            return 0;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t c3 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c3 >> 1) - k1 >= IJC_LOG) return 0;
    return 1;
}

int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid) {
    HvPerCpu *p = target->pc_state;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    /* mid-walk: it may be about to fill from the old table, unless the walk is of another page (and not a switch's) */
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, 1)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c1 & 1) && !ijc_fills_elsewhere(target, c1, c1, va, 1)) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; } /* caching a block it may have looked up through the old mapping */
    pwc_drop_va(p, va);
    if (!((va >> 55) & 1)) stash_drop_va(p, va, asid);
    uint32_t idx = (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    int fetched = 0; /* the target may be running code from the page: it must leave and look again */
    for (int t = 0; t < 3; t++) { /* the slot whatever its tag byte, as hv_tlb_flush_va_asid does */
        HvTlbEntry *e = hv_tlb_ent(target, idx, t);
        uint64_t x = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
        if (x != HV_TLB_INVALID && ((hv_exec_key(x, e->addend) ^ va) & 0x00ffffffffffc000ull) == 0) fetched = 1;
        __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
    }
    l1_drop_slot(target, idx & (HV_L1_TLB_SIZE - 1));
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    /* Its cached branch targets in the page too: a cache fill checks the TLB
       entry first (hv_ijc_fill_checked), so one after this sees it gone, and one
       during it changed ijc_seq. */
    int dr = ijc_drop_va(target, va, asid, 1, fetched);
    if (dr <= 0) return dr; /* 0: raced with switch/reset (retry); -1: only target can do it */
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, 1) && /* no fill of it in between */
             ijc_fills_elsewhere(target, c1, __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST), va, 1);
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

/* hv_tlbi_drop_remote_va for npages pages from va at once (big range TLBIs, HV_RANGE_DROP): one pass over the
   stashes instead of one per page, then each page's TLB slots and cached branch targets, all inside one
   walk_seq/ijc_seq window. Same answers: 1 done, 0 raced (try again), -1 only the target can do it. */
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid);

int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid) {
    HvPerCpu *p = target->pc_state;
    uint32_t s1 = __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST);
    if ((s1 & 1) && !walks_elsewhere(target, s1, s1, va, npages)) { if (target->m->stats_interval) target->m->stats.race_kind[0]++; return 0; }
    uint32_t c1 = __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST);
    if ((c1 & 1) && !ijc_fills_elsewhere(target, c1, c1, va, npages)) { if (target->m->stats_interval) target->m->stats.race_kind[1]++; return 0; }
    pwc_drop_range(p, va, npages);
    if (!((va >> 55) & 1)) stash_drop_range(p, va, npages, asid);
    int fetched = 0;
    for (uint64_t i = 0; i < npages && i < HV_TLB_SIZE; i++) { /* past HV_TLB_SIZE pages the slots come round again */
        uint32_t idx = (uint32_t)((va >> HV_TLB_PAGE_BITS) + i) & (HV_TLB_SIZE - 1);
        for (int t = 0; t < 3; t++) {
            HvTlbEntry *e = hv_tlb_ent(target, idx, t);
            uint64_t x = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
            /* the slot whatever its tag, as for one page; fetched if it holds code from the range */
            if (x != HV_TLB_INVALID) {
                uint64_t off = ((hv_exec_key(x, e->addend) & 0x00ffffffffffc000ull) - (va & 0x00ffffffffffc000ull)) & 0x00ffffffffffffffull;
                if (off < (npages << HV_TLB_PAGE_BITS)) fetched = 1;
            }
            __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        }
        if (i < HV_L1_TLB_SIZE) l1_drop_slot(target, idx & (HV_L1_TLB_SIZE - 1));
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    int kernel = (va >> 55) & 1;
    uint64_t first = va >> HV_TLB_PAGE_BITS, last = first + npages - 1;
    if (kernel) {
        if (fetched && !ret_new_remote(target, 1)) return -1;
        for (uint64_t pg_idx = first; pg_idx <= last; pg_idx++) {
            uint64_t pg = pg_idx << HV_TLB_PAGE_BITS;
            uint32_t k = hv_ijc_key(pg, target->ijc_salt[1]);
            if (p->ijc_keyed[k >> 6] >> (k & 63) & 1) {
                target->m->stats.reset_why[3]++;
                ijc_clear_page(target, pg, 1, target->ijc_salt[1], 0);
            }
        }
    } else if (asid < 0) {
        if (!ret_new_remote(target, 0)) return -1;
        uint32_t hits = 0;
        for (uint64_t pg_idx = first; pg_idx <= last && hits <= 64; pg_idx++) {
            uint32_t h = (uint32_t)pg_idx & 0xffff;
            if (p->ijc_pages[0][h >> 6] >> (h & 63) & 1) hits++;
        }
        if (hits > 64) return -1;
        if (hits > 0) {
            uint32_t m1 = __atomic_load_n(&p->ijc_meta_seq, __ATOMIC_SEQ_CST);
            if (m1 & 1) return 0;
            int cur_asid = current_asid(target);
            uint32_t nlog = cur_asid < 0 ? 0 : __atomic_load_n(&target->nasid_log, __ATOMIC_ACQUIRE);
            if (cur_asid >= 0 && nlog > HV_ASID_LOG) return -1;
            for (uint64_t pg_idx = first; pg_idx <= last; pg_idx++) {
                uint32_t h = (uint32_t)pg_idx & 0xffff;
                if (!(p->ijc_pages[0][h >> 6] >> (h & 63) & 1)) continue;
                uint64_t pg = pg_idx << HV_TLB_PAGE_BITS;
                if (cur_asid < 0) {
                    target->m->stats.reset_why[2]++;
                    ijc_clear_page(target, pg, 0, __atomic_load_n(&target->ijc_salt[0], __ATOMIC_RELAXED), 0);
                } else {
                    for (uint32_t k = 0; k < nlog; k++) {
                        uint16_t a = __atomic_load_n(&target->asid_log[k], __ATOMIC_RELAXED);
                        uint32_t cid = __atomic_load_n(&target->asid_cid[a], __ATOMIC_RELAXED);
                        if (cid && ucode_has(p, cid, pg)) {
                            target->m->stats.reset_why[2]++;
                            ijc_clear_page(target, pg, 0, (uint64_t)cid << 48, 0);
                        }
                    }
                    if (hv_va_in_shared_ijc(pg)) {
                        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                            uint16_t scid = __atomic_load_n(&p->shared_ijc[g].cid, __ATOMIC_RELAXED);
                            if (scid && ucode_has(p, scid, pg)) {
                                target->m->stats.reset_why[2]++;
                                ijc_clear_page(target, pg, 0, (uint64_t)scid << 48, 0);
                            }
                        }
                    }
                }
            }
            if (__atomic_load_n(&p->ijc_meta_seq, __ATOMIC_SEQ_CST) != m1) return 0;
        }
    } else {
        int cur_asid = current_asid(target);
        if (asid == cur_asid || cur_asid < 0) {
            if (!ret_new_remote(target, 0)) return -1;
        }
        uint64_t span = npages << HV_TLB_PAGE_BITS;
        int overlaps_shared = va < SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25) && va + span > SHARED_IJC_LO;
        if (overlaps_shared && asid == cur_asid) return -1; /* target must refresh ijc_update_shared on its own L2 */
        uint32_t cid = cur_asid < 0 ? (uint32_t)(target->ijc_salt[0] >> 48) : target->asid_cid[asid];
        if (cid) {
            uint64_t c0 = first >> 11, c1 = last >> 11;
            uint64_t salt = (uint64_t)cid << 48;
            for (uint64_t c = c0; c <= c1; c++) {
                if (!(p->cid_chunks[cid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
                uint64_t a = c << 11 > first ? c << 11 : first, b = ((c + 1) << 11) - 1 < last ? ((c + 1) << 11) - 1 : last;
                for (uint64_t pg_idx = a; pg_idx <= b; pg_idx++) {
                    uint64_t pg = pg_idx << HV_TLB_PAGE_BITS;
                    if (ucode_has(p, cid, pg)) {
                        target->m->stats.reset_why[2]++;
                        ijc_clear_page(target, pg, 0, salt, 0);
                    }
                }
            }
        }
        if (overlaps_shared) {
            uint64_t lo = va > SHARED_IJC_LO ? va : SHARED_IJC_LO;
            uint64_t hi = va + span < SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25) ? va + span : SHARED_IJC_LO + ((uint64_t)SHARED_IJC_CHUNKS << 25);
            uint64_t sfirst = lo >> HV_TLB_PAGE_BITS, slast = (hi - 1) >> HV_TLB_PAGE_BITS;
            uint64_t sc0 = lo >> 25, sc1 = (hi - 1) >> 25;
            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                uint32_t scid = p->shared_ijc[g].cid;
                if (!scid) continue;
                uint64_t ssalt = (uint64_t)scid << 48;
                for (uint64_t c = sc0; c <= sc1; c++) {
                    uint32_t ci = (uint32_t)(c - (SHARED_IJC_LO >> 25));
                    if (ci < SHARED_IJC_CHUNKS && (p->shared_ijc[g].confirmed[ci >> 6] & (1ull << (ci & 63)))) continue;
                    if (!(p->cid_chunks[scid][(c & 255) >> 6] >> (c & 63) & 1)) continue;
                    uint64_t a = c << 11 > sfirst ? c << 11 : sfirst, b = ((c + 1) << 11) - 1 < slast ? ((c + 1) << 11) - 1 : slast;
                    for (uint64_t pg_idx = a; pg_idx <= b; pg_idx++) {
                        uint64_t pg = pg_idx << HV_TLB_PAGE_BITS;
                        if (ucode_has(p, scid, pg)) {
                            target->m->stats.reset_why[2]++;
                            ijc_clear_page(target, pg, 0, ssalt, 0);
                        }
                    }
                }
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    int ok = walks_elsewhere(target, s1, __atomic_load_n(&p->walk_seq, __ATOMIC_SEQ_CST), va, npages) &&
             ijc_fills_elsewhere(target, c1, __atomic_load_n(&p->ijc_seq, __ATOMIC_SEQ_CST), va, npages);
    if (!ok) {
        if (target->m->stats_interval) target->m->stats.race_kind[2]++;
    } else if (fetched) {
        hv_cpu_kick(target);
    }
    return ok;
}

const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail) {
    if (va & 3) {
        hv_raise_sync(cpu, HV_EC_PC_ALIGN, 0, va, va);
        return NULL;
    }
    HvTlbEntry *t = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), hv_tlb_table(cpu, cpu->el));
    if (t->exec_tag == hv_exec_key(va & ~PAGE_MASK, t->addend)) {
        uint8_t *host = (uint8_t *)(uintptr_t)(va + t->addend);
        for (int i = 0; i < cpu->m->nram; i++) {
            HvRam *r = &cpu->m->ram[i];
            if ((uint64_t)(host - r->host) < r->size) {
                *pa = r->pa + (uint64_t)(host - r->host);
                *avail = (uint32_t)(((1ull << HV_TLB_PAGE_BITS) - (va & PAGE_MASK)) / 4);
                return (const uint32_t *)host;
            }
        }
    }
    HvWalk w;
    cpu->m->stats.fetch_walks++;
    walk_begin(cpu, va);
    mmu_walk(cpu, va, HV_ACC_EXEC, cpu->el, &w, 1);
    if (!w.fsc) tlb_fill(cpu, va, cpu->el, &w);
    walk_end(cpu);
    if (w.fsc) {
        hv_raise_abort(cpu, 1, va, w.fsc, 0, w.s1ptw, va);
        return NULL;
    }
    uint64_t chunk = w.block_size < (1ull << HV_TLB_PAGE_BITS) ? w.block_size : 1ull << HV_TLB_PAGE_BITS;
    uint64_t left = chunk - (va & (chunk - 1));
    const uint32_t *p = hv_phys_ptr(cpu->m, w.pa, 4);
    if (!p) {
        hv_raise_abort(cpu, 1, va, HV_FSC_EXTERNAL, 0, 0, va);
        return NULL;
    }
    HvRam *ram = hv_ram_lookup(cpu->m, w.pa);
    uint64_t ram_left = ram->size - (w.pa - ram->pa);
    if (left > ram_left) left = ram_left;
    *pa = w.pa;
    *avail = (uint32_t)(left / 4);
    return p;
}

/* A TLB miss in translated code, before the full helper: walk and fill, and
   say whether the fast path will now succeed (0) or the helper must do the
   access (a fault, device memory, a write to a code page, an unusual spot in
   the page). Called by hv_helper_thunk with the guest's SIMD registers live,
   so nothing here may use them (see read_desc). flags: bit 0 write, bits 2..1
   the TLB table (0 EL0 or unprivileged, 1 EL1, 2 EL1 with PAN), bits 8..3 bytes - 1. */
static uint8_t *tlb_resolve_ram_page(HvCpu *cpu, uint64_t page_va, int table, int write, int el) {
    uint32_t l2_slot = (uint32_t)(page_va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    HvTlbEntry *e = hv_tlb_ent(cpu, l2_slot, table);
    walk_begin(cpu, page_va);
    uint64_t tag = write ? e->write_tag : e->read_tag;
    if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == page_va) {
        uint8_t *hp = (uint8_t *)(uintptr_t)(page_va + (uint64_t)e->addend);
        walk_end(cpu);
        return hp;
    }
    HvWalk w;
    mmu_walk(cpu, page_va, write ? HV_ACC_WRITE : HV_ACC_READ, el, &w, 1);
    if (!w.fsc) tlb_fill(cpu, page_va, el, &w);
    walk_end(cpu);
    if (w.fsc) return NULL;
    tag = write ? e->write_tag : e->read_tag;
    if (tag == HV_TLB_INVALID || tag + HV_TLB_ADJ != page_va) return NULL;
    return (uint8_t *)(uintptr_t)(page_va + (uint64_t)e->addend);
}

static inline int fast_reg_saved(int r) {
    return r <= 18 || r == 28 || r >= 30; /* x0..x18, x28, x30 live in cpu->x[]; 31 is XZR; x19..x27, x29 live in host regs */
}

static inline uint64_t fast_read_bytes(const uint8_t *p0, const uint8_t *p1, uint64_t off, uint32_t n) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t a = off + i;
        uint8_t b = a < (PAGE_MASK + 1) ? *(const volatile uint8_t *)(p0 + a)
                                        : *(const volatile uint8_t *)(p1 + (a - (PAGE_MASK + 1)));
        v |= (uint64_t)b << (i * 8);
    }
    return v;
}

static inline void fast_write_bytes(uint8_t *p0, uint8_t *p1, uint64_t off, uint64_t v, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        uint64_t a = off + i;
        uint8_t b = (uint8_t)(v >> (i * 8));
        if (a < (PAGE_MASK + 1)) *(volatile uint8_t *)(p0 + a) = b;
        else *(volatile uint8_t *)(p1 + (a - (PAGE_MASK + 1))) = b;
    }
}

/* Complete plain integer single/pair loads and stores at a page end or crossing a 16 KB page
   boundary without leaving hv_helper_thunk (zero SIMD save/restore, zero libc). Returns 2 if
   completed in place, 1 to fall back to the full helper. */
static int try_fast_page_end_mem(HvCpu *cpu, uint64_t va, uint32_t insn, int write, int table, int el, uint32_t bytes) {
    HvMachine *m = cpu->m;
    if (!m || m->watch_va || m->watch_pa || m->log >= 3 || bytes > 16) return 1;
    if ((insn >> 26) & 1u) return 1; /* V=1: SIMD/FP load/store must use full helper */
    int is_pair = 0, is_store = 0, sign = 0;
    uint32_t esize = 0;
    int rt = (int)(insn & 31u), rt2 = 31;
    if ((insn & 0x3f000000u) == 0x39000000u ||           /* LDR/STR unsigned imm (V=0) */
        (insn & 0x3f200c00u) == 0x38000000u ||           /* LDUR/STUR unscaled, no writeback, non-unpriv (V=0) */
        ((insn & 0x3f200c00u) == 0x38200800u && ((insn >> 13) & 2u))) { /* LDR/STR reg offset (V=0) */
        uint32_t size = (insn >> 30) & 3u, opc = (insn >> 22) & 3u;
        esize = 1u << size;
        if (opc == 0) is_store = 1;
        else if (opc == 1) is_store = 0;
        else if (opc == 2 && size < 3) sign = 64;
        else if (opc == 3 && size < 2) sign = 32;
        else return 1;
        if (esize != bytes || is_store != write || !fast_reg_saved(rt)) return 1;
    } else if ((insn & 0x3ec00000u) == 0x28000000u || (insn & 0x3ec00000u) == 0x28400000u) {
        /* LDP/STP/LDPSW signed offset (bits 25:23 == 010) or LDNP/STNP (000), no writeback, V=0 */
        uint32_t opc = (insn >> 30) & 3u, L = (insn >> 22) & 1u, nt = ((insn >> 24) & 1u) == 0;
        if (opc == 0) esize = 4;
        else if (opc == 2) esize = 8;
        else if (opc == 1 && L && !nt) esize = 4, sign = 64;
        else return 1;
        is_pair = 1;
        is_store = !L;
        rt2 = (int)((insn >> 10) & 31u);
        if (esize * 2 != bytes || is_store != write || !fast_reg_saved(rt) || !fast_reg_saved(rt2)) return 1;
        if (!is_store && rt == rt2 && rt != 31) return 1;
    } else {
        return 1;
    }
    if ((cpu->sctlr_el1 & 2u) && (va & (esize - 1))) return 1; /* SCTLR_EL1.A alignment fault -> full helper */
    if (cpu->sctlr_el1 & (3u << 24)) return 1; /* big-endian -> full helper */
    uint64_t off = va & PAGE_MASK;
    uint64_t page0 = va & ~(uint64_t)PAGE_MASK;
    uint8_t *p0 = tlb_resolve_ram_page(cpu, page0, table, write, el);
    if (!p0) return 1;
    uint8_t *p1 = p0;
    if (off + bytes > PAGE_MASK + 1) {
        uint64_t page1 = page0 + (PAGE_MASK + 1);
        /* Avoid sign-bit wrap across VA halves (canonical fault must go to full helper). */
        if (((page0 ^ page1) >> 55) & 1) return 1;
        p1 = tlb_resolve_ram_page(cpu, page1, table, write, el);
        if (!p1) return 1;
    }
    if (is_store) {
        uint64_t v0 = rt == 31 ? 0 : cpu->x[rt];
        if (off + bytes <= PAGE_MASK + 1 && (off & (esize - 1)) == 0) {
            if (esize == 8) __atomic_store_n((uint64_t *)(p0 + off), v0, __ATOMIC_RELAXED);
            else if (esize == 4) __atomic_store_n((uint32_t *)(p0 + off), (uint32_t)v0, __ATOMIC_RELAXED);
            else if (esize == 2) __atomic_store_n((uint16_t *)(p0 + off), (uint16_t)v0, __ATOMIC_RELAXED);
            else __atomic_store_n((uint8_t *)(p0 + off), (uint8_t)v0, __ATOMIC_RELAXED);
            if (is_pair) {
                uint64_t v1 = rt2 == 31 ? 0 : cpu->x[rt2];
                if (esize == 8) __atomic_store_n((uint64_t *)(p0 + off + esize), v1, __ATOMIC_RELAXED);
                else __atomic_store_n((uint32_t *)(p0 + off + esize), (uint32_t)v1, __ATOMIC_RELAXED);
            }
        } else {
            fast_write_bytes(p0, p1, off, v0, esize);
            if (is_pair) {
                uint64_t v1 = rt2 == 31 ? 0 : cpu->x[rt2];
                fast_write_bytes(p0, p1, off + esize, v1, esize);
            }
        }
    } else {
        uint64_t v0, v1 = 0;
        if (off + bytes <= PAGE_MASK + 1 && (off & (esize - 1)) == 0) {
            if (esize == 8) v0 = __atomic_load_n((const uint64_t *)(p0 + off), __ATOMIC_RELAXED);
            else if (esize == 4) v0 = __atomic_load_n((const uint32_t *)(p0 + off), __ATOMIC_RELAXED);
            else if (esize == 2) v0 = __atomic_load_n((const uint16_t *)(p0 + off), __ATOMIC_RELAXED);
            else v0 = __atomic_load_n((const uint8_t *)(p0 + off), __ATOMIC_RELAXED);
            if (is_pair) {
                if (esize == 8) v1 = __atomic_load_n((const uint64_t *)(p0 + off + esize), __ATOMIC_RELAXED);
                else v1 = __atomic_load_n((const uint32_t *)(p0 + off + esize), __ATOMIC_RELAXED);
            }
        } else {
            v0 = fast_read_bytes(p0, p1, off, esize);
            if (is_pair) v1 = fast_read_bytes(p0, p1, off + esize, esize);
        }
        if (sign) {
            uint32_t bits = esize * 8;
            v0 = (uint64_t)((int64_t)(v0 << (64 - bits)) >> (64 - bits));
            if (sign == 32) v0 &= 0xffffffffull;
        }
        if (is_pair) {
            if (sign) v1 = (uint64_t)(int64_t)(int32_t)v1;
            if (rt != 31) cpu->x[rt] = v0;
            if (rt2 != 31) cpu->x[rt2] = v1;
        } else {
            if (rt != 31) cpu->x[rt] = v0;
        }
    }
    if (m->stats_interval) m->stats.refills++;
    return 2;
}

static inline int group_refill_fail(HvCpu *cpu, const HvHelperInfo *info, uint32_t bytes, uint8_t why) {
    if (cpu->pc_state) {
        cpu->pc_state->gs_why = why;
        cpu->pc_state->gs_span = (uint16_t)bytes;
        cpu->pc_state->gs_first = (uint8_t)((info->insn >> 16) & 0xffu);
    }
    return 1;
}

int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags, const HvHelperInfo *info) {
    int write = flags & 1, table = (flags >> 1) & 3;
    int is_group = (info->op & 0x0f) == 0;
    int align = is_group ? 0 : (int)((flags >> 10) & 1);
    uint32_t bytes = is_group ? (info->insn & 0xffffu) : (((flags >> 3) & 63) + 1);
    int el = table ? 1 : 0;
    uint64_t off = va & PAGE_MASK;
    if (align && (va & (bytes - 1))) return 1; /* misaligned aligned-access: the helper raises alignment fault */
    if (align && write && bytes == 64 && table == 0 && !((cpu->sctlr_el1 >> 14) & 1)) return 1; /* EL0 DC ZVA with DZE=0 traps UNDEF */
    if (off + bytes > PAGE_MASK + 1) {
        /* Crosses into the next page: complete plain integer loads/stores in place without SIMD save/restore. */
        if (!is_group && !align && (info->op & 0x0f) == HV_OP_MEM)
            return try_fast_page_end_mem(cpu, va, info->insn, write, table, el, bytes);
        return is_group ? group_refill_fail(cpu, info, bytes, 0) : 1;
    }
    /* In the page, but where the unaligned fast check cannot pass (it allows HV_TLB_ADJ bytes of every access, so a small
       one in a page's last HV_TLB_ADJ bytes misses): complete plain integer loads/stores in place instead of full helper.
       OOL_GROUP uses an exact (len - 1 - HV_TLB_ADJ) end check, so after filling TLB it always passes on retry. */
    if (!is_group && !align && bytes <= HV_TLB_ADJ + 1 && off + HV_TLB_ADJ > PAGE_MASK &&
        !((info->insn >> 26) & 1u)) {
        if ((info->op & 0x0f) == HV_OP_MEM)
            return try_fast_page_end_mem(cpu, va, info->insn, write, table, el, bytes);
        return 1;
    }
    uint32_t l2_slot = (uint32_t)(va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
    uint64_t page_va = va & ~(uint64_t)PAGE_MASK;
    HvTlbEntry *e = hv_tlb_ent(cpu, l2_slot, table);
    walk_begin(cpu, va);
    uint64_t l2_tag = __atomic_load_n(write ? &e->write_tag : &e->read_tag, __ATOMIC_ACQUIRE);
    if (l2_tag != HV_TLB_INVALID && l2_tag + HV_TLB_ADJ == page_va) {
        HvL1TlbEntry *l1 = &cpu->l1_tlb[table * 2 + write][l2_slot & (HV_L1_TLB_SIZE - 1)];
        l1->addend = e->addend;
        __atomic_store_n(&l1->tag, l2_tag, __ATOMIC_SEQ_CST);
        if (write && __atomic_load_n(&e->write_tag, __ATOMIC_SEQ_CST) == HV_TLB_INVALID)
            __atomic_store_n(&l1->tag, HV_TLB_INVALID, __ATOMIC_SEQ_CST);
        walk_end(cpu);
        if (cpu->m->stats_interval) cpu->m->stats.refills++, cpu->m->stats.l1_l2_hits++;
        return 0;
    }
    HvWalk w;
    mmu_walk(cpu, va, write ? HV_ACC_WRITE : HV_ACC_READ, el, &w, 1);
    if (!w.fsc) tlb_fill(cpu, va, el, &w);
    walk_end(cpu);
    if (w.fsc) return is_group ? group_refill_fail(cpu, info, bytes, 2) : 1;
    uint64_t tag = write ? e->write_tag : e->read_tag;
    if (cpu->m->stats_interval) cpu->m->stats.refills++;
    if (tag != HV_TLB_INVALID && tag + HV_TLB_ADJ == page_va) return 0;
    return is_group ? group_refill_fail(cpu, info, bytes, 3) : 1;
}

/* Reconstruct hv_tlb_refill flags from a memory instruction and el_idx (0 on unsupported encodings).
   Matches translate_mem's rflags bit-for-bit; pure integer (-mgeneral-regs-only safe). */
uint32_t hv_mem_rflags_from_insn(uint32_t insn, uint32_t el_idx) {
    uint32_t size = insn >> 30, v = (insn >> 26) & 1u, opc = (insn >> 22) & 3u;
    uint32_t bytes = 0, store = 0, align = 0;
    if ((insn & 0x3b000000u) == 0x18000000u) { /* literal */
        if (size == 3) return 0;
        bytes = 1u << (v ? 2u + size : (size == 1 ? 3u : 2u));
    } else if ((insn & 0xbe000000u) == 0x0c000000u) { /* SIMD structures (LD1/ST1/LD2..ST4) */
        if (!v) return 0;
        uint32_t q = (insn >> 30) & 1u, l = (insn >> 22) & 1u, vsz = (insn >> 10) & 3u;
        uint32_t single = (insn >> 24) & 1u, post = (insn >> 23) & 1u, rm = (insn >> 16) & 31u;
        if (!post && rm != 0) return 0;
        if (single) {
            uint32_t opcode = (insn >> 13) & 7u, s = (insn >> 12) & 1u, r = (insn >> 21) & 1u;
            uint32_t scale = opcode >> 1, selem = (((opcode & 1u) << 1) | r) + 1u, esz;
            if (scale == 3) {
                if (!l || s) return 0;
                esz = vsz;
            } else if (scale == 0) {
                esz = 0;
            } else if (scale == 1) {
                if (vsz & 1u) return 0;
                esz = 1;
            } else {
                if ((vsz & 2u) || ((vsz & 1u) && s)) return 0;
                esz = (vsz & 1u) ? 3u : 2u;
            }
            bytes = selem << esz;
        } else {
            if ((insn >> 21) & 1u) return 0;
            static const uint8_t rpt[16] = {1, 0, 4, 0, 1, 0, 3, 1, 1, 0, 2, 0, 0, 0, 0, 0};
            static const uint8_t selem[16] = {4, 0, 1, 0, 3, 0, 1, 1, 2, 0, 1, 0, 0, 0, 0, 0};
            uint32_t opcode = (insn >> 12) & 0xfu;
            if (!rpt[opcode]) return 0;
            if (vsz == 3 && !q && selem[opcode] > 1) return 0;
            bytes = (uint32_t)rpt[opcode] * selem[opcode] * (q ? 16u : 8u);
        }
        store = !l;
    } else if ((insn & 0x3f200c00u) == 0x19000000u) { /* LDAPUR/STLUR */
        if (v || (opc == 2 && size == 3) || (opc == 3 && size >= 2)) return 0;
        bytes = 1u << size;
        store = opc == 0;
    } else if ((insn & 0x38000000u) == 0x28000000u) { /* pair */
        uint32_t l = (insn >> 22) & 1u, mode = (insn >> 23) & 3u;
        if (size == 3 || (!v && size == 1 && (!l || mode == 0))) return 0;
        uint32_t sz = v ? 2u + size : (size == 1 ? 2u : size ? 3u : 2u);
        bytes = 2u << sz;
        store = !l;
    } else if ((insn & 0x38000000u) == 0x38000000u) { /* single / atomic / LDRA */
        int atomic = !((insn >> 24) & 1u) && ((insn >> 21) & 1u) && ((insn >> 10) & 3u) == 0;
        int ldra = !((insn >> 24) & 1u) && ((insn >> 21) & 1u) && ((insn >> 10) & 1u);
        if (atomic) {
            if (v) return 0;
            uint32_t o3 = (insn >> 15) & 1u, aop = (insn >> 12) & 7u;
            uint32_t a = (insn >> 23) & 1u, r = (insn >> 22) & 1u, rs = (insn >> 16) & 31u;
            if (o3 && aop == 4 && a && !r && rs == 31) store = 0; /* LDAPR */
            else if (o3 && aop != 0) return 0;
            else store = 1;
            bytes = 1u << size;
            align = 1;
        } else if (ldra) {
            if (v || size != 3) return 0;
            bytes = 8;
        } else {
            if (v) {
                if ((opc & 2u) && size != 0) return 0;
                bytes = 1u << ((opc & 2u) ? 4u : size);
                store = !(opc & 1u);
            } else {
                if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) return 0;
                bytes = 1u << size;
                store = opc == 0;
            }
            if (!((insn >> 24) & 1u)) {
                if ((insn >> 21) & 1u) {
                    if (((insn >> 10) & 3u) != 2 || !(((insn >> 13) & 7u) & 2u)) return 0;
                } else if (((insn >> 10) & 3u) == 2 && v) {
                    return 0;
                }
            }
        }
    } else {
        return 0;
    }
    if (!bytes || bytes > 64) return 0;
    if (bytes == 1) align = 0;
    return (1u << 9) | (align << 10) | store | ((el_idx & 3u) << 1) | ((bytes - 1) << 3);
}

static uint64_t cold_va_lookup(HvMachine *m, const uint32_t *resume, uint32_t meta0) {
    if (!m || !m->cold_va || !m->jit.base || resume <= m->jit.base) return 0;
    size_t idx = (size_t)(resume - m->jit.base) / HV_JIT_CHUNK_WORDS;
    if (idx >= m->cold_va_nchunks) return 0;
    HvColdVaChunk *c = &m->cold_va[idx];
    uint32_t n = __atomic_load_n(&c->count, __ATOMIC_ACQUIRE);
    uint32_t *end = c->end;
    if (!end || !n || resume > end) return 0;
    uint32_t pos = (uint32_t)(end - resume);
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t val = c->slabs[mid / HV_COLD_VA_SLAB][mid % HV_COLD_VA_SLAB];
        uint32_t end_off = (uint32_t)((val >> 46) + 1);
        if (end_off <= pos) lo = mid + 1;
        else hi = mid;
    }
    if (lo >= n) return 0;
    uint64_t val = c->slabs[lo / HV_COLD_VA_SLAB][lo % HV_COLD_VA_SLAB];
    uint64_t bva = (uint64_t)((int64_t)(val << 18) >> 16);
    return bva + (((uint64_t)(meta0 >> 3) & 127u) << 2);
}

int hv_tlb_refill_compact(HvCpu *cpu, uint64_t va, uint32_t insn, uint32_t meta0, const uint32_t *resume, HvHelperInfo *info) {
    if (meta0 & 1u) va = cpu->x[(insn >> 5) & 31u];
    uint32_t rflags = hv_mem_rflags_from_insn(insn, (meta0 >> 1) & 3u);
    info->insn = insn;
    info->op = HV_OP_MEM | (rflags << 8);
    int r = rflags ? hv_tlb_refill(cpu, va, rflags, info) : 1;
    if (r == 0 || r == 2) return r;
    info->pc = cold_va_lookup(cpu->m, resume, meta0);
    return 1;
}

/* Put block b in this CPU's indirect-branch cache under its VA (b->va must be in
   the half its flags say: kernel blocks, kernel VAs). */
void hv_ijc_fill(HvCpu *cpu, HvBlock *b) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    int kernel = b->flags & HV_BLOCK_EL1;
    uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
    uint64_t salt = hv_ijc_salt_for(cpu, b->va, kernel);
    /* Track every 32 MB shared-region chunk that ever holds executable code so no group
       marks it private. If an existing group already marked it priv before code ran there,
       retire that group once (no libc/SIMD calls here: hv_ijc_resolve runs with guest SIMD
       live), cache immediately under private salt, and let the next switch re-seed cleanly. */
    if (!kernel && hv_va_in_shared_ijc(b->va)) {
        uint64_t chunk = (b->va - SHARED_IJC_LO) >> 25;
        if (chunk < SHARED_IJC_CHUNKS) {
            uint64_t mask = 1ull << (chunk & 63);
            pcs->shared_code_chunks[chunk >> 6] |= mask;
            uint16_t scid = (uint16_t)(salt >> 48);
            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
                if (pcs->shared_ijc[g].cid && pcs->shared_ijc[g].cid == scid) {
                    if (pcs->shared_ijc[g].priv[chunk >> 6] & mask) {
                        if (m->stats_interval) m->stats.shared_ijc_priv_skips++;
                        pcs->shared_ijc[g].valid = 0;
                        pcs->shared_ijc[g].cid = 0;
                        cpu->ijc_shared_salt = cpu->ijc_salt[0];
                        salt = cpu->ijc_salt[0];
                    }
                    break;
                }
            }
        }
    }
    uint64_t tag = b->va ^ salt;
    uint64_t *ent = t + (size_t)hv_ijc_index(tag) * 2;
    uint64_t old0 = ent[0];
    if (old0 != tag && old0) {
        /* Only demote way 0 to way 1 when way 0's salt is still live; replacing a dead
           way 0 in place preserves a live entry sitting in way 1. */
        uint32_t c0 = (uint32_t)(old0 >> 48);
        int live = kernel ? (c0 ^ 0xffffu) == cpu->kernel_gen : (c0 && cpu->asid_cid[cpu->cid_asid[c0]] == c0);
        if (!kernel && !live && c0)
            for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++)
                if (pcs->shared_ijc[g].cid && c0 == pcs->shared_ijc[g].cid) { live = 1; break; }
        if (live) {
            ent[2] = old0, ent[3] = ent[1]; /* way 0's goes to way 1 (over this one's, if there) */
        } else if (m->stats_interval) {
            m->stats.ijc_dead_w0[ent[2] ? 1 : 0]++;
        }
    }
    ent[0] = tag;
    ent[1] = (uint64_t)(uintptr_t)hv_block_code(m, b);
    pcs->ijc_tables_used |= 1u << (b->flags & (HV_IJC_TABLES - 1));
    {   /* the page's hint: which piece has a target now */
        uint64_t key = ((b->va & ~(uint64_t)PAGE_MASK) ^ salt) | 1, bit = 1ull << ((b->va >> 8) & 63);
        __typeof__(pcs->ijc_hint[0][0]) *h = &pcs->ijc_hint[kernel][hint_slot(key)];
        if (h->key == key) h->bits |= bit;
        else if (!h->key) h->bits = bit, __atomic_store_n(&h->key, key, __ATOMIC_RELEASE);
        else if (h->key != ~0ull) h->bits = ~0ull, __atomic_store_n(&h->key, ~0ull, __ATOMIC_RELEASE);
    }
    /* The filters below are per page: the next fill is mostly in the same one. */
    uint64_t pkey = (b->va & ~(uint64_t)PAGE_MASK) ^ salt ^ 1;
    if (pcs->last_fill[kernel] == pkey) return;
    if (!kernel) {
        hv_ucode_add(cpu, b->va);
        salt = hv_ijc_salt_for(cpu, b->va, 0); /* the salt after any reset in ucode_add */
        uint32_t h = (uint32_t)(b->va >> HV_TLB_PAGE_BITS) & 0xffff;
        pcs->ijc_pages[0][h >> 6] |= 1ull << (h & 63);
        uint32_t ch = (uint32_t)(b->va >> 25) & 255, cid = (uint32_t)(salt >> 48);
        pcs->cid_chunks[cid][ch >> 6] |= 1ull << (ch & 63);
    }
    uint32_t k = hv_ijc_key(b->va, salt);
    if (!(pcs->ijc_keyed[k >> 6] >> (k & 63) & 1)) {
        pcs->ijc_keyed[k >> 6] |= 1ull << (k & 63);
        if (++pcs->ijc_keyed_count > (1u << 17)) { /* an eighth full: start the cache and the filter over */
            m->stats.reset_why[6]++;
            hv_ijc_reset(cpu, 0);
            hv_ijc_reset(cpu, 1);
            memset(pcs->ijc_keyed, 0, sizeof pcs->ijc_keyed);
            pcs->ijc_keyed_count = 0;
        }
    }
    pcs->last_fill[kernel] = (b->va & ~(uint64_t)PAGE_MASK) ^ hv_ijc_salt_for(cpu, b->va, kernel) ^ 1; /* the salt after any reset above */
}

/* An indirect-branch cache miss in translated code, before the dispatcher: if
   the target's block already exists (found through this CPU's TLB and the
   block hash), cache it and return its code for the thunk to jump to; else 0
   and the dispatcher does it. Called by hv_ijc_thunk with the guest's SIMD
   registers live (see read_desc), so nothing that could reach libc runs: a
   fill that would reset the cache's filters goes to the dispatcher instead.
   flags: the block flags the branch was translated under (the target's too). */
/* Does this CPU's TLB (the table for flags) map b's page where b came from? */
static int tlb_maps_block(HvCpu *cpu, const HvBlock *b) {
    int table = !(b->flags & HV_BLOCK_EL1) ? 0 : (b->flags & HV_BLOCK_PAN) ? 2 : 1;
    const HvTlbEntry *e = hv_tlb_ent(cpu, (b->va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t page_va = b->va & ~(uint64_t)PAGE_MASK, page_pa = b->pa & ~(uint64_t)PAGE_MASK;
    HvRam *bram = hv_block_ram(cpu->m, b);
    return __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED) == hv_exec_key(page_va, e->addend) &&
           (uint64_t)e->addend == (uint64_t)(uintptr_t)(bram->host + (page_pa - bram->pa)) - page_va;
}

/* The dispatcher caching a block it found for va: only while the TLB still
   says va is there, inside ijc_seq, so another CPU's TLBI can drop this CPU's
   cached targets itself (hv_tlbi_drop_remote_va). */
/* Note on b's physical page the VA page it is cached under (the page's code changing then drops just those targets,
   hv_invalidate_code), then check b is still current. Both read-modify-writes and the load are sequentially
   consistent, against the generation bump and the note's exchange there: either the change sees this note, or this
   sees the new generation and caches nothing. */
static int ijc_note_page(HvMachine *m, const HvBlock *b) {
    HvRam *r = hv_block_ram(m, b);
    if (!r || !r->ijc_va) return 1;
    uint64_t pg = (b->pa - r->pa) >> HV_TLB_PAGE_BITS, v = (b->va & ~(uint64_t)PAGE_MASK) | 2;
    int is_kern = (int)((v >> 55) & 1);
    uint64_t *s1 = &r->ijc_va[pg], *s2 = r->ijc_va2 ? &r->ijc_va2[pg] : NULL;
    for (;;) {
        uint64_t old1 = __atomic_load_n(s1, __ATOMIC_SEQ_CST);
        if (old1 == v || old1 == ~0ull) break;
        if (old1 == 3) {
            if (!is_kern) break;
            if (__atomic_compare_exchange_n(s1, &old1, ~0ull, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
            continue;
        }
        if (!old1) {
            if (__atomic_compare_exchange_n(s1, &old1, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
            continue;
        }
        if (s2) {
            uint64_t old2 = __atomic_load_n(s2, __ATOMIC_SEQ_CST);
            if (old2 == v) break;
            if (!old2) {
                if (__atomic_compare_exchange_n(s2, &old2, v, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
                continue;
            }
            uint64_t next = (!is_kern && !((old1 >> 55) & 1) && !((old2 >> 55) & 1)) ? 3ull : ~0ull;
            if (__atomic_compare_exchange_n(s1, &old1, next, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
        } else {
            uint64_t next = (!is_kern && !((old1 >> 55) & 1)) ? 3ull : ~0ull;
            if (__atomic_compare_exchange_n(s1, &old1, next, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) break;
        }
    }
    return __atomic_load_n(&r->page_gen[pg], __ATOMIC_SEQ_CST) == b->gen;
}

void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v) {
    ret_new(cpu, 0);
    ret_new(cpu, 1);
    if (v == 1 || !cpu->pc_state) return;
    uint64_t page = v & ~(uint64_t)PAGE_MASK;
    int kernel = (page >> 55) & 1;
    if (kernel) {
        ijc_clear_page(cpu, page, 1, cpu->ijc_salt[1], 1);
        return;
    }
    if (current_asid(cpu) < 0) {
        ijc_clear_page(cpu, page, 0, cpu->ijc_salt[0], 1);
        return;
    }
    if (cpu->nasid_log > HV_ASID_LOG) { /* the ids given out are not all known: start the user half over */
        hv_ijc_reset(cpu, 0);
        return;
    }
    /* Every live process id that cached a target in the page (the (id, page) set says which). */
    for (uint32_t k = 0; k < cpu->nasid_log; k++) {
        uint32_t cid = cpu->asid_cid[cpu->asid_log[k]];
        if (cid && ucode_has(cpu->pc_state, cid, page)) ijc_clear_page(cpu, page, 0, (uint64_t)cid << 48, 1);
    }
    for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
        uint16_t scid = cpu->pc_state->shared_ijc[g].cid;
        if (scid && ucode_has(cpu->pc_state, scid, page))
            ijc_clear_page(cpu, page, 0, (uint64_t)scid << 48, 1);
    }
}

int hv_ijc_fill_checked(HvCpu *cpu, HvBlock *b) {
    HvPerCpu *p = cpu->pc_state;
    if (!p) {
        hv_ijc_fill(cpu, b);
        return 1;
    }
    if (!ijc_note_page(cpu->m, b)) return 0;
    uint32_t ik = __atomic_load_n(&p->ijc_seq, __ATOMIC_RELAXED) >> 1;
    __atomic_store_n(&p->ijc_va[ik & (IJC_LOG - 1)], b->va & ~(uint64_t)PAGE_MASK, __ATOMIC_RELEASE);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_SEQ_CST);
    int ok = tlb_maps_block(cpu, b);
    if (ok) hv_ijc_fill(cpu, b);
    __atomic_add_fetch(&p->ijc_seq, 1, __ATOMIC_RELEASE);
    return ok;
}

static void *ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags);

void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags) {
    return ijc_resolve(cpu, va, flags);
}

static void *ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    int kernel = flags & HV_BLOCK_EL1;
#define FAIL(k) do { if (m->stats_interval) m->stats.light_fail[k]++; return 0; } while (0)
    if (!m->chain || va == m->stop_pc || va == m->stop_pc2 || (int)((va >> 55) & 1) != kernel || (va & 3)) FAIL(0);
    if (pcs->ijc_keyed_count >= (1u << 17) || pcs->ucode_count + 1 >= (1u << HV_UCODE_BITS) / 2) FAIL(1);
    int table = !kernel ? 0 : (flags & HV_BLOCK_PAN) ? 2 : 1;
    HvTlbEntry *e = hv_tlb_ent(cpu, (va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    if (e->exec_tag != hv_exec_key(va & ~(uint64_t)PAGE_MASK, e->addend)) {
        /* Not in the TLB (a process switch, or another page took the slot):
           walk for it here, as hv_tlb_refill does for data. A fault is for the
           dispatcher to take. */
        HvWalk w;
        walk_begin(cpu, va);
        mmu_walk(cpu, va, HV_ACC_EXEC, kernel ? 1 : 0, &w, 1);
        if (!w.fsc) tlb_fill(cpu, va, kernel ? 1 : 0, &w);
        walk_end(cpu);
        if (w.fsc || e->exec_tag != hv_exec_key(va & ~(uint64_t)PAGE_MASK, e->addend)) FAIL(2);
        if (m->stats_interval) m->stats.light_walks++;
    }
    const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
    HvRam *ram = NULL;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) ram = &m->ram[i];
    if (!ram) return 0;
    uint64_t pa = ram->pa + (uint64_t)(host - ram->host);
    uint32_t gen = __atomic_load_n(&ram->page_gen[(pa - ram->pa) >> HV_TLB_PAGE_BITS], __ATOMIC_ACQUIRE);
    /* This CPU's small cache in front of the block hash first (as the dispatcher's lookup). */
    uint32_t j = (uint32_t)((va >> 2) ^ (va >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    HvBlock *b = pcs->jc[j].va == va ? pcs->jc[j].b : NULL;
    if (!(b && b->pa == pa && b->flags == flags && b->gen == gen)) {
        b = hv_block_find(m, hv_block_hash(va, pa, flags), va, pa, flags, gen);
        if (!b) FAIL(3);
#undef FAIL
        pcs->jc[j].va = va, pcs->jc[j].b = b;
    }
    if (m->stats_interval) { /* what the fill replaces, as the dispatcher counts it */
        uint64_t *t = pcs->ijc + (size_t)(b->flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8);
        uint64_t tag = b->va ^ hv_ijc_salt_for(cpu, b->va, kernel);
        uint64_t old = t[(size_t)hv_ijc_index(tag) * 2];
        int k = !old ? 0 : (old >> 48) != (tag >> 48) ? 1 : 2;
        if (k == 1) {
            uint32_t c = (uint32_t)(old >> 48);
            int live = kernel ? (c ^ 0xffff) == cpu->kernel_gen : cpu->asid_cid[cpu->cid_asid[c]] == c;
            if (!kernel && !live)
                for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++)
                    if (pcs->shared_ijc[g].cid && c == pcs->shared_ijc[g].cid) { live = 1; break; }
            if (!live) k = 3;
        }
        m->stats.light_kind[k]++;
        m->stats.ijc_light++;
        if (!kernel) m->stats.light_region[(va - 0x180000000ull) < 0x100000000ull ? 0 : 1]++;
    }
    /* Cached only while the TLB still maps it, inside ijc_seq (see hv_ijc_fill_checked). */
    if (!hv_ijc_fill_checked(cpu, b)) return 0;
    return hv_block_code(m, b);
}

/* Lock-free, SIMD-free same-page chain resolver called directly from hv_chain_thunk.
   Avoids a full hv_exit/hv_enter (512-byte Q0-Q31 save/restore) whenever the target
   block is already in m->hash; cross-page exits or untranslated targets return NULL
   and fall back to the dispatcher. Built with -mgeneral-regs-only, calls no libc. */
void *hv_chain_resolve(HvCpu *cpu, uint32_t idx, uint64_t target) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    if (!m || !pcs || !m->chain || m->trace || m->gen_checks || idx >= m->max_slots || hv_slot_is_xpage(m, idx) ||
        target == m->stop_pc || target == m->stop_pc2 || (target & 3) ||
        __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED) ||
        (pcs->irq_line && !(cpu->daif & HV_PSTATE_I)) ||
        (pcs->fiq_line && !(cpu->daif & HV_PSTATE_F)))
        return NULL;
    uint32_t flags = cpu->el ? HV_BLOCK_EL1 : 0;
    if (cpu->el && cpu->spsel) flags |= HV_BLOCK_SPX;
    if (cpu->el && (cpu->pstate_extra & HV_PSTATE_PAN)) flags |= HV_BLOCK_PAN;
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    if (fpen == 0 || fpen == 2 || (fpen == 1 && cpu->el == 0)) flags |= HV_BLOCK_FPOFF;
    int kernel = flags & HV_BLOCK_EL1;
    if ((int)((target >> 55) & 1) != kernel) return NULL;
    int table = !kernel ? 0 : (flags & HV_BLOCK_PAN) ? 2 : 1;
    const HvTlbEntry *e = hv_tlb_ent(cpu, (target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    if (e->exec_tag != hv_exec_key(target & ~(uint64_t)PAGE_MASK, e->addend)) return NULL;
    const uint8_t *host = (const uint8_t *)(uintptr_t)(target + (uint64_t)e->addend);
    HvRam *ram = ram_of_host(m, host);
    if (!ram) return NULL;
    uint64_t pa = ram->pa + (uint64_t)(host - ram->host);
    uint32_t gen = __atomic_load_n(&ram->page_gen[(pa - ram->pa) >> HV_TLB_PAGE_BITS], __ATOMIC_ACQUIRE);
    uint32_t j = (uint32_t)((target >> 2) ^ (target >> 18) ^ ((uint64_t)flags << 13)) & ((1u << HV_JC_BITS) - 1);
    HvBlock *b = pcs->jc[j].va == target ? pcs->jc[j].b : NULL;
    if (!(b && b->pa == pa && b->flags == flags && b->gen == gen)) {
        b = hv_block_find(m, hv_block_hash(target, pa, flags), target, pa, flags, gen);
        if (!b) return NULL;
        pcs->jc[j].va = target, pcs->jc[j].b = b;
    }
    uint32_t *bcode = hv_block_code(m, b);
    /* One-way chaining invariant in legacy 2-gen mode: tenured slots never patch directly into young blocks.
       In multi-part ring mode, record cross-part incoming reference so single-part eviction unchains it. */
    if (m->jit_ring_on) {
        /* Cross-part chaining mutates in_slots (may realloc with NEON) and must serialize under
           tr_mu against ring_unchain_incoming_slot(); hand it off to chain() with Q0..Q31 saved. */
        uint32_t src_p = hv_ring_part_of_slot(m, idx);
        uint32_t dst_p = hv_ring_part_of_code(m, bcode);
        if (src_p >= m->ring.nparts || dst_p >= m->ring.nparts || src_p != dst_p) return NULL;
    } else if (m->jit_gen_on && idx < m->young_slot_base && !hv_block_is_tenured(b)) {
        return NULL;
    }
    if (__atomic_load_n(&ram->page_gen[(pa - ram->pa) >> HV_TLB_PAGE_BITS], __ATOMIC_ACQUIRE) != gen)
        return NULL;
    __atomic_store_n(&m->slots[idx], (uint64_t)(uintptr_t)bcode, __ATOMIC_RELEASE);
    uint32_t *site = hv_jit_metadata_peek(m, &m->slot_site, idx);
    if (site) {
        int64_t off = bcode - site;
        if (off >= -(1 << 25) && off < (1 << 25)) {
            uint32_t insn = 0x14000000u | (uint32_t)(off & 0x3ffffff);
            if (m->jit.rw_diff) {
                __atomic_store_n((uint32_t *)((uint8_t *)site + m->jit.rw_diff), insn, __ATOMIC_RELEASE);
                __asm__ volatile("dsb ish\n\tic ivau, %0" ::"r"((uintptr_t)site & ~(uintptr_t)63) : "memory");
            } else {
                hv_jit_write(&m->jit, site, &insn, 4);
                hv_jit_finish_branch(&m->jit, site);
            }
        }
    }
    uint32_t *cond = hv_jit_metadata_peek(m, &m->slot_cond, idx);
    if (cond) {
        uint32_t op = __atomic_load_n(cond, __ATOMIC_RELAXED);
        int64_t off = bcode - cond;
        int ok = 0;
        if ((op & 0x7c000000u) == 0x14000000u) {
            if (off >= -(1 << 25) && off < (1 << 25)) op = (op & 0xfc000000u) | (uint32_t)(off & 0x3ffffff), ok = 1;
        } else if (((op & 0xff000010u) == 0x54000000u || (op & 0x7e000000u) == 0x34000000u) &&
                   off >= -(1 << 18) && off < (1 << 18)) {
            op = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5, ok = 1;
        }
        if (ok) {
            if (m->jit.rw_diff) {
                __atomic_store_n((uint32_t *)((uint8_t *)cond + m->jit.rw_diff), op, __ATOMIC_RELEASE);
                __asm__ volatile("dsb ish\n\tic ivau, %0\n\tdsb ish\n\tisb" ::"r"((uintptr_t)cond & ~(uintptr_t)63) : "memory");
            } else {
                hv_jit_write(&m->jit, cond, &op, 4);
                hv_jit_finish(&m->jit, cond, 1);
            }
        }
    }
    m->stats.chained++;
    return bcode;
}

/* No-SIMD fast path for EL1 MSR CNTV_TVAL_EL0 (3K-11K/s): handles the common case
   of arming a future timer while vtimer PPI is unasserted and physical timer is off,
   avoiding a 512-byte Q0-Q31 save/restore and GIC lock. Calls no libc. */
static inline uint64_t fast_host_counter(void) {
    uint8_t type = *(volatile uint8_t *)(uintptr_t)0xfffffc090ull;
    if (!type) return 0;
    uint64_t c;
    if (type == 1) __asm__ volatile("isb\n\tmrs %0, s3_3_c14_c0_2" : "=r"(c));
    else if (type == 2) __asm__ volatile("mrs %0, s3_3_c14_c0_6" : "=r"(c));
    else __asm__ volatile("mrs %0, s3_4_c15_c10_6" : "=r"(c));
    return c + *(volatile uint64_t *)(uintptr_t)0xfffffc088ull;
}

int hv_cntv_tval_fast(HvCpu *cpu, uint64_t val) {
    HvMachine *m = cpu->m;
    HvPerCpu *pcs = cpu->pc_state;
    if (!m || !pcs || !pcs->vtimer_level || (cpu->cntp_ctl & 1)) return 1;
    uint64_t now = fast_host_counter();
    if (!now) return 1;
    int32_t tval = (int32_t)val;
    int enabled = (cpu->cntv_ctl & 1) && !(cpu->cntv_ctl & 2);
    if (enabled && tval <= 0) return 1; /* fires immediately: assert PPI via full helper */
    if (__atomic_load_n(pcs->vtimer_level, __ATOMIC_RELAXED) != 0) return 1; /* deassert PPI via full helper */
    uint64_t cval = now - cpu->cntvoff + (uint64_t)(int64_t)tval;
    cpu->cntv_cval = cval;
    __atomic_store_n(&cpu->timer_due, enabled ? cval + cpu->cntvoff : 0, __ATOMIC_RELAXED);
    if ((pcs->irq_line && !(cpu->daif & HV_PSTATE_I)) || (pcs->fiq_line && !(cpu->daif & HV_PSTATE_F)))
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELEASE);
    return 0;
}

/* No-SIMD fast path for EL1 AT S1E1R/W, S1E0R/W (2K-10K/s): walks using PWC and
   writes PAR_EL1 without saving/restoring Q0-Q31. Calls no libc. */
int hv_at_fast(HvCpu *cpu, uint64_t va, uint32_t op2) {
    if (cpu->el == 0 || op2 > 3) return 1;
    HvWalk w;
    mmu_walk(cpu, va, (op2 & 1) ? HV_ACC_WRITE : HV_ACC_READ, op2 >= 2 ? 0 : 1, &w, 1);
    if (w.fsc) cpu->par_el1 = 1 | (uint64_t)w.fsc << 1 | (uint64_t)w.s1ptw << 9 | 1ull << 11;
    else cpu->par_el1 = (w.pa & 0x0000fffffffff000ull) | (uint64_t)w.attr << 56 | 3u << 7;
    if (cpu->m && cpu->m->stats_interval) cpu->m->stats.helper[HV_OP_SYS]++;
    return 0;
}

/* No-SIMD fast path for EL1 TLBI VAE1IS / VALE1IS (S1_0_C8_C3_1 / S1_0_C8_C3_5, 5K-18K/s):
   handles the 90%+ case where the invalidated VA is not the current block's page and every
   remote CPU's entry is dropped directly without posting/syncing. Calls no libc. */
int hv_tlbi_vae1is_fast(HvCpu *cpu, uint64_t xt, const HvHelperInfo *info) {
    HvMachine *m = cpu->m;
    if (!m || cpu->el == 0) return 1;
    if ((cpu->ret_salt[0] >> 48) >= 0xeffe || (cpu->ret_salt[1] >> 48) >= 0xeffe) return 1;
    uint64_t va = (uint64_t)((int64_t)((xt & 0xfffffffffffull) << 20) >> 8);
    if ((va & 0x00ffffffffffc000ull) == (info->pc & 0x00ffffffffffc000ull)) return 1;
    int asid = (int)(xt >> 48);
    hv_tlb_flush_va_page(cpu, va, asid);
    if (m->ncpus > 1) {
        for (int i = 0; i < m->ncpus; i++) {
            HvCpu *c = m->cpus[i];
            if (!c || c == cpu) continue;
            int r = 0;
            for (int t = 0; t < 4 && (r = hv_tlbi_drop_remote_va(c, va, asid)) == 0; t++)
                for (int s = 0; s < 64; s++) __asm__ volatile("yield");
            if (r != 1) return 1; /* raced or requires posting: full helper retries idempotently */
        }
    }
    if (m->stats_interval) cpu->m->stats.helper[HV_OP_SYS]++;
    return 0;
}

/* No-SIMD fast path for EL1 small-range TLBI RVAE1IS / RVALE1IS (S1_0_C8_C2_1 / S1_0_C8_C2_5, 840-1.8K/s):
   handles 1..16 16 KB pages directly without saving/restoring Q0-Q31; falls back on larger ranges or races. */
int hv_tlbi_rvale1is_fast(HvCpu *cpu, uint64_t xt, const HvHelperInfo *info) {
    HvMachine *m = cpu->m;
    if (!m || cpu->el == 0) return 1;
    if ((cpu->ret_salt[0] >> 48) >= 0xeffe || (cpu->ret_salt[1] >> 48) >= 0xeffe) return 1;
    uint32_t tg = (uint32_t)((xt >> 46) & 3u);
    int shift = tg == 1 ? 12 : tg == 2 ? 14 : tg == 3 ? 16 : 0;
    if (!shift) return 1;
    uint64_t pages = (((xt >> 39) & 31u) + 1) << (5 * ((xt >> 44) & 3u) + 1);
    uint64_t len = pages << shift;
    if (len == 0 || len > (16ull << HV_TLB_PAGE_BITS)) return 1;
    uint64_t va = (uint64_t)((int64_t)((xt & 0x1fffffffffull) << (64 - 37)) >> (64 - 37 - shift));
    uint64_t first = va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    uint64_t end = va + len;
    if (end < first) return 1;
    uint64_t npages = (end - first + (1ull << HV_TLB_PAGE_BITS) - 1) >> HV_TLB_PAGE_BITS;
    uint64_t pc_pg = info->pc & 0x00ffffffffffc000ull;
    for (uint64_t p = 0; p < npages; p++)
        if (((first + (p << HV_TLB_PAGE_BITS)) & 0x00ffffffffffc000ull) == pc_pg) return 1;
    int asid = (int)(xt >> 48);
    for (uint64_t p = 0; p < npages; p++)
        hv_tlb_flush_va_asid(cpu, first + (p << HV_TLB_PAGE_BITS), asid);
    if (!((first >> 55) & 1) && cpu->pc_state)
        stash_drop_range(cpu->pc_state, first, npages, asid);
    if (m->ncpus > 1) {
        for (int i = 0; i < m->ncpus; i++) {
            HvCpu *c = m->cpus[i];
            if (!c || c == cpu) continue;
            int r = 0;
            if (npages > 1 && hv_knob[HV_K_RANGEDROP] > 0) {
                for (int t = 0; t < 4 && (r = hv_tlbi_drop_remote_range(c, first, npages, asid)) == 0; t++)
                    for (int s = 0; s < 64; s++) __asm__ volatile("yield");
            } else {
                r = 1;
                for (uint64_t p = 0; r == 1 && p < npages; p++) {
                    uint64_t pva = first + (p << HV_TLB_PAGE_BITS);
                    r = 0;
                    for (int t = 0; t < 4 && (r = hv_tlbi_drop_remote_va(c, pva, asid)) == 0; t++)
                        for (int s = 0; s < 64; s++) __asm__ volatile("yield");
                }
            }
            if (r != 1) return 1;
        }
    }
    if (m->stats_interval) cpu->m->stats.helper[HV_OP_SYS]++;
    return 0;
}

uint64_t hv_gic_iar_fast(HvCpu *cpu, uint32_t grp) {
    return (cpu->m && cpu->m->gic_iar_fast && cpu->el) ? cpu->m->gic_iar_fast(cpu, grp) : ~0ull;
}

int hv_gic_eoir_fast(HvCpu *cpu, uint64_t val, uint32_t grp) {
    return (cpu->m && cpu->m->gic_eoir_fast && cpu->el) ? cpu->m->gic_eoir_fast(cpu, val, grp) : 1;
}

int hv_gic_sgi_fast(HvCpu *cpu, uint64_t val) {
    return (cpu->m && cpu->m->gic_sgi_fast && cpu->el) ? cpu->m->gic_sgi_fast(cpu, val) : 1;
}

static void tlb_switch_user_fast_body(HvCpu *cpu, uint64_t old, uint64_t now);

/* No-SIMD fast path for EL1 MSR TTBR0_EL1 (2K-9K/s process switches):
   avoids 1 KB Q0-Q31 save/restore when the switch stays inside the stash/shared-keep/IJC
   fast paths (no TLB scan, no cid/ret_salt wrap, no debug check). Calls no libc. */
int hv_ttbr0_fast(HvCpu *cpu, uint64_t v) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    if (!p || !m || cpu->el == 0 || m->watch_va || m->watch_pa) return 1;
    if (current_asid(cpu) < 0 || cpu->nuser_fills > HV_USER_FILLS) return 1;
    if (hv_knob[HV_K_SHAREDKEEP] >= 2) return 1;
    if (cpu->next_cid == 0 || cpu->next_cid >= 0xfffa || (cpu->ret_salt[0] >> 48) >= 0xeffe || cpu->nasid_log >= HV_ASID_LOG) return 1;
    uint64_t old = cpu->ttbr0_el1;
    if (old != v) {
        uint64_t now = fast_host_counter();
        if (!now) return 1;
        cpu->ttbr0_el1 = v;
        cpu->ttbr0_changed_at = now;
        tlb_switch_user_fast_body(cpu, old, v);
    }
    hv_ijc_switch(cpu);
    if ((p->irq_line && !(cpu->daif & HV_PSTATE_I)) || (p->fiq_line && !(cpu->daif & HV_PSTATE_F)))
        __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_RELAXED);
    if (m->stats_interval) m->stats.helper[HV_OP_MSR]++;
    return 0;
}

#define FAST_PSTATE_EXTRA_MASK ((1ull << 22) | (1ull << 23) | (1ull << 12) | (1ull << 24) | (1ull << 25))

/* No-SIMD fast path for EL0 SVC #imm -> EL1 vector (50K-140K/s combined with ERET):
   avoids 1 KB of Q0-Q31 save/restore on the 99%+ IJC-hit case. Checks all preconditions
   and IJC before mutating any CPU state so NULL fallback is completely clean. Calls no libc. */
void *hv_svc_fast(HvCpu *cpu, const HvHelperInfo *info) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (!m || !p || !m->chain || m->trace || m->log >= 2 || cpu->halted || cpu->off || cpu->el != 0) return NULL;
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) || __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED))
        return NULL;
    if (__atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED)) {
        uint64_t now = fast_host_counter();
        if (!now || now >= __atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED)) return NULL;
    }
    uint64_t va = (cpu->vbar_el1 & ~0x7ffull) + 0x400;
    if (va == m->stop_pc || va == m->stop_pc2 || !((va >> 55) & 1) || (va & 3)) return NULL;
    uint64_t extra = cpu->pstate_extra;
    if (!((cpu->sctlr_el1 >> 23) & 1)) extra |= HV_PSTATE_PAN; /* SCTLR_EL1.SPAN == 0 */
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    uint32_t flags = HV_BLOCK_EL1 | HV_BLOCK_SPX | ((extra & HV_PSTATE_PAN) ? HV_BLOCK_PAN : 0) |
                     ((fpen == 0 || fpen == 2) ? HV_BLOCK_FPOFF : 0);
    uint64_t tag = va ^ cpu->ijc_salt[1];
    uint64_t *ent = p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
    void *code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    if (!code) return NULL;
    uint32_t imm16 = (info->insn >> 5) & 0xffff;
    uint32_t esr = HV_EC_SVC64 << 26 | 1u << 25 | imm16;
    uint64_t spsr = (cpu->nzcv & 0xf0000000) | (cpu->daif & HV_PSTATE_DAIF) | (cpu->pstate_extra & FAST_PSTATE_EXTRA_MASK);
    m->stats.exceptions++;
    if (m->stats_interval) {
        m->stats.helper[HV_OP_EXCEPTION]++;
        m->stats.fast_resumes++;
    }
    uint32_t k = m->stats.nelchg++ & 15;
    m->stats.elchg[k].from = info->pc + 4, m->stats.elchg[k].spsr = spsr, m->stats.elchg[k].kind = HV_EXC_SYNC,
    m->stats.elchg[k].el = 0, m->stats.elchg[k].to = esr;
    cpu->spsr_el1 = spsr;
    cpu->elr_el1 = info->pc + 4;
    cpu->esr_el1 = esr;
    cpu->sp_el0 = cpu->sp;
    cpu->el = 1;
    cpu->spsel = 1;
    cpu->sp = cpu->sp_el1;
    cpu->daif = HV_PSTATE_DAIF;
    extra &= ~(1ull << 12);
    if ((cpu->sctlr_el1 >> 44) & 1) extra |= 1ull << 12; /* SSBS from DSSBS */
    cpu->pstate_extra = extra;
    cpu->excl_addr = ~0ull;
    cpu->pc = va;
    cpu->exit_reason = HV_EXIT_BRANCH;
    return code;
}

/* No-SIMD fast path for EL1 ERET -> EL0/EL1 (50K-140K/s combined with SVC):
   checks all preconditions, pending interrupts under the restored DAIF, and IJC
   before mutating any CPU state. Calls no libc. */
void *hv_eret_fast(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    if (!m || !p || !m->chain || m->trace || m->log >= 2 || cpu->halted || cpu->off || cpu->el != 1) return NULL;
    if (__atomic_load_n(&cpu->exit_req, __ATOMIC_RELAXED) || __atomic_load_n(&m->flush_pending, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->stw_active, __ATOMIC_RELAXED))
        return NULL;
    if (__atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED)) {
        uint64_t now = fast_host_counter();
        if (!now || now >= __atomic_load_n(&cpu->timer_due, __ATOMIC_RELAXED)) return NULL;
    }
    uint64_t spsr = cpu->spsr_el1;
    uint32_t sm = spsr & 0x1f;
    uint32_t new_el = (sm >> 2) & 3;
    if ((sm & 0x10) || new_el > 1) new_el = 1;
    uint32_t new_spsel = new_el ? (sm & 1) : 0;
    uint64_t new_daif = spsr & HV_PSTATE_DAIF;
    if ((p->irq_line && !(new_daif & HV_PSTATE_I)) || (p->fiq_line && !(new_daif & HV_PSTATE_F))) return NULL;
    uint64_t va = cpu->elr_el1;
    if (va == m->stop_pc || va == m->stop_pc2 || (int)((va >> 55) & 1) != (int)new_el || (va & 3)) return NULL;
    uint64_t new_extra = spsr & FAST_PSTATE_EXTRA_MASK;
    uint32_t fpen = (cpu->cpacr_el1 >> 20) & 3;
    uint32_t flags = (new_el ? HV_BLOCK_EL1 : 0) |
                     (new_el && new_spsel ? HV_BLOCK_SPX : 0) |
                     (new_el && (new_extra & HV_PSTATE_PAN) ? HV_BLOCK_PAN : 0) |
                     ((fpen == 0 || fpen == 2 || (fpen == 1 && new_el == 0)) ? HV_BLOCK_FPOFF : 0);
    uint64_t tag = va ^ hv_ijc_salt_for(cpu, va, (int)new_el);
    uint64_t *ent = p->ijc + (size_t)(flags & (HV_IJC_TABLES - 1)) * (HV_IJC_TABLE_BYTES / 8) + (size_t)hv_ijc_index(tag) * 2;
    void *code = ent[0] == tag ? (void *)(uintptr_t)ent[1] : ent[2] == tag ? (void *)(uintptr_t)ent[3] : NULL;
    if (!code) return NULL;
    if (m->stats_interval) {
        m->stats.helper[HV_OP_ERET]++;
        m->stats.fast_resumes++;
    }
    uint32_t k = m->stats.nelchg++ & 15;
    m->stats.elchg[k].from = cpu->pc, m->stats.elchg[k].to = va, m->stats.elchg[k].spsr = spsr,
    m->stats.elchg[k].kind = 9, m->stats.elchg[k].el = 1;
    if (cpu->spsel == 0) cpu->sp_el0 = cpu->sp;
    else cpu->sp_el1 = cpu->sp;
    cpu->el = new_el;
    cpu->spsel = new_spsel;
    cpu->sp = new_spsel ? cpu->sp_el1 : cpu->sp_el0;
    cpu->nzcv = spsr & 0xf0000000;
    cpu->daif = new_daif;
    cpu->pstate_extra = new_extra;
    cpu->excl_addr = ~0ull;
    cpu->pc = va;
    cpu->exit_reason = HV_EXIT_BRANCH;
    return code;
}

/* ---- user TLB entries kept across process switches (HvTlbStash) ---- */

/* Forget the stashed entries of address space asid (-1: all). Other CPUs call
   this on the target's stashes too, between reading and rechecking its
   walk_seq: saves and restores run inside walk_begin/walk_end, so a TLBI that
   races one of them falls back to waiting for the target. */
static void stash_drop(HvPerCpu *p, int asid) {
    for (int i = 0; i < HV_STASHES; i++) {
        uint64_t t = __atomic_load_n(&p->stash[i].ttbr0, __ATOMIC_SEQ_CST);
        if (t && (asid < 0 || (int)(t >> 48) == asid)) __atomic_add_fetch(&p->stash[i].gen, 1, __ATOMIC_SEQ_CST);
    }
    for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++)
        if (__atomic_load_n(&p->shared_tlb[g].valid, __ATOMIC_SEQ_CST))
            __atomic_add_fetch(&p->shared_tlb[g].gen, 1, __ATOMIC_SEQ_CST);
}

/* Forget the stashed entries for va's page in address space asid (-1: all). Other CPUs do this to
   the target's stashes too, under the same walk_seq check as stash_drop; they only ever write tags
   (never an addend), so a restore racing it reads each entry whole or with a tag gone. */
static inline uint32_t stash_bloom_h1(uint64_t pg) {
    return (uint32_t)(((pg >> HV_TLB_PAGE_BITS) * 0x9e3779b97f4a7c15ull) >> 52);
}

static inline uint32_t stash_bloom_h2(uint64_t pg) {
    return (uint32_t)(((pg >> HV_TLB_PAGE_BITS) * 0xbf58476d1ce4e5b9ull) >> 52);
}

static inline void stash_bloom_add(uint64_t bloom[HV_STASH_BLOOM_WORDS], const HvTlbEntry *e) {
    uint64_t rt = e->read_tag, wt = e->write_tag, xt = e->exec_tag;
    if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) return;
    uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
    uint64_t pg = tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK;
    uint32_t h1 = stash_bloom_h1(pg), h2 = stash_bloom_h2(pg);
    bloom[h1 >> 6] |= 1ull << (h1 & 63);
    bloom[h2 >> 6] |= 1ull << (h2 & 63);
}

static inline int stash_bloom_has(const uint64_t bloom[HV_STASH_BLOOM_WORDS], uint64_t pg) {
    uint32_t h1 = stash_bloom_h1(pg);
    if (!(__atomic_load_n(&bloom[h1 >> 6], __ATOMIC_RELAXED) >> (h1 & 63) & 1)) return 0;
    uint32_t h2 = stash_bloom_h2(pg);
    return (int)(__atomic_load_n(&bloom[h2 >> 6], __ATOMIC_RELAXED) >> (h2 & 63) & 1);
}

static void stash_drop_va(HvPerCpu *p, uint64_t va, int asid) {
    uint64_t pg = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK; /* tagged addresses: by the low 56 bits */
    uint64_t mask = __atomic_load_n(&p->stash_active, __ATOMIC_ACQUIRE);
    while (mask) {
        int i = __builtin_ctzll(mask);
        mask &= mask - 1;
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_ACQUIRE);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        if (__atomic_load_n(&s->gen, __ATOMIC_RELAXED) != __atomic_load_n(&s->saved_gen, __ATOMIC_RELAXED)) continue;
        if (!stash_bloom_has(s->pg_bloom, pg)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        HvTlbEntry *ents = s->ent;
        for (uint32_t k = 0; k < n; k++) {
            HvTlbEntry *e = &ents[k];
            uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                     xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
            if ((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) != pg) continue;
            __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        }
    }
    if (pg - 0x180000000ull < (256ull << 25)) {
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            if (!__atomic_load_n(&p->shared_tlb[g].valid, __ATOMIC_ACQUIRE)) continue;
            if (__atomic_load_n(&p->shared_tlb[g].gen, __ATOMIC_RELAXED) != __atomic_load_n(&p->shared_tlb[g].saved_gen, __ATOMIC_RELAXED)) continue;
            if (!stash_bloom_has(p->shared_tlb[g].pg_bloom, pg)) continue;
            uint32_t n = __atomic_load_n(&p->shared_tlb[g].n, __ATOMIC_RELAXED);
            if (n > HV_SHARED_TLB_CAP) n = HV_SHARED_TLB_CAP;
            HvTlbEntry *ents = p->shared_tlb[g].ent;
            for (uint32_t k = 0; k < n; k++) {
                HvTlbEntry *e = &ents[k];
                uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                         xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
                if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
                uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
                if ((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) != pg) continue;
                __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
                __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
                __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            }
        }
    }
}

/* stash_drop_va for npages pages from va, in one pass. */
static void stash_drop_range(HvPerCpu *p, uint64_t va, uint64_t npages, int asid) {
    uint64_t lo = va & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK, span = npages << HV_TLB_PAGE_BITS;
    uint64_t mask = __atomic_load_n(&p->stash_active, __ATOMIC_ACQUIRE);
    while (mask) {
        int i = __builtin_ctzll(mask);
        mask &= mask - 1;
        HvTlbStash *s = &p->stash[i];
        uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_ACQUIRE);
        if (!t || (asid >= 0 && (int)(t >> 48) != asid)) continue;
        if (__atomic_load_n(&s->gen, __ATOMIC_RELAXED) != __atomic_load_n(&s->saved_gen, __ATOMIC_RELAXED)) continue;
        uint32_t n = __atomic_load_n(&s->n, __ATOMIC_RELAXED);
        if (n > HV_STASH_CAP) n = HV_STASH_CAP;
        HvTlbEntry *ents = s->ent;
        for (uint32_t k = 0; k < n; k++) {
            HvTlbEntry *e = &ents[k];
            uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                     xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
            if ((((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) - lo) & 0x00ffffffffffffffull) >= span) continue;
            __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
        }
    }
    if (lo < 0x180000000ull + (256ull << 25) && lo + span > 0x180000000ull) {
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            if (!__atomic_load_n(&p->shared_tlb[g].valid, __ATOMIC_ACQUIRE)) continue;
            if (__atomic_load_n(&p->shared_tlb[g].gen, __ATOMIC_RELAXED) != __atomic_load_n(&p->shared_tlb[g].saved_gen, __ATOMIC_RELAXED)) continue;
            uint32_t n = __atomic_load_n(&p->shared_tlb[g].n, __ATOMIC_RELAXED);
            if (n > HV_SHARED_TLB_CAP) n = HV_SHARED_TLB_CAP;
            HvTlbEntry *ents = p->shared_tlb[g].ent;
            for (uint32_t k = 0; k < n; k++) {
                HvTlbEntry *e = &ents[k];
                uint64_t rt = __atomic_load_n(&e->read_tag, __ATOMIC_RELAXED), wt = __atomic_load_n(&e->write_tag, __ATOMIC_RELAXED),
                         xt = __atomic_load_n(&e->exec_tag, __ATOMIC_RELAXED);
                if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
                uint64_t tag = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : xt != HV_TLB_INVALID ? hv_exec_key(xt, e->addend) : wt + HV_TLB_ADJ;
                if ((((tag & 0x00ffffffffffffffull & ~(uint64_t)PAGE_MASK) - lo) & 0x00ffffffffffffffull) >= span) continue;
                __atomic_store_n(&e->read_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
                __atomic_store_n(&e->write_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
                __atomic_store_n(&e->exec_tag, HV_TLB_INVALID, __ATOMIC_RELAXED);
            }
        }
    }
}

void hv_tlb_stash_drop(HvCpu *cpu, int asid) {
    if (cpu->pc_state) {
        pwc_clear_all(cpu->pc_state);
        stash_drop(cpu->pc_state, asid);
    }
}

/* stash_drop_range as an API: a TLBI of npages pages from va drops just those
   pages' entries from the stashes, in one pass over each stash whatever npages
   is -- a whole-stash drop here is what made every multi-page unmap of a
   switched-out process refill its whole TLB on the next run. */
void hv_tlb_stash_drop_range(HvCpu *cpu, uint64_t va, uint64_t npages, int asid) {
    if (cpu->pc_state) stash_drop_range(cpu->pc_state, va, npages, asid);
}

static int user_entry(const HvTlbEntry *e) {
    if (e->read_tag == HV_TLB_INVALID && e->exec_tag == HV_TLB_INVALID && e->write_tag == HV_TLB_INVALID) return 0;
    uint64_t tag = e->read_tag != HV_TLB_INVALID ? e->read_tag + HV_TLB_ADJ : e->exec_tag != HV_TLB_INVALID ? hv_exec_key(e->exec_tag, e->addend) : e->write_tag + HV_TLB_ADJ;
    return !((tag >> 55) & 1);
}

static HvRam *ram_of_host(HvMachine *m, const uint8_t *host) {
    HvRam *mr = m->main_ram;
    if (mr && (uint64_t)(host - mr->host) < mr->size) return mr;
    for (int i = 0; i < m->nram; i++)
        if ((uint64_t)(host - m->ram[i].host) < m->ram[i].size) return &m->ram[i];
    return NULL;
}

/* HV_SWITCH_FLUSH=2 (checking): every entry this CPU holds, in its TLB and in the stashes it would bring back, walked again
   in its own address space. Returns how many no longer match the page tables (a walk fault, or another page), so that
   a whole-TLB flush that is left out would have dropped something the guest expects gone. A cleared access flag alone
   is counted apart (stats) and not as out of date: xnu ages pages with its own TLBIs. */
int hv_tlb_check_all(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    HvPerCpu *p = cpu->pc_state;
    uint64_t ttbr0 = cpu->ttbr0_el1;
    int bad = 0;
    static int told;
    for (int pass = -1; pass < (p ? HV_STASHES : 0); pass++) {
        /* The stash passes walk with cpu->ttbr0_el1 set to the stash's: inside a walk of any page, so another CPU's
           TLBI meanwhile (which reads it for the running ASID, ijc_drop_va) counts as raced and is left to this CPU. */
        if (pass == 0) walk_begin(cpu, HV_WALK_ANY);
        uint32_t n = 3 * HV_TLB_SIZE;
        const HvTlbStash *s = NULL;
        if (pass >= 0) {
            s = &p->stash[pass];
            uint64_t t = __atomic_load_n(&s->ttbr0, __ATOMIC_ACQUIRE);
            if (!t || __atomic_load_n(&s->gen, __ATOMIC_ACQUIRE) != s->saved_gen) continue; /* would not be brought back */
            n = s->n > HV_STASH_CAP ? HV_STASH_CAP : s->n;
            cpu->ttbr0_el1 = t;
        }
        for (uint32_t k = 0; k < n; k++) {
            const HvTlbEntry *e;
            int table;
            if (!s) table = (int)(k / HV_TLB_SIZE), e = hv_tlb_ent(cpu, k % HV_TLB_SIZE, table);
            else table = hv_tlb_tmajor ? s->slot[k] >> HV_TLB_BITS : s->slot[k] & 3, e = &s->ent[k];
            uint64_t rt = e->read_tag, wt = e->write_tag, xt = e->exec_tag;
            if (rt == HV_TLB_INVALID && wt == HV_TLB_INVALID && xt == HV_TLB_INVALID) continue;
            uint64_t va = rt != HV_TLB_INVALID ? rt + HV_TLB_ADJ : wt != HV_TLB_INVALID ? wt + HV_TLB_ADJ : hv_exec_key(xt, e->addend);
            if (s && (va >> 55) & 1) continue; /* stashes hold the user half only */
            HvWalk w;
            hv_mmu_walk(cpu, va, rt != HV_TLB_INVALID || wt != HV_TLB_INVALID ? HV_ACC_READ : HV_ACC_EXEC, table ? 1 : 0, &w);
            if (m->stats_interval) m->stats.flush_check_entries++;
            const char *why = NULL;
            if (w.fsc >= HV_FSC_ACCESS(0) && w.fsc <= HV_FSC_ACCESS(3)) {
                if (m->stats_interval) m->stats.flush_check_af++;
                continue;
            }
            if (w.fsc >= HV_FSC_PERMISSION(0) && w.fsc <= HV_FSC_PERMISSION(3)) continue; /* PAN or EL: not about where the page is */
            if (w.fsc) why = "no mapping";
            else {
                uint64_t page_pa = w.pa & ~(uint64_t)PAGE_MASK;
                const uint8_t *host = (const uint8_t *)(uintptr_t)(va + (uint64_t)e->addend);
                HvRam *ram = ram_of_host(m, host);
                if (!ram || ram->pa + (uint64_t)(host - ram->host) != page_pa) why = "another page";
            }
            if (why) {
                bad++;
                if (told++ < 16)
                    fprintf(stderr, "hengevm: switch-flush check: %s entry (table %d, va %llx, ttbr0 %llx) is out of date: %s (fsc %x)\n",
                            s ? "stashed" : "live", table, (unsigned long long)va, (unsigned long long)cpu->ttbr0_el1, why, w.fsc);
            }
        }
        cpu->ttbr0_el1 = ttbr0;
    }
    cpu->ttbr0_el1 = ttbr0;
    if (p) walk_end(cpu);
    if (m->stats_interval) {
        m->stats.flush_checked++;
        if (bad) m->stats.flush_check_bad++;
    }
    return bad;
}

/* HV_SHARED_KEEP=1: user entries stay live across a process switch when both address spaces reach them through the
   same page table. xnu nests the dyld shared region: every process's level 2 entries for it point at the same level 3
   tables, so a translation found through one of those tables is the same in every process that shares it. A switch
   compares the old and the new process's level 2 entries over SHARED_CHUNKS 32 MB chunks from SHARED_LO (and the
   level 1 entry's table attributes above them); where they are equal, the entries in that chunk are neither put aside
   nor dropped. Nothing else changes: a TLBI by VA drops the slot whatever its ASID, and one by ASID drops every user
   entry. 16 KB granule with more than a 36-bit user VA only (macOS's); anything else keeps nothing.
   HV_SHARED_KEEP=2 (checking): also walks every live and stashed entry again after one kept switch in 64
   (hv_tlb_check_all), counted as bad in the stats if any no longer matches. */
#define SHARED_LO 0x180000000ull
#define SHARED_CHUNKS 256 /* 8 GB */

static int shared_keep_on(void) {
    return hv_knob[HV_K_SHAREDKEEP];
}

/* Level 2 table of address space ttbr0's first 64 GB, or 0; the table attributes on the way in *attrs. */
static uint64_t user_l2_table(HvCpu *cpu, uint64_t ttbr0, uint64_t *attrs) {
    uint64_t tcr = cpu->tcr_el1;
    int inputsize = 64 - (int)(tcr & 63);
    if (granule_bits((tcr >> 14) & 3, 0) != 14 || inputsize <= 36 || inputsize > 48 || ((tcr >> 7) & 1)) return 0;
    uint64_t t = ttbr0 & OA_MASK & ~1ull, d;
    *attrs = 0;
    for (int level = inputsize > 47 ? 0 : 1; level <= 1; level++) { /* index 0 at each: VAs below 64 GB */
        if (read_desc(cpu->m, t, &d) != 0 || (d & 3) != 3) return 0;
        *attrs = *attrs << 5 | d >> 59;
        t = d & OA_MASK & ~((1ull << 14) - 1);
    }
    return t;
}

/* Chunks (bit c: SHARED_LO + c * 32 MB) that resolved L2 tables to and tn share. */
static int shared_chunks_l2(HvCpu *cpu, uint64_t to, uint64_t ao, uint64_t tn, uint64_t an, uint64_t keep[SHARED_CHUNKS / 64]) {
    for (int i = 0; i < SHARED_CHUNKS / 64; i++) __atomic_store_n(&keep[i], 0, __ATOMIC_RELAXED);
    if (!to || !tn || ao != an || to == tn) return 0; /* the same table: the same process, nothing to compare */
    const uint64_t base_off = (SHARED_LO >> 25) * 8;
    const uint64_t bytes = (uint64_t)SHARED_CHUNKS * 8;
    HvRam *ro = ram_of(cpu->m, to + base_off), *rn = ram_of(cpu->m, tn + base_off);
    if (!ro || !rn || to + base_off + bytes - ro->pa > ro->size || tn + base_off + bytes - rn->pa > rn->size) return 0;
    const uint64_t *po = (const uint64_t *)(const void *)(ro->host + (to + base_off - ro->pa));
    const uint64_t *pn = (const uint64_t *)(const void *)(rn->host + (tn + base_off - rn->pa));
    int any = 0;
    for (uint32_t c = 0; c < SHARED_CHUNKS; c++) {
        uint64_t a = __atomic_load_n(&po[c], __ATOMIC_RELAXED);
        uint64_t b = __atomic_load_n(&pn[c], __ATOMIC_RELAXED);
        if (a == b && (a & 1)) keep[c / 64] |= 1ull << (c % 64), any = 1;
    }
    return any;
}

/* Snapshot a process's 128 dyld shared-region L2 descriptors [0x180000000, 0x280000000)
   and build the bitmask of chunks confirmed shared across >= 2 distinct live L2 tables
   (from p->shared_ijc[]). Returns 1 if any confirmed chunk matches. */
static int snapshot_confirmed_shared_l2(HvCpu *cpu, uint64_t l2_pa, uint64_t attrs,
                                        uint64_t out[SHARED_IJC_CHUNKS], uint64_t conf_mask[2]) {
    HvPerCpu *pcs = cpu->pc_state;
    conf_mask[0] = conf_mask[1] = 0;
    if (!pcs || !l2_pa) return 0;
    const uint64_t base_off = (SHARED_IJC_LO >> 25) * 8;
    const uint64_t bytes = (uint64_t)SHARED_IJC_CHUNKS * 8;
    HvRam *r = ram_of(cpu->m, l2_pa + base_off);
    if (!r || l2_pa + base_off + bytes - r->pa > r->size) return 0;
    const uint64_t *src = (const uint64_t *)(const void *)(r->host + (l2_pa + base_off - r->pa));
    for (uint32_t c = 0; c < SHARED_IJC_CHUNKS; c++)
        __atomic_store_n(&out[c], __atomic_load_n(&src[c], __ATOMIC_RELAXED), __ATOMIC_RELAXED);
    int any = 0;
    for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++) {
        if (!pcs->shared_ijc[g].valid || pcs->shared_ijc[g].l1_attrs != attrs) continue;
        uint64_t cm[2] = {
            pcs->shared_ijc[g].confirmed[0] & ~pcs->shared_ijc[g].priv[0],
            pcs->shared_ijc[g].confirmed[1] & ~pcs->shared_ijc[g].priv[1],
        };
        const uint64_t *gl2 = pcs->shared_ijc[g].l2;
        for (int w = 0; w < 2; w++) {
            uint64_t bits = cm[w];
            while (bits) {
                int b = __builtin_ctzll(bits);
                uint32_t c = (uint32_t)(w * 64 + b);
                uint64_t d = out[c];
                if ((d & 1) && d == gl2[c]) {
                    conf_mask[w] |= 1ull << b;
                    any = 1;
                }
                bits &= bits - 1;
            }
        }
    }
    return any;
}

/* Fast body for hv_tlb_switch_user (and hv_ttbr0_fast): assumes p != NULL,
   current_asid >= 0, !no_stash, and nuser_fills <= HV_USER_FILLS. Calls no libc. */
static inline __attribute__((always_inline)) void
tlb_switch_user_impl(HvCpu *cpu, uint64_t old, uint64_t now, int tmajor) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    uint32_t n = cpu->nuser_fills;
    uint64_t keep[SHARED_CHUNKS / 64];
    walk_begin(cpu, HV_WALK_USER_ANY);
    int sk_on = shared_keep_on();
    uint64_t ao = 0, an = 0;
    uint64_t to = sk_on && old ? user_l2_table(cpu, old, &ao) : 0;
    uint64_t tn = sk_on && now ? user_l2_table(cpu, now, &an) : 0;
    int keeping = sk_on && old && n <= HV_USER_FILLS && to && tn && ao == an && to != tn && shared_chunks_l2(cpu, to, ao, tn, an, keep);
    uint64_t keep0 = keeping ? keep[0] : 0;
    uint64_t keep1 = keeping ? keep[1] : 0;
    uint64_t keep2 = keeping ? keep[2] : 0;
    uint64_t keep3 = keeping ? keep[3] : 0;
    m->stats.tlb_flushes++;
    cpu->nuser_fills = 0;
    HvTlbStash *s = NULL;
    if (old) {
        for (int i = 0; i < HV_STASHES && !s; i++)
            if (p->stash[i].ttbr0 == old) s = &p->stash[i];
        for (int i = 0; i < HV_STASHES && !s; i++)
            if (!p->stash[i].ttbr0) s = &p->stash[i];
        if (!s) {
            s = &p->stash[0];
            for (int i = 1; i < HV_STASHES; i++)
                if (p->stash[i].used < s->used) s = &p->stash[i];
        }
        __atomic_store_n(&s->ttbr0, old, __ATOMIC_SEQ_CST);
        __atomic_store_n(&p->stash_active, p->stash_active | (1ull << (s - p->stash)), __ATOMIC_RELEASE);
        s->saved_gen = __atomic_load_n(&s->gen, __ATOMIC_SEQ_CST);
        s->used = ++p->stash_clock;
        hv_zero_u64s(s->pg_bloom, sizeof s->pg_bloom / 8);
        if (m->stats_interval) m->stats.stash_saves++;
    }
    /* When !keeping (e.g. App -> kernel_task/idle), split old's confirmed read-only dyld
       shared-region TLB entries into p->shared_tlb[] so returning to any process sharing
       the same confirmed nested L2 tables restores them without refills. Unconfirmed or
       writable entries stay in old's private stash so TLBI ASIDE1IS / L3 reuse is 100% safe. */
    uint64_t snap[SHARED_IJC_CHUNKS];
    uint64_t conf_mask[2] = {0, 0};
    int save_shared_slot = -1;
    uint32_t sk = 0;
    if (!keeping && sk_on && old && to && n <= HV_USER_FILLS &&
        snapshot_confirmed_shared_l2(cpu, to, ao, snap, conf_mask)) {
        int best = -1, empty = -1, lru = 0;
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            if (!p->shared_tlb[g].valid) { if (empty < 0) empty = g; continue; }
            if (p->shared_tlb[g].used < p->shared_tlb[lru].used) lru = g;
            if (p->shared_tlb[g].l1_attrs == ao) {
                int match = 0;
                for (uint32_t c = 0; c < SHARED_IJC_CHUNKS; c += 4)
                    if (((conf_mask[c >> 6] >> (c & 63)) & 1) && snap[c] == p->shared_tlb[g].l2[c]) match++;
                if (match > 0) { best = g; break; }
            }
        }
        save_shared_slot = best >= 0 ? best : empty >= 0 ? empty : lru;
    }
    uint64_t conf0 = conf_mask[0], conf1 = conf_mask[1];
    uint32_t k = 0;
    uint32_t nkept = 0;
    HvTlbEntry *tlb = cpu->tlb;
    uint16_t *ufills = cpu->user_fills;
    uint16_t *six = cpu->stash_ix;
    HvL1TlbEntry (*l1)[HV_L1_TLB_SIZE] = cpu->l1_tlb;
    if (n <= HV_USER_FILLS) {
        int shared_started = 0;
        uint16_t *sh_slot = NULL;
        HvTlbEntry *sh_ent = NULL;
        uint8_t *sh_chunk = NULL;
        uint64_t *sh_bloom = NULL;
        if (save_shared_slot >= 0) {
            sh_slot = p->shared_tlb[save_shared_slot].slot;
            sh_ent = p->shared_tlb[save_shared_slot].ent;
            sh_chunk = p->shared_tlb[save_shared_slot].chunk;
            sh_bloom = p->shared_tlb[save_shared_slot].pg_bloom;
        }
        uint16_t *s_slot = s ? s->slot : NULL;
        HvTlbEntry *s_ent = s ? s->ent : NULL;
        uint64_t *s_bloom = s ? s->pg_bloom : NULL;
        const uint64_t inv = HV_TLB_INVALID;
        for (uint32_t i = 0; i < n; i++) {
            if (i + 16 < n) {
                uint16_t pf_code = ufills[i + 16];
                __builtin_prefetch(tlb + pf_code, 1, 3);
                __builtin_prefetch(six + pf_code, 1, 3);
            }
            uint16_t code = ufills[i];
            HvTlbEntry *e = tlb + code;
            uint64_t rt = e->read_tag, wt = e->write_tag, xt = e->exec_tag;
            if (((rt ^ inv) | (wt ^ inv) | (xt ^ inv)) == 0) continue;
            uint64_t tag = rt != inv ? rt + HV_TLB_ADJ
                         : xt != inv ? hv_exec_key(xt, e->addend)
                                     : wt + HV_TLB_ADJ;
            if ((tag >> 55) & 1) continue;
            uint64_t sh_c = ((tag & 0x00ffffffffffffffull) - SHARED_IJC_LO) >> 25;
            if (keeping && sh_c < SHARED_CHUNKS) {
                uint64_t kw = sh_c < 128 ? (sh_c < 64 ? keep0 : keep1) : (sh_c < 192 ? keep2 : keep3);
                if ((kw >> (sh_c & 63)) & 1) {
                    if (six[code] != 0xffff) {
                        six[code] = 0xffff;
                        ufills[nkept++] = code;
                    }
                    continue;
                }
            }
            uint32_t l2s = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
            int tbl = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
            if (tbl < 3) {
                __builtin_prefetch(&l1[tbl * 2][l2s], 1, 3);
                __builtin_prefetch(&l1[tbl * 2 + 1][l2s], 1, 3);
            }
            int saved_shared = 0;
            if (save_shared_slot >= 0 && wt == inv && sh_c < SHARED_IJC_CHUNKS &&
                (((sh_c < 64 ? conf0 : conf1) >> (sh_c & 63)) & 1)) {
                if (!shared_started) {
                    shared_started = 1;
                    __atomic_store_n(&p->shared_tlb[save_shared_slot].valid, 0, __ATOMIC_SEQ_CST);
                    hv_zero_u64s(sh_bloom, sizeof p->shared_tlb[save_shared_slot].pg_bloom / 8);
                }
                uint32_t at = six[code];
                if (at & 0x8000u) {
                    uint32_t idx = (at & 0x7fffu) - 1;
                    sh_ent[idx] = *e;
                    sh_chunk[idx] = (uint8_t)sh_c;
                    stash_bloom_add(sh_bloom, e);
                    saved_shared = 1;
                } else if (!at && sk < HV_SHARED_TLB_CAP) {
                    sh_slot[sk] = code;
                    sh_ent[sk] = *e;
                    sh_chunk[sk] = (uint8_t)sh_c;
                    stash_bloom_add(sh_bloom, e);
                    six[code] = (uint16_t)(0x8000u | ++sk);
                    saved_shared = 1;
                }
            }
            if (!saved_shared && s) {
                uint32_t at = six[code];
                if (at && !(at & 0x8000u)) {
                    s_ent[at - 1] = *e;
                    stash_bloom_add(s_bloom, e);
                } else if (!at && k < HV_STASH_CAP) {
                    s_slot[k] = code;
                    s_ent[k] = *e;
                    stash_bloom_add(s_bloom, e);
                    six[code] = (uint16_t)++k;
                }
            }
            tlb_ent_clear(e);
            if (tbl < 3) {
                l1[tbl * 2][l2s].tag = inv;
                l1[tbl * 2 + 1][l2s].tag = inv;
            }
        }
        if (s)
            for (uint32_t i = 0; i < k; i++) six[s_slot[i]] = 0;
        if (shared_started) {
            for (uint32_t i = 0; i < sk; i++) six[sh_slot[i]] = 0;
            p->shared_tlb[save_shared_slot].n = sk;
            p->shared_tlb[save_shared_slot].l1_attrs = ao;
            p->shared_tlb[save_shared_slot].used = ++p->shared_tlb_clock;
            copy_u64_noreg(p->shared_tlb[save_shared_slot].l2, snap, SHARED_IJC_CHUNKS);
            p->shared_tlb[save_shared_slot].saved_gen = __atomic_load_n(&p->shared_tlb[save_shared_slot].gen, __ATOMIC_SEQ_CST);
            __atomic_store_n(&p->shared_tlb[save_shared_slot].valid, 1, __ATOMIC_SEQ_CST);
        }
        for (uint32_t i = 0; i < nkept; i++) six[ufills[i]] = 0;
    } else {
        for (uint32_t i = 0; i < HV_TLB_SIZE; i++)
            for (int t = 0; t < 3; t++) {
                HvTlbEntry *e = hv_tlb_ent(cpu, i, t);
                if (!user_entry(e)) continue;
                uint16_t code = hv_tlb_code(i, t);
                if (s && k < HV_STASH_CAP) {
                    s->slot[k] = code;
                    s->ent[k++] = *e;
                    stash_bloom_add(s->pg_bloom, e);
                }
                tlb_ent_clear(e);
                l1[t * 2][i].tag = HV_TLB_INVALID;
                l1[t * 2 + 1][i].tag = HV_TLB_INVALID;
            }
    }
    if (s) s->n = k;
    uint32_t nu = nkept;
    if (keeping && m->stats_interval) m->stats.shared_keeps++, m->stats.shared_kept += nkept;

    struct { HvRam *ram; uint32_t pg; uint16_t slot; } pend[HV_STASH_CAP];
    const uint64_t inv = HV_TLB_INVALID;
    HvRam *mr = m->main_ram;
    const uint8_t *mr_host = mr ? mr->host : NULL;
    uint64_t mr_size = mr ? mr->size : 0;
    const uint8_t *mr_code = mr ? mr->code_pages : NULL;
    size_t cidx = (size_t)cpu->index;
    uint64_t *mr_whint = mr ? mr->whint + cidx * mr->npages : NULL;
    for (int i = 0; i < HV_STASHES; i++) {
        HvTlbStash *r = &p->stash[i];
        if (r->ttbr0 != now) continue;
        int fresh = __atomic_load_n(&r->gen, __ATOMIC_SEQ_CST) == r->saved_gen;
        __atomic_store_n(&r->ttbr0, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&p->stash_active, p->stash_active & ~(1ull << i), __ATOMIC_RELEASE);
        if (!fresh) {
            if (m->stats_interval) m->stats.stash_stale++;
            break;
        }
        uint32_t npend = 0, rn = r->n;
        const uint16_t *rslot = r->slot;
        const HvTlbEntry *rent = r->ent;
        for (uint32_t j = 0; j < rn; j++) {
            if (j + 16 < rn) {
                __builtin_prefetch(rent + j + 16, 0, 3);
                __builtin_prefetch(tlb + rslot[j + 16], 1, 3);
            }
            const HvTlbEntry *from = rent + j;
            if (((from->read_tag ^ inv) | (from->write_tag ^ inv) | (from->exec_tag ^ inv)) == 0)
                continue;
            uint16_t code = rslot[j];
            uint32_t l2s = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
            int tbl = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
            if (tbl < 3) {
                __builtin_prefetch(&l1[tbl * 2][l2s], 1, 3);
                __builtin_prefetch(&l1[tbl * 2 + 1][l2s], 1, 3);
            }
            HvTlbEntry *e = tlb + code;
            *e = *from;
            if (nu < HV_USER_FILLS) ufills[nu] = code;
            if (nu <= HV_USER_FILLS) nu++;
            int queued = 0;
            if (from->write_tag != inv) {
                const uint8_t *host = (const uint8_t *)(uintptr_t)(from->write_tag + HV_TLB_ADJ + from->addend);
                HvRam *ram;
                uint64_t off = (uint64_t)(host - mr_host);
                if (mr && off < mr_size) {
                    ram = mr;
                } else {
                    ram = ram_of_host(m, host);
                    off = ram ? (uint64_t)(host - ram->host) : 0;
                }
                if (!ram) e->write_tag = inv;
                else {
                    uint64_t pg = off >> HV_TLB_PAGE_BITS;
                    const uint8_t *cp = (ram == mr) ? mr_code : ram->code_pages;
                    if (__atomic_load_n(&cp[pg], __ATOMIC_RELAXED))
                        e->write_tag = inv;
                    else {
                        pend[npend].ram = ram;
                        pend[npend].pg = (uint32_t)pg;
                        pend[npend++].slot = code;
                        queued = 1;
                    }
                }
            }
            if (!queued && tbl < 3)
                l1_fill_entry(cpu, l2s, tbl, e);
        }
        if (npend) {
            for (uint32_t q = 0; q < npend; q++) {
                if (q + 16 < npend) {
                    HvRam *pr = pend[q + 16].ram;
                    uint64_t *pwh = (pr == mr) ? (mr_whint + pend[q + 16].pg)
                                               : &pr->whint[cidx * pr->npages + pend[q + 16].pg];
                    __builtin_prefetch(pwh, 1, 3);
                }
                HvRam *qr = pend[q].ram;
                uint32_t qpg = pend[q].pg;
                uint64_t *wh = (qr == mr) ? (mr_whint + qpg) : &qr->whint[cidx * qr->npages + qpg];
                write_hint_at(cpu, qr, qpg, pend[q].slot, wh);
            }
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            for (uint32_t q = 0; q < npend; q++) {
                if (q + 16 < npend) {
                    HvRam *pr = pend[q + 16].ram;
                    const uint8_t *pcp = (pr == mr) ? mr_code : pr->code_pages;
                    __builtin_prefetch(&pcp[pend[q + 16].pg], 0, 3);
                    __builtin_prefetch(tlb + pend[q + 16].slot, 1, 3);
                }
                uint16_t code = pend[q].slot;
                HvTlbEntry *e = tlb + code;
                HvRam *qr = pend[q].ram;
                const uint8_t *qcp = (qr == mr) ? mr_code : qr->code_pages;
                if (__atomic_load_n(&qcp[pend[q].pg], __ATOMIC_RELAXED))
                    e->write_tag = inv;
                uint32_t l2s = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
                int tbl = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
                if (tbl < 3) l1_fill_entry(cpu, l2s, tbl, e);
            }
        }
        if (m->stats_interval) m->stats.stash_hits++;
        if (m->stats_interval) m->stats.stash_entries += rn;
        break;
    }

    /* Restore matching confirmed read-only shared-region TLB entries when !keeping. */
    if (!keeping && sk_on && now && tn && nu < HV_USER_FILLS - 128 &&
        snapshot_confirmed_shared_l2(cpu, tn, an, snap, conf_mask)) {
        int best = -1, best_chunks = 0;
        uint64_t best_match[2] = {0, 0};
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            if (!p->shared_tlb[g].valid || !p->shared_tlb[g].n) continue;
            if (__atomic_load_n(&p->shared_tlb[g].gen, __ATOMIC_SEQ_CST) != p->shared_tlb[g].saved_gen) continue;
            if (p->shared_tlb[g].l1_attrs != an) continue;
            uint64_t match[2] = {0, 0};
            int mc = 0;
            const uint64_t *gl2 = p->shared_tlb[g].l2;
            for (int w = 0; w < 2; w++) {
                uint64_t bits = conf_mask[w];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    uint32_t c = (uint32_t)(w * 64 + b);
                    if ((snap[c] & 1) && snap[c] == gl2[c]) {
                        match[w] |= 1ull << b;
                        mc++;
                    }
                    bits &= bits - 1;
                }
            }
            if (mc > best_chunks) {
                best = g;
                best_chunks = mc;
                best_match[0] = match[0];
                best_match[1] = match[1];
            }
        }
        if (best >= 0) {
            uint32_t sn = p->shared_tlb[best].n;
            if (sn > HV_SHARED_TLB_CAP) sn = HV_SHARED_TLB_CAP;
            const uint16_t *sslot = p->shared_tlb[best].slot;
            const HvTlbEntry *sent = p->shared_tlb[best].ent;
            const uint8_t *schunk = p->shared_tlb[best].chunk;
            uint64_t bm0 = best_match[0], bm1 = best_match[1];
            uint32_t restored = 0;
            for (uint32_t j = 0; j < sn && nu < HV_USER_FILLS - 64; j++) {
                if (j + 16 < sn) {
                    __builtin_prefetch(schunk + j + 16, 0, 3);
                    __builtin_prefetch(sent + j + 16, 0, 3);
                    __builtin_prefetch(tlb + sslot[j + 16], 1, 3);
                }
                uint8_t c = schunk[j];
                if (!(((c < 64 ? bm0 : bm1) >> (c & 63)) & 1)) continue;
                uint16_t code = sslot[j];
                HvTlbEntry *e = tlb + code;
                if (((e->read_tag ^ inv) | (e->write_tag ^ inv) | (e->exec_tag ^ inv)) != 0)
                    continue;
                const HvTlbEntry *from = sent + j;
                *e = *from;
                ufills[nu++] = code;
                uint32_t l2s = tmajor ? (code & (HV_TLB_SIZE - 1)) : (code >> 2);
                int tbl = tmajor ? (code >> HV_TLB_BITS) : (code & 3);
                if (tbl < 3) l1_fill_entry(cpu, l2s, tbl, from);
                restored++;
            }
            if (restored) {
                p->shared_tlb[best].used = ++p->shared_tlb_clock;
                if (m->stats_interval) {
                    m->stats.shared_stash_restores++;
                    m->stats.shared_stash_entries += restored;
                }
            }
        }
    }
    cpu->nuser_fills = nu;
    walk_end(cpu);
}

static void tlb_switch_user_fast_body(HvCpu *cpu, uint64_t old, uint64_t now) {
    if (__builtin_expect(hv_tlb_tmajor != 0, 1))
        tlb_switch_user_impl(cpu, old, now, 1);
    else
        tlb_switch_user_impl(cpu, old, now, 0);
}

/* TTBR0 went from old to now (a process switch): keep old's user entries
   aside, drop them from the TLB, and bring back now's if they were kept and no
   TLBI touched them since. */
void hv_tlb_switch_user(HvCpu *cpu, uint64_t old, uint64_t now) {
    HvPerCpu *p = cpu->pc_state;
    HvMachine *m = cpu->m;
    if (old == now) return; /* the same address space: a TLB tagged by ASID would keep everything too */
    static int no_stash = -1; /* HV_NO_STASH: a switch just drops the user entries */
    if (no_stash < 0) no_stash = getenv("HV_NO_STASH") != NULL;
    if (!p || current_asid(cpu) < 0 || m->watch_va || m->watch_pa || no_stash) {
        hv_tlb_flush_user(cpu);
        return;
    }
    tlb_switch_user_fast_body(cpu, old, now);
    static _Thread_local uint32_t nth_kept;
    if (shared_keep_on() >= 2 && !(nth_kept++ & 63) && hv_tlb_check_all(cpu)) {
        if (m->stats_interval) m->stats.shared_bad++;
        hv_tlb_flush_user(cpu);
    }
}
