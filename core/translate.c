#include "translate.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "classify.h"
#include "dispatch.h"
#include "hle.h"
#include "memop.h"
#include "mmu.h"
#include "operands.h"
#include "sysreg.h"

/* A block has two parts. The hot part is the code that runs every time: the translated
   instructions. The cold part is what hardly ever does: exits not chained yet, memory slow
   paths, branch-cache misses, and the literal pool. In a region of 1 MB (the reach of the
   short branches between them) hot parts grow from the bottom and cold parts from the top,
   so code that runs sits together. What runs is a small part of what a translation holds,
   and macOS runs so much code, so thinly, that how much fits in the CPU's caches and branch
   tables is a large part of how fast it goes. HV_K2=1: one part, in the order written.

   Each part is built in a static buffer and copied into the JIT region once. Branches between
   them are put right when it is known where they went (rel, hv_translate_place). */

#define MAX_WORDS 16384
#define MAX_LITS 2048
#define MAX_OOL 1024
#define WORDS_PER_INSN_MAX 96 /* stop the block before the buffer could overflow */
#define MAX_RELS 8192
#define JIT_CHUNK_WORDS HV_JIT_CHUNK_WORDS /* 1 MB: CBZ, B.cond and LDR (literal) reach both ways from anywhere in it */

/* The out-of-line exact recheck ends in a cbz back into the hot part, and that cbz
   reaches imm19 words: -1 MB .. +1 MB. The cold part sits at the far end of a chunk
   and the access it resumes at near the start of one, so the worst case is
   JIT_CHUNK_WORDS - 2 words back (see emit_ool and the cross-part patch in
   hv_translate_place, which writes a 19-bit field without a range check). */
_Static_assert(JIT_CHUNK_WORDS - 2 <= (1u << 18), "the out-of-line recheck's cbz must reach the hot part");

enum { FIX_LDR, FIX_ADR };
enum { TRAMP_HELPER, TRAMP_CHAIN, TRAMP_XJUMP, TRAMP_IJC, TRAMP_EXIT15, TRAMP_RET, TRAMP_MEM_SLOW, TRAMP_XJUMP_REL, TRAMP_CHAIN_REL, TRAMP_COUNT };
#define TRAMP_WORDS 22 /* 6 x 2w stubs + 4w compact mem-slow + 6w chunk-relative slot_base chain/xjump stub */
#define SLOT_BATCH 32768u

typedef struct {
    uint32_t at, kind, idx;
    uint8_t cold; /* the instruction is in the cold part */
} LitFix;

enum { OOL_EXIT, OOL_SLOW, OOL_SYS, OOL_MRS, OOL_MSR, OOL_GROUP };

typedef struct {
    uint32_t at;        /* the branch that jumps here */
    uint32_t join;      /* slow paths come back here */
    uint64_t pc;        /* exit target, or the guest PC of the slow-path instruction */
    uint32_t insn;
    uint8_t kind;
    uint8_t nrestore;
    uint8_t restore[4]; /* scratch registers to reload from cpu->spill first */
    /* Loads and stores: redo the TLB check exactly (the fast one rejects an
       access in a page's last HV_TLB_ADJ bytes) and go back if it passes. */
    uint8_t recheck, addr, t, u, bytes;
    uint32_t tag_off;
    /* Loads and stores whose base is guest x6/x7/x15 already live in its own
       host register: register + 1 to load from the HvCpu on the cold retry path. */
    uint8_t reload;
    uint32_t reload_slot;
    uint64_t site;      /* guest PC of the instruction that branches out of line */
    uint32_t retry;     /* loads and stores: where their translation starts, to run again after a refill */
    uint32_t rflags;    /* hv_tlb_refill's flags for it (0: no refill, straight to the helper) */
    uint8_t plain;      /* exits: an ordinary branch (see put_branch_exit); 2: one whose exit_req check is done already */
    uint8_t in_cold;    /* 1: emitted from cold code (e.g. HV_GROUPS fallback copy) */
    uint8_t direct;     /* 1: addr == op.rn (non-stolen, non-literal, no pre-access offset) */
} Ool;

/* Loads and stores on one base register, close together in a block: the first
   checks the TLB once for the whole range they touch and leaves the page's
   host addend in cpu->gaddend[slot]; the rest use it with no check of their
   own. If that check fails, the block runs a plain translation of the
   instructions from the first through `end` instead (copy_at) and comes back
   after them. See plan_groups. */
#define MAX_GROUPS 8
#define GROUP_SLOTS 4
#define GROUP_SPAN 4096   /* bytes one group may cover */
#define GROUP_INSNS 48    /* and instructions */
#define HV_SMC_FINE_BUDGET 2048u /* a block depending on more code bytes than this marks its whole page */
typedef struct {
    int32_t lo, hi;       /* bytes touched, relative to the base at the first access */
    uint8_t store, base, slot, live;
    uint16_t first, last, end;
    uint32_t copy_at;
} Group;

typedef struct {
    uint32_t hot[MAX_WORDS], cold[MAX_WORDS];
    uint32_t *w;        /* the part being written */
    uint32_t n;         /* its words so far */
    uint32_t other_n;   /* the other part's */
    int in_cold;        /* writing what belongs in the cold part */
    int flat;           /* HV_K2: all in one, in the order written */
    struct { uint32_t at, target; uint8_t from_cold; } rel[MAX_RELS]; /* a branch in one part to a word in the other */
    uint32_t nrel;
    struct { uint32_t at; uint8_t kind, cold; } trel[MAX_RELS]; /* direct B/BL to chunk.tramp */
    uint32_t ntrel;
    struct { uint32_t at, retry; uint8_t cold, retry_cold; } mfix[MAX_OOL]; /* compact OOL_SLOW patchups */
    uint32_t nmfix;
    uint32_t nhot, ncold; /* the finished block's parts in words, ncold with the pool */
    uint64_t pool[MAX_LITS];
    uint32_t npool;
    LitFix fix[MAX_LITS];
    uint32_t nfix;
    Ool ool[MAX_OOL];
    uint32_t nool;
    struct { uint32_t slot, at, flags, stub, cond_at; uint64_t target; uint8_t cold, stub_cold, has_cond; } site[MAX_OOL]; /* chainable exits: their slot, the B chaining patches, its stub, where to; the hot part's conditional branch to it if chaining may patch that too */
    int site_direct;    /* the exit just written needs nothing done before its B: no check, no restores */
    uint32_t nsite;
    uint32_t pool_at;    /* where the literal pool is, in the cold part */
    uint64_t smc_chunks; /* HV_SMC_FINE: page chunks (bit i = 256 bytes) this translation depends on */
    uint32_t flags;
    int slow_mem;
    uint64_t page;       /* guest VA of the 16 KB page the block is in */
    uint64_t va;         /* guest VA of the block entry */
    int no_ijc;          /* indirect branches always go to the dispatcher (breakpoints, tests' stop PC) */
    HvMachine *m;
    uint64_t cur_pc;     /* guest PC of the instruction being translated (or whose out-of-line exit is) */
    /* Grouped accesses (Group). */
    Group grp[MAX_GROUPS];
    uint32_t ngrp;
    int8_t gid[HV_MAX_BLOCK_INSNS];     /* the group an instruction is in, or -1 */
    uint8_t grole[HV_MAX_BLOCK_INSNS];  /* 1: its first access, 2: a later one */
    int32_t goff[HV_MAX_BLOCK_INSNS];   /* the access's address minus the base at the group's first */
    uint32_t after[HV_MAX_BLOCK_INSNS]; /* where each instruction's translation ends */
    uint32_t cur_i;
    int nogroup;                        /* translating plain (copies, or the retry when they do not fit) */
    int inline_slot;                    /* runtime inline fast path: index for HV_HLE_RT_STATS */
    int u_live, u_prev;                 /* slot + 1 when x15 holds that group's addend after the last instruction */
    int a_live, a_prev;                 /* gid + 1 when x7 holds host(grp->base) after the last instruction */
    uint32_t copy_live;                  /* guest x6, x7 or x15 still in its own host register after copied instructions */
    uint32_t mem_live;                   /* copy_live as the load or store being translated found it */
    int overflow;
    int has_store;      /* the block has a guest store: its unchecked forward exits must check exit_req (SMC) */
    uint32_t slot_base;
    uint8_t has_slot_base, slot_base_used;
    uint8_t tenured;
} Emit;

static __thread Emit E; /* each CPU translates on its own thread, outside the translation lock */

/* ---- encodings ---- */

#define STR_X(t, n, off) (0xf9000000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define LDR_X(t, n, off) (0xf9400000u | ((uint32_t)(off) / 8) << 10 | (n) << 5 | (t))
#define STP_X(t1, t2, n, off) (0xa9000000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define LDP_X(t1, t2, n, off) (0xa9400000u | ((((uint32_t)(off) / 8) & 0x7f) << 15) | (t2) << 10 | (n) << 5 | (t1))
#define BR_X(n) (0xd61f0000u | (n) << 5)
#define BLR_X(n) (0xd63f0000u | (n) << 5)
#define SBFM_X(d, n, immr, imms) (0x93400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define UBFM_X(d, n, immr, imms) (0xd3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define BFM_X(d, n, immr, imms) (0xb3400000u | (immr) << 16 | (imms) << 10 | (n) << 5 | (d))
#define B_OP 0x14000000u
#define BL_OP 0x94000000u
#define MOV_X(d, m) (0xaa0003e0u | (m) << 16 | (d))
#define ADD_SP_TO(d) (0x910003e0u | (d)) /* add xd, sp, #0: what mov from SP is (an ORR would read XZR) */
#define ADD_LSL(d, n, m, sh) (0x8b000000u | (m) << 16 | (sh) << 10 | (n) << 5 | (d))
#define SUB_X(d, n, m) (0xcb000000u | (m) << 16 | (n) << 5 | (d))
#define ADD_EXT(d, n, m, opt, sh) (0x8b200000u | (m) << 16 | (opt) << 13 | (sh) << 10 | (n) << 5 | (d))
#define ORR_X(d, n, m) (0xaa000000u | (m) << 16 | (n) << 5 | (d))
#define EOR_X(d, n, m) (0xca000000u | (m) << 16 | (n) << 5 | (d))
#define AND_X(d, n, m) (0x8a000000u | (m) << 16 | (n) << 5 | (d))
#define BIC_X(d, n, m) (0x8a200000u | (m) << 16 | (n) << 5 | (d))
#define RBIT_X(d, n) (0xdac00000u | (n) << 5 | (d))
#define CLZ_X(d, n) (0xdac01000u | (n) << 5 | (d))
#define LDR_W(t, n, off) (0xb9400000u | ((uint32_t)(off) / 4) << 10 | (n) << 5 | (t))
#define STR_W(t, n, off) (0xb9000000u | ((uint32_t)(off) / 4) << 10 | (n) << 5 | (t))
#define LDRH_X(t, n, off) (0x79400000u | ((uint32_t)(off) / 2) << 10 | (n) << 5 | (t))
#define STRH_X(t, n, off) (0x79000000u | ((uint32_t)(off) / 2) << 10 | (n) << 5 | (t))
#define LDRB_X(t, n, off) (0x39400000u | (uint32_t)(off) << 10 | (n) << 5 | (t))
#define STRB_X(t, n, off) (0x39000000u | (uint32_t)(off) << 10 | (n) << 5 | (t))

static void put(Emit *e, uint32_t w);

/* T = where the TLB entry for the page of the address in register va is, for table `table` (0 EL0, 1 EL1, 2 EL1 with PAN),
   in the layout in force (hv_tlb_tmajor, cpu.h). Returns the offset from T of the entry's first field. */
static uint32_t put_tlb_slot(Emit *e, int T, int va, int table) {
    put(e, UBFM_X(T, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_TLB_BITS - 1));
    if (hv_tlb_tmajor) {
        put(e, ADD_LSL(T, 28, T, 5));
        if (table) put(e, 0x91400000u | (uint32_t)table * (HV_TLB_SIZE * 32 / 4096) << 10 | (uint32_t)T << 5 | (uint32_t)T); /* add T, T, #table's offset */
        return HV_CPU_TLB;
    }
    put(e, ADD_LSL(T, 28, T, 7));
    return HV_CPU_TLB + (uint32_t)table * HV_CPU_TLB_EL;
}

/* T = address of the 16-byte LDP data TLB entry for (va, table, write).
   The caller then does `LDP T, U, [T]` to load tag into T and addend into U in one instruction. */
static void put_l1_slot(Emit *e, int T, int va, int table, int write) {
    uint32_t off = HV_CPU_L1_TLB + (uint32_t)(table * 2 + (write ? 1 : 0)) * (HV_L1_TLB_SIZE * 16u);
    put(e, UBFM_X(T, va, HV_TLB_PAGE_BITS, HV_TLB_PAGE_BITS + HV_L1_TLB_BITS - 1));
    put(e, ADD_LSL(T, 28, T, 4));
    put(e, 0x91400000u | (off >> 12) << 10 | (uint32_t)T << 5 | (uint32_t)T);
}
#define CBNZ_X(t) (0xb5000000u | (t))
#define CBZ_X(t) (0xb4000000u | (t))

static void patch_branch(uint32_t *w, int64_t off);

static inline int64_t sext(uint64_t v, int bits) {
    return (int64_t)(v << (64 - bits)) >> (64 - bits);
}

static void put(Emit *e, uint32_t w) {
    if (e->n < MAX_WORDS) e->w[e->n] = w;
    e->n++;
}

/* Write the cold part for a while. */
static void cold_on(Emit *e) {
    e->in_cold = 1;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->cold;
}

static void cold_off(Emit *e) {
    e->in_cold = 0;
    if (e->flat) return;
    uint32_t n = e->n;
    e->n = e->other_n, e->other_n = n;
    e->w = e->hot;
}

/* The branch at `at` in one part goes to `target` in that part or the other. */
static void plink(Emit *e, uint32_t at, int from_cold, uint32_t target, int to_cold) {
    if (e->flat || from_cold == to_cold) {
        uint32_t *w = e->flat || !from_cold ? e->hot : e->cold;
        patch_branch(&w[at], (int64_t)target - at);
        return;
    }
    if (e->nrel < MAX_RELS) {
        e->rel[e->nrel].at = at, e->rel[e->nrel].target = target, e->rel[e->nrel].from_cold = (uint8_t)from_cold;
        e->nrel++;
    } else {
        e->overflow = 1;
    }
}

/* To the next word to be written. */
static void link_here(Emit *e, uint32_t at, int from_cold) {
    plink(e, at, from_cold, e->n, e->in_cold);
}

/* Emit a 1-word direct B or BL to the chunk-level thunk trampoline table (patched in hv_translate_place). */
static void put_tramp(Emit *e, uint32_t op, uint8_t kind) {
    if (e->ntrel < MAX_RELS) {
        e->trel[e->ntrel].at = e->n;
        e->trel[e->ntrel].kind = kind;
        e->trel[e->ntrel].cold = (uint8_t)(e->in_cold && !e->flat);
        e->ntrel++;
    } else {
        e->overflow = 1;
    }
    put(e, op);
}

/* xR = value with MOVZ or MOVN and then MOVKs, if that takes at most max instructions. */
static int put_mov_imm(Emit *e, int reg, uint64_t value, int max) {
    int zeros = 0, ones = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        zeros += h == 0, ones += h == 0xffff;
    }
    int inverted = ones > zeros; /* kernel addresses: start from all ones */
    int n = 4 - (inverted ? ones : zeros);
    if ((n ? n : 1) > max) return 0;
    uint16_t skip = inverted ? 0xffff : 0;
    int first = 1;
    for (uint32_t i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(value >> 16 * i);
        if (h == skip) continue;
        if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | i << 21 | (uint32_t)(inverted ? (uint16_t)~h : h) << 5 | (uint32_t)reg);
        else put(e, 0xf2800000u | i << 21 | (uint32_t)h << 5 | (uint32_t)reg); /* movk */
        first = 0;
    }
    if (first) put(e, (inverted ? 0x92800000u : 0xd2800000u) | (uint32_t)reg); /* 0 or all ones */
    return 1;
}

/* ldr xR, =value. The pool sits after the cold code, so a hot block's literal is a load from a line the data
   cache rarely holds (5% of translated-code samples on the Mac): values that take at most three MOVZ/MOVN/MOVK
   (nearly all addresses, user and kernel) can be built in the register instead, in as many words: HV_MOVIMM=1
   (off: no measured gain on the Mac mix, 2026-11-08). */
static void put_lit(Emit *e, int reg, uint64_t value) {
    if (hv_knob[HV_K_MOVIMM] && put_mov_imm(e, reg, value, 3)) return;
    e->pool[e->npool] = value;
    e->fix[e->nfix++] = (LitFix){e->n, FIX_LDR, e->npool++, (uint8_t)(e->in_cold && !e->flat)};
    put(e, 0x58000000u | reg);
}

/* xR = value < 2^32 */
static void put_small(Emit *e, int reg, uint32_t value) {
    put(e, 0xd2800000u | ((value & 0xffffu) << 5) | (uint32_t)reg);
    if (value >> 16) put(e, 0xf2a00000u | ((value >> 16) << 5) | (uint32_t)reg);
}

/* adr xR, <16-byte HvHelperInfo in the pool> */

static void put_ool(Emit *e, Ool o) {
    o.at = e->n - 1; /* the branch just emitted */
    o.site = e->cur_pc;
    o.in_cold = (uint8_t)(e->in_cold && !e->flat);
    e->ool[e->nool++] = o;
}

/* Guest x0/x1 are saved, x0 = target = cpu->pc. Jumps to the target block
   through the indirect-branch cache for this block's flags if it is there and
   nobody asked the CPU to leave, else leaves for the dispatcher (which fills
   the cache). A hit reloads guest x0 and x1, which the hash used as scratch,
   and enters the block directly: no block has a prologue. Tags are VA ^ salt;
   the salt changes when mappings or code do. */
/* Jump to the guest VA in host x15 through the indirect-branch cache for this
   block's flags. Guest x0/x1 stay in their registers on the hit path, and
   nothing is stored: the target block just runs. A miss (or exit_req) saves
   x0/x1 and pc and leaves for the dispatcher, which fills the cache. */
static void put_ijc_jump(Emit *e, int check) {
    if (e->no_ijc) {
        put(e, STP_X(0, 1, 28, 0));
        put(e, MOV_X(0, 15));
        put(e, STR_X(0, 28, HV_CPU_PC));
        put(e, LDR_X(1, 28, HV_CPU_EXIT));
        put(e, BR_X(1));
        return;
    }
    int p0 = e->in_cold;
    uint32_t to_exit = 0;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | 6);                            /* cbnz w6, exit (x15 still the VA) */
    }
    /* The tag, VA ^ salt, also picks the slot (hv_ijc_index), so each address
       space's copy of shared library code gets its own slots — unless HV_SHARED_IJC
       is on, in which case EL0 targets in [0x180000000, 0x280000000) use
       ijc_shared_salt (which equals ijc_salt[0] for non-sharing processes). */
    uint32_t salt = HV_CPU_IJC_SALT + 8 * (e->flags & HV_BLOCK_EL1);
    int shared_ijc = !(e->flags & HV_BLOCK_EL1) && hv_knob[HV_K_SHAREDIJC];
    if (shared_ijc) {
        put(e, UBFM_X(7, 15, 31, 63));                      /* lsr x7, x15, #31 */
        put(e, 0xd1000000u | (3u << 10) | (7u << 5) | 7u);  /* sub x7, x7, #3 */
        put(e, UBFM_X(7, 7, 1, 63));                        /* lsr x7, x7, #1: 0 iff in [0x180000000, 0x280000000) */
        put(e, LDR_X(6, 28, HV_CPU_IJC_SHARED_SALT));
        put(e, CBZ_X(7) | (2u << 5));                       /* skip private load on shared-region target */
        put(e, LDR_X(6, 28, salt));
    } else {
        put(e, LDR_X(6, 28, salt));
    }
    put(e, 0xca000000u | 6 << 16 | 15 << 5 | 15);           /* eor x15, x15, x6: the tag */
    put(e, 0xca400000u | 15 << 16 | 16 << 10 | 15 << 5 | 7); /* eor x7, x15, x15, lsr #16 */
    put(e, 0xca400000u | 15 << 16 | 46 << 10 | 7 << 5 | 7);  /* eor x7, x7, x15, lsr #46 */
    put(e, UBFM_X(7, 7, 2, 2 + HV_IJC_BITS - 2));           /* ubfx x7, x7, #2, #bits - 1: the set */
    put(e, LDR_X(6, 28, HV_CPU_IJC_TAB + 8 * (e->flags & (HV_IJC_TABLES - 1))));
    put(e, ADD_LSL(6, 6, 7, 5));
    put(e, LDR_X(7, 6, 0));                                 /* way 0's tag */
    put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);            /* eor x7, x7, x15 */
    uint32_t to_way1 = e->n;
    put(e, CBNZ_X(7));
    put(e, LDR_X(6, 6, 8));
    put(e, BR_X(6));                                        /* hit: x0, x1 are the guest's */
    if (!p0) cold_on(e);
    uint32_t ic0 = e->n;
    link_here(e, to_way1, p0);
    /* Way-1 check, miss resolution and dispatcher exit all live in hv_ijc_thunk. */
    put(e, STR_X(15, 28, HV_CPU_SPILL(3)));
    uint32_t farg = (e->flags & 0x7fffu) | (shared_ijc ? 1u << 15 : 0);
    put(e, 0x52800000u | (farg << 5) | 7u); /* movz w7, #farg */
    put_tramp(e, B_OP, TRAMP_IJC);
    if (check) {
        link_here(e, to_exit, p0); /* exit_req: x15 is the raw VA */
        put_tramp(e, B_OP, TRAMP_EXIT15);
    }
    if (!p0) {
        if (!e->flat && e->m->stats_interval) e->m->stats.icold_words[1] += e->n - ic0;
        cold_off(e);
    }
}

/* A direct branch to another page through hv_xjump_thunk (the cache lookup in
   one shared copy): a BR, so the CPU's own stack of return addresses gets nothing it
   would use on the guest's next return. check: test exit_req first. */
static void put_xjump(Emit *e, uint64_t target, int check) {
    if (e->no_ijc) {
        put_lit(e, 15, target);
        put_ijc_jump(e, 1);
        return;
    }
    put(e, 0x10000007u | 2u << 5);       /* adr x7, data (+8 bytes: adr, b -> data) */
    put_tramp(e, B_OP, TRAMP_XJUMP);
    put(e, (e->flags & 0x7fffffffu) | (check ? 1u << 31 : 0));
    put(e, (uint32_t)target);
    put(e, (uint32_t)(target >> 32));
}

/* Leave the block with pc = target. */
static void put_exit(Emit *e, uint64_t target) {
    put_lit(e, 15, target);
    put_tramp(e, B_OP, TRAMP_EXIT15);
}

/* A direct branch to target. Within the block's own 16 KB page the exit is
   chainable: it jumps to the block whose entry the dispatcher stored in this
   exit's slot (plain data, so chaining never rewrites code), as long as nobody
   has asked the CPU to leave. The hit path touches only the free scratch
   registers, so guest x0/x1 stay live and the target needs no prologue. An
   empty slot leaves with its address in last_stub so the dispatcher can fill
   it. A same-page target always has the same physical mapping as this block,
   so the chain stays correct across page-table changes. Other pages go through
   the indirect-branch cache. */
/* plain: an ordinary branch, not an exit that synchronises (ISB, a system
   register write, an interrupt let through). One going forward (to a higher
   address than the branch) skips the exit_req check: blocks only run forward
   that way, so any loop of chained blocks still has a checked edge, and a CPU
   asked to leave reaches one soon. */
static int check_exits_always(void) {
    static int v = -1; /* HV_EXIT_CHECKS: check on every exit (debugging) */
    if (v < 0) v = getenv("HV_EXIT_CHECKS") != NULL;
    return v;
}

/* A direct branch to another page can chain too, if a check that the target
   page is still mapped where it was comes first: its TLB entry (the slot is
   known now, as the VA is) must allow fetching and hold the host addend the
   page had when this block was translated. The block the dispatcher chains
   it to must be in that physical page (chain() in dispatch.c). The addend is
   looked up now, in the translating CPU's page tables; 0 if it cannot be. */
static uint64_t cross_addend(Emit *e, uint64_t target) {
    static int off = -1; /* HV_NO_XCHAIN: exits to other pages always look the target up */
    if (off < 0) off = getenv("HV_NO_XCHAIN") != NULL;
    HvCpu *cpu = hv_self;
    if (off || !cpu || e->no_ijc || !e->m->chain) return 0;
    /* This CPU's TLB first: an entry there is the mapping now. */
    int table = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    const HvTlbEntry *te = hv_tlb_ent(cpu, (target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table);
    uint64_t tpage = target & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    if (te->exec_tag == hv_exec_key(tpage, te->addend)) return (uint64_t)te->addend;
    HvWalk w;
    hv_mmu_walk(cpu, target, HV_ACC_EXEC, (e->flags & HV_BLOCK_EL1) ? 1 : 0, &w);
    if (w.fsc || w.block_size < (1ull << HV_TLB_PAGE_BITS)) return 0;
    uint64_t page_pa = w.pa & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    HvRam *ram = hv_ram_lookup(e->m, page_pa);
    if (!ram || page_pa + (1ull << HV_TLB_PAGE_BITS) - ram->pa > ram->size) return 0;
    return (uint64_t)(uintptr_t)(ram->host + (page_pa - ram->pa)) - (target & ~((1ull << HV_TLB_PAGE_BITS) - 1));
}

static int use_xjump(void) {
    static int v = -1; /* HV_INLINE_XJUMP: each direct branch to another page has its own cache lookup */
    if (v < 0) v = getenv("HV_INLINE_XJUMP") == NULL;
    return v;
}

static int use_group_copy(void) {
    static int v = -1;
    if (v < 0) v = getenv("HV_GROUP_COPY") != NULL;
    return v;
}

static __thread uint8_t tl_ring_part;
static __thread uint64_t tl_ring_part_gen;
static __thread int tl_ring_tenured;

void hv_translate_set_part(uint8_t part, uint64_t part_gen, int tenured) {
    tl_ring_part = part;
    tl_ring_part_gen = part_gen;
    tl_ring_tenured = tenured;
}

static __thread struct {
    HvMachine *m;
    uint64_t instance_id, gen;
    uint32_t part, base, next, end;
} tl_slots[2]; /* 0: nursery (young), 1: tenured (or single-gen) */

static uint32_t slot_take(HvMachine *m, int tenured) {
    int gi = (m->jit_ring_on || m->jit_gen_on) ? (tenured ? 1 : 0) : 1;
    uint32_t part = m->jit_ring_on ? tl_ring_part : 0u;
    uint64_t gen = m->jit_ring_on ? tl_ring_part_gen
                 : gi ? __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)
                      : __atomic_load_n(&m->nursery_gen, __ATOMIC_SEQ_CST);
    __typeof__(tl_slots[0]) *tl = &tl_slots[gi];
    if (tl->m != m || tl->instance_id != m->instance_id || tl->part != part || tl->gen != gen || tl->next >= tl->end) {
        if (m->jit_ring_on) {
            if (part >= m->ring.nparts) return ~0u;
            HvRingPart *rp = &m->ring.parts[part];
            uint32_t sbase = part * m->ring.slot_stride;
            uint32_t limit = m->ring.slot_stride;
            uint32_t start = __atomic_load_n(&rp->nslots, __ATOMIC_RELAXED);
            while (start < limit) {
                uint32_t take = limit - start;
                if (take > 1024u) take = 1024u; /* small ring batch prevents 4 CPUs from draining a 16 MiB part in 6 batches */
                if (__atomic_compare_exchange_n(&rp->nslots, &start, start + take, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    hv_jit_meta_reuse_slots_ring(m, part, start + take);
                    tl->m = m;
                    tl->instance_id = m->instance_id;
                    tl->part = part;
                    tl->gen = gen;
                    tl->base = sbase + start;
                    tl->next = sbase + start;
                    tl->end = sbase + start + take;
                    break;
                }
            }
            if (start >= limit) return ~0u;
        } else {
            uint32_t *counter = gi ? &m->nslots : &m->young_nslots;
            uint32_t limit = gi ? m->young_slot_base : m->max_slots;
            uint32_t start = __atomic_load_n(counter, __ATOMIC_RELAXED);
            while (start < limit) {
                uint32_t take = limit - start;
                if (take > SLOT_BATCH) take = SLOT_BATCH;
                if (__atomic_compare_exchange_n(counter, &start, start + take, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                    hv_jit_meta_reuse_slots_gen(m, start + take, gi);
                    tl->m = m;
                    tl->instance_id = m->instance_id;
                    tl->part = 0;
                    tl->gen = gen;
                    tl->base = start;
                    tl->next = start;
                    tl->end = start + take;
                    break;
                }
            }
            if (start >= limit) return ~0u;
        }
    }
    return tl->next++;
}

static void put_branch_exit(Emit *e, uint64_t target, int plain) {
    /* Forward branches usually skip the exit_req test (loops have a checked back edge). A block
       that stored to memory may have just invalidated a same-page target block, so it must test
       exit_req before a chained jump to one. */
    int check = !((plain == 2 || (plain && target > e->cur_pc && !e->has_store)) && !check_exits_always());
    int p0 = e->in_cold;
    e->site_direct = 0;
    uint32_t slot_index = ~0u;
    int same_page = (target & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page;
    uint64_t xa = same_page ? 0 : cross_addend(e, target);
    if (same_page || xa) {
        slot_index = slot_take(e->m, e->tenured); /* thread-local batch: contiguous for 2-word stubs, no per-branch atomic */
    }
    if (slot_index == ~0u) {
        /* Another page may be remapped under us, so look it up by VA instead of chaining. */
        if (!same_page && use_xjump()) put_xjump(e, target, check);
        else {
            put_lit(e, 15, target);
            put_ijc_jump(e, check);
        }
        return;
    }
    uint64_t *slot = &e->m->slots[slot_index];
    *slot = 0;
    if (hv_jit_metadata_set(e->m, &e->m->slot_site, slot_index, NULL) != 0 ||
        hv_jit_metadata_set(e->m, &e->m->slot_cond, slot_index, NULL) != 0) {
        e->overflow = 1;
        return;
    }
    if (xa && hv_xslot_set_xa(e->m, slot_index, xa) != 0) {
        e->overflow = 1;
        return;
    }
    e->m->slot_info[slot_index] = hv_exit_pack(e->flags & ~(HV_BLOCK_NOGROUP | 0x80000000u), target);
    uint32_t to_exit = ~0u;
    if (check) {
        put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 15); /* ldr w15, [x28, #exit_req] */
        to_exit = e->n;
        put(e, 0x35000000u | 15);                                         /* cbnz w15, slow (patched below) */
    }
    uint32_t to_miss = ~0u;
    if (xa) {
        /* The target page's fetch tag: its VA and addend, against what they were. */
        int table = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
        uint32_t off = HV_CPU_TLB + hv_tlb_code((uint32_t)(target >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), table) * (uint32_t)sizeof(HvTlbEntry) + 16;
        put(e, 0x91400000u | (off >> 12) << 10 | 28 << 5 | 7);  /* add x7, x28, #off & ~0xfff */
        put(e, LDR_X(7, 7, off & 0xfff));
        put_lit(e, 15, hv_exec_key(target & ~((1ull << HV_TLB_PAGE_BITS) - 1), (int64_t)xa));
        put(e, 0xca000000u | 15 << 16 | 7 << 5 | 7);            /* eor x7, x7, x15 */
        to_miss = e->n;
        put(e, CBNZ_X(7));                                      /* not mapped so now: the branch cache */
    }
    /* Chaining rewrites this B to go straight to the target block (one aligned
       B may be rewritten while other CPUs run it); until then, or when the
       target is out of B's range, it goes to the stub, into hv_chain_thunk. */
    uint32_t site_at = e->n;
    put(e, B_OP | 1);
    if (!p0) cold_on(e);
    uint32_t ic0 = e->n;
    link_here(e, site_at, p0);
    if (e->nsite < MAX_OOL) {
        e->site[e->nsite].slot = slot_index;
        e->site[e->nsite].flags = e->flags & ~HV_BLOCK_NOGROUP;
        e->site[e->nsite].target = target;
        e->site[e->nsite].at = site_at;
        e->site[e->nsite].cold = (uint8_t)(p0 && !e->flat);
        e->site[e->nsite].stub = e->n;
        e->site[e->nsite].has_cond = 0;
        e->site[e->nsite++].stub_cold = (uint8_t)(e->in_cold && !e->flat);
        e->site_direct = !check && !xa;
    }
    if (check) link_here(e, to_exit, p0);
    if (!e->has_slot_base) {
        e->has_slot_base = 1;
        int gi = (e->m->jit_ring_on || e->m->jit_gen_on) ? (e->tenured ? 1 : 0) : 1;
        e->slot_base = tl_slots[gi].base;
    }
    int rel_ok = ((uint32_t)(slot_index - e->slot_base) < 65536u && slot_index < (1u << 31));
    if (rel_ok) {
        uint32_t delta = slot_index - e->slot_base;
        e->slot_base_used = 1;
        put(e, 0x52800007u | (delta << 5)); /* movz w7, #delta */
        put_tramp(e, B_OP, TRAMP_CHAIN_REL);
    } else {
        put_small(e, 7, slot_index);
        put_tramp(e, B_OP, TRAMP_CHAIN);
    }
    if (xa) {
        link_here(e, to_miss, p0);
        if (use_xjump()) {
            if (rel_ok) {
                uint32_t delta = slot_index - e->slot_base;
                put(e, 0x52800007u | (delta << 5)); /* movz w7, #delta */
                put_tramp(e, B_OP, TRAMP_XJUMP_REL);
            } else {
                put_small(e, 7, slot_index | (1u << 31)); /* bit 31: IJC lookup via slot_info in hv_chain_thunk */
                put_tramp(e, B_OP, TRAMP_CHAIN);
            }
        } else {
            put_lit(e, 15, target);
            put_ijc_jump(e, 0);
        }
    }
    if (!p0) {
        if (!e->flat && e->m->stats_interval) e->m->stats.icold_words[0] += e->n - ic0;
        cold_off(e);
    }
}

/* Call hv_helper(cpu, info) and continue unless it leaves. */
/* Call hv_helper: guest x30 saved, a blr to hv_helper_thunk with x6 = its HvHelperInfo,
   and x0 reloaded when it comes back. Host x6 and x15 are clobbered. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op);

/* A memory slow path whose thunk may refill the TLB and resume at `retry`:
   the op word carries the refill flags (bits 18..8) and how far back retry is
   from where the helper would resume (bits 31..19, in words). */
static void put_helper_refill(Emit *e, uint64_t pc, uint32_t insn, uint32_t op, uint32_t rflags, uint32_t retry) {
    put_helper(e, pc, insn, op);
    uint32_t resume = e->n; /* right after inline HvHelperInfo: where hv_helper_thunk returns */
    uint32_t back = resume - retry;
    if (resume <= MAX_WORDS && back < (1u << 13) && rflags < (1u << 11))
        e->w[resume - 1] = op | rflags << 8 | back << 19;
}

/* The return address points at the inline 16-byte HvHelperInfo; hv_helper_thunk
   advances x30 past it so RET resumes right after the inline data. */
static void put_helper(Emit *e, uint64_t pc, uint32_t insn, uint32_t op) {
    put(e, STR_X(30, 28, HV_CPU_X(30)));
    put_tramp(e, BL_OP, TRAMP_HELPER);
    put(e, (uint32_t)pc);
    put(e, (uint32_t)(pc >> 32));
    put(e, insn);
    put(e, op);
}

/* d = n + imm for |imm| < 2^24; n and d are general registers, never SP. */
static void put_add_imm(Emit *e, int d, int n, int64_t imm) {
    if (imm == 0) {
        if (d != n) put(e, MOV_X(d, n));
        return;
    }
    uint32_t op = imm < 0 ? 0xd1000000u : 0x91000000u;
    uint64_t a = imm < 0 ? (uint64_t)-imm : (uint64_t)imm;
    if (a < 4096) {
        put(e, op | (uint32_t)a << 10 | n << 5 | d);
        return;
    }
    put(e, op | 1u << 22 | (uint32_t)(a >> 12) << 10 | n << 5 | d);
    if (a & 0xfff) put(e, op | (uint32_t)(a & 0xfff) << 10 | d << 5 | d);
}

/* ---- scratch registers ---- */

/* Host registers that can be borrowed: any guest-allocated one, saved in cpu->spill. */
/* Host x6, x7 and x15 hold no guest register (guest x6, x7, x15 live in the
   HvCpu, like x18 and x28: they are the least used in compiled code), so they
   are free scratch: picked first and never spilled. */
/* Pick x7 first so translate_mem's address register lands in x7 (matching
   hv_helper_thunk's refill convention) and emit_ool skips `mov x7, addr`. */
static const uint8_t candidates[] = {7, 6, 15, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3, 4, 5, 8,
                                     16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 30};

static int is_free(int reg) {
    return reg == 6 || reg == 7 || reg == 15;
}

static int pick(uint32_t *used) {
    for (unsigned i = 0; i < sizeof candidates; i++) {
        int r = candidates[i];
        if (!(*used & (1u << r))) {
            *used |= 1u << r;
            return r;
        }
    }
    return -1;
}

/* Free scratch registers need no saving; the rest go to cpu->spill in order. */
static int need_spill(const uint8_t *regs, int n, uint8_t *out) {
    int k = 0;
    for (int i = 0; i < n; i++)
        if (!is_free(regs[i])) out[k++] = regs[i];
    return k;
}

static void spill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, STP_X(r[i], r[i + 1], 28, HV_CPU_SPILL(i)));
    if (i < n) put(e, STR_X(r[i], 28, HV_CPU_SPILL(i)));
}

static void unspill(Emit *e, const uint8_t *regs, int n) {
    uint8_t r[4];
    n = need_spill(regs, n, r);
    int i = 0;
    for (; i + 1 < n; i += 2) put(e, LDP_X(r[i], r[i + 1], 28, HV_CPU_SPILL(i)));
    if (i < n) put(e, LDR_X(r[i], 28, HV_CPU_SPILL(i)));
}

/* Where a register the translator does not keep in a host register lives. */
static int is_stolen(int reg) {
    return reg == 18 || reg == 28 || is_free(reg);
}

static uint32_t slot_of(int reg) {
    return reg == 31 ? HV_CPU_SP : HV_CPU_X(reg);
}

/* ---- instruction groups ---- */

static void translate_copy(Emit *e, uint32_t insn) {
    uint32_t fields = hv_gpr_fields(insn);
    if (!fields) {
        put(e, insn);
        e->u_live = e->u_prev;
        e->a_live = e->a_prev;
        return;
    }
    int stolen[4] = {-1, -1, -1, -1}; /* per field: the guest register to rename, or -1 */
    uint32_t used = 0;
    int any = 0;
    for (int f = 0; f < 4; f++) {
        if (!(fields & (1u << f))) continue;
        int r = hv_field_reg(insn, f);
        used |= 1u << r;
        if (is_stolen(r)) { /* guest SP is the host SP while blocks run: copied as it is */
            stolen[f] = r;
            any = 1;
        }
    }
    if (!any) {
        put(e, insn);
        e->u_live = e->u_prev;
        e->a_live = e->a_prev;
        return;
    }
    /* One scratch per distinct stolen register; x6, x7 and x15 use their own host register. */
    int guest_of[4] = {-1, -1, -1, -1}, scratch_of[4];
    uint8_t regs[4];
    int n = 0;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (k < n && guest_of[k] != stolen[f]) k++;
        if (k == n) {
            guest_of[n] = stolen[f];
            scratch_of[n] = is_free(stolen[f]) ? stolen[f] : pick(&used);
            regs[n] = scratch_of[n];
            n++;
        }
    }
    spill(e, regs, n);
    /* All copied forms only write Rd but for MOVK and BFM (BFI, BFXIL), so what is in Rd alone
       needs no loading first. */
    int rd_read = (insn & 0x7f800000) == 0x72800000 || (insn & 0x7f800000) == 0x33000000 || hv_knob[HV_K_TEST3];
    for (int k = 0; k < n; k++) {
        int read = 0;
        for (int f = 0; f < 4; f++)
            if (stolen[f] == guest_of[k] && (f || rd_read)) read = 1;
        uint32_t bit = 1u << scratch_of[k];
        int own = scratch_of[k] == guest_of[k];
        if (read && !(own && (e->copy_live & bit))) put(e, LDR_X(scratch_of[k], 28, slot_of(guest_of[k])));
        /* A stand-in for x18 or x28 may borrow one of these same scratch registers. */
        if (own) e->copy_live |= bit;
        else e->copy_live &= ~bit;
    }
    uint32_t out = insn;
    for (int f = 0; f < 4; f++) {
        if (stolen[f] < 0) continue;
        int k = 0;
        while (guest_of[k] != stolen[f]) k++;
        out = hv_field_set(out, f, scratch_of[k]);
    }
    put(e, out);
    if (stolen[0] >= 0) { /* Rd was renamed: every copied form with an Rd field writes it */
        int k = 0;
        while (guest_of[k] != stolen[0]) k++;
        put(e, STR_X(scratch_of[k], 28, slot_of(stolen[0])));
    }
    unspill(e, regs, n);
}

/* Write a translation-time constant to guest register rd (31 is XZR here). */
static void put_const_to(Emit *e, int rd, uint64_t value) {
    if (rd == 31) return;
    if (!is_stolen(rd)) {
        put_lit(e, rd, value);
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put_lit(e, s, value);
    put(e, STR_X(s, 28, slot_of(rd)));
    unspill(e, &s, 1);
}

static void translate_pcrel(Emit *e, uint32_t insn, uint64_t pc) {
    int64_t imm = sext(((insn >> 5) & 0x7ffff) << 2 | ((insn >> 29) & 3), 21);
    uint64_t value = (insn >> 31) ? (pc & ~0xfffull) + ((uint64_t)imm << 12) : pc + imm;
    put_const_to(e, insn & 0x1f, value);
}

/* Bits 54..48 take bit 55's value. Guest pointers are never signed, so for a
   canonical pointer this changes nothing; it only clears a stray PAC field. */
static void put_strip(Emit *e, int r) {
    if (r == 31) return;
    uint32_t used = 1u << r;
    if (!is_stolen(r)) {
        uint8_t t = pick(&used);
        spill(e, &t, 1);
        put(e, SBFM_X(t, r, 55, 55));
        put(e, BFM_X(r, t, 16, 6));
        unspill(e, &t, 1);
        return;
    }
    uint8_t regs[2];
    regs[0] = pick(&used);
    regs[1] = pick(&used);
    spill(e, regs, 2);
    put(e, LDR_X(regs[0], 28, slot_of(r)));
    put(e, SBFM_X(regs[1], regs[0], 55, 55));
    put(e, BFM_X(regs[0], regs[1], 16, 6));
    put(e, STR_X(regs[0], 28, slot_of(r)));
    unspill(e, regs, 2);
}

static void translate_pac(Emit *e, uint32_t insn) {
    if ((insn & 0xfffff01f) == 0xd503201f) { /* hint space */
        uint32_t imm = ((insn >> 8) & 0xf) << 3 | ((insn >> 5) & 7);
        if (imm == 7 || imm >= 28) put_strip(e, 30);       /* XPACLRI, AUTIASP and friends */
        else if (imm == 12 || imm == 14) put_strip(e, 17); /* AUTIA1716, AUTIB1716 */
        return;                                            /* PAC*: no-op */
    }
    int rd = insn & 0x1f;
    if ((insn & 0xffe0fc00) == 0x9ac03000) { /* PACGA: a fixed code keeps sign/verify pairs consistent */
        if (rd == 31) return;
        if (is_stolen(rd)) put(e, STR_X(31, 28, slot_of(rd)));
        else put(e, 0xd2800000u | rd); /* movz xd, #0 */
        return;
    }
    uint32_t opcode = (insn >> 10) & 0x3f;
    if (opcode >= 16 || (opcode & 4)) put_strip(e, rd); /* XPAC*, AUT* */
}

/* HV_SUPERBLOCKS=1: a conditional branch does not end its block; the block goes
   on with the instruction after it (the taken side leaves out of line). */
static int superblocks(void) {
    return hv_knob[HV_K_SUPERBLOCKS];
}

/* The block may go on past a conditional branch at pc: the next instruction is
   in the same page and the block is not long already. */
static int go_on(Emit *e, uint64_t pc) {
    return ((pc + 4) & ~((1ull << HV_TLB_PAGE_BITS) - 1)) == e->page && e->cur_i + 1 < 48;
}

/* Calls and returns the way the host's CPU can predict them. It keeps a stack of return
   addresses of its own, filled by its BL and used by its RET, and those are right nearly
   always, even in code run for the first time. A return reached through a register-indirect
   branch gets none of that, and a mispredicted branch costs some twenty instructions' time.
   So a guest call is a host BL, whose return address (H: the code for what follows the call)
   goes in a table by the guest's return address; a guest return that finds its own address
   there is a host RET to H. Otherwise the indirect-branch cache, as ever.

   A table and not a stack, so calls and returns don't wait for each other: a stack's top has
   to go through memory from each to the next. One table per block-flags value, so what H
   assumes about the CPU's state still holds; tags are VA ^ ret_salt, which changes whenever
   what is in the table may have gone out of date (see ret_new in mmu.c). Host x6, x7 and x15
   are free at a call and a return, and x30 is about to be set.

       bl   L
    H: (exit to the block after the call)
    L: add  x7, x28, #entry, lsl #12
       str  x30, [x7, #entry & 0xfff + 8]
       ldr  x30, =return address
       ldr  x6, [x28, #salt]
       eor  x6, x6, x30
       str  x6, [x7, #entry & 0xfff]                                    */
static int use_ras(const Emit *e) {
    return !hv_knob[HV_K_NO_RAS] && !e->no_ijc; /* HV_NO_RAS: every return through the indirect-branch cache */
}

static void put_call(Emit *e, uint64_t ret) {
    uint32_t off = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES + (((uint32_t)ret >> 2) & ((1u << HV_RET_BITS) - 1)) * 16;
    uint32_t to_l = e->n;
    put(e, 0x94000000u); /* bl L */
    put_branch_exit(e, ret, 1);
    patch_branch(&e->w[to_l], (int64_t)e->n - to_l);
    put(e, 0x91400000u | (off >> 12) << 10 | 28 << 5 | 7);                /* add x7, x28, #off, lsl #12 */
    put(e, STR_X(30, 7, (off & 0xfff) + 8));
    put_lit(e, 30, ret);
    put(e, LDR_X(6, 28, HV_CPU_RET_SALT + 8 * (e->flags & HV_BLOCK_EL1)));
    put(e, 0xca000000u | 30 << 16 | 6 << 5 | 6);                          /* eor x6, x6, x30 */
    put(e, STR_X(6, 7, off & 0xfff));
}

/* The other half: a return. A miss goes through the indirect-branch cache. */
static void put_return(Emit *e) {
    uint32_t tab = HV_CPU_RET_TAB + (e->flags & (HV_IJC_TABLES - 1)) * HV_RET_TAB_BYTES;
    put(e, UBFM_X(7, 30, 2, 2 + HV_RET_BITS - 1));                        /* ubfx x7, x30, #2, #bits */
    put(e, ADD_LSL(7, 28, 7, 4));
    put(e, 0x91400000u | (tab >> 12) << 10 | 7 << 5 | 7);                 /* add x7, x7, #tab, lsl #12 */
    put(e, 0xa9400000u | 6 << 10 | 7 << 5 | 15);                          /* ldp x15, x6, [x7] */
    put(e, LDR_X(7, 28, HV_CPU_RET_SALT + 8 * (e->flags & HV_BLOCK_EL1)));
    put(e, 0xca000000u | 30 << 16 | 7 << 5 | 7);                          /* eor x7, x7, x30 */
    put(e, 0xca000000u | 7 << 16 | 15 << 5 | 15);                         /* eor x15, x15, x7 */
    uint32_t to_miss = e->n;
    put(e, CBNZ_X(15));
    put(e, 0xd65f0000u | 6 << 5);                                         /* ret x6 */
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    uint32_t ic0 = e->n;
    link_here(e, to_miss, p0);
    put(e, MOV_X(15, 30));
    if (e->no_ijc) {
        put_ijc_jump(e, 1);
    } else {
        int shared_ijc = !(e->flags & HV_BLOCK_EL1) && hv_knob[HV_K_SHAREDIJC];
        put_small(e, 7, (uint32_t)(e->flags & 0x7fffu) | (shared_ijc ? 1u << 15 : 0));
        put_tramp(e, B_OP, TRAMP_RET);
    }
    if (!p0) {
        if (!e->flat && e->m->stats_interval) e->m->stats.icold_words[2] += e->n - ic0;
        cold_off(e);
    }
}

/* HV_HOIST_CHECK: a conditional branch back (a loop's) tests exit_req before it, in the hot part, where the test is
   one load and a branch not taken; its exit then needs none, so chaining takes the guest's branch straight to the
   target block, one taken branch an iteration (as forward ones are) where the exit's own test made it two. Asked to
   leave: the branch's condition again, and out to the dispatcher at whichever PC it picks. bare: the branch
   instruction with no offset, x15 free. */
static int hoist_check(Emit *e, uint64_t target, uint64_t pc) {
    return hv_knob[HV_K_HOIST] && target <= pc && !check_exits_always() && !e->no_ijc;
}

static void put_exit_to(Emit *e, uint64_t va) { /* to the dispatcher at va, guest x0/x1 kept */
    put_exit(e, va);
}

static void put_hoisted_check(Emit *e, uint32_t bare, uint64_t target, uint64_t pc) {
    put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 15); /* ldr w15, [x28, #exit_req] */
    uint32_t to_req = e->n;
    put(e, 0x35000000u | 15);                                         /* cbnz w15, asked (below) */
    int p0 = e->in_cold;
    if (!p0) cold_on(e);
    uint32_t ic0 = e->n;
    link_here(e, to_req, p0);
    int64_t diff = (int64_t)target - (int64_t)(pc + 4);
    uint32_t inv = 0;
    if ((bare & 0xff000000u) == 0x54000000u) inv = bare ^ 1u;
    else if ((bare & 0x7c000000u) == 0x34000000u) inv = bare ^ (1u << 24);
    if (diff == 0) {
        put_exit_to(e, pc + 4);
    } else if (inv && diff >= -4095 && diff <= 4095) {
        put_lit(e, 15, pc + 4);
        put(e, inv | (2u << 5)); /* skip delta adjust when branch not taken */
        uint32_t ad = diff >= 0 ? (uint32_t)diff : (uint32_t)(-diff);
        put(e, (diff >= 0 ? 0x91000000u : 0xd1000000u) | (ad << 10) | (15u << 5) | 15u);
        put_tramp(e, B_OP, TRAMP_EXIT15);
    } else {
        uint32_t to_taken = e->n;
        put(e, bare);                                                     /* the guest's condition: taken? */
        put_exit_to(e, pc + 4);
        patch_branch(&e->w[to_taken], (int64_t)e->n - to_taken);
        put_exit_to(e, target);
    }
    if (!p0) {
        if (!e->flat && e->m->stats_interval) e->m->stats.icold_words[3] += e->n - ic0;
        cold_off(e);
    }
}

/* Ends the block (returns 1), or 0 for a conditional branch the block goes on past. */
static int translate_branch(Emit *e, uint32_t insn, uint64_t pc) {
    if ((insn & 0x7c000000) == 0x14000000) { /* B, BL */
        uint64_t target = pc + (sext(insn & 0x3ffffff, 26) << 2);
        if (insn >> 31) {
            if (use_ras(e)) put_call(e, pc + 4);
            else put_const_to(e, 30, pc + 4);
        }
        put_branch_exit(e, target, 1);
        return 1;
    }
    if ((insn & 0xff000000) == 0x54000000) { /* B.cond, BC.cond */
        uint64_t target = pc + (sext((insn >> 5) & 0x7ffff, 19) << 2);
        uint32_t cond = insn & 0xf;
        if (cond >= 14) {
            put_branch_exit(e, target, 1);
            return 1;
        }
        int hoist = hoist_check(e, target, pc);
        if (hoist) put_hoisted_check(e, 0x54000000u | cond, target, pc);
        put(e, 0x54000000u | cond);
        put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
        if (superblocks() && go_on(e, pc)) return 0;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    /* CBZ/CBNZ (imm19) and TBZ/TBNZ (imm14) */
    int tb = (insn & 0x7e000000) == 0x36000000;
    uint64_t target = pc + (tb ? sext((insn >> 5) & 0x3fff, 14) << 2 : sext((insn >> 5) & 0x7ffff, 19) << 2);
    uint32_t bare = tb ? insn & ~(0x3fffu << 5) : insn & ~(0x7ffffu << 5);
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        int hoist = hoist_check(e, target, pc);
        if (hoist) put_hoisted_check(e, bare, target, pc);
        put(e, bare);
        put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .plain = (uint8_t)(hoist ? 2 : 1)});
        if (superblocks() && go_on(e, pc)) return 0;
        put_branch_exit(e, pc + 4, 1);
        return 1;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, slot_of(rt)));
    put(e, (bare & ~0x1fu) | s);
    put_ool(e, (Ool){.kind = OOL_EXIT, .pc = target, .nrestore = 1, .restore = {s}, .plain = 1});
    unspill(e, &s, 1);
    if (superblocks() && go_on(e, pc)) return 0;
    put_branch_exit(e, pc + 4, 1);
    return 1;
}

/* BR, BLR, RET and their PAC forms. Ends the block. The target is looked up
   inline in the indirect-branch cache for this block's flags: a hit jumps
   straight to the target block's first entry (which reloads guest x1 and x0);
   a miss leaves for the dispatcher, which fills the cache. Tags are VA ^ salt,
   and the salt changes whenever mappings or code change. */
static void translate_branch_reg(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t opc = (insn >> 21) & 3;
    int rn = (insn >> 5) & 0x1f;
    if (opc == 2 && ((insn >> 11) & 0x1f) == 1) rn = 30; /* RETAA, RETAB: the Rn field is all ones, the target is x30 */
    if (opc == 2 && rn == 30 && use_ras(e)) { /* RET, the usual way out of a function */
        put_return(e);
        return;
    }
    if (is_stolen(rn)) put(e, LDR_X(15, 28, slot_of(rn)));
    else put(e, MOV_X(15, rn));                             /* 31 is XZR here */
    if (opc == 1) {                                         /* BLR: after reading Rn */
        if (use_ras(e)) put_call(e, pc + 4);
        else put_lit(e, 30, pc + 4);
    }
    put_ijc_jump(e, 1);
}

/* ---- Runtime inline fast paths ------------------------------------------------
   objc_msgSend and the ObjC/Swift reference-count functions are tiny, extremely hot,
   and already contain their own concurrency protocols.  A C helper would cost more
   than the function itself, so the translator recognizes their exact entry
   signatures and emits these native prefixes at the entry block.  Every check or
   CAS failure branches to the ordinary translation that follows the prefix, with
   all guest registers except the three host scratch registers (x6/x7/x15, whose
   guest values live in HvCpu) untouched.  No guest state is changed before the
   final CAS succeeds.

   objc_msgSend deliberately uses the guest class's own method cache instead of a
   side cache: the ObjC runtime flushes that cache when methods are added or
   swizzled, so a stale IMP cannot be kept here.  Its inline probe follows the
   guest runtime's full bucket walk; a miss runs the real objc_msgSend.
   Retain/release take only the non-tagged, non-side-table, default-RR path,
   and release bails when its decrement could reach zero (so deallocation
   stays in the runtime). */

typedef struct {
    uint32_t at[64];
    uint8_t why[64];
    int n;
} InlineBails;

static void inl_bail_b_w(Emit *e, InlineBails *b, uint8_t why) {
    if (b->n < (int)(sizeof b->at / sizeof b->at[0])) {
        b->why[b->n] = why;
        b->at[b->n++] = e->n;
    } else e->overflow = 1;
    put(e, B_OP);
}

static void inl_bail_b(Emit *e, InlineBails *b) {
    inl_bail_b_w(e, b, 0);
}

/* Branch to the fallback when reg is zero / non-zero.  The target is patched
   when the prefix ends, so each check is one CBZ/CBNZ in the hot part. */
static void inl_bail_if_zero_w(Emit *e, InlineBails *b, int reg, uint8_t why) {
    if (b->n < (int)(sizeof b->at / sizeof b->at[0])) {
        b->why[b->n] = why;
        b->at[b->n++] = e->n;
    } else e->overflow = 1;
    put(e, CBZ_X(reg));
}

static void inl_bail_if_nonzero_w(Emit *e, InlineBails *b, int reg, uint8_t why) {
    if (b->n < (int)(sizeof b->at / sizeof b->at[0])) {
        b->why[b->n] = why;
        b->at[b->n++] = e->n;
    } else e->overflow = 1;
    put(e, CBNZ_X(reg));
}

static void inl_bail_if_nonzero(Emit *e, InlineBails *b, int reg) {
    inl_bail_if_nonzero_w(e, b, reg, 0);
}

static void inl_patch_bails(Emit *e, InlineBails *b, uint32_t target) {
    for (int i = 0; i < b->n; i++) patch_branch(&e->w[b->at[i]], (int64_t)target - b->at[i]);
}

static void inl_lsl_imm(Emit *e, int d, int n, unsigned sh) {
    if (!sh) put(e, MOV_X(d, n));
    else put(e, UBFM_X(d, n, (64u - sh) & 63u, 63u - sh));
}
static void inl_lsr_imm(Emit *e, int d, int n, unsigned sh) {
    put(e, UBFM_X(d, n, sh, 63u));
}
static void inl_add_imm(Emit *e, int d, int n, unsigned imm) {
    put(e, 0x91000000u | (imm & 0xfffu) << 10 | (uint32_t)n << 5 | (uint32_t)d);
}
static void inl_sub_imm(Emit *e, int d, int n, unsigned imm) {
    put(e, 0xd1000000u | (imm & 0xfffu) << 10 | (uint32_t)n << 5 | (uint32_t)d);
}

static void inl_inc_counter(Emit *e, unsigned base, int slot) {
    if (!e->m->hle_rt_stats) return;
    if (slot < 0 || slot >= 5) return;
    uint32_t off = base + (uint32_t)slot * 8u;
    put(e, LDR_X(6, 28, off));
    inl_add_imm(e, 7, 6, 1);
    put(e, STR_X(7, 28, off));
}

/* x0 <= 0 is an immediate no-op return for ObjC retain/release (nil and tagged
   pointers) and for Swift retain/release (small values / nil).  Guest code
   branches to a bare `ret` for these, so do the same and count it as a hit.
   Leaves the hot path at the join with x0 unchanged. */
static void inl_return_if_nonpositive(Emit *e) {
    put(e, 0xf100001fu); /* cmp x0, #0 */
    uint32_t skip = e->n;
    put(e, 0x5400000cu); /* b.gt <continue> */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    patch_branch(&e->w[skip], (int64_t)e->n - skip);
}

/* Host address of an up-to-16-byte EL0 access at va_reg; bails if the small TLB
   check fails (same tag/offset rule as translate_mem).  Uses x6/x7/x15: x6 may
   hold the address (it is read, not written); the result is in x15. */
static void inl_guest_addr_w(Emit *e, InlineBails *b, int va_reg, int write, unsigned bytes, uint8_t why) {
    put_l1_slot(e, 7, va_reg, 0, write);
    put(e, LDP_X(7, 15, 7, 0));
    put(e, SUB_X(7, va_reg, 7));
    put_add_imm(e, 7, 7, (int64_t)bytes - 1 - HV_TLB_ADJ); /* exact end, even in a page's last bytes */
    put(e, UBFM_X(7, 7, HV_TLB_PAGE_BITS, 63));
    inl_bail_if_nonzero_w(e, b, 7, why);
    put(e, ADD_LSL(15, va_reg, 15, 0));
}

static void inl_guest_addr(Emit *e, InlineBails *b, int va_reg, int write, unsigned bytes) {
    inl_guest_addr_w(e, b, va_reg, write, bytes, 0);
}

/* Signed positive, non-tagged object pointer in x0. */
static void inl_check_obj_w(Emit *e, InlineBails *b, uint8_t why_nil, uint8_t why_tagged) {
    inl_bail_if_zero_w(e, b, 0, why_nil);
    put(e, UBFM_X(6, 0, 63, 63));
    inl_bail_if_nonzero_w(e, b, 6, why_tagged);
}

/* Swift native HeapObject: positive, canonical 47-bit, spare bits clear, and at
   least one 4 KB guard page away from zero.  Anything else goes back to the
   runtime's own validity checks. */
static void inl_check_swift_obj(Emit *e, InlineBails *b) {
    inl_check_obj_w(e, b, 2, 2);
    put(e, UBFM_X(6, 0, 0, 2));
    inl_bail_if_nonzero_w(e, b, 6, 2);
    put(e, UBFM_X(6, 0, 47, 63));
    inl_bail_if_nonzero_w(e, b, 6, 2);
    inl_lsr_imm(e, 6, 0, 12);
    inl_bail_if_zero_w(e, b, 6, 2);
}

/* The ObjC class's class_data_bits at +0x20 must have FAST_HAS_DEFAULT_RR (bit 2):
   classes overriding retain/release must stay on the message-send path.  Raw isa
   is in x15 on entry and may be clobbered. */
static void inl_objc_default_rr(Emit *e, InlineBails *b) {
    put(e, UBFM_X(6, 15, 3, 46)); /* isa.shiftcls: bits 3..46 */
    inl_lsl_imm(e, 6, 6, 3);
    inl_bail_if_zero_w(e, b, 6, 1); /* raw_isa / zero shiftcls */
    inl_add_imm(e, 6, 6, 0x20);
    inl_guest_addr_w(e, b, 6, 0, 8, 5); /* tlb_cls */
    put(e, LDR_X(15, 15, 0));
    put(e, UBFM_X(6, 15, 2, 2));
    inl_bail_if_zero_w(e, b, 6, 6); /* no_default_rr */
}

static uint32_t inl_cbz(Emit *e, int rt);

/* Check learned dyld shared-cache raw_isa classes whose retain(0)/release(1)
   IMP was verified to be bare RET (0xd65f03c0).  Entered only when nonpointer==0
   with raw_isa in x15; preserves x0 and x30 on hit. */
static void inl_objc_raw_noop_check(Emit *e, InlineBails *b, int is_rel) {
    _Static_assert(offsetof(HvStats, rt_noop_cls) + sizeof(((HvStats *)0)->rt_noop_cls) <= 32760u, "rt_noop_cls offset");
    inl_bail_if_zero_w(e, b, 15, 1); /* null isa never matches an empty slot */
    put(e, LDR_X(6, 28, HV_CPU_STATS_PTR));
    put_add_imm(e, 6, 6, (int64_t)(offsetof(HvStats, rt_noop_cls) + (uint32_t)is_rel * 8u * 8u));
    uint32_t hit[8];
    for (int k = 0; k < 8; k++) {
        put(e, LDR_X(7, 6, (uint32_t)k * 8u));
        put(e, SUB_X(7, 15, 7));
        hit[k] = inl_cbz(e, 7);
    }
    inl_bail_b_w(e, b, 1); /* raw_isa */
    uint32_t hit_at = e->n;
    for (int k = 0; k < 8; k++) patch_branch(&e->w[hit[k]], (int64_t)hit_at - hit[k]);
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
}

/* objc_retain: increment the inline extra_rc field in the object's isa word with a
   relaxed CAS.  Only nonpointer isas, extra_rc 1..254, no sidetable, and classes
   with the default RR implementation qualify.  Check write permission only right
   before the CAS so read-only constant objects bail on their real reason instead
   of risking a write fault on a read-only page.
   rt_bail_why[1]: 0 tlb_obj, 1 raw_isa, 2 sidetable, 3 rc_low, 4 rc_overflow, 5 tlb_cls, 6 no_default_rr, 7 cas_fail. */
static void inl_objc_retain(Emit *e, InlineBails *b) {
    inl_return_if_nonpositive(e);
    inl_guest_addr_w(e, b, 0, 0, 8, 0);
    put(e, LDR_X(15, 15, 0));
    put(e, STR_X(15, 28, HV_CPU_SPILL(1))); /* raw isa */
    put(e, UBFM_X(6, 15, 0, 0));
    uint32_t raw_br = inl_cbz(e, 6); /* nonpointer == 0: check learned no-op raw_isa classes */
    put(e, UBFM_X(6, 15, 55, 55));
    inl_bail_if_nonzero_w(e, b, 6, 2); /* has_sidetable_rc: slow path */
    put(e, UBFM_X(6, 15, 56, 63));
    inl_bail_if_zero_w(e, b, 6, 3); /* extra_rc == 0 */
    inl_add_imm(e, 7, 6, 1);
    put(e, UBFM_X(7, 7, 8, 8));
    inl_bail_if_nonzero_w(e, b, 7, 4); /* extra_rc == 0xff: overflow */
    inl_objc_default_rr(e, b);
    inl_guest_addr_w(e, b, 0, 1, 8, 0); /* verify writable host mapping before CAS */
    put(e, LDR_X(6, 28, HV_CPU_SPILL(1)));
    put_mov_imm(e, 7, 1ull << 56, 1);
    put(e, ADD_LSL(7, 6, 7, 0));
    put(e, 0xc8a0fc00u | (6u << 16) | (15u << 5) | 7u); /* cas x6, x7, [x15] */
    put(e, LDR_X(7, 28, HV_CPU_SPILL(1)));
    put(e, SUB_X(7, 6, 7));
    inl_bail_if_nonzero_w(e, b, 7, 7); /* cas_fail */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    patch_branch(&e->w[raw_br], (int64_t)e->n - raw_br);
    inl_objc_raw_noop_check(e, b, 0);
}

/* objc_release: decrement extra_rc with a release CAS, but only when the result
   stays at least 1, so the last reference and side-table/dealloc cases always go
   through the guest runtime.  Read via the read TLB first so constant objects on
   read-only pages bail on raw_isa/sidetable/rc<2/no_drr rather than failing an
   eager write-TLB check.
   rt_bail_why[2]: 0 tlb_obj, 1 raw_isa, 2 sidetable, 3 rc_low, 4 -, 5 tlb_cls, 6 no_default_rr, 7 cas_fail. */
static void inl_objc_release(Emit *e, InlineBails *b) {
    inl_return_if_nonpositive(e);
    inl_guest_addr_w(e, b, 0, 0, 8, 0);
    put(e, LDR_X(15, 15, 0));
    put(e, STR_X(15, 28, HV_CPU_SPILL(1)));
    put(e, UBFM_X(6, 15, 0, 0));
    uint32_t raw_br = inl_cbz(e, 6); /* nonpointer == 0: check learned no-op raw_isa classes */
    put(e, UBFM_X(6, 15, 55, 55));
    inl_bail_if_nonzero_w(e, b, 6, 2);
    put(e, UBFM_X(6, 15, 56, 63));
    inl_sub_imm(e, 7, 6, 2);
    put(e, UBFM_X(7, 7, 63, 63));
    inl_bail_if_nonzero_w(e, b, 7, 3); /* extra_rc < 2: leave the last reference to runtime */
    inl_objc_default_rr(e, b);
    inl_guest_addr_w(e, b, 0, 1, 8, 0); /* verify writable host mapping before CASAL */
    put(e, LDR_X(6, 28, HV_CPU_SPILL(1)));
    put_mov_imm(e, 7, 1ull << 56, 1);
    put(e, SUB_X(7, 6, 7));
    put(e, 0xc8e0fc00u | (6u << 16) | (15u << 5) | 7u); /* casal x6, x7, [x15] */
    put(e, LDR_X(7, 28, HV_CPU_SPILL(1)));
    put(e, SUB_X(7, 6, 7));
    inl_bail_if_nonzero_w(e, b, 7, 7); /* cas_fail */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    patch_branch(&e->w[raw_br], (int64_t)e->n - raw_br);
    inl_objc_raw_noop_check(e, b, 1);
}

/* Swift's retain/release entry starts with ADRP+LDRB of the instrumentation
   swizzling flag.  Read that byte from the guest and bail while it is set; this
   also means a different runtime layout simply does not install the prefix. */
static int inl_swift_global_zero(Emit *e, InlineBails *b, const uint32_t *code, uint64_t pc) {
    uint32_t a = code[0], c = code[1];
    if ((a & 0x9f000000u) != 0x90000000u || (c & 0xffc00000u) != 0x39400000u) return 0;
    int rd = a & 31;
    if (((c >> 5) & 31) != rd) return 0;
    uint32_t immlo = (a >> 29) & 3u, immhi = (a >> 5) & 0x7ffffu;
    int64_t imm = sext(((uint64_t)immhi << 2) | immlo, 21);
    uint64_t addr = (pc & ~0xfffull) + ((uint64_t)imm << 12) + ((c >> 10) & 0xfffu);
    if (!put_mov_imm(e, 6, addr, 4)) return 0;
    inl_guest_addr_w(e, b, 6, 0, 1, 1); /* tlb_swizzle */
    put(e, 0x39400000u | (15u << 5) | 6u); /* ldrb w6, [x15] */
    inl_bail_if_nonzero_w(e, b, 6, 0); /* swizzle */
    return 1;
}

/* swift_retain: relaxed increment of the 33-bit strong extra refcount at +8.
   UseSlowRC (bit 63) or an overflow into it, and any uncommon pointer/tag bits,
   fall back to libswiftCore.
   rt_bail_why[3/4]: 0 swizzle, 1 tlb_swizzle, 2 bad_ptr, 3 tlb_rc, 4 slow_rc, 5 rc_limit, 6 cas_fail. */
static int inl_swift_retain(Emit *e, InlineBails *b, const uint32_t *code, uint64_t pc) {
    if (!inl_swift_global_zero(e, b, code, pc)) return 0;
    inl_return_if_nonpositive(e);
    inl_check_swift_obj(e, b);
    inl_add_imm(e, 6, 0, 8);
    inl_guest_addr_w(e, b, 6, 1, 8, 3); /* tlb_rc */
    put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(6, 15, 0));
    put(e, STR_X(6, 28, HV_CPU_SPILL(1)));
    put(e, UBFM_X(7, 6, 63, 63));
    inl_bail_if_nonzero_w(e, b, 7, 4); /* slow_rc */
    put_mov_imm(e, 7, 1ull << 33, 1);
    put(e, ADD_LSL(7, 6, 7, 0));
    put(e, UBFM_X(15, 7, 63, 63));
    inl_bail_if_nonzero_w(e, b, 15, 5); /* rc_limit */
    put(e, STR_X(6, 28, HV_CPU_SPILL(2)));
    put(e, LDR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, 0xc8a0fc00u | (6u << 16) | (15u << 5) | 7u); /* cas x6, x7, [x15] */
    put(e, LDR_X(7, 28, HV_CPU_SPILL(2)));
    put(e, SUB_X(7, 6, 7));
    inl_bail_if_nonzero_w(e, b, 7, 6); /* cas_fail */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    return 1;
}

static int inl_swift_release(Emit *e, InlineBails *b, const uint32_t *code, uint64_t pc) {
    if (!inl_swift_global_zero(e, b, code, pc)) return 0;
    inl_return_if_nonpositive(e);
    inl_check_swift_obj(e, b);
    inl_add_imm(e, 6, 0, 8);
    inl_guest_addr_w(e, b, 6, 1, 8, 3); /* tlb_rc */
    put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(6, 15, 0));
    put(e, STR_X(6, 28, HV_CPU_SPILL(1)));
    put(e, UBFM_X(7, 6, 63, 63));
    inl_bail_if_nonzero_w(e, b, 7, 4); /* slow_rc */
    put_mov_imm(e, 7, 1ull << 33, 1);
    put(e, SUB_X(7, 6, 7));
    put(e, UBFM_X(15, 7, 63, 63));
    inl_bail_if_nonzero_w(e, b, 15, 5); /* rc_limit */
    put(e, STR_X(6, 28, HV_CPU_SPILL(2)));
    put(e, LDR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, 0xc8e0fc00u | (6u << 16) | (15u << 5) | 7u); /* casal x6, x7, [x15] */
    put(e, LDR_X(7, 28, HV_CPU_SPILL(2)));
    put(e, SUB_X(7, 6, 7));
    inl_bail_if_nonzero_w(e, b, 7, 6); /* cas_fail */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    return 1;
}

/* Branch placeholders/results for the inline method-cache probe loops. */
static uint32_t inl_bcond(Emit *e, unsigned cond) {
    uint32_t at = e->n;
    put(e, 0x54000000u | (cond & 0xfu));
    return at;
}

static uint32_t inl_cbz(Emit *e, int rt) {
    uint32_t at = e->n;
    put(e, CBZ_X(rt));
    return at;
}

/* Flags from xn - xm (SUBS XZR, xn, xm). */
static void inl_cmp_sub(Emit *e, int n, int m) {
    put(e, 0xeb00001fu | ((uint32_t)m << 16) | ((uint32_t)n << 5));
}

/* objc_msgSend method-cache lookup specialization.  Cache format (arm64e,
   CACHE_MASK_STORAGE_HIGH_16): class->cache at +0x10 holds buckets in the low
   48 bits and mask in the high 16; bucket is {IMP, SEL}, 16 bytes.  The guest
   runtime owns and invalidates this cache.

   The probe order matches the guest runtime: start at the hashed bucket, walk
   towards lower addresses, wrap to the last bucket, and walk towards the first
   bucket.  Encountering an empty SEL or finishing the walk without a match
   bails to the ordinary translation (which reaches __objc_msgSend_uncached).
   Only the guest cache is read, never a side cache, so runtime invalidation is
   preserved.  Two bucket-hash layouts are known: macOS 27.4 hashes
   sel ^ (sel >> 7), while macOS 15.6.1 (24G90) uses the low selector bits
   masked directly.  The 64-byte entry signature already selected the build;
   verify the sequence here too so a future third layout simply does not
   install the inline prefix. */
/* Decode the tagged-pointer class lookup sequence reached from objc_msgSend's
   leading `cmp x0, #0; b.le <LNilOrTagged>`.  Returns:
     0: unrecognized (leave tagged pointers on the bail path)
     1: unified table indexed by `(x0 & 7) == 7 ? asr(x0, 55) : (x0 & 7)` (macOS 27.4 layout)
     2: basic table indexed by `x0 & 7` for `slot < 7` (ext slot 7 bails)
   When returning 1 or 2, *sym_va is either the GOT/pointer slot holding the
   table base (*is_ptr == 1) or the table base itself (*is_ptr == 0). */
static int match_msgsend_tagged(const uint32_t *code, uint32_t avail, uint64_t va,
                                uint64_t *sym_va, int *is_ptr, int *logged) {
    if (avail < 16 || code[0] != 0xf100001fu || (code[1] & 0xff00001fu) != 0x5400000du)
        return 0;
    int64_t t = 1 + sext((code[1] >> 5) & 0x7ffffu, 19);
    if (t < 2 || (uint64_t)t + 9 > avail || (code[t] & 0xff00001fu) != 0x54000000u)
        return 0;
    const uint32_t *p = code + t + 1;
    /* Pattern 1: and xA,x0,#7; asr xB,x0,#55; cmp xA,#7; csel xC,xB,xA,eq; adrp xT; (ldr|add) xT; add xT,xT,xC,lsl#3; ldr xD,[xT] */
    if ((p[0] & 0xfffffc00u) == 0x92400800u && ((p[0] >> 5) & 31) == 0 &&
        (p[1] & 0xfffffc00u) == 0x9377fc00u && ((p[1] >> 5) & 31) == 0) {
        uint32_t rA = p[0] & 31, rB = p[1] & 31;
        if (p[2] == (0xf1001c1fu | (rA << 5)) && (p[3] & 0xffffffe0u) == (0x9a800000u | (rA << 16) | (rB << 5))) {
            uint32_t rC = p[3] & 31;
            if ((p[4] & 0x9f000000u) == 0x90000000u) {
                uint32_t rT = p[4] & 31;
                uint64_t pc_adrp = va + 4ull * (uint64_t)(t + 5);
                uint64_t page_va = (pc_adrp & ~0xfffull) +
                                   ((uint64_t)sext((((uint64_t)(p[4] >> 5) & 0x7ffffu) << 2) | ((p[4] >> 29) & 3u), 21) << 12);
                int ptr = -1;
                uint64_t addr = 0;
                if ((p[5] & 0xffc003ffu) == (0xf9400000u | (rT << 5) | rT))
                    ptr = 1, addr = page_va + (((p[5] >> 10) & 0xfffu) << 3);
                else if ((p[5] & 0xffc003ffu) == (0x91000000u | (rT << 5) | rT))
                    ptr = 0, addr = page_va + ((p[5] >> 10) & 0xfffu);
                if (ptr >= 0 && p[6] == (0x8b000c00u | (rC << 16) | (rT << 5) | rT) &&
                    (p[7] & 0xffffffe0u) == (0xf9400000u | (rT << 5))) {
                    *sym_va = addr;
                    *is_ptr = ptr;
                    return 1;
                }
            }
        }
    }
    /* Pattern 2: and xA,x0,#7; cmp xA,#7; b.eq <ext>; adrp xT; (ldr|add) xT; add xT,xT,xA,lsl#3; ldr xD,[xT] */
    if ((p[0] & 0xfffffc00u) == 0x92400800u && ((p[0] >> 5) & 31) == 0) {
        uint32_t rA = p[0] & 31;
        if (p[1] == (0xf1001c1fu | (rA << 5)) && (p[2] & 0xff00001fu) == 0x54000000u &&
            (p[3] & 0x9f000000u) == 0x90000000u) {
            uint32_t rT = p[3] & 31;
            uint64_t pc_adrp = va + 4ull * (uint64_t)(t + 4);
            uint64_t page_va = (pc_adrp & ~0xfffull) +
                               ((uint64_t)sext((((uint64_t)(p[3] >> 5) & 0x7ffffu) << 2) | ((p[3] >> 29) & 3u), 21) << 12);
            int ptr = -1;
            uint64_t addr = 0;
            if ((p[4] & 0xffc003ffu) == (0xf9400000u | (rT << 5) | rT))
                ptr = 1, addr = page_va + (((p[4] >> 10) & 0xfffu) << 3);
            else if ((p[4] & 0xffc003ffu) == (0x91000000u | (rT << 5) | rT))
                ptr = 0, addr = page_va + ((p[4] >> 10) & 0xfffu);
            if (ptr >= 0 && p[5] == (0x8b000c00u | (rA << 16) | (rT << 5) | rT) &&
                (p[6] & 0xffffffe0u) == (0xf9400000u | (rT << 5))) {
                *sym_va = addr;
                *is_ptr = ptr;
                return 2;
            }
        }
    }
    if (logged && !*logged) {
        *logged = 1;
        fprintf(stderr, "hengevm: msgSend tagged layout unmatched at va=%llx (t=%lld avail=%u):",
                (unsigned long long)va, (long long)t, avail);
        for (int k = 0; k < 12 && (uint64_t)t + k < avail; k++)
            fprintf(stderr, " %08x", code[t + k]);
        fprintf(stderr, "\n");
    }
    return 0;
}

/* rt_bail_why[0]: 0 nil, 1 tagged, 2 tlb, 3 isa, 4 bad_buckets, 5 empty_bucket, 6 full_walk, 7 bad_imp. */
static int inl_objc_msgsend(Emit *e, InlineBails *b, const uint32_t *code, uint32_t avail, uint64_t va) {
    int legacy_hash;
    if (code[8] == 0xf9400a0bu && code[11] == 0xca411c2cu && code[12] == 0x0a0b018cu)
        legacy_hash = 1;
    else if (code[8] == 0xf9400a0au && code[11] == 0x0a0b002cu)
        legacy_hash = 0;
    else
        return 0;
    static int tagged_logged;
    uint64_t tagged_sym_va = 0;
    int tagged_is_ptr = 0;
    int tagged_mode = match_msgsend_tagged(code, avail, va, &tagged_sym_va, &tagged_is_ptr,
                                           e->m->hle_rt_stats ? &tagged_logged : NULL);
    /* Messages to nil return zero in x0, x1 and d0..d3 (matching libobjc's LNil). */
    put(e, 0xf100001fu); /* cmp x0, #0 */
    uint32_t not_nil = inl_bcond(e, 1); /* B.NE */
    put(e, 0xd2800001u); /* mov x1, #0 */
    put(e, 0x2f00e400u); /* movi d0, #0 */
    put(e, 0x2f00e401u); /* movi d1, #0 */
    put(e, 0x2f00e402u); /* movi d2, #0 */
    put(e, 0x2f00e403u); /* movi d3, #0 */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_return(e);
    patch_branch(&e->w[not_nil], (int64_t)e->n - not_nil);
    uint32_t to_have_isa = 0;
    if (!tagged_mode) {
        put(e, UBFM_X(6, 0, 63, 63));
        inl_bail_if_nonzero_w(e, b, 6, 1); /* tagged */
    } else {
        put(e, UBFM_X(6, 0, 63, 63));
        uint32_t not_tagged = inl_cbz(e, 6);
        if (tagged_mode == 2) {
            put(e, 0x92400806u); /* and x6, x0, #7 */
            put(e, 0xf1001cdfu); /* cmp x6, #7 */
            uint32_t not_ext = inl_bcond(e, 1); /* B.NE */
            inl_bail_b_w(e, b, 1); /* extended tagged pointer: guest runtime */
            patch_branch(&e->w[not_ext], (int64_t)e->n - not_ext);
        }
        put_mov_imm(e, 6, tagged_sym_va, 4);
        if (tagged_is_ptr) {
            inl_guest_addr_w(e, b, 6, 0, 8, 2); /* tlb */
            put(e, LDR_X(15, 15, 0));
        } else {
            put(e, MOV_X(15, 6));
        }
        put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
        put(e, 0x92400806u); /* and x6, x0, #7 */
        if (tagged_mode == 1) {
            put(e, 0x9377fc07u); /* asr x7, x0, #55 */
            put(e, 0xf1001cdfu); /* cmp x6, #7 */
            put(e, 0x9a8600e6u); /* csel x6, x7, x6, eq */
        }
        put(e, LDR_X(15, 28, HV_CPU_SPILL(0)));
        put(e, ADD_LSL(6, 15, 6, 3));       /* &classes[idx] */
        inl_guest_addr_w(e, b, 6, 0, 8, 2); /* tlb */
        put(e, LDR_X(15, 15, 0));           /* signed Class ptr in x15 */
        to_have_isa = e->n;
        put(e, B_OP);
        patch_branch(&e->w[not_tagged], (int64_t)e->n - not_tagged);
    }
    inl_guest_addr_w(e, b, 0, 0, 8, 2);
    put(e, LDR_X(15, 15, 0)); /* isa (nonpointer or raw Class pointer; both mask to bits 3..46) */
    if (to_have_isa) patch_branch(&e->w[to_have_isa], (int64_t)e->n - to_have_isa);
    put(e, UBFM_X(6, 15, 3, 46));
    inl_lsl_imm(e, 6, 6, 3); /* class pointer */
    inl_bail_if_zero_w(e, b, 6, 3);
    inl_add_imm(e, 6, 6, 0x10); /* &class->cache */
    inl_guest_addr_w(e, b, 6, 0, 8, 2);
    put(e, LDR_X(15, 15, 0)); /* buckets | mask << 48 */
    put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
    inl_lsl_imm(e, 7, 15, 16);
    inl_lsr_imm(e, 7, 7, 16); /* buckets */
    inl_lsr_imm(e, 6, 15, 48); /* mask */
    inl_lsr_imm(e, 15, 7, 47);
    inl_bail_if_nonzero_w(e, b, 15, 4); /* canonical user pointer */
    put(e, UBFM_X(15, 7, 0, 3));
    inl_bail_if_nonzero_w(e, b, 15, 4); /* 16-byte aligned buckets */
    if (legacy_hash) {
        inl_lsr_imm(e, 15, 1, 7);
        put(e, 0xca000000u | (15u << 16) | (1u << 5) | 15u); /* eor x15, x1, x15 */
        put(e, 0x8a000000u | (6u << 16) | (15u << 5) | 15u); /* and x15, x15, x6 */
    } else {
        put(e, 0x0a000000u | (6u << 16) | (1u << 5) | 15u); /* and w15, w1, w6 */
    }
    put(e, STR_X(7, 28, HV_CPU_SPILL(1)));  /* buckets base */
    put(e, STR_X(6, 28, HV_CPU_SPILL(2)));  /* bucket mask */
    put(e, STR_X(15, 28, HV_CPU_SPILL(3))); /* first bucket index */
    put(e, ADD_LSL(6, 7, 15, 4));           /* initial bucket address */
    put(e, STR_X(6, 28, HV_CPU_SPILL(0)));  /* current bucket address */

    uint32_t hit_at[4];
    int nhit = 0;
    /* First phase: from the hashed bucket down to bucket 0. */
    uint32_t lin_start = e->n;
    put(e, LDR_X(6, 28, HV_CPU_SPILL(0)));
    inl_guest_addr_w(e, b, 6, 0, 16, 2);
    put(e, LDP_X(7, 6, 15, 0)); /* x7 = IMP, x6 = SEL */
    inl_bail_if_zero_w(e, b, 6, 5);   /* empty bucket: uncached (check before matching SEL == 0) */
    put(e, SUB_X(15, 6, 1));
    hit_at[nhit++] = inl_cbz(e, 15); /* SEL matched */
    put(e, LDR_X(15, 28, HV_CPU_SPILL(0)));
    inl_sub_imm(e, 15, 15, 16);
    put(e, STR_X(15, 28, HV_CPU_SPILL(0))); /* advance after loading */
    put(e, LDR_X(6, 28, HV_CPU_SPILL(1)));
    inl_cmp_sub(e, 15, 6); /* current >= buckets base? */
    uint32_t lin_back = inl_bcond(e, 2); /* HS */
    patch_branch(&e->w[lin_back], (int64_t)lin_start - lin_back);
    /* Wrap to the last bucket and remember the first bucket as the stop. */
    put(e, LDR_X(6, 28, HV_CPU_SPILL(1)));
    put(e, LDR_X(7, 28, HV_CPU_SPILL(2)));
    put(e, ADD_LSL(15, 6, 7, 4)); /* buckets + mask * 16 */
    put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(6, 28, HV_CPU_SPILL(1)));
    put(e, LDR_X(7, 28, HV_CPU_SPILL(3)));
    put(e, ADD_LSL(6, 6, 7, 4)); /* first bucket address */
    put(e, STR_X(6, 28, HV_CPU_SPILL(3)));

    /* Second phase: last bucket down to (but not including) the first. */
    uint32_t wrap_start = e->n;
    put(e, LDR_X(6, 28, HV_CPU_SPILL(0)));
    inl_guest_addr_w(e, b, 6, 0, 16, 2);
    put(e, LDP_X(7, 6, 15, 0));
    inl_bail_if_zero_w(e, b, 6, 5);
    put(e, SUB_X(15, 6, 1));
    hit_at[nhit++] = inl_cbz(e, 15);
    put(e, LDR_X(15, 28, HV_CPU_SPILL(0)));
    inl_sub_imm(e, 15, 15, 16);
    put(e, STR_X(15, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(6, 28, HV_CPU_SPILL(3)));
    inl_cmp_sub(e, 15, 6);
    uint32_t wrap_back = inl_bcond(e, 8); /* HI: still above first bucket */
    patch_branch(&e->w[wrap_back], (int64_t)wrap_start - wrap_back);
    inl_bail_b_w(e, b, 6); /* full cache walk: let the guest goto uncached */

    uint32_t hit_idx = e->n;
    for (int i = 0; i < nhit; i++)
        patch_branch(&e->w[hit_at[i]], (int64_t)hit_idx - hit_at[i]);
    put(e, UBFM_X(15, 7, 0, 46)); /* strip IMP signature/tag bits */
    inl_bail_if_zero_w(e, b, 15, 7);
    put(e, UBFM_X(6, 15, 0, 1));
    inl_bail_if_nonzero_w(e, b, 6, 7); /* 4-byte aligned IMP */
    inl_inc_counter(e, HV_CPU_RT_HITS, e->inline_slot);
    put_ijc_jump(e, 1);
    return 1;
}

/* object_getClass: nil returns nil; a tagged pointer goes back to the guest
   resolver; a positive object reads its isa and returns the class bits.  The
   guest implementation's first 64 bytes are identical on 27.4 and 24G90. */
static int inl_object_get_class(Emit *e, InlineBails *b, const uint32_t *code) {
    if (code[3] != 0xf27dcd10u || code[5] != 0xaa0003f1u || code[6] != 0xf2ed5c31u ||
        code[7] != 0xdac11a30u)
        return 0;
    put(e, 0xf100001fu); /* cmp x0, #0 */
    uint32_t to_zero = inl_bcond(e, 0); /* EQ: nil */
    put(e, UBFM_X(6, 0, 63, 63));
    inl_bail_if_nonzero(e, b, 6); /* tagged: guest resolver */
    inl_guest_addr(e, b, 0, 0, 8);
    put(e, LDR_X(15, 15, 0));
    put(e, UBFM_X(15, 15, 3, 46));
    inl_lsl_imm(e, 15, 15, 3);
    uint32_t to_zero2 = inl_cbz(e, 15);
    put(e, MOV_X(0, 15));
    put_return(e);
    uint32_t zero_idx = e->n;
    patch_branch(&e->w[to_zero], (int64_t)zero_idx - to_zero);
    patch_branch(&e->w[to_zero2], (int64_t)zero_idx - to_zero2);
    put(e, MOV_X(0, 31));
    put_return(e);
    return 1;
}

/* ---- Inline mem/string HLE fast paths ---------------------------------------
   Small, page-resident calls run natively in the entry block and return through
   the same return table as any translated function.  Every unsupported case
   (larger length, page crossing, TLB miss, big-endian EL0, or other unusual
   state) branches to the existing C HLE helper after restoring NZCV and any
   guest argument registers touched after the last bail check.  If the helper
   bails too, the original first instruction still runs through the usual HLE
   fallback.  Scratch registers are the translator's free x6/x7/x15 and the
   unprotected HvCpu spill slots; guest state is never changed before success. */

static void inl_save_nzcv(Emit *e) {
    put(e, 0xd53b4207u); /* mrs x7, nzcv */
    put(e, STR_X(7, 28, HV_CPU_SPILL(3)));
}

static void inl_restore_nzcv(Emit *e) {
    put(e, LDR_X(7, 28, HV_CPU_SPILL(3)));
    put(e, 0xd51b4207u); /* msr nzcv, x7 */
}

static void inl_cmp_imm(Emit *e, int reg, unsigned imm) {
    put(e, 0xf100001fu | (imm & 0xfffu) << 10 | (uint32_t)reg << 5); /* cmp xN, #imm */
}

static void inl_bail_cond(Emit *e, InlineBails *b, unsigned cond) {
    if (b->n < (int)(sizeof b->at / sizeof b->at[0])) b->at[b->n++] = e->n;
    else e->overflow = 1;
    put(e, 0x54000000u | (cond & 0xfu));
}

static void inl_jump_b(Emit *e, InlineBails *j) {
    if (j->n < (int)(sizeof j->at / sizeof j->at[0])) j->at[j->n++] = e->n;
    else e->overflow = 1;
    put(e, B_OP);
}

static void inl_jump_if_zero(Emit *e, InlineBails *j, int reg) {
    if (j->n < (int)(sizeof j->at / sizeof j->at[0])) j->at[j->n++] = e->n;
    else e->overflow = 1;
    put(e, CBZ_X(reg));
}

static uint32_t inl_cbnz(Emit *e, int rt) {
    uint32_t at = e->n;
    put(e, CBNZ_X(rt));
    return at;
}

static uint32_t inl_emit_b(Emit *e) {
    uint32_t at = e->n;
    put(e, B_OP);
    return at;
}

/* Count an inline hit in the same per-routine counter the C helper uses.
   HvCpu.stats_ptr is refreshed by hv_cpu_reset_index. */
static void inl_hle_hit_counter(Emit *e, uint8_t id) {
    if (!e->m->stats_interval) return;
    uint32_t off = (uint32_t)offsetof(HvStats, hle_hits_id) + (uint32_t)id * 8u;
    _Static_assert(offsetof(HvStats, hle_hits_id) + HV_HLE_COUNT * 8u <= 32760u, "HLE hit counter offset");
    put(e, LDR_X(6, 28, HV_CPU_STATS_PTR));
    put(e, LDR_X(7, 6, off));
    inl_add_imm(e, 7, 7, 1);
    put(e, STR_X(7, 6, off));
}

/* HLE memory routines assume little-endian EL0 data accesses.  A guest that
   enables E0E leaves this prefix for the C helper's own sctlr check. */
static void inl_hle_mem_guard(Emit *e, InlineBails *b) {
    put(e, LDR_X(6, 28, HV_CPU_SCTLR_EL1));
    inl_lsr_imm(e, 6, 6, 24);
    put(e, UBFM_X(6, 6, 0, 1));
    inl_bail_if_nonzero(e, b, 6);
}

/* Host address for the whole [va_reg, va_reg + len_reg) range when it lies in
   one EL0 page and its TLB entry is the 16-byte L1 kind used by ordinary
   translated accesses.  Uses x6/x7/x15; result in x15. */
static void inl_guest_range(Emit *e, InlineBails *b, int va_reg, int len_reg, int write) {
    put_l1_slot(e, 7, va_reg, 0, write);
    put(e, LDP_X(7, 15, 7, 0)); /* x7 = tag, x15 = addend */
    put(e, ADD_LSL(6, va_reg, len_reg, 0));
    inl_sub_imm(e, 6, 6, 1);
    put(e, SUB_X(6, 6, 7));
    inl_lsr_imm(e, 6, 6, HV_TLB_PAGE_BITS);
    inl_bail_if_nonzero(e, b, 6);
    put(e, ADD_LSL(15, va_reg, 15, 0));
}

/* Forward/backward small copy loop and tail.  x6 src, x7 dst, x2 count; x15
   and x0 are data temporaries (the caller saved guest x0). */
static void inl_copy_block(Emit *e, int bwd) {
    uint32_t loop = e->n;
    inl_cmp_imm(e, 2, 16);
    uint32_t to_tail = inl_bcond(e, 3); /* LO */
    if (bwd) {
        inl_sub_imm(e, 6, 6, 16);
        inl_sub_imm(e, 7, 7, 16);
    }
    put(e, LDP_X(15, 0, 6, 0));
    put(e, STP_X(15, 0, 7, 0));
    if (!bwd) {
        inl_add_imm(e, 6, 6, 16);
        inl_add_imm(e, 7, 7, 16);
    }
    inl_sub_imm(e, 2, 2, 16);
    uint32_t back = inl_emit_b(e);
    patch_branch(&e->w[back], (int64_t)loop - back);
    patch_branch(&e->w[to_tail], (int64_t)e->n - to_tail);

    inl_cmp_imm(e, 2, 8);
    uint32_t t4 = inl_bcond(e, 3);
    if (bwd) {
        inl_sub_imm(e, 6, 6, 8);
        inl_sub_imm(e, 7, 7, 8);
    }
    put(e, LDR_X(15, 6, 0));
    put(e, STR_X(15, 7, 0));
    if (!bwd) {
        inl_add_imm(e, 6, 6, 8);
        inl_add_imm(e, 7, 7, 8);
    }
    inl_sub_imm(e, 2, 2, 8);
    patch_branch(&e->w[t4], (int64_t)e->n - t4);

    inl_cmp_imm(e, 2, 4);
    uint32_t t2 = inl_bcond(e, 3);
    if (bwd) {
        inl_sub_imm(e, 6, 6, 4);
        inl_sub_imm(e, 7, 7, 4);
    }
    put(e, LDR_W(15, 6, 0));
    put(e, STR_W(15, 7, 0));
    if (!bwd) {
        inl_add_imm(e, 6, 6, 4);
        inl_add_imm(e, 7, 7, 4);
    }
    inl_sub_imm(e, 2, 2, 4);
    patch_branch(&e->w[t2], (int64_t)e->n - t2);

    inl_cmp_imm(e, 2, 2);
    uint32_t t1 = inl_bcond(e, 3);
    if (bwd) {
        inl_sub_imm(e, 6, 6, 2);
        inl_sub_imm(e, 7, 7, 2);
    }
    put(e, LDRH_X(15, 6, 0));
    put(e, STRH_X(15, 7, 0));
    if (!bwd) {
        inl_add_imm(e, 6, 6, 2);
        inl_add_imm(e, 7, 7, 2);
    }
    inl_sub_imm(e, 2, 2, 2);
    patch_branch(&e->w[t1], (int64_t)e->n - t1);

    uint32_t skip_byte = inl_cbz(e, 2);
    if (bwd) {
        inl_sub_imm(e, 6, 6, 1);
        inl_sub_imm(e, 7, 7, 1);
    }
    put(e, LDRB_X(15, 6, 0));
    put(e, STRB_X(15, 7, 0));
    patch_branch(&e->w[skip_byte], (int64_t)e->n - skip_byte);
}

static int emit_inline_memmove(Emit *e, uint8_t id) {
    enum { MAX_COPY = 256 }; /* <= HV_HLE_MIN_MAX_BYTES */
    InlineBails b;
    InlineBails ok;
    memset(&b, 0, sizeof b);
    memset(&ok, 0, sizeof ok);
    inl_save_nzcv(e);
    put(e, STR_X(2, 28, HV_CPU_SPILL(2))); /* guest x2 */
    inl_hle_mem_guard(e, &b);
    inl_jump_if_zero(e, &ok, 2); /* len == 0 */
    inl_cmp_imm(e, 2, MAX_COPY);
    inl_bail_cond(e, &b, 8); /* HI */
    inl_guest_range(e, &b, 0, 2, 1);
    put(e, STR_X(15, 28, HV_CPU_SPILL(0))); /* host dst */
    inl_guest_range(e, &b, 1, 2, 0);
    put(e, MOV_X(6, 15));                   /* host src */
    put(e, LDR_X(7, 28, HV_CPU_SPILL(0)));  /* host dst */
    put(e, STR_X(0, 28, HV_CPU_SPILL(1)));  /* guest dst for x0 */
    put(e, SUB_X(15, 7, 6));                /* host dst - src (handles aliased guest VA mappings) */
    inl_jump_if_zero(e, &ok, 15);
    inl_cmp_sub(e, 15, 2);
    uint32_t to_bwd = inl_bcond(e, 3); /* LO: dst - src < len, copy backward */
    inl_copy_block(e, 0);
    uint32_t to_done = inl_emit_b(e);
    patch_branch(&e->w[to_bwd], (int64_t)e->n - to_bwd);
    put(e, ADD_LSL(6, 6, 2, 0)); /* end pointers for backward copy */
    put(e, ADD_LSL(7, 7, 2, 0));
    inl_copy_block(e, 1);
    patch_branch(&e->w[to_done], (int64_t)e->n - to_done);
    put(e, LDR_X(0, 28, HV_CPU_SPILL(1)));

    uint32_t success_at = e->n;
    inl_patch_bails(e, &ok, success_at);
    put(e, LDR_X(2, 28, HV_CPU_SPILL(2)));
    inl_restore_nzcv(e);
    inl_hle_hit_counter(e, id);
    put_return(e);
    uint32_t fail_at = e->n;
    inl_restore_nzcv(e);
    inl_patch_bails(e, &b, fail_at);
    return 1;
}

static int emit_inline_fill(Emit *e, uint8_t id) {
    enum { MAX_FILL = 256 }; /* <= HV_HLE_MIN_MAX_BYTES */
    int bzero = id == HV_HLE_BZERO;
    int len_reg = bzero ? 1 : 2;
    InlineBails b;
    InlineBails ok;
    memset(&b, 0, sizeof b);
    memset(&ok, 0, sizeof ok);
    inl_save_nzcv(e);
    put(e, STR_X(2, 28, HV_CPU_SPILL(0))); /* guest x2, also the working count */
    inl_hle_mem_guard(e, &b);
    inl_jump_if_zero(e, &ok, len_reg);
    inl_cmp_imm(e, len_reg, MAX_FILL);
    inl_bail_cond(e, &b, 8); /* HI */
    inl_guest_range(e, &b, 0, len_reg, 1);
    put(e, MOV_X(7, 15)); /* host dst */
    if (bzero) {
        put(e, MOV_X(2, 1));  /* count */
        put(e, MOV_X(15, 31)); /* zero word */
    } else {
        put(e, UBFM_X(15, 1, 0, 7)); /* memset byte */
        inl_lsl_imm(e, 6, 15, 8);
        put(e, ORR_X(15, 15, 6));
        inl_lsl_imm(e, 6, 15, 16);
        put(e, ORR_X(15, 15, 6));
        inl_lsl_imm(e, 6, 15, 32);
        put(e, ORR_X(15, 15, 6));
    }
    uint32_t loop = e->n;
    inl_cmp_imm(e, 2, 16);
    uint32_t to_tail = inl_bcond(e, 3);
    put(e, STP_X(15, 15, 7, 0));
    inl_add_imm(e, 7, 7, 16);
    inl_sub_imm(e, 2, 2, 16);
    uint32_t back = inl_emit_b(e);
    patch_branch(&e->w[back], (int64_t)loop - back);
    patch_branch(&e->w[to_tail], (int64_t)e->n - to_tail);
    inl_cmp_imm(e, 2, 8);
    uint32_t t4 = inl_bcond(e, 3);
    put(e, STR_X(15, 7, 0));
    inl_add_imm(e, 7, 7, 8);
    inl_sub_imm(e, 2, 2, 8);
    patch_branch(&e->w[t4], (int64_t)e->n - t4);
    inl_cmp_imm(e, 2, 4);
    uint32_t t2 = inl_bcond(e, 3);
    put(e, STR_W(15, 7, 0));
    inl_add_imm(e, 7, 7, 4);
    inl_sub_imm(e, 2, 2, 4);
    patch_branch(&e->w[t2], (int64_t)e->n - t2);
    inl_cmp_imm(e, 2, 2);
    uint32_t t1 = inl_bcond(e, 3);
    put(e, STRH_X(15, 7, 0));
    inl_add_imm(e, 7, 7, 2);
    inl_sub_imm(e, 2, 2, 2);
    patch_branch(&e->w[t1], (int64_t)e->n - t1);
    uint32_t skip_byte = inl_cbz(e, 2);
    put(e, STRB_X(15, 7, 0));
    patch_branch(&e->w[skip_byte], (int64_t)e->n - skip_byte);

    uint32_t success_at = e->n;
    inl_patch_bails(e, &ok, success_at);
    put(e, LDR_X(2, 28, HV_CPU_SPILL(0)));
    inl_restore_nzcv(e);
    inl_hle_hit_counter(e, id);
    put_return(e);
    uint32_t fail_at = e->n;
    inl_restore_nzcv(e);
    inl_patch_bails(e, &b, fail_at);
    return 1;
}

static int emit_inline_memcmp(Emit *e, uint8_t id) {
    enum { MAX_CMP = 256 };
    InlineBails b;
    InlineBails ok;
    memset(&b, 0, sizeof b);
    memset(&ok, 0, sizeof ok);
    inl_save_nzcv(e);
    inl_hle_mem_guard(e, &b);
    uint32_t to_zero = inl_cbz(e, 2);
    put(e, STR_X(2, 28, HV_CPU_SPILL(1))); /* guest len */
    inl_cmp_imm(e, 2, MAX_CMP);
    inl_bail_cond(e, &b, 8); /* HI */
    inl_guest_range(e, &b, 0, 2, 0);
    put(e, STR_X(15, 28, HV_CPU_SPILL(0))); /* host a */
    inl_guest_range(e, &b, 1, 2, 0);
    put(e, MOV_X(7, 15));                   /* host b */
    put(e, LDR_X(6, 28, HV_CPU_SPILL(0)));  /* host a */
    put(e, STR_X(1, 28, HV_CPU_SPILL(0)));  /* guest x1 */
    put(e, STR_X(3, 28, HV_CPU_SPILL(2)));  /* guest x3 */

    uint32_t loop = e->n;
    inl_cmp_imm(e, 2, 16);
    uint32_t to_tail8 = inl_bcond(e, 3);
    put(e, LDP_X(15, 0, 6, 0)); /* a0, a1 */
    put(e, LDP_X(1, 3, 7, 0));  /* b0, b1 */
    inl_cmp_sub(e, 15, 1);
    uint32_t to_diff0 = inl_bcond(e, 1); /* NE */
    inl_cmp_sub(e, 0, 3);
    uint32_t to_diff8 = inl_bcond(e, 1); /* NE */
    inl_add_imm(e, 6, 6, 16);
    inl_add_imm(e, 7, 7, 16);
    inl_sub_imm(e, 2, 2, 16);
    uint32_t back = inl_emit_b(e);
    patch_branch(&e->w[back], (int64_t)loop - back);

    uint32_t diff_calc;
    uint32_t diff0_at = e->n;
    patch_branch(&e->w[to_diff0], (int64_t)diff0_at - to_diff0);
    put(e, MOV_X(0, 15));
    put(e, MOV_X(3, 1));
    put(e, EOR_X(15, 0, 3));
    uint32_t to_calc0 = inl_emit_b(e);
    uint32_t diff8_at = e->n;
    patch_branch(&e->w[to_diff8], (int64_t)diff8_at - to_diff8);
    put(e, EOR_X(15, 0, 3));
    diff_calc = e->n;
    patch_branch(&e->w[to_calc0], (int64_t)diff_calc - to_calc0);
    /* Extract differing bytes directly from loaded registers (x0 vs x3) to avoid concurrent re-read TOCTOU. */
    put(e, RBIT_X(15, 15));
    put(e, CLZ_X(15, 15));
    put(e, 0x927d09efu); /* AND x15, x15, #0x38: (ctz >> 3) << 3 = bit shift of first differing byte */
    put(e, 0x9ac02400u | (15u << 16) | (0u << 5) | 0u); /* LSRV x0, x0, x15 */
    put(e, 0x9ac02400u | (15u << 16) | (3u << 5) | 3u); /* LSRV x3, x3, x15 */
    put(e, UBFM_X(0, 0, 0, 7)); /* AND x0, x0, #0xff */
    put(e, UBFM_X(3, 3, 0, 7)); /* AND x3, x3, #0xff */
    put(e, SUB_X(0, 0, 3));
    inl_jump_b(e, &ok);

    uint32_t tail8_at = e->n;
    patch_branch(&e->w[to_tail8], (int64_t)tail8_at - to_tail8);
    inl_cmp_imm(e, 2, 8);
    uint32_t to_bytes = inl_bcond(e, 3);
    put(e, LDR_X(15, 6, 0));
    put(e, LDR_X(0, 7, 0));
    put(e, EOR_X(1, 15, 0));
    uint32_t to_diff_tail8 = inl_cbnz(e, 1);
    inl_add_imm(e, 6, 6, 8);
    inl_add_imm(e, 7, 7, 8);
    inl_sub_imm(e, 2, 2, 8);
    uint32_t to_bytes_after_tail = inl_emit_b(e);
    patch_branch(&e->w[to_diff_tail8], (int64_t)e->n - to_diff_tail8);
    put(e, MOV_X(3, 0));
    put(e, MOV_X(0, 15));
    put(e, MOV_X(15, 1));
    uint32_t tail_to_calc = inl_emit_b(e);
    patch_branch(&e->w[tail_to_calc], (int64_t)diff_calc - tail_to_calc);
    patch_branch(&e->w[to_bytes_after_tail], (int64_t)e->n - to_bytes_after_tail);
    patch_branch(&e->w[to_bytes], (int64_t)e->n - to_bytes);

    uint32_t to_equal_end = inl_cbz(e, 2);
    uint32_t tail_loop = e->n;
    put(e, LDRB_X(15, 6, 0));
    put(e, LDRB_X(0, 7, 0));
    put(e, SUB_X(15, 15, 0));
    uint32_t tail_advance = inl_cbz(e, 15);
    put(e, MOV_X(0, 15));
    inl_jump_b(e, &ok);
    uint32_t tail_adv_at = e->n;
    patch_branch(&e->w[tail_advance], (int64_t)tail_adv_at - tail_advance);
    inl_add_imm(e, 6, 6, 1);
    inl_add_imm(e, 7, 7, 1);
    inl_sub_imm(e, 2, 2, 1);
    uint32_t tail_back = inl_cbnz(e, 2);
    patch_branch(&e->w[tail_back], (int64_t)tail_loop - tail_back);

    uint32_t equal_at = e->n;
    patch_branch(&e->w[to_equal_end], (int64_t)equal_at - to_equal_end);
    put(e, MOV_X(0, 31));
    uint32_t success_at = e->n;
    inl_patch_bails(e, &ok, success_at);
    put(e, LDR_X(1, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(3, 28, HV_CPU_SPILL(2)));
    put(e, LDR_X(2, 28, HV_CPU_SPILL(1)));
    inl_restore_nzcv(e);
    inl_hle_hit_counter(e, id);
    put_return(e);
    uint32_t zero_at = e->n;
    patch_branch(&e->w[to_zero], (int64_t)zero_at - to_zero);
    put(e, MOV_X(0, 31));
    inl_restore_nzcv(e);
    inl_hle_hit_counter(e, id);
    put_return(e);
    uint32_t fail_at = e->n;
    inl_restore_nzcv(e);
    inl_patch_bails(e, &b, fail_at);
    return 1;
}

static int emit_inline_strlen(Emit *e, uint8_t id) {
    enum { SCAN_BYTES = 256 };
    InlineBails b;
    memset(&b, 0, sizeof b);
    inl_save_nzcv(e);
    put(e, STR_X(0, 28, HV_CPU_SPILL(0))); /* guest s */
    put(e, STR_X(1, 28, HV_CPU_SPILL(1))); /* guest x1 */
    put(e, STR_X(2, 28, HV_CPU_SPILL(2))); /* guest x2 */
    inl_hle_mem_guard(e, &b);
    put_mov_imm(e, 6, SCAN_BYTES, 1);
    inl_guest_range(e, &b, 0, 6, 0); /* x15 = host start */
    put_mov_imm(e, 6, 0x0101010101010101ull, 4);
    inl_lsl_imm(e, 2, 6, 7); /* 0x8080808080808080 */
    put_mov_imm(e, 1, SCAN_BYTES, 1);
    uint32_t loop = e->n;
    put(e, LDR_X(7, 15, 0));
    put(e, SUB_X(0, 7, 6));
    put(e, BIC_X(0, 0, 7));
    put(e, AND_X(0, 0, 2));
    uint32_t found = inl_cbnz(e, 0);
    inl_add_imm(e, 15, 15, 8);
    inl_sub_imm(e, 1, 1, 8);
    uint32_t back = inl_cbnz(e, 1);
    patch_branch(&e->w[back], (int64_t)loop - back);
    inl_bail_b(e, &b); /* no NUL in the window */
    uint32_t found_at = e->n;
    patch_branch(&e->w[found], (int64_t)found_at - found);
    put(e, RBIT_X(0, 0));
    put(e, CLZ_X(0, 0));
    inl_lsr_imm(e, 0, 0, 3);
    put_mov_imm(e, 7, SCAN_BYTES, 1);
    put(e, SUB_X(7, 7, 1)); /* scanned bytes so far */
    put(e, ADD_LSL(0, 0, 7, 0));
    put(e, LDR_X(1, 28, HV_CPU_SPILL(1)));
    put(e, LDR_X(2, 28, HV_CPU_SPILL(2)));
    inl_restore_nzcv(e);
    inl_hle_hit_counter(e, id);
    put_return(e);
    uint32_t fail_at = e->n;
    put(e, LDR_X(0, 28, HV_CPU_SPILL(0)));
    put(e, LDR_X(1, 28, HV_CPU_SPILL(1)));
    put(e, LDR_X(2, 28, HV_CPU_SPILL(2)));
    inl_restore_nzcv(e);
    inl_patch_bails(e, &b, fail_at);
    return 1;
}

static int emit_inline_mem_hle(Emit *e, uint8_t id) {
    switch (id) {
    case HV_HLE_MEMMOVE: return emit_inline_memmove(e, id);
    case HV_HLE_BZERO:
    case HV_HLE_MEMSET: return emit_inline_fill(e, id);
    case HV_HLE_MEMCMP: return emit_inline_memcmp(e, id);
    case HV_HLE_STRLEN: return emit_inline_strlen(e, id);
    default: return 0;
    }
}

static int emit_inline_hle(Emit *e, uint8_t id, const uint32_t *code, uint32_t avail, uint64_t va) {
    if (!e->m->hle_rt) return 0;
    InlineBails b;
    memset(&b, 0, sizeof b);
    e->inline_slot = (int)id - (int)HV_HLE_OBJC_MSGSEND;
    switch (id) {
    case HV_HLE_OBJC_MSGSEND:
        if (!inl_objc_msgsend(e, &b, code, avail, va)) return 0;
        break;
    case HV_HLE_OBJC_RETAIN: inl_objc_retain(e, &b); break;
    case HV_HLE_OBJC_RELEASE: inl_objc_release(e, &b); break;
    case HV_HLE_SWIFT_RETAIN:
        if (!inl_swift_retain(e, &b, code, va)) return 0;
        break;
    case HV_HLE_SWIFT_RELEASE:
        if (!inl_swift_release(e, &b, code, va)) return 0;
        break;
    case HV_HLE_OBJECT_GET_CLASS:
        if (!inl_object_get_class(e, &b, code)) return 0;
        break;
    default: return 0;
    }
    if (e->m->hle_rt_stats && e->inline_slot >= 0 && e->inline_slot < 5) {
        _Static_assert(offsetof(HvStats, rt_bail_why) + sizeof(((HvStats *)0)->rt_bail_why) <= 32760u, "rt_bail_why offset");
        uint32_t stub_at[8] = {0};
        uint32_t to_fail[8] = {0};
        int has_why[8] = {0}, n_stubs = 0;
        for (int i = 0; i < b.n; i++)
            if (b.why[i] < 8) has_why[b.why[i]] = 1;
        for (int w = 0; w < 8; w++) {
            if (!has_why[w]) continue;
            stub_at[w] = e->n;
            uint32_t off = (uint32_t)offsetof(HvStats, rt_bail_why) + ((uint32_t)e->inline_slot * 8u + (uint32_t)w) * 8u;
            put(e, LDR_X(6, 28, HV_CPU_STATS_PTR));
            put(e, LDR_X(7, 6, off));
            inl_add_imm(e, 7, 7, 1);
            put(e, STR_X(7, 6, off));
            if ((e->inline_slot == 1 || e->inline_slot == 2) && (w == 1 || w == 6)) {
                _Static_assert(offsetof(HvStats, rt_bail_samp) + sizeof(((HvStats *)0)->rt_bail_samp) <= 32760u, "rt_bail_samp offset");
                uint32_t samp_idx = (uint32_t)(e->inline_slot - 1) * 2u + (w == 6 ? 1u : 0u);
                uint32_t samp_base = (uint32_t)offsetof(HvStats, rt_bail_samp) + samp_idx * 16u * 32u;
                put(e, 0xf2401cffu); /* tst x7, #0xff (sample 1/256) */
                uint32_t skip_samp = e->n;
                put(e, 0x54000001u); /* b.ne skip */
                put(e, UBFM_X(7, 7, 8, 11)); /* pos = (cnt >> 8) & 15 */
                put_add_imm(e, 6, 6, (int64_t)samp_base);
                put(e, ADD_LSL(6, 6, 7, 5)); /* &rt_bail_samp[samp_idx][pos] (32B stride) */
                put(e, STR_X(w == 6 ? 15 : 31, 6, 8)); /* class_data_bits for no_drr; 0 for raw_isa */
                put(e, LDR_X(15, 28, HV_CPU_SPILL(1))); /* raw isa */
                put(e, STR_X(15, 6, 0));
                put(e, STR_X(0, 6, 16)); /* obj */
                put(e, STR_X(30, 6, 24)); /* caller lr */
                patch_branch(&e->w[skip_samp], (int64_t)e->n - skip_samp);
            }
            to_fail[n_stubs++] = e->n;
            put(e, B_OP);
        }
        uint32_t fail_at = e->n;
        for (int i = 0; i < n_stubs; i++)
            patch_branch(&e->w[to_fail[i]], (int64_t)fail_at - to_fail[i]);
        inl_inc_counter(e, HV_CPU_RT_BAILS, e->inline_slot);
        for (int i = 0; i < b.n; i++) {
            uint8_t w = b.why[i];
            uint32_t target = w < 8 && has_why[w] ? stub_at[w] : fail_at;
            patch_branch(&e->w[b.at[i]], (int64_t)target - b.at[i]);
        }
    } else if (e->m->hle_rt && (e->inline_slot == 1 || e->inline_slot == 2)) {
        /* Keep raw_isa no-op class learning active even when HV_HLE_RT_STATS/HV_STATS are off. */
        int found_raw = 0;
        for (int i = 0; i < b.n; i++)
            if (b.why[i] == 1) { found_raw = 1; break; }
        if (found_raw) {
            _Static_assert(offsetof(HvStats, rt_bail_why) + sizeof(((HvStats *)0)->rt_bail_why) <= 32760u, "rt_bail_why offset");
            _Static_assert(offsetof(HvStats, rt_bail_samp) + sizeof(((HvStats *)0)->rt_bail_samp) <= 32760u, "rt_bail_samp offset");
            uint32_t stub_at = e->n;
            uint32_t off = (uint32_t)offsetof(HvStats, rt_bail_why) + ((uint32_t)e->inline_slot * 8u + 1u) * 8u;
            uint32_t samp_idx = (uint32_t)(e->inline_slot - 1) * 2u;
            uint32_t samp_base = (uint32_t)offsetof(HvStats, rt_bail_samp) + samp_idx * 16u * 32u;
            put(e, LDR_X(6, 28, HV_CPU_STATS_PTR));
            put(e, LDR_X(7, 6, off));
            inl_add_imm(e, 7, 7, 1);
            put(e, STR_X(7, 6, off));
            put(e, 0xf2401cffu); /* tst x7, #0xff (sample 1/256) */
            uint32_t skip_samp = e->n;
            put(e, 0x54000001u); /* b.ne fail_at */
            put(e, UBFM_X(7, 7, 8, 11)); /* pos = (cnt >> 8) & 15 */
            put_add_imm(e, 6, 6, (int64_t)samp_base);
            put(e, ADD_LSL(6, 6, 7, 5)); /* &rt_bail_samp[samp_idx][pos] (32B stride) */
            put(e, LDR_X(15, 28, HV_CPU_SPILL(1))); /* raw isa */
            put(e, STR_X(15, 6, 0));
            uint32_t fail_at = e->n;
            patch_branch(&e->w[skip_samp], (int64_t)fail_at - skip_samp);
            for (int i = 0; i < b.n; i++)
                patch_branch(&e->w[b.at[i]], (int64_t)(b.why[i] == 1 ? stub_at : fail_at) - b.at[i]);
        } else {
            uint32_t fail_at = e->n;
            inl_patch_bails(e, &b, fail_at);
        }
    } else {
        uint32_t fail_at = e->n;
        inl_patch_bails(e, &b, fail_at);
    }
    return 1;
}

/* Loads and stores. A, T and U are borrowed host registers: A holds the guest
   address and then the host address, T and U index the TLB and then stand in
   for x18/x28 operands. A miss goes out of line to hv_mem_emulate, which does
   the whole instruction (writeback included) and comes back to the join. */
static void translate_mem(Emit *e, uint32_t insn, uint64_t pc);
static void put_load_field(Emit *e, int rt, uint32_t off);
static void put_store_field(Emit *e, int rt, uint32_t off);

/* LDXR/LDAXR and STXR/STLXR (not the pairs), the way QEMU does them: LDXR is
   an ordinary load that records the address, size and value; STXR, if the
   address still matches, is a compare-and-swap of that value (CASAL, through
   the ordinary fast path), and succeeds if memory still held it. Another CPU's
   store in between makes it fail, and so does an exception (which clears the
   address), as on hardware; only an ABA change goes unnoticed. */
static void translate_excl(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t size = insn >> 30;
    int rn = (insn >> 5) & 0x1f, rt = insn & 0x1f, rs = (insn >> 16) & 0x1f;
    int load = (insn >> 22) & 1;
    if (!load) e->has_store = 1;
    if (!load && (rs == 31 || rs == rt || rs == rn)) { /* the status register is the CAS's compare value: keep these in C */
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    int a = rn;
    if (rn == 31) {
        put(e, ADD_SP_TO(15));
        a = 15;
    } else if (is_stolen(rn)) {
        put(e, LDR_X(15, 28, slot_of(rn)));
        a = 15;
    }
    if (load) {
        put(e, STR_X(a, 28, HV_CPU_EXCL_ADDR));
        put(e, 0x52800006u | (1u << size) << 5);                /* movz w6, #bytes */
        put(e, 0xb9000000u | (HV_CPU_EXCL_SIZE / 4) << 10 | 28 << 5 | 6); /* str w6, [x28, #excl_size] */
        if ((insn >> 15) & 1) /* LDAXR: keep the acquire (other CPUs' stores must be seen in order) */
            translate_mem(e, size << 30 | 0x08dffc00u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldar{b,h} rt, [rn] */
        else
            translate_mem(e, size << 30 | 0x39400000u | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* ldr{b,h} rt, [rn] */
        put_store_field(e, rt, HV_CPU_EXCL_VAL);
        return;
    }
    put(e, LDR_X(6, 28, HV_CPU_EXCL_ADDR));
    put(e, 0xca000000u | (uint32_t)a << 16 | 6 << 5 | 6); /* eor x6, x6, xa */
    uint32_t to_fail = e->n;
    put(e, CBNZ_X(6));
    put(e, 0x92800006u);                                   /* movn x6, #0: the monitor clears either way */
    put(e, STR_X(6, 28, HV_CPU_EXCL_ADDR));
    put_load_field(e, rs, HV_CPU_EXCL_VAL);                /* rs = the value LDXR saw */
    translate_mem(e, size << 30 | 0x08e0fc00u | (uint32_t)rs << 16 | (uint32_t)rn << 5 | (uint32_t)rt, pc); /* casal */
    /* rs now holds what memory held: success if that is what LDXR saw. */
    if (is_stolen(rs)) put(e, LDR_X(7, 28, slot_of(rs)));
    else put(e, MOV_X(7, rs));
    put(e, LDR_X(6, 28, HV_CPU_EXCL_VAL));
    put(e, 0xca000000u | 7 << 16 | 6 << 5 | 6);            /* eor x6, x6, x7 */
    uint32_t to_lost = e->n;
    put(e, CBNZ_X(6));
    put_const_to(e, rs, 0);
    uint32_t to_done = e->n;
    put(e, B_OP);
    patch_branch(&e->w[to_fail], (int64_t)e->n - to_fail);
    put(e, 0x92800006u);
    put(e, STR_X(6, 28, HV_CPU_EXCL_ADDR));
    patch_branch(&e->w[to_lost], (int64_t)e->n - to_lost);
    put_const_to(e, rs, 1);
    patch_branch(&e->w[to_done], (int64_t)e->n - to_done);
}

/* HV_LIVE_BASE=0: load every x6/x7/x15 base from the HvCpu as before (A/B). */
static int getenv_live_off(void) {
    static int off = -1;
    if (off < 0) off = getenv("HV_LIVE_BASE") && !atoi(getenv("HV_LIVE_BASE"));
    return off;
}

static void translate_mem(Emit *e, uint32_t insn, uint64_t pc) {
    uint32_t mem_live = e->mem_live;
    e->mem_live = 0; /* consumed: translate_excl's own accesses come after it has used x6 and x15 */
    HvMemOp op;
    if (hv_mem_decode(insn, &op) != 0) {
        put_helper(e, pc, insn, HV_OP_UNDEF);
        return;
    }
    if (op.store) e->has_store = 1;
    static int c_excl = -1; /* HV_C_EXCL: keep every exclusive on the C path (debugging) */
    if (c_excl < 0) c_excl = getenv("HV_C_EXCL") != NULL;
    if (op.kind == HV_MEM_EXCL && op.bytes == 1u << op.size && !e->slow_mem && !c_excl) {
        translate_excl(e, insn, pc);
        return;
    }
    /* CASP on the host address: when a register pair includes a stolen register (x6/x7, x14/x15,
       x18/x19, x28/x29), borrow an even-aligned non-stolen pair after the TLB check so every CASP
       runs inline in hardware instead of falling back to hv_mem_emulate. */
    int casp = op.kind == HV_MEM_CASP;
    int casp_rs_stolen = casp && (is_stolen(op.rs) || is_stolen(op.rs + 1));
    int casp_rt_stolen = casp && (is_stolen(op.rt) || is_stolen(op.rt + 1));
    if (casp && (op.rs == 30 || op.rt == 30 || ((casp_rs_stolen || casp_rt_stolen) && hv_knob[HV_K_TEST3]))) casp = -1;
    if (e->slow_mem || op.kind == HV_MEM_EXCL || casp < 0) {
        put_helper(e, pc, insn, HV_OP_MEM);
        return;
    }
    if (casp) op.align = 1; /* a misaligned one goes to the helper, which raises the alignment fault */
    int literal = op.mode == HV_ADDR_LITERAL;
    int vec_kind = op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE;
    int pair = op.kind == HV_MEM_PAIR;
    int rmw = op.kind == HV_MEM_CAS || op.kind == HV_MEM_ATOMIC || casp;
    int rm_used = op.mode == HV_ADDR_REG || (vec_kind && op.mode == HV_ADDR_POST && op.rm != 31);

    uint32_t used = 0;
    if (!literal) used |= 1u << op.rn;
    if (!op.vec) used |= 1u << op.rt | (pair ? 1u << op.rt2 : 0);
    if (rm_used) used |= 1u << op.rm;
    if (rmw) used |= 1u << op.rs;
    if (casp) used |= 1u << (op.rs + 1) | 1u << op.rt | 1u << ((op.rt + 1) & 31);
    /* Guest x6, x7 and x15 live in the HvCpu: their host registers are as free as ever. */
    if (!hv_knob[HV_K_TEST3]) used &= ~(1u << 6 | 1u << 7 | 1u << 15);
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int role = 0;
    Group *grp = NULL;
    if (!e->nogroup && e->cur_i < HV_MAX_BLOCK_INSNS && e->gid[e->cur_i] >= 0 && e->grp[e->gid[e->cur_i]].live) {
        role = e->grole[e->cur_i];
        grp = &e->grp[e->gid[e->cur_i]];
    }
    /* A base of x6, x7 or x15 that copied instructions just before left in its own host register:
       that register is A, with no load from the HvCpu; the cold retry loads it back (emit_ool).
       Grouped accesses keep c->gaddend in A and are not live-base candidates. */
    int live_base = !role && !literal && op.rn != 31 && is_free(op.rn) && (mem_live & (1u << op.rn)) &&
                    is_free(s[0]) && is_free(s[1]) && is_free(s[2]) && !hv_knob[HV_K_TEST3] && !getenv_live_off();
    if (live_base) {
        uint8_t p[3] = {s[0], s[1], s[2]};
        int o = 1;
        s[0] = (uint8_t)op.rn;
        for (int i = 0; i < 3; i++) if (p[i] != op.rn) s[o++] = p[i];
    }
    int A = s[0], T = s[1], U = s[2];
    uint32_t retry = e->n; /* a refilled TLB miss runs the access again from here */
    spill(e, s, 3);

    /* Grouped (see Group): plan_groups only puts plain single and pair accesses
       with an immediate offset on SP or an ordinary register here. */
    int g_el = op.unpriv || !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    int have_a = 0;
    if (role == 1) {
        /* The whole range: A = base + lo, then the usual check for hi - lo bytes. */
        int64_t lo = grp->lo, len = grp->hi - grp->lo;
        int ch = A; /* the register the check reads: base + lo */
        if (op.rn == 31) {
            if (lo) put_add_imm(e, A, 31, lo); /* ADD/SUB (immediate) read SP as register 31 */
            else put(e, ADD_SP_TO(A));
        } else if (lo) {
            put_add_imm(e, A, op.rn, lo);
        } else {
            ch = op.rn;
        }
        put_l1_slot(e, T, ch, g_el, grp->store);
        put(e, LDP_X(T, U, T, 0)); /* T = tag, U = addend */
        put(e, SUB_X(T, ch, T));
        put_add_imm(e, T, T, len - 1 - HV_TLB_ADJ); /* exact end, like a single access */
        put(e, UBFM_X(T, T, HV_TLB_PAGE_BITS, 63));
        put(e, CBNZ_X(T));
        /* Group light refill: bit 9 set, exact span in o->insn (info->insn). On TLB miss,
           hv_tlb_refill fills TLB and retries the hot group check; only page crossings/faults
           fall into the compact emit_group_copies fallback. */
        uint32_t grflags = (len >= 1 && len <= 16384) ? ((1u << 9) | (grp->store ? 1u : 0u) | ((uint32_t)g_el << 1)) : 0u;
        uint32_t ginsn = use_group_copy() ? (uint32_t)len : ((uint32_t)len | ((uint32_t)grp->first << 16));
        put_ool(e, (Ool){.kind = OOL_GROUP, .pc = (uint64_t)(grp - e->grp), .insn = ginsn,
                         .nrestore = 3, .restore = {A, T, U}, .addr = (uint8_t)ch, .retry = retry, .rflags = grflags});
        put(e, STR_X(U, 28, HV_CPU_GADDEND + 8 * grp->slot));
        put(e, ADD_LSL(A, ch, U, 0)); /* host address of base + lo */
    } else if (role == 2) {
        have_a = (e->a_prev == e->gid[e->cur_i] + 1 && A == 7 && op.rn == grp->base && op.mode == HV_ADDR_OFFSET);
        if (!have_a) {
            if (!(e->u_prev == grp->slot + 1 && U == 15)) put(e, LDR_X(U, 28, HV_CPU_GADDEND + 8 * grp->slot));
            put(e, op.rn == 31 ? ADD_EXT(A, 31, U, 3, 0) : ADD_LSL(A, op.rn, U, 0)); /* host address of the base */
        }
    }
    /* Grouped: A + gimm is the host address (the access encodes gimm when it can). */
    int64_t gimm = role ? (op.mode == HV_ADDR_POST ? 0 : op.imm) - (role == 1 ? grp->lo : 0) : 0;

    /* Effective address into A, or used where it is: a guest base register with nothing added. */
    int sp_base = !literal && op.rn == 31; /* the guest SP, which is the host SP while blocks run */
    int base_stolen = !literal && (sp_base || is_stolen(op.rn));
    int direct = !literal && !base_stolen &&
                 (op.mode == HV_ADDR_POST || ((op.mode == HV_ADDR_OFFSET || op.mode == HV_ADDR_PRE) && op.imm == 0));
    int addr = direct ? op.rn : A;
    int base = op.rn;
    if (role) {
        /* the address is in A already */
    } else if (literal) {
        put_lit(e, A, pc + op.imm);
    } else {
        if (base_stolen) {
            if (!live_base || role) put(e, sp_base ? ADD_SP_TO(A) : LDR_X(A, 28, slot_of(op.rn)));
            base = A;
        }
        switch (op.mode) {
        case HV_ADDR_OFFSET:
        case HV_ADDR_PRE:
            if (!direct) put_add_imm(e, A, base, op.imm);
            break;
        case HV_ADDR_REG: {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(T, 28, slot_of(rm)));
                rm = T;
            }
            put(e, ADD_EXT(A, base, rm, op.ext, op.shift));
            break;
        }
        default:
            if (!direct && base != A) put(e, MOV_X(A, base));
            break;
        }
    }

    /* TLB: index from the first byte; the tag check (see HvTlbEntry) also
       makes an access that runs into the next page miss. Uses no flags. */
    int el_idx = g_el;
    uint32_t slow = ~0u;
    if (!role) {
    put_l1_slot(e, T, addr, el_idx, op.store);
    put(e, LDP_X(T, U, T, 0)); /* T = tag, U = addend in one instruction */
    put(e, SUB_X(T, addr, T));
    if (op.align && op.bytes > 1) {
        /* and T, T, #~(0x3fff & ~(bytes-1)) after taking the adjustment back off:
           zero only if same page and aligned */
        uint32_t k = __builtin_ctz(op.bytes);
        put(e, 0xd1000000u | HV_TLB_ADJ << 10 | T << 5 | T); /* sub T, T, #ADJ */
        put(e, 0x92400000u | 50u << 16 | (49u + k) << 10 | T << 5 | T);
    } else if (op.bytes <= HV_TLB_ADJ + 1 && !op.vec && !e->slow_mem) {
        /* Fast check allows HV_TLB_ADJ bytes past page_va: accesses in the last
           15 bytes of a page (~0.09%) miss into hv_tlb_refill, which completes
           plain integer ops in-place via try_fast_page_end_mem (or falls back).
           V=1 (op.vec) uses the exact end check so in-page SIMD loads/stores
           never fall through to hv_mem_emulate. */
        put(e, UBFM_X(T, T, HV_TLB_PAGE_BITS, 63));
    } else {
        put_add_imm(e, T, T, (int64_t)op.bytes - 1 - HV_TLB_ADJ);
        put(e, UBFM_X(T, T, HV_TLB_PAGE_BITS, 63));
    }
    put(e, CBNZ_X(T));
    /* Pre/post-index writeback happens after the access, and RMW/ordered forms
       have not touched guest state at retry: all accesses <= 64 B (including
       LD1/ST1/LD2..ST4) can use the light TLB refill instead of hv_mem_emulate. */
    int can_refill = op.bytes <= 64 && !e->slow_mem;
    /* hv_tlb_refill's flags: bit 9 set (so never 0), bit 10 align, bit 0 write, bits 2..1 table, 8..3 bytes - 1 */
    uint32_t rflags = can_refill
        ? (1u << 9) | (uint32_t)(op.align && op.bytes > 1 ? 1u << 10 : 0) | (uint32_t)(op.store ? 1 : 0) | (uint32_t)el_idx << 1 | (op.bytes - 1) << 3
        : 0;
    put_ool(e, (Ool){.kind = OOL_SLOW, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U},
                     .addr = (uint8_t)addr,
                     .t = (uint8_t)T, .u = (uint8_t)U, .bytes = (uint8_t)op.bytes,
                     .tag_off = (uint32_t)(el_idx * 2 + (op.store ? 1 : 0)), .retry = retry, .rflags = rflags,
                     .reload = (uint8_t)(live_base && !role ? A + 1 : 0), .reload_slot = slot_of(op.rn),
                     .direct = (uint8_t)direct});
    slow = e->nool - 1;
    }
    /* Single loads and stores take [addr, addend] directly; the rest want the host address in A. */
    int reg_offset = op.kind == HV_MEM_SINGLE || op.kind == HV_MEM_LITERAL || op.kind == HV_MEM_LDRA;
    if (!reg_offset && !role) put(e, ADD_LSL(A, addr, U, 0));
    int a_clobbered = 0;
    if (role) {
        int64_t scale = 1ll << op.size;
        int fits = pair ? gimm % scale == 0 && gimm / scale >= -64 && gimm / scale < 64
                        : (gimm >= 0 && gimm % scale == 0 && gimm / scale < 4096) || (gimm >= -256 && gimm < 256);
        if (!fits) {
            put_add_imm(e, A, A, gimm);
            gimm = 0;
            a_clobbered = 1;
        }
    }

    /* Stand-ins for x18/x28 operands: Rt (or Rs for RMW) in T, the other in U. */
    int rt = op.rt, rt2 = op.rt2, rs = op.rs;
    int rt_stolen = !op.vec && !casp && is_stolen(op.rt);
    int rt2_stolen = pair && !op.vec && is_stolen(op.rt2);
    int rs_stolen = rmw && !casp && is_stolen(op.rs);
    int casp_rs_p = -1, casp_rt_p = -1;
    if (casp && (casp_rs_stolen || casp_rt_stolen)) {
        static const uint8_t even_pairs[] = {0, 2, 4, 8, 10, 12, 16, 20, 22, 24, 26};
        uint32_t pused = (1u << op.rn) | (1u << op.rs) | (1u << (op.rs + 1)) | (1u << op.rt) | (1u << (op.rt + 1)) |
                         (1u << A) | (1u << T) | (1u << U);
        int sp_off = 0;
        if (casp_rs_stolen) {
            for (unsigned i = 0; i < sizeof even_pairs; i++)
                if (!(pused & (3u << even_pairs[i]))) { casp_rs_p = even_pairs[i]; pused |= 3u << casp_rs_p; break; }
            put(e, STP_X(casp_rs_p, casp_rs_p + 1, 28, HV_CPU_SPILL(sp_off)));
            sp_off += 2;
            for (int k = 0; k < 2; k++) {
                int gr = op.rs + k;
                if (is_stolen(gr)) put(e, LDR_X(casp_rs_p + k, 28, slot_of(gr)));
                else put(e, MOV_X(casp_rs_p + k, gr));
            }
            rs = casp_rs_p;
        }
        if (casp_rt_stolen) {
            if (op.rt == op.rs) {
                rt = casp_rs_p;
            } else {
                for (unsigned i = 0; i < sizeof even_pairs; i++)
                    if (!(pused & (3u << even_pairs[i]))) { casp_rt_p = even_pairs[i]; pused |= 3u << casp_rt_p; break; }
                put(e, STP_X(casp_rt_p, casp_rt_p + 1, 28, HV_CPU_SPILL(sp_off)));
                for (int k = 0; k < 2; k++) {
                    int gr = op.rt + k;
                    if (is_stolen(gr)) put(e, LDR_X(casp_rt_p + k, 28, slot_of(gr)));
                    else put(e, MOV_X(casp_rt_p + k, gr));
                }
                rt = casp_rt_p;
            }
        }
    }
    if (rmw) {
        if (rs_stolen) rs = T;
        if (rt_stolen) rt = (op.rt == op.rs) ? T : U;
    } else {
        if (rt_stolen) rt = T;
        if (rt2_stolen) rt2 = (op.rt2 == op.rt) ? T : U;
    }
    if (rs_stolen) put(e, LDR_X(rs, 28, slot_of(op.rs)));
    /* Only RMW forms have an Rs; elsewhere bits 20..16 are immediate bits. */
    int plain_load = op.load && !rmw && !hv_knob[HV_K_TEST3]; /* it only overwrites them */
    if (rt_stolen && !plain_load && !(rmw && rs_stolen && rt == rs)) put(e, LDR_X(rt, 28, slot_of(op.rt)));
    if (rt2_stolen && rt2 != rt && !plain_load) put(e, LDR_X(rt2, 28, slot_of(op.rt2)));

    uint32_t out;
    switch (op.kind) {
    case HV_MEM_PAIR: {
        uint32_t opc = op.vec ? op.size - 2u : (op.sign ? 1u : op.size == 3 ? 2u : 0u);
        out = opc << 30 | 0x29000000u | (uint32_t)op.vec << 26 | (uint32_t)op.load << 22 | rt2 << 10 | A << 5 | rt;
        if (role) out |= ((uint32_t)(gimm >> op.size) & 0x7f) << 15;
        break;
    }
    case HV_MEM_SINGLE:
    case HV_MEM_LITERAL:
    case HV_MEM_LDRA: {
        uint32_t size, opc;
        if (op.vec) {
            size = op.size == 4 ? 0 : op.size;
            opc = (op.size == 4 ? 2u : 0u) | op.load;
        } else {
            size = op.size;
            opc = op.store ? 0 : op.sign == 64 ? 2 : op.sign == 32 ? 3 : 1;
        }
        if (role && gimm >= 0 && gimm % (1ll << op.size) == 0 && (gimm >> op.size) < 4096) /* [A, #gimm] */
            out = size << 30 | 0x39000000u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)(gimm >> op.size) << 10 | (uint32_t)A << 5 | rt;
        else if (role) /* LDUR/STUR [A, #gimm] */
            out = size << 30 | 0x38000000u | (uint32_t)op.vec << 26 | opc << 22 | ((uint32_t)gimm & 0x1ff) << 12 | (uint32_t)A << 5 | rt;
        else /* LDR/STR (register), LSL #0: [addr, U] */
            out = size << 30 | 0x38206800u | (uint32_t)op.vec << 26 | opc << 22 | (uint32_t)U << 16 | (uint32_t)addr << 5 | rt;
        break;
    }
    case HV_MEM_VEC_MULTI:
    case HV_MEM_VEC_SINGLE:
        out = (insn & ~(1u << 23) & ~(0x1fu << 16) & ~(0x1fu << 5)) | A << 5;
        break;
    default: /* ORDERED, CAS, ATOMIC: same instruction on the host address */
        out = (insn & ~(0x1fu << 5) & ~0x1fu) | A << 5 | rt;
        if ((insn & 0x3f200c00) == 0x19000000) out &= ~(0x1ffu << 12); /* LDAPUR/STLUR: drop imm9 */
        if (rmw) out = (out & ~(0x1fu << 16)) | rs << 16;
        break;
    }
    put(e, out);

    if (casp && (casp_rs_stolen || casp_rt_stolen)) {
        int sp_off = 0;
        if (casp_rs_stolen) {
            for (int k = 0; k < 2; k++) {
                int gr = op.rs + k;
                if (is_stolen(gr)) put(e, STR_X(casp_rs_p + k, 28, slot_of(gr)));
                else put(e, MOV_X(gr, casp_rs_p + k));
            }
            put(e, LDP_X(casp_rs_p, casp_rs_p + 1, 28, HV_CPU_SPILL(sp_off)));
            sp_off += 2;
        }
        if (casp_rt_stolen && op.rt != op.rs)
            put(e, LDP_X(casp_rt_p, casp_rt_p + 1, 28, HV_CPU_SPILL(sp_off)));
    }

    if (rmw) {
        if (rs_stolen && op.kind == HV_MEM_CAS) put(e, STR_X(rs, 28, slot_of(op.rs)));
        if (rt_stolen && op.kind == HV_MEM_ATOMIC) put(e, STR_X(rt, 28, slot_of(op.rt)));
    } else if (op.load) {
        if (rt_stolen) put(e, STR_X(rt, 28, slot_of(op.rt)));
        if (rt2_stolen) put(e, STR_X(rt2, 28, slot_of(op.rt2)));
    }

    /* Base writeback. */
    if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) {
        int b = op.rn;
        if (base_stolen && !sp_base) {
            put(e, LDR_X(T, 28, slot_of(op.rn)));
            b = T;
        }
        if (vec_kind && op.rm != 31) {
            int rm = op.rm;
            if (is_stolen(rm)) {
                put(e, LDR_X(U, 28, slot_of(rm)));
                rm = U;
            }
            put(e, sp_base ? ADD_EXT(31, 31, rm, 3, 0) : ADD_LSL(b, b, rm, 0)); /* add sp, sp, rm, uxtx */
        } else {
            put_add_imm(e, b, b, op.imm); /* the immediate forms take SP as it is */
        }
        if (base_stolen && !sp_base) put(e, STR_X(T, 28, slot_of(op.rn)));
    }
    unspill(e, s, 3);
    if (slow != ~0u) e->ool[slow].join = e->n;
    /* Stand-ins for x18/x28 and writeback may have used U. */
    if (role && U == 15 && !rt2_stolen && !(rt_stolen && rt == U) && op.mode == HV_ADDR_OFFSET)
        e->u_live = have_a ? e->u_prev : grp->slot + 1;
    if (role && A == 7 && !a_clobbered && op.mode == HV_ADDR_OFFSET && (role == 2 || grp->lo == 0) &&
        op.rn == grp->base && !(op.load && !op.vec && (op.rt == op.rn || (pair && op.rt2 == op.rn))))
        e->a_live = e->gid[e->cur_i] + 1;
}

/* DC ZVA: zero the 64-byte block holding Xt, on the host's own copy when the
   TLB maps it writable (xnu's bzero does this a million times a second).
   The host's DC ZVA block is 64 bytes too (checked at translation time);
   a miss, a code page or a device takes the SYS helper. */
static int host_zva_is_64(void) {
    static int known = -1;
    if (known < 0) {
        uint64_t dczid;
        __asm__ volatile("mrs %0, dczid_el0" : "=r"(dczid));
        known = (dczid & 0x1f) == 4;
    }
    return known;
}

/* IC IVAU at EL1 (xnu: 100K+ a second), without the helper when the page holds
   no translated code: look the address up like a load, find its host page, and
   check the main RAM's code-page flags. A TLB miss, another RAM region or a
   code page take the helper, which invalidates. */
static void translate_ic_ivau(Emit *e, uint32_t insn, uint64_t pc) {
    HvRam *ram = e->m->main_ram;
    int rt = insn & 0x1f;
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int A = s[0], T = s[1], U = s[2];
    spill(e, s, 3);
    if (is_stolen(rt)) put(e, LDR_X(A, 28, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    int el_idx = (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    uint32_t tlb = put_tlb_slot(e, T, A, el_idx);
    put(e, LDR_X(U, T, tlb + 0)); /* read tag */
    put(e, SUB_X(U, A, U));
    put(e, UBFM_X(U, U, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(U));
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o1 = e->nool - 1;
    put(e, LDR_X(U, T, tlb + 24));
    put(e, ADD_LSL(A, A, U, 0));                                   /* host address */
    put_lit(e, U, (uint64_t)(uintptr_t)ram->host);
    put(e, SUB_X(A, A, U));
    put(e, UBFM_X(A, A, HV_TLB_PAGE_BITS, 63));                    /* page index in the main RAM */
    put(e, UBFM_X(U, A, ram->pages_log2, 63));
    put(e, CBNZ_X(U));                                             /* not in it */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o2 = e->nool - 1;
    put_lit(e, U, (uint64_t)(uintptr_t)ram->code_pages);
    put(e, 0x38606800u | (uint32_t)A << 16 | (uint32_t)U << 5 | (uint32_t)U); /* ldrb wU, [xU, xA] */
    put(e, CBNZ_X(U) & ~(1u << 31));                               /* cbnz wU: code there */
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U}});
    uint32_t o3 = e->nool - 1;
    unspill(e, s, 3);
    e->ool[o1].join = e->ool[o2].join = e->ool[o3].join = e->n;
}

static void translate_dc_zva(Emit *e, uint32_t insn, uint64_t pc) {
    e->has_store = 1;
    int rt = insn & 0x1f;
    uint32_t used = 1u << rt;
    if (!hv_knob[HV_K_TEST3]) used &= ~(1u << 6 | 1u << 7 | 1u << 15);
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int A = s[0], T = s[1], U = s[2];
    uint32_t retry = e->n;
    spill(e, s, 3);
    if (is_stolen(rt)) put(e, LDR_X(A, 28, slot_of(rt)));
    else put(e, MOV_X(A, rt)); /* rt 31 is XZR here */
    put(e, 0x92400000u | 58u << 16 | 57u << 10 | A << 5 | A); /* and A, A, #~63 */
    int el_idx = !(e->flags & HV_BLOCK_EL1) ? 0 : (e->flags & HV_BLOCK_PAN) ? 2 : 1;
    put_l1_slot(e, T, A, el_idx, 1);
    put(e, LDP_X(T, U, T, 0)); /* T = write tag, U = addend */
    put(e, SUB_X(T, A, T));
    put(e, UBFM_X(T, T, HV_TLB_PAGE_BITS, 63));
    put(e, CBNZ_X(T));
    /* Light write-TLB refill (align=1, write=1, bytes=64) so bzero/memset on fresh pages retries inline. */
    uint32_t rflags = (1u << 9) | (1u << 10) | 1u | (uint32_t)el_idx << 1 | (63u << 3);
    put_ool(e, (Ool){.kind = OOL_SYS, .pc = pc, .insn = insn, .nrestore = 3, .restore = {A, T, U},
                     .addr = (uint8_t)A, .retry = retry, .rflags = rflags});
    uint32_t slow = e->nool - 1;
    put(e, ADD_LSL(A, A, U, 0));
    put(e, 0xd50b7420u | A); /* dc zva, A */
    unspill(e, s, 3);
    e->ool[slow].join = e->n;
}

/* System registers that are plain storage, or host registers that already
   hold the guest's value: MRS/MSR to these need no helper and do not end the
   block. Anything with side effects (DAIF, SPSel writes, the MMU, timers, GIC)
   still goes through the helper. Returns 1 if handled. */
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))

static void put_load_field(Emit *e, int rt, uint32_t off) {
    if (rt == 31) return;
    if (!is_stolen(rt)) {
        put(e, LDR_X(rt, 28, off));
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, off));
    put(e, STR_X(s, 28, slot_of(rt)));
    unspill(e, &s, 1);
}

static void put_store_field(Emit *e, int rt, uint32_t off) {
    if (!is_stolen(rt)) {
        put(e, STR_X(rt, 28, off)); /* 31 stores XZR */
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    put(e, LDR_X(s, 28, slot_of(rt)));
    put(e, STR_X(s, 28, off));
    unspill(e, &s, 1);
}

/* MRS/MSR of NZCV, FPCR, FPSR: the host registers are the guest's. */
static void put_native_sysreg(Emit *e, uint32_t insn, int read) {
    int rt = insn & 0x1f;
    if (!is_stolen(rt)) {
        put(e, insn);
        return;
    }
    uint8_t s = 15; /* free scratch: the spill below is empty */
    spill(e, &s, 1);
    if (read) {
        put(e, (insn & ~0x1fu) | s);
        put(e, STR_X(s, 28, slot_of(rt)));
    } else {
        put(e, LDR_X(s, 28, slot_of(rt)));
        put(e, (insn & ~0x1fu) | s);
    }
    unspill(e, &s, 1);
}

/* MRS/MSR of a PSTATE bit kept in cpu->pstate_extra at the same position as in the register. */
static void put_pstate_bit(Emit *e, int rt, int bit, int read) {
    uint32_t used = 1u << rt;
    uint8_t s[3];
    for (int i = 0; i < 3; i++) s[i] = pick(&used);
    int t = s[0], u = s[1], v = s[2];
    spill(e, s, 3);
    put(e, LDR_X(t, 28, HV_CPU_PSTATE_EXTRA));
    if (read) {
        put(e, UBFM_X(t, t, bit, bit));                       /* ubfx t, t, #bit, #1 */
        put(e, UBFM_X(t, t, (64 - bit) & 63, 63 - bit));      /* lsl t, t, #bit */
        if (rt != 31) put(e, is_stolen(rt) ? STR_X(t, 28, slot_of(rt)) : MOV_X(rt, t));
    } else {
        int r = rt;
        if (rt == 31) {
            put(e, 0xd2800000u | v);                          /* movz v, #0 */
            r = v;
        } else if (is_stolen(rt)) {
            put(e, LDR_X(v, 28, slot_of(rt)));
            r = v;
        }
        put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)t << 5 | (uint32_t)u); /* eor u, t, r */
        put(e, UBFM_X(u, u, bit, bit));                       /* the bit that differs */
        put(e, 0xca000000u | (uint32_t)u << 16 | (uint32_t)bit << 10 | (uint32_t)t << 5 | (uint32_t)t); /* eor t, t, u, lsl #bit */
        put(e, STR_X(t, 28, HV_CPU_PSTATE_EXTRA));
    }
    unspill(e, s, 3);
}

/* The commonest PSTATE writes, at EL1, without the helper. DAIF: a masked
   interrupt let through is taken before the next instruction (leave if either
   line is up; the dispatcher sorts out masking). SPSel: the guest SP is the
   host SP, so the switch swaps it with the banked one, then continues through
   the new flags' branch cache. PAN: the bit, then likewise. Returns 0 if not
   handled, 1 if the block carries on, 2 if it ended. */
static int translate_msr_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (!(e->flags & HV_BLOCK_EL1) || e->m->log >= 3) return 0;
    int imm_form = ((insn >> 19) & 3) == 0;
    uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7), imm = (insn >> 8) & 0xf;
    uint32_t reg = (insn >> 5) & 0xffff;
    int daif_reg = !imm_form && reg == (3u << 14 | 3u << 11 | 4u << 7 | 2u << 3 | 1u); /* MSR DAIF, Xt */
    if (!e->no_ijc && ((imm_form && (field == 036 || field == 037)) || daif_reg)) {
        if (daif_reg) {
            int rt = insn & 0x1f;
            if (rt == 31) put(e, 0xd2800006u);                                        /* movz x6, #0 */
            else if (is_stolen(rt)) put(e, LDR_X(6, 28, slot_of(rt)));
            else put(e, MOV_X(6, rt));
            put(e, 0x92400000u | 58u << 16 | 3u << 10 | 6 << 5 | 6);                 /* and x6, x6, #0x3c0 */
        } else {
            put(e, LDR_X(6, 28, HV_CPU_DAIF));
            put(e, 0xd2800007u | (imm << 6) << 5);                                   /* movz x7, #imm << 6 */
            put(e, (field == 036 ? 0xaa000000u : 0x8a200000u) | 7 << 16 | 6 << 5 | 6); /* orr / bic x6, x6, x7 */
        }
        put(e, STR_X(6, 28, HV_CPU_DAIF));
        if (field != 036 || daif_reg) { /* it may have unmasked something */
            put(e, LDR_X(7, 28, HV_CPU_LINES_PTR));
            put(e, LDR_X(7, 7, 0));                                                  /* irq and fiq lines */
            put(e, CBNZ_X(7));
            put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4});
        }
        return 1;
    }
    if (imm_form && field == 003) { /* MSR UAO, #imm */
        uint8_t s = 15;
        spill(e, &s, 1);
        put(e, LDR_X(s, 28, HV_CPU_PSTATE_EXTRA));
        put(e, ((imm & 1) ? 0xb2690000u : 0x9268f800u) | (uint32_t)s << 5 | s);
        put(e, STR_X(s, 28, HV_CPU_PSTATE_EXTRA));
        unspill(e, &s, 1);
        return 1;
    }
    if (!imm_form && reg == SR(3, 0, 1, 0, 0)) {
        /* SCTLR_EL1 writes usually only flip PAC enables (EnIA/IB/DA/DB); only M/WXN/E0E/EE need the helper. */
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[3];
        for (int i = 0; i < 3; i++) s[i] = (uint8_t)pick(&used);
        uint8_t V = s[0], C = s[1], M = s[2];
        spill(e, s, 3);
        int r = rt;
        if (rt != 31 && is_stolen(rt)) {
            put(e, LDR_X(V, 28, slot_of(rt)));
            r = V;
        }
        put(e, 0xb2790400u | (uint32_t)r << 5 | V);             /* orr V, r_or_xzr, #0x180 */
        put(e, 0x927af800u | (uint32_t)V << 5 | V);             /* and V, V, #~0x20 */
        put(e, LDR_X(C, 28, HV_CPU_SCTLR_EL1));
        put(e, 0xca000000u | (uint32_t)V << 16 | (uint32_t)C << 5 | C); /* eor C, C, V */
        put(e, 0xd2800020u | M);                                /* movz M, #1 */
        put(e, 0xf2a06100u | M);                                /* movk M, #0x0308, lsl #16 */
        put(e, 0x8a000000u | (uint32_t)M << 16 | (uint32_t)C << 5 | C); /* and C, C, M */
        put(e, CBNZ_X(C));
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .nrestore = 3, .restore = {V, C, M}});
        put(e, STR_X(V, 28, HV_CPU_SCTLR_EL1));
        unspill(e, s, 3);
        return 1;
    }
    if (!imm_form && reg == SR(3, 0, 2, 0, 1)) {
        /* TTBR1_EL1 is frequently rewritten unchanged on context switches: trap only if it changes. */
        int rt = insn & 0x1f;
        uint32_t used = (rt < 31 && !is_stolen(rt)) ? (1u << rt) : 0;
        uint8_t s[2] = {(uint8_t)pick(&used), 0};
        int need2 = rt != 31 && is_stolen(rt);
        if (need2) s[1] = (uint8_t)pick(&used);
        spill(e, s, need2 ? 2 : 1);
        put(e, LDR_X(s[0], 28, HV_CPU_TTBR1_EL1));
        if (rt != 31) {
            int r = rt;
            if (need2) {
                put(e, LDR_X(s[1], 28, slot_of(rt)));
                r = s[1];
            }
            put(e, 0xca000000u | (uint32_t)r << 16 | (uint32_t)s[0] << 5 | s[0]);
        }
        put(e, CBNZ_X(s[0]));
        put_ool(e, (Ool){.kind = OOL_MSR, .pc = pc, .insn = insn, .nrestore = (uint8_t)(need2 ? 2 : 1), .restore = {s[0], s[1]}});
        unspill(e, s, need2 ? 2 : 1);
        return 1;
    }
    if (e->no_ijc) return 0;
    if (!imm_form && reg == (3u << 14 | 0u << 11 | 4u << 7 | 2u << 3 | 0u)) { /* MSR SPSel, Xt: bit 0 picks, at run time */
        int rt = insn & 0x1f;
        uint32_t flags = e->flags, to_set = 0;
        if (rt != 31) {
            if (is_stolen(rt)) put(e, LDR_X(7, 28, slot_of(rt)));
            else put(e, MOV_X(7, rt));
            to_set = e->n;
            put(e, 0x37000007u);                                                     /* tbnz x7, #0, set (patched) */
        }
        for (uint32_t on = 0; on < (rt == 31 ? 1u : 2u); on++) {
            if (on) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
            if (!!(flags & HV_BLOCK_SPX) != on) {
                put(e, ADD_SP_TO(6));
                put(e, STR_X(6, 28, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));
                put(e, LDR_X(6, 28, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
                put(e, 0x910000dfu);                                                 /* mov sp, x6 */
                put(e, on ? 0x52800026u : 0x52800006u);
                put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | 28 << 5 | 6);
            }
            put_lit(e, 15, pc + 4);
            e->flags = on ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
            put_ijc_jump(e, 1);
            e->flags = flags;
        }
        return 2;
    }
    if (imm_form && (field == 005 || field == 004)) { /* SPSel, PAN */
        uint32_t flags = e->flags, bit = field == 005 ? HV_BLOCK_SPX : HV_BLOCK_PAN, on = imm & 1;
        if (!!(flags & bit) == on) return 1; /* already so: nothing changes */
        if (field == 005) {
            put(e, ADD_SP_TO(6));                                                    /* mov x6, sp */
            put(e, STR_X(6, 28, on ? HV_CPU_SP_EL0 : HV_CPU_SP_EL1));                /* the one in use goes to its bank */
            put(e, LDR_X(6, 28, on ? HV_CPU_SP_EL1 : HV_CPU_SP_EL0));
            put(e, 0x910000dfu);                                                     /* mov sp, x6 */
            put(e, on ? 0x52800026u : 0x52800006u);                                  /* movz w6, #on */
            put(e, 0xb9000000u | (HV_CPU_SPSEL / 4) << 10 | 28 << 5 | 6);            /* str w6, [x28, #spsel] */
        } else {
            put(e, LDR_X(6, 28, HV_CPU_PSTATE_EXTRA));
            put(e, 0xd2a00807u);                                                     /* movz x7, #0x40, lsl #16: PAN */
            put(e, (on ? 0xaa000000u : 0x8a200000u) | 7 << 16 | 6 << 5 | 6);
            put(e, STR_X(6, 28, HV_CPU_PSTATE_EXTRA));
        }
        put_lit(e, 15, pc + 4);
        e->flags = on ? flags | bit : flags & ~bit;
        put_ijc_jump(e, 1);
        e->flags = flags;
        return 2;
    }
    return 0;
}

/* The guest's physical counter is the host's mach_absolute_time: the counter
   register the commpage names plus the commpage's offset, read the way libsystem
   does; its virtual counter is that less the CPU's CNTVOFF (the count when the
   machine started). EL0 reads check CNTKCTL_EL1's enables and trap through the
   helper when they are off. */
#define COMMPAGE_TIMEBASE_OFFSET 0xfffffc088ull
#define COMMPAGE_TIMEBASE_TYPE   0xfffffc090ull
static int translate_counter(Emit *e, uint32_t insn, uint64_t pc, int physical) {
    static int type = -1;
    if (type < 0) type = *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE;
    if (type == 0) return 0; /* the kernel's own path: leave it to the helper */
    int rt = insn & 0x1f;
    if (rt == 31) return 1;
    if (!(e->flags & HV_BLOCK_EL1)) {
        put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #el0_cnt] */
        put(e, 0x36000000u | (physical ? 0u : 1u) << 19 | 6);         /* tbz w6, #enable, helper (patched) */
        put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
    }
    uint32_t slow = e->nool - 1;
    int el0 = !(e->flags & HV_BLOCK_EL1);
    int r = is_stolen(rt) ? 15 : rt;
    if (type == 1) put(e, 0xd5033fdfu);                                  /* isb; then CNTVCT_EL0 */
    put(e, (type == 1 ? 0xd53be040u : type == 2 ? 0xd53be0c0u : 0xd53cfac0u) | (uint32_t)r);
    put_lit(e, 6, COMMPAGE_TIMEBASE_OFFSET);
    put(e, LDR_X(6, 6, 0));
    put(e, ADD_LSL(r, r, 6, 0));
    if (!physical) {
        put(e, LDR_X(6, 28, HV_CPU_CNTVOFF));
        put(e, SUB_X(r, r, 6));
    }
    if (r != rt) put(e, STR_X(r, 28, slot_of(rt)));
    if (el0) e->ool[slow].join = e->n;
    return 1;
}

/* Inline EL1 MRS CNTV_CTL_EL0 (3K-7K/s): returns (cntv_ctl & 3) | (ISTATUS << 2)
   where ISTATUS = (cntv_ctl & 1) && (virtual_now >= cntv_cval). Preserves guest NZCV. */
static int translate_cntv_ctl_read(Emit *e, int rt) {
    static int type = -1;
    if (type < 0) type = *(volatile uint8_t *)(uintptr_t)COMMPAGE_TIMEBASE_TYPE;
    if (type == 0) return 0;
    if (rt == 31) return 1;
    int r = is_stolen(rt) ? 15 : rt;
    if (type == 1) put(e, 0xd5033fdfu); /* isb */
    put(e, (type == 1 ? 0xd53be040u : type == 2 ? 0xd53be0c0u : 0xd53cfac0u) | 15u); /* mrs x15, cntvct */
    put_lit(e, 6, COMMPAGE_TIMEBASE_OFFSET);
    put(e, LDR_X(6, 6, 0));
    put(e, ADD_LSL(15, 15, 6, 0));
    put(e, LDR_X(6, 28, HV_CPU_CNTVOFF));
    put(e, SUB_X(15, 15, 6));               /* x15 = virtual_now */
    put(e, LDR_X(7, 28, HV_CPU_CNTV_CVAL)); /* x7 = cntv_cval */
    put(e, 0xd53b4206u);                    /* mrs x6, nzcv */
    put(e, 0xeb0701ffu);                    /* cmp x15, x7 */
    put(e, 0x9a9f37e7u);                    /* cset x7, hs (virtual_now >= cntv_cval) */
    put(e, 0xd51b4206u);                    /* msr nzcv, x6 */
    put(e, LDR_X(6, 28, HV_CPU_CNTV_CTL));  /* x6 = cntv_ctl */
    put(e, 0x924004c6u);                    /* and x6, x6, #3 */
    put(e, 0x8a0600e7u);                    /* and x7, x7, x6 (bit 0 = enabled && fired) */
    put(e, 0xaa0708c0u | (uint32_t)r);      /* orr xr, x6, x7, lsl #2 */
    if (r != rt) put(e, STR_X(r, 28, slot_of(rt)));
    return 1;
}

static int translate_sysreg_inline(Emit *e, uint32_t insn, uint64_t pc) {
    if (((insn >> 19) & 3) == 0 || e->m->log >= 3) return 0; /* MSR (immediate) or sysreg trace */
    int read = (insn >> 21) & 1, rt = insn & 0x1f;
    uint32_t reg = (insn >> 5) & 0xffff;
    int el1 = (e->flags & HV_BLOCK_EL1) != 0, spx = (e->flags & HV_BLOCK_SPX) != 0;
    int fp_ok = !(e->flags & HV_BLOCK_FPOFF);
    switch (reg) {
    case SR(3, 3, 14, 0, 2): /* CNTVCT_EL0 */
    case SR(3, 3, 14, 0, 6): /* CNTVCTSS_EL0 */
    case SR(3, 3, 14, 0, 1): /* CNTPCT_EL0 */
    case SR(3, 3, 14, 0, 5): /* CNTPCTSS_EL0 */
        if (!read) return 0;
        return translate_counter(e, insn, pc, reg == SR(3, 3, 14, 0, 1) || reg == SR(3, 3, 14, 0, 5));
    case SR(3, 3, 14, 3, 1): /* CNTV_CTL_EL0 */
        if (!read || !el1) return 0;
        return translate_cntv_ctl_read(e, rt);
    case SR(3, 3, 4, 2, 0): /* NZCV */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 4, 4, 0): /* FPCR */
    case SR(3, 3, 4, 4, 1): /* FPSR */
        if (!fp_ok) return 0; /* traps: leave it to the helper */
        put_native_sysreg(e, insn, read);
        return 1;
    case SR(3, 3, 13, 0, 2): /* TPIDR_EL0 */
        if (read) put_load_field(e, rt, HV_CPU_TPIDR_EL0);
        else put_store_field(e, rt, HV_CPU_TPIDR_EL0);
        return 1;
    case SR(3, 3, 13, 0, 3): /* TPIDRRO_EL0: EL0 may only read it */
        if (read) put_load_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else if (el1) put_store_field(e, rt, HV_CPU_TPIDRRO_EL0);
        else return 0;
        return 1;
    case SR(3, 0, 13, 0, 4): /* TPIDR_EL1 */
    case SR(3, 0, 13, 0, 1): /* CONTEXTIDR_EL1 */
    case SR(3, 0, 4, 0, 1):  /* ELR_EL1 */
    case SR(3, 0, 4, 0, 0):  /* SPSR_EL1 */
    case SR(3, 0, 5, 2, 0):  /* ESR_EL1 */
    case SR(3, 0, 6, 0, 0):  /* FAR_EL1 */
    case SR(3, 0, 7, 4, 0):  /* PAR_EL1 */
    case SR(3, 0, 1, 0, 1):  /* ACTLR_EL1 */
    case SR(3, 0, 10, 3, 0): /* AMAIR_EL1 */
    case SR(2, 0, 0, 2, 2): { /* MDSCR_EL1 */
        if (!el1) return 0;
        uint32_t off = reg == SR(3, 0, 13, 0, 4) ? HV_CPU_TPIDR_EL1
                     : reg == SR(3, 0, 13, 0, 1) ? HV_CPU_CONTEXTIDR_EL1
                     : reg == SR(3, 0, 4, 0, 1)  ? HV_CPU_ELR_EL1
                     : reg == SR(3, 0, 4, 0, 0)  ? HV_CPU_SPSR_EL1
                     : reg == SR(3, 0, 5, 2, 0)  ? HV_CPU_ESR_EL1
                     : reg == SR(3, 0, 6, 0, 0)  ? HV_CPU_FAR_EL1
                     : reg == SR(3, 0, 7, 4, 0)  ? HV_CPU_PAR_EL1
                     : reg == SR(3, 0, 1, 0, 1)  ? HV_CPU_ACTLR_EL1
                     : reg == SR(3, 0, 10, 3, 0) ? HV_CPU_AMAIR_EL1
                                                 : HV_CPU_MDSCR_EL1;
        if (read) put_load_field(e, rt, off);
        else put_store_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 12, 0, 0): /* VBAR_EL1 (writes clear low 11 bits) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_VBAR_EL1);
        else if (rt == 31) put_store_field(e, 31, HV_CPU_VBAR_EL1);
        else {
            uint8_t s = 15;
            spill(e, &s, 1);
            int r = rt;
            if (is_stolen(rt)) {
                put(e, LDR_X(s, 28, slot_of(rt)));
                r = s;
            }
            put(e, 0x9275d000u | (uint32_t)r << 5 | s); /* and s, r, #~0x7ff */
            put(e, STR_X(s, 28, HV_CPU_VBAR_EL1));
            unspill(e, &s, 1);
        }
        return 1;
    case SR(3, 0, 14, 1, 0): /* CNTKCTL_EL1 (also mirrors EL0 enables in el0_cnt) */
        if (!el1) return 0;
        if (read) put_load_field(e, rt, HV_CPU_CNTKCTL_EL1);
        else {
            put_store_field(e, rt, HV_CPU_CNTKCTL_EL1);
            if (rt == 31) {
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | 28u << 5 | 31u);
            } else {
                uint8_t s = 15;
                spill(e, &s, 1);
                int r = rt;
                if (is_stolen(rt)) {
                    put(e, LDR_X(s, 28, slot_of(rt)));
                    r = s;
                }
                put(e, 0x12000400u | (uint32_t)r << 5 | s); /* and w15, wR, #3 */
                put(e, 0xb9000000u | (HV_CPU_EL0_CNT / 4) << 10 | 28u << 5 | s);
                unspill(e, &s, 1);
            }
        }
        return 1;
    case SR(3, 0, 1, 0, 0):  /* SCTLR_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 0):  /* TTBR0_EL1 (writes switch process) */
    case SR(3, 0, 2, 0, 1):  /* TTBR1_EL1 (writes use translate_msr_inline) */
    case SR(3, 0, 2, 0, 2):  /* TCR_EL1 (writes flush TLB) */
    case SR(3, 0, 10, 2, 0): /* MAIR_EL1 (writes flush TLB) */
    case SR(3, 0, 1, 0, 2):  /* CPACR_EL1 (writes change block FP flags) */
    case SR(3, 0, 0, 0, 5):  /* MPIDR_EL1 */
    case SR(3, 3, 14, 3, 2): { /* CNTV_CVAL_EL0 (EL0 gated by CNTKCTL, writes arm timer) */
        if (!read || !el1) return 0;
        uint32_t off = reg == SR(3, 0, 1, 0, 0)  ? HV_CPU_SCTLR_EL1
                     : reg == SR(3, 0, 2, 0, 0)  ? HV_CPU_TTBR0_EL1
                     : reg == SR(3, 0, 2, 0, 1)  ? HV_CPU_TTBR1_EL1
                     : reg == SR(3, 0, 2, 0, 2)  ? HV_CPU_TCR_EL1
                     : reg == SR(3, 0, 10, 2, 0) ? HV_CPU_MAIR_EL1
                     : reg == SR(3, 0, 1, 0, 2)  ? HV_CPU_CPACR_EL1
                     : reg == SR(3, 0, 0, 0, 5)  ? HV_CPU_MPIDR
                                                 : HV_CPU_CNTV_CVAL;
        put_load_field(e, rt, off);
        return 1;
    }
    case SR(3, 0, 0, 0, 0): /* MIDR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, HV_MIDR);
        return 1;
    case SR(2, 0, 1, 1, 4): /* OSLSR_EL1 */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 0x8);
        return 1;
    case SR(3, 3, 0, 0, 7): /* DCZID_EL0 */
        if (!read) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 0, 0, 1): /* CTR_EL0 */
        if (!read) return 0;
        if (!el1) {
            put(e, LDR_X(6, 28, HV_CPU_SCTLR_EL1));
            put(e, 0x36000000u | (15u << 19) | 6); /* tbz x6, #15, ool (UCT) */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, HV_CTR_EL0);
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, HV_CTR_EL0);
        }
        return 1;
    case SR(3, 3, 14, 0, 0): /* CNTFRQ_EL0 */
        if (!read) return 0;
        if (!el1) {
            put(e, 0xb9400000u | (HV_CPU_EL0_CNT / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #el0_cnt] */
            put(e, 0x34000006u);                                             /* cbz w6, ool */
            put_ool(e, (Ool){.kind = OOL_MRS, .pc = pc, .insn = insn});
            uint32_t slow = e->nool - 1;
            put_const_to(e, rt, HV_CNTFRQ);
            e->ool[slow].join = e->n;
        } else {
            put_const_to(e, rt, HV_CNTFRQ);
        }
        return 1;
    case SR(3, 0, 4, 2, 3): /* PAN: a block is translated for one PAN state (HV_BLOCK_PAN) and every write ends it */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (e->flags & HV_BLOCK_PAN) ? HV_PSTATE_PAN : 0);
        return 1;
    case SR(3, 0, 4, 2, 4): /* UAO */
        if (!el1) return 0;
        put_pstate_bit(e, rt, 23, read);
        return 1;
    case SR(3, 0, 4, 1, 0): /* SP_EL0: only while it is banked (SPSel = 1) */
        if (!el1 || !spx) return 0;
        if (read) put_load_field(e, rt, HV_CPU_SP_EL0);
        else put_store_field(e, rt, HV_CPU_SP_EL0);
        return 1;
    case SR(3, 3, 4, 2, 1): /* DAIF: reads only; writes can unmask interrupts */
        if (!read || !el1) return 0;
        put_load_field(e, rt, HV_CPU_DAIF);
        return 1;
    case SR(3, 0, 4, 2, 0): /* SPSel */
        if (!read || !el1) return 0;
        put_const_to(e, rt, (uint64_t)spx);
        return 1;
    case SR(3, 0, 4, 2, 2): /* CurrentEL */
        if (!read || !el1) return 0;
        put_const_to(e, rt, 4);
        return 1;
    case SR(3, 3, 4, 2, 5): /* DIT: one bit of PSTATE, nothing depends on it here */
    case SR(3, 3, 4, 2, 6): /* SSBS */
        put_pstate_bit(e, rt, reg == SR(3, 3, 4, 2, 5) ? 24 : 12, read);
        return 1;
    default:
        break;
    }
    if (el1) {
        uint32_t op0 = reg >> 14, op1 = (reg >> 11) & 7, crn = (reg >> 7) & 15, crm = (reg >> 3) & 15;
        /* PAuth keys (CRn 2, CRm 1..3), Debug (op0 2: MDSCR/OSLSR handled above), PMU (op0 3, CRn 9), Apple impdef (op0 3, CRn 15). */
        int pauth = op0 == 3 && op1 == 0 && crn == 2 && crm >= 1 && crm <= 3;
        int debug = op0 == 2;
        int pmu = op0 == 3 && crn == 9;
        int impdef = op0 == 3 && crn == 15 && !e->m->log;
        if (pauth || debug || pmu || impdef) {
            if (read) put_const_to(e, rt, 0);
            return 1;
        }
    }
    return 0;
}

static int is_fp_insn(uint32_t insn) {
    uint32_t op0 = (insn >> 25) & 0xf;
    if ((op0 & 0x7) == 0x7) return 1;                        /* SIMD and FP data processing */
    if ((op0 & 0x5) == 0x4 && ((insn >> 26) & 1)) return 1;  /* SIMD and FP loads and stores */
    return 0;
}

/* Returns 1 if the instruction ends the block. */
static int translate_one(Emit *e, uint32_t insn, uint64_t pc) {
    /* One verified CSET in EL1: the helper lets the policy replace only the
       answer observed by selected account/activation/cloud processes. */
    if (insn == 0x1a9f07e8 && (e->flags & HV_BLOCK_EL1) && e->m->cpus[0] &&
        e->m->compat_match && e->m->compat_match(e->m->cpus[0], pc)) {
        put_helper(e, pc, insn, HV_OP_COMPAT);
        return 0;
    }
    HvInsnKind kind = hv_classify(insn);
    e->mem_live = e->copy_live;
    if (kind != HV_INSN_COPY) e->copy_live = 0;
    if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) {
        put_helper(e, pc, insn, HV_OP_FPTRAP);
        return 1;
    }
    switch (kind) {
    case HV_INSN_COPY:
        translate_copy(e, insn);
        return 0;
    case HV_INSN_PCREL:
        translate_pcrel(e, insn, pc);
        return 0;
    case HV_INSN_BRANCH:
        return translate_branch(e, insn, pc);
    case HV_INSN_BRANCH_REG:
        translate_branch_reg(e, insn, pc);
        return 1;
    case HV_INSN_PAC:
        translate_pac(e, insn);
        return 0;
    case HV_INSN_PREFETCH:
        e->u_live = e->u_prev;
        e->a_live = e->a_prev;
        return 0;
    case HV_INSN_LOAD_LITERAL:
    case HV_INSN_MEMORY:
        translate_mem(e, insn, pc);
        return 0;
    case HV_INSN_SYSREG:
        if (translate_sysreg_inline(e, insn, pc)) return 0;
        if (((insn >> 21) & 1) && ((insn >> 19) & 3)) { /* MRS */
            uint32_t sreg = (insn >> 5) & 0xffff;
            if ((e->flags & HV_BLOCK_EL1) && e->m->log < 3 &&
                (sreg == (3u << 14 | 0u << 11 | 12u << 7 | 12u << 3 | 0u) || /* ICC_IAR1_EL1 */
                 sreg == (3u << 14 | 0u << 11 | 12u << 7 | 8u << 3 | 0u))) { /* ICC_IAR0_EL1 */
                uint32_t tag = sreg == (3u << 14 | 0u << 11 | 12u << 7 | 12u << 3 | 0u) ? 14u : 15u;
                int rt = insn & 0x1f;
                put_helper(e, pc, insn, HV_OP_MRS | (tag << 8));
                /* Fast path returns INTID in x7 and resumes here; fallback skips this 1 word. */
                if (rt == 31) put(e, 0xd503201fu); /* nop */
                else if (is_stolen(rt)) put(e, STR_X(7, 28, slot_of(rt)));
                else put(e, MOV_X(rt, 7));
                return 0;
            }
            put_helper(e, pc, insn, HV_OP_MRS);
            return 0;
        }
        {
            int r = translate_msr_inline(e, insn, pc);
            if (r) return r - 1; /* 1: carries on, 2: the block ended */
        }
        uint32_t msr_op = HV_OP_MSR;
        if (((insn >> 19) & 3) != 0 && (e->flags & HV_BLOCK_EL1) && e->m->log < 3) {
            uint32_t sreg = (insn >> 5) & 0xffff;
            static int no_stash = -1;
            if (no_stash < 0) no_stash = getenv("HV_NO_STASH") != NULL;
            uint32_t fast_tag = 0;
            if (sreg == (3u << 14 | 3u << 11 | 14u << 7 | 3u << 3 | 0u)) fast_tag = 1; /* CNTV_TVAL_EL0 */
            else if (sreg == (3u << 14 | 0u << 11 | 2u << 7 | 0u << 3 | 0u) && !no_stash) fast_tag = 9; /* TTBR0_EL1 */
            else if (sreg == (3u << 14 | 0u << 11 | 12u << 7 | 12u << 3 | 1u)) fast_tag = 11; /* ICC_EOIR1_EL1 */
            else if (sreg == (3u << 14 | 0u << 11 | 12u << 7 | 8u << 3 | 1u)) fast_tag = 12; /* ICC_EOIR0_EL1 */
            else if (sreg == (3u << 14 | 0u << 11 | 12u << 7 | 11u << 3 | 5u)) fast_tag = 13; /* ICC_SGI1R_EL1 */
            if (fast_tag) {
                int rt = insn & 0x1f;
                if (rt == 31) put(e, 0xd2800007u); /* movz x7, #0 */
                else if (is_stolen(rt)) put(e, LDR_X(7, 28, slot_of(rt)));
                else put(e, MOV_X(7, rt));
                msr_op = HV_OP_MSR | (fast_tag << 8);
            }
        }
        put_helper(e, pc, insn, msr_op); /* state blocks depend on may change */
        if (((insn >> 19) & 3) == 0 && (e->flags & HV_BLOCK_EL1)) {
            /* MSR SPSel/PAN, #imm at EL1: the flags of the next block are known, so
               go to it through that flags' indirect-branch cache instead of the dispatcher. */
            uint32_t op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7, imm = (insn >> 8) & 1;
            uint32_t bit = op1 == 0 && op2 == 5 ? HV_BLOCK_SPX : op1 == 0 && op2 == 4 ? HV_BLOCK_PAN : 0;
            if (bit) {
                uint32_t flags = e->flags;
                put_lit(e, 15, pc + 4);
                e->flags = imm ? flags | bit : flags & ~bit;
                put_ijc_jump(e, 1);
                e->flags = flags;
                return 1;
            }
        }
        {
            /* Writes blocks are translated against (the flags: FP enable, PAN,
               SPSel) or that change translation leave for the dispatcher. The
               rest carry on: DAIF writes inside the block (the helper asks to
               leave if an interrupt is now due), others through a chainable exit,
               which still notices exit_req. */
            uint32_t reg = (insn >> 5) & 0xffff;
#define SR(op0, op1, crn, crm, op2) ((op0) << 14 | (op1) << 11 | (crn) << 7 | (crm) << 3 | (op2))
            int imm_form = ((insn >> 19) & 3) == 0;
            uint32_t field = ((insn >> 16) & 7) << 3 | ((insn >> 5) & 7);
            if ((imm_form && (field == 036 || field == 037)) ||
                (!imm_form && (reg == SR(3, 3, 4, 2, 1) ||  /* DAIF */
                               reg == SR(3, 3, 14, 3, 0) || /* CNTV_TVAL_EL0 */
                               reg == SR(3, 3, 14, 3, 1) || /* CNTV_CTL_EL0 */
                               reg == SR(3, 3, 14, 3, 2) || /* CNTV_CVAL_EL0 */
                               reg == SR(3, 3, 14, 2, 0) || /* CNTP_TVAL_EL0 */
                               reg == SR(3, 3, 14, 2, 1) || /* CNTP_CTL_EL0 */
                               reg == SR(3, 3, 14, 2, 2) || /* CNTP_CVAL_EL0 */
                               reg == SR(3, 0, 12, 12, 1) || /* ICC_EOIR1_EL1 */
                               reg == SR(3, 0, 12, 8, 1) ||  /* ICC_EOIR0_EL1 */
                               reg == SR(3, 0, 12, 11, 5) || /* ICC_SGI1R_EL1 */
                               reg == SR(3, 0, 4, 6, 0)))) { /* ICC_PMR_EL1 */
                /* An interrupt this let through or raised is taken before the next instruction. */
                put(e, 0xb9400000u | (HV_CPU_EXIT_REQ / 4) << 10 | 28 << 5 | 6); /* ldr w6, [x28, #exit_req] */
                put(e, 0x35000000u | 6);                                         /* cbnz w6, out of line */
                put_ool(e, (Ool){.kind = OOL_EXIT, .pc = pc + 4});
                return 0;
            }
            if (!imm_form && reg == SR(3, 0, 4, 2, 0) && (e->flags & HV_BLOCK_EL1) && !e->no_ijc) {
                /* MSR SPSel, Xt at EL1: bit 0 of Xt picks the next block's flags, so pick the
                   cache at run time (the immediate form knows it now). */
                int rt = insn & 0x1f, r = rt;
                if (rt != 31 && is_stolen(rt)) {
                    put(e, LDR_X(15, 28, slot_of(rt)));
                    r = 15;
                }
                uint32_t flags = e->flags, to_set = 0;
                if (rt != 31) {
                    to_set = e->n;
                    put(e, 0x37000000u | (uint32_t)r); /* tbnz xr, #0, set (patched below) */
                }
                for (int set = 0; set < (rt == 31 ? 1 : 2); set++) {
                    if (set) patch_branch(&e->w[to_set], (int64_t)e->n - to_set);
                    put_lit(e, 15, pc + 4);
                    e->flags = set ? flags | HV_BLOCK_SPX : flags & ~HV_BLOCK_SPX;
                    put_ijc_jump(e, 1);
                    e->flags = flags;
                }
                return 1;
            }
            /* TTBR0 (a process switch) and SCTLR carry on too: the indirect-branch
               cache reads the new salt at run time, and a change that matters to
               chained exits sets exit_req. */
            if (!imm_form && reg != SR(3, 0, 1, 0, 2) && reg != SR(3, 0, 4, 2, 3) && reg != SR(3, 0, 4, 2, 0) &&
                reg != SR(3, 0, 2, 0, 1) && reg != SR(3, 0, 2, 0, 2) && !e->no_ijc) {
                put_branch_exit(e, pc + 4, 0);
                return 1;
            }
#undef SR
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_SYS: {
        uint32_t crn = (insn >> 12) & 0xf, crm = (insn >> 8) & 0xf, op1 = (insn >> 16) & 7, op2 = (insn >> 5) & 7;
        /* Data-cache maintenance by VA or set/way: memory here is coherent, so
           there is nothing to do. DC ZVA writes memory and AT translates, so
           those still go to the helper. */
        int dc_zva = op1 == 3 && crm == 4 && op2 == 1;
        int at = crm == 8 || crm == 9;
        if (crn == 7 && crm != 1 && crm != 5 && !dc_zva && !at) return 0;
        if (dc_zva && !e->slow_mem && host_zva_is_64()) {
            translate_dc_zva(e, insn, pc);
            return 0;
        }
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && !hv_ic_ivau_drops()) return 0; /* IC IVAU: nothing to do, see there */
        if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1 && (e->flags & HV_BLOCK_EL1) && !e->slow_mem && e->m->main_ram) {
            translate_ic_ivau(e, insn, pc);
            return 0;
        }
        uint32_t sys_op = HV_OP_SYS;
        if ((e->flags & HV_BLOCK_EL1) && e->m->log < 3) {
            uint32_t fast_tag = 0;
            if (crn == 7 && crm == 8 && op1 == 0 && op2 <= 3) fast_tag = 4u + op2; /* AT S1E1R/W, S1E0R/W */
            else if (crn == 8 && op1 == 0 && crm == 3 && (op2 == 1 || op2 == 5)) fast_tag = 8; /* TLBI VAE1IS / VALE1IS */
            else if (crn == 8 && op1 == 0 && crm == 2 && (op2 == 1 || op2 == 5)) fast_tag = 10; /* TLBI RVAE1IS / RVALE1IS */
            if (fast_tag) {
                int rt = insn & 0x1f;
                if (rt == 31) put(e, 0xd2800007u); /* movz x7, #0 */
                else if (is_stolen(rt)) put(e, LDR_X(7, 28, slot_of(rt)));
                else put(e, MOV_X(7, rt));
                sys_op = HV_OP_SYS | (fast_tag << 8);
            }
        }
        put_helper(e, pc, insn, sys_op);
        /* DC and AT continue, and so does IC IVAU: invalidating code sets exit_req,
           so the block leaves at its next exit if it mattered. So do TLBIs: the
           helper leaves itself when one may cover the page this block runs from
           (see hv_helper). IC IALLU leaves. */
        if (crn == 7 && ((crm != 1 && crm != 5) || (op1 == 3 && crm == 5 && op2 == 1))) return 0;
        static int tlbi_leaves = -1; /* HV_TLBI_LEAVES: every TLBI ends its block, as before */
        if (tlbi_leaves < 0) tlbi_leaves = getenv("HV_TLBI_LEAVES") != NULL;
        if (crn == 8 && !e->no_ijc && !tlbi_leaves) return 0;
        put_exit(e, pc + 4);
        return 1;
    }
    case HV_INSN_BARRIER: {
        uint32_t op2 = (insn >> 5) & 7;
        if (op2 == 2) {
            put_helper(e, pc, insn, HV_OP_CLREX);
            return 0;
        }
        if (op2 == 6) { /* ISB: later instructions must see earlier system register writes */
            /* Writes that change how blocks are translated already left. What is
               left to synchronise is code invalidation, which sets exit_req: the
               chainable exit checks it. */
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0);
            return 1;
        }
        put(e, insn); /* DSB, DMB, SB */
        return 0;
    }
    case HV_INSN_WAIT:
        if (((insn >> 5) & 7) == 3 || ((insn >> 12) & 0xf) == 1) put_helper(e, pc, insn, HV_OP_WFI); /* WFI, WFIT, WFET */
        else { /* WFE: waiting for another CPU; the helper waits for the monitored word, then the block goes on */
            put_helper(e, pc, insn, HV_OP_WFE);
            if (e->no_ijc) put_exit(e, pc + 4);
            else put_branch_exit(e, pc + 4, 0); /* checks exit_req: the wait may have ended for a request */
            return 1;
        }
        put_exit(e, pc + 4);
        return 1;
    case HV_INSN_EXCEPTION: {
        static int no_fast_resume = -1;
        if (no_fast_resume < 0) no_fast_resume = getenv("HV_NO_FAST_RESUME") != NULL;
        uint32_t exc_op = HV_OP_EXCEPTION;
        if ((insn & 0xffe0001f) == 0xd4000001 && !(e->flags & HV_BLOCK_EL1) && !e->no_ijc &&
            !no_fast_resume && e->m->log < 2 && !e->m->trace)
            exc_op = HV_OP_EXCEPTION | (2u << 8);
        put_helper(e, pc, insn, exc_op);
        if ((insn & 0xffe0001f) == 0xd4000002 && (e->flags & HV_BLOCK_EL1)) return 0; /* HVC returns like a call */
        put_exit(e, pc + 4);
        return 1;
    }
    case HV_INSN_ERET: {
        static int no_fast_resume = -1;
        if (no_fast_resume < 0) no_fast_resume = getenv("HV_NO_FAST_RESUME") != NULL;
        uint32_t eret_op = HV_OP_ERET;
        if ((e->flags & HV_BLOCK_EL1) && !e->no_ijc && !no_fast_resume && e->m->log < 2 && !e->m->trace)
            eret_op = HV_OP_ERET | (3u << 8);
        put_helper(e, pc, insn, eret_op);
        put_exit(e, pc + 4);
        return 1;
    }
    case HV_INSN_UNDEFINED:
        put_helper(e, pc, insn, HV_OP_UNDEF);
        put_exit(e, pc + 4);
        return 1;
    }
    return 1;
}

static void patch_branch(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000) == B_OP) *w = (op & 0xfc000000) | (off & 0x3ffffff);
    else if ((op & 0x7e000000) == 0x36000000) *w = (op & ~(0x3fffu << 5)) | (uint32_t)(off & 0x3fff) << 5;
    else *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5; /* B.cond, CBZ, LDR literal */
}

/* The hot-part branch at `at` to the next cold word. TBZ and TBNZ reach only 32 KB, so they
   go through one word at the end of the hot part. */
static uint32_t link_site(Emit *e, uint32_t at) {
    if (!e->flat && (e->hot[at] & 0x7e000000) == 0x36000000) {
        uint32_t v = e->other_n;
        if (v < MAX_WORDS && (int64_t)v - (int64_t)at < 8192) {
            e->other_n = v + 1;
            e->hot[v] = B_OP;
            patch_branch(&e->hot[at], (int64_t)v - at);
            at = v;
        }
    }
    link_here(e, at, 0);
    return at;
}

/* Written in the cold part; branches back to hot (or cold, when emitted from a cold group copy). */
static void emit_ool(Emit *e) {
    int stats_on = e->m->stats_interval != 0;
    for (uint32_t i = 0; i < e->nool; i++) {
        uint32_t ool0 = e->n;
        Ool *o = &e->ool[i];
        int to_cold = o->in_cold;
        int refill = (o->kind == OOL_SLOW || o->kind == OOL_SYS || o->kind == OOL_GROUP) && o->rflags;
        uint32_t delta_join = o->join >= o->retry ? o->join - o->retry : 0;
        int no_spill = 1;
        for (int r = 0; r < o->nrestore; r++)
            if (!is_free(o->restore[r])) no_spill = 0;
        uint64_t insn_off = o->pc >= e->va ? o->pc - e->va : ~0ull;
        int va_canon = ((int64_t)(e->va << 16) >> 16) == (int64_t)e->va && !(e->va & 3);
        int rf_ok = refill && !(o->rflags & ~0x7ffu) &&
                    hv_mem_rflags_from_insn(o->insn, (o->rflags >> 1) & 3u) == o->rflags;
        int can_compact = o->kind == OOL_SLOW && rf_ok && !o->recheck && !o->reload && o->addr < 31 && no_spill &&
                          delta_join >= 1 && delta_join <= 15 && va_canon &&
                          insn_off != ~0ull && !(insn_off & 3) && (insn_off >> 2) < HV_MAX_BLOCK_INSNS &&
                          e->nmfix < MAX_OOL && e->m->cold_va != NULL;
        if (can_compact) {
            if (to_cold) link_here(e, o->at, 1);
            else link_site(e, o->at);
            uint32_t insn_idx = (uint32_t)(insn_off >> 2);
            uint32_t el_idx = (o->rflags >> 1) & 3u;
            /* Lhelper_mem_compact saves x0..x5,x8..x14,x16..x17 before calling C, so direct
               loads/stores using those base regs can set meta0 bit 0 and skip `mov x7, rn`. */
            int va_from_rn = o->addr != 7 && o->direct && o->addr <= 17 && !is_free(o->addr) &&
                             ((o->insn >> 5) & 31u) == o->addr;
            if (o->addr != 7 && !va_from_rn) put(e, MOV_X(7, o->addr));
            put(e, STR_X(30, 28, HV_CPU_X(30)));
            put_tramp(e, BL_OP, TRAMP_MEM_SLOW);
            uint32_t meta_at = e->n + 1;
            put(e, o->insn);
            put(e, (va_from_rn ? 1u : 0u) | (el_idx << 1) | (insn_idx << 3) | (delta_join << 10));
            e->mfix[e->nmfix].at = meta_at;
            e->mfix[e->nmfix].retry = o->retry;
            e->mfix[e->nmfix].cold = (uint8_t)(!e->flat);
            e->mfix[e->nmfix].retry_cold = (uint8_t)(to_cold && !e->flat);
            e->nmfix++;
            if (stats_on) e->m->stats.ool_words[2] += e->n - ool0;
            continue;
        }
        int nc_why = -1;
        if (stats_on && o->kind == OOL_SLOW) {
            if (!refill) nc_why = 0;
            else if (o->addr >= 31 || o->reload) nc_why = 1;
            else if (delta_join < 1 || delta_join > 15) nc_why = 2;
            else if (!rf_ok) nc_why = 3;
            else nc_why = 4;
        }
        uint32_t retry = o->retry;
        if (refill && ((!e->flat && !to_cold) || o->reload)) { /* the refill's way back counts words, so a word near it to go on from */
            retry = e->n;
            if (o->reload) put(e, LDR_X(o->reload - 1, 28, o->reload_slot)); /* the base the hot part did not load */
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->retry, to_cold);
        }
        uint32_t site_at = to_cold ? (link_here(e, o->at, 1), o->at) : link_site(e, o->at);
        uint32_t recheck_delta = (o->at + 1) - o->retry;
        int thunk_recheck = o->recheck && refill && !to_cold && o->t == 6 && o->u == 15 &&
                            o->addr != 6 && o->addr != 15 && recheck_delta >= 1 && recheck_delta <= 15 &&
                            e->n + 8 <= MAX_WORDS && (e->n + 8 - retry) < (1u << 13);
        if (o->recheck && !thunk_recheck) { /* fallback inline recheck when thunk encoding does not apply */
            put(e, 0xd1000400u | (uint32_t)o->t << 5 | (uint32_t)o->t); /* sub T, T, #1 */
            if (o->bytes == 1) {
                put(e, CBZ_X(o->t));
                plink(e, e->n - 1, 1, o->at + 1, to_cold);
            } else {
                put(e, CBNZ_X(o->t) | (4u << 5)); /* real TLB miss: skip to refill */
                put(e, 0x91000000u | (uint32_t)(o->bytes - 1) << 10 | (uint32_t)o->addr << 5 | (uint32_t)o->t); /* add T, addr, #(bytes-1) */
                put(e, 0x927c0000u | (uint32_t)o->t << 5 | (uint32_t)o->t); /* and T, T, #0x10: bit 4 stays 1 iff within page */
                put(e, CBNZ_X(o->t));
                plink(e, e->n - 1, 1, o->at + 1, to_cold);
            }
        }
        if (o->kind == OOL_GROUP) {
            if (!use_group_copy()) {
                uint64_t grp_pc = e->va + 4ull * e->grp[o->pc].first;
                if (refill && e->n + 8 <= MAX_WORDS && (e->n + 8 - retry) < (1u << 13)) {
                    /* Light TLB refill first; on page crossing/MMIO/fault enter.S exits straight
                       to run_loop with HV_EXIT_GROUP_SLOW (no SIMD save/restore, no group copy). */
                    if (o->addr != 7) put(e, MOV_X(7, o->addr));
                    unspill(e, o->restore, o->nrestore);
                    put_helper_refill(e, grp_pc, o->insn, 0x10u, o->rflags, retry);
                } else {
                    unspill(e, o->restore, o->nrestore);
                    put(e, STP_X(0, 1, 28, 0));
                    put_lit(e, 0, grp_pc);
                    put(e, STR_X(0, 28, HV_CPU_PC));
                    put(e, 0x52800000u | (HV_EXIT_GROUP_SLOW << 5) | 0u);
                    put(e, 0xb9000000u | (HV_CPU_REASON / 4) << 10 | 28 << 5 | 0u);
                    put(e, LDR_X(1, 28, HV_CPU_EXIT));
                    put(e, BR_X(1));
                }
                if (stats_on) e->m->stats.ool_words[1] += e->n - ool0;
                continue;
            }
            if (refill && e->n + 8 <= MAX_WORDS && (e->n + 8 - retry) < (1u << 13)) {
                /* Try light TLB refill first (98% of group misses); on success retry hot group
                   check; on page crossing/fault hv_helper_thunk returns here to run compact copy. */
                if (o->addr != 7) put(e, MOV_X(7, o->addr));
                unspill(e, o->restore, o->nrestore);
                put_helper_refill(e, 0, o->insn, 0, o->rflags, retry);
            } else {
                unspill(e, o->restore, o->nrestore);
            }
            put(e, B_OP);
            plink(e, e->n - 1, 1, e->grp[o->pc].copy_at, 1);
            if (stats_on) e->m->stats.ool_words[1] += e->n - ool0;
            continue;
        }
        if (refill) {
            /* A TLB miss: hv_helper_thunk tries the light refill first (x7 = the
               address; x7 is never a guest register) and, if it filled the TLB,
               comes back to run the access again; else it is the usual helper. */
            if (o->addr != 7) put(e, MOV_X(7, o->addr));
            unspill(e, o->restore, o->nrestore);
            uint32_t hop = (o->kind == OOL_SYS ? HV_OP_SYS : HV_OP_MEM) | (thunk_recheck ? recheck_delta << 4 : 0);
            put_helper_refill(e, o->pc, o->insn, hop, o->rflags, retry);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, to_cold);
            if (stats_on) {
                e->m->stats.ool_words[o->kind == OOL_SLOW ? 2 : 4] += e->n - ool0;
                if (nc_why >= 0) e->m->stats.ool_slow_nc[nc_why] += e->n - ool0;
            }
            continue;
        }
        unspill(e, o->restore, o->nrestore);
        if (o->kind == OOL_EXIT) {
            if (!o->plain) {
                /* Interrupt/exit_req check after MSR: must leave for the dispatcher, never chain. */
                put_exit(e, o->pc);
                if (stats_on) e->m->stats.ool_words[3] += e->n - ool0;
                continue;
            }
            e->cur_pc = o->site;
            put_branch_exit(e, o->pc, o->plain);
            /* With nothing to do on the way, chaining can take the hot part's own branch there:
               a taken branch that goes where it means to, like the guest's, in place of two. */
            if (e->site_direct && !o->nrestore && !to_cold && (e->flat || (e->hot[site_at] & 0x7e000000) != 0x36000000)) {
                e->site[e->nsite - 1].has_cond = 1;
                e->site[e->nsite - 1].cond_at = site_at;
            }
            if (stats_on) e->m->stats.ool_words[3] += e->n - ool0;
        } else if (o->kind == OOL_MSR) {
            put_helper(e, o->pc, o->insn, HV_OP_MSR);
            put_exit(e, o->pc + 4);
            if (stats_on) e->m->stats.ool_words[4] += e->n - ool0;
        } else {
            put_helper(e, o->pc, o->insn, o->kind == OOL_SYS ? HV_OP_SYS : o->kind == OOL_MRS ? HV_OP_MRS : HV_OP_MEM);
            put(e, B_OP);
            plink(e, e->n - 1, 1, o->join, to_cold);
            if (stats_on) {
                e->m->stats.ool_words[o->kind == OOL_SLOW ? 2 : 4] += e->n - ool0;
                if (nc_why >= 0) e->m->stats.ool_slow_nc[nc_why] += e->n - ool0;
            }
        }
    }
}

/* Find the groups (see Group) in the instructions a block may hold. Only
   instructions whose effect on general registers is plain are walked through:
   ALU and SIMD (writing at most Rd), PC-relative, PAC, prefetches and other
   loads and stores; anything else ends every group. */
static int group_op(const HvMemOp *op) {
    return (op->kind == HV_MEM_SINGLE || op->kind == HV_MEM_PAIR) && !op->align && !op->unpriv &&
           (op->mode == HV_ADDR_OFFSET || op->mode == HV_ADDR_PRE || op->mode == HV_ADDR_POST) &&
           (op->rn == 31 || !is_stolen(op->rn)) && op->bytes <= 64;
}

static uint32_t plan_groups(Emit *e, const uint32_t *code, uint32_t max, uint64_t va) {
    e->ngrp = 0;
    memset(e->gid, -1, sizeof e->gid);
    if (e->nogroup || e->slow_mem) return 0;
    int cur[32];
    int64_t delta[32];
    for (int r = 0; r < 32; r++) cur[r] = -1, delta[r] = 0;
    uint32_t read = 0;
#define KILL(r) (cur[(r) & 31] = -1)
    for (uint32_t i = 0; i < max && i < HV_MAX_BLOCK_INSNS; i++) {
        uint32_t insn = code[i];
        read = i + 1;
        if (i > 0 && (va + 4ull * i == e->m->stop_pc || va + 4ull * i == e->m->stop_pc2)) break;
        HvInsnKind kind = hv_classify(insn);
        if ((e->flags & HV_BLOCK_FPOFF) && kind != HV_INSN_UNDEFINED && is_fp_insn(insn)) break;
        if (kind == HV_INSN_COPY && (insn & 0xfffff01fu) == 0xd503201fu) continue; /* hints (NOP, BTI): no register */
        if (kind == HV_INSN_COPY || kind == HV_INSN_PCREL || kind == HV_INSN_LOAD_LITERAL) {
            KILL(insn);
            continue;
        }
        if (kind == HV_INSN_PAC) {
            KILL(insn), KILL(30), KILL(17), KILL(16);
            continue;
        }
        if (kind == HV_INSN_PREFETCH) continue;
        if (kind != HV_INSN_MEMORY) break;
        HvMemOp op;
        if (hv_mem_decode(insn, &op) != 0) break;
        if (group_op(&op)) {
            int b = op.rn;
            int64_t off = delta[b] + (op.mode == HV_ADDR_POST ? 0 : op.imm);
            Group *g = cur[b] >= 0 ? &e->grp[cur[b]] : NULL;
            if (g) {
                int64_t lo = off < g->lo ? off : g->lo, hi = off + op.bytes > g->hi ? off + op.bytes : g->hi;
                if (hi - lo > GROUP_SPAN || i - g->first > GROUP_INSNS) g = NULL;
                else {
                    g->lo = (int32_t)lo, g->hi = (int32_t)hi, g->last = (uint16_t)i, g->store |= op.store;
                    e->gid[i] = (int8_t)cur[b], e->grole[i] = 2, e->goff[i] = (int32_t)off;
                }
            }
            if (!g && e->ngrp < MAX_GROUPS) {
                cur[b] = (int)e->ngrp;
                delta[b] = 0;
                off = op.mode == HV_ADDR_POST ? 0 : op.imm;
                e->grp[e->ngrp++] = (Group){.lo = (int32_t)off, .hi = (int32_t)(off + op.bytes), .store = op.store,
                                            .base = (uint8_t)b, .first = (uint16_t)i, .last = (uint16_t)i};
                e->gid[i] = (int8_t)cur[b], e->grole[i] = 1, e->goff[i] = (int32_t)off;
            } else if (!g) {
                cur[b] = -1;
            }
            if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST) delta[b] += op.imm;
            if (op.load && !op.vec) {
                KILL(op.rt);
                if (op.kind == HV_MEM_PAIR) KILL(op.rt2);
            }
            continue;
        }
        /* Another load or store: what it may write. */
        if (op.load && !op.vec) KILL(op.rt), KILL(op.rt2);
        KILL(op.rs);
        if (op.kind == HV_MEM_CASP && op.rs < 30) KILL(op.rs + 1);
        if (op.mode == HV_ADDR_PRE || op.mode == HV_ADDR_POST || op.mode == HV_ADDR_REG) KILL(op.rn);
        if (op.kind == HV_MEM_VEC_MULTI || op.kind == HV_MEM_VEC_SINGLE) KILL(op.rn);
    }
#undef KILL
    /* A group needs a second access; then a slot of its own while it lives. */
    uint16_t slot_free[GROUP_SLOTS] = {0};
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        g->live = 0;
        if (g->last == g->first) continue;
        for (int s = 0; s < GROUP_SLOTS; s++)
            if (slot_free[s] <= g->first) {
                g->slot = (uint8_t)s, g->live = 1;
                slot_free[s] = (uint16_t)(g->last + 1);
                break;
            }
    }
    /* A failed group runs its instructions plain, through its last access and
       through every later-starting group that runs on past it (whose first
       access the plain copy then makes too). */
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live) continue;
        uint16_t end = g->last;
        for (int again = 1; again;) {
            again = 0;
            for (uint32_t j = 0; j < e->ngrp; j++) {
                Group *h = &e->grp[j];
                if (h->live && h->first > g->first && h->first <= end && h->last > end) end = h->last, again = 1;
            }
        }
        g->end = end;
    }
    return read;
}

/* After the block: each live group's plain fallback copy (reached when OOL_GROUP's
   light TLB refill refuses a cross-page group: keeping inline L1 TLB checks here
   avoids blowing up slow_mem on the in-page members of a cross-page group, while
   the actually cross-page member completes via try_fast_page_end_mem). */
static int emit_group_copies(Emit *e, const uint32_t *code, uint64_t va, uint32_t ntrans) {
    e->nogroup = 1;
    for (uint32_t k = 0; k < e->ngrp; k++) {
        Group *g = &e->grp[k];
        if (!g->live || g->first >= ntrans) continue;
        uint32_t end = g->end < ntrans ? g->end : ntrans - 1;
        g->copy_at = e->n;
        e->copy_live = 0; /* entered from the group's check out of line: x6, x7 and x15 hold nothing of the guest's */
        for (uint32_t i = g->first; i <= end; i++) {
            if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL || e->ntrel + 64 > MAX_RELS)
                return -1;
            e->cur_pc = va + 4ull * i;
            e->cur_i = i;
            e->u_prev = e->u_live = 0;
            e->a_prev = e->a_live = 0;
            if (translate_one(e, code[i], va + 4ull * i)) return -1; /* cannot happen: groups hold no block ends */
        }
        put(e, B_OP);
        plink(e, e->n - 1, 1, e->after[end], 0);
    }
    return 0;
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, int nogroup);

/* Emit the existing C HLE helper followed by the ordinary first-instruction
   fallback.  Used both as the slow path after an inline mem/string prefix and
   as the whole HLE block for routines without an inline fast path. */
static void emit_hle_helper_block(Emit *e, const uint32_t *code, uint64_t va, uint8_t hle_id,
                                  uint32_t *inline_words) {
    put_helper(e, va, code[0], HV_OP_HLE | ((HV_HLE_TAG_BASE + (uint32_t)hle_id) << 8));
    /* On status == 1 (bail), enter.S resumes at `b bail` with guest state untouched.
       On status == 0 (handled), enter.S skips this 1 word into put_return. */
    uint32_t to_bail = e->n;
    put(e, B_OP);
    put_return(e);
    *inline_words = e->n;
    if (!e->flat) cold_on(e);
    link_here(e, to_bail, 0);
    int bail_ended = translate_one(e, code[0], va);
    if (!bail_ended) put_branch_exit(e, va + 4, 1);
    if (!e->flat) cold_off(e);
}

int hv_translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    /* HV_GROUPS=1: group accesses (now without emit_group_copies unless HV_GROUP_COPY=1). */
    if (hv_knob[HV_K_GROUPS] && !(b->flags & HV_BLOCK_NOGROUP) && !hv_nogroup_marked(m, b->va) &&
        translate_emit(m, b, code, avail, 0) == 0) return 0;
    return translate_emit(m, b, code, avail, 1);
}

static int translate_emit(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail, int nogroup) {
    Emit *e = &E;
    e->n = e->other_n = e->npool = e->nfix = e->nool = e->nsite = e->nrel = e->ntrel = e->nmfix = 0;
    e->w = e->hot;
    e->in_cold = 0;
    e->flat = hv_knob[HV_K_TEST2];
    e->overflow = 0;
    e->flags = b->flags;
    e->slow_mem = m->slow_mem || hv_knob[HV_K_PREDSTAT]; /* HV_PREDSTAT (measuring): every access through hv_mem_emulate */
    e->page = b->va & ~((1ull << HV_TLB_PAGE_BITS) - 1);
    e->va = b->va;
    e->no_ijc = !m->chain;
    e->m = m;
    e->nogroup = nogroup;
    e->u_live = e->u_prev = 0;
    e->a_live = e->a_prev = 0;
    e->copy_live = 0;
    e->mem_live = 0;
    e->ngrp = 0;
    e->has_store = 0;
    e->has_slot_base = 0;
    e->slot_base_used = 0;
    e->slot_base = 0;
    e->tenured = m->jit_ring_on ? tl_ring_tenured : ((!m->jit_gen_on || hv_block_is_tenured(b)) ? 1 : 0);
    uint32_t smc_lo = 0, smc_hi = 0; /* bytes read before/after b->va that this translation depends on */

    /* No prologue: hv_enter, chained exits and the indirect-branch cache all
       enter with guest x0 and x1 live. */
    uint32_t max = avail < HV_MAX_BLOCK_INSNS ? avail : HV_MAX_BLOCK_INSNS;
    uint32_t i = 0;
    uint32_t inline_words = 0;
    uint8_t hle_id = 0;
    uint16_t hle_after = 0, hle_exit = 0;
    uint16_t hle_back = 0;
    uint32_t page_off_words = (uint32_t)((b->va & ((1ull << HV_TLB_PAGE_BITS) - 1)) / 4u);
    if (!(e->flags & HV_BLOCK_EL1) && !(e->flags & HV_BLOCK_FPOFF) && !(e->flags & HV_BLOCK_NOGROUP) && !e->slow_mem && !e->no_ijc &&
        !m->trace && m->log < 3 && hv_hle_enabled() &&
        hv_hle_match_ex(code, page_off_words, avail, &hle_id, &hle_after, &hle_exit, &hle_back)) {
        smc_lo = hle_back; /* the signature digest may cover bytes before the entry */
        smc_hi = hle_after > 64 ? hle_after : 64; /* inline HLE emits look a few words into the body */
        uint64_t end_va = b->va + hle_after;
        int blocked = (m->stop_pc && m->stop_pc >= b->va && m->stop_pc < end_va) ||
                      (m->stop_pc2 && m->stop_pc2 >= b->va && m->stop_pc2 < end_va);
        if (!blocked) {
            if (hv_hle_is_mem_inline(hle_id) && m->hle_rt && m->hle_rt_mem) {
                e->has_store = 1;
                e->cur_pc = b->va;
                e->cur_i = 0;
                emit_inline_mem_hle(e, hle_id);
                __atomic_add_fetch(&m->stats.hle_matched, 1, __ATOMIC_RELAXED);
                emit_hle_helper_block(e, code, b->va, hle_id, &inline_words);
                b->ninsns = 1;
                __atomic_add_fetch(&m->stats.hle_installed, 1, __ATOMIC_RELAXED);
                __atomic_add_fetch(&m->stats.hle_rt_mem_installed[hle_id], 1, __ATOMIC_RELAXED);
                goto finish_block;
            }
            if (hv_hle_is_inline(hle_id)) {
                e->has_store = 1;
                e->cur_pc = b->va;
                e->cur_i = 0;
                if (hle_id == HV_HLE_OBJC_MSGSEND && smc_hi < 256) smc_hi = 256;
                if (emit_inline_hle(e, hle_id, code, avail, b->va)) {
                    __atomic_add_fetch(&m->stats.hle_matched, 1, __ATOMIC_RELAXED);
                    __atomic_add_fetch(&m->stats.hle_installed, 1, __ATOMIC_RELAXED);
                    if (hle_id >= HV_HLE_OBJC_MSGSEND && hle_id <= HV_HLE_SWIFT_RELEASE)
                        __atomic_add_fetch(&m->stats.hle_rt_installed[hle_id - HV_HLE_OBJC_MSGSEND], 1, __ATOMIC_RELAXED);
                    /* Fall through: the prefix bails into the ordinary translation of the function. */
                }
            } else {
                __atomic_add_fetch(&m->stats.hle_matched, 1, __ATOMIC_RELAXED);
                e->cur_pc = b->va;
                e->cur_i = 0;
                emit_hle_helper_block(e, code, b->va, hle_id, &inline_words);
                b->ninsns = 1;
                __atomic_add_fetch(&m->stats.hle_installed, 1, __ATOMIC_RELAXED);
                goto finish_block;
            }
        }
    }
    {
        uint32_t plan_words = plan_groups(e, code, max, b->va);
        if (plan_words * 4 > smc_hi) smc_hi = plan_words * 4;
    }
    int ended = 0;
    while (i < max && !ended) {
        uint64_t pc = b->va + 4ull * i;
        if (i > 0 && (pc == m->stop_pc || pc == m->stop_pc2)) break; /* so the dispatcher sees stop_pc at a block start */
        if (i > 0 && hv_classify(code[i - 1]) == HV_INSN_BRANCH &&
            !(e->flags & HV_BLOCK_EL1) && !(e->flags & HV_BLOCK_FPOFF) && !(e->flags & HV_BLOCK_NOGROUP) && !e->slow_mem && !e->no_ijc &&
            !m->trace && m->log < 3 && hv_hle_enabled() &&
            hv_hle_match(code + i, page_off_words + i, avail - i, NULL, NULL, NULL))
            break; /* keep HLE function entries as block starts under HV_SUPERBLOCKS */
        e->cur_pc = pc;
        e->cur_i = i;
        e->u_prev = e->u_live, e->u_live = 0;
        e->a_prev = e->a_live, e->a_live = 0;
        uint32_t n0 = e->n;
        ended = translate_one(e, code[i], pc);
        if (m->stats_interval) {
            HvInsnKind k = hv_classify(code[i]);
            m->stats.kind_insns[k & 15]++;
            m->stats.kind_words[k & 15] += e->n - n0;
        }
        e->after[i] = e->n;
        i++;
        if (e->n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->other_n + WORDS_PER_INSN_MAX * 2 > MAX_WORDS || e->npool + 8 > MAX_LITS || e->nool + 4 > MAX_OOL || e->nrel + 256 > MAX_RELS || e->ntrel + 64 > MAX_RELS) break;
    }
    if (!ended) put_branch_exit(e, b->va + 4ull * i, 1);
    b->ninsns = i;
    if (i * 4 > smc_hi) smc_hi = i * 4;
    inline_words = e->n;
finish_block:
    cold_on(e);
    {
        uint64_t vaoff = b->va & ((1ull << HV_TLB_PAGE_BITS) - 1);
        uint32_t remain = (1u << HV_TLB_PAGE_BITS) - (uint32_t)vaoff;
        if (smc_hi > remain) smc_hi = remain;
        uint32_t lo = smc_lo < vaoff ? smc_lo : (uint32_t)vaoff;
        if (!smc_hi || lo + smc_hi > HV_SMC_FINE_BUDGET) {
            e->smc_chunks = ~0ull; /* over budget (a long HLE signature): the whole page is the dependency */
        } else {
            uint32_t a = (uint32_t)(vaoff - lo) >> 8;
            uint32_t z = (uint32_t)(vaoff + smc_hi - 1) >> 8;
            e->smc_chunks = (~0ull << a) & (~0ull >> (63 - z));
        }
    }
    uint32_t cold0 = e->n;
    if (!e->nogroup && use_group_copy() && e->ngrp && emit_group_copies(e, code, b->va, i) != 0) return -1;
    uint32_t gcopy_words = e->n - cold0;
    emit_ool(e);
    if (m->stats_interval) {
        m->stats.words_inline += inline_words;
        m->stats.words_ool += e->n - (e->flat ? inline_words : 0);
        m->stats.words_pool += e->npool * 2;
        m->stats.ool_words[0] += gcopy_words;
        m->stats.ool_words[5] += e->flat ? 0 : cold0;
    }

    /* Pool after the cold code, 8-byte aligned; both parts start 8-byte aligned. */
    if (e->n & 1) put(e, 0xd503201f);
    uint32_t pool_at = e->n;
    uint32_t ncold = e->n + e->npool * 2;
    cold_off(e);
    if (e->n & 1) put(e, 0xd503201f);
    if (e->flat) e->ncold = 0, e->nhot = ncold;
    else e->ncold = ncold, e->nhot = e->n;
    if (e->nhot > MAX_WORDS || e->ncold > MAX_WORDS || e->overflow) return -1;

    for (uint32_t k = 0; k < e->nfix; k++) {
        LitFix *f = &e->fix[k];
        plink(e, f->at, f->cold, pool_at + f->idx * 2, !e->flat);
    }

    e->pool_at = pool_at;
    return 0;
}

uint32_t hv_translate_last_words(void) { return E.flat ? E.pool_at : E.nhot; } /* hot words (no pool) of this thread's last block */
uint64_t hv_translate_smc_chunks(void) { return E.smc_chunks; }

/* A B, B.cond, CBZ or CBNZ now going off words away, if it reaches. 1 if it does. */
int hv_branch_retarget(uint32_t *w, int64_t off) {
    uint32_t op = *w;
    if ((op & 0x7c000000u) == B_OP) {
        if (off < -(1 << 25) || off >= (1 << 25)) return 0;
        *w = (op & 0xfc000000u) | (uint32_t)(off & 0x3ffffff);
        return 1;
    }
    if ((op & 0xff000010u) != 0x54000000u && (op & 0x7e000000u) != 0x34000000u)
        return 0; /* never touch a non-branch instruction */
    if (off < -(1 << 18) || off >= (1 << 18)) return 0;
    *w = (op & ~(0x7ffffu << 5)) | (uint32_t)(off & 0x7ffff) << 5;
    return 1;
}

/* Each CPU places code in its own 1 MB at a time, with a TRAMP_WORDS thunk trampoline table at the start. */
static __thread struct {
    HvMachine *m;
    uint64_t instance_id, gen;
    uint32_t part;
    uint32_t *tramp, *hot, *cold;
    uint32_t *tramp_xrel, *tramp_crel;
    uint32_t slot_base;
    uint8_t slot_base_set;
    uint32_t va_idx;
} chunks[2]; /* 0: nursery (young), 1: tenured (or single-gen) */

static void write_rel_tramp(HvMachine *m, uint32_t *dst, uint32_t slot_base) {
    /* Entry +0 (TRAMP_XJUMP_REL): set bit 31 (no carry since slot_base + delta < HV_MAX_SLOTS < 2^31).
       Entry +1 (TRAMP_CHAIN_REL): add chunk slot_base and jump to hv_chain_thunk. */
    uint32_t code[6] = {
        0x320100e7u,                                      /* orr  w7, w7, #0x80000000 */
        0x52800006u | ((slot_base & 0xffffu) << 5),       /* movz w6, #slot_base_lo16 */
        0x72a00006u | (((slot_base >> 16) & 0xffffu) << 5), /* movk w6, #slot_base_hi16, lsl #16 */
        0x0b0600e7u,                                      /* add  w7, w7, w6 */
        LDR_X(15, 28, HV_CPU_CHAIN_THUNK),
        BR_X(15),
    };
    hv_jit_write(&m->jit, dst, code, sizeof code);
    hv_jit_finish(&m->jit, dst, 6);
}

static int chunk_take(HvMachine *m, int tenured, uint32_t hot, uint32_t cold, int need_base, uint32_t slot_base, uint32_t **hot_at, uint32_t **cold_at, uint32_t **tramp_at, uint32_t *va_idx_out) {
    int gi = (m->jit_ring_on || m->jit_gen_on) ? (tenured ? 1 : 0) : 1;
    uint32_t part = m->jit_ring_on ? tl_ring_part : 0u;
    uint64_t gen = m->jit_ring_on ? tl_ring_part_gen
                 : gi ? __atomic_load_n(&m->jit_gen, __ATOMIC_SEQ_CST)
                      : __atomic_load_n(&m->nursery_gen, __ATOMIC_SEQ_CST);
    __typeof__(chunks[0]) *ch = &chunks[gi];
    size_t extra_tramp = (need_base && ch->m == m && ch->instance_id == m->instance_id && ch->part == part && ch->gen == gen &&
                          ch->hot && ch->slot_base_set && ch->slot_base != slot_base) ? 6u : 0u;
    if (ch->m != m || ch->instance_id != m->instance_id || ch->part != part || ch->gen != gen || !ch->hot ||
        (size_t)(ch->cold - ch->hot) < (size_t)hot + cold + extra_tramp) {
        size_t need = (size_t)hot + cold + TRAMP_WORDS;
        size_t gen_cap = m->jit_ring_on ? m->ring.part_words
                       : gi ? (m->jit.tenured_cap ? m->jit.tenured_cap : m->jit.capacity) : m->jit.nursery_cap;
        size_t want = JIT_CHUNK_WORDS;
        if (want > gen_cap) want = gen_cap;
        if (want < need) want = need;
        uint32_t *p = m->jit_ring_on ? hv_ring_reserve_part_chunk(m, (uint8_t)part, gen, want)
                                     : hv_jit_reserve_gen(&m->jit, want, gi);
        if (!p) {
            ch->hot = NULL;
            return -1;
        }
        static const uint32_t tramp[TRAMP_WORDS] = {
            LDR_X(15, 28, HV_CPU_HELPER_THUNK), BR_X(15),
            LDR_X(15, 28, HV_CPU_CHAIN_THUNK),  BR_X(15),
            LDR_X(15, 28, HV_CPU_XJUMP_THUNK),  BR_X(15),
            LDR_X(15, 28, HV_CPU_IJC_THUNK),    BR_X(15),
            LDR_X(6, 28, HV_CPU_EXIT_X15),      BR_X(6),
            LDR_X(6, 28, HV_CPU_RET_MISS),      BR_X(6),
            LDR_X(15, 28, HV_CPU_HELPER_THUNK), 0x910011efu, BR_X(15), 0xd503201fu, /* add x15, x15, #4; br x15; nop */
            0xd503201fu, 0xd503201fu, 0xd503201fu, 0xd503201fu, 0xd503201fu, 0xd503201fu, /* filled on first rel stub */
        };
        hv_jit_write(&m->jit, p, tramp, sizeof tramp);
        hv_jit_finish(&m->jit, p, TRAMP_WORDS);
        size_t actual_words = (want + 1) & ~(size_t)1;
        uint32_t *end = p + actual_words;
        uint32_t va_idx = ~0u;
        if (m->cold_va && actual_words <= HV_JIT_CHUNK_WORDS) {
            size_t off = (size_t)(p - m->jit.base);
            size_t idx = off / HV_JIT_CHUNK_WORDS;
            if (idx < m->cold_va_nchunks && off == idx * HV_JIT_CHUNK_WORDS) {
                va_idx = (uint32_t)idx;
                __atomic_store_n(&m->cold_va[va_idx].count, 0, __ATOMIC_RELAXED);
                __atomic_store_n(&m->cold_va[va_idx].end, end, __ATOMIC_RELEASE);
            }
        }
        uint32_t *hot0 = p + TRAMP_WORDS;
        uint32_t slab = (uint32_t)((size_t)(hot0 - m->jit.base) >> HV_JIT_SLAB_SHIFT);
        if (slab < HV_JIT_MAX_SLABS && want >= need + HV_RELAY_WORDS &&
            ((size_t)((hot0 + HV_RELAY_WORDS - 1) - m->jit.base) >> HV_JIT_SLAB_SHIFT) == slab &&
            !__atomic_load_n(&m->demote_relay_base[slab], __ATOMIC_ACQUIRE)) {
            uint32_t *expect = NULL;
            if (__atomic_compare_exchange_n(&m->demote_relay_base[slab], &expect, hot0, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
                hot0 += HV_RELAY_WORDS;
        }
        ch->m = m, ch->instance_id = m->instance_id, ch->part = part, ch->gen = gen;
        ch->tramp = p, ch->hot = hot0, ch->cold = end;
        ch->tramp_xrel = p + 16, ch->tramp_crel = p + 17;
        ch->slot_base = 0, ch->slot_base_set = 0;
        ch->va_idx = va_idx;
    }
    if (need_base) {
        if (!ch->slot_base_set) {
            write_rel_tramp(m, ch->tramp + 16, slot_base);
            ch->slot_base = slot_base;
            ch->slot_base_set = 1;
        } else if (ch->slot_base != slot_base) {
            ch->cold -= 6;
            write_rel_tramp(m, ch->cold, slot_base);
            ch->tramp_xrel = ch->cold;
            ch->tramp_crel = ch->cold + 1;
            ch->slot_base = slot_base;
        }
    }
    *hot_at = ch->hot;
    ch->hot += hot;
    ch->cold -= cold;
    *cold_at = ch->cold;
    *tramp_at = ch->tramp;
    *va_idx_out = ch->va_idx;
    return 0;
}

int hv_translate_place(HvMachine *m, HvBlock *b) {
    Emit *e = &E;
    uint32_t pad = hv_knob[HV_K_TEST1] & ~1u; /* HV_K1: words of nothing after each block's hot part, to see what density is worth */
    uint32_t *dst, *cold, *tramp, va_idx;
    int tenured = m->jit_ring_on ? tl_ring_tenured : ((!m->jit_gen_on || hv_block_is_tenured(b)) ? 1 : 0);
    if (chunk_take(m, tenured, e->nhot + pad, e->ncold, e->slot_base_used, e->slot_base, &dst, &cold, &tramp, &va_idx) != 0) return -1;
    for (uint32_t k = 0; k < e->nrel; k++) {
        uint32_t at = e->rel[k].at, target = e->rel[k].target;
        if (e->rel[k].from_cold) patch_branch(&e->cold[at], (dst + target) - (cold + at));
        else patch_branch(&e->hot[at], (cold + target) - (dst + at));
    }
    static const uint8_t tramp_off[TRAMP_COUNT] = {0, 2, 4, 6, 8, 10, 12, 16, 17};
    for (uint32_t k = 0; k < e->ntrel; k++) {
        uint32_t at = e->trel[k].at;
        int is_cold = e->trel[k].cold;
        uint8_t kind = e->trel[k].kind;
        uint32_t *tptr = kind == TRAMP_XJUMP_REL ? chunks[tenured].tramp_xrel :
                         kind == TRAMP_CHAIN_REL ? chunks[tenured].tramp_crel :
                         tramp + tramp_off[kind];
        patch_branch(&(is_cold ? e->cold : e->hot)[at], tptr - ((is_cold ? cold : dst) + at));
    }
    for (uint32_t k = 0; k < e->nmfix; k++) {
        uint32_t *meta_dst = e->mfix[k].cold ? cold : dst;
        uint32_t *meta_buf = e->mfix[k].cold ? e->cold : e->hot;
        uint32_t *retry_ptr = (e->mfix[k].retry_cold ? cold : dst) + e->mfix[k].retry;
        uint32_t *resume_ptr = meta_dst + e->mfix[k].at + 1;
        int64_t back_retry = resume_ptr - retry_ptr;
        if (back_retry <= 0 || back_retry > (1 << 18)) return -1;
        meta_buf[e->mfix[k].at] = (meta_buf[e->mfix[k].at] & 0x3fffu) | ((uint32_t)(back_retry - 1) << 14);
    }
    if (e->nmfix) {
        if (va_idx == ~0u || !m->cold_va || ((int64_t)(b->va << 16) >> 16) != (int64_t)b->va || (b->va & 3))
            return -1;
        HvColdVaChunk *vc = &m->cold_va[va_idx];
        uint32_t cnt = vc->count;
        if (cnt >= HV_COLD_VA_SLAB * HV_COLD_VA_SLABS) return -1;
        uint32_t si = cnt / HV_COLD_VA_SLAB;
        if (!vc->slabs[si]) {
            vc->slabs[si] = calloc(HV_COLD_VA_SLAB, sizeof *vc->slabs[si]);
            if (!vc->slabs[si]) return -1;
        }
        uint64_t end_off = (uint64_t)(vc->end - cold);
        if (!end_off || end_off > HV_JIT_CHUNK_WORDS) return -1;
        vc->slabs[si][cnt % HV_COLD_VA_SLAB] = ((end_off - 1) << 46) | ((b->va >> 2) & ((1ull << 46) - 1));
        __atomic_store_n(&vc->count, cnt + 1, __ATOMIC_RELEASE);
    }
    /* Exits in the page to blocks that exist already (or back to this one's
       start) are chained now, in the copy about to be written: no trip through
       the dispatcher to do it. As chain() does for the rest. */
    for (uint32_t k = 0; k < e->nsite && !m->trace; k++) { /* tracing logs every block entry */
        uint32_t slot = e->site[k].slot;
        uint64_t t = e->site[k].target;
        if (hv_slot_is_xpage(m, slot) || e->site[k].flags != b->flags || t == m->stop_pc || t == m->stop_pc2) continue; /* the dispatcher stops there */
        const uint32_t *code = NULL;
        if (t == b->va) code = dst;
        else {
            uint64_t pa = (b->pa & ~((1ull << HV_TLB_PAGE_BITS) - 1)) | (t & ((1ull << HV_TLB_PAGE_BITS) - 1));
            HvBlock *tb = hv_block_find(m, hv_block_hash(t, pa, b->flags), t, pa, b->flags, b->gen);
            /* Safe across CPUs: tb was published with release after its ic ivau + dsb ish, and our
               block will execute hv_jit_finish2 (dsb ish + isb) before running or being published.
               One-way chaining in 2-gen mode; in ring mode record cross-part incoming ref bit. */
            if (tb) {
                if (m->jit_ring_on) {
                    code = hv_block_code(m, tb);
                    uint32_t dst_p = hv_ring_part_of_code(m, code);
                    if (dst_p < m->ring.nparts && tl_ring_part < m->ring.nparts && dst_p != tl_ring_part)
                        hv_ring_record_in_edge(m, dst_p, tl_ring_part, slot);
                } else if (!m->jit_gen_on || !tenured || hv_block_is_tenured(tb)) {
                    code = hv_block_code(m, tb);
                }
            }
        }
        if (!code) continue;
        m->slots[slot] = (uint64_t)(uintptr_t)code;
        uint32_t at = e->site[k].at;
        int64_t off = code - ((e->site[k].cold ? cold : dst) + at);
        if (off >= -(1 << 25) && off < (1 << 25)) (e->site[k].cold ? e->cold : e->hot)[at] = 0x14000000u | (uint32_t)(off & 0x3ffffff);
        if (e->site[k].has_cond) hv_branch_retarget(&e->hot[e->site[k].cond_at], code - (dst + e->site[k].cond_at));
        if (m->stats_interval) m->stats.chained_early++;
    }
    if (e->flat) {
        hv_jit_write(&m->jit, dst, e->hot, e->pool_at * 4);
        hv_jit_write(&m->jit, dst + e->pool_at, e->pool, e->npool * 8);
    } else {
        hv_jit_write(&m->jit, dst, e->hot, e->nhot * 4);
        hv_jit_write(&m->jit, cold, e->cold, e->pool_at * 4);
        hv_jit_write(&m->jit, cold + e->pool_at, e->pool, e->npool * 8);
    }
    hv_jit_finish2(&m->jit, dst, e->nhot, e->flat ? NULL : cold, e->flat ? 0 : e->ncold); /* one wait for both parts */
    hv_block_set_code(b, m, dst);
    for (uint32_t k = 0; k < e->nsite; k++) {
        uint32_t slot = e->site[k].slot;
        if (hv_jit_metadata_set(m, &m->slot_site, slot, (e->site[k].cold ? cold : dst) + e->site[k].at) != 0 ||
            hv_jit_metadata_set(m, &m->slot_stub, slot, (e->site[k].stub_cold ? cold : dst) + e->site[k].stub) != 0 ||
            hv_jit_metadata_set(m, &m->slot_cond, slot, e->site[k].has_cond ? dst + e->site[k].cond_at : NULL) != 0)
            return -1;
    }
    return 0;
}

int hv_translate_block(HvMachine *m, HvBlock *b, const uint32_t *code, uint32_t avail) {
    if (hv_translate_emit(m, b, code, avail) != 0) return -1;
    return hv_translate_place(m, b);
}
