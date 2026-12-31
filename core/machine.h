#ifndef HENGEVM_MACHINE_H
#define HENGEVM_MACHINE_H

#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "cpu.h"
#include "jit_region.h"

typedef struct HvJitMetadata {
    void *entries;
} HvJitMetadata;

/* Guest physical memory: RAM regions backed by host memory, and MMIO regions
   handled by device callbacks. The fast path only ever sees RAM. */
typedef struct HvRam {
    uint64_t pa, size;
    uint8_t *host;
    int readonly;
    uint8_t *code_pages; /* one byte per 16 KB page: a translated block came from here (2^pages_log2 of them) */
    uint8_t *tenured_code_pages; /* generational JIT: pages holding at least one live tenured block */
    uint32_t pages_log2;
    uint32_t *page_gen;  /* per page: bumped to invalidate the blocks translated from it */
    /* HV_SMC_FINE: one bit per 256-byte chunk of the 16 KB page that some translated block depends on.
       A store into a code page in another chunk (a literal pool, a mutable word sharing the page)
       keeps its translations; a store that touches a marked chunk still invalidates the page. */
    uint64_t *smc_mask;
    uint64_t *tenured_smc_mask; /* generational JIT: chunks depended on by live tenured blocks */
    /* Per page: translations in flight. While nonzero a write must invalidate conservatively,
       because the chunks of the block being made are not in smc_mask yet. */
    uint16_t *xlating;
    /* Per page and CPU: up to three TLB entries (slot << 2 | table, plus 1;
       16 bits each) that mapped the page writable, or HV_WHINT_MANY when there
       were more. When the page becomes code only those are dropped, not a whole
       TLB scanned. */
    uint64_t *whint;     /* CPU-major: whint[cpu * npages + page], so CPUs filling the same pages write their own lines */
    /* Per page: up to two VA pages (| 2) its blocks have been cached as branch targets under since its code last
       changed; 0 none, 3 more than two (all user), ~0 more than two (including kernel). So a code change drops
       just those cached targets (hv_invalidate_code) without nuking both halves on JSC dual-mapped/recycled pages. */
    uint64_t *ijc_va;
    uint64_t *ijc_va2;
    /* Per page: the exits from other pages chained into it (an xslot id + 1, 0 none), listed through HvXSlot.xnext,
       so its code changing unchains just those (it scanned every such exit, under the translation lock: 2.3% of the
       phone's busy time at a login, and the other CPUs waited for the lock). */
    uint32_t *xhead;
    uint32_t *young_xhead; /* generational JIT: young cross-page exits targeting this page (O(1) clear on minor flush) */
    size_t npages;
    uint64_t *code_hash; /* HV_CODE_CHECK (debugging): each code page's contents when it became code */
} HvRam;

typedef struct HvMmio {
    uint64_t pa, size;
    void *opaque;
    uint64_t (*read)(void *opaque, uint64_t off, unsigned size);
    void (*write)(void *opaque, uint64_t off, uint64_t val, unsigned size);
    const char *name;
    int self_locked;     /* the device takes its own lock (the GIC): no device lock around it */
} HvMmio;

typedef struct HvBlock {
    uint64_t va, pa;
    struct HvBlock *next;
    uint32_t gen;        /* page_gen of its page when translated */
    uint32_t ninsns;
    uint32_t jit_gen;    /* full flushes when it was made */
    uint32_t pg;         /* page index within HvRam (up to 64 TB at 16 KB pages) */
    uint32_t code_off;   /* word offset from m->jit.base (up to 16 GB JIT) */
    uint16_t flags;      /* HV_BLOCK_* state the translation depends on */
    uint16_t maker;      /* low 8 bits: CPU index + 1 (0: tests); high 8 bits: HvRam index */
} HvBlock;
_Static_assert(sizeof(HvBlock) == 48, "HvBlock size");

#define HV_BLOCK_EL1   1u        /* translated for EL1 (selects tlb[1]) */
#define HV_BLOCK_FPOFF 2u        /* CPACR_EL1.FPEN traps FP/SIMD at this EL */
#define HV_BLOCK_SPX   4u        /* EL1 with SPSel = 1 (SP_EL1 in use, SP_EL0 banked) */
#define HV_BLOCK_PAN   8u        /* EL1 with PSTATE.PAN set (selects TLB table 2) */
#define HV_BLOCK_NOGROUP 16u     /* fallback block without HV_GROUPS (outside IJC_TABLES mask) */

_Static_assert((HV_BLOCK_EL1 | HV_BLOCK_FPOFF | HV_BLOCK_SPX | HV_BLOCK_PAN | HV_BLOCK_NOGROUP) <= UINT16_MAX, "HvBlock.flags width");

#define HV_BLOCK_TENURED_BIT 0x8000u /* in HvBlock.maker: block lives in the tenured JIT generation */
#define HV_FLUSH_MAJOR 1 /* flush_pending bit: drop both generations (default for external callers setting = 1) */
#define HV_FLUSH_MINOR 2 /* flush_pending bit: drop nursery only, preserving tenured blocks */
#define HV_FLUSH_RING  4 /* flush_pending bit: evict one ring part (stambha ring) */
#define HV_EVICTED_FILTER_BYTES (1u << 20) /* 1 MB (8M bits, k=2) filter of recently evicted young blocks */

#define HV_RING_MAX_PARTS     64u
#define HV_RING_YOUNG         0u
#define HV_RING_TENURED       1u
#define HV_RING_FREE          0u
#define HV_RING_OPEN          1u
#define HV_RING_FULL          2u
#define HV_RING_AGE_TURNS     4u
#define HV_RING_HOLE_QUARTERS 3u
#define HV_RING_HOLE_BLOCKS   64u
#define HV_RING_IN_SLOTS_MAX  (1u << 18) /* 262144 entries (1 MiB) cap per part; overflow falls back to in_refs */
#define HV_CHURN_BITS         20u /* 1M x 4 B = 4 MiB direct-mapped ghost table */
#define HV_CHURN_SIZE         (1u << HV_CHURN_BITS)
#define HV_CHURN_RING         0u
#define HV_CHURN_SMC          1u
#define HV_CHURN_SLOT         2u
#define HV_CHURN_OTHER        3u

typedef struct HvRingPart {
    uint8_t  state;        /* HV_RING_FREE / OPEN / FULL */
    uint8_t  gen_kind;     /* HV_RING_YOUNG / HV_RING_TENURED */
    uint32_t used;         /* instructions reserved from [p * part_words, +part_words) */
    uint32_t nblocks;      /* blocks in [p * blk_stride, +blk_stride) */
    uint32_t nslots;       /* slots in [p * slot_stride, +slot_stride) */
    uint32_t dead_blocks;  /* stale (IC IVAU / SMC) blocks detected in this part */
    uint32_t open_seq;     /* ring_seq when opened (AGE_TURNS) */
    uint32_t full_seq;     /* ring_seq when closed */
    uint64_t entries;      /* lookup hits into this part since last tenured pick */
    uint64_t part_gen;     /* bumped each time this part is opened or evicted */
    uint64_t in_refs;      /* bitmask of parts (src_p) that have chained into this part */
    uint32_t in_lock;      /* spinlock guarding in_slots / in_overflow */
    uint8_t  in_overflow;  /* 1 if in_slots hit cap or OOM -> Step 2 falls back to in_refs scan */
    uint32_t *in_slots;    /* dynamic list of caller slots from other parts chained into this part */
    uint32_t n_in_slots, in_slots_cap;
    uint32_t *xids;        /* dynamic list of xslot xids owned by slots in this part */
    uint32_t nxids, xids_cap;
    uint32_t reuse_blk_hi, reuse_slot_hi; /* MADV_FREE_REUSE high-water mark relative to part base */
} HvRingPart;

typedef struct HvRing {
    uint32_t nparts;
    uint32_t part_chunks;  /* 1 MiB chunks per part */
    uint32_t part_words;   /* instructions per part */
    uint32_t blk_stride;   /* blocks per part (multiple of 32) */
    uint32_t slot_stride;  /* slots per part (2 * blk_stride, multiple of 64) */
    uint32_t young_parts;  /* target young share of parts */
    uint8_t  open_part[2]; /* HV_RING_YOUNG, HV_RING_TENURED; 0xff = none open */
    uint32_t ring_seq;     /* monotonic sequence incremented on part close/evict */
    HvRingPart parts[HV_RING_MAX_PARTS];
} HvRing;

#define HV_MAX_RAM 8
_Static_assert(HV_MAX_RAM <= 127, "HvBlock ram index width (bit 15 reserved for HV_BLOCK_TENURED_BIT)");
#define HV_MAX_MMIO 48
#define HV_BLOCK_HASH_BITS 21
#define HV_BLOCK_HASH (1 << HV_BLOCK_HASH_BITS) /* 2M buckets (16 MB): keeps load factor ~0.7–0.9 at 384 MB JIT */
#define HV_YOUNG_BLOCK_HASH_BITS 19
#define HV_YOUNG_BLOCK_HASH (1 << HV_YOUNG_BLOCK_HASH_BITS) /* 512K buckets (4 MB): O(1) memset on minor flush */
#define HV_JC_BITS 16
#define HV_MAX_BLOCKS (3 << 20) /* a macOS boot runs well over a million distinct blocks; a full flush retranslates them all */
#define HV_PROF_RING (1 << 16)
#define HV_MAX_SLOTS (6 << 20)  /* chainable exits: about two per block */
_Static_assert(HV_MAX_SLOTS < (1u << 31), "slot_index bit 31 flags xjump in hv_chain_thunk");

/* Counters for --stats: where the time goes. */
typedef struct HvStats {
    uint64_t blocks, translations, block_flushes;
    uint64_t minor_flushes, major_flushes, promoted_blocks, minor_dropped_blocks;
    uint64_t ring_evicts, ring_evict_hole, ring_evict_age, ring_evict_young, ring_evict_lru;
    uint64_t churn_again[4], churn_overwritten;
    uint64_t flush_smc, flush_ic, flush_full;  /* why translations were dropped */
    uint64_t flush_cause[6];                   /* jit_cap, max_blocks, emit_fail, place_fail, other_pending, emit_single */
    uint64_t smc_fine_skips, smc_fine_hits, smc_xlate_races, smc_race_bails; /* HV_SMC_FINE: writes skipped, hits, races retried, retry-limit bails (no full flush) */
    struct { uint64_t pa_chunk, pc, mask, hits; uint8_t el; } smc_skip_at[8]; /* sampled top skipped code-page writes per stats interval */
    uint64_t chained, ijc_fills, ijc_resets;
    uint64_t xchained;
    uint64_t kick_src[5];     /* exit_req set by: a request (TLBI), hv_cpu_wake, kick_all, hv_machine_wake, the CPU itself */        /* of them, exits to another page (TLB-checked) */
    uint64_t syncs, sync_ticks;        /* TLBI acks waited for, and host ticks spent waiting */
    uint64_t sync_len[4], sync_len_ticks[4]; /* those waits by length: under 10 us, 100 us, 1 ms, longer */
    uint64_t sync_probe[4];            /* a wait 100 us long looks at the other CPU: thread off a core, on one, mid walk, mid cache fill */
    uint64_t sync_phase[6];            /* a wait 1 ms long: the other CPU running (guest code or dispatcher), translating, in a helper,
                                          waiting for acks itself, at the flush barrier; or its thread off a core */
    uint64_t dev_waits, dev_wait_ticks; /* device lock taken while another CPU held it */
    uint64_t tr_waits, tr_wait_ticks;   /* translation lock likewise */
    uint64_t words_inline, words_ool, words_pool; /* translated code size by part */
    uint64_t ool_words[6];    /* cold code words: group_copy, ool_group, ool_slow, ool_exit, ool_sys/mrs/msr, inline_cold */
    uint64_t icold_words[4];  /* inline_cold split: branch_stub, ijc_miss, ret_miss, hoist */
    uint64_t ool_slow_nc[5];  /* non-compact ool_slow words: no_refill, addr_or_reload, delta_join, rflags_mismatch, other */
    uint64_t group_slow_exits;/* OOL_GROUP fallbacks dispatched without emit_group_copies */
    uint64_t group_slow_why[5]; /* cross_page, last_15B, walk_fault, tag_invalid, no_refill */
    uint64_t group_demoted[3];  /* hot GROUP_SLOW blocks demoted: direct B-patched, relay B-patched (>128MB), hash-only */
    struct { uint64_t pc, hits; uint16_t span; uint8_t why, el; } group_slow_at[8];
    uint64_t refills;
    uint64_t l1_l2_hits;      /* L1 Micro-TLB misses satisfied from L2 without a page-table walk */
    uint64_t ijc_light;       /* branch-cache misses resolved without the dispatcher (hv_ijc_resolve) */         /* TLB misses filled by the light path (hv_tlb_refill) */
    uint64_t stash_saves, stash_hits, stash_entries; /* user TLB entries kept across process switches */
    uint64_t code_protects;   /* pages that became code (every CPU's TLB scanned for writable entries) */
    uint64_t tlb_miss_kind[4]; /* TLB misses: EL0 empty, EL0 other page there, EL1 empty, EL1 other page there */
    uint64_t shared_keeps, shared_kept, shared_bad; /* HV_SHARED_KEEP: switches that kept shared-table entries live, entries kept, checks that found one stale */
    uint64_t shared_stash_restores, shared_stash_entries; /* Shared TLB stash: switches restored across kernel/idle, entries restored */
    uint64_t shared_ijc_hits, shared_ijc_misses;    /* HV_SHARED_IJC: switches that used shared_cid vs fell back to private salt */
    uint64_t shared_ijc_priv_skips, shared_ijc_range_drops; /* HV_SHARED_IJC: fills skipped due to priv[], groups dropped by range TLBI */
    uint64_t sr_flush_skipped; /* local switch-path TLBI RVAAE1 [0x180000000, 0x300000000) skipped */
    uint64_t stash_stale;     /* process switches that found the stash dropped by a TLBI meanwhile */
    uint64_t slow_why[6];
    uint64_t small_pages;     /* of the TLB misses above: the guest maps the page with a granule under 16 KB (4 KB), which the TLB cannot hold */
    struct { uint64_t mb, n; } small_at[8]; /* where (VA >> 20, bit 0 = EL1) the first 8 such regions were */     /* slow accesses by cause: MMIO, code-page write, page end, TLB miss, other, TLB entry there but mismatched */
    uint64_t slow_kind[12];   /* hv_mem_emulate calls by HV_MEM_* kind */
    uint64_t light_kind[4];
    uint64_t light_fail[4];
    uint64_t light_walks;
    uint64_t fast_resumes;
    uint64_t fr_fail[5];    /* SVCs and ERETs that went to their block without the dispatcher */
    uint64_t protect_kind[3]; /* a page becoming code, per CPU: not mapped writable, one entry, scan */
    uint64_t light_region[2]; /* user light fills: in the shared region (0x18..0x28 << 28), elsewhere */
    uint64_t chained_early;   /* exits chained as their block was placed */
    uint64_t wfe_waits;       /* WFEs that waited on the monitored word in place */
    uint64_t kind_insns[16], kind_words[16]; /* --stats: inline words by instruction kind (HvInsnKind), as translated */
    uint64_t posted_kind[4];
    uint64_t race_kind[3];    /* remote drops that raced: walk under way, cache fill under way, either during the drop */
    uint64_t race_other_page; /* HV_WALK_LOG: drops not counted as raced, the walks meanwhile being of other pages */  /* TLBIs other CPUs had to do themselves: a page or small range that raced, a big range, the rest (ASID, all) */
    uint64_t range_spared;    /* big user-range TLBIs that needed no cached targets dropped */
    uint64_t code_ijc[3];     /* code changes: no cached target into the page, its VA page's targets dropped, all dropped (HV_IJC_PAGES) */
    uint64_t ijc_reset_kind[4]; /* whole branch-cache drops: user half, kernel half, one process's by TLBI ASID, one process's by a range of 64 MB or more */
    uint64_t kernel_ranges;   /* big kernel-range TLBIs, dropped by range rather than with everything */
    uint64_t tlb_range_flushes; /* and that dropped only the TLB entries in the range */     /* of hv_ijc_resolve's lookups, ones that walked for the target page */   /* hv_ijc_resolve could not: chaining off/odd target, filters full, no TLB entry, block not made yet */   /* the same for hv_ijc_resolve's fills */
    uint64_t fill_kind[4];    /* ijc fills into an empty slot, over another live salt, over the same salt, over a dead salt */
    uint64_t ijc_dead_w0[2];  /* hv_ijc_fill saw dead way-0: [0] way-1 empty, [1] kept non-empty way-1 */
    uint64_t reset5_why[4];   /* reset_why[5] causes: [0] drop_va nlog, [1] drop_range nlog, [2] range>4096/no-asid, [3] range hits>64 */
    uint64_t flush_why[8];
    uint64_t flush_after_switch[4];
    uint64_t flush_checked, flush_check_entries, flush_check_bad, flush_check_af; /* HV_SWITCH_FLUSH=2: flushes checked, entries walked, out of date (the flush was done), only the access flag */
    uint64_t flush_skipped;   /* TLBI all here right after a process switch, left out (HV_SWITCH_FLUSH=1) */
    uint64_t flush_skipped_late; /* of them, 20-200 us after the switch at a PC seen within 20 us of one (HV_SWITCH_FLUSH=3) */ /* TLBI all here, by time since this CPU's last TTBR0 change: <2 us, <20 us, <200 us, later */
    struct { uint64_t pc, n; } flush_pc[8]; /* where TLBI all here comes from (first 8 PCs seen) */    /* whole-TLB flushes: TLBI all (local), TLBI all (shared), SCTLR, TTBR1, TCR, MAIR, range of everything, requests overflowed */
    uint64_t reset_why[8];    /* cache drops: full flush, TLBI by ASID, TLBI user VA, TLBI kernel VA, code change, user VA in every ASID (whole user half), keyed filter full, big user range */
    uint64_t why[6];          /* dispatcher entries by cause: chain fill, kick, exception/sysreg, interrupt, cached target, cache miss */
    uint64_t miss_kind[7];    /* cache misses by the branch that missed: RET, BR/BLR, B/BL, conditional, MSR, other, unknown */
    uint64_t recent[16];      /* debugging: the last blocks the dispatcher entered (pc | el) */
    struct { uint64_t from, to, spsr; uint32_t kind, el; } elchg[16]; /* debugging: last exception entries (kind = type) and ERETs (kind 9) */
    uint32_t nelchg;
    uint64_t nrecent;
    uint64_t translate_ticks, translated_insns, translated_words; /* time spent translating, guest and host code size */
    uint64_t retrans_va, retrans_vapa; /* translations of a VA (and VA+PA) translated before: diagnostics */
    uint64_t helper[12];      /* by HV_OP_* */
    uint64_t hle_matched, hle_installed, hle_hits, hle_bails, hle_hits_id[48]; /* HV_HLE counters (>= HV_HLE_COUNT) */
    uint64_t hle_rt_installed[5]; /* translator-native ObjC/Swift fast paths installed */
    uint64_t hle_rt_mem_installed[5]; /* translator-native mem/string inline fast paths installed */
    uint64_t rt_bail_why[5][8];   /* HV_HLE_RT_STATS: per-reason bail counts for msgSend/objc_rr/swift_rr */
    struct { uint64_t isa, aux, obj, lr; } rt_bail_samp[4][16]; /* sampled retain/release raw_isa (and no_drr with HV_HLE_RT_STATS) */
    uint64_t rt_noop_cls[2][8]; /* learned dyld shared-cache raw_isa classes whose retain(0)/release(1) IMP is bare RET */
    uint64_t rt_noop_last_t, rt_noop_verify_t; /* mach_absolute_time throttles for stats-independent learning/re-verification */
    uint64_t tlb_flushes, fetch_walks, exceptions, interrupts;
    uint64_t wfi, wfi_ticks;  /* WFI exits, host ticks spent asleep */
} HvStats;

#define HV_MAX_CPUS 8
_Static_assert(HV_MAX_CPUS <= 255, "HvBlock.maker width");
#define HV_WHINT_MANY (1ull << 63) /* whint: more than three; else up to three TLB codes + 1, 16 bits each */

/* What each CPU has to itself and keeps across hv_cpu_reset (tests copy HvCpu
   structs around, so it lives here, by CPU index): its indirect-branch cache and
   the filters for dropping entries from it, the front cache of blocks, its
   interrupt lines and its wakeup. */
/* A process's user TLB entries, put aside when it is switched out (TTBR0 now
   names another address space) and put back when it comes back, as a TLB
   tagged by ASID keeps them. Any TLBI that could touch the address space
   (here or from another CPU) bumps gen; a stash whose gen moved is dropped. */
#define HV_STASHES 64
#define HV_STASH_CAP 1024
#define HV_STASH_BLOOM_WORDS 64 /* 4096-bit page filter (~12% false pos at 894 entries, k=2) */
typedef struct HvTlbStash {
    uint64_t ttbr0;      /* the address space (0: empty); read by other CPUs */
    uint32_t gen;        /* bumped by TLBIs (atomic) */
    uint32_t saved_gen;  /* gen when the entries were saved */
    uint32_t n;
    uint64_t used;       /* for replacing the least recently saved */
    uint16_t *slot;      /* slot << 2 | table, as user_fills */
    HvTlbEntry *ent;
    uint64_t pg_bloom[HV_STASH_BLOOM_WORDS];
} HvTlbStash;

typedef struct HvPerCpu {
    /* Interrupt lines into this CPU, driven by the GIC. First and together:
       translated code reads both with one load (HvCpu.lines_ptr). */
    int irq_line, fiq_line;
    uint64_t *ijc;           /* indirect-branch cache tables (cpu->ijc points here) */
    uint64_t ijc_pages[2][1024]; /* hashed bitmap of the user pages any process cached targets in (for all-ASID TLBIs) */
    /* Hashed bitmap of (page, salt) pairs with cached targets: a TLBI for one
       address space drops its entries only if that address space cached
       something in the page. A new salt makes old bits meaningless, so this is
       only cleared (with the whole cache) when it gets an eighth full. */
    uint64_t ijc_keyed[1 << 14];
    uint32_t ijc_keyed_count;
    uint32_t ijc_tables_used; /* bit per flags value whose table was ever filled */
    /* Exactly which (user id, user page) pairs have cached targets: a hash set,
       so unmapping a big range of one address space drops only its code pages'
       entries instead of the whole address space's. Emptied with the user half. */
    uint64_t *ucode;
    uint32_t ucode_count;
    /* Per user id: which 32 MB chunks of its VA (hashed into 256) have cached
       targets, so a TLBI for a big range elsewhere (data, nearly always) drops nothing. */
    uint64_t (*cid_chunks)[4];
    uint64_t last_fill[2];
    /* Per half, hashed by (page ^ salt): which 256-byte pieces of the page have
       cached targets, so dropping a page clears 64 entries per piece instead of
       all 4096. A slot two keys wanted is spoiled (key ~0: scan it all); only
       this CPU empties one again, after clearing its page. */
    struct { uint64_t key, bits; } ijc_hint[2][4096];   /* page ^ salt of the last fill in each half: its filter bits are set already */
    /* Direct-mapped cache in front of the hash, with the VA beside the block so
       a slot holding another block is passed over without reading it. */
    struct { uint64_t va; struct HvBlock *b; } jc[1 << HV_JC_BITS];
    /* WFI sleeps on this; device threads, the GIC and other CPUs signal it. */
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    int wake_pending;
    /* Work other CPUs ask of this one (only the owner may touch its TLB and
       branch cache while it runs). Posting bumps req_seq; the owner does the
       work at its next dispatcher entry and publishes ack_seq. */
    pthread_mutex_t req_mu;
    uint32_t req_flags;          /* HV_REQ_* */
    uint32_t nreq;
    struct { uint32_t op1, crn, crm, op2; uint64_t xt; } req[64]; /* TLBIs to apply */
    uint32_t nijc_page;
    uint64_t ijc_page[128];      /* code changed: cached targets to forget (hv_ijc_drop_code_page), queued as req */
    uint64_t req_seq, ack_seq;
    /* active: inside the dispatcher loop (0 while parked: WFI, powered off, at a
       flush barrier). tlb_live: active and not itself waiting for acks, i.e. it
       may be using TLB entries right now. */
    int active, tlb_live;
    uint32_t ack_waiters;        /* CPUs asleep in hv_cpu_sync waiting for ack_seq to move (HV_SYNC_WAIT) */
    uint32_t walk_seq;           /* odd while it walks page tables and fills its TLB (see hv_tlbi_drop_remote_va) */
    uint64_t walk_page[16];      /* the page walk k (walk_seq 2k -> 2k+1) fills, at [k % 16]; HV_WALK_ANY: a process switch */
    uint32_t ijc_seq;            /* odd while it checks a block's mapping in its TLB and caches it (hv_ijc_fill_checked) */
    uint32_t ijc_meta_seq;       /* odd while this CPU mutates asid_log/asid_cid/shared_ijc/ucode (remote all-ASID IJC drop) */
    uint32_t ijc_meta_depth;     /* owner-only nesting depth for ijc_meta_seq */
    uint64_t ijc_va[8];          /* the block VA ijc fill k (ijc_seq 2k -> 2k+1) checks, at [k % 8] */
    uint32_t thread;             /* its host thread (mach_port_t), for --stats: is a CPU waited for running at all */
    uint8_t phase;               /* for --stats, what a CPU others wait on is doing: HV_PHASE_* */
    int qos_have;                /* HV_QOS_FAST or HV_QOS_SLOW: class this CPU thread last asked for */
    HvTlbStash stash[HV_STASHES];
    uint64_t stash_active; /* bit i set iff stash[i].ttbr0 != 0 */
    uint64_t stash_clock;
#define HV_SHARED_TLB_SLOTS 2
#define HV_SHARED_TLB_CAP 1024
    struct {
        int valid;             /* 1 while readable by remote TLBIs / next switch */
        uint32_t gen;          /* bumped on all-ASID / full TLB flush (atomic) */
        uint32_t saved_gen;
        uint32_t n;
        uint64_t l1_attrs;
        uint64_t used;
        uint64_t l2[256];      /* snapshot of 256 x 32 MB L2 descriptors for [0x180000000, 0x380000000) */
        uint16_t *slot;        /* HV_SHARED_TLB_CAP entries */
        HvTlbEntry *ent;       /* HV_SHARED_TLB_CAP entries */
        uint8_t chunk[HV_SHARED_TLB_CAP]; /* cached 32 MB shared-region chunk [0..127] */
        uint64_t pg_bloom[HV_STASH_BLOOM_WORDS];
    } shared_tlb[HV_SHARED_TLB_SLOTS];
    uint64_t shared_tlb_clock;
#define HV_PWC_SIZE 16
    /* L2 Page Walk Cache (16 KB granule): skips L0/L1/L2 descriptor reads for consecutive
       16 KB pages within the same 32 MB region. tag_ttbr == 0 marks an invalid slot. */
    struct {
        uint64_t tag_ttbr, tag_va, l3_base;
        uint8_t pxn_t, uxn_t, ap_t;
    } pwc[HV_PWC_SIZE];
    uint32_t pwc_gen; /* bumped by remote TLBIs to prevent a concurrent walk from caching a stale L2 entry */
#define HV_SHARED_IJC_GROUPS 8
    struct {
        uint16_t cid;          /* shared user id for processes matching this group's L2 table */
        int valid;
        uint64_t l1_attrs;
        uint64_t seed_l2;      /* L2 table PA of the process that seeded this group */
        uint64_t priv[2];      /* 128 bits: chunk i differed across processes in this group; never cached in cid */
        uint64_t confirmed[2]; /* 128 bits: chunk i matched across >= 2 distinct L2 tables (nested/shared) */
        uint64_t l2[128];      /* snapshot of 128 x 32 MB L2 descriptors for [0x180000000, 0x280000000) */
        uint64_t used;         /* LRU clock */
    } shared_ijc[HV_SHARED_IJC_GROUPS];
    uint64_t shared_ijc_clock;
    uint32_t shared_ijc_miss_streak;
    uint64_t shared_code_chunks[2]; /* 128 bits: chunks in [0x180000000, 0x280000000) known to hold executable code */
    const uint8_t *vtimer_level; /* points to gic->cpu[c].level[HV_PPI_VTIMER] for lock-free CNTV_TVAL fast path */
    uint64_t xlate_page;         /* HV_SMC_FINE: (page_pa | 1) while translating this page, 0 otherwise */
    uint64_t xlate_wmask;        /* HV_SMC_FINE: chunk mask of concurrent writes to xlate_page */
    uint8_t xlate_retry;         /* set by lookup() on smc_race_bails so run_loop retries without HV_EXIT_UNSUPPORTED */
    uint16_t gs_span;            /* last OOL_GROUP refill failure span */
    uint8_t gs_why, gs_first;    /* last OOL_GROUP failure reason (0..4) and grp->first insn index */
    struct { uint64_t va; uint32_t hits; } gs_seen[1024]; /* repeat detector for auto-demoting hot GROUP_SLOW blocks */
    uint64_t wfi_ticks;          /* host ticks spent asleep in WFI by this CPU */
    uint64_t blocks;             /* dispatch-loop block entries on this CPU (summed on read) */
    uint64_t slow_mem;           /* hv_mem_emulate calls on this CPU (summed on read) */
} HvPerCpu;

/* Adaptive host QoS: with input idle and the guest lightly loaded, the CPU threads can
   ask for a class the host keeps on efficiency cores; input or enough busy host CPU
   threads brings them back. Off unless HV_EFFICIENCY=background|utility. */
enum { HV_QOS_FAST, HV_QOS_SLOW, HV_QOS_POINTER };
typedef struct HvQos {
    int on, slow;
    uint64_t hold, period, settle;
    double up, down;
    uint64_t input_at, grace, grace_until;
    uint64_t eval_at, last_eval, low_since;
    uint64_t cpu_ns[8];
    double busy;
    int want, apply, why;
    uint64_t ticks[4], switches;
    int pointer_class;
    uint64_t pointer_at;
} HvQos;

enum { HV_PHASE_RUN, HV_PHASE_TRANSLATE, HV_PHASE_HELPER, HV_PHASE_SYNC, HV_PHASE_FLUSH };
#define HV_REQ_TLB_ALL 1u        /* drop the whole TLB and branch cache */
#define HV_REQ_IJC_RESET 2u      /* drop both halves of the branch cache (code changed) */
#define HV_REQ_IJC_USER_RESET 4u /* drop only the user half of the branch cache (user-only multi-VA code change) */

#define HV_JIT_CHUNK_WORDS (256u * 1024) /* 1 MB chunks: CBZ, B.cond and LDR (literal) reach across a chunk */
#define HV_COLD_VA_SLAB 1024u
#define HV_COLD_VA_SLABS 16u

typedef struct HvColdVaChunk {
    uint32_t *end;                     /* exclusive top of this chunk's cold area */
    uint32_t count;                    /* entries published (release) */
    uint64_t *slabs[HV_COLD_VA_SLABS]; /* ((end_off - 1) << 46) | ((b->va >> 2) & ((1ull << 46) - 1)) */
} HvColdVaChunk;

/* What a chainable exit goes to, kept once per slot (hv_chain_thunk reads it).
   Packed into 8 bytes: bits [63:56] = flags (HV_BLOCK_EL1..PAN), bits [55:0] = canonical
   56-bit target VA (sign-extended from bit 55 on unpack in enter.S). Halves slot_info from
   102.4 MiB to 51.2 MiB and doubles entries per 64-byte cache line (4 -> 8). */
typedef struct HvExitInfo {
    uint64_t packed;
} HvExitInfo;
_Static_assert(sizeof(HvExitInfo) == 8, "HvExitInfo layout used by host/enter.S");
_Static_assert((HV_BLOCK_EL1 | HV_BLOCK_FPOFF | HV_BLOCK_SPX | HV_BLOCK_PAN) <= 0xffu,
               "HvExitInfo flags must fit in bits [63:56]");
static inline HvExitInfo hv_exit_pack(uint32_t flags, uint64_t target) {
    return (HvExitInfo){((uint64_t)(flags & 0xffu) << 56) | (target & ((1ull << 56) - 1))};
}

#define HV_XSLOT_CHUNK_SHIFT 14u
#define HV_XSLOT_CHUNK       (1u << HV_XSLOT_CHUNK_SHIFT) /* 16384 entries (512 KB) */
#define HV_XSLOT_MAX_CHUNKS  512u                          /* up to 8M cross-page exits */

typedef struct HvXSlot {
    uint64_t xa;     /* host addend check the target page's TLB entry must hold */
    uint64_t xpa;    /* target page_pa | 1 while chained, else 0 */
    uint32_t slot;   /* slot index in m->slots */
    uint32_t xnext;  /* next xslot id + 1 on target page's HvRam.xhead[pg] list */
    uint32_t hnext;  /* next xslot id + 1 in m->xslot_hash bucket */
    uint32_t xprev;  /* previous xslot id + 1 on target page's HvRam.xhead[pg] list (0 = head) */
} HvXSlot;
_Static_assert(sizeof(HvXSlot) == 32, "HvXSlot size");

typedef struct HvMachine {
    int locks_initialized;
    HvRam ram[HV_MAX_RAM];
    int nram;
    HvRam *main_ram;     /* the largest region: guest RAM */
    HvMmio mmio[HV_MAX_MMIO];
    int nmmio;

    HvJitRegion jit;
    HvBlock *hash[HV_BLOCK_HASH];
    HvBlock *young_hash[HV_YOUNG_BLOCK_HASH]; /* generational JIT nursery lookup table (when jit_gen_on) */
    HvBlock *blocks;
    int nblocks;                    /* tenured blocks [0, young_block_base) (or all blocks when !jit_gen_on) */
    uint32_t young_nblocks;         /* young blocks [young_block_base, max_blocks) */
    uint32_t young_block_base;      /* == max_blocks when !jit_gen_on */
    uint32_t max_blocks, max_slots; /* sized from the JIT region (machine.c) */
    uint32_t young_slot_base;       /* == max_slots when !jit_gen_on; multiple of 64 */
    uint32_t blocks_reuse_hi, slots_reuse_hi; /* high-water mark returned to MADV_FREE_REUSE after a flush */
    uint32_t young_blocks_reuse_hi, young_slots_reuse_hi;
    uint32_t slots_reuse_lock;      /* guards slots_reuse_hi growth without nesting under tr_mu */
    uint64_t meta_reclaimed_bytes;  /* bytes passed to MADV_FREE_REUSABLE in the last hv_flush_blocks */
    int flush_pending;   /* bitmask of HV_FLUSH_MAJOR / HV_FLUSH_MINOR / HV_FLUSH_RING; dispatcher flushes once block leaves */
    int jit_gen_on;      /* 1: legacy two-generation JIT (nursery + tenured); 0: single region or ring */
    int jit_ring_on;     /* 1: multi-part ring JIT (stambha ring + hole eviction + churn ghosts) */
    HvRing ring;
    uint32_t *churn;     /* HV_CHURN_SIZE direct-mapped 4-byte ghost entries (when jit_ring_on) */
    uint32_t nursery_gen; /* incremented on each minor flush (and major flush) */
    uint32_t tenured_full_minors; /* consecutive rapid minor flushes while tenured is full */
    uint64_t last_minor_ticks;    /* mach_absolute_time of last minor flush while tenured was full */
    uint32_t minor_us[5];         /* last minor flush breakdown (us): tlb, filter, xslot, madv/cold_va, tail */
    uint8_t *evicted_filter; /* HV_EVICTED_FILTER_BYTES Bloom filter of live blocks evicted on last minor flush */

    void *gic;
    /* Devices: called between blocks every so often and while the CPU waits.
       Returns the host time (mach_absolute_time units) of the next timer event, or 0. */
    uint64_t (*tick)(struct HvMachine *m, HvCpu *cpu);
    /* Timer-only tick (no device lock or device polling): called immediately on timer MSR writes. */
    uint64_t (*timer_tick)(struct HvMachine *m, HvCpu *cpu);
    void *tick_opaque;
    /* GIC CPU interface system registers (ICC_*_EL1), reg = op0:op1:CRn:CRm:op2. */
    uint64_t (*icc_read)(struct HvMachine *m, HvCpu *cpu, uint32_t reg);
    void (*icc_write)(struct HvMachine *m, HvCpu *cpu, uint32_t reg, uint64_t v);
    /* No-SIMD fast paths for ICC_IAR*, ICC_EOIR*, ICC_SGI1R (compiled with -mgeneral-regs-only, no libc). */
    uint64_t (*gic_iar_fast)(HvCpu *cpu, uint32_t grp);
    int (*gic_eoir_fast)(HvCpu *cpu, uint64_t v, uint32_t grp);
    int (*gic_sgi_fast)(HvCpu *cpu, uint64_t v);

    /* Account compatibility (host/legacy_vmm.c): the one instruction in XNU's
       vmm-present sysctl handler whose answer account/activation/cloud processes
       receive. Set before CPUs start and never changed while they run. */
    int (*compat_match)(HvCpu *cpu, uint64_t pc);
    void (*compat_apply)(HvCpu *cpu);
    uint64_t compat_pc;          /* verified handler site, 0 until seen */
    uint32_t compat_proc_comm;   /* kernel profile's proc command offset */

    uint64_t stop_pc;    /* tests: leave the dispatcher when pc reaches this */
    void (*stop_hook)(HvCpu *cpu); /* debugging: call this there instead of leaving */
    uint64_t stop_pc2;   /* debugging: a second such place */
    uint64_t instance_id; /* fixed for this lifecycle, even when the machine and prewarmed JIT addresses are reused */
    uint32_t jit_gen;    /* full flushes so far, as blocks see them (HV_JIT_POISON checks) */
    int gen_checks;
    int trace;           /* print every block entered */
    int log;             /* 1: unknown sysregs, undefined instructions, unmapped accesses; 2: also every exception */
    int slow_mem;        /* tests: send every load and store through hv_mem_emulate */
    uint64_t switch_flush_pc[4]; /* HV_SWITCH_FLUSH=3: PCs of the TLBI VMALLE1s seen within 20 us of a TTBR0 change (xnu's pmap switch) */
    uint64_t sr_flush_pc[4];     /* local TLBI RVAAE1 [0x180000000, 0x300000000) PCs seen within 200 us of a TTBR0 change */
    uint64_t stat_slow_mem; /* hv_mem_emulate calls */
    uint64_t access_pc;  /* guest PC of the load/store being emulated, for logs */
    uint64_t watch_va;   /* debugging: log every write that touches this guest VA (0: off) */
    uint64_t watch_pa;   /* debugging: the same by physical address */
    HvStats stats;
    int chain;               /* block chaining and the indirect-branch cache are enabled */
    uint64_t *slots;         /* chainable exits' targets (0: not chained) */
    HvExitInfo *slot_info;   /* each exit's flags and target, for its stub's thunk */
    HvJitMetadata slot_site; /* the B in each exit's stub that chaining rewrites to jump to the target */
    HvJitMetadata slot_stub; /* what that B goes to while it isn't chained */
    HvJitMetadata slot_cond; /* a conditional branch in a block's hot part that chaining may send straight to the target too */
    int compact_jit_metadata; /* fixed for this machine; entries hold word offset + 1 instead of pointers */
    /* Exits to another page (see put_branch_exit): sparse side table allocated
       only when xa != 0, indexed via slot_xbit (1 bit/slot, lock-free fast check)
       and xslot_hash/xslot_chunks (under tr_mu). Each target page's chained
       cross-page exits form a list from HvRam.xhead through HvXSlot.xnext (xid + 1). */
    uint64_t *slot_xbit;
    HvXSlot *xslot_chunks[HV_XSLOT_MAX_CHUNKS];
    uint32_t *xslot_hash;
    uint32_t xslot_hash_cap, nxslots, nxchained;
    uint32_t xslot_free_head; /* xid + 1 freelist (linked via hnext) for ring-mode per-part xslot reuse */
    HvXSlot *young_xslot_chunks[HV_XSLOT_MAX_CHUNKS];
    uint32_t *young_xslot_hash;
    uint32_t young_xslot_hash_cap, nyoung_xslots, nyoung_xchained;
    uint32_t nslots;
    uint32_t young_nslots;    /* initialized to young_slot_base */
    HvColdVaChunk *cold_va;   /* per-chunk block VA side table for 4-word compact OOL_SLOW fallback */
    uint32_t cold_va_nchunks;
    HvCpu *cpu;              /* CPU 0: the one that polls devices */
    HvCpu *cpus[HV_MAX_CPUS]; /* every CPU, so device and invalidation code can ask them to leave */
    int ncpus;
    HvPerCpu percpu[HV_MAX_CPUS];
    /* With more than one CPU, only the holder of this runs guest code (a fair
       ticket lock, handed over at every kick and while a CPU sleeps). */
    int big_lock_on;
    /* Devices, the GIC and the ICC registers: one CPU at a time (recursive). */
    pthread_mutex_t dev_mu;
    uint64_t stall_ticks;    /* HV_STALL_MS converted to mach_absolute_time ticks; 0 = off */
    int dev_hold_depth;
    int dev_hold_cpu;
    uint64_t dev_hold_t0;
    const char *dev_hold_name;
    const char *volatile dev_last_holder; /* read lock-free for wait diagnostics */
    /* Translating and inserting blocks, the JIT region and the slots. */
    pthread_mutex_t tr_mu;
    /* Stopping every CPU to flush all translations. */
    pthread_mutex_t stw_mu;
    pthread_cond_t stw_cv;
    int stw_active;
    pthread_mutex_t big_mu;
    pthread_cond_t big_cv;
    uint64_t big_next, big_serving;
    int stats_interval;  /* seconds between --stats lines, 0 = off */
    int hle_rt;          /* HV_HLE_RT: translator-native ObjC/Swift fast paths (default 1) */
    int hle_rt_mem;      /* HV_HLE_RT_MEM: native small mem/string inline paths (default 1) */
    int hle_rt_stats;    /* HV_HLE_RT_STATS: count inline runtime hits/bails in HvCpu */
    /* --profile: host PCs of the CPU thread sampled every millisecond, drained by the stats line. */
    uint64_t *prof;
    uint32_t prof_head, prof_tail;
    /* The host counter when the machine started: every CPU's CNTVOFF, so the guest's virtual counter (its
       mach_absolute_time) starts near 0 as on a Mac or under Virtualization.framework. With the host's own
       count (days of uptime) macOS 12 took the user as idle for that long and put itself to sleep while
       still starting up: its window server never drew. */
#define HV_JIT_SLAB_SHIFT 25u     /* 32M words = 128 MB per B-reachable slab */
#define HV_JIT_MAX_SLABS  16u     /* up to 2 GB JIT */
#define HV_RELAY_COUNT    8192u   /* 4-word far-jump relays reserved per 128 MB slab (128 KB each) */
#define HV_RELAY_WORDS    (HV_RELAY_COUNT * 4u)
#define HV_NOGROUP_SIZE   16384u
    uint64_t cntvoff;
    uint64_t nogroup_va[HV_NOGROUP_SIZE]; /* auto-demoted block VAs (va | 1) translated without HV_GROUPS */
    uint32_t *demote_relay_base[HV_JIT_MAX_SLABS];
    uint32_t demote_relay_used[HV_JIT_MAX_SLABS];
    HvQos qos;
} HvMachine;

static inline int hv_jit_metadata_compact_supported(const HvJitRegion *jit) {
    uintptr_t base = (uintptr_t)jit->base;
    return base && !(base & (sizeof(uint32_t) - 1)) && jit->capacity &&
           jit->capacity <= UINT32_MAX && jit->capacity <= (UINTPTR_MAX - base) / sizeof(uint32_t);
}

static inline size_t hv_jit_metadata_entry_bytes(const HvMachine *m) {
    return m->compact_jit_metadata ? sizeof(uint32_t) : sizeof(uint32_t *);
}

static inline size_t hv_jit_metadata_bytes(const HvMachine *m) {
    size_t tables = !!m->slot_site.entries + !!m->slot_stub.entries + !!m->slot_cond.entries;
    return tables * (size_t)m->max_slots * hv_jit_metadata_entry_bytes(m);
}

/* Bounds are checked by the caller (mmu's lock-free chain resolver keeps this free of errno). */
static inline uint32_t *hv_jit_metadata_peek(const HvMachine *m, const HvJitMetadata *table, uint32_t index) {
    if (!table->entries || index >= m->max_slots) return NULL;
    if (!m->compact_jit_metadata) return ((uint32_t *const *)table->entries)[index];
    uint32_t offset = ((const uint32_t *)table->entries)[index];
    return offset ? (uint32_t *)((uintptr_t)m->jit.base + (uintptr_t)(offset - 1) * sizeof(uint32_t)) : NULL;
}

static inline uint32_t *hv_jit_metadata_get(const HvMachine *m, const HvJitMetadata *table, uint32_t index) {
    if (!table->entries || index >= m->max_slots) {
        errno = ERANGE;
        return NULL;
    }
    return hv_jit_metadata_peek(m, table, index);
}

static inline int hv_jit_metadata_set(const HvMachine *m, HvJitMetadata *table, uint32_t index, uint32_t *value) {
    if (!table->entries || index >= m->max_slots) {
        errno = ERANGE;
        return -1;
    }
    if (!m->compact_jit_metadata) {
        ((uint32_t **)table->entries)[index] = value;
        return 0;
    }
    uint32_t offset = 0;
    if (value) {
        uintptr_t base = (uintptr_t)m->jit.base, address = (uintptr_t)value;
        if (!hv_jit_metadata_compact_supported(&m->jit) || address < base ||
            (address - base) % sizeof(uint32_t) || (address - base) / sizeof(uint32_t) >= m->jit.capacity) {
            errno = EOVERFLOW;
            return -1;
        }
        offset = (uint32_t)((address - base) / sizeof(uint32_t)) + 1;
    }
    ((uint32_t *)table->entries)[index] = offset;
    return 0;
}

static inline uint32_t hv_ring_part_of_block(const HvMachine *m, const HvBlock *b) {
    return (uint32_t)((size_t)(b - m->blocks) / m->ring.blk_stride);
}

static inline uint32_t hv_ring_part_of_slot(const HvMachine *m, uint32_t slot) {
    return slot / m->ring.slot_stride;
}

static inline uint32_t hv_ring_part_of_code(const HvMachine *m, const uint32_t *code) {
    return (uint32_t)((size_t)(code - m->jit.base) / m->ring.part_words);
}

static inline uint64_t hv_churn_hash(uint64_t va, uint64_t pa, uint32_t flags) {
    uint64_t h = (va >> 2) * 0xbf58476d1ce4e5b9ull ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ (uint64_t)flags * 0x94d049bb133111ebull;
    return h ^ (h >> 30);
}

static inline void hv_churn_record(HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags, uint32_t src_fp, uint32_t cause) {
    if (!m->churn) return;
    uint64_t h = hv_churn_hash(va, pa, flags);
    uint32_t idx = (uint32_t)h & (HV_CHURN_SIZE - 1u);
    uint32_t tag = (uint32_t)(h >> 48);
    if (!tag) tag = 1u; /* reserve 0 for empty slot */
    uint32_t word = (tag << 16) | ((cause & 3u) << 14) | ((src_fp & 0xfu) << 10) | (m->ring.ring_seq & 0x3ffu);
    uint32_t prev = __atomic_load_n(&m->churn[idx], __ATOMIC_RELAXED);
    if (prev) m->stats.churn_overwritten++;
    __atomic_store_n(&m->churn[idx], word, __ATOMIC_RELAXED);
}

static inline int hv_churn_promotes(HvMachine *m, uint64_t va, uint64_t pa, uint32_t flags) {
    if (!m->churn) return 0;
    uint64_t h = hv_churn_hash(va, pa, flags);
    uint32_t idx = (uint32_t)h & (HV_CHURN_SIZE - 1u);
    uint32_t tag = (uint32_t)(h >> 48);
    if (!tag) tag = 1u;
    uint32_t word = __atomic_load_n(&m->churn[idx], __ATOMIC_RELAXED);
    if (!word || (word >> 16) != tag) return 0;
    uint32_t cause = (word >> 14) & 3u;
    if (cause != HV_CHURN_RING) return 0;
    uint32_t age = (m->ring.ring_seq - word) & 0x3ffu;
    return age <= HV_RING_AGE_TURNS * m->ring.nparts;
}

static inline int hv_block_is_tenured(const HvBlock *b) {
    return (b->maker & HV_BLOCK_TENURED_BIT) != 0;
}

static inline int hv_slot_is_tenured(const HvMachine *m, uint32_t slot) {
    return slot < m->young_slot_base;
}

static inline uint16_t hv_block_maker_pack(uint32_t maker, const HvMachine *m, const HvRam *r) {
    uint32_t idx = r ? (uint32_t)(r - m->ram) : 0;
    return (uint16_t)((maker & 0xffu) | ((idx & 0x7fu) << 8));
}

static inline uint32_t hv_block_maker(const HvBlock *b) {
    return b->maker & 0xffu;
}

static inline HvRam *hv_block_ram(HvMachine *m, const HvBlock *b) {
    return &m->ram[(b->maker >> 8) & 0x7fu];
}

static inline uint32_t *hv_block_code(const HvMachine *m, const HvBlock *b) {
    return m->jit.base + b->code_off;
}

static inline void hv_block_set_code(HvBlock *b, const HvMachine *m, const uint32_t *code) {
    b->code_off = (uint32_t)(code - m->jit.base);
}

static inline int hv_slot_is_xpage(const HvMachine *m, uint32_t slot) {
    if (!m->slot_xbit) return 0;
    return (int)((__atomic_load_n(&m->slot_xbit[slot >> 6], __ATOMIC_ACQUIRE) >> (slot & 63u)) & 1u);
}

static inline int hv_xslot_is_young(const HvMachine *m, uint32_t slot) {
    return m->jit_gen_on && slot >= m->young_slot_base;
}

static inline HvXSlot *hv_xslot_at_pool(HvXSlot *const *chunks, uint32_t xid) {
    return &chunks[xid >> HV_XSLOT_CHUNK_SHIFT][xid & (HV_XSLOT_CHUNK - 1u)];
}

static inline HvXSlot *hv_xslot_at(HvMachine *m, uint32_t xid) {
    return hv_xslot_at_pool(m->xslot_chunks, xid);
}

static inline HvXSlot *hv_young_xslot_at(HvMachine *m, uint32_t xid) {
    return hv_xslot_at_pool(m->young_xslot_chunks, xid);
}

static inline HvXSlot *hv_xslot_find_in_pool(HvXSlot *const *chunks, const uint32_t *hash, uint32_t cap,
                                             uint32_t slot, uint32_t *xid_out) {
    if (!hash || !cap) return NULL;
    uint32_t h = (slot * 2654435761u) & (cap - 1u);
    for (uint32_t k = hash[h]; k;) {
        uint32_t xid = k - 1u;
        HvXSlot *xs = hv_xslot_at_pool(chunks, xid);
        if (xs->slot == slot) {
            if (xid_out) *xid_out = xid;
            return xs;
        }
        k = xs->hnext;
    }
    return NULL;
}

static inline HvXSlot *hv_xslot_find_locked(HvMachine *m, uint32_t slot, uint32_t *xid_out) {
    if (hv_xslot_is_young(m, slot))
        return hv_xslot_find_in_pool(m->young_xslot_chunks, m->young_xslot_hash, m->young_xslot_hash_cap, slot, xid_out);
    return hv_xslot_find_in_pool(m->xslot_chunks, m->xslot_hash, m->xslot_hash_cap, slot, xid_out);
}

static inline void hv_xslot_xlist_push(HvMachine *m, int young, uint32_t *head_p,
                                       uint32_t *nchained_p, uint32_t xid, HvXSlot *xs) {
    HvXSlot *const *chunks = young ? m->young_xslot_chunks : m->xslot_chunks;
    uint32_t old = *head_p;
    xs->xnext = old;
    xs->xprev = 0;
    if (old) hv_xslot_at_pool(chunks, old - 1u)->xprev = xid + 1u;
    *head_p = xid + 1u;
    (*nchained_p)++;
}

static inline void hv_xslot_xlist_unlink(HvMachine *m, int young, uint32_t *head_p,
                                         uint32_t *nchained_p, HvXSlot *xs) {
    HvXSlot *const *chunks = young ? m->young_xslot_chunks : m->xslot_chunks;
    uint32_t next = xs->xnext;
    uint32_t prev = xs->xprev;
    if (prev) hv_xslot_at_pool(chunks, prev - 1u)->xnext = next;
    else if (*head_p) *head_p = next;
    if (next) hv_xslot_at_pool(chunks, next - 1u)->xprev = prev;
    xs->xnext = 0;
    xs->xprev = 0;
    if (*nchained_p) (*nchained_p)--;
}

void hv_ring_record_in_edge(HvMachine *m, uint32_t dst_p, uint32_t src_p, uint32_t slot);

int hv_xslot_set_xa(HvMachine *m, uint32_t slot, uint64_t xa);

static inline uint32_t hv_block_hash(uint64_t va, uint64_t pa, uint32_t flags) {
    uint64_t h = (va >> 2) * 0xbf58476d1ce4e5b9ull ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ (uint64_t)flags * 0x94d049bb133111ebull;
    return (uint32_t)((h ^ (h >> 30)) >> (64 - HV_BLOCK_HASH_BITS)) & (HV_BLOCK_HASH - 1);
}

static inline uint32_t hv_young_block_hash(uint64_t va, uint64_t pa, uint32_t flags) {
    uint64_t h = (va >> 2) * 0xbf58476d1ce4e5b9ull ^ (pa >> 2) * 0x9e3779b97f4a7c15ull ^ (uint64_t)flags * 0x94d049bb133111ebull;
    return (uint32_t)((h ^ (h >> 30)) >> (64 - HV_YOUNG_BLOCK_HASH_BITS)) & (HV_YOUNG_BLOCK_HASH - 1);
}

static inline int hv_tenured_is_full(const HvMachine *m) {
    if (!m->jit_gen_on) return 0;
    return (uint32_t)m->nblocks >= m->young_block_base ||
           __atomic_load_n(&m->jit.used, __ATOMIC_RELAXED) + HV_JIT_CHUNK_WORDS >= m->jit.tenured_cap;
}

/* Lock-free: blocks are only added (release store) until a flush, which stops every CPU. */
static inline HvBlock *hv_block_find(HvMachine *m, uint32_t h, uint64_t va, uint64_t pa, uint32_t flags, uint32_t gen) {
    for (HvBlock *b = __atomic_load_n(&m->hash[h], __ATOMIC_ACQUIRE); b; b = __atomic_load_n(&b->next, __ATOMIC_ACQUIRE))
        if (b->va == va && b->pa == pa && b->flags == flags && b->gen == gen) return b;
    if (m->jit_gen_on) {
        uint32_t yh = hv_young_block_hash(va, pa, flags);
        for (HvBlock *b = __atomic_load_n(&m->young_hash[yh], __ATOMIC_ACQUIRE); b; b = __atomic_load_n(&b->next, __ATOMIC_ACQUIRE))
            if (b->va == va && b->pa == pa && b->flags == flags && b->gen == gen) return b;
    }
    return NULL;
}

static inline int hv_nogroup_marked(const HvMachine *m, uint64_t va) {
    return __atomic_load_n(&m->nogroup_va[((va >> 2) ^ (va >> 14)) & (HV_NOGROUP_SIZE - 1u)], __ATOMIC_RELAXED) == (va | 1ull);
}

static inline uint64_t hv_machine_blocks(const HvMachine *m) {
    uint64_t n = m->stats.blocks;
    for (int i = 0; i < HV_MAX_CPUS; i++)
        n += __atomic_load_n(&m->percpu[i].blocks, __ATOMIC_RELAXED);
    return n;
}

static inline uint64_t hv_machine_slow_mem(const HvMachine *m) {
    uint64_t n = m->stat_slow_mem;
    for (int i = 0; i < HV_MAX_CPUS; i++)
        n += __atomic_load_n(&m->percpu[i].slow_mem, __ATOMIC_RELAXED);
    return n;
}

int hv_machine_init(HvMachine *m, size_t jit_bytes);
/* The same with JIT memory the host provides (iOS: the region a debugger granted and its writable alias). */
int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes);
void hv_machine_free(HvMachine *m);
int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly);
int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name);

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa);
/* Drop the translations made from the RAM page holding pa (it was written, or the guest invalidated it). */
void hv_invalidate_code(HvMachine *m, uint64_t pa);
/* HV_SMC_FINE write hooks: before a CPU/host write (invalidate what it overlaps first) and after it
   (catch a translation that started in between). DMA calls only hv_dma_written, after its write. */
void hv_smc_before_write(HvMachine *m, uint64_t pa, uint64_t len);
void hv_smc_after_write(HvMachine *m, uint64_t pa, uint64_t len);
void hv_ret_clear(HvCpu *cpu);
int hv_ic_ivau_drops(void);
/* Settings that say how to translate or wait, to compare ways of doing it in one running guest
   ("knob NAME VALUE" in HV_INPUT_FILE; a new way starts from an empty code cache). Each starts
   from the environment variable named in hv_knob_names. */
enum { HV_K_NO_RAS, HV_K_SUPERBLOCKS, HV_K_GROUPS, HV_K_WFI_SPIN, HV_K_FLUSH, HV_K_TEST1, HV_K_TEST2, HV_K_TEST3, HV_K_TLBT, HV_K_JITCAP, HV_K_RECHECK, HV_K_SYNCWAIT, HV_K_SWITCHFLUSH, HV_K_RANGEDROP, HV_K_MOVIMM, HV_K_PREDSTAT, HV_K_WALKLOG, HV_K_HOIST, HV_K_IJCPAGES, HV_K_DNSPROXY, HV_K_FLUSHALL, HV_K_SHAREDKEEP, HV_K_SHAREDIJC, HV_K_VTDEC, HV_K_HLE, HV_K_SMCFINE, HV_K_COUNT };
extern int hv_knob[HV_K_COUNT];
int hv_knob_set(HvMachine *m, const char *name, int value);
/* HV_SYNC_WAIT=2 parks long acknowledgement waits only under reported host heat pressure. */
void hv_set_host_thermal_pressure(int high);
int hv_get_host_thermal_pressure(void);
/* Debugging (HV_WATCH): which pages keep losing their translations. */
extern uint32_t *hv_smc_counts;
extern uint64_t *hv_smc_last;
extern uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;
/* A device wrote guest memory directly: translations made from it are out of date. Any thread. */
void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len);
/* HV_CODE_CHECK (debugging): a page just became code; and, with every CPU parked, which code pages changed since
   without their translations being dropped. */
void hv_code_check_note(HvRam *ram, uint64_t pg);
void hv_code_check_all(HvMachine *m);
HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa);
/* Host pointer for `len` bytes of guest RAM at pa, or NULL. */
void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len);

/* Physical accesses from C (page-table walks, devices doing DMA, slow paths). */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len);
int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len);

void hv_cpu_reset(HvCpu *cpu, HvMachine *m); /* CPU 0 */
void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index);
/* The CPU this thread runs (NULL outside the dispatcher: tests, devices). */
extern __thread HvCpu *hv_self;
void hv_dev_lock(HvMachine *m);
void hv_dev_lock_named(HvMachine *m, const char *name);
void hv_dev_note_holder(HvMachine *m, const char *name);
void hv_dev_unlock(HvMachine *m);
double hv_ticks_to_ms(uint64_t ticks);
void hv_stall_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
/* Ask another CPU to apply a TLBI (or HV_REQ_* work); returns the sequence to wait for. */
uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt);
uint64_t hv_cpu_post(HvCpu *target, uint32_t flags);
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v);
/* On cpu's own thread: code changed in a page cached as branch targets at VA page v (| 2), or v = 1 (none):
   forget the return predictions and those targets (mmu.c). */
void hv_ijc_drop_code_page(HvCpu *cpu, uint64_t v);
/* Wait until target has done everything up to seq (or is parked, and will before it runs). */
void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq);
/* The owner: do what other CPUs asked. */
void hv_cpu_process_requests(HvCpu *cpu);
void hv_cpu_ack_wake(HvCpu *cpu);
void hv_big_lock(HvMachine *m);
void hv_big_unlock(HvMachine *m);
/* Let a waiting CPU run (the lock is held again on return). */
void hv_big_yield(HvMachine *m);
/* Make every CPU leave its block at the next exit. */
void hv_machine_kick_all(HvMachine *m);
/* Publish a terminal reason, then wake all CPUs, including CPU_OFF waits.
   A later host stop must not overwrite the guest's shutdown/panic reason. */
void hv_machine_halt(HvMachine *m, enum HvHaltReason reason);
/* Wake one CPU out of WFI (and make it leave its block). */
void hv_cpu_wake(HvCpu *cpu);
/* Adaptive host QoS (machine.c). */
extern int hv_qos_base;
uint64_t mach_absolute_time(void);
void hv_qos_input(HvMachine *m);
void hv_qos_pointer(HvMachine *m);
void hv_qos_follow(HvCpu *cpu, uint64_t now);
static inline void hv_qos_check(HvCpu *cpu) {
    HvMachine *m = cpu->m;
    if (!m->qos.on || !cpu->pc_state) return;
    uint64_t now = mach_absolute_time();
    if (now >= __atomic_load_n(&m->qos.eval_at, __ATOMIC_RELAXED) ||
        __atomic_load_n(&m->qos.apply, __ATOMIC_RELAXED) != cpu->pc_state->qos_have)
        hv_qos_follow(cpu, now);
}
/* Make it leave its block at the next checked exit, without waking it from WFI. */
void hv_cpu_kick(HvCpu *cpu);

/* From any thread: device work is waiting for the CPU thread's tick. Makes a
   running block leave and ends a WFI sleep. */
void hv_machine_wake(HvMachine *m);

#endif
