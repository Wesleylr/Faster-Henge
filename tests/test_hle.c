#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#include "dispatch.h"
#include "hle.h"
#include "machine.h"
#include "mmu.h"

#define PAGE_SIZE  0x4000ull
#define PT_PA      0x80000000ull
#define PT_SIZE    (1u << 20)
#define CODE_PA    0x81000000ull
#define CODE_VA    0x100000000ull
#define DATA_PA    0x82000000ull
#define DATA_VA    0x204000000ull /* avoid mod-256MB TLB slot alias with CODE_VA */
#define DATA_PAGES 16u
#define DATA_SIZE  (DATA_PAGES * PAGE_SIZE)
#define STOP_VA    (CODE_VA + 0x3f00ull)

static uint8_t *pt_mem, *code_mem, *data_mem;
static uint64_t pt_next;
static int failures, checks;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        checks++;                                                                                    \
        if (!(cond)) {                                                                               \
            printf("  FAIL: " fmt "\n", ##__VA_ARGS__);                                              \
            failures++;                                                                              \
        }                                                                                            \
    } while (0)

static uint64_t *pt_host(uint64_t pa) {
    return (uint64_t *)(pt_mem + (pa - PT_PA));
}

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += PAGE_SIZE;
    memset(pt_host(pa), 0, PAGE_SIZE);
    return pa;
}

/* 16 KB granule, 48-bit TTBR0 (T0SZ = 16 -> levels 1, 2, 3; wait: 48-14=34, 34/11=3+1 -> level 0..3). */
static void map_16k(uint64_t root, uint64_t va, uint64_t pa, uint64_t attrs) {
    uint64_t table = root;
    for (int level = 0; level <= 3; level++) {
        int shift = 14 + 11 * (3 - level);
        uint64_t idx = (va >> shift) & (level == 0 ? 1u : 0x7ffu);
        uint64_t *e = &pt_host(table)[idx];
        if (level == 3) {
            *e = (pa & 0x0000ffffffffc000ull) | 3ull | (1ull << 10) | attrs; /* AF | page */
            return;
        }
        if (!(*e & 1ull)) *e = alloc_table() | 3ull;
        table = *e & 0x0000ffffffffc000ull;
    }
}

static void unmap_16k(uint64_t root, uint64_t va) {
    uint64_t table = root;
    for (int level = 0; level <= 3; level++) {
        int shift = 14 + 11 * (3 - level);
        uint64_t idx = (va >> shift) & (level == 0 ? 1u : 0x7ffu);
        uint64_t *e = &pt_host(table)[idx];
        if (level == 3) {
            *e = 0;
            return;
        }
        if (!(*e & 1ull)) return;
        table = *e & 0x0000ffffffffc000ull;
    }
}

static void prewarm_tlb(HvCpu *cpu, uint64_t va, uint64_t size, int write) {
    for (uint64_t off = 0; off < size; off += PAGE_SIZE) {
        uint64_t pg = (va + off) & ~(PAGE_SIZE - 1ull);
        uint64_t pa = 0;
        hv_mmu_access(cpu, pg, write ? HV_ACC_WRITE : HV_ACC_READ, 0, &pa);
    }
}

/* Fill a synthetic pure-arm64 leaf stub that increments x9 (canary) if bail runs. */
static void make_canary_fn(uint32_t *out, uint32_t nwords, int ret_at_word) {
    for (uint32_t i = 0; i < nwords; i++) out[i] = 0xd503201fu; /* NOP */
    out[0] = 0x91000529u; /* add x9, x9, #1  (proves original ran on bail) */
    out[ret_at_word] = 0xd65f03c0u; /* ret */
    out[nwords - 1] = 0xd65f03c0u;  /* ret */
}

/* Distinct NOP + movz x8, #(tag) + ret stubs so exact-hash signatures never collide. */
static void make_exact_fn(uint32_t *out, uint32_t nwords, uint16_t tag, int ret_at_word) {
    for (uint32_t i = 0; i < nwords; i++) out[i] = 0xd503201fu;
    out[0] = 0x91000529u; /* add x9, x9, #1 */
    out[1] = 0xd2800008u | ((uint32_t)tag << 5) | 8u; /* movz x8, #tag */
    out[ret_at_word] = 0xd65f03c0u;
    out[nwords - 1] = 0xd65f03c0u;
}

static void make_memmove_fallback(uint32_t *out, uint32_t nwords) {
    /* Byte-exact memmove in pure arm64 (8 words + padding + ret), safe for overlap and bail tests:
       if len == 0 ret; if dst <= src or dst - src >= len copy fwd else copy bwd. */
    for (uint32_t i = 0; i < nwords; i++) out[i] = 0xd503201fu;
    uint32_t prog[] = {
        0xb40001e2u, /* 0: cbz x2, done (+60 -> 15) */
        0xcb010003u, /* 1: sub x3, x0, x1 */
        0xeb02007fu, /* 2: cmp x3, x2 */
        0x540000c3u, /* 3: b.lo bwd (+24 -> 9) */
        0xaa0003e3u, /* 4: mov x3, x0 */
        /* fwd: */
        0x38401424u, /* 5: ldrb w4, [x1], #1 */
        0x38001464u, /* 6: strb w4, [x3], #1 */
        0xf1000442u, /* 7: subs x2, x2, #1 */
        0x54ffffa1u, /* 8: b.ne fwd (-12 -> 5) */
        0xd65f03c0u, /* 9? wait: jump to done at 15 */
    };
    (void)prog;
    uint32_t p[] = {
        0xb4000202u, /* 0: cbz x2, done (16) */
        0x91000529u, /* 1: add x9, x9, #1  (canary: bail ran!) */
        0xcb010003u, /* 2: sub x3, x0, x1 */
        0xeb02007fu, /* 3: cmp x3, x2 */
        0x540000e3u, /* 4: b.lo bwd (11) */
        0xaa0003e3u, /* 5: mov x3, x0 */
        0x38401424u, /* 6: ldrb w4, [x1], #1 */
        0x38001464u, /* 7: strb w4, [x3], #1 */
        0xf1000442u, /* 8: subs x2, x2, #1 */
        0x54ffffa1u, /* 9: b.ne 6 */
        0xd65f03c0u, /* 10: ret */
        /* bwd (11): */
        0x8b020003u, /* 11: add x3, x0, x2 */
        0x8b020025u, /* 12: add x5, x1, x2 */
        0x385ffca4u, /* 13: ldrb w4, [x5, #-1]! */
        0x381ffc64u, /* 14: strb w4, [x3, #-1]! */
        0xf1000442u, /* 15: subs x2, x2, #1 */
        0x54ffffa1u, /* 16: b.ne 13 */
        0xd65f03c0u, /* 17: ret */
    };
    /* Fix cbz x2 at 0 to jump to 17 (ret): (17 - 0) << 5 */
    p[0] = 0xb4000002u | (17u << 5);
    /* Fix b.lo at 4 to jump to 11: (11 - 4) << 5 */
    p[4] = 0x54000003u | (7u << 5);
    memcpy(out, p, sizeof p);
    out[nwords - 1] = 0xd65f03c0u;
}

static void seed_canary_regs(HvCpu *cpu) {
    for (int r = 19; r <= 27; r++) cpu->x[r] = 0x1111000000000000ull + (uint64_t)r * 0x101ull;
    cpu->x[29] = 0x2929292929292929ull;
    cpu->x[18] = 0x1818181818181818ull;
    cpu->x[9] = 0;
    cpu->nzcv = 0xa0000000u;
    for (int v = 0; v < 32; v++) {
        uint64_t lo = 0xfeed000000000000ull + (uint64_t)v;
        uint64_t hi = 0xbeef000000000000ull ^ (uint64_t)v;
        cpu->v[v] = ((__uint128_t)hi << 64) | lo;
    }
}

static void check_canary_regs(HvCpu *cpu, const char *what, uint64_t want_x9) {
    CHECK(cpu->x[9] == want_x9, "%s: x9=%llu want=%llu (bail check)", what,
          (unsigned long long)cpu->x[9], (unsigned long long)want_x9);
    for (int r = 19; r <= 27; r++) {
        uint64_t want = 0x1111000000000000ull + (uint64_t)r * 0x101ull;
        CHECK(cpu->x[r] == want, "%s: x%d clobbered", what, r);
    }
    CHECK(cpu->x[29] == 0x2929292929292929ull, "%s: x29 clobbered", what);
    CHECK(cpu->x[18] == 0x1818181818181818ull, "%s: x18 clobbered", what);
    CHECK(cpu->nzcv == 0xa0000000u, "%s: nzcv clobbered (%llx)", what, (unsigned long long)cpu->nzcv);
    for (int v = 0; v < 32; v++) {
        uint64_t lo = 0xfeed000000000000ull + (uint64_t)v;
        uint64_t hi = 0xbeef000000000000ull ^ (uint64_t)v;
        __uint128_t want = ((__uint128_t)hi << 64) | lo;
        CHECK(cpu->v[v] == want, "%s: v%d clobbered", what, v);
    }
}

static void test_eligibility_and_file(void) {
    printf("eligibility and signature loader...\n");
    uint32_t fn[16];
    for (int i = 0; i < 16; i++) fn[i] = 0xd503201fu;
    fn[1] = 0xd503245fu; /* bti c */
    fn[2] = 0xd50b7420u; /* dc zva, x0 */
    fn[3] = 0xd53b00e3u; /* mrs x3, dczid_el0 */
    fn[4] = 0x54000040u; /* b.eq +8 (inside) */
    fn[10] = 0xd65f03c0u; /* ret */
    fn[15] = 0x17fffff1u; /* b -60 -> offset 0 (inside) */
    CHECK(hv_hle_eligible(fn, 16, 40) == HV_HLE_OK, "clean leaf rejected");
    CHECK(hv_hle_eligible(fn, 7, 16) == HV_HLE_ERR_LENGTH, "short accepted");
    CHECK(hv_hle_eligible(fn, 16, 0) == HV_HLE_ERR_EXIT, "exit=0 accepted");
    CHECK(hv_hle_eligible(fn, 16, 4) == HV_HLE_ERR_EXIT, "exit not ret accepted");

    uint32_t bad[16];
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0x14000020u; /* b outside */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_MASKED, "outside b accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0x10000020u; /* adr */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_MASKED, "adr accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0x94000001u; /* bl */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_CALL, "bl accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0xd61f0000u; /* br x0 */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_REGBR, "br accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0xd4000001u; /* svc */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_EXCEPTION, "svc accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0xd503237fu; /* pacibsp */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_SYSTEM, "pacibsp accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0x00000000u; /* udf */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_RESERVED, "udf accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0x885ffc01u; /* ldxr */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_EXCLUSIVE, "ldxr accepted");
    memcpy(bad, fn, sizeof bad);
    bad[5] = 0xdac10000u; /* pacia */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_POINTER, "pacia accepted");
    memcpy(bad, fn, sizeof bad);
    bad[15] = 0xd503201fu; /* falls through */
    CHECK(hv_hle_eligible(bad, 16, 40) == HV_HLE_ERR_FALLS_THROUGH, "falls through accepted");

    /* Compute signature and load/dedup via text file (both 5-field legacy and 8-field extended). */
    HvHleSig sig;
    CHECK(hv_hle_compute_sig(HV_HLE_BZERO, fn, 16, 40, &sig) == HV_HLE_OK, "compute_sig failed");
    char path[] = "/tmp/test_hle_sigs.XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp failed");
    if (fd >= 0) {
        FILE *f = fdopen(fd, "w");
        fprintf(f, "# comment\n");
        fprintf(f, "bzero %u %u 0x%016llx ", sig.length, sig.exit, (unsigned long long)sig.prefix);
        for (int i = 0; i < 32; i++) fprintf(f, "%02x", sig.digest[i]);
        fprintf(f, "\n");
        fprintf(f, "memcmp 1 %u %u 16 16 0x%016llx ", sig.length, sig.exit, (unsigned long long)sig.prefix);
        for (int i = 0; i < 32; i++) fprintf(f, "%02x", sig.digest[i]);
        fprintf(f, "\n");
        fprintf(f, "badid 64 40 0x0 00\n");
        fclose(f);
        hv_hle_set_table(NULL, 0);
        int n = hv_hle_load_file(path);
        CHECK(n == 2 && hv_hle_table_count() == 2, "load_file got %d count=%u", n, hv_hle_table_count());
        CHECK(hv_hle_load_file(path) == 0 && hv_hle_table_count() == 2, "load_file dedup failed");
        remove(path);
    }

    /* Extended eligibility checks: shared enclosing code prefix and DATA_PREFIX rules. */
    uint32_t span[24];
    for (int i = 0; i < 24; i++) span[i] = 0xd503201fu;
    span[4] = 0xd65f03c0u; /* ret inside prefix */
    span[8] = 0x54ffff40u; /* b.eq -24 -> span[2] (offset 8, inside prefix) */
    span[14] = 0xd65f03c0u; /* ret at entry + 24 */
    span[23] = 0xd65f03c0u;
    CHECK(hv_hle_eligible_span(span + 8, 16, 32, 0, 0, 24) == HV_HLE_OK, "shared enclosing span rejected");
    CHECK(hv_hle_eligible_span(span + 8, 16, 0, 0, 0, 24) == HV_HLE_ERR_MASKED, "shared branch accepted without back");

    uint32_t dspan[24];
    for (int i = 0; i < 24; i++) dspan[i] = 0xd503201fu;
    dspan[0] = 0x01020304u; /* 16B constant data at entry - 32 */
    dspan[8] = 0x10ffff03u; /* adr x3, -32 (into data window) */
    dspan[14] = 0xd65f03c0u;
    dspan[23] = 0xd65f03c0u;
    CHECK(hv_hle_eligible_span(dspan + 8, 16, 32, 16, HV_HLE_SIG_DATA_PREFIX, 24) == HV_HLE_OK, "ADR into data window rejected");
    dspan[8] = 0x90000003u; /* ADRP must stay rejected */
    CHECK(hv_hle_eligible_span(dspan + 8, 16, 32, 16, HV_HLE_SIG_DATA_PREFIX, 24) == HV_HLE_ERR_MASKED, "ADRP accepted");
    dspan[8] = 0x10ffff83u; /* adr x3, -16 (past data_len=16) */
    CHECK(hv_hle_eligible_span(dspan + 8, 16, 32, 16, HV_HLE_SIG_DATA_PREFIX, 24) == HV_HLE_ERR_MASKED, "ADR past data_len accepted");
    dspan[8] = 0x9cffff00u; /* ldr q0, -32 (into data window) */
    CHECK(hv_hle_eligible_span(dspan + 8, 16, 32, 16, HV_HLE_SIG_DATA_PREFIX, 24) == HV_HLE_OK, "LDRlit into data window rejected");
    HvHleSig dsig;
    CHECK(hv_hle_compute_sig_span(HV_HLE_MEMCMP, dspan + 8, 16, 32, 16, HV_HLE_SIG_DATA_PREFIX, 24, &dsig) == HV_HLE_OK, "data sig");
    hv_knob[HV_K_HLE] = 1;
    hv_hle_set_table(&dsig, 1);
    CHECK(!hv_hle_match(dspan + 8, 4, 16, NULL, NULL, NULL), "matched with before_words < back/4");
    CHECK(hv_hle_match(dspan + 8, 8, 16, NULL, NULL, NULL), "failed match with valid data prefix");
    dspan[0] ^= 1u; /* mutating constant data must invalidate match */
    CHECK(!hv_hle_match(dspan + 8, 8, 16, NULL, NULL, NULL), "matched after constant table mutated");

    /* Masked-prefix signatures: PC-relative immediates may move between OS builds,
       while a changed non-PC-relative instruction must still refuse the match. */
    uint32_t pf[16];
    for (int i = 0; i < 16; i++) pf[i] = 0xd503201fu;
    pf[0] = 0x90000000u; /* adrp x0, 0 */
    HvHleSig ps;
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_RETAIN, 0, HV_HLE_SIG_PREFIX, pf, 16, 0, 0, 0, &ps) == HV_HLE_OK,
          "masked-prefix sig");
    hv_hle_set_table(&ps, 1);
    CHECK(hv_hle_match(pf, 0, 16, NULL, NULL, NULL), "masked-prefix exact match");
    pf[0] = 0xb0000000u; /* different ADRP immediate: masked out */
    CHECK(hv_hle_match(pf, 0, 16, NULL, NULL, NULL), "masked-prefix missed after PC-relative change");
    pf[2] = 0x91000400u; /* add x0, x0, #1: not PC-relative */
    CHECK(!hv_hle_match(pf, 0, 16, NULL, NULL, NULL), "masked-prefix matched after opcode change");
}

static void run_call_args(HvMachine *m, HvCpu *cpu, uint64_t fn_va, uint64_t n, const uint64_t *args) {
    for (uint64_t i = 0; i < n; i++) cpu->x[i] = args[i];
    cpu->x[30] = STOP_VA;
    cpu->pc = fn_va;
    cpu->el = 0;
    cpu->spsel = 0;
    int r = hv_run(cpu);
    CHECK(r == HV_EXIT_HALT && cpu->pc == STOP_VA, "hv_run returned %d pc=%llx (want %llx)",
          r, (unsigned long long)cpu->pc, (unsigned long long)STOP_VA);
    (void)m;
}

static void run_call(HvMachine *m, HvCpu *cpu, uint64_t fn_va, uint64_t x0, uint64_t x1, uint64_t x2) {
    uint64_t args[3] = {x0, x1, x2};
    run_call_args(m, cpu, fn_va, 3, args);
}

static void test_jit_hle_routines(void) {
    printf("JIT EL0 HLE routines (memmove/bzero/memset/memcmp/strlen/strcmp/strncmp/strnlen/memchr)...\n");
    static HvMachine m;
    static HvCpu cpu;
    hv_machine_init(&m, 4 << 20);
    m.chain = 1;
    m.stats_interval = 1;
    m.stop_pc = STOP_VA;
    hv_knob[HV_K_HLE] = 1;

    pt_mem = aligned_alloc(PAGE_SIZE, PT_SIZE);
    code_mem = aligned_alloc(PAGE_SIZE, PAGE_SIZE);
    data_mem = aligned_alloc(PAGE_SIZE, DATA_SIZE);
    memset(pt_mem, 0, PT_SIZE);
    memset(code_mem, 0, PAGE_SIZE);
    memset(data_mem, 0, DATA_SIZE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt_mem, 0);
    hv_machine_add_ram(&m, CODE_PA, PAGE_SIZE, code_mem, 1);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data_mem, 0);

    /* Place 9 distinct synthetic functions in CODE_VA (spaced by 0x200 bytes). */
    uint32_t *mm_fn = (uint32_t *)(code_mem + 0x000);
    uint32_t *bz_fn = (uint32_t *)(code_mem + 0x200);
    uint32_t *ms_fn = (uint32_t *)(code_mem + 0x400);
    uint32_t *mc_fn = (uint32_t *)(code_mem + 0x600);
    uint32_t *sl_fn = (uint32_t *)(code_mem + 0x800);
    uint32_t *sc_fn = (uint32_t *)(code_mem + 0xa00);
    uint32_t *sn_fn = (uint32_t *)(code_mem + 0xc00);
    uint32_t *sln_fn = (uint32_t *)(code_mem + 0xe00);
    uint32_t *mch_fn = (uint32_t *)(code_mem + 0x1000);
    uint32_t *pat4_fn = (uint32_t *)(code_mem + 0x1200);
    uint32_t *lc_fn = (uint32_t *)(code_mem + 0x1400);
    uint32_t *bc_fn = (uint32_t *)(code_mem + 0x1600);
    uint32_t *crc_fn = (uint32_t *)(code_mem + 0x1800);
    uint32_t *adl_fn = (uint32_t *)(code_mem + 0x1a00);
    uint32_t *unc_fn = (uint32_t *)(code_mem + 0x1c00);
    uint32_t *cmp_fn = (uint32_t *)(code_mem + 0x1e00);
    uint32_t *enc_fn = (uint32_t *)(code_mem + 0x2000);
    uint32_t *pat8_fn = (uint32_t *)(code_mem + 0x2200);
    uint32_t *pat16_fn = (uint32_t *)(code_mem + 0x2400);
    uint32_t *crcz_fn = (uint32_t *)(code_mem + 0x2600);
    make_memmove_fallback(mm_fn, 24);
    make_canary_fn(bz_fn, 16, 8);
    make_canary_fn(ms_fn, 16, 9);
    make_canary_fn(mc_fn, 16, 10);
    make_canary_fn(sl_fn, 16, 11);
    make_canary_fn(sc_fn, 16, 12);
    make_canary_fn(sn_fn, 16, 13);
    make_canary_fn(sln_fn, 16, 14);
    make_canary_fn(mch_fn, 16, 7);
    make_exact_fn(pat4_fn, 16, 101, 7);
    make_exact_fn(lc_fn, 16, 102, 7);
    make_exact_fn(bc_fn, 16, 103, 7);
    make_exact_fn(crc_fn, 16, 104, 7);
    make_exact_fn(adl_fn, 16, 105, 7);
    make_exact_fn(unc_fn, 16, 106, 7);
    make_exact_fn(cmp_fn, 16, 107, 7);
    make_exact_fn(enc_fn, 16, 108, 7);
    make_exact_fn(pat8_fn, 16, 109, 7);
    make_exact_fn(pat16_fn, 16, 110, 7);
    make_exact_fn(crcz_fn, 16, 111, 7);

    HvHleSig sigs[20];
    CHECK(hv_hle_compute_sig(HV_HLE_MEMMOVE, mm_fn, 24, 10 * 4, &sigs[0]) == HV_HLE_OK, "mm sig");
    CHECK(hv_hle_compute_sig(HV_HLE_BZERO, bz_fn, 16, 8 * 4, &sigs[1]) == HV_HLE_OK, "bz sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMSET, ms_fn, 16, 9 * 4, &sigs[2]) == HV_HLE_OK, "ms sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMCMP, mc_fn, 16, 10 * 4, &sigs[3]) == HV_HLE_OK, "mc sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRLEN, sl_fn, 16, 11 * 4, &sigs[4]) == HV_HLE_OK, "sl sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRCMP, sc_fn, 16, 12 * 4, &sigs[5]) == HV_HLE_OK, "sc sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRNCMP, sn_fn, 16, 13 * 4, &sigs[6]) == HV_HLE_OK, "sn sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRNLEN, sln_fn, 16, 14 * 4, &sigs[7]) == HV_HLE_OK, "sln sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMCHR, mch_fn, 16, 7 * 4, &sigs[8]) == HV_HLE_OK, "mch sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_MEMSET_PAT4, 0, HV_HLE_SIG_ANY, pat4_fn, 16, 0, 0, 7 * 4, &sigs[9]) == HV_HLE_OK, "pat4 sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_STRLCPY, 0, HV_HLE_SIG_ANY, lc_fn, 16, 0, 0, 7 * 4, &sigs[10]) == HV_HLE_OK, "lc sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_BCOPY, 0, HV_HLE_SIG_ANY, bc_fn, 16, 0, 0, 7 * 4, &sigs[11]) == HV_HLE_OK, "bc sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_CRC32, 0, HV_HLE_SIG_ANY, crc_fn, 16, 0, 0, 7 * 4, &sigs[12]) == HV_HLE_OK, "crc sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_ADLER32, 0, HV_HLE_SIG_ANY, adl_fn, 16, 0, 0, 7 * 4, &sigs[13]) == HV_HLE_OK, "adl sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_UNCOMPRESS, 0, HV_HLE_SIG_ANY, unc_fn, 16, 0, 0, 7 * 4, &sigs[14]) == HV_HLE_OK, "unc sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_COMP_DECODE, 0, HV_HLE_SIG_ANY, cmp_fn, 16, 0, 0, 7 * 4, &sigs[15]) == HV_HLE_OK, "cmp sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_COMP_ENCODE, 0, HV_HLE_SIG_ANY, enc_fn, 16, 0, 0, 7 * 4, &sigs[16]) == HV_HLE_OK, "enc sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_MEMSET_PAT8, 0, HV_HLE_SIG_ANY, pat8_fn, 16, 0, 0, 7 * 4, &sigs[17]) == HV_HLE_OK, "pat8 sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_MEMSET_PAT16, 0, HV_HLE_SIG_ANY, pat16_fn, 16, 0, 0, 7 * 4, &sigs[18]) == HV_HLE_OK, "pat16 sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_CRC32_Z, 0, HV_HLE_SIG_ANY, crcz_fn, 16, 0, 0, 7 * 4, &sigs[19]) == HV_HLE_OK, "crcz sig");
    hv_hle_set_table(sigs, 20);
    hv_hle_set_max_bytes(65536);

    uint64_t r0 = alloc_table();
    map_16k(r0, CODE_VA, CODE_PA, (3ull << 6)); /* AP=EL0/EL1 RO/RX */
    for (uint32_t i = 0; i < DATA_PAGES; i++)
        map_16k(r0, DATA_VA + i * PAGE_SIZE, DATA_PA + i * PAGE_SIZE, (1ull << 6) | (1ull << 54)); /* AP=EL0 RW, UXN */
    /* Leave page DATA_VA + DATA_SIZE unmapped as guard page. */

    hv_cpu_reset(&cpu, &m);
    cpu.ttbr0_el1 = r0;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = (16ull << 0) | (2ull << 14) | (16ull << 16) | (1ull << 30); /* 16K TG0=2, T0SZ=16 */
    cpu.sctlr_el1 |= 1u;
    cpu.cpacr_el1 = 3u << 20;
    cpu.el = 0;
    cpu.spsel = 0;
    cpu.sp = DATA_VA + 0x3800;
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);

    /* 1. memmove: single-page (0, small, fwd overlap, bwd overlap) + multi-page non-overlap. */
    uint8_t *ref = malloc(DATA_SIZE);
    size_t lens[] = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 79, 80, 95, 129, 4096};
    for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
        size_t n = lens[li];
        for (size_t i = 0; i < DATA_SIZE; i++) data_mem[i] = ref[i] = (uint8_t)(i * 37u + 11u);
        memmove(ref + 0x1003, ref + 0x1000, n); /* overlapping backward (dst > src) */
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + 0x000, DATA_VA + 0x1003, DATA_VA + 0x1000, n);
        CHECK(cpu.x[0] == DATA_VA + 0x1003, "memmove bwd len=%zu x0", n);
        CHECK(!memcmp(data_mem, ref, DATA_SIZE), "memmove bwd len=%zu data", n);
        check_canary_regs(&cpu, "memmove bwd", 0);

        for (size_t i = 0; i < DATA_SIZE; i++) data_mem[i] = ref[i] = (uint8_t)(i * 29u + 7u);
        memmove(ref + 0x1000, ref + 0x1003, n); /* overlapping forward (dst < src) */
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + 0x000, DATA_VA + 0x1000, DATA_VA + 0x1003, n);
        CHECK(!memcmp(data_mem, ref, DATA_SIZE), "memmove fwd len=%zu data", n);
        check_canary_regs(&cpu, "memmove fwd", 0);
    }

    /* Multi-page non-overlapping memmove (40 KB across 3 pages, unaligned). */
    for (size_t i = 0; i < DATA_SIZE; i++) data_mem[i] = ref[i] = (uint8_t)(i * 53u + 3u);
    memmove(ref + 0x20105, ref + 0x3fd0, 40960);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x000, DATA_VA + 0x20105, DATA_VA + 0x3fd0, 40960);
    CHECK(!memcmp(data_mem, ref, DATA_SIZE), "memmove multi-page non-overlap");
    check_canary_regs(&cpu, "memmove multi-page non-overlap", 0);

    /* Multi-page overlapping memmove must bail cleanly (x9 == 1) and still copy accurately! */
    for (size_t i = 0; i < DATA_SIZE; i++) data_mem[i] = ref[i] = (uint8_t)(i * 17u + 5u);
    memmove(ref + 0x3f00, ref + 0x3ee0, 512);
    seed_canary_regs(&cpu);
    uint64_t bails_before = m.stats.hle_bails;
    run_call(&m, &cpu, CODE_VA + 0x000, DATA_VA + 0x3f00, DATA_VA + 0x3ee0, 512);
    CHECK(!memcmp(data_mem, ref, DATA_SIZE), "memmove multi-page overlap bail data");
    CHECK(cpu.x[9] == 1 && m.stats.hle_bails == bails_before + 1, "memmove multi-page overlap did not bail");

    /* len > max_bytes must bail cleanly! */
    hv_hle_set_max_bytes(256);
    for (size_t i = 0; i < DATA_SIZE; i++) data_mem[i] = ref[i] = (uint8_t)(i * 13u + 1u);
    memmove(ref + 0x8000, ref + 0x4000, 300);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x000, DATA_VA + 0x8000, DATA_VA + 0x4000, 300);
    CHECK(!memcmp(data_mem, ref, DATA_SIZE) && cpu.x[9] == 1, "memmove > max_bytes bail");
    hv_hle_set_max_bytes(65536);

    /* 2. bzero (including dc zva path >= 128 bytes and multi-page). */
    memset(data_mem, 0xaa, DATA_SIZE);
    memset(ref, 0xaa, DATA_SIZE);
    memset(ref + 0x4011, 0, 40000);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x200, DATA_VA + 0x4011, 40000, 0);
    CHECK(!memcmp(data_mem, ref, DATA_SIZE), "bzero multi-page dc-zva");
    check_canary_regs(&cpu, "bzero", 0);

    /* 3. memset (val == 0 and val == 0xa5, verifies x0 == dst). */
    memset(data_mem, 0x33, DATA_SIZE);
    memset(ref, 0x33, DATA_SIZE);
    memset(ref + 0x3ff0, 0xa5, 33333);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x400, DATA_VA + 0x3ff0, 0x1a5, 33333);
    CHECK(cpu.x[0] == DATA_VA + 0x3ff0, "memset x0");
    CHECK(!memcmp(data_mem, ref, DATA_SIZE), "memset multi-page 0xa5");
    check_canary_regs(&cpu, "memset", 0);

    /* 4. memcmp (equal, diff, unsigned 0x80 vs 0x7f, early diff before unmapped guard page). */
    memset(data_mem, 0x44, DATA_SIZE);
    data_mem[0x4002] = 0x80;
    data_mem[0x8002] = 0x7f;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x600, DATA_VA + 0x4000, DATA_VA + 0x8000, 16);
    CHECK((int)cpu.x[0] == (0x80 - 0x7f), "memcmp unsigned diff got %d", (int)cpu.x[0]);
    check_canary_regs(&cpu, "memcmp diff", 0);

    run_call(&m, &cpu, CODE_VA + 0x600, DATA_VA + 0x9000, DATA_VA + 0xd000, 12000);
    CHECK(cpu.x[0] == 0, "memcmp equal got %d", (int)cpu.x[0]);

    /* Early mismatch right before unmapped guard page: must succeed without faulting/bailing. */
    data_mem[DATA_SIZE - 16] = 0x10;
    data_mem[DATA_SIZE - 32] = 0x20;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x600, DATA_VA + DATA_SIZE - 16, DATA_VA + DATA_SIZE - 32, 64);
    CHECK((int)cpu.x[0] == (0x10 - 0x20), "memcmp early diff before guard got %d", (int)cpu.x[0]);
    check_canary_regs(&cpu, "memcmp guard", 0);

    /* 5. strlen (empty, aligned, unaligned, cross-page, right before unmapped guard page). */
    memset(data_mem, 'x', DATA_SIZE);
    data_mem[0x4000] = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x800, DATA_VA + 0x4000, 0, 0);
    CHECK(cpu.x[0] == 0, "strlen empty got %llu", (unsigned long long)cpu.x[0]);
    check_canary_regs(&cpu, "strlen empty", 0);

    data_mem[0x4000] = 'x';
    data_mem[0x8023] = 0;
    run_call(&m, &cpu, CODE_VA + 0x800, DATA_VA + 0x3ffd, 0, 0);
    CHECK(cpu.x[0] == (0x8023 - 0x3ffd), "strlen cross-page got %llu", (unsigned long long)cpu.x[0]);

    data_mem[DATA_SIZE - 1] = 0;
    run_call(&m, &cpu, CODE_VA + 0x800, DATA_VA + DATA_SIZE - 11, 0, 0);
    CHECK(cpu.x[0] == 10, "strlen before guard got %llu", (unsigned long long)cpu.x[0]);

    /* 5b. strcmp (equal, NUL-before-diff in same u64, unsigned diff, cross-page). */
    memset(data_mem, 'a', DATA_SIZE);
    memcpy(data_mem + 0x4000, "abc\0XXXX", 8);
    memcpy(data_mem + 0x8000, "abc\0YYYY", 8);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xa00, DATA_VA + 0x4000, DATA_VA + 0x8000, 0);
    CHECK(cpu.x[0] == 0, "strcmp NUL-before-diff got %d", (int)cpu.x[0]);
    check_canary_regs(&cpu, "strcmp NUL-before-diff", 0);

    data_mem[0x4003] = 0x80;
    data_mem[0x8003] = 0x7f;
    run_call(&m, &cpu, CODE_VA + 0xa00, DATA_VA + 0x4000, DATA_VA + 0x8000, 0);
    CHECK((int)cpu.x[0] == 1, "strcmp unsigned diff got %d", (int)cpu.x[0]);

    memset(data_mem + 0x3ff0, 'z', 48);
    memset(data_mem + 0x7ff0, 'z', 48);
    data_mem[0x3ff0 + 40] = 0;
    data_mem[0x7ff0 + 40] = 0;
    run_call(&m, &cpu, CODE_VA + 0xa00, DATA_VA + 0x3ff0, DATA_VA + 0x7ff0, 0);
    CHECK(cpu.x[0] == 0, "strcmp cross-page equal got %d", (int)cpu.x[0]);

    /* 5c. strncmp (n==0, NUL before diff in same u64, exact n, n > max_bytes early hit & bail). */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + DATA_SIZE, DATA_VA + DATA_SIZE, 0);
    CHECK(cpu.x[0] == 0, "strncmp n==0");
    check_canary_regs(&cpu, "strncmp n==0", 0);

    memcpy(data_mem + 0x4000, "hi\0ABCDE", 8);
    memcpy(data_mem + 0x8000, "hi\0FGHIJ", 8);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + 0x4000, DATA_VA + 0x8000, 8);
    CHECK(cpu.x[0] == 0, "strncmp NUL-before-diff got %d", (int)cpu.x[0]);

    memcpy(data_mem + 0x4000, "abcdX", 5);
    memcpy(data_mem + 0x8000, "abcdY", 5);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + 0x4000, DATA_VA + 0x8000, 4);
    CHECK(cpu.x[0] == 0, "strncmp bounded equal got %d", (int)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + 0x4000, DATA_VA + 0x8000, 5);
    CHECK((int)cpu.x[0] == ('X' - 'Y'), "strncmp bounded diff got %d", (int)cpu.x[0]);

    hv_hle_set_max_bytes(256);
    memset(data_mem + 0x4000, 'q', 300);
    memset(data_mem + 0x8000, 'q', 300);
    data_mem[0x4010] = 0;
    data_mem[0x8010] = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + 0x4000, DATA_VA + 0x8000, 1000);
    CHECK(cpu.x[0] == 0 && cpu.x[9] == 0, "strncmp large n early NUL");
    data_mem[0x4010] = 'q';
    data_mem[0x8010] = 'q';
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xc00, DATA_VA + 0x4000, DATA_VA + 0x8000, 1000);
    CHECK(cpu.x[9] == 1, "strncmp > max_bytes did not bail");
    hv_hle_set_max_bytes(65536);

    /* 5d. strnlen (n==0, shorter, exact, longer, cross-page, n > max_bytes early hit & bail). */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + DATA_SIZE, 0, 0);
    CHECK(cpu.x[0] == 0, "strnlen n==0");
    check_canary_regs(&cpu, "strnlen n==0", 0);

    memset(data_mem + 0x3ff0, 's', 64);
    data_mem[0x3ff0 + 25] = 0;
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + 0x3ff0, 50, 0);
    CHECK(cpu.x[0] == 25, "strnlen cross-page shorter got %llu", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + 0x3ff0, 20, 0);
    CHECK(cpu.x[0] == 20, "strnlen clamped got %llu", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + 0x3ff0, 25, 0);
    CHECK(cpu.x[0] == 25, "strnlen exact got %llu", (unsigned long long)cpu.x[0]);

    hv_hle_set_max_bytes(256);
    memset(data_mem + 0x4000, 's', 300);
    data_mem[0x4020] = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + 0x4000, 1000, 0);
    CHECK(cpu.x[0] == 32 && cpu.x[9] == 0, "strnlen large n early NUL got %llu x9=%llu",
          (unsigned long long)cpu.x[0], (unsigned long long)cpu.x[9]);
    data_mem[0x4020] = 's';
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0xe00, DATA_VA + 0x4000, 1000, 0);
    CHECK(cpu.x[9] == 1, "strnlen > max_bytes did not bail");
    hv_hle_set_max_bytes(65536);

    /* 5e. memchr (n==0, byte 0, lane 14, cross-page, not found, unsigned mask, large n bail). */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + DATA_SIZE, 0x41, 0);
    CHECK(cpu.x[0] == 0, "memchr n==0");
    check_canary_regs(&cpu, "memchr n==0", 0);

    memset(data_mem + 0x3ff0, 0x11, 64);
    data_mem[0x3ff0 + 0] = 0xab;
    data_mem[0x3ff0 + 14] = 0xcd;
    data_mem[0x3ff0 + 35] = 0xef;
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x3ff0, 0x1ab, 64);
    CHECK(cpu.x[0] == DATA_VA + 0x3ff0, "memchr lane 0 masked got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x3ff0, 0xcd, 64);
    CHECK(cpu.x[0] == DATA_VA + 0x3ff0 + 14, "memchr lane 14 got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x3ff0, 0xef, 64);
    CHECK(cpu.x[0] == DATA_VA + 0x3ff0 + 35, "memchr cross-page got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x3ff0, 0xfe, 64);
    CHECK(cpu.x[0] == 0, "memchr not found got %llx", (unsigned long long)cpu.x[0]);

    hv_hle_set_max_bytes(256);
    memset(data_mem + 0x4000, 0x22, 300);
    data_mem[0x4033] = 0x77;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x4000, 0x77, 1000);
    CHECK(cpu.x[0] == DATA_VA + 0x4033 && cpu.x[9] == 0, "memchr large n early hit");
    data_mem[0x4033] = 0x22;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1000, DATA_VA + 0x4000, 0x77, 1000);
    CHECK(cpu.x[9] == 1, "memchr > max_bytes did not bail");
    hv_hle_set_max_bytes(65536);

    /* 5f. memset_pattern4/8/16, strlcpy, bcopy. */
    memset(data_mem + 0x4000, 0xcc, 64);
    memcpy(data_mem + 0x6000, "ABCD", 4);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1200, DATA_VA + 0x4000, DATA_VA + 0x6000, 35);
    {
        int ok = 1;
        for (int i = 0; i < 35; i++) if (data_mem[0x4000 + i] != "ABCD"[i & 3]) ok = 0;
        CHECK(ok && data_mem[0x4000 + 35] == 0xcc, "memset_pattern4");
        check_canary_regs(&cpu, "memset_pattern4", 0);
    }
    memset(data_mem + 0x4000, 0xcc, 64);
    memcpy(data_mem + 0x6000, "12345678", 8);
    run_call(&m, &cpu, CODE_VA + 0x2200, DATA_VA + 0x4000, DATA_VA + 0x6000, 35);
    {
        int ok = 1;
        for (int i = 0; i < 35; i++) if (data_mem[0x4000 + i] != "12345678"[i & 7]) ok = 0;
        CHECK(ok && data_mem[0x4000 + 35] == 0xcc, "memset_pattern8");
    }
    memset(data_mem + 0x4000, 0xcc, 64);
    memcpy(data_mem + 0x6000, "0123456789abcdef", 16);
    run_call(&m, &cpu, CODE_VA + 0x2400, DATA_VA + 0x4000, DATA_VA + 0x6000, 35);
    {
        int ok = 1;
        for (int i = 0; i < 35; i++) if (data_mem[0x4000 + i] != "0123456789abcdef"[i & 15]) ok = 0;
        CHECK(ok && data_mem[0x4000 + 35] == 0xcc, "memset_pattern16");
    }
    memcpy(data_mem + 0x6000, "hello world", 11);
    data_mem[0x6000 + 11] = 0;
    memset(data_mem + 0x4000, 0x55, 32);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1400, DATA_VA + 0x4000, DATA_VA + 0x6000, 6);
    CHECK(cpu.x[0] == 11 && !memcmp(data_mem + 0x4000, "hello\0", 6) && data_mem[0x4000 + 6] == 0x55,
          "strlcpy trunc got ret=%llu", (unsigned long long)cpu.x[0]);
    check_canary_regs(&cpu, "strlcpy trunc", 0);
    run_call(&m, &cpu, CODE_VA + 0x1400, DATA_VA + 0x4000, DATA_VA + 0x6000, 64);
    CHECK(cpu.x[0] == 11 && !memcmp(data_mem + 0x4000, "hello world\0", 12), "strlcpy full");
    memset(data_mem + 0x4000, 0x55, 32);
    run_call(&m, &cpu, CODE_VA + 0x1400, DATA_VA + 0x4000, DATA_VA + 0x6000, 0);
    CHECK(cpu.x[0] == 11 && data_mem[0x4000] == 0x55, "strlcpy size=0");
    run_call(&m, &cpu, CODE_VA + 0x1400, DATA_VA + 0x4000, DATA_VA + 0x6000, 1);
    CHECK(cpu.x[0] == 11 && data_mem[0x4000] == 0, "strlcpy size=1");

    /* bcopy (src x0, dst x1, len x2). */
    for (int i = 0; i < 128; i++) data_mem[0x4000 + i] = (uint8_t)(i * 7 + 3);
    memset(data_mem + 0x6000, 0, 128);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1600, DATA_VA + 0x4000, DATA_VA + 0x6000, 128);
    CHECK(!memcmp(data_mem + 0x4000, data_mem + 0x6000, 128) && cpu.x[0] == DATA_VA + 0x6000,
          "bcopy data/x0 returned dst");
    check_canary_regs(&cpu, "bcopy", 0);

    /* 5g. crc32 / adler32 / uncompress / compress2 / compression_decode_buffer. */
    memcpy(data_mem + 0x4000, "123456789", 9);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1800, 0, DATA_VA + 0x4000, 9);
    CHECK(cpu.x[0] == 0xcbf43926ull, "crc32 got %llx", (unsigned long long)cpu.x[0]);
    check_canary_regs(&cpu, "crc32", 0);
    run_call(&m, &cpu, CODE_VA + 0x1800, 123, 0, 0);
    CHECK(cpu.x[0] == 0, "crc32 len=0 null got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x2600, 0, DATA_VA + 0x4000, 9);
    CHECK(cpu.x[0] == 0xcbf43926ull, "crc32_z got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x1a00, 1, DATA_VA + 0x4000, 9);
    CHECK(cpu.x[0] == 0x091e01deull, "adler32 got %llx", (unsigned long long)cpu.x[0]);
    run_call(&m, &cpu, CODE_VA + 0x1a00, 123, 0, 0);
    CHECK(cpu.x[0] == 1, "adler32 len=0 null got %llx", (unsigned long long)cpu.x[0]);

    /* uncompress & compress2 round-trip (libz on host produces stream). */
    {
        uint8_t *raw = malloc(4096);
        for (int i = 0; i < 4096; i++) raw[i] = (uint8_t)((i * 13) ^ (i >> 3));
        uLongf clen = compressBound(4096);
        uint8_t *z = malloc(clen);
        int rc = compress2(z, &clen, raw, 4096, 6);
        CHECK(rc == 0 && clen > 0 && clen < 65536, "host compress2 rc=%d clen=%lu", rc, (unsigned long)clen);
        uint64_t src_va = DATA_VA + 0x8000, dst_va = DATA_VA + 0xc000, dlen_va = DATA_VA + 0x7f00;
        if (memcmp(z, data_mem + 0x8000, clen) != 0) memcpy(data_mem + 0x8000, z, clen);
        uint64_t dl = 4096;
        memcpy(data_mem + 0x7f00, &dl, 8);
        uint64_t args[4] = {dst_va, dlen_va, src_va, clen};
        memset(data_mem + 0xc000, 0xee, 4096);
        seed_canary_regs(&cpu);
        run_call_args(&m, &cpu, CODE_VA + 0x1c00, 4, args);
        CHECK(cpu.x[0] == 0 && !memcmp(data_mem + 0xc000, raw, 4096), "uncompress roundtrip rc=%llu", (unsigned long long)cpu.x[0]);
        check_canary_regs(&cpu, "uncompress", 0);
        /* Too-small output must return Z_BUF_ERROR and leave *dlen unchanged. */
        dl = 16;
        memcpy(data_mem + 0x7f00, &dl, 8);
        run_call_args(&m, &cpu, CODE_VA + 0x1c00, 4, args);
        uint64_t got_dl = 0;
        memcpy(&got_dl, data_mem + 0x7f00, 8);
        CHECK((int)(uint32_t)cpu.x[0] == Z_BUF_ERROR && got_dl == 16, "uncompress too-small rc=%d dl=%llu",
              (int)(uint32_t)cpu.x[0], (unsigned long long)got_dl);
        free(z);
        free(raw);
    }

    /* compression_encode_buffer / compression_decode_buffer (LZ4 = 0x100). */
    {
        uint8_t *raw = malloc(2000);
        for (int i = 0; i < 2000; i++) raw[i] = (uint8_t)("hello-lz4!!"[i % 11]);
        uint64_t enc_dst = DATA_VA + 0x4000, raw_src = DATA_VA + 0x7000;
        uint64_t dec_dst = DATA_VA + 0xa000;
        if (memcmp(raw, data_mem + 0x7000, 2000) != 0) memcpy(data_mem + 0x7000, raw, 2000);
        uint64_t eargs[6] = {enc_dst, 8192, raw_src, 2000, 0, 0x100};
        seed_canary_regs(&cpu);
        run_call_args(&m, &cpu, CODE_VA + 0x2000, 6, eargs);
        uint64_t enc_len = cpu.x[0];
        CHECK(enc_len > 0 && enc_len < 2000, "comp encode len=%llu", (unsigned long long)enc_len);
        uint64_t dargs[6] = {dec_dst, 2000, enc_dst, enc_len, 0, 0x100};
        seed_canary_regs(&cpu);
        run_call_args(&m, &cpu, CODE_VA + 0x1e00, 6, dargs);
        CHECK(cpu.x[0] == 2000 && !memcmp(data_mem + 0xa000, raw, 2000), "comp decode len=%llu", (unsigned long long)cpu.x[0]);
        free(raw);
    }

    /* 5h. FP/SIMD-safe path directly via hv_hle_fast_fp (real host libm). */
    {
        seed_canary_regs(&cpu);
        double x = 0.5, r = 0.0, want = sin(0.5);
        memcpy(&cpu.v[0], &x, 8);
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_SIN) == 0, "hv_hle_fast_fp sin failed");
        memcpy(&r, &cpu.v[0], 8);
        CHECK(memcmp(&r, &want, 8) == 0, "sin(0.5) mismatch got %f want %f", r, want);
        for (int v = 1; v < 32; v++) {
            uint64_t lo = 0xfeed000000000000ull + (uint64_t)v;
            uint64_t hi = 0xbeef000000000000ull ^ (uint64_t)v;
            __uint128_t wv = ((__uint128_t)hi << 64) | lo;
            CHECK(cpu.v[v] == wv, "sin clobbered v%d", v);
        }
        /* pow(2.0, 10.0) == 1024.0 */
        double a = 2.0, b = 10.0;
        memcpy(&cpu.v[0], &a, 8);
        memcpy(&cpu.v[1], &b, 8);
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_POW) == 0, "hv_hle_fast_fp pow failed");
        memcpy(&r, &cpu.v[0], 8);
        CHECK(r == 1024.0, "pow(2,10) got %f", r);
        /* sinf(0.25f) */
        float xf = 0.25f, rf = 0.0f, wf = sinf(0.25f);
        cpu.v[0] = ~((__uint128_t)0);
        memcpy(&cpu.v[0], &xf, 4);
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_SINF) == 0, "hv_hle_fast_fp sinf failed");
        memcpy(&rf, &cpu.v[0], 4);
        CHECK(memcmp(&rf, &wf, 4) == 0 && (cpu.v[0] >> 32) == 0, "sinf(0.25) mismatch got %f", rf);
        /* NaN must bail and leave v0 untouched */
        double nan_v = __builtin_nan("");
        memcpy(&cpu.v[0], &nan_v, 8);
        __uint128_t before = cpu.v[0];
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_SIN) == 1 && cpu.v[0] == before, "sin(NaN) did not bail untouched");
    }

    /* 6. Unmapped page bail check (bzero hitting an unmapped page must bail untouched). */
    unmap_16k(r0, DATA_VA + 0x30000);
    hv_tlb_flush(&cpu);
    prewarm_tlb(&cpu, DATA_VA, 0x30000, 1);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x200, DATA_VA + 0x30000, 64, 0);
    CHECK(cpu.x[9] == 1, "bzero unmapped did not bail");

    /* 7. Test all 9 built-in signatures directly against host libsystem_platform.dylib! */
    printf("built-in signatures (all 9) vs host libsystem_platform.dylib...\n");
    hv_hle_init();
    void *lib = dlopen("/usr/lib/system/libsystem_platform.dylib", RTLD_LAZY);
    CHECK(lib != NULL, "dlopen libsystem_platform failed");
    if (lib) {
        const uint32_t *host_mm = (const uint32_t *)dlsym(lib, "_platform_memmove");
        const uint32_t *host_bz = (const uint32_t *)dlsym(lib, "__bzero");
        const uint32_t *host_ms = (const uint32_t *)dlsym(lib, "_platform_memset");
        const uint32_t *host_mc = (const uint32_t *)dlsym(lib, "_platform_memcmp");
        const uint32_t *host_sl = (const uint32_t *)dlsym(lib, "_platform_strlen");
        const uint32_t *host_sc = (const uint32_t *)dlsym(lib, "_platform_strcmp");
        const uint32_t *host_sn = (const uint32_t *)dlsym(lib, "_platform_strncmp");
        const uint32_t *host_sln = (const uint32_t *)dlsym(lib, "_platform_strnlen");
        const uint32_t *host_mch = (const uint32_t *)dlsym(lib, "_platform_memchr");
        uint8_t id = 0;
        uint16_t after = 0, exit_off = 0;
        CHECK(host_mm && hv_hle_match(host_mm, 0, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMMOVE && after == 712 && exit_off == 132,
              "built-in _platform_memmove mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_bz && hv_hle_match(host_bz, 0, 1024, &id, &after, &exit_off) && id == HV_HLE_BZERO && after == 308 && exit_off == 92,
              "built-in __bzero mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_ms && hv_hle_match(host_ms, 24, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMSET && after == 212 && exit_off == 104,
              "built-in _platform_memset mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_mc && hv_hle_match(host_mc, 4, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMCMP && after == 288 && exit_off == 100,
              "built-in _platform_memcmp mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_sl && hv_hle_match(host_sl, 48, 1024, &id, &after, &exit_off) && id == HV_HLE_STRLEN && after == 96 && exit_off == 92,
              "built-in _platform_strlen mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_sc && hv_hle_match(host_sc, 4, 1024, &id, &after, &exit_off) && id == HV_HLE_STRCMP && after == 216 && exit_off == 32,
              "built-in _platform_strcmp mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_sn && hv_hle_match(host_sn, 4, 1024, &id, &after, &exit_off) && id == HV_HLE_STRNCMP && after == 456 && exit_off == 48,
              "built-in _platform_strncmp mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_sln && hv_hle_match(host_sln, 8, 1024, &id, &after, &exit_off) && id == HV_HLE_STRNLEN && after == 256 && exit_off == 100,
              "built-in _platform_strnlen mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_mch && hv_hle_match(host_mch, 8, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMCHR && after == 240 && exit_off == 100,
              "built-in _platform_memchr mismatch (id=%u after=%u exit=%u)", id, after, exit_off);
        CHECK(host_ms && !hv_hle_match(host_ms, 23, 1024, NULL, NULL, NULL), "memset matched with short before_words");
        CHECK(host_mc && !hv_hle_match(host_mc, 3, 1024, NULL, NULL, NULL), "memcmp matched with short before_words");
        CHECK(host_sl && !hv_hle_match(host_sl, 47, 1024, NULL, NULL, NULL), "strlen matched with short before_words");
        CHECK(host_sc && !hv_hle_match(host_sc, 3, 1024, NULL, NULL, NULL), "strcmp matched with short before_words");
        CHECK(host_sn && !hv_hle_match(host_sn, 3, 1024, NULL, NULL, NULL), "strncmp matched with short before_words");
        CHECK(host_sln && !hv_hle_match(host_sln, 7, 1024, NULL, NULL, NULL), "strnlen matched with short before_words");
        CHECK(host_mch && !hv_hle_match(host_mch, 7, 1024, NULL, NULL, NULL), "memchr matched with short before_words");
    }
    {
        void *lp = dlopen("/usr/lib/system/libsystem_platform.dylib", RTLD_LAZY);
        void *lc = dlopen("/usr/lib/system/libsystem_c.dylib", RTLD_LAZY);
        void *lz = dlopen("/usr/lib/libz.1.dylib", RTLD_LAZY);
        void *lcomp = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY);
        void *lm = dlopen("/usr/lib/system/libsystem_m.dylib", RTLD_LAZY);
        uint8_t id = 0;
        uint16_t after = 0, exit_off = 0;
        const uint32_t *p4 = (const uint32_t *)dlsym(lp, "_platform_memset_pattern4");
        const uint32_t *p8 = (const uint32_t *)dlsym(lp, "_platform_memset_pattern8");
        const uint32_t *p16 = (const uint32_t *)dlsym(lp, "_platform_memset_pattern16");
        const uint32_t *lcpy = (const uint32_t *)dlsym(lc, "strlcpy");
        const uint32_t *bc = (const uint32_t *)dlsym(lc, "bcopy");
        const uint32_t *cz = (const uint32_t *)dlsym(lz, "crc32");
        const uint32_t *czz = (const uint32_t *)dlsym(lz, "crc32_z");
        const uint32_t *az = (const uint32_t *)dlsym(lz, "adler32");
        const uint32_t *azz = (const uint32_t *)dlsym(lz, "adler32_z");
        const uint32_t *uz = (const uint32_t *)dlsym(lz, "uncompress");
        const uint32_t *c2 = (const uint32_t *)dlsym(lz, "compress2");
        const uint32_t *cd = (const uint32_t *)dlsym(lcomp, "compression_decode_buffer");
        const uint32_t *ce = (const uint32_t *)dlsym(lcomp, "compression_encode_buffer");
        const uint32_t *msin = (const uint32_t *)dlsym(lm, "sin");
        const uint32_t *mcos = (const uint32_t *)dlsym(lm, "cos");
        const uint32_t *mtan = (const uint32_t *)dlsym(lm, "tan");
        const uint32_t *mexp = (const uint32_t *)dlsym(lm, "exp");
        const uint32_t *mlog = (const uint32_t *)dlsym(lm, "log");
        const uint32_t *mpow = (const uint32_t *)dlsym(lm, "pow");
        const uint32_t *matan2 = (const uint32_t *)dlsym(lm, "atan2");
        const uint32_t *mfmod = (const uint32_t *)dlsym(lm, "fmod");
        const uint32_t *msinf = (const uint32_t *)dlsym(lm, "sinf");
        const uint32_t *mcosf = (const uint32_t *)dlsym(lm, "cosf");
        const uint32_t *mexpf = (const uint32_t *)dlsym(lm, "expf");
        const uint32_t *mlogf = (const uint32_t *)dlsym(lm, "logf");
        const uint32_t *mpowf = (const uint32_t *)dlsym(lm, "powf");
        CHECK(p4 && hv_hle_match(p4, 0, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMSET_PAT4, "built-in pat4");
        CHECK(p8 && hv_hle_match(p8, 0, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMSET_PAT8, "built-in pat8");
        CHECK(p16 && hv_hle_match(p16, 0, 1024, &id, &after, &exit_off) && id == HV_HLE_MEMSET_PAT16, "built-in pat16");
        CHECK(lcpy && hv_hle_match(lcpy, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_STRLCPY, "built-in strlcpy");
        CHECK(bc && hv_hle_match(bc, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_BCOPY,
              "built-in bcopy (bc=%p bytes=%02x %02x %02x %02x id=%u after=%u exit=%u)",
              (const void *)bc, bc?((const uint8_t *)bc)[0]:0, bc?((const uint8_t *)bc)[1]:0,
              bc?((const uint8_t *)bc)[2]:0, bc?((const uint8_t *)bc)[3]:0, id, after, exit_off);
        CHECK(cz && hv_hle_match(cz, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_CRC32, "built-in crc32");
        CHECK(czz && hv_hle_match(czz, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_CRC32_Z, "built-in crc32_z");
        CHECK(az && hv_hle_match(az, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_ADLER32, "built-in adler32");
        CHECK(azz && hv_hle_match(azz, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_ADLER32_Z, "built-in adler32_z");
        CHECK(uz && hv_hle_match(uz, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_UNCOMPRESS, "built-in uncompress");
        CHECK(c2 && hv_hle_match(c2, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_COMPRESS2, "built-in compress2");
        CHECK(cd && hv_hle_match(cd, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_COMP_DECODE, "built-in comp_decode");
        CHECK(ce && hv_hle_match(ce, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_COMP_ENCODE, "built-in comp_encode");
        CHECK(msin && hv_hle_match(msin, 20, 2048, &id, &after, &exit_off) && id == HV_HLE_SIN, "built-in sin");
        CHECK(mcos && hv_hle_match(mcos, 111, 2048, &id, &after, &exit_off) && id == HV_HLE_COS, "built-in cos");
        CHECK(mtan && hv_hle_match(mtan, 296, 2048, &id, &after, &exit_off) && id == HV_HLE_TAN, "built-in tan");
        CHECK(mexp && hv_hle_match(mexp, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_EXP, "built-in exp");
        CHECK(mlog && hv_hle_match(mlog, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_LOG, "built-in log");
        CHECK(mpow && hv_hle_match(mpow, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_POW, "built-in pow");
        CHECK(matan2 && hv_hle_match(matan2, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_ATAN2, "built-in atan2");
        CHECK(mfmod && hv_hle_match(mfmod, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_FMOD, "built-in fmod");
        CHECK(msinf && hv_hle_match(msinf, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_SINF, "built-in sinf");
        CHECK(mcosf && hv_hle_match(mcosf, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_COSF, "built-in cosf");
        CHECK(mexpf && hv_hle_match(mexpf, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_EXPF, "built-in expf");
        CHECK(mlogf && hv_hle_match(mlogf, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_LOGF, "built-in logf");
        CHECK(mpowf && hv_hle_match(mpowf, 0, 2048, &id, &after, &exit_off) && id == HV_HLE_POWF, "built-in powf");
    }

    CHECK(m.stats.hle_matched == 20 && m.stats.hle_installed == 20, "stats matched=%llu installed=%llu",
          (unsigned long long)m.stats.hle_matched, (unsigned long long)m.stats.hle_installed);
    CHECK(m.stats.hle_hits > 0 && m.stats.hle_bails >= 6, "stats hits=%llu bails=%llu",
          (unsigned long long)m.stats.hle_hits, (unsigned long long)m.stats.hle_bails);
    for (int k = 0; k < 17; k++)
        CHECK(m.stats.hle_hits_id[k] > 0, "routine %s had 0 hits", hv_hle_name((uint8_t)k));

    /* 8. HV_SUPERBLOCKS=1 boundary: conditional branch followed by HLE entry must break before HLE entry. */
    printf("HV_SUPERBLOCKS=1 entry boundary...\n");
    hv_knob[HV_K_SUPERBLOCKS] = 1;
    hv_hle_set_table(sigs, 20);
    /* Put a conditional branch right before bz_fn (offset 0x1fc: cbz x10, stop_va). */
    uint32_t *prefix = (uint32_t *)(code_mem + 0x1f8);
    prefix[0] = 0x9100054au; /* add x10, x10, #1 */
    prefix[1] = 0xb400008au; /* cbz x10, +16 (not taken since x10=1) -> falls through to 0x200 (bz_fn) */
    m.flush_pending = 1;
    hv_flush_blocks(&m);
    m.flush_pending = 0;
    cpu.ttbr0_el1 = r0;
    map_16k(r0, DATA_VA + 0x30000, DATA_PA + 0x30000, (1ull << 6) | (1ull << 54));
    hv_tlb_flush(&cpu);
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
    memset(data_mem + 0x1000, 0x77, 128);
    cpu.x[10] = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + 0x1f8, DATA_VA + 0x1000, 128, 0);
    int all_zero = 1;
    for (int i = 0; i < 128; i++)
        if (data_mem[0x1000 + i] != 0) all_zero = 0;
    CHECK(all_zero && cpu.x[9] == 0, "superblock fell through into original bzero instead of HLE (zero=%d x9=%llu)",
          all_zero, (unsigned long long)cpu.x[9]);

    /* 9. hle_fp: non-contiguous guest pages work, and a read-only/unmapped
       dlen_ptr bails before the destination is touched. */
    printf("HLE FP non-contiguous pages and write prevalidation...\n");
    {
        const uint64_t raw_len = 32768, half = 16384;
        uint64_t dst_va = DATA_VA + 1 * PAGE_SIZE, src_va = DATA_VA + 5 * PAGE_SIZE;
        uint64_t dec_va = DATA_VA + 7 * PAGE_SIZE, dlen_va = DATA_VA + 9 * PAGE_SIZE;
        enum { D0 = 9, D1 = 13, D2 = 10, D3 = 14, S0 = 12, S1 = 15, R0 = 11, R1 = 8, LENP = 7 };
        const uint64_t rw = (1ull << 6) | (1ull << 54);
        map_16k(r0, dst_va, DATA_PA + D0 * PAGE_SIZE, rw);
        map_16k(r0, dst_va + PAGE_SIZE, DATA_PA + D1 * PAGE_SIZE, rw);
        map_16k(r0, dst_va + 2 * PAGE_SIZE, DATA_PA + D2 * PAGE_SIZE, rw);
        map_16k(r0, dst_va + 3 * PAGE_SIZE, DATA_PA + D3 * PAGE_SIZE, rw);
        map_16k(r0, src_va, DATA_PA + S0 * PAGE_SIZE, rw);
        map_16k(r0, src_va + PAGE_SIZE, DATA_PA + S1 * PAGE_SIZE, rw);
        map_16k(r0, dec_va, DATA_PA + R0 * PAGE_SIZE, rw);
        map_16k(r0, dec_va + PAGE_SIZE, DATA_PA + R1 * PAGE_SIZE, rw);
        map_16k(r0, dlen_va, DATA_PA + LENP * PAGE_SIZE, rw);
        hv_tlb_flush(&cpu);
        prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
        prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);
        uint32_t rnd = 0x12345678u;
        for (uint64_t i = 0; i < raw_len; i++) {
            rnd = rnd * 1664525u + 1013904223u;
            uint64_t page = i < half ? S0 : S1;
            data_mem[page * PAGE_SIZE + (i & (half - 1))] = (uint8_t)(rnd >> 24);
        }
        memset(data_mem + (uint64_t)D0 * PAGE_SIZE, 0xaa, half);
        memset(data_mem + (uint64_t)D1 * PAGE_SIZE, 0xaa, half);
        memset(data_mem + (uint64_t)D2 * PAGE_SIZE, 0xaa, half);
        memset(data_mem + (uint64_t)D3 * PAGE_SIZE, 0xaa, half);
        uint64_t cap = 65536;
        memcpy(data_mem + (uint64_t)LENP * PAGE_SIZE, &cap, 8);
        cpu.x[0] = dst_va, cpu.x[1] = dlen_va, cpu.x[2] = src_va, cpu.x[3] = raw_len, cpu.x[4] = 4;
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_COMPRESS2) == 0, "compress2 non-contig HLE failed");
        uint64_t clen = 0;
        memcpy(&clen, data_mem + (uint64_t)LENP * PAGE_SIZE, 8);
        CHECK(cpu.x[0] == 0 && clen > 0 && clen < cap, "compress2 non-contig rc=%llu clen=%llu",
              (unsigned long long)cpu.x[0], (unsigned long long)clen);

        memset(data_mem + (uint64_t)R0 * PAGE_SIZE, 0x55, half);
        memset(data_mem + (uint64_t)R1 * PAGE_SIZE, 0x55, half);
        cap = raw_len;
        memcpy(data_mem + (uint64_t)LENP * PAGE_SIZE, &cap, 8);
        cpu.x[0] = dec_va, cpu.x[1] = dlen_va, cpu.x[2] = dst_va, cpu.x[3] = clen;
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_UNCOMPRESS) == 0, "uncompress non-contig HLE failed");
        uint64_t got_len = 0;
        memcpy(&got_len, data_mem + (uint64_t)LENP * PAGE_SIZE, 8);
        int eq = got_len == raw_len;
        rnd = 0x12345678u;
        for (uint64_t i = 0; i < raw_len && eq; i++) {
            rnd = rnd * 1664525u + 1013904223u;
            uint64_t page = i < half ? R0 : R1;
            if (data_mem[page * PAGE_SIZE + (i & (half - 1))] != (uint8_t)(rnd >> 24)) eq = 0;
        }
        CHECK(cpu.x[0] == 0 && eq, "uncompress non-contig rc=%llu got=%llu", (unsigned long long)cpu.x[0],
              (unsigned long long)got_len);

        /* Read-only dlen_ptr: prevalidation must reject before touching dst. */
        map_16k(r0, dlen_va, DATA_PA + LENP * PAGE_SIZE, (3ull << 6));
        hv_tlb_flush(&cpu);
        prewarm_tlb(&cpu, DATA_VA, 9 * PAGE_SIZE, 1);
        prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);
        cap = 65536;
        memcpy(data_mem + (uint64_t)LENP * PAGE_SIZE, &cap, 8);
        memset(data_mem + (uint64_t)R0 * PAGE_SIZE, 0xcc, half);
        memset(data_mem + (uint64_t)R1 * PAGE_SIZE, 0xdd, half);
        cpu.x[0] = dec_va, cpu.x[1] = dlen_va, cpu.x[2] = dst_va, cpu.x[3] = clen;
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_UNCOMPRESS) == 1, "uncompress accepted read-only dlen_ptr");
        int clean = 1;
        for (uint64_t i = 0; i < half; i++)
            if (data_mem[(uint64_t)R0 * PAGE_SIZE + i] != 0xcc || data_mem[(uint64_t)R1 * PAGE_SIZE + i] != 0xdd) clean = 0;
        uint64_t after_len = 0;
        memcpy(&after_len, data_mem + (uint64_t)LENP * PAGE_SIZE, 8);
        CHECK(clean && after_len == cap, "uncompress modified state before dlen write bail (clean=%d len=%llu)",
              clean, (unsigned long long)after_len);

        memset(data_mem + (uint64_t)D0 * PAGE_SIZE, 0xee, half);
        memset(data_mem + (uint64_t)D1 * PAGE_SIZE, 0xee, half);
        memset(data_mem + (uint64_t)D2 * PAGE_SIZE, 0xee, half);
        memset(data_mem + (uint64_t)D3 * PAGE_SIZE, 0xee, half);
        cpu.x[0] = dst_va, cpu.x[1] = dlen_va, cpu.x[2] = src_va, cpu.x[3] = raw_len, cpu.x[4] = 4;
        CHECK(hv_hle_fast_fp(&cpu, HV_HLE_COMPRESS2) == 1, "compress2 accepted read-only dlen_ptr");
        clean = 1;
        for (uint64_t i = 0; i < half; i++)
            if (data_mem[(uint64_t)D0 * PAGE_SIZE + i] != 0xee || data_mem[(uint64_t)D1 * PAGE_SIZE + i] != 0xee ||
                data_mem[(uint64_t)D2 * PAGE_SIZE + i] != 0xee || data_mem[(uint64_t)D3 * PAGE_SIZE + i] != 0xee) clean = 0;
        memcpy(&after_len, data_mem + (uint64_t)LENP * PAGE_SIZE, 8);
        CHECK(clean && after_len == cap, "compress2 modified state before dlen write bail (clean=%d len=%llu)",
              clean, (unsigned long long)after_len);
    }

    free(ref);
    free(pt_mem);
    free(code_mem);
    free(data_mem);
    hv_machine_free(&m);
}

static void test_jit_mem_inline(void) {
    printf("JIT mem/string inline HLE fast paths...\n");
    static HvMachine m;
    static HvCpu cpu;
    hv_hle_init();
    hv_knob[HV_K_HLE] = 1;
    hv_machine_init(&m, 4 << 20);
    m.chain = 1;
    m.stats_interval = 1;
    m.stop_pc = STOP_VA;
    m.hle_rt = 1;
    m.hle_rt_mem = 1;

    pt_mem = aligned_alloc(PAGE_SIZE, PT_SIZE);
    code_mem = aligned_alloc(PAGE_SIZE, PAGE_SIZE);
    data_mem = aligned_alloc(PAGE_SIZE, DATA_SIZE);
    memset(pt_mem, 0, PT_SIZE);
    memset(code_mem, 0, PAGE_SIZE);
    memset(data_mem, 0, DATA_SIZE);
    pt_next = 0;
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt_mem, 0);
    hv_machine_add_ram(&m, CODE_PA, PAGE_SIZE, code_mem, 1);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data_mem, 0);

    enum { MM_OFF = 0x000, BZ_OFF = 0x200, MS_OFF = 0x400, MC_OFF = 0x600, SL_OFF = 0x800 };
    uint32_t *mm_fn = (uint32_t *)(code_mem + MM_OFF);
    uint32_t *bz_fn = (uint32_t *)(code_mem + BZ_OFF);
    uint32_t *ms_fn = (uint32_t *)(code_mem + MS_OFF);
    uint32_t *mc_fn = (uint32_t *)(code_mem + MC_OFF);
    uint32_t *sl_fn = (uint32_t *)(code_mem + SL_OFF);
    make_memmove_fallback(mm_fn, 24);
    make_canary_fn(bz_fn, 16, 8);
    make_canary_fn(ms_fn, 16, 9);
    make_canary_fn(mc_fn, 16, 10);
    make_canary_fn(sl_fn, 16, 11);

    HvHleSig sigs[5];
    CHECK(hv_hle_compute_sig(HV_HLE_MEMMOVE, mm_fn, 24, 10 * 4, &sigs[0]) == HV_HLE_OK, "inline mm sig");
    CHECK(hv_hle_compute_sig(HV_HLE_BZERO, bz_fn, 16, 8 * 4, &sigs[1]) == HV_HLE_OK, "inline bz sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMSET, ms_fn, 16, 9 * 4, &sigs[2]) == HV_HLE_OK, "inline ms sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMCMP, mc_fn, 16, 10 * 4, &sigs[3]) == HV_HLE_OK, "inline mc sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRLEN, sl_fn, 16, 11 * 4, &sigs[4]) == HV_HLE_OK, "inline sl sig");
    hv_hle_set_table(sigs, 5);
    hv_hle_set_max_bytes(65536);

    uint64_t r0 = alloc_table();
    map_16k(r0, CODE_VA, CODE_PA, (3ull << 6));
    for (uint32_t i = 0; i < DATA_PAGES; i++)
        map_16k(r0, DATA_VA + i * PAGE_SIZE, DATA_PA + i * PAGE_SIZE, (1ull << 6) | (1ull << 54));
    uint64_t ro_va = DATA_VA + 0x60000;
    uint64_t unmapped_va = DATA_VA + 0x80000;
    map_16k(r0, ro_va, DATA_PA + 0x3000, (3ull << 6) | (1ull << 54)); /* read-only EL0 page */

    hv_cpu_reset(&cpu, &m);
    cpu.ttbr0_el1 = r0;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = (16ull << 0) | (2ull << 14) | (16ull << 16) | (1ull << 30);
    cpu.sctlr_el1 |= 1u;
    cpu.cpacr_el1 = 3u << 20;
    cpu.el = 0;
    cpu.spsel = 0;
    cpu.sp = DATA_VA + 0x3800;
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);
    prewarm_tlb(&cpu, ro_va, PAGE_SIZE, 0);

    uint8_t *ref = calloc(1, 0x1000);
    uint64_t bails = 0;

    /* memmove: overlapping forward/backward at every small size class, then
       same-pointer and zero length, helper fallback for >128, cross-page and
       the unmapped/read-only bail path through the canary bzero stub. */
    {
        size_t lens[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 256};
        uint64_t dst = DATA_VA + 0x1003, src = DATA_VA + 0x1000;
        for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
            size_t n = lens[li];
            for (size_t i = 0; i < 0x300; i++) data_mem[0x1000 + i] = ref[i] = (uint8_t)(i * 37u + 11u);
            memmove(ref + 3, ref, n);
            seed_canary_regs(&cpu);
            uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMMOVE];
            run_call(&m, &cpu, CODE_VA + MM_OFF, dst, src, n);
            CHECK(cpu.x[0] == dst && cpu.x[1] == src && cpu.x[2] == n,
                  "memmove inline bwd ABI len=%zu x0=%llx x1=%llx x2=%llx", n,
                  (unsigned long long)cpu.x[0], (unsigned long long)cpu.x[1], (unsigned long long)cpu.x[2]);
            CHECK(!memcmp(data_mem + 0x1000, ref, 0x300), "memmove inline bwd data len=%zu", n);
            CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMMOVE] == hi + 1,
                  "memmove inline bwd stats len=%zu helper=%llu id=%llu", n,
                  (unsigned long long)(m.stats.hle_hits - hh),
                  (unsigned long long)(m.stats.hle_hits_id[HV_HLE_MEMMOVE] - hi));
            check_canary_regs(&cpu, "memmove inline bwd", 0);

            for (size_t i = 0; i < 0x300; i++) data_mem[0x1000 + i] = ref[i] = (uint8_t)(i * 29u + 7u);
            memmove(ref, ref + 3, n);
            seed_canary_regs(&cpu);
            hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMMOVE];
            run_call(&m, &cpu, CODE_VA + MM_OFF, src, dst, n);
            CHECK(cpu.x[0] == src && cpu.x[1] == dst && cpu.x[2] == n,
                  "memmove inline fwd ABI len=%zu", n);
            CHECK(!memcmp(data_mem + 0x1000, ref, 0x300), "memmove inline fwd data len=%zu", n);
            CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMMOVE] == hi + 1,
                  "memmove inline fwd stats len=%zu", n);
            check_canary_regs(&cpu, "memmove inline fwd", 0);
        }

        for (size_t i = 0; i < 0x100; i++) data_mem[0x1000 + i] = (uint8_t)(0x80 + i);
        seed_canary_regs(&cpu);
        uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMMOVE];
        run_call(&m, &cpu, CODE_VA + MM_OFF, DATA_VA + 0x1000, DATA_VA + 0x1000, 16);
        CHECK(cpu.x[0] == DATA_VA + 0x1000 && cpu.x[2] == 16, "memmove same pointer ABI");
        CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMMOVE] == hi + 1,
              "memmove same pointer inline stats");
        check_canary_regs(&cpu, "memmove same pointer", 0);

        /* helper fallback: >256 bytes in one page */
        for (size_t i = 0; i < 0x400; i++) data_mem[0x1000 + i] = ref[i] = (uint8_t)(i * 53u + 3u);
        memmove(ref + 3, ref, 257);
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMMOVE];
        run_call(&m, &cpu, CODE_VA + MM_OFF, dst, src, 257);
        CHECK(!memcmp(data_mem + 0x1000, ref, 0x400), "memmove >inline helper data");
        CHECK(m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_MEMMOVE] == hi + 1,
              "memmove >inline did not use helper");
        check_canary_regs(&cpu, "memmove helper fallback", 0);

        /* helper fallback: 64 bytes across a page boundary, non-overlap */
        uint8_t expect[64];
        for (size_t i = 0; i < 64; i++) expect[i] = (uint8_t)(i * 17u + 5u);
        memcpy(data_mem + 0x5000, expect, 64);
        memset(data_mem + 0x3ff0, 0xcc, 80);
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMMOVE];
        run_call(&m, &cpu, CODE_VA + MM_OFF, DATA_VA + 0x3ff0, DATA_VA + 0x5000, 64);
        CHECK(!memcmp(data_mem + 0x3ff0, expect, 64), "memmove cross-page helper data");
        CHECK(m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_MEMMOVE] == hi + 1,
              "memmove cross-page did not use helper");
        check_canary_regs(&cpu, "memmove cross-page helper", 0);
    }

    /* bzero / memset: exact tails, untouched neighbours, helper fallback and
       bail through the canary stub on unmapped/read-only destinations. */
    {
        size_t lens[] = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 256};
        uint64_t dst = DATA_VA + 0x4000;
        for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
            size_t n = lens[li];
            memset(data_mem + 0x4000, 0xaa, PAGE_SIZE);
            seed_canary_regs(&cpu);
            uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_BZERO];
            run_call(&m, &cpu, CODE_VA + BZ_OFF, dst, n, 0x1234);
            CHECK(cpu.x[0] == dst && cpu.x[1] == n && cpu.x[2] == 0x1234, "bzero inline ABI len=%zu", n);
            int ok = 1;
            for (size_t i = 0; i < n; i++) if (data_mem[0x4000 + i] != 0) ok = 0;
            for (size_t i = n; i < n + 8 && i < PAGE_SIZE; i++) if (data_mem[0x4000 + i] != 0xaa) ok = 0;
            CHECK(ok, "bzero inline data len=%zu", n);
            CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_BZERO] == hi + 1,
                  "bzero inline stats len=%zu", n);
            check_canary_regs(&cpu, "bzero inline", 0);

            memset(data_mem + 0x4000, 0x33, PAGE_SIZE);
            seed_canary_regs(&cpu);
            hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMSET];
            run_call(&m, &cpu, CODE_VA + MS_OFF, dst, 0x1a5, n);
            CHECK(cpu.x[0] == dst && cpu.x[1] == 0x1a5 && cpu.x[2] == n, "memset inline ABI len=%zu", n);
            ok = 1;
            for (size_t i = 0; i < n; i++) if (data_mem[0x4000 + i] != 0xa5) ok = 0;
            for (size_t i = n; i < n + 8 && i < PAGE_SIZE; i++) if (data_mem[0x4000 + i] != 0x33) ok = 0;
            CHECK(ok, "memset inline data len=%zu", n);
            CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMSET] == hi + 1,
                  "memset inline stats len=%zu", n);
            check_canary_regs(&cpu, "memset inline", 0);
        }

        /* cross-page memset: range check fails and the C helper fills both pages */
        memset(data_mem + 0x3fef, 0xcc, 82);
        seed_canary_regs(&cpu);
        uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMSET];
        run_call(&m, &cpu, CODE_VA + MS_OFF, DATA_VA + 0x3ff0, 0x5a, 64);
        int ok = 1;
        for (size_t i = 0; i < 64; i++) if (data_mem[0x3ff0 + i] != 0x5a) ok = 0;
        CHECK(ok && data_mem[0x3ff0 + 64] == 0xcc && data_mem[0x3ff0 - 1] == 0xcc, "memset cross-page helper data");
        CHECK(m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_MEMSET] == hi + 1,
              "memset cross-page did not use helper");
        check_canary_regs(&cpu, "memset cross-page helper", 0);

        /* >256 bytes in one page also takes the C helper */
        memset(data_mem + 0x4000, 0xcc, 528);
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMSET];
        run_call(&m, &cpu, CODE_VA + MS_OFF, dst, 0x5a, 257);
        ok = data_mem[0x4000 + 256] == 0x5a && data_mem[0x4000 + 257] == 0xcc;
        CHECK(ok && m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_MEMSET] == hi + 1,
              "memset >256 helper fallback");
        check_canary_regs(&cpu, "memset >256 helper", 0);

        /* unmapped and read-only destinations: helper bails, original canary runs */
        seed_canary_regs(&cpu);
        bails = m.stats.hle_bails;
        run_call(&m, &cpu, CODE_VA + BZ_OFF, unmapped_va, 64, 0);
        CHECK(cpu.x[9] == 1 && m.stats.hle_bails == bails + 1, "bzero unmapped inline bail");
        seed_canary_regs(&cpu);
        bails = m.stats.hle_bails;
        run_call(&m, &cpu, CODE_VA + MS_OFF, ro_va, 0x5a, 32);
        CHECK(cpu.x[9] == 1 && m.stats.hle_bails == bails + 1, "memset read-only inline bail");
    }

    /* memcmp: zero length touches nothing, equal and differing results match
       libc exactly, including unsigned-byte signs and a page-crossing helper
       fallback; unmapped operands bail to the original canary. */
    {
        size_t lens[] = {1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 63, 64, 128, 256};
        size_t offs[] = {0, 1, 7, 8, 15, 16, 31, 32, 62, 63};
        uint8_t *pa = data_mem + 0x8000, *pb = data_mem + 0x9000;
        seed_canary_regs(&cpu);
        uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMCMP];
        run_call(&m, &cpu, CODE_VA + MC_OFF, unmapped_va, unmapped_va + 0x4000, 0);
        CHECK(cpu.x[0] == 0 && cpu.x[2] == 0 && cpu.x[9] == 0, "memcmp len0 no touch");
        CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMCMP] == hi + 1, "memcmp len0 inline stats");
        check_canary_regs(&cpu, "memcmp len0", 0);

        for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
            size_t n = lens[li];
            for (size_t i = 0; i < 0x100; i++) pa[i] = pb[i] = (uint8_t)((i * 19u + 0x23u) & 0x7f);
            seed_canary_regs(&cpu);
            hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMCMP];
            run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x8000, DATA_VA + 0x9000, n);
            CHECK(cpu.x[0] == 0 && cpu.x[1] == DATA_VA + 0x9000 && cpu.x[2] == n, "memcmp equal ABI len=%zu", n);
            CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMCMP] == hi + 1,
                  "memcmp equal inline stats len=%zu", n);
            check_canary_regs(&cpu, "memcmp equal", 0);
        }

        for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
            size_t n = lens[li];
            for (size_t oi = 0; oi < sizeof offs / sizeof offs[0]; oi++) {
                size_t off = offs[oi];
                if (off >= n) continue;
                for (size_t i = 0; i < n; i++) pa[i] = pb[i] = (uint8_t)((i * 11u + 0x40u) & 0x7f);
                pa[0] = 0x80; pb[0] = 0x7f; /* unsigned-byte sign case */
                pa[off] = (uint8_t)(0x30 + off);
                pb[off] = (uint8_t)(0x30 + off + ((off & 1) ? 0x51 : 1));
                int want = memcmp(pa, pb, n);
                seed_canary_regs(&cpu);
                hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMCMP];
                run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x8000, DATA_VA + 0x9000, n);
                CHECK(cpu.x[0] == (uint64_t)(int64_t)want, "memcmp inline diff n=%zu off=%zu got=%lld want=%d",
                      n, off, (long long)cpu.x[0], want);
                CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_MEMCMP] == hi + 1,
                      "memcmp diff inline stats n=%zu off=%zu", n, off);
                check_canary_regs(&cpu, "memcmp diff", 0);
            }
        }

        /* exact extreme-byte signs */
        pa[0] = 0x80; pb[0] = 0x7f;
        run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x8000, DATA_VA + 0x9000, 1);
        CHECK((int)cpu.x[0] == 1, "memcmp 0x80-0x7f sign");
        pa[0] = 0x00; pb[0] = 0xff;
        run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x8000, DATA_VA + 0x9000, 1);
        CHECK((int)cpu.x[0] == -255, "memcmp 0x00-0xff sign got %d", (int)cpu.x[0]);

        /* page-crossing and >64 helper fallbacks */
        for (size_t i = 0; i < 32; i++) data_mem[0x7000 + i] = (uint8_t)(i + 1);
        memset(data_mem + 0x3ff8, 0, 32);
        for (size_t i = 0; i < 32; i++) data_mem[0x3ff8 + i] = (uint8_t)(i + 1);
        for (size_t i = 0; i < 32; i++) data_mem[0x7000 + i] = (uint8_t)(i + 1);
        data_mem[0x3ff8 + 20] = 0x99;
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMCMP];
        run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x3ff8, DATA_VA + 0x7000, 32);
        CHECK((int)cpu.x[0] == (0x99 - 21), "memcmp cross-page helper result got %d", (int)cpu.x[0]);
        CHECK(m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_MEMCMP] == hi + 1,
              "memcmp cross-page did not use helper");
        check_canary_regs(&cpu, "memcmp cross-page", 0);

        for (size_t i = 0; i < 257; i++) pa[i] = pb[i] = (uint8_t)(i & 0xff);
        pa[200] = 0xee;
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_MEMCMP];
        run_call(&m, &cpu, CODE_VA + MC_OFF, DATA_VA + 0x8000, DATA_VA + 0x9000, 257);
        CHECK(cpu.x[0] == (uint64_t)(int64_t)(0xee - 200) && m.stats.hle_hits == hh + 1 &&
              m.stats.hle_hits_id[HV_HLE_MEMCMP] == hi + 1, "memcmp >256 helper fallback");

        seed_canary_regs(&cpu);
        bails = m.stats.hle_bails;
        run_call(&m, &cpu, CODE_VA + MC_OFF, unmapped_va, DATA_VA + 0x9000, 16);
        CHECK(cpu.x[9] == 1 && m.stats.hle_bails == bails + 1, "memcmp unmapped inline bail");
    }

    /* strlen: short strings at several alignments, 128-byte window boundary,
       page crossing and unmapped bail. */
    {
        size_t lens[] = {0, 1, 7, 8, 15, 31, 63, 64, 120, 127, 255};
        uint8_t *s = data_mem + 0xa000;
        for (int base = 0; base <= 1; base++) {
            for (size_t li = 0; li < sizeof lens / sizeof lens[0]; li++) {
                size_t n = lens[li];
                memset(s, 'x', 256);
                s[base + n] = 0;
                seed_canary_regs(&cpu);
                uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_STRLEN];
                run_call(&m, &cpu, CODE_VA + SL_OFF, DATA_VA + 0xa000 + (uint64_t)base, 0x1111, 0x2222);
                CHECK(cpu.x[0] == n && cpu.x[1] == 0x1111 && cpu.x[2] == 0x2222,
                      "strlen inline ABI base=%d len=%zu got=%llu", base, n, (unsigned long long)cpu.x[0]);
                CHECK(m.stats.hle_hits == hh && m.stats.hle_hits_id[HV_HLE_STRLEN] == hi + 1,
                      "strlen inline stats base=%d len=%zu", base, n);
                check_canary_regs(&cpu, "strlen inline", 0);
            }
        }

        memset(s, 'y', 256);
        s[255] = 'y';
        s[256] = 0;
        seed_canary_regs(&cpu);
        uint64_t hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_STRLEN];
        run_call(&m, &cpu, CODE_VA + SL_OFF, DATA_VA + 0xa000, 0x1111, 0x2222);
        CHECK(cpu.x[0] == 256 && cpu.x[1] == 0x1111 && cpu.x[2] == 0x2222, "strlen 256 helper ABI");
        CHECK(m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_STRLEN] == hi + 1,
              "strlen 256 did not use helper");
        check_canary_regs(&cpu, "strlen 256 helper", 0);

        memset(data_mem + 0x3ff8, 'z', 64);
        data_mem[0x3ff8 + 13] = 0;
        seed_canary_regs(&cpu);
        hh = m.stats.hle_hits, hi = m.stats.hle_hits_id[HV_HLE_STRLEN];
        run_call(&m, &cpu, CODE_VA + SL_OFF, DATA_VA + 0x3ff8, 0x1111, 0x2222);
        CHECK(cpu.x[0] == 13 && m.stats.hle_hits == hh + 1 && m.stats.hle_hits_id[HV_HLE_STRLEN] == hi + 1,
              "strlen cross-page helper result=%llu", (unsigned long long)cpu.x[0]);
        check_canary_regs(&cpu, "strlen cross-page helper", 0);

        seed_canary_regs(&cpu);
        bails = m.stats.hle_bails;
        run_call(&m, &cpu, CODE_VA + SL_OFF, unmapped_va, 0x1111, 0x2222);
        CHECK(cpu.x[9] == 1 && m.stats.hle_bails == bails + 1, "strlen unmapped inline bail");
    }

    CHECK(m.stats.hle_rt_mem_installed[0] >= 1 && m.stats.hle_rt_mem_installed[1] >= 1 &&
          m.stats.hle_rt_mem_installed[2] >= 1 && m.stats.hle_rt_mem_installed[3] >= 1 &&
          m.stats.hle_rt_mem_installed[4] >= 1,
          "mem inline install counters %llu %llu %llu %llu %llu",
          (unsigned long long)m.stats.hle_rt_mem_installed[0], (unsigned long long)m.stats.hle_rt_mem_installed[1],
          (unsigned long long)m.stats.hle_rt_mem_installed[2], (unsigned long long)m.stats.hle_rt_mem_installed[3],
          (unsigned long long)m.stats.hle_rt_mem_installed[4]);
    CHECK(m.stats.hle_hits > 0, "mem inline test exercised helper fallback");

    free(ref);
    free(pt_mem);
    free(code_mem);
    free(data_mem);
    hv_machine_free(&m);
    hv_hle_init();
}

static uint32_t enc_adrp(int rd, uint64_t pc, uint64_t target) {
    int64_t imm = (int64_t)((target & ~0xfffull) - (pc & ~0xfffull)) >> 12;
    uint32_t immlo = (uint32_t)imm & 3u, immhi = (uint32_t)(imm >> 2) & 0x7ffffu;
    return 0x90000000u | immlo << 29 | immhi << 5 | (uint32_t)rd;
}

static void make_inline_fn(uint32_t *fn, int swift, uint64_t fn_va, uint64_t global_va, uint32_t tag) {
    for (int i = 0; i < 16; i++) fn[i] = 0xd503201fu;
    int w = 0;
    if (swift) {
        fn[w++] = enc_adrp(8, fn_va, global_va);
        fn[w++] = 0x39400000u | ((uint32_t)(global_va & 0xfff) << 10) | 8u << 5 | 8u; /* ldrb w8,[x8,#off] */
    }
    fn[w++] = 0x91000529u; /* add x9, x9, #1: proves the fallback ran */
    fn[w++] = 0xd2800000u | (tag & 0xffffu) << 5 | 10u; /* movz x10, #tag */
    fn[w++] = 0xd65f03c0u; /* ret */
}

static void check_runtime_callee(HvCpu *cpu, const char *what) {
    for (int r = 19; r <= 27; r++) {
        uint64_t want = 0x1111000000000000ull + (uint64_t)r * 0x101ull;
        CHECK(cpu->x[r] == want, "%s: x%d clobbered", what, r);
    }
    CHECK(cpu->x[29] == 0x2929292929292929ull, "%s: x29 clobbered", what);
    CHECK(cpu->x[18] == 0x1818181818181818ull, "%s: x18 clobbered", what);
    for (int v = 0; v < 32; v++) {
        uint64_t lo = 0xfeed000000000000ull + (uint64_t)v;
        uint64_t hi = 0xbeef000000000000ull ^ (uint64_t)v;
        __uint128_t want = ((__uint128_t)hi << 64) | lo;
        CHECK(cpu->v[v] == want, "%s: v%d clobbered", what, v);
    }
}

static void test_jit_runtime_inline(void) {
    printf("JIT ObjC/Swift inline runtime fast paths...\n");
    static HvMachine m;
    static HvCpu cpu;
    hv_hle_init();
    hv_knob[HV_K_HLE] = 1;

    /* First make sure the built-in 64-byte runtime prefixes identify the host's
       exported runtime entries (the same entries macOS's shared cache exposes). */
    {
        void *lo = dlopen("/usr/lib/libobjc.A.dylib", RTLD_NOW);
        void *ls = dlopen("/usr/lib/swift/libswiftCore.dylib", RTLD_NOW);
        const struct { void *lib; const char *sym; uint8_t id; } hosts[] = {
            {lo, "objc_msgSend", HV_HLE_OBJC_MSGSEND},
            {lo, "objc_retain", HV_HLE_OBJC_RETAIN},
            {lo, "objc_release", HV_HLE_OBJC_RELEASE},
            {lo, "object_getClass", HV_HLE_OBJECT_GET_CLASS},
            {ls, "swift_retain", HV_HLE_SWIFT_RETAIN},
            {ls, "swift_release", HV_HLE_SWIFT_RELEASE},
        };
        for (size_t i = 0; i < sizeof hosts / sizeof hosts[0]; i++) {
            const uint32_t *p = hosts[i].lib ? (const uint32_t *)dlsym(hosts[i].lib, hosts[i].sym) : NULL;
            uint8_t id = 0;
            uint16_t after = 0, exit_off = 0;
            CHECK(p && hv_hle_match(p, 0, 1024, &id, &after, &exit_off) && id == hosts[i].id && after == 64,
                  "host runtime prefix %s (p=%p id=%u after=%u)", hosts[i].sym, (const void *)p, id, after);
        }
    }

    hv_machine_init(&m, 4 << 20);
    m.chain = 1;
    m.stats_interval = 1;
    m.stop_pc = STOP_VA;
    m.hle_rt_stats = 1; /* exercise the optional generated-code counters too */
    hv_knob[HV_K_HLE] = 1;

    pt_mem = aligned_alloc(PAGE_SIZE, PT_SIZE);
    code_mem = aligned_alloc(PAGE_SIZE, PAGE_SIZE);
    data_mem = aligned_alloc(PAGE_SIZE, DATA_SIZE);
    memset(pt_mem, 0, PT_SIZE);
    memset(code_mem, 0, PAGE_SIZE);
    memset(data_mem, 0, DATA_SIZE);
    pt_next = 0;
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt_mem, 0);
    hv_machine_add_ram(&m, CODE_PA, PAGE_SIZE, code_mem, 1);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data_mem, 0);

    enum { MSG_OFF = 0x000, RETAIN_OFF = 0x100, RELEASE_OFF = 0x200, SRETAIN_OFF = 0x300, SRELEASE_OFF = 0x400, IMP_OFF = 0x500, MSG24_OFF = 0x600, OGET_OFF = 0x700 };
    enum { CLASS_OFF = 0x1000, OBJ_OFF = 0x2000, SWOBJ_OFF = 0x3000, BUCKET_OFF = 0x5000, SEL_OFF = 0x6000, TAGTAB_OFF = 0x7000, SWGLOBAL_OFF = 0x8000 };
    uint64_t class_va = DATA_VA + CLASS_OFF, obj_va = DATA_VA + OBJ_OFF, swobj_va = DATA_VA + SWOBJ_OFF;
    uint64_t sel_va = DATA_VA + SEL_OFF;
    /* The Swift prologue uses ADRP+LDRB, so its flag byte must be within +-4 GB of the
       code page.  Alias the same physical data page near CODE_VA (CODE_VA and DATA_VA
       are deliberately > 4 GB apart to avoid TLB slot conflicts). */
    uint64_t swglobal_va = CODE_VA + 0x4000;
    uint32_t *msg_fn = (uint32_t *)(code_mem + MSG_OFF);
    uint32_t *retain_fn = (uint32_t *)(code_mem + RETAIN_OFF);
    uint32_t *release_fn = (uint32_t *)(code_mem + RELEASE_OFF);
    uint32_t *sretain_fn = (uint32_t *)(code_mem + SRETAIN_OFF);
    uint32_t *srelease_fn = (uint32_t *)(code_mem + SRELEASE_OFF);
    uint32_t *imp_fn = (uint32_t *)(code_mem + IMP_OFF);
    uint32_t *msg24_fn = (uint32_t *)(code_mem + MSG24_OFF);
    uint32_t *oget_fn = (uint32_t *)(code_mem + OGET_OFF);
    make_inline_fn(msg_fn, 0, CODE_VA + MSG_OFF, swglobal_va, 0x351);
    make_inline_fn(retain_fn, 0, CODE_VA + RETAIN_OFF, swglobal_va, 0x352);
    make_inline_fn(release_fn, 0, CODE_VA + RELEASE_OFF, swglobal_va, 0x353);
    make_inline_fn(sretain_fn, 1, CODE_VA + SRETAIN_OFF, swglobal_va, 0x354);
    make_inline_fn(srelease_fn, 1, CODE_VA + SRELEASE_OFF, swglobal_va, 0x355);
    /* The guest prefixes matter only on bail (the words after the early ret are
       never executed).  Put the host 27.4 msgSend hash markers where the inline
       emitter verifies them. */
    msg_fn[8] = 0xf9400a0bu;  /* ldr x11, [x16, #0x10] */
    msg_fn[11] = 0xca411c2cu; /* eor x12, x1, x1, lsr #7 */
    msg_fn[12] = 0x0a0b018cu; /* and w12, w12, w11 */
    /* Wire unified tagged-pointer lookup (Pattern 1, indirect pointer slot at
       swglobal_va + 0x100) matching macOS 27.4 libobjc. */
    uint64_t tagptr_va = swglobal_va + 0x100;
    uint64_t tagtab_va = swglobal_va + 0x800; /* within +-4 GB of CODE_VA for adrp; room for negative ext indices */
    {
        uint64_t pc_adrp = (CODE_VA + MSG_OFF) + 4u * 37u;
        int64_t dpage = (int64_t)((tagptr_va & ~0xfffull) - (pc_adrp & ~0xfffull)) >> 12;
        uint32_t imm = (uint32_t)dpage & 0x1fffffu;
        uint32_t adrp = 0x9000000au | ((imm & 3u) << 29) | (((imm >> 2) & 0x7ffffu) << 5);
        uint32_t ldr_sym = 0xf940014au | (((uint32_t)((tagptr_va & 0xfffu) >> 3)) << 10);
        msg_fn[0] = 0xf100001fu;  /* cmp x0, #0 */
        msg_fn[1] = 0x540003edu;  /* b.le [32] */
        msg_fn[2] = 0xd2800029u;  /* bail sentinel for x0 > 0: mov x9, #1 */
        msg_fn[3] = 0xd65f03c0u;  /* ret */
        msg_fn[32] = 0x540001a0u; /* b.eq [45] */
        msg_fn[33] = 0x9240080au; /* and x10, x0, #7 */
        msg_fn[34] = 0x9377fc0bu; /* asr x11, x0, #55 */
        msg_fn[35] = 0xf1001d5fu; /* cmp x10, #7 */
        msg_fn[36] = 0x9a8a016cu; /* csel x12, x11, x10, eq */
        msg_fn[37] = adrp;
        msg_fn[38] = ldr_sym;
        msg_fn[39] = 0x8b0c0d4au; /* add x10, x10, x12, lsl #3 */
        msg_fn[40] = 0xf940014eu; /* ldr x14, [x10] */
    }
    *(uint64_t *)(data_mem + SWGLOBAL_OFF + 0x100) = tagtab_va;
    uint64_t *tagtab = (uint64_t *)(data_mem + SWGLOBAL_OFF + 0x800);
    tagtab[1] = class_va & 0x00007ffffffffff8ull;   /* basic tagged slot 1 */
    tagtab[-2] = class_va & 0x00007ffffffffff8ull;  /* extended tagged slot -2 (asr #55) */
    /* Same for the 24G90 layout: bucket index is (sel & mask). */
    make_inline_fn(msg24_fn, 0, CODE_VA + MSG24_OFF, swglobal_va, 0x356);
    msg24_fn[8] = 0xf9400a0au;  /* ldr x10, [x16, #0x10] */
    msg24_fn[9] = 0xd370fd4bu;  /* lsr x11, x10, #48 */
    msg24_fn[10] = 0x9240bd4au; /* and x10, x10, #0xffffffffffff */
    msg24_fn[11] = 0x0a0b002cu; /* and w12, w1, w11 */
    msg24_fn[12] = 0x8b0c114du; /* add x13, x10, x12, lsl #4 */
    /* Wire basic tagged-pointer lookup (Pattern 2, direct table via add) on msg24_fn. */
    {
        uint64_t pc_adrp = (CODE_VA + MSG24_OFF) + 4u * 23u;
        int64_t dpage = (int64_t)((tagtab_va & ~0xfffull) - (pc_adrp & ~0xfffull)) >> 12;
        uint32_t imm = (uint32_t)dpage & 0x1fffffu;
        uint32_t adrp = 0x9000000au | ((imm & 3u) << 29) | (((imm >> 2) & 0x7ffffu) << 5);
        uint32_t add_sym = 0x9100014au | (((uint32_t)(tagtab_va & 0xfffu)) << 10);
        msg24_fn[0] = 0xf100001fu;  /* cmp x0, #0 */
        msg24_fn[1] = 0x5400024du;  /* b.le [19] */
        msg24_fn[2] = 0xd2800029u;  /* bail sentinel for x0 > 0: mov x9, #1 */
        msg24_fn[3] = 0xd65f03c0u;  /* ret */
        msg24_fn[19] = 0x54000140u; /* b.eq [29] */
        msg24_fn[20] = 0x9240080au; /* and x10, x0, #7 */
        msg24_fn[21] = 0xf1001d5fu; /* cmp x10, #7 */
        msg24_fn[22] = 0x54000100u; /* b.eq [30] */
        msg24_fn[23] = adrp;
        msg24_fn[24] = add_sym;
        msg24_fn[25] = 0x8b0a0d4au; /* add x10, x10, x10, lsl #3 */
        msg24_fn[26] = 0xf940014eu; /* ldr x14, [x10] */
        msg24_fn[30] = 0xd2800029u; /* bail sentinel for ext tagged: mov x9, #1 */
        msg24_fn[31] = 0xd65f03c0u; /* ret */
    }
    make_inline_fn(oget_fn, 0, CODE_VA + OGET_OFF, swglobal_va, 0x357);
    oget_fn[3] = 0xf27dcd10u; /* ands x16, x8, #0x7ffffffffffff8 */
    oget_fn[5] = 0xaa0003f1u; /* mov x17, x0 */
    oget_fn[6] = 0xf2ed5c31u; /* movk x17, #0x6ae1, lsl #48 */
    oget_fn[7] = 0xdac11a30u; /* autda x16, x17 */
    imp_fn[0] = 0xd2800000u | 0x42u << 5 | 8u; /* movz x8, #0x42 */
    imp_fn[1] = 0xd65f03c0u;                   /* ret */

    HvHleSig sigs[7];
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_MSGSEND, 0, HV_HLE_SIG_PREFIX, msg_fn, 16, 0, 0, 0, &sigs[0]) == HV_HLE_OK, "inline msgSend sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_RETAIN, 0, HV_HLE_SIG_PREFIX, retain_fn, 16, 0, 0, 0, &sigs[1]) == HV_HLE_OK, "inline retain sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_RELEASE, 0, HV_HLE_SIG_PREFIX, release_fn, 16, 0, 0, 0, &sigs[2]) == HV_HLE_OK, "inline release sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_SWIFT_RETAIN, 0, HV_HLE_SIG_PREFIX, sretain_fn, 16, 0, 0, 0, &sigs[3]) == HV_HLE_OK, "inline swift retain sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_SWIFT_RELEASE, 0, HV_HLE_SIG_PREFIX, srelease_fn, 16, 0, 0, 0, &sigs[4]) == HV_HLE_OK, "inline swift release sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_MSGSEND, 0, HV_HLE_SIG_PREFIX, msg24_fn, 16, 0, 0, 0, &sigs[5]) == HV_HLE_OK, "inline 24G90 msgSend sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJECT_GET_CLASS, 0, HV_HLE_SIG_PREFIX, oget_fn, 16, 0, 0, 0, &sigs[6]) == HV_HLE_OK, "inline object_getClass sig");
    hv_hle_set_table(sigs, 7);

    uint64_t r0 = alloc_table();
    map_16k(r0, CODE_VA, CODE_PA, (3ull << 6));
    for (uint32_t i = 0; i < DATA_PAGES; i++)
        map_16k(r0, DATA_VA + i * PAGE_SIZE, DATA_PA + i * PAGE_SIZE, (1ull << 6) | (1ull << 54));
    map_16k(r0, swglobal_va, DATA_PA + SWGLOBAL_OFF, (1ull << 6) | (1ull << 54));
    hv_cpu_reset(&cpu, &m);
    cpu.ttbr0_el1 = r0;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = (16ull << 0) | (2ull << 14) | (16ull << 16) | (1ull << 30);
    cpu.sctlr_el1 |= 1u;
    cpu.cpacr_el1 = 3u << 20;
    cpu.el = 0;
    cpu.spsel = 0;
    cpu.sp = DATA_VA + 0x3800;
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);
    prewarm_tlb(&cpu, swglobal_va, PAGE_SIZE, 1);
    prewarm_tlb(&cpu, swglobal_va, PAGE_SIZE, 0);

    uint64_t *class_data = (uint64_t *)(data_mem + CLASS_OFF);
    uint64_t *obj_isa = (uint64_t *)(data_mem + OBJ_OFF);
    uint64_t *sw_ref = (uint64_t *)(data_mem + SWOBJ_OFF + 8);
    class_data[4] = 4; /* +0x20: FAST_HAS_DEFAULT_RR */

    /* objc_msgSend: first cache bucket hit, then sel-miss/nil/unmapped-bucket bail. */
    uint64_t bucket_va = DATA_VA + BUCKET_OFF;
    uint64_t *bucket = (uint64_t *)(data_mem + BUCKET_OFF);
    class_data[2] = bucket_va; /* +0x10: buckets | mask << 48, mask = 0 */
    bucket[0] = CODE_VA + IMP_OFF; /* IMP */
    bucket[1] = sel_va;             /* SEL */
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_va, 0x1234);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == obj_va && cpu.x[1] == sel_va,
          "msgSend inline hit: x9=%llu x8=%llx x0=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8], (unsigned long long)cpu.x[0]);
    check_runtime_callee(&cpu, "msgSend hit");

    bucket[1] = sel_va + 0x40; /* first-probe sel miss */
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_va, 0);
    CHECK(cpu.x[9] == 1 && cpu.x[8] != 0x42, "msgSend sel-miss did not bail to original (x9=%llu)", (unsigned long long)cpu.x[9]);
    bucket[1] = sel_va;

    seed_canary_regs(&cpu);
    cpu.v[0] = ~(__uint128_t)0;
    cpu.v[1] = ~(__uint128_t)0;
    cpu.v[2] = ~(__uint128_t)0;
    cpu.v[3] = ~(__uint128_t)0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, 0, sel_va, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == 0 && cpu.x[1] == 0 &&
              cpu.v[0] == 0 && cpu.v[1] == 0 && cpu.v[2] == 0 && cpu.v[3] == 0,
          "msgSend nil did not return zero inline: x9=%llu x0=%llx x1=%llx",
          (unsigned long long)cpu.x[9], (unsigned long long)cpu.x[0], (unsigned long long)cpu.x[1]);

    /* Raw class-pointer isa (nonpointer bit 0 == 0, e.g. class objects / constant strings). */
    *obj_isa = class_va & 0x00007ffffffffff8ull;
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_va, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == obj_va && cpu.x[1] == sel_va,
          "msgSend raw isa inline hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);

    /* Tagged pointers: Pattern 1 basic slot 1 and extended slot -2 (0x1fe << 55). */
    uint64_t t_basic = 0x8000000000000011ull;
    uint64_t t_ext = (0x1feull << 55) | 0x17ull;
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, t_basic, sel_va, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == t_basic && cpu.x[1] == sel_va,
          "msgSend tagged basic inline hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, t_ext, sel_va, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == t_ext && cpu.x[1] == sel_va,
          "msgSend tagged ext inline hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    /* Pattern 2 (direct add table): basic slot hits, extended slot 7 bails cleanly. */
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG24_OFF, t_basic, sel_va, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == t_basic && cpu.x[1] == sel_va,
          "msgSend Pattern 2 tagged basic inline hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG24_OFF, t_ext, sel_va, 0);
    CHECK(cpu.x[9] == 1 && cpu.x[8] != 0x42,
          "msgSend Pattern 2 extended tagged should bail cleanly");
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56);

    class_data[2] = (DATA_VA + DATA_SIZE); /* bucket in guard page */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_va, 0);
    CHECK(cpu.x[9] == 1, "msgSend unmapped bucket did not bail");
    class_data[2] = bucket_va;

    /* 24G90 hashes the selector with (sel & mask), while 27.4 uses
       (sel ^ (sel >> 7)) & mask.  Pick a selector whose two indices differ. */
    class_data[2] = bucket_va | (3ull << 48); /* four buckets */
    memset(bucket, 0, 4 * 16);
    uint64_t sel24 = sel_va + 0x80;
    uint32_t i24 = (uint32_t)sel24 & 3u;
    uint32_t ihost = ((uint32_t)sel24 ^ ((uint32_t)sel24 >> 7)) & 3u;
    CHECK(i24 != ihost, "24G90 selector hash differs from 27.4 (i24=%u ihost=%u)", i24, ihost);
    bucket[i24 * 2] = CODE_VA + IMP_OFF;
    bucket[i24 * 2 + 1] = sel24;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + MSG24_OFF, obj_va, sel24, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == obj_va && cpu.x[1] == sel24,
          "msgSend 24G90 bucket hash hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    check_runtime_callee(&cpu, "msgSend 24G90 hit");

    /* The 27.4-layout function hashes to the other (empty) bucket and bails. */
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel24, 0);
    CHECK(cpu.x[9] == 1 && cpu.x[8] != 0x42, "msgSend 27.4 hash did not miss the 24G90 bucket");

    /* Multi-probe walk, 24G90 layout: index 2 misses a different SEL in bucket 2,
       then finds the match one bucket lower (bucket 1). */
    class_data[2] = bucket_va | (3ull << 48);
    memset(bucket, 0, 4 * 16);
    uint64_t sel_lin = sel_va + 2; /* low two bits = 2 */
    CHECK(((uint32_t)sel_lin & 3u) == 2u, "24G90 linear selector index");
    bucket[2 * 2] = CODE_VA + IMP_OFF;
    bucket[2 * 2 + 1] = sel_va + 0x100; /* occupied, different SEL */
    bucket[1 * 2] = CODE_VA + IMP_OFF;
    bucket[1 * 2 + 1] = sel_lin;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + MSG24_OFF, obj_va, sel_lin, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == obj_va && cpu.x[1] == sel_lin,
          "msgSend 24G90 linear probe hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    check_runtime_callee(&cpu, "msgSend 24G90 linear probe hit");

    /* Multi-probe walk, 27.4 layout: index 0 misses a different SEL in bucket 0,
       wraps to the last bucket (3) and finds the match there. */
    memset(bucket, 0, 4 * 16);
    uint64_t sel_wrap = sel_va;
    uint32_t iw = ((uint32_t)sel_wrap ^ ((uint32_t)sel_wrap >> 7)) & 3u;
    CHECK(iw == 0, "27.4 wraparound selector index");
    bucket[0] = CODE_VA + IMP_OFF;
    bucket[1] = sel_va + 0x100;
    bucket[3 * 2] = CODE_VA + IMP_OFF;
    bucket[3 * 2 + 1] = sel_wrap;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_wrap, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[8] == 0x42 && cpu.x[0] == obj_va && cpu.x[1] == sel_wrap,
          "msgSend 27.4 wraparound probe hit: x9=%llu x8=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[8]);
    check_runtime_callee(&cpu, "msgSend 27.4 wraparound probe hit");

    /* A full cache without a match must terminate and bail, not spin. */
    bucket[2 * 2] = CODE_VA + IMP_OFF;
    bucket[2 * 2 + 1] = sel_va + 0x120;
    bucket[1 * 2] = CODE_VA + IMP_OFF;
    bucket[1 * 2 + 1] = sel_va + 0x140;
    bucket[3 * 2 + 1] = sel_va + 0x180;
    seed_canary_regs(&cpu);
    cpu.x[8] = 0;
    run_call(&m, &cpu, CODE_VA + MSG_OFF, obj_va, sel_wrap, 0);
    CHECK(cpu.x[9] == 1 && cpu.x[8] != 0x42, "msgSend full-cache miss did not bail");

    class_data[2] = bucket_va;
    bucket[0] = CODE_VA + IMP_OFF;
    bucket[1] = sel_va;

    /* object_getClass: class bits for a normal object, nil for nil/empty isa,
       and the guest resolver for tagged pointers. */
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + OGET_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == (class_va & 0x00007ffffffffff8ull),
          "object_getClass inline hit: x9=%llu x0=%llx", (unsigned long long)cpu.x[9],
          (unsigned long long)cpu.x[0]);
    check_runtime_callee(&cpu, "object_getClass hit");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + OGET_OFF, 0, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == 0, "object_getClass nil did not return 0");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + OGET_OFF, 0x8000000000000011ull, 0, 0);
    CHECK(cpu.x[9] == 1, "object_getClass tagged did not bail");
    *obj_isa = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + OGET_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == 0, "object_getClass zero isa did not return 0");
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56);

    /* objc_retain / objc_release. */
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56); /* extra_rc = 1 */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == obj_va && ((*obj_isa >> 56) & 0xff) == 2,
          "objc_retain inline hit: x9=%llu isa=%llx", (unsigned long long)cpu.x[9], (unsigned long long)*obj_isa);
    check_runtime_callee(&cpu, "objc_retain hit");

    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56) | (1ull << 55); /* sidetable */
    uint64_t before = *obj_isa;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && *obj_isa == before, "objc_retain sidetable did not bail");

    class_data[4] = 0; /* no FAST_HAS_DEFAULT_RR */
    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1, "objc_retain custom-RR class did not bail");
    class_data[4] = 4;

    /* nil and tagged pointers return immediately in the runtime: stay inline. */
    uint64_t tagged = 0x8000000000000011ull;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, 0, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == 0, "objc_retain nil did not return inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, tagged, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == tagged, "objc_retain tagged did not return inline");

    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (2ull << 56); /* extra_rc = 2 */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && ((*obj_isa >> 56) & 0xff) == 1, "objc_release inline hit: x9=%llu isa=%llx",
          (unsigned long long)cpu.x[9], (unsigned long long)*obj_isa);
    check_runtime_callee(&cpu, "objc_release hit");

    *obj_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (1ull << 56); /* last reference */
    before = *obj_isa;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && *obj_isa == before, "objc_release last reference did not bail");

    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, 0, 0, 0);
    CHECK(cpu.x[9] == 0 && *obj_isa == before, "objc_release nil did not return inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, tagged, 0, 0);
    CHECK(cpu.x[9] == 0 && *obj_isa == before, "objc_release tagged did not return inline");

    /* Read-only object page: objc_release/retain must classify raw_isa before
       checking write permission, and must bail cleanly before CAS/CASAL when a
       nonpointer object happens to live on a read-only page. */
    uint64_t ro_obj_va = CODE_VA + 0x900;
    uint64_t *ro_isa = (uint64_t *)(code_mem + 0x900);
    *ro_isa = class_va & 0x00007ffffffffff8ull; /* raw isa on RO page */
    uint64_t raw_bails_before = m.stats.rt_bail_why[2][1];
    uint64_t tlb_bails_before = m.stats.rt_bail_why[2][0];
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, ro_obj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && m.stats.rt_bail_why[2][1] == raw_bails_before + 1 &&
              m.stats.rt_bail_why[2][0] == tlb_bails_before,
          "objc_release RO raw_isa should bail on raw_isa, not tlb_obj");
    *ro_isa = (class_va & 0x00007ffffffffff8ull) | 1ull | (2ull << 56); /* nonpointer extra_rc=2 on RO page */
    uint64_t r_tlb_before = m.stats.rt_bail_why[1][0];
    tlb_bails_before = m.stats.rt_bail_why[2][0];
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, ro_obj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && m.stats.rt_bail_why[2][0] == tlb_bails_before + 1,
          "objc_release RO nonpointer should bail cleanly on write TLB before CASAL");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, ro_obj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && m.stats.rt_bail_why[1][0] == r_tlb_before + 1,
          "objc_retain RO nonpointer should bail cleanly on write TLB before CAS");

    /* swift_retain / swift_release. */
    uint64_t swold = (1ull << 33) | 1; /* strongExtra=1, unowned=1 */
    *sw_ref = swold;
    data_mem[SWGLOBAL_OFF] = 0;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, swobj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == swobj_va && *sw_ref == swold + (1ull << 33),
          "swift_retain inline hit: x9=%llu ref=%llx", (unsigned long long)cpu.x[9], (unsigned long long)*sw_ref);
    check_runtime_callee(&cpu, "swift_retain hit");

    *sw_ref = swold + (1ull << 33);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRELEASE_OFF, swobj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && *sw_ref == swold, "swift_release inline hit: x9=%llu ref=%llx",
          (unsigned long long)cpu.x[9], (unsigned long long)*sw_ref);
    check_runtime_callee(&cpu, "swift_release hit");

    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, 0, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == 0 && *sw_ref == swold, "swift_retain nil did not return inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, tagged, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == tagged && *sw_ref == swold, "swift_retain tagged did not return inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRELEASE_OFF, 0, 0, 0);
    CHECK(cpu.x[9] == 0 && *sw_ref == swold, "swift_release nil did not return inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRELEASE_OFF, tagged, 0, 0);
    CHECK(cpu.x[9] == 0 && *sw_ref == swold, "swift_release tagged did not return inline");

    *sw_ref = 1; /* strongExtra=0: releasing the last reference must bail */
    before = *sw_ref;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRELEASE_OFF, swobj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && *sw_ref == before, "swift_release last reference did not bail");

    *sw_ref = swold;
    data_mem[SWGLOBAL_OFF] = 1; /* instrumentation swizzling flag */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, swobj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && *sw_ref == swold, "swift_retain swizzle flag did not bail");
    data_mem[SWGLOBAL_OFF] = 0;

    *sw_ref = swold | (1ull << 63); /* UseSlowRC / side table */
    before = *sw_ref;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, swobj_va, 0, 0);
    CHECK(cpu.x[9] == 1 && *sw_ref == before, "swift_retain UseSlowRC did not bail");

    *sw_ref = swold;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + SRETAIN_OFF, swobj_va | 4, 0, 0);
    CHECK(cpu.x[9] == 1 && *sw_ref == swold, "swift_retain spare-bit pointer did not bail");

    CHECK(cpu.rt_hits[0] == 9 && cpu.rt_bails[0] == 5, "msgSend counters hits=%llu bails=%llu",
          (unsigned long long)cpu.rt_hits[0], (unsigned long long)cpu.rt_bails[0]);
    CHECK(cpu.rt_hits[1] == 3 && cpu.rt_bails[1] == 3, "objc_retain counters hits=%llu bails=%llu",
          (unsigned long long)cpu.rt_hits[1], (unsigned long long)cpu.rt_bails[1]);
    CHECK(cpu.rt_hits[2] == 3 && cpu.rt_bails[2] == 3, "objc_release counters hits=%llu bails=%llu",
          (unsigned long long)cpu.rt_hits[2], (unsigned long long)cpu.rt_bails[2]);
    CHECK(cpu.rt_hits[3] == 3 && cpu.rt_bails[3] == 3, "swift_retain counters hits=%llu bails=%llu",
          (unsigned long long)cpu.rt_hits[3], (unsigned long long)cpu.rt_bails[3]);
    CHECK(cpu.rt_hits[4] == 3 && cpu.rt_bails[4] == 1, "swift_release counters hits=%llu bails=%llu",
          (unsigned long long)cpu.rt_hits[4], (unsigned long long)cpu.rt_bails[4]);
    for (int s = 0; s < 5; s++) {
        uint64_t sum = 0;
        for (int w = 0; w < 8; w++) sum += m.stats.rt_bail_why[s][w];
        CHECK(sum == cpu.rt_bails[s], "rt_bail_why[%d] sum=%llu != bails=%llu",
              s, (unsigned long long)sum, (unsigned long long)cpu.rt_bails[s]);
    }
    CHECK(m.stats.hle_rt_installed[0] >= 1 && m.stats.hle_rt_installed[1] >= 1 && m.stats.hle_rt_installed[2] >= 1 &&
          m.stats.hle_rt_installed[3] >= 1 && m.stats.hle_rt_installed[4] >= 1,
          "runtime inline install counters: %llu %llu %llu %llu %llu",
          (unsigned long long)m.stats.hle_rt_installed[0], (unsigned long long)m.stats.hle_rt_installed[1],
          (unsigned long long)m.stats.hle_rt_installed[2], (unsigned long long)m.stats.hle_rt_installed[3],
          (unsigned long long)m.stats.hle_rt_installed[4]);

    hv_hle_init();
    free(pt_mem);
    free(code_mem);
    free(data_mem);
    hv_machine_free(&m);
}

static void test_rt_noop_learn_without_stats(void) {
    printf("rt_noop_cls learning without HV_STATS/HV_HLE_RT_STATS...\n");
    static HvMachine m;
    static HvCpu cpu;
    hv_hle_init();
    hv_knob[HV_K_HLE] = 1;

    hv_machine_init(&m, 4 << 20);
    m.chain = 1;
    m.stats_interval = 0;
    m.hle_rt = 1;
    m.hle_rt_stats = 0;
    m.stop_pc = STOP_VA;

    const uint64_t sh_pa = 0x83000000ull;
    const uint64_t sh_va = 0x180000000ull; /* in dyld shared cache range [0x180000000, 0x300000000) */
    pt_mem = aligned_alloc(PAGE_SIZE, PT_SIZE);
    code_mem = aligned_alloc(PAGE_SIZE, PAGE_SIZE);
    data_mem = aligned_alloc(PAGE_SIZE, DATA_SIZE);
    uint8_t *sh_mem = aligned_alloc(PAGE_SIZE, PAGE_SIZE);
    memset(pt_mem, 0, PT_SIZE);
    memset(code_mem, 0, PAGE_SIZE);
    memset(data_mem, 0, DATA_SIZE);
    memset(sh_mem, 0, PAGE_SIZE);
    pt_next = 0;
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt_mem, 0);
    hv_machine_add_ram(&m, CODE_PA, PAGE_SIZE, code_mem, 1);
    hv_machine_add_ram(&m, DATA_PA, DATA_SIZE, data_mem, 0);
    hv_machine_add_ram(&m, sh_pa, PAGE_SIZE, sh_mem, 0);

    enum { RETAIN_OFF = 0x100, RELEASE_OFF = 0x200 };
    uint32_t *retain_fn = (uint32_t *)(code_mem + RETAIN_OFF);
    uint32_t *release_fn = (uint32_t *)(code_mem + RELEASE_OFF);
    make_inline_fn(retain_fn, 0, CODE_VA + RETAIN_OFF, CODE_VA + 0x4000, 0x401);
    make_inline_fn(release_fn, 0, CODE_VA + RELEASE_OFF, CODE_VA + 0x4000, 0x402);

    HvHleSig sigs[2];
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_RETAIN, 0, HV_HLE_SIG_PREFIX, retain_fn, 16, 0, 0, 0, &sigs[0]) == HV_HLE_OK, "noop retain sig");
    CHECK(hv_hle_compute_sig_ex(HV_HLE_OBJC_RELEASE, 0, HV_HLE_SIG_PREFIX, release_fn, 16, 0, 0, 0, &sigs[1]) == HV_HLE_OK, "noop release sig");
    hv_hle_set_table(sigs, 2);

    uint64_t r0 = alloc_table();
    map_16k(r0, CODE_VA, CODE_PA, (3ull << 6));
    for (uint32_t i = 0; i < DATA_PAGES; i++)
        map_16k(r0, DATA_VA + i * PAGE_SIZE, DATA_PA + i * PAGE_SIZE, (1ull << 6) | (1ull << 54));
    map_16k(r0, sh_va, sh_pa, (3ull << 6)); /* RO user page */

    hv_cpu_reset(&cpu, &m);
    cpu.ttbr0_el1 = r0;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = (16ull << 0) | (2ull << 14) | (16ull << 16) | (1ull << 30);
    cpu.sctlr_el1 |= 1u;
    cpu.cpacr_el1 = 3u << 20;
    cpu.el = 0;
    cpu.spsel = 0;
    cpu.sp = DATA_VA + 0x3800;
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 1);
    prewarm_tlb(&cpu, DATA_VA, DATA_SIZE, 0);
    prewarm_tlb(&cpu, sh_va, PAGE_SIZE, 0);

    uint64_t noop_cls_va = sh_va + 0x000, non_noop_cls_va = sh_va + 0x100;
    uint64_t noop_bkt_va = sh_va + 0x400, non_noop_bkt_va = sh_va + 0x500;
    uint64_t sel_ret_va = sh_va + 0x600, sel_rel_va = sh_va + 0x610;
    uint64_t ret_imp_va = sh_va + 0x800, mov_imp_va = sh_va + 0x804;
    memcpy(sh_mem + 0x600, "retain", 7);
    memcpy(sh_mem + 0x610, "release", 8);
    *(uint32_t *)(sh_mem + 0x800) = 0xd65f03c0u; /* ret */
    *(uint32_t *)(sh_mem + 0x804) = 0xaa0003e0u; /* mov x0, x0 */
    uint64_t *nc = (uint64_t *)(sh_mem + 0x000);
    uint64_t *bc = (uint64_t *)(sh_mem + 0x100);
    nc[2] = noop_bkt_va | (1ull << 48);
    bc[2] = non_noop_bkt_va | (1ull << 48);
    uint64_t *nb = (uint64_t *)(sh_mem + 0x400);
    uint64_t *bb = (uint64_t *)(sh_mem + 0x500);
    nb[0] = ret_imp_va; nb[1] = sel_ret_va;
    nb[2] = ret_imp_va; nb[3] = sel_rel_va;
    bb[0] = mov_imp_va; bb[1] = sel_ret_va;
    bb[2] = mov_imp_va; bb[3] = sel_rel_va;

    uint64_t obj_va = DATA_VA + 0x2000;
    uint64_t *obj_isa = (uint64_t *)(data_mem + 0x2000);
    *obj_isa = noop_cls_va;

    /* Before learning: 256 raw_isa bails populate rt_bail_samp even with stats off. */
    for (int i = 0; i < 256; i++) {
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
        CHECK(cpu.x[9] == 1, "noop retain before learn iter %d did not bail", i);
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
        CHECK(cpu.x[9] == 1, "noop release before learn iter %d did not bail", i);
    }
    *obj_isa = non_noop_cls_va;
    for (int i = 0; i < 256; i++) {
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
        seed_canary_regs(&cpu);
        run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    }
    CHECK(m.stats.rt_bail_samp[0][1].isa == noop_cls_va && m.stats.rt_bail_samp[2][1].isa == noop_cls_va,
          "raw_isa sample not recorded with stats off: ret=%#llx rel=%#llx",
          (unsigned long long)m.stats.rt_bail_samp[0][1].isa,
          (unsigned long long)m.stats.rt_bail_samp[2][1].isa);
    CHECK(cpu.rt_hits[1] == 0 && cpu.rt_bails[1] == 0 && m.stats.rt_bail_why[1][0] == 0,
          "stats counters should stay off when HV_HLE_RT_STATS=0");

    /* Trigger periodic rt_noop_maintain on cpu 0 by rolling cpu 0 blocks to 0x10000. */
    *obj_isa = noop_cls_va;
    cpu.pc_state->blocks = 0xffff;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(m.stats.rt_noop_cls[0][0] == noop_cls_va && m.stats.rt_noop_cls[0][1] == 0,
          "retain noop class not learned: %#llx %#llx",
          (unsigned long long)m.stats.rt_noop_cls[0][0], (unsigned long long)m.stats.rt_noop_cls[0][1]);
    CHECK(m.stats.rt_noop_cls[1][0] == noop_cls_va && m.stats.rt_noop_cls[1][1] == 0,
          "release noop class not learned: %#llx %#llx",
          (unsigned long long)m.stats.rt_noop_cls[1][0], (unsigned long long)m.stats.rt_noop_cls[1][1]);

    /* Subsequent calls hit inline fast path for noop class, bail for non-noop class. */
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0 && cpu.x[0] == obj_va, "learned retain noop did not hit inline");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 0, "learned release noop did not hit inline");
    *obj_isa = non_noop_cls_va;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1, "non-noop retain should still bail");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1, "non-noop release should still bail");

    /* Re-verification drops a class whose cached IMP stops being bare RET. */
    *(uint32_t *)(sh_mem + 0x800) = 0xaa0003e0u;
    m.stats.rt_noop_last_t = 0;
    m.stats.rt_noop_verify_t = 0;
    cpu.pc_state->blocks = 0xffff;
    *obj_isa = noop_cls_va;
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(m.stats.rt_noop_cls[0][0] == 0 && m.stats.rt_noop_cls[1][0] == 0,
          "re-verify failed to drop changed noop class: ret=%#llx rel=%#llx",
          (unsigned long long)m.stats.rt_noop_cls[0][0], (unsigned long long)m.stats.rt_noop_cls[1][0]);
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RETAIN_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1, "dropped retain class should bail again");
    seed_canary_regs(&cpu);
    run_call(&m, &cpu, CODE_VA + RELEASE_OFF, obj_va, 0, 0);
    CHECK(cpu.x[9] == 1, "dropped release class should bail again");

    hv_hle_init();
    free(sh_mem);
    free(pt_mem);
    free(code_mem);
    free(data_mem);
    hv_machine_free(&m);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    hv_hle_init();
    test_eligibility_and_file();
    test_jit_hle_routines();
    test_jit_mem_inline();
    test_jit_runtime_inline();
    test_rt_noop_learn_without_stats();
    printf("test_hle: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
