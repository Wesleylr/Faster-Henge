#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
}

static void run_call(HvMachine *m, HvCpu *cpu, uint64_t fn_va, uint64_t x0, uint64_t x1, uint64_t x2) {
    cpu->x[0] = x0;
    cpu->x[1] = x1;
    cpu->x[2] = x2;
    cpu->x[30] = STOP_VA;
    cpu->pc = fn_va;
    cpu->el = 0;
    cpu->spsel = 0;
    int r = hv_run(cpu);
    CHECK(r == HV_EXIT_HALT && cpu->pc == STOP_VA, "hv_run returned %d pc=%llx (want %llx)",
          r, (unsigned long long)cpu->pc, (unsigned long long)STOP_VA);
    (void)m;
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
    make_memmove_fallback(mm_fn, 24);
    make_canary_fn(bz_fn, 16, 8);
    make_canary_fn(ms_fn, 16, 9);
    make_canary_fn(mc_fn, 16, 10);
    make_canary_fn(sl_fn, 16, 11);
    make_canary_fn(sc_fn, 16, 12);
    make_canary_fn(sn_fn, 16, 13);
    make_canary_fn(sln_fn, 16, 14);
    make_canary_fn(mch_fn, 16, 7);

    HvHleSig sigs[9];
    CHECK(hv_hle_compute_sig(HV_HLE_MEMMOVE, mm_fn, 24, 10 * 4, &sigs[0]) == HV_HLE_OK, "mm sig");
    CHECK(hv_hle_compute_sig(HV_HLE_BZERO, bz_fn, 16, 8 * 4, &sigs[1]) == HV_HLE_OK, "bz sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMSET, ms_fn, 16, 9 * 4, &sigs[2]) == HV_HLE_OK, "ms sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMCMP, mc_fn, 16, 10 * 4, &sigs[3]) == HV_HLE_OK, "mc sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRLEN, sl_fn, 16, 11 * 4, &sigs[4]) == HV_HLE_OK, "sl sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRCMP, sc_fn, 16, 12 * 4, &sigs[5]) == HV_HLE_OK, "sc sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRNCMP, sn_fn, 16, 13 * 4, &sigs[6]) == HV_HLE_OK, "sn sig");
    CHECK(hv_hle_compute_sig(HV_HLE_STRNLEN, sln_fn, 16, 14 * 4, &sigs[7]) == HV_HLE_OK, "sln sig");
    CHECK(hv_hle_compute_sig(HV_HLE_MEMCHR, mch_fn, 16, 7 * 4, &sigs[8]) == HV_HLE_OK, "mch sig");
    hv_hle_set_table(sigs, 9);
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

    CHECK(m.stats.hle_matched == 9 && m.stats.hle_installed == 9, "stats matched=%llu installed=%llu",
          (unsigned long long)m.stats.hle_matched, (unsigned long long)m.stats.hle_installed);
    CHECK(m.stats.hle_hits > 0 && m.stats.hle_bails >= 6, "stats hits=%llu bails=%llu",
          (unsigned long long)m.stats.hle_hits, (unsigned long long)m.stats.hle_bails);
    for (int k = 0; k < HV_HLE_COUNT; k++)
        CHECK(m.stats.hle_hits_id[k] > 0, "routine %s had 0 hits", hv_hle_name((uint8_t)k));

    /* 8. HV_SUPERBLOCKS=1 boundary: conditional branch followed by HLE entry must break before HLE entry. */
    printf("HV_SUPERBLOCKS=1 entry boundary...\n");
    hv_knob[HV_K_SUPERBLOCKS] = 1;
    hv_hle_set_table(sigs, 9);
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

    free(ref);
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
    printf("test_hle: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}
