// HV_SMC_FINE: fine-grained self-modifying-code invalidation.
#include "harness.h"
#include <stdlib.h>

DECLARE_PROGRAM(p_smc_fine);

static HvMachine m;
static uint8_t *stack;
static uint8_t *code;
static int failures, checks;

static void check(const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        printf("  smc: %s = %llx, expected %llx\n", what, (unsigned long long)got, (unsigned long long)want);
        failures++;
    }
}

static int run_fine(void) {
    static HvCpu init, got;
    static const TestProgram p = TEST_PROGRAM(p_smc_fine);
    size_t len = (const char *)p.end - (const char *)p.start + 4;
    memcpy(code, p.start, len);
    memset(&init, 0, sizeof init);
    seed_cpu(&init, 21, (uint64_t)(uintptr_t)stack + 32768);
    init.x[0] = (uint64_t)(uintptr_t)code;
    TestProgram copy = {p.name, NULL, code, code + len};
    int failed = run_jit(&m, &copy, &init, &got, NULL);
    check("run completed", failed, 0);
    check("first call", got.x[8], 1);
    check("second call after the data store", got.x[9], 1);
    check("third call after the code rewrite", got.x[10], 2);
    check("sum of calls", got.x[1], 4);
    check("data store landed", got.x[7], 0x1234);
    return failed;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    hv_machine_init(&m, 4 << 20);
    stack = aligned_alloc(16384, 65536);
    code = aligned_alloc(16384, 16384);
    memset(stack, 0, 65536);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)stack, 65536, stack, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)code, 16384, code, 0);
    m.trace = getenv("HV_TRACE") != NULL;
    hv_knob[HV_K_SMCFINE] = 1; /* this test checks the fine mode; step 5 switches it off */
    HvRam *ram = hv_ram_lookup(&m, (uint64_t)(uintptr_t)code);
    uint64_t pa = (uint64_t)(uintptr_t)code;
    uint64_t pg = (pa - ram->pa) >> HV_TLB_PAGE_BITS;

    /* 1. Guest program: store to a non-code chunk, then to a code word. */
    uint64_t flush0 = m.stats.flush_smc, skips0 = m.stats.smc_fine_skips;
    run_fine();
    check("code writes after a data write and a code rewrite", m.stats.flush_smc - flush0, 1);
    check("data write skipped invalidation", (m.stats.smc_fine_skips - skips0) >= 1, 1);
    check("code page still protected", ram->code_pages[pg], 1);

    /* 2. hv_phys_write: a write to another chunk keeps the page; one to chunk 0 drops it. */
    uint32_t word = 0x11223344;
    uint64_t gen0 = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    flush0 = m.stats.flush_smc;
    hv_phys_write(&m, pa + 0x3000, &word, 4);
    check("phys write to data chunk: generation unchanged", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0);
    check("phys write to data chunk: no flush", m.stats.flush_smc, flush0);
    check("phys write to data chunk: page still code", ram->code_pages[pg], 1);
    hv_phys_write(&m, pa, &word, 4);
    check("phys write to code chunk: generation bumped", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0 + 1);
    check("phys write to code chunk: one flush", m.stats.flush_smc, flush0 + 1);
    check("phys write to code chunk: page unprotected", ram->code_pages[pg], 0);
    check("phys write to code chunk: mask cleared", ram->smc_mask[pg], 0);

    /* 3. DMA (device writes host memory then calls hv_dma_written). */
    run_fine();
    gen0 = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    flush0 = m.stats.flush_smc;
    memcpy(ram->host + (pa - ram->pa) + 0x3000, &word, 4);
    hv_dma_written(&m, pa + 0x3000, 4);
    check("dma to data chunk: generation unchanged", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0);
    check("dma to data chunk: no flush", m.stats.flush_smc, flush0);
    memcpy(ram->host + (pa - ram->pa), &word, 4);
    hv_dma_written(&m, pa, 4);
    check("dma to code chunk: generation bumped", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0 + 1);
    check("dma to code chunk: one flush", m.stats.flush_smc, flush0 + 1);

    /* 4. A translation in flight (xlating + xlate_page): a data-chunk write records its
       chunk in xlate_wmask without dropping the whole page; a code-chunk write still drops. */
    run_fine();
    gen0 = __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE);
    flush0 = m.stats.flush_smc;
    uint64_t key = (ram->pa + (pg << HV_TLB_PAGE_BITS)) | 1ull;
    HvPerCpu *pcs = &m.percpu[0];
    __atomic_store_n(&pcs->xlate_wmask, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&pcs->xlate_page, key, __ATOMIC_SEQ_CST);
    __atomic_store_n(&ram->xlating[pg], 1, __ATOMIC_SEQ_CST);
    hv_phys_write(&m, pa + 0x3000, &word, 4);
    uint64_t wmask = __atomic_exchange_n(&pcs->xlate_wmask, 0, __ATOMIC_SEQ_CST);
    check("xlating data chunk: no page generation bump", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0);
    check("xlating data chunk: no page flush", m.stats.flush_smc, flush0);
    check("xlating data chunk: recorded in xlate_wmask", (wmask & (1ull << (0x3000 >> 8))) != 0, 1);
    hv_phys_write(&m, pa, &word, 4);
    wmask = __atomic_exchange_n(&pcs->xlate_wmask, 0, __ATOMIC_SEQ_CST);
    check("xlating code chunk: generation bumped", __atomic_load_n(&ram->page_gen[pg], __ATOMIC_ACQUIRE), gen0 + 1);
    check("xlating code chunk: one flush", m.stats.flush_smc, flush0 + 1);
    check("xlating code chunk: recorded in xlate_wmask", (wmask & 1ull) != 0, 1);
    __atomic_store_n(&pcs->xlate_page, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&ram->xlating[pg], 0, __ATOMIC_SEQ_CST);

    /* 5. HV_SMC_FINE=0: the old page-granular behaviour (both stores invalidate). */
    hv_knob[HV_K_SMCFINE] = 0;
    flush0 = m.stats.flush_smc;
    run_fine();
    check("coarse fallback: both stores invalidate", m.stats.flush_smc - flush0, 2);
    hv_knob[HV_K_SMCFINE] = 1;

    /* 6. A full block flush zeroes smc_mask and must also clear code_pages so freed code pages
       do not keep trapping every subsequent store as a skipped slow-mem write. */
    hv_flush_blocks(&m);
    run_fine();
    check("before full flush: page protected", ram->code_pages[pg], 1);
    hv_flush_blocks(&m);
    check("after full flush: mask cleared", ram->smc_mask[pg], 0);
    check("after full flush: page unprotected", ram->code_pages[pg], 0);
    skips0 = m.stats.smc_fine_skips;
    hv_phys_write(&m, pa + 0x3000, &word, 4);
    check("after full flush: data write not counted as skip", m.stats.smc_fine_skips, skips0);

    printf("test_smc: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
