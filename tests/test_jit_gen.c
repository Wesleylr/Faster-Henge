/* Two-generation JIT invariants:
   - nursery/tenured split alignment
   - first-time blocks land in nursery
   - minor flush evicts young blocks, records valid ones in evicted_filter, preserves tenured blocks
   - evicted live blocks promote directly to tenured on next translation
   - one-way chaining invariant: tenured slots never chain directly into young blocks
   - SMC invalidation clears tenured_code_pages/tenured_smc_mask and survives minor flush
   - young xslot entries live in isolated young_xslot_* / young_xhead pools and clear on minor flush without touching tenured xslots
   - hv_invalidate_code drains both tenured xhead and young_xhead chains
   - young_xslot_hash and xslot_hash double independently without cross-contamination
   - young_hash isolates young blocks from m->hash and clears in O(1) on minor flush
   - rapid minor flushes while tenured is full escalate to a major flush
   - major flush drops both generations and resets filter/counters */
#include "harness.h"
#include "mmu.h"
#include <stdlib.h>

static int checks, failures;

static void check(const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        fprintf(stderr, "test_jit_gen: FAIL: %s: got %llu (0x%llx), want %llu (0x%llx)\n",
                what, (unsigned long long)got, (unsigned long long)got,
                (unsigned long long)want, (unsigned long long)want);
        failures++;
    }
}

static void el0_setup(HvCpu *cpu) {
    cpu->el = 0;
    cpu->spsel = 0;
}

static uint64_t run_guest_at(HvMachine *m, uint8_t *stack, uint8_t *code, size_t len, uint64_t x0) {
    static HvCpu init, got;
    memset(&init, 0, sizeof init);
    seed_cpu(&init, 1, (uint64_t)(uintptr_t)stack + 32768);
    init.x[0] = x0;
    TestProgram copy = {"gen", NULL, code, code + len};
    int failed = run_jit(m, &copy, &init, &got, el0_setup);
    check("run_jit completed", failed, 0);
    return got.x[0];
}

static HvMachine m;

int main(void) {
    setenv("HV_JIT_GEN", "1", 1);
    setenv("HV_JIT_RING", "0", 1);
    setenv("HV_JIT_NURSERY_MB", "2", 1);
    setenv("HV_COMPACT_JIT_METADATA", "1", 1);

    if (hv_machine_init(&m, 8 << 20) != 0) {
        fprintf(stderr, "test_jit_gen: hv_machine_init failed\n");
        return 1;
    }

    uint8_t *stack = aligned_alloc(16384, 65536);
    uint8_t *pgA = aligned_alloc(16384, 16384);
    uint8_t *pgC = aligned_alloc(16384, 16384);
    memset(stack, 0, 65536);
    memset(pgA, 0, 16384);
    memset(pgC, 0, 16384);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)stack, 65536, stack, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)pgA, 16384, pgA, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)pgC, 16384, pgC, 0);

    HvRam *ramA = hv_ram_lookup(&m, (uint64_t)(uintptr_t)pgA);
    HvRam *ramC = hv_ram_lookup(&m, (uint64_t)(uintptr_t)pgC);
    uint64_t paA = (uint64_t)(uintptr_t)pgA;
    uint64_t paC = (uint64_t)(uintptr_t)pgC;

    /* 1. Split alignment checks (8 MB total, 2 MB nursery, 6 MB tenured). */
    check("jit_gen_on", m.jit_gen_on, 1);
    check("tenured_cap = 6MB", m.jit.tenured_cap * 4, 6ull << 20);
    check("nursery_cap = 2MB", m.jit.nursery_cap * 4, 2ull << 20);
    check("nursery_base == tenured_cap", m.jit.nursery_base, m.jit.tenured_cap);
    check("nursery_base chunk aligned", m.jit.nursery_base % HV_JIT_CHUNK_WORDS, 0);
    check("young_slot_base 64-aligned", m.young_slot_base % 64, 0);

    /* Program A: movz x0, #11; b +8; nop; br/ret via stop_pc (add x0, x0, #1; nop) */
    uint32_t progA[] = {
        0xd2800160u, /* movz x0, #11 */
        0x14000002u, /* b +8 (to progA[3]) */
        0xd503201fu, /* nop */
        0x91000400u, /* add x0, x0, #1 */
        0xd503201fu, /* nop (stop_pc) */
    };
    memcpy(pgA, progA, sizeof progA);
    /* Program C: movz x0, #99; nop */
    uint32_t progC[] = {
        0xd2800c60u, /* movz x0, #99 */
        0xd503201fu, /* nop (stop_pc) */
    };
    memcpy(pgC, progC, sizeof progC);

    /* 2. First run: A lands in nursery (young). */
    uint64_t r = run_guest_at(&m, stack, pgA, sizeof progA - 4, 0);
    check("first run A result", r, 12);
    check("first run A in young", m.young_nblocks > 0, 1);
    check("first run tenured empty", m.nblocks, 0);
    check("first run tenured_code_pages[A] == 0", ramA->tenured_code_pages[0], 0);
    HvBlock *bA_young = hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]);
    check("bA_young found", bA_young != NULL, 1);
    check("bA_young not tenured", bA_young ? hv_block_is_tenured(bA_young) : 1, 0);
    check("bA_young in young_hash", m.young_hash[hv_young_block_hash(paA, paA, 0)] != NULL, 1);
    check("bA_young absent from tenured hash", m.hash[hv_block_hash(paA, paA, 0)] == NULL, 1);

    /* 3. Minor flush evicts A and records it in evicted_filter. */
    hv_flush_nursery(&m);
    check("after minor flush young empty", m.young_nblocks, 0);
    check("after minor flush nursery_used reset", m.jit.nursery_used, 0);
    check("after minor flush minor_flushes == 1", m.stats.minor_flushes, 1);
    check("after minor flush A evicted from hash",
          hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]) == NULL, 1);
    check("after minor flush young_hash cleared", m.young_hash[hv_young_block_hash(paA, paA, 0)] == NULL, 1);
    check("after minor flush code_pages[A] cleared", ramA->code_pages[0], 0);

    /* 4. Second run: A promotes straight to tenured; C (first-time) stays in nursery. */
    r = run_guest_at(&m, stack, pgA, sizeof progA - 4, 0);
    check("second run A result", r, 12);
    check("A promoted to tenured", m.nblocks > 0, 1);
    check("promoted_blocks > 0", m.stats.promoted_blocks > 0, 1);
    HvBlock *bA_ten = hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]);
    check("bA_ten found", bA_ten != NULL, 1);
    check("bA_ten is tenured", bA_ten ? hv_block_is_tenured(bA_ten) : 0, 1);
    check("bA_ten in tenured hash", m.hash[hv_block_hash(paA, paA, 0)] != NULL, 1);
    check("tenured_code_pages[A] == 1", ramA->tenured_code_pages[0], 1);

    uint64_t rC = run_guest_at(&m, stack, pgC, sizeof progC - 4, 0);
    check("first run C result", rC, 99);
    HvBlock *bC_young = hv_block_find(&m, hv_block_hash(paC, paC, 0), paC, paC, 0, ramC->page_gen[0]);
    check("bC_young found", bC_young != NULL, 1);
    check("bC_young not tenured", bC_young ? hv_block_is_tenured(bC_young) : 1, 0);
    check("bC_young in young_hash", m.young_hash[hv_young_block_hash(paC, paC, 0)] != NULL, 1);
    check("bC_young absent from tenured hash", m.hash[hv_block_hash(paC, paC, 0)] == NULL, 1);
    check("tenured_code_pages[C] == 0", ramC->tenured_code_pages[0], 0);

    /* 5. One-way chaining invariant via hv_chain_resolve: tenured slot refuses young target. */
    uint32_t ten_slot = 0;
    uint32_t young_slot = m.young_slot_base;
    m.slots[ten_slot] = 0;
    HvCpu *cpu0 = m.cpus[0];
    cpu0->el = 0;
    cpu0->cpacr_el1 = 3u << 20;
    cpu0->pc_state->irq_line = 0;
    cpu0->pc_state->fiq_line = 0;
    hv_tlb_flush(cpu0);
    /* Install exec TLB entry for C so hv_chain_resolve reaches the generation guard. */
    HvTlbEntry *te = hv_tlb_ent(cpu0, (paC >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
    te->exec_tag = hv_exec_key(paC, 0);
    te->addend = 0;
    void *res = hv_chain_resolve(cpu0, ten_slot, paC);
    check("hv_chain_resolve refuses tenured->young", res == NULL, 1);
    check("tenured slot stays unchained", m.slots[ten_slot], 0);
    /* Same young target from a young slot IS allowed. */
    res = hv_chain_resolve(cpu0, young_slot, paC);
    check("hv_chain_resolve allows young->young", res != NULL, 1);
    m.slots[young_slot] = 0;

    /* 6. Young xslots stay completely isolated from tenured xslot pool. */
    check("set tenured xslot", hv_xslot_set_xa(&m, ten_slot, 0x1000), 0);
    check("set young xslot", hv_xslot_set_xa(&m, young_slot, 0x2000), 0);
    check("tenured nxslots == 1", m.nxslots, 1);
    check("young nyoung_xslots == 1", m.nyoung_xslots, 1);
    check("tenured xslot lookup", hv_xslot_find_locked(&m, ten_slot, NULL) != NULL, 1);
    check("young xslot lookup", hv_xslot_find_locked(&m, young_slot, NULL) != NULL, 1);
    /* Link both into ramA's page 0 cross-page lists to verify minor flush & SMC invalidation. */
    uint32_t txid = 0, yxid = 0;
    HvXSlot *txs = hv_xslot_find_locked(&m, ten_slot, &txid);
    HvXSlot *yxs = hv_xslot_find_locked(&m, young_slot, &yxid);
    txs->xpa = paA | 1; hv_xslot_xlist_push(&m, 0, &ramA->xhead[0], &m.nxchained, txid, txs);
    yxs->xpa = paA | 1; hv_xslot_xlist_push(&m, 1, &ramA->young_xhead[0], &m.nyoung_xchained, yxid, yxs);

    /* 7. Second minor flush: A survives with write protection; C is dropped & unprotected; young xslot pool cleared. */
    hv_flush_nursery(&m);
    check("A survives second minor flush",
          hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]) == bA_ten, 1);
    check("C dropped by second minor flush",
          hv_block_find(&m, hv_block_hash(paC, paC, 0), paC, paC, 0, ramC->page_gen[0]) == NULL, 1);
    check("code_pages[A] preserved after minor flush", ramA->code_pages[0], 1);
    check("code_pages[C] cleared after minor flush", ramC->code_pages[0], 0);
    check("tenured xbit preserved", hv_slot_is_xpage(&m, ten_slot), 1);
    check("young xbit cleared", hv_slot_is_xpage(&m, young_slot), 0);
    check("tenured xslot preserved", m.nxslots, 1);
    check("tenured xhead preserved", ramA->xhead[0], txid + 1);
    check("tenured nxchained preserved", m.nxchained, 1);
    check("young xslot pool reset", m.nyoung_xslots, 0);
    check("young xhead cleared", ramA->young_xhead[0], 0);
    check("young nyoung_xchained cleared", m.nyoung_xchained, 0);
    check("re-add young xslot succeeds", hv_xslot_set_xa(&m, young_slot, 0x3000), 0);
    check("young xslot added without growing tenured nxslots", m.nxslots, 1);
    check("young nyoung_xslots == 1 after re-add", m.nyoung_xslots, 1);
    /* Link young xslot into ramA->young_xhead[0] so SMC invalidation drains both xhead and young_xhead. */
    yxs = hv_xslot_find_locked(&m, young_slot, &yxid);
    yxs->xpa = paA | 1; hv_xslot_xlist_push(&m, 1, &ramA->young_xhead[0], &m.nyoung_xchained, yxid, yxs);
    m.slots[ten_slot] = 0x1234;
    m.slots[young_slot] = 0x5678;

    /* 8. SMC invalidation on tenured page A updates code, clears tenured_code_pages, and drains BOTH xheads. */
    uint32_t new_mov = 0xd2800540u; /* movz x0, #42 */
    memcpy(pgA, &new_mov, 4);
    hv_invalidate_code(&m, paA);
    check("tenured xhead drained on SMC", ramA->xhead[0], 0);
    check("young xhead drained on SMC", ramA->young_xhead[0], 0);
    check("tenured slot unchained on SMC", m.slots[ten_slot], 0);
    check("young slot unchained on SMC", m.slots[young_slot], 0);
    check("tenured nxchained == 0 after SMC", m.nxchained, 0);
    check("young nyoung_xchained == 0 after SMC", m.nyoung_xchained, 0);
    check("tenured_code_pages[A] cleared on SMC", ramA->tenured_code_pages[0], 0);
    check("tenured_smc_mask[A] cleared on SMC", ramA->tenured_smc_mask[0], 0);
    r = run_guest_at(&m, stack, pgA, sizeof progA - 4, 0);
    check("post-SMC run executes new code (42+1)", r, 43);

    /* 9. Major flush drops both generations and resets filter and both xslot pools. */
    hv_flush_blocks(&m);
    check("major flush clears tenured nblocks", m.nblocks, 0);
    check("major flush clears young_nblocks", m.young_nblocks, 0);
    check("major flush resets jit.used", m.jit.used, 0);
    check("major flush resets jit.nursery_used", m.jit.nursery_used, 0);
    check("major flush clears nxslots", m.nxslots, 0);
    check("major flush clears nyoung_xslots", m.nyoung_xslots, 0);
    check("major flush resets tenured_full_minors", m.tenured_full_minors, 0);
    check("major flush counted", m.stats.major_flushes, 1);
    int filter_nonzero = 0;
    for (uint32_t i = 0; i < HV_EVICTED_FILTER_BYTES; i++)
        if (m.evicted_filter[i]) { filter_nonzero = 1; break; }
    check("major flush zeroes evicted_filter", filter_nonzero, 0);

    /* 10. Rapid minor flushes while tenured is full escalate to a major flush on the 3rd call. */
    m.jit.used = m.jit.tenured_cap;
    hv_flush_nursery(&m);
    check("full-tenured minor 1 does not escalate", m.stats.major_flushes, 1);
    check("full-tenured minor 1 count == 1", m.tenured_full_minors, 1);
    hv_flush_nursery(&m);
    check("full-tenured minor 2 does not escalate", m.stats.major_flushes, 1);
    check("full-tenured minor 2 count == 2", m.tenured_full_minors, 2);
    hv_flush_nursery(&m);
    check("full-tenured minor 3 escalates to major", m.stats.major_flushes, 2);
    check("escalation resets jit.used", m.jit.used, 0);
    check("escalation resets tenured_full_minors", m.tenured_full_minors, 0);

    hv_machine_free(&m);

    /* 11. Independent pool growth regression: young_xslot_hash (1<<16 -> 1<<17) and
       tenured xslot_hash (1<<18 -> 1<<19) double independently; minor flush drops only young. */
    setenv("HV_JIT_NURSERY_MB", "8", 1);
    memset(&m, 0, sizeof m);
    if (hv_machine_init(&m, 32 << 20) != 0) {
        fprintf(stderr, "test_jit_gen: second hv_machine_init failed\n");
        return 1;
    }
    uint32_t ten_fill = (1u << 18);
    check("32MB machine has room for ten_fill", m.young_slot_base > ten_fill, 1);
    for (uint32_t s = 0; s < ten_fill; s++)
        if (hv_xslot_set_xa(&m, s, 0x100000ull + s) != 0) {
            check("insert tenured xslot", 1, 0);
            break;
        }
    check("tenured xslot_hash_cap still 1<<18", m.xslot_hash_cap, 1u << 18);
    check("insert triggering tenured hash grow", hv_xslot_set_xa(&m, ten_fill, 0x999999ull), 0);
    check("tenured xslot_hash_cap doubled to 1<<19", m.xslot_hash_cap, 1u << 19);
    uint32_t young_cap = 1u << 16;
    check("32MB machine has room for young_fill", m.young_slot_base + young_cap < m.max_slots, 1);
    for (uint32_t s = 0; s < young_cap; s++)
        if (hv_xslot_set_xa(&m, m.young_slot_base + s, 0x200000ull + s) != 0) {
            check("insert young xslot", 1, 0);
            break;
        }
    check("young_xslot_hash_cap still 1<<16", m.young_xslot_hash_cap, 1u << 16);
    check("insert triggering young hash grow", hv_xslot_set_xa(&m, m.young_slot_base + young_cap, 0x888888ull), 0);
    check("young_xslot_hash_cap doubled to 1<<17", m.young_xslot_hash_cap, 1u << 17);
    hv_flush_nursery(&m);
    check("minor flush resets nyoung_xslots", m.nyoung_xslots, 0);
    check("minor flush preserves tenured nxslots", m.nxslots, ten_fill + 1u);
    HvXSlot *f0 = hv_xslot_find_locked(&m, 0, NULL);
    HvXSlot *flast = hv_xslot_find_locked(&m, ten_fill - 1u, NULL);
    HvXSlot *fextra = hv_xslot_find_locked(&m, ten_fill, NULL);
    check("tenured xslot 0 preserved", f0 && f0->xa == 0x100000ull, 1);
    check("tenured xslot last preserved", flast && flast->xa == 0x100000ull + (ten_fill - 1u), 1);
    check("tenured extra xslot preserved", fextra && fextra->xa == 0x999999ull, 1);
    check("young xslot gone after minor flush", hv_xslot_find_locked(&m, m.young_slot_base, NULL) == NULL, 1);

    hv_machine_free(&m);
    free(stack);
    free(pgA);
    free(pgC);

    printf("test_jit_gen: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
