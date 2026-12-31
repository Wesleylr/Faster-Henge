#ifndef HENGEVM_DISPATCH_H
#define HENGEVM_DISPATCH_H

#include "cpu.h"
#include "machine.h"

/* Runs translated code until the CPU halts, the test stop PC is reached, or
   something the dispatcher cannot handle happens. Returns the HV_EXIT_* reason. */
int hv_run(HvCpu *cpu);
/* Runs a single block (after interrupt checks). */
int hv_run_one(HvCpu *cpu);

/* Drops every translated block (the JIT region is reused from the start). */
void hv_flush_blocks(HvMachine *m);
/* Drops only the nursery (young) generation, preserving tenured blocks and their chains. */
void hv_flush_nursery(HvMachine *m);
/* Re-mark metadata slabs as in-use (MADV_FREE_REUSE) before writing past the flush mark. */
void hv_jit_meta_reuse_blocks(HvMachine *m, uint32_t need);
void hv_jit_meta_reuse_blocks_gen(HvMachine *m, uint32_t need, int tenured);
void hv_jit_meta_reuse_slots(HvMachine *m, uint32_t need);
void hv_jit_meta_reuse_slots_gen(HvMachine *m, uint32_t need, int tenured);
void hv_jit_meta_reuse_blocks_ring(HvMachine *m, uint32_t part, uint32_t need_rel);
void hv_jit_meta_reuse_slots_ring(HvMachine *m, uint32_t part, uint32_t need_rel);

/* Multi-part ring JIT (HV_JIT_RING=1): open/reserve inside a part, pick victim, evict one part. */
int hv_ring_open_part(HvMachine *m, uint32_t gi, uint8_t *part_out, uint64_t *part_gen_out);
uint32_t *hv_ring_reserve_part_chunk(HvMachine *m, uint8_t part, uint64_t part_gen, size_t words);
uint32_t hv_ring_pick_victim(HvMachine *m, uint32_t avoid_gi);
void hv_ring_evict_part(HvMachine *m, uint32_t p);

void hv_enter(HvCpu *cpu, void *block);
/* While hv_run runs, the host FPCR/FPSR hold the guest's; these move them in and out. */
void hv_fp_enter(HvCpu *cpu);
void hv_fp_leave(HvCpu *cpu);

void hv_debug_el0_in_kernel(HvCpu *cpu, const char *what);

#endif
