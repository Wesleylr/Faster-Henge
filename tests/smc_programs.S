// HV_SMC_FINE: a store into the same 16 KB page as translated code, but in another
// 256-byte chunk, must leave the translation alone; a store into the code chunk itself
// must invalidate it and the next call must run the new instruction.
#include "harness.h"

    .arch armv8.4-a
    .text
    .p2align 14
    .globl _smc_programs_begin
    .globl _smc_programs_finish
_smc_programs_begin:

PROGRAM p_smc_fine
    mov x19, x0              // base of this 16 KB page
    mov x1, #0               // sum of the calls
    bl 3f
    mov x8, x0
    add x1, x1, x0           // 1
    add x5, x19, #0x3000     // data word in the same 16 KB page, chunk 48
    mov w6, #0x1234
    str w6, [x5]
    ldr w7, [x5]             // must be 0x1234
    bl 3f
    mov x9, x0
    add x1, x1, x0           // still 1: the data store must not have invalidated the code
    adr x2, 3f
    ldr w3, 4f
    str w3, [x2]             // rewrite the code word: must invalidate this page
    bl 3f
    mov x10, x0
    add x1, x1, x0           // 2
    b 5f
3:  mov x0, #1
    ret
4:  mov x0, #2
5:
END p_smc_fine

    .p2align 14
_smc_programs_finish:
