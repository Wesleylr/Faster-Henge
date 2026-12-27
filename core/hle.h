#ifndef HENGEVM_HLE_H
#define HENGEVM_HLE_H

#include <stdint.h>

#include "cpu.h"

/* High-level emulation (HLE) of self-contained EL0 leaf libc routines, modelled
   after Stambha's masked-hash signature matcher (stela-engine/src/hle).
   Only lengths, exit offsets, FNV-1a prefix hashes, and SHA-256 digests are
   stored -- never guest instruction bytes. On any refusal (length cap, TLB miss,
   code-page write, watchpoint, or aliasing multi-page overlap), the fast path
   leaves guest state untouched and bails straight to the original first instruction.

   Two extensions beyond Stambha's strict phase-1 rule cover macOS's remaining
   libsystem_platform leaves while staying strictly inside a single 16 KB page:
   - flags == 0, back > 0: entry lies inside a verified enclosing leaf spanning
     [entry - back, entry - back + length) (e.g. memset sharing bzero's tail).
   - HV_HLE_SIG_DATA_PREFIX: [entry - back, entry - back + data_len) is a fixed
     constant table hashed raw; executable code is [entry, entry + length) and
     may reference that window via ADR (not ADRP) or literal LDR (e.g. memcmp/strlen). */

#define HV_HLE_PREFIX_BYTES    32u
#define HV_HLE_MIN_BYTES       32u
#define HV_HLE_MAX_SIG_BYTES   4096u
#define HV_HLE_MAX_DATA_BYTES  256u
#define HV_HLE_MAX_TABLE       64u

#define HV_HLE_SIG_DATA_PREFIX 1u

#define HV_HLE_DEFAULT_MAX_BYTES 65536u
#define HV_HLE_MIN_MAX_BYTES     256u
#define HV_HLE_MAX_MAX_BYTES     (1u << 20)

/* Fast-path tag values in HvHelperInfo.op bits 18..8 (must match host/enter.S). */
#define HV_HLE_TAG_BASE 16u

enum HvHleId {
    HV_HLE_MEMMOVE = 0,
    HV_HLE_BZERO   = 1,
    HV_HLE_MEMSET  = 2,
    HV_HLE_MEMCMP  = 3,
    HV_HLE_STRLEN  = 4,
    HV_HLE_STRCMP  = 5,
    HV_HLE_STRNCMP = 6,
    HV_HLE_STRNLEN = 7,
    HV_HLE_MEMCHR  = 8,
    HV_HLE_COUNT   = 9,
};

enum HvHleRefusal {
    HV_HLE_OK = 0,
    HV_HLE_ERR_LENGTH,
    HV_HLE_ERR_EXIT,
    HV_HLE_ERR_FALLS_THROUGH,
    HV_HLE_ERR_MASKED,
    HV_HLE_ERR_CALL,
    HV_HLE_ERR_REGBR,
    HV_HLE_ERR_SYSTEM,
    HV_HLE_ERR_EXCEPTION,
    HV_HLE_ERR_RESERVED,
    HV_HLE_ERR_EXCLUSIVE,
    HV_HLE_ERR_POINTER,
};

typedef struct HvHleSig {
    uint8_t id;
    uint8_t flags;      /* 0 (code-only enclosing span) or HV_HLE_SIG_DATA_PREFIX */
    uint16_t length;    /* code span (DATA_PREFIX) or total enclosing code span (flags == 0), bytes */
    uint16_t exit;      /* byte offset of the function's exit RET relative to entry */
    uint16_t back;      /* bytes before entry covered by enclosing span or data window */
    uint16_t data_len;  /* DATA_PREFIX only: constant bytes hashed raw at entry - back */
    uint16_t pad;
    uint64_t prefix;    /* FNV-1a 64 over first 32 masked bytes AT entry */
    uint8_t digest[32]; /* SHA-256 over verified span (data bytes raw if DATA_PREFIX, then masked code words) */
} HvHleSig;

void hv_hle_init(void);
int hv_hle_enabled(void);
uint32_t hv_hle_max_bytes(void);
void hv_hle_set_max_bytes(uint32_t bytes);
const char *hv_hle_name(uint8_t id);

/* Replace the active signature table (0 restores the built-in empty/default state). */
void hv_hle_set_table(const HvHleSig *sigs, uint32_t count);
uint32_t hv_hle_table_count(void);
/* Load additional signatures from a text file (one per line:
   "id length exit 0xprefix sha256hex", # comments). Returns entries loaded, or -1 on open error. */
int hv_hle_load_file(const char *path);

/* Check whether code[0..avail_words) (with before_words readable ahead of code
   inside the same 16 KB page) begins with an enabled signature whose entire verified
   span fits inside the page. Returns 1 on match, 0 otherwise. */
int hv_hle_match(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                 uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit);

/* Phase-1 eligibility check and signature calculation (used by tests and tooling). */
uint32_t hv_hle_mask_word(uint32_t word, uint32_t offset, uint32_t length);
int hv_hle_eligible(const uint32_t *words, uint32_t nwords, uint16_t exit_off);
int hv_hle_eligible_span(const uint32_t *entry, uint32_t nwords, uint16_t back,
                         uint16_t data_len, uint8_t flags, uint16_t exit_off);
uint64_t hv_hle_prefix_hash(const uint32_t *words, uint32_t length);
int hv_hle_compute_sig(uint8_t id, const uint32_t *words, uint32_t nwords, uint16_t exit_off, HvHleSig *out);
int hv_hle_compute_sig_span(uint8_t id, const uint32_t *entry, uint32_t nwords, uint16_t back,
                            uint16_t data_len, uint8_t flags, uint16_t exit_off, HvHleSig *out);

/* No-SIMD runtime fast path (core/hle_fast.c, compiled with -mgeneral-regs-only).
   Called from hv_helper_thunk with guest x0..x17 and nzcv saved in cpu.
   Returns 0 if completed (result in cpu->x[0] where applicable), 1 to bail untouched. */
int hv_hle_fast(HvCpu *cpu, uint32_t id);

#endif
