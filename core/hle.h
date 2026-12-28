#ifndef HENGEVM_HLE_H
#define HENGEVM_HLE_H

#include <stdint.h>

#include "cpu.h"

/* High-level emulation (HLE) of EL0 libc / compression / math routines,
   modelled after Stambha's masked-hash signature matcher
   (stela-engine/src/hle). Only lengths, exit offsets, FNV-1a prefix hashes,
   and SHA-256 digests are stored -- never guest instruction bytes. On any
   refusal (length cap, TLB miss, code-page write, watchpoint, or aliasing
   multi-page overlap), the fast path leaves guest state untouched and bails
   straight to the original first instruction.

   Signature flag extensions:
   - flags == 0, back > 0: entry lies inside a verified enclosing leaf spanning
     [entry - back, entry - back + length) (e.g. memset sharing bzero's tail).
   - HV_HLE_SIG_DATA_PREFIX: [entry - back, entry - back + data_len) is a fixed
     constant table hashed raw; executable code is [entry, entry + length) and
     may reference that window via ADR (not ADRP) or literal LDR (e.g. memcmp/strlen).
   - flags2 == HV_HLE_SIG_ANY: exact raw SHA-256 over [entry - back, entry - back + length),
     covering non-leaf / FP routines with BL calls, ADRP/literal pools, PAC hints.
   - HV_HLE_SIG_MASKED: whole-function (back + length) or fixed prefix hashed with
     PC-relative fields masked; no eligibility/RET requirement; used by the
     non-leaf/FP entries and runtime fast paths so relocation changes do not
     invalidate them. */

#define HV_HLE_PREFIX_BYTES    32u
#define HV_HLE_MIN_BYTES       32u
#define HV_HLE_MAX_SIG_BYTES   4096u
#define HV_HLE_MAX_DATA_BYTES  256u
#define HV_HLE_MAX_TABLE       128u

#define HV_HLE_SIG_DATA_PREFIX 1u
#define HV_HLE_SIG_ANY         2u
/* Function span or entry prefix hashed with PC-relative fields masked. */
#define HV_HLE_SIG_MASKED      4u
#define HV_HLE_SIG_PREFIX      HV_HLE_SIG_MASKED

#define HV_HLE_DEFAULT_MAX_BYTES 1048576u
#define HV_HLE_MIN_MAX_BYTES     256u
#define HV_HLE_MAX_MAX_BYTES     (16u << 20)

/* Fast-path tag values in HvHelperInfo.op bits 18..8 (must match host/enter.S).
   tag = 16 + id.  ids [0, HV_HLE_FP_BASE) run in hv_hle_fast (-mgeneral-regs-only);
   ids >= HV_HLE_FP_BASE run in hv_hle_fast_fp with guest Q0..Q31 saved in enter.S. */
#define HV_HLE_TAG_BASE 16u
#define HV_HLE_FP_BASE  14u

enum HvHleId {
    HV_HLE_MEMMOVE        = 0,
    HV_HLE_BZERO          = 1,
    HV_HLE_MEMSET         = 2,
    HV_HLE_MEMCMP         = 3,
    HV_HLE_STRLEN         = 4,
    HV_HLE_STRCMP         = 5,
    HV_HLE_STRNCMP        = 6,
    HV_HLE_STRNLEN        = 7,
    HV_HLE_MEMCHR         = 8,
    HV_HLE_MEMSET_PAT4    = 9,
    HV_HLE_MEMSET_PAT8    = 10,
    HV_HLE_MEMSET_PAT16   = 11,
    HV_HLE_STRLCPY        = 12,
    HV_HLE_BCOPY          = 13,
    /* FP/SIMD-safe path (hle_fp.c) */
    HV_HLE_CRC32          = 14,
    HV_HLE_CRC32_Z        = 15,
    HV_HLE_ADLER32        = 16,
    HV_HLE_ADLER32_Z      = 17,
    HV_HLE_UNCOMPRESS     = 18,
    HV_HLE_COMPRESS2      = 19,
    HV_HLE_COMP_DECODE    = 20,
    HV_HLE_COMP_ENCODE    = 21,
    HV_HLE_SIN            = 22,
    HV_HLE_COS            = 23,
    HV_HLE_TAN            = 24,
    HV_HLE_EXP            = 25,
    HV_HLE_LOG            = 26,
    HV_HLE_POW            = 27,
    HV_HLE_ATAN2          = 28,
    HV_HLE_FMOD           = 29,
    HV_HLE_SINF           = 30,
    HV_HLE_COSF           = 31,
    HV_HLE_EXPF           = 32,
    HV_HLE_LOGF           = 33,
    HV_HLE_POWF           = 34,
    /* Runtime fast paths emitted inline by the translator (no C helper). */
    HV_HLE_OBJC_MSGSEND   = 35,
    HV_HLE_OBJC_RETAIN    = 36,
    HV_HLE_OBJC_RELEASE   = 37,
    HV_HLE_SWIFT_RETAIN   = 38,
    HV_HLE_SWIFT_RELEASE  = 39,
    HV_HLE_OBJECT_GET_CLASS = 40,
    HV_HLE_COUNT          = 41,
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
    uint8_t flags;
    uint8_t flags2;
    uint8_t pad0;
    uint16_t length;
    uint16_t exit;
    uint16_t back;
    uint16_t data_len;
    uint16_t pad1;
    uint64_t prefix;
    uint8_t digest[32];
} HvHleSig;

void hv_hle_init(void);
int hv_hle_enabled(void);
int hv_hle_is_inline(uint8_t id);
int hv_hle_is_mem_inline(uint8_t id);
uint32_t hv_hle_max_bytes(void);
void hv_hle_set_max_bytes(uint32_t bytes);
const char *hv_hle_name(uint8_t id);

void hv_hle_set_table(const HvHleSig *sigs, uint32_t count);
uint32_t hv_hle_table_count(void);
int hv_hle_load_file(const char *path);

int hv_hle_match(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                 uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit);
/* HV_SMC_FINE: the same, also reporting how many bytes before `code` the matched signature read. */
int hv_hle_match_ex(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                    uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit, uint16_t *out_back);

uint32_t hv_hle_mask_word(uint32_t word, uint32_t offset, uint32_t length);
int hv_hle_eligible(const uint32_t *words, uint32_t nwords, uint16_t exit_off);
int hv_hle_eligible_span(const uint32_t *entry, uint32_t nwords, uint16_t back,
                         uint16_t data_len, uint8_t flags, uint16_t exit_off);
uint64_t hv_hle_prefix_hash(const uint32_t *words, uint32_t length);
int hv_hle_compute_sig(uint8_t id, const uint32_t *words, uint32_t nwords, uint16_t exit_off, HvHleSig *out);
int hv_hle_compute_sig_span(uint8_t id, const uint32_t *entry, uint32_t nwords, uint16_t back,
                            uint16_t data_len, uint8_t flags, uint16_t exit_off, HvHleSig *out);
int hv_hle_compute_sig_ex(uint8_t id, uint8_t flags, uint8_t flags2, const uint32_t *entry,
                          uint32_t nwords, uint16_t back, uint16_t data_len,
                          uint16_t exit_off, HvHleSig *out);

int hv_hle_fast(HvCpu *cpu, uint32_t id);
int hv_hle_fast_fp(HvCpu *cpu, uint32_t id);

#endif
