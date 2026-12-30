#include "hle.h"

#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hle_signatures.h"
#include "machine.h"

#define RET_INSN 0xd65f03c0u

static HvHleSig g_table[HV_HLE_MAX_TABLE];
static uint32_t g_table_count;
static uint64_t g_enabled_mask;
static uint32_t g_min_after_words;
static uint32_t g_max_bytes = HV_HLE_DEFAULT_MAX_BYTES;
static int g_inited;

/* Fast lookup index built in refresh_bounds() to avoid scanning all signatures
   and recomputing FNV-1a + pc_relative_mask_ex on every block/branch.
   - g_entry8: signatures whose prefix hashes code[0..7] (len >= 32, not exact raw).
     When code[0..7] has no PC-relative instruction, one unmasked FNV-1a probes
     g_pref_tab directly for all of them.
   - g_fast0_tab: subset of g_entry8 with back == 0 && flags == 0, probed when
     code[0..7] has PC-relative instructions whose masks agree at min/max len.
   - g_entry8_ext: the few g_entry8 entries with back != 0 || flags != 0.
   - g_other: exact-raw and back > 0 masked-prefix signatures (e.g. bcopy, sin/cos/tan). */
#define HLE_PREF_TAB_SIZE 256u
static uint8_t g_pref_tab[HLE_PREF_TAB_SIZE];   /* sig_idx + 1, 0 = empty */
static uint8_t g_fast0_tab[HLE_PREF_TAB_SIZE];  /* sig_idx + 1, 0 = empty */
static uint8_t g_fast0_idx[HV_HLE_MAX_TABLE];
static uint32_t g_fast0_count, g_fast0_min_len, g_fast0_max_len, g_fast0_min_after_w;
static uint8_t g_entry8_ext[HV_HLE_MAX_TABLE];
static uint32_t g_entry8_ext_count, g_entry8_min_after_w;
static uint8_t g_other[HV_HLE_MAX_TABLE];
static uint32_t g_other_count;
static uint8_t g_other_has_w0[HV_HLE_MAX_TABLE];
static uint32_t g_other_w0[HV_HLE_MAX_TABLE];
static uint32_t g_other_mask0[HV_HLE_MAX_TABLE];

static const char *const id_names[HV_HLE_COUNT] = {
    [HV_HLE_MEMMOVE] = "memmove",
    [HV_HLE_BZERO] = "bzero",
    [HV_HLE_MEMSET] = "memset",
    [HV_HLE_MEMCMP] = "memcmp",
    [HV_HLE_STRLEN] = "strlen",
    [HV_HLE_STRCMP] = "strcmp",
    [HV_HLE_STRNCMP] = "strncmp",
    [HV_HLE_STRNLEN] = "strnlen",
    [HV_HLE_MEMCHR] = "memchr",
    [HV_HLE_MEMSET_PAT4] = "memset_pattern4",
    [HV_HLE_MEMSET_PAT8] = "memset_pattern8",
    [HV_HLE_MEMSET_PAT16] = "memset_pattern16",
    [HV_HLE_STRLCPY] = "strlcpy",
    [HV_HLE_BCOPY] = "bcopy",
    [HV_HLE_CRC32] = "crc32",
    [HV_HLE_CRC32_Z] = "crc32_z",
    [HV_HLE_ADLER32] = "adler32",
    [HV_HLE_ADLER32_Z] = "adler32_z",
    [HV_HLE_UNCOMPRESS] = "uncompress",
    [HV_HLE_COMPRESS2] = "compress2",
    [HV_HLE_COMP_DECODE] = "compression_decode_buffer",
    [HV_HLE_COMP_ENCODE] = "compression_encode_buffer",
    [HV_HLE_SIN] = "sin",
    [HV_HLE_COS] = "cos",
    [HV_HLE_TAN] = "tan",
    [HV_HLE_EXP] = "exp",
    [HV_HLE_LOG] = "log",
    [HV_HLE_POW] = "pow",
    [HV_HLE_ATAN2] = "atan2",
    [HV_HLE_FMOD] = "fmod",
    [HV_HLE_SINF] = "sinf",
    [HV_HLE_COSF] = "cosf",
    [HV_HLE_EXPF] = "expf",
    [HV_HLE_LOGF] = "logf",
    [HV_HLE_POWF] = "powf",
    [HV_HLE_OBJC_MSGSEND] = "objc_msgSend",
    [HV_HLE_OBJC_RETAIN] = "objc_retain",
    [HV_HLE_OBJC_RELEASE] = "objc_release",
    [HV_HLE_SWIFT_RETAIN] = "swift_retain",
    [HV_HLE_SWIFT_RELEASE] = "swift_release",
    [HV_HLE_OBJECT_GET_CLASS] = "object_getClass",
};

const char *hv_hle_name(uint8_t id) {
    return (id < HV_HLE_COUNT && id_names[id]) ? id_names[id] : "?";
}

static int is_exact_full(const HvHleSig *s) {
    return (s->flags2 & HV_HLE_SIG_ANY) != 0;
}

static int is_masked_prefix(const HvHleSig *s) {
    return (s->flags2 & HV_HLE_SIG_PREFIX) != 0;
}

static uint32_t sig_after_bytes(const HvHleSig *s) {
    if (is_exact_full(s) || is_masked_prefix(s)) return (uint32_t)s->length;
    return (s->flags & HV_HLE_SIG_DATA_PREFIX) ? s->length : (uint32_t)(s->length - s->back);
}

static uint32_t sig_span_bytes(const HvHleSig *s) {
    if (is_exact_full(s)) return (uint32_t)s->back + (uint32_t)s->length;
    return (s->flags & HV_HLE_SIG_DATA_PREFIX) ? s->length : (uint32_t)s->length;
}

static void pref_tab_insert(uint8_t tab[HLE_PREF_TAB_SIZE], uint64_t pref, uint32_t sig_idx) {
    uint32_t slot = (uint32_t)(pref ^ (pref >> 32)) & (HLE_PREF_TAB_SIZE - 1u);
    while (tab[slot]) slot = (slot + 1u) & (HLE_PREF_TAB_SIZE - 1u);
    tab[slot] = (uint8_t)(sig_idx + 1u);
}

static void refresh_bounds(void) {
    uint64_t mask = 0;
    uint32_t minw = ~0u;
    memset(g_pref_tab, 0, sizeof g_pref_tab);
    memset(g_fast0_tab, 0, sizeof g_fast0_tab);
    g_fast0_count = 0;
    g_fast0_min_len = ~0u;
    g_fast0_max_len = 0;
    g_fast0_min_after_w = ~0u;
    g_entry8_ext_count = 0;
    g_entry8_min_after_w = ~0u;
    g_other_count = 0;
    memset(g_other_has_w0, 0, sizeof g_other_has_w0);
    for (uint32_t i = 0; i < g_table_count; i++) {
        const HvHleSig *s = &g_table[i];
        if (s->id < HV_HLE_COUNT) mask |= 1ull << s->id;
        uint32_t w = sig_after_bytes(s) / 4u;
        if (w < minw) minw = w;
        if (!is_exact_full(s) && (!is_masked_prefix(s) || s->back == 0) && sig_span_bytes(s) >= HV_HLE_PREFIX_BYTES) {
            pref_tab_insert(g_pref_tab, s->prefix, i);
            if (w < g_entry8_min_after_w) g_entry8_min_after_w = w;
            if (s->back == 0 && s->flags == 0 && s->data_len == 0) {
                pref_tab_insert(g_fast0_tab, s->prefix, i);
                g_fast0_idx[g_fast0_count++] = (uint8_t)i;
                uint32_t tlen = (uint32_t)s->length;
                if (tlen < g_fast0_min_len) g_fast0_min_len = tlen;
                if (tlen > g_fast0_max_len) g_fast0_max_len = tlen;
                if (w < g_fast0_min_after_w) g_fast0_min_after_w = w;
            } else {
                g_entry8_ext[g_entry8_ext_count++] = (uint8_t)i;
            }
        } else {
            g_other[g_other_count++] = (uint8_t)i;
        }
    }
    g_enabled_mask = mask;
    g_min_after_words = g_table_count ? minw : ~0u;
}

static int parse_id(const char *s, uint8_t *out) {
    for (uint8_t i = 0; i < HV_HLE_COUNT; i++) {
        if (id_names[i] && !strcmp(s, id_names[i])) {
            *out = i;
            return 0;
        }
    }
    return -1;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex32(const char *s, uint8_t out[32]) {
    for (int i = 0; i < 32; i++) {
        int hi = hex_nibble(s[i * 2]);
        int lo = hex_nibble(s[i * 2 + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return (s[64] == '\0' || isspace((unsigned char)s[64])) ? 0 : -1;
}

static int valid_sig(const HvHleSig *s) {
    if (!s || s->id >= HV_HLE_COUNT || !id_names[s->id]) return 0;
    if ((s->flags & ~HV_HLE_SIG_DATA_PREFIX) ||
        (s->flags2 & ~(HV_HLE_SIG_ANY | HV_HLE_SIG_PREFIX)) ||
        ((s->flags2 & HV_HLE_SIG_ANY) && (s->flags2 & HV_HLE_SIG_PREFIX))) return 0;
    if ((s->length & 3u) || (s->back & 3u)) return 0;
    if (is_masked_prefix(s)) {
        uint32_t span = (uint32_t)s->back + (uint32_t)s->length;
        if (s->flags != 0 || s->data_len != 0) return 0;
        if (s->length < 16u || s->length > HV_HLE_MAX_SIG_BYTES || span > HV_HLE_MAX_SIG_BYTES) return 0;
        if (s->exit && ((s->exit & 3u) || s->exit >= s->length)) return 0;
        return 1;
    }
    if (is_exact_full(s)) {
        uint32_t span = (uint32_t)s->back + (uint32_t)s->length;
        if (s->length < 16u || s->length > HV_HLE_MAX_SIG_BYTES) return 0;
        if (s->data_len != 0 || span > HV_HLE_MAX_SIG_BYTES) return 0;
        if (s->exit == 0 || s->exit >= s->length) return 0;
        return 1;
    }
    if (s->length < HV_HLE_MIN_BYTES || s->length > HV_HLE_MAX_SIG_BYTES) return 0;
    if ((s->data_len & 3u) || s->back > HV_HLE_MAX_SIG_BYTES) return 0;
    if (s->flags & HV_HLE_SIG_DATA_PREFIX) {
        if (s->back == 0 || s->data_len == 0 || s->data_len > s->back || s->data_len > HV_HLE_MAX_DATA_BYTES)
            return 0;
    } else {
        if (s->data_len != 0 || s->back >= s->length || s->length - s->back < HV_HLE_MIN_BYTES) return 0;
    }
    uint32_t after = sig_after_bytes(s);
    if (s->exit == 0 || s->exit >= after || (s->exit & 3u)) return 0;
    return 1;
}

void hv_hle_set_table(const HvHleSig *sigs, uint32_t count) {
    g_table_count = 0;
    if (sigs) {
        for (uint32_t i = 0; i < count && g_table_count < HV_HLE_MAX_TABLE; i++) {
            if (valid_sig(&sigs[i])) g_table[g_table_count++] = sigs[i];
        }
    }
    refresh_bounds();
    g_inited = 1;
}

uint32_t hv_hle_table_count(void) {
    return g_table_count;
}

uint32_t hv_hle_max_bytes(void) {
    return g_max_bytes;
}

void hv_hle_set_max_bytes(uint32_t bytes) {
    if (bytes < HV_HLE_MIN_MAX_BYTES) bytes = HV_HLE_MIN_MAX_BYTES;
    if (bytes > HV_HLE_MAX_MAX_BYTES) bytes = HV_HLE_MAX_MAX_BYTES;
    g_max_bytes = bytes;
}

int hv_hle_load_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[512];
    int added = 0;
    while (fgets(line, sizeof line, f)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p || *p == '#') continue;
        char id_str[32], hex[80];
        unsigned flags = 0, flags2 = 0, len = 0, exit_off = 0, back = 0, data_len = 0;
        unsigned long long prefix = 0;
        if (sscanf(p, "%31s %u %u %u %u %u %u %llx %79s",
                   id_str, &flags, &flags2, &len, &exit_off, &back, &data_len, &prefix, hex) != 9) {
            flags2 = 0;
            if (sscanf(p, "%31s %u %u %u %u %u %llx %79s",
                       id_str, &flags, &len, &exit_off, &back, &data_len, &prefix, hex) != 8) {
                flags = back = data_len = 0;
                if (sscanf(p, "%31s %u %u %llx %79s", id_str, &len, &exit_off, &prefix, hex) != 5) continue;
            }
        }
        HvHleSig s;
        memset(&s, 0, sizeof s);
        if (parse_id(id_str, &s.id) != 0) continue;
        s.flags = (uint8_t)flags;
        s.flags2 = (uint8_t)flags2;
        s.length = (uint16_t)len;
        s.exit = (uint16_t)exit_off;
        s.back = (uint16_t)back;
        s.data_len = (uint16_t)data_len;
        s.prefix = (uint64_t)prefix;
        if (!valid_sig(&s) || strlen(hex) != 64 || parse_hex32(hex, s.digest) != 0) continue;
        int dup = 0;
        for (uint32_t i = 0; i < g_table_count; i++) {
            if (g_table[i].id == s.id && g_table[i].flags == s.flags && g_table[i].flags2 == s.flags2 &&
                g_table[i].length == s.length && g_table[i].exit == s.exit &&
                g_table[i].back == s.back && g_table[i].data_len == s.data_len &&
                g_table[i].prefix == s.prefix && !memcmp(g_table[i].digest, s.digest, 32)) {
                dup = 1;
                break;
            }
        }
        if (!dup && g_table_count < HV_HLE_MAX_TABLE) {
            g_table[g_table_count++] = s;
            added++;
        }
    }
    fclose(f);
    refresh_bounds();
    return added;
}

void hv_hle_init(void) {
    hv_hle_set_table(hv_hle_builtin_sigs, (uint32_t)(sizeof hv_hle_builtin_sigs / sizeof hv_hle_builtin_sigs[0]));
    const char *max_env = getenv("HV_HLE_MAX");
    if (max_env) hv_hle_set_max_bytes((uint32_t)strtoul(max_env, NULL, 10));
    else g_max_bytes = HV_HLE_DEFAULT_MAX_BYTES;
    const char *sigs_env = getenv("HV_HLE_SIGS");
    if (sigs_env && *sigs_env) {
        int n = hv_hle_load_file(sigs_env);
        if (n >= 0) fprintf(stderr, "hengevm: hle: loaded %d extra signatures from %s (%u total)\n", n, sigs_env, g_table_count);
    }
}

int hv_hle_enabled(void) {
    return hv_knob[HV_K_HLE] != 0 && g_enabled_mask != 0 && g_table_count != 0;
}

int hv_hle_is_inline(uint8_t id) {
    return id >= HV_HLE_OBJC_MSGSEND && id <= HV_HLE_OBJECT_GET_CLASS;
}

int hv_hle_is_mem_inline(uint8_t id) {
    return id <= HV_HLE_STRLEN; /* memmove/bzero/memset/memcmp/strlen */
}

static int64_t sext32(uint32_t v, int bits) {
    return (int64_t)((int32_t)(v << (32 - bits)) >> (32 - bits));
}

static uint32_t branch_mask(uint32_t word, uint32_t field, int shift, int bits, uint32_t offset, uint32_t length) {
    int64_t target = (int64_t)offset + 4 * sext32((word & field) >> shift, bits);
    return (target >= 0 && target < (int64_t)length) ? 0u : field;
}

static uint32_t pc_relative_mask_ex(uint32_t word, uint32_t offset, uint32_t length,
                                    uint8_t flags, uint16_t back, uint16_t data_len) {
    if (flags & HV_HLE_SIG_DATA_PREFIX) {
        if ((word & 0x1f000000u) == 0x10000000u && !(word >> 31)) { /* ADR (not ADRP) */
            uint32_t imm = (((word >> 5) & 0x7ffffu) << 2) | ((word >> 29) & 3u);
            int64_t t = (int64_t)offset + sext32(imm, 21);
            if (t >= -(int64_t)back && t < -(int64_t)back + (int64_t)data_len) return 0u;
        }
        if ((word & 0x3b000000u) == 0x18000000u) { /* literal load */
            int64_t t = (int64_t)offset + 4 * sext32((word >> 5) & 0x7ffffu, 19);
            if (t >= -(int64_t)back && t < -(int64_t)back + (int64_t)data_len) return 0u;
        }
    }
    if ((word & 0x7c000000u) == 0x14000000u) return branch_mask(word, 0x03ffffffu, 0, 26, offset, length);
    if ((word & 0xff000000u) == 0x54000000u || (word & 0x7e000000u) == 0x34000000u)
        return branch_mask(word, 0x00ffffe0u, 5, 19, offset, length);
    if ((word & 0x7e000000u) == 0x36000000u) return branch_mask(word, 0x0007ffe0u, 5, 14, offset, length);
    if ((word & 0x1f000000u) == 0x10000000u) return 0x60ffffe0u; /* ADR / ADRP */
    if ((word & 0x3b000000u) == 0x18000000u) return 0x00ffffe0u; /* LDR/LDRSW/PRFM literal */
    return 0;
}

uint32_t hv_hle_mask_word(uint32_t word, uint32_t offset, uint32_t length) {
    return word & ~pc_relative_mask_ex(word, offset, length, 0, 0, 0);
}

static int check_word_ex(uint32_t word, uint32_t offset, uint32_t length,
                         uint8_t flags, uint16_t back, uint16_t data_len) {
    if (pc_relative_mask_ex(word, offset, length, flags, back, data_len) != 0) return HV_HLE_ERR_MASKED;
    if ((word & 0xfc000000u) == 0x94000000u) return HV_HLE_ERR_CALL;
    if ((word & 0xfe000000u) == 0xd6000000u && word != RET_INSN) return HV_HLE_ERR_REGBR;
    if ((word & 0xff000000u) == 0xd4000000u) return HV_HLE_ERR_EXCEPTION;
    if ((word & 0xffc00000u) == 0xd5000000u) {
        int admitted = word == 0xd503201fu ||                 /* NOP */
                       (word & 0xffffff3fu) == 0xd503241fu || /* BTI */
                       (word & 0xffffffe0u) == 0xd50b7420u || /* DC ZVA */
                       (word & 0xffffffe0u) == 0xd53b00e0u;   /* MRS DCZID_EL0 */
        if (!admitted) return HV_HLE_ERR_SYSTEM;
    }
    if ((word & 0xfe000000u) == 0) return HV_HLE_ERR_RESERVED;
    if ((word & 0x3f000000u) == 0x08000000u ||     /* exclusives, LDAR, STLR, CAS */
        (word & 0x3b200c00u) == 0x38200000u ||     /* LSE atomics, LDAPR */
        (word & 0x3f000000u) == 0x19000000u ||     /* LDAPUR, STLUR, RCpc3, LSE128, MTE */
        (word & 0x3f200c00u) == 0x1d000800u) {     /* LDAPUR/STLUR SIMD&FP */
        return HV_HLE_ERR_EXCLUSIVE;
    }
    if ((word & 0xffff0000u) == 0xdac10000u ||     /* PAC*, AUT*, XPAC* */
        (word & 0xffe0fc00u) == 0x9ac03000u ||     /* PACGA */
        (word & 0xff200400u) == 0xf8200400u) {     /* LDRAA, LDRAB */
        return HV_HLE_ERR_POINTER;
    }
    return HV_HLE_OK;
}

int hv_hle_eligible_span(const uint32_t *entry, uint32_t nwords, uint16_t back,
                         uint16_t data_len, uint8_t flags, uint16_t exit_off) {
    if (!entry || (flags & ~HV_HLE_SIG_DATA_PREFIX) || (back & 3u) || (data_len & 3u)) return HV_HLE_ERR_LENGTH;
    uint32_t after = nwords * 4u;
    if (flags & HV_HLE_SIG_DATA_PREFIX) {
        if (back == 0 || data_len == 0 || data_len > back || data_len > HV_HLE_MAX_DATA_BYTES ||
            back > HV_HLE_MAX_SIG_BYTES || after < HV_HLE_MIN_BYTES || after > HV_HLE_MAX_SIG_BYTES)
            return HV_HLE_ERR_LENGTH;
        if (exit_off == 0 || exit_off >= after || (exit_off & 3u) || entry[exit_off / 4u] != RET_INSN)
            return HV_HLE_ERR_EXIT;
        for (uint32_t i = 0; i < nwords; i++) {
            int err = check_word_ex(entry[i], i * 4u, after, flags, back, data_len);
            if (err != HV_HLE_OK) return err;
        }
        uint32_t last = entry[nwords - 1];
        if (last != RET_INSN && (last & 0xfc000000u) != 0x14000000u) return HV_HLE_ERR_FALLS_THROUGH;
        return HV_HLE_OK;
    }
    if (data_len != 0) return HV_HLE_ERR_LENGTH;
    uint32_t total = (uint32_t)back + after;
    if (after < HV_HLE_MIN_BYTES || total > HV_HLE_MAX_SIG_BYTES) return HV_HLE_ERR_LENGTH;
    if (exit_off == 0 || exit_off >= after || (exit_off & 3u) || entry[exit_off / 4u] != RET_INSN)
        return HV_HLE_ERR_EXIT;
    const uint32_t *base = entry - (back / 4u);
    uint32_t total_words = total / 4u;
    for (uint32_t i = 0; i < total_words; i++) {
        int err = check_word_ex(base[i], i * 4u, total, 0, 0, 0);
        if (err != HV_HLE_OK) return err;
    }
    uint32_t last = base[total_words - 1];
    if (last != RET_INSN && (last & 0xfc000000u) != 0x14000000u) return HV_HLE_ERR_FALLS_THROUGH;
    return HV_HLE_OK;
}

int hv_hle_eligible(const uint32_t *words, uint32_t nwords, uint16_t exit_off) {
    return hv_hle_eligible_span(words, nwords, 0, 0, 0, exit_off);
}

static uint64_t fnv1a_words(const uint32_t *entry, uint32_t length,
                            uint8_t flags, uint16_t back, uint16_t data_len) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint32_t base_off = (flags & HV_HLE_SIG_DATA_PREFIX) ? 0u : (uint32_t)back;
    for (uint32_t i = 0; i < HV_HLE_PREFIX_BYTES / 4u; i++) {
        uint32_t off = base_off + i * 4u;
        uint32_t mw = entry[i] & ~pc_relative_mask_ex(entry[i], off, length, flags, back, data_len);
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((mw >> (b * 8)) & 0xffu);
            h *= 0x0100000001b3ull;
        }
    }
    return h;
}

static uint64_t prefix_hash_ex(const uint32_t *entry, uint32_t total_len,
                               uint8_t flags, uint16_t back, uint16_t data_len) {
    return fnv1a_words(entry, total_len, flags, back, data_len);
}

static inline int is_pcrel_word(uint32_t word);
static inline uint64_t fnv1a_step_u32(uint64_t h, uint32_t mw);

/* FNV-1a over the first min(32, total_len) bytes of base, with PC-relative fields
   masked as in digest_span (flags == 0).  Small (16-byte) spans hash all words. */
static uint64_t masked_prefix_hash(const uint32_t *base, uint32_t total_len) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint32_t nw = total_len < HV_HLE_PREFIX_BYTES ? total_len / 4u : HV_HLE_PREFIX_BYTES / 4u;
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t w = base[i];
        uint32_t mw = is_pcrel_word(w) ? (w & ~pc_relative_mask_ex(w, i * 4u, total_len, 0, 0, 0)) : w;
        h = fnv1a_step_u32(h, mw);
    }
    return h;
}

static uint64_t prefix_hash_raw(const uint8_t *raw, uint32_t span) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint32_t n = span < HV_HLE_PREFIX_BYTES ? span : HV_HLE_PREFIX_BYTES;
    for (uint32_t i = 0; i < n; i++) {
        h ^= (uint64_t)raw[i];
        h *= 0x0100000001b3ull;
    }
    return h;
}

uint64_t hv_hle_prefix_hash(const uint32_t *words, uint32_t length) {
    return prefix_hash_ex(words, length, 0, 0, 0);
}

static void digest_span(const uint32_t *entry, uint32_t length,
                        uint8_t flags, uint16_t back, uint16_t data_len, uint8_t out[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint32_t *code = entry;
    uint32_t nwords = length / 4u;
    if (flags & HV_HLE_SIG_DATA_PREFIX) {
        const uint8_t *data = (const uint8_t *)(entry - (back / 4u));
        CC_SHA256_Update(&ctx, data, data_len);
    } else {
        code = entry - (back / 4u);
    }
    for (uint32_t i = 0; i < nwords; i++) {
        uint32_t w = code[i];
        uint32_t field = pc_relative_mask_ex(w, i * 4u, length, flags, back, data_len);
        uint32_t masked = w & ~field;
        uint8_t le[5] = {
            (uint8_t)(masked & 0xffu),
            (uint8_t)((masked >> 8) & 0xffu),
            (uint8_t)((masked >> 16) & 0xffu),
            (uint8_t)((masked >> 24) & 0xffu),
            (uint8_t)(field != 0),
        };
        CC_SHA256_Update(&ctx, le, 5);
    }
    CC_SHA256_Final(out, &ctx);
}

static void digest_exact_raw(const uint8_t *base, uint32_t span, uint8_t out[32]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, base, span);
    CC_SHA256_Final(out, &ctx);
}

int hv_hle_compute_sig_ex(uint8_t id, uint8_t flags, uint8_t flags2, const uint32_t *entry,
                          uint32_t nwords, uint16_t back, uint16_t data_len,
                          uint16_t exit_off, HvHleSig *out) {
    if (id >= HV_HLE_COUNT || !out) return HV_HLE_ERR_LENGTH;
    if (flags2 & HV_HLE_SIG_PREFIX) {
        uint32_t after = nwords * 4u, span = (uint32_t)back + after;
        if (flags != 0 || (flags2 & ~HV_HLE_SIG_PREFIX) || data_len != 0) return HV_HLE_ERR_LENGTH;
        if ((back & 3u) || after < 16u || after > HV_HLE_MAX_SIG_BYTES || span > HV_HLE_MAX_SIG_BYTES ||
            (exit_off & 3u) ||
            (exit_off && exit_off >= after)) return HV_HLE_ERR_EXIT;
        const uint32_t *base = entry - (back / 4u);
        memset(out, 0, sizeof *out);
        out->id = id;
        out->flags2 = HV_HLE_SIG_PREFIX;
        out->length = (uint16_t)after;
        out->exit = exit_off;
        out->back = back;
        out->prefix = masked_prefix_hash(base, span);
        digest_span(base, span, 0, 0, 0, out->digest);
        return HV_HLE_OK;
    }
    if (flags2 & HV_HLE_SIG_ANY) {
        uint32_t after = nwords * 4u;
        uint32_t span = (uint32_t)back + after;
        if ((flags & ~HV_HLE_SIG_DATA_PREFIX) || (flags2 & ~HV_HLE_SIG_ANY)) return HV_HLE_ERR_LENGTH;
        if ((back & 3u) || data_len != 0 || after < 16u || span > HV_HLE_MAX_SIG_BYTES)
            return HV_HLE_ERR_LENGTH;
        if (exit_off == 0 || exit_off >= after || (exit_off & 3u)) return HV_HLE_ERR_EXIT;
        const uint8_t *base = (const uint8_t *)(entry - (back / 4u));
        memset(out, 0, sizeof *out);
        out->id = id;
        out->flags = 0;
        out->flags2 = HV_HLE_SIG_ANY;
        out->length = (uint16_t)after;
        out->exit = exit_off;
        out->back = back;
        out->data_len = 0;
        out->prefix = prefix_hash_raw(base, span);
        digest_exact_raw(base, span, out->digest);
        return HV_HLE_OK;
    }
    int err = hv_hle_eligible_span(entry, nwords, back, data_len, flags, exit_off);
    if (err != HV_HLE_OK) return err;
    uint32_t length = (flags & HV_HLE_SIG_DATA_PREFIX) ? (nwords * 4u) : ((uint32_t)back + nwords * 4u);
    memset(out, 0, sizeof *out);
    out->id = id;
    out->flags = flags;
    out->flags2 = 0;
    out->length = (uint16_t)length;
    out->exit = exit_off;
    out->back = back;
    out->data_len = data_len;
    out->prefix = prefix_hash_ex(entry, length, flags, back, data_len);
    digest_span(entry, length, flags, back, data_len, out->digest);
    return HV_HLE_OK;
}

int hv_hle_compute_sig_span(uint8_t id, const uint32_t *entry, uint32_t nwords, uint16_t back,
                            uint16_t data_len, uint8_t flags, uint16_t exit_off, HvHleSig *out) {
    return hv_hle_compute_sig_ex(id, flags, 0, entry, nwords, back, data_len, exit_off, out);
}

int hv_hle_compute_sig(uint8_t id, const uint32_t *words, uint32_t nwords, uint16_t exit_off, HvHleSig *out) {
    return hv_hle_compute_sig_ex(id, 0, 0, words, nwords, 0, 0, exit_off, out);
}

static inline int is_pcrel_word(uint32_t word) {
    return ((word & 0x7c000000u) == 0x14000000u) ||
           ((word & 0xff000000u) == 0x54000000u) ||
           ((word & 0x7e000000u) == 0x34000000u) ||
           ((word & 0x7e000000u) == 0x36000000u) ||
           ((word & 0x1f000000u) == 0x10000000u) ||
           ((word & 0x3b000000u) == 0x18000000u);
}

static inline uint64_t fnv1a_step_u32(uint64_t h, uint32_t mw) {
    h ^= (uint64_t)(mw & 0xffu); h *= 0x0100000001b3ull;
    h ^= (uint64_t)((mw >> 8) & 0xffu); h *= 0x0100000001b3ull;
    h ^= (uint64_t)((mw >> 16) & 0xffu); h *= 0x0100000001b3ull;
    h ^= (uint64_t)((mw >> 24) & 0xffu); h *= 0x0100000001b3ull;
    return h;
}

static inline uint64_t fnv1a_raw8(const uint32_t w[8]) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 8; i++) h = fnv1a_step_u32(h, w[i]);
    return h;
}

static int verify_and_fill(const HvHleSig *s, const uint32_t *code, uint8_t *out_id,
                           uint16_t *out_after, uint16_t *out_exit, uint16_t *out_back) {
    uint8_t dig[32];
    uint16_t after_bytes;
    if (is_exact_full(s)) {
        const uint8_t *base = (const uint8_t *)(code - (s->back / 4u));
        digest_exact_raw(base, sig_span_bytes(s), dig);
        after_bytes = s->length;
    } else if (is_masked_prefix(s)) {
        const uint32_t *base = code - (s->back / 4u);
        digest_span(base, (uint32_t)s->back + (uint32_t)s->length, 0, 0, 0, dig);
        after_bytes = s->length;
    } else {
        digest_span(code, s->length, s->flags, s->back, s->data_len, dig);
        after_bytes = (uint16_t)sig_after_bytes(s);
    }
    if (memcmp(dig, s->digest, 32) != 0) return 0;
    if (out_id) *out_id = s->id;
    if (out_after) *out_after = after_bytes;
    if (out_exit) *out_exit = s->exit;
    if (out_back) *out_back = s->back;
    return 1;
}

static int probe_pref_tab(const uint8_t tab[HLE_PREF_TAB_SIZE], uint64_t pref,
                          const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                          uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit, uint16_t *out_back) {
    uint32_t slot = (uint32_t)(pref ^ (pref >> 32)) & (HLE_PREF_TAB_SIZE - 1u);
    for (uint32_t k = 0; k < HLE_PREF_TAB_SIZE; k++, slot = (slot + 1u) & (HLE_PREF_TAB_SIZE - 1u)) {
        uint8_t ent = tab[slot];
        if (!ent) return 0;
        const HvHleSig *s = &g_table[ent - 1u];
        if (s->prefix != pref) continue;
        if (!(g_enabled_mask & (1ull << s->id))) continue;
        uint32_t back_w = s->back / 4u;
        uint32_t after_w = sig_after_bytes(s) / 4u;
        if (back_w > before_words || after_w > avail_words) continue;
        if (verify_and_fill(s, code, out_id, out_after, out_exit, out_back)) return 1;
    }
    return 0;
}

int hv_hle_match_ex(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                    uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit, uint16_t *out_back) {
    if (!g_inited || !code || avail_words < g_min_after_words || !hv_hle_enabled()) return 0;
    if (avail_words >= 8u && avail_words >= g_entry8_min_after_w) {
        uint32_t w[8];
        memcpy(w, code, sizeof w);
        int any_pcrel = 0;
        for (int i = 0; i < 8; i++)
            if (is_pcrel_word(w[i])) { any_pcrel = 1; break; }
        if (!any_pcrel) {
            uint64_t h0 = fnv1a_raw8(w);
            if (probe_pref_tab(g_pref_tab, h0, code, before_words, avail_words,
                               out_id, out_after, out_exit, out_back))
                return 1;
        } else {
            if (g_fast0_count && avail_words >= g_fast0_min_after_w) {
                uint32_t m_lo[8], m_hi[8];
                uint8_t diff_bits = 0;
                uint64_t h_common = 0xcbf29ce484222325ull;
                for (int i = 0; i < 8; i++) {
                    m_lo[i] = is_pcrel_word(w[i]) ? pc_relative_mask_ex(w[i], (uint32_t)i * 4u, g_fast0_min_len, 0, 0, 0) : 0u;
                    m_hi[i] = is_pcrel_word(w[i]) ? pc_relative_mask_ex(w[i], (uint32_t)i * 4u, g_fast0_max_len, 0, 0, 0) : 0u;
                    if (m_lo[i] != m_hi[i]) diff_bits |= (uint8_t)(1u << i);
                    else if (!diff_bits) h_common = fnv1a_step_u32(h_common, w[i] & ~m_lo[i]);
                }
                if (!diff_bits) {
                    if (probe_pref_tab(g_fast0_tab, h_common, code, before_words, avail_words,
                                       out_id, out_after, out_exit, out_back))
                        return 1;
                } else {
                    /* Most blocks have only 1-2 branches in [min_len, max_len), collapsing all
                       41 FAST0 lengths to 2-4 distinct mask bitsets -> probe g_fast0_tab directly. */
                    uint8_t seen[8];
                    int nseen = 0;
                    for (uint32_t idx = 0; idx < g_fast0_count; idx++) {
                        const HvHleSig *s = &g_table[g_fast0_idx[idx]];
                        if (!(g_enabled_mask & (1ull << s->id))) continue;
                        if (sig_after_bytes(s) / 4u > avail_words) continue;
                        uint32_t len = (uint32_t)s->length;
                        uint8_t mb = 0;
                        for (uint8_t db = diff_bits; db; db &= (uint8_t)(db - 1u)) {
                            int b = __builtin_ctz(db);
                            if (pc_relative_mask_ex(w[b], (uint32_t)b * 4u, len, 0, 0, 0)) mb |= (uint8_t)(1u << b);
                        }
                        int dup = 0;
                        for (int k = 0; k < nseen; k++) if (seen[k] == mb) { dup = 1; break; }
                        if (dup) continue;
                        if (nseen < 8) seen[nseen++] = mb;
                        uint64_t pref = 0xcbf29ce484222325ull;
                        for (int i = 0; i < 8; i++) {
                            uint32_t mask_i = (diff_bits & (1u << i)) ? ((mb & (1u << i)) ? m_lo[i] : 0u) : m_lo[i];
                            pref = fnv1a_step_u32(pref, w[i] & ~mask_i);
                        }
                        if (probe_pref_tab(g_fast0_tab, pref, code, before_words, avail_words,
                                           out_id, out_after, out_exit, out_back))
                            return 1;
                    }
                }
            }
            /* Deduplicate the 7 back>0/data-prefix entry8 sigs by their exact 8-word mask pattern. */
            uint32_t ext_mw[4][8];
            uint64_t ext_h[4];
            int next_memo = 0;
            for (uint32_t idx = 0; idx < g_entry8_ext_count; idx++) {
                const HvHleSig *s = &g_table[g_entry8_ext[idx]];
                if (!(g_enabled_mask & (1ull << s->id))) continue;
                uint32_t back_w = s->back / 4u;
                uint32_t after_w = sig_after_bytes(s) / 4u;
                if (back_w > before_words || after_w > avail_words) continue;
                uint32_t base_off = (s->flags & HV_HLE_SIG_DATA_PREFIX) ? 0u : (uint32_t)s->back;
                uint32_t mw[8];
                for (int i = 0; i < 8; i++)
                    mw[i] = is_pcrel_word(w[i])
                                ? (w[i] & ~pc_relative_mask_ex(w[i], base_off + (uint32_t)i * 4u, s->length, s->flags, s->back, s->data_len))
                                : w[i];
                uint64_t pref = 0;
                int hit_m = 0;
                for (int k = 0; k < next_memo; k++) {
                    if (memcmp(ext_mw[k], mw, sizeof mw) == 0) { pref = ext_h[k]; hit_m = 1; break; }
                }
                if (!hit_m) {
                    pref = fnv1a_raw8(mw);
                    if (next_memo < 4) { memcpy(ext_mw[next_memo], mw, sizeof mw); ext_h[next_memo++] = pref; }
                }
                if (pref == s->prefix && verify_and_fill(s, code, out_id, out_after, out_exit, out_back))
                    return 1;
            }
        }
    }
    uint64_t raw_pref0 = 0;
    int raw0_done = 0;
    for (uint32_t idx = 0; idx < g_other_count; idx++) {
        const HvHleSig *s = &g_table[g_other[idx]];
        if (!(g_enabled_mask & (1ull << s->id))) continue;
        uint32_t back_w = s->back / 4u;
        uint32_t after_w = sig_after_bytes(s) / 4u;
        if (back_w > before_words || after_w > avail_words) continue;
        uint64_t pref;
        if (is_exact_full(s)) {
            const uint8_t *base = (const uint8_t *)(code - back_w);
            uint32_t span = sig_span_bytes(s);
            if (back_w == 0 && span >= HV_HLE_PREFIX_BYTES) {
                if (!raw0_done) {
                    raw_pref0 = prefix_hash_raw((const uint8_t *)code, HV_HLE_PREFIX_BYTES);
                    raw0_done = 1;
                }
                pref = raw_pref0;
            } else {
                pref = prefix_hash_raw(base, span);
            }
        } else {
            uint32_t total_len = (uint32_t)s->back + (uint32_t)s->length;
            if (back_w > 0 && __atomic_load_n(&g_other_has_w0[idx], __ATOMIC_ACQUIRE)) {
                if ((code[0] & ~g_other_mask0[idx]) != g_other_w0[idx]) continue;
            }
            const uint32_t *base = code - back_w;
            pref = masked_prefix_hash(base, total_len);
        }
        if (pref == s->prefix && verify_and_fill(s, code, out_id, out_after, out_exit, out_back)) {
            if (!is_exact_full(s) && back_w > 0 && !__atomic_load_n(&g_other_has_w0[idx], __ATOMIC_RELAXED)) {
                uint32_t total_len = (uint32_t)s->back + (uint32_t)s->length;
                uint32_t cw0 = code[0];
                uint32_t m0 = is_pcrel_word(cw0) ? pc_relative_mask_ex(cw0, (uint32_t)s->back, total_len, 0, 0, 0) : 0u;
                g_other_mask0[idx] = m0;
                g_other_w0[idx] = cw0 & ~m0;
                __atomic_store_n(&g_other_has_w0[idx], 1u, __ATOMIC_RELEASE);
            }
            return 1;
        }
    }
    return 0;
}

int hv_hle_match(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                 uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit) {
    return hv_hle_match_ex(code, before_words, avail_words, out_id, out_after, out_exit, NULL);
}
