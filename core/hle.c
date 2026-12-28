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

static void refresh_bounds(void) {
    uint64_t mask = 0;
    uint32_t minw = ~0u;
    for (uint32_t i = 0; i < g_table_count; i++) {
        if (g_table[i].id < HV_HLE_COUNT) mask |= 1ull << g_table[i].id;
        uint32_t w = sig_after_bytes(&g_table[i]) / 4u;
        if (w < minw) minw = w;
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

/* FNV-1a over the first min(32, total_len) bytes of base, with PC-relative fields
   masked as in digest_span (flags == 0).  Small (16-byte) spans hash all words. */
static uint64_t masked_prefix_hash(const uint32_t *base, uint32_t total_len) {
    uint64_t h = 0xcbf29ce484222325ull;
    uint32_t nw = total_len < HV_HLE_PREFIX_BYTES ? total_len / 4u : HV_HLE_PREFIX_BYTES / 4u;
    for (uint32_t i = 0; i < nw; i++) {
        uint32_t w = base[i];
        uint32_t mw = w & ~pc_relative_mask_ex(w, i * 4u, total_len, 0, 0, 0);
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((mw >> (b * 8)) & 0xffu);
            h *= 0x0100000001b3ull;
        }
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

int hv_hle_match_ex(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                    uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit, uint16_t *out_back) {
    if (!g_inited || !code || avail_words < g_min_after_words || !hv_hle_enabled()) return 0;
    uint64_t raw_pref0 = 0;
    int raw0_done = 0;
    for (uint32_t i = 0; i < g_table_count; i++) {
        const HvHleSig *s = &g_table[i];
        if (!(g_enabled_mask & (1ull << s->id))) continue;
        uint32_t back_w = s->back / 4u;
        uint32_t after_bytes = sig_after_bytes(s);
        uint32_t after_w = after_bytes / 4u;
        if (back_w > before_words || after_w > avail_words) continue;
        if (is_exact_full(s)) {
            const uint8_t *base = (const uint8_t *)(code - back_w);
            uint64_t pref;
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
            if (pref != s->prefix) continue;
            uint8_t dig[32];
            digest_exact_raw(base, span, dig);
            if (memcmp(dig, s->digest, 32) == 0) {
                if (out_id) *out_id = s->id;
                if (out_after) *out_after = (uint16_t)after_bytes;
                if (out_exit) *out_exit = s->exit;
                if (out_back) *out_back = s->back;
                return 1;
            }
            continue;
        }
        if (is_masked_prefix(s)) {
            const uint32_t *base = code - back_w;
            uint32_t span = (uint32_t)s->back + (uint32_t)s->length;
            if (masked_prefix_hash(base, span) != s->prefix) continue;
            uint8_t dig[32];
            digest_span(base, span, 0, 0, 0, dig);
            if (memcmp(dig, s->digest, 32) == 0) {
                if (out_id) *out_id = s->id;
                if (out_after) *out_after = s->length;
                if (out_exit) *out_exit = s->exit;
                if (out_back) *out_back = s->back;
                return 1;
            }
            continue;
        }
        if (prefix_hash_ex(code, s->length, s->flags, s->back, s->data_len) != s->prefix) continue;
        uint8_t dig[32];
        digest_span(code, s->length, s->flags, s->back, s->data_len, dig);
        if (memcmp(dig, s->digest, 32) == 0) {
            if (out_id) *out_id = s->id;
            if (out_after) *out_after = (uint16_t)after_bytes;
            if (out_exit) *out_exit = s->exit;
            if (out_back) *out_back = s->back;
            return 1;
        }
    }
    return 0;
}

int hv_hle_match(const uint32_t *code, uint32_t before_words, uint32_t avail_words,
                 uint8_t *out_id, uint16_t *out_after, uint16_t *out_exit) {
    return hv_hle_match_ex(code, before_words, avail_words, out_id, out_after, out_exit, NULL);
}
