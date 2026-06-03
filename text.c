/*
 * text.c — Unicode text processor for Supertonic TTS.
 *
 * Replicates Python's UnicodeProcessor without any external Unicode library.
 * Handles: NFKD-ish normalization of common chars, emoji stripping, symbol
 * normalization, language token wrapping, sentence-boundary chunking.
 */

#include "text.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ─── JSON parser (minimal, for unicode_indexer.json) ─────────── */

int *st_text_load_indexer(const char *path, int *out_vocab_size) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "st_text_load_indexer: cannot open %s\n", path);
        return NULL;
    }

    /* The file is a JSON array of 65536 integers: [-1, -1, ..., 42, ...] */
    int *idx = malloc(65536 * sizeof(int));
    memset(idx, 0xff, 65536 * sizeof(int));  /* -1 default */

    int max_idx = 0;
    int i = 0;
    int c;

    /* Skip to first '[' */
    while ((c = fgetc(f)) != EOF && c != '[');

    /* Parse integers */
    while (i < 65536) {
        int val = 0;
        int neg = 0;
        int found_digit = 0;

        /* Skip whitespace and commas */
        while ((c = fgetc(f)) != EOF) {
            if (c == ']') goto done;
            if (c == '-') { neg = 1; continue; }
            if (c >= '0' && c <= '9') { val = c - '0'; found_digit = 1; break; }
            if (c == ',') { neg = 0; continue; }
        }
        if (!found_digit) break;

        /* Read remaining digits */
        while ((c = fgetc(f)) != EOF && c >= '0' && c <= '9') {
            val = val * 10 + (c - '0');
        }

        idx[i] = neg ? -val : val;
        if (idx[i] > max_idx) max_idx = idx[i];
        i++;

        if (c == ']') break;
    }

done:
    fclose(f);

    if (out_vocab_size) *out_vocab_size = max_idx + 1;
    fprintf(stderr, "Loaded unicode indexer: %d entries, vocab_size=%d\n", i, max_idx + 1);
    return idx;
}

/* ─── UTF-8 helpers ───────────────────────────────────────────── */

/* Decode one UTF-8 codepoint from *p, advance *p. Returns codepoint or -1. */
static int32_t utf8_decode(const char **p) {
    const uint8_t *s = (const uint8_t *)*p;
    if (*s == 0) return -1;

    int32_t cp;
    int len;

    if (s[0] < 0x80)       { cp = s[0]; len = 1; }
    else if (s[0] < 0xC0)  { cp = -1; len = 1; }  /* continuation byte */
    else if (s[0] < 0xE0)  { cp = s[0] & 0x1F; len = 2; }
    else if (s[0] < 0xF0)  { cp = s[0] & 0x0F; len = 3; }
    else                    { cp = s[0] & 0x07; len = 4; }

    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *p = (const char *)(s + 1); return -1; }
        cp = (cp << 6) | (s[i] & 0x3F);
    }

    *p = (const char *)(s + len);
    return cp;
}

/* Encode one codepoint to UTF-8 at *p, advance *p. */
static void utf8_encode(char **p, int32_t cp) {
    uint8_t *s = (uint8_t *)*p;
    if (cp < 0x80) {
        *s++ = (uint8_t)cp;
    } else if (cp < 0x800) {
        *s++ = 0xC0 | (cp >> 6);
        *s++ = 0x80 | (cp & 0x3F);
    } else if (cp < 0x10000) {
        *s++ = 0xE0 | (cp >> 12);
        *s++ = 0x80 | ((cp >> 6) & 0x3F);
        *s++ = 0x80 | (cp & 0x3F);
    } else {
        *s++ = 0xF0 | (cp >> 18);
        *s++ = 0x80 | ((cp >> 12) & 0x3F);
        *s++ = 0x80 | ((cp >> 6) & 0x3F);
        *s++ = 0x80 | (cp & 0x3F);
    }
    *p = (char *)s;
}

/* Is this codepoint an emoji? (simplified range check) */
static int is_emoji(int32_t cp) {
    return (cp >= 0x1F600 && cp <= 0x1F64F) ||
           (cp >= 0x1F300 && cp <= 0x1F5FF) ||
           (cp >= 0x1F680 && cp <= 0x1F6FF) ||
           (cp >= 0x1F700 && cp <= 0x1FAFF) ||
           (cp >= 0x2600  && cp <= 0x26FF)  ||
           (cp >= 0x2700  && cp <= 0x27BF)  ||
           (cp >= 0x1F1E6 && cp <= 0x1F1FF);
}

/* ─── Text Preprocessing ──────────────────────────────────────── */

/* Symbol replacement table (matches Python _SYMBOL_REPLACEMENTS) */
static int32_t sym_from[] = {
    0x2013, 0x2011, 0x2014, 0x00AF, '_',
    0x201C, 0x201D, 0x2018, 0x2019, 0x00B4, '`',
    '[', ']', '|', '/', '#', 0x2192, 0x2190, 0
};
static int32_t sym_to[] = {
    '-', '-', '-', ' ', ' ',
    '"', '"', '\'', '\'', '\'', '\'',
    ' ', ' ', ' ', ' ', ' ', ' ', ' ', 0
};

char *st_text_preprocess(const char *text, const char *lang) {
    /* Generous buffer — 4x input should be plenty */
    size_t max_len = strlen(text) * 4 + 256;
    char *buf = malloc(max_len);
    char *wp = buf;

    const char *rp = text;
    while (*rp) {
        int32_t cp = utf8_decode(&rp);
        if (cp < 0) continue;

        /* Strip emojis */
        if (is_emoji(cp)) continue;

        /* Strip special symbols: ♥☆♡©\ */
        if (cp == 0x2665 || cp == 0x2606 || cp == 0x2661 ||
            cp == 0x00A9 || cp == '\\') continue;

        /* Symbol replacements */
        int replaced = 0;
        for (int i = 0; sym_from[i]; i++) {
            if (cp == sym_from[i]) {
                utf8_encode(&wp, sym_to[i]);
                replaced = 1;
                break;
            }
        }
        if (replaced) continue;

        /* @ → " at " */
        if (cp == '@') {
            memcpy(wp, " at ", 4);
            wp += 4;
            continue;
        }

        utf8_encode(&wp, cp);
    }
    *wp = '\0';

    /* Collapse whitespace */
    char *clean = malloc(max_len);
    char *cp2 = clean;
    int prev_space = 0;
    for (char *p = buf; *p; p++) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
            if (!prev_space && cp2 != clean) {
                *cp2++ = ' ';
                prev_space = 1;
            }
        } else {
            *cp2++ = *p;
            prev_space = 0;
        }
    }
    /* Trim trailing space */
    if (cp2 > clean && cp2[-1] == ' ') cp2--;
    *cp2 = '\0';

    /* Add period if not ending with punctuation */
    size_t len = strlen(clean);
    if (len > 0) {
        char last = clean[len - 1];
        if (last != '.' && last != '!' && last != '?' && last != ';' &&
            last != ':' && last != ',' && last != '\'' && last != '"' &&
            last != ')' && last != ']' && last != '}') {
            clean[len] = '.';
            clean[len + 1] = '\0';
            len++;
        }
    }

    /* Wrap with language tokens: <en>text</en> */
    if (lang && lang[0]) {
        size_t lang_len = strlen(lang);
        size_t final_len = 1 + lang_len + 1 + len + 2 + lang_len + 1 + 1;
        char *final = malloc(final_len);
        snprintf(final, final_len, "<%s>%s</%s>", lang, clean, lang);
        free(clean);
        free(buf);
        return final;
    }

    free(buf);
    return clean;
}

/* ─── Tokenization ────────────────────────────────────────────── */

int64_t *st_text_tokenize(const char *text, const int *indexer, int *out_len) {
    /* Count codepoints first */
    int count = 0;
    const char *p = text;
    while (*p) {
        utf8_decode(&p);
        count++;
    }

    int64_t *ids = malloc(count * sizeof(int64_t));
    p = text;
    int i = 0;
    while (*p) {
        int32_t cp = utf8_decode(&p);
        if (cp >= 0 && cp < 65536) {
            ids[i] = indexer[cp];
        } else {
            ids[i] = 0;  /* unknown */
        }
        i++;
    }

    *out_len = i;
    return ids;
}

float *st_text_mask(int len) {
    float *mask = malloc(len * sizeof(float));
    for (int i = 0; i < len; i++) mask[i] = 1.0f;
    return mask;
}

/* ─── Text Chunking ───────────────────────────────────────────── */

char **st_text_chunk(const char *text, int max_chunk_len, int *out_n) {
    size_t total = strlen(text);

    if ((int)total <= max_chunk_len) {
        char **chunks = malloc(sizeof(char *));
        chunks[0] = strdup(text);
        *out_n = 1;
        return chunks;
    }

    /* Split at sentence boundaries (. ! ?) near max_chunk_len */
    int capacity = 16;
    char **chunks = malloc(capacity * sizeof(char *));
    int n = 0;

    const char *start = text;
    while (*start) {
        size_t remaining = strlen(start);
        if ((int)remaining <= max_chunk_len) {
            if (n >= capacity) { capacity *= 2; chunks = realloc(chunks, capacity * sizeof(char *)); }
            chunks[n++] = strdup(start);
            break;
        }

        /* Find last sentence boundary within max_chunk_len */
        int split = max_chunk_len;
        for (int i = max_chunk_len; i > max_chunk_len / 2; i--) {
            if (start[i] == '.' || start[i] == '!' || start[i] == '?') {
                split = i + 1;
                break;
            }
        }

        if (n >= capacity) { capacity *= 2; chunks = realloc(chunks, capacity * sizeof(char *)); }
        chunks[n] = malloc(split + 1);
        memcpy(chunks[n], start, split);
        chunks[n][split] = '\0';
        n++;

        start += split;
        while (*start == ' ') start++;
    }

    *out_n = n;
    return chunks;
}
