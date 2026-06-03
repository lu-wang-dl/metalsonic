/*
 * text.h — Unicode text processor for Supertonic TTS.
 *
 * Replicates the Python UnicodeProcessor: preprocess → tokenize → mask.
 * No ICU or external Unicode library — we handle the subset Supertonic needs.
 */

#ifndef TEXT_H
#define TEXT_H

#include <stdint.h>

/* Load unicode_indexer.json → int[65536] mapping codepoint → model index. */
int *st_text_load_indexer(const char *path, int *out_vocab_size);

/* Preprocess text (normalize, strip emojis, add language tags, etc.)
 * Returns malloc'd UTF-8 string. Caller frees. */
char *st_text_preprocess(const char *text, const char *lang);

/* Tokenize preprocessed text into model indices.
 * Returns malloc'd array. Sets *out_len to number of tokens.
 * indexer: [65536] array from st_text_load_indexer. */
int64_t *st_text_tokenize(const char *text, const int *indexer, int *out_len);

/* Create attention mask: float[1, 1, len], all 1.0. Caller frees. */
float *st_text_mask(int len);

/* Split text into chunks at sentence boundaries.
 * Returns malloc'd array of malloc'd strings. Sets *out_n. Caller frees all. */
char **st_text_chunk(const char *text, int max_chunk_len, int *out_n);

#endif /* TEXT_H */
