#ifndef GAMEGYM_GBIN_H
#define GAMEGYM_GBIN_H

// Generic binary level pack loader (.gbin, magic "GGBN", version 1).
// Requires `GameLevel` to be defined before including this header.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GGBN_MAGIC "GGBN"
#define GGBN_VERSION 1u

typedef struct GgLevelRecord {
    uint32_t tags_mask;  // bit i = skill S{i+1} (bits 0..5 used by curriculum buckets)
    uint8_t hard;        // 0 = normal/easy, 1 = hard
    uint8_t drill;       // 0 = standard level, 1..7 = practice drill group
    uint16_t max_steps;  // hard episode step cap
    GameLevel payload;   // game-specific POD level struct
} GgLevelRecord;

typedef struct GgLevels {
    int n;
    GgLevelRecord* levels;
} GgLevels;

static inline int gg_load_levels(const char* path, GgLevels* out) {
    memset(out, 0, sizeof(*out));
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "gamegym: cannot open level file %s\n", path);
        return -1;
    }
    char magic[4];
    uint32_t hdr[3];  // version, count, payload_size
    if (fread(magic, 1, 4, f) != 4 || fread(hdr, sizeof(uint32_t), 3, f) != 3) {
        fprintf(stderr, "gamegym: truncated header in %s\n", path);
        fclose(f);
        return -1;
    }
    if (memcmp(magic, GGBN_MAGIC, 4) != 0) {
        fprintf(stderr, "gamegym: bad magic in %s (expected GGBN)\n", path);
        fclose(f);
        return -1;
    }
    if (hdr[0] != GGBN_VERSION) {
        fprintf(stderr, "gamegym: unsupported gbin version %u in %s\n", hdr[0], path);
        fclose(f);
        return -1;
    }
    uint32_t count = hdr[1];
    uint32_t payload_size = hdr[2];
    if (count == 0) {
        fprintf(stderr, "gamegym: level file %s has 0 levels\n", path);
        fclose(f);
        return -1;
    }
    if (payload_size != (uint32_t)sizeof(GameLevel)) {
        fprintf(
            stderr,
            "gamegym: payload_size mismatch in %s (file=%u, sizeof(GameLevel)=%zu)\n",
            path,
            payload_size,
            sizeof(GameLevel)
        );
        fclose(f);
        return -1;
    }
    GgLevelRecord* arr = (GgLevelRecord*)calloc((size_t)count, sizeof(GgLevelRecord));
    if (!arr) {
        fprintf(stderr, "gamegym: OOM allocating %u levels\n", count);
        fclose(f);
        return -1;
    }
    for (uint32_t i = 0; i < count; i++) {
        uint8_t meta[8];
        if (fread(meta, 1, 8, f) != 8 ||
                fread(&arr[i].payload, 1, sizeof(GameLevel), f) != sizeof(GameLevel)) {
            fprintf(stderr, "gamegym: truncated record %u/%u in %s\n", i, count, path);
            free(arr);
            fclose(f);
            return -1;
        }
        uint32_t tags_mask = 0;
        memcpy(&tags_mask, meta, 4);
        arr[i].tags_mask = tags_mask;
        arr[i].hard = meta[4] ? 1 : 0;
        arr[i].drill = meta[5] <= 7 ? meta[5] : 7;
        uint16_t max_steps = 0;
        memcpy(&max_steps, meta + 6, 2);
        arr[i].max_steps = max_steps > 0 ? max_steps : 64;
    }
    fclose(f);
    out->n = (int)count;
    out->levels = arr;
    return 0;
}

#endif
