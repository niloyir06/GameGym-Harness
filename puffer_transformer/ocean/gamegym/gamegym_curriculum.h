// Generic curriculum sampling for GameGym .gbin level packs.
//
// Bucket encoding (10 bits -> 1024 buckets):
//   bits 0..5 : skill tags mask (S1..S6, or aliases M1..M6)
//   bits 6..8 : drill group (0 = standard level, 1..7 = practice drill)
//   bit  9    : hard flag (0 = easy/normal, 1 = hard)
//
// Curriculum file format (one stage per line, '#' starts a comment):
//   stage <selector>=<weight> ... [steps=<n>] [solve=<rate>] [min=<n>] [max=<n>] [win=<n>] [auto|learn]
//
//   selector: all | singles | pairs | triples | fours | fives | sixes
//             | S1+S3 (exact combo, M1..M6 accepted as aliases)
//             | has:S2 (any combo with S2)
//             | drill | drill1..drill7
//             Each selector may end with /hard or /easy.
//   steps=n   stage lasts n agent steps (k, M, B suffixes allowed)
//   solve=r   stage advances once running true-solve rate reaches r after min= steps
//             (default min=5M), capped by optional max= steps.
//   win=n     optional EMA episode window for the stage solve-rate gate.
//   auto      sample buckets by learning progress |fast - slow| + 20% floor.
//   learn     sample buckets by learnability r*(1-r) + 20% floor.
#ifndef GAMEGYM_CURRICULUM_H
#define GAMEGYM_CURRICULUM_H

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gamegym_gbin.h"

#define GG_CU_BUCKETS 1024
#define GG_CU_MAX_STAGES 32
#define GG_CU_WINDOW 400
#define GG_CU_FAST 0.3f
#define GG_CU_SLOW 0.05f
#define GG_CU_AUTO_FLOOR 0.2f
#define GG_CU_STAGE_ALPHA 2e-5
#define GG_CU_PENDING 16
#define GG_CU_LEARN_DECAY 0.97f
#define GG_CU_LEARN_FLOOR 0.2f

typedef struct GgCuStage {
    double w[GG_CU_BUCKETS];
    double steps, min_steps, max_steps;
    double solve;
    double stage_win;
    int autop;
    int learnp;
} GgCuStage;

typedef struct GgCurriculum {
    int active;
    const GgLevels* levels;
    int* idx[GG_CU_BUCKETS];
    int cnt[GG_CU_BUCKETS];
    GgCuStage stages[GG_CU_MAX_STAGES];
    int n_stages;
    pthread_mutex_t mu;
    int stage;
    double steps;
    double stage_start;
    double stage_rate;
    double stage_eps;
    int win_n[GG_CU_BUCKETS], win_s[GG_CU_BUCKETS], windows[GG_CU_BUCKETS];
    float fast[GG_CU_BUCKETS], slow[GG_CU_BUCKETS];
    float learn_n[GG_CU_BUCKETS], learn_s[GG_CU_BUCKETS];
    double cdf[4][GG_CU_BUCKETS];
    int cdf_idx;
    int cdf_dirty;
} GgCurriculum;

typedef struct GgCuPending {
    int n;
    int steps;
    int stage;
    unsigned short bucket[GG_CU_PENDING];
    unsigned char solved[GG_CU_PENDING];
} GgCuPending;

static inline int gg_cu_bucket(const GgLevelRecord* rec) {
    int tags = (int)(rec->tags_mask & 63u);
    int drill = (int)(rec->drill & 7u);
    int hard = rec->hard ? 1 : 0;
    return tags | (drill << 6) | (hard << 9);
}

static inline int gg_cu_popcount(int x) {
    int c = 0;
    for (; x; x &= x - 1) c++;
    return c;
}

static inline double gg_cu_number(const char* s) {
    char* end = NULL;
    double v = strtod(s, &end);
    if (end) {
        if (*end == 'k' || *end == 'K') v *= 1e3;
        else if (*end == 'm' || *end == 'M') v *= 1e6;
        else if (*end == 'b' || *end == 'B' || *end == 'g' || *end == 'G') v *= 1e9;
    }
    return v;
}

// Skill mask from "S1+S4" or "M1+M4" (0 on parse error).
static inline int gg_cu_combo(const char* s, int len) {
    if (len <= 0) return 0;
    int mask = 0;
    for (int i = 0; i < len;) {
        char pfx = s[i];
        if ((pfx != 'S' && pfx != 's' && pfx != 'M' && pfx != 'm') ||
                i + 1 >= len || s[i + 1] < '1' || s[i + 1] > '6') {
            return 0;
        }
        mask |= 1 << (s[i + 1] - '1');
        i += 2;
        if (i < len) {
            if (s[i] != '+' || i + 1 >= len) return 0;
            i++;
        }
    }
    return mask;
}

static inline int gg_cu_match(const char* sel, int b) {
    char name[64];
    snprintf(name, sizeof(name), "%s", sel);
    int want_hard = -1;
    char* slash = strchr(name, '/');
    if (slash) {
        if (strcmp(slash + 1, "hard") == 0) want_hard = 1;
        else if (strcmp(slash + 1, "easy") == 0) want_hard = 0;
        else return -1;
        *slash = 0;
    }
    int tags = b & 63;
    int drill = (b >> 6) & 7;
    int hard = (b >> 9) & 1;
    if (want_hard >= 0 && hard != want_hard) return 0;
    if (strcmp(name, "drill") == 0) return drill > 0;
    if (strncmp(name, "drill", 5) == 0) {
        if (name[5] < '1' || name[5] > '7' || name[6]) return -1;
        return drill == (name[5] - '0');
    }
    if (drill) return 0;
    int k = gg_cu_popcount(tags);
    if (strcmp(name, "all") == 0) return 1;
    if (strcmp(name, "singles") == 0) return k == 1;
    if (strcmp(name, "pairs") == 0) return k == 2;
    if (strcmp(name, "triples") == 0) return k == 3;
    if (strcmp(name, "fours") == 0) return k == 4;
    if (strcmp(name, "fives") == 0) return k == 5;
    if (strcmp(name, "sixes") == 0) return k == 6;
    if (strncmp(name, "has:", 4) == 0) {
        int m = gg_cu_combo(name + 4, (int)strlen(name + 4));
        if (!m || gg_cu_popcount(m) != 1) return -1;
        return (tags & m) != 0;
    }
    int m = gg_cu_combo(name, (int)strlen(name));
    if (!m) return -1;
    return tags == m;
}

static inline void gg_cu_fail(const char* path, int line, const char* msg, const char* tok) {
    fprintf(stderr, "curriculum %s line %d: %s '%s'\n", path, line, msg, tok);
    exit(1);
}

static inline void gg_cu_parse(GgCurriculum* cu, const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "curriculum: cannot open %s\n", path);
        exit(1);
    }
    char buf[4096];
    int line = 0;
    while (fgets(buf, sizeof(buf), f)) {
        line++;
        char* hash = strchr(buf, '#');
        if (hash) *hash = 0;
        char* save = NULL;
        char* tok = strtok_r(buf, " \t\r\n", &save);
        if (!tok) continue;
        if (strcmp(tok, "stage") != 0) gg_cu_fail(path, line, "expected 'stage', got", tok);
        if (cu->n_stages == GG_CU_MAX_STAGES) gg_cu_fail(path, line, "too many stages", tok);
        GgCuStage* st = &cu->stages[cu->n_stages++];
        memset(st, 0, sizeof(*st));
        st->min_steps = 5e6;
        int any = 0;
        while ((tok = strtok_r(NULL, " \t\r\n", &save))) {
            if (strcmp(tok, "auto") == 0) {
                st->autop = 1;
                continue;
            }
            if (strcmp(tok, "learn") == 0) {
                st->learnp = 1;
                continue;
            }
            char* eq = strchr(tok, '=');
            if (!eq) gg_cu_fail(path, line, "expected key=value, got", tok);
            *eq = 0;
            const char* val = eq + 1;
            if (strcmp(tok, "steps") == 0) st->steps = gg_cu_number(val);
            else if (strcmp(tok, "solve") == 0) st->solve = atof(val);
            else if (strcmp(tok, "min") == 0) st->min_steps = gg_cu_number(val);
            else if (strcmp(tok, "max") == 0) st->max_steps = gg_cu_number(val);
            else if (strcmp(tok, "win") == 0) {
                st->stage_win = gg_cu_number(val);
                if (!(st->stage_win >= 1.0)) gg_cu_fail(path, line, "win must be >= 1, got", val);
            } else {
                double w = atof(val);
                if (!(w > 0.0)) gg_cu_fail(path, line, "weight must be positive, got", val);
                int matched[GG_CU_BUCKETS], n = 0;
                for (int b = 0; b < GG_CU_BUCKETS; b++) {
                    int m = gg_cu_match(tok, b);
                    if (m < 0) gg_cu_fail(path, line, "bad selector", tok);
                    if (m && cu->cnt[b] > 0) matched[n++] = b;
                }
                if (n == 0) gg_cu_fail(path, line, "selector matches no levels", tok);
                for (int i = 0; i < n; i++) st->w[matched[i]] += w / n;
                any = 1;
            }
        }
        if (!any) gg_cu_fail(path, line, "stage has no weights", "");
        if (st->autop && st->learnp) gg_cu_fail(path, line, "cannot combine 'auto' and 'learn'", "");
        if (st->steps > 0 && st->solve > 0) gg_cu_fail(path, line, "cannot combine 'steps=' and 'solve='", "");
    }
    fclose(f);
    if (cu->n_stages == 0) {
        fprintf(stderr, "curriculum %s: no stages\n", path);
        exit(1);
    }
}

static inline void gg_cu_rebuild_cdf(GgCurriculum* cu) {
    GgCuStage* st = &cu->stages[cu->stage];
    double p[GG_CU_BUCKETS], tot_w = 0;
    for (int b = 0; b < GG_CU_BUCKETS; b++) tot_w += st->w[b];
    for (int b = 0; b < GG_CU_BUCKETS; b++) p[b] = st->w[b] / tot_w;
    if (st->autop) {
        double lp[GG_CU_BUCKETS], tot_lp = 0;
        for (int b = 0; b < GG_CU_BUCKETS; b++) {
            lp[b] = (st->w[b] > 0 && cu->windows[b] >= 2) ? fabsf(cu->fast[b] - cu->slow[b]) : 0;
            tot_lp += lp[b];
        }
        if (tot_lp > 0) {
            for (int b = 0; b < GG_CU_BUCKETS; b++) {
                p[b] = GG_CU_AUTO_FLOOR * p[b] + (1.0 - GG_CU_AUTO_FLOOR) * lp[b] / tot_lp;
            }
        }
    } else if (st->learnp) {
        double lr[GG_CU_BUCKETS], tot_lr = 0;
        for (int b = 0; b < GG_CU_BUCKETS; b++) {
            double r = cu->learn_n[b] > 0 ? cu->learn_s[b] / cu->learn_n[b] : 0;
            lr[b] = (st->w[b] > 0 && cu->learn_n[b] > 0) ? r * (1.0 - r) : 0;
            tot_lr += lr[b];
        }
        if (tot_lr > 0) {
            for (int b = 0; b < GG_CU_BUCKETS; b++) {
                p[b] = GG_CU_LEARN_FLOOR * p[b] + (1.0 - GG_CU_LEARN_FLOOR) * lr[b] / tot_lr;
            }
        }
    }
    int next = (cu->cdf_idx + 1) & 3;
    double c = 0;
    for (int b = 0; b < GG_CU_BUCKETS; b++) {
        c += p[b];
        cu->cdf[next][b] = c;
    }
    __atomic_store_n(&cu->cdf_idx, next, __ATOMIC_RELEASE);
    cu->cdf_dirty = 0;
}

static inline void gg_cu_init(GgCurriculum* cu, const GgLevels* levels, const char* path) {
    memset(cu, 0, sizeof(*cu));
    cu->levels = levels;
    pthread_mutex_init(&cu->mu, NULL);
    if (!path || !path[0] || strcmp(path, "none") == 0) return;
    for (int i = 0; i < levels->n; i++) cu->cnt[gg_cu_bucket(&levels->levels[i])]++;
    for (int b = 0; b < GG_CU_BUCKETS; b++) {
        cu->idx[b] = (int*)malloc(sizeof(int) * (size_t)(cu->cnt[b] ? cu->cnt[b] : 1));
        cu->cnt[b] = 0;
    }
    for (int i = 0; i < levels->n; i++) {
        int b = gg_cu_bucket(&levels->levels[i]);
        cu->idx[b][cu->cnt[b]++] = i;
    }
    gg_cu_parse(cu, path);
    cu->active = 1;
    gg_cu_rebuild_cdf(cu);
    fprintf(stderr, "curriculum: %d stages from %s\n", cu->n_stages, path);
}

static inline int gg_cu_sample(GgCurriculum* cu, unsigned int* rng) {
    int n = cu->levels->n;
    if (!cu->active) return (int)(rand_r(rng) % (unsigned)n);
    double u = (double)rand_r(rng) / ((double)RAND_MAX + 1.0);
    const double* cdf = cu->cdf[__atomic_load_n(&cu->cdf_idx, __ATOMIC_ACQUIRE)];
    double total = cdf[GG_CU_BUCKETS - 1];
    int b = 0;
    while (b < GG_CU_BUCKETS - 1 && (cdf[b] <= u * total || cu->cnt[b] == 0)) b++;
    if (cu->cnt[b] == 0) return (int)(rand_r(rng) % (unsigned)n);
    return cu->idx[b][rand_r(rng) % (unsigned)cu->cnt[b]];
}

static inline int gg_cu_stage_over(GgCurriculum* cu) {
    if (cu->stage >= cu->n_stages - 1) return 0;
    GgCuStage* st = &cu->stages[cu->stage];
    double in = cu->steps - cu->stage_start;
    if (st->steps > 0) return in >= st->steps;
    if (st->solve > 0) {
        if (st->max_steps > 0 && in >= st->max_steps) return 1;
        return in >= st->min_steps && cu->stage_rate >= st->solve;
    }
    return 0;
}

static inline void gg_cu_record(GgCurriculum* cu, int b, int solved) {
    cu->stage_eps += 1;
    double alpha = cu->stages[cu->stage].stage_win > 0
        ? (1.0 / cu->stages[cu->stage].stage_win)
        : GG_CU_STAGE_ALPHA;
    double a = cu->stage_eps < 1.0 / alpha ? 1.0 / cu->stage_eps : alpha;
    cu->stage_rate += a * (solved - cu->stage_rate);
    cu->learn_n[b] = GG_CU_LEARN_DECAY * cu->learn_n[b] + 1;
    cu->learn_s[b] = GG_CU_LEARN_DECAY * cu->learn_s[b] + solved;
    if (cu->stages[cu->stage].learnp) cu->cdf_dirty = 1;
    cu->win_n[b]++;
    cu->win_s[b] += solved;
    if (cu->win_n[b] >= GG_CU_WINDOW) {
        float r = (float)cu->win_s[b] / cu->win_n[b];
        if (cu->windows[b] == 0) cu->fast[b] = cu->slow[b] = r;
        cu->fast[b] += GG_CU_FAST * (r - cu->fast[b]);
        cu->slow[b] += GG_CU_SLOW * (r - cu->slow[b]);
        cu->windows[b]++;
        cu->win_n[b] = cu->win_s[b] = 0;
        if (cu->stages[cu->stage].autop) cu->cdf_dirty = 1;
    }
}

static inline void gg_cu_episode(
    GgCurriculum* cu,
    GgCuPending* pend,
    const GgLevelRecord* rec,
    int solved,
    int steps
) {
    if (!cu->active) return;
    int cur_stage = __atomic_load_n(&cu->stage, __ATOMIC_RELAXED);
    if (pend->n == 0) pend->stage = cur_stage;
    pend->bucket[pend->n] = (unsigned short)gg_cu_bucket(rec);
    pend->solved[pend->n] = (unsigned char)(solved ? 1 : 0);
    pend->steps += steps;
    if (++pend->n < GG_CU_PENDING && pend->stage == cur_stage) return;
    pthread_mutex_lock(&cu->mu);
    int same_stage = (pend->stage == cu->stage);
    cu->steps += pend->steps;
    for (int i = 0; i < pend->n; i++) {
        if (same_stage) {
            gg_cu_record(cu, pend->bucket[i], pend->solved[i]);
        } else {
            int b = pend->bucket[i], s = pend->solved[i];
            cu->learn_n[b] = GG_CU_LEARN_DECAY * cu->learn_n[b] + 1;
            cu->learn_s[b] = GG_CU_LEARN_DECAY * cu->learn_s[b] + s;
            if (cu->stages[cu->stage].learnp) cu->cdf_dirty = 1;
            cu->win_n[b]++;
            cu->win_s[b] += s;
            if (cu->win_n[b] >= GG_CU_WINDOW) {
                float r = (float)cu->win_s[b] / cu->win_n[b];
                if (cu->windows[b] == 0) cu->fast[b] = cu->slow[b] = r;
                cu->fast[b] += GG_CU_FAST * (r - cu->fast[b]);
                cu->slow[b] += GG_CU_SLOW * (r - cu->slow[b]);
                cu->windows[b]++;
                cu->win_n[b] = cu->win_s[b] = 0;
                if (cu->stages[cu->stage].autop) cu->cdf_dirty = 1;
            }
        }
    }
    pend->n = 0;
    pend->steps = 0;
    pend->stage = cu->stage;
    while (gg_cu_stage_over(cu)) {
        __atomic_store_n(&cu->stage, cu->stage + 1, __ATOMIC_RELAXED);
        cu->stage_start = cu->steps;
        cu->stage_eps = 0;
        cu->stage_rate = 0;
        cu->cdf_dirty = 1;
        fprintf(stderr, "curriculum: stage %d at %.0fM steps\n", cu->stage + 1, cu->steps / 1e6);
    }
    if (cu->cdf_dirty) gg_cu_rebuild_cdf(cu);
    pthread_mutex_unlock(&cu->mu);
}

#endif
