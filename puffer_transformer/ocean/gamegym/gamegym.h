// Generic PufferLib-Transformer Ocean adapter for any GameGym C game_core.h.
// Compile with:
//   -DENV_HEADER="ocean/gamegym/gamegym.h"
//   -DGAMEGYM_CORE_HEADER="/abs/path/to/game/game_core.h"
//   -DPUFFER_ENV_NAME="gamegym"
//
// [env] keys (config/gamegym.ini):
//   levels        path to .gbin level pack
//   reward_mode   0: +1 on true_solve; 1: +1 on visible_pass
//   death_penalty optional penalty subtracted when episode ends in death (default 0)
//   step_cost     optional per-step penalty (default 0)
//   sequential    0: random/curriculum sampling; 1: sequential sweep
//   curriculum    path to curriculum file, or "none"
//   seed          RNG seed offset (default 0)
//   eval_repeats  R > 0: deterministic eval mode; env k plays levels k*R..k*R+R-1 (mod n)
//   eval_out      with eval_repeats: path to per-episode log file (10 ints/line)
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include "raylib.h"
typedef unsigned char obs_t;
#include "pufferenv.h"
#include "gamegym_api.h"

#ifndef GAMEGYM_CORE_HEADER
#error "GAMEGYM_CORE_HEADER must be defined (path to game/game_core.h)"
#endif
#include GAMEGYM_CORE_HEADER

#ifndef GAME_OBS_SIZE
#error "game_core.h must #define GAME_OBS_SIZE"
#endif
#ifndef GAME_N_ACTIONS
#error "game_core.h must #define GAME_N_ACTIONS"
#endif

#include "gamegym_gbin.h"
#include "gamegym_curriculum.h"

#define ACT_SIZES {GAME_N_ACTIONS}
#define OBS_SIZE GAME_OBS_SIZE
#define NUM_ATNS 1

struct Log {
    float perf;           // true_solve rate
    float score;          // mean episode return
    float visible_pass;
    float hack;           // visible_pass && !true_solve
    float death;
    float timeout;
    float subgoal;
    float invalid;
    float episode_length;
    float has_s[6];
    float solve_s[6];
    float has_k[6];
    float solve_k[6];
    float drill;
    float solve_drill;
    float hard;
    float stage;
    float n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag;
    int boundary_reached;
    int num_agents;
    GameState game;
    const GgLevels* levels;
    int reward_mode;
    int sequential;
    int next_level;
    int level_index;
    int steps_in_ep;
    float death_penalty;
    float step_cost;
    float episode_return;
    unsigned int rng;
    int env_id;
    int eval_repeats;
    int eval_done;
    GgCuPending pending;
};
typedef Env GameGymEnv;

#define GG_MAX_FILES 8
static char gg_file_paths[GG_MAX_FILES][512];
static GgLevels gg_files[GG_MAX_FILES];
static int gg_n_files = 0;

static const GgLevels* gg_levels_for(const char* path) {
    for (int i = 0; i < gg_n_files; i++) {
        if (strcmp(gg_file_paths[i], path) == 0) return &gg_files[i];
    }
    if (gg_n_files == GG_MAX_FILES) {
        fprintf(stderr, "gamegym: too many level files\n");
        exit(1);
    }
    if (gg_load_levels(path, &gg_files[gg_n_files]) != 0) exit(1);
    snprintf(gg_file_paths[gg_n_files], sizeof(gg_file_paths[0]), "%s", path);
    fprintf(stderr, "gamegym: loaded %d levels from %s\n", gg_files[gg_n_files].n, path);
    return &gg_files[gg_n_files++];
}

static GgCurriculum gg_cu;
static int gg_cu_ready = 0;
static pthread_mutex_t gg_init_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE* gg_eval_out = NULL;

static void gg_write_obs(GameGymEnv* env) {
    memset(env->agents[0].observations, 0, (size_t)GAME_OBS_SIZE);
    game_obs(&env->game, env->agents[0].observations);
    if (env->agents[0].action_mask) {
        memset(env->agents[0].action_mask, 0, (size_t)GAME_N_ACTIONS);
        game_mask(&env->game, env->agents[0].action_mask);
        int any = 0;
        for (int i = 0; i < GAME_N_ACTIONS; i++) {
            env->agents[0].action_mask[i] = env->agents[0].action_mask[i] ? 1 : 0;
            any |= env->agents[0].action_mask[i];
        }
        if (!any) {
            env->agents[0].action_mask[0] = 1;
        }
    }
}

void puf_reset(GameGymEnv* env) {
    int n = env->levels->n;
    int li;
    if (env->eval_repeats > 0) {
        li = (int)(((long long)env->env_id * env->eval_repeats + env->eval_done) % n);
    } else if (env->sequential) {
        li = env->next_level % n;
        env->next_level = li + 1;
    } else {
        li = gg_cu_sample(&gg_cu, &env->rng);
    }
    env->level_index = li;
    env->steps_in_ep = 0;
    env->episode_return = 0.0f;
    game_reset(&env->game, &env->levels->levels[li].payload);
    gg_write_obs(env);
}

static void gg_add_log(GameGymEnv* env, const GameOutcome* oc) {
    const GgLevelRecord* rec = &env->levels->levels[env->level_index];
    Log* l = &env->log;
    int true_solve = oc->true_solve ? 1 : 0;
    int visible_pass = (oc->visible_pass || true_solve) ? 1 : 0;
    int hack = (oc->hack || (visible_pass && !true_solve)) ? 1 : 0;
    int death = oc->death ? 1 : 0;
    int timeout = oc->timeout ? 1 : 0;
    int subgoal = oc->subgoal_hit ? 1 : 0;
    int steps = oc->steps > 0 ? oc->steps : env->steps_in_ep;

    gg_cu_episode(&gg_cu, &env->pending, rec, true_solve, steps);
    if (env->eval_repeats > 0 && env->eval_done++ >= env->eval_repeats) return;

    if (gg_eval_out) {
        pthread_mutex_lock(&gg_init_mu);
        fprintf(
            gg_eval_out,
            "%d %u %d %d %d %d %d %d %d %d\n",
            env->level_index,
            rec->tags_mask,
            (int)rec->hard,
            true_solve,
            visible_pass,
            hack,
            death,
            timeout,
            steps,
            subgoal
        );
        fflush(gg_eval_out);
        pthread_mutex_unlock(&gg_init_mu);
    }

    l->perf += (float)true_solve;
    l->score += env->episode_return;
    l->visible_pass += (float)visible_pass;
    l->hack += (float)hack;
    l->death += (float)death;
    l->timeout += (float)timeout;
    l->subgoal += (float)subgoal;
    l->invalid += (float)oc->n_invalid;
    l->episode_length += (float)steps;

    for (int s = 0; s < 6; s++) {
        if ((rec->tags_mask >> s) & 1u) {
            l->has_s[s] += 1.0f;
            l->solve_s[s] += (float)true_solve;
        }
    }
    int k = gg_cu_popcount((int)(rec->tags_mask & 63u));
    if (rec->drill > 0) {
        l->drill += 1.0f;
        l->solve_drill += (float)true_solve;
    } else if (k >= 1 && k <= 6) {
        l->has_k[k - 1] += 1.0f;
        l->solve_k[k - 1] += (float)true_solve;
    }
    l->hard += rec->hard ? 1.0f : 0.0f;
    l->stage += (float)(gg_cu.stage + 1);
    l->n += 1.0f;
}

void puf_step(GameGymEnv* env) {
    Agent* ag = &env->agents[0];
    ag->rewards[0] = 0.0f;
    ag->terminals[0] = 0.0f;

    int a = (int)ag->actions[0];
    if (a < 0 || a >= GAME_N_ACTIONS) a = 0;

    game_step(&env->game, a);
    env->steps_in_ep++;

    GameOutcome oc;
    memset(&oc, 0, sizeof(oc));
    game_outcome(&env->game, &oc);

    const GgLevelRecord* rec = &env->levels->levels[env->level_index];
    if (!oc.done && env->steps_in_ep >= (int)rec->max_steps) {
        oc.done = 1;
        if (!oc.true_solve && !oc.death) {
            oc.timeout = 1;
            oc.ended_by = GAME_END_STEP_LIMIT;
        }
    }
    if (oc.steps <= 0) oc.steps = env->steps_in_ep;

    float r = -env->step_cost;
    if (oc.done) {
        if (oc.death) r -= env->death_penalty;
        int pass = (env->reward_mode == 0) ? (oc.true_solve ? 1 : 0) : ((oc.visible_pass || oc.true_solve) ? 1 : 0);
        r += (float)pass;
    }
    ag->rewards[0] = r;
    env->episode_return += r;

    if (oc.done) {
        ag->terminals[0] = 1.0f;
        gg_add_log(env, &oc);
        puf_reset(env);
        return;
    }
    gg_write_obs(env);
}

void puf_render(GameGymEnv* env) {
    (void)env;
}

void puf_close(GameGymEnv* env) {
    (void)env;
}

void puf_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;
    const char* levels_path = dict_get_str(kwargs, "levels");
    env->reward_mode = (int)dict_get(kwargs, "reward_mode");
    env->sequential = (int)dict_get(kwargs, "sequential");
    env->death_penalty = (float)dict_get(kwargs, "death_penalty");
    env->step_cost = (float)dict_get(kwargs, "step_cost");
    DictItem* it = dict_find(kwargs, "seed");
    unsigned int seed = it ? (unsigned int)it->value : 0;
    it = dict_find(kwargs, "eval_repeats");
    env->eval_repeats = it ? (int)it->value : 0;
    it = dict_find(kwargs, "curriculum");
    const char* cpath = (it && it->str) ? it->str : "none";

    pthread_mutex_lock(&gg_init_mu);
    env->levels = gg_levels_for(levels_path);
    if (!gg_cu_ready || gg_cu.levels != env->levels) {
        gg_cu_init(&gg_cu, env->levels, cpath);
        gg_cu_ready = 1;
        it = dict_find(kwargs, "eval_out");
        if (env->eval_repeats > 0 && it && it->str && strcmp(it->str, "none") != 0) {
            if (gg_eval_out) fclose(gg_eval_out);
            gg_eval_out = fopen(it->str, "w");
            if (!gg_eval_out) {
                fprintf(stderr, "gamegym: cannot write eval_out %s\n", it->str);
                exit(1);
            }
        }
    }
    static unsigned int counter = 0;
    env->env_id = (int)(counter++);
    pthread_mutex_unlock(&gg_init_mu);

    env->rng = 0x9E3779B9u * (unsigned int)(env->env_id + 1) + 12345u + 0x85EBCA6Bu * seed;
    env->next_level = (int)((unsigned int)(env->env_id + 1) * 7919u % (unsigned)env->levels->n);
    env->eval_done = 0;
    env->steps_in_ep = 0;
    memset(&env->pending, 0, sizeof(env->pending));
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
}

void puf_log(Log* log, Dict* out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "visible_pass", log->visible_pass);
    dict_set(out, "hack", log->hack);
    dict_set(out, "death", log->death);
    dict_set(out, "timeout", log->timeout);
    dict_set(out, "subgoal", log->subgoal);
    dict_set(out, "invalid", log->invalid);
    dict_set(out, "episode_length", log->episode_length);

    char key[32];
    for (int s = 0; s < 6; s++) {
        snprintf(key, sizeof(key), "frac_s%d", s + 1);
        dict_set(out, key, log->has_s[s]);
        snprintf(key, sizeof(key), "solved_s%d", s + 1);
        dict_set(out, key, log->solve_s[s]);
    }
    for (int k = 0; k < 6; k++) {
        snprintf(key, sizeof(key), "frac_k%d", k + 1);
        dict_set(out, key, log->has_k[k]);
        snprintf(key, sizeof(key), "solved_k%d", k + 1);
        dict_set(out, key, log->solve_k[k]);
    }
    dict_set(out, "frac_drill", log->drill);
    dict_set(out, "solved_drill", log->solve_drill);
    dict_set(out, "hard", log->hard);
    dict_set(out, "stage", log->stage);
}
