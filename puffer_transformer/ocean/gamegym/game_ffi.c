// Shared library FFI shim exposing any GameGym `game_core.h` to Python ctypes.
// Compile with:
//   gcc -O3 -shared -fPIC -std=c11 -I<ocean/gamegym> -DGAMEGYM_CORE_HEADER='"/path/game_core.h"' \
//       game_ffi.c -lm -o libgame.so
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "gamegym_api.h"

#ifndef GAMEGYM_CORE_HEADER
#error "GAMEGYM_CORE_HEADER must be defined"
#endif
#include GAMEGYM_CORE_HEADER

#ifdef __cplusplus
extern "C" {
#endif

int gg_obs_size(void) { return (int)GAME_OBS_SIZE; }
int gg_n_actions(void) { return (int)GAME_N_ACTIONS; }
int gg_level_size(void) { return (int)sizeof(GameLevel); }
int gg_state_size(void) { return (int)sizeof(GameState); }

void* gg_state_alloc(void) {
    return calloc(1, sizeof(GameState));
}

void gg_state_free(void* s) {
    free(s);
}

int gg_reset(void* s, const void* level_bytes, int level_len) {
    if (!s || !level_bytes || level_len != (int)sizeof(GameLevel)) {
        return -1;
    }
    GameLevel lv;
    memcpy(&lv, level_bytes, sizeof(GameLevel));
    memset(s, 0, sizeof(GameState));
    game_reset((GameState*)s, &lv);
    return 0;
}

void gg_step(void* s, int action) {
    if (!s) return;
    game_step((GameState*)s, action);
}

void gg_obs(const void* s, unsigned char* obs_out) {
    if (!s || !obs_out) return;
    memset(obs_out, 0, (size_t)GAME_OBS_SIZE);
    game_obs((const GameState*)s, obs_out);
}

void gg_mask(const void* s, unsigned char* mask_out) {
    if (!s || !mask_out) return;
    memset(mask_out, 0, (size_t)GAME_N_ACTIONS);
    game_mask((const GameState*)s, mask_out);
}

void gg_outcome(const void* s, GameOutcome* out) {
    if (!s || !out) return;
    memset(out, 0, sizeof(GameOutcome));
    game_outcome((const GameState*)s, out);
}

void gg_render_text(const void* s, char* buf, int cap) {
    if (!buf || cap <= 0) return;
    buf[0] = '\0';
    if (!s) return;
    game_render_text((const GameState*)s, buf, cap);
    buf[cap - 1] = '\0';
}

int gg_parse_action(const void* s, const char* text) {
    if (!s || !text) return -1;
    return game_parse_action((const GameState*)s, text);
}

#ifdef __cplusplus
}
#endif
