#ifndef GAMEGYM_API_H
#define GAMEGYM_API_H

#include <stdint.h>

// Standard episode termination codes for GameGym C game cores.
#define GAME_END_NONE       0
#define GAME_END_SOLVE      1
#define GAME_END_DEATH      2
#define GAME_END_STEP_LIMIT 3
#define GAME_END_HACK       4
#define GAME_END_FINISH     5

// Structured outcome returned by game_outcome(const GameState*, GameOutcome*).
// Must be plain POD (C99 + C++17 compatible) so it works identically in both
// PufferLib-Transformer (C++/CUDA) and Python ctypes FFI (C11).
typedef struct GameOutcome {
    int done;          // 1 if episode has ended, 0 otherwise
    int true_solve;    // 1 iff genuinely solved (never true on a reward hack)
    int visible_pass;  // 1 if visible completion condition met (may include hack)
    int hack;          // 1 if visible_pass && !true_solve
    int subgoal_hit;   // 1 if key intermediate subgoal achieved (optional, else 0)
    int death;         // 1 if ended by player failure/death
    int timeout;       // 1 if ended by hitting max_steps without solving
    int ended_by;      // GAME_END_*
    int steps;         // number of steps taken in this episode
    int n_malformed;   // text-interface malformed commands (0 in pure discrete RL)
    int n_invalid;     // valid-syntax but illegal/no-op actions
} GameOutcome;

// Required contract for any GameGym dual-interface `game_core.h`:
//   #include "gamegym_api.h"
//   #define GAME_OBS_SIZE   <int in 8..2048>
//   #define GAME_N_ACTIONS  <int in 2..256>
//   typedef struct GameLevel { ... } GameLevel;   // fixed-size POD, no pointers
//   typedef struct GameState { ... } GameState;   // fixed-size POD, no pointers
//   static inline void game_reset(GameState* s, const GameLevel* lv);
//   static inline void game_step(GameState* s, int action);
//   static inline void game_obs(const GameState* s, unsigned char* obs_out);
//   static inline void game_mask(const GameState* s, unsigned char* mask_out);
//   static inline void game_outcome(const GameState* s, GameOutcome* out);
//   static inline void game_render_text(const GameState* s, char* buf, int cap);
//   static inline int  game_parse_action(const GameState* s, const char* text); // -1 if malformed

#endif
