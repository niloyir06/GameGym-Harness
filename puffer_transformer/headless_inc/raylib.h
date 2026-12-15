#pragma once
// Headless Raylib stub for server/container PufferLib-Transformer builds (no X11/OpenGL needed).
#include <stdbool.h>
static inline bool WindowShouldClose(void) { return false; }
static inline bool IsWindowReady(void) { return false; }
static inline void CloseWindow(void) {}
