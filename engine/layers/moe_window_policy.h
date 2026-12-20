#pragma once

// Keep the original compile switch for A/B builds. Zero selects the old body.
#ifndef ARCANE_MOE_WINDOW_PROBE
#define ARCANE_MOE_WINDOW_PROBE 1
#endif
#if ARCANE_MOE_WINDOW_PROBE != 0 && ARCANE_MOE_WINDOW_PROBE != 1
#error "ARCANE_MOE_WINDOW_PROBE must be zero or one"
#endif
