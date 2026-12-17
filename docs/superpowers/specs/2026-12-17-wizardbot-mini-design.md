# WizardBot Mini for the Joy Controller

## Intent
A strong on-device chess opponent for the controller (XIAO RP2040, 2 MB flash,
264 KB RAM) that works without a laptop, plus a chess UI that does not lag.

## Goals
- Hardest level around 1800 Elo if reachable (a target, not a promise)
- Several weaker levels
- Full board always visible, no scrolling; large view of the piece under the cursor
- Input stays responsive; castling and the other missing rules work

Non-goals: book, UCI, threads, the full NNUE, the other games.

## Approaches
1. Native MicroPython module (chosen): the rest of the firmware stays as it is; RAM is tight.
2. Custom MicroPython firmware with the engine built in: more free RAM, needs reflashing.
   Fallback if the module does not fit.
3. Host engine over USB: rejected, has to work without a laptop.

## Engine
- New crate `mini/` in Wizard-Bot: no_std Rust, thumbv6m-none-eabi
- 0x88/mailbox board; no magic bitboards and no 64-bit work in hot paths
  (Cortex-M0+ has no hardware for it)
- Alpha-beta with iterative deepening, quiescence, MVV-LVA, killers, small TT
- Evaluation: tiny quantized 768 -> N -> 1 net with incremental updates,
  distilled from the current NNUE. N is chosen by playing strength, not by loss.
  The hand-written eval is the baseline it has to beat.
- Assembly only for hot spots that profiling shows

## UI
8x8 px squares (64x64 board) on the left, side panel with level, large cursor
piece, square name and last move. Bitmaps blitted, legal moves computed once
per position, key repeat.

## Testing
- perft for move generation
- matches on the desktop at a node limit equal to what the chip reaches,
  against Stockfish limited strength
- nodes per second and free RAM measured on the board
