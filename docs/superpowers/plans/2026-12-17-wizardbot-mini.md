# WizardBot Mini Implementation Plan

**Goal:** WizardBot Mini running on the Joy Controller itself, with a chess UI that does not lag.

**Architecture:** A no_std Rust crate (`~/Wizard-Bot/mini`) linked through a small C shim into a MicroPython native module `wbm.mpy`. The Python game only draws and reads input; rules and search live in the module.

**Tech Stack:** Rust (thumbv6m-none-eabi), arm-none-eabi-gcc, MicroPython 1.27.0 mpy_ld (armv6m), numpy for training, mpremote.

**Spec:** docs/superpowers/specs/2026-12-17-wizardbot-mini-design.md

## Global Constraints
- XIAO RP2040: 264 KB RAM, 2 MB flash, Cortex-M0+ at 133 MHz
- `wbm.mpy` at most 60 KB, search arena at most 64 KB, both checked on the board
- No heap, no `.data`, no 64-bit arithmetic in movegen, eval or search
- Hardest level aims at about 1800 Elo; report what is measured
- The root crate, its `Cargo.toml` and the other games stay untouched
- Engine code: `~/Wizard-Bot/mini`; controller code: `~/KiCAD/Mutli-Purpose-Keyboard-Controller/firmware`
- No commits or pushes unless the user asks

## Review Focus
- Menu button while the engine thinks: the game leaves after the move at the latest, never hangs
- Threefold repetition and fifty moves: declared a draw, engine avoids repeating when winning
- Level with a time limit on a position with one legal move: returns at once
- Arena allocation fails after other games ran: message on screen, no crash
- Underpromotion and en passant sent back by the engine: applied correctly on screen

## Tasks

### Task 1: Toolchain spike (decides module vs. custom firmware)
**Files:** Create `mini/Cargo.toml` (own `[workspace]`, staticlib), `mini/src/lib.rs`, `mini/shim/wbm.c`, `mini/Makefile`
**Produces:** `make` -> `mini/build/wbm.mpy`
- [ ] Install `gcc-arm-none-eabi` (user runs sudo), `rustup target add thumbv6m-none-eabi`, `pip install --user pyelftools ar`, clone micropython tag v1.27.0 to `~/micropython`
- [ ] Test on board: `import wbm; assert wbm.add(2,3)==5`, where `add` is implemented in Rust
- [ ] Build the shim and module, run the test with `mpremote resume`
- [ ] Record `gc.mem_free()` after importing and after `bytearray(65536)`. If either fails, stop and ask about approach 2

### Task 2: Board and move generation
**Files:** Create `mini/src/board.rs`, `mini/src/movegen.rs`, `mini/tests/perft.rs`
**Produces:** `Board::from_fen(&str) -> Option<Board>`, `Board::write_fen(&self, &mut [u8]) -> usize`, `Board::make(&mut self, Move) -> Undo`, `Board::unmake(&mut self, Move, Undo)`, `legal_moves(&mut Board, &mut MoveList)`, `Move::{from_uci, write_uci}`, `Board.key: u32`
- [ ] Failing perft tests: startpos d4 = 197281, kiwipete d3 = 97862, "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" d4 = 43238, "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8" d3 = 62379
- [ ] Implement 0x88 board with piece lists
- [ ] `cargo test --release` in `mini/` passes

### Task 3: Search with hand-written eval (the baseline)
**Files:** Create `mini/src/search.rs`, `mini/src/tt.rs`, `mini/src/eval.rs`, `mini/src/bin/uci.rs` (host only)
**Produces:** `search(&mut Board, history: &[u32], &mut Arena, Limits{nodes, ms_clock, deadline}) -> Move`; `evaluate(&Board) -> i32` (side to move, cp); `Arena::new(&mut [u8])`
- [ ] Failing tests: mate in 1 `6k1/5ppp/8/8/8/8/8/R5K1 w` -> `a1a8`; hanging queen is taken; one legal move returns with 0 nodes; winning side does not repeat into threefold
- [ ] Iterative deepening, alpha-beta, quiescence, TT move, MVV-LVA, killers, history, null move, LMR; PSTs from `src/eval.rs` of the engine
- [ ] Tests pass; `uci` binary answers `go nodes N`

### Task 4: Module API and speed on the chip
**Files:** Modify `mini/shim/wbm.c`, `mini/src/lib.rs`; create `mini/tools/board_test.py`
**Produces (Python):** `wbm.moves(fen) -> str` (space separated UCI), `wbm.play(fen, uci) -> fen`, `wbm.check(fen) -> bool`, `wbm.best(fen, moves, level, arena, seed) -> uci`
- [ ] board_test.py: 20 moves from startpos, en passant `e5d6`, castling `e1g1`, underpromotion `a7a8n`, invalid FEN raises `ValueError`
- [ ] Run on board; record nodes per second and stack headroom
- [ ] Optimise by measurement (opt-level, inlining, RAM placement; assembly only for a shown hot spot)

### Task 5: Distil the net
**Files:** Create `mini/tools/label.rs` (bin using `wizardbot_engine`), `mini/tools/train.py`, `mini/src/nnue.rs`, `mini/net.bin`
**Produces:** records `FEN;cp;result`; net 768->N->1, int8 weights, i16 accumulator updated in `make`/`unmake`; `nnue::evaluate(&Board) -> i32`
- [ ] Label quiet positions with the big net's depth 8 score (desktop; ask the user to switch it on)
- [ ] Test: incremental accumulator equals full refresh after every move of the perft positions to depth 3; quantised output within 30 cp of the float model on 1000 held-out positions
- [ ] Train N = 8, 16, 32; quantise

### Task 6: Pick the net and set the levels
**Files:** Create `mini/tools/match.sh`; modify `mini/src/search.rs`
**Produces:** levels 0..3 (Easy, Medium, Hard, Max) used by `wbm.best`
- [ ] On the desktop: PST eval vs. N = 8, 16, 32 at the node count each reaches per move on the chip (Task 4 speed); keep the winner
- [ ] Measure Max against Stockfish `UCI_LimitStrength` at 1500 and 1800, at least 200 games each
- [ ] Weaker levels: fewer nodes plus evaluation noise; test that each level beats the one below

### Task 7: Chess UI
**Files:** Rewrite `firmware/game_chess.py`; create `firmware/wbm.mpy`; modify `firmware/mode_gaming.py` (tooltip "vs WizardBot Mini")
**Consumes:** Task 4 API, levels from Task 6
- [ ] 64x64 board left (8x8 squares, `framebuf` blits, 7x7 bitmaps), panel right: level, 16x16 piece under cursor, square, last move; last move marked on the board
- [ ] `moves` called once per position; key repeat after 300 ms, every 100 ms; promotion choice
- [ ] Settings: colour, level, hints. Mate, stalemate, repetition and fifty-move messages
- [ ] On board: a cursor step redraws in under 50 ms (`ticks_diff`); play one full game per colour; user confirms pieces are readable

### Task 8: Menu responsiveness
**Files:** Modify `firmware/main.py`, `firmware/mode_gaming.py`, `firmware/settings_ui.py`
- [ ] Redraw only on change, same key repeat as Task 7 (shared helper in `firmware/hardware.py`)
- [ ] Copy to board, restart, user confirms
