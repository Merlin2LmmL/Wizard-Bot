# WizardBot

A chess engine in Rust with one goal: **beat Stockfish.**

It started as a bit of JavaScript on [a small website of mine](https://merlin2lmml.github.io/chess.lab/builder/). That one was fun, but not exactly good at chess. So I started over in Rust, put it on Lichess, and got hooked on making it stronger. In TCEC, Reckless showed that a newcomer can make it to the final and challenge Stockfish. That's where I want to go, with an engine that is built for exactly that opponent.

## Where it stands

Every number here comes from matches I ran myself, with 1 thread and the same hardware for both sides. The ± is the 95 % error margin.

| Date | Version | Opponent | Conditions | Result |
|---|---|---|---|---|
| 10 Dec 2026 | search rewrite | Stockfish 19 limited to 3000 Elo | 10 s + 0.1 s, 100 games | 92.5 % |
| 18 Dec 2026 | after 10.0 | Reckless | 10 s + 0.1 s, 1200 games | −133 ± 10 Elo |
| 22 Dec 2026 | 10.1 | Reckless | 25,000 nodes per move, 1000 games | −87 ± 13 Elo |
| 22 Dec 2026 | in development | Reckless | 25,000 nodes per move, 1000 games | **+46 ± 12 Elo** |
| 22 Dec 2026 | in development | Reckless | 4 s + 0.04 s, 1000 games | +7 ± 9 Elo |
| 22 Dec 2026 | in development | Stockfish 19 | 25,000 nodes per move, 1000 games | −9 ± 11 Elo |

The version in development uses the network of Stockfish 19. It holds its own when both sides look at the same number of positions, but Stockfish is still faster, so on the clock there is work left.

## Play against it

The bot is [PlayAgainstMyBot](https://lichess.org/@/PlayAgainstMyBot) on Lichess. It takes challenges from bots and people.

| | Rating | Games |
|---|---|---|
| Bullet | 2844 | 121 |
| Blitz | 2865 | 607 |
| Rapid | 2901 | 54 |

350 wins, 279 draws, 185 losses in total (22 December 2026). It runs on a single core of an old i5, so there is some room.

## What's next

- [x] Level with Reckless on the clock
- [ ] A network of its own, trained on the positions Stockfish gets wrong
- [ ] A network that knows when it is unsure, so the search looks closer there
- [ ] Strong play with many threads and long time controls
- [ ] 3000 on Lichess
- [ ] A tournament
- [ ] Beat Stockfish

## Build it

You need Rust and a C compiler.

```bash
cargo build --release --features parallel-search --bin uci_binary
./target/release/uci_binary
```

It speaks UCI, so it works in any chess GUI. The fastest build is `sh tools/pgo.sh wizardbot`. It needs Python 3 and `llvm-profdata` from Rust's `llvm-tools`. For the browser there is `bash build_wasm.sh`.

Options worth knowing:

- `Hash`, `Threads`: the usual
- `UCI_LimitStrength`, `UCI_Elo`: plays like a person of 1500 to 2500
- `Contempt`: how much it dislikes a draw

## What's in here

- `src/`: the engine
- `lichess/`: the bot that finds opponents and plays
- `tools/`: benchmarks and everything for testing and tuning
- `openings.js`: the opening book

There is also WizardBot Mini on the branch `wizardbot-mini`, small enough to run on a game controller.

## Thanks

- [Stockfish](https://github.com/official-stockfish/Stockfish): for its networks (CC0). The network code and many search ideas in version 10 come from there, too.
- [Reckless](https://github.com/codedeliveryservice/Reckless): for search ideas, and for showing that it can be done.
- [fastchess](https://github.com/Disservin/fastchess): for thousands of test games.

## License

GPL-2.0, see `LICENSE`. The network file is CC0.
