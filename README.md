<div align="center">

# WizardBot

**A chess engine in Rust, built to beat Stockfish.**

<a href="https://lichess.org/@/PlayAgainstMyBot/tv"><img alt="Bot online" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fusers%2Fstatus%3Fids%3DPlayAgainstMyBot&query=%24%5B0%5D.online&label=bot%20online&color=brightgreen&logo=lichess&style=flat-square"></a>
<a href="https://lichess.org/@/PlayAgainstMyBot/perf/bullet"><img alt="Bullet rating" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FPlayAgainstMyBot&query=%24.perfs.bullet.rating&label=bullet&color=blue&logo=lichess&style=flat-square"></a>
<a href="https://lichess.org/@/PlayAgainstMyBot/perf/blitz"><img alt="Blitz rating" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FPlayAgainstMyBot&query=%24.perfs.blitz.rating&label=blitz&color=blue&logo=lichess&style=flat-square"></a>
<a href="https://lichess.org/@/PlayAgainstMyBot/perf/rapid"><img alt="Rapid rating" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FPlayAgainstMyBot&query=%24.perfs.rapid.rating&label=rapid&color=blue&logo=lichess&style=flat-square"></a>
<a href="https://lichess.org/@/PlayAgainstMyBot/all"><img alt="Games played" src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FPlayAgainstMyBot&query=%24.count.all&label=games&color=lightgrey&logo=lichess&style=flat-square"></a>
<br>
<a href="https://github.com/Merlin2LmmL/Wizard-Bot/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Merlin2LmmL/Wizard-Bot?style=flat-square"></a>
<a href="https://github.com/Merlin2LmmL/Wizard-Bot/commits"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Merlin2LmmL/Wizard-Bot?style=flat-square"></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/Merlin2LmmL/Wizard-Bot?style=flat-square"></a>

[Play against it](https://lichess.org/?user=PlayAgainstMyBot#friend) · [Watch it live](https://lichess.org/@/PlayAgainstMyBot/tv) · [Download](https://github.com/Merlin2LmmL/Wizard-Bot/releases/latest) · [Changelog](CHANGELOG.md)

</div>

WizardBot started in summer 2026 as a small JavaScript engine that looked four half-moves ahead, on [a website I made for building chess engines](https://merlin2lmml.github.io/chess.lab/builder/). It is now a Rust engine that looks at more than a million positions per second and plays on Lichess.

Most engines try to be good against everyone. This one has a single opponent in mind.

## Strength

| Version | Date | Elo | What was new |
|---|---|---:|---|
| 11.1 | 23 Dec 2026 | 3600 | 24 % faster, network trained for longer |
| 11.0 | 23 Dec 2026 | 3550 | first network of its own, new search |
| 10.1 | 22 Dec 2026 | **3650** | faster network, screened search changes |
| 10.0 | 17 Dec 2026 | 3500 | plays like a person on request |
| 9.5 | 13 Dec 2026 | 3450 | tuned by self-play, thinks on the opponent's time |
| 9.0 | 9 Dec 2026 | 3300 | new search |
| 8.0 | 15 Sep 2026 | 2450 | Lichess bot |
| 7.0 | 9 Sep 2026 | 2600 | rewritten in Rust, neural network |
| 2.0 | 1 Sep 2026 | 1400 | JavaScript, better search |
| 1.0 | 21 Jul 2026 | 1400 | first JavaScript engine |

```mermaid
xychart-beta
    x-axis ["1.0", "2.0", "7.0", "8.0", "9.0", "9.5", "10.0", "10.1", "11.0", "11.1"]
    y-axis "Elo" 1000 --> 4000
    line [1400, 1400, 2600, 2450, 3300, 3450, 3500, 3650, 3550, 3600]
```

Elo from matches against Stockfish 19 set to a fixed rating (`UCI_Elo`). Version 11 was measured against 10.1 instead, in 400 games at 5+0.05 each: 11.0 has 91 ±17 Elo less, 11.1 has 29 ±18 less.

**10.1 is still the strongest version.** It plays with a network made by the Stockfish project. Version 11 is the first one with a network trained here, and that one isn't as good yet.

## The plan

**Version 11** has a new search and a network of its own: own shape, own training code, trained on one graphics card. It saw 24 billion training positions, some of them more than once. Most were rated by Stockfish 19's network, the rest by WizardBot's search. It also says how sure it is, and the search looks closer where it isn't. [How it is trained](tools/net/README.md)

**Version 12** gets a network that has nothing to do with Stockfish any more. It starts with what the pieces are worth and learns from its own searches while it plays against itself. That training is running.

**Then it's time for tournaments**, and for the opponent it was made for.

## Run it

Get the binary from the [latest release](https://github.com/Merlin2LmmL/Wizard-Bot/releases/latest) and add it to any chess program that supports UCI, or build it yourself with Rust:

```bash
cargo build --release --features parallel-search,fixed-params --bin uci_binary
```

`sh tools/pgo.sh wizardbot` makes the fastest build for your machine, `bash build_wasm.sh` the one for the browser.

| Option | What it does |
|---|---|
| `Hash` | memory for positions already seen, in MB |
| `Threads` | number of CPU threads, 0 for all |
| `UCI_LimitStrength`, `UCI_Elo` | plays like a person of 1500 to 2500 |
| `Contempt` | how much it avoids a draw |
| `EvalFile` | another network to play with |

## Thanks to

[Stockfish](https://github.com/official-stockfish/Stockfish) for its networks (CC0), which version 10 plays with and the network of version 11 learned from, for the idea of inputs about attacks and pawn pairs, and for the network code and many search ideas in version 10, [Reckless](https://github.com/codedeliveryservice/Reckless) for more search ideas, and [fastchess](https://github.com/Disservin/fastchess) for running the test games.

## License

[GPL-2.0](LICENSE). The network file is CC0.
