# Changelog

## 11.1 (23 December 2026)
- About 60 Elo stronger than 11.0, still about 30 Elo behind 10.1
- 24 % more positions per second: helper lists are no longer cleared for every evaluation, and the first layer leaves out inputs that are zero
- Network trained on 24 instead of 3 billion positions
- Search: less reduction where the hash table promises more, less hope for late quiet moves

## 11.0 (23 December 2026)
- First network of its own, trained with the code in `tools/net`. About 90 Elo weaker than 10.1, which plays with a network from Stockfish
- The network says how sure it is, and the search prunes less where it isn't
- New search, written as one system instead of piece by piece
- New network code: only what changed is calculated again
- New time management: looks at how settled the search is, and time spent pondering counts
- `EvalFile` loads another network, `Move Overhead` keeps time for slow connections, `OwnBook` turns the opening book on (off by default)
- One thread by default, set `Threads` for more

## 10.1 (22 December 2026)
- Two rounds of search changes picked by large screening matches
- 14 % faster network, hash entries fetched ahead
- Searches deeper than 32 plies, threads remember what they learned between moves
- Opening book: fixed keys, weak lines removed
- Lichess bot plays endings with up to seven pieces from the tablebase

## 10.0 (17 December 2026)
- Plays like a person of 1500 to 2500 on request (`UCI_LimitStrength`, `UCI_Elo`)
- Clock: plans for longer games without increment, watches the opponent's time
- Opening book varies from game to game and skips losing lines
- First release of WizardBot Mini for a game controller

## 9.5 (13 December 2026)
- Search constants tuned by self-play
- Thinks on the opponent's time
- Quiet moves know about threats, evaluation scaled by material

## 9.0 (9 December 2026)
- Search rewritten from the ground up
- The network is updated only when it is needed, AVX2 code
- Several threads share one hash table

## 8.0 (15 September 2026)
- Lichess bot
- Fixed mate scores and threads that played placeholder moves

## 7.0 (9 September 2026)
- First public version in Rust, native and in the browser

## 2.0 (1 September 2026)
- JavaScript: better move ordering, follows captures to the end, null moves

## 1.0 (21 July 2026)
- First engine, in JavaScript, looks four half-moves ahead
