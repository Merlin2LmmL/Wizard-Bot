# Training the network

The network has one input for every kind of piece on every square, and inputs about pairs of pieces: which piece attacks which, and which pawns stand close to each other. Each side's inputs add up to 1024 numbers. Three small layers, picked by the number of pieces, turn them into the value of the position, the chance of a draw, and how far off the value probably is.

## Data

A training file is a row of 32 byte records: the position, a score, the static evaluation and the result of the game (see `src/datagen.rs`).

- `cargo run --release --bin datagen` plays games of the engine against itself.
- `cargo run --release --bin label` takes positions from such files and rates them with a search, or collects the positions inside the search tree.

The network of version 11.0 learned from three billion positions rated by the network of Stockfish 19 (CC0), and then from another 150 million, a quarter of them from WizardBot's own search trees. For version 11.1 it went on with three more rounds of seven billion.

## Training

It needs PyTorch and a graphics card.

```bash
python train.py --data "data/*.bin" --out net.pt --states 1 --zones 1 --extras voll paare --width 1024 --exact --fast --positions 3000
python export.py net.pt net.wiz data/some.bin
python pack.py net.wiz small.wiz
```

`export.py` writes whole numbers as the engine uses them and checks them against the original, `pack.py` halves the file. `--fast` uses own routines for AMD cards (`fast.hip`, needs ROCm) and trains about seven times as fast; without it everything runs in PyTorch.

Try a network with `setoption name EvalFile value small.wiz`. To build it in, replace `wizard-11.wiz`.
