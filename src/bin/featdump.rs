// Reads FENs (one per line) and writes their training records to stdout.
use std::io::{BufRead, Write};
use wizardbot_engine::position::Position;

fn main() {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        if let Ok(pos) = Position::from_fen(line.trim()) {
            out.write_all(&wizardbot_engine::datagen::record(&pos, 0, 0, 0)).unwrap();
        }
    }
}
