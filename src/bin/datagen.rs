// usage: datagen <games> <depth> <seed> <output file>
use std::io::BufWriter;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let games: usize = args[1].parse().unwrap();
    let depth: i32 = args[2].parse().unwrap();
    let seed: u64 = args[3].parse().unwrap();
    wizardbot_engine::search::THREADS.store(1, std::sync::atomic::Ordering::Relaxed);
    wizardbot_engine::search::HASH_MB.store(32, std::sync::atomic::Ordering::Relaxed);
    let file = std::fs::File::create(&args[4]).unwrap();
    let mut out = BufWriter::new(file);
    let n = wizardbot_engine::datagen::generate(games, depth, seed, &mut out);
    eprintln!("{n} positions");
}
