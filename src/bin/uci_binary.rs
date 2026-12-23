use std::io::{self, BufRead};
use std::sync::atomic::Ordering::SeqCst;
use std::sync::mpsc;
use wizardbot_engine::uci::{handle_uci_line, EngineState};

fn main() {
    let mut engine = EngineState::new();
    let print = |s: &str| println!("{s}");
    // `bench [depth]` as arguments: only that
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments.first().is_some_and(|a| a == "bench") {
        handle_uci_line(&mut engine, &arguments.join(" "), print);
        return;
    }

    let signals = engine.signals.clone();
    let (tx, rx) = mpsc::channel::<String>();
    // Read stdin on its own thread so `stop` also reaches a search that is
    // still running on this one.
    std::thread::spawn(move || {
        let mut searches = 0;
        for line in io::stdin().lock().split(b'\n') {
            let Ok(line) = line else { break };
            let line = String::from_utf8_lossy(&line).into_owned();
            match line.split_whitespace().next() {
                Some("stop") => signals.stop.store(searches, SeqCst),
                Some("ponderhit") => signals.ponderhit.store(searches, SeqCst),
                Some("isready") if signals.ended.load(SeqCst) < searches => {
                    println!("readyok");
                    continue;
                }
                Some("quit") => {
                    signals.stop.store(searches, SeqCst);
                    break;
                }
                Some("go" | "bench") => searches += 1,
                _ => {}
            }
            if tx.send(line).is_err() {
                break;
            }
        }
        signals.quit.store(true, SeqCst);
    });
    for line in rx {
        handle_uci_line(&mut engine, &line, print);
    }
}
