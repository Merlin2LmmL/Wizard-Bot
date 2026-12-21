use wizardbot_engine::search::{GO_TOKEN, QUIT, STOP_FLAG};
use wizardbot_engine::uci::{EngineState, handle_uci_line};
use std::io::{self, BufRead};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

fn main() {
    let mut engine = EngineState::new();
    let (tx, rx) = mpsc::channel::<String>();
    // Read stdin on its own thread so `stop` also reaches a search that is
    // still running on this one.
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if line.trim() == "stop" {
                STOP_FLAG.store(true, Ordering::SeqCst);
                GO_TOKEN.fetch_add(1, Ordering::SeqCst);
            } else if line.trim() == "ponderhit" {
                wizardbot_engine::search::ponderhit();
            } else {
                if line.trim() == "quit" {
                    QUIT.store(true, Ordering::SeqCst);
                }
                if tx.send(line).is_err() {
                    break;
                }
            }
        }
        QUIT.store(true, Ordering::SeqCst);
    });
    for line in rx {
        if line.trim() == "quit" {
            break;
        }
        handle_uci_line(&mut engine, &line, |s: &str| { println!("{}", s); });
    }
}
