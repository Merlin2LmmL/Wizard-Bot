#!/usr/bin/env python3
"""Watch WizardBot play Stockfish live in the browser. Standard library only.

    python3 self-play/watch.py                 # vs Stockfish limited to 3000
    python3 self-play/watch.py --elo 2500      # weaker opponent
    python3 self-play/watch.py --elo 0         # full-strength Stockfish
"""
import argparse
import json
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

state = {"fen": START, "moves": [], "last": "", "white": "", "black": "", "clock": [0, 0],
         "info": ["", ""], "result": "", "score": [0, 0, 0], "game": 0, "turn": 0, "thinking_since": 0}


class Engine:
    def __init__(self, path, options=()):
        self.p = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.read_until("uciok")
        for name, value in options:
            self.send(f"setoption name {name} value {value}")
        self.ready()

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read_until(self, prefix, on_line=None):
        lines = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            line = line.strip()
            lines.append(line)
            if on_line:
                on_line(line)
            if line.startswith(prefix):
                return lines

    def ready(self):
        self.send("isready")
        self.read_until("readyok")


class Referee(Engine):
    """A second Stockfish that keeps track of the position and legal moves."""

    def position(self, moves):
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send("d")
        lines = self.read_until("Checkers")
        fen = next(l for l in lines if l.startswith("Fen:"))[5:]
        in_check = lines[-1] != "Checkers:"
        self.send("go perft 1")
        out = self.read_until("Nodes searched")
        has_moves = not out[-1].endswith(": 0")
        return fen, in_check, has_moves


def result_of(fen, in_check, has_moves, seen):
    fields = fen.split()
    board, side, halfmove = fields[0], fields[1], int(fields[4])
    if not has_moves:
        if not in_check:
            return "1/2-1/2", "stalemate"
        return ("0-1" if side == "w" else "1-0"), "checkmate"
    if halfmove >= 100:
        return "1/2-1/2", "fifty-move rule"
    key = " ".join(fields[:4])
    seen[key] = seen.get(key, 0) + 1
    if seen[key] >= 3:
        return "1/2-1/2", "threefold repetition"
    pieces = [c.lower() for c in board if c.isalpha() and c.lower() != "k"]
    if not pieces or (len(pieces) == 1 and pieces[0] in "bn"):
        return "1/2-1/2", "insufficient material"
    return None


def describe(line, side):
    parts = line.split()
    if not line.startswith("info") or "score" not in parts or "depth" not in parts:
        return
    depth = parts[parts.index("depth") + 1]
    i = parts.index("score")
    kind, value = parts[i + 1], int(parts[i + 2])
    score = f"mate {value}" if kind == "mate" else f"{value / 100:+.2f}"
    state["info"][side] = f"depth {depth}, eval {score}"


def play(args):
    referee = Referee(args.stockfish)
    bot = Engine(args.engine, [("Hash", 64)])
    options = [("Threads", 1), ("Hash", 64)]
    if args.elo:
        options += [("UCI_LimitStrength", "true"), ("UCI_Elo", args.elo)]
    opponent = Engine(args.stockfish, options)
    sf_name = f"Stockfish ({args.elo})" if args.elo else "Stockfish (full)"

    game = 0
    while True:
        game += 1
        bot_white = game % 2 == 1
        players = [bot, opponent] if bot_white else [opponent, bot]
        names = ["WizardBot", sf_name] if bot_white else [sf_name, "WizardBot"]
        for p in players:
            p.send("ucinewgame")
            p.ready()
        clock = [args.time * 1000, args.time * 1000]
        inc = int(args.inc * 1000)
        moves, seen = [], {}
        state.update(game=game, white=names[0], black=names[1], fen=START, moves=[], last="",
                     result="", info=["", ""], clock=list(clock))
        while True:
            fen, in_check, has_moves = referee.position(moves)
            state.update(fen=fen, moves=list(moves), last=moves[-1] if moves else "")
            over = result_of(fen, in_check, has_moves, seen)
            if over:
                break
            side = len(moves) % 2
            engine = players[side]
            engine.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
            state.update(turn=side, thinking_since=time.time())
            began = time.time()
            engine.send(f"go wtime {int(clock[0])} btime {int(clock[1])} winc {inc} binc {inc}")
            best = engine.read_until("bestmove", lambda l: describe(l, side))[-1].split()[1]
            clock[side] -= (time.time() - began) * 1000
            state["thinking_since"] = 0
            if clock[side] < 0:
                over = ("0-1" if side == 0 else "1-0"), "time"
                break
            clock[side] += inc
            state["clock"] = list(clock)
            moves.append(best)
            # keep fast moves visible
            time.sleep(max(0, args.min_delay - (time.time() - began)))

        result, reason = over
        if result == "1/2-1/2":
            state["score"][1] += 1
        elif (result == "1-0") == bot_white:
            state["score"][0] += 1
        else:
            state["score"][2] += 1
        state.update(result=f"{result} ({reason})", thinking_since=0)
        print(f"game {game}: {names[0]} - {names[1]}  {result} ({reason})", flush=True)
        time.sleep(8)


PAGE = """<!DOCTYPE html>
<meta charset="utf-8"><title>WizardBot live</title>
<style>
  body { background:#1e1e1e; color:#ddd; font-family:sans-serif; display:flex; justify-content:center; gap:24px; padding:20px; }
  #board { display:grid; grid-template-columns:repeat(8,1fr); grid-template-rows:repeat(8,1fr); width:min(80vmin,640px); height:min(80vmin,640px); }
  .sq { display:flex; align-items:center; justify-content:center; font-size:min(7.5vmin,60px); line-height:1; }
  .light { background:#e9d8b4; } .dark { background:#a9825a; }
  .hl { box-shadow: inset 0 0 0 100px rgba(255,230,40,.45); }
  .w { color:#fff; text-shadow:0 0 2px #000,0 0 2px #000; } .b { color:#111; }
  .player { margin:8px 0; padding:8px 12px; background:#2c2c2c; border-radius:6px; width:min(80vmin,640px); box-sizing:border-box; display:flex; justify-content:space-between; }
  .active { outline:2px solid #e8c43a; }
  aside { width:240px; } #moves { max-height:60vmin; overflow:auto; font-family:monospace; }
</style>
<main>
  <div class="player" id="top"></div><div id="board"></div><div class="player" id="bottom"></div>
</main>
<aside><h3 id="title"></h3><p id="score"></p><p id="result"></p><div id="moves"></div></aside>
<script>
// U+FE0E keeps the pawn from being drawn as an emoji
const GLYPH = {k:'♚', q:'♛', r:'♜', b:'♝', n:'♞', p:'♟' + String.fromCharCode(0xFE0E)};
const fmt = ms => { const s = Math.max(0, ms / 1000); return Math.floor(s / 60) + ':' + (s % 60).toFixed(1).padStart(4, '0'); };
async function tick() {
  const s = await (await fetch('state')).json();
  const flip = s.white !== 'WizardBot';
  const cells = [];
  s.fen.split(' ')[0].split('/').forEach((row, r) => {
    let f = 0;
    for (const c of row) {
      if (c >= '1' && c <= '8') for (let i = 0; i < +c; i++) cells.push({r, f: f++, p: ''});
      else cells.push({r, f: f++, p: c});
    }
  });
  if (flip) cells.reverse();
  const marked = [s.last.slice(0, 2), s.last.slice(2, 4)];
  document.getElementById('board').innerHTML = cells.map(c => {
    const name = 'abcdefgh'[c.f] + (8 - c.r);
    const piece = c.p ? '<span class="' + (c.p === c.p.toUpperCase() ? 'w' : 'b') + '">' + GLYPH[c.p.toLowerCase()] + '</span>' : '';
    return '<div class="sq ' + ((c.r + c.f) % 2 ? 'dark' : 'light') + (marked.includes(name) ? ' hl' : '') + '">' + piece + '</div>';
  }).join('');
  const top = flip ? 0 : 1;
  for (const [id, side] of [['top', top], ['bottom', 1 - top]]) {
    let left = s.clock[side];
    if (s.thinking_since && s.turn === side) left -= (s.now - s.thinking_since) * 1000;
    const el = document.getElementById(id);
    el.innerHTML = '<b>' + (side ? s.black : s.white) + '</b><span>' + s.info[side] + '</span><span>' + fmt(left) + '</span>';
    el.classList.toggle('active', !s.result && s.turn === side);
  }
  document.getElementById('title').textContent = 'Game ' + s.game;
  document.getElementById('score').textContent = 'WizardBot  W ' + s.score[0] + '  D ' + s.score[1] + '  L ' + s.score[2];
  document.getElementById('result').textContent = s.result;
  let text = '';
  for (let i = 0; i < s.moves.length; i += 2) text += (i / 2 + 1) + '. ' + s.moves[i] + ' ' + (s.moves[i + 1] || '') + '<br>';
  const box = document.getElementById('moves');
  box.innerHTML = text;
  box.scrollTop = box.scrollHeight;
}
setInterval(tick, 300);
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/state":
            body, kind = json.dumps(dict(state, now=time.time())), "application/json"
        else:
            body, kind = PAGE, "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=ROOT / "target/release/uci_binary")
    ap.add_argument("--stockfish", default=ROOT / "Stockfish/stockfish")
    ap.add_argument("--elo", type=int, default=3000, help="Stockfish strength limit, 0 for full strength")
    ap.add_argument("--time", type=float, default=60, help="seconds per side")
    ap.add_argument("--inc", type=float, default=0.6, help="increment in seconds")
    ap.add_argument("--min-delay", type=float, default=0.5, help="shortest time a move stays on screen")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    for path in (args.engine, args.stockfish):
        if not Path(path).exists():
            ap.error(f"{path} not found")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}/"
    print(f"watch at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        play(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
