#!/usr/bin/env python3
"""
Play WizardBot on Lichess: challenges other online bots and accepts incoming
challenges, with all settings in matchmaker.json.

    export LICHESS_TOKEN=...
    python3 matchmaker.py              # run until Ctrl+C (twice to force quit)
    python3 matchmaker.py --games 10   # play 10 games, then stop
    python3 matchmaker.py --dry-run    # show who would be challenged, send nothing
    python3 matchmaker.py --results    # show the results so far

Press p while it runs to pause or resume queueing. Running games are played to
the end either way.

`touch stop` in this folder also stops it after the running games.

Rating ranges are either "relative" (min/max added to our rating in that speed)
or "absolute".

Files written next to this script:
    matchmaker_state.json   which bots declined or ignored us, rate limit pauses
    results.jsonl           one line per finished game
    logs/<game id>.log      moves and evals of each game
    live/<game id>.json     current position of each game, shown by watch.py
"""
import argparse
import atexit
import fcntl
import json
import logging
import os
import random
import re
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
STATE_FILE = HERE / "matchmaker_state.json"
RESULTS_FILE = HERE / "results.jsonl"
STOP_FILE = HERE / "stop"
LIVE_DIR = HERE / "live"  # one file per game, read by watch.py
BASE = "https://lichess.org"
HOUR = 3600
# An unaccepted challenge expires on Lichess after 20 seconds.
CHALLENGE_TIMEOUT = 25

log = logging.getLogger("matchmaker")


def speed_of(limit, increment):
    estimate = limit + 40 * increment
    if estimate < 30:
        return "ultraBullet"
    if estimate < 180:
        return "bullet"
    if estimate < 480:
        return "blitz"
    if estimate < 1500:
        return "rapid"
    return "classical"


def parse_tc(text):
    minutes, increment = text.split("+")
    return int(float(minutes) * 60), int(increment)


def in_range(rule, rating, mine):
    if rule["mode"] == "relative":
        return mine + rule["min"] <= rating <= mine + rule["max"]
    return rule["min"] <= rating <= rule["max"]


def duration(seconds):
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / HOUR:.1f} h"


class State:
    """Everything that has to survive a restart."""

    def __init__(self, path=STATE_FILE):
        self.path = path
        self.lock = threading.RLock()
        self.data = {"bots": {}, "challenges": [], "bot_games": [], "pause_until": 0,
                     "strikes": 0, "last_429": 0}
        if path.exists():
            self.data.update(json.loads(path.read_text()))

    def save(self):
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)

    def bot(self, name):
        return self.data["bots"].setdefault(name.lower(), {
            "until": 0, "reason": "", "time_controls": {}, "ignored": 0, "declined": 0, "played": 0})

    def blocked(self, name, tc=None):
        with self.lock:
            entry = self.data["bots"].get(name.lower())
            if not entry:
                return False
            now = time.time()
            return entry["until"] > now or entry["time_controls"].get(tc, {}).get("until", 0) > now

    def block(self, name, hours, reason, tc=None):
        with self.lock:
            entry = self.bot(name)
            until = time.time() + hours * HOUR
            if tc:
                entry["time_controls"][tc] = {"until": until, "reason": reason}
            elif until > entry["until"]:
                entry["until"], entry["reason"] = until, reason
            self.save()

    def count_recent(self, key, seconds):
        with self.lock:
            now = time.time()
            self.data[key] = [t for t in self.data[key] if now - t < 24 * HOUR]
            return sum(1 for t in self.data[key] if now - t < seconds)

    def stamp(self, key):
        with self.lock:
            self.data[key].append(time.time())
            self.save()


class Lichess:
    """All requests go through here, one at a time, and a 429 silences us."""

    def __init__(self, token, config, state):
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"
        self.waits = [m * 60 for m in config["rate_limit_waits_minutes"]]
        self.reset_after = config["rate_limit_reset_hours"] * HOUR
        self.state = state
        self.lock = threading.Lock()
        self.last_request = 0
        # Lichess asks for a full minute of silence after any 429.
        self.quiet_until = 0

    def paused_for(self):
        return max(0, self.state.data["pause_until"] - time.time())

    def rate_limited(self, response):
        """Register a 429: stop matchmaking for longer each time it happens."""
        with self.state.lock:
            data, now = self.state.data, time.time()
            self.quiet_until = now + 70
            if now < data["pause_until"]:
                return
            if now - data["last_429"] > self.reset_after:
                data["strikes"] = 0
            wait = self.waits[min(data["strikes"], len(self.waits) - 1)]
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
            data["strikes"] += 1
            data["last_429"] = now
            data["pause_until"] = now + wait
            self.state.save()
        log.warning("Rate limited by Lichess (strike %d): no new challenges for %s",
                    data["strikes"], duration(wait))

    def wait_quiet(self):
        while time.time() < self.quiet_until:
            time.sleep(1)

    def request(self, method, path, urgent=False, **kwargs):
        """Returns the response, or None on a network error. `urgent` is for
        moves, which can't queue behind other requests."""
        self.wait_quiet()
        kwargs.setdefault("timeout", 15)
        try:
            if urgent:
                response = self.session.request(method, BASE + path, **kwargs)
            else:
                with self.lock:
                    time.sleep(max(0, self.last_request + 1.5 - time.time()))
                    try:
                        response = self.session.request(method, BASE + path, **kwargs)
                    finally:
                        self.last_request = time.time()
        except requests.RequestException as error:
            log.warning("%s %s failed: %s", method, path, error)
            return None
        if response.status_code == 429 and ratelimit_of(response).get("key") != "bot.vsBot.day":
            self.rate_limited(response)
        return response

    def stream(self, path):
        self.wait_quiet()
        with self.session.get(BASE + path, stream=True, timeout=(15, 60)) as response:
            if response.status_code == 429:
                self.rate_limited(response)
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                yield json.loads(line) if line else None


def ratelimit_of(response):
    try:
        return response.json().get("ratelimit") or {}
    except ValueError:
        return {}


def position_after(fen, moves):
    """The FEN after playing `moves`, good enough for the tablebase: castling
    rights are left out, since it has no positions with them."""
    if fen == "startpos":
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    fields = fen.split()
    board = {}
    for rank, row in zip("87654321", fields[0].split("/")):
        file = 0
        for c in row:
            if c.isdigit():
                file += int(c)
            else:
                board["abcdefgh"[file] + rank] = c
                file += 1
    white = fields[1] == "w"
    ep = fields[3] if len(fields) > 3 else "-"
    clock = int(fields[4]) if len(fields) > 4 else 0
    for move in moves:
        start, end = move[:2], move[2:4]
        piece = board.pop(start)
        clock = 0 if piece in "Pp" or end in board else clock + 1
        if piece in "Pp" and end == ep:
            board.pop(end[0] + start[1])
        if piece in "Kk" and start[0] == "e" and end[0] in "gc":
            rook, to = ("h", "f") if end[0] == "g" else ("a", "d")
            board[to + start[1]] = board.pop(rook + start[1])
        board[end] = (move[4].upper() if piece == "P" else move[4]) if len(move) > 4 else piece
        ep = "-"
        if piece in "Pp" and abs(int(start[1]) - int(end[1])) == 2:
            enemy = "p" if piece == "P" else "P"
            if any(board.get(chr(ord(end[0]) + d) + end[1]) == enemy for d in (-1, 1)):
                ep = start[0] + "36"[piece == "p"]
        white = not white
    rows = []
    for rank in "87654321":
        row = "".join(board.get(f + rank, "1") for f in "abcdefgh")
        rows.append(re.sub("1+", lambda m: str(len(m.group())), row))
    return f"{'/'.join(rows)} {'w' if white else 'b'} - {ep} {clock} 1", len(board)


class Tablebase:
    """Perfect play with seven pieces or fewer, looked up at Lichess."""
    URL = "https://tablebase.lichess.ovh/standard"

    def __init__(self):
        self.failures = 0

    def moves(self, fen, moves, time_left):
        """The result with best play and the moves that keep it, best first."""
        if self.failures >= 3 or time_left < 5000:
            return None, []
        position, pieces = position_after(fen, moves)
        if pieces > 7:
            return None, []
        try:
            response = requests.get(self.URL, params={"fen": position}, timeout=1.5)
            response.raise_for_status()
            found = response.json()
            best = [m["uci"] for m in found["moves"] if m["category"] == found["moves"][0]["category"]]
            return found["category"], best
        except (requests.RequestException, ValueError, KeyError, IndexError) as error:
            self.failures += 1
            log.warning("Tablebase: %s", error)
            return None, []


class Engine:
    def __init__(self, path, cores):
        self.pondering = False
        # own session, so Ctrl+C doesn't kill it in the middle of a game
        self.process = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                        start_new_session=True)
        # the engine starts one search thread per core it is allowed to use
        os.sched_setaffinity(self.process.pid, cores)
        self.send("uci")
        self.read_until("uciok")
        self.send("ucinewgame")
        self.send("isready")
        self.read_until("readyok")

    def send(self, line):
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def read_until(self, prefix):
        info = ""
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("engine exited")
            if line.startswith("info depth"):
                info = line.strip()
            if line.startswith(prefix):
                return line.strip(), info

    def set_position(self, fen, moves):
        position = "position startpos" if fen == "startpos" else f"position fen {fen}"
        self.send(position + (" moves " + " ".join(moves) if moves else ""))

    def best_move(self, fen, moves, wtime, btime, winc, binc):
        if self.pondering and moves == self.ponder_moves:
            # the opponent played the guessed move: keep the search running
            self.pondering = False
            time.sleep(max(0, self.ponder_started + 0.2 - time.time()))
            self.send("ponderhit")
        else:
            self.stop_ponder()
            self.set_position(fen, moves)
            self.send(f"go wtime {wtime} btime {btime} winc {winc} binc {binc}")
        best, info = self.read_until("bestmove")
        move = best.split()[1]
        pv = info.split(" pv ")[1].split() if " pv " in info else []
        reply = pv[1] if len(pv) > 1 and pv[0] == move else None
        return move, info.split(" pv ")[0], reply

    def start_ponder(self, fen, moves, wtime, btime, winc, binc):
        """Think about the expected reply while the opponent is on move. The
        transposition table keeps what it finds for our next search."""
        self.set_position(fen, moves)
        self.send(f"go ponder wtime {wtime} btime {btime} winc {winc} binc {binc}")
        self.ponder_moves = moves
        self.pondering = True
        self.ponder_started = time.time()

    def stop_ponder(self):
        if not self.pondering:
            return
        self.pondering = False
        # a stop that arrives before the search has really started is lost
        time.sleep(max(0, self.ponder_started + 0.2 - time.time()))
        self.send("stop")
        self.read_until("bestmove")

    def close(self):
        self.process.kill()


class Game(threading.Thread):
    def __init__(self, bot, game_id, slot):
        super().__init__(daemon=True)
        self.bot = bot
        self.slot = slot
        self.id = game_id
        self.info = None
        self.moves_played = -1
        self.finished = False
        self.live = {}
        self.evals = {}  # ply -> the engine's score from our side
        self.tablebase = Tablebase()
        self.log = logging.getLogger(f"game.{game_id}")
        self.log.propagate = False
        self.log.setLevel(logging.INFO)
        (HERE / "logs").mkdir(exist_ok=True)
        handler = logging.FileHandler(HERE / "logs" / f"{game_id}.log")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(handler)

    def run(self):
        engine = None
        try:
            engine = Engine(self.bot.engine_path, self.bot.cores_for(self.slot))
            for attempt in range(10):
                try:
                    for event in self.bot.api.stream(f"/api/bot/game/stream/{self.id}"):
                        if event:
                            self.handle(engine, event)
                        if self.finished:
                            return
                except requests.HTTPError as error:
                    if error.response.status_code == 404:
                        return
                    log.warning("Game %s stream: %s", self.id, error)
                except requests.RequestException as error:
                    log.warning("Game %s stream dropped: %s", self.id, error)
                # force a move check after reconnecting
                self.moves_played = -1
                time.sleep(min(5 * (attempt + 1), 30))
        except Exception:
            log.exception("Game %s crashed", self.id)
        finally:
            if engine:
                engine.close()
            self.bot.game_over(self.id)

    def handle(self, engine, event):
        kind = event.get("type")
        if kind == "gameFull":
            white, black = event["white"], event["black"]
            color = "white" if white.get("id") == self.bot.my_id else "black"
            me, them = (white, black) if color == "white" else (black, white)
            clock = event.get("clock") or {}
            if self.info is None and them.get("title") == "BOT" and not event["state"].get("moves"):
                self.bot.state.stamp("bot_games")
            self.info = {
                "id": self.id, "color": color, "rated": event.get("rated", False),
                "speed": event.get("speed", ""), "fen": event.get("initialFen", "startpos"),
                "opponent": them.get("name", "?"), "opponent_rating": them.get("rating"),
                "opponent_is_bot": them.get("title") == "BOT", "my_rating": me.get("rating"),
                "time_control": f"{clock.get('initial', 0) / 60000:g}+{clock.get('increment', 0) // 1000}",
            }
            if me.get("rating") and self.info["rated"]:
                self.bot.ratings[self.info["speed"]] = me["rating"]
            log.info("Game started: %s vs %s (%s) %s  %s/%s", color, self.info["opponent"],
                     self.info["opponent_rating"], self.info["time_control"], BASE, self.id)
            self.handle_state(engine, event["state"])
        elif kind == "gameState":
            self.handle_state(engine, event)
        elif kind == "opponentGone" and event.get("claimWinInSeconds") == 0:
            self.bot.api.request("POST", f"/api/bot/game/{self.id}/claim-victory")

    def publish(self):
        LIVE_DIR.mkdir(exist_ok=True)
        data = {k: v for k, v in self.info.items() if k != "fen"}
        data.update(self.live, start=self.info["fen"], evals=self.evals)
        tmp = LIVE_DIR / f"{self.id}.tmp"
        tmp.write_text(json.dumps(data))
        tmp.replace(LIVE_DIR / f"{self.id}.json")

    def handle_state(self, engine, state):
        moves = state.get("moves", "").split()
        over = state["status"] not in ("created", "started")
        self.live = {"moves": moves, "wtime": state["wtime"], "btime": state["btime"], "updated": time.time(),
                     "status": state["status"] if over else "", "winner": state.get("winner")}
        self.publish()
        if over:
            self.finished = True
            self.record(state["status"], state.get("winner"))
            return
        fen = self.info["fen"]
        white_starts = fen == "startpos" or fen.split()[1] == "w"
        white_to_move = (len(moves) % 2 == 0) == white_starts
        if white_to_move != (self.info["color"] == "white") or len(moves) == self.moves_played:
            return
        self.moves_played = len(moves)
        # Keep some time back for the trip to Lichess and back.
        overhead = self.bot.config["engine"]["move_overhead_ms"]
        wtime, btime = (max(100, state[k] - overhead) for k in ("wtime", "btime"))
        started = time.time()
        result, best = self.tablebase.moves(fen, moves, wtime if white_to_move else btime)
        if result == "win":
            engine.stop_ponder()
            move, info, reply = best[0], "tablebase win", None
        else:
            move, info, reply = engine.best_move(fen, moves, wtime, btime, state["winc"], state["binc"])
            if result == "draw" and move not in best:
                self.log.info("%s would lose, the tablebase draws with %s", move, best[0])
                move, reply = best[0], None
        spent = int((time.time() - started) * 1000)
        self.log.info("%3d. %-5s %s", len(moves) // 2 + 1, move, info)
        score = re.search(r"depth (\d+) .*?score (cp|mate) (-?\d+)", info)
        if score:
            depth, kind, value = score.groups()
            self.evals[len(moves)] = {"depth": int(depth), kind: int(value)}
            self.publish()
        for _ in range(3):
            response = self.bot.api.request("POST", f"/api/bot/game/{self.id}/move/{move}", urgent=True)
            if response is not None and response.status_code != 429:
                if not response.ok:
                    log.warning("Move %s in %s rejected: %s", move, self.id, response.text[:200])
                elif reply and self.bot.config.get("ponder", True):
                    # our clock as it stands once the move is in
                    if self.info["color"] == "white":
                        wtime += state["winc"] - spent
                    else:
                        btime += state["binc"] - spent
                    engine.start_ponder(fen, moves + [move, reply], max(100, wtime), max(100, btime),
                                        state["winc"], state["binc"])
                return
            time.sleep(1)

    def record(self, status, winner):
        if not self.info or status in ("aborted", "noStart"):
            log.info("Game %s aborted", self.id)
            return
        if winner is None:
            result = "draw"
        else:
            result = "win" if winner == self.info["color"] else "loss"
        row = {k: v for k, v in self.info.items() if k != "fen"}
        row.update(result=result, status=status, ended=time.strftime("%Y-%m-%d %H:%M"))
        self.log.info("Game over: %s (%s)", result, status)
        with self.bot.results_lock:
            if any(r["id"] == self.id for r in load_results()):
                return
            with RESULTS_FILE.open("a") as f:
                f.write(json.dumps(row) + "\n")
            rows = load_results()
        log.info("%s vs %s (%s) %s by %s  %s/%s", result.upper(), row["opponent"],
                 row["opponent_rating"], row["time_control"], status, BASE, self.id)
        self.bot.finished_this_run += 1
        if self.bot.finished_this_run % self.bot.config["results_every"] == 0:
            log.info(summary(rows[-self.bot.finished_this_run:]))


def load_results():
    if not RESULTS_FILE.exists():
        return []
    return [json.loads(line) for line in RESULTS_FILE.read_text().splitlines() if line]


def summary(rows):
    if not rows:
        return "No finished games yet."
    lines = ["", f"=== Results of {len(rows)} games ==="]
    for r in rows[-30:]:
        lines.append(f"{r['ended']}  {r['result']:4}  {r['time_control']:5} {r['color']:5} "
                     f"vs {r['opponent']} ({r['opponent_rating']})  {r['status']}")

    def line(label, games):
        wins = sum(g["result"] == "win" for g in games)
        losses = sum(g["result"] == "loss" for g in games)
        draws = len(games) - wins - losses
        text = f"{label:8} +{wins} ={draws} -{losses}  score {100 * (wins + draws / 2) / len(games):.0f}%"
        rated = [g["opponent_rating"] for g in games if g["opponent_rating"]]
        if rated:
            performance = sum(rated) / len(rated) + 400 * (wins - losses) / len(games)
            text += f"  avg opponent {sum(rated) / len(rated):.0f}  performance ~{performance:.0f}"
        return text

    lines.append(line("total", rows))
    for speed in sorted({r["speed"] for r in rows}):
        games = [r for r in rows if r["speed"] == speed]
        latest = games[-1]["my_rating"]
        lines.append(line(speed, games) + f"  (our rating going into the last one: {latest})")
    return "\n".join(lines)


class Bot:
    def __init__(self, config, token):
        self.config = config
        self.engine_path = (HERE / config["engine"]["path"]).resolve()
        self.state = State()
        self.api = Lichess(token, config, self.state)
        self.games = {}
        self.waiting = {}  # challenges from humans we take once the board is free
        self.accepted = 0  # when we last accepted a challenge
        self.lock = threading.RLock()
        self.results_lock = threading.Lock()
        self.pending = None  # the one outgoing challenge awaiting an answer
        self.my_id = ""
        self.ratings = {}
        self.online = []
        self.online_fetched = 0
        self.next_challenge = 0
        self.finished_this_run = 0
        self.stopping = threading.Event()
        self.paused = threading.Event()
        self.last_note = ""

    def cores_for(self, slot):
        """Split the CPU between the games so they don't slow each other down."""
        cores = sorted(os.sched_getaffinity(0))
        share = max(1, len(cores) // self.config["max_games"])
        start = slot * share % len(cores)
        return cores[start:start + share]

    def note(self, message):
        """Log why we're idle, but only when the reason changes."""
        if message != self.last_note:
            log.info(message)
            self.last_note = message

    def login(self):
        response = self.api.request("GET", "/api/account")
        if response is None or not response.ok:
            code = response.status_code if response is not None else "no connection"
            raise SystemExit(f"Could not log in ({code}). Check LICHESS_TOKEN, or wait if rate limited.")
        account = response.json()
        if account.get("title") != "BOT":
            raise SystemExit("This account is not a BOT account.")
        self.my_id = account["id"]
        self.ratings = {speed: p["rating"] for speed, p in account.get("perfs", {}).items() if "rating" in p}
        shown = ", ".join(f"{s} {self.ratings[s]}" for s in ("bullet", "blitz", "rapid") if s in self.ratings)
        log.info("Logged in as %s (%s)", account["username"], shown)

    # --- incoming events -------------------------------------------------

    def listen(self):
        delay = 10
        while True:
            try:
                for event in self.api.stream("/api/stream/event"):
                    delay = 10
                    if event:
                        self.handle_event(event)
            except (requests.RequestException, ValueError) as error:
                log.warning("Event stream: %s", error)
            except Exception:
                log.exception("Error while handling an event")
            time.sleep(delay)
            delay = min(delay * 2, 300)

    def handle_event(self, event):
        kind = event.get("type")
        if kind == "challenge":
            challenge = event["challenge"]
            if (challenge.get("challenger") or {}).get("id") != self.my_id:
                self.answer(challenge)
        elif kind == "gameStart":
            self.start_game(event["game"])
        elif kind in ("challengeDeclined", "challengeCanceled"):
            challenge = event["challenge"]
            with self.lock:
                if self.waiting.pop(challenge.get("id"), None):
                    name = (challenge.get("challenger") or {}).get("name", "?")
                    log.info("%s stopped waiting", name)
                if not self.pending or challenge.get("id") != self.pending["id"]:
                    return
                pending, self.pending = self.pending, None
            if kind == "challengeDeclined":
                self.declined(pending, (challenge.get("declineReasonKey") or "generic").lower())

    def start_game(self, game):
        game_id = game.get("gameId") or game["id"]
        opponent = ((game.get("opponent") or {}).get("id") or "").lower()
        with self.lock:
            if self.pending and (game_id == self.pending["id"] or opponent == self.pending["user"]):
                self.pending = None
            if game_id in self.games:
                return
            self.accepted = 0
            used = {g.slot for g in self.games.values()}
            slot = next(i for i in range(len(used) + 1) if i not in used)
            thread = self.games[game_id] = Game(self, game_id, slot)
        if opponent and not opponent.startswith("ai"):
            with self.state.lock:
                entry = self.state.bot(opponent)
                entry.update(played=entry["played"] + 1, ignored=0, declined=0)
            self.state.block(opponent, self.config["cooldown_hours"]["after_game"], "just played")
        thread.start()

    def game_over(self, game_id):
        with self.lock:
            self.games.pop(game_id, None)

    def games_left(self):
        """How many more games may be started, counting running and pending ones."""
        if not self.config["games"]:
            return float("inf")
        with self.lock:
            return self.config["games"] - self.finished_this_run - len(self.games) - bool(self.pending)

    def decline_reason(self, challenge):
        """None if we want this game, otherwise the reason to give."""
        rules = self.config["accept"]
        challenger = challenge.get("challenger") or {}
        is_bot = challenger.get("title") == "BOT"
        control = challenge.get("timeControl") or {}
        if self.stopping.is_set() or self.paused.is_set() or not rules["enabled"] or self.games_left() <= 0:
            return "later"
        if challenge.get("variant", {}).get("key") != "standard":
            return "standard"
        if not rules["bots" if is_bot else "humans"]:
            return "generic"
        if challenger.get("id") in [n.lower() for n in self.config["matchmaking"]["blocklist"]]:
            return "generic"
        if not rules["rated" if challenge.get("rated") else "casual"]:
            return "casual" if challenge.get("rated") else "rated"
        if control.get("type") != "clock":
            return "timeControl"
        limit, increment = control["limit"], control["increment"]
        if limit < rules["min_initial_secs"]:
            return "tooFast"
        if limit > rules["max_initial_secs"]:
            return "tooSlow"
        speed = speed_of(limit, increment)
        if increment > rules["max_increment_secs"] or speed not in rules["speeds"]:
            return "timeControl"
        rating = challenger.get("rating")
        if rating and not in_range(rules["rating"], rating, self.ratings.get(speed, 1500)):
            return "generic"
        if is_bot and self.state.count_recent("bot_games", 24 * HOUR) >= self.config["limits"]["bot_games_per_day"]:
            return "later"
        with self.lock:
            # an accepted game takes a moment to start and needs its board already
            starting = time.time() - self.accepted < 15
            if len(self.games) + bool(self.pending) + starting >= self.config["max_games"]:
                return "busy"
        return None

    def answer(self, challenge):
        name = (challenge.get("challenger") or {}).get("name", "?")
        reason = self.decline_reason(challenge)
        human = (challenge.get("challenger") or {}).get("title") != "BOT"
        if reason is None:
            self.accept(challenge)
        elif reason == "busy" and human:
            log.info("%s has to wait for a free board", name)
            with self.lock:
                self.waiting[challenge["id"]] = challenge
        else:
            if reason == "busy":
                reason = "later"
            log.info("Declining challenge from %s (%s)", name, reason)
            # not worth a request while we're backing off; it expires by itself
            if not self.api.paused_for():
                self.api.request("POST", f"/api/challenge/{challenge['id']}/decline", data={"reason": reason})

    def accept(self, challenge):
        log.info("Accepting challenge from %s", (challenge.get("challenger") or {}).get("name", "?"))
        response = self.api.request("POST", f"/api/challenge/{challenge['id']}/accept")
        if response is None or not response.ok:
            return
        # don't challenge a bot before the game has had time to start
        self.accepted = time.time()
        self.next_challenge = max(self.next_challenge, self.accepted + 15)

    def serve_waiting(self):
        """Humans go first. True while one of them is still waiting."""
        with self.lock:
            if not self.waiting:
                return False
            if len(self.games) >= self.config["max_games"] or time.time() - self.accepted < 15:
                return True
            if self.pending:
                # nobody has answered our own challenge yet, so withdraw it
                self.api.request("POST", f"/api/challenge/{self.pending['id']}/cancel")
                self.pending = None
            challenge = self.waiting.pop(next(iter(self.waiting)))
        self.accept(challenge)
        return True

    # --- outgoing challenges ---------------------------------------------

    def declined(self, pending, reason):
        user, tc = pending["user"], pending["tc"]
        hours = self.config["cooldown_hours"]
        log.info("%s declined %s (%s)", user, tc, reason)
        all_controls = self.config["matchmaking"]["time_controls"]
        estimate = lambda t: parse_tc(t)[0] + 40 * parse_tc(t)[1]
        if reason == "later":
            self.state.block(user, hours["declined_later"], reason)
        elif reason in ("nobot", "variant", "standard", "rated", "casual"):
            # won't play bots, or not the kind of game we offer
            self.state.block(user, hours["declined_bots"], reason)
        elif reason in ("timecontrol", "toofast", "tooslow"):
            for other in all_controls:
                if (other == tc
                        or reason == "toofast" and estimate(other) < estimate(tc)
                        or reason == "tooslow" and estimate(other) > estimate(tc)):
                    self.state.block(user, hours["declined_time_control"], reason, tc=other)
        else:
            self.back_off(user, "declined", reason)

    def back_off(self, user, counter, reason):
        """Longer cooldown every time the same bot says no or says nothing."""
        steps = self.config["cooldown_hours"][counter]
        with self.state.lock:
            entry = self.state.bot(user)
            entry[counter] += 1
            hours = steps[min(entry[counter], len(steps)) - 1]
        self.state.block(user, hours, reason)

    def online_bots(self):
        if time.time() - self.online_fetched > 15 * 60:
            self.online_fetched = time.time()
            response = self.api.request("GET", "/api/bot/online", params={"nb": 300})
            if response is not None and response.ok:
                self.online = [json.loads(line) for line in response.text.splitlines() if line]
                log.info("%d bots online", len(self.online))
            else:
                # try again in a couple of minutes, not on every tick
                self.online_fetched -= 13 * 60
        return self.online

    def candidates(self, tc):
        rules = self.config["matchmaking"]
        speed = speed_of(*parse_tc(tc))
        mine = self.ratings.get(speed, 1500)
        blocklist = {n.lower() for n in rules["blocklist"]}
        found = []
        for other in self.online_bots():
            user = other.get("id", "")
            perf = other.get("perfs", {}).get(speed) or {}
            if user in (self.my_id, "") or user in blocklist or other.get("tosViolation") or other.get("disabled"):
                continue
            if perf.get("games", 0) < rules["min_games_played"]:
                continue
            if not in_range(rules["rating"], perf.get("rating", 0), mine) or self.state.blocked(user, tc):
                continue
            # prefer opponents near our rating that we haven't played much
            gap = (perf["rating"] - mine) / 200
            played = self.state.data["bots"].get(user, {}).get("played", 0)
            found.append((user, perf["rating"], 1 / (1 + gap * gap) / (1 + played / 3)))
        return found

    def pick(self):
        controls = list(self.config["matchmaking"]["time_controls"])
        random.shuffle(controls)
        for tc in controls:
            found = self.candidates(tc)
            if found:
                user, rating, _ = random.choices(found, weights=[f[2] for f in found])[0]
                return user, rating, tc
        return None

    def last_played(self, user):
        """When this bot last made a move, or None if we couldn't find out."""
        with self.state.lock:
            entry = self.state.bot(user)
            if time.time() - entry.get("checked", 0) < HOUR:
                return entry.get("last_active", 0)
        response = self.api.request("GET", f"/api/games/user/{user}", params={"max": 1, "moves": "false", "ongoing": "true"},
                                    headers={"Accept": "application/x-ndjson"})
        if response is None or not response.ok:
            return None
        lines = response.text.splitlines()
        active = json.loads(lines[0]).get("lastMoveAt", 0) / 1000 if lines else 0
        with self.state.lock:
            entry.update(checked=time.time(), last_active=active)
            self.state.save()
        return active

    def matchmake(self):
        rules, limits = self.config["matchmaking"], self.config["limits"]
        if self.serve_waiting():
            return
        with self.lock:
            if self.pending:
                if time.time() - self.pending["sent"] < CHALLENGE_TIMEOUT:
                    return
                pending, self.pending = self.pending, None
                log.info("%s didn't answer", pending["user"])
                # it stays open otherwise, and some bots accept minutes later
                self.api.request("POST", f"/api/challenge/{pending['id']}/cancel")
                self.back_off(pending["user"], "ignored", "no answer")
            busy = len(self.games) >= self.config["max_games"]
        if busy or self.paused.is_set() or not rules["enabled"] or self.games_left() <= 0:
            return
        if time.time() < self.next_challenge:
            return
        if self.api.paused_for():
            self.note(f"Rate limit pause until {time.strftime('%H:%M', time.localtime(self.state.data['pause_until']))}")
            return
        if self.state.count_recent("challenges", HOUR) >= limits["challenges_per_hour"]:
            self.note("Hourly challenge limit reached, waiting")
            return
        if self.state.count_recent("challenges", 24 * HOUR) >= limits["challenges_per_day"]:
            self.note("Daily challenge limit reached, waiting")
            return
        if self.state.count_recent("bot_games", 24 * HOUR) >= limits["bot_games_per_day"]:
            self.note("Daily bot game limit reached, waiting")
            return

        choice = self.pick()
        if not choice:
            self.note("No suitable bot right now (rating range / cooldowns), waiting")
            self.next_challenge = time.time() + 120
            return
        user, rating, tc = choice

        active = self.last_played(user)
        self.next_challenge = time.time() + 10
        if active is None:
            return
        if time.time() - active > rules["active_within_hours"] * HOUR:
            self.state.block(user, self.config["cooldown_hours"]["inactive"], "hasn't played recently")
            return
        self.challenge(user, rating, tc)

    def challenge(self, user, rating, tc):
        limit, increment = parse_tc(tc)
        log.info("Challenging %s (%s) to %s", user, rating, tc)
        self.last_note = ""
        self.next_challenge = time.time() + self.config["limits"]["seconds_between_challenges"]
        self.state.stamp("challenges")
        # held so a fast answer on the event stream waits for the id
        with self.lock:
            response = self.api.request("POST", f"/api/challenge/{user}", data={
                "rated": str(self.config["matchmaking"]["rated"]).lower(),
                "clock.limit": limit, "clock.increment": increment,
                "color": "random", "variant": "standard"})
            if response is not None and response.ok:
                body = response.json()
                challenge_id = body.get("id") or body.get("challenge", {}).get("id")
                self.pending = {"id": challenge_id, "user": user, "tc": tc, "sent": time.time()}
                return
        if response is None:
            return
        limit_info = ratelimit_of(response)
        if limit_info.get("key") == "bot.vsBot.day":
            seconds = limit_info.get("seconds", 24 * HOUR)
            if response.status_code == 429:
                with self.state.lock:
                    self.state.data["pause_until"] = time.time() + seconds
                    self.state.save()
                log.warning("We reached Lichess's daily bot game limit, pausing for %s", duration(seconds))
            else:
                log.info("%s reached its daily bot game limit", user)
                self.state.block(user, seconds / HOUR, "daily limit")
        elif response.status_code != 429:
            log.info("Challenge to %s refused: %s", user, response.text[:200])
            self.back_off(user, "declined", response.text[:100])

    # --- main loop -------------------------------------------------------

    def stop(self, *_):
        if self.stopping.is_set():
            raise SystemExit("Quitting now.")
        log.info("Stopping after the running games (Ctrl+C again to quit now)")
        self.stopping.set()

    def toggle_pause(self):
        if self.paused.is_set():
            self.paused.clear()
            self.last_note = ""
            log.info("Queueing resumed")
        else:
            self.paused.set()
            log.info("Queueing paused, running games continue (p to resume)")

    def watch_keys(self):
        while key := os.read(sys.stdin.fileno(), 1):
            if key.lower() == b"p":
                self.toggle_pause()

    def run(self):
        STOP_FILE.unlink(missing_ok=True)
        for old in LIVE_DIR.glob("*.json"):
            old.unlink()
        if self.api.paused_for():
            log.info("Still in a rate limit pause for %s", duration(self.api.paused_for()))
        self.login()
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        threading.Thread(target=self.listen, daemon=True).start()
        if sys.stdin.isatty():
            # react to single key presses without waiting for Enter
            old = termios.tcgetattr(sys.stdin)
            atexit.register(termios.tcsetattr, sys.stdin, termios.TCSADRAIN, old)
            tty.setcbreak(sys.stdin)
            threading.Thread(target=self.watch_keys, daemon=True).start()
            log.info("Press p to pause or resume queueing")
        # let the stream report games that are already running
        time.sleep(5)
        while True:
            if STOP_FILE.exists() and not self.stopping.is_set():
                self.stop()
            if self.config["games"] and self.finished_this_run >= self.config["games"] and not self.stopping.is_set():
                log.info("Played %d games", self.finished_this_run)
                self.stopping.set()
            if self.stopping.is_set():
                with self.lock:
                    if not self.games:
                        break
            else:
                try:
                    self.matchmake()
                except Exception:
                    log.exception("Matchmaking error")
                    self.next_challenge = time.time() + 300
            time.sleep(2)
        STOP_FILE.unlink(missing_ok=True)
        log.info(summary(load_results()[-self.finished_this_run:] if self.finished_this_run else []))

    def dry_run(self):
        self.login()
        for tc in self.config["matchmaking"]["time_controls"]:
            speed = speed_of(*parse_tc(tc))
            found = sorted(self.candidates(tc), key=lambda f: -f[2])
            print(f"{tc} ({speed}, we are {self.ratings.get(speed, 1500)}): {len(found)} candidates")
            print("   " + ", ".join(f"{u} {r}" for u, r, _ in found[:8]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=HERE / "matchmaker.json")
    parser.add_argument("--games", type=int, help="stop after this many games (overrides the config)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.results:
        print(summary(load_results()))
        return
    config = json.loads(Path(args.config).read_text())
    config.setdefault("games", 0)
    if args.games is not None:
        config["games"] = args.games
    token = os.environ.get("LICHESS_TOKEN")
    if not token:
        parser.error("set the LICHESS_TOKEN environment variable")
    bot = Bot(config, token)
    if not bot.engine_path.exists():
        parser.error(f"engine not found: {bot.engine_path}")
    if args.dry_run:
        bot.dry_run()
        return
    lock = open(HERE / "matchmaker.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("already running (stop it with: touch stop)")
    bot.run()


if __name__ == "__main__":
    main()
