#!/usr/bin/env python3
"""Screens the search switches, bundles the winners and tunes on top of them.

Everything finished is on disk the moment it is finished, so after a power cut
starting the script again carries on: night.py <engine> <state dir>
A file called STOP in the state dir ends the tuning.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

engine = os.path.abspath(sys.argv[1])
state = os.path.abspath(sys.argv[2])
testing = os.path.expanduser("~/wizardbot-testing")
CHESS = testing + "/fc/fastchess-linux-x86-64/fastchess"

CANDIDATES = {
    "sing_margin10": "SING_MARGIN=10",
    "sing_margin6": "SING_MARGIN=6",
    "sing_margin3": "SING_MARGIN=3",
    "sing_depth5": "SING_MIN_DEPTH=5",
    "iir": "S_IIR=1",
    "check_ext": "S_CHECK_DEPTH=9",
    "negext": "S_NEG2=1 SING_NEG_TT=2",
    "neg3": "SING_NEG_TT=3 SING_NEG_CUT=3",
    "stats": "S_STATS=1",
    "prior_all": "S_PRIOR_ALL=1",
    "lmr": "S_LMR=1",
    "capsee": "S_CAPSEE=1",
    "probcut4": "S_PROBCUT_DEPTH=4",
    "probcut3": "S_PROBCUT_DEPTH=3",
    "evasions": "S_EVASIONS=1",
    "qschecks": "S_QSCHECKS=1",
    "ordcheck": "ORD_CHECK=12000",
    "alpha2": "ALPHA_RED=2",
    "qslmp": "QS_LMP=2 QS_CAPFUT=1",
    "cut_r384": "S_CUT_R=384",
    "cut_r768": "S_CUT_R=768",
    "nmp_cut": "NMP_CUT=1",
    "nmp_bigger": "NMP_BASE=6",
    "rfp_depth14": "S_RFP_DEPTH=14",
    "lmr_depth2": "S_LMR_MIN=2",
    "save_eval": "S_SAVE_EVAL=1",
    "cycle": "S_CYCLE=1",
    "group_singular": "SING_MARGIN=6 SING_MIN_DEPTH=5 S_NEG2=1 SING_NEG_TT=3 SING_NEG_CUT=3",
    "group_cutnode": "S_CUT_R=512 NMP_CUT=1 NMP_BASE=6 S_IIR=1",
    "group_pruning": "S_RFP_DEPTH=14 S_CAPSEE=1 S_PROBCUT_DEPTH=3 S_LMR_MIN=2",
    "group_history": "S_STATS=1 S_PRIOR_ALL=1 ORD_CHECK=12000",
}


def save(name, data):
    """Replaces the file in one step, keeping the version before as .bak."""
    path = os.path.join(state, name)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    os.replace(path + ".tmp", path)
    fd = os.open(state, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)


def load(name, default):
    for path in (os.path.join(state, name), os.path.join(state, name + ".bak")):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return default


def note(line):
    print(line, flush=True)
    with open(os.path.join(state, "night.log"), "a") as f:
        f.write(time.strftime("%d.%m %H:%M ") + line + "\n")
        f.flush()
        os.fsync(f.fileno())


def options(values):
    return [f"option.{v}" for v in values]


def games(first, second, rounds, limit, concurrency):
    """Elo and the game counts of first against second."""
    out = subprocess.run(
        [CHESS, "-engine", f"cmd={engine}", "name=new", *options(first), "-engine", f"cmd={engine}", "name=base",
         *options(second), "-each", *limit, "option.Threads=1", "option.Hash=32",
         "-openings", f"file={testing}/book.epd", "format=epd", "order=random", "-games", "2", "-repeat",
         "-rounds", str(rounds), "-concurrency", str(concurrency), "-recover", "-ratinginterval", "0",
         "-draw", "movenumber=80", "movecount=10", "score=5"],
        capture_output=True, text=True).stdout
    elo = re.findall(r"^Elo: (-?[\d.]+)", out, re.M)
    count = re.findall(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", out)
    if not elo or not count or int(count[-1][0]) < rounds:
        return None
    return float(elo[-1]), tuple(map(int, count[-1]))


def match(name, values):
    """Fixed node match against the plain engine, played once and remembered."""
    done = load("screen.json", {})
    while name not in done:
        result = games(values, [], 600, ["tc=600+10", "nodes=40000"], 22)
        if result is None:
            time.sleep(30)
            continue
        done[name] = result[0]
        save("screen.json", done)
        note(f"{name}: {result[0]:+.1f}  {' '.join(values)}")
    return done[name]


def screen():
    plan = load("plan.json", None)
    if plan:
        return plan
    results = {name: match(name, opts.split()) for name, opts in CANDIDATES.items()}
    winners = {}
    # weakest first, so the better of two settings of one option is kept
    for name in sorted(results, key=results.get):
        if results[name] > 4:
            winners.update(v.split("=") for v in CANDIDATES[name].split())
    bundle = [f"{k}={v}" for k, v in winners.items()]
    if bundle and match("bundle", bundle) < 5:
        best = max(results, key=results.get)
        note(f"bundle does not hold up, keeping only {best}")
        winners = dict(v.split("=") for v in CANDIDATES[best].split()) if results[best] > 4 else {}
    save("plan.json", {"winners": winners})
    return {"winners": winners}


def parameters(winners):
    out = subprocess.run([engine], input="uci\nquit\n", capture_output=True, text=True).stdout
    params = {}
    for name, d, lo, hi in re.findall(r"option name (\w+) type spin default (-?\d+) min (-?\d+) max (-?\d+)", out):
        d, lo, hi = int(d), int(lo), int(hi)
        switch = name.startswith("S_") and name not in winners
        fixed = name in ("Hash", "Threads", "Contempt", "CUT_FIX", "CHECK_EXT", "FH_BLEND", "ALPHA_RED", "DEXT_MAX")
        if hi - lo > 4 and not switch and not fixed and not name.startswith(("X_", "TM_", "UCI_")):
            params[name] = (int(winners.get(name, d)), lo, hi)
    return params


def tune(winners):
    params = parameters(winners)
    fixed = [f"{k}={v}" for k, v in winners.items() if k not in params]
    st = load("tune.json", {"k": 0, "games": 0, "theta": {n: float(v[0]) for n, v in params.items()}})
    note(f"tuning {len(params)} parameters from iteration {st['k']}, fixed: {' '.join(fixed)}")

    def clamp(name, value):
        return min(max(value, params[name][1]), params[name][2])

    def values(theta):
        return fixed + [f"{n}={int(round(clamp(n, theta[n])))}" for n in params]

    while not os.path.exists(os.path.join(state, "STOP")):
        k = st["k"]
        step = {n: max(1.0, 0.06 * (hi - lo)) / (k + 1) ** 0.101 for n, (_, lo, hi) in params.items()}
        sign = {n: random.choice((-1, 1)) for n in params}
        plus = {n: st["theta"][n] + step[n] * sign[n] for n in params}
        minus = {n: st["theta"][n] - step[n] * sign[n] for n in params}
        result = games(values(plus), values(minus), 16, ["tc=5+0.05"], 11)
        if result is None:
            time.sleep(5)
            continue
        n, won, lost, _ = result[1]
        score = (won - lost) / n
        rate = 1.0 / (1 + k / 100.0) ** 0.602
        for name in params:
            st["theta"][name] = clamp(name, st["theta"][name] + rate * score * sign[name] * step[name])
        st["k"] += 1
        st["games"] += n
        save("tune.json", st)
        if st["k"] % 100 == 0:
            save(f"tune-{st['k']}.json", st)
            note(f"iteration {st['k']}, {st['games']} games")


os.makedirs(state, exist_ok=True)
tune(screen()["winners"])
