#!/usr/bin/env python3
"""Searches a fixed set of positions to a fixed depth: the node count only
changes when the search does, the speed shows what a build is worth."""
import subprocess
import sys

FENS = [
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 4 9",
    "r2q1rk1/1b1nbppp/pp1ppn2/8/2PNP3/1PN3P1/PB3PBP/R2Q1RK1 w - - 2 12",
    "2rq1rk1/pb1n1ppp/1p2pn2/2bp4/8/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 4 13",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "6k1/5pp1/1r5p/2p1p3/2P1P3/1P4P1/5PKP/3R4 b - - 0 31",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 0 18",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
]


def run(engine, depth=15, options=()):
    p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def send(line):
        p.stdin.write(line + "\n")
        p.stdin.flush()

    def until(word):
        last = ""
        for line in p.stdout:
            if line.startswith(word):
                return line, last
            if line.startswith("info depth"):
                last = line
        raise SystemExit("engine died")

    send("uci")
    until("uciok")
    send("setoption name Threads value 1")
    for o in options:
        name, value = o.split("=")
        send(f"setoption name {name} value {value}")
    nodes = ms = 0
    for fen in FENS:
        send("ucinewgame")
        send("isready")
        until("readyok")
        send("position fen " + fen)
        send(f"go depth {depth}")
        _, info = until("bestmove")
        words = info.split()
        nodes += int(words[words.index("nodes") + 1])
        ms += int(words[words.index("time") + 1])
    send("quit")
    p.wait()
    return nodes, nodes * 1000 // max(ms, 1)


if __name__ == "__main__":
    nodes, nps = run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15, sys.argv[3:])
    print(f"nodes {nodes}  nps {nps}")
