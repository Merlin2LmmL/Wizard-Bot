#!/usr/bin/env python3
"""Screens many switches at once. Every match pits a random half of them
against the other half, so each game counts for every switch."""
import json, math, os, random, re, subprocess, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
cfg = json.load(open(sys.argv[1]))
out = sys.argv[1].replace('.json', '.results')
fc = os.path.expanduser('~/wizardbot-testing/fc/fastchess-linux-x86-64/fastchess')
names = list(cfg['factors'])
K = len(names)


def hadamard(n):
    h = np.array([[1]])
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def design():
    n = cfg.get('runs', 64)
    rng = random.Random(cfg.get('seed', 1))
    cols = rng.sample(range(1, n), K)
    rows = list(range(n))
    rng.shuffle(rows)
    return hadamard(n)[rows][:, cols]


def report(rows):
    X = np.array([r['x'] for r in rows], float)
    y = np.array([r['score'] for r in rows])
    games = sum(r['games'] for r in rows)
    per = np.array([r['var'] for r in rows]).mean() / len(rows)
    if len(rows) < K + 2:
        beta = X.T @ y / len(rows)
        cov = np.full(K, per)
    else:
        inv = np.linalg.pinv(X.T @ X)
        beta = inv @ X.T @ y
        cov = np.diag(inv) * len(rows) * per
    k = 400 / math.log(10) * 4
    lines = ['%d matches, %d games' % (len(rows), games)]
    for i in np.argsort(-beta):
        lines.append('%-14s %+6.1f +- %.1f' % (names[i], beta[i] * k, 1.96 * math.sqrt(max(cov[i], 0)) * k))
    open(out.replace('.results', '.txt'), 'w').write('\n'.join(lines) + '\n')


rows = [json.loads(l) for l in open(out)] if os.path.exists(out) else []
X = design()
for i in range(len(rows), len(X)):
    if os.path.exists(os.path.join(here, 'STOP')):
        break
    sides = []
    for sign in (1, -1):
        sides.append(['option.' + o for n, s in zip(names, X[i]) if s == sign for o in cfg['factors'][n].split()])
    log = os.path.join(here, 'factor.log')
    cmd = [fc, '-engine', 'name=a', 'cmd=' + cfg['bin'], *sides[0], '-engine', 'name=b', 'cmd=' + cfg['bin'], *sides[1],
           '-each', 'proto=uci', *(['tc=inf', 'nodes=%d' % cfg['nodes']] if 'nodes' in cfg else ['tc=' + cfg['tc']]), 'option.Hash=16', 'option.Threads=1', *['option.' + o for o in cfg.get('common', '').split()],
           '-rounds', str(cfg['pairs']), '-games', '2', '-repeat', '-concurrency', str(cfg.get('conc', 22)), '-recover',
           '-resign', 'movecount=3', 'score=500', 'twosided=true', '-draw', 'movenumber=30', 'movecount=6', 'score=8',
           '-openings', 'file=' + cfg['book'], 'format=epd', 'order=random', '-srand', str(1000 + i)]
    with open(log, 'w') as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    text = open(log).read()
    pent = [int(v) for v in re.findall(r'Ptnml\(0-2\): \[(.*?)\]', text)[-1].split(',')]
    n = sum(pent)
    vals = np.array([0, .25, .5, .75, 1])
    mean = float(vals @ pent / n)
    var = float(((vals - mean) ** 2) @ pent / n / n)
    rows.append({'x': [int(v) for v in X[i]], 'score': mean - .5, 'var': var, 'games': 2 * n, 'timeouts': len(re.findall('loses on time', text))})
    open(out, 'a').write(json.dumps(rows[-1]) + '\n')
    report(rows)
open(out.replace('.results', '.done'), 'w').write('done\n')
