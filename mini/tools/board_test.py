import gc, time, wbm

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

gc.collect()
print("free after import", gc.mem_free())
arena = bytearray(48 * 1024)
gc.collect()
print("free with arena", gc.mem_free())

assert len(wbm.moves(START).split()) == 20
assert not wbm.check(START)
f = "4k3/8/8/3pP3/8/8/8/4K2R w K d6 0 1"
assert "e5d6" in wbm.moves(f).split() and "e1g1" in wbm.moves(f).split()
assert wbm.play("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n").startswith("N3k3/")
try:
    wbm.moves("nonsense")
    raise AssertionError("accepted")
except ValueError:
    pass
assert wbm.best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "", 5000, 0, 0, 1, arena) == "a1a8"
for i in range(3):
    print("ponder", wbm.best(START, "", 0x3FFFFFFF, 1500, 0, 0, arena, 7 if i else 6))
print("rules ok")

kiwi = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
for name, fen in (("start", START), ("middle", kiwi)):
    for nodes in (2000, 20000):
        t = time.ticks_ms()
        m = wbm.best(fen, "", nodes, 0, 0, 1, arena)
        ms = time.ticks_diff(time.ticks_ms(), t)
        print(name, nodes, m, ms, "ms", nodes * 1000 // max(ms, 1), "nps")
