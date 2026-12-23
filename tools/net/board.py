"""Positions on the GPU: unpacking, attacks and the network's inputs."""
import numpy as np, torch

RECORD = np.dtype([("occ", "<u8"), ("pc", "u1", (16,)), ("score", "<i2"), ("eval", "<i2"), ("res", "i1"), ("stm", "u1"), ("ply", "<u2")])


def load(paths, device):
    """All records as one (n, 32) byte tensor."""
    raw = np.concatenate([np.fromfile(p, np.uint8) for p in paths])
    return torch.from_numpy(raw).view(-1, 32).to(device)


def short(raw, at):
    return (raw[:, at].int() | raw[:, at + 1].to(torch.int8).int() << 8)


def unpack(raw):
    """Piece codes by square (n, 64), -1 for empty: type 0..5, plus 8 for black."""
    bits = torch.arange(8, device=raw.device)
    has = (raw[:, :8, None] >> bits & 1).view(-1, 64).bool()
    slot = has.cumsum(1) - 1
    half = torch.stack([raw[:, 8:24] & 15, raw[:, 8:24] >> 4], 2).view(-1, 32)
    code = half.gather(1, slot.clamp(min=0)).to(torch.int8)
    return torch.where(has, code, -1)


def leaper(moves):
    m = torch.zeros(64, 64)
    for s in range(64):
        for df, dr in moves:
            f, r = s % 8 + df, s // 8 + dr
            if 0 <= f < 8 and 0 <= r < 8:
                m[s, r * 8 + f] = 1
    return m


KNIGHT = leaper([(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)])
KING = leaper([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)])
PAWN = [leaper([(1, 1), (-1, 1)]), leaper([(1, -1), (-1, -1)])]


def shifted(b, dr, df):
    """(n, 8, 8) boards moved by one step, empty where nothing comes from."""
    out = torch.zeros_like(b)
    out[:, max(dr, 0):8 + min(dr, 0), max(df, 0):8 + min(df, 0)] = b[:, max(-dr, 0):8 + min(-dr, 0), max(-df, 0):8 + min(-df, 0)]
    return out


def attacks(board, color):
    """Squares a side attacks or defends (n, 64), and those it does with pawns."""
    dev = board.device
    piece = lambda *types: torch.stack([board == t + 8 * color for t in types]).any(0)
    pawns = piece(0).float() @ PAWN[color].to(dev) > 0
    reached = pawns | (piece(1).float() @ KNIGHT.to(dev) > 0) | (piece(5).float() @ KING.to(dev) > 0)
    reached = reached.view(-1, 8, 8)
    empty = (board < 0).view(-1, 8, 8)
    for types, steps in (((2, 4), [(1, 1), (1, -1), (-1, 1), (-1, -1)]), ((3, 4), [(1, 0), (-1, 0), (0, 1), (0, -1)])):
        movers = piece(*types).view(-1, 8, 8)
        for dr, df in steps:
            ray = movers
            for _ in range(7):
                ray = shifted(ray, dr, df)
                reached = reached | ray
                ray = ray & empty
    return reached.view(-1, 64), pawns


def king_zones(count):
    """Which bucket the own king's square belongs to, files e-h after mirroring."""
    zone = torch.zeros(64, dtype=torch.long)
    for s in range(64):
        r, f = s // 8, 7 - s % 8 if s % 8 >= 4 else s % 8
        f = 3 - f  # 0 in the middle, 3 at the edge
        if count == 1:
            z = 0
        elif count == 4:
            z = (0 if f <= 1 else 1) if r == 0 else (2 if r <= 2 else 3)
        elif count == 8:
            z = f if r == 0 else 4 + f // 2 if r == 1 else 6 if r <= 3 else 7
        else:
            z = r * 4 + f
        zone[s] = z
    return zone


DIAGONAL, STRAIGHT = [(1, 1), (1, -1), (-1, 1), (-1, -1)], [(1, 0), (-1, 0), (0, 1), (0, -1)]
JUMPS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def contacts(board, through=False):
    """All pairs of pieces of which the first attacks or defends the second: row,
    from, to. With `through`, pairs with exactly one piece between them on a line."""
    n, dev = len(board), board.device
    b = board.view(-1, 8, 8)
    own_square = torch.arange(1, 65, dtype=torch.uint8, device=dev).view(1, 8, 8)
    start = lambda mask: torch.where(mask, own_square, 0)
    kind, taken = b & 7, b >= 0
    maps = []
    for steps, slider in ((DIAGONAL, 2), (STRAIGHT, 3)):
        for dr, df in steps:
            near = taken & (kind == 5)
            if slider == 2:
                near = near | (b == (0 if dr > 0 else 8))
            far = shifted(start(taken & ((kind == slider) | (kind == 4))), dr, df)
            behind = torch.zeros_like(far)
            found = torch.zeros_like(far) if through else torch.where(taken, torch.maximum(far, shifted(start(near), dr, df)), 0)
            for _ in range(6):
                if through:
                    behind = shifted(torch.where(taken, far, behind), dr, df)
                far = shifted(torch.where(taken, 0, far), dr, df)
                found = torch.maximum(found, torch.where(taken, behind if through else far, 0))
            maps.append(found)
    if not through:
        knights = start(taken & (kind == 1))
        maps += [torch.where(taken, shifted(knights, dr, df), 0) for dr, df in JUMPS]
    maps = torch.stack(maps, 1).view(n, -1, 64)
    rows, m, to = torch.nonzero(maps, as_tuple=True)
    return rows, maps[rows, m, to].long() - 1, to


def ways():
    """Numbers for every (kind of piece, from, to) that is an attack on an empty board, kings left out."""
    t = torch.full((10, 64, 64), -1, dtype=torch.long)
    count = 0
    for kind in range(10):
        for a in range(64):
            for b in range(64):
                dr, df = b // 8 - a // 8, b % 8 - a % 8
                line, slant = (dr == 0) != (df == 0), abs(dr) == abs(df) != 0
                fits = [abs(df) == 1 and dr == (-1 if kind % 2 else 1) and 0 < a // 8 < 7, sorted((abs(dr), abs(df))) == [1, 2], slant, line, line or slant][kind // 2]
                if fits:
                    t[kind, a, b] = count
                    count += 1
    return t, count


WAYS, WAY_COUNT = ways()


def attack_numbers():
    """Numbers for attacks as the engine counts them: a block for each pair of
    kinds, in it all ways of the attacker. An attack that follows from another
    one has none: a rook attacked by a rook attacks it, too."""
    victims = [[1, 3], [0, 1, 2, 3, 4], [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3, 4]]
    block = torch.full((10, 12, 2), -1, dtype=torch.long)
    way = WAYS.clone()
    count = 0
    for side in range(2):
        for piece in range(5):
            a = piece * 2 + side
            here = way[a][way[a] >= 0]
            way[a] -= here.min()
            for victim_side in range(2):
                for victim in victims[piece]:
                    b = victim * 2 + victim_side
                    block[a, b, 1] = count
                    if victim != piece:
                        block[a, b, 0] = count
                    count += len(here)
    return block, way, count


BLOCKS, WAY_IN_BLOCK, ATTACK_COUNT = attack_numbers()
EXTRAS = dict(paare=96 * 95 // 2, halb=2 * 144 * 64, voll=ATTACK_COUNT, durch=WAY_COUNT * 12)


class Family:
    """The inputs of positions that come in families of `size` with nearly the
    same pieces. What a whole family shares, seen from the same color, is kept
    once: `common` for each family and color, `own` for each position and side,
    the sides to move first."""

    def __init__(self, sides, stm, size):
        n, dev = len(stm), stm.device
        rows, numbers = [], []
        for k, (nr, offsets) in enumerate(sides):
            ends = torch.cat([offsets[1:], torch.tensor([len(nr)], device=dev)])
            rows.append(torch.repeat_interleave(torch.arange(n, device=dev) + k * n, ends - offsets)), numbers.append(nr)
        rows, numbers = torch.cat(rows), torch.cat(numbers)
        family = torch.arange(n, device=dev) // size * 2
        self.group = torch.cat([family + stm, family + 1 - stm])
        span = int(numbers.max()) + 1
        keys, where, count = torch.unique(self.group[rows] * span + numbers, return_inverse=True, return_counts=True)
        shared = count == size
        mine = ~shared[where]
        self.own = bags(rows[mine], numbers[mine], 2 * n)
        self.common = bags(keys[shared] // span, keys[shared] % span, 2 * ((n + size - 1) // size))


def bags(rows, numbers, count):
    """Numbers sorted by row, and where each row begins."""
    offsets = torch.zeros(count + 1, dtype=torch.long, device=rows.device)
    offsets.scatter_add_(0, rows + 1, torch.ones_like(rows))
    return numbers[torch.argsort(rows, stable=True)], offsets.cumsum(0)[:-1]


def relations(board, stm, extras):
    """For both views the rows and numbers of inputs about two pieces each."""
    dev, first = board.device, 0
    out = [([], []), ([], [])]
    kings = torch.stack([(board == 5).long().argmax(1), (board == 13).long().argmax(1)], 1)
    seen = []
    for view in (stm, 1 - stm):
        king = kings.gather(1, view[:, None])[:, 0] ^ 56 * view
        seen.append((view, 56 * view ^ torch.where(king % 8 < 4, 7, 0)))
    if "halb" in extras or "voll" in extras:
        rows, a, b = contacts(board)
        ca, cb = board[rows, a].long(), board[rows, b].long()
    for name in extras:
        if name == "durch":
            r, x0, y0 = contacts(board, True)
            cx, cy = board[r, x0].long(), board[r, y0].long()
            for (view, turn), (rs, ns) in zip(seen, out):
                ka, kb = ((c & 7) * 2 + ((c >> 3) ^ view[r]) for c in (cx, cy))
                rs.append(r), ns.append(first + WAYS.to(dev)[ka, x0 ^ turn[r], y0 ^ turn[r]] * 12 + kb)
        elif name == "paare":
            r, s = torch.nonzero((board & 7) == 0, as_tuple=True)
            slot = ((board & 7) == 0).long().cumsum(1)[r, s] - 1
            pawns = torch.full((len(board), 16), -1, dtype=torch.long, device=dev)
            pawns[r, slot] = s
            i, j = torch.tril_indices(16, 16, -1, device=dev)
            p, q = pawns[:, i], pawns[:, j]
            pr, k = torch.nonzero((p >= 0) & (q >= 0) & ((p % 8 - q % 8).abs() <= 1), as_tuple=True)
            p, q = p[pr, k], q[pr, k]
            for (view, turn), (rs, ns) in zip(seen, out):
                x, y = ((((board[pr, z].long() >> 3) ^ view[pr]) * 48 + (z ^ turn[pr]) - 8) for z in (p, q))
                high, low = torch.maximum(x, y), torch.minimum(x, y)
                rs.append(pr), ns.append(first + high * (high - 1) // 2 + low)
        else:
            for (view, turn), (rs, ns) in zip(seen, out):
                ka, kb = ((c & 7) * 2 + ((c >> 3) ^ view[rows]) for c in (ca, cb))
                x, y = a ^ turn[rows], b ^ turn[rows]
                if name == "halb":
                    rs += [rows, rows]
                    ns += [first + (ka * 12 + kb) * 64 + y, first + 9216 + (ka * 12 + kb) * 64 + x]
                else:
                    keep = ka < 10
                    ka, kb, x, y, r = ka[keep], kb[keep], x[keep], y[keep], rows[keep]
                    begin = BLOCKS.to(dev)[ka, kb, (x > y).long()]
                    keep = begin >= 0
                    rs.append(r[keep]), ns.append(first + (begin + WAY_IN_BLOCK.to(dev)[ka, x, y])[keep])
        first += EXTRAS[name]
    return [(torch.cat(rs), torch.cat(ns)) for rs, ns in out]


def block_count(zones):
    """So many blocks of weights belong to this choice of zones. From 101 on
    they don't go by the own king's square but by material."""
    return zones - 100 if zones > 100 else zones


def material_zone(board, view, count):
    """By whether the other side has a queen and how full the board is."""
    queen = (board == 12 - 8 * view[:, None]).any(1)
    return queen * 3 + (count >= 12).long() + (count >= 20)


def inputs(board, stm, states, zones, extras=()):
    """Active inputs as (numbers, offsets) for the side to move and the opponent."""
    dev = board.device
    n = len(board)
    white, white_pawns = attacks(board, 0)
    black, black_pawns = attacks(board, 1)
    is_black = board >= 8
    attacked = torch.where(is_black, white, black)
    by_pawn = torch.where(is_black, white_pawns, black_pawns)
    defended = torch.where(is_black, black, white)
    if states == 1:
        state = torch.zeros_like(board, dtype=torch.long)
    elif states == 4:
        state = attacked.long() * 2 + defended
    elif states == 6:
        state = (attacked.long() + by_pawn) * 2 + defended
    else:
        # attacked and defended: not at all, by some piece, by a pawn
        helped = torch.where(is_black, black_pawns, white_pawns)
        state = (attacked.long() + by_pawn) * 3 + defended.long() + helped
    rows, squares = torch.nonzero(board >= 0, as_tuple=True)
    code = board[rows, squares].long()
    state = state[rows, squares]
    counts = torch.bincount(rows, minlength=n)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), counts.cumsum(0)[:-1]])
    kings = torch.stack([(board == 5).long().argmax(1), (board == 13).long().argmax(1)], 1)
    zone_of = king_zones(zones).to(dev) if zones <= 100 else None
    out = []
    for view in (stm, 1 - stm):
        king = kings.gather(1, view[:, None])[:, 0] ^ 56 * view
        turn = 56 * view ^ torch.where(king % 8 < 4, 7, 0)
        zone = zone_of[king ^ torch.where(king % 8 < 4, 7, 0)] if zones <= 100 else material_zone(board, view, counts)
        theirs = (code >> 3) ^ view[rows]
        kind = (code & 7) * 2 + theirs
        out.append((((zone[rows] * states + state) * 12 + kind) * 64 + (squares ^ turn[rows]), offsets))
    if extras:
        base = block_count(zones) * states * 768
        for i, (r, numbers) in enumerate(relations(board, stm, extras)):
            r, numbers = torch.cat([rows, r]), torch.cat([out[i][0], numbers + base])
            order = r.argsort(stable=True)
            starts = torch.bincount(r, minlength=n).cumsum(0)
            out[i] = numbers[order], torch.cat([starts[:1] * 0, starts[:-1]])
    return out, counts
