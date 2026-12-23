import argparse, glob, json, os, random, threading, time, torch, torch.nn.functional as F
from board import *
from model import *

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--states", type=int, default=4)
ap.add_argument("--zones", type=int, default=8)
ap.add_argument("--width", type=int, default=1024)
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--batch", type=int, default=16384)
ap.add_argument("--lr", type=float, default=1.5e-3)
ap.add_argument("--score", type=float, default=0.7, help="weight of the search score against the game's result")
ap.add_argument("--pool", type=int, default=0, help="keep only this many files on the GPU and swap them during training")
ap.add_argument("--positions", type=float, default=0, help="millions of positions to train on, instead of --epochs")
ap.add_argument("--rival", nargs="*", default=[], help="games against another engine: its opinion stands where the bare eval is otherwise")
ap.add_argument("--rival-score", type=float, default=0.4, help="like --score, for those games")
ap.add_argument("--rival-share", type=float, default=0, help="take this share of the positions from those games, 0 = as many as there are")
ap.add_argument("--surprise", type=float, default=3, help="extra weight where the rival was far off the result")
ap.add_argument("--scale", type=int, default=0, help="units per step of the logistic curve, 0 = fit to the results")
ap.add_argument("--doubt-eval", action="store_true", help="doubt is how far the bare eval in the data is off the search, not our own value")
ap.add_argument("--midgame", action="store_true", help="fewer endgames: the network errs most with 13 to 28 pieces")
ap.add_argument("--extras", nargs="*", default=[], choices=list(EXTRAS), help="inputs about pairs of pieces")
ap.add_argument("--family", type=int, default=0, help="take so many positions in a row together: they come from the same one, and what they share is added up only once")
ap.add_argument("--compare", type=float, default=0, help="extra weight for how the positions of a family differ")
ap.add_argument("--end", type=float, default=1 / 2500, help="learning rate at the end, as a share of the highest")
ap.add_argument("--average", type=float, default=0, help="the result is the average over this last share of the steps")
ap.add_argument("--fate", type=float, default=0, help="weight for also telling who stands where some moves later, from the games among --rival")
ap.add_argument("--fast", action="store_true", help="own routines for the inputs (fast.hip); only with one state and the extras voll paare")
ap.add_argument("--more", type=float, default=2, help="with --fast: how much faster single pieces learn than pairs")
ap.add_argument("--live", help="directory where fresh files appear: each is used once and deleted; --data fills the gaps")
ap.add_argument("--live-share", type=float, default=0.7, help="so many of the files come from there, if it has any")
ap.add_argument("--plain", action="store_true", help="inputs about pairs begin with no weight: for a first network that only learns what pieces are worth")
ap.add_argument("--start")
ap.add_argument("--exact", action="store_true", help="train with the rounding of the integer version")
args = ap.parse_args()
dev = "cuda"
torch.manual_seed(1)

files = sorted(p for g in args.data for p in glob.glob(g))
random.Random(3).shuffle(files)
if args.pool and args.pool < len(files):
    # the slots all get the size of the smallest file
    slot = min(len(np.memmap(p, np.uint8, "r")) for p in files) // 32
    own = torch.empty((args.pool * slot, 32), dtype=torch.uint8, device=dev)
    read = lambda p: torch.from_numpy(np.fromfile(p, np.uint8, slot * 32)).view(-1, 32)
    for i in range(args.pool):
        own[i * slot:(i + 1) * slot] = read(files[i]).to(dev)
else:
    args.pool = 0
    own = load(files, dev)
first_rival = len(own)
raw = own
if args.rival:
    raw = torch.cat([own, load(sorted(p for g in args.rival for p in glob.glob(g)), dev)])
n = len(raw)
# hold out whole stretches of games: positions of one game share their result
held_out = lambda ix: ix // 20000 % 50 == 7


ones = torch.tensor([bin(i).count("1") for i in range(256)], device=dev)
# how often a position is taken, by the number of its pieces in steps of 4
taken = torch.tensor([0.1, 0.35, 0.6, 0.9, 1, 1, 1, 0.75], device=dev)


def draw_from(count, test_part):
    """Random positions, without lists of all of them."""
    ix = torch.randint(n, (count * (60 if test_part else 2 + args.midgame),), device=dev)
    if args.rival_share and not test_part:
        ix[torch.rand(len(ix), device=dev) < args.rival_share] = first_rival
        at = ix == first_rival
        ix[at] += torch.randint(n - first_rival, (int(at.sum()),), device=dev)
    fits = held_out(ix) == test_part
    if args.midgame and not test_part:
        pieces = ones[raw[ix, :8].long()].sum(1)
        fits &= torch.rand(len(ix), device=dev) < taken[(pieces - 1) // 4]
    if args.family:
        # whole families, from one position in each
        heads = ix[fits][:-(-count // args.family)] // args.family * args.family
        return (heads[:, None] + torch.arange(args.family, device=dev)).view(-1)[:count]
    return ix[fits][:count]


test = draw_from(400000, True).unique()
in_train = n - n // 50


def prepared(count):
    """Batches for training. Unpacking many positions at once keeps the GPU busy."""
    at_once = 2 if args.extras else 8
    while args.family or args.fast:
        yield batch(draw_from(args.batch, False))
        count -= 1
        if count == 0:
            return
    while True:
        ix = draw_from(args.batch * at_once, False)
        sides, *rest = batch(ix)
        ends = [torch.cat([o, torch.tensor([len(n)], device=dev)]) for n, o in sides]
        borders = list(range(0, len(ix), args.batch)) + [len(ix)]
        cuts = [e[borders].tolist() for e in ends]
        for k in range(len(borders) - 1):
            a, b = borders[k], borders[k + 1]
            part = [(n[c[k]:c[k + 1]], o[a:b] - c[k]) for (n, o), c in zip(sides, cuts)]
            yield (part, *[t[a:b] for t in rest])
            count -= 1
            if count == 0:
                return


LATER = 8


def later(ix, r, board, stm):
    """Who stands on each square `LATER` records on in the same game: 0 nobody,
    1 the side to move now, 2 the other; -1 where that isn't known."""
    if not args.fate:
        return torch.zeros(len(ix), 1, dtype=torch.long, device=dev)
    then = raw[(ix + LATER).clamp(max=n - 1)]
    moves = short(then, 30).long() - short(r, 30).long()
    white = lambda x: x[:, 28].to(torch.int8) * (1 - 2 * x[:, 29].to(torch.int8))
    same = (ix >= first_rival) & (ix + LATER < n) & (moves > 0) & (moves <= 4 * LATER) & (r[:, 28].to(torch.int8) < 2) & (white(then) == white(r))
    after = unpack(then)
    # squares as the side to move sees them
    king = (board == 5 + 8 * stm[:, None]).long().argmax(1) ^ 56 * stm
    turn = 56 * stm ^ torch.where(king % 8 < 4, 7, 0)
    seen = after.gather(1, torch.arange(64, device=dev)[None] ^ turn[:, None])
    who = torch.where(seen < 0, 0, 1 + ((seen >> 3).long() ^ stm[:, None]))
    return torch.where(same[:, None], who, -1)


def batch(ix):
    r = raw[ix]
    if args.fast:
        # by the number of pieces, so that every stack gets its positions together
        count, order = torch.sort(ones[r[:, :8].long()].sum(1))
        ix, r = ix[order], r[order]
    stm = r[:, 29].long()
    board = unpack(r) if args.fate or not args.fast else None
    if args.fast:
        sides = fast.active(r)
    else:
        sides, count = inputs(board, stm, args.states, args.zones, args.extras)
    if args.family and len(ix) % args.family == 0:
        sides = Family(sides, stm, args.family)
    score, res = short(r, 24).float(), r[:, 28].to(torch.int8).float()
    rival = (ix >= first_rival).float()
    # where the rival misjudged the game there is something to learn
    missed = (torch.sigmoid(short(r, 26).float() / K) - (res + 1) / 2).abs()
    weight = 1 + rival * args.surprise * (missed - 0.25).clamp(min=0) / 0.75
    trust = args.score + rival * (args.rival_score - args.score)
    # positions nobody played on from have only their score, and of some only
    # that it is at least or at most that
    known_end = (res < 2).float()
    limit = (res == 3).float() - (res == 4).float()
    trust = torch.where(res < 2, trust, 1.0)
    weight = torch.where(res < 2, weight, 1.0)
    res = torch.where(res < 2, res, 0.0)
    return sides, (count - 1) // 4, score, res, weight, trust, known_end, short(r, 26).float(), 1 - 2 * stm.float(), limit, later(ix, r, board, stm)


def fit_scale():
    """How many units make one step of the logistic curve, by the results."""
    r = raw[test]
    r = r[r[:, 28] != 2]
    if len(r) < 1000:
        return args.scale
    score, won = short(r, 24).float(), (r[:, 28].to(torch.int8).float() + 1) / 2
    scales = range(200, 1600, 20)
    return min(scales, key=lambda k: ((torch.sigmoid(score / k) - won) ** 2).mean().item())


K = args.scale or fit_scale()
net = Net(args.states, args.zones, args.width, sum(EXTRAS[e] for e in args.extras)).to(dev)
if args.start:
    begun = torch.load(args.start)
    known, blocks = begun["net"], block_count(args.zones) // block_count(begun["shape"]["zones"])
    if blocks > 1:
        # more zones than before: they all start with the same weights
        pieces = begun["shape"]["states"] * block_count(begun["shape"]["zones"]) * 768
        for name in ("columns", "direct"):
            known[name] = torch.cat([known[name][:pieces].repeat(blocks, 1), known[name][pieces:]])
    net.load_state_dict(known, strict=False)
if args.plain:
    net.columns.data[block_count(args.zones) * args.states * 768:] = 0
net.exact = args.exact
if args.fast:
    from fast import Columns, Small
    fast = Columns(net, args.zones)
    net.columns.data, net.shared.data = net.columns.data[:0].clone(), net.shared.data[:0].clone()


def answers(sides, stack):
    """What the network says, and the sums that the inputs learn from."""
    if not args.fast:
        return net(sides, stack, bool(args.fate)), None
    n = len(stack)
    halves, d = fast.products(sides, net.bias, net.direct, stack)
    halves.requires_grad_(), d.requires_grad_()
    sides.straight = d
    l = [w for layer in (net.first, net.second, net.last) for w in (layer.linear.weight, layer.linear.bias)]
    out = Small.apply(halves, *l, fast.call, sides.stack, torch.bincount(stack, minlength=STACKS).tolist())
    return (out[:, 0] + (d[:n] - d[n:]) / 2, out[:, 1], out[:, 2]), halves


dense = [p for l in (net.first, net.second, net.last) for p in l.parameters()]
opt = torch.optim.AdamW([{"params": [net.columns, net.shared, net.bias, net.direct]}, {"params": dense}], lr=args.lr, betas=(0.9, 0.99), eps=1e-7, weight_decay=0, fused=True)
steps = int(args.positions * 1e6 / args.batch) if args.positions else int(args.epochs * in_train / args.batch)
schedule = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps + 1, pct_start=0.03, final_div_factor=1 / (25 * args.end))
print(f"{n} positions, scale {K}, {steps} steps, {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M weights", flush=True)


learning = []


def losses(given):
    sides, stack, score, res, weight, trust, known_end, bare, white, limit, whose = given if isinstance(given, tuple) else batch(given)
    (value, draw, doubt, *fate), sums = answers(sides, stack)
    if sums is not None and torch.is_grad_enabled():
        sums.active = sides
        learning.append(sums)
    wanted = trust * torch.sigmoid(score / K) + (1 - trust) * (res + 1) / 2
    with torch.no_grad():
        # a value on the right side of its limit is as good as any
        ours = torch.sigmoid(value)
        wanted = torch.where(limit > 0, torch.maximum(wanted, ours), torch.where(limit < 0, torch.minimum(wanted, ours), wanted))
    main = F.binary_cross_entropy_with_logits(value, wanted, reduction="none") - F.binary_cross_entropy(wanted.clamp(1e-6, 1 - 1e-6), wanted, reduction="none")
    main = (main * weight).mean()
    if args.fate and net.training:
        main = main + args.fate * F.cross_entropy(fate[0].flatten(0, 1), whose.flatten(), ignore_index=-1)
    if args.compare and args.family and len(value) % args.family == 0:
        # which of the positions is better counts, not only how good they are
        apart = (torch.sigmoid(value) - wanted) * white
        apart = apart.view(-1, args.family)
        main = main + args.compare * ((apart - apart.mean(1, keepdim=True)) ** 2).mean()
    drawn = (F.binary_cross_entropy_with_logits(draw, (res == 0).float(), reduction="none") * known_end).mean()
    with torch.no_grad():
        guess = torch.sigmoid(bare / K) if args.doubt_eval else torch.sigmoid(value)
        off = (guess - torch.sigmoid(score / K)).abs()
    exact = (limit == 0).float()
    unsure = ((F.softplus(doubt) - off) ** 2 * exact).sum() / exact.sum()
    return main, drawn, unsure, value, score, res, off, doubt


known = draw_from(200000, False)


@torch.no_grad()
def check():
    net.eval()
    seen = sum(losses(ix)[0].item() * len(ix) for ix in known.split(32768)) / len(known)
    t = torch.zeros(5, device=dev)
    offs, doubts = [], []
    for ix in test.split(32768):
        main, drawn, unsure, value, score, res, off, doubt = losses(ix)
        p = torch.sigmoid(value)
        t += torch.stack([main, drawn, ((p - torch.sigmoid(score / K)) ** 2).mean(), ((p - (res + 1) / 2) ** 2).mean(), unsure]) * len(ix)
        offs.append(off), doubts.append(F.softplus(doubt))
    net.train()
    off, doubt = torch.cat(offs), torch.cat(doubts)
    corr = torch.corrcoef(torch.stack([off, doubt]))[0, 1].item()
    t = (t / len(test)).tolist()
    return dict(loss=round(t[0], 6), on_train=round(seen, 6), draw=round(t[1], 4), rms_score=round(t[2] ** 0.5, 5), mse_result=round(t[3], 5), doubt_corr=round(corr, 3))


class Swapper:
    """Reads the next file in the background and puts it into the oldest slot,
    all but the positions held out for the test."""

    def __init__(self):
        self.next_file, self.next_slot = args.pool, 0
        self.fetch()

    def fetch(self):
        path, once = files[self.next_file % len(files)], False
        fresh = sorted(glob.glob(args.live + "/x*.bin")) if args.live and random.random() < args.live_share else []
        while fresh and os.path.getsize(fresh[0]) < slot * 32:
            os.remove(fresh.pop(0))
        if fresh:
            path, once = fresh[0], True
            self.next_file -= 1
            self.fresh = getattr(self, "fresh", 0) + 1
        self.box = []

        def get():
            self.box.append(read(path))
            if once:
                os.remove(path)
        self.thread = threading.Thread(target=get)
        self.thread.start()

    def swap(self):
        self.thread.join()
        start = self.next_slot * slot
        fresh = self.box[0].to(dev)
        keep = held_out(torch.arange(start, start + slot, device=dev, dtype=torch.int32))
        raw[start:start + slot] = torch.where(keep[:, None], raw[start:start + slot], fresh)
        self.next_file, self.next_slot = self.next_file + 1, (self.next_slot + 1) % args.pool
        self.fetch()


swapper = Swapper() if args.pool else None
# every file stays for about one pass over its positions
swap_every = max(int(slot * 0.98 / args.batch), 1) if args.pool else 0
begin, step = time.time(), 0
mean, taken_in = None, 0
everything = lambda: [*net.parameters(), *([fast.w] if args.fast else [])]


def weights():
    known = net.state_dict()
    if args.fast:
        known["columns"], known["shared"] = fast.w, torch.zeros(768, args.width, device=dev)
    return known


seen = 0
# where a training that was interrupted goes on
part = args.out + ".teil"
if os.path.exists(part):
    saved = torch.load(part, map_location=dev)
    net.load_state_dict(saved["net"]), opt.load_state_dict(saved["opt"]), schedule.load_state_dict(saved["schedule"])
    if args.fast:
        fast.w, fast.m, fast.v, fast.steps = saved["fast"]
        fast.round()
    mean, taken_in = saved.get("mean", (None, 0))
    step = saved["step"]
    del saved
    print(f"goes on at step {step}", flush=True)
while step < steps:
    for given in prepared(steps):
        main, drawn, unsure, *_ = losses(given)
        (main + 0.1 * drawn + (5 if args.doubt_eval else 1) * unsure).backward()
        if args.fast:
            sums = learning.pop()
            half, scale = fast.slopes(sums.active, sums.grad)
            net.bias.grad = half.sum(0, dtype=torch.float32) / scale
            net.direct.grad = fast.direct_slopes(sums.active, sums.active.straight.grad, net.direct.shape)
            now = opt.param_groups[0]
            fast.learn(sums.active, half, scale, now["lr"], args.more, now["betas"][0])
        opt.step(), schedule.step(), opt.zero_grad(set_to_none=True)
        net.limit()
        step += 1
        if args.average and step > steps * (1 - args.average) and step % 20 == 0:
            if mean is None:
                mean, taken_in = [p.detach().clone() for p in everything()], 1
            else:
                taken_in += 1
                for m, p in zip(mean, everything()):
                    m.lerp_(p.detach(), 1 / taken_in)
        if swapper and step % swap_every == 0:
            swapper.swap()
        seen += len(given[1])
        if step % max(steps // 8, 1) == 0 or step == 200:
            if args.live and swapper:
                print(f"{getattr(swapper, 'fresh', 0)} fresh files so far", flush=True)
            print(f"step {step}/{steps} {seen / (time.time() - begin) / 1000:.0f}k/s {json.dumps(check())}", flush=True)
        if step % 2000 == 0:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), schedule=schedule.state_dict(), step=step, mean=(mean, taken_in),
                            fast=(fast.w, fast.m, fast.v, fast.steps) if args.fast else None), part + ".neu")
            os.replace(part + ".neu", part)
        if step >= steps:
            break
if mean is not None:
    print("last", json.dumps(check()), flush=True)
    with torch.no_grad():
        for m, p in zip(mean, everything()):
            p.copy_(m)
        if args.fast:
            fast.round()
    net.limit()
torch.save(dict(net=weights(), shape=net.shape, scale=K, exact=net.exact, result=check()), args.out)
print("done", json.dumps(check()), f"{time.time() - begin:.0f}s", flush=True)
if os.path.exists(part):
    os.remove(part)
