"""The sparse part of a training step in own routines (fast.hip), several times
as fast as with PyTorch's: `Columns` holds the weights of the inputs and their
Adam state, adds them up, and learns from the slopes of the sums."""
import ctypes, os, subprocess, torch, torch.nn.functional as F
from board import *

HERE = os.path.dirname(os.path.abspath(__file__))
STRIDE = 160


def library():
    source, built = os.path.join(HERE, "fast.hip"), os.path.join(HERE, "routines.so")
    if not os.path.exists(built) or os.path.getmtime(built) < os.path.getmtime(source):
        chip = torch.cuda.get_device_properties(0).gcnArchName
        subprocess.run(["hipcc", "-O3", "-ffast-math", "-fPIC", "-shared", "-no-hip-rt", "--offload-arch=" + chip, source, "-o", built], check=True)
    # the same runtime as PyTorch's, or the two wouldn't know each other's memory
    ctypes.CDLL(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so"), mode=ctypes.RTLD_GLOBAL)
    return ctypes.CDLL(built)


class Step(ctypes.Structure):
    _fields_ = [(n, ctypes.c_float) for n in ("rate", "more", "b1", "b2", "c1", "c2", "eps", "scale")] + [("pieces", ctypes.c_int)]


class Small(torch.autograd.Function):
    """The three small layers in one routine each way. `sizes`: how many of the
    positions, which are sorted, belong to each stack."""

    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, w3, b3, call, stack, sizes):
        n, dev = len(x), x.device
        rounded = [((w * 64).round() / 64).contiguous() for w in (w1, w2, w3)]
        first, second, curved, out = (torch.empty(n, k, device=dev) for k in (32, 32, 128, 3))
        call("layers", x, stack, rounded[0], b1, rounded[1], b2, rounded[2], b3, first, second, curved, out, n)
        ctx.kept = x, rounded, first, second, curved, call, stack, sizes
        return out

    @staticmethod
    def backward(ctx, slopes):
        x, rounded, first, second, curved, call, stack, sizes = ctx.kept
        n, dev = len(x), x.device
        of_first, of_second, of_x = torch.empty(n, 32, device=dev), torch.empty(n, 32, device=dev), torch.empty(n, 1024, device=dev)
        slopes = slopes.contiguous()
        call("layers_back", slopes, stack, *rounded, first, second, of_first, of_second, of_x, n)
        # added up over parts of 256 positions, then over all parts of a stack
        begins, ends, owner, at = [], [], [], 0
        for s, size in enumerate(sizes):
            for k in range(at, at + size, 256):
                begins.append(k), ends.append(min(k + 256, at + size)), owner.append(s)
            at += size
        begins, ends = (torch.tensor(t, dtype=torch.int32, device=dev) for t in (begins, ends))
        widths = [32 * 1024, 32 * 64, 3 * 128, 32, 32, 3]
        parts = torch.empty(len(owner), sum(widths), device=dev)
        call("layers_weights", x, curved, of_first, of_second, slopes, begins, ends, parts, len(owner))
        whose = F.one_hot(torch.tensor(owner, device=dev), len(sizes)).float()
        w1, w2, w3, b1, b2, b3 = (whose.T @ parts).split(widths, 1)
        return of_x, w1.reshape(-1, 1024), b1.flatten(), w2.reshape(-1, 64), b2.flatten(), w3.reshape(-1, 128), b3.flatten(), None, None, None


class Active:
    """The active inputs of a batch: `numbers` one row after the other, the
    sides to move first, then the other sides."""

    def __init__(self, numbers, who, begin, count):
        self.numbers, self.who, self.begin, self.count = numbers, who, begin, count


class Columns:
    def __init__(self, net, zones, b2=0.99, eps=1e-7):
        self.lib, dev = library(), "cuda"
        self.zones, self.pieces = zones, block_count(zones) * 768
        self.w = net.whole().detach().contiguous().clone()
        self.w.clamp_(-127 / 255, 127 / 255)
        self.m, self.v = torch.zeros_like(self.w), torch.zeros_like(self.w)
        self.rounded = torch.empty(len(self.w), 1024, dtype=torch.uint8, device=dev)
        self.b2, self.eps, self.steps = b2, eps, 0
        self.blocks, self.ways = BLOCKS.to(dev).int().contiguous(), WAY_IN_BLOCK.to(dev).int().contiguous()
        self.round()

    def call(self, name, *args):
        getattr(self.lib, name)(*[ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args])

    def round(self):
        self.call("round_all", self.w, self.rounded, len(self.w))

    def active(self, records):
        """For records without states: pieces, attacks and pawn pairs."""
        n, dev = len(records), records.device
        records = records.contiguous()
        lists, count = torch.empty(2 * n, STRIDE, dtype=torch.int32, device=dev), torch.empty(2 * n, dtype=torch.int32, device=dev)
        self.call("generate", records, n, STRIDE, self.zones, self.blocks, self.ways, ATTACK_COUNT, self.pieces, lists, count)
        ends = count.cumsum(0, dtype=torch.int32)
        total, begin = int(ends[-1]), ends - count
        numbers, who = torch.empty(total, dtype=torch.int32, device=dev), torch.empty(total, dtype=torch.int32, device=dev)
        self.call("pack", lists, count, begin, 2 * n, STRIDE, numbers, who)
        return Active(numbers, who, begin, count)

    def sums(self, active, bias):
        out = torch.empty(len(active.count), 1024, device=bias.device)
        self.call("sums", self.rounded, active.numbers, active.begin, active.count, bias, out, len(out))
        return out

    def products(self, active, bias, direct, stack):
        """What goes into the first layer, with the integers of the engine, and
        the sums of the direct part for each position's stack."""
        n = len(active.count) // 2
        active.kept, out = torch.empty(2 * n, 1024, dtype=torch.int16, device=bias.device), torch.empty(n, 1024, device=bias.device)
        active.stack, active.straight = stack.int().contiguous(), torch.empty(2 * n, device=bias.device)
        self.call("products", self.rounded, active.numbers, active.begin, active.count, (bias.detach() * 255).round().short().contiguous(), active.kept, out, direct.detach(), active.stack, active.straight, n)
        return out, active.straight

    def direct_slopes(self, active, slopes, shape):
        out = torch.zeros(shape, device=slopes.device)
        who = active.who.long()
        return out.index_put_((active.numbers.long(), active.stack.long().repeat(2)[who]), slopes[who], accumulate=True)

    def slopes(self, active, slopes):
        """From the slopes of the products to those of the sums, as halves that
        are `scale` times as large."""
        low, high = torch.aminmax(slopes)
        scale = float(1000 / torch.maximum(-low, high).clamp(min=1e-30))
        half = torch.empty(2 * len(slopes), 1024, dtype=torch.float16, device=slopes.device)
        self.call("slopes", slopes.contiguous(), active.kept, half, ctypes.c_float(scale), len(slopes))
        return half, scale

    def learn(self, active, half, scale, rate, more, b1):
        """One step of Adam from the slopes of the sums; `more`: how much faster
        the rows for single pieces learn."""
        dev, rows = half.device, len(self.w)
        order = torch.sort(active.numbers, stable=False)
        who = active.who[order.indices].contiguous()
        begin = torch.searchsorted(order.values, torch.arange(rows + 1, dtype=torch.int32, device=dev), out_int32=True)
        count = begin[1:] - begin[:-1]
        # rows that are active very often, in parts of 256
        need = torch.where(count > 256, (count + 255) // 256, 0)
        first = torch.cat([need.new_zeros(1), need.cumsum(0)])
        total = int(first[-1])
        row = torch.repeat_interleave(torch.arange(rows, device=dev), need)
        at = begin[:-1][row] + 256 * (torch.arange(total, device=dev) - first[row])
        until = torch.minimum(at + 256, begin[1:][row].long())
        parts = torch.empty(max(total, 1), 1024, device=dev)
        first, at, until = first.int(), at.int().contiguous(), until.int().contiguous()
        self.call("parts", half, who, at, until, parts, total)
        self.steps += 1
        b2 = self.b2
        step = Step(rate, more, b1, b2, 1 / (1 - b1 ** self.steps), 1 / (1 - b2 ** self.steps), self.eps, 1 / float(scale), self.pieces)
        self.lib.adam(*[ctypes.c_void_p(t.data_ptr()) for t in (half, who, begin, first, parts, self.w, self.m, self.v, self.rounded)], rows, ctypes.byref(step))
