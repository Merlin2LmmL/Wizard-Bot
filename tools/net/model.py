"""The network: sums over the inputs for both sides, a small stack of layers
picked by the number of pieces, and three answers: expected score, chance of a
draw, and how far off the first one probably is."""
import torch, torch.nn as nn, torch.nn.functional as F
from board import Family, block_count

STACKS = 8
HIDDEN = 32
# one in the sums, behind them, and in the weights of the layers, as integers
SUM, UNIT, WEIGHT = 255, 127, 64


def as_if(x, rounded):
    """The rounded value going forward, the gradient of the smooth one going back."""
    return x + (rounded - x).detach()


class Stacked(nn.Module):
    """One linear layer per stack; each position uses its own."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.outputs = outputs
        self.linear = nn.Linear(inputs, outputs * STACKS)
        with torch.no_grad():
            w = self.linear.weight.view(STACKS, outputs, inputs)
            w.copy_(w[:1].expand_as(w).clone())
            self.linear.bias.zero_()

    def forward(self, x, stack, exact=False):
        w = self.linear.weight
        if exact:
            w = as_if(w, (w * WEIGHT).round() / WEIGHT)
        if isinstance(stack, list):
            # sorted by stack: so many for each
            weights, biases = w.view(STACKS, self.outputs, -1), self.linear.bias.view(STACKS, self.outputs)
            return torch.cat([F.linear(part, weights[s], biases[s]) for s, part in enumerate(x.split(stack))])
        y = F.linear(x, w, self.linear.bias).view(-1, STACKS, self.outputs)
        return y[torch.arange(len(x), device=x.device), stack]


class Net(nn.Module):
    def __init__(self, states=4, zones=8, width=1024, extra=0):
        super().__init__()
        self.shape = dict(states=states, zones=zones, width=width, extra=extra)
        # calculate with the rounding the engine will have
        self.exact = False
        count = block_count(zones) * states * 768
        self.columns = nn.Parameter(torch.empty(count + extra, width).uniform_(-0.02, 0.02))
        # what a piece on a square is worth anywhere, shared by all zones and
        # states; added into the columns for playing
        self.shared = nn.Parameter(torch.zeros(768, width))
        self.bias = nn.Parameter(torch.full((width,), 0.25))
        self.direct = nn.Parameter(torch.zeros(count + extra, STACKS))
        self.first = Stacked(width, HIDDEN)
        self.second = Stacked(2 * HIDDEN, HIDDEN)
        self.last = Stacked(4 * HIDDEN, 3)
        # only for training: what stands on each square some moves later
        self.fate = nn.Linear(width, 64 * 3)

    def whole(self):
        """The columns as they are for playing."""
        count = self.shape["states"] * block_count(self.shape["zones"]) * 768
        base = self.columns[:count] + self.shared.repeat(count // 768, 1)
        return torch.cat([base, self.columns[count:]]) if self.shape["extra"] else base

    def sums(self, sides):
        """For both sides the sums over the columns and over the direct part."""
        if self.exact:
            w = self.whole()
            w = as_if(w, (w * SUM).round() / SUM)
            bias = as_if(self.bias, (self.bias * SUM).round() / SUM)
            add = lambda numbers, offsets: F.embedding_bag(numbers, w, offsets, mode="sum")
        else:
            bias = self.bias
            add = lambda numbers, offsets: F.embedding_bag(numbers, self.columns, offsets, mode="sum") + F.embedding_bag(numbers % 768, self.shared, offsets, mode="sum")
        direct = lambda numbers, offsets: F.embedding_bag(numbers, self.direct, offsets, mode="sum")
        if isinstance(sides, Family):
            s = add(*sides.own) + add(*sides.common)[sides.group] + bias
            d = direct(*sides.own) + direct(*sides.common)[sides.group]
            return zip(s.chunk(2), d.chunk(2))
        return [(add(*side) + bias, direct(*side)) for side in sides]

    def curve(self, h):
        y = torch.cat([h.clamp(0, 1), (h * h).clamp(max=1)], 1)
        return as_if(y, (y * UNIT + 1e-4).floor() / UNIT) if self.exact else y

    def forward(self, sides, stack, fate=False):
        return self.answer(self.sums(sides), stack, fate)

    def answer(self, sums, stack, fate=False, sizes=None):
        """`sizes`: how many positions there are for each stack, if they are sorted."""
        parts, direct, which = [], [], stack
        stack = stack if sizes is None else sizes
        for s, d in sums:
            a, b = s.clamp(0, 1).chunk(2, 1)
            x = a * b
            if self.exact:
                x = as_if(x, (x * SUM * SUM / 512 + 1e-4).floor() / UNIT)
            parts.append(x)
            direct.append(d)
        return self.layers(torch.cat(parts, 1), (direct[0] - direct[1]).gather(1, which[:, None])[:, 0] / 2, stack, fate)

    def layers(self, halves, skip, stack, fate=False):
        a = self.curve(self.first(halves, stack, self.exact))
        g = self.curve(self.second(a, stack, self.exact))
        out = self.last(torch.cat([a, g], 1), stack, self.exact)
        answers = out[:, 0] + skip, out[:, 1], out[:, 2]
        return (*answers, self.fate(halves).view(-1, 64, 3)) if fate else answers

    @torch.no_grad()
    def limit(self):
        """Keeps the weights within what 8 bit integers can hold later."""
        for layer in (self.first, self.second, self.last):
            layer.linear.weight.clamp_(-1.98, 1.98)
        if not len(self.columns):
            return
        # a whole column fits into bytes, which halves what every move has to load
        w = self.whole()
        self.columns += w.clamp(-127 / SUM, 127 / SUM) - w
