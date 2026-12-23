"""Makes a network file about half as large: the same numbers, but small ones take
one byte (LEB128). The engine reads both.  pack.py network packed

"WIZARD03", then the head of a "WIZARD02" file, bias, columns and direct part
each as "COMPRESSED_LEB128", u32 length and the bytes, and the layers as they are."""
import struct, sys, numpy as np


def packed(numbers):
    n = numbers.astype(np.int64)
    out, there = np.zeros((len(n), 5), np.uint8), np.zeros((len(n), 5), bool)
    going = np.ones(len(n), bool)
    for i in range(5):
        byte, rest = n & 0x7F, n >> 7
        done = ((rest == 0) & (byte < 64)) | ((rest == -1) & (byte >= 64))
        out[:, i], there[:, i] = byte | np.where(done, 0, 0x80), going
        going, n = going & ~done, rest
    assert not going.any()
    data = out[there].tobytes()
    return b"COMPRESSED_LEB128" + struct.pack("<I", len(data)) + data


if __name__ == "__main__":
    file = open(sys.argv[1], "rb").read()
    assert file[:8] == b"WIZARD02"
    states, zones, width, hidden, stacks, scale = struct.unpack("<5Ii", file[8:32])
    inputs = zones * states * 768 + 59808 + 96 * 95 // 2
    at, parts = 32, []
    for kind, count in (("<i2", width), ("<i2", inputs * width), ("<i4", inputs * stacks)):
        # in pieces, or the largest part takes too much memory
        numbers = np.frombuffer(file, kind, count, at)
        parts.append(packed(numbers) if count < 1 << 24 else None)
        if parts[-1] is None:
            data = b"".join(packed(piece)[21:] for piece in np.array_split(numbers, 32))
            parts[-1] = b"COMPRESSED_LEB128" + struct.pack("<I", len(data)) + data
        at += numbers.nbytes
    with open(sys.argv[2], "wb") as f:
        f.write(b"WIZARD03" + file[8:32] + b"".join(parts) + file[at:])
