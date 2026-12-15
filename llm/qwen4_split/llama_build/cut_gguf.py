"""Write some layers of the (sharded) Qwen 4 GGUF as one small model:

    python cut_gguf.py <folder with the shards> <out.gguf> <N>              the first N layers
    python cut_gguf.py <folder with the shards> <out.gguf> <first> <last>   a half of the split (docs/SPLIT-QWEN4.md)

The first form is only for timing: its words are nonsense. A half is marked "qwen4exp.vh_part" (1: it starts
with the words and has no output, 2: it starts from the other half's streams), read by llama.dll with
llm/qwen4_split/llama_build/qwen4-split.patch."""
import glob
import re
import struct
import sys

SIZE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 20: (32, 18), 30: (1, 2)}
PER_LAYER = ("attention.recurrent_layers", "attention.compress_ratios")


LAYERS = 40


def main(folder: str, out: str, first: int, last: int, part: int) -> None:
    n = last - first + 1
    kvs, tensors = [], []
    for p in sorted(glob.glob(folder + "/Qwen*.gguf")):
        f = open(p, "rb")

        def r(c):
            return struct.unpack("<" + c, f.read(struct.calcsize("<" + c)))[0]

        def s():
            return f.read(r("Q"))

        def skip(t):
            if t == 8:
                s()
            elif t == 9:
                e, c = r("I"), r("Q")
                if e == 8:
                    for _ in range(c):
                        s()
                else:
                    f.seek(struct.calcsize(SIZE[e]) * c, 1)
            else:
                r(SIZE[t])
        f.read(8)
        nt, nk = r("Q"), r("Q")
        for _ in range(nk):
            a = f.tell()
            key = s().decode()
            t = r("I")
            at = f.tell()
            skip(t)
            end = f.tell()
            f.seek(a)
            raw = f.read(end - a)
            if key.startswith("split.") or (part == 2 and ".ple." in key):
                continue
            if key.endswith(".block_count"):
                raw = raw[:-4] + struct.pack("<I", n)
            elif key.endswith(PER_LAYER):
                f.seek(at)
                e, c = r("I"), r("Q")
                w = struct.calcsize(SIZE[e])
                raw = raw[:at - a] + struct.pack("<IQ", e, n)
                f.seek(w * first, 1)
                raw += f.read(w * n)
                f.seek(end)
            kvs.append(raw)
        here = []
        for _ in range(nt):
            name = s()
            d = [r("Q") for _ in range(r("I"))]
            here.append((name, d, r("I"), r("Q")))
        base = (f.tell() + 31) // 32 * 32
        for name, d, t, o in here:
            m = re.match(rb"blk\.(\d+)\.", name)
            if m and not first <= int(m[1]) <= last:
                continue
            if m:
                name = b"blk.%d.%s" % (int(m[1]) - first, name[m.end():])
            elif part == 1 and name.startswith(b"output") or part == 2 and name.startswith((b"token_embd", b"per_layer")):
                continue
            per, size = BLOCK[t]
            count = 1
            for x in d:
                count *= x
            tensors.append((p, name, d, t, base + o, count // per * size))
    if part:
        key = b"qwen4exp.vh_part"
        kvs.append(struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, part))
    with open(out, "wb") as g:
        g.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs))
        at = 0
        for _, name, d, t, _, size in tensors:
            g.write(struct.pack("<Q", len(name)) + name + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d)
                    + struct.pack("<IQ", t, at))
            at += (size + 31) // 32 * 32
        for p, _, _, _, o, size in tensors:
            g.write(b"\0" * (-g.tell() % 32))
            with open(p, "rb") as f:
                f.seek(o)
                left = size
                while left:
                    b = f.read(min(left, 1 << 24))
                    if not b:
                        raise SystemExit("the source file ended early")
                    g.write(b)
                    left -= len(b)
        g.write(b"\0" * (-g.tell() % 32))
    table = sum(x[5] for x in tensors if b"per_layer_token_embd" in x[1])
    print(f"{out}: {n} layers, {len(tensors)} tensors, {sum(x[5] for x in tensors) / 2**30:.1f} GB, "
          f"{(sum(x[5] for x in tensors) - table) / 2**30:.2f} GB without the word table")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[3:]]
    if len(a) == 1:
        main(sys.argv[1], sys.argv[2], 0, a[0] - 1, 0)
    else:
        main(sys.argv[1], sys.argv[2], *a, 1 if a[0] == 0 else 2)
        if a[0] and a[1] != LAYERS - 1:
            print("only for checks: the model's last layers are missing")
