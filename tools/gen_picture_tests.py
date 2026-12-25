"""gen_picture_tests.py OUT.zip : small picture files of every kind PictureDecoder reads, written by Pillow or by hand from the format's definition, with the pixels they stand for.

index.json: [[name, width, height], ...]; <name> is the file, <name>.rgba its pixels. For MLTestBase.PictureTests. Files written by hand are read back with Pillow, so that no mistake is made twice.
Needs: pip install pillow numpy
"""
import io, json, struct, sys, zipfile, zlib
import numpy as np
from PIL import Image

W, H = 19, 13
rng = np.random.default_rng(7); files = {}
rgb = np.zeros((H, W, 3), np.uint8); yy, xx = np.mgrid[0:H, 0:W]
rgb[..., 0] = xx * 13; rgb[..., 1] = yy * 19; rgb[..., 2] = (xx * yy) % 256; rgb[8:] = rng.integers(0, 256, (H - 8, W, 3))          # smooth, then noise
gray = rgb[..., 0].copy(); gray[8:] = rgb[8:, :, 1]; alpha = rng.integers(0, 256, (H, W), dtype=np.uint8); bits = rng.integers(0, 2, (H, W), dtype=np.uint8); deep = rng.integers(0, 65536, (H, W), dtype=np.uint16)


def rgba(a, al=None):
    a = np.asarray(a, np.uint8); a = np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
    return np.concatenate([a, np.full((*a.shape[:2], 1), 255, np.uint8) if al is None else al[..., None]], 2).astype(np.uint8)


def add(name, data, want, check=False):
    if check: assert np.array_equal(np.asarray(Image.open(io.BytesIO(data)).convert("RGBA")), want), name
    assert want.shape[2] == 4; files[name] = (data, want)


def save(image, kind, **more): b = io.BytesIO(); image.save(b, kind, **more); return b.getvalue()


table = rng.integers(0, 256, (256, 3), dtype=np.uint8); index = rng.integers(0, 256, (H, W), dtype=np.uint8)
indexed = Image.fromarray(index, "P"); indexed.putpalette(table.tobytes())
few = Image.fromarray(index % 16, "P"); few.putpalette(table[:16].tobytes()); one = Image.fromarray(bits * 255).convert("1", dither=Image.Dither.NONE)

# ── BMP ──
add("rgb.bmp", save(Image.fromarray(rgb), "BMP"), rgba(rgb)); add("gray.bmp", save(Image.fromarray(gray), "BMP"), rgba(gray)); add("indexed.bmp", save(indexed, "BMP"), rgba(table[index])); add("one.bmp", save(one, "BMP"), rgba(bits * 255))
add("rgba.bmp", save(Image.fromarray(rgba(rgb, alpha)), "BMP"), rgba(rgb))         # the fourth byte has no meaning without a mask


def bmp(depth, rows, palette=b"", down=False, old=False):
    rows = [r + bytes(-len(r) % 4) for r in rows]; body = b"".join(rows if down else rows[::-1])
    head = struct.pack("<IHHHH", 12, W, H, 1, depth) if old else struct.pack("<IiiHHIIiiII", 40, W, -H if down else H, 1, depth, 0, len(body), 2835, 2835, 0, 0)
    return b"BM" + struct.pack("<IHHI", 14 + len(head) + len(palette) + len(body), 0, 0, 14 + len(head) + len(palette)) + head + palette + body


def packed(values, depth):
    out = []
    for r in values: s = "".join(format(int(v), f"0{depth}b") for v in np.asarray(r).ravel()); out.append(int(s + "0" * (-len(s) % 8), 2).to_bytes((len(s) + 7) // 8, "big"))
    return out


bgr = [r[:, ::-1].tobytes() for r in rgb]
add("down.bmp", bmp(24, bgr, down=True), rgba(rgb), True); add("old.bmp", bmp(24, bgr, old=True), rgba(rgb), True)
add("sixteen.bmp", bmp(4, packed(index % 16, 4), b"".join(bytes([*c[::-1], 0]) for c in table[:16])), rgba(table[index % 16]), True)
add("old_sixteen.bmp", bmp(4, packed(index % 16, 4), b"".join(bytes(c[::-1]) for c in table[:16]), old=True), rgba(table[index % 16]), True)

# ── TIFF ──
for pack in (None, "packbits", "tiff_lzw", "tiff_adobe_deflate", "tiff_deflate"):
    p = pack or "plain"
    add(f"rgb_{p}.tif", save(Image.fromarray(rgb), "TIFF", compression=pack), rgba(rgb)); add(f"gray_{p}.tif", save(Image.fromarray(gray), "TIFF", compression=pack), rgba(gray))
    add(f"one_{p}.tif", save(one, "TIFF", compression=pack), rgba(bits * 255)); add(f"indexed_{p}.tif", save(indexed, "TIFF", compression=pack), rgba(table[index]))
for pack in ("tiff_lzw", "tiff_adobe_deflate"): add(f"rgb_{pack}_differences.tif", save(Image.fromarray(rgb), "TIFF", compression=pack, tiffinfo={317: 2}), rgba(rgb))
large = np.tile(rgb, (12, 9, 1)); add("large_lzw.tif", save(Image.fromarray(large), "TIFF", compression="tiff_lzw"), rgba(large))         # codes up to 12 bits, the table full and begun again
noise = rng.integers(0, 256, (120, 90, 3), dtype=np.uint8); add("noise_lzw.tif", save(Image.fromarray(noise), "TIFF", compression="tiff_lzw"), rgba(noise))
add("deep.tif", save(Image.fromarray(deep), "TIFF"), rgba(deep >> 8)); add("alpha.tif", save(Image.fromarray(rgba(rgb, alpha)), "TIFF"), rgba(rgb))


def tiff(order, rows, depth, meaning, samples, lines, palette=None):
    e = "<" if order == "II" else ">"; strips = [b"".join(rows[i:i + lines]) for i in range(0, len(rows), lines)]
    tags = [(256, 3, [W]), (257, 3, [H]), (258, 3, [depth] * samples), (259, 3, [1]), (262, 3, [meaning]), (273, 4, None), (277, 3, [samples]), (278, 3, [lines]), (279, 4, [len(s) for s in strips])]
    if palette is not None: tags.append((320, 3, [int(v) * 257 for v in palette.T.ravel()]))
    size = lambda t, n: n * (2 if t == 3 else 4); count = lambda t, v: len(strips) if v is None else len(v); at = 8 + 2 + 12 * len(tags) + 4; where = {}
    for tag, t, v in tags:
        if size(t, count(t, v)) > 4: where[tag] = at; at += size(t, count(t, v))
    starts = []
    for s in strips: starts.append(at); at += len(s)
    out = bytearray(order.encode() + struct.pack(e + "HIH", 42, 8, len(tags))); tail = bytearray()
    for tag, t, v in tags:
        v = starts if v is None else v; data = struct.pack(f"{e}{len(v)}{'H' if t == 3 else 'I'}", *v); out += struct.pack(e + "HHI", tag, t, len(v)) + (struct.pack(e + "I", where[tag]) if tag in where else data.ljust(4, b"\0"))
        if tag in where: tail += data
    return bytes(out + bytes(4) + tail + b"".join(strips))


for order in ("II", "MM"):
    add(f"strips_{order}.tif", tiff(order, [r.tobytes() for r in rgb], 8, 2, 3, 5), rgba(rgb), True); add(f"white_is_zero_{order}.tif", tiff(order, [r.tobytes() for r in gray], 8, 0, 1, 4), rgba(255 - gray), True)
    add(f"deep_{order}.tif", tiff(order, [r.astype(("<" if order == "II" else ">") + "u2").tobytes() for r in deep], 16, 1, 1, 13), rgba(deep >> 8))
    add(f"four_{order}.tif", tiff(order, packed(index % 16, 4), 4, 1, 1, 3), rgba((index % 16) * 17), True); add(f"four_indexed_{order}.tif", tiff(order, packed(index % 16, 4), 4, 3, 1, 3, table[:16]), rgba(table[index % 16]), True)
    add(f"two_{order}.tif", tiff(order, packed(index % 4, 2), 2, 1, 1, 6), rgba((index % 4) * 85), True)

# ── PBM, PGM, PPM ──
words = lambda a: "\n".join(" ".join(str(int(v)) for v in r.ravel()) for r in a).encode()
add("p1.pbm", b"P1\n# a comment\n%d %d\n" % (W, H) + words(1 - bits), rgba(bits * 255), True); add("p1_dense.pbm", b"P1 %d %d\n" % (W, H) + b"".join(b"%d" % (1 - v) for v in bits.ravel()), rgba(bits * 255))
add("p2.pgm", b"P2 %d %d # behind the size\n255\n" % (W, H) + words(gray), rgba(gray), True); add("p3.ppm", b"P3\n%d\t%d\n255\n" % (W, H) + words(rgb), rgba(rgb), True)
add("p4.pbm", b"P4\n%d %d\n" % (W, H) + b"".join(packed(1 - bits, 1)), rgba(bits * 255), True); add("p5.pgm", b"P5\n%d %d\n255\n" % (W, H) + gray.tobytes(), rgba(gray), True); add("p6.ppm", b"P6\n%d %d\n255\n" % (W, H) + rgb.tobytes(), rgba(rgb), True)
half = lambda v, most: ((v.astype(np.int64) * 510 + most) // (2 * most)).astype(np.uint8)
add("p5_deep.pgm", b"P5\n%d %d\n65535\n" % (W, H) + deep.astype(">u2").tobytes(), rgba(half(deep, 65535))); add("p6_100.ppm", b"P6\n%d %d\n100\n" % (W, H) + (rgb % 101).tobytes(), rgba(half(rgb % 101, 100)))

# ── PNG ──
add("rgb.png", save(Image.fromarray(rgb), "PNG"), rgba(rgb)); add("rgba.png", save(Image.fromarray(rgba(rgb, alpha)), "PNG"), rgba(rgb, alpha)); add("gray.png", save(Image.fromarray(gray), "PNG"), rgba(gray))
add("gray_alpha.png", save(Image.merge("LA", (Image.fromarray(gray), Image.fromarray(alpha))), "PNG"), rgba(gray, alpha)); add("indexed.png", save(indexed, "PNG"), rgba(table[index])); add("one.png", save(one, "PNG"), rgba(bits * 255))
for depth in (1, 2, 4): i = index % (1 << depth); p = Image.fromarray(i, "P"); p.putpalette(table[:1 << depth].tobytes()); add(f"indexed_{depth}.png", save(p, "PNG", bits=depth), rgba(table[i]))
clear = bytes(rng.integers(0, 256, 200, dtype=np.uint8)); add("indexed_alpha.png", save(indexed, "PNG", transparency=clear), rgba(table[index], np.array([*clear, *[255] * 56], np.uint8)[index]))


def chunk(kind, data): return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def filtered(rows, unit, first):
    out = b""; before = bytes(len(rows[0])) if rows else b""
    for y, r in enumerate(rows):
        f = (first + y) % 5; line = bytearray([f])
        for x, v in enumerate(r):
            a = r[x - unit] if x >= unit else 0; b = before[x]; c = before[x - unit] if x >= unit else 0; p = a + b - c; d = (abs(p - a), abs(p - b), abs(p - c))
            line.append((v - (0, a, b, (a + b) // 2, a if d[0] <= d[1] and d[0] <= d[2] else b if d[1] <= d[2] else c)[f]) & 255)
        out += bytes(line); before = r
    return out


def png(values, kind, depth, laced, more=b""):
    """values: [H, W, channels] of whole samples"""
    values = values.reshape(H, W, -1); unit = max(1, values.shape[2] * depth // 8); rows = lambda v: packed(v, depth) if depth < 16 else [r.astype(">u2").tobytes() for r in v]
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] if laced else [(0, 0, 1, 1)]
    body = b"".join(filtered(rows(values[y0::dy, x0::dx]), unit, n) for n, (x0, y0, dx, dy) in enumerate(passes) if x0 < W and y0 < H)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, depth, kind, 0, 0, int(laced))) + more + chunk(b"IDAT", zlib.compress(body)) + chunk(b"IEND", b"")


deep3 = rng.integers(0, 65536, (H, W, 3), dtype=np.uint16); deep4 = np.concatenate([deep3, deep[..., None]], 2); plte = chunk(b"PLTE", table[:16].tobytes())
for laced in (False, True):
    l = "_laced" if laced else ""
    add(f"hand_rgb{l}.png", png(rgb, 2, 8, laced), rgba(rgb), True); add(f"hand_rgba{l}.png", png(rgba(rgb, alpha), 6, 8, laced), rgba(rgb, alpha), True); add(f"hand_one{l}.png", png(bits, 0, 1, laced), rgba(bits * 255), True)
    add(f"hand_two{l}.png", png(index % 4, 0, 2, laced), rgba((index % 4) * 85), True); add(f"hand_four{l}.png", png(index % 16, 0, 4, laced), rgba((index % 16) * 17), True); add(f"hand_indexed_four{l}.png", png(index % 16, 3, 4, laced, plte), rgba(table[index % 16]), True)
    add(f"hand_deep{l}.png", png(deep, 0, 16, laced), rgba(deep >> 8)); add(f"hand_deep_rgb{l}.png", png(deep3, 2, 16, laced), rgba(deep3 >> 8)); add(f"hand_deep_rgba{l}.png", png(deep4, 6, 16, laced), rgba(deep3 >> 8, (deep >> 8).astype(np.uint8)))
key = rgb[3, 4]; add("clear_color.png", png(rgb, 2, 8, False, chunk(b"tRNS", struct.pack(">HHH", *map(int, key)))), rgba(rgb, np.where((rgb == key).all(2), 0, 255).astype(np.uint8)), True)
add("clear_gray.png", png(gray, 0, 8, False, chunk(b"tRNS", struct.pack(">H", int(gray[2, 5])))), rgba(gray, np.where(gray == gray[2, 5], 0, 255).astype(np.uint8)), True)

with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr("index.json", json.dumps([[n, w.shape[1], w.shape[0]] for n, (_, w) in files.items()]))
    for n, (data, want) in files.items(): z.writestr(n, data); z.writestr(n + ".rgba", want.tobytes())
print(len(files), "files")
