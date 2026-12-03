"""Minimal pure-Python Parquet reader (no pyarrow needed). Supports: data page v1/v2,
PLAIN / dictionary / RLE encodings, snappy / gzip / uncompressed, flat columns and one
level of list<struct> nesting. Fallback only: use pandas.read_parquet when pyarrow exists."""
import struct, zlib

# ---------- thrift compact ----------
def _varint(b, p):
    r = 0; s = 0
    while True:
        c = b[p]; p += 1
        r |= (c & 0x7F) << s
        if c < 0x80: return r, p
        s += 7
def _zz(n): return (n >> 1) ^ -(n & 1)
def _tval(b, p, t):
    if t == 1: return True, p
    if t == 2: return False, p
    if t == 3: return b[p], p + 1
    if t in (4, 5, 6):
        v, p = _varint(b, p); return _zz(v), p
    if t == 7: return struct.unpack_from('<d', b, p)[0], p + 8
    if t == 8:
        n, p = _varint(b, p); return bytes(b[p:p + n]), p + n
    if t in (9, 10):
        h = b[p]; p += 1; n = h >> 4; et = h & 15
        if n == 15: n, p = _varint(b, p)
        out = []
        for _ in range(n):
            if et in (1, 2): v = b[p] == 1; p += 1
            else: v, p = _tval(b, p, et)
            out.append(v)
        return out, p
    if t == 12: return _tstruct(b, p)
    raise ValueError('thrift type %d' % t)
def _tstruct(b, p):
    d = {}; fid = 0
    while True:
        h = b[p]; p += 1
        if h == 0: return d, p
        delta = h >> 4; t = h & 15
        if delta: fid += delta
        else:
            v, p = _varint(b, p); fid = _zz(v)
        d[fid], p = _tval(b, p, t)

# ---------- snappy ----------
def snappy(b):
    n, p = _varint(b, 0); out = bytearray(); L = len(b)
    while p < L:
        c = b[p]; p += 1; t = c & 3
        if t == 0:
            ln = c >> 2
            if ln >= 60:
                k = ln - 59; ln = int.from_bytes(b[p:p + k], 'little'); p += k
            ln += 1; out += b[p:p + ln]; p += ln
        else:
            if t == 1:
                ln = ((c >> 2) & 7) + 4; off = ((c >> 5) << 8) | b[p]; p += 1
            elif t == 2:
                ln = (c >> 2) + 1; off = b[p] | (b[p + 1] << 8); p += 2
            else:
                ln = (c >> 2) + 1; off = int.from_bytes(b[p:p + 4], 'little'); p += 4
            s = len(out) - off
            if off >= ln: out += out[s:s + ln]
            else:
                for i in range(ln): out.append(out[s + i])
    assert len(out) == n
    return bytes(out)
def _decomp(codec, b, usize):
    if codec == 0: return bytes(b)
    if codec == 1: return snappy(b)
    if codec == 2: return zlib.decompress(b, 31)
    if codec == 6: return _zstd(b, usize)
    raise ValueError('unsupported codec %d' % codec)

_Z = None
def _zstd(b, usize):
    global _Z
    b = bytes(b)
    try:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(b, max_output_size=max(usize, 1))
    except ImportError: pass
    import ctypes, ctypes.util
    if _Z is None:
        _Z = ctypes.CDLL(ctypes.util.find_library('zstd') or 'libzstd.so.1')
        _Z.ZSTD_decompress.restype = ctypes.c_size_t
        _Z.ZSTD_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _Z.ZSTD_isError.argtypes = [ctypes.c_size_t]
    dst = ctypes.create_string_buffer(max(usize, 1))
    n = _Z.ZSTD_decompress(dst, usize, b, len(b))
    if _Z.ZSTD_isError(n): raise ValueError('zstd error')
    return dst.raw[:n]

# ---------- RLE / bit-packed hybrid ----------
def _hybrid(b, p, end, bw, n):
    out = []; nb = (bw + 7) // 8; mask = (1 << bw) - 1
    while len(out) < n and p < end:
        h, p = _varint(b, p)
        if h & 1:
            g = h >> 1
            for _ in range(g):
                v = int.from_bytes(b[p:p + bw], 'little'); p += bw
                for i in range(8): out.append((v >> (i * bw)) & mask)
        else:
            v = int.from_bytes(b[p:p + nb], 'little'); p += nb
            out.extend([v] * (h >> 1))
    del out[n:]
    return out
def _plain(b, p, typ, n):
    if typ == 1: return list(struct.unpack_from('<%di' % n, b, p))
    if typ == 2: return list(struct.unpack_from('<%dq' % n, b, p))
    if typ == 4: return list(struct.unpack_from('<%df' % n, b, p))
    if typ == 5: return list(struct.unpack_from('<%dd' % n, b, p))
    if typ == 0: return [bool((b[p + i // 8] >> (i % 8)) & 1) for i in range(n)]
    if typ == 6:
        out = []
        for _ in range(n):
            ln = struct.unpack_from('<I', b, p)[0]; p += 4
            out.append(b[p:p + ln]); p += ln
        return out
    raise ValueError('type %d' % typ)

def read_meta(buf):
    assert buf[:4] == b'PAR1' and buf[-4:] == b'PAR1'
    n = struct.unpack('<I', buf[-8:-4])[0]
    fm, _ = _tstruct(buf, len(buf) - 8 - n)
    return fm
def schema_leaves(fm):
    """-> list of (path tuple, type, max_def, max_rep, is_utf8)"""
    els = fm[2]; leaves = []; i = [1]
    def walk(path, d, r):
        e = els[i[0]]; i[0] += 1
        rep = e.get(3, 0); d2 = d + (rep != 0); r2 = r + (rep == 2)
        name = e[4].decode(); nch = e.get(5, 0)
        if nch:
            for _ in range(nch): walk(path + (name,), d2, r2)
        else:
            leaves.append((path + (name,), e[1], d2, r2, e.get(6) == 0 or (10 in e and 1 in e[10])))
    for _ in range(els[0].get(5, 0)): walk((), 0, 0)
    return leaves

def read_column(buf, cm, typ, max_def, max_rep, utf8):
    p = cm.get(11) or cm[9]; total = cm[5]; codec = cm[4]
    dic = None; vals = []; defs = []; reps = []; seen = 0
    while seen < total:
        ph, p = _tstruct(buf, p)
        csize = ph[3]; raw = buf[p:p + csize]; p += csize
        if ph[1] == 2:
            d = _decomp(codec, raw, ph[2]); dic = _plain(d, 0, typ, ph[7][1])
            continue
        if ph[1] == 0:
            h = ph[5]; n = h[1]; enc = h[2]; d = _decomp(codec, raw, ph[2]); q = 0
            rl = dl = None
            if max_rep:
                ln = struct.unpack_from('<I', d, q)[0]; q += 4
                rl = _hybrid(d, q, q + ln, max_rep.bit_length(), n); q += ln
            if max_def:
                ln = struct.unpack_from('<I', d, q)[0]; q += 4
                dl = _hybrid(d, q, q + ln, max_def.bit_length(), n); q += ln
        elif ph[1] == 3:
            h = ph[8]; n = h[1]; enc = h[4]; dlen = h[5]; rlen = h[6]; q = 0
            rl = _hybrid(raw, 0, rlen, max_rep.bit_length(), n) if max_rep else None
            dl = _hybrid(raw, rlen, rlen + dlen, max_def.bit_length(), n) if max_def else None
            body = raw[rlen + dlen:]
            d = _decomp(codec, body, ph[2] - rlen - dlen) if h.get(7, True) else bytes(body)
        else:
            continue
        seen += n
        nn = n if dl is None else sum(1 for x in dl if x == max_def)
        if enc in (2, 8):
            bw = d[q]; idx = _hybrid(d, q + 1, len(d), bw, nn) if bw else [0] * nn
            v = [dic[i] for i in idx]
        elif enc == 0: v = _plain(d, q, typ, nn)
        elif enc == 3 and typ == 0:
            ln = struct.unpack_from('<I', d, q)[0]; v = [bool(x) for x in _hybrid(d, q + 4, q + 4 + ln, 1, nn)]
        else: raise ValueError('encoding %d' % enc)
        vals += v
        defs += dl if dl is not None else [max_def] * n
        if rl is not None: reps += rl
    if typ == 6 and utf8: vals = [x.decode('utf-8') for x in vals]
    return vals, defs, reps

def read_table(path):
    """-> (dict col -> list, key_value_metadata dict). Nested list<struct> columns come back
    as list of list-of-dict (None for null list)."""
    buf = open(path, 'rb').read(); fm = read_meta(buf); leaves = schema_leaves(fm)
    cols = {}
    for rg in fm[4]:
        for cc, (path_, typ, md, mr, utf8) in zip(rg[1], leaves):
            vals, defs, reps = read_column(buf, cc[3], typ, md, mr, utf8)
            if mr == 0:
                it = iter(vals)
                out = [next(it) if d == md else None for d in defs]
                cols.setdefault(path_[0], []).extend(out)
            else:
                top = path_[0]; fld = path_[-1]
                rows = cols.setdefault(('__nested__', top), {}).setdefault(fld, [])
                it = iter(vals)
                for d, r in zip(defs, reps):
                    if r == 0:
                        rows.append(None if d == 0 else [])
                        if d <= 1: continue
                    rows[-1].append(next(it) if d == md else None)
    for k in [k for k in cols if isinstance(k, tuple)]:
        f = cols.pop(k); names = list(f); n = len(f[names[0]])
        cols[k[1]] = [None if f[names[0]][i] is None else
                      [dict(zip(names, t)) for t in zip(*(f[nm][i] for nm in names))] for i in range(n)]
    kv = {x[1].decode(): x.get(2, b'') for x in fm.get(5, [])}
    return cols, kv, fm
