# Makes the insect (green) and Dwarven oil (black) versions of Real Blood's own art, the wall run, the drop
# models, and the texture sets for them in Real Blood.esp.
# usage: python -I blood_kinds.py <Real Blood mod folder> <output folder>
import os, struct, sys
src, out = sys.argv[1], sys.argv[2]
T = 'textures/RealBlood/'
# colour of a texel whose red blood brightness is 1 (from the ground blood: red 25, insect 22/31/4, oil 12/10/16)
KINDS = {'insect': (0.79, 1.10, 0.15), 'oil': (0.48, 0.40, 0.64)}

def rd(p): return open(os.path.join(src, p), 'rb').read()
def wr(p, b):
    q = os.path.join(out, p); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, 'wb').write(b); print(p, len(b))
def parts(d):
    assert d[:4] == b'DDS '
    h, w = struct.unpack_from('<II', d, 12); m = max(1, struct.unpack_from('<I', d, 28)[0]); o = 128
    bgra = True
    if d[84:88] == b'DX10':
        f, = struct.unpack_from('<I', d, 128); assert f in (28, 29, 87, 91), f; bgra = f in (87, 91); o = 148
    else:
        assert struct.unpack_from('<I', d, 88)[0] == 32; bgra = struct.unpack_from('<I', d, 92)[0] == 0xFF0000
    return w, h, m, o, bgra
def recolour(d, c, rgbscale=1.0):
    w, h, m, o, bgra = parts(d); b = bytearray(d)
    for i in range(o, len(b) - 3, 4):
        l = max(b[i], b[i + 1], b[i + 2]) * rgbscale
        r, g, bl = (min(255, int(l * k + 0.5)) for k in c)
        b[i], b[i + 1], b[i + 2] = (bl, g, r) if bgra else (r, g, bl)
    return bytes(b)
def wallrun(d):
    # the run texture is an endless stripe: give it a thin start at the top and a rounded bead at the bottom
    w, h, m, o, _ = parts(d); b = bytearray(d)
    def f(t):
        if t < 0.03: return 0.45 * (t / 0.03) ** 0.5
        if t < 0.75: return 0.45 + 0.15 * t / 0.75
        if t < 0.92:
            k = (t - 0.75) / 0.17; return 0.6 + 0.4 * k * k * (3 - 2 * k)
        if t < 0.985: return max(0.0, 1 - ((t - 0.92) / 0.065) ** 2) ** 0.5
        return 0.0
    for _ in range(m):
        for y in range(h):
            k = f((y + 0.5) / h); row = d[o + y * w * 4:o + (y + 1) * w * 4]
            for x in range(w):
                sx = int(w / 2 + (x + 0.5 - w / 2) / k) if k > 0.02 else -1
                p = o + (y * w + x) * 4
                if 0 <= sx < w: b[p:p + 4] = row[sx * 4:sx * 4 + 4]
                else: b[p + 3] = 0
        o += w * h * 4; w = max(1, w // 2); h = max(1, h // 2)
    return bytes(b)

wall = wallrun(rd(T + 'Runs/run.dds')); wr(T + 'Runs/wallrun.dds', wall)
for k, c in KINDS.items():
    for i in range(3): wr(T + f'Stains/stain{i}_{k}.dds', recolour(rd(T + f'Stains/stain{i}.dds'), c))
    wr(T + f'Pools/pool_{k}.dds', recolour(rd(T + 'Pools/pool.dds'), c))
    wr(T + f'Runs/wallrun_{k}.dds', recolour(wall, c))
# drops: a grey texture each (the plugin sets the colour), so their materials are never shared with the red drop's
nif = rd('meshes/RealBlood/drop.nif'); name = b'textures\\RealBlood\\Drop\\drop.dds'; assert nif.count(name) == 1
for i in (1, 2):
    wr(T + f'Drop/dro{i}.dds', recolour(rd(T + 'Drop/drop.dds'), (1, 1, 1)))
    wr(f'meshes/RealBlood/drop{i}.nif', nif.replace(name, name.replace(b'drop.dds', b'dro%d.dds' % i)))

# the plugin: texture sets 811..81B
esp = bytearray(rd('Real Blood.esp')); o = 24 + struct.unpack_from('<I', esp, 4)[0]
assert esp[o:o + 4] == b'GRUP' and esp[o + 8:o + 12] == b'TXST'
gs, = struct.unpack_from('<I', esp, o + 4); recs = {}; p = o + 24
while p < o + gs:
    s, = struct.unpack_from('<I', esp, p + 4); f, = struct.unpack_from('<I', esp, p + 12); recs[f & 0xFFF] = bytes(esp[p:p + 24 + s]); p += 24 + s
assert 0x811 not in recs, 'already added'
def sub(k, v): return k + struct.pack('<H', len(v)) + v
def clone(base, fid, edid, tx0, tx1):
    r = recs[base]; q = 24; body = b''
    while q < len(r):
        k = r[q:q + 4]; n, = struct.unpack_from('<H', r, q + 4); v = r[q + 6:q + 6 + n]; q += 6 + n
        if k == b'EDID': v = edid.encode() + b'\0'
        if k == b'TX00': v = tx0.encode() + b'\0'
        if k == b'TX01': v = tx1.encode() + b'\0'
        if k == b'DODT': v = v[:29] + b'\x0a' + v[30:]     # alpha blending, one picture (no subtextures)
        body += sub(k, v)
    return b'TXST' + struct.pack('<III', len(body), struct.unpack_from('<I', r, 8)[0], 0x01000000 | fid) + r[16:24] + body
new = []; fid = 0x811
for k in KINDS:
    K = k.capitalize()
    for i in range(3): new.append(clone(0x80E + i, fid, f'RB_Stain{i}_{K}_TS', f'RealBlood\\Stains\\stain{i}_{k}.dds', f'RealBlood\\Stains\\stain{i}_n.dds')); fid += 1
    new.append(clone(0x80A, fid, f'RB_BloodPool_{K}_TS', f'RealBlood\\Pools\\pool_{k}.dds', 'RealBlood\\Pools\\pool_n.dds')); fid += 1
for k in ('', '_insect', '_oil'):
    new.append(clone(0x809, fid, 'RB_WallRun' + k.replace('_', '_').title() + '_TS', f'RealBlood\\Runs\\wallrun{k}.dds', 'RealBlood\\Runs\\run_n.dds')); fid += 1
add = b''.join(new); esp[o + gs:o + gs] = add; struct.pack_into('<I', esp, o + 4, gs + len(add))
assert esp[24:28] == b'HEDR'; n, = struct.unpack_from('<I', esp, 34); struct.pack_into('<II', esp, 34, n + len(new), fid)
wr('Real Blood.esp', bytes(esp)); print('records', n, '->', n + len(new), 'next id %X' % fid)
