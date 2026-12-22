# Rewrites meshes\RealBlood\drop.nif with Skyrim SE vertex layout.
# SSE BSTriShape (stream 100) always stores positions as float32; the original file used FO4-style
# half floats (stride 20), so the game read garbage positions and the drop never showed.
# usage: python -I fix_drop_nif.py <in.nif> <out.nif>
import struct, sys, math

d = open(sys.argv[1], 'rb').read()
hdr_blocksizes = 182 - 8 - 4 * 3 - 0  # unused, sizes are found below
TRI = 266                                  # BSTriShape block start (BSFadeNode is 84 bytes from 182)
o = TRI + 100                              # after NiAVObject (72) + bound (16) + skin/shader/alpha refs (12)
desc, = struct.unpack_from('<Q', d, o)
ntri, nv, dsize = struct.unpack_from('<HHI', d, o + 8)
assert desc & 0xF == 5 and nv == 42 and ntri == 80, hex(desc)
v0 = o + 16
verts = []
for i in range(nv):
    p = v0 + 20 * i
    x, y, z, bx = struct.unpack_from('<4e', d, p)
    uv = d[p + 8:p + 12]
    n = d[p + 12:p + 16]
    t = d[p + 16:p + 20]
    verts.append((x, y, z, bx, uv, n, t))
tris = d[v0 + 20 * nv: v0 + 20 * nv + 6 * ntri]
after = v0 + 20 * nv + 6 * ntri          # particle data size (uint) follows
assert struct.unpack_from('<I', d, after)[0] == 0

# bounding sphere around the real vertices
cx = sum(v[0] for v in verts) / nv; cy = sum(v[1] for v in verts) / nv; cz = sum(v[2] for v in verts) / nv
r = max(math.dist((cx, cy, cz), v[:3]) for v in verts) * 1.02

newdesc = 0x07 | (4 << 8) | (5 << 16) | (6 << 20) | (0x1B << 44)   # stride 28: pos f32x3+bitX f32, uv, normal, tangent
vdata = b''.join(struct.pack('<4f', v[0], v[1], v[2], v[3]) + v[4] + v[5] + v[6] for v in verts)
tri_block = bytearray(d[TRI:TRI + 72])
tri_block += struct.pack('<4f', cx, cy, cz, r)
tri_block += d[TRI + 88:TRI + 100]
tri_block += struct.pack('<QHHI', newdesc, ntri, nv, len(vdata) + len(tris))
tri_block += vdata + tris + struct.pack('<I', 0)

out = bytearray(d[:TRI]) + tri_block + d[after + 4:]
# block size table: 3 uint32 right before the string table (num strings = 2 follows)
sizes_at = d.index(struct.pack('<III', 84, 1440, 120))
struct.pack_into('<I', out, sizes_at + 4, len(tri_block))
open(sys.argv[2], 'wb').write(out)
print('stride 28, verts', nv, 'tris', ntri, 'bound', (round(cx, 2), round(cy, 2), round(cz, 2), round(r, 2)), 'block', len(tri_block), 'file', len(out))
