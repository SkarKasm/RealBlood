# Gives meshes\RealBlood\drop.nif Dismembering Framework's dark spurt look: the effect shader of its
# BloodSplitRed spray particles (fluidsubsplatfilm.dds through the GradBlood palette) plus its alpha blend.
# usage: python -I drop_df_look.py <drop.nif (SSE layout)> <bloodsplitred.nif> <out.nif>
import struct, sys

def parse(path):
    d = open(path, 'rb').read()
    i = d.index(b'\n') + 1
    head0 = i
    i += 4 + 1 + 4
    nb, = struct.unpack_from('<I', d, i); i += 4
    i += 4                                   # bs version
    for _ in range(3): i += 1 + d[i]         # export strings
    hdr_fixed = d[:i]
    nt, = struct.unpack_from('<H', d, i); i += 2
    types = []
    for _ in range(nt):
        l, = struct.unpack_from('<I', d, i); i += 4; types.append(d[i:i + l]); i += l
    bt = list(struct.unpack_from('<%dH' % nb, d, i)); i += 2 * nb
    sz = list(struct.unpack_from('<%dI' % nb, d, i)); i += 4 * nb
    ns, ml = struct.unpack_from('<II', d, i); i += 8
    strs = []
    for _ in range(ns):
        l, = struct.unpack_from('<I', d, i); i += 4; strs.append(d[i:i + l]); i += l
    ng, = struct.unpack_from('<I', d, i); i += 4 + 4 * ng
    blocks = []
    for s in sz: blocks.append(bytearray(d[i:i + s])); i += s
    return hdr_fixed, nb, types, bt, blocks, strs, d[i:]

hdr, nb, types, bt, blocks, strs, footer = parse(sys.argv[1])
assert [types[b] for b in bt] == [b'BSFadeNode', b'BSTriShape', b'BSEffectShaderProperty'], [types[b] for b in bt]
_, _, dtypes, dbt, dblocks, _, _ = parse(sys.argv[2])
# the spray particles' shader (the one with no controller) and its alpha property
shader = next(bytearray(b) for t, b in zip(dbt, dblocks) if dtypes[t] == b'BSEffectShaderProperty' and b[8:12] == b'\xff\xff\xff\xff')
alpha = bytearray(next(b for t, b in zip(dbt, dblocks) if dtypes[t] == b'NiAlphaProperty'))
f1, f2 = struct.unpack_from('<II', shader, 12)
f1 &= ~(1 << 3)                       # no Vertex_Alpha: our drop has no vertex colours
f2 = (f2 & ~(1 << 5)) | (1 << 4)      # no Vertex_Colors; double sided
struct.pack_into('<II', shader, 12, f1, f2)
struct.pack_into('<B', alpha, 14, 10)  # alpha test threshold as DF's spray
tri = blocks[1]
struct.pack_into('<i', tri, 72 + 16 + 8, 3)   # BSTriShape alpha property ref -> block 3
types = [b'BSFadeNode', b'BSTriShape', b'BSEffectShaderProperty', b'NiAlphaProperty']
blocks = [blocks[0], tri, shader, alpha]
out = bytearray(hdr)
struct.pack_into('<I', out, out.index(b'\n') + 1 + 9, len(blocks))
out += struct.pack('<H', len(types))
for t in types: out += struct.pack('<I', len(t)) + t
out += struct.pack('<%dH' % len(blocks), 0, 1, 2, 3)
out += struct.pack('<%dI' % len(blocks), *map(len, blocks))
out += struct.pack('<II', len(strs), max(map(len, strs)))
for s in strs: out += struct.pack('<I', len(s)) + s
out += struct.pack('<I', 0)
for b in blocks: out += b
out += footer
open(sys.argv[3], 'wb').write(out)
print('flags %08X %08X, alpha %s, file %d bytes' % (f1, f2, alpha[12:15].hex(), len(out)))
