// Real Blood - offline voxel gore tool (milestone 1 of docs/VOXEL_GORE_SKYRIM_PLAN.md).
// Copyright (C) 2026 Real Blood contributors. GPL v3 (see LICENSE). Voxel core: Brutally RealRTCW VR's gorecore.
//
// Reads a body piece dumped by Real Blood (bDumpGore=1: SKSE\RealBlood_gore<N>.bin: the piece in its rest
// pose with its bones, the hit, and the blade's last half second), voxelises it, carves the sword's cut
// along the blade's real sweep, builds the wound walls, and writes:
//   <out>_skin.obj   the skin with the cut taken out
//   <out>_walls.obj  the wound walls (vertex colours by depth: the gore layers' depth colour)
//   <out>_front.ppm / <out>_side.ppm   software renders: straight at the cut and at a slant
// Usage: gore_offline <dump.bin> <out prefix>      gore_offline --test <out prefix>
//        gore_offline --slash <dump.bin | mesh.obj | test> <out prefix> [half width] [depth] [dent]   (game units)
//   --slash: the cut as the game draws it (src/gore/cutmesh.h), checked from outside with thousands of rays
#include "../../src/gore/cutmesh.h"
#include "../../src/gore/slash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using gore::V3;
using rbgore::Sample;
using rbgore::AnchorSweep;
using rbgore::BoneRadius;
using rbgore::CarveSweep;
using rbgore::ClosestOnTri;
using rbgore::SkinCut;
using rbgore::SlitAlong;
using gore::cross;
using gore::dot;
using gore::len;
using gore::norm;

namespace
{
	constexpr float kUnitsPerMetre = 70.f;   // Skyrim: about 70 units a metre

	struct Bone { std::string name; V3 joint; int parent; };
	struct Dump
	{
		std::vector<V3> pos, nrm;
		std::vector<std::array<std::uint16_t, 4>> bone;
		std::vector<std::array<float, 4>> w;
		std::vector<std::uint32_t> idx;
		std::vector<Bone> bones;
		int tri = -1; V3 bary{}, hit{}, dir{}, normal{}; float speed = 0;
		std::vector<Sample> blade;
		bool isBlade = true, heavy = false;
		std::string why, piece;
	};

	bool Read(const char* path, Dump& d)
	{
		std::ifstream f(path, std::ios::binary);
		if (!f) return false;
		char magic[4];
		f.read(magic, 4);
		std::uint32_t ver = 0, nv = 0, nt = 0, nb = 0;
		f.read(reinterpret_cast<char*>(&ver), 4);
		if (std::memcmp(magic, "RBGD", 4) != 0 || ver != 1) return false;
		f.read(reinterpret_cast<char*>(&nv), 4); f.read(reinterpret_cast<char*>(&nt), 4); f.read(reinterpret_cast<char*>(&nb), 4);
		d.pos.resize(nv); d.nrm.resize(nv); d.bone.resize(nv); d.w.resize(nv); d.idx.resize(std::size_t(nt) * 3);
		f.read(reinterpret_cast<char*>(d.pos.data()), nv * 12);
		f.read(reinterpret_cast<char*>(d.nrm.data()), nv * 12);
		f.read(reinterpret_cast<char*>(d.bone.data()), nv * 8);
		f.read(reinterpret_cast<char*>(d.w.data()), nv * 16);
		f.read(reinterpret_cast<char*>(d.idx.data()), std::streamsize(d.idx.size() * 4));
		for (std::uint32_t i = 0; i < nb; ++i) {
			char name[64]; Bone b;
			f.read(name, 64); name[63] = 0;
			b.name = name;
			f.read(reinterpret_cast<char*>(&b.joint), 12);
			f.read(reinterpret_cast<char*>(&b.parent), 4);
			d.bones.push_back(b);
		}
		f.read(reinterpret_cast<char*>(&d.tri), 4);
		f.read(reinterpret_cast<char*>(&d.bary), 12);
		f.read(reinterpret_cast<char*>(&d.hit), 12);
		f.read(reinterpret_cast<char*>(&d.dir), 12);
		f.read(reinterpret_cast<char*>(&d.normal), 12);
		f.read(reinterpret_cast<char*>(&d.speed), 4);
		std::uint32_t ns = 0;
		f.read(reinterpret_cast<char*>(&ns), 4);
		for (std::uint32_t i = 0; i < ns && f; ++i) {
			Sample s;
			f.read(reinterpret_cast<char*>(&s.t), 4);
			f.read(reinterpret_cast<char*>(&s.grip), 12);
			f.read(reinterpret_cast<char*>(&s.tip), 12);
			d.blade.push_back(s);
		}
		std::uint8_t fl[2] = { 1, 0 };
		f.read(reinterpret_cast<char*>(fl), 2);
		d.isBlade = fl[0] != 0; d.heavy = fl[1] != 0;
		char why[32] = {}, piece[64] = {};
		f.read(why, 32); f.read(piece, 64); why[31] = 0; piece[63] = 0;
		d.why = why; d.piece = piece;
		return bool(f) || f.eof();
	}

	// A built-in test limb (a forearm-sized cylinder with a bone), struck by a sideways swing
	void MakeTest(Dump& d)
	{
		const int ring = 32, rows = 40;
		const float R = 4.5f, Lh = 20.f;   // game units (about 6.4 cm radius, 57 cm long)
		for (int r = 0; r <= rows; ++r)
			for (int k = 0; k < ring; ++k) {
				const float a = 6.2831853f * k / ring, z = -Lh + 2.f * Lh * r / rows;
				d.pos.push_back(V3{ R * std::cos(a), R * std::sin(a), z });
				d.nrm.push_back(V3{ std::cos(a), std::sin(a), 0 });
				d.bone.push_back({ 0, 0, 0, 0 });
				d.w.push_back({ 1, 0, 0, 0 });
			}
		for (int r = 0; r < rows; ++r)
			for (int k = 0; k < ring; ++k) {
				const std::uint32_t a = r * ring + k, b = r * ring + (k + 1) % ring, c = a + ring, e = b + ring;
				d.idx.insert(d.idx.end(), { a, b, e, a, e, c });
			}
		for (int cap = 0; cap < 2; ++cap) {   // end caps
			const std::uint32_t c0 = std::uint32_t(d.pos.size());
			d.pos.push_back(V3{ 0, 0, cap ? Lh : -Lh }); d.nrm.push_back(V3{ 0, 0, cap ? 1.f : -1.f });
			d.bone.push_back({ 0, 0, 0, 0 }); d.w.push_back({ 1, 0, 0, 0 });
			const std::uint32_t row = cap ? rows * ring : 0;
			for (int k = 0; k < ring; ++k) {
				const std::uint32_t a = row + k, b = row + (k + 1) % ring;
				if (cap) d.idx.insert(d.idx.end(), { c0, a, b }); else d.idx.insert(d.idx.end(), { c0, b, a });
			}
		}
		d.bones = { { "NPC L Forearm [LLar]", V3{ 0, 0, -Lh }, -1 }, { "NPC L Hand [LHnd]", V3{ 0, 0, Lh }, 0 } };
		d.hit = V3{ R, 0, 2.f };
		d.normal = V3{ 1, 0, 0 };
		d.dir = norm(V3{ -0.6f, 0.75f, -0.25f });
		d.speed = 400;
		// a swing that crosses the limb at a slant: the blade (grip -> tip) moves sideways and a little down
		for (int i = 0; i < 6; ++i) {
			const float t = -0.1f + 0.02f * i, y = -16.f + 6.f * i;
			const V3 grip{ 30.f, y, 10.f - 1.2f * i }, tip{ -2.f, y + 2.f, 4.f - 1.2f * i };
			d.blade.push_back(Sample{ t, grip, tip });
		}
		d.why = "test";
		d.piece = "test limb";
	}

	// (old preview test, unused)
	[[maybe_unused]] bool SkinGone(const gore::VoxelBody& vb, V3 p, V3 n)
	{
		const V3 q = p - n * (vb.cell * 0.6f);
		const int x = int(std::floor((q.x - vb.origin.x) / vb.cell)), y = int(std::floor((q.y - vb.origin.y) / vb.cell)),
				  z = int(std::floor((q.z - vb.origin.z) / vb.cell));
		return vb.in(x, y, z) && vb.state[vb.id(x, y, z)] == gore::CARVED;
	}

	V3 DepthColour(std::uint8_t dcm)
	{
		// the gore layers' depth colour: a thin pink-red layer at the surface, dark muscle deeper, bone white
		if (dcm == 255) return V3{ 0.85f, 0.78f, 0.66f };
		const float t1 = std::min(1.f, dcm / 2.f), t2 = std::min(1.f, dcm / 8.f);
		const V3 skin{ 0.72f, 0.30f, 0.28f }, mid{ 0.50f, 0.07f, 0.06f }, deep{ 0.28f, 0.02f, 0.02f };
		const V3 a = skin + (mid - skin) * t1;
		return a + (deep - a) * t2;
	}

	struct Img
	{
		int W, H;
		std::vector<float> z;
		std::vector<std::uint8_t> rgb;
		Img(int w, int h) : W(w), H(h), z(std::size_t(w) * h, 1e30f), rgb(std::size_t(w) * h * 3, 40) {}
		void Save(const std::string& path) const
		{
			std::ofstream f(path, std::ios::binary);
			f << "P6\n" << W << " " << H << "\n255\n";
			f.write(reinterpret_cast<const char*>(rgb.data()), std::streamsize(rgb.size()));
		}
	};

	// a camera looking at 'at' from 'eye'; triangles flat-shaded with a light from the camera's upper left
	void Render(Img& img, V3 eye, V3 at, V3 upHint, float fovScale, const std::vector<V3>& P, const std::vector<std::uint32_t>& I,
		const std::vector<V3>& col)
	{
		const V3 f = norm(at - eye);
		V3 r = norm(cross(f, upHint));
		if (len(r) < 0.5f) r = norm(cross(f, V3{ 1, 0, 0 }));
		const V3 u = cross(r, f);
		const V3 L = norm(f * -1.f + u * 0.6f - r * 0.4f);
		auto proj = [&](V3 p, float& sx, float& sy, float& sz) {
			const V3 d = p - eye;
			sz = dot(d, f);
			const float k = img.H * 0.5f / (fovScale * std::max(sz, 1e-4f));
			sx = img.W * 0.5f + dot(d, r) * k;
			sy = img.H * 0.5f - dot(d, u) * k;
		};
		for (std::size_t t = 0; t + 2 < I.size(); t += 3) {
			const V3 a = P[I[t]], b = P[I[t + 1]], c = P[I[t + 2]];
			V3 n = norm(cross(b - a, c - a));
			if (dot(n, eye - a) < 0) n = n * -1.f;
			const float sh = 0.35f + 0.65f * std::max(0.f, dot(n, L));
			const V3 cc = (col[I[t]] + col[I[t + 1]] + col[I[t + 2]]) * (1.f / 3.f) * sh;
			float x[3], y[3], z[3];
			proj(a, x[0], y[0], z[0]); proj(b, x[1], y[1], z[1]); proj(c, x[2], y[2], z[2]);
			if (z[0] <= 0 || z[1] <= 0 || z[2] <= 0) continue;
			const int x0 = std::max(0, int(std::floor(std::min({ x[0], x[1], x[2] })))), x1 = std::min(img.W - 1, int(std::ceil(std::max({ x[0], x[1], x[2] }))));
			const int y0 = std::max(0, int(std::floor(std::min({ y[0], y[1], y[2] })))), y1 = std::min(img.H - 1, int(std::ceil(std::max({ y[0], y[1], y[2] }))));
			const float den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]);
			if (std::fabs(den) < 1e-9f) continue;
			for (int py = y0; py <= y1; ++py)
				for (int px = x0; px <= x1; ++px) {
					const float fx = px + 0.5f, fy = py + 0.5f;
					const float w0 = ((y[1] - y[2]) * (fx - x[2]) + (x[2] - x[1]) * (fy - y[2])) / den;
					const float w1 = ((y[2] - y[0]) * (fx - x[2]) + (x[0] - x[2]) * (fy - y[2])) / den;
					const float w2 = 1.f - w0 - w1;
					if (w0 < 0 || w1 < 0 || w2 < 0) continue;
					const float zz = w0 * z[0] + w1 * z[1] + w2 * z[2];
					const std::size_t o = std::size_t(py) * img.W + px;
					if (zz >= img.z[o]) continue;
					img.z[o] = zz;
					img.rgb[o * 3] = std::uint8_t(std::clamp(cc.x, 0.f, 1.f) * 255.f);
					img.rgb[o * 3 + 1] = std::uint8_t(std::clamp(cc.y, 0.f, 1.f) * 255.f);
					img.rgb[o * 3 + 2] = std::uint8_t(std::clamp(cc.z, 0.f, 1.f) * 255.f);
				}
		}
	}

	void WriteObj(const std::string& path, const std::vector<V3>& P, const std::vector<std::uint32_t>& I, const std::vector<V3>* col)
	{
		std::ofstream f(path);
		for (std::size_t v = 0; v < P.size(); ++v) {
			f << "v " << P[v].x << " " << P[v].y << " " << P[v].z;
			if (col) f << " " << (*col)[v].x << " " << (*col)[v].y << " " << (*col)[v].z;
			f << "\n";
		}
		for (std::size_t t = 0; t + 2 < I.size(); t += 3) f << "f " << I[t] + 1 << " " << I[t + 1] + 1 << " " << I[t + 2] + 1 << "\n";
	}
}

namespace
{
	// ---- --slash: what RealBlood.dll draws ----
	bool ReadObj(const char* path, Dump& d)
	{
		std::ifstream f(path);
		if (!f) return false;
		std::string line;
		while (std::getline(f, line)) {
			V3 p;
			unsigned a, b, c;
			if (std::sscanf(line.c_str(), "v %f %f %f", &p.x, &p.y, &p.z) == 3) d.pos.push_back(p * kUnitsPerMetre);
			else if (std::sscanf(line.c_str(), "f %u %u %u", &a, &b, &c) == 3) d.idx.insert(d.idx.end(), { a - 1, b - 1, c - 1 });
		}
		d.nrm.assign(d.pos.size(), V3{ 0, 0, 0 });
		for (std::size_t t = 0; t + 2 < d.idx.size(); t += 3) {
			const V3 n = cross(d.pos[d.idx[t + 1]] - d.pos[d.idx[t]], d.pos[d.idx[t + 2]] - d.pos[d.idx[t]]);
			for (int k = 0; k < 3; ++k) d.nrm[d.idx[t + k]] = d.nrm[d.idx[t + k]] + n;
		}
		for (auto& n : d.nrm) n = norm(n);
		d.piece = path;
		return !d.pos.empty() && !d.idx.empty();
	}

	struct Near { std::uint32_t tri; V3 p, n; float gap; };
	Near NearestSkin(const Dump& d, V3 q)
	{
		Near best{ 0, {}, {}, 1e9f };
		for (std::uint32_t t = 0; t < d.idx.size() / 3; ++t) {
			const V3 a = d.pos[d.idx[t * 3]], b = d.pos[d.idx[t * 3 + 1]], c = d.pos[d.idx[t * 3 + 2]];
			const V3 p = ClosestOnTri(q, a, b, c);
			if (const float g = len(p - q); g < best.gap) {
				const float w0 = len(cross(b - p, c - p)), w1 = len(cross(c - p, a - p)), w2 = len(cross(a - p, b - p));
				best = { t, p, norm(d.nrm[d.idx[t * 3]] * w0 + d.nrm[d.idx[t * 3 + 1]] * w1 + d.nrm[d.idx[t * 3 + 2]] * w2), g };
			}
		}
		return best;
	}

	// Skins with model-space normal maps carry no normals: worked out from the triangles, corners at the same place
	// sharing one, as RealBlood.dll does (RestNormals in BodyCuts.inl). True when it had to.
	bool FillNormals(Dump& d)
	{
		std::size_t have = 0;
		for (auto& n : d.nrm) have += len(n) > 0.5f;
		if (have * 10 >= d.nrm.size() * 9) return false;
		std::map<std::array<float, 3>, std::uint32_t> at;
		std::vector<std::uint32_t> weld(d.pos.size());
		for (std::uint32_t v = 0; v < d.pos.size(); ++v) weld[v] = at.try_emplace({ d.pos[v].x, d.pos[v].y, d.pos[v].z }, v).first->second;
		std::fill(d.nrm.begin(), d.nrm.end(), V3{ 0, 0, 0 });
		for (std::size_t t = 0; t + 2 < d.idx.size(); t += 3) {
			const V3 n = cross(d.pos[d.idx[t + 1]] - d.pos[d.idx[t]], d.pos[d.idx[t + 2]] - d.pos[d.idx[t]]);
			for (int k = 0; k < 3; ++k) { auto& q = d.nrm[weld[d.idx[t + k]]]; q = q + n; }
		}
		for (std::size_t v = 0; v < d.nrm.size(); ++v) d.nrm[v] = weld[v] == v ? norm(d.nrm[v]) : d.nrm[weld[v]];
		return true;
	}

	int Slash(Dump& d, const std::string& out, float half, float depth, float dent)
	{
		using namespace rbgore;
		if (FillNormals(d)) std::printf("the piece carries no normals: worked out from its triangles\n");
		std::printf("'%s': %zu verts, %zu tris\n", d.piece.c_str(), d.pos.size(), d.idx.size() / 3);
		// walked along the skin from the hit both ways, as the game does (8 steps a side, a slight bend)
		const float reach = 0.27f * 40.f;
		const Near hit = NearestSkin(d, d.hit);
		V3 along = norm(d.dir - hit.n * dot(d.dir, hit.n));
		std::vector<cut::Point> side[2];
		for (int s = 0; s < 2; ++s) {
			V3 p = hit.p, n = hit.n, h = along;
			for (int i = 1; i <= 8; ++i) {
				h = norm(h - n * dot(h, n));
				const Near q = NearestSkin(d, p + h * ((s ? -1.f : 1.f) * reach / 8.f));
				if (q.gap > 2.5f) break;
				p = q.p; n = q.n;
				side[s].push_back({ p, n, 0, 0 });
			}
		}
		std::vector<cut::Point> line(side[1].rbegin(), side[1].rend());
		line.push_back({ hit.p, hit.n, 0, 0 });
		line.insert(line.end(), side[0].begin(), side[0].end());
		for (std::size_t i = 0; i < line.size(); ++i) {
			const float u = float(i) / float(line.size() - 1);
			const float prof = std::pow(std::max(0.f, std::sin(3.14159f * std::pow(u, 0.9f))), 0.8f);
			line[i].w = half * prof;
			line[i].d = depth * std::sqrt(prof);
		}
		const cut::MeshView m{ d.pos.data(), d.nrm.data(), d.pos.size(), d.idx.data(), d.idx.size() / 3 };
		{
			std::vector<std::uint32_t> all(m.tris);
			for (std::uint32_t t = 0; t < m.tris; ++t) all[t] = t;
			const std::size_t walked = line.size();
			line = cut::Stroke(line, side[1].size(), m, all);
			if (line.size() != walked) std::printf("the line meets an edge or a fold: %zu of its %zu points kept\n", line.size(), walked);
			if (line.empty()) { std::printf("too short to open: painted only\n"); return 0; }
			cut::Fit(line, m, all, 20.f);
		}
		std::vector<cut::Cut> cuts;
		if (dent <= 0.f || half > 0.f) cuts.push_back(cut::Shape(line, 7));
		std::vector<cut::Dent> dents;
		if (dent > 0.f) dents.push_back({ hit.p, hit.n, 4.5f, dent });
		const cut::Result r = cut::Build(m, cuts, dents);

		float length = 0.f, deep = 0.f;
		if (!cuts.empty())
			for (std::size_t i = 0; i < cuts[0].pts.size(); ++i) {
				if (i) length += len(cuts[0].pts[i].p - cuts[0].pts[i - 1].p);
				deep = std::max(deep, cuts[0].pts[i].d);
			}
		std::printf("cut: %.1f units (%.1f cm) long, up to %.2f units (%.1f mm) wide, %.2f units deep; %zu triangles reworked into %zu, walls %zu\n",
			length, length / 0.7f, 2.f * half, 2.f * half / 0.07f, deep, r.gone.size(), r.skin.size() / 3, r.walls.size() / 3);

		// everything as the game draws it
		std::vector<V3> P, C;
		std::vector<std::uint32_t> I;
		std::size_t g = 0;
		for (std::uint32_t t = 0; t < m.tris; ++t) {
			if (g < r.gone.size() && r.gone[g] == t) { ++g; continue; }
			for (int k = 0; k < 3; ++k) { P.push_back(d.pos[d.idx[t * 3 + k]]); C.push_back(V3{ 0.80f, 0.62f, 0.52f }); }
		}
		const std::size_t madeAt = P.size() / 3;
		for (auto& v : r.skin) { P.push_back(v.pos); C.push_back(V3{ 0.80f, 0.62f, 0.52f }); }
		const std::size_t wallAt = P.size() / 3;
		for (auto& v : r.walls) {
			P.push_back(v.pos);
			const float t = std::clamp(v.u / 1.2f, 0.f, 1.f);
			C.push_back(V3{ 0.16f, 0.012f, 0.012f } * (1.f - t) + V3{ 0.045f, 0.003f, 0.004f } * t);
		}
		for (std::uint32_t i = 0; i < P.size(); ++i) I.push_back(i);

		// rays from outside into the opening, up to 60 degrees off straight across the cut and 30 along it: each must end on the front of a wall or
		// of the skin. A miss or the back of a face is a hole you could see through.
		int bad = 0;
		if (!cuts.empty()) {
			std::vector<std::uint32_t> close;
			for (std::uint32_t t = 0; t < P.size() / 3; ++t) if (len(P[t * 3] - hit.p) < reach * 1.4f + 6.f) close.push_back(t);
			std::uint32_t rs = 12345;
			auto rnd = [&] { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return float(rs % 100000u) / 100000.f; };
			int wall = 0, skin = 0, back = 0, miss = 0, other = 0, bWall = 0, bCut = 0, bWhole = 0;
			float bDeep = 0.f;
			const auto& cp = cuts[0].pts;
			const float wind = [&] { const auto t = hit.tri; return dot(cross(d.pos[d.idx[t * 3 + 1]] - d.pos[d.idx[t * 3]], d.pos[d.idx[t * 3 + 2]] - d.pos[d.idx[t * 3]]), hit.n) < 0.f ? -1.f : 1.f; }();
			for (int k = 0; k < 20000; ++k) {
				const std::size_t i = std::min(cp.size() - 2, std::size_t(rnd() * float(cp.size() - 1)));
				const float f = rnd();
				const V3 c = cp[i].p + (cp[i + 1].p - cp[i].p) * f, n = norm(cp[i].n + (cp[i + 1].n - cp[i].n) * f), t = norm(cp[i + 1].p - cp[i].p), x = cross(n, t);
				const float w = cp[i].w + (cp[i + 1].w - cp[i].w) * f;
				const V3 at = c + x * (w * 0.9f * (2.f * rnd() - 1.f));
				const float tilt = 1.7f * std::sqrt(rnd()), az = 6.2831853f * rnd();
				// (less along the cut: there a flat look along the slit rightly passes out over the curve of a limb)
				const V3 dir = norm(n * -1.f + t * (0.35f * tilt * std::cos(az)) + x * (tilt * std::sin(az)));
				const V3 eye = at - dir * 3.f;
				float best = 1e9f;
				int bt = -1;
				bool front = false;
				for (auto q : close) {
					const V3 a = P[q * 3], e1 = P[q * 3 + 1] - a, e2 = P[q * 3 + 2] - a, h = cross(dir, e2);
					const float det = dot(e1, h);
					if (std::fabs(det) < 1e-10f) continue;
					const V3 s = eye - a;
					const float u = dot(s, h) / det;
					if (u < 0.f || u > 1.f) continue;
					const V3 y = cross(s, e1);
					const float v = dot(dir, y) / det;
					if (v < 0.f || u + v > 1.f) continue;
					const float z = dot(e2, y) / det;
					if (z > 0.f && z < best) { best = z; bt = int(q); front = dot(cross(e1, e2), dir) * wind < 0.f; }
				}
				if (bt < 0) ++miss;
				else if (std::size_t(bt) < madeAt && best < 2.9f) ++other;   // the eye was behind another part of the body
				else if (!front) { ++back; ++(std::size_t(bt) >= wallAt ? bWall : std::size_t(bt) >= madeAt ? bCut : bWhole); bDeep += best - 3.f; }
				else if (std::size_t(bt) >= wallAt) ++wall;
				else ++skin;
			}
			bad = miss + back;
			std::printf("rays into the opening: %d on the walls, %d on the skin, %d on the back of a face, %d through (%d not looked at: another part of the body in the way)\n", wall, skin, back, miss, other);
			if (back) std::printf("  backs seen: %d of walls, %d of reworked skin, %d of whole triangles; on average %.2f units past the surface\n", bWall, bCut, bWhole, bDeep / float(back));
		}
		// a round trip through the game's vertex format (full precision, skinned): positions and weights survive
		{
			cut::Layout L{ 40, true, 16, 20, 24, -1, 28 };
			std::vector<std::uint8_t> raw(d.pos.size() * L.stride, 0), one(L.stride);
			for (std::size_t v = 0; v < d.pos.size(); ++v) {
				std::uint8_t* q = &raw[v * L.stride];
				std::memcpy(q, &d.pos[v], 12);
				for (int k = 0; k < 3; ++k) q[20 + k] = std::uint8_t(std::lround(((&d.nrm[v].x)[k] + 1.f) * 127.5f));
				const std::uint16_t w[4] = { cut::ToHalf(0.6f), cut::ToHalf(0.4f), 0, 0 };
				std::memcpy(q + 28, w, 8);
				q[36] = std::uint8_t(v % 50); q[37] = std::uint8_t(50 + v % 50);
			}
			float worst = 0.f;
			for (const auto* set : { &r.skin, &r.walls })
				for (auto& v : *set) {
					cut::Pack(raw.data(), L, &d.idx[v.tri * 3], v, set == &r.walls, one.data());
					float sum = 0.f;
					for (int k = 0; k < 4; ++k) { std::uint16_t h; std::memcpy(&h, &one[28 + k * 2], 2); sum += cut::FromHalf(h); }
					worst = std::max(worst, std::fabs(sum - 1.f));
				}
			std::printf("game vertices: bone weights add up to 1 within %.4f\n", worst);
			if (worst > 0.005f) ++bad;
		}
		WriteObj(out + "_cut.obj", P, I, &C);
		const V3 up = std::fabs(hit.n.z) > 0.9f ? V3{ 0, 1, 0 } : V3{ 0, 0, 1 };
		const V3 rt = norm(cross(hit.n, up));
		Img front(900, 700), slant(900, 700), close(900, 700);
		Render(front, hit.p + hit.n * 30.f, hit.p, up, 0.42f, P, I, C);
		Render(slant, hit.p + (hit.n * 0.75f + rt * 0.55f + up * 0.35f) * 24.f, hit.p, up, 0.42f, P, I, C);
		Render(close, hit.p + (hit.n * 0.9f + up * 0.35f + rt * 0.15f) * 7.f, hit.p, up, 0.42f, P, I, C);
		front.Save(out + "_front.ppm");
		slant.Save(out + "_slant.ppm");
		close.Save(out + "_close.ppm");
		return bad ? 2 : 0;
	}
}

int main(int argc, char** argv)
{
	if (argc >= 4 && std::string(argv[1]) == "--slash") {
		Dump d;
		const std::string in = argv[2];
		if (in == "test") MakeTest(d);
		else if (in.ends_with(".obj") ? !ReadObj(argv[2], d) : !Read(argv[2], d)) { std::printf("could not read %s\n", argv[2]); return 1; }
		auto arg = [&](int i, float def) { return argc > i ? float(std::atof(argv[i])) : def; };
		if (argc > 9) {   // where to strike: a point and the swing's direction
			d.hit = V3{ arg(7, 0), arg(8, 0), arg(9, 0) };
			d.dir = norm(V3{ arg(10, 1), arg(11, 0), arg(12, 0) });
		}
		return Slash(d, argv[3], arg(4, 0.22f), arg(5, 2.f), arg(6, 0.f));
	}
	if (argc < 3) {
		std::printf("usage: gore_offline <RealBlood_goreN.bin> <out prefix>\n       gore_offline --test <out prefix>\n");
		return 1;
	}
	Dump d;
	if (std::string(argv[1]) == "--test") MakeTest(d);
	else if (!Read(argv[1], d)) { std::printf("could not read %s\n", argv[1]); return 1; }
	const std::string out = argv[2];
	std::printf("piece '%s' (%s): %zu verts, %zu tris, %zu bones, blade samples %zu, %s%s\n", d.piece.c_str(), d.why.c_str(), d.pos.size(),
		d.idx.size() / 3, d.bones.size(), d.blade.size(), d.isBlade ? "blade" : "not a blade", d.heavy ? ", heavy" : "");

	// to metres; each vertex's dominant bone
	const float s = 1.f / kUnitsPerMetre;
	gore::Body body;
	for (std::size_t v = 0; v < d.pos.size(); ++v) {
		body.pos.push_back(d.pos[v] * s);
		int kb = 0;
		for (int k = 1; k < 4; ++k) if (d.w[v][k] > d.w[v][kb]) kb = k;
		body.bone.push_back(std::uint8_t(std::min<int>(254, d.bone[v][kb])));
	}
	body.idx = d.idx;
	gore::VoxelBody vb;
	const float cellM = argc > 3 ? float(std::atof(argv[3])) / 100.f : 0.01f;   // optional 3rd argument: voxel size in cm
	if (!vb.build(body, cellM)) { std::printf("voxelising failed\n"); return 1; }
	std::size_t solid = 0;
	for (auto st : vb.state) solid += st == gore::SOLID;
	std::printf("voxels: %d x %d x %d (%.2f cm), %zu solid\n", vb.nx, vb.ny, vb.nz, cellM * 100.f, solid);
	// bones: rods between each limb bone's joint and its parent's
	int rods = 0;
	for (std::size_t i = 0; i < d.bones.size(); ++i) {
		const auto& b = d.bones[i];
		if (b.parent < 0) continue;
		const float r = BoneRadius(d.bones[b.parent].name);
		const V3 a = d.bones[b.parent].joint * s, c = b.joint * s;
		if (r <= 0.f || len(c - a) < 0.03f) continue;
		vb.addBoneRod(a, c, r, std::uint8_t(std::min<std::size_t>(254, std::size_t(b.parent))));
		++rods;
	}
	std::printf("bone rods: %d\n", rods);

	// the cut: along the blade's sweep (in metres), or a plain slit when no blade was recorded
	const V3 hit = d.hit * s;
	std::vector<Sample> smp = d.blade;
	for (auto& x : smp) { x.grip = x.grip * s; x.tip = x.tip * s; }
	const float maxDeep = d.heavy ? 0.05f : 0.035f, reach = 0.14f;
	const float off = AnchorSweep(smp, hit);
	if (off >= 0.f) std::printf("blade: passed %.1f cm from the contact; using %zu samples round it, moved onto the contact\n", off * 100.f, smp.size());
	float cutLen = 0.f;
	int cut = CarveSweep(vb, smp, hit, maxDeep, reach, &cutLen);
	if (!cut) {
		std::printf("no blade sweep through the body: plain slit along the swing\n");
		cut = CarveSweep(vb, SlitAlong(hit, d.normal, d.dir), hit, maxDeep, reach, &cutLen);
	}
	std::printf("cut: %d cells along %.1f cm, up to %.1f cm deep\n", cut, cutLen * 100.f, maxDeep * 100.f);

	// wound walls and the skin with the cut taken out
	gore::Mesh walls = vb.remesh(true);
	std::vector<V3> wc(walls.pos.size());
	for (std::size_t v = 0; v < walls.pos.size(); ++v) wc[v] = DepthColour(walls.depthCm[v]);
	// the skin with holes: whole triangles plus the parts of cut ones (as new vertices appended)
	std::vector<V3> skinPos = body.pos;
	std::vector<std::uint32_t> skinIdx;
	std::size_t cutTris = 0, parts = 0;
	{
		SkinCut sc(vb);
		std::vector<V3> sub;
		for (std::size_t t = 0; t + 2 < body.idx.size(); t += 3) {
			const V3 X[3] = { body.pos[body.idx[t]], body.pos[body.idx[t + 1]], body.pos[body.idx[t + 2]] };
			const V3 N[3] = { norm(d.nrm[body.idx[t]]), norm(d.nrm[body.idx[t + 1]]), norm(d.nrm[body.idx[t + 2]]) };
			sub.clear();
			if (sc.Run(X, N, sub)) { skinIdx.insert(skinIdx.end(), { body.idx[t], body.idx[t + 1], body.idx[t + 2] }); continue; }
			++cutTris;
			for (std::size_t k = 0; k + 2 < sub.size(); k += 3) {
				const auto b0 = std::uint32_t(skinPos.size());
				skinPos.insert(skinPos.end(), { sub[k], sub[k + 1], sub[k + 2] });
				skinIdx.insert(skinIdx.end(), { b0, b0 + 1, b0 + 2 });
				++parts;
			}
		}
	}
	std::vector<V3> skinCol(skinPos.size(), V3{ 0.80f, 0.62f, 0.52f });
	std::printf("walls: %zu verts, %zu tris; skin: %zu tris cut, %zu parts kept from them\n", walls.pos.size(), walls.idx.size() / 3, cutTris, parts);
	WriteObj(out + "_skin.obj", skinPos, skinIdx, nullptr);
	WriteObj(out + "_walls.obj", walls.pos, walls.idx, &wc);

	// renders: straight at the cut, and at a slant along it
	std::vector<V3> P = skinPos, C = skinCol;
	std::vector<std::uint32_t> I = skinIdx;
	const std::uint32_t base = std::uint32_t(P.size());
	P.insert(P.end(), walls.pos.begin(), walls.pos.end());
	C.insert(C.end(), wc.begin(), wc.end());
	for (auto i : walls.idx) I.push_back(base + i);
	V3 n = norm(d.normal);
	const V3 up = std::fabs(n.z) > 0.9f ? V3{ 0, 1, 0 } : V3{ 0, 0, 1 };
	Img front(900, 700), side(900, 700);
	Render(front, hit + n * 0.22f, hit, up, 0.45f, P, I, C);
	const V3 r = norm(cross(n, up));
	Render(side, hit + (n * 0.75f + r * 0.55f + up * 0.25f) * 0.20f, hit, up, 0.45f, P, I, C);
	front.Save(out + "_front.ppm");
	side.Save(out + "_side.ppm");
	std::printf("wrote %s_skin.obj, %s_walls.obj, %s_front.ppm, %s_side.ppm\n", out.c_str(), out.c_str(), out.c_str(), out.c_str());
	return cut ? 0 : 2;
}
