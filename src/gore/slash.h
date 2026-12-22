#pragma once
// Real Blood - the voxel gore's cuts (shared by RealBlood.dll and tools/gore_offline). No game code; metres.
// Copyright (C) 2026 Real Blood contributors. GPL v3 (see LICENSE). Built on Brutally RealRTCW VR's gorecore,
// and its skin refiner (cg_gore.cpp, December 2026).
#include "gorecore.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace rbgore
{
	using gore::V3;
	using gore::cross;
	using gore::dot;
	using gore::len;
	using gore::norm;

	struct Sample { float t; V3 grip, tip; };   // the blade at one moment: where its grip and tip were (rest space)

	inline V3 ClosestOnTri(V3 p, V3 a, V3 b, V3 c)
	{
		const V3 ab = b - a, ac = c - a, ap = p - a;
		const float d1 = dot(ab, ap), d2 = dot(ac, ap);
		if (d1 <= 0 && d2 <= 0) return a;
		const V3 bp = p - b;
		const float d3 = dot(ab, bp), d4 = dot(ac, bp);
		if (d3 >= 0 && d4 <= d3) return b;
		const float vc = d1 * d4 - d3 * d2;
		if (vc <= 0 && d1 >= 0 && d3 <= 0) return a + ab * (d1 / (d1 - d3));
		const V3 cp = p - c;
		const float d5 = dot(ab, cp), d6 = dot(ac, cp);
		if (d6 >= 0 && d5 <= d6) return c;
		const float vb = d5 * d2 - d1 * d6;
		if (vb <= 0 && d2 >= 0 && d6 <= 0) return a + ac * (d2 / (d2 - d6));
		const float va = d3 * d6 - d5 * d4;
		if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
		const float den = 1.f / (va + vb + vc);
		return a + ab * (vb * den) + ac * (vc * den);
	}

	inline float BoneRadius(const std::string& n)
	{
		auto has = [&](const char* k) { return n.find(k) != std::string::npos; };
		if (has("Thigh")) return 0.016f;
		if (has("Calf")) return 0.013f;
		if (has("UpperArm")) return 0.012f;
		if (has("Forearm")) return 0.009f;
		if (has("Spine") || has("Neck") || has("Pelvis")) return 0.012f;
		if (has("Clavicle")) return 0.007f;
		return 0.f;   // fingers, twist helpers, breast/butt physics bones: no rods
	}

	// The sword's cut, carved along the blade's real sweep. Cells within one cell of the surface the blade swept
	// (the quads between successive grip/tip samples), within reach of the hit, and no deeper under the skin than
	// the cut allows there: deepest in its middle, nothing at its ends, so it is thin and pointed like a slash.
	inline int CarveSweep(gore::VoxelBody& vb, const std::vector<Sample>& smp, V3 hit, float maxDeep, float reach, float* lengthOut = nullptr)
	{
		struct Tri { V3 a, b, c; };
		std::vector<Tri> sw;
		for (std::size_t k = 0; k + 1 < smp.size(); ++k) {
			sw.push_back({ smp[k].grip, smp[k].tip, smp[k + 1].tip });
			sw.push_back({ smp[k].grip, smp[k + 1].tip, smp[k + 1].grip });
		}
		if (sw.empty()) return 0;
		const float half = vb.cell * 0.75f;
		const int span = int(reach / vb.cell) + 2;
		const int hx = int(std::floor((hit.x - vb.origin.x) / vb.cell)), hy = int(std::floor((hit.y - vb.origin.y) / vb.cell)),
				  hz = int(std::floor((hit.z - vb.origin.z) / vb.cell));
		std::vector<int> cand;
		for (int z = hz - span; z <= hz + span; ++z)
			for (int y = hy - span; y <= hy + span; ++y)
				for (int x = hx - span; x <= hx + span; ++x) {
					if (!vb.in(x, y, z)) continue;
					const int i = vb.id(x, y, z);
					if (!vb.filled(i)) continue;
					const V3 q = vb.centre(x, y, z);
					if (len(q - hit) > reach) continue;
					float best = 1e9f;
					for (auto& t : sw) best = std::min(best, len(q - ClosestOnTri(q, t.a, t.b, t.c)));
					if (best <= half) cand.push_back(i);
				}
		if (cand.empty()) return 0;
		// the cut's length direction on the skin: the long axis of the candidates near the surface
		V3 c{ 0, 0, 0 };
		int nsurf = 0;
		auto at = [&](int i) { const int x = i % vb.nx, y = (i / vb.nx) % vb.ny, z = i / (vb.nx * vb.ny); return vb.centre(x, y, z); };
		for (int i : cand) if (vb.depth[i] <= 1) { c = c + at(i); ++nsurf; }
		if (!nsurf) return 0;
		c = c * (1.f / nsurf);
		float C[6] = {};
		for (int i : cand) if (vb.depth[i] <= 1) {
			const V3 d = at(i) - c;
			C[0] += d.x * d.x; C[1] += d.x * d.y; C[2] += d.x * d.z; C[3] += d.y * d.y; C[4] += d.y * d.z; C[5] += d.z * d.z;
		}
		V3 ax = norm(smp.back().grip - smp.front().grip);   // power iteration from the swing direction
		if (len(ax) < 0.5f) ax = V3{ 1, 0, 0 };
		for (int it = 0; it < 32; ++it)
			ax = norm(V3{ C[0] * ax.x + C[1] * ax.y + C[2] * ax.z, C[1] * ax.x + C[3] * ax.y + C[4] * ax.z, C[2] * ax.x + C[4] * ax.y + C[5] * ax.z });
		float lo = 1e9f, hi = -1e9f;
		for (int i : cand) if (vb.depth[i] <= 1) { const float u = dot(at(i) - c, ax); lo = std::min(lo, u); hi = std::max(hi, u); }
		const float mid = 0.5f * (lo + hi), halfLen = std::max(0.5f * (hi - lo), vb.cell);
		int cut = 0;
		for (int i : cand) {
			const float u = (dot(at(i) - c, ax) - mid) / halfLen;
			if (std::fabs(u) > 1.f) continue;
			const float allow = maxDeep * (1.f - u * u) / vb.cell + 0.5f;   // cells under the skin
			if (float(vb.depth[i]) > allow) continue;
			vb.state[i] = gore::CARVED;
			++cut;
		}
		if (lengthOut) *lengthOut = hi - lo;
		return cut;
	}

	// ---- skin with holes: Brutally RealRTCW VR's BuildSkin / Refiner (cg_gore.cpp, December 2026), without
	// its incremental cache. A triangle far from any wound stays whole; one near a wound is split along its
	// longest edge down to a cell, and each part is kept when there is still body a cell in under it.
	struct SkinCut
	{
		const gore::VoxelBody& vb;
		std::vector<std::uint8_t> known;   // CellStays' answers for cells outside the body (0 unknown, 1 stays, 2 gone)
		bool smooth = true;                // cut the finest parts along a smooth edge (Clip) instead of keeping or dropping them whole
		explicit SkinCut(const gore::VoxelBody& v) : vb(v), known(v.state.size(), 0) {}

		bool CellStays(int x, int y, int z)
		{
			std::uint8_t* k = nullptr;
			if (vb.in(x, y, z)) {
				const int i = vb.id(x, y, z);
				const std::uint8_t st = vb.state[i];
				if (st == gore::SOLID || st == gore::BONE) return true;
				if (st == gore::CARVED) return false;
				k = &known[i];
				if (*k) return *k == 1;
			}
			bool stays = true;
			for (int r = 1; r <= 2; ++r) {   // outside the body (a thin part): the nearest voxel that isn't empty
				float best = 1e9f;
				int found = -1;
				for (int dz = -r; dz <= r; ++dz)
					for (int dy = -r; dy <= r; ++dy)
						for (int dx = -r; dx <= r; ++dx) {
							const int X = x + dx, Y = y + dy, Z = z + dz;
							if (!vb.in(X, Y, Z)) continue;
							const std::uint8_t st = vb.state[vb.id(X, Y, Z)];
							if (st == gore::EMPTY) continue;
							const float d2 = float(dx * dx + dy * dy + dz * dz);
							if (d2 < best) { best = d2; found = st; }
						}
				if (found >= 0) { stays = found != gore::CARVED; break; }
			}
			if (k) *k = stays ? 1 : 2;
			return stays;
		}
		int Cell(float v, float o) const { return int(std::floor((v - o) / vb.cell)); }
		bool SkinStays(V3 p, V3 n)
		{
			const V3 q = p - n * (vb.cell * 1.1f);   // a cell in: the skin opens no wider than the wound under it
			return CellStays(Cell(q.x, vb.origin.x), Cell(q.y, vb.origin.y), Cell(q.z, vb.origin.z));
		}
		bool Near(V3 c, float r) const   // a carved voxel within r of c (box test)
		{
			const int x0 = std::max(0, Cell(c.x - r, vb.origin.x)), x1 = std::min(vb.nx - 1, Cell(c.x + r, vb.origin.x));
			const int y0 = std::max(0, Cell(c.y - r, vb.origin.y)), y1 = std::min(vb.ny - 1, Cell(c.y + r, vb.origin.y));
			const int z0 = std::max(0, Cell(c.z - r, vb.origin.z)), z1 = std::min(vb.nz - 1, Cell(c.z + r, vb.origin.z));
			for (int z = z0; z <= z1; ++z)
				for (int y = y0; y <= y1; ++y)
					for (int x = x0; x <= x1; ++x)
						if (vb.state[vb.id(x, y, z)] == gore::CARVED) return true;
			return false;
		}
		// How gone the skin is at p (facing n), smoothly: CellStays' answers of the eight cell centres round the
		// point a cell in, blended trilinearly. 0 = there, 1 = cut away. The cut edge runs where it is 0.5, so it
		// passes smoothly between voxels instead of stepping round each one (Real Blood addition, not RealRTCW's).
		float Gone(V3 p, V3 n)
		{
			const V3 q = p - n * (vb.cell * 1.1f);
			const float fx = (q.x - vb.origin.x) / vb.cell - 0.5f, fy = (q.y - vb.origin.y) / vb.cell - 0.5f, fz = (q.z - vb.origin.z) / vb.cell - 0.5f;
			const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy)), z0 = int(std::floor(fz));
			const float tx = fx - x0, ty = fy - y0, tz = fz - z0;
			float g = 0.f;
			for (int k = 0; k < 8; ++k) {
				const int dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
				const float w = (dx ? tx : 1.f - tx) * (dy ? ty : 1.f - ty) * (dz ? tz : 1.f - tz);
				if (w > 0.f && !CellStays(x0 + dx, y0 + dy, z0 + dz)) g += w;
			}
			return g;
		}
		// a small part cut along where Gone is 0.5 (linear along its edges): what stays, as 0-2 triangles
		void Clip(const V3* P, const V3* Nn, std::vector<V3>& out)
		{
			float g[3];
			for (int k = 0; k < 3; ++k) g[k] = Gone(P[k], Nn[k]) - 0.5f;
			V3 poly[4];
			int np = 0;
			for (int k = 0; k < 3; ++k) {
				const int j = (k + 1) % 3;
				if (g[k] <= 0.f) poly[np++] = P[k];
				if ((g[k] <= 0.f) != (g[j] <= 0.f)) {
					const float t = g[k] / (g[k] - g[j]);
					poly[np++] = P[k] + (P[j] - P[k]) * t;
				}
			}
			for (int k = 1; k + 1 < np; ++k) out.insert(out.end(), { poly[0], poly[k], poly[k + 1] });
		}
		bool AllGone(const V3* P, const V3* N)
		{
			const float cell = vb.cell, in = cell * 1.1f;
			const float d = std::max(len(N[0] - N[1]), std::max(len(N[1] - N[2]), len(N[2] - N[0])));
			if (d > 0.7f) return false;
			const V3 Q[3] = { P[0] - N[0] * in, P[1] - N[1] * in, P[2] - N[2] * in };
			const float bend = in * (d + 0.2f * d * d) + cell * 0.03f, reach = bend + cell * 0.87f;
			const float mn[3] = { std::min({ Q[0].x, Q[1].x, Q[2].x }), std::min({ Q[0].y, Q[1].y, Q[2].y }), std::min({ Q[0].z, Q[1].z, Q[2].z }) };
			const float mx[3] = { std::max({ Q[0].x, Q[1].x, Q[2].x }), std::max({ Q[0].y, Q[1].y, Q[2].y }), std::max({ Q[0].z, Q[1].z, Q[2].z }) };
			const float o[3] = { vb.origin.x, vb.origin.y, vb.origin.z };
			const int nn[3] = { vb.nx, vb.ny, vb.nz };
			int lo[3], hi[3];
			for (int k = 0; k < 3; ++k) {
				lo[k] = int(std::floor((mn[k] - bend - o[k]) / cell));
				hi[k] = int(std::floor((mx[k] + bend - o[k]) / cell));
				if (lo[k] < 0 || hi[k] >= nn[k]) return false;
			}
			for (int z = lo[2]; z <= hi[2]; ++z)
				for (int y = lo[1]; y <= hi[1]; ++y)
					for (int x = lo[0]; x <= hi[0]; ++x) {
						const V3 c = vb.centre(x, y, z);
						if (len(c - ClosestOnTri(c, Q[0], Q[1], Q[2])) <= reach && CellStays(x, y, z)) return false;
					}
			return true;
		}
		// one triangle: true = it stays whole; otherwise its kept parts are added to out (rest positions)
		bool Run(const V3* X, const V3* N, std::vector<V3>& out)
		{
			const V3 c = (X[0] + X[1] + X[2]) * (1.f / 3.f);
			const float rad = std::max({ len(X[0] - c), len(X[1] - c), len(X[2] - c) });
			if (!Near(c, rad + 3.2f * vb.cell)) return true;   // nowhere near a wound
			float B[3][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
			return Split(X, N, B, 0, out);
		}
		bool Split(const V3* X, const V3* N, float B[3][3], int depth, std::vector<V3>& out)
		{
			V3 P[3], Nn[3];
			for (int k = 0; k < 3; ++k) {
				P[k] = X[0] * B[k][0] + X[1] * B[k][1] + X[2] * B[k][2];
				Nn[k] = norm(N[0] * B[k][0] + N[1] * B[k][1] + N[2] * B[k][2]);
			}
			const V3 c = (P[0] + P[1] + P[2]) * (1.f / 3.f);
			const float rad = std::max({ len(P[0] - c), len(P[1] - c), len(P[2] - c) });
			const V3 nc = norm(Nn[0] + Nn[1] + Nn[2]);
			const bool kc = SkinStays(c, nc), k0 = SkinStays(P[0], Nn[0]), k1 = SkinStays(P[1], Nn[1]), k2 = SkinStays(P[2], Nn[2]);
			const bool same = k0 == kc && k1 == kc && k2 == kc;
			auto emit = [&]() { out.insert(out.end(), { P[0], P[1], P[2] }); };
			if (same && !Near(c, rad + vb.cell * 0.5f)) {
				if (!kc) return false;
				if (depth == 0) return true;
				emit();
				return false;
			}
			if (same && !kc && AllGone(P, Nn)) return false;
			const float e[3] = { len(P[1] - P[2]), len(P[2] - P[0]), len(P[0] - P[1]) };
			const int longest = e[0] > e[1] ? (e[0] > e[2] ? 0 : 2) : (e[1] > e[2] ? 1 : 2);
			if (e[longest] < vb.cell || depth >= 10) {
				if (smooth) Clip(P, Nn, out);
				else if (kc) emit();
				return false;
			}
			const int i = (longest + 1) % 3, j = (longest + 2) % 3;
			float M[3], C1[3][3], C2[3][3];
			for (int k = 0; k < 3; ++k) M[k] = (B[i][k] + B[j][k]) * 0.5f;
			std::memcpy(C1, B, sizeof(C1));
			std::memcpy(C2, B, sizeof(C2));
			std::memcpy(C1[j], M, sizeof(M));
			std::memcpy(C2[i], M, sizeof(M));
			Split(X, N, C1, depth + 1, out);
			Split(X, N, C2, depth + 1, out);
			return false;
		}
	};



	// The recorded blade can sit off the contact (first-person weapon vs the third-person one Precision hits
	// with, the body moving): keep the swing's shape and direction, but only the part within 0.07 s of where it
	// came nearest, and slide it so it passes exactly through the hit. Returns how far off it was (metres).
	inline float AnchorSweep(std::vector<Sample>& smp, V3 hit)
	{
		if (smp.size() < 2) return -1.f;
		std::size_t near = 0;
		float best = 1e9f;
		V3 cp{};
		for (std::size_t k = 0; k + 1 < smp.size(); ++k) {
			const V3 tr[2][3] = { { smp[k].grip, smp[k].tip, smp[k + 1].tip }, { smp[k].grip, smp[k + 1].tip, smp[k + 1].grip } };
			for (auto& t : tr) {
				const V3 q = ClosestOnTri(hit, t[0], t[1], t[2]);
				if (len(q - hit) < best) { best = len(q - hit); cp = q; near = k; }
			}
		}
		const float t0 = smp[near].t;
		std::vector<Sample> win;
		for (auto& x : smp)
			if (std::fabs(x.t - t0) <= 0.07f) win.push_back(Sample{ x.t, x.grip + (hit - cp), x.tip + (hit - cp) });
		if (win.size() >= 2) smp.swap(win);
		return best;
	}

	// No usable sweep: a plain slit along the swing (the blade going straight in, moved along the skin)
	inline std::vector<Sample> SlitAlong(V3 hit, V3 normal, V3 dir)
	{
		const V3 in = normal * -1.f;
		V3 along = norm(dir - normal * dot(dir, normal));
		if (len(along) < 0.5f) along = norm(cross(normal, V3{ 0, 0, 1 }));
		std::vector<Sample> fake;
		for (int k = -3; k <= 3; ++k) {
			const V3 c = hit + along * (0.03f * float(k));
			fake.push_back(Sample{ 0, c - in * 0.3f, c + in * 0.3f });
		}
		return fake;
	}
}
