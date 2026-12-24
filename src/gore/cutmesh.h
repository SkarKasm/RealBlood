#pragma once
// Real Blood - the drawn sword cut: opens a mesh's skin along a slash and builds the walls of the wound, and
// dents metal. No game code; any length unit (RealBlood.dll uses the piece's rest pose in game units), so
// tools/gore_offline can check exactly what the game will draw.
// Copyright (C) 2026 Real Blood contributors. GPL v3 (see LICENSE).
//
// A cut is a line of points on the skin, each with its half width and depth (0 at both ends: pointed). Every
// stretch of the line is a thin prism standing on the skin. The skin's triangles are cut exactly along the
// prism's sides (not voxel by voxel: a 0.5 cm voxel cannot show a 0.5 cm slash), and each new skin edge hangs a
// wall from itself down to the bottom of the cut, so skin and wall share their vertices and nothing gapes.
// Everything made is a point on one of the mesh's own triangles (barycentric) plus an offset: it takes that
// triangle's bone weights, and so moves with the body in the game's own skinning.
#include "gorecore.h"
#include "slash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rbgore
{
	namespace cut
	{
		using gore::V3;
		using gore::cross;
		using gore::dot;
		using gore::len;
		using gore::norm;

		struct Point { V3 p, n; float w, d; };   // on the skin: position, outward normal, half width, depth
		struct Cut { std::vector<Point> pts; };
		struct Dent { V3 p, n; float r, d; };     // metal pushed in by d over a radius r

		struct MeshView
		{
			const V3*            pos;
			const V3*            nrm;
			std::size_t          verts;
			const std::uint32_t* idx;
			std::size_t          tris;
		};

		struct Vert
		{
			std::uint32_t tri;      // the triangle it lies on
			V3            b;        // where on it
			V3            pos;      // where it is (rest pose), offset included
			V3            dn;       // added to the skin's normal (dents)
			float         u, v;     // walls: depth under the skin, distance along the cut. skin: unused
		};

		struct Result
		{
			std::vector<std::uint32_t> gone;    // triangles not to draw whole, ascending
			std::vector<Vert>          skin;    // what is left of them, 3 per triangle
			std::vector<Vert>          walls;   // the inside of the cuts, 3 per triangle
		};

		// a smooth 0..1 noise along the cut
		inline float Noise1(float x, std::uint32_t seed)
		{
			auto h = [&](int i) {
				std::uint32_t k = (std::uint32_t(i) + seed * 0x9E3779B1u) * 0x85EBCA6Bu;
				k ^= k >> 13; k *= 0xC2B2AE35u; k ^= k >> 16;
				return float(k & 0xFFFF) / 65535.f;
			};
			const int i = int(std::floor(x));
			const float t = x - i, s = t * t * (3.f - 2.f * t);
			return h(i) + (h(i + 1) - h(i)) * s;
		}

		// The line as it will be cut: points too close together dropped, each stretch halved, both ends sharp, the
		// width a little uneven, and the depth following the width's taper (deepest where the blade bit).
		inline Cut Shape(const std::vector<Point>& line, std::uint32_t seed)
		{
			std::vector<Point> a;
			for (auto& p : line)
				if (a.empty() || len(p.p - a.back().p) > 0.05f) a.push_back(p);
			Cut c;
			if (a.size() < 3) return c;
			for (std::size_t i = 0; i < a.size(); ++i) {
				c.pts.push_back(a[i]);
				if (i + 1 < a.size()) {
					Point m{ (a[i].p + a[i + 1].p) * 0.5f, norm(a[i].n + a[i + 1].n), (a[i].w + a[i + 1].w) * 0.5f, (a[i].d + a[i + 1].d) * 0.5f };
					c.pts.push_back(m);
				}
			}
			for (std::size_t i = 0; i < c.pts.size(); ++i) c.pts[i].w *= 0.88f + 0.24f * Noise1(float(i) * 0.6f, seed);
			c.pts.front().w = c.pts.back().w = 0.f;
			c.pts.front().d = c.pts.back().d = 0.f;
			return c;
		}

		// Clothes are often two sheets, the cloth and its lining a hair behind it: whatever lies this close under the skin is
		// cut with it. (Beyond it, a layer is something the cut must stop short of.)
		constexpr float kLining = 0.5f;

		// how far from a in direction d (unit) the mesh is met from inside, at most far
		inline float Thickness(const MeshView& m, const std::vector<std::uint32_t>& tris, V3 a, V3 d, float far)
		{
			float best = far;
			for (auto t : tris) {
				const V3 p = m.pos[m.idx[t * 3]], e1 = m.pos[m.idx[t * 3 + 1]] - p, e2 = m.pos[m.idx[t * 3 + 2]] - p;
				const V3 h = cross(d, e2);
				const float det = dot(e1, h);
				if (std::fabs(det) < 1e-9f) continue;
				const V3 s = a - p;
				const float u = dot(s, h) / det;
				if (u < 0.f || u > 1.f) continue;
				const V3 q = cross(s, e1);
				const float v = dot(d, q) / det;
				if (v < 0.f || u + v > 1.f) continue;
				const float t2 = dot(e2, q) / det;
				if (t2 > kLining && t2 < best) best = t2;
			}
			return best;
		}

		// The part of a walked line that is one clean stroke on one surface, out from the hit both ways. The walk goes to the
		// nearest skin at every step, so at the open edge of a piece it piles up on the rim, and at a fold or a hem it hops
		// to another layer: the stroke ends there instead, drawn to a point again. Empty when too little is left to open.
		inline std::vector<Point> Stroke(std::vector<Point> line, std::size_t hit, const MeshView& m, const std::vector<std::uint32_t>& tris)
		{
			const std::size_t n = line.size();
			if (n < 3 || hit >= n) return {};
			std::vector<float> steps;
			for (std::size_t i = 0; i + 1 < n; ++i) steps.push_back(len(line[i + 1].p - line[i].p));
			std::nth_element(steps.begin(), steps.begin() + std::ptrdiff_t(steps.size() / 2), steps.end());
			const float step = steps[steps.size() / 2];
			// the skin facing n nearest to q, if any is within gap
			std::vector<std::uint32_t> close;
			auto skinAt = [&](V3 q, V3 n, float gap, V3* at, V3* nAt) {
				float best = gap * gap;
				bool found = false;
				for (auto t : close) {
					const std::uint32_t* i = &m.idx[t * 3];
					const V3 p = ClosestOnTri(q, m.pos[i[0]], m.pos[i[1]], m.pos[i[2]]), r = q - p;
					if (const float d2 = dot(r, r); d2 < best) {
						const V3 sn = norm(m.nrm[i[0]] + m.nrm[i[1]] + m.nrm[i[2]]);
						V3 f = norm(cross(m.pos[i[1]] - m.pos[i[0]], m.pos[i[2]] - m.pos[i[0]]));
						if (dot(f, sn) < 0.f) f = f * -1.f;
						if (dot(f, n) < 0.4f) continue;
						best = d2;
						found = true;
						if (at) { *at = p; *nAt = sn; }
					}
				}
				return found;
			};
			auto gather = [&](V3 mid, float r0) {
				close.clear();
				for (auto t : tris) {
					const V3 a = m.pos[m.idx[t * 3]], b = m.pos[m.idx[t * 3 + 1]], c = m.pos[m.idx[t * 3 + 2]], r = a - mid;
					const float reach = r0 + std::sqrt(std::max(dot(b - a, b - a), dot(c - a, c - a)));
					if (dot(r, r) < reach * reach) close.push_back(t);
				}
			};
			auto good = [&](std::size_t i, std::size_t j, V3& dir) {   // from i on to its neighbour j
				if (dot(line[i].n, line[j].n) < -0.35f) {   // (the walk fell through to the lining: back out onto the cloth)
					gather(line[j].p, kLining);
					V3 at, nAt;
					if (skinAt(line[j].p, line[i].n, kLining, &at, &nAt)) { line[j].p = at; line[j].n = nAt; }
				}
				const V3 d = line[j].p - line[i].p;
				const float l = len(d);
				if (l < 0.4f * step || l > 2.f * step || dot(line[i].n, line[j].n) < 0.5f) return false;
				const V3 u = d * (1.f / l);
				if (len(dir) > 0.5f && dot(u, dir) < 0.6f) return false;
				// in between: the same skin all the way, not a gap to another layer or the edge of a hem
				gather(line[i].p + d * 0.5f, 0.65f * l);
				for (int k = 1; k < 10; ++k)
					if (!skinAt(line[i].p + d * (0.1f * float(k)), norm(line[i].n + line[j].n), 0.15f * l, nullptr, nullptr)) return false;
				dir = u;
				return true;
			};
			std::size_t lo = hit, hi = hit;
			V3 dir{ 0, 0, 0 };
			while (hi + 1 < n && good(hi, hi + 1, dir)) ++hi;
			dir = V3{ 0, 0, 0 };
			while (lo > 0 && good(lo, lo - 1, dir)) --lo;
			if (lo == 0 && hi == n - 1) return line;
			if (hi - lo < 2) return {};
			float w = 0.f, d = 0.f;
			for (auto& q : line) { w = std::max(w, q.w); d = std::max(d, q.d); }
			const float part = std::max(0.5f, float(hi - lo) / float(n - 1));   // (a shorter cut is a narrower one)
			std::vector<Point> out(line.begin() + std::ptrdiff_t(lo), line.begin() + std::ptrdiff_t(hi) + 1);
			for (std::size_t i = 0; i < out.size(); ++i) {
				const float u = float(i) / float(out.size() - 1);
				const float prof = std::pow(std::max(0.f, std::sin(3.14159f * u)), 0.8f);
				out[i].w = w * part * prof;
				out[i].d = d * part * std::sqrt(prof);
			}
			return out;
		}

		// no deeper than a good half of what is there (a wrist, a hand, the next layer of a coat), looked for all round
		// each point: at its lips and half way to its neighbours too
		inline void Fit(std::vector<Point>& line, const MeshView& m, const std::vector<std::uint32_t>& tris, float far)
		{
			std::vector<float> room(line.size(), far);
			std::vector<std::uint32_t> close;
			for (std::size_t i = 0; i < line.size(); ++i) {
				const Point& c = line[i];
				const Point &a = line[i ? i - 1 : 0], &b = line[std::min(i + 1, line.size() - 1)];
				const V3 x = norm(cross(c.n, b.p - a.p)) * std::max(c.w, 0.1f);
				// (only what those looks can meet)
				const V3 mid = c.p - c.n * (0.5f * far);
				const float r0 = 0.5f * far + std::max({ c.w, 0.1f, 0.5f * len(c.p - a.p), 0.5f * len(c.p - b.p) }) + 0.1f;
				close.clear();
				for (auto t : tris) {
					const V3 k = m.pos[m.idx[t * 3]], e1 = m.pos[m.idx[t * 3 + 1]] - k, e2 = m.pos[m.idx[t * 3 + 2]] - k, r = k - mid;
					const float reach = r0 + std::sqrt(std::max(dot(e1, e1), dot(e2, e2)));
					if (dot(r, r) < reach * reach) close.push_back(t);
				}
				for (const V3 q : { c.p, c.p + x, c.p - x, (c.p + a.p) * 0.5f, (c.p + b.p) * 0.5f })
					room[i] = std::min(room[i], Thickness(m, close, q - c.n * 0.05f, c.n * -1.f, far));
			}
			for (std::size_t i = 0; i < line.size(); ++i) line[i].d = std::min(line[i].d, 0.6f * room[i]);
		}

		namespace detail
		{
			struct PV { V3 b, p, dn; };                       // a polygon corner: barycentric in its triangle, position
			struct Poly { std::vector<PV> v; std::vector<int> tag; };   // tag[i]: the plane edge i (v[i] -> v[i+1]) lies on, -1 none
			struct Plane { V3 n; float d; };                  // inside where dot(n, x) <= d

			inline float Side(const Plane& pl, V3 p) { return dot(pl.n, p) - pl.d; }

			// parts of a convex polygon inside and outside a plane; the new edge is tagged in both
			inline void Split(const Poly& a, const Plane& pl, int tag, Poly& in, Poly& out)
			{
				in.v.clear(); in.tag.clear(); out.v.clear(); out.tag.clear();
				constexpr float kEps = 1e-5f;
				const std::size_t n = a.v.size();
				std::vector<float> s(n);
				bool anyIn = false, anyOut = false;
				for (std::size_t i = 0; i < n; ++i) {
					s[i] = Side(pl, a.v[i].p);
					if (std::fabs(s[i]) < kEps) s[i] = 0.f;
					anyIn |= s[i] < 0.f; anyOut |= s[i] > 0.f;
				}
				if (!anyIn && anyOut) { out = a; return; }
				if (!anyOut) {
					// (a side that already lies on the plane is an edge of the cut too)
					in = a;
					for (std::size_t i = 0; i < n; ++i) if (s[i] == 0.f && s[(i + 1) % n] == 0.f) in.tag[i] = tag;
					return;
				}
				for (std::size_t i = 0; i < n; ++i) {
					const std::size_t j = (i + 1) % n;
					const bool ei = s[i] <= 0.f, eo = s[i] >= 0.f;
					// (a corner on the plane is in both; leaving a side along the plane starts the new, tagged edge)
					if (ei) { in.v.push_back(a.v[i]); in.tag.push_back(s[i] == 0.f && s[j] > 0.f ? tag : a.tag[i]); }
					if (eo) { out.v.push_back(a.v[i]); out.tag.push_back(s[i] == 0.f && s[j] < 0.f ? tag : a.tag[i]); }
					if (s[i] * s[j] < 0.f) {
						// always worked out from the outside end, so the neighbouring triangle gets the same point
						const std::size_t o = s[i] > 0.f ? i : j, k = s[i] > 0.f ? j : i;
						const float t = s[o] / (s[o] - s[k]);
						const PV& x = a.v[o];
						const PV& y = a.v[k];
						const PV m{ x.b + (y.b - x.b) * t, x.p + (y.p - x.p) * t, x.dn + (y.dn - x.dn) * t };
						in.v.push_back(m); in.tag.push_back(s[i] < 0.f ? tag : a.tag[i]);
						out.v.push_back(m); out.tag.push_back(s[i] > 0.f ? tag : a.tag[i]);
					}
				}
				if (in.v.size() < 3) { in.v.clear(); in.tag.clear(); }
				if (out.v.size() < 3) { out.v.clear(); out.tag.clear(); }
			}
			inline float Area(const Poly& a)
			{
				V3 s{ 0, 0, 0 };
				for (std::size_t i = 1; i + 1 < a.v.size(); ++i) s = s + cross(a.v[i].p - a.v[0].p, a.v[i + 1].p - a.v[0].p);
				return 0.5f * len(s);
			}

			// one stretch of a cut
			struct Seg
			{
				Plane pl[6];        // left, right, start, end, over, under
				V3    mid, n, side; // side: towards the left lip
				V3    ta, tb;       // the line's direction at both ends
				float reach, along;
				const Point *a, *b;
			};
		}

		inline std::vector<detail::Seg> Segments(const Cut& c)
		{
			using namespace detail;
			const auto& P = c.pts;
			std::vector<Seg> out;
			const std::size_t n = P.size();
			if (n < 3) return out;
			// across the cut at each point, square to the line there
			std::vector<V3> X(n), T(n);
			for (std::size_t i = 0; i < n; ++i) {
				T[i] = P[std::min(i + 1, n - 1)].p - P[i ? i - 1 : 0].p;
				X[i] = norm(cross(P[i].n, T[i]));
			}
			float along = 0.f;
			for (std::size_t i = 0; i + 1 < n; ++i) {
				const Point &a = P[i], &b = P[i + 1];
				Seg s;
				s.a = &a; s.b = &b;
				s.n = norm(a.n + b.n);
				s.mid = (a.p + b.p) * 0.5f;
				s.side = norm(X[i] + X[i + 1]);
				s.along = along;
				s.ta = T[i]; s.tb = T[i + 1];
				const float L = len(b.p - a.p);
				along += L;
				const V3 la = a.p + X[i] * a.w, lb = b.p + X[i + 1] * b.w, ra = a.p - X[i] * a.w, rb = b.p - X[i + 1] * b.w;
				auto plane = [](V3 nn, V3 through) { nn = norm(nn); return Plane{ nn, dot(nn, through) }; };
				V3 ln = cross(lb - la, s.n), rn = cross(rb - ra, s.n);
				if (dot(ln, s.side) < 0.f) ln = ln * -1.f;
				if (dot(rn, s.side) > 0.f) rn = rn * -1.f;
				s.pl[0] = plane(ln, la);
				s.pl[1] = plane(rn, ra);
				// (shared with the next stretch, so the two meet without a gap or an overlap)
				V3 sn = cross(X[i], a.n), en = cross(X[i + 1], b.n);
				const V3 dir = b.p - a.p;
				if (dot(sn, dir) > 0.f) sn = sn * -1.f;
				if (dot(en, dir) < 0.f) en = en * -1.f;
				s.pl[2] = plane(sn, a.p);
				s.pl[3] = plane(en, b.p);
				// (only the skin the cut is on, not the far side of a wrist)
				const float h = std::max(0.6f, 0.6f * L);
				s.pl[4] = plane(s.n, s.mid + s.n * h);
				s.pl[5] = plane(s.n * -1.f, s.mid - s.n * h);
				s.reach = 0.5f * L + std::max(a.w, b.w) + h;
				out.push_back(s);
			}
			return out;
		}

		// where a point is pushed to by the dents, and how its normal turns
		inline void Push(const std::vector<Dent>& dents, V3& p, V3 n, V3& dn)
		{
			const V3 at = p;
			for (auto& d : dents) {
				if (dot(n, d.n) < 0.1f) continue;   // the other side of the armour
				const V3 r = at - d.p, flat = r - d.n * dot(r, d.n);
				if (std::fabs(dot(r, d.n)) > d.r) continue;
				const float q = 1.f - dot(flat, flat) / (d.r * d.r);
				if (q <= 0.f) continue;
				p = p - d.n * (d.d * q * q);
				dn = dn - flat * (4.f * d.d * q / (d.r * d.r));
			}
		}

		inline Result Build(const MeshView& m, std::vector<Cut> cuts, const std::vector<Dent>& dents)
		{
			using namespace detail;
			Result R;
			float pushed = 0.f;   // (the skin can be this far from where the mesh has it)
			for (auto& d : dents) pushed += d.d;
			for (auto& c : cuts)   // a cut through a dent lies in the dent
				for (auto& p : c.pts) {
					V3 dn{ 0, 0, 0 };
					Push(dents, p.p, p.n, dn);
					p.n = norm(p.n + dn);
				}
			struct Live { std::vector<Seg> seg; V3 c; float r; };
			std::vector<Live> live;
			for (auto& c : cuts) {
				Live l{ Segments(c), {}, 0.f };
				if (l.seg.empty()) continue;
				l.c = c.pts[c.pts.size() / 2].p;
				for (auto& s : l.seg) l.r = std::max(l.r, len(s.mid - l.c) + s.reach);
				live.push_back(std::move(l));
			}
			std::vector<Poly> polys, next;
			Poly in, out, cur;
			auto emit = [&](std::vector<Vert>& to, std::uint32_t t, const PV& p, float u, float v) { to.push_back(Vert{ t, p.b, p.p, p.dn, u, v }); };
			for (std::uint32_t t = 0; t < m.tris; ++t) {
				const std::uint32_t i0 = m.idx[t * 3], i1 = m.idx[t * 3 + 1], i2 = m.idx[t * 3 + 2];
				const V3 A = m.pos[i0], B = m.pos[i1], C = m.pos[i2];
				const V3 c = (A + B + C) * (1.f / 3.f);
				const float rad = std::sqrt(std::max({ dot(A - c, A - c), dot(B - c, B - c), dot(C - c, C - c) }));
				bool dented = false, hit = false;
				for (auto& d : dents) dented |= len(c - d.p) < rad + d.r * 1.42f && dot(m.nrm[i0] + m.nrm[i1] + m.nrm[i2], d.n) > 0.f;
				for (auto& l : live) hit |= len(c - l.c) < rad + l.r + pushed;
				if (!dented && !hit) continue;
				V3 fn = cross(B - A, C - A);
				const float area2 = len(fn);
				if (area2 < 1e-9f) continue;
				fn = fn * (1.f / area2);
				const V3 sn = norm(m.nrm[i0] + m.nrm[i1] + m.nrm[i2]);
				const float wind = dot(fn, sn) < 0.f ? -1.f : 1.f;   // which way round this mesh's faces go
				Poly whole;
				whole.v = { PV{ { 1, 0, 0 }, A, {} }, PV{ { 0, 1, 0 }, B, {} }, PV{ { 0, 0, 1 }, C, {} } };
				whole.tag = { -1, -1, -1 };
				polys.assign(1, whole);
				bool changed = false;
				if (dented) {
					// fine enough to show the dent, then pushed in
					float fine = 1e9f;
					for (auto& d : dents) if (len(c - d.p) < rad + d.r * 1.42f) fine = std::min(fine, d.r * 0.4f);
					for (std::size_t k = 0; k < polys.size() && polys.size() < 512;) {
						Poly& q = polys[k];
						int e = 0;
						float el = 0.f;
						for (int j = 0; j < 3; ++j) if (const float l = len(q.v[(j + 1) % 3].p - q.v[j].p); l > el) { el = l; e = j; }
						if (el <= fine) { ++k; continue; }
						const PV x = q.v[e], y = q.v[(e + 1) % 3], z = q.v[(e + 2) % 3];
						const PV mid{ (x.b + y.b) * 0.5f, (x.p + y.p) * 0.5f, {} };
						Poly q2 = q;
						q.v = { x, mid, z };
						q2.v = { mid, y, z };
						polys.push_back(std::move(q2));
					}
					for (auto& q : polys)
						for (auto& v : q.v) {
							const V3 was = v.p;
							Push(dents, v.p, norm(m.nrm[i0] * v.b.x + m.nrm[i1] * v.b.y + m.nrm[i2] * v.b.z), v.dn);
							changed |= len(v.p - was) > 1e-4f;
						}
					if (!changed) polys.assign(1, whole);
				}
				if (hit)
					for (auto& l : live) {
						if (len(c - l.c) >= rad + l.r + pushed) continue;
						for (auto& s : l.seg) {
							if (const V3 cm = c - s.mid; dot(cm, cm) > (rad + s.reach + pushed) * (rad + s.reach + pushed)) continue;
							const float facing = dot(sn, s.n);
							if (std::fabs(facing) < 0.15f) continue;
							// the lining: cut out too, without walls of its own
							const bool lining = facing < 0.f;
							const Plane thin{ s.pl[5].n, dot(s.pl[5].n, s.mid) + kLining };
							auto side = [&](int k) -> const Plane& { return k == 5 && lining ? thin : s.pl[k]; };
							next.clear();
							for (auto& q : polys) {
								// what of this piece is inside the prism; nothing: it is left as it is
								bool apart = false;   // (wholly outside one side: nothing to work out)
								for (int k = 0; k < 6 && !apart; ++k) {
									apart = true;
									for (auto& v : q.v) if (Side(side(k), v.p) < -1e-5f) { apart = false; break; }
								}
								if (apart) { next.push_back(std::move(q)); continue; }
								cur = q;
								for (int k = 0; k < 6 && !cur.v.empty(); ++k) { Split(cur, side(k), k, in, out); std::swap(cur, in); }
								if (cur.v.empty() || Area(cur) < 1e-7f) { next.push_back(q); continue; }
								changed = true;
								cur = q;
								for (int k = 0; k < 6 && !cur.v.empty(); ++k) {
									Split(cur, side(k), k, in, out);
									if (!out.v.empty() && Area(out) > 1e-7f) next.push_back(out);
									std::swap(cur, in);
								}
								if (lining) continue;
								// its left and right edges are the lips: each hangs its wall
								for (std::size_t e = 0; e < cur.v.size(); ++e) {
									if (cur.tag[e] != 0 && cur.tag[e] != 1) continue;
									const PV E[2] = { cur.v[e], cur.v[(e + 1) % cur.v.size()] };
									if (len(E[0].p - E[1].p) < 1e-4f) continue;
									constexpr int kRows = 4;
									constexpr float kF[kRows] = { 0.f, 0.12f, 0.42f, 1.f };
									PV G[2][kRows];
									float U[2][kRows], V[2];
									for (int k = 0; k < 2; ++k) {
										const float d0 = -Side(s.pl[2], E[k].p), d1 = -Side(s.pl[3], E[k].p);
										const float f = std::clamp(d0 / std::max(d0 + d1, 1e-6f), 0.f, 1.f);
										const V3 pc = s.a->p + (s.b->p - s.a->p) * f, nc = norm(s.a->n + (s.b->n - s.a->n) * f);
										const float deep = s.a->d + (s.b->d - s.a->d) * f;
										const V3 r = E[k].p - pc;
										const float h = dot(r, nc);
										V3 lat = r - nc * h;
										// (where two stretches meet, exactly the same point for both)
										const Point* at = f < 1e-3f ? s.a : f > 1.f - 1e-3f ? s.b : nullptr;
										if (at) lat = norm(cross(nc, at == s.a ? s.ta : s.tb)) * (cur.tag[e] == 0 ? at->w : -at->w);
										// the top tucked a hair under the skin's edge, so no light shows between the two
										const V3 tuck = lat * (0.012f / std::max(len(lat), 0.012f)) - nc * 0.004f;
										V[k] = s.along + len(s.b->p - s.a->p) * f;
										for (int j = 0; j < kRows; ++j) {
											const float F = kF[j];
											G[k][j] = E[k];
											// steep under the lip, closing towards the bottom, and a hair past the middle there so
											// the two sides cross instead of leaving a slit when the body bends
											G[k][j].p = pc + lat * (1.f - 1.08f * std::pow(F, 1.7f)) + nc * (h * (1.f - F) - deep * F);
											U[k][j] = deep * F;
										}
										G[k][0].p = G[k][0].p + tuck;
									}
									const V3 face = s.side * (cur.tag[e] == 0 ? -1.f : 1.f);   // into the cut
									for (int j = 0; j + 1 < kRows; ++j) {
										const int Q[2][3][2] = { { { 0, j }, { 1, j }, { 1, j + 1 } }, { { 0, j }, { 1, j + 1 }, { 0, j + 1 } } };
										for (auto& T : Q) {
											const V3 a = G[T[0][0]][T[0][1]].p, b = G[T[1][0]][T[1][1]].p, d = G[T[2][0]][T[2][1]].p;
											const V3 g = cross(b - a, d - a);
											if (len(g) < 1e-8f) continue;
											const bool flip = dot(g, face) * wind < 0.f;
											const int order[3] = { 0, flip ? 2 : 1, flip ? 1 : 2 };
											for (int o : order) emit(R.walls, t, G[T[o][0]][T[o][1]], U[T[o][0]][T[o][1]], V[T[o][0]]);
										}
									}
								}
							}
							polys.swap(next);
						}
					}
				if (!changed) continue;
				R.gone.push_back(t);
				for (auto& q : polys)
					for (std::size_t k = 1; k + 1 < q.v.size(); ++k) {
						if (len(cross(q.v[k].p - q.v[0].p, q.v[k + 1].p - q.v[0].p)) < 1e-8f) continue;
						emit(R.skin, t, q.v[0], 0, 0);
						emit(R.skin, t, q.v[k], 0, 0);
						emit(R.skin, t, q.v[k + 1], 0, 0);
					}
			}
			return R;
		}

		// ---- the game's vertices: a made vertex in the piece's own vertex format, blended from its triangle's corners
		inline float FromHalf(std::uint16_t h)
		{
			const std::uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
			if (e == 0) { const float v = std::ldexp(float(m), -24); return s ? -v : v; }
			const std::uint32_t f = s | (e == 31 ? 0x7F800000u : (e + 112) << 23) | (m << 13);
			float r;
			std::memcpy(&r, &f, 4);
			return r;
		}
		inline std::uint16_t ToHalf(float v)
		{
			const std::uint16_t s = std::signbit(v) ? 0x8000 : 0;
			const float a = std::fabs(v);
			if (!(a < 65504.f)) return s | 0x7BFF;
			if (a < 6.1035156e-5f) return s | std::uint16_t(std::lround(a * 16777216.f));
			int e;
			const float m = std::frexp(a, &e);   // a = m * 2^e, m in [0.5, 1)
			const long q = std::lround((m * 2.f - 1.f) * 1024.f);
			return s | std::uint16_t(((e + 14) << 10) + q);   // (a rounded-up mantissa carries into the exponent)
		}

		struct Layout
		{
			std::uint32_t stride = 0;
			bool          full = false;                                   // positions as 32-bit floats
			int           uv = -1, nrm = -1, tan = -1, col = -1, skin = -1;   // byte offsets, -1 none
		};

		inline void Pack(const std::uint8_t* raw, const Layout& L, const std::uint32_t* tri, const Vert& v, bool wall, std::uint8_t* out)
		{
			const std::uint8_t* c[3] = { raw + std::size_t(tri[0]) * L.stride, raw + std::size_t(tri[1]) * L.stride, raw + std::size_t(tri[2]) * L.stride };
			const float b[3] = { v.b.x, v.b.y, v.b.z };
			const int top = b[0] >= b[1] && b[0] >= b[2] ? 0 : b[1] >= b[2] ? 1 : 2;
			std::memcpy(out, c[top], L.stride);   // (anything not blended below)
			if (L.full) {
				float p[4] = { v.pos.x, v.pos.y, v.pos.z, 0.f };
				for (int k = 0; k < 3; ++k) { float w; std::memcpy(&w, c[k] + 12, 4); p[3] += w * b[k]; }
				std::memcpy(out, p, 16);
			} else {
				std::uint16_t p[4] = { ToHalf(v.pos.x), ToHalf(v.pos.y), ToHalf(v.pos.z), 0 };
				float w = 0.f;
				for (int k = 0; k < 3; ++k) { std::uint16_t h; std::memcpy(&h, c[k] + 6, 2); w += FromHalf(h) * b[k]; }
				p[3] = ToHalf(w);
				std::memcpy(out, p, 8);
			}
			if (L.uv >= 0) {
				float t[2] = { v.u, v.v };
				if (!wall)
					for (int j = 0; j < 2; ++j) {
						t[j] = 0.f;
						for (int k = 0; k < 3; ++k) { std::uint16_t h; std::memcpy(&h, c[k] + L.uv + j * 2, 2); t[j] += FromHalf(h) * b[k]; }
					}
				const std::uint16_t h[2] = { ToHalf(t[0]), ToHalf(t[1]) };
				std::memcpy(out + L.uv, h, 4);
			}
			for (int o : { L.nrm, L.tan }) {
				if (o < 0) continue;
				float q[4] = {};
				for (int k = 0; k < 3; ++k) for (int j = 0; j < 4; ++j) q[j] += (c[k][o + j] / 127.5f - 1.f) * b[k];
				V3 n = norm(V3{ q[0], q[1], q[2] });
				if (o == L.nrm) n = norm(n + v.dn);
				const float r[4] = { n.x, n.y, n.z, q[3] };
				for (int j = 0; j < 4; ++j) out[o + j] = std::uint8_t(std::clamp(std::lround((r[j] + 1.f) * 127.5f), 0l, 255l));
			}
			if (L.col >= 0)
				for (int j = 0; j < 4; ++j) out[L.col + j] = std::uint8_t(std::clamp(std::lround(c[0][L.col + j] * b[0] + c[1][L.col + j] * b[1] + c[2][L.col + j] * b[2]), 0l, 255l));
			if (L.skin >= 0) {
				// the corners' bones together, the four strongest kept
				struct BW { std::uint8_t i; float w; } s[12];
				int n = 0;
				for (int k = 0; k < 3; ++k)
					for (int j = 0; j < 4; ++j) {
						std::uint16_t h;
						std::memcpy(&h, c[k] + L.skin + j * 2, 2);
						const float w = FromHalf(h) * b[k];
						if (!(w > 0.f)) continue;
						const std::uint8_t i = c[k][L.skin + 8 + j];
						int at = 0;
						while (at < n && s[at].i != i) ++at;
						if (at == n) s[n++] = { i, 0.f };
						s[at].w += w;
					}
				if (n) {
					std::sort(s, s + n, [](const BW& x, const BW& y) { return x.w > y.w; });
					float sum = 0.f;
					for (int j = 0; j < std::min(n, 4); ++j) sum += s[j].w;
					for (int j = 0; j < 4; ++j) {
						const std::uint16_t h = j < n ? ToHalf(s[j].w / sum) : 0;
						std::memcpy(out + L.skin + j * 2, &h, 2);
						out[L.skin + 8 + j] = j < n ? s[j].i : s[0].i;
					}
				}
			}
		}
	}
}
