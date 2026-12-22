// Real Blood - body blood runs (port of TTWVR 0x10547740 / 0x1054d810 / 0x1056fb50 / 0x1056f500 / 0x10565190).
#include "BodyRuns.h"

#include <algorithm>
#include <map>

namespace RB::Runs
{
	namespace
	{
		constexpr V3 kGravity{ 0.f, 0.f, -1.f };

		struct Tri
		{
			V3 a, b, c, n;
		};

		Tri GetTri(const Mesh& m, std::int32_t t)
		{
			const auto i0 = m.idx[t * 3], i1 = m.idx[t * 3 + 1], i2 = m.idx[t * 3 + 2];
			Tri r{ m.pos[i0], m.pos[i1], m.pos[i2], {} };
			r.n = norm(cross(r.b - r.a, r.c - r.a));
			// orient by the vertex normals (body meshes can have flipped winding)
			if (!m.nrm.empty()) {
				const V3 vn = m.nrm[i0] + m.nrm[i1] + m.nrm[i2];
				if (dot(vn, r.n) < 0.f)
					r.n = r.n * -1.f;
			}
			return r;
		}

		// rotate v (perpendicular to n) about n by angle a
		V3 RotateAbout(const V3& v, const V3& n, float a)
		{
			return v * std::cos(a) + cross(n, v) * std::sin(a);
		}

		// barycentric change for an in-plane move d
		bool BaryDelta(const Tri& t, const V3& d, V3& out)
		{
			const V3 e1 = t.b - t.a, e2 = t.c - t.a;
			const float d11 = dot(e1, e1), d12 = dot(e1, e2), d22 = dot(e2, e2);
			const float den = d11 * d22 - d12 * d12;
			if (std::fabs(den) < 1e-14f)
				return false;
			const float r1 = dot(d, e1), r2 = dot(d, e2);
			const float v = (r1 * d22 - r2 * d12) / den;
			const float w = (r2 * d11 - r1 * d12) / den;
			out = { -v - w, v, w };
			return true;
		}

		float& C(V3& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
		float  C(const V3& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

		enum class Travel
		{
			kOk,
			kOpenEdge,  // slid along an open edge (neckline, cut-off mesh) until a vertex
			kStuck
		};

		// Moves (tri, bary) by world vector d across the surface. Returns distance actually moved.
		Travel Move(const Mesh& m, std::int32_t& tri, V3& bary, V3 d, float& moved)
		{
			moved = 0.f;
			for (int guard = 0; guard < 16; ++guard) {
				const Tri t = GetTri(m, tri);
				// keep the move in this triangle's plane, same length
				const float L = len(d);
				if (L < 1e-6f)
					return Travel::kOk;
				V3 dp = d - t.n * dot(t.n, d);
				const float lp = len(dp);
				if (lp < 1e-6f)
					return Travel::kStuck;
				dp = dp * (L / lp);

				V3 db;
				if (!BaryDelta(t, dp, db))
					return Travel::kStuck;
				float tExit = 1.f;
				int   hit = -1;
				for (int i = 0; i < 3; ++i) {
					const float bi = C(bary, i), di = C(db, i);
					if (di < -1e-9f) {
						const float ti = -bi / di;
						if (ti < tExit) {
							tExit = std::max(ti, 0.f);
							hit = i;
						}
					}
				}
				if (hit < 0) {
					bary = bary + db;
					moved += L;
					return Travel::kOk;
				}
				// go to the edge opposite vertex `hit`
				bary = bary + db * tExit;
				C(bary, hit) = 0.f;
				moved += L * tExit;
				d = dp * (1.f - tExit);

				const int e = (hit + 1) % 3;  // edge v[e] -> v[e+1] is opposite vertex hit
				const int nb = m.adj[tri][e];
				const std::uint32_t va = m.idx[tri * 3 + e], vb = m.idx[tri * 3 + (e + 1) % 3];
				const float wa = C(bary, e), wb = C(bary, (e + 1) % 3);
				if (nb < 0)
					return Travel::kOpenEdge;  // the mesh ends here (neckline, sleeve, cut-off piece): the caller may hand the run on
				// cross onto the neighbour: match vertices by welded id
				V3 nbBary{};
				const std::uint32_t wA = m.weld[va], wB = m.weld[vb];
				for (int k = 0; k < 3; ++k) {
					const auto wk = m.weld[m.idx[nb * 3 + k]];
					if (wk == wA)
						C(nbBary, k) = wa;
					else if (wk == wB)
						C(nbBary, k) = wb;
				}
				// nudge inside a hair so the next exit test is clean
				const V3 ctr{ 1.f / 3, 1.f / 3, 1.f / 3 };
				nbBary = nbBary * 0.9999f + ctr * 0.0001f;
				tri = nb;
				bary = nbBary;
			}
			return Travel::kOk;
		}

		// 0x1056f500: when the list is full, drop the middle point closest (< 0.08) to the line through its
		// neighbours (neighbours at most 4 units apart). Returns false if nothing can be dropped.
		bool Trim(Run& r, const Mesh& m, std::size_t maxPts)
		{
			while (r.pts.size() >= maxPts) {
				float       best = 0.08f;
				std::size_t bi = 0;
				for (std::size_t i = 1; i + 1 < r.pts.size(); ++i) {
					const V3 a = m.Point(r.pts[i - 1].tri, r.pts[i - 1].bary);
					const V3 p = m.Point(r.pts[i].tri, r.pts[i].bary);
					const V3 b = m.Point(r.pts[i + 1].tri, r.pts[i + 1].bary);
					const V3 ab = b - a;
					const float l2 = dot(ab, ab);
					if (l2 < 1e-12f || l2 > 16.f)
						continue;
					const float t = std::clamp(dot(p - a, ab) / l2, 0.f, 1.f);
					const float dev = len(a + ab * t - p);
					if (dev < best) {
						best = dev;
						bi = i;
					}
				}
				if (bi == 0)
					return false;
				r.pts.erase(r.pts.begin() + bi);
			}
			return true;
		}

		// 0x1056fb50
		void Record(Run& r, const Mesh& m, Rng& rng, const Params& p)
		{
			r.noiseW = r.noiseW * 0.6f + (rng() * 0.6f + 0.7f) * 0.4f;
			if (!Trim(r, m, p.maxPoints)) {
				r.alive = false;
				return;
			}
			r.pts.push_back({ r.tri, r.bary, r.noiseW, r.age });
		}
	}

	void Mesh::BuildAdjacency()
	{
		const auto nt = TriCount();
		adj.assign(nt, { -1, -1, -1 });
		// every edge as (welded ends, triangle*3+edge), sorted: the triangles sharing an edge end up side by side
		// (one sort instead of a map of lists; same neighbours, a big body read in a fraction of the time)
		struct E { std::uint64_t key; std::uint32_t te; };
		std::vector<E> edges;
		edges.reserve(std::size_t(nt) * 3);
		for (std::uint32_t t = 0; t < nt; ++t)
			for (int e = 0; e < 3; ++e) {
				auto a = weld[idx[t * 3 + e]], b = weld[idx[t * 3 + (e + 1) % 3]];
				if (a > b)
					std::swap(a, b);
				edges.push_back({ (std::uint64_t(a) << 32) | b, t * 3 + std::uint32_t(e) });
			}
		std::sort(edges.begin(), edges.end(), [](const E& x, const E& y) { return x.key != y.key ? x.key < y.key : x.te < y.te; });
		for (std::size_t i = 0; i < edges.size();) {
			std::size_t j = i;
			while (j < edges.size() && edges[j].key == edges[i].key) ++j;
			if (j - i >= 2)
				for (std::size_t m = i; m < j; ++m) {
					const std::uint32_t t = edges[m].te / 3;
					for (std::size_t q = i; q < j; ++q)
						if (edges[q].te / 3 != t) {
							adj[t][edges[m].te % 3] = std::int32_t(edges[q].te / 3);
							break;
						}
				}
			i = j;
		}
	}

	V3 Mesh::Point(std::int32_t t, const V3& b) const
	{
		return pos[idx[t * 3]] * b.x + pos[idx[t * 3 + 1]] * b.y + pos[idx[t * 3 + 2]] * b.z;
	}

	Wound MakeWound(std::int32_t tri, const V3& bary, float size, bool heavy, Rng& rng)
	{
		Wound w{ tri, bary, {} };
		const float scale = std::clamp(size / 2.4f, 0.8f, 1.6f);
		int total, nA;
		if (heavy) {
			total = 14 + int(rng() * 10.99f);
			nA = 8;
		} else {
			total = 3 + int(std::pow(rng(), 1.3f) * 17.99f);
			nA = 4 + int(rng() * 2.99f);
		}
		const float base = rng() * 0.1f + 0.03f;
		float       t = base;
		for (int i = 0; i < total; ++i) {
			Run r;
			r.delay = t;
			const float u = rng();
			if (i < nA)
				t += u * 0.1f + 0.05f;
			else
				t = base + (heavy ? u + 0.15f : u * 2.2f + 0.3f);
			r.lifetime = heavy ? rng() * 16.f + 8.f : rng() * 13.f + 3.f;
			r.speed = rng() * 2.4f + 1.6f;
			r.width = (rng() * 0.17f + 0.28f) * 1.5f * scale;
			r.seed = rng() * 6.28f;
			r.freq = rng() * 2.f + 0.8f;
			w.runs.push_back(std::move(r));
		}
		if (w.runs.size() > 24)
			w.runs.resize(24);
		return w;
	}

	void Step(Wound& w, const Mesh& m, float dt, Rng& rng, const Params& p)
	{
		for (auto& r : w.runs) {
			if (!r.alive)
				continue;
			if (r.delay > 0.f) {
				r.delay -= dt;
				if (r.delay > 0.f)
					continue;
			}
			if (r.tri < 0 && r.startTri >= 0) {
				r.tri = r.startTri;
				r.bary = r.startBary;
				Record(r, m, rng, p);
			} else if (r.tri < 0) {
				// start somewhere on the wound's lip: a short random hop from its centre
				r.tri = w.tri;
				r.bary = w.bary;
				const Tri t = GetTri(m, r.tri);
				V3 tan = norm(t.b - t.a);
				tan = RotateAbout(tan, t.n, r.seed);
				float moved;
				Move(m, r.tri, r.bary, tan * (rng() * r.width * 1.5f), moved);
				Record(r, m, rng, p);
			}
			r.age += dt;
			if (r.age >= r.lifetime) {
				r.alive = false;
				continue;
			}
			float budget = std::pow(1.f - r.age / r.lifetime, 0.7f) * r.speed * dt;
			for (int it = 0; it < 64 && budget > 1e-4f && r.alive; ++it) {
				const Tri t = GetTri(m, r.tri);
				const V3 down = kGravity - t.n * dot(t.n, kGravity);
				const float slope = len(down);
				if (slope < p.gravityMinSlope) {
					r.dripped = t.n.z < p.dripNz;  // hanging under a surface: falls off as a drop
					r.alive = false;
					break;
				}
				const float sf = slope < p.slowSlope ? slope / p.slowSlope : 1.f;
				const float a = std::sin(r.age * r.freq * 2.7f + r.seed * 1.9f) * 0.06f +
				                std::sin(r.age * r.freq + r.seed) * 0.1f;
				const V3 dir = RotateAbout(down * (1.f / slope), t.n, a);
				const float step = std::clamp((p.minStep - r.distSinceLast) / sf, 0.01f, budget);
				float moved = 0.f;
				const auto res = Move(m, r.tri, r.bary, dir * (step * sf), moved);
				budget -= step;
				r.distSinceLast += moved;
				if (r.distSinceLast >= p.minStep) {
					Record(r, m, rng, p);
					r.distSinceLast = 0.f;
				}
				if (res == Travel::kOpenEdge) {
					r.hitEdge = true;
					r.alive = false;
				} else if (res == Travel::kStuck)
					r.alive = false;
			}
		}
	}

	float DrawWidth(const Run& r, const Mesh&, std::size_t i)
	{
		const auto n = r.pts.size();
		const float t = n > 1 ? float(i) / float(n - 1) : 0.f;
		const auto& pt = r.pts[i];
		const float soak = std::exp(-(r.age - pt.age) / 3.f);
		const float w = (soak * 0.25f + 0.75f) * pt.noise * r.width * (1.f - t * 0.5f) * ((1.f - t) * 0.4f * (1.f - t) + 1.f);
		return std::min(w, 1.4f);
	}
}
