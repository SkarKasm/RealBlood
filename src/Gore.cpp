// Real Blood - voxel gore, milestone 2 (see Gore.h). Copyright (C) 2026 Real Blood contributors. GPL v3.
#include "Gore.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace RB::Gore
{
	namespace
	{
		constexpr float kUnitsPerMetre = 70.f;   // Skyrim: about 70 units a metre

		struct Job
		{
			const void*           piece;
			std::unique_ptr<Mesh> mesh;
			Hit                   hit;
		};

		// what the worker keeps per body piece
		struct Body
		{
			std::unique_ptr<Mesh> mesh;   // metres
			gore::VoxelBody       vb;
			int                   hits = 0;
		};

		std::atomic<bool>                g_enabled{ false };
		float                            g_cellM = 0.005f;
		int                              g_maxBodies = 8;
		std::mutex                       g_qLock;
		std::condition_variable          g_qCv;
		std::deque<Job>                  g_queue;
		std::unordered_set<const void*>  g_sent;      // main thread: pieces whose mesh has been handed over
		std::once_flag                   g_start;

		using Clock = std::chrono::steady_clock;
		double Ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

		void Build(Body& b, const void* piece)
		{
			const auto t0 = Clock::now();
			auto& m = *b.mesh;
			gore::Body gb;
			gb.pos = m.pos;
			gb.bone = m.bone;
			gb.idx = m.idx;
			if (!b.vb.build(gb, g_cellM)) {
				spdlog::warn("gore: '{}' could not be voxelised", m.name);
				return;
			}
			int rods = 0;
			for (auto& bn : m.bones) {
				if (bn.parent < 0 || bn.parent >= int(m.bones.size())) continue;
				const float r = rbgore::BoneRadius(m.bones[bn.parent].name);
				const gore::V3 a = m.bones[bn.parent].joint, c = bn.joint;
				if (r <= 0.f || gore::len(c - a) < 0.03f) continue;
				b.vb.addBoneRod(a, c, r, std::uint8_t(std::min(254, bn.parent)));
				++rods;
			}
			std::size_t solid = 0, bone = 0;
			for (auto s : b.vb.state) { solid += s == gore::SOLID; bone += s == gore::BONE; }
			const double mb = double(b.vb.state.size()) * 3.0 / (1024.0 * 1024.0);
			std::string parts;
			for (auto& pc : m.pieces) parts += (parts.empty() ? "" : ", ") + pc.name;
			spdlog::info("gore: {} ({}; {} verts) voxelised in {:.0f} ms: {} x {} x {} cells of {:.1f} cm, {} flesh, {} bone ({} rods), {:.1f} MB",
				m.name, parts, m.pos.size(), Ms(t0), b.vb.nx, b.vb.ny, b.vb.nz, g_cellM * 100.f, solid, bone, rods, mb);
		}

		std::string g_dumpDir;   // set: the first person built is written there for tools/gore_offline
		int         g_dumped = 0;

		// the person (all skin pieces) and this hit in the offline tool's RBGD format, game units
		void DumpPerson(const Body& b, const Hit& h)
		{
			if (g_dumpDir.empty() || g_dumped >= 2) return;
			const auto& m = *b.mesh;
			const std::string path = g_dumpDir + "\\RealBlood_person" + std::to_string(g_dumped++) + ".bin";
			std::FILE* f = std::fopen(path.c_str(), "wb");
			if (!f) return;
			auto u32 = [&](std::uint32_t v) { std::fwrite(&v, 4, 1, f); };
			auto i32 = [&](std::int32_t v) { std::fwrite(&v, 4, 1, f); };
			auto f3 = [&](gore::V3 v) { std::fwrite(&v, 12, 1, f); };
			auto str = [&](const std::string& t, std::size_t n) { std::string z(n, char(0)); z.replace(0, std::min(n - 1, t.size()), t.substr(0, n - 1)); std::fwrite(z.data(), 1, n, f); };
			std::fwrite("RBGD", 1, 4, f);
			u32(1); u32(std::uint32_t(m.pos.size())); u32(std::uint32_t(m.idx.size() / 3)); u32(std::uint32_t(m.bones.size()));
			for (auto& p : m.pos) f3(p * kUnitsPerMetre);
			for (auto& p : m.nrm) f3(p);
			for (auto bn : m.bone) { const std::uint16_t q[4] = { bn, 0, 0, 0 }; std::fwrite(q, 2, 4, f); }
			for (std::size_t v = 0; v < m.pos.size(); ++v) { const float w[4] = { 1, 0, 0, 0 }; std::fwrite(w, 4, 4, f); }
			std::fwrite(m.idx.data(), 4, m.idx.size(), f);
			for (auto& bn : m.bones) { str(bn.name, 64); f3(bn.joint * kUnitsPerMetre); i32(bn.parent); }
			i32(0); f3(gore::V3{ 1, 0, 0 }); f3(h.point); f3(h.dir); f3(h.normal);
			const float sp = 0.f; std::fwrite(&sp, 4, 1, f);
			u32(std::uint32_t(h.blade.size()));
			for (auto& s : h.blade) { std::fwrite(&s.t, 4, 1, f); f3(s.grip); f3(s.tip); }
			const std::uint8_t fl[2] = { std::uint8_t(h.isBlade), std::uint8_t(h.heavy) };
			std::fwrite(fl, 1, 2, f);
			str("whole person", 32);
			str(m.name, 64);
			std::fclose(f);
			spdlog::info("gore: wrote {} for the offline tool", path);
		}

		void Carve(Body& b, Hit& h)
		{
			if (b.hits == 0) DumpPerson(b, h);
			const auto t0 = Clock::now();
			const float s = 1.f / kUnitsPerMetre;
			const gore::V3 hit = h.point * s;
			std::vector<rbgore::Sample> smp = h.blade;
			for (auto& x : smp) { x.grip = x.grip * s; x.tip = x.tip * s; }
			const float off = rbgore::AnchorSweep(smp, hit);
			const float maxDeep = h.heavy ? 0.05f : 0.035f, reach = 0.14f;
			float cutLen = 0.f;
			int cut = rbgore::CarveSweep(b.vb, smp, hit, maxDeep, reach, &cutLen);
			bool slit = false;
			if (!cut) {
				cut = rbgore::CarveSweep(b.vb, rbgore::SlitAlong(hit, h.normal, h.dir), hit, maxDeep, reach, &cutLen);
				slit = true;
			}
			const double tCarve = Ms(t0);
			// what milestones 3 and 4 will draw: the wound walls, and the skin with its cut taken out
			const auto t1 = Clock::now();
			gore::Mesh walls = b.vb.remesh(true);
			const double tWalls = Ms(t1);
			const auto t2 = Clock::now();
			rbgore::SkinCut sc(b.vb);
			std::vector<gore::V3> sub;
			std::size_t cutTris = 0, parts = 0;
			const auto& m = *b.mesh;
			for (std::size_t t = 0; t + 2 < m.idx.size(); t += 3) {
				const gore::V3 X[3] = { m.pos[m.idx[t]], m.pos[m.idx[t + 1]], m.pos[m.idx[t + 2]] };
				const gore::V3 N[3] = { gore::norm(m.nrm[m.idx[t]]), gore::norm(m.nrm[m.idx[t + 1]]), gore::norm(m.nrm[m.idx[t + 2]]) };
				sub.clear();
				if (sc.Run(X, N, sub)) continue;
				++cutTris;
				parts += sub.size() / 3;
			}
			const double tSkin = Ms(t2);
			++b.hits;
			spdlog::info("gore: hit {} on {} ('{}'): {} cells cut along {:.1f} cm{} (blade {:.1f} cm off the contact, {} samples) in {:.1f} ms; "
						 "walls {} tris in {:.1f} ms; skin {} tris cut into {} parts in {:.1f} ms",
				b.hits, h.victim, h.piece, cut, cutLen * 100.f, slit ? " as a plain slit (no sweep through the body)" : "",
				off >= 0.f ? off * 100.f : -1.f, smp.size(), tCarve, walls.idx.size() / 3, tWalls, cutTris, parts, tSkin);
		}

		void Worker()
		{
			std::unordered_map<const void*, Body> bodies;
			for (;;) {
				Job j;
				{
					std::unique_lock l(g_qLock);
					g_qCv.wait(l, [] { return !g_queue.empty(); });
					j = std::move(g_queue.front());
					g_queue.pop_front();
				}
				try {
					auto it = bodies.find(j.piece);
					if (it == bodies.end()) {
						if (!j.mesh) continue;
						if (int(bodies.size()) >= g_maxBodies) {
							spdlog::info("gore: {} bodies already voxelised - '{}' left out", g_maxBodies, j.mesh->name);
							continue;
						}
						auto& m = *j.mesh;   // to metres
						const float s = 1.f / kUnitsPerMetre;
						for (auto& p : m.pos) p = p * s;
						for (auto& bn : m.bones) bn.joint = bn.joint * s;
						it = bodies.emplace(j.piece, Body{}).first;
						it->second.mesh = std::move(j.mesh);
						Build(it->second, j.piece);
					}
					if (!it->second.vb.state.empty()) Carve(it->second, j.hit);
				} catch (const std::exception& e) {
					spdlog::error("gore: worker failed on a hit: {}", e.what());
				}
			}
		}
	}

	void SetDumpDir(const std::string& a_dir) { g_dumpDir = a_dir; }

	void Configure(bool a_enabled, float a_cellCm, int a_maxBodies)
	{
		g_enabled = a_enabled;
		g_cellM = std::clamp(a_cellCm, 0.3f, 2.f) / 100.f;
		g_maxBodies = std::clamp(a_maxBodies, 1, 32);
		if (a_enabled) spdlog::info("gore: voxel gore on (milestone 2: built and cut on a worker thread, not drawn yet), {:.1f} cm voxels, up to {} bodies", g_cellM * 100.f, g_maxBodies);
	}

	bool Enabled() { return g_enabled; }

	bool Known(const void* a_piece) { return g_sent.contains(a_piece); }

	void OnHit(const void* a_piece, std::unique_ptr<Mesh> a_mesh, Hit a_hit)
	{
		if (!g_enabled) return;
		std::call_once(g_start, [] { std::thread(Worker).detach(); });
		if (a_mesh) g_sent.insert(a_piece);
		{
			std::scoped_lock l(g_qLock);
			if (g_queue.size() > 64) return;   // the worker is far behind: drop this hit
			g_queue.push_back(Job{ a_piece, std::move(a_mesh), std::move(a_hit) });
		}
		g_qCv.notify_one();
	}
}
