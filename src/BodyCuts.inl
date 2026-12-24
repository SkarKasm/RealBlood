// Real Blood - opened cuts and dents on bodies: included once by Bodies.cpp, inside its anonymous namespace.
// Turns the slash that is painted into the blood layer into real geometry along the same line (gore/cutmesh.h), and
// hands it to CutDraw. Copyright (C) 2026 Real Blood contributors. GPL v3.

		// a piece as the worker needs it, read once (opening one takes about a millisecond a cut: not in a frame)
		struct CutMesh
		{
			const void*                part = nullptr;   // the skin partition it was read from
			std::string                name;
			int                        kind = 0;
			std::vector<gore::V3>      pos, nrm;         // the rest pose
			std::vector<std::uint32_t> idx, partTri;
			std::vector<const void*>   gameIB;           // per partition
			std::vector<std::uint8_t>  raw;              // the game's vertices
			rbgore::cut::Layout        layout;
			rbgore::cut::MeshView View() const { return { pos.data(), nrm.data(), pos.size(), idx.data(), idx.size() / 3 }; }
		};

		struct CutPiece
		{
			RE::NiPointer<RE::BSTriShape>  geom;
			std::vector<rbgore::cut::Cut>  cuts;
			std::vector<rbgore::cut::Dent> dents;
			std::shared_ptr<const CutMesh> mesh;     // none: it can't be opened
			std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>>(true);
		};
		std::unordered_map<RE::BSTriShape*, CutPiece> g_cutPieces;
		constexpr std::size_t kMaxCuts = 16, kMaxDents = 12, kMaxCutPieces = 64;

		gore::V3 GV(const V3& v) { return { v.x, v.y, v.z }; }

		// how the piece's vertices are laid out, checked against what was read from them
		bool ReadLayout(const Body& b, rbgore::cut::Layout& L)
		{
			auto* si = b.geom->GetGeometryRuntimeData().skinInstance.get();
			auto* sp = si ? si->skinPartition.get() : nullptr;
			if (!sp || !sp->numPartitions || !b.uvOK || b.partTri.size() != std::size_t(sp->numPartitions) + 1 || b.rest.size() != sp->vertexCount) return false;
			auto* parts = sp->partitions.data();
			if (!parts[0].buffData || !parts[0].buffData->rawVertexData) return false;
			const auto* raw = parts[0].buffData->rawVertexData;
			for (std::uint32_t i = 1; i < sp->numPartitions; ++i)
				if (!parts[i].buffData || parts[i].buffData->rawVertexData != raw) return false;   // (one vertex buffer for all)
			using VF = RE::BSGraphics::Vertex;
			auto vd = parts[0].vertexDesc;
			L = {};
			L.stride = std::uint32_t(*reinterpret_cast<const std::uint64_t*>(&vd) & 0xF) * 4;
			if (!vd.HasFlag(VF::VF_SKINNED) || L.stride < 20) return false;
			L.skin = int(vd.GetAttributeOffset(VF::VA_SKINNING));
			if (vd.HasFlag(VF::VF_NORMAL)) L.nrm = int(vd.GetAttributeOffset(VF::VA_NORMAL));
			if (vd.HasFlag(VF::VF_NORMAL) && vd.HasFlag(VF::VF_TANGENT)) L.tan = int(vd.GetAttributeOffset(VF::VA_BINORMAL));
			if (vd.HasFlag(VF::VF_COLORS)) L.col = int(vd.GetAttributeOffset(VF::VA_COLOR));
			for (int o : { L.nrm, L.tan, L.col }) if (o >= 0 && std::uint32_t(o) + 4 > L.stride) return false;
			if (std::uint32_t(L.skin) + 12 > L.stride) return false;
			const std::size_t nv = b.rest.size(), step = std::max<std::size_t>(1, nv / 64);
			std::size_t asFull = 0, asHalf = 0, looked = 0;
			for (std::size_t v = 0; v < nv; v += step, ++looked) {
				const auto* p = raw + v * L.stride;
				float f[3];
				std::uint16_t h[3];
				std::memcpy(f, p, 12);
				std::memcpy(h, p, 6);
				const V3& r = b.rest[v];
				asFull += std::fabs(f[0] - r.x) + std::fabs(f[1] - r.y) + std::fabs(f[2] - r.z) < 1e-3f;
				asHalf += std::fabs(Half(h[0]) - r.x) + std::fabs(Half(h[1]) - r.y) + std::fabs(Half(h[2]) - r.z) < 1e-3f;
			}
			if (std::max(asFull, asHalf) * 10 < looked * 9) return false;
			L.full = asFull >= asHalf;
			for (std::uint32_t o = L.full ? 16 : 8; o + 4 <= L.stride && L.uv < 0; o += 4) {
				std::size_t same = 0;
				for (std::size_t v = 0; v < nv; v += step) {
					std::uint16_t t[2];
					std::memcpy(t, raw + v * L.stride + o, 4);
					same += Half(t[0]) == b.uv[v][0] && Half(t[1]) == b.uv[v][1];
				}
				if (same * 10 >= looked * 9) L.uv = int(o);
			}
			return L.uv >= 0 && L.uv != L.nrm && L.uv != L.tan && L.uv != L.col && L.uv != L.skin;
		}

		// outward normals of the rest pose (skins with model-space normal maps carry none)
		std::vector<gore::V3> RestNormals(const Body& b)
		{
			std::vector<gore::V3> n(b.rest.size());
			std::size_t have = 0;
			for (std::size_t v = 0; v < n.size(); ++v) { n[v] = GV(b.restN[v]); have += gore::len(n[v]) > 0.5f; }
			if (have * 10 >= n.size() * 9 && b.geom && [&] {
					// (an attribute that is there but holds one constant direction is no normal either)
					V3 s{};
					for (auto& q : b.restN) s += q;
					return len(s) < 0.9f * float(n.size());
				}()) return n;
			std::fill(n.begin(), n.end(), gore::V3{ 0, 0, 0 });
			for (std::uint32_t t = 0; t < b.mesh.TriCount(); ++t) {
				const auto* i = &b.mesh.idx[t * 3];
				const V3 c = cross(b.rest[i[1]] - b.rest[i[0]], b.rest[i[2]] - b.rest[i[0]]);
				for (int k = 0; k < 3; ++k) { auto& q = n[b.mesh.weld[i[k]]]; q = q + GV(c); }
			}
			for (std::size_t v = 0; v < n.size(); ++v) if (b.mesh.weld[v] != v) n[v] = n[b.mesh.weld[v]];
			for (auto& q : n) q = gore::norm(q);
			return n;
		}

		std::shared_ptr<const CutMesh> ReadCutMesh(const Body& b)
		{
			const auto t0 = std::chrono::steady_clock::now();
			auto m = std::make_shared<CutMesh>();
			if (!ReadLayout(b, m->layout)) return nullptr;
			auto* sp = b.geom->GetGeometryRuntimeData().skinInstance->skinPartition.get();
			auto* parts = sp->partitions.data();
			m->part = sp;
			m->name = b.geom->name.c_str() ? b.geom->name.c_str() : "";
			m->kind = b.kind;
			m->pos.reserve(b.rest.size());
			for (auto& v : b.rest) m->pos.push_back(GV(v));
			m->nrm = RestNormals(b);
			m->idx = b.mesh.idx;
			m->partTri = b.partTri;
			for (std::uint32_t i = 0; i < sp->numPartitions; ++i) m->gameIB.push_back(parts[i].buffData->indexBuffer);
			const auto* raw = parts[0].buffData->rawVertexData;
			m->raw.assign(raw, raw + b.rest.size() * m->layout.stride);
			spdlog::info("cuts: '{}' copied for the worker: {} vertices, {:.2f} ms on the main thread", m->name, m->pos.size(),
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
			return m;
		}

		CutPiece* PieceToCut(Body& b)
		{
			// (FaceGen heads keep their positions in a stream of their own: they keep the painted cut for now)
			if (!s.drawCuts || !CutDraw::Active() || !WoundShader::Active() || !b.geom || b.geom->AsDynamicTriShape()) return nullptr;
			auto it = g_cutPieces.find(b.geom.get());
			if (it == g_cutPieces.end()) {
				if (g_cutPieces.size() >= kMaxCutPieces) return nullptr;
				CutPiece p;
				p.geom = b.geom;
				p.mesh = ReadCutMesh(b);
				if (!p.mesh) Dbg("cuts: '{}' can't be opened (its vertices are laid out another way) - painted only", b.geom->name.c_str());
				it = g_cutPieces.emplace(b.geom.get(), std::move(p)).first;
			} else if (auto* si = b.geom->GetGeometryRuntimeData().skinInstance.get(); it->second.mesh && si && it->second.mesh->part != si->skinPartition.get())
				it->second.mesh = ReadCutMesh(b);   // (a body morph gave it new vertices)
			return it->second.mesh ? &it->second : nullptr;
		}

		struct CutJob
		{
			const void*                        geom;
			std::shared_ptr<const CutMesh>     mesh;
			std::shared_ptr<std::atomic<bool>> alive;
			std::vector<rbgore::cut::Cut>      cuts;
			std::vector<rbgore::cut::Dent>     dents;
		};
		std::mutex              g_cutLock;
		std::condition_variable g_cutCv;
		std::deque<CutJob>      g_cutJobs;

		void RunCutJob(CutJob& j)
		{
			const auto t0 = std::chrono::steady_clock::now();
			const auto& m = *j.mesh;
			const auto r = rbgore::cut::Build(m.View(), std::move(j.cuts), j.dents);
			const std::uint32_t stride = m.layout.stride;
			std::vector<std::uint8_t> verts((r.skin.size() + r.walls.size()) * stride);
			for (std::size_t i = 0; i < r.skin.size(); ++i) rbgore::cut::Pack(m.raw.data(), m.layout, &m.idx[r.skin[i].tri * 3], r.skin[i], false, &verts[i * stride]);
			for (std::size_t i = 0; i < r.walls.size(); ++i) {
				auto w = r.walls[i];
				w.u += 16.f * float(m.kind);   // (whose blood: the wound shader reads it back)
				rbgore::cut::Pack(m.raw.data(), m.layout, &m.idx[w.tri * 3], w, true, &verts[(r.skin.size() + i) * stride]);
			}
			std::vector<CutDraw::Part> out(m.gameIB.size());
			std::size_t g = 0, sv = 0, wv = 0;
			for (std::size_t i = 0; i < out.size(); ++i) {
				auto& o = out[i];
				const std::uint32_t from = m.partTri[i], to = m.partTri[i + 1];
				o.gameIB = m.gameIB[i];
				o.gameCount = (to - from) * 3;
				o.changed = g < r.gone.size() && r.gone[g] < to;
				if (!o.changed) continue;
				o.keep.reserve(o.gameCount);
				for (std::uint32_t t = from; t < to; ++t) {
					if (g < r.gone.size() && r.gone[g] == t) { ++g; continue; }
					for (int k = 0; k < 3; ++k) o.keep.push_back(std::uint16_t(m.idx[t * 3 + k]));
				}
				o.skinFirst = std::uint32_t(sv);
				while (sv < r.skin.size() && r.skin[sv].tri < to) ++sv;
				o.skinCount = std::uint32_t(sv) - o.skinFirst;
				o.wallFirst = std::uint32_t(r.skin.size() + wv);
				while (wv < r.walls.size() && r.walls[wv].tri < to) ++wv;
				o.wallCount = std::uint32_t(r.skin.size() + wv) - o.wallFirst;
			}
			const bool ok = CutDraw::Publish(j.geom, std::move(out), verts, stride, *j.alive);
			spdlog::info("cuts: '{}' opened: {} triangles into {}, walls {}, {} dents, {:.1f} ms on the worker{}", m.name, r.gone.size(), r.skin.size() / 3,
				r.walls.size() / 3, j.dents.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ok ? "" : " - not shown (piece gone, or no buffers)");
		}

		void Reopen(CutPiece& p)
		{
			static std::once_flag start;
			std::call_once(start, [] {
				std::thread([] {
					for (;;) {
						CutJob j;
						{
							std::unique_lock l(g_cutLock);
							g_cutCv.wait(l, [] { return !g_cutJobs.empty(); });
							j = std::move(g_cutJobs.front());
							g_cutJobs.pop_front();
						}
						try { RunCutJob(j); } catch (const std::exception& e) { spdlog::error("cuts: worker failed: {}", e.what()); }
					}
				}).detach();
			});
			{
				std::scoped_lock l(g_cutLock);
				std::erase_if(g_cutJobs, [&](const CutJob& j) { return j.geom == p.geom.get(); });   // (this one has all its cuts)
				g_cutJobs.push_back(CutJob{ p.geom.get(), p.mesh, p.alive, p.cuts, p.dents });
			}
			g_cutCv.notify_one();
		}

		// the painted slash's line, opened for real; true when the piece shows it
		bool OpenCut(Body& b, const Body::CutLine& cl, bool heavy)
		{
			if (cl.pts.size() < 3) return false;
			CutPiece* p = PieceToCut(b);
			if (!p) return false;
			float wmax = 1e-3f;
			for (float w : cl.w) wmax = std::max(wmax, w);
			std::vector<rbgore::cut::Point> line;
			gore::V3 lo{ 1e9f, 1e9f, 1e9f }, hi{ -1e9f, -1e9f, -1e9f };
			for (std::size_t i = 0; i < cl.pts.size(); ++i) {
				const auto& q = cl.pts[i];
				const auto* v = &b.mesh.idx[q.tri * 3];
				rbgore::cut::Point c;
				c.p = GV(b.rest[v[0]] * q.bary.x + b.rest[v[1]] * q.bary.y + b.rest[v[2]] * q.bary.z);
				c.n = gore::norm(p->mesh->nrm[v[0]] * q.bary.x + p->mesh->nrm[v[1]] * q.bary.y + p->mesh->nrm[v[2]] * q.bary.z);
				if (gore::len(c.n) < 0.5f) return false;
				c.w = cl.w[i] * s.cutWidth;
				c.d = s.cutDepth * (heavy ? 1.4f : 1.f) * std::sqrt(cl.w[i] / wmax);
				lo = { std::min(lo.x, c.p.x), std::min(lo.y, c.p.y), std::min(lo.z, c.p.z) };
				hi = { std::max(hi.x, c.p.x), std::max(hi.y, c.p.y), std::max(hi.z, c.p.z) };
				line.push_back(c);
			}
			const auto t0 = std::chrono::steady_clock::now();
			const auto m = p->mesh->View();
			const float far = s.cutDepth * 1.4f / 0.6f;
			std::vector<std::uint32_t> close;
			for (std::uint32_t t = 0; t < m.tris; ++t) {
				const gore::V3 a = m.pos[m.idx[t * 3]];
				if (a.x > lo.x - far - 3.f && a.x < hi.x + far + 3.f && a.y > lo.y - far - 3.f && a.y < hi.y + far + 3.f && a.z > lo.z - far - 3.f && a.z < hi.z + far + 3.f) close.push_back(t);
			}
			// one clean stroke (not over the edge of a sleeve or on to another layer), no deeper than there is room for
			const auto walked = line.size();
			line = rbgore::cut::Stroke(std::move(line), cl.hit, m, close);
			rbgore::cut::Fit(line, m, close, far);
			Dbg("cuts: '{}' {} of the line's {} points opened, worked out in {:.2f} ms", p->mesh->name, line.size(), walked,
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
			auto cut = rbgore::cut::Shape(line, b.rng.s);
			if (cut.pts.empty()) return false;
			if (p->cuts.size() >= kMaxCuts) p->cuts.erase(p->cuts.begin());
			p->cuts.push_back(std::move(cut));
			Reopen(*p);
			return true;
		}

		// metal pushed in where it was struck
		bool DentAt(Body& b, std::int32_t tri, const V3& bc, bool heavy, float weak)
		{
			CutPiece* p = tri >= 0 ? PieceToCut(b) : nullptr;
			if (!p) return false;
			const auto* v = &b.mesh.idx[tri * 3];
			rbgore::cut::Dent d;
			d.p = GV(b.rest[v[0]] * bc.x + b.rest[v[1]] * bc.y + b.rest[v[2]] * bc.z);
			d.n = gore::norm(p->mesh->nrm[v[0]] * bc.x + p->mesh->nrm[v[1]] * bc.y + p->mesh->nrm[v[2]] * bc.z);
			if (gore::len(d.n) < 0.5f) return false;
			d.r = (heavy ? 4.5f : 3.2f) * (0.85f + 0.3f * b.rng());
			d.d = s.dentDepth * (heavy ? 1.5f : 1.f) * (0.7f + 0.6f * weak);
			for (auto& o : p->dents)
				if (gore::len(o.p - d.p) < 1.5f) {   // the same spot again: deeper, up to a point
					o.d = std::min(o.d + d.d * 0.4f, s.dentDepth * 2.5f);
					o.r = std::max(o.r, d.r);
					Reopen(*p);
					return true;
				}
			if (p->dents.size() >= kMaxDents) p->dents.erase(p->dents.begin());
			p->dents.push_back(d);
			Reopen(*p);
			return true;
		}

		// Heavy armour: from full health it only dents; the lower the victim's health, the likelier a blade goes through.
		// One blow is decided once, however many contacts it makes (a_new: this is the first of them).
		struct ArmourBlow { float t; bool holds; };
		std::unordered_map<RE::FormID, ArmourBlow> g_armourBlows;
		bool ArmourHolds(RE::Actor* victim, Body& b, bool blade, float& weak, bool& a_new)
		{
			if (g_armourBlows.size() > 256) g_armourBlows.clear();
			auto& blow = g_armourBlows.try_emplace(victim ? victim->GetFormID() : 0, ArmourBlow{ -100.f, false }).first->second;
			a_new = !(g_time >= blow.t && g_time - blow.t < 0.4f);
			if (!a_new) return blow.holds;
			auto* av = victim ? victim->AsActorValueOwner() : nullptr;
			const float most = av ? av->GetPermanentActorValue(RE::ActorValue::kHealth) : 0.f;
			const float left = most > 1.f ? std::clamp(av->GetActorValue(RE::ActorValue::kHealth) / most, 0.f, 1.f) : 1.f;
			weak = 1.f - left;
			const float through = blade ? std::clamp((0.9f - left) / 0.75f, 0.f, 1.f) : 0.f;
			const bool holds = b.rng() >= through;
			blow = { g_time, holds };
			Dbg("armour: health {:.0f}%, chance to cut through {:.0f}% -> {}", left * 100.f, through * 100.f, holds ? "dent" : "cut");
			return holds;
		}

		// each frame: the blood layers over cut pieces are cut the same, and pieces gone from the world are let go
		void UpdateCutPieces()
		{
			static std::vector<std::pair<const void*, const void*>> last;
			if (g_cutPieces.empty() && last.empty()) return;
			if ((g_frame % 120) == 11)
				for (auto it = g_cutPieces.begin(); it != g_cutPieces.end();) {
					if (!it->second.geom || !it->second.geom->parent) {
						*it->second.alive = false;
						CutDraw::Remove(it->first);
						it = g_cutPieces.erase(it);
					} else ++it;
				}
			std::vector<std::pair<const void*, const void*>> now;
			for (auto& [g, p] : g_cutPieces) {
				if (!p.mesh) continue;
				const Sheet* sh = nullptr;
				if (auto b = g_bodies.find(g); b != g_bodies.end()) sh = b->second->sheet.get();
				else if (auto f = g_frozen.find(g); f != g_frozen.end()) sh = f->second.sheet.get();
				if (!sh) continue;
				if (sh->overlay) now.emplace_back(sh->overlay.get(), g);
				if (sh->wover) now.emplace_back(sh->wover.get(), g);
			}
			if (now != last) { CutDraw::SetCopies(now); last = std::move(now); }
		}
