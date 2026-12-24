// Real Blood - opened skin in the game's own draws (see CutDraw.h). Copyright (C) 2026 Real Blood contributors. GPL v3.
#include "CutDraw.h"

#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace RB::CutDraw
{
	namespace
	{
		using Buffer = REX::W32::ID3D11Buffer;
		using Context = REX::W32::ID3D11DeviceContext;

		struct GpuPart : Part { Buffer* keepIB = nullptr; std::uint32_t keepCount = 0; };
		struct Set
		{
			std::vector<GpuPart> parts;
			Buffer*              vb = nullptr;
			std::uint32_t        stride = 0;
			Set() = default;
			Set(const Set&) = delete;
			Set& operator=(const Set&) = delete;
			~Set()
			{
				for (auto& p : parts) if (p.keepIB) p.keepIB->Release();
				if (vb) vb->Release();
			}
		};

		std::shared_mutex                                         g_lock;
		std::unordered_map<const void*, std::shared_ptr<Set>>     g_sets;     // by piece
		std::unordered_map<const void*, const void*>              g_copies;   // copy -> piece
		std::atomic<bool>                                         g_any{ false };
		bool                                                      g_installed = false;

		// what the game is drawing now (render thread)
		std::shared_ptr<Set> g_cur;
		bool                 g_curWalls = false;
		std::uint32_t        g_drawn = 0, g_walled = 0, g_missed = 0;

		// what this costs the render thread (CPU time of the calls only, not the GPU's), logged about every 30 s while
		// something is cut. The per-object check is timed one time in 64: timing it costs more than doing it.
		using Clock = std::chrono::steady_clock;
		struct Cost
		{
			std::uint64_t     checks = 0, timed = 0, draws = 0;
			double            checkUs = 0.0, drawUs = 0.0;
			Clock::time_point since = Clock::now();
		} g_cost;
		double Us(Clock::time_point a) { return std::chrono::duration<double, std::micro>(Clock::now() - a).count(); }
		void Report()
		{
			const double secs = Us(g_cost.since) * 1e-6;
			if (secs < 30.0) return;
			const double check = g_cost.timed ? g_cost.checkUs / double(g_cost.timed) : 0.0;
			spdlog::info("cuts: render thread, last {:.0f} s: {} object checks (about {:.2f} us each, {:.1f} ms in all), {} opened draws ({:.1f} ms in all, CPU only)",
				secs, g_cost.checks, check, check * double(g_cost.checks) * 1e-3, g_cost.draws, g_cost.drawUs * 1e-3);
			g_cost = {};
		}

		void Begin(RE::BSRenderPass* a_pass, bool a_lit)
		{
			g_cur.reset();
			auto* g = a_pass ? a_pass->geometry : nullptr;
			if (!g || !g->GetGeometryRuntimeData().skinInstance) return;
			std::shared_lock l(g_lock);
			auto it = g_sets.find(g);
			g_curWalls = a_lit;
			if (it == g_sets.end()) {
				const auto c = g_copies.find(g);
				if (c == g_copies.end()) return;
				it = g_sets.find(c->second);
				if (it == g_sets.end()) return;
				g_curWalls = false;
			}
			g_cur = it->second;
		}

		template <int Shader>   // 0 the lighting shader, 1 the utility shader (shadows, depth)
		struct GeometryHook
		{
			static void Setup(RE::BSShader* a_this, RE::BSRenderPass* a_pass, std::uint32_t a_flags)
			{
				if (g_any.load(std::memory_order_relaxed)) {
					if ((++g_cost.checks & 63) == 0) {
						const auto t = Clock::now();
						Begin(a_pass, Shader == 0);
						g_cost.checkUs += Us(t);
						++g_cost.timed;
						if ((g_cost.checks & 4095) == 0) Report();
					} else Begin(a_pass, Shader == 0);
				}
				oSetup(a_this, a_pass, a_flags);
			}
			static void Restore(RE::BSShader* a_this, RE::BSRenderPass* a_pass, std::uint32_t a_flags)
			{
				if (g_cur) g_cur.reset();
				oRestore(a_this, a_pass, a_flags);
			}
			static inline REL::Relocation<decltype(Setup)> oSetup;
			static inline REL::Relocation<decltype(Restore)> oRestore;
			static void Install(REL::VariantID a_vtable)
			{
				REL::Relocation<std::uintptr_t> vt{ a_vtable };
				oSetup = vt.write_vfunc(0x6, Setup);
				oRestore = vt.write_vfunc(0x7, Restore);
			}
		};

		const GpuPart* Match(Context* a_ctx, std::uint32_t a_count, std::uint32_t a_start)
		{
			if (!g_cur || a_start != 0) return nullptr;
			const GpuPart* found = nullptr;
			int            same = 0;
			for (auto& p : g_cur->parts)
				if (p.gameCount == a_count) { found = &p; ++same; }
			if (same > 1) {   // two partitions of one size: the index buffer tells them apart
				Buffer*               ib = nullptr;
				REX::W32::DXGI_FORMAT fmt{};
				std::uint32_t         off = 0;
				a_ctx->IAGetIndexBuffer(&ib, &fmt, &off);
				found = nullptr;
				for (auto& p : g_cur->parts)
					if (p.gameCount == a_count && p.gameIB == ib) found = &p;
				if (ib) ib->Release();
			}
			return found;
		}

		void DrawOurs(Context* a_ctx, std::uint32_t a_first, std::uint32_t a_count)
		{
			Buffer*       vb = nullptr;
			std::uint32_t stride = 0, off = 0;
			a_ctx->IAGetVertexBuffers(0, 1, &vb, &stride, &off);
			const std::uint32_t zero = 0;
			a_ctx->IASetVertexBuffers(0, 1, &g_cur->vb, &g_cur->stride, &zero);
			a_ctx->Draw(a_count, a_first);
			a_ctx->IASetVertexBuffers(0, 1, &vb, &stride, &off);
			if (vb) vb->Release();
		}

		Buffer* MakeBuffer(const void* a_data, std::size_t a_bytes, std::uint32_t a_bind)
		{
			auto* dev = RE::BSGraphics::Renderer::GetDevice();
			if (!dev || !a_bytes) return nullptr;
			REX::W32::D3D11_BUFFER_DESC bd{};
			bd.byteWidth = std::uint32_t(a_bytes);
			bd.usage = REX::W32::D3D11_USAGE_IMMUTABLE;
			bd.bindFlags = a_bind;
			REX::W32::D3D11_SUBRESOURCE_DATA sd{};
			sd.sysMem = a_data;
			Buffer* b = nullptr;
			return dev->CreateBuffer(&bd, &sd, &b) >= 0 ? b : nullptr;
		}
	}

	void Install()
	{
		if (g_installed) return;
		GeometryHook<0>::Install(RE::VTABLE_BSLightingShader[0]);
		GeometryHook<1>::Install(RE::VTABLE_BSUtilityShader[0]);
		g_installed = true;
		spdlog::info("cuts: opened skin is drawn in the game's own draws");
	}

	bool Active() { return g_installed; }

	bool Publish(const void* a_geom, std::vector<Part> a_parts, const std::vector<std::uint8_t>& a_verts, std::uint32_t a_stride, const std::atomic<bool>& a_alive)
	{
		auto set = std::make_shared<Set>();
		set->stride = a_stride;
		if (!a_verts.empty()) {
			set->vb = MakeBuffer(a_verts.data(), a_verts.size(), REX::W32::D3D11_BIND_VERTEX_BUFFER);
			if (!set->vb) return false;
		}
		for (auto& p : a_parts) {
			auto& g = set->parts.emplace_back();
			static_cast<Part&>(g) = std::move(p);
			if (!g.changed || g.keep.empty()) continue;
			g.keepCount = std::uint32_t(g.keep.size());
			g.keepIB = MakeBuffer(g.keep.data(), g.keep.size() * 2, REX::W32::D3D11_BIND_INDEX_BUFFER);
			if (!g.keepIB) return false;
			std::vector<std::uint16_t>().swap(g.keep);
		}
		std::unique_lock l(g_lock);
		if (!a_alive) return false;
		g_sets[a_geom] = std::move(set);
		g_any = true;
		return true;
	}

	void Remove(const void* a_geom)
	{
		std::unique_lock l(g_lock);
		g_sets.erase(a_geom);
		g_any = !g_sets.empty();
	}

	void SetCopies(std::vector<std::pair<const void*, const void*>> a_copies)
	{
		std::unique_lock l(g_lock);
		g_copies.clear();
		g_copies.insert(a_copies.begin(), a_copies.end());
	}

	void Issue(void* a_ctx, std::uint32_t a_count, std::uint32_t a_start, std::int32_t a_base, DrawIndexed_t a_orig)
	{
		auto*          ctx = static_cast<Context*>(a_ctx);
		const GpuPart* p = g_cur ? Match(ctx, a_count, a_start) : nullptr;
		if (g_cur && !p && ++g_missed <= 12) {
			std::string have;
			for (auto& q : g_cur->parts) have += fmt::format(" {}", q.gameCount);
			spdlog::warn("cuts: a draw of {} indices from {} fits none of the piece's partitions ({} ) - drawn uncut", a_count, a_start, have);
		}
		if (!p || !p->changed) { a_orig(a_ctx, a_count, a_start, a_base); return; }
		const auto t0 = Clock::now();
		if (p->keepIB) {
			Buffer*               ib = nullptr;
			REX::W32::DXGI_FORMAT fmt{};
			std::uint32_t         off = 0;
			ctx->IAGetIndexBuffer(&ib, &fmt, &off);
			ctx->IASetIndexBuffer(p->keepIB, REX::W32::DXGI_FORMAT_R16_UINT, 0);
			a_orig(a_ctx, p->keepCount, 0, a_base);
			ctx->IASetIndexBuffer(ib, fmt, off);
			if (ib) ib->Release();
		}
		if (p->skinCount) DrawOurs(ctx, p->skinFirst, p->skinCount);
		g_cost.drawUs += Us(t0);
		++g_cost.draws;
		if (++g_drawn == 1) spdlog::info("cuts: first draw of opened skin ({} of {} indices kept, {} vertices of ours)", p->keepCount, a_count, p->skinCount);
	}

	bool WallsDue(std::uint32_t a_count, std::uint32_t a_start)
	{
		if (!g_cur || !g_curWalls || a_start != 0) return false;
		for (auto& p : g_cur->parts)
			if (p.gameCount == a_count && p.wallCount) return true;
		return false;
	}

	void DrawWalls(void* a_ctx, std::uint32_t a_count)
	{
		auto* ctx = static_cast<Context*>(a_ctx);
		if (const auto* p = Match(ctx, a_count, 0); p && p->wallCount) {
			const auto t0 = Clock::now();
			DrawOurs(ctx, p->wallFirst, p->wallCount);
			g_cost.drawUs += Us(t0);
			if (++g_walled == 1) spdlog::info("cuts: first draw of a cut's walls ({} vertices)", p->wallCount);
		}
	}
}
