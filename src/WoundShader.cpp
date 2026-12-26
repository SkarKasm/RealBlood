// Real Blood - wound depth shader (see WoundShader.h).
//
// How it plugs into the game's renderer (the same way Community Shaders / ENB-style tools do):
//  1. SkyrimSE.exe's import of D3D11CreateDeviceAndSwapChain is patched, so we see the device and the
//     immediate context the moment they exist.
//  2. On the device: CreateVertexShader / CreatePixelShader are wrapped to read each shader's signature
//     (which output register carries the UV and the camera-relative world position, how many render
//     targets a pixel shader writes). Nothing else is changed.
//  3. On the context: PSSetShaderResources / PSSetShader / VSSetShader / PSSetConstantBuffers only record
//     what is bound. DrawIndexed checks one flag: is a wound texture bound in slot 0? Only then the draw
//     is done with our pixel shader (built once per vertex-shader layout), and the game's state is put
//     back right after.
#include "WoundShader.h"
#include "CutDraw.h"

#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>

#include <cctype>
#include <cstring>
#include <vector>

#include <array>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace RB::WoundShader
{
	namespace
	{
		using HR = long;
		void** VT(void* a_obj) { return *reinterpret_cast<void***>(a_obj); }

		// ---------------- shader signature reading (DXBC OSGN / OSG5) ----------------
		struct Sig
		{
			struct E { std::string name; std::uint32_t index, reg, mask; };
			std::vector<E> e;
		};
		bool ReadSig(const void* a_code, std::size_t a_len, const char* a_tag, const char* a_tag5, Sig& out)
		{
			const auto* b = static_cast<const std::uint8_t*>(a_code);
			if (!b || a_len < 32 || std::memcmp(b, "DXBC", 4) != 0) return false;
			const auto n = *reinterpret_cast<const std::uint32_t*>(b + 28);
			for (std::uint32_t k = 0; k < n && 32 + 4 * k + 4 <= a_len; ++k) {
				const auto o = *reinterpret_cast<const std::uint32_t*>(b + 32 + 4 * k);
				if (o + 8 > a_len) continue;
				const bool v5 = std::memcmp(b + o, a_tag5, 4) == 0;
				if (!v5 && std::memcmp(b + o, a_tag, 4) != 0) continue;
				const auto sz = *reinterpret_cast<const std::uint32_t*>(b + o + 4);
				const std::uint8_t* c = b + o + 8;
				if (o + 8 + sz > a_len || sz < 8) return false;
				const auto cnt = *reinterpret_cast<const std::uint32_t*>(c);
				const std::uint32_t stride = v5 ? 28 : 24;
				for (std::uint32_t e = 0; e < cnt; ++e) {
					const std::uint8_t* p = c + 8 + stride * e + (v5 ? 4 : 0);
					if (p + 22 > c + sz) return false;
					const auto nameOff = *reinterpret_cast<const std::uint32_t*>(p);
					Sig::E el;
					el.index = *reinterpret_cast<const std::uint32_t*>(p + 4);
					el.reg = *reinterpret_cast<const std::uint32_t*>(p + 16);
					el.mask = p[20];
					if (nameOff < sz)
						for (const std::uint8_t* q = c + nameOff; q < c + sz && *q; ++q) el.name += char(std::toupper(*q));
					out.e.push_back(std::move(el));
				}
				return true;
			}
			return false;
		}

		struct VSInfo { int uvReg = -1, posReg = -1; };
		std::shared_mutex                              g_infoLock;
		std::unordered_map<const void*, VSInfo>        g_vs;
		std::unordered_map<const void*, std::uint32_t> g_psTargets;   // bitmask of SV_Target indices
		std::unordered_map<const void*, std::string>   g_vsSig;       // every vertex shader's outputs (diagnosis)
		std::unordered_set<const void*>                g_vsReported;
		std::atomic<std::uint32_t>                     g_nBound{ 0 }, g_nSwapped{ 0 }, g_nUnknownVS{ 0 }, g_nNoTargets{ 0 }, g_nNoPS{ 0 };

		// ---------------- state ----------------
		std::array<std::atomic<void*>, 48> g_wound{};
		std::atomic<bool>                  g_enabled{ true };
		std::atomic<float>                 g_maxDepth{ 7.0f };
		std::atomic<float>                 g_camX{ 0.f }, g_camY{ 0.f }, g_camZ{ 0.f };   // eye, in the space the shaders' world positions use
		bool                               g_woundBound = false;   // render thread only
		void*                              g_curPS = nullptr;
		void*                              g_curVS = nullptr;
		void*                              g_curCB13 = nullptr;
		void*                              g_device = nullptr;
		void*                              g_cb = nullptr;
		float                              g_cbDepth = -1.f;
		bool                               g_failed = false;
		std::unordered_map<std::uint64_t, void*> g_ourPS;   // layout key -> compiled pixel shader (or null = failed)

		using CreateShader_t = HR (*)(void*, const void*, std::size_t, void*, void**);
		using SetSRV_t = void (*)(void*, std::uint32_t, std::uint32_t, void* const*);
		using SetShader_t = void (*)(void*, void*, void* const*, std::uint32_t);
		using SetCB_t = void (*)(void*, std::uint32_t, std::uint32_t, void* const*);
		using DrawIndexed_t = void (*)(void*, std::uint32_t, std::uint32_t, std::int32_t);
		using UpdateSub_t = void (*)(void*, void*, std::uint32_t, const void*, const void*, std::uint32_t, std::uint32_t);
		using CreateBuffer_t = HR (*)(void*, const void*, const void*, void**);
		using Compile_t = HR (*)(const void*, std::size_t, const char*, const void*, void*, const char*, const char*, std::uint32_t, std::uint32_t, void**, void**);

		CreateShader_t oCreateVS = nullptr, oCreatePS = nullptr;
		SetSRV_t       oPSSetSRV = nullptr;
		SetShader_t    oPSSetShader = nullptr, oVSSetShader = nullptr;
		SetCB_t        oPSSetCB = nullptr;
		DrawIndexed_t  oDrawIndexed = nullptr;
		Compile_t      pCompile = nullptr;

		void Patch(void** a_vt, int a_idx, void* a_fn, void** a_orig)
		{
			std::uint32_t old = 0;
			REX::W32::VirtualProtect(&a_vt[a_idx], sizeof(void*), 0x40 /*PAGE_EXECUTE_READWRITE*/, &old);
			*a_orig = a_vt[a_idx];
			a_vt[a_idx] = a_fn;
			REX::W32::VirtualProtect(&a_vt[a_idx], sizeof(void*), old, &old);
		}

		// ---------------- device hooks ----------------
		HR hkCreateVS(void* a_dev, const void* a_code, std::size_t a_len, void* a_link, void** a_out)
		{
			const HR hr = oCreateVS(a_dev, a_code, a_len, a_link, a_out);
			if (hr >= 0 && a_out && *a_out) {
				Sig sig;
				if (ReadSig(a_code, a_len, "OSGN", "OSG5", sig)) {
					VSInfo vi;
					{
						std::string st;
						for (auto& e : sig.e) st += fmt::format(" {}{}@v{}", e.name, e.index, e.reg);
						std::unique_lock l(g_infoLock);
						g_vsSig[*a_out] = st;
					}
					for (auto& e : sig.e) {
						if (e.name == "TEXCOORD" && e.index == 0) vi.uvReg = int(e.reg);
						if (e.name == "POSITION" && e.index == 1) vi.posReg = int(e.reg);
					}
					if (vi.uvReg > 0) {   // (the position is missing from some: they can still show a cut's walls)
						std::unique_lock l(g_infoLock);
						g_vs[*a_out] = vi;
					}
				}
			}
			return hr;
		}
		HR hkCreatePS(void* a_dev, const void* a_code, std::size_t a_len, void* a_link, void** a_out)
		{
			const HR hr = oCreatePS(a_dev, a_code, a_len, a_link, a_out);
			if (hr >= 0 && a_out && *a_out) {
				Sig sig;
				if (ReadSig(a_code, a_len, "OSGN", "OSG5", sig)) {
					std::uint32_t m = 0;
					for (auto& e : sig.e)
						if (e.name == "SV_TARGET" && e.index < 8) m |= 1u << e.index;
					std::unique_lock l(g_infoLock);
					g_psTargets[*a_out] = m;
				}
			}
			return hr;
		}

		// ---------------- our pixel shader ----------------
		std::string BuildSource(const VSInfo& vi, std::uint32_t targets, bool walls)
		{
			std::string src;
			src += "Texture2D<float4> tWound : register(t0);\nSamplerState sWound : register(s0);\n";
			src += "cbuffer PerGeometry : register(b2) { float4 DirLightDirection : packoffset(c0); float4 DirLightColor : packoffset(c1); };\n";
			src += "cbuffer RealBlood : register(b13) { float4 gP0; };\n";
			src += "struct PSIn {\n float4 pos : SV_POSITION;\n";
			const int top = std::max(vi.uvReg, vi.posReg);
			for (int r = 1; r <= top; ++r) {
				if (r == vi.uvReg) src += " float4 uv : TEXCOORD0;\n";
				else if (r == vi.posReg) src += " float4 wp : POSITION1;\n";
				else src += " float4 pad" + std::to_string(r) + " : RBPAD" + std::to_string(r) + ";\n";
			}
			src += "};\nstruct PSOut {\n";
			for (int t = 0; t < 8; ++t)
				if (targets & (1u << t)) src += " float4 o" + std::to_string(t) + " : SV_Target" + std::to_string(t) + ";\n";
			src += "};\n";
			if (walls) {
				// the walls of an open cut (CutDraw.h). uv.x = depth under the skin (game units, + 16 per kind of blood),
				// uv.y = distance along the cut
				src += vi.posReg > 0 ? "#define HAS_POS 1\n" : "";
				src += R"(
PSOut main(PSIn i)
{
	PSOut o = (PSOut)0;
	float kind = floor((i.uv.x + 1.0) / 16.0);
	float du = max(i.uv.x - kind * 16.0, 0.0);
	float s = i.uv.y;
	// raw dark red at the lip, near-black crimson a few millimetres in
	float3 c = lerp(float3(0.120, 0.010, 0.010), float3(0.070, 0.005, 0.007), smoothstep(0.04, 0.30, du));
	c = lerp(c, float3(0.030, 0.002, 0.004), smoothstep(0.30, 1.10, du));
	// torn, not sawn: slow uneven darkening along the cut and a little with depth
	c *= 0.88 + 0.12 * sin(s * 4.1 + 1.7 * sin(s * 1.3 + du * 2.0) + du * 5.0);
	if (kind > 1.5) c = c.r * float3(0.42, 0.36, 0.55);
	else if (kind > 0.5) c = c.r * float3(0.72, 1.05, 0.13);
	float light = 0.8;
#ifdef HAS_POS
	float3 P = i.wp.xyz - gP0.yzw;
	float3 N = cross(ddx(P), ddy(P));
	N = dot(N, N) > 1e-16 ? normalize(N) : float3(0, 0, 1);
	if (dot(N, P) > 0) N = -N;
	float3 L = DirLightDirection.xyz;
	if (dot(L, L) > 0.25 && dot(L, L) < 4.0) {
		float lc = saturate(max(DirLightColor.r, max(DirLightColor.g, DirLightColor.b)));
		light = 0.6 + 0.5 * saturate(dot(N, normalize(L))) * lc;
	}
#endif
	o.o0 = float4(c * light, 1.0);
)";
				if (targets & 4u) src += "	o.o2 = float4(0.5, 0.5, 0.0, 1.0);\n";   // (the normal target: facing the eye, not wet)
				src += "	return o;\n}\n";
				return src;
			}
			src += R"(
PSOut main(PSIn i)
{
	PSOut o = (PSOut)0;
	float2 uv = i.uv.xy;
	float3 P = i.wp.xyz - gP0.yzw;   // relative to the eye
	float a0 = tWound.Sample(sWound, uv).a;
	clip(a0 - 0.02);
	// surface frame from screen-space derivatives: normal, and the gradients of u and v on the surface
	float3 dp1 = ddx(P), dp2 = ddy(P);
	float2 du1 = ddx(uv), du2 = ddy(uv);
	float3 N = normalize(cross(dp1, dp2));
	float3 V = -normalize(P);
	if (dot(N, V) < 0) N = -N;
	float3 p2 = cross(dp2, N), p1 = cross(N, dp1);
	float det = dot(dp1, p2);
	det = abs(det) < 1e-12 ? 1e-12 : det;
	float3 gu = (p2 * du1.x + p1 * du2.x) / det;
	float3 gv = (p2 * du1.y + p1 * du2.y) / det;
	// the view ray going down into the wound: sideways travel per unit of depth, in uv
	float c = max(dot(V, N), 0.12);
	float3 w = (-V + N * c) / c;
	float2 duvd = float2(dot(gu, w), dot(gv, w));
	float D = gP0.x;
	// march the ray down into the wound in steps of at most half a texel sideways (cuts are only a few
	// texels wide, so coarse steps jump straight out of them), then interpolate between the last two
	// samples so the depth where the eye meets the wall changes smoothly as the head moves
	uint tw, th;
	tWound.GetDimensions(tw, th);
	float pxPerUnit = length(duvd * float2(tw, th));
	float dt = min(D / 24.0, 0.5 / max(pxPerUnit, 1e-4));
	float hit = 1.0;
	bool wall = false;
	float prevGap = a0 * D;
	float tEnd = 0.0;
	[loop] for (int k = 1; k <= 160; ++k) {
		float t = dt * k;
		if (t > D) break;
		tEnd = t;
		float a = tWound.SampleLevel(sWound, uv + duvd * t, 0).a;
		float gap = a * D - t;
		if (gap < 0.0) {
			wall = true;
			hit = (t - dt + dt * saturate(prevGap / max(prevGap - gap, 1e-5))) / D;
			break;
		}
		prevGap = gap;
	}
	// the ray ran along the cut without meeting a wall within the steps: it is that deep there, not black
	// (treating it as "nothing" drew dark beads all along the cut)
	if (!wall) { wall = true; hit = max(tEnd, dt) / D; }
	// light: the scene's directional light where the game provides it
	float3 L = DirLightDirection.xyz;
	float lc = saturate(max(DirLightColor.r, max(DirLightColor.g, DirLightColor.b)));
	if (!(dot(L, L) > 0.25 && dot(L, L) < 4.0)) { L = float3(0, 0, 1); lc = 0.5; }
	L = normalize(L);
	float3 lat = w - N * dot(w, N);
	float3 nW = (wall && dot(lat, lat) > 1e-6) ? normalize(-lat) : N;
	float diff = saturate(dot(nW, L)) * lc;
	float f = wall ? hit : 1.0;
	// the walls change with depth like a real wound: torn edge, a thin pale layer under it, then muscle,
	// all wet with blood; darker the deeper you look (light can't reach the bottom), and black past the walls
	float du = f * D;                                   // game units below the surface where the eye meets the wall
	// (TTWVR-style: distinct bands, so as the head moves the eye sees a different band and reads depth)
	// (dark like the painted slash around it: the lip is near-black crimson, the pale layer only a hint)
	float3 edge = float3(0.115, 0.009, 0.008);
	float3 fat = float3(0.22, 0.07, 0.04);
	float3 muscle = float3(0.27, 0.022, 0.02);
	float3 wc = lerp(edge, fat, smoothstep(0.12, 0.25, du));
	wc = lerp(wc, muscle, smoothstep(0.42, 0.6, du));
	// deeper in: a darker wine red, then a deep crimson at the bottom (red, not black, so it stays visible)
	float3 deep = float3(0.29, 0.024, 0.044);
	float3 bottom = float3(0.17, 0.009, 0.028);
	wc = lerp(wc, deep, smoothstep(1.0, 2.2, du));
	wc = lerp(wc, bottom, smoothstep(2.5, 5.0, du));
	// other blood: insects green, Dwarven machines black oil (the layer's own colour says which)
	float3 tint = tWound.SampleLevel(sWound, uv, 0).rgb;
	if (tint.g > tint.r * 1.15) wc = wc.r * float3(0.72, 1.05, 0.13);
	else if (tint.b > tint.r * 1.15) wc = wc.r * float3(0.42, 0.36, 0.55);
	// a fine wet streaking down the walls so they don't read as one smooth colour
	// (smooth with depth only: per-texel speckle broke the thin slit up into dots)
	wc *= 0.9 + 0.1 * sin(du * 23.0);
	// light reaching into a slit falls off fast with depth, whatever the wound's full depth is
	float ao = lerp(1.0, 0.55, saturate(du / 3.0));
	float3 col = wc * (0.6 + 0.45 * diff) * ao;
	o.o0 = float4(col, smoothstep(0.0, 0.45, a0));   // fades into the painted slash, no drawn outline
	return o;
}
)";
			return src;
		}

		void* GetOurPS(const VSInfo& vi, std::uint32_t targets, bool walls = false)
		{
			if (!(targets & 1u)) targets |= 1u;
			const std::uint64_t key = (std::uint64_t(walls) << 63) | (std::uint64_t(vi.uvReg) << 40) | (std::uint64_t(vi.posReg & 0xFF) << 32) | targets;
			if (auto it = g_ourPS.find(key); it != g_ourPS.end()) return it->second;
			void* ps = nullptr;
			if (pCompile && g_device) {
				const std::string src = BuildSource(vi, targets, walls);
				void* blob = nullptr;
				void* err = nullptr;
				const HR hr = pCompile(src.data(), src.size(), "RealBloodWound", nullptr, nullptr, "main", "ps_5_0", 1u << 15 /*OPTIMIZATION_LEVEL3*/, 0, &blob, &err);
				if (hr >= 0 && blob) {
					using Ptr_t = void* (*)(void*);
					using Size_t = std::size_t (*)(void*);
					auto* code = reinterpret_cast<Ptr_t>(VT(blob)[3])(blob);
					const auto len = reinterpret_cast<Size_t>(VT(blob)[4])(blob);
					oCreatePS(g_device, code, len, nullptr, &ps);
					spdlog::info("wound shader: built{} for uv v{} / position v{} / targets {:02X} -> {}", walls ? " (cut walls)" : "", vi.uvReg, vi.posReg, targets, ps ? "ok" : "create failed");
				} else {
					std::string msg;
					if (err) {
						using Ptr_t = void* (*)(void*);
						using Size_t = std::size_t (*)(void*);
						msg.assign(static_cast<const char*>(reinterpret_cast<Ptr_t>(VT(err)[3])(err)), reinterpret_cast<Size_t>(VT(err)[4])(err));
					}
					spdlog::warn("wound shader: compile failed: {}", msg);
				}
				using Rel_t = std::uint32_t (*)(void*);
				if (blob) reinterpret_cast<Rel_t>(VT(blob)[2])(blob);
				if (err) reinterpret_cast<Rel_t>(VT(err)[2])(err);
			}
			g_ourPS[key] = ps;
			return ps;
		}

		void EnsureCB(void* a_ctx)
		{
			if (!g_cb && g_device) {
				struct BufDesc { std::uint32_t width, usage, bind, cpu, misc, stride; } bd{ 16, 0, 4 /*CONSTANT*/, 0, 0, 0 };
				float init[4] = { g_maxDepth.load(), 0, 0, 0 };
				struct SubData { const void* mem; std::uint32_t pitch, slice; } sd{ init, 0, 0 };
				reinterpret_cast<CreateBuffer_t>(VT(g_device)[3])(g_device, &bd, &sd, &g_cb);
				g_cbDepth = init[0];
			}
			const float d = g_maxDepth.load();
			if (g_cb) {
				float v[4] = { d, g_camX.load(), g_camY.load(), g_camZ.load() };
				reinterpret_cast<UpdateSub_t>(VT(a_ctx)[48])(a_ctx, g_cb, 0, nullptr, v, 0, 0);
				g_cbDepth = d;
			}
		}

		// The game's pixel shader and constant buffer 13, read back from the context itself and held while ours stand in.
		// Before 0.9.33 the restore used the pointers last seen bound. Binding ours first let D3D drop its hold on the
		// game's buffer; when that was its last hold the buffer was freed, and the restore then bound freed memory,
		// which a later draw (any shader's) could read and crash on inside d3d11.dll.
		struct SavedPS { void* ps = nullptr; void* cb = nullptr; };
		using PSGetShader_t = void (*)(void*, void**, void**, std::uint32_t*);
		using PSGetCB_t = void (*)(void*, std::uint32_t, std::uint32_t, void**);
		SavedPS SavePS(void* a_ctx)
		{
			SavedPS sv;
			std::uint32_t nci = 0;
			reinterpret_cast<PSGetShader_t>(VT(a_ctx)[74])(a_ctx, &sv.ps, nullptr, &nci);
			reinterpret_cast<PSGetCB_t>(VT(a_ctx)[77])(a_ctx, 13, 1, &sv.cb);
			return sv;
		}
		void RestorePS(void* a_ctx, SavedPS& a_sv)
		{
			oPSSetShader(a_ctx, a_sv.ps, nullptr, 0);
			oPSSetCB(a_ctx, 13, 1, &a_sv.cb);
			using Release_t = std::uint32_t (*)(void*);
			if (a_sv.ps) reinterpret_cast<Release_t>(VT(a_sv.ps)[2])(a_sv.ps);
			if (a_sv.cb) reinterpret_cast<Release_t>(VT(a_sv.cb)[2])(a_sv.cb);
			a_sv = {};
		}

		// the inside of a cut that is open for real (CutDraw.h): drawn like the piece itself, with our colours
		void DrawCutWalls(void* a_ctx, std::uint32_t a_count)
		{
			if (!g_curPS || !g_curVS || g_failed) return;
			VSInfo vi;
			std::uint32_t targets = 1;
			{
				std::shared_lock l(g_infoLock);
				if (auto it = g_vs.find(g_curVS); it != g_vs.end()) vi = it->second;
				if (auto it = g_psTargets.find(g_curPS); it != g_psTargets.end()) targets = it->second;
			}
			void* ps = vi.uvReg > 0 && (targets & 1u) ? GetOurPS(vi, targets, true) : nullptr;
			if (!ps) {
				static int said = 0;
				if (said < 5) { ++said; spdlog::warn("cuts: no wall shader for this draw (uv v{}, targets {:02X}) - the cut looks empty", vi.uvReg, targets); }
				return;
			}
			EnsureCB(a_ctx);
			SavedPS sv = SavePS(a_ctx);
			oPSSetShader(a_ctx, ps, nullptr, 0);
			if (g_cb) oPSSetCB(a_ctx, 13, 1, &g_cb);
			CutDraw::DrawWalls(a_ctx, a_count);
			RestorePS(a_ctx, sv);
		}

		// ---------------- context hooks ----------------
		void hkPSSetSRV(void* a_ctx, std::uint32_t a_start, std::uint32_t a_num, void* const* a_srv)
		{
			if (a_start == 0 && a_num > 0) {
				void* s = a_srv ? a_srv[0] : nullptr;
				bool w = false;
				if (s)
					for (auto& slot : g_wound)
						if (slot.load(std::memory_order_relaxed) == s) { w = true; break; }
				g_woundBound = w;
			}
			oPSSetSRV(a_ctx, a_start, a_num, a_srv);
		}
		void hkPSSetShader(void* a_ctx, void* a_ps, void* const* a_ci, std::uint32_t a_n)
		{
			g_curPS = a_ps;
			oPSSetShader(a_ctx, a_ps, a_ci, a_n);
		}
		void hkVSSetShader(void* a_ctx, void* a_vs, void* const* a_ci, std::uint32_t a_n)
		{
			g_curVS = a_vs;
			oVSSetShader(a_ctx, a_vs, a_ci, a_n);
		}
		void hkPSSetCB(void* a_ctx, std::uint32_t a_start, std::uint32_t a_num, void* const* a_cb)
		{
			if (a_start <= 13 && 13 < a_start + a_num) g_curCB13 = a_cb ? a_cb[13 - a_start] : nullptr;
			oPSSetCB(a_ctx, a_start, a_num, a_cb);
		}
		void hkDrawIndexed(void* a_ctx, std::uint32_t a_count, std::uint32_t a_start, std::int32_t a_base)
		{
			if (g_woundBound && g_enabled.load(std::memory_order_relaxed) && g_curPS && g_curVS && !g_failed) {
				VSInfo vi;
				std::uint32_t targets = 1;
				bool known = false;
				std::string sigText;
				{
					std::shared_lock l(g_infoLock);
					if (auto it = g_vs.find(g_curVS); it != g_vs.end()) { vi = it->second; known = vi.posReg > 0; }
					if (auto it = g_psTargets.find(g_curPS); it != g_psTargets.end()) targets = it->second;
					if (!g_vsReported.contains(g_curVS))
						if (auto it = g_vsSig.find(g_curVS); it != g_vsSig.end()) sigText = it->second;
				}
				++g_nBound;
				if (!sigText.empty() || (!known && !g_vsReported.contains(g_curVS))) {
					{
						std::unique_lock l(g_infoLock);
						g_vsReported.insert(g_curVS);
					}
					spdlog::info("wound shader: wound layer drawn with vertex shader {} ({}) outputs:{}", (void*)g_curVS, known ? "usable" : "NOT usable - no world position / uv", sigText.empty() ? " (unknown)" : sigText);
				}
				if (!known) ++g_nUnknownVS;
				else if (!targets) ++g_nNoTargets;
				if (const auto nb = g_nBound.load(); nb == 50 || nb == 500 || nb % 5000 == 0)
					spdlog::info("wound shader: {} wound-layer draws - {} drawn with depth, {} skipped (vertex shader without world position {}, no targets {}, no shader {})",
						nb, g_nSwapped.load(), nb - g_nSwapped.load(), g_nUnknownVS.load(), g_nNoTargets.load(), g_nNoPS.load());
				if (known && targets) {
					void* ps = GetOurPS(vi, targets);
					if (!ps) ++g_nNoPS;
					if (ps) {
						++g_nSwapped;
						EnsureCB(a_ctx);
						SavedPS sv = SavePS(a_ctx);
						oPSSetShader(a_ctx, ps, nullptr, 0);
						if (g_cb) oPSSetCB(a_ctx, 13, 1, &g_cb);
						CutDraw::Issue(a_ctx, a_count, a_start, a_base, oDrawIndexed);
						RestorePS(a_ctx, sv);
						return;
					}
				}
			}
			CutDraw::Issue(a_ctx, a_count, a_start, a_base, oDrawIndexed);
			if (!g_woundBound && CutDraw::WallsDue(a_count, a_start)) DrawCutWalls(a_ctx, a_count);
		}

		void HookDeviceAndContext(void* a_dev, void* a_ctx)
		{
			static bool done = false;
			if (done || !a_dev || !a_ctx) return;
			done = true;
			g_device = a_dev;
			void** dv = VT(a_dev);
			Patch(dv, 12, reinterpret_cast<void*>(&hkCreateVS), reinterpret_cast<void**>(&oCreateVS));
			Patch(dv, 15, reinterpret_cast<void*>(&hkCreatePS), reinterpret_cast<void**>(&oCreatePS));
			void** cv = VT(a_ctx);
			Patch(cv, 8, reinterpret_cast<void*>(&hkPSSetSRV), reinterpret_cast<void**>(&oPSSetSRV));
			Patch(cv, 9, reinterpret_cast<void*>(&hkPSSetShader), reinterpret_cast<void**>(&oPSSetShader));
			Patch(cv, 11, reinterpret_cast<void*>(&hkVSSetShader), reinterpret_cast<void**>(&oVSSetShader));
			Patch(cv, 12, reinterpret_cast<void*>(&hkDrawIndexed), reinterpret_cast<void**>(&oDrawIndexed));
			Patch(cv, 16, reinterpret_cast<void*>(&hkPSSetCB), reinterpret_cast<void**>(&oPSSetCB));
			if (auto* dll = REX::W32::LoadLibraryA("d3dcompiler_47.dll"))
				pCompile = reinterpret_cast<Compile_t>(REX::W32::GetProcAddress(dll, "D3DCompile"));
			spdlog::info("wound shader: renderer hooked (compiler {})", pCompile ? "found" : "MISSING - wounds stay flat");
			if (!pCompile) g_failed = true;
		}

		using CreateDev_t = HR (*)(void*, int, void*, std::uint32_t, const void*, std::uint32_t, std::uint32_t, const void*, void**, void**, void*, void**);
		CreateDev_t oCreateDev = nullptr;
		HR hkCreateDev(void* a_adapter, int a_type, void* a_sw, std::uint32_t a_flags, const void* a_levels, std::uint32_t a_nLevels,
			std::uint32_t a_sdk, const void* a_desc, void** a_swap, void** a_dev, void* a_level, void** a_ctx)
		{
			const HR hr = oCreateDev(a_adapter, a_type, a_sw, a_flags, a_levels, a_nLevels, a_sdk, a_desc, a_swap, a_dev, a_level, a_ctx);
			if (hr >= 0 && a_dev && *a_dev && a_ctx && *a_ctx)
				HookDeviceAndContext(*a_dev, *a_ctx);
			return hr;
		}
	}

	void InstallEarly()
	{
		const auto orig = SKSE::PatchIAT(&hkCreateDev, "d3d11.dll", "D3D11CreateDeviceAndSwapChain");
		oCreateDev = reinterpret_cast<CreateDev_t>(orig);
		spdlog::info("wound shader: {}", oCreateDev ? "waiting for the renderer" : "could not hook device creation - wounds stay flat");
	}

	void SetWoundTexture(int a_slot, void* a_srv)
	{
		if (a_slot >= 0 && a_slot < int(g_wound.size())) g_wound[a_slot].store(a_srv);
	}

	void SetEye(float a_x, float a_y, float a_z)
	{
		g_camX.store(a_x); g_camY.store(a_y); g_camZ.store(a_z);
	}

	void SetParams(float a_maxDepth, bool a_enabled)
	{
		g_maxDepth.store(a_maxDepth);
		g_enabled.store(a_enabled);
	}

	bool Active() { return oDrawIndexed && pCompile && !g_failed; }

	void LateHook(void* a_device, void* a_context)
	{
		if (oDrawIndexed) return;
		HookDeviceAndContext(a_device, a_context);
		spdlog::info("wound shader: hooked late - only shaders the game creates from now on can be used");
	}
}
