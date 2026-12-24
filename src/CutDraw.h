#pragma once
// Real Blood - draws opened skin in the game's own draws (docs/VOXEL_GORE_SKYRIM_PLAN.md, milestones 3 and 4).
// A cut or dented body piece keeps its mesh; when the game draws it, its triangles near the wound are left out
// and ours (gore/cutmesh.h, in the piece's own vertex format) are drawn in their place with the game's shaders, bones,
// textures and lights. The walls of the cut follow with the wound shader. Nothing in the game's data is changed.
// Copyright (C) 2026 Real Blood contributors. GPL v3.
#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace RB::CutDraw
{
	// one skin partition of a piece, as the game draws it (one DrawIndexed each)
	struct Part
	{
		const void*                gameIB = nullptr;   // the game's index buffer for it
		std::uint32_t              gameCount = 0;      // and how many indices it draws
		bool                       changed = false;    // false: drawn as the game does
		std::vector<std::uint16_t> keep;               // the triangles left whole
		std::uint32_t              skinFirst = 0, skinCount = 0, wallFirst = 0, wallCount = 0;   // vertices of ours
	};

	// after the renderer is hooked: learn which piece each draw belongs to
	void Install();
	bool Active();
	// a piece's wound (replaces the one before); a_verts: our vertices, a_stride bytes each. From any thread; dropped
	// when a_alive is off (clear it before Remove)
	bool Publish(const void* a_geom, std::vector<Part> a_parts, const std::vector<std::uint8_t>& a_verts, std::uint32_t a_stride, const std::atomic<bool>& a_alive);
	void Remove(const void* a_geom);
	// copies of a piece laid over it (blood layers): cut the same, without walls. first: the copy, second: the piece
	void SetCopies(std::vector<std::pair<const void*, const void*>> a_copies);

	// ---- from the DrawIndexed hook
	using DrawIndexed_t = void (*)(void*, std::uint32_t, std::uint32_t, std::int32_t);
	// draws the piece the game is drawing now, opened if it is cut
	void Issue(void* a_ctx, std::uint32_t a_count, std::uint32_t a_start, std::int32_t a_base, DrawIndexed_t a_orig);
	// has the draw just issued walls to show (only the piece itself, in the lit pass)
	bool WallsDue(std::uint32_t a_count, std::uint32_t a_start);
	void DrawWalls(void* a_ctx, std::uint32_t a_count);
}
