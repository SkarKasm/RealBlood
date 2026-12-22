#pragma once
// Real Blood - voxel gore (docs/VOXEL_GORE_SKYRIM_PLAN.md), milestone 2: on the first blade hit on a body piece
// its rest-pose mesh is voxelised on a worker thread, and every hit carves the blade's real cut into it.
// Nothing is drawn yet; the worker logs what it built and cut.
// Copyright (C) 2026 Real Blood contributors. GPL v3.
#include "gore/slash.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace RB::Gore
{
	struct BoneInfo { std::string name; gore::V3 joint; int parent; };

	// one person's skin (all their skin pieces) in one rest pose, game units (copied on the main thread, then owned by the worker)
	struct Mesh
	{
		std::vector<gore::V3>      pos, nrm;
		std::vector<std::uint8_t>  bone;   // dominant bone per vertex
		std::vector<std::uint32_t> idx;
		std::vector<BoneInfo>      bones;
		struct Piece { std::string name; std::uint32_t firstVert, numVerts; };
		std::vector<Piece>         pieces;   // the skin pieces it was put together from (body, hands, feet, head...)
		std::string                name;     // the person
	};

	// one hit, rest space, game units
	struct Hit
	{
		gore::V3                    point, normal, dir;
		std::vector<rbgore::Sample> blade;
		bool                        heavy = false, isBlade = true;
		std::string                 victim, piece;
	};

	void Configure(bool a_enabled, float a_cellCm, int a_maxBodies);
	// debug: write the first two people built (with their first hit) to this folder for tools/gore_offline
	void SetDumpDir(const std::string& a_dir);
	bool Enabled();
	// does the worker already have this person's skin (then OnHit needs none)
	bool Known(const void* a_person);
	// main thread: queue a hit; a_mesh only the first time for a person (Known false)
	void OnHit(const void* a_person, std::unique_ptr<Mesh> a_mesh, Hit a_hit);
}
