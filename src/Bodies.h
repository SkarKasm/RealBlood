#pragma once
#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>
#include <unordered_set>
#include "RealBloodAPI.h"

namespace RB::Bodies
{
	bool IsSkinGeometry(RE::BSGeometry* a_geo);  // defined in main.cpp
	int  FeatureOf(RE::BSGeometry* a_geo);       // defined in main.cpp
	void Install(const std::unordered_set<const RE::BGSTextureSet*>* a_ours);
	void SetRunTextureSet(const RE::BGSTextureSet* a_ts);
	void AddBruiseTextureSet(const RE::BGSTextureSet* a_ts);
	// a_kind: 0 red, 1 insect, 2 Dwarven oil, 3 draugr's rotten blood
	void SetWorldTextureSets(int a_kind, const RE::BGSTextureSet* const (&a_stains)[3], const RE::BGSTextureSet* a_pool, const RE::BGSTextureSet* a_wall);
	void SetCutTextureSet(const RE::BGSTextureSet* a_ts);
	bool CheckData(bool a_espLoaded);   // at data load: false when Real Blood.esp or its textures are missing (blood layers off)
	void InstallHitSources();   // after all plugins loaded: Precision blade contacts + hit events
	// healed scars (RealBloodAPI.h)
	std::uint32_t TakenWounds(std::uint32_t a_actor, RealBloodAPI::Scar* a_out, std::uint32_t a_max);
	void          SetScars(std::uint32_t a_actor, const RealBloodAPI::Scar* a_scars, std::uint32_t a_count);
	void          ClearScars();
	void          InstallScars();   // at plugin load: lasting scars in the SKSE co-save
	void Update(float a_dt);
}
