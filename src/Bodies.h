#pragma once
#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>
#include <unordered_set>

namespace RB::Bodies
{
	bool IsSkinGeometry(RE::BSGeometry* a_geo);  // defined in main.cpp
	int  FeatureOf(RE::BSGeometry* a_geo);       // defined in main.cpp
	void Install(const std::unordered_set<const RE::BGSTextureSet*>* a_ours);
	void SetRunTextureSet(const RE::BGSTextureSet* a_ts);
	void AddBruiseTextureSet(const RE::BGSTextureSet* a_ts);
	void SetPoolTextureSet(const RE::BGSTextureSet* a_ts);
	void SetCutTextureSet(const RE::BGSTextureSet* a_ts);
	void SetSplatTextureSet(int a_i, const RE::BGSTextureSet* a_ts);
	void InstallHitSources();   // after all plugins loaded: Precision blade contacts + hit events
	void Update(float a_dt);
}
