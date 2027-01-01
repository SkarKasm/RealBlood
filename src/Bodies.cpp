// Real Blood - body blood runs in Skyrim.
// 1. Every skin decal the engine puts on a body goes through AddGeometryDecal (ID 15206, called from
//    the decal visitor ID 15252 at +0x148). We hook that call: a blood decal on a skinned body becomes
//    a wound (TTWVR rules, BodyRuns.cpp), and its creation data is kept as a template.
// 2. Every frame the wounded body is posed on the CPU (NiSkinPartition raw vertices x bone matrices)
//    and its runs step down the skin.
// 3. Runs are drawn with the engine's own skinned decals: each new stretch of run becomes one
//    streak decal (Real Blood.esp RB_BloodRun_TS) made from the template, aimed along the run.
#include "Bodies.h"
#include "BodyRuns.h"
#include "Gore.h"
#include "PrecisionAPI.h"
#include "WoundShader.h"
#include "CutDraw.h"
#include "ScarPaint.h"
#include "gore/cutmesh.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <xmmintrin.h>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <cstring>

namespace RB::Bodies
{
	namespace
	{
		using namespace RB::Runs;

		// ---- settings (Data/SKSE/Plugins/RealBlood.ini) ----
		struct Settings
		{
			bool          enable = true;
			float         segment = 2.2f;    // units of run per streak decal
			float         widthScale = 1.0f;
			std::uint32_t maxSkinDecalsPerActor = 150;
			bool          swapAxes = false;  // if streaks show sideways
			std::uint32_t maxBodies = 12;
			std::uint32_t maxDecalsPerBody = 140;
			bool          debug = true;
			bool          punchToFace = true;   // fist bruises always land on the face
			float         maxHitGap = 2.5f;     // wound only if the hit is this close to the mesh
			bool          splatPhysics = false; // stretch world splats by impact angle (needs real streak art)
			bool          wallRuns = true;
			bool          pools = true;
			float         worldVolume = 1.0f;
			bool          replaceHits = true;   // Sanguine Symphony body hit decals -> Real Blood cut + runs
			bool          redSheet = true;      // body blood is a red layer revealed through a mask (not decals)
			bool          sheetDebugFill = false; // test: the whole red layer visible
			bool          drops = true;           // blood drops from wounds stain people they land on
			bool          drawDrops = true;       // drops are visible while they fly / fall (only with bDropModels)
			bool          dropModels = false;     // our own drop.nif effects: flying drops, run beads, stump ring beads.
			                                      // Off since 0.9.31: they were behind crashes in the game's particle code.
			                                      // The drops still fly unseen and paint where they land; the spray you see
			                                      // on a hit is the game's own (or Sanguine Symphony's).
			bool          readAhead = true;       // read the meshes of people in a fight near the player on a worker thread
			bool          dumpSheets = false;     // debug: write each blood layer to a TGA every 15 s (slow)
			bool          dumpGore = false;
			bool          voxelGore = false;      // voxel gore (Gore.h): bodies voxelised and cut on a worker thread
			float         voxelCm = 0.5f;          // voxel size, cm
			int           voxelBodies = 8;         // most bodies voxelised at once       // debug: write the first wounded body pieces + the real hit for the offline voxel gore tool
			bool          drawCuts = false;        // abandoned, off since 0.9.37: opened skin (CutDraw.h). Cuts are painted
			float         cutWidth = 0.32f;        // how far a cut gapes (1 = as wide as the painted slash)
			float         cutDepth = 2.0f;         // how deep it goes in the middle, game units
			bool          armourDents = false;     // abandoned, off since 0.9.37 (needs drawCuts): heavy armour dents, and is cut through the likelier the lower the victim's health
			float         dentDepth = 0.45f;       // game units
			float         dropScale = 1.0f;       // size of the drawn drops
			// colour of the drawn drops (their effect shader is unlit, so it is set dark to sit with the lit wounds)
			float         dropR = 0.26f, dropG = 0.017f, dropB = 0.013f;
			float         dropBrightness = 1.0f;  // multiplies the drop colour
			float         dropBudgetMs = 3.0f;    // most time a frame spends moving drops; the rest wait for the next frame
			bool          runBeads = true;        // a small 3D bead of blood rides the head of each run down the skin
			std::uint32_t maxRunBeads = 48;       // beads drawn at once, all bodies
			std::uint32_t runBeadsPerWound = 4;
			float         runBeadScale = 0.5f;    // bead size against a flying drop
			float         stumpBudgetMs = 2.5f;   // most time a frame spends on a dismemberment's blood (the rest waits a frame)
			float         paintBudgetMs = 1.5f;   // most time a frame spends painting splats into blood layers (the rest wait a frame)
			float         frameBudgetMs = 5.f;    // all of Real Blood's deferrable work in a frame shares this (hits come first)
			std::uint32_t sheetsPerFrame = 1;     // new blood layers laid per frame (each makes three textures)
			float         cutJoin = 12.f;         // a cut this close to the last one on the same person (within 0.5 s) is the same slash
			bool          moveStuckArrows = true; // move each stuck arrow so it goes in where it really struck (where its wound is)
			float         maxArrowMove = 40.f;    // farther than this, something is off: the arrow is left where the game put it
			bool          woundDepth = true;      // cuts and punctures get depth (their own normal map)
			bool          flipGreen = false;      // normal map green channel convention
			float         woundUnits = 14.0f;     // how deep a fully deep wound looks (game units, ~20 cm)
			bool          ownHits = true;         // wounds come from Real Blood's own hit detection (no Sanguine Symphony / CIF needed)
			bool          hideEngineBlood = true; // the game's (and other mods') blood decals on bodies and the world are not drawn
			bool          worldStains = true;     // drops that land on the world leave Real Blood's own stains
			bool          dismemberSpurts = true; // stumps spurt and bleed when a limb or head comes off
			float         stainScale = 1.0f;      // size of the world stains
			float         stainBrightness = 0.45f; // the stain, pool and wall run textures are multiplied by this (1 = as painted)
			std::uint32_t stainsPerFrame = 4;     // world marks made per frame (the rest wait their turn)
			float         spurtRange = 0.5f;      // how fast the drops of a spurt leave (1 = as before: up to two metres and more)
			float         streamArrow = 0.25f;    // chance that an arrow opens an artery: a pulsing stream (more at the neck)
			float         streamBlade = 0.15f;    // the same for a cut by a blade
			float         streamPower = 1.0f;     // how far that stream reaches
			float         stumpPoolSize = 1.0f;   // size of the pool that spreads under each stump (0 = none)
			float         poolSpread = 3.0f;      // seconds: a pool under a stump or a body starts at a third of its size, near full after 3x this
			float         wallRunWidth = 2.0f;    // wall runs wider than TTWVR's 3.5-10 mm (those were too thin to see in Skyrim)
			float         wallRunLength = 2.5f;   // and longer: blood soaks into the wall this many times slower
			bool          replaceWorldBlood = true; // the game's / Sanguine Symphony's floor and wall blood is drawn with our textures
			bool          scars = true;           // healed scars other plugins ask for (RealBloodAPI.h), and lasting scars
			float         scarStrength = 1.0f;    // how much they stand out from the skin
			// lasting scars (LastingScars.inl): healed wounds on the player and companions, kept in the save
			bool          scarsPlayer = true;
			bool          scarsCompanions = true;
			float         scarHealHours = 6.f;     // game hours before a wound has healed (into a scar, or clean)
			float         scarChanceCut = 0.6f;    // chance a cut leaves a scar (a heavy cut: +0.4)
			float         scarChanceHole = 0.5f;   // ... an arrow
			float         scarChanceBlunt = 0.15f; // ... skin split by a blunt hit or a punch
			float         scarSpacing = 0.5f;      // game units of clear skin kept between two scars (rivals' too)
			float         scarNudge = 4.0f;        // farthest a new scar is moved to keep clear of older ones (no room: no scar)
			std::uint32_t maxScars = 48;           // lasting scars kept on one person
			bool          monsterBlood = true;    // insects bleed green, Dwarven machines black oil
			bool          rottenBlood = true;     // draugr (and dragon priests) bleed dark, rotten blood, not red
			std::string   rottenRaces = "draugr,dragonpriest";   // words in a race's editor ID or name that mean rotten blood
			// the player's own blood (PlayerBlood.inl): where it comes from, how it goes away
			bool          playerBlood = true;     // false: the player is kept clean (Shift + iCleanKey switches it in game)
			float         splashRange = 100.f;    // someone else's blood lands on the player (and companions) only from this close
			float         arteryPlayer = 0.2f;    // the artery chances above, times this, for the player and companions
			float         fadeDelay = 60.f;       // seconds after the last fresh blood before the player's blood starts to fade
			float         fadeTime = 240.f;       // seconds it takes to fade away after that (0: it never fades)
			float         rainWash = 4.f;         // rain outdoors washes it this many times faster (and at once, no delay)
			bool          washInWater = true;     // wading washes it fast, swimming at once
			bool          cleanOnNewArea = true;  // clean when going through a load door or into another worldspace
			std::uint32_t cleanKey = 207;         // DirectX scan code: wash the blood off now (207 End, 0 none); with Shift: keep clean on/off
			bool          fadeCompanions = true;  // companions' blood fades, washes and is cleaned the same way
		} s;

		void LoadSettings()
		{
			std::ifstream f("Data/SKSE/Plugins/RealBlood.ini");
			std::string   line;
			while (std::getline(f, line)) {
				auto eq = line.find('=');
				if (eq == std::string::npos || line.starts_with(';') || line.starts_with('['))
					continue;
				auto k = line.substr(0, eq);
				auto v = line.substr(eq + 1);
				while (!k.empty() && isspace((unsigned char)k.back())) k.pop_back();
				try {
					if (k == "bEnableRuns") s.enable = std::stoi(v) != 0;
					else if (k == "fSegment") s.segment = std::stof(v);
					else if (k == "fWidthScale") s.widthScale = std::stof(v);
					else if (k == "uMaxSkinDecalPerActor") s.maxSkinDecalsPerActor = std::stoul(v);
					else if (k == "bSwapAxes") s.swapAxes = std::stoi(v) != 0;
					else if (k == "uMaxBodies") s.maxBodies = std::stoul(v);
					else if (k == "uMaxDecalsPerBody") s.maxDecalsPerBody = std::stoul(v);
					else if (k == "bDebugLog") s.debug = std::stoi(v) != 0;
					else if (k == "bPunchesHitFace") s.punchToFace = std::stoi(v) != 0;
					else if (k == "bSplatPhysics") s.splatPhysics = std::stoi(v) != 0;
					else if (k == "bWallRuns") s.wallRuns = std::stoi(v) != 0;
					else if (k == "bPools") s.pools = std::stoi(v) != 0;
					else if (k == "fWorldBloodVolume") s.worldVolume = std::stof(v);
					else if (k == "bReplaceHitDecals") s.replaceHits = std::stoi(v) != 0;
					else if (k == "bRedSheet") s.redSheet = std::stoi(v) != 0;
					else if (k == "bSheetDebugFill") s.sheetDebugFill = std::stoi(v) != 0;
					else if (k == "bBloodDropsOnPeople") s.drops = std::stoi(v) != 0;
					else if (k == "bDrawDrops") s.drawDrops = std::stoi(v) != 0;
					else if (k == "bDumpSheets") s.dumpSheets = std::stoi(v) != 0;
					else if (k == "bDumpGore") s.dumpGore = std::stoi(v) != 0;
					else if (k == "bVoxelGore") s.voxelGore = std::stoi(v) != 0;
					else if (k == "fVoxelSizeCm") s.voxelCm = std::stof(v);
					else if (k == "uMaxVoxelBodies") s.voxelBodies = std::stoi(v);
					else if (k == "bDrawCuts") s.drawCuts = std::stoi(v) != 0;
					else if (k == "fCutWidth") s.cutWidth = std::clamp(std::stof(v), 0.05f, 2.f);
					else if (k == "fCutDepth") s.cutDepth = std::clamp(std::stof(v), 0.2f, 6.f);
					else if (k == "bArmourDents") s.armourDents = std::stoi(v) != 0;
					else if (k == "fDentDepth") s.dentDepth = std::clamp(std::stof(v), 0.05f, 2.f);
					else if (k == "fDropScale") s.dropScale = std::stof(v);
					else if (k == "fDropBrightness") s.dropBrightness = std::stof(v);
					else if (k == "fDropRed") s.dropR = std::stof(v);
					else if (k == "fDropGreen") s.dropG = std::stof(v);
					else if (k == "fDropBlue") s.dropB = std::stof(v);
					else if (k == "fDropBudgetMs") s.dropBudgetMs = std::stof(v);
					else if (k == "bRunBeads") s.runBeads = std::stoi(v) != 0;
					else if (k == "uMaxRunBeads") s.maxRunBeads = std::stoul(v);
					else if (k == "uRunBeadsPerWound") s.runBeadsPerWound = std::stoul(v);
					else if (k == "fRunBeadScale") s.runBeadScale = std::stof(v);
					else if (k == "fCutJoinUnits") s.cutJoin = std::stof(v);
					else if (k == "fStumpBudgetMs") s.stumpBudgetMs = std::stof(v);
					else if (k == "fPaintBudgetMs") s.paintBudgetMs = std::stof(v);
					else if (k == "fFrameBudgetMs") s.frameBudgetMs = std::stof(v);
					else if (k == "uSheetsPerFrame") s.sheetsPerFrame = std::max<std::uint32_t>(1, std::stoul(v));
					else if (k == "bMoveStuckArrows") s.moveStuckArrows = std::stoi(v) != 0;
					else if (k == "fMaxArrowMove") s.maxArrowMove = std::stof(v);
					else if (k == "bWoundDepth") s.woundDepth = std::stoi(v) != 0;
					else if (k == "bFlipNormalGreen") s.flipGreen = std::stoi(v) != 0;
					else if (k == "fWoundDepthUnits") s.woundUnits = std::stof(v);
					else if (k == "bOwnHitDetection") s.ownHits = std::stoi(v) != 0;
					else if (k == "bHideEngineBlood") s.hideEngineBlood = std::stoi(v) != 0;
					else if (k == "bWorldStains") s.worldStains = std::stoi(v) != 0;
					else if (k == "bDismemberSpurts") s.dismemberSpurts = std::stoi(v) != 0;
					else if (k == "fStainScale") s.stainScale = std::stof(v);
					else if (k == "fStainBrightness") s.stainBrightness = std::clamp(std::stof(v), 0.f, 2.f);
					else if (k == "fSpurtRange") s.spurtRange = std::clamp(std::stof(v), 0.1f, 2.f);
					else if (k == "fArteryChanceArrow") s.streamArrow = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fArteryChanceBlade") s.streamBlade = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fArteryPower") s.streamPower = std::clamp(std::stof(v), 0.2f, 3.f);
					else if (k == "fStumpPoolSize") s.stumpPoolSize = std::clamp(std::stof(v), 0.f, 3.f);
					else if (k == "fPoolSpread") s.poolSpread = std::clamp(std::stof(v), 0.5f, 30.f);
					else if (k == "fWallRunWidth") s.wallRunWidth = std::clamp(std::stof(v), 0.5f, 5.f);
					else if (k == "fWallRunLength") s.wallRunLength = std::clamp(std::stof(v), 0.5f, 6.f);
					else if (k == "uStainsPerFrame") s.stainsPerFrame = std::max<std::uint32_t>(1, std::stoul(v));
					else if (k == "bReplaceWorldBlood") s.replaceWorldBlood = std::stoi(v) != 0;
					else if (k == "bMonsterBlood") s.monsterBlood = std::stoi(v) != 0;
					else if (k == "bScars") s.scars = std::stoi(v) != 0;
					else if (k == "fScarStrength") s.scarStrength = std::clamp(std::stof(v), 0.1f, 1.5f);
					else if (k == "bScarsOnPlayer") s.scarsPlayer = std::stoi(v) != 0;
					else if (k == "bScarsOnCompanions") s.scarsCompanions = std::stoi(v) != 0;
					else if (k == "fScarHealHours") s.scarHealHours = std::clamp(std::stof(v), 0.f, 24.f * 30.f);
					else if (k == "fScarChanceCut") s.scarChanceCut = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fScarChanceArrow") s.scarChanceHole = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fScarChanceBlunt") s.scarChanceBlunt = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fScarSpacing") s.scarSpacing = std::clamp(std::stof(v), 0.f, 10.f);
					else if (k == "fScarNudge") s.scarNudge = std::clamp(std::stof(v), 0.f, 20.f);
					else if (k == "uMaxScars") s.maxScars = std::min<std::uint32_t>(std::stoul(v), 200);
					else if (k == "bRottenBlood") s.rottenBlood = std::stoi(v) != 0;
					else if (k == "sRottenRaces") {
						std::string w;
						for (char c : v) if (!isspace((unsigned char)c)) w += char(std::tolower((unsigned char)c));
						s.rottenRaces = w;
					}
					else if (k == "bDropModels") s.dropModels = std::stoi(v) != 0;
					else if (k == "bReadAhead") s.readAhead = std::stoi(v) != 0;
					else if (k == "bPlayerBlood") s.playerBlood = std::stoi(v) != 0;
					else if (k == "fSplashRange") s.splashRange = std::clamp(std::stof(v), 0.f, 10000.f);
					else if (k == "fArteryChancePlayer") s.arteryPlayer = std::clamp(std::stof(v), 0.f, 1.f);
					else if (k == "fBloodFadeDelay") s.fadeDelay = std::clamp(std::stof(v), 0.f, 3600.f);
					else if (k == "fBloodFadeTime") s.fadeTime = std::clamp(std::stof(v), 0.f, 36000.f);
					else if (k == "fRainWash") s.rainWash = std::clamp(std::stof(v), 0.f, 100.f);
					else if (k == "bWashInWater") s.washInWater = std::stoi(v) != 0;
					else if (k == "bCleanOnNewArea") s.cleanOnNewArea = std::stoi(v) != 0;
					else if (k == "iCleanKey") s.cleanKey = std::stoul(v, nullptr, v.find_first_of("xX") != std::string::npos ? 16 : 10);
					else if (k == "bFadeCompanions") s.fadeCompanions = std::stoi(v) != 0;
				} catch (...) {}
			}
			// an old ini's bDrawDrops=1 doesn't bring the models back: only bDropModels=1 does
			if (!s.dropModels) s.drawDrops = false;
		}

		// the player, and companions with bFadeCompanions: their blood fades, washes off and can be cleaned (PlayerBlood.inl)
		bool BloodFades(RE::Actor* a)
		{
			if (!a) return false;
			if (a->IsPlayerRef()) return true;
			return s.fadeCompanions && a->IsPlayerTeammate() && !a->IsDead();
		}

		// ---- kinds of blood: everything a creature leaks has its colour (the same three Sanguine Symphony has)
		// (rotten: draugr. Dark brown, nearly black and dull, like old dried blood: they have been dead for ages)
		enum BloodKind : int { kRed = 0, kInsect = 1, kOil = 2, kRotten = 3, kKinds = 4 };
		struct BloodLook
		{
			std::uint8_t r, g, b;          // runs and splats on bodies
			float        rim[3], core[3];  // a cut's painted slash: where it thins out, and its middle
			float        drop[3];          // flying drops and beads (red: from the settings)
			std::uint8_t wound[3];         // the wound layer's colour, which also tells the wound shader the kind
			const char*  model;            // a file each: drops of one file share one material, and so one colour
		};
		constexpr BloodLook kLook[kKinds] = {
			{ 31, 1, 1, { 40.f, 4.f, 4.f }, { 26.f, 2.f, 2.f }, { 0.f, 0.f, 0.f }, { 40, 4, 5 }, "RealBlood\\drop.nif" },
			{ 25, 36, 5, { 32.f, 46.f, 7.f }, { 19.f, 28.f, 4.f }, { 0.17f, 0.25f, 0.03f }, { 30, 44, 6 }, "RealBlood\\drop1.nif" },
			{ 13, 11, 17, { 19.f, 16.f, 25.f }, { 10.f, 8.f, 13.f }, { 0.06f, 0.05f, 0.08f }, { 16, 13, 22 }, "RealBlood\\drop2.nif" },
			{ 17, 12, 6, { 25.f, 18.f, 9.f }, { 15.f, 10.f, 5.f }, { 0.10f, 0.07f, 0.035f }, { 26, 18, 9 }, "RealBlood\\drop3.nif" },
		};
		// drop3.nif comes with the rotten art (tools/blood_rotten.py); until it is there, rotten drops use the oil drop's file
		bool g_haveRottenDrop = false;
		const char* DropModel(int a_kind) { return a_kind == kRotten && !g_haveRottenDrop ? kLook[kOil].model : kLook[a_kind].model; }
		bool HasText(const char* a_text, std::string_view a_lower)
		{
			if (!a_text) return false;
			std::string t(a_text);
			for (auto& c : t) c = char(std::tolower(static_cast<unsigned char>(c)));
			return t.find(a_lower) != std::string::npos;
		}
		// draugr: the game gives them red blood, which looks wrong on a corpse dead for centuries. Told apart by the
		// race's editor ID or name (DraugrRace, DraugrMagicRace, DragonPriestRace, modded draugr races), answer kept
		bool IsRottenRace(const RE::TESRace* a_race, const RE::BGSMaterialType* a_mat)
		{
			static std::unordered_map<const RE::TESRace*, bool> known;
			static std::mutex                                   knownLock;
			std::scoped_lock                                    l(knownLock);
			if (auto it = known.find(a_race); it != known.end()) return it->second;
			bool rotten = a_mat && HasText(a_mat->materialName.c_str(), "draugr");
			std::size_t i = 0;
			while (!rotten && i < s.rottenRaces.size()) {
				auto j = s.rottenRaces.find(',', i);
				if (j == std::string::npos) j = s.rottenRaces.size();
				const std::string w = s.rottenRaces.substr(i, j - i);
				i = j + 1;
				if (w.empty()) continue;
				rotten = HasText(a_race->GetFormEditorID(), w) || HasText(a_race->GetFullName(), w);
			}
			if (known.size() < 512) known[a_race] = rotten;
			if (rotten) spdlog::info("blood: race '{}' ({:08X}) bleeds rotten blood", a_race->GetFormEditorID() ? a_race->GetFormEditorID() : "", a_race->GetFormID());
			return rotten;
		}
		// from the race's blood material, which is what the game itself goes by
		int KindOf(RE::TESObjectREFR* a_ref)
		{
			auto* a = a_ref && s.monsterBlood ? a_ref->As<RE::Actor>() : nullptr;
			auto* race = a ? a->GetRace() : nullptr;
			auto* m = race ? race->bloodImpactMaterial : nullptr;
			if (m && HasText(m->materialName.c_str(), "insect")) return kInsect;
			if (m && HasText(m->materialName.c_str(), "skinmetal")) return kOil;
			if (s.rottenBlood && race && IsRottenRace(race, m)) return kRotten;
			return kRed;
		}

		// ---- engine data ----
		struct DecalData
		{
			alignas(16) std::byte raw[0xC8];
			template <class T>
			T& at(std::size_t off) { return *reinterpret_cast<T*>(raw + off); }
			template <class T>
			const T& at(std::size_t off) const { return *reinterpret_cast<const T*>(raw + off); }
		};
		static_assert(sizeof(RE::DECAL_CREATION_DATA) == 0xC8);
		constexpr std::size_t kOrigin = 0x00, kDir = 0x0C, kNormal = 0x18, kAvObj = 0x28, kTexSet = 0x38,
							  kTexSet2 = 0x40, kWidth = 0x4C, kRot = 0x58, kNode = 0x90;

		using AddDecal_t = bool (*)(RE::BGSDecalManager*, DecalData*);
		REL::Relocation<AddDecal_t> g_addDecal;
		const RE::BGSTextureSet*                       g_runTS = nullptr;
		const std::unordered_set<const RE::BGSTextureSet*>* g_ours = nullptr;

		std::unordered_set<const RE::BGSTextureSet*> g_bruise;
		std::uint32_t                                g_bruiseLog = 60;

		float                                         g_time = 0.f;
		// One budget a frame for everything that can wait (splats, cuts, stump work, drops, new layers, mesh reads
		// for drops): each part also keeps its own limit, but none starts once the frame's share is spent (each
		// still does at least one item, so nothing waits for ever).
		std::chrono::steady_clock::time_point         g_frameT0 = std::chrono::steady_clock::now();
		double FrameLeft() { return s.frameBudgetMs - std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_frameT0).count(); }
		// time spent in the game's calls into Real Blood between updates (decal hooks, hits, arrows): the profiler
		// adds it to the frame it fell in
		std::atomic<std::int64_t> g_hookUs{ 0 };
		struct HookTimer
		{
			std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
			~HookTimer() { g_hookUs += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); }
		};
		V3                                            g_lastWound{};
		float                                         g_lastWoundTime = -100.f;

		// which template row is the projection axis (detected from the engine's own decals)
		int   g_projRow = 2;
		float g_projSign = 1.f;
		bool  g_axesKnown = false;

		float Half(std::uint16_t h)
		{
			const std::uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1F, m = h & 0x3FF;
			std::uint32_t       f;
			if (e == 0) {
				if (m == 0) f = s;
				else {
					float v = std::ldexp(float(m), -24);
					return s ? -v : v;
				}
			} else if (e == 31) f = s | 0x7F800000u | (m << 13);
			else f = s | ((e + 112) << 23) | (m << 13);
			float r;
			std::memcpy(&r, &f, 4);
			return r;
		}

		V3 P3(const RE::NiPoint3& p) { return { p.x, p.y, p.z }; }
		RE::NiPoint3 N3(const V3& p) { return { p.x, p.y, p.z }; }

		struct Emit
		{
			bool     has = false;
			RunPoint last{};
		};

		struct Body
		{
			RE::NiPointer<RE::BSTriShape> geom;
			std::uint32_t                 nBones = 0;
			std::vector<V3>               rest, restN;
			std::vector<std::array<std::uint16_t, 4>> bone;  // global bone index
			std::vector<std::array<float, 4>>         w;
			Mesh                                      mesh;
			std::vector<Wound>                        wounds;
			std::vector<std::vector<Emit>>            emits;
			std::vector<float>                        woundTime;
			DecalData                                 tmpl{};
			std::vector<RE::NiTransform>              M;
			Rng                                       rng;
			float                                     clock = 0.f, idle = 0.f;
			std::uint32_t                             decals = 0;
			std::vector<std::array<float, 2>>         uv;
			std::unique_ptr<struct Sheet>             sheet;
			bool                                      sheetFailed = false;
			bool                                      uvOK = false;
			std::array<std::uint32_t, 6>              stat{};  // strokes: painted, no sheet, no uv scale, seam, too big, empty
			float                                     dumpT = 0.f;
			bool                                      wantSheet = false;
			float                                     sheetWait = 0.f;   // all layer slots were taken: try again after this
			std::uint64_t                             poseFrame = ~0ull;
			bool                                      poseOK = false;
			// triangle grid of the posed mesh (nearest-point queries without scanning every triangle)
			struct Grid { V3 lo; float cell = 4.f; int nx = 0, ny = 0, nz = 0; std::vector<std::uint32_t> start, tris; std::uint64_t frame = ~0ull; } grid;
			Grid                                      restGrid;              // the same over the rest pose (built once): drops
			std::uint64_t                             bonesFrame = ~0ull;    // M posed this frame (PoseBones)
			std::unordered_map<std::uint64_t, RunPoint> mirLast;
			int                                       kind = kRed;   // its blood
			// seed: the satellites' random numbers, drawn once when queued, so a splat painted over two frames keeps its
			// pattern; stage: the next stamp to paint (0 the splat itself, then each satellite)
			struct Splat { std::int32_t tri; V3 bc; V3 vel; float r; int kind; std::uint32_t seed = 0; std::uint8_t stage = 0; };
			std::vector<Splat>                        pendingSplats;
			struct Mark { RunPoint a, b; float w; bool cut; };
			std::vector<Mark>                         pending;  // cuts waiting for the sheet
			struct CutLine { std::vector<RunPoint> pts; std::vector<float> w; bool open = false; std::size_t hit = 0; };   // open: the skin is really cut there; hit: the point that was struck
			std::vector<CutLine>                      pendingCuts;   // whole cuts waiting for the sheet (one gash each)
			struct Crater { std::int32_t tri; V3 bc; float r; };
			std::vector<Crater>                       pendingCraters;
			std::vector<Scars::Shape>                 pendingScars;      // healed scars waiting for the sheet
			std::uint32_t                             scarsWanted = 0;   // how many of the person's scars the sheet has looked at once they are on
			// wounds with depth (TTWVR-style): redrawn from the camera's angle so their insides show
			struct DepthFeat { std::int32_t tri; V3 bc; float ax, ay, bx, by, w, D; bool hole; float lvx = 99.f, lvy = 99.f; };
			std::vector<DepthFeat>                    depth;
			float                                     depthT = 0.f;
			std::vector<std::uint32_t>                partTri;   // first triangle of each skin partition (+ end), empty if unknown
			// 3D beads riding the runs (key: wound index << 8 | run index); killed with the body
			struct Beads
			{
				std::unordered_map<std::uint32_t, RE::NiPointer<RE::BSTempEffectParticle>> fx;
				void Kill(std::uint32_t a_key);
				void KillAll();
				~Beads() { KillAll(); }
			} beads;
			~Body();
		};

		std::recursive_mutex                                       g_lock;
		std::unordered_map<RE::BSTriShape*, std::unique_ptr<Body>> g_bodies;
		std::uint32_t                                              g_logBudget = 6000;

		thread_local bool t_readWorker = false;   // the read-ahead thread: no debug lines (the budget is the game thread's)
		template <class... A>
		void Dbg(spdlog::format_string_t<A...> f, A&&... a)
		{
			if (s.debug && g_logBudget && !t_readWorker) {
				--g_logBudget;
				spdlog::info(f, std::forward<A>(a)...);
			}
		}

		// FaceGen heads keep their (morphed) positions in a separate CPU buffer, float4 per vertex
		bool DynamicRest(Body& b)
		{
			auto* d = b.geom ? b.geom->AsDynamicTriShape() : nullptr;
			if (!d)
				return false;
			auto& dr = d->GetDynamicTrishapeRuntimeData();
			if (!dr.dynamicData || dr.dataSize < b.rest.size() * 16)
				return false;
			const float* f = static_cast<const float*>(dr.dynamicData);
			for (std::size_t v = 0; v < b.rest.size(); ++v)
				b.rest[v] = { f[v * 4], f[v * 4 + 1], f[v * 4 + 2] };
			return true;
		}

		std::uint64_t       g_frame = 0;   // frames since load (Update counts)

		bool Pose(Body& b)
		{
			// one pose per frame is enough: every user in a frame (runs, drops, mirrors, hops) sees the same bones
			if (b.poseFrame == g_frame && b.poseOK) return true;
			b.poseOK = false;
			if (b.geom && b.geom->AsDynamicTriShape())
				DynamicRest(b);
			auto* g = b.geom.get();
			auto* si = g->GetGeometryRuntimeData().skinInstance.get();
			if (!si || !si->skinData || !si->bones)
				return false;
			auto* sd = si->skinData.get();
			b.M.resize(b.nBones);
			for (std::uint32_t i = 0; i < b.nBones; ++i) {
				auto* bn = si->bones[i];
				if (!bn)
					return false;
				b.M[i] = bn->world * sd->boneData[i].skinToBone;
			}
			const auto nv = b.rest.size();
			// (every wounded piece is posed several times a second: the matrices as columns, so SSE does a vertex at once)
			struct Cols { __m128 c0, c1, c2, t, s; };
			thread_local std::vector<Cols> cols;
			cols.resize(b.nBones);
			for (std::uint32_t i = 0; i < b.nBones; ++i) {
				const auto& M = b.M[i];
				const auto& e = M.rotate.entry;
				cols[i] = { _mm_setr_ps(e[0][0], e[1][0], e[2][0], 0.f), _mm_setr_ps(e[0][1], e[1][1], e[2][1], 0.f),
					_mm_setr_ps(e[0][2], e[1][2], e[2][2], 0.f), _mm_setr_ps(M.translate.x, M.translate.y, M.translate.z, 0.f), _mm_set1_ps(M.scale) };
			}
			for (std::size_t v = 0; v < nv; ++v) {
				const V3 &r = b.rest[v], &rn = b.restN[v];
				const __m128 rx = _mm_set1_ps(r.x), ry = _mm_set1_ps(r.y), rz = _mm_set1_ps(r.z);
				const __m128 nx = _mm_set1_ps(rn.x), ny = _mm_set1_ps(rn.y), nz = _mm_set1_ps(rn.z);
				__m128 p = _mm_setzero_ps(), n = _mm_setzero_ps();
				for (int k = 0; k < 4; ++k) {
					const float wk = b.w[v][k];
					if (wk <= 0.f) continue;
					const auto& C = cols[b.bone[v][k]];
					const __m128 w = _mm_set1_ps(wk);
					const __m128 rp = _mm_add_ps(_mm_add_ps(_mm_mul_ps(C.c0, rx), _mm_mul_ps(C.c1, ry)), _mm_mul_ps(C.c2, rz));
					const __m128 rq = _mm_add_ps(_mm_add_ps(_mm_mul_ps(C.c0, nx), _mm_mul_ps(C.c1, ny)), _mm_mul_ps(C.c2, nz));
					p = _mm_add_ps(p, _mm_mul_ps(_mm_add_ps(_mm_mul_ps(rp, C.s), C.t), w));
					n = _mm_add_ps(n, _mm_mul_ps(rq, w));
				}
				alignas(16) float a[4], c[4];
				_mm_store_ps(a, p);
				_mm_store_ps(c, n);
				b.mesh.pos[v] = { a[0], a[1], a[2] };
				b.mesh.nrm[v] = { c[0], c[1], c[2] };
			}
			b.poseFrame = g_frame;
			b.poseOK = true;
			return true;
		}

		bool PoseBones(Body& b);
		void PoseTri(Body& b, std::int32_t tri);

		// A piece read ahead of time on the read-ahead thread: everything Build needs from the scene, copied on the
		// game thread. The worker reads only this and the skin partition (held here); it never touches the scene,
		// g_bodies, g_reads or g_frame, and the job is made and destroyed on the game thread.
		struct ReadJob
		{
			RE::NiPointer<RE::BSTriShape>     geom;   // held, never read by the worker
			RE::NiPointer<RE::NiSkinPartition> part;
			std::string                        name;
			RE::BSGraphics::VertexDesc         gdesc{};
			V3                                 worldT{};
			std::uint32_t                      nBones = 0;
			std::vector<RE::NiTransform>       M;      // bone world * skin-to-bone, at the time of the copy
			const void*                        raw = nullptr;
			std::uint64_t                      hash = 0;
			std::unique_ptr<Body>              body;
			bool                               ok = false;
			double                             ms = 0;
			std::atomic<bool>                  done{ false };
		};

		// Reads the skin partition. Bone indices in the vertex data may be global or partition-local:
		// pick the reading that keeps the mesh's edge lengths closest to the rest pose.
		// a_job: run on the read-ahead thread, from the job's copies (no posing at the end: the game thread poses it)
		bool Build(Body& b, const ReadJob* a_job = nullptr)
		{
			auto* g = a_job ? nullptr : b.geom.get();
			RE::NiSkinPartition* sp = nullptr;
			if (a_job) {
				sp = a_job->part.get();
				b.nBones = a_job->nBones;
				b.M = a_job->M;
				if (!sp || b.M.size() < b.nBones) return false;
			} else {
				auto* si = g->GetGeometryRuntimeData().skinInstance.get();
				if (!si || !si->skinPartition || !si->skinData || !si->bones)
					return false;
				sp = si->skinPartition.get();
				b.nBones = si->skinData->bones;
			}
			const char* gname = a_job ? a_job->name.c_str() : (g->name.c_str() ? g->name.c_str() : "");
			const auto gdesc = a_job ? a_job->gdesc : g->GetGeometryRuntimeData().vertexDesc;
			const V3 worldT = a_job ? a_job->worldT : P3(g->world.translate);
			if (sp->numPartitions == 0 || b.nBones == 0)
				return false;
			auto* parts = sp->partitions.data();
			auto& p0 = parts[0];
			if (!p0.buffData || !p0.buffData->rawVertexData)
				return false;
			const std::uint64_t desc = *reinterpret_cast<const std::uint64_t*>(&p0.vertexDesc);
			const std::uint32_t stride = std::uint32_t(desc & 0xF) * 4;
			auto                vd = p0.vertexDesc;
			using VF = RE::BSGraphics::Vertex;
			if (!vd.HasFlag(VF::VF_SKINNED) || stride == 0)
				return false;
			// The full-precision flag isn't reliable here (Skyrim AE keeps skinned body data as 32-bit floats
			// while the flag says half). Go by the layout: with a position present, texture coordinates at
			// +16 mean 3 floats + bitangent float before them; at +8 means 3 halfs + bitangent half.
			const auto oTd = vd.GetAttributeOffset(VF::VA_TEXCOORD0);
			const bool full = vd.HasFlag(VF::VF_FULLPREC) || (vd.HasFlag(VF::VF_VERTEX) && vd.HasFlag(VF::VF_UV) && oTd >= 16);
			const auto oN = vd.GetAttributeOffset(VF::VA_NORMAL);
			const auto oS = vd.GetAttributeOffset(VF::VA_SKINNING);
			const bool hasN = vd.HasFlag(VF::VF_NORMAL);
			const bool hasUV = vd.HasFlag(VF::VF_UV);
			const auto oT = vd.GetAttributeOffset(VF::VA_TEXCOORD0);
			b.uv.assign(sp->vertexCount, { 0.f, 0.f });
			const std::uint32_t nv = sp->vertexCount;
			const std::uint8_t* raw = p0.buffData->rawVertexData;

			b.rest.resize(nv);
			b.restN.resize(nv);
			std::vector<std::array<std::uint8_t, 4>> idx(nv);
			b.w.resize(nv);
			for (std::uint32_t v = 0; v < nv; ++v) {
				const std::uint8_t* p = raw + std::size_t(v) * stride;
				if (full) {
					const float* f = reinterpret_cast<const float*>(p);
					b.rest[v] = { f[0], f[1], f[2] };
				} else {
					const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(p);
					b.rest[v] = { Half(h[0]), Half(h[1]), Half(h[2]) };
				}
				if (hasUV) {
					const std::uint16_t* t = reinterpret_cast<const std::uint16_t*>(p + oT);
					b.uv[v] = { Half(t[0]), Half(t[1]) };
				}
				if (hasN) {
					const std::uint8_t* q = p + oN;
					b.restN[v] = norm(V3{ q[0] / 127.5f - 1.f, q[1] / 127.5f - 1.f, q[2] / 127.5f - 1.f });
				}
				const std::uint16_t* hw = reinterpret_cast<const std::uint16_t*>(p + oS);
				const std::uint8_t*  bi = p + oS + 8;
				for (int k = 0; k < 4; ++k) {
					b.w[v][k] = Half(hw[k]);
					idx[v][k] = bi[k];
				}
			}
			if (g && g->AsDynamicTriShape() && DynamicRest(b))
				Dbg("body '{}': FaceGen head, positions from its morph buffer", gname);
			// broken half floats (NaN/inf) would poison the pose: clean them
			std::vector<std::uint8_t> badV(nv, 0);
			std::uint32_t fixed = 0;
			for (std::uint32_t v = 0; v < nv; ++v) {
				auto& R = b.rest[v];
				if (!std::isfinite(R.x) || !std::isfinite(R.y) || !std::isfinite(R.z) || std::fabs(R.x) > 1e4f || std::fabs(R.y) > 1e4f || std::fabs(R.z) > 1e4f) { R = {}; ++fixed; badV[v] = 1; }
				if (!std::isfinite(b.restN[v].x)) b.restN[v] = { 0, 0, 1 };
				float sum = 0.f;
				for (int k = 0; k < 4; ++k) {
					if (!std::isfinite(b.w[v][k]) || b.w[v][k] < 0.f) { b.w[v][k] = 0.f; }
					sum += b.w[v][k];
				}
				if (sum <= 1e-6f) { b.w[v] = { 1.f, 0.f, 0.f, 0.f }; ++fixed; }
				else for (int k = 0; k < 4; ++k) b.w[v][k] /= sum;
			}
			if (fixed) Dbg("body '{}': cleaned {} vertices with bad data", gname, fixed);

			// Several readings are possible (triangle lists local to each partition or global, bone ids
			// global, partition-local, or from the partition's own weight arrays). Pose each and keep the
			// one that keeps the mesh's edges closest to their rest lengths.
			b.mesh.pos.resize(nv);
			b.mesh.nrm.resize(nv);
			b.bone.resize(nv);
			const auto wVB = b.w;
			struct Cand { const char* name; std::vector<std::uint32_t> tris; std::vector<std::array<std::uint16_t, 4>> bone; std::vector<std::array<float, 4>> w; };
			std::vector<std::vector<std::uint32_t>> triSets(2);
			std::vector<std::int32_t> vPart(nv, -1);
			bool mappable = true;
			std::vector<std::uint32_t> pStart[2];
			for (std::uint32_t pi = 0; pi < sp->numPartitions; ++pi) {
				auto& P = parts[pi];
				pStart[0].push_back(std::uint32_t(triSets[0].size()));
				pStart[1].push_back(std::uint32_t(triSets[1].size()));
				if (!P.triList)
					continue;
				for (std::uint32_t t = 0; t < std::uint32_t(P.triangles) * 3; ++t) {
					const auto vi = P.triList[t];
					if (vi < nv) {
						triSets[0].push_back(vi);
						if (vPart[vi] < 0) vPart[vi] = std::int32_t(pi);
					}
					if (P.vertexMap && vi < P.vertices && P.vertexMap[vi] < nv)
						triSets[1].push_back(P.vertexMap[vi]);
					else
						mappable = false;
				}
			}
			pStart[0].push_back(std::uint32_t(triSets[0].size()));
			pStart[1].push_back(std::uint32_t(triSets[1].size()));
			if (!mappable) triSets[1].clear();
			auto vbBones = [&](bool local) {
				std::vector<std::array<std::uint16_t, 4>> out(nv);
				for (std::uint32_t v = 0; v < nv; ++v)
					for (int k = 0; k < 4; ++k) {
						std::uint32_t gi = idx[v][k];
						if (local && vPart[v] >= 0) {
							auto& P = parts[vPart[v]];
							gi = gi < P.numBones && P.bones ? P.bones[gi] : 0;
						}
						out[v][k] = std::uint16_t(gi < b.nBones ? gi : 0);
					}
				return out;
			};
			// a dismemberment mod's stump pieces (the neck stump, the limb caps) are small, and part of them is
			// meant to collapse into the joint (weighted to a bone shrunk to nothing): judge them on the edges
			// that did not collapse, and take small ones too
			bool stumpPiece = false;
			{
				std::string nm = gname;
				for (auto& ch : nm) ch = char(std::tolower(static_cast<unsigned char>(ch)));
				stumpPiece = nm.find("gore") != std::string::npos || nm.find("decapitat") != std::string::npos ||
				             nm.find("stump") != std::string::npos || nm.find(":bone") != std::string::npos;
			}
			const std::size_t minIdx = stumpPiece ? 9 : 300;
			std::vector<Cand> cands;
			for (int ts = 0; ts < 2; ++ts) {
				if (triSets[ts].size() < minIdx) continue;
				cands.push_back({ ts ? "mapped tris, VB global bones" : "raw tris, VB global bones", triSets[ts], vbBones(false), wVB });
				if (sp->numPartitions > 1)
					cands.push_back({ ts ? "mapped tris, VB local bones" : "raw tris, VB local bones", triSets[ts], vbBones(true), wVB });
			}
			// the partitions' own arrays (vertex map + weights + bone palette)
			{
				std::vector<std::array<std::uint16_t, 4>> pb(nv, { 0, 0, 0, 0 });
				std::vector<std::array<float, 4>>         pw(nv, { 0, 0, 0, 0 });
				bool ok = true;
				for (std::uint32_t pi = 0; pi < sp->numPartitions && ok; ++pi) {
					auto& P = parts[pi];
					if (!P.vertexMap || !P.weights || !P.bonePalette || !P.bones || P.bonesPerVertex == 0) { ok = false; break; }
					const int bpv = std::min<int>(P.bonesPerVertex, 4);
					for (std::uint32_t j = 0; j < P.vertices; ++j) {
						const auto gv = P.vertexMap[j];
						if (gv >= nv) { ok = false; break; }
						for (int k = 0; k < bpv; ++k) {
							const auto li = P.bonePalette[j * P.bonesPerVertex + k];
							pw[gv][k] = P.weights[j * P.bonesPerVertex + k];
							pb[gv][k] = li < P.numBones && P.bones[li] < b.nBones ? P.bones[li] : 0;
						}
					}
				}
				if (ok)
					for (int ts = 0; ts < 2; ++ts)
						if (triSets[ts].size() >= minIdx)
							cands.push_back({ ts ? "mapped tris, partition weights" : "raw tris, partition weights", triSets[ts], pb, pw });
			}
			double      best = 1e30;
			std::size_t bi = 0;
			for (std::size_t ci = 0; ci < cands.size(); ++ci) {
				b.mesh.idx = cands[ci].tris;
				b.bone = cands[ci].bone;
				b.w = cands[ci].w;
				// (only the triangles looked at are posed. A full Pose here did nothing after the first candidate: one pose
				// a frame, so every later candidate was judged on the first one's positions)
				if (!a_job && !PoseBones(b)) continue;
				double err = 0, tot = 0;
				std::size_t edgesAll = 0, edgesKept = 0;
				const auto nt = b.mesh.idx.size() / 3;
				const auto step = std::max<std::size_t>(1, nt / 600);
				for (std::size_t t = 0; t < nt; t += step) {
					PoseTri(b, std::int32_t(t));
					for (int e = 0; e < 3; ++e) {
						const auto a = b.mesh.idx[t * 3 + e], c = b.mesh.idx[t * 3 + (e + 1) % 3];
						const double l0 = len(b.rest[a] - b.rest[c]), l1 = len(b.mesh.pos[a] - b.mesh.pos[c]);
						if (!std::isfinite(l0) || !std::isfinite(l1)) continue;
						++edgesAll;
						if (stumpPiece && l1 < l0 * 0.15) continue;   // collapsed on purpose
						++edgesKept;
						err += std::fabs(l1 - l0); tot += l0;
					}
				}
				double rel = tot > 0 ? err / tot : 1e30;
				if (stumpPiece && edgesKept * 5 < edgesAll) rel = 1e30;   // nearly all collapsed: no way to tell
				if (stumpPiece && rel < 1e29) rel *= 0.5;               // (and the rest bends a lot near the cut)
				if (rel < best) { best = rel; bi = ci; }
			}
			if (cands.empty() || best > 0.15) {
				Dbg("body '{}': no reading of its skin data poses correctly (best {:.0f}%) - no runs on it", gname, best * 100.0);
				// first vertices, for diagnosis
				for (std::uint32_t v = 0; v < std::min<std::uint32_t>(nv, 3); ++v)
					Dbg("  v{} rest ({:.2f} {:.2f} {:.2f}) w ({:.2f} {:.2f} {:.2f} {:.2f}) ids ({} {} {} {})", v, b.rest[v].x, b.rest[v].y, b.rest[v].z,
						wVB[v][0], wVB[v][1], wVB[v][2], wVB[v][3], idx[v][0], idx[v][1], idx[v][2], idx[v][3]);
				Dbg("  stride {} desc {:016X} geometry desc {:016X} world ({:.1f} {:.1f} {:.1f})", stride, desc,
					*reinterpret_cast<const std::uint64_t*>(&gdesc), worldT.x, worldT.y, worldT.z);
				return false;
			}
			b.mesh.idx = cands[bi].tris;
			b.bone = cands[bi].bone;
			b.w = cands[bi].w;
			{
				const int ts = std::string_view(cands[bi].name).starts_with("mapped") ? 1 : 0;
				b.partTri.clear();
				bool good = true;
				for (auto v : pStart[ts]) { if (v % 3) good = false; b.partTri.push_back(v / 3); }
				if (!good || b.partTri.empty() || std::size_t(b.partTri.back()) * 3 != b.mesh.idx.size()) b.partTri.clear();
			}
			for (auto& wv : b.w) {
				float sum = 0.f;
				for (auto& x : wv) { if (!std::isfinite(x) || x < 0.f) x = 0.f; sum += x; }
				if (sum <= 1e-6f) wv = { 1.f, 0.f, 0.f, 0.f };
				else for (auto& x : wv) x /= sum;
			}
			b.poseFrame = ~0ull;
			if (!a_job) Pose(b);
			Dbg("body '{}': {} verts, {} tris, {} bones, {} partitions, {} precision, using '{}' ({:.1f}% edge error)",
				gname, nv, b.mesh.idx.size() / 3, b.nBones, sp->numPartitions, full ? "full" : "half", cands[bi].name, best * 100.0);

			// Which bytes hold the texture coordinates? The offset in the vertex description is not always
			// right for half-precision skinned pieces (0.5.0 read flat garbage there: every stroke a dot).
			// Try each 4-byte slot and keep the one whose UV map stretches most evenly over the mesh.
			{
				std::vector<std::uint32_t> offs;
				auto addOff = [&](std::uint32_t o) { if (o + 4 <= stride && std::find(offs.begin(), offs.end(), o) == offs.end()) offs.push_back(o); };
				if (hasUV) addOff(oT);
				addOff(vd.GetAttributeOffset(VF::VA_TEXCOORD0));
				{
					auto gd = gdesc;
					if (gd.HasFlag(VF::VF_UV)) addOff(gd.GetAttributeOffset(VF::VA_TEXCOORD0));
				}
				for (std::uint32_t o = 0; o + 4 <= stride; o += 4) addOff(o);
				{
					std::string hex;
					for (std::uint32_t i = 0; i < stride; ++i) hex += fmt::format("{:02X}{}", raw[i], (i % 4 == 3) ? " " : "");
					Dbg("body '{}': stride {} desc {:016X} geometry desc {:016X} uv@{} v0 [{}]", gname, stride, desc,
						*reinterpret_cast<const std::uint64_t*>(&gdesc), oT, hex);
				}
				const auto nt = b.mesh.idx.size() / 3;
				const auto stepT = std::max<std::size_t>(1, nt / 1500);
				double bestScore = 1e30; std::uint32_t bestOff = oT;
				for (auto o : offs) {
					auto uvAt = [&](std::uint32_t v) {
						const auto* t = reinterpret_cast<const std::uint16_t*>(raw + std::size_t(v) * stride + o);
						return std::array<float, 2>{ Half(t[0]), Half(t[1]) };
					};
					std::uint32_t inRange = 0, counted = 0;
					// (a couple of thousand vertices are enough of a vote)
					for (std::uint32_t v = 0; v < nv; v += std::max<std::uint32_t>(1, nv / 2000)) {
						if (badV[v]) continue;   // vertices whose data was garbage don't vote
						const auto q = uvAt(v);
						++counted;
						if (std::isfinite(q[0]) && std::isfinite(q[1]) && q[0] > -4.f && q[0] < 5.f && q[1] > -4.f && q[1] < 5.f) ++inRange;
					}
					if (inRange < counted * 0.85) continue;
					std::vector<double> lk;
					std::size_t tried = 0;
					for (std::size_t t = 0; t < nt; t += stepT) {
						const auto i0 = b.mesh.idx[t * 3], i1 = b.mesh.idx[t * 3 + 1], i2 = b.mesh.idx[t * 3 + 2];
						if (badV[i0] || badV[i1] || badV[i2]) continue;
						const float a3 = len(cross(b.rest[i1] - b.rest[i0], b.rest[i2] - b.rest[i0]));
						if (!(a3 > 1e-6f)) continue;
						++tried;
						const auto t0 = uvAt(i0), t1 = uvAt(i1), t2 = uvAt(i2);
						const float u1 = t1[0] - t0[0], v1 = t1[1] - t0[1];
						const float u2 = t2[0] - t0[0], v2 = t2[1] - t0[1];
						const float a2 = std::fabs(u1 * v2 - u2 * v1);
						if (a2 > 1e-12f) lk.push_back(0.5 * std::log(double(a3) / a2));
					}
					if (tried == 0 || lk.size() < tried * 0.8) continue;
					std::sort(lk.begin(), lk.end());
					// spread between the 20th and 80th percentile of log(units per uv): a real UV map is even
					const double spread = lk[lk.size() * 4 / 5] - lk[lk.size() / 5];
					const double kMed = std::exp(lk[lk.size() / 2]);
					if (kMed < 5.0 || kMed > 5000.0) continue;
					if (spread < bestScore) { bestScore = spread; bestOff = o; }
				}
				if (bestScore < 1e29) {
					for (std::uint32_t v = 0; v < nv; ++v) {
						const auto* t = reinterpret_cast<const std::uint16_t*>(raw + std::size_t(v) * stride + bestOff);
						b.uv[v] = { Half(t[0]), Half(t[1]) };
					}
					b.uvOK = true;
					Dbg("body '{}': texture coordinates at +{} (vertex description said +{})", gname, bestOff, oT);
				} else
					Dbg("body '{}': no believable texture coordinates found", gname);
			}

			// weld by rest position
			std::unordered_map<std::uint64_t, std::uint32_t> weld;
			weld.reserve(nv);
			b.mesh.weld.resize(nv);
			for (std::uint32_t v = 0; v < nv; ++v) {
				auto q = [](float x) { return std::uint64_t(std::int64_t(std::lround(x * 200.f)) & 0x1FFFFF); };
				const std::uint64_t key = q(b.rest[v].x) | (q(b.rest[v].y) << 21) | (q(b.rest[v].z) << 42);
				b.mesh.weld[v] = weld.try_emplace(key, v).first->second;
			}
			b.mesh.BuildAdjacency();
			return true;
		}

		// closest point on triangle (Ericson), returns barycentrics
		V3 ClosestBary(const V3& p, const V3& a, const V3& b, const V3& c, float& d2)
		{
			const V3 ab = b - a, ac = c - a, ap = p - a;
			const float d1 = dot(ab, ap), d2_ = dot(ac, ap);
			V3          r;
			if (d1 <= 0 && d2_ <= 0) r = { 1, 0, 0 };
			else {
				const V3 bp = p - b;
				const float d3 = dot(ab, bp), d4 = dot(ac, bp);
				if (d3 >= 0 && d4 <= d3) r = { 0, 1, 0 };
				else {
					const float vc = d1 * d4 - d3 * d2_;
					if (vc <= 0 && d1 >= 0 && d3 <= 0) { const float v = d1 / (d1 - d3); r = { 1 - v, v, 0 }; }
					else {
						const V3 cp = p - c;
						const float d5 = dot(ab, cp), d6 = dot(ac, cp);
						if (d6 >= 0 && d5 <= d6) r = { 0, 0, 1 };
						else {
							const float vb = d5 * d2_ - d1 * d6;
							if (vb <= 0 && d2_ >= 0 && d6 <= 0) { const float w = d2_ / (d2_ - d6); r = { 1 - w, 0, w }; }
							else {
								const float va = d3 * d6 - d5 * d4;
								if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
									const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
									r = { 0, 1 - w, w };
								} else {
									const float den = 1.f / (va + vb + vc);
									const float v = vb * den, w = vc * den;
									r = { 1 - v - w, v, w };
								}
							}
						}
					}
				}
			}
			const V3 q = a * r.x + b * r.y + c * r.z;
			d2 = dot(q - p, q - p);
			return r;
		}


		// ---- decal frames ----
		// The engine reads the decal box axes from the COLUMNS of the 3x3 stored at 0x58 (rows at
		// 0x58/0x64/0x70): column 0 spans the width (0x4C), column 1 the height (0x50), column 2 the
		// depth/projection (BSTempEffectSimpleDecal::Initialize, 1404a9c70). Frames are only ever
		// rotated rigidly from one the engine made, so they stay valid.
		V3 Rodrigues(const V3& v, const V3& k, float a)
		{
			return v * std::cos(a) + cross(k, v) * std::sin(a) + k * (dot(k, v) * (1.f - std::cos(a)));
		}
		V3 Col(DecalData& d, int j)
		{
			return { d.at<float>(kRot + j * 4), d.at<float>(kRot + 12 + j * 4), d.at<float>(kRot + 24 + j * 4) };
		}
		void SetCol(DecalData& d, int j, const V3& c)
		{
			d.at<float>(kRot + j * 4) = c.x;
			d.at<float>(kRot + 12 + j * 4) = c.y;
			d.at<float>(kRot + 24 + j * 4) = c.z;
		}
		int ProjCol(DecalData& d, float& sign)
		{
			const V3 dir = norm(d.at<V3>(kDir));
			int      p = 2;
			float    best = 0.f;
			for (int j = 0; j < 3; ++j) {
				const float k = dot(norm(Col(d, j)), dir);
				if (std::fabs(k) > std::fabs(best)) { best = k; p = j; }
			}
			sign = best >= 0.f ? 1.f : -1.f;
			return p;
		}
		void RotateFrame(DecalData& d, const V3& axis, float a)
		{
			for (int j = 0; j < 3; ++j)
				SetCol(d, j, Rodrigues(Col(d, j), axis, a));
		}
		// Turns the template frame so it projects along newDir and its height axis (texture V) runs
		// along `along`. Returns the column that now runs along `along` (the "height" one).
		int AimFrame(DecalData& d, const V3& newDir, const V3& along)
		{
			float     sg;
			const int p = ProjCol(d, sg);
			const V3  cur = norm(Col(d, p)) * sg;
			const V3  want = norm(newDir);
			const V3  ax = cross(cur, want);
			const float sn = len(ax), cs = dot(cur, want);
			if (sn > 1e-5f)
				RotateFrame(d, ax * (1.f / sn), std::atan2(sn, cs));
			else if (cs < 0.f)
				RotateFrame(d, norm(Col(d, (p + 1) % 3)), 3.14159265f);
			d.at<V3>(kDir) = want;
			int h = p == 2 ? 1 : (p == 1 ? 0 : 1);
			if (s.swapAxes) h = 3 - p - h;
			const V3 rv = norm(Col(d, h));
			const V3 al = norm(along - want * dot(along, want));
			if (len(al) > 0.5f)
				RotateFrame(d, want, std::atan2(dot(cross(rv, al), want), dot(rv, al)));
			return h;
		}

		void DetectAxes(DecalData& d)
		{
			if (g_axesKnown)
				return;
			const V3 dir = norm(d.at<V3>(kDir));
			float    best = 0.f;
			for (int r = 0; r < 3; ++r) {
				const V3 row = norm(d.at<V3>(kRot + r * 12));
				const float k = dot(row, dir);
				if (std::fabs(k) > std::fabs(best)) {
					best = k;
					g_projRow = r;
				}
			}
			g_projSign = best >= 0.f ? 1.f : -1.f;
			g_axesKnown = std::fabs(best) > 0.8f;
			float     cs;
			const int pc = ProjCol(d, cs);
			spdlog::info("skin decal: projection is column {} (sign {})", pc, cs);
			const V3 r0 = d.at<V3>(kRot), r1 = d.at<V3>(kRot + 12), r2 = d.at<V3>(kRot + 24);
			spdlog::info("engine decal frame: dir ({:.2f} {:.2f} {:.2f}) rows ({:.2f} {:.2f} {:.2f}) ({:.2f} {:.2f} {:.2f}) ({:.2f} {:.2f} {:.2f}) width {:.1f} -> projection row {} sign {} ({})",
				dir.x, dir.y, dir.z, r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, d.at<float>(kWidth), g_projRow, g_projSign,
				g_axesKnown ? "confident" : "unsure, keeping it open");
		}

		void SpawnStreak(Body& b, const V3& p0, const V3& p1, const V3& n, float runWidth)
		{
			// (with the red layer on, streak decals are only a stand-in while a piece has no layer: a few, not 140)
			if (b.decals >= (s.redSheet ? std::min<std::uint32_t>(s.maxDecalsPerBody, 24) : s.maxDecalsPerBody) || !g_runTS)
				return;
			if (b.kind == kRotten) return;   // the streak art is red: a rotten body waits for its own layer
			const V3 along = norm(p1 - p0);
			const float L = len(p1 - p0);
			if (L < 0.2f)
				return;
			const V3 side = norm(cross(n, along));
			DecalData d = b.tmpl;
			const V3  mid = (p0 + p1) * 0.5f;
			d.at<V3>(kOrigin) = mid + n * 2.f;
			d.at<V3>(kNormal) = n;
			d.at<const RE::BGSTextureSet*>(kTexSet) = g_runTS;
			d.at<const RE::BGSTextureSet*>(kTexSet2) = nullptr;
			// the streak texture is about 26% of the decal wide, so size the box to the run length
			d.at<float>(kWidth) = std::max(L * 1.15f, runWidth * 3.8f * s.widthScale);
			(void)side;
			AimFrame(d, n * -1.f, along);
			d.at<std::uint64_t>(kNode) = 0;
			auto* av = new (&d.at<RE::NiPointer<RE::NiAVObject>>(kAvObj)) RE::NiPointer<RE::NiAVObject>(b.geom.get());
			const bool ok = g_addDecal(RE::BGSDecalManager::GetSingleton(), &d);
			av->~NiPointer();
			++b.decals;
			Dbg("streak {} on '{}': len {:.2f} width {:.2f} -> {}", b.decals, b.geom->name.c_str(), L, d.at<float>(kWidth), ok);
		}


		// ================= the red sheet (TTWVR / Overgrowth style) =================
		// Every wounded body piece gets a copy of itself laid over it, skinned to the same bones, whose
		// colour is blood and whose transparency is a mask in the piece's own UV space. Nothing shows
		// until a wound or a run clears the mask; then the blood is simply there, glued to the skin.
		constexpr int kSheetN = 1024;


		std::array<bool, 48> g_slotUsed{};
		std::unordered_map<const void*, std::string> g_placeholderOwner;   // engine texture -> the placeholder it is ours for (see PlaceholderThere)
		void ReleasePlaceholder(const RE::NiPointer<RE::NiTexture>& a_h)
		{
			auto* st = a_h ? netimmerse_cast<RE::NiSourceTexture*>(a_h.get()) : nullptr;
			if (st && st->rendererTexture) g_placeholderOwner.erase(st->rendererTexture);
		}

		struct Sheet
		{
			RE::NiPointer<RE::NiAVObject>       overlay;
			RE::NiPointer<RE::NiTexture>        holder;
			REX::W32::ID3D11Texture2D*          tex = nullptr;
			REX::W32::ID3D11ShaderResourceView* srv = nullptr;
			std::vector<std::uint8_t>           rgba;
			// wound depth: our own normal map (blood is a smooth film; cuts and punctures are grooves/holes)
			RE::NiPointer<RE::NiTexture>        nholder;
			REX::W32::ID3D11Texture2D*          ntex = nullptr;
			REX::W32::ID3D11ShaderResourceView* nsrv = nullptr;
			std::vector<std::uint8_t>           nrm;
			int                                 nx0 = kSheetN, ny0 = kSheetN, nx1 = -1, ny1 = -1;
			// wound layer: a second copy whose texture alpha = how deep the wound is (drawn by our shader)
			RE::NiPointer<RE::NiAVObject>       wover;
			RE::NiPointer<RE::NiTexture>        wholder;
			REX::W32::ID3D11Texture2D*          wtex = nullptr;
			REX::W32::ID3D11ShaderResourceView* wsrv = nullptr;
			std::vector<std::uint8_t>           wnd;
			int                                 wx0 = kSheetN, wy0 = kSheetN, wx1 = -1, wy1 = -1;
			int                                 slot = -1;
			int                                 kind = 0;
			int                                 dx0 = kSheetN, dy0 = kSheetN, dx1 = -1, dy1 = -1;
			bool                                dyn = false;
			bool                                partLogged = false;
			bool                                noTrench = false;     // the cut being painted is open for real: no painted depth
			std::uint32_t                       scarsDone = 0;        // how many of the person's scars were looked at for this piece
			bool                                woundTried = false;   // the wound layer is laid the first time a wound gets depth
			// fading (PlayerBlood.inl): what of the layer has ever been painted, when blood last landed, how far it has faded
			int                                 ux0 = kSheetN, uy0 = kSheetN, ux1 = -1, uy1 = -1;
			float                               bloodAt = -1.f;       // g_time of the last fresh blood (-1: none yet, scars only)
			float                               faded = 0.f;          // 0..1 of the way to clean, since that blood
			float                               applied = 0.f;        // of which this much has been painted into the layer
			float                               passM = 1.f;          // the pass under way multiplies alpha by this
			int                                 passRow = -1;         // the next row of that pass (-1: none under way)
			bool                                fadeDirty = false;    // what is being uploaded is fading, not fresh blood
			bool                                scarDirty = false;    // ... or scars
			std::vector<std::uint8_t>           keep;                 // texels of scars: never faded (empty: none)
			~Sheet()
			{
				if (overlay && overlay->parent)
					overlay->parent->DetachChild(overlay.get());
				if (wover && wover->parent)
					wover->parent->DetachChild(wover.get());
				if (slot >= 0) { WoundShader::SetWoundTexture(slot, nullptr); g_slotUsed[slot] = false; }
				ReleasePlaceholder(holder);
				ReleasePlaceholder(nholder);
				ReleasePlaceholder(wholder);
				if (wsrv) wsrv->Release();
				if (wtex) wtex->Release();
				if (srv) srv->Release();
				if (tex) tex->Release();
				if (nsrv) nsrv->Release();
				if (ntex) ntex->Release();
			}
		};
		Body::~Body() = default;

		void ConstructAlpha(RE::NiAlphaProperty* a)
		{
			using ctor_t = void* (*)(void*);
			static REL::Relocation<ctor_t> niPropertyCtor{ REL::ID(70524) };
			std::memset(static_cast<void*>(a), 0, 0x38);
			niPropertyCtor(a);
			*reinterpret_cast<std::uintptr_t*>(a) = RE::VTABLE_NiAlphaProperty[0].address();
			// blend src alpha / inv src alpha + alpha test (greater than 8)
			*reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uint8_t*>(a) + 0x30) = 0x00ED | 0x0200 | 0x1000;
			*(reinterpret_cast<std::uint8_t*>(a) + 0x32) = 8;
		}

		// a 1024x1024 RGBA buffer filled with one colour (a 32-bit fill: the byte loops cost about 4 ms a buffer)
		void FillRGBA(std::vector<std::uint8_t>& a_buf, std::uint8_t r, std::uint8_t g, std::uint8_t b, std::uint8_t a)
		{
			a_buf.resize(std::size_t(kSheetN) * kSheetN * 4);
			const std::uint32_t px = std::uint32_t(r) | std::uint32_t(g) << 8 | std::uint32_t(b) << 16 | std::uint32_t(a) << 24;
			std::fill_n(reinterpret_cast<std::uint32_t*>(a_buf.data()), std::size_t(kSheetN) * kSheetN, px);
		}

		bool MakeSheetTexture(const std::uint8_t* init, REX::W32::ID3D11Texture2D*& tex, REX::W32::ID3D11ShaderResourceView*& srv)
		{
			auto* dev = RE::BSGraphics::Renderer::GetDevice();
			if (!dev) return false;
			REX::W32::D3D11_TEXTURE2D_DESC td{};
			td.width = td.height = kSheetN;
			td.mipLevels = 1;
			td.arraySize = 1;
			td.format = REX::W32::DXGI_FORMAT_R8G8B8A8_UNORM;
			td.sampleDesc.count = 1;
			td.usage = REX::W32::D3D11_USAGE_DEFAULT;
			td.bindFlags = REX::W32::D3D11_BIND_SHADER_RESOURCE;
			REX::W32::D3D11_SUBRESOURCE_DATA sd{};
			sd.sysMem = init;
			sd.sysMemPitch = kSheetN * 4;
			if (dev->CreateTexture2D(&td, &sd, &tex) < 0 || !tex) return false;
			if (dev->CreateShaderResourceView(tex, nullptr, &srv) < 0 || !srv) return false;
			return true;
		}

		// Blood layers made ahead, in frames with time to spare: a buffer filled and its texture made from it. Each is
		// fresh, never used by a layer before, so a layer that takes one starts exactly as a new one would.
		struct TexStock
		{
			std::vector<std::uint8_t>           buf;
			REX::W32::ID3D11Texture2D*          tex = nullptr;
			REX::W32::ID3D11ShaderResourceView* srv = nullptr;
		};
		std::vector<TexStock> g_maskStock;   // red blood masks (kRed, clear)
		std::vector<TexStock> g_nrmStock;    // flat wound normal maps
		bool TakeStock(std::vector<TexStock>& a_stock, std::vector<std::uint8_t>& buf, REX::W32::ID3D11Texture2D*& tex, REX::W32::ID3D11ShaderResourceView*& srv)
		{
			if (a_stock.empty()) return false;
			auto& t = a_stock.back();
			buf = std::move(t.buf);
			tex = t.tex;
			srv = t.srv;
			a_stock.pop_back();
			return true;
		}
		void FillStock()
		{
			if (FrameLeft() < 4.0) return;   // one a frame, only with time to spare
			TexStock t;
			std::vector<TexStock>* to = nullptr;
			if (g_maskStock.size() < 2 && !s.sheetDebugFill) {
				FillRGBA(t.buf, kLook[kRed].r, kLook[kRed].g, kLook[kRed].b, 0);
				to = &g_maskStock;
			} else if (s.woundDepth && g_nrmStock.size() < 2) {
				FillRGBA(t.buf, 128, 128, 255, 110);
				to = &g_nrmStock;
			} else
				return;
			if (MakeSheetTexture(t.buf.data(), t.tex, t.srv)) to->push_back(std::move(t));
			else {
				if (t.srv) t.srv->Release();
				if (t.tex) t.tex->Release();
			}
		}

		// ---- the placeholder files (textures\RealBlood\Masks\m00-m47, n00-n47, w00-w47.dds) ----
		// A blood layer takes the engine's own texture for a placeholder file and puts ours in its place. When the file
		// is missing (only RealBlood.dll was installed, or an update replaced the full download), the engine still hands
		// back a texture, but one it shares with every other missing texture: putting ours into that turned bodies and
		// whatever else used it purple, blue and white (0.9.40 and 0.9.41, reports on Nexus). Now the file must really be
		// there, and no two placeholders may share the engine's texture; otherwise there is no layer (plain decals).
		bool g_dataMissing = false;   // Real Blood.esp or its placeholder textures are not installed: no blood layers
		std::unordered_map<std::string, bool> g_placeholderThere;
		bool PlaceholderThere(const char* a_path)
		{
			auto [it, fresh] = g_placeholderThere.try_emplace(a_path, false);
			if (fresh) {
				RE::BSResourceNiBinaryStream f(a_path);
				it->second = f.good();
				if (!it->second) spdlog::warn("textures: {} is not installed - no blood layer uses it (install the full Real Blood download)", a_path);
			}
			return it->second;
		}
		// the engine texture for a placeholder is its own, not one shared with another placeholder or a missing file
		bool OwnPlaceholder(const char* a_path, const void* a_rtex)
		{
			if (!a_rtex) return false;
			auto [it, fresh] = g_placeholderOwner.try_emplace(a_rtex, a_path);
			if (fresh || it->second == a_path) return true;
			spdlog::warn("textures: {} came back as the same engine texture as {} (a missing file?) - no blood layer uses it", a_path, it->second);
			return false;
		}

		// load a placeholder texture through the engine and swap its GPU texture for one of ours
		// (a_made: tex and srv are already made, from the stock)
		bool SwapInTexture(const char* path, const std::uint8_t* init, RE::NiPointer<RE::NiTexture>& holder,
			REX::W32::ID3D11Texture2D*& tex, REX::W32::ID3D11ShaderResourceView*& srv, bool a_made = false)
		{
			if (g_dataMissing || !PlaceholderThere(path)) return false;
			RE::BSShaderManager::GetTexture(path, true, holder, false);
			auto* st = holder ? netimmerse_cast<RE::NiSourceTexture*>(holder.get()) : nullptr;
			auto* rtex = st ? reinterpret_cast<RE::NiTexture::RendererData*>(st->rendererTexture) : nullptr;
			auto* dev = RE::BSGraphics::Renderer::GetDevice();
			if (!rtex || !dev || !OwnPlaceholder(path, rtex)) { holder.reset(); return false; }
			if (a_made && tex && srv) {
				if (rtex->resourceView) reinterpret_cast<REX::W32::ID3D11ShaderResourceView*>(rtex->resourceView)->Release();
				if (rtex->texture) reinterpret_cast<REX::W32::ID3D11Texture2D*>(rtex->texture)->Release();
				tex->AddRef();
				srv->AddRef();
				rtex->texture = reinterpret_cast<decltype(rtex->texture)>(tex);
				rtex->resourceView = reinterpret_cast<decltype(rtex->resourceView)>(srv);
				rtex->width = kSheetN;
				rtex->height = kSheetN;
				return true;
			}
			REX::W32::D3D11_TEXTURE2D_DESC td{};
			td.width = td.height = kSheetN;
			td.mipLevels = 1;
			td.arraySize = 1;
			td.format = REX::W32::DXGI_FORMAT_R8G8B8A8_UNORM;
			td.sampleDesc.count = 1;
			td.usage = REX::W32::D3D11_USAGE_DEFAULT;
			td.bindFlags = REX::W32::D3D11_BIND_SHADER_RESOURCE;
			REX::W32::D3D11_SUBRESOURCE_DATA sd{};
			sd.sysMem = init;
			sd.sysMemPitch = kSheetN * 4;
			if (dev->CreateTexture2D(&td, &sd, &tex) < 0 || !tex) return false;
			if (dev->CreateShaderResourceView(tex, nullptr, &srv) < 0 || !srv) return false;
			if (rtex->resourceView) reinterpret_cast<REX::W32::ID3D11ShaderResourceView*>(rtex->resourceView)->Release();
			if (rtex->texture) reinterpret_cast<REX::W32::ID3D11Texture2D*>(rtex->texture)->Release();
			tex->AddRef();
			srv->AddRef();
			rtex->texture = reinterpret_cast<decltype(rtex->texture)>(tex);
			rtex->resourceView = reinterpret_cast<decltype(rtex->resourceView)>(srv);
			rtex->width = kSheetN;
			rtex->height = kSheetN;
			return true;
		}


		// The wound layer: same piece, same bones, drawn after the blood. Its texture's alpha is the wound's
		// depth (0 = no wound). The game draws it like any see-through layer; our shader takes over the draw
		// and turns that depth into a real-looking hole or gash.
		// the wound depth buffer (alpha = depth), dark wound colour underneath
		void AllocWoundDepth(Sheet& sh)
		{
			const auto& w = kLook[sh.kind].wound;
			FillRGBA(sh.wnd, std::uint8_t(w[0]), std::uint8_t(w[1]), std::uint8_t(w[2]), 0);
		}

		// pieces a blood layer must never be laid over. The layer starts as the engine's own copy of the piece, and
		// copying a glow-map piece (Storm and Flame Atronachs, glowing armour) can call an empty function in the
		// engine and crash the game (a player's report on 0.9.29: RIP 0 inside the copy, a Storm Atronach nearby).
		// Landscape, trees, LOD, eyes and clouds are not body pieces at all. These keep the plain decals.
		bool LayerSafe(RE::BSTriShape* src, RE::BSLightingShaderProperty* prop, RE::BSLightingShaderMaterialBase* mat)
		{
			using Ft = RE::BSShaderMaterial::Feature;
			const auto f = mat->GetFeature();
			const char* why = nullptr;
			switch (f) {
			case Ft::kGlowMap: why = "it has a glow map"; break;
			case Ft::kMultiTexLand: case Ft::kLODLand: case Ft::kMultilayerParallax: case Ft::kTreeAnim:
			case Ft::kMultiIndexTriShapeSnow: case Ft::kLODObjectsHD: case Ft::kEye: case Ft::kCloud:
			case Ft::kLODLandNoise: case Ft::kMultiTexLandLODBlend: case Ft::kUnknown: case Ft::kNone:
				why = "its material is not a body or clothing one"; break;
			default: break;
			}
			if (!why && prop->flags.any(RE::BSShaderProperty::EShaderPropertyFlag::kGlowMap))
				why = "it has a glow map";
			if (!why) return true;
			Dbg("sheet: no blood layer on '{}' - {} (material feature {})", src->name.c_str() ? src->name.c_str() : "?", why, int(f));
			return false;
		}

		void CreateWoundLayer(Body& b, Sheet& sh, RE::BSLightingShaderProperty* srcProp, RE::BSLightingShaderMaterialBase* srcMat)
		{
			auto* src = b.geom.get();
			auto* parent = src ? src->parent : nullptr;
			if (!parent || !s.woundDepth) return;
			sh.woundTried = true;
			char wpath[96];
			std::snprintf(wpath, sizeof(wpath), "textures\\RealBlood\\Masks\\w%02d.dds", sh.slot);
			if (sh.wnd.empty()) AllocWoundDepth(sh);   // (normally already there, holding the depth written so far)
			if (!SwapInTexture(wpath, sh.wnd.data(), sh.wholder, sh.wtex, sh.wsrv)) {
				sh.wnd.clear();
				Dbg("wound layer: placeholder {} missing", wpath);
				return;
			}
			auto* wst = netimmerse_cast<RE::NiSourceTexture*>(sh.wholder.get());
			auto* obj = src->Clone();
			auto* clone = obj ? obj->AsTriShape() : nullptr;
			if (!clone || !wst) { sh.wnd.clear(); return; }
			RE::NiPointer<RE::NiAVObject> keep(obj);
			auto& crd = clone->GetGeometryRuntimeData();
			auto* prop = netimmerse_cast<RE::BSLightingShaderProperty*>(crd.properties[RE::BSGeometry::States::kEffect].get());
			if (!prop || prop == srcProp) { sh.wnd.clear(); return; }
			auto* mat = RE::BSLightingShaderMaterialBase::CreateMaterial(RE::BSShaderMaterial::Feature::kDefault);
			auto* ts = RE::BSShaderTextureSet::Create();
			if (!mat || !ts) { sh.wnd.clear(); return; }
			ts->SetTexturePath(RE::BSTextureSet::Texture::kDiffuse, wpath);
			if (srcMat->textureSet)
				if (auto* n = srcMat->textureSet->GetTexturePath(RE::BSTextureSet::Texture::kNormal))
					ts->SetTexturePath(RE::BSTextureSet::Texture::kNormal, n);
			mat->OnLoadTextureSet(0, ts);
			mat->materialAlpha = 1.f;
			prop->SetMaterial(mat, true);
			using F = RE::BSShaderProperty::EShaderPropertyFlag8;
			for (auto f : { F::kFace, F::kFaceGenRGBTint, F::kHairTint, F::kSpecular, F::kCastShadows, F::kEnvMap, F::kEyeReflect, F::kGlowMap,
					 F::kParallax, F::kParallaxOcclusion, F::kMultiLayerParallax, F::kSoftLighting, F::kRimLighting, F::kBackLighting,
					 F::kRefraction, F::kRefractionFalloff, F::kExternalEmittance, F::kMultipleTextures, F::kProjectedUV,
					 F::kMultiTextureLandscape, F::kEnvmapLightFade, F::kAnisotropicLighting, F::kSnow, F::kTreeAnim, F::kVertexColors,
					 F::kVertexAlpha, F::kOwnEmit, F::kWeaponBlood })
				prop->SetFlags(f, false);
			prop->SetFlags(F::kDecal, true);
			prop->SetFlags(F::kDynamicDecal, true);
			prop->SetupGeometry(clone);
			prop->FinishSetupGeometry(clone);
			auto* m2 = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material);
			if (!m2) { sh.wnd.clear(); return; }
			if (!m2->normalTexture) {
				RE::NiPointer<RE::NiTexture> flat;
				RE::BSShaderManager::GetTexture("textures\\RealBlood\\Masks\\flat_n.dds", true, flat, false);
				if (auto* fs = flat ? netimmerse_cast<RE::NiSourceTexture*>(flat.get()) : nullptr)
					m2->normalTexture = RE::NiPointer<RE::NiSourceTexture>(fs);
				if (!m2->normalTexture) { sh.wnd.clear(); return; }
			}
			if (m2->diffuseTexture.get() != wst) m2->diffuseTexture = RE::NiPointer<RE::NiSourceTexture>(wst);
			auto* ap = static_cast<RE::NiAlphaProperty*>(RE::malloc(0x38));
			ConstructAlpha(ap);
			crd.properties[RE::BSGeometry::States::kProperty] = RE::NiPointer<RE::NiProperty>(ap);
			clone->name = RE::BSFixedString("RealBlood Wound");
			parent->AttachChild(clone, true);
			RE::NiUpdateData ud{};
			clone->Update(ud);
			sh.wover = keep;
			WoundShader::SetWoundTexture(sh.slot, sh.wsrv);
			Dbg("wound layer: laid over '{}' (shader {})", src->name.c_str(), WoundShader::Active() ? "on" : "off - flat dark wounds");
		}

		// The wound layer is a second copy of the piece drawn with the wound shader. Most pieces only ever carry
		// blood (stump caps, clothes the runs cross), so the copy is only made once a wound on it gets depth:
		// a cut-up body drew two copies of every bloody piece, half of them showing nothing.
		void EnsureWoundLayer(Body& b)
		{
			auto* sh = b.sheet.get();
			if (!sh || sh->wover || sh->woundTried || sh->wnd.empty() || sh->wx1 < sh->wx0 || !b.geom) return;
			auto* srcProp = netimmerse_cast<RE::BSLightingShaderProperty*>(b.geom->GetGeometryRuntimeData().properties[RE::BSGeometry::States::kEffect].get());
			auto* srcMat = srcProp ? static_cast<RE::BSLightingShaderMaterialBase*>(srcProp->material) : nullptr;
			if (!srcProp || !srcMat || !LayerSafe(b.geom.get(), srcProp, srcMat)) { sh->woundTried = true; return; }
			CreateWoundLayer(b, *sh, srcProp, srcMat);
		}

		// Blood layers of pieces nobody has bled on for a while: the body's simulation is dropped (it no longer
		// counts against uMaxBodies) but its layer stays on the piece. A new wound there takes it back.
		bool g_noSlot = false;   // the last CreateSheet failed only because every layer slot was taken
		struct Frozen { RE::NiPointer<RE::BSTriShape> geom; std::unique_ptr<Sheet> sheet; float t; };
		std::unordered_map<RE::BSTriShape*, Frozen> g_frozen;

		// all 48 layer slots are taken: the frozen layer farthest from the player gives its slot up
		bool FreeFrozenSlot()
		{
			if (g_frozen.empty()) return false;
			V3 me{};
			if (auto* pc = RE::PlayerCharacter::GetSingleton()) me = P3(pc->GetPosition());
			auto worst = g_frozen.end();
			float wd = -1.f;
			for (auto it = g_frozen.begin(); it != g_frozen.end(); ++it) {
				auto* g = it->second.geom.get();
				float d = g && g->parent ? len(P3(g->worldBound.center) - me) : 1e9f;
				if (it->second.sheet && it->second.sheet->scarsDone > 0) d *= 0.001f;   // someone's scars: the last to go
				if (d > wd) { wd = d; worst = it; }
			}
			if (worst == g_frozen.end()) return false;
			Dbg("sheet: all layer slots taken - the blood layer on '{}' ({:.0f} units away) gives its slot up",
				worst->second.geom ? worst->second.geom->name.c_str() : "?", wd);
			g_frozen.erase(worst);
			return true;
		}

		bool CreateSheet(Body& b)
		{
			auto* src = b.geom.get();
			auto* parent = src ? src->parent : nullptr;
			if (!parent || b.uv.empty() || !b.uvOK)
				return false;
			const bool dyn = src->AsDynamicTriShape() != nullptr;
			int slot = -1;
			for (int tries = 0; tries < 2 && slot < 0; ++tries) {
				for (int i = 0; i < int(g_slotUsed.size()); ++i)
					if (!g_slotUsed[i]) { slot = i; break; }
				if (slot < 0 && !FreeFrozenSlot()) break;
			}
			if (slot < 0) {
				g_noSlot = true;
				return false;
			}
			auto& srd = src->GetGeometryRuntimeData();
			auto* srcProp = netimmerse_cast<RE::BSLightingShaderProperty*>(srd.properties[RE::BSGeometry::States::kEffect].get());
			auto* srcMat = srcProp ? static_cast<RE::BSLightingShaderMaterialBase*>(srcProp->material) : nullptr;
			if (!srcProp || !srcMat || !LayerSafe(src, srcProp, srcMat))
				return false;

			// 1) the mask texture: an engine texture loaded from a placeholder file of our own, whose GPU
			//    texture we swap for a 1024x1024 one we write ourselves
			char path[96];
			std::snprintf(path, sizeof(path), "textures\\RealBlood\\Masks\\m%02d.dds", slot);
			if (g_dataMissing || !PlaceholderThere(path))
				return false;
			RE::NiPointer<RE::NiTexture> holder;
			RE::BSShaderManager::GetTexture(path, true, holder, false);
			auto* st = holder ? netimmerse_cast<RE::NiSourceTexture*>(holder.get()) : nullptr;
			auto* rtex = st ? reinterpret_cast<RE::NiTexture::RendererData*>(st->rendererTexture) : nullptr;
			if (!rtex || !OwnPlaceholder(path, rtex)) {
				Dbg("sheet: could not load placeholder {}", path);
				return false;
			}
			auto* dev = RE::BSGraphics::Renderer::GetDevice();
			if (!dev)
				return false;
			using SClock = std::chrono::steady_clock;
			const auto tS0 = SClock::now();
			auto sh = std::make_unique<Sheet>();
			sh->kind = b.kind;
			const bool stocked = b.kind == kRed && !s.sheetDebugFill && TakeStock(g_maskStock, sh->rgba, sh->tex, sh->srv);
			if (!stocked) {
				FillRGBA(sh->rgba, s.sheetDebugFill ? 255 : kLook[b.kind].r, kLook[b.kind].g, kLook[b.kind].b, s.sheetDebugFill ? 255 : 0);
				if (!MakeSheetTexture(sh->rgba.data(), sh->tex, sh->srv))
					return false;
			}
			// hand our texture to the engine texture (it keeps its own reference)
			if (rtex->resourceView) reinterpret_cast<REX::W32::ID3D11ShaderResourceView*>(rtex->resourceView)->Release();
			if (rtex->texture) reinterpret_cast<REX::W32::ID3D11Texture2D*>(rtex->texture)->Release();
			sh->tex->AddRef();
			sh->srv->AddRef();
			rtex->texture = reinterpret_cast<decltype(rtex->texture)>(sh->tex);
			rtex->resourceView = reinterpret_cast<decltype(rtex->resourceView)>(sh->srv);
			rtex->width = kSheetN;
			rtex->height = kSheetN;
			sh->holder = holder;
			sh->slot = slot;
			char npath[96];
			std::snprintf(npath, sizeof(npath), "textures\\RealBlood\\Masks\\n%02d.dds", slot);
			bool ownNormal = false;
			bool nStocked = false;
			if (s.woundDepth) {
				nStocked = TakeStock(g_nrmStock, sh->nrm, sh->ntex, sh->nsrv);
				if (!nStocked) FillRGBA(sh->nrm, 128, 128, 255, 110);
				ownNormal = SwapInTexture(npath, sh->nrm.data(), sh->nholder, sh->ntex, sh->nsrv, nStocked);
				if (!ownNormal) { sh->nrm.clear(); Dbg("sheet: no wound-depth normal map (placeholder {} missing?)", npath); }
			}
			const auto tS1 = SClock::now();

			// 2) the copy of the body piece
			auto* cloneObj = src->Clone();
			auto* clone = cloneObj ? cloneObj->AsTriShape() : nullptr;
			if (!clone) {
				Dbg("sheet: could not copy '{}'", src->name.c_str());
				return false;
			}
			RE::NiPointer<RE::NiAVObject> keep(cloneObj);
			auto& crd = clone->GetGeometryRuntimeData();
			auto* prop = netimmerse_cast<RE::BSLightingShaderProperty*>(crd.properties[RE::BSGeometry::States::kEffect].get());
			if (!prop || prop == srcProp) {
				Dbg("sheet: the copy of '{}' shares its shader - not touching it", src->name.c_str());
				return false;
			}
			// 3) a plain lit material: diffuse = the mask texture, normals = the piece's own normal map
			auto* mat = RE::BSLightingShaderMaterialBase::CreateMaterial(RE::BSShaderMaterial::Feature::kDefault);
			auto* ts = RE::BSShaderTextureSet::Create();
			if (!mat || !ts)
				return false;
			ts->SetTexturePath(RE::BSTextureSet::Texture::kDiffuse, path);
			if (ownNormal)
				ts->SetTexturePath(RE::BSTextureSet::Texture::kNormal, npath);
			else if (srcMat->textureSet) {
				if (auto* n = srcMat->textureSet->GetTexturePath(RE::BSTextureSet::Texture::kNormal))
					ts->SetTexturePath(RE::BSTextureSet::Texture::kNormal, n);
			}
			mat->OnLoadTextureSet(0, ts);
			mat->specularColor = { 1.f, 0.9f, 0.9f };
			mat->specularPower = 28.f;        // wet, not plastic (the spec mask in the normal alpha says where)
			mat->specularColorScale = 0.55f;
			mat->materialAlpha = 1.f;
			prop->SetMaterial(mat, true);
			using F = RE::BSShaderProperty::EShaderPropertyFlag8;
			prop->SetFlags(F::kFace, false);
			prop->SetFlags(F::kFaceGenRGBTint, false);
			prop->SetFlags(F::kHairTint, false);
			prop->SetFlags(F::kSpecular, true);
			prop->SetFlags(F::kDecal, true);
			prop->SetFlags(F::kDynamicDecal, true);
			prop->SetFlags(F::kCastShadows, false);
			// the plain material has none of these textures: leaving the flags on makes the shader read
			// texture slots that do not exist (crash on an iron helmet's environment map)
			for (auto f : { F::kEnvMap, F::kEyeReflect, F::kGlowMap, F::kParallax, F::kParallaxOcclusion, F::kMultiLayerParallax,
					 F::kSoftLighting, F::kRimLighting, F::kBackLighting, F::kRefraction, F::kRefractionFalloff, F::kExternalEmittance,
					 F::kMultipleTextures, F::kProjectedUV, F::kMultiTextureLandscape, F::kEnvmapLightFade, F::kAnisotropicLighting,
					 F::kSnow, F::kTreeAnim, F::kVertexColors, F::kVertexAlpha, F::kOwnEmit, F::kWeaponBlood })
				prop->SetFlags(f, false);
			prop->SetupGeometry(clone);
			prop->FinishSetupGeometry(clone);
			if (auto* m2 = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material); m2 && !m2->normalTexture) {
				RE::NiPointer<RE::NiTexture> flat;
				RE::BSShaderManager::GetTexture("textures\\RealBlood\\Masks\\flat_n.dds", true, flat, false);
				if (auto* fs = flat ? netimmerse_cast<RE::NiSourceTexture*>(flat.get()) : nullptr)
					m2->normalTexture = RE::NiPointer<RE::NiSourceTexture>(fs);
				Dbg("sheet: '{}' had no normal map - flat one used ({})", src->name.c_str(), m2->normalTexture != nullptr);
				if (!m2->normalTexture)
					return false;
			}
			if (auto* m2 = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material); ownNormal && m2) {
				auto* ns = netimmerse_cast<RE::NiSourceTexture*>(sh->nholder.get());
				if (ns && m2->normalTexture.get() != ns) { m2->normalTexture = RE::NiPointer<RE::NiSourceTexture>(ns); Dbg("sheet: normal set by hand"); }
			}
			if (auto* m2 = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material); m2 && m2->diffuseTexture.get() != st) {
				m2->diffuseTexture = RE::NiPointer<RE::NiSourceTexture>(st);
				Dbg("sheet: diffuse set by hand");
			}
			// 4) see-through where the mask is clear
			auto* ap = static_cast<RE::NiAlphaProperty*>(RE::malloc(0x38));
			ConstructAlpha(ap);
			crd.properties[RE::BSGeometry::States::kProperty] = RE::NiPointer<RE::NiProperty>(ap);
			clone->name = RE::BSFixedString("RealBlood Sheet");
			parent->AttachChild(clone, true);
			RE::NiUpdateData ud{};
			clone->Update(ud);
			sh->overlay = keep;
			sh->dyn = dyn;
			// (the wound depth buffer is made by WoundPixel, when a wound first gets depth; the wound layer itself by
			// EnsureWoundLayer)
			g_slotUsed[slot] = true;
			{
				const auto tS2 = SClock::now();
				const double tex = std::chrono::duration<double, std::milli>(tS1 - tS0).count(), cpy = std::chrono::duration<double, std::milli>(tS2 - tS1).count();
				if (tex + cpy > 2.0)
					spdlog::info("perf: blood layer for '{}' took {:.1f} ms (buffers and textures {:.1f}{}, copy of the piece {:.1f})",
						src->name.c_str(), tex + cpy, tex, stocked ? ", made ahead" : "", cpy);
			}
			b.sheet = std::move(sh);
			Dbg("sheet: red layer laid over '{}' (mask slot {})", src->name.c_str(), slot);
			{
				auto* m3 = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material);
				auto* dt = m3 ? m3->diffuseTexture.get() : nullptr;
				auto* rt3 = dt ? reinterpret_cast<RE::NiTexture::RendererData*>(dt->rendererTexture) : nullptr;
				auto* csk = crd.skinInstance.get();
				auto* ssk = srd.skinInstance.get();
				Dbg("  check: material feature {} (was {}), diffuse is ours {}, srv is ours {}, alpha {:04X}, parent '{}', hidden {}",
					m3 ? int(m3->GetFeature()) : -1, int(srcMat->GetFeature()), dt == st,
					rt3 && reinterpret_cast<void*>(rt3->resourceView) == reinterpret_cast<void*>(b.sheet->srv),
					*reinterpret_cast<std::uint16_t*>(reinterpret_cast<std::uint8_t*>(ap) + 0x30), parent->name.c_str(), clone->GetFlags().any(RE::NiAVObject::Flag::kHidden));
				Dbg("  check: same vertex buffer {}, skin copied {}, same first bone {}, bound src ({:.0f} {:.0f} {:.0f} r{:.0f}) copy ({:.0f} {:.0f} {:.0f} r{:.0f}), shader flags {:016X}",
					crd.rendererData == srd.rendererData, csk != ssk, csk && ssk && csk->bones && ssk->bones && csk->bones[0] == ssk->bones[0],
					src->worldBound.center.x, src->worldBound.center.y, src->worldBound.center.z, src->worldBound.radius,
					clone->worldBound.center.x, clone->worldBound.center.y, clone->worldBound.center.z, clone->worldBound.radius,
					*reinterpret_cast<std::uint64_t*>(&prop->flags));
			}
			return true;
		}

		std::array<float, 2> UVAt(const Body& b, std::int32_t tri, const V3& bc)
		{
			const auto& a = b.uv[b.mesh.idx[tri * 3]];
			const auto& c = b.uv[b.mesh.idx[tri * 3 + 1]];
			const auto& d = b.uv[b.mesh.idx[tri * 3 + 2]];
			return { a[0] * bc.x + c[0] * bc.y + d[0] * bc.z, a[1] * bc.x + c[1] * bc.y + d[1] * bc.z };
		}

		// game units per UV unit around a triangle (rest pose)
		float UnitsPerUV(const Body& b, std::int32_t tri)
		{
			const auto i0 = b.mesh.idx[tri * 3], i1 = b.mesh.idx[tri * 3 + 1], i2 = b.mesh.idx[tri * 3 + 2];
			const float a3 = len(cross(b.rest[i1] - b.rest[i0], b.rest[i2] - b.rest[i0]));
			const float u1 = b.uv[i1][0] - b.uv[i0][0], v1 = b.uv[i1][1] - b.uv[i0][1];
			const float u2 = b.uv[i2][0] - b.uv[i0][0], v2 = b.uv[i2][1] - b.uv[i0][1];
			const float a2 = std::fabs(u1 * v2 - u2 * v1);
			return a2 > 1e-10f ? std::sqrt(a3 / a2) : 0.f;
		}

		// clears the mask along a stroke (a capsule in UV space), soft-edged
		// write wound depth (0..1 of the full depth) into the wound layer
		void WoundPixel(Sheet& sh, int x, int y, float depth)
		{
			if (sh.wnd.empty()) {
				// made when a wound first gets depth, not with every blood layer (a 4 MB buffer most layers never used)
				if (!s.woundDepth || sh.woundTried || depth * 255.f < 1.f) return;
				AllocWoundDepth(sh);
			}
			auto* q = &sh.wnd[(std::size_t(y) * kSheetN + x) * 4];
			const auto v = std::uint8_t(std::clamp(depth, 0.f, 1.f) * 255.f);
			if (v <= q[3]) return;
			q[3] = v;
			sh.wx0 = std::min(sh.wx0, x); sh.wy0 = std::min(sh.wy0, y);
			sh.wx1 = std::max(sh.wx1, x); sh.wy1 = std::max(sh.wy1, y);
		}

		// tilt the normal at a pixel: (ox, oy) = outward direction on the texture, slope = how steep
		void DepthPixel(Sheet& sh, int x, int y, float ox, float oy, float slope)
		{
			const float g = s.flipGreen ? 1.f : -1.f;
			float nx = -ox * slope, ny = g * oy * slope, nz = 1.f;
			const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
			nx /= l; ny /= l; nz /= l;
			auto* q = &sh.nrm[(std::size_t(y) * kSheetN + x) * 4];
			// keep the steeper of what is there and the new wall (overlapping cuts)
			const float old = std::hypot(q[0] / 127.5f - 1.f, q[1] / 127.5f - 1.f);
			if (std::hypot(nx, ny) < old) return;
			q[0] = std::uint8_t(std::clamp(nx * 127.5f + 127.5f, 0.f, 255.f));
			q[1] = std::uint8_t(std::clamp(ny * 127.5f + 127.5f, 0.f, 255.f));
			q[2] = std::uint8_t(std::clamp(nz * 127.5f + 127.5f, 0.f, 255.f));
			sh.nx0 = std::min(sh.nx0, x); sh.ny0 = std::min(sh.ny0, y);
			sh.nx1 = std::max(sh.nx1, x); sh.ny1 = std::max(sh.ny1, y);
		}

		// an arrow / bolt / stab hole: a round crater with a blood ring
		void PaintCrater(Body& b, std::int32_t tri, const V3& bc, float radiusUnits)
		{
			auto* sh = b.sheet.get();
			if (!sh) { b.pendingCraters.push_back({ tri, bc, radiusUnits }); b.wantSheet = true; return; }
			const float k = UnitsPerUV(b, tri);
			if (k <= 0.f) return;
			const auto uv = UVAt(b, tri, bc);
			const float N = float(kSheetN);
			const float cx = (uv[0] - std::floor(uv[0])) * N, cy = (uv[1] - std::floor(uv[1])) * N;
			const float R = std::max(1.5f, radiusUnits / k * N), Rb = R * 1.7f;
			if (Rb > 250.f) return;
			const int x0 = std::max(0, int(cx - Rb - 1)), x1 = std::min(kSheetN - 1, int(cx + Rb + 1));
			const int y0 = std::max(0, int(cy - Rb - 1)), y1 = std::min(kSheetN - 1, int(cy + Rb + 1));
			for (int y = y0; y <= y1; ++y)
				for (int x = x0; x <= x1; ++x) {
					const float dx = x + 0.5f - cx, dy = y + 0.5f - cy, d = std::sqrt(dx * dx + dy * dy);
					const float a = std::clamp(Rb + 0.75f - d, 0.f, 1.f);
					if (a <= 0.f) continue;
					auto* q = &sh->rgba[(std::size_t(y) * kSheetN + x) * 4];
					q[0] = std::uint8_t(q[0] + (kLook[b.kind].r - q[0]) * a);
					q[1] = std::uint8_t(q[1] + (kLook[b.kind].g - q[1]) * a);
					q[2] = std::uint8_t(q[2] + (kLook[b.kind].b - q[2]) * a);
					q[3] = std::uint8_t(std::max(float(q[3]), a * 255.f));
					if (!sh->nrm.empty() && d < R && d > 1e-3f)
						DepthPixel(*sh, x, y, dx / d, dy / d, 3.2f * d / R);
					const float Rh = R * 0.8f;
					if (d < Rh + 0.75f) WoundPixel(*sh, x, y, std::clamp(Rh + 0.75f - d, 0.f, 1.f));
				}
			sh->dx0 = std::min(sh->dx0, x0); sh->dy0 = std::min(sh->dy0, y0);
			sh->dx1 = std::max(sh->dx1, x1); sh->dy1 = std::max(sh->dy1, y1);
			// spatter thrown around the hole
			const int nsp = 10 + int(b.rng() * 14);
			for (int i = 0; i < nsp; ++i) {
				const float ang = b.rng() * 6.2832f, dist = R * (1.4f + b.rng() * b.rng() * 3.5f);
				const float sr = std::max(0.8f, R * (0.08f + b.rng() * 0.3f) * (1.f - 0.15f * dist / R / 5.f));
				const float sx = cx + std::cos(ang) * dist, sy = cy + std::sin(ang) * dist;
				const int a0 = std::max(0, int(sx - sr - 1)), a1 = std::min(kSheetN - 1, int(sx + sr + 1));
				const int b0 = std::max(0, int(sy - sr - 1)), b1 = std::min(kSheetN - 1, int(sy + sr + 1));
				for (int y = b0; y <= b1; ++y)
					for (int x = a0; x <= a1; ++x) {
						const float a = std::clamp(sr + 0.6f - std::hypot(x + 0.5f - sx, y + 0.5f - sy), 0.f, 1.f);
						if (a <= 0.f) continue;
						auto* q = &sh->rgba[(std::size_t(y) * kSheetN + x) * 4];
						q[0] = std::uint8_t(q[0] + (kLook[b.kind].r - q[0]) * a);
						q[1] = std::uint8_t(q[1] + (kLook[b.kind].g - q[1]) * a);
						q[2] = std::uint8_t(q[2] + (kLook[b.kind].b - q[2]) * a);
						q[3] = std::uint8_t(std::max(float(q[3]), a * 255.f));
					}
				sh->dx0 = std::min(sh->dx0, a0); sh->dy0 = std::min(sh->dy0, b0);
				sh->dx1 = std::max(sh->dx1, a1); sh->dy1 = std::max(sh->dy1, b1);
			}
			++b.stat[0];
		}



		// value noise on the sheet (texel space): jagged lips and torn fibres that line up across strokes
		float Hash2(int x, int y)
		{
			std::uint32_t h = std::uint32_t(x) * 374761393u + std::uint32_t(y) * 668265263u;
			h = (h ^ (h >> 13)) * 1274126177u;
			return float((h ^ (h >> 16)) & 0xFFFF) / 65535.f;
		}
		float VNoise(float x, float y)
		{
			const int xi = int(std::floor(x)), yi = int(std::floor(y));
			const float fx = x - xi, fy = y - yi;
			const float sx = fx * fx * (3.f - 2.f * fx), sy = fy * fy * (3.f - 2.f * fy);
			const float a = Hash2(xi, yi), b = Hash2(xi + 1, yi), c = Hash2(xi, yi + 1), d = Hash2(xi + 1, yi + 1);
			return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy;
		}
		// a torn-lip normal with its own spec mask (alpha): low = matte (torn cloth, soaked fibres)
		void TornPixel(Sheet& sh, int x, int y, float nx, float ny, std::uint8_t spec, bool keepSteeper)
		{
			if (sh.nrm.empty()) return;
			const float g = s.flipGreen ? 1.f : -1.f;
			ny *= g;
			float nz = 1.f;
			const float l = std::sqrt(nx * nx + ny * ny + nz * nz);
			nx /= l; ny /= l; nz /= l;
			auto* q = &sh.nrm[(std::size_t(y) * kSheetN + x) * 4];
			if (keepSteeper) {
				const float old = std::hypot(q[0] / 127.5f - 1.f, q[1] / 127.5f - 1.f);
				if (std::hypot(nx, ny) >= old) {
					q[0] = std::uint8_t(std::clamp(nx * 127.5f + 127.5f, 0.f, 255.f));
					q[1] = std::uint8_t(std::clamp(ny * 127.5f + 127.5f, 0.f, 255.f));
					q[2] = std::uint8_t(std::clamp(nz * 127.5f + 127.5f, 0.f, 255.f));
				}
			}
			q[3] = std::min(q[3], spec);
			sh.nx0 = std::min(sh.nx0, x); sh.ny0 = std::min(sh.ny0, y);
			sh.nx1 = std::max(sh.nx1, x); sh.ny1 = std::max(sh.ny1, y);
		}

		// one texel of a cut: d = distance from the cut line (texels), (dx, dy) = from the line to the texel, side = which
		// side of the line, rs0 = the gash's half width here, wHere = the stroke width here (taper), along = how far
		// along the cut this is (texels): the gash opens and narrows slowly along its length, never in beads
		void ShadeCut(Sheet& sh, int x, int y, float d, float dx, float dy, float sideS, float rs0, float wHere, float along)
		{
			// the look (the reference): one long thin near-black slash, pointed at both ends and only a little
			// wider in the middle; its edge soft and ragged like ink bleeding into the skin, with small irregular
			// wisps along one side; matte, no bright rim, no crimson ring, no beads
			const float fx = float(x), fy = float(y);
			const bool  upper = sideS > 0.f;
			// the width opens and narrows slowly along the cut (never per texel)
			const float open = 0.85f + 0.3f * VNoise(along / 60.f, 17.3f);
			const float rsJ = std::max(0.5f, rs0 * open);
			// ragged edge: fine fray all along, and wisps that bleed out further on one side
			const float fray = (VNoise(fx / 1.6f + 37.f, fy / 1.6f) - 0.5f) * 0.9f + (VNoise(fx / 3.5f, fy / 3.5f + 91.f) - 0.5f) * 0.8f;
			const float wn = VNoise(along / 11.f, upper ? 3.1f : 8.7f);
			const float wisp = std::max(0.f, wn - 0.5f) * (upper ? 3.f : 1.4f) * (rsJ + 1.5f);
			const float edge = std::max(0.4f, rsJ + fray * std::min(1.f, rsJ / 2.f + 0.3f));
			const float feather = std::max(1.2f, edge * 0.6f) + wisp;   // soft fall-off past the edge (the ink bleed), wisps reach further
			if (d > edge + feather) return;
			auto* q = &sh.rgba[(std::size_t(y) * kSheetN + x) * 4];
			auto mixc = [&](float cr, float cg, float cb, float a) {
				q[0] = std::uint8_t(q[0] + (cr - q[0]) * a);
				q[1] = std::uint8_t(q[1] + (cg - q[1]) * a);
				q[2] = std::uint8_t(q[2] + (cb - q[2]) * a);
			};
			// coverage: solid inside the edge, feathering out patchily past it
			float a;
			if (d <= edge) a = 1.f;
			else {
				const float m = 1.f - (d - edge) / feather;
				const float patch = 0.5f + 0.5f * VNoise(fx / 1.8f + 13.f, fy / 1.8f);
				a = std::clamp(std::pow(m, 1.6f) * patch, 0.f, 1.f);
			}
			if (a > 0.01f) {
				// near-black dark red, a shade lighter where it thins out into the skin
				const float core = d < edge ? std::clamp(1.f - d / std::max(0.5f, edge), 0.f, 1.f) : 0.f;
				const auto& lk = kLook[sh.kind];
				const float cr = lk.rim[0] + (lk.core[0] - lk.rim[0]) * core, cg = lk.rim[1] + (lk.core[1] - lk.rim[1]) * core,
							cb = lk.rim[2] + (lk.core[2] - lk.rim[2]) * core;
				mixc(cr, cg, cb, a);
				q[3] = std::uint8_t(std::max(float(q[3]), a * 255.f));
				TornPixel(sh, x, y, 0.f, 0.f, std::uint8_t(10 + (1.f - a) * 60.f), false);   // matte
			}
			// the opening's edges lean in a little (a cut, not a painted line), one side steeper; no shine
			if (d > rsJ * 0.4f && d < rsJ * 1.3f && d > 1e-3f) {
				const float band = 1.f - std::fabs(d - rsJ * 0.85f) / (rsJ * 0.45f + 1e-3f);
				if (band > 0.f) {
					const float steep = (upper ? 1.1f : 0.6f) * band;
					TornPixel(sh, x, y, -dx / d * steep, dy / d * steep, 10, true);
				}
			}
			// the depth: one clean trench along the whole cut, narrower than the dark line, pointed with it
			if (!sh.noTrench) {
				const float taper = std::clamp(wHere / 0.6f, 0.2f, 1.f);
				const float rsD = std::max(0.6f, rs0 * 0.7f * taper) * (0.9f + 0.2f * VNoise(along / 90.f, 5.1f));
				if (d < rsD) {
					const float e = std::clamp(1.f - d / rsD, 0.f, 1.f);
					WoundPixel(sh, x, y, e * e * (3.f - 2.f * e));
				}
			}
		}

		void PaintStroke(Body& b, const RunPoint& A, const RunPoint& B, float wA, float wB, bool cut)
		{
			auto* sh = b.sheet.get();
			if (!sh) { ++b.stat[1]; if (cut) Dbg("cut stroke on '{}': no blood layer yet", b.geom->name.c_str()); return; }
			const auto ua = UVAt(b, A.tri, A.bary), ub = UVAt(b, B.tri, B.bary);
			float k = UnitsPerUV(b, B.tri);
			if (k <= 0.f) k = UnitsPerUV(b, A.tri);
			if (k <= 0.f) { ++b.stat[2]; if (cut) Dbg("cut stroke on '{}': REJECTED (no uv scale)", b.geom->name.c_str()); return; }
			// a seam between UV islands: the two points are far apart on the texture, don't draw across it
			const float d3 = len(b.rest[b.mesh.idx[A.tri * 3]] * A.bary.x + b.rest[b.mesh.idx[A.tri * 3 + 1]] * A.bary.y + b.rest[b.mesh.idx[A.tri * 3 + 2]] * A.bary.z -
								(b.rest[b.mesh.idx[B.tri * 3]] * B.bary.x + b.rest[b.mesh.idx[B.tri * 3 + 1]] * B.bary.y + b.rest[b.mesh.idx[B.tri * 3 + 2]] * B.bary.z));
			const float duv = std::hypot(ub[0] - ua[0], ub[1] - ua[1]);
			if (duv * k > d3 * 3.f + 1.f) { ++b.stat[3]; if (cut) Dbg("cut stroke on '{}': REJECTED (uv seam)", b.geom->name.c_str()); return; }
			const float N = float(kSheetN);
			auto wrap = [](float t) { return t - std::floor(t); };
			const float ax = wrap(ua[0]) * N, ay = wrap(ua[1]) * N;
			const float bx = ax + (ub[0] - ua[0]) * N, by = ay + (ub[1] - ua[1]) * N;
			// a cut opens into a gash you can see into: half-width in game units (~0.7-1.8 cm wide), never a hairline
			const float gashA = cut ? std::clamp(wA * 0.6f, 0.38f, 0.85f) / k * N : 0.f;
			const float gashB = cut ? std::clamp(wB * 0.6f, 0.38f, 0.85f) / k * N : 0.f;
			const float ra = std::max({ 0.6f, wA * 0.5f / k * N, gashA * 2.6f + 2.f }), rb = std::max({ 0.6f, wB * 0.5f / k * N, gashB * 2.6f + 2.f });
			const float rmax = std::max(ra, rb) + 1.5f;
			const int x0 = std::max(0, int(std::floor(std::min(ax, bx) - rmax))), x1 = std::min(kSheetN - 1, int(std::ceil(std::max(ax, bx) + rmax)));
			const int y0 = std::max(0, int(std::floor(std::min(ay, by) - rmax))), y1 = std::min(kSheetN - 1, int(std::ceil(std::max(ay, by) + rmax)));
			static int cutLog = 30;
			if (cut && cutLog > 0) {
				--cutLog;
				Dbg("cut stroke on '{}': uv ({:.0f},{:.0f})->({:.0f},{:.0f}) px, {:.1f} units/uv, width {:.2f}/{:.2f} units -> radius {:.1f}/{:.1f} px, gash {:.1f} px, box {}x{}{}",
					b.geom->name.c_str(), ax, ay, bx, by, k, wA, wB, ra, rb, gashA, x1 - x0, y1 - y0,
					(x1 < x0 || y1 < y0 || (x1 - x0) * (y1 - y0) > 200000) ? " REJECTED (too big)" : "");
			}
			if (x1 < x0 || y1 < y0 || (x1 - x0) * (y1 - y0) > 200000) { ++b.stat[4]; return; }
			++b.stat[0];
			const float ex = bx - ax, ey = by - ay, el2 = ex * ex + ey * ey;
			for (int y = y0; y <= y1; ++y)
				for (int x = x0; x <= x1; ++x) {
					const float px = x + 0.5f - ax, py = y + 0.5f - ay;
					const float t = el2 > 1e-6f ? std::clamp((px * ex + py * ey) / el2, 0.f, 1.f) : 0.f;
					const float dx = px - ex * t, dy = py - ey * t;
					const float r = ra + (rb - ra) * t;
					if (cut) {
						const float d = std::sqrt(dx * dx + dy * dy);
						const float rs0 = std::max(1.4f, gashA + (gashB - gashA) * t);
						ShadeCut(*sh, x, y, d, dx, dy, px * ey - py * ex, rs0, wA + (wB - wA) * t, t * std::sqrt(el2));
						continue;
					}
					const float a = std::clamp(r + 0.75f - std::sqrt(dx * dx + dy * dy), 0.f, 1.f);
					if (a <= 0.f) continue;
					auto* q = &sh->rgba[(std::size_t(y) * kSheetN + x) * 4];
					const std::uint8_t na = std::uint8_t(std::min(255.f, std::max(float(q[3]), a * 255.f)));
					const float cr = kLook[b.kind].r, cg = kLook[b.kind].g, cb = kLook[b.kind].b;
					q[0] = std::uint8_t(q[0] + (cr - q[0]) * a);
					q[1] = std::uint8_t(q[1] + (cg - q[1]) * a);
					q[2] = std::uint8_t(q[2] + (cb - q[2]) * a);
					q[3] = na;
					if (cut && !sh->nrm.empty()) {
						// a groove along the cut: walls lean in toward the cut line, deepest in the middle
						const float d = std::sqrt(dx * dx + dy * dy);
						const float rs = std::max(1.4f, gashA + (gashB - gashA) * t);
						const float rg = std::max(1.2f, rs * 1.35f);
						if (d < rg) DepthPixel(*sh, x, y, d > 1e-3f ? dx / d : 0.f, d > 1e-3f ? dy / d : 0.f, 2.6f * d / rg);
						// the open gash: steep walls (so the parallax shows them), floor a little rounded
						const float e = std::clamp((rs + 0.75f - d) / 2.25f, 0.f, 1.f);
						const float depthF = e * e * (3.f - 2.f * e);
						if (depthF > 0.f) WoundPixel(*sh, x, y, std::max(depthF, d < rs ? 0.55f : 0.f));
					}
				}
			sh->dx0 = std::min(sh->dx0, x0); sh->dy0 = std::min(sh->dy0, y0);
			sh->dx1 = std::max(sh->dx1, x1); sh->dy1 = std::max(sh->dy1, y1);
		}

		// a whole cut in one pass: every texel is shaded once, from its distance to the nearest point of the cut's
		// line, so the cut is one continuous gash (painted stroke by stroke, the round ends of each piece overlapped
		// and darkened twice, and each piece had its own width: a chain of beads, or holes in a row)
		void PaintCut(Body& b, const std::vector<RunPoint>& pts, const std::vector<float>& w, std::size_t first, std::size_t last)
		{
			auto* sh = b.sheet.get();
			if (!sh || last <= first || last >= pts.size()) return;
			const float N = float(kSheetN);
			auto restAt = [&](const RunPoint& p) {
				return b.rest[b.mesh.idx[p.tri * 3]] * p.bary.x + b.rest[b.mesh.idx[p.tri * 3 + 1]] * p.bary.y + b.rest[b.mesh.idx[p.tri * 3 + 2]] * p.bary.z;
			};
			// texel positions, unwrapped from the first point; a jump across a UV seam splits the cut in two
			std::vector<float> X, Y, S, K;
			auto wrap = [](float t) { return t - std::floor(t); };
			const auto u0 = UVAt(b, pts[first].tri, pts[first].bary);
			X.push_back(wrap(u0[0]) * N); Y.push_back(wrap(u0[1]) * N); S.push_back(0.f);
			K.push_back(UnitsPerUV(b, pts[first].tri));
			for (std::size_t i = first + 1; i <= last; ++i) {
				const auto ua = UVAt(b, pts[i - 1].tri, pts[i - 1].bary), ub = UVAt(b, pts[i].tri, pts[i].bary);
				float k = UnitsPerUV(b, pts[i].tri);
				if (k <= 0.f) k = K.back();
				const float duv = std::hypot(ub[0] - ua[0], ub[1] - ua[1]);
				const float d3 = len(restAt(pts[i]) - restAt(pts[i - 1]));
				if (k <= 0.f || duv * k > d3 * 3.f + 1.f) {
					++b.stat[3];
					Dbg("cut on '{}': crosses a uv seam at point {} - drawn in two parts", b.geom->name.c_str(), i);
					PaintCut(b, pts, w, first, i - 1);
					PaintCut(b, pts, w, i, last);
					return;
				}
				X.push_back(X.back() + (ub[0] - ua[0]) * N);
				Y.push_back(Y.back() + (ub[1] - ua[1]) * N);
				S.push_back(S.back() + std::hypot(X.back() - X[X.size() - 2], Y.back() - Y[Y.size() - 2]));
				K.push_back(k);
			}
			const std::size_t n = X.size();
			std::vector<float> G(n), W(n);
			float gmax = 0.f;
			for (std::size_t i = 0; i < n; ++i) {
				const float k = K[i] > 0.f ? K[i] : K[0];
				if (k <= 0.f) { ++b.stat[2]; return; }
				W[i] = w[first + i];
				G[i] = std::max(0.5f, std::clamp(W[i] * 0.45f, 0.03f, 0.85f) / k * N);   // (no width floor: pointed ends)
				gmax = std::max(gmax, G[i]);
			}
			const float rmax = gmax * 1.15f * 3.f * 1.7f + 6.f;
			float lx = 1e30f, ly = 1e30f, hx = -1e30f, hy = -1e30f;
			for (std::size_t i = 0; i < n; ++i) { lx = std::min(lx, X[i]); ly = std::min(ly, Y[i]); hx = std::max(hx, X[i]); hy = std::max(hy, Y[i]); }
			const int x0 = std::max(0, int(std::floor(lx - rmax))), x1 = std::min(kSheetN - 1, int(std::ceil(hx + rmax)));
			const int y0 = std::max(0, int(std::floor(ly - rmax))), y1 = std::min(kSheetN - 1, int(std::ceil(hy + rmax)));
			if (x1 < x0 || y1 < y0 || std::size_t(x1 - x0) * std::size_t(y1 - y0) > 400000) {
				++b.stat[4];
				Dbg("cut on '{}': REJECTED (too big on the texture)", b.geom->name.c_str());
				return;
			}
			++b.stat[0];
			// (in blocks of 16x16 texels: a block too far from the cut is skipped whole, and in the others only the segments
			// that can be the nearest somewhere in the block are measured. Same picture, a fraction of the work)
			std::vector<std::size_t> close;
			std::vector<float>       segD(n);
			constexpr float kHalf = 10.7f;   // a block's middle to its farthest texel
			for (int ty = y0; ty <= y1; ty += 16) for (int tx = x0; tx <= x1; tx += 16) {
			const float mx = tx + 8.f, my = ty + 8.f;
			float dmin = 1e30f;
			for (std::size_t i = 0; i + 1 < n; ++i) {
				const float ex = X[i + 1] - X[i], ey = Y[i + 1] - Y[i], el2 = ex * ex + ey * ey;
				const float rx = mx - X[i], ry = my - Y[i];
				const float t = el2 > 1e-6f ? std::clamp((rx * ex + ry * ey) / el2, 0.f, 1.f) : 0.f;
				segD[i] = std::hypot(rx - ex * t, ry - ey * t);
				dmin = std::min(dmin, segD[i]);
			}
			if (dmin > rmax + kHalf) continue;
			close.clear();
			for (std::size_t i = 0; i + 1 < n; ++i)
				if (segD[i] <= dmin + 2.f * kHalf) close.push_back(i);
			for (int y = ty; y <= std::min(ty + 15, y1); ++y)
				for (int x = tx; x <= std::min(tx + 15, x1); ++x) {
					const float px = x + 0.5f, py = y + 0.5f;
					float bd2 = 1e30f, bdx = 0.f, bdy = 0.f, bside = 0.f, bt = 0.f;
					std::size_t bs = 0;
					for (const std::size_t i : close) {
						const float ex = X[i + 1] - X[i], ey = Y[i + 1] - Y[i], el2 = ex * ex + ey * ey;
						const float rx = px - X[i], ry = py - Y[i];
						const float t = el2 > 1e-6f ? std::clamp((rx * ex + ry * ey) / el2, 0.f, 1.f) : 0.f;
						const float dx = rx - ex * t, dy = ry - ey * t, d2 = dx * dx + dy * dy;
						if (d2 < bd2) { bd2 = d2; bdx = dx; bdy = dy; bside = rx * ey - ry * ex; bt = t; bs = i; }
					}
					const float d = std::sqrt(bd2);
					if (d > rmax) continue;
					const float rs0 = G[bs] + (G[bs + 1] - G[bs]) * bt;
					const float wh = W[bs] + (W[bs + 1] - W[bs]) * bt;
					const float along = S[bs] + (S[bs + 1] - S[bs]) * bt;
					ShadeCut(*sh, x, y, d, bdx, bdy, bside, rs0, wh, along);
				}
			}
			sh->dx0 = std::min(sh->dx0, x0); sh->dy0 = std::min(sh->dy0, y0);
			sh->dx1 = std::max(sh->dx1, x1); sh->dy1 = std::max(sh->dy1, y1);
			Dbg("cut on '{}': one gash of {} points, {:.0f} texels long", b.geom->name.c_str(), n, S.back());
		}

		// TTWVR bruise art (4 stages x 4 variants, 128x128 RGBA), from SKSE/Plugins/RealBlood_bruises.bin
		std::vector<std::uint8_t> g_bruiseArt;
		void LoadBruiseArt()
		{
			std::ifstream f("Data/SKSE/Plugins/RealBlood_bruises.bin", std::ios::binary);
			std::vector<std::uint8_t> d((std::istreambuf_iterator<char>(f)), {});
			if (d.size() == 16 + 16 * 128 * 128 * 4 && std::memcmp(d.data(), "RBBR", 4) == 0)
				g_bruiseArt.assign(d.begin() + 16, d.end());
			spdlog::info("bruise art: {}", g_bruiseArt.empty() ? "missing" : "loaded");
		}

		void PaintBruise(Body& b, std::int32_t tri, const V3& bc, int stage, Rng& rng)
		{
			auto* sh = b.sheet.get();
			if (!sh || g_bruiseArt.empty())
				return;
			const float k = UnitsPerUV(b, tri);
			if (k <= 0.f)
				return;
			const auto uv = UVAt(b, tri, bc);
			const float N = float(kSheetN);
			const float cx = (uv[0] - std::floor(uv[0])) * N, cy = (uv[1] - std::floor(uv[1])) * N;
			const float radiusUnits = 1.6f + 0.35f * stage + rng() * 0.6f;   // ~2.5-4 cm
			const float R = radiusUnits / k * N;
			if (R < 2.f || R > 300.f)
				return;
			const int variant = int(rng() * 4) & 3;
			const std::uint8_t* art = &g_bruiseArt[std::size_t((stage & 3) * 4 + variant) * 128 * 128 * 4];
			const float ang = rng() * 6.2832f, ca = std::cos(ang), sa = std::sin(ang);
			const float strength = 0.75f + 0.08f * stage;
			const int x0 = std::max(0, int(cx - R)), x1 = std::min(kSheetN - 1, int(cx + R));
			const int y0 = std::max(0, int(cy - R)), y1 = std::min(kSheetN - 1, int(cy + R));
			for (int y = y0; y <= y1; ++y)
				for (int x = x0; x <= x1; ++x) {
					const float dx = (x + 0.5f - cx) / R, dy = (y + 0.5f - cy) / R;
					const float u = (dx * ca - dy * sa) * 0.5f + 0.5f, v = (dx * sa + dy * ca) * 0.5f + 0.5f;
					if (u < 0.f || u >= 1.f || v < 0.f || v >= 1.f) continue;
					const std::uint8_t* t = &art[(std::size_t(v * 128) * 128 + std::size_t(u * 128)) * 4];
					const float a = t[3] / 255.f * strength;
					if (a <= 0.01f) continue;
					auto* q = &sh->rgba[(std::size_t(y) * kSheetN + x) * 4];
					const float ea = q[3] / 255.f;
					// over-composite onto what the sheet already shows
					const float oa = a + ea * (1.f - a);
					for (int c = 0; c < 3; ++c)
						q[c] = std::uint8_t((t[c] * a + q[c] * ea * (1.f - a)) / std::max(oa, 1e-3f));
					q[3] = std::uint8_t(oa * 255.f);
				}
			sh->dx0 = std::min(sh->dx0, x0); sh->dy0 = std::min(sh->dy0, y0);
			sh->dx1 = std::max(sh->dx1, x1); sh->dy1 = std::max(sh->dy1, y1);
		}

		// a FaceGen head's copy must follow the head's facial morphs every frame
		// Body armour and clothes use a dismember skin: each body part of the mesh is drawn only while its
		// partition is switched on. A copy starts with them off and the game only switches the original's
		// (the copy showed up first when a death/decapitation refreshed every piece). Mirror the original.
		void SyncCopy(Body& b, RE::NiAVObject* copy)
		{
			auto* sh = b.sheet.get();
			if (!sh || !copy || !b.geom)
				return;
			auto* so = b.geom->AsTriShape();
			auto* co = copy->AsTriShape();
			if (!so || !co)
				return;
			auto* ssk = netimmerse_cast<RE::BSDismemberSkinInstance*>(so->GetGeometryRuntimeData().skinInstance.get());
			auto* csk = netimmerse_cast<RE::BSDismemberSkinInstance*>(co->GetGeometryRuntimeData().skinInstance.get());
			// hide the copy whenever the original is hidden
			const bool hid = b.geom->GetFlags().any(RE::NiAVObject::Flag::kHidden);
			if (hid != copy->GetFlags().any(RE::NiAVObject::Flag::kHidden)) {
				if (hid) copy->GetFlags().set(RE::NiAVObject::Flag::kHidden);
				else copy->GetFlags().reset(RE::NiAVObject::Flag::kHidden);
			}
			if (!ssk || !csk || ssk == csk)
				return;
			auto& a = ssk->GetRuntimeData();
			auto& d = csk->GetRuntimeData();
			if (!a.partitions || !d.partitions || a.numPartitions != d.numPartitions)
				return;
			bool changed = d.unk98 != a.unk98;
			for (std::int32_t i = 0; i < a.numPartitions; ++i)
				changed |= d.partitions[i].editorVisible != a.partitions[i].editorVisible || d.partitions[i].startNetBoneSet != a.partitions[i].startNetBoneSet;
			if (!changed)
				return;
			if (!sh->partLogged) {
				sh->partLogged = true;
				std::string st;
				for (std::int32_t i = 0; i < a.numPartitions; ++i)
					st += fmt::format(" {}:{}->{}", a.partitions[i].slot, int(d.partitions[i].editorVisible), int(a.partitions[i].editorVisible));
				Dbg("sheet '{}': body-part switches copied from the original:{} (flag {}->{})", b.geom->name.c_str(), st, int(d.unk98), int(a.unk98));
			}
			for (std::int32_t i = 0; i < a.numPartitions; ++i) {
				d.partitions[i].editorVisible = a.partitions[i].editorVisible;
				d.partitions[i].startNetBoneSet = a.partitions[i].startNetBoneSet;
			}
			d.unk98 = a.unk98;
		}

		void SyncPartitions(Body& b)
		{
			if (auto* sh = b.sheet.get()) {
				SyncCopy(b, sh->overlay.get());
				SyncCopy(b, sh->wover.get());
			}
		}

		void SyncDynamic(Body& b)
		{
			SyncPartitions(b);
			auto* sh = b.sheet.get();
			if (!sh || !sh->dyn || !sh->overlay)
				return;
			auto* src = b.geom->AsDynamicTriShape();
			auto* dst = sh->overlay->AsDynamicTriShape();
			if (!src || !dst)
				return;
			auto& a = src->GetDynamicTrishapeRuntimeData();
			auto& d = dst->GetDynamicTrishapeRuntimeData();
			if (!a.dynamicData || !d.dynamicData || a.dataSize != d.dataSize)
				return;
			std::memcpy(d.dynamicData, a.dynamicData, a.dataSize);
			if (auto* w = sh->wover ? sh->wover->AsDynamicTriShape() : nullptr) {
				auto& wd = w->GetDynamicTrishapeRuntimeData();
				if (wd.dynamicData && wd.dataSize == a.dataSize) std::memcpy(wd.dynamicData, a.dynamicData, a.dataSize);
			}
		}

		void DumpSheet(Body& b)
		{
			auto* sh = b.sheet.get();
			if (!sh) return;
			auto dir = SKSE::log::log_directory();
			if (!dir) return;
			const auto path = *dir / std::format("RealBlood_sheet{}.tga", sh->slot);
			std::ofstream f(path, std::ios::binary);
			std::uint8_t h[18]{};
			h[2] = 2; h[12] = kSheetN & 255; h[13] = kSheetN >> 8; h[14] = kSheetN & 255; h[15] = kSheetN >> 8; h[16] = 32; h[17] = 0x28;
			f.write(reinterpret_cast<const char*>(h), 18);
			std::vector<std::uint8_t> row(kSheetN * 4);
			for (int y = 0; y < kSheetN; ++y) {
				const auto* src = &sh->rgba[std::size_t(y) * kSheetN * 4];
				for (int x = 0; x < kSheetN; ++x) { row[x*4] = src[x*4+2]; row[x*4+1] = src[x*4+1]; row[x*4+2] = src[x*4]; row[x*4+3] = src[x*4+3]; }
				f.write(reinterpret_cast<const char*>(row.data()), row.size());
			}
			if (!sh->wnd.empty()) {
				std::ofstream fw(*dir / std::format("RealBlood_sheet{}_depth.tga", sh->slot), std::ios::binary);
				std::uint8_t hw[18]{};
				hw[2] = 3; hw[12] = kSheetN & 255; hw[13] = kSheetN >> 8; hw[14] = kSheetN & 255; hw[15] = kSheetN >> 8; hw[16] = 8; hw[17] = 0x20;
				fw.write(reinterpret_cast<const char*>(hw), 18);
				std::vector<std::uint8_t> r8(kSheetN);
				for (int y = 0; y < kSheetN; ++y) {
					for (int x = 0; x < kSheetN; ++x) r8[x] = sh->wnd[(std::size_t(y) * kSheetN + x) * 4 + 3];
					fw.write(reinterpret_cast<const char*>(r8.data()), r8.size());
				}
			}
			Dbg("sheet {} '{}': strokes painted {}, no layer {}, no uv scale {}, seam {}, too big {}, drops {} -> {}", sh->slot, b.geom->name.c_str(),
				b.stat[0], b.stat[1], b.stat[2], b.stat[3], b.stat[4], b.stat[5], path.filename().string());
		}

		void UploadSheetOf(Sheet* sh)
		{
			if (!sh) return;
			if (sh->nx1 >= sh->nx0 || sh->dx1 >= sh->dx0 || sh->wx1 >= sh->wx0) {
				// (the part of the layer ever painted: a fade only goes over that)
				for (auto [x0, y0, x1, y1] : { std::array<int, 4>{ sh->dx0, sh->dy0, sh->dx1, sh->dy1 }, std::array<int, 4>{ sh->wx0, sh->wy0, sh->wx1, sh->wy1 },
						 std::array<int, 4>{ sh->nx0, sh->ny0, sh->nx1, sh->ny1 } })
					if (x1 >= x0) { sh->ux0 = std::min(sh->ux0, x0); sh->uy0 = std::min(sh->uy0, y0); sh->ux1 = std::max(sh->ux1, x1); sh->uy1 = std::max(sh->uy1, y1); }
				if (!sh->fadeDirty && !sh->scarDirty) { sh->bloodAt = g_time; sh->faded = sh->applied = 0.f; }
				sh->fadeDirty = sh->scarDirty = false;
			}
			if (sh->dx1 < sh->dx0 && sh->wx1 < sh->wx0 && sh->nx1 < sh->nx0)
				return;
			auto* rd = RE::BSGraphics::Renderer::GetRendererData();
			auto* ctx = rd ? rd->context : nullptr;
			if (!ctx)
				return;
			if (sh->dx1 >= sh->dx0) {
				REX::W32::D3D11_BOX box{ std::uint32_t(sh->dx0), std::uint32_t(sh->dy0), 0, std::uint32_t(sh->dx1 + 1), std::uint32_t(sh->dy1 + 1), 1 };
				ctx->UpdateSubresource(sh->tex, 0, &box, &sh->rgba[(std::size_t(sh->dy0) * kSheetN + sh->dx0) * 4], kSheetN * 4, 0);
				sh->dx0 = sh->dy0 = kSheetN;
				sh->dx1 = sh->dy1 = -1;
			}
			if (sh->wtex && sh->wx1 >= sh->wx0) {
				REX::W32::D3D11_BOX wb{ std::uint32_t(sh->wx0), std::uint32_t(sh->wy0), 0, std::uint32_t(sh->wx1 + 1), std::uint32_t(sh->wy1 + 1), 1 };
				ctx->UpdateSubresource(sh->wtex, 0, &wb, &sh->wnd[(std::size_t(sh->wy0) * kSheetN + sh->wx0) * 4], kSheetN * 4, 0);
				sh->wx0 = sh->wy0 = kSheetN;
				sh->wx1 = sh->wy1 = -1;
			}
			if (sh->ntex && sh->nx1 >= sh->nx0) {
				REX::W32::D3D11_BOX nb{ std::uint32_t(sh->nx0), std::uint32_t(sh->ny0), 0, std::uint32_t(sh->nx1 + 1), std::uint32_t(sh->ny1 + 1), 1 };
				ctx->UpdateSubresource(sh->ntex, 0, &nb, &sh->nrm[(std::size_t(sh->ny0) * kSheetN + sh->nx0) * 4], kSheetN * 4, 0);
				sh->nx0 = sh->ny0 = kSheetN;
				sh->nx1 = sh->ny1 = -1;
			}
		}
		void UploadSheet(Body& b) { UploadSheetOf(b.sheet.get()); }

		RE::NiAVObject* Root(RE::NiAVObject* a);
		// blood running under another piece (the neck under a collar, skin under a shirt) also shows on that piece
		struct Mirror
		{
			RE::NiPointer<RE::NiAVObject> root;
			const void*                   from;
			V3                            at;
			float                         w;
			std::uint64_t                 key;
		};
		std::vector<Mirror> g_mirrors;

		void EmitRuns(Body& b, std::size_t wi)
		{
			auto& w = b.wounds[wi];
			auto& em = b.emits[wi];
			for (std::size_t ri = 0; ri < w.runs.size(); ++ri) {
				const auto& r = w.runs[ri];
				if (r.pts.empty())
					continue;
				auto& e = em[ri];
				const auto& cur = r.pts.back();
				if (!e.has) {
					e.has = true;
					e.last = cur;
					continue;
				}
				{
					const float jump = len(b.mesh.Point(cur.tri, cur.bary) - b.mesh.Point(e.last.tri, e.last.bary));
					if (jump > 4.f) { e.last = cur; continue; }  // a bad pose or a hop between pieces: don't draw across
				}
				if (b.sheet) {
					if (cur.tri != e.last.tri || len(cur.bary - e.last.bary) > 1e-5f) {
						const float w = DrawWidth(r, b.mesh, r.pts.size() - 1) * s.widthScale;
						PaintStroke(b, e.last, cur, w, w, false);
						e.last = cur;
						if (g_mirrors.size() < 256)
							if (auto* root = Root(b.geom.get()))
								g_mirrors.push_back({ RE::NiPointer<RE::NiAVObject>(root), b.geom.get(), b.mesh.Point(cur.tri, cur.bary), w,
									(std::uint64_t(reinterpret_cast<std::uintptr_t>(&b)) << 16) ^ (std::uint64_t(wi) << 8) ^ ri });
					}
					continue;
				}
				const V3 p0 = b.mesh.Point(e.last.tri, e.last.bary), p1 = b.mesh.Point(cur.tri, cur.bary);
				const float L = len(p1 - p0);
				if (L >= s.segment || (!r.alive && L > 0.6f)) {
					const auto i0 = b.mesh.idx[cur.tri * 3], i1 = b.mesh.idx[cur.tri * 3 + 1], i2 = b.mesh.idx[cur.tri * 3 + 2];
					V3 n = norm(cross(b.mesh.pos[i1] - b.mesh.pos[i0], b.mesh.pos[i2] - b.mesh.pos[i0]));
					if (dot(n, b.mesh.nrm[i0] + b.mesh.nrm[i1] + b.mesh.nrm[i2]) < 0.f)
						n = n * -1.f;
					// the old decal streaks look like dark bars: with the red layer on, never fall back to them
					if (!s.redSheet)
						SpawnStreak(b, p0, p1, n, DrawWidth(r, b.mesh, r.pts.size() - 1));
					e.last = cur;
				}
			}
		}

		const RE::BGSTextureSet* g_cutTS = nullptr;

		// Sanguine Symphony body hit decals (blade, blunt, arrow; any blood type): local ids 0x848-0x84B, 0x88F-0x8A3
		bool IsSSBodyHit(const RE::BGSTextureSet* ts)
		{
			auto* f = ts ? ts->GetFile(0) : nullptr;
			if (!f || f->GetFilename() != "Sanguine Symphony.esp")
				return false;
			const auto id = ts->GetFormID() & 0xFFF;
			return (id >= 0x848 && id <= 0x84B) || (id >= 0x88F && id <= 0x8A3 && !(id >= 0x89A && id <= 0x89C));
		}

		float NearestOnMesh(const Body& b, const V3& p, std::int32_t& tri, V3& bary)
		{
			float bd = 1e30f;
			tri = -1;
			for (std::uint32_t t = 0; t < b.mesh.TriCount(); ++t) {
				float d2;
				const V3 bc = ClosestBary(p, b.mesh.pos[b.mesh.idx[t * 3]], b.mesh.pos[b.mesh.idx[t * 3 + 1]], b.mesh.pos[b.mesh.idx[t * 3 + 2]], d2);
				if (d2 < bd) { bd = d2; tri = std::int32_t(t); bary = bc; }
			}
			return std::sqrt(bd);
		}

		void BuildGrid(Body& b)
		{
			auto& g = b.grid;
			if (g.frame == b.poseFrame && !g.start.empty()) return;
			g.frame = b.poseFrame;
			V3 lo{ 1e30f, 1e30f, 1e30f }, hi{ -1e30f, -1e30f, -1e30f };
			for (auto& p : b.mesh.pos) {
				if (!std::isfinite(p.x)) continue;
				lo = { std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z) };
				hi = { std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z) };
			}
			if (lo.x > hi.x) { g.start.clear(); return; }
			g.cell = 4.f;
			g.lo = lo;
			g.nx = std::clamp(int((hi.x - lo.x) / g.cell) + 1, 1, 64);
			g.ny = std::clamp(int((hi.y - lo.y) / g.cell) + 1, 1, 64);
			g.nz = std::clamp(int((hi.z - lo.z) / g.cell) + 1, 1, 64);
			const std::size_t nc = std::size_t(g.nx) * g.ny * g.nz;
			std::vector<std::uint32_t> count(nc + 1, 0);
			const auto nt = b.mesh.TriCount();
			auto cellRange = [&](std::uint32_t t, int r[6]) {
				const V3 &a = b.mesh.pos[b.mesh.idx[t * 3]], &c = b.mesh.pos[b.mesh.idx[t * 3 + 1]], &d = b.mesh.pos[b.mesh.idx[t * 3 + 2]];
				const V3 mn{ std::min({ a.x, c.x, d.x }), std::min({ a.y, c.y, d.y }), std::min({ a.z, c.z, d.z }) };
				const V3 mx{ std::max({ a.x, c.x, d.x }), std::max({ a.y, c.y, d.y }), std::max({ a.z, c.z, d.z }) };
				r[0] = std::clamp(int((mn.x - g.lo.x) / g.cell), 0, g.nx - 1); r[1] = std::clamp(int((mx.x - g.lo.x) / g.cell), 0, g.nx - 1);
				r[2] = std::clamp(int((mn.y - g.lo.y) / g.cell), 0, g.ny - 1); r[3] = std::clamp(int((mx.y - g.lo.y) / g.cell), 0, g.ny - 1);
				r[4] = std::clamp(int((mn.z - g.lo.z) / g.cell), 0, g.nz - 1); r[5] = std::clamp(int((mx.z - g.lo.z) / g.cell), 0, g.nz - 1);
				return std::isfinite(mn.x) && std::isfinite(mx.x) && (r[1] - r[0] + 1) * (r[3] - r[2] + 1) * (r[5] - r[4] + 1) <= 64;
			};
			int r[6];
			for (std::uint32_t t = 0; t < nt; ++t)
				if (cellRange(t, r))
					for (int z = r[4]; z <= r[5]; ++z) for (int y = r[2]; y <= r[3]; ++y) for (int x = r[0]; x <= r[1]; ++x)
						++count[(std::size_t(z) * g.ny + y) * g.nx + x];
			g.start.assign(nc + 1, 0);
			for (std::size_t c = 0; c < nc; ++c) g.start[c + 1] = g.start[c] + count[c];
			g.tris.resize(g.start[nc]);
			std::vector<std::uint32_t> fill(g.start.begin(), g.start.end() - 1);
			for (std::uint32_t t = 0; t < nt; ++t)
				if (cellRange(t, r))
					for (int z = r[4]; z <= r[5]; ++z) for (int y = r[2]; y <= r[3]; ++y) for (int x = r[0]; x <= r[1]; ++x)
						g.tris[fill[(std::size_t(z) * g.ny + y) * g.nx + x]++] = t;
		}

		// nearest point within maxDist only (grid); returns 1e30 and tri -1 when nothing is that close
		float NearestNear(Body& b, const V3& p, float maxDist, std::int32_t& tri, V3& bary)
		{
			tri = -1;
			BuildGrid(b);
			auto& g = b.grid;
			if (g.start.empty()) return NearestOnMesh(b, p, tri, bary);
			const int x0 = std::clamp(int((p.x - maxDist - g.lo.x) / g.cell), 0, g.nx - 1), x1 = std::clamp(int((p.x + maxDist - g.lo.x) / g.cell), 0, g.nx - 1);
			const int y0 = std::clamp(int((p.y - maxDist - g.lo.y) / g.cell), 0, g.ny - 1), y1 = std::clamp(int((p.y + maxDist - g.lo.y) / g.cell), 0, g.ny - 1);
			const int z0 = std::clamp(int((p.z - maxDist - g.lo.z) / g.cell), 0, g.nz - 1), z1 = std::clamp(int((p.z + maxDist - g.lo.z) / g.cell), 0, g.nz - 1);
			if (p.x + maxDist < g.lo.x || p.y + maxDist < g.lo.y || p.z + maxDist < g.lo.z ||
				p.x - maxDist > g.lo.x + g.cell * g.nx || p.y - maxDist > g.lo.y + g.cell * g.ny || p.z - maxDist > g.lo.z + g.cell * g.nz)
				return 1e30f;
			float bd = maxDist * maxDist;
			for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
				const std::size_t c = (std::size_t(z) * g.ny + y) * g.nx + x;
				for (std::uint32_t k = g.start[c]; k < g.start[c + 1]; ++k) {
					const std::uint32_t t = g.tris[k];
					float d2;
					const V3 bc = ClosestBary(p, b.mesh.pos[b.mesh.idx[t * 3]], b.mesh.pos[b.mesh.idx[t * 3 + 1]], b.mesh.pos[b.mesh.idx[t * 3 + 2]], d2);
					if (d2 < bd) { bd = d2; tri = std::int32_t(t); bary = bc; }
				}
			}
			return tri >= 0 ? std::sqrt(bd) : 1e30f;
		}

		bool IsBladeCut(const RE::BGSTextureSet* ts)
		{
			auto* f = ts ? ts->GetFile(0) : nullptr;
			if (!f || f->GetFilename() != "Sanguine Symphony.esp")
				return false;
			const auto id = ts->GetFormID() & 0xFFF;
			return id >= 0x848 && id <= 0x84B;
		}

		// ---- finished mesh reads, kept after their body is put aside: the same body or armour was read again and again
		// in a long fight (up to 13 ms each time). By skin partition, which people wearing the same mesh can share.
		// Not for FaceGen heads (their positions are their own).
		struct ReadMesh
		{
			RE::NiPointer<RE::NiSkinPartition>        part;   // held, so its address can't come back as another mesh
			const void*                               raw = nullptr;
			std::uint64_t                             hash = 0;
			std::uint32_t                             nBones = 0;
			std::vector<V3>                           rest, restN;
			std::vector<std::array<std::uint16_t, 4>> bone;
			std::vector<std::array<float, 4>>         w;
			std::vector<std::array<float, 2>>         uv;
			bool                                      uvOK = false;
			std::vector<std::uint32_t>                partTri, idx, weld;
			std::vector<std::array<std::int32_t, 3>>  adj;
			Body::Grid                                restGrid;
			float                                     used = 0.f;
		};
		std::unordered_map<const void*, ReadMesh> g_reads;
		// The cache is limited by vertices (roughly 100-150 bytes each with their triangles, so 100-150 MB when full).
		// It was 40 meshes: two people in full gear are more than that, and kept throwing out each other's.
		// The entry limit only stops a pile of tiny meshes.
		constexpr std::size_t kMaxReads = 1024, kMaxReadVerts = 1000000, kMaxPieceVerts = 75000;

		// the partition this piece is read from, and a check of its vertices (a body morph can rewrite them in place)
		RE::NiSkinPartition* ReadSource(const Body& b, const void*& raw, std::uint64_t& hash)
		{
			auto* si = b.geom && !b.geom->AsDynamicTriShape() ? b.geom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			auto* sp = si && si->skinData ? si->skinPartition.get() : nullptr;
			if (!sp || sp->numPartitions == 0) return nullptr;
			auto& p0 = sp->partitions.data()[0];
			if (!p0.buffData || !p0.buffData->rawVertexData) return nullptr;
			const std::size_t stride = std::size_t(*reinterpret_cast<const std::uint64_t*>(&p0.vertexDesc) & 0xF) * 4;
			if (stride < 8) return nullptr;
			raw = p0.buffData->rawVertexData;
			hash = 1469598103934665603ull ^ sp->vertexCount;
			const auto step = std::max<std::uint32_t>(1, sp->vertexCount / 512);
			for (std::uint32_t v = 0; v < sp->vertexCount; v += step) {
				std::uint64_t q;
				std::memcpy(&q, static_cast<const std::uint8_t*>(raw) + v * stride, 8);
				hash = (hash ^ q) * 1099511628211ull;
			}
			return sp;
		}
		bool RecallRead(Body& b)
		{
			const void* raw = nullptr;
			std::uint64_t hash = 0;
			auto* sp = ReadSource(b, raw, hash);
			auto it = sp ? g_reads.find(sp) : g_reads.end();
			if (it == g_reads.end()) return false;
			auto& r = it->second;
			if (r.raw != raw || r.hash != hash || r.nBones != b.geom->GetGeometryRuntimeData().skinInstance->skinData->bones) { g_reads.erase(it); return false; }
			b.nBones = r.nBones;
			b.rest = r.rest; b.restN = r.restN; b.bone = r.bone; b.w = r.w; b.uv = r.uv; b.uvOK = r.uvOK;
			b.partTri = r.partTri; b.mesh.idx = r.idx; b.mesh.weld = r.weld; b.mesh.adj = r.adj; b.restGrid = r.restGrid;
			b.mesh.pos.resize(b.rest.size());
			b.mesh.nrm.resize(b.rest.size());
			r.used = g_time;
			return Pose(b);
		}
		void KeepRead(const Body& b)
		{
			ReadMesh r;
			auto* sp = ReadSource(b, r.raw, r.hash);
			if (!sp || b.rest.size() > kMaxPieceVerts) return;
			g_reads.erase(sp);   // (an older read of the same piece must not count against the limit)
			std::size_t verts = b.rest.size();
			for (auto& [k, x] : g_reads) verts += x.rest.size();
			while (!g_reads.empty() && (g_reads.size() >= kMaxReads || verts > kMaxReadVerts)) {
				auto old = std::min_element(g_reads.begin(), g_reads.end(), [](auto& x, auto& y) { return x.second.used < y.second.used; });
				verts -= old->second.rest.size();
				g_reads.erase(old);
			}
			r.part = RE::NiPointer<RE::NiSkinPartition>(sp);
			r.nBones = b.nBones;
			r.rest = b.rest; r.restN = b.restN; r.bone = b.bone; r.w = b.w; r.uv = b.uv; r.uvOK = b.uvOK;
			r.partTri = b.partTri; r.idx = b.mesh.idx; r.weld = b.mesh.weld; r.adj = b.mesh.adj;
			r.used = g_time;
			g_reads.insert_or_assign(sp, std::move(r));
		}
		// a body about to go: its rest grid (built for the drops) is worth keeping with its read
		void KeepRestGrid(Body& b)
		{
			if (b.restGrid.start.empty()) return;
			auto* si = b.geom ? b.geom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			auto it = si ? g_reads.find(si->skinPartition.get()) : g_reads.end();
			if (it != g_reads.end() && it->second.restGrid.start.empty() && it->second.idx.size() == b.mesh.idx.size())
				it->second.restGrid = std::move(b.restGrid);
		}

		// ---- read ahead: the pieces of people in a fight near the player are read on a worker thread before the first
		// hit, into the g_reads cache (not g_bodies, which uMaxBodies limits). The first sword cut read every nearby
		// piece at once, on the game thread: 30 ms of an 84 ms update. A hit before a read is done reads at once, as
		// before, so no wound waits on this.
		struct ReadWorker
		{
			std::mutex              m;
			std::condition_variable cv;
			std::deque<ReadJob*>    q;
		};
		ReadWorker* g_readWorker = nullptr;   // never freed: the thread may outlive static destructors at exit
		std::vector<std::unique_ptr<ReadJob>> g_readJobs;   // waiting or done, owned by the game thread
		float g_readScanNext = 0.f;

		// Pieces the worker could not read (too few triangles, or no reading poses right): they were read again on
		// every scan, twice a second. Now 10 s later, then 20, 40 ... up to 5 minutes, or at once when the piece's
		// vertices have changed. Only the read ahead waits: a hit still reads the piece itself.
		struct FailedRead
		{
			const void*   raw = nullptr;
			std::uint64_t hash = 0;
			float         next = 0.f, wait = 0.f;
		};
		std::unordered_map<const void*, FailedRead> g_failedReads;   // by skin partition (never followed)

		void NoteFailedRead(const ReadJob& j)
		{
			if (g_failedReads.size() >= 1024) g_failedReads.clear();
			auto& f = g_failedReads[j.part.get()];
			const bool same = f.raw == j.raw && f.hash == j.hash;
			f.raw = j.raw;
			f.hash = j.hash;
			f.wait = same ? std::min(f.wait * 2.f, 300.f) : 10.f;
			f.next = g_time + f.wait;
			Dbg("read ahead: '{}' could not be read, next try in {:.0f} s", j.name, f.wait);
		}

		void StartReadWorker()
		{
			if (g_readWorker) return;
			g_readWorker = new ReadWorker;
			std::thread([w = g_readWorker] {
				t_readWorker = true;
				for (;;) {
					ReadJob* j = nullptr;
					{
						std::unique_lock lk(w->m);
						w->cv.wait(lk, [&] { return !w->q.empty(); });
						j = w->q.front();
						w->q.pop_front();
					}
					const auto t0 = std::chrono::steady_clock::now();
					try { j->ok = Build(*j->body, j); } catch (...) { j->ok = false; }
					j->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
					j->done.store(true, std::memory_order_release);
				}
			}).detach();
		}

		bool OwnLayerName(std::string_view nm)
		{
			return nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos;
		}

		void StepReadAhead()
		{
			if (!s.readAhead) return;
			// results: into the cache, if the piece still has the mesh that was read
			for (auto it = g_readJobs.begin(); it != g_readJobs.end();) {
				auto& j = **it;
				if (!j.done.load(std::memory_order_acquire)) { ++it; continue; }
				if (!j.ok) NoteFailedRead(j);
				else {
					g_failedReads.erase(j.part.get());
					const void* raw = nullptr;
					std::uint64_t hash = 0;
					auto* sp = ReadSource(*j.body, raw, hash);
					if (sp == j.part.get() && raw == j.raw && hash == j.hash) {
						KeepRead(*j.body);
						if (j.ms > 2.0) spdlog::info("perf: read ahead '{}' took {:.1f} ms on the worker ({} vertices)", j.name, j.ms, j.body->rest.size());
					}
				}
				it = g_readJobs.erase(it);   // (the job's references let go here, on the game thread)
			}
			if (g_time < g_readScanNext || g_readJobs.size() >= 24 || FrameLeft() < 1.0) return;
			g_readScanNext = g_time + 0.5f;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			if (!pc) return;
			const V3 pp = P3(pc->GetPosition());
			std::vector<RE::Actor*> actors;
			if (pc->IsInCombat()) actors.push_back(pc);
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get(); a && !a->IsDead() && a->IsInCombat() && a->Get3D(false) && len(P3(a->GetPosition()) - pp) < 3000.f)
						actors.push_back(a.get());
			int added = 0;
			std::unordered_set<const void*> seen;   // meshes in this fight, each counted once
			std::size_t fightVerts = 0;
			for (auto* a : actors) {
				if (added >= 12) break;
				RE::BSVisit::TraverseScenegraphGeometries(a->Get3D(false), [&](RE::BSGeometry* g) {
					if (added >= 12) return RE::BSVisit::BSVisitControl::kStop;
					auto* t = g ? g->AsTriShape() : nullptr;
					if (!t || t->AsDynamicTriShape() || t->GetFlags().any(RE::NiAVObject::Flag::kHidden) || g_bodies.contains(t))
						return RE::BSVisit::BSVisitControl::kContinue;
					if (OwnLayerName(t->name.c_str() ? t->name.c_str() : "")) return RE::BSVisit::BSVisitControl::kContinue;
					auto* si = t->GetGeometryRuntimeData().skinInstance.get();
					if (!si || !si->skinData || !si->bones || !si->skinPartition) return RE::BSVisit::BSVisitControl::kContinue;
					auto* sp = si->skinPartition.get();
					if (sp->vertexCount > kMaxPieceVerts || sp->vertexCount < 3 || !seen.insert(sp).second) return RE::BSVisit::BSVisitControl::kContinue;
					// a fight with more than the cache holds: the rest is read when hit, not read ahead over and over
					if (fightVerts + sp->vertexCount > kMaxReadVerts) return RE::BSVisit::BSVisitControl::kContinue;
					fightVerts += sp->vertexCount;
					if (auto kept = g_reads.find(sp); kept != g_reads.end()) {
						kept->second.used = g_time;   // (still in the fight: older ones go first)
						return RE::BSVisit::BSVisitControl::kContinue;
					}
					if (std::any_of(g_readJobs.begin(), g_readJobs.end(), [&](auto& j) { return j->part.get() == sp; }))
						return RE::BSVisit::BSVisitControl::kContinue;
					auto j = std::make_unique<ReadJob>();
					j->body = std::make_unique<Body>();
					j->body->geom = RE::NiPointer<RE::BSTriShape>(t);
					j->body->kind = KindOf(t->GetUserData());
					if (!ReadSource(*j->body, j->raw, j->hash)) return RE::BSVisit::BSVisitControl::kContinue;
					if (auto f = g_failedReads.find(sp); f != g_failedReads.end() && g_time < f->second.next && f->second.raw == j->raw && f->second.hash == j->hash)
						return RE::BSVisit::BSVisitControl::kContinue;
					j->geom = RE::NiPointer<RE::BSTriShape>(t);
					j->part = RE::NiPointer<RE::NiSkinPartition>(sp);
					j->name = t->name.c_str() ? t->name.c_str() : "";
					j->gdesc = t->GetGeometryRuntimeData().vertexDesc;
					j->worldT = P3(t->world.translate);
					j->nBones = si->skinData->bones;
					j->M.resize(j->nBones);
					for (std::uint32_t i = 0; i < j->nBones; ++i) {
						auto* bn = si->bones[i];
						if (!bn) return RE::BSVisit::BSVisitControl::kContinue;
						j->M[i] = bn->world * si->skinData->boneData[i].skinToBone;
					}
					StartReadWorker();
					{
						std::scoped_lock lk(g_readWorker->m);
						g_readWorker->q.push_back(j.get());
					}
					g_readWorker->cv.notify_one();
					g_readJobs.push_back(std::move(j));
					++added;
					return RE::BSVisit::BSVisitControl::kContinue;
				});
			}
		}

		// a_stump: a dismemberment mod's stump piece. Those get room past uMaxBodies (the body pieces already
		// bleeding at a fight fill it, and then no stump took a ring), and a failed reading is tried again later
		// (a stump piece can be read the moment it appears, before its bones have settled)
		const char* g_getBodyWhy = "";
		// pieces a drop touched that are not read yet: read later, within the frame budget
		std::vector<RE::NiPointer<RE::BSTriShape>> g_readLater;

		// a_later: when the piece is not read yet and the frame has no time left, queue the read and return nothing
		// (a drop landing on someone not yet bleeding read their whole body or armour in that frame: 13 ms)
		bool g_scarRead = false;               // StepScars is reading a piece for its scars (a player kept clean still gets them)
		bool g_keepClean = false;              // the player takes no blood (bPlayerBlood=0, or Shift + iCleanKey)
		bool KeptClean(RE::BSTriShape* tri);   // PlayerBlood.inl: the player's pieces take no blood
		Body* GetBody(RE::BSTriShape* tri, bool a_stump = false, bool a_later = false)
		{
			static std::unordered_set<const void*> failed2;
			static std::unordered_map<const void*, int> stumpTries;
			g_getBodyWhy = "";
			// (a stump piece is read with its own rules, which allow the collapsed part: an ordinary read of it that
			// failed earlier, from a drop or a run, must not keep it from its blood ring)
			if (failed2.contains(tri) && !(a_stump && stumpTries[tri] < 6)) { g_getBodyWhy = "it failed to read before"; return nullptr; }
			if (tri && tri->name.c_str() && (std::string_view(tri->name.c_str()) == "RealBlood Sheet" || std::string_view(tri->name.c_str()) == "RealBlood Wound"))
				return nullptr;   // our own red layer: paint the piece under it instead
			if (!g_scarRead && KeptClean(tri)) { g_getBodyWhy = "the player is kept clean (bPlayerBlood)"; return nullptr; }
			auto it = g_bodies.find(tri);
			if (it != g_bodies.end())
				return it->second.get();
			if (g_bodies.size() >= s.maxBodies + (a_stump ? 24u : 0u)) { g_getBodyWhy = "too many body pieces bleeding already"; return nullptr; }
			if (a_later && FrameLeft() < 3.0) {
				if (g_readLater.size() < 32 && std::none_of(g_readLater.begin(), g_readLater.end(), [&](auto& r) { return r.get() == tri; }))
					g_readLater.emplace_back(tri);
				g_getBodyWhy = "read later";
				return nullptr;
			}
			auto b = std::make_unique<Body>();
			b->geom = RE::NiPointer<RE::BSTriShape>(tri);
			b->kind = KindOf(tri->GetUserData());
			b->rng.s = 0x9E3779B1u ^ std::uint32_t(reinterpret_cast<std::uintptr_t>(tri));
			const auto tb0 = std::chrono::steady_clock::now();
			const bool recalled = RecallRead(*b);
			const bool built = recalled || Build(*b);
			if (built && !recalled) KeepRead(*b);
			if (const double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count(); bms > 2.0)
				spdlog::info("perf: reading '{}' took {:.1f} ms ({} vertices{})", tri->name.c_str(), bms, b->rest.size(), recalled ? ", remembered" : "");
			if (!built) {
				g_getBodyWhy = "its skin data could not be read";
				if (a_stump) {
					if (stumpTries.size() > 512) stumpTries.clear();
					if (++stumpTries[tri] >= 6) failed2.insert(tri);
				} else failed2.insert(tri);
				return nullptr;
			}
			Body* nb = g_bodies.emplace(tri, std::move(b)).first->second.get();
			if (auto fz = g_frozen.find(tri); fz != g_frozen.end()) {
				// its blood layer was kept while nobody bled on it: carry on painting into it
				nb->sheet = std::move(fz->second.sheet);
				g_frozen.erase(fz);
				Dbg("sheet: '{}' bleeds again - its kept blood layer is back in use", tri->name.c_str());
			}
			return nb;
		}

		struct FaceHit
		{
			RE::NiPointer<RE::BSTriShape> head;
			V3                            target, fwd;
			int                           stage;
		};
		std::vector<FaceHit> g_faceHits;

		// a run that reaches the edge of its mesh piece (neckline, collar, sleeve) carries on over the next piece
		struct Hop
		{
			RE::NiPointer<RE::NiAVObject> root;
			const void*                   from;
			V3                            at;
			Run                           run;
		};
		std::vector<Hop> g_hops;



		// ---- cheap posing for the drops: the bones only (M), and single triangles on demand
		bool PoseBones(Body& b)
		{
			if (b.bonesFrame == g_frame && b.M.size() >= b.nBones) return true;
			auto* si = b.geom ? b.geom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			if (!si || !si->skinData || !si->bones) return false;
			b.M.resize(b.nBones);
			for (std::uint32_t i = 0; i < b.nBones; ++i) {
				auto* bn = si->bones[i];
				if (!bn) return false;
				b.M[i] = bn->world * si->skinData->boneData[i].skinToBone;
			}
			b.bonesFrame = g_frame;
			return true;
		}
		void PoseTri(Body& b, std::int32_t tri)
		{
			for (int c = 0; c < 3; ++c) {
				const auto v = b.mesh.idx[tri * 3 + c];
				RE::NiPoint3 p{}, n{};
				const RE::NiPoint3 r = N3(b.rest[v]), rn = N3(b.restN[v]);
				for (int k = 0; k < 4; ++k) {
					const float wk = b.w[v][k];
					if (wk <= 0.f) continue;
					const auto& M = b.M[b.bone[v][k]];
					p += (M * r) * wk;
					n += (M.rotate * rn) * wk;
				}
				b.mesh.pos[v] = P3(p);
				b.mesh.nrm[v] = P3(n);
			}
		}
		// a world point into the rest pose, through the bone nearest it
		V3 WorldToRest(Body& b, const V3& p)
		{
			auto* si = b.geom->GetGeometryRuntimeData().skinInstance.get();
			std::uint32_t best = 0;
			float bd = 1e30f;
			for (std::uint32_t i = 0; i < b.nBones; ++i)
				if (auto* bn = si->bones[i]) {
					const float d = len(P3(bn->world.translate) - p);
					if (d < bd) { bd = d; best = i; }
				}
			return P3(b.M[best].Invert() * N3(p));
		}
		float NearestNear(Body& b, const V3& p, float maxDist, std::int32_t& tri, V3& bary);
		// the nearest point of the rest pose (grid built once)
		float NearestRest(Body& b, const V3& p, float maxDist, std::int32_t& tri, V3& bary)
		{
			std::swap(b.mesh.pos, b.rest);
			std::swap(b.grid, b.restGrid);
			const auto pf = b.poseFrame;
			b.poseFrame = 0xFFFFFFFFFFFFFFFEull;   // the rest grid's own "frame": built once, kept
			const float d = NearestNear(b, p, maxDist, tri, bary);
			b.poseFrame = pf;
			std::swap(b.grid, b.restGrid);
			std::swap(b.mesh.pos, b.rest);
			return d;
		}

		bool PoseOnce(Body& b)
		{
			if (b.poseFrame == g_frame) return true;
			if (!Pose(b)) return false;
			b.poseFrame = g_frame;
			return true;
		}

		// ---- the visible skinned pieces a drop or a blade can meet, listed once a frame for each person: every step of
		// every drop walked everybody's whole scene graph. Emptied at the start and end of each Update.
		struct Piece { RE::NiPointer<RE::BSTriShape> t; int feat; };
		std::unordered_map<const RE::NiAVObject*, std::vector<Piece>> g_pieces;
		const std::vector<Piece>& PiecesOf(RE::NiAVObject* root)
		{
			auto [it, fresh] = g_pieces.try_emplace(root);
			if (!fresh) return it->second;
			auto& out = it->second;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance)
					return RE::BSVisit::BSVisitControl::kContinue;
				const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
				if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
					return RE::BSVisit::BSVisitControl::kContinue;
				const int feat = FeatureOf(t);
				if (feat == 6 || feat == 16 || feat < 0)
					return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				out.push_back({ RE::NiPointer<RE::BSTriShape>(t), feat });
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			return out;
		}

		void PaintStroke(Body& b, const RunPoint& A, const RunPoint& B, float wA, float wB, bool cut);

		void DoMirrors()
		{
			for (auto& m : g_mirrors) {
				if (!m.root) continue;
				RE::BSVisit::TraverseScenegraphGeometries(m.root.get(), [&](RE::BSGeometry* g) {
					auto* t = g ? g->AsTriShape() : nullptr;
					if (!t || t == m.from || !t->GetGeometryRuntimeData().skinInstance)
						return RE::BSVisit::BSVisitControl::kContinue;
					const int feat = FeatureOf(t);
					if (feat == 6 || feat == 16 || feat < 0)
						return RE::BSVisit::BSVisitControl::kContinue;
					for (RE::NiAVObject* o = t; o; o = o->parent)
						if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled())
							return RE::BSVisit::BSVisitControl::kContinue;
					if (len(P3(t->worldBound.center) - m.at) > t->worldBound.radius + 2.f)
						return RE::BSVisit::BSVisitControl::kContinue;
					Body* c = GetBody(t, false, true);
					if (!c || !PoseOnce(*c))
						return RE::BSVisit::BSVisitControl::kContinue;
					std::int32_t tri; V3 bc;
					if (NearestNear(*c, m.at, 1.5f, tri, bc) > 1.5f || tri < 0) {
						c->mirLast.erase(m.key);
						return RE::BSVisit::BSVisitControl::kContinue;
					}
					const RunPoint cur{ tri, bc, 1.f, 0.f };
					c->wantSheet = true;
					c->idle = 0.f;
					auto it = c->mirLast.find(m.key);
					if (it != c->mirLast.end() && c->sheet)
						PaintStroke(*c, it->second, cur, m.w, m.w, false);
					c->mirLast[m.key] = cur;
					return RE::BSVisit::BSVisitControl::kContinue;
				});
			}
			g_mirrors.clear();
		}


		// ================= flying blood drops that land on people (TTWVR drops) =================
		// Drops leave a wound, fly ballistically (g = 686.6 units/s^2) and, where they meet anyone's body
		// or clothes (the victim, the attacker, bystanders), stain that spot of the red layer. The splat is
		// stretched along the drop's flight by 1/sin(impact angle), like TTWVR's stains.
		struct Drop
		{
			V3          p, v;
			float       r, age = 0.f;
			const void* skip;   // the piece it left from: ignored for its first moments
			float       shown = 0.f;   // unused
			RE::NiPointer<RE::BSTempEffectParticle> fx;   // our own drop model (meshes\RealBlood\drop.nif), moved with it
			bool        tinted = false;
			int         kind = kRed;
			float       wait = 0.f;   // time it stood still because the frame's budget was spent: made up when it moves
			bool        mute = false;   // only seen: leaves no mark where it lands (most drops of a stream)
			bool          hasFrom = false;   // where it set off and whose body that was (looked at on its first step)
			V3            from{};
			std::uint32_t owner = 0;
		};
		bool SplashTooFar(RE::BSTriShape* a_piece, std::uint32_t a_owner, const V3& a_from, const V3& a_at);   // PlayerBlood.inl
		// the drop model's effect shader draws unlit (full bright whatever the light): give it a dark blood colour.
		// Absolute values, never scaled from what is there: the material can be shared by every drop.
		void TintDrop(RE::NiAVObject* a_obj, int a_kind)
		{
			if (!a_obj) return;
			const float k = std::max(0.f, s.dropBrightness);
			const auto& dc = kLook[a_kind].drop;
			const RE::NiColorA col = a_kind == kRed ? RE::NiColorA{ s.dropR * k, s.dropG * k, s.dropB * k, 1.f } : RE::NiColorA{ dc[0] * k, dc[1] * k, dc[2] * k, 1.f };
			RE::BSVisit::TraverseScenegraphGeometries(a_obj, [&](RE::BSGeometry* g) {
				auto* esp = g ? netimmerse_cast<RE::BSEffectShaderProperty*>(g->GetGeometryRuntimeData().properties[RE::BSGeometry::States::kEffect].get()) : nullptr;
				auto* mat = esp ? static_cast<RE::BSEffectShaderMaterial*>(esp->material) : nullptr;
				if (mat) {
					mat->baseColor = col;
					mat->baseColorScale = 1.f;
				}
				return RE::BSVisit::BSVisitControl::kContinue;
			});
		}

		std::uint32_t g_beadCount = 0;   // beads alive, all bodies
		// Our drops, beads and stump rings are the game's particle effects. After Spawn the game copies the model on a
		// background thread (its clone task) and hands the copy to the effect later. Ending an effect before its copy
		// arrived let that task find the effect already taken apart: the Dec 20 and Dec 24 crashes, both inside the
		// game's particle copy code with a few hundred drops about. So an effect still waiting for its model is parked
		// here, held, and ended only once the model is there (or left to its own short lifetime if it never comes).
		struct PendingFx { RE::NiPointer<RE::BSTempEffectParticle> fx; float since; };
		std::vector<PendingFx> g_fxPending;
		constexpr std::uint32_t kFxPerFrame = 8;     // new particle effects a frame, all kinds together
		constexpr std::size_t   kFxPendingMax = 48;  // copies still waiting: no new effect while this many are
		std::uint32_t           g_fxThisFrame = 0;
		std::uint64_t           g_fxFrameNo = ~0ull;
		bool CanSpawnFx()
		{
			if (g_fxFrameNo != g_frame) { g_fxFrameNo = g_frame; g_fxThisFrame = 0; }
			if (g_fxThisFrame >= kFxPerFrame || g_fxPending.size() >= kFxPendingMax) return false;
			++g_fxThisFrame;
			return true;
		}
		// A cell can be the player's while its 3D isn't there (a load, a door, a fast travel). Spawning an effect into it
		// then makes the game attach the copy to a stand-in node of its own, and the Dec 25 crash from Nexus (Real Blood
		// calling into Spawn with drop.nif, then a write into the game's read-only data) fits that. So effects are only
		// spawned into a cell whose 3D is loaded, with the player in the world and no loading screen up.
		bool CellTakesFx(RE::TESObjectCELL* a_cell)
		{
			if (!a_cell || !a_cell->IsAttached()) return false;
			auto* ld = a_cell->GetRuntimeData().loadedData;
			if (!ld || !ld->cell3D) return false;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			if (!pc || !pc->Get3D() || pc->GetParentCell() != a_cell) return false;
			if (auto* ui = RE::UI::GetSingleton(); ui && ui->IsMenuOpen(RE::LoadingMenu::MENU_NAME)) return false;
			return true;
		}
		RE::BSTempEffectParticle* SpawnFx(RE::TESObjectCELL* a_cell, float a_life, const char* a_model, const RE::NiMatrix3& a_m, const RE::NiPoint3& a_at, float a_scale)
		{
			if (!CellTakesFx(a_cell) || !CanSpawnFx()) return nullptr;
			return RE::BSTempEffectParticle::Spawn(a_cell, a_life, a_model, a_m, a_at, a_scale, 7, nullptr);
		}
		// our own effects' model, only while the effect still stands in a loaded scene: the game may have taken a
		// detached effect apart (its cell unloaded), and nothing of it is ours to move then
		RE::NiAVObject* LiveFxObject(RE::BSTempEffectParticle* a_fx)
		{
			if (!a_fx || a_fx->age >= a_fx->lifetime || !CellTakesFx(a_fx->cell)) return nullptr;
			auto* o = a_fx->particleObject.get();
			return o && o->parent ? o : nullptr;
		}
		void EndFx(RE::BSTempEffectParticle* a_fx)
		{
			if (auto* o = a_fx->particleObject.get()) o->GetFlags().set(RE::NiAVObject::Flag::kHidden);
			a_fx->lifetime = 0.f;
			a_fx->age = 1.f;
		}
		void KillFx(RE::NiPointer<RE::BSTempEffectParticle>& a_fx)
		{
			if (!a_fx) return;
			if (a_fx->particleObject) EndFx(a_fx.get());
			else g_fxPending.push_back({ a_fx, g_time });
			a_fx.reset();
		}
		// every frame: end the parked effects whose model has arrived
		void SettleFx()
		{
			std::erase_if(g_fxPending, [](PendingFx& p) {
				if (!p.fx) return true;
				if (p.fx->particleObject) { EndFx(p.fx.get()); return true; }
				return g_time - p.since > 10.f || g_time < p.since;   // never came: its own lifetime (2-30 s) ends it
			});
		}
		void Body::Beads::Kill(std::uint32_t a_key)
		{
			auto it = fx.find(a_key);
			if (it == fx.end()) return;
			KillFx(it->second);
			fx.erase(it);
			if (g_beadCount) --g_beadCount;
		}
		void Body::Beads::KillAll()
		{
			for (auto& [k, f] : fx) { KillFx(f); if (g_beadCount) --g_beadCount; }
			fx.clear();
		}

		// every frame: a bead of blood at the head of each running run (the first few of each wound), glued to
		// the skin through its triangle and pushed out a hair along the skin's normal, nose pointing down the
		// skin the way the blood falls
		void UpdateBeads(Body& b, bool a_attached)
		{
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cell = pc ? pc->GetParentCell() : nullptr;
			if (!s.runBeads || !s.drawDrops || !a_attached || !cell || b.wounds.empty()) { b.beads.KillAll(); return; }
			if (!PoseBones(b)) return;
			for (std::size_t wi = 0; wi < b.wounds.size() && wi < 256; ++wi) {
				std::uint32_t used = 0;
				auto& runs = b.wounds[wi].runs;
				for (std::size_t ri = 0; ri < runs.size() && ri < 256; ++ri) {
					const std::uint32_t key = std::uint32_t(wi << 8 | ri);
					auto& r = runs[ri];
					const bool want = r.alive && r.tri >= 0 && r.pts.size() >= 2 && used < s.runBeadsPerWound;
					if (!want) { b.beads.Kill(key); continue; }
					auto it = b.beads.fx.find(key);
					if (it == b.beads.fx.end() && g_beadCount >= s.maxRunBeads) continue;
					++used;
					PoseTri(b, r.tri);
					const auto i0 = b.mesh.idx[r.tri * 3], i1 = b.mesh.idx[r.tri * 3 + 1], i2 = b.mesh.idx[r.tri * 3 + 2];
					V3 n = cross(b.mesh.pos[i1] - b.mesh.pos[i0], b.mesh.pos[i2] - b.mesh.pos[i0]);
					if (len(n) < 1e-6f) continue;
					n = norm(n);
					if (dot(n, b.mesh.nrm[i0] + b.mesh.nrm[i1] + b.mesh.nrm[i2]) < 0.f) n = n * -1.f;
					V3 f = V3{ 0, 0, -1 } - n * -n.z;   // down, along the skin
					if (len(f) < 0.05f) f = norm(cross(n, std::fabs(n.x) < 0.9f ? V3{ 1, 0, 0 } : V3{ 0, 1, 0 }));
					else f = norm(f);
					const V3 x = norm(cross(f, n));
					const V3 z = cross(x, f);
					const float scale = std::clamp(r.width * 0.6f, 0.4f, 1.f) * s.runBeadScale * s.dropScale;
					const V3 at = b.mesh.Point(r.tri, r.bary) + n * (0.25f * scale);
					RE::NiMatrix3 m;
					m.entry[0][0] = x.x; m.entry[0][1] = f.x; m.entry[0][2] = z.x;
					m.entry[1][0] = x.y; m.entry[1][1] = f.y; m.entry[1][2] = z.y;
					m.entry[2][0] = x.z; m.entry[2][1] = f.z; m.entry[2][2] = z.z;
					if (it != b.beads.fx.end() && it->second && it->second->age > it->second->lifetime - 1.f) {
						b.beads.Kill(key);   // its effect is about to run out: a fresh one in its place
						it = b.beads.fx.end();
					}
					if (it == b.beads.fx.end()) {
						RE::NiPointer<RE::BSTempEffectParticle> fx(SpawnFx(cell, 20.f, DropModel(b.kind), m, N3(at), scale));
						if (!fx) continue;
						it = b.beads.fx.emplace(key, fx).first;
						++g_beadCount;
					}
					auto* obj = LiveFxObject(it->second.get());
					if (!obj) continue;
					TintDrop(obj, b.kind);
					// a bead: a little longer than it is wide, flattened against the skin
					RE::NiMatrix3 ms = m;
					for (int k = 0; k < 3; ++k) { ms.entry[k][0] *= 0.85f; ms.entry[k][1] *= 1.3f; ms.entry[k][2] *= 0.6f; }
					RE::NiTransform w;
					w.rotate = ms;
					w.translate = N3(at);
					w.scale = scale;
					obj->local = obj->parent ? obj->parent->world.Invert() * w : w;
					obj->GetFlags().reset(RE::NiAVObject::Flag::kHidden);
					RE::NiUpdateData ud{};
					obj->Update(ud);
				}
			}
		}
		std::vector<Drop> g_drops;

		// A splat is queued and painted in the frame loop, a few milliseconds a frame for all bodies: a stump's ring
		// is a few hundred splats, and a splat on a small gore piece whose texture is stretched far covers a large
		// part of its blood layer, so painting them at once stalled the game for a tenth of a second or more.
		void PaintSplat(Body& b, std::int32_t tri, const V3& bc, const V3& vel, float r, int kind = -1)
		{
			if (tri < 0) return;
			if (b.pendingSplats.size() < 4000) {
				b.rng();
				b.pendingSplats.push_back({ tri, bc, vel, r, kind < 0 ? b.kind : kind, b.rng.s | 1u, 0 });
			}
			if (!b.sheet) b.wantSheet = true;
		}

		// paints the splat's stamps from sp.stage on, checking the clock between stamps (one splat is up to about nine
		// stamps); true when it is finished, false when the time ran out (sp.stage says where to go on)
		bool PaintSplatNow(Body& b, Body::Splat& sp, std::chrono::steady_clock::time_point a_until)
		{
			const std::int32_t tri = sp.tri;
			const V3& bc = sp.bc;
			const V3& vel = sp.vel;
			const float r = sp.r;
			const int kind = sp.kind;
			auto* sh = b.sheet.get();
			if (!sh || tri < 0 || std::size_t(tri) * 3 + 2 >= b.mesh.idx.size()) return true;
			const auto i0 = b.mesh.idx[tri * 3], i1 = b.mesh.idx[tri * 3 + 1], i2 = b.mesh.idx[tri * 3 + 2];
			// world <-> uv on this triangle (posed)
			const V3 e1 = b.mesh.pos[i1] - b.mesh.pos[i0], e2 = b.mesh.pos[i2] - b.mesh.pos[i0];
			const float u1 = b.uv[i1][0] - b.uv[i0][0], v1 = b.uv[i1][1] - b.uv[i0][1];
			const float u2 = b.uv[i2][0] - b.uv[i0][0], v2 = b.uv[i2][1] - b.uv[i0][1];
			const float det = u1 * v2 - u2 * v1;
			if (std::fabs(det) < 1e-12f) return true;
			const V3 T = (e1 * v2 - e2 * v1) * (1.f / det), B = (e2 * u1 - e1 * u2) * (1.f / det);   // dP/du, dP/dv
			const float tt = dot(T, T), tb = dot(T, B), bbv = dot(B, B), g = tt * bbv - tb * tb;
			if (g < 1e-12f) return true;
			auto toUV = [&](const V3& w) {
				const float a = dot(w, T), c = dot(w, B);
				return std::array<float, 2>{ (a * bbv - c * tb) / g, (c * tt - a * tb) / g };
			};
			V3 n = norm(cross(e1, e2));
			if (dot(n, b.mesh.nrm[i0] + b.mesh.nrm[i1] + b.mesh.nrm[i2]) < 0.f) n = n * -1.f;
			const V3 vd = norm(vel);
			const float c = std::clamp(-dot(n, vd), 0.05f, 1.f);
			const float e = std::clamp(std::sin(84.f * 0.0174533f) / std::sin(std::max(std::asin(c), 2.f * 0.0174533f)), 1.f, 4.f);
			V3 along = vd - n * dot(vd, n);
			along = len(along) > 1e-3f ? norm(along) : norm(T);
			const V3 side = norm(cross(n, along));
			const auto uvc = UVAt(b, tri, bc);
			const float N = float(kSheetN);
			auto stamp = [&](const std::array<float, 2>& cuv, float rad, float elong) {
				const auto ma = toUV(along * (rad * std::sqrt(elong))), mi = toUV(side * (rad / std::sqrt(elong)));
				const float ax = ma[0] * N, ay = ma[1] * N, bx = mi[0] * N, by = mi[1] * N;
				const float dd = ax * by - ay * bx;
				if (std::fabs(dd) < 1e-4f) return;
				const float cx = (cuv[0] - std::floor(cuv[0])) * N, cy = (cuv[1] - std::floor(cuv[1])) * N;
				const float ex = std::fabs(ax) + std::fabs(bx) + 1.f, ey = std::fabs(ay) + std::fabs(by) + 1.f;
				const int x0 = std::max(0, int(cx - ex)), x1 = std::min(kSheetN - 1, int(cx + ex));
				const int y0 = std::max(0, int(cy - ey)), y1 = std::min(kSheetN - 1, int(cy + ey));
				if ((x1 - x0) * (y1 - y0) > 120000) return;
				const float px = std::sqrt(ax * ax + ay * ay) + 1e-3f;
				const float sharp = std::max(2.f, std::min(px, 8.f));
				const float solid = 1.f - 1.f / sharp;   // nearer than this the pixel is full blood whatever the noise
				for (int y = y0; y <= y1; ++y)
					for (int x = x0; x <= x1; ++x) {
						const float qx = x + 0.5f - cx, qy = y + 0.5f - cy;
						const float lu = (qx * by - qy * bx) / dd, lv = (ax * qy - ay * qx) / dd;
						const float d0 = std::sqrt(lu * lu + lv * lv);
						// (the noise scales d0 by 0.725 to 1.275: outside or deep inside it changes nothing)
						if (d0 * 0.725f >= 1.f) continue;
						// a ragged rim, not a perfect disc
						const float d = d0 * 1.275f <= solid ? d0 : d0 * (1.f + (VNoise(x / 2.2f + 3.f, y / 2.2f) - 0.5f) * 0.55f);
						const float a = std::clamp((1.f - d) * sharp, 0.f, 1.f);
						if (a <= 0.f) continue;
						auto* q = &sh->rgba[(std::size_t(y) * kSheetN + x) * 4];
						q[0] = std::uint8_t(q[0] + (kLook[kind].r - q[0]) * a);
						q[1] = std::uint8_t(q[1] + (kLook[kind].g - q[1]) * a);
						q[2] = std::uint8_t(q[2] + (kLook[kind].b - q[2]) * a);
						q[3] = std::uint8_t(std::max(float(q[3]), a * 255.f));
					}
				sh->dx0 = std::min(sh->dx0, x0); sh->dy0 = std::min(sh->dy0, y0);
				sh->dx1 = std::max(sh->dx1, x1); sh->dy1 = std::max(sh->dy1, y1);
			};
			if (sp.stage == 0) {
				stamp(uvc, r, e);
				sp.stage = 1;
			}
			// satellites thrown ahead along the flight (their numbers from the splat's own seed: the same pattern
			// whichever frame paints them)
			Rng rr;
			rr.s = sp.seed ? sp.seed : 0x9E3779B1u;
			const int sats = 1 + int(rr() * 4.f * std::min(e, 2.f));
			for (int i = 0; i < sats; ++i) {
				const float f0 = rr(), f1 = rr(), f2 = rr();
				if (i + 1 < sp.stage) continue;   // painted in an earlier frame
				if (std::chrono::steady_clock::now() > a_until) { sp.stage = std::uint8_t(i + 1); return false; }
				const V3 off = along * (r * (1.6f + f0 * 1.6f) * std::sqrt(e)) + side * ((f1 - 0.5f) * r * 1.2f);
				const auto o = toUV(off);
				stamp({ uvc[0] + o[0], uvc[1] + o[1] }, r * (0.2f + f2 * 0.25f), std::max(1.f, e * 0.6f));
			}
			++b.stat[5];
			return true;
		}

		void SpawnDrops(const V3& at, const V3& n, const V3& attack, int count, const void* skip, Rng& rng, int kind)
		{
			const V3 t = norm(attack - n * dot(attack, n));
			for (int i = 0; i < count && g_drops.size() < 250; ++i) {
				const float roll = rng();
				if (roll < 0.35f) {
					// weak: dribbles out and falls back onto the wounded person themselves
					V3 d = n * (0.5f + rng() * 0.5f) + V3{ rng() - 0.5f, rng() - 0.5f, -0.3f - rng() * 0.5f } * 0.7f;
					g_drops.push_back({ at + n * 0.6f, norm(d) * (12.f + rng() * 45.f), 0.3f + rng() * 0.5f, 0.f, nullptr });
					g_drops.back().kind = kind;
					continue;
				}
				const bool back = roll < 0.55f;
				V3 d = n * (0.6f + rng() * 0.6f) + (back ? t * -0.5f : t * 0.6f) +
				       V3{ rng() - 0.5f, rng() - 0.5f, rng() * 0.6f - 0.1f } * 0.8f;
				const float speed = ((back ? 90.f : 140.f) + rng() * 220.f) * s.spurtRange;
				g_drops.push_back({ at + n * 1.2f, norm(d) * speed, 0.25f + rng() * 0.45f, 0.f, skip });
				g_drops.back().kind = kind;
			}
		}


		// ---- spurts: a visible spray leaves the wound (Sanguine Symphony's own spray effect) and the drops
		// it throws are the simulated ones that stain whoever they land on. Deep wounds keep pulsing.
		std::string g_spurtModel;   // Sanguine Symphony's blood hit burst (at the wound)
		std::string g_dropModel;    // Sanguine Symphony's flying blood spray (each drop)
		struct Pulse
		{
			RE::BSTriShape* geom;
			std::int32_t    tri;
			V3              bc, attack;
			int             left;
			float           next, gap;
			bool            heavy;
		};
		std::vector<Pulse> g_pulses;

		// a model aimed along dir: bursts point their +Z that way, flying sprays their +Y (projectile style)
		void SpawnModel(const std::string& model, const V3& at, const V3& dir, float scale, float life, bool alongY)
		{
			if (model.empty()) return;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cell = pc ? pc->GetParentCell() : nullptr;
			if (!cell) return;
			const V3 f = norm(dir);
			V3 side = cross(V3{ 0, 0, 1 }, f);
			if (len(side) < 1e-3f) side = V3{ 1, 0, 0 };
			side = norm(side);
			V3 x, y, z;
			if (alongY) { y = f; x = norm(cross(y, V3{ 0, 0, 1 })); if (len(cross(y, V3{ 0, 0, 1 })) < 1e-3f) x = V3{ 1, 0, 0 }; z = cross(x, y); }
			else { z = f; x = side; y = cross(z, x); }
			RE::NiMatrix3 m;
			m.entry[0][0] = x.x; m.entry[0][1] = y.x; m.entry[0][2] = z.x;
			m.entry[1][0] = x.y; m.entry[1][1] = y.y; m.entry[1][2] = z.y;
			m.entry[2][0] = x.z; m.entry[2][1] = y.z; m.entry[2][2] = z.z;
			SpawnFx(cell, life, model.c_str(), m, RE::NiPoint3{ at.x, at.y, at.z }, scale);
		}
		void SpawnSpurt(const V3& at, const V3& dir, float scale) { SpawnModel(g_spurtModel, at, dir, scale * std::sqrt(s.spurtRange), 2.0f, false); }

		// one gush from a wound point: the visible spray plus the drops that paint where they land
		void Gush(Body& b, std::int32_t tri, const V3& bc, const V3& attack, int drops, float scale)
		{
			const auto j0 = b.mesh.idx[tri * 3], j1 = b.mesh.idx[tri * 3 + 1], j2 = b.mesh.idx[tri * 3 + 2];
			V3 wn = norm(cross(b.mesh.pos[j1] - b.mesh.pos[j0], b.mesh.pos[j2] - b.mesh.pos[j0]));
			if (dot(wn, b.mesh.nrm[j0] + b.mesh.nrm[j1] + b.mesh.nrm[j2]) < 0.f) wn = wn * -1.f;
			const V3 at = b.mesh.Point(tri, bc);
			const V3 t = attack - wn * dot(attack, wn);
			const V3 dir = norm(wn * 0.85f + (len(t) > 1e-3f ? norm(t) * 0.45f : V3{}) + V3{ 0, 0, 0.15f });
			SpawnSpurt(at + wn * 0.8f, dir, scale);
			SpawnDrops(at, wn, attack, drops, b.geom.get(), b.rng, b.kind);
		}

		void AddPulses(RE::BSTriShape* g, std::int32_t tri, const V3& bc, const V3& attack, bool heavy)
		{
			if (g_pulses.size() < 64)
				g_pulses.push_back({ g, tri, bc, attack, heavy ? 5 : 2, g_time + 0.45f, heavy ? 0.55f : 0.8f, heavy });
		}

		void ProcessPulses()
		{
			std::vector<Pulse> keep;
			for (auto& p : g_pulses) {
				if (p.next > g_time) { keep.push_back(p); continue; }
				auto it = g_bodies.find(p.geom);
				if (it == g_bodies.end() || !Pose(*it->second)) continue;
				Gush(*it->second, p.tri, p.bc, p.attack, p.heavy ? 6 + int(it->second->rng() * 6) : 3 + int(it->second->rng() * 4), p.heavy ? 0.8f : 0.55f);
				if (--p.left > 0) { p.next = g_time + p.gap * (0.8f + it->second->rng() * 0.4f); p.gap *= 1.25f; keep.push_back(p); }
			}
			g_pulses.swap(keep);
		}

		// where a drop's step meets the world (not people): point, surface normal, what it hit
		struct WorldHitInfo
		{
			V3                  p, n;
			RE::NiAVObject*     obj = nullptr;
			RE::TESObjectREFR*  ref = nullptr;
		};
		bool WorldHit(const V3& a, const V3& e, WorldHitInfo& out)
		{
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cell = pc ? pc->GetParentCell() : nullptr;
			auto* world = cell ? cell->GetbhkWorld() : nullptr;
			if (!world) return false;
			const float sc = RE::bhkWorld::GetWorldScale();
			RE::bhkPickData pick;
			pick.rayInput.from = RE::hkVector4(a.x * sc, a.y * sc, a.z * sc, 0.f);
			pick.rayInput.to = RE::hkVector4(e.x * sc, e.y * sc, e.z * sc, 0.f);
			pick.rayInput.filterInfo = (RE::bhkCollisionFilter::GetSingleton()->GetNewSystemGroup() << 16) | std::uint32_t(RE::COL_LAYER::kLOS);
			{
				RE::BSReadLockGuard lock(world->worldLock);
				world->PickObject(pick);
			}
			if (!pick.rayOutput.HasHit())
				return false;
			out.p = a + (e - a) * std::clamp(pick.rayOutput.hitFraction, 0.f, 1.f);
			alignas(16) float q[4];
			_mm_store_ps(q, pick.rayOutput.normal.quad);
			out.n = V3{ q[0], q[1], q[2] };
			if (len(out.n) < 0.5f) out.n = a - e;
			out.n = norm(out.n);
			if (dot(out.n, e - a) > 0.f) out.n = out.n * -1.f;
			out.ref = RE::TESHavokUtilities::FindCollidableRef(*pick.rayOutput.rootCollidable);
			out.obj = RE::TESHavokUtilities::FindCollidableObject(*pick.rayOutput.rootCollidable);
			return true;
		}
		void WorldStain(const WorldHitInfo& h, const V3& vel, float r, int kind);

		void StepDrops(float dt)
		{
			if (g_drops.empty()) return;
			// everyone close enough to be hit
			std::vector<RE::NiPointer<RE::NiAVObject>> roots;
			auto addActor = [&](RE::Actor* a) {
				if (!a) return;
				if (auto* r = a->Get3D(false)) {
					for (auto& d : g_drops)
						if (len(P3(r->worldBound.center) - d.p) < r->worldBound.radius + 200.f) { roots.emplace_back(r); break; }
				}
			};
			addActor(RE::PlayerCharacter::GetSingleton());
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get()) addActor(a.get());
			// a time budget: with many drops in the air a slow frame must not make the next one slower still
			// (drops past the budget just wait for the next frame, starting with the ones that waited this time)
			using DropClock = std::chrono::steady_clock;
			const auto dropStart = DropClock::now();
			const auto budget = std::chrono::duration<double, std::milli>(std::max(1.0, std::min(double(s.dropBudgetMs), FrameLeft())));
			static std::size_t s_dropFirst = 0;
			const std::size_t nDrops = g_drops.size();
			bool overBudget = false;
			const std::size_t first = s_dropFirst;
			for (std::size_t di = 0; di < nDrops; ++di) {
				auto& d = g_drops[(first + di) % nDrops];
				if (!overBudget && di && DropClock::now() - dropStart > budget) {
					overBudget = true;
					s_dropFirst = (first + di) % nDrops;
					Dbg("drops: over the {:.1f} ms budget after {} of {} drops", budget.count(), di, nDrops);
				}
				if (overBudget) { d.wait += dt; continue; }
				// at most 4 steps a frame (long frames take longer steps): 15 steps a drop on a slow frame made the next slower
				const float ddt = std::max(dt, std::min(dt + d.wait, 0.1f));
				d.wait = 0.f;
				const int steps = std::clamp(int(std::lround(ddt * 60.f)), 1, 4);
				const float hstep = ddt / float(steps);
				if (!d.hasFrom) {
					// whose body it left from: the person whose bounds hold the point it set off from
					d.hasFrom = true;
					d.from = d.p;
					for (auto& root : roots)
						if (len(P3(root->worldBound.center) - d.p) < root->worldBound.radius * 0.9f)
							if (auto* ref = root->GetUserData()) { d.owner = ref->GetFormID(); break; }
				}
				for (int k = 0; k < steps && d.age >= 0.f; ++k) {
					const V3 a = d.p;
					d.v.z -= 686.6019f * hstep;
					const V3 e = a + d.v * hstep;
					d.age += hstep;
					bool hit = false;
					for (auto& root : roots) {
						if (hit) break;
						if (d.age < 0.05f || d.mute) break;
						for (auto& pc : PiecesOf(root.get())) {
							auto* t = pc.t.get();
							if (t == d.skip && d.age < 0.12f) continue;
							if (len(P3(t->worldBound.center) - e) > t->worldBound.radius + 2.f) continue;
							// (someone else's blood from farther than fSplashRange doesn't land on the player or a companion)
							if (SplashTooFar(t, d.owner, d.from, e)) continue;
							Body* b = GetBody(t, false, true);
							// (no full pose per frame: the bones, the drop into the rest pose, and only the struck triangle posed)
							if (!b || !PoseBones(*b)) continue;
							std::int32_t tri; V3 bc;
							NearestRest(*b, WorldToRest(*b, e), std::max(d.r + 0.3f, len(e - a) + 1.f) + 1.f, tri, bc);
							if (tri < 0) continue;
							PoseTri(*b, tri);
							const V3 q = b->mesh.Point(tri, bc);
							const float dist = len(q - e);
							const auto i0 = b->mesh.idx[tri * 3], i1 = b->mesh.idx[tri * 3 + 1], i2 = b->mesh.idx[tri * 3 + 2];
							V3 nn = norm(cross(b->mesh.pos[i1] - b->mesh.pos[i0], b->mesh.pos[i2] - b->mesh.pos[i0]));
							if (dot(nn, b->mesh.nrm[i0] + b->mesh.nrm[i1] + b->mesh.nrm[i2]) < 0.f) nn = nn * -1.f;
							const bool crossed = dot(a - q, nn) > 0.f && dot(e - q, nn) <= 0.f;
							if (dist < d.r + 0.3f || (crossed && dist < len(e - a) + 1.f)) {
								PaintSplat(*b, tri, bc, d.v, d.r * 0.9f, d.kind);
								b->idle = 0.f;
								hit = true;
								Dbg("drop landed on '{}' at {:.0f} units/s", t->name.c_str(), len(d.v));
								break;
							}
						}
					}
					if (hit || d.age > 2.5f) { d.age = -1.f; break; }
					{
						WorldHitInfo wh;
						if (WorldHit(a, e, wh)) {
							// people are handled above (their meshes, not their capsules)
							if (wh.ref && wh.ref->As<RE::Actor>()) { d.p = e; continue; }
							if (s.worldStains && !d.mute) WorldStain(wh, d.v, d.r, d.kind);
							d.age = -1.f;
							break;
						}
					}
					d.p = e;

				}
			}
			// draw: each drop is one small teardrop of blood that flies with it, nose first
			int shown = 0;
			auto* pc2 = RE::PlayerCharacter::GetSingleton();
			auto* cell2 = pc2 ? pc2->GetParentCell() : nullptr;
			for (auto& d : g_drops) {
				if (d.age < 0.f || !s.drawDrops || !cell2) {
					KillFx(d.fx);
					continue;
				}
				const V3 f = norm(d.v);
				V3 x = cross(f, V3{ 0, 0, 1 });
				if (len(x) < 1e-3f) x = V3{ 1, 0, 0 };
				x = norm(x);
				const V3 z = cross(x, f);
				RE::NiMatrix3 m;
				m.entry[0][0] = x.x; m.entry[0][1] = f.x; m.entry[0][2] = z.x;
				m.entry[1][0] = x.y; m.entry[1][1] = f.y; m.entry[1][2] = z.y;
				m.entry[2][0] = x.z; m.entry[2][1] = f.z; m.entry[2][2] = z.z;
				const float scale = std::clamp(d.r * 2.0f, 0.6f, 1.4f) * s.dropScale;
				if (!d.fx && shown < 64) {
					d.fx.reset(SpawnFx(cell2, 6.f, DropModel(d.kind), m, RE::NiPoint3{ d.p.x, d.p.y, d.p.z }, scale));
				}
				if (d.fx) {
					++shown;
					static int seen = 0;
					if (seen < 3 && d.age > 0.2f) {
						++seen;
						auto* o = d.fx->particleObject.get();
						Dbg("drop model: effect {} object {} parent {} children {} hidden {}", (void*)d.fx.get(), (void*)o, o ? (void*)o->parent : nullptr,
							o && o->AsNode() ? o->AsNode()->GetChildren().size() : 0, o ? o->GetFlags().any(RE::NiAVObject::Flag::kHidden) : false);
					}
					if (auto* obj = LiveFxObject(d.fx.get())) {
						if (!d.tinted) { TintDrop(obj, d.kind); d.tinted = true; }
						// motion streak: fast drops read as short red streaks, slow ones as round beads
						const float sp = len(d.v);
						const float stretch = std::clamp(1.f + sp / 160.f, 1.f, 4.f);
						const float thin = 1.f / std::sqrt(stretch);
						RE::NiMatrix3 ms = m;
						for (int r = 0; r < 3; ++r) {
							ms.entry[r][0] *= thin; ms.entry[r][1] *= stretch; ms.entry[r][2] *= thin;
						}
						RE::NiTransform w;
						w.rotate = ms;
						w.translate = RE::NiPoint3{ d.p.x, d.p.y, d.p.z };
						w.scale = scale;
						obj->local = obj->parent ? obj->parent->world.Invert() * w : w;
						obj->GetFlags().reset(RE::NiAVObject::Flag::kHidden);
						RE::NiUpdateData ud{};
						obj->Update(ud);
						static int placed = 0;
						if (placed < 3 && d.age > 0.2f) {
							++placed;
							const auto& wt = obj->world.translate;
							auto* cam = RE::PlayerCamera::GetSingleton();
							const auto cp = cam && cam->cameraRoot ? cam->cameraRoot->world.translate : RE::NiPoint3{};
							Dbg("drop placed: want ({:.0f} {:.0f} {:.0f}) got ({:.0f} {:.0f} {:.0f}) scale {:.2f} bound r {:.1f} cam dist {:.0f} speed {:.0f}",
								d.p.x, d.p.y, d.p.z, wt.x, wt.y, wt.z, obj->world.scale, obj->worldBound.radius, wt.GetDistance(cp), sp);
						}
					}
				}
			}
			std::erase_if(g_drops, [](const Drop& d) { return d.age < 0.f; });
		}

		void DoHops()
		{
			for (auto& h : g_hops) {
				if (!h.root)
					continue;
				struct C { RE::BSTriShape* g; float d; bool skin; };
				std::vector<C> cands;
				RE::BSVisit::TraverseScenegraphGeometries(h.root.get(), [&](RE::BSGeometry* g) {
					auto* t = g ? g->AsTriShape() : nullptr;
					if (!t || t == h.from || !t->GetGeometryRuntimeData().skinInstance)
						return RE::BSVisit::BSVisitControl::kContinue;
					const int feat = FeatureOf(t);
					if (feat == 6 || feat == 16 || feat < 0)
						return RE::BSVisit::BSVisitControl::kContinue;
					for (RE::NiAVObject* o = t; o; o = o->parent)
						if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled())
							return RE::BSVisit::BSVisitControl::kContinue;
					const float d = len(P3(t->worldBound.center) - h.at) - t->worldBound.radius;
					if (d < 3.f)
						cands.push_back({ t, d, IsSkinGeometry(t) });
					return RE::BSVisit::BSVisitControl::kContinue;
				});
				Body* best = nullptr;
				std::int32_t bt = -1;
				V3 bb{};
				float bd = 2.5f;
				bool bestSkin = true;
				for (auto& c : cands) {
					Body* nb = GetBody(c.g);
					if (!nb || !Pose(*nb))
						continue;
					std::int32_t t; V3 bc;
					const float d = NearestNear(*nb, h.at, 3.5f, t, bc);
					// over clothes rather than the skin hidden under them
					const bool better = d < bd - (bestSkin && !c.skin ? -1.f : 0.f) || (!c.skin && bestSkin && d < bd + 1.f);
					if (t >= 0 && d < 2.5f && better) { best = nb; bt = t; bb = bc; bd = d; bestSkin = c.skin; }
				}
				if (!best)
					continue;
				Run r = h.run;
				r.pts.clear();
				r.tri = -1;
				r.startTri = bt;
				r.startBary = bb;
				r.alive = true;
				r.hitEdge = r.handed = false;
				r.delay = 0.f;
				r.distSinceLast = 0.f;
				best->wounds.push_back({ bt, bb, { r } });
				best->emits.emplace_back(1);
				best->woundTime.push_back(best->clock);
				best->idle = 0.f;
				Dbg("run carried on from one piece onto '{}' ({:.1f} units away)", best->geom->name.c_str(), bd);
			}
			g_hops.clear();
		}

		bool WoundAt(RE::BSTriShape* tri, const V3& o, const V3& cutAxis, float H, float width, const V3& dir, bool a_cut, float a_maxGap, DecalData* d);
		void Gush(Body& b, std::int32_t tri, const V3& bc, const V3& attack, int drops, float scale);
		void AddPulses(RE::BSTriShape* g, std::int32_t tri, const V3& bc, const V3& attack, bool heavy);
		bool OnBodyDecal(DecalData* d, bool a_cut, float a_maxGap = -1.f)
		{
			auto* ts = d->at<const RE::BGSTextureSet*>(kTexSet);
			if (!s.enable || !ts || ts == g_runTS || (g_ours && g_ours->contains(ts)))
				return false;
			auto* av = d->at<RE::NiAVObject*>(kAvObj);
			auto* tri = av ? av->AsTriShape() : nullptr;
			if (!tri || !tri->GetGeometryRuntimeData().skinInstance)
				return false;
			// skin and clothes both bleed (blood soaks through, as in TTWVR); hair and eyes do not
			const int feat = FeatureOf(tri);
			if (feat == 6 || feat == 16 || feat < 0)
				return false;
			DetectAxes(*d);
			const float H0 = d->at<float>(0x50) > 0.f ? d->at<float>(0x50) : d->at<float>(kWidth) * 2.f;
			return WoundAt(tri, d->at<V3>(kOrigin), norm(Col(*d, 1)), H0, d->at<float>(kWidth), norm(d->at<V3>(kDir)), a_cut, a_maxGap, d);
		}

		// where each person's wounds are, kept on the nearest bone so they follow the body as it falls: the pools
		// under the dead start there
		struct WoundSpot { RE::BSFixedString node; V3 local{}; };
		struct BodyWounds
		{
			WoundSpot torso, last;
			int       torsoWounds = 0;
			bool      lastOnLimb = false, stump = false, pooled = false;
			float     t = 0.f;
		};
		std::unordered_map<std::uint32_t, BodyWounds> g_bodyWounds;   // by actor FormID
		// by victim: the last blow from a weapon or an arrow. Someone who dies of one gets a pool under them even when
		// no wound was read on their pieces: a person in armour is many pieces, and with the room for bleeding pieces
		// (uMaxBodies) taken by them or by others in the fight, their wounds were not noted and they got no pool
		// (0.9.41: few or no pools under humans, elves and beastfolk, while creatures, one or two pieces, had them)
		std::unordered_map<std::uint32_t, float> g_weaponHitAt;
		void NoteWeaponHit(std::uint32_t a_id)
		{
			if (g_weaponHitAt.size() > 512) g_weaponHitAt.clear();
			g_weaponHitAt[a_id] = g_time;
		}
		void NoteWound(RE::BSTriShape* tri, const V3& at)
		{
			auto* ref = tri->GetUserData();
			auto* a = ref ? ref->As<RE::Actor>() : nullptr;
			auto* sk = tri->GetGeometryRuntimeData().skinInstance.get();
			if (!a || !sk || !sk->bones || !sk->skinData) return;
			RE::NiAVObject* near_ = nullptr;
			float           best = 1e30f;
			for (std::uint32_t i = 0; i < sk->skinData->bones; ++i) {
				auto* n = sk->bones[i];
				if (!n || n->name.empty()) continue;
				if (const float d = len(P3(n->world.translate) - at); d < best) { best = d; near_ = n; }
			}
			if (!near_) return;
			WoundSpot w;
			w.node = near_->name;
			w.local = P3(near_->world.Invert() * RE::NiPoint3{ at.x, at.y, at.z });
			bool limb = false;
			for (auto* t : { "arm", "hand", "finger", "thigh", "calf", "foot", "toe", "head", "neck" }) limb = limb || HasText(near_->name.c_str(), t);
			if (g_bodyWounds.size() > 256) g_bodyWounds.clear();
			auto& b = g_bodyWounds[a->GetFormID()];
			if (g_time - b.t > 120.f && !a->IsDead()) b = {};
			b.t = g_time;
			b.last = w;
			b.lastOnLimb = limb;
			if (!limb) { b.torso = w; ++b.torsoWounds; }
		}

		// ---- an opened artery: a thin stream that leaves the wound in a short arc, rising and sinking with the
		// heartbeat, and dies down as the pressure goes. Whether a wound gets one is decided a moment after it was
		// made, when it is known whether an arrow or a blade did it.
		struct StreamAsk { std::uint32_t actor; RE::BSTriShape* geom; std::int32_t tri; V3 bc; bool cut; float t; };
		std::vector<StreamAsk>                   g_streamAsks;
		std::unordered_map<std::uint32_t, float> g_arrowHitAt;    // by victim
		std::unordered_map<std::uint32_t, float> g_streamAskedAt; // one roll per blow
		struct Stream
		{
			RE::ActorHandle actor;
			RE::BSTriShape* geom;
			std::int32_t    tri;
			V3              bc;
			float           t0, life, power, beat, phase, last, carry = 0.f;
			int             n = 0;
			bool            dead = false;
		};
		std::vector<Stream> g_streams;
		void AskStream(RE::BSTriShape* tri, std::int32_t t, const V3& bc, bool cut)
		{
			auto* ref = tri->GetUserData();
			if (!ref || !ref->As<RE::Actor>() || !s.drops || g_streamAsks.size() >= 32) return;
			if (g_streamAskedAt.size() > 512) g_streamAskedAt.clear();
			auto [it, fresh] = g_streamAskedAt.try_emplace(ref->GetFormID(), g_time);
			if (!fresh && g_time - it->second < 0.4f) return;
			it->second = g_time;
			g_streamAsks.push_back({ ref->GetFormID(), tri, t, bc, cut, g_time });
		}

		// per actor: when it last got a wound (any source), so the fallbacks don't double up
		std::unordered_map<std::uint32_t, double> g_actorWoundTime;
		struct LastWound { RE::BSTriShape* geom; std::int32_t tri; V3 bc; double t; std::uint64_t serial = 0; };
		std::uint64_t g_woundSerial = 0;
		std::unordered_map<std::uint32_t, LastWound> g_actorLastWound;

		// A wound at a world point on one skinned piece: cut along cutAxis (H = cut length / 0.54), dir = the
		// blow's direction. Used by the game's hit decals, Precision's blade contacts and the hit fallback.
		// one swing, one slash: the last cut on each person (world segment), so the extra hits one swing sends
		// (Precision's contacts frame by frame, the game's several decals per hit, the hit-event fallback) join it
		// instead of each painting its own cut beside it (they read as several dark parallel streaks)
		struct LastCut { float t; V3 a, b; };
		std::unordered_map<const void*, LastCut> g_lastCut;
		float SegDist(const V3& p, const V3& a, const V3& b)
		{
			const V3 ab = b - a;
			const float l2 = dot(ab, ab);
			const float t = l2 > 1e-8f ? std::clamp(dot(p - a, ab) / l2, 0.f, 1.f) : 0.f;
			return len(a + ab * t - p);
		}

#include "BodyCuts.inl"

		bool WoundAt(RE::BSTriShape* tri, const V3& o, const V3& cutAxis, float H, float width, const V3& dir, bool a_cut, float a_maxGap, DecalData* d)
		{
			std::scoped_lock l(g_lock);
			static std::unordered_set<const void*> failed;
			// (a hit decal from the game is a real wound even when its piece can't be read here: noted for the pool)
			if (failed.contains(tri)) {
				if (d) NoteWound(tri, o);
				return false;
			}
			auto it = g_bodies.find(tri);
			if (it == g_bodies.end()) {
				if (g_bodies.size() >= s.maxBodies) {
					if (d) NoteWound(tri, o);
					return false;
				}
				auto b = std::make_unique<Body>();
				b->geom = RE::NiPointer<RE::BSTriShape>(tri);
				b->rng.s = 0x9E3779B1u ^ std::uint32_t(reinterpret_cast<std::uintptr_t>(tri));
				if (!Build(*b)) {
					if (failed.size() > 2000) failed.clear();
					failed.insert(tri);
					Dbg("body '{}' not usable for runs", tri->name.c_str());
					if (d) NoteWound(tri, o);
					return false;
				}
				it = g_bodies.emplace(tri, std::move(b)).first;
			}
			Body& b = *it->second;
			if (d) {
				std::memcpy(b.tmpl.raw, d->raw, sizeof(d->raw));
				b.tmpl.at<void*>(kAvObj) = nullptr;  // re-set (with a reference) on every spawn
			}
			if (!Pose(b))
				return false;
			// nearest triangle to the hit
			float    best = 1e30f;
			std::int32_t bt = -1;
			V3           bb{};
			for (std::uint32_t t = 0; t < b.mesh.TriCount(); ++t) {
				float d2;
				const V3 bc = ClosestBary(o, b.mesh.pos[b.mesh.idx[t * 3]], b.mesh.pos[b.mesh.idx[t * 3 + 1]], b.mesh.pos[b.mesh.idx[t * 3 + 2]], d2);
				if (d2 < best) { best = d2; bt = std::int32_t(t); bb = bc; }
			}
			const float gap = a_maxGap > 0.f ? a_maxGap : s.maxHitGap;
			if (bt < 0 || best > gap * gap)
				return false;
			// CIF lays several decals per hit: one wound per spot per 0.4 s
			for (std::size_t i = 0; i < b.wounds.size(); ++i) {
				const V3 wp = b.mesh.Point(b.wounds[i].tri, b.wounds[i].bary);
				if (b.clock - b.woundTime[i] < 0.4f && len(wp - b.mesh.Point(bt, bb)) < 6.f)
					return true;
			}
			if (a_cut) {
				const void* who = Root(tri);
				if (!who) who = tri;
				const V3 at = b.mesh.Point(bt, bb);
				if (g_lastCut.size() > 256) g_lastCut.clear();
				auto lc = g_lastCut.find(who);
				if (lc != g_lastCut.end() && g_time - lc->second.t < 0.5f && g_time >= lc->second.t && SegDist(at, lc->second.a, lc->second.b) < s.cutJoin) {
					// the same swing: the slash already drawn takes this hit too (stretched to reach it along its line)
					const V3 ab = lc->second.b - lc->second.a;
					const float l2 = dot(ab, ab);
					if (l2 > 1e-6f) {
						const float t = dot(at - lc->second.a, ab) / l2;
						if (t < 0.f) lc->second.a = lc->second.a + ab * t;
						else if (t > 1.f) lc->second.b = lc->second.a + ab * t;
					}
					Dbg("cut: part of the slash a moment ago ({:.1f} units off its line) - no second cut", SegDist(at, lc->second.a, lc->second.b));
					return true;
				}
				const V3 ax = len(cutAxis) > 1e-4f ? norm(cutAxis) : V3{ 1, 0, 0 };
				g_lastCut[who] = { g_time, at - ax * (0.27f * H), at + ax * (0.27f * H) };
			}
			const float size = 2.4f * std::clamp(width / 16.f, 0.6f, 1.8f);
			const bool  heavy = width > 26.f || b.rng() < 0.12f;
			g_lastWound = o;
			g_lastWoundTime = g_time;
			NoteWound(tri, o);
			b.wounds.push_back(MakeWound(bt, bb, size, heavy, b.rng));
			// Sanguine Symphony blade cuts: the cut is a line down the middle of the decal along its
			// height axis (column 1), over about 27% of the height each way. Runs leave from that line.
			if (a_cut) {
				const V3 axis = cutAxis;
				Dbg("  runs leave from the cut line ({:.1f} units long)", 0.54f * H);
				// the cut itself: walked along the surface from the hit both ways, so it follows the curve of
				// a back or an arm (a straight line leaves a curved body and used to be dropped altogether)
				{
					const float half = 0.27f * H;
					const int   steps = 8;
					std::vector<RunPoint> pts[2];
					// a real swing is not a ruler line: the whole cut bends a little one way (an arc), with a slight wobble
					const float bend = (b.rng() < 0.5f ? -1.f : 1.f) * (0.015f + b.rng() * 0.025f);   // radians per step
					for (int side = 0; side < 2; ++side) {
						V3 p = b.mesh.Point(bt, bb);
						std::int32_t pt = bt;
						V3 head = axis;
						for (int i = 1; i <= steps; ++i) {
							const auto j0 = b.mesh.idx[pt * 3], j1 = b.mesh.idx[pt * 3 + 1], j2 = b.mesh.idx[pt * 3 + 2];
							V3 sn = norm(cross(b.mesh.pos[j1] - b.mesh.pos[j0], b.mesh.pos[j2] - b.mesh.pos[j0]));
							head = Rodrigues(head, sn, (side ? -bend : bend) + (b.rng() - 0.5f) * 0.03f);
							V3 tdir = head - sn * dot(head, sn);
							if (len(tdir) < 1e-3f) break;
							tdir = norm(tdir) * (side ? -1.f : 1.f);
							std::int32_t ti; V3 bi;
							const float g2 = NearestNear(b, p + tdir * (half / steps), half / steps + 2.f, ti, bi);
							if (ti < 0 || g2 > 2.5f) break;
							p = b.mesh.Point(ti, bi);
							pt = ti;
							pts[side].push_back(RunPoint{ ti, bi, 1.f, 0.f });
						}
					}
					std::vector<RunPoint> line(pts[1].rbegin(), pts[1].rend());
					line.push_back(RunPoint{ bt, bb, 1.f, 0.f });
					line.insert(line.end(), pts[0].begin(), pts[0].end());
					const int n = int(line.size());
					{
						// one cut, painted whole (pointed at both ends, widest in the middle)
						Body::CutLine cl;
						cl.pts = line;
						cl.hit = pts[1].size();
						for (int i = 0; i < n; ++i) {
							const float u = float(i) / float(std::max(1, n - 1));
							// pointed at both ends, a little fuller just before the middle (where the blade bit deepest)
							const float prof = std::pow(std::max(0.f, std::sin(3.14159f * std::pow(u, 0.9f))), 0.8f);
							cl.w.push_back((0.62f * prof + 0.02f) * std::clamp(width / 18.f, 0.6f, 1.5f));
						}
						cl.open = OpenCut(b, cl, width > 26.f);
						if (n >= 2) b.pendingCuts.push_back(std::move(cl));
						else b.pending.push_back({ line[0], line[0], 0.62f * std::clamp(width / 18.f, 0.6f, 1.5f), true });
					}
					Dbg("  cut walked along the surface: {} points ({} / {} each way)", n, pts[1].size(), pts[0].size());
					// runs leave from points on the cut as it was actually drawn (it curves now)
					for (auto& r : b.wounds.back().runs) {
						const auto& lp = line[std::min<std::size_t>(line.size() - 1, std::size_t(b.rng() * float(line.size())))];
						r.startTri = lp.tri;
						r.startBary = lp.bary;
					}
				}
			} else {
				// blunt hits and arrows: a small split
				const RunPoint c{ bt, bb, 1.f, 0.f };
				b.pending.push_back({ c, c, 0.9f * std::clamp(width / 16.f, 0.6f, 1.4f), true });
			}
			b.emits.emplace_back(b.wounds.back().runs.size());
			b.woundTime.push_back(b.clock);
			b.idle = 0.f;
			if (s.drops) {
				const auto j0 = b.mesh.idx[bt * 3], j1 = b.mesh.idx[bt * 3 + 1], j2 = b.mesh.idx[bt * 3 + 2];
				V3 wn = norm(cross(b.mesh.pos[j1] - b.mesh.pos[j0], b.mesh.pos[j2] - b.mesh.pos[j0]));
				if (dot(wn, b.mesh.nrm[j0] + b.mesh.nrm[j1] + b.mesh.nrm[j2]) < 0.f) wn = wn * -1.f;
				(void)wn;
				Gush(b, bt, bb, dir, heavy ? 14 + int(b.rng() * 10) : 6 + int(b.rng() * 8), heavy ? 1.1f : 0.8f);
				AddPulses(tri, bt, bb, dir, heavy);
				AskStream(tri, bt, bb, a_cut);
			}
			if (auto* root = Root(tri))
				if (auto* ref = root->GetUserData()) {
					g_actorWoundTime[ref->GetFormID()] = g_time;
					g_actorLastWound[ref->GetFormID()] = { tri, bt, bb, g_time, ++g_woundSerial };
				}
			Dbg("wound on '{}' tri {} (hit {:.1f} units off the mesh), decal width {:.1f} -> {} runs{}", tri->name.c_str(), bt,
				std::sqrt(best), width, b.wounds.back().runs.size(), heavy ? " (heavy)" : "");
			return true;
		}


		// The actor's own 3D root (the node that carries the actor as user data), not the world root.
		RE::NiAVObject* Root(RE::NiAVObject* a)
		{
			for (; a; a = a->parent) {
				auto* ref = a->GetUserData();
				if (ref && ref->As<RE::Actor>())
					return a;
			}
			return nullptr;
		}

		// The face: the actor's FaceGen head shape (skin shader feature FaceGen).
		RE::BSGeometry* FindHead(RE::NiAVObject* a_root, const RE::NiPoint3& a_headPos)
		{
			RE::BSGeometry* head = nullptr;
			float           best = 1e30f;
			if (!a_root)
				return nullptr;
			static int logged = 0;
			RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* g) {
				if (g && logged < 40 && FeatureOf(g) == 4) {
					++logged;
					auto* dts = g->AsDynamicTriShape();
					Dbg("  head candidate '{}': hidden {}, culled {}, dynamic {}, frame {}, dist {:.0f}", g->name.c_str(),
						g->GetFlags().any(RE::NiAVObject::Flag::kHidden), g->GetAppCulled(), dts != nullptr,
						dts ? dts->GetDynamicTrishapeRuntimeData().frameCount : 0, g->worldBound.center.GetDistance(a_headPos));
				}
				bool hiddenUp = false;
				for (RE::NiAVObject* o = g; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) { hiddenUp = true; break; }
				if (g && g->name.c_str() && (std::string_view(g->name.c_str()) == "RealBlood Sheet" || std::string_view(g->name.c_str()) == "RealBlood Wound")) hiddenUp = true;
				if (g && !hiddenUp && g->GetGeometryRuntimeData().skinInstance && IsSkinGeometry(g)) {
					const float d = g->worldBound.center.GetDistance(a_headPos) - (FeatureOf(g) == 4 ? 20.f : 0.f);
					if (d < best) { best = d; head = g; }
				}
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			return head;
		}

		// Skyrim puts melee impacts roughly on the torso and on whatever piece was hit (often clothes).
		// A fist bruise is re-made once per hit on the head shape, on the front of the face.
		bool PunchToFace(RE::BGSDecalManager* a_mgr, DecalData* a_data, RE::NiAVObject* a_hitPiece, bool& a_result)
		{
			static Rng rng;
			RE::Actor* actor = nullptr;
			RE::NiPointer<RE::TESObjectREFR> held;
			if (auto h = a_data->at<RE::ObjectRefHandle>(0x24)) {
				held = h.get();
				actor = held ? held->As<RE::Actor>() : nullptr;
			}
			if (!actor) {
				auto* r0 = Root(a_hitPiece);
				auto* ref = r0 ? r0->GetUserData() : nullptr;
				actor = ref ? ref->As<RE::Actor>() : nullptr;
			}
			auto* root = actor ? actor->Get3D() : nullptr;
			auto* headNode = root ? root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")) : nullptr;
			auto* head = headNode ? FindHead(root, headNode->world.translate) : nullptr;
			if (!actor || !headNode || !head) {
				if (g_bruiseLog) spdlog::info("  face lookup: actor {} 3D {} head bone {} head mesh {}", actor != nullptr, root != nullptr, headNode != nullptr, head != nullptr);
				return false;
			}
			const float z = actor->GetAngleZ();
			const V3    fwd{ std::sin(z), std::cos(z), 0.f }, up{ 0, 0, 1 };
			const V3    side = cross(fwd, up);
			const V3    hp = P3(headNode->world.translate);
			// Where on the face: the real hit point if the punch landed on the head, otherwise one of the
			// face's spots, never the same one twice in a row on the same person.
			// (side, up) in game units from the head bone, ~1.4 cm each.
			struct Spot { float sx, sz; };
			static constexpr Spot kSpots[] = {
				{ -2.2f, 1.6f },  { 2.2f, 1.6f },    // left / right eye
				{ 0.f, 0.2f },                       // nose
				{ 0.f, -2.4f },                      // mouth
				{ -1.4f, -2.3f }, { 1.4f, -2.3f },   // corners of the mouth
				{ -3.2f, -3.4f }, { 3.2f, -3.4f },   // jaw
				{ 0.f, -4.4f },                      // chin
				{ -3.6f, -0.4f }, { 3.6f, -0.4f },   // cheekbones
				{ 0.f, 3.6f }, { -2.4f, 3.4f }, { 2.4f, 3.4f }  // brow
			};
			static std::unordered_map<const void*, int> lastSpot;
			const V3 hit = a_data->at<V3>(kOrigin) - hp;
			float sx, sz;
			const char* where;
			if (len(hit) < 11.f && dot(hit, fwd) > 0.f) {
				sx = dot(hit, side);
				sz = dot(hit, up) - 2.f;
				where = "where it hit";
			} else {
				int& last = lastSpot[actor];
				int  k = int(rng() * std::size(kSpots)) % int(std::size(kSpots));
				if (k == last) k = (k + 1 + int(rng() * (std::size(kSpots) - 1))) % int(std::size(kSpots));
				last = k;
				sx = kSpots[k].sx + (rng() - 0.5f) * 0.8f;
				sz = kSpots[k].sz + (rng() - 0.5f) * 0.8f;
				where = "a face spot";
				if (lastSpot.size() > 500) lastSpot.clear();
			}
			if (g_bruiseLog) spdlog::info("bruise aim: {} ({:.1f} across, {:.1f} up)", where, sx, sz);
			const int stageId = int((a_data->at<const RE::BGSTextureSet*>(kTexSet)->GetFormID() & 0xFFF) - 0x800) / 2;  // 0..3
			if (s.redSheet && head->AsTriShape()) {
				std::scoped_lock l(g_lock);
				if (g_faceHits.size() < 64)
					g_faceHits.push_back({ RE::NiPointer<RE::BSTriShape>(head->AsTriShape()), hp + fwd * 14.f + up * (2.f + sz) + side * sx, fwd, std::clamp(stageId, 0, 3) });
				a_result = true;
				return true;
			}
			DecalData   d;
			std::memcpy(d.raw, a_data->raw, sizeof(d.raw));
			d.at<V3>(kOrigin) = hp + fwd * 14.f + up * (2.f + sz) + side * sx;  // head bone sits ~2 below the eyes
			d.at<V3>(kNormal) = fwd;
			AimFrame(d, fwd * -1.f, up);
			d.at<std::uint64_t>(kNode) = 0;
			auto* av = new (&d.at<RE::NiPointer<RE::NiAVObject>>(kAvObj)) RE::NiPointer<RE::NiAVObject>(head);
			a_result = g_addDecal(a_mgr, &d);
			// harder punches split the skin and bleed (TTWVR: every wound bleeds); runs leave from the bruise
			const auto stage = (a_data->at<const RE::BGSTextureSet*>(kTexSet)->GetFormID() & 0xFFF);  // 0x800 fresh .. 0x806 split
			if (stage >= 0x804 || rng() < (stage == 0x802 ? 0.35f : 0.12f)) {
				d.at<const RE::BGSTextureSet*>(kTexSet) = g_cutTS;
				d.at<float>(kWidth) = stage >= 0x806 ? 14.f : 9.f;
				try { OnBodyDecal(&d, false, 16.f); } catch (...) {}
			}
			av->~NiPointer();
			return true;
		}

		// ================= world blood (TTWVR splats, wall runs, pools) =================
		using AddSimple_t = std::int32_t (*)(RE::BGSDecalManager*, DecalData*, bool);
		REL::Relocation<AddSimple_t>                  g_addSimple;
		const RE::BGSTextureSet*                      g_poolTS[kKinds]{};
		const RE::BGSTextureSet*                      g_wallTS[kKinds]{};
		const RE::BGSTextureSet*                      g_splatTS[kKinds][3]{};
		std::uint32_t                                 g_worldLog = 120;

		struct WorldRun
		{
			RE::TESObjectCELL*            cell = nullptr;
			RE::ObjectRefHandle           ref;
			RE::NiPointer<RE::NiAVObject> obj;
			V3    start, n;
			float vol, age = 0.f, thick, absorb, len = 0.f, stamped = 0.f;
			int   kind = kRed;
			bool  alive = true;
		};
		struct Pool
		{
			RE::TESObjectCELL*            cell = nullptr;
			RE::ObjectRefHandle           ref;
			RE::NiPointer<RE::NiAVObject> obj;
			int   kind = kRed;
			V3    pos, n;
			float vol = 0.f, stampedR = 0.f;
			int   stamps = 0;
			float last = 0.f;
		};
		struct Cell
		{
			float vol = 0.f, t = 0.f;
			bool  ran = false;
		};
		struct Landing
		{
			DecalData                     d{};
			RE::NiPointer<RE::NiAVObject> obj;
			int                           kind = kRed;
		};
		std::vector<Landing>                           g_landings;
		void WorldProbe(RE::NiAVObject* a_obj, const V3& a_at, const V3& a_n);
		std::vector<WorldRun>                          g_runs;
		std::vector<Pool>                              g_pools;
		std::unordered_map<std::uint64_t, Cell>        g_wallCells, g_floorCells;
		Rng                                            g_wrng;

		float Gauss()
		{
			const float u1 = std::max(g_wrng(), 1e-6f), u2 = g_wrng();
			return std::sqrt(-2.f * std::log(u1)) * std::cos(6.2831853f * u2);
		}

		std::uint64_t CellKey(const V3& p, float sxy, float sz)
		{
			auto q = [](float v, float s) { return std::uint64_t(std::int64_t(std::floor(v / s)) & 0x1FFFFF); };
			return q(p.x, sxy) | (q(p.y, sxy) << 21) | (q(p.z, sz) << 42);
		}

		bool IsPoolOrRun(const RE::BGSTextureSet* ts)
		{
			for (int k = 0; k < kKinds; ++k) if (ts == g_poolTS[k] || ts == g_wallTS[k]) return true;
			return false;
		}
		// the kind of blood a world decal shows, by its texture (Sanguine Symphony's folders: Default, Insect, Oil)
		int KindOfSet(const RE::BGSTextureSet* ts)
		{
			if (!ts || !s.monsterBlood) return kRed;
			for (int k = 0; k < kKinds; ++k)
				for (auto* t : g_splatTS[k]) if (t == ts) return k;
			const char* t = ts->textures[0].textureName.c_str();
			if (HasText(t, "insect") || HasText(t, "chaurus") || HasText(t, "green")) return kInsect;
			if (HasText(t, "\\oil") || HasText(t, "dwarven") || HasText(t, "dwemer")) return kOil;
			if (HasText(t, "rotten") || HasText(t, "draugr")) return kRotten;
			return kRed;
		}
		const RE::BGSTextureSet* PickStain(int kind)
		{
			auto* t = g_splatTS[kind][int(g_wrng() * 3.f) % 3];
			return t ? t : g_splatTS[kind][0];
		}
		// our texture on a decal: one whole picture (0xFF; 0..3 would show a quarter of it, for textures that hold
		// four splats like Sanguine Symphony's), blended, not cut out, no parallax
		void DressWorld(DecalData& d, const RE::BGSTextureSet* ts)
		{
			d.at<const RE::BGSTextureSet*>(kTexSet) = ts;
			d.at<const RE::BGSTextureSet*>(kTexSet2) = nullptr;
			d.at<float>(0x98) = ts->decalData ? ts->decalData->data.shininess : 24.f;
			d.at<float>(0xA4) = d.at<float>(0xA8) = d.at<float>(0xAC) = s.stainBrightness;
			d.at<std::uint8_t>(0xB4) = 0xFF;
			d.at<std::uint8_t>(0xB7) = 0;
			d.at<std::uint8_t>(0xB8) = 0;
			d.at<std::uint8_t>(0xB9) = 1;
		}

		// Another mod's spray picture holds many small drops and is laid 40 to 80 units wide. Ours is ONE splat, which
		// at that size is comically big: bring it down to what one splash leaves
		void ShrinkSplat(DecalData& d)
		{
			const float w = d.at<float>(kWidth), h = d.at<float>(0x50) > 0.f ? d.at<float>(0x50) : w;
			const float big = std::max(w, h);
			if (!(big > 0.f)) return;
			const float k = std::min(1.f, std::clamp(big * 0.18f, 5.f, 13.f) * s.stainScale / big);
			d.at<float>(kWidth) = w * k;
			d.at<float>(0x50) = h * k;
		}
		constexpr float kPoolMaxR = 11.f;   // a pool's largest half width, units
		constexpr float kStumpPoolMaxR = 42.f;   // ... and of the ones under a stump or a dead body

		bool IsBloodSet(const RE::BGSTextureSet* ts)
		{
			if (!ts || ts == g_runTS || IsPoolOrRun(ts) || g_bruise.contains(ts))
				return false;
			auto* f = ts->GetFile(0);
			if (!f)
				return false;
			const std::string_view n = f->GetFilename();
			return n == "Sanguine Symphony.esp" || n == "Real Blood.esp";
		}

		bool FromRealBlood(const RE::BGSTextureSet* ts)
		{
			auto* f = ts ? ts->GetFile(0) : nullptr;
			return f && f->GetFilename() == "Real Blood.esp";
		}
		// other blood (the game's, Sanguine Symphony's...): any texture set whose diffuse is a blood texture
		bool IsEngineBlood(const RE::BGSTextureSet* ts)
		{
			if (!ts || FromRealBlood(ts)) return false;
			const char* t = ts->textures[0].textureName.c_str();
			if (!t) return false;
			std::string low(t);
			for (auto& ch : low) ch = char(std::tolower((unsigned char)ch));
			return low.find("blood") != std::string::npos || low.find("sanguinesymphony") != std::string::npos;
		}

		// A mark on the world. The engine puts a decal on one GEOMETRY, and quietly makes nothing when it is given a
		// node (what a ray hit names): so every drawn piece of the thing that was hit, near the spot, gets it, as
		// the game does with its own. Returns how many pieces took it.
		int PlaceWorld(RE::NiAVObject* a_obj, const RE::ObjectRefHandle& a_ref, RE::TESObjectCELL* a_cell, const RE::BGSTextureSet* ts,
			const V3& at, const V3& n, const V3& along, float across, float lengthwise)
		{
			auto* mgr = RE::BGSDecalManager::GetSingleton();
			if (!mgr || !ts || !a_cell || !a_cell->IsAttached() || !g_addSimple.address()) return 0;
			auto ref = a_ref.get();
			RE::NiAVObject* root = ref ? ref->Get3D() : nullptr;
			if (!root) root = a_obj;
			const float reach = std::max(across, lengthwise) * 0.6f + 2.f;
			std::vector<RE::BSTriShape*> on;
			auto look = [&](RE::NiAVObject* o) {
				RE::BSVisit::TraverseScenegraphGeometries(o, [&](RE::BSGeometry* g) {
					auto* t = g ? g->AsTriShape() : nullptr;
					if (!t || !t->parent || t->GetFlags().any(RE::NiAVObject::Flag::kHidden)) return RE::BSVisit::BSVisitControl::kContinue;
					auto& rd = t->GetGeometryRuntimeData();
					if (rd.skinInstance) return RE::BSVisit::BSVisitControl::kContinue;
					if (len(P3(t->worldBound.center) - at) > t->worldBound.radius + reach) return RE::BSVisit::BSVisitControl::kContinue;
					auto* p = netimmerse_cast<RE::BSLightingShaderProperty*>(rd.properties[RE::BSGeometry::States::kEffect].get());
					using F = RE::BSShaderProperty::EShaderPropertyFlag;
					if (!p || p->flags.any(F::kDecal, F::kDynamicDecal)) return RE::BSVisit::BSVisitControl::kContinue;
					auto* al = netimmerse_cast<RE::NiAlphaProperty*>(rd.properties[RE::BSGeometry::States::kProperty].get());
					if (al && (al->alphaFlags & 1)) return RE::BSVisit::BSVisitControl::kContinue;
					on.push_back(t);
					return on.size() < 8 ? RE::BSVisit::BSVisitControl::kContinue : RE::BSVisit::BSVisitControl::kStop;
				});
			};
			if (root) look(root);
			if (on.empty() && !ref)
				if (auto* land = a_cell->GetRuntimeData().cellLand; land && land->loadedData)
				for (auto* m : land->loadedData->mesh) if (m) look(m);
			if (on.empty()) return 0;
			// as the engine's own constructor and its impact code fill it (1.6: 1401FC810, 1406BADD0)
			DecalData d{};
			d.at<V3>(kOrigin) = at + n * 0.5f;
			d.at<V3>(kDir) = V3{ 0, 0, 1 };
			d.at<V3>(kNormal) = n;
			d.at<RE::ObjectRefHandle>(0x24) = a_ref;
			d.at<std::int32_t>(0x48) = -1;
			d.at<float>(0x54) = 8.f;
			SetCol(d, 0, V3{ 1, 0, 0 }); SetCol(d, 1, V3{ 0, 1, 0 }); SetCol(d, 2, V3{ 0, 0, 1 });
			d.at<RE::TESObjectCELL*>(0x80) = a_cell;
			d.at<float>(0x9C) = 50.f;   // surfaces turned further than this from the hit one are left clean (degrees)
			d.at<float>(0xA0) = 16.f;
			d.at<std::uint8_t>(0xB6) = 1;
			DressWorld(d, ts);
			const int hc = AimFrame(d, n * -1.f, along);   // project INTO the surface
			d.at<float>(kWidth) = hc == 1 ? across : lengthwise;   // 0x4C goes with column 0, 0x50 with column 1
			d.at<float>(0x50) = hc == 1 ? lengthwise : across;
			int took = 0;
			for (auto* t : on) {
				auto* p = new (&d.at<RE::NiPointer<RE::NiAVObject>>(kAvObj)) RE::NiPointer<RE::NiAVObject>(t);
				if (g_addSimple(mgr, &d, true) != -1) ++took;
				p->~NiPointer();
			}
			return took;
		}

		// TTWVR 0x1046c6d0: the stain is stretched along the drop's travel by 1/sin(impact angle), area kept.
		void ShapeSplat(DecalData* d)
		{
			V3 n = norm(d->at<V3>(kNormal));
			const V3 o = d->at<V3>(kOrigin);
			V3       vel = norm(d->at<V3>(kDir));
			if (dot(vel, n) > 0.f)
				vel = vel * -1.f;  // travel is into the surface
			bool known = std::fabs(dot(vel, n)) < 0.97f;
			bool guessed = false;
			if (!known && g_time - g_lastWoundTime < 1.5f) {
				// the engine only gives the projection axis: rebuild the flight from the last wound (ballistic)
				const V3 dv = o - g_lastWound;
				const float dist = len(dv);
				if (dist > 4.f && dist < 600.f) {
					const float t = std::clamp(dist / 260.f, 0.08f, 1.2f);
					vel = norm(V3{ dv.x / t, dv.y / t, dv.z / t - 343.3f * t });
					known = guessed = true;
				}
			}
			if (!known)
				return;  // no flight direction: leave the engine's splat alone
			const float c = std::clamp(-dot(n, vel), 0.05f, 1.f);
			const float theta = std::asin(c);
			const float e = std::clamp(std::sin(84.f * 0.0174533f) / std::sin(std::max(theta, 2.f * 0.0174533f)), 1.f, 4.f);
			V3 along = vel - n * dot(vel, n);
			if (len(along) < 1e-3f || e < 1.05f)
				return;
			along = norm(along);
			const float w0 = d->at<float>(kWidth), h0 = d->at<float>(0x50) > 0.f ? d->at<float>(0x50) : w0;
			const float base = std::sqrt(w0 * h0);
			const int   hc = AimFrame(*d, d->at<V3>(kDir), along);
			const float across = base / std::sqrt(e), lengthwise = base * std::sqrt(e);
			d->at<float>(kWidth) = hc == 1 ? across : lengthwise;
			d->at<float>(0x50) = hc == 1 ? lengthwise : across;
			if (g_worldLog) {
				--g_worldLog;
				spdlog::info("splat: impact {:.0f} deg -> {:.1f}x longer{}", theta * 57.3f, e, guessed ? " (flight rebuilt from the wound)" : "");
			}
		}

		// Blood landing on the world feeds wall runs (steep) and pools (floors), TTWVR 0x10473420 / 0x10472ff0.
		void Collect(DecalData* d, int kind)
		{
			const V3 n = norm(d->at<V3>(kNormal)), o = d->at<V3>(kOrigin);
			auto* obj = d->at<RE::NiAVObject*>(kAvObj);
			auto* cell = d->at<RE::TESObjectCELL*>(0x80);
			if (!cell) return;
			const std::uint64_t kk = std::uint64_t(kind) << 63 ^ std::uint64_t(kind >> 1) << 62;   // (each kind gathers on its own)
			const float w = d->at<float>(kWidth);
			const float vol = std::clamp(0.03f * (w / 16.f) * (w / 16.f), 0.01f, 0.12f) * s.worldVolume;
			if (std::fabs(n.z) < 0.6f && s.wallRuns) {
				// (a spot of 5 units: with 1.2 it took some eight drops on the same finger's breadth, and no run ever started)
				auto& c = g_wallCells[CellKey(o, 5.f, 5.f) ^ kk];
				if (g_time - c.t > 30.f) c = {};
				c.vol += vol;
				c.t = g_time;
				if (!c.ran && c.vol >= 0.02f && g_runs.size() < 24) {
					c.ran = true;
					WorldRun r;
					r.cell = cell;
					r.ref = d->at<RE::ObjectRefHandle>(0x24);
					r.obj = RE::NiPointer<RE::NiAVObject>(obj);
					r.start = o;
					r.n = n;
					r.kind = kind;
					r.vol = std::max(c.vol, 0.05f + g_wrng() * 0.13f);   // enough to run a hand's length or two
					r.thick = std::clamp(std::exp(Gauss() * 0.3f), 0.6f, 1.6f);
					r.absorb = 0.6f + g_wrng() * 0.8f;
					g_runs.push_back(std::move(r));
					if (g_worldLog) { --g_worldLog; spdlog::info("wall run started, volume {:.3f}", c.vol); }
				}
			} else if (n.z > 0.6f && s.pools && g_poolTS[kind]) {
				for (auto& p : g_pools)
					if (p.kind == kind && len(p.pos - o) < std::max(6.f, 5.f * std::sqrt(p.vol) * 6.f)) {
						p.vol += vol;
						p.last = g_time;
						return;
					}
				auto& c = g_floorCells[CellKey(o, 1.5f, 6.f) ^ kk];
				if (g_time - c.t > 60.f) c = {};
				c.vol += vol;
				c.t = g_time;
				if (!c.ran && c.vol >= 0.15f && g_pools.size() < 32) {
					c.ran = true;
					Pool p;
					p.cell = cell;
					p.ref = d->at<RE::ObjectRefHandle>(0x24);
					p.kind = kind;
					p.obj = RE::NiPointer<RE::NiAVObject>(obj);
					p.pos = o;
					p.n = n;
					p.vol = c.vol;
					p.last = g_time;
					g_pools.push_back(std::move(p));
					if (g_worldLog) { --g_worldLog; spdlog::info("pool started"); }
				}
			}
		}

		// ---- Real Blood's own stains: a drop that lands on the world leaves one (Real Blood.esp splat
		// texture sets), stretched along its flight by the impact angle; they feed wall runs and pools.
		struct RecentStain { V3 p; float t; };
		std::vector<RecentStain> g_recentStains;
		std::uint32_t            g_stainLog = 40;
		struct StainJob
		{
			RE::NiPointer<RE::NiAVObject> obj;
			RE::ObjectRefHandle           ref;
			V3                            p, n, vel;
			float                         r;
			int                           kind;
		};
		std::vector<StainJob>    g_stainJobs;

		void WorldStain(const WorldHitInfo& h, const V3& vel, float r, int kind)
		{
			if (g_stainJobs.size() >= 128) return;
			g_stainJobs.push_back({ RE::NiPointer<RE::NiAVObject>(h.obj), h.ref ? h.ref->GetHandle() : RE::ObjectRefHandle{}, h.p, h.n, vel, r, kind });
		}

		void MakeStain(const StainJob& h)
		{
			auto ref = h.ref.get();
			RE::TESObjectCELL* cell = ref ? ref->GetParentCell() : nullptr;
			if (!cell)
				if (auto* tes = RE::TES::GetSingleton()) cell = tes->GetCell(RE::NiPoint3{ h.p.x, h.p.y, h.p.z });
			if (!cell) return;
			const V3 n = h.n;
			V3 vd = len(h.vel) > 1e-3f ? norm(h.vel) : n * -1.f;
			if (dot(vd, n) > 0.f) vd = vd * -1.f;
			// the stain is the drop's blood spread out: area from its volume, longer the flatter it hit
			const float c = std::clamp(-dot(n, vd), 0.05f, 1.f);
			const float e = std::clamp(std::sin(84.f * 0.0174533f) / std::sin(std::max(std::asin(c), 2.f * 0.0174533f)), 1.f, 3.5f);
			const float base = std::clamp(h.r * 9.f * (0.8f + std::min(len(h.vel), 500.f) / 600.f), 1.8f, 9.f) * s.stainScale;
			V3 along = vd - n * dot(vd, n);
			if (len(along) < 1e-3f) along = cross(n, V3{ 0, 0, 1 });
			if (len(along) < 1e-3f) along = V3{ 1, 0, 0 };
			along = norm(along);
			// stains on top of each other: the second one only adds to the pool/run volume
			bool dup = false;
			for (auto& rs : g_recentStains) if (g_time - rs.t < 1.5f && len(rs.p - h.p) < base * 0.35f) { dup = true; break; }
			// (the splat fills about half of its picture)
			const float across = base * 1.1f / std::sqrt(e), lengthwise = base * 1.1f * std::sqrt(e);
			int took = 0;
			if (!dup) {
				took = PlaceWorld(h.obj.get(), h.ref, cell, PickStain(h.kind), h.p, n, along, across, lengthwise);
				g_recentStains.push_back({ h.p, g_time });
				if (g_recentStains.size() > 200) g_recentStains.erase(g_recentStains.begin(), g_recentStains.begin() + 100);
			}
			if (g_stainLog) {
				--g_stainLog;
				spdlog::info("stain: kind {} on '{}' ({}) n ({:.2f} {:.2f} {:.2f}) {:.1f} x {:.1f} units, impact {:.0f} deg -> {}", h.kind, h.obj && h.obj->name.c_str() ? h.obj->name.c_str() : "",
					ref ? fmt::format("{:08X}", ref->GetFormID()) : std::string("land"), n.x, n.y, n.z, across, lengthwise, std::asin(c) * 57.3f,
					dup ? std::string("merged into the one under it") : fmt::format("on {} pieces", took));
			}
			WorldProbe(h.obj.get(), h.p, n);
			// wall runs and pools grow from what lands
			if (s.wallRuns || s.pools) {
				DecalData d{};
				d.at<V3>(kOrigin) = h.p;
				d.at<V3>(kNormal) = n;
				d.at<RE::ObjectRefHandle>(0x24) = h.ref;
				d.at<RE::NiAVObject*>(kAvObj) = h.obj.get();
				d.at<RE::TESObjectCELL*>(0x80) = cell;
				d.at<float>(kWidth) = base;
				Collect(&d, h.kind);
			}
		}

		void ProcessLandings();

		void UpdateWorld(float dt)
		{
			g_time += dt;
			ProcessLandings();
			// marks are made a few a frame: each one is cut out of the surface's mesh by the engine
			std::uint32_t made = 0;
			while (made < s.stainsPerFrame && made < g_stainJobs.size() && (!made || FrameLeft() > 1.0)) MakeStain(g_stainJobs[made++]);
			g_stainJobs.erase(g_stainJobs.begin(), g_stainJobs.begin() + std::ptrdiff_t(made));
			const V3 g{ 0, 0, -1 };
			for (auto& r : g_runs) {
				r.age += dt;
				const V3 dd = g - r.n * dot(r.n, g);
				if (!r.cell->IsAttached()) { r.alive = false; continue; }
				const float step = std::clamp(r.vol * 30.f + 1.f, 1.f, 9.f) * 0.7f * std::min(dt, 0.1f);
				const float wmm = std::clamp(std::sqrt(r.vol) * 14.f + 3.5f, 3.5f, 10.f);
				r.len += step;
				r.vol -= wmm * 0.0012f * step * r.absorb / s.wallRunLength;
				if (len(dd) < 0.3f || r.age > 20.f || r.vol <= 0.008f || r.len > 45.f * std::max(1.f, s.wallRunLength * 0.6f)) r.alive = false;
				// drawn as one long mark that is laid again, longer, as it grows (a chain of short ones used up the
				// game's decals and showed its joints)
				const float L = r.len + 1.f;
				if (L > std::max(2.5f, r.stamped * 1.5f) || (!r.alive && r.stamped > 0.f && L > r.stamped * 1.1f)) {
					const V3 down = norm(dd);
					const float pmm = std::min((4.f + r.thick * 3.f) * (0.8f + std::min(L, 30.f) / 60.f), 11.f);
					const float wu = pmm * 0.06999f / 0.26f * s.widthScale * s.wallRunWidth;  // stripe is ~26% of the texture
					const int took = PlaceWorld(r.obj.get(), r.ref, r.cell, g_wallTS[r.kind], r.start + down * (L * 0.5f - 0.5f), r.n, down, wu, L);
					if (r.stamped <= 0.f && g_worldLog) {
						--g_worldLog;
						spdlog::info("wall run: first mark down, {:.1f} units long and {:.1f} wide, on {} pieces{}", L, wu * 0.26f, took, took ? "" : " - the game refused it");
					}
					r.stamped = L;
				}
			}
			std::erase_if(g_runs, [](const WorldRun& r) { return !r.alive; });
			for (auto& p : g_pools) {
				// radius grows with volume (TTWVR merges later blood into the nearest pool)
				const float R = std::min(2.f + std::sqrt(p.vol) * 7.f, kPoolMaxR) * s.stainScale;
				if (p.stamps < 6 && R > p.stampedR * 1.25f && p.cell && p.cell->IsAttached()) {
					const float a = g_wrng() * 6.28f;
					const V3 t = norm(cross(p.n, V3{ std::cos(a), std::sin(a), 0.f }));
					PlaceWorld(p.obj.get(), p.ref, p.cell, g_poolTS[p.kind], p.pos, p.n, len(t) > 0.1f ? t : V3{ 1, 0, 0 }, R * 2.f, R * 2.f * (0.8f + g_wrng() * 0.4f));
					p.stampedR = R;
					++p.stamps;
				}
			}
			std::erase_if(g_pools, [](const Pool& p) { return g_time - p.last > 90.f; });
			if (g_wallCells.size() > 4000) g_wallCells.clear();
			if (g_floorCells.size() > 4000) g_floorCells.clear();
		}

		// The engine leaves surfaceNormal empty for world decals and projects along the drop's flight,
		// so the surface normal comes from a havok ray along that flight (main thread, in Update).
		bool SurfaceNormal(DecalData& d, V3& n)
		{
			auto* cell = d.at<RE::TESObjectCELL*>(0x80);
			auto* world = cell && cell->IsAttached() ? cell->GetbhkWorld() : nullptr;
			if (!world)
				return false;
			const V3    o = d.at<V3>(kOrigin), dir = norm(d.at<V3>(kDir));
			const float sc = RE::bhkWorld::GetWorldScale();
			const V3    a = o - dir * 12.f, e = o + dir * 12.f;
			RE::bhkPickData pick;
			pick.rayInput.from = RE::hkVector4(a.x * sc, a.y * sc, a.z * sc, 0.f);
			pick.rayInput.to = RE::hkVector4(e.x * sc, e.y * sc, e.z * sc, 0.f);
			pick.rayInput.filterInfo = (RE::bhkCollisionFilter::GetSingleton()->GetNewSystemGroup() << 16) | std::uint32_t(RE::COL_LAYER::kLOS);
			{
				RE::BSReadLockGuard lock(world->worldLock);
				world->PickObject(pick);
			}
			if (!pick.rayOutput.HasHit())
				return false;
			alignas(16) float q[4];
			_mm_store_ps(q, pick.rayOutput.normal.quad);
			n = norm(V3{ q[0], q[1], q[2] });
			if (len(n) < 0.5f)
				return false;
			if (dot(n, dir) > 0.f) n = n * -1.f;
			return true;
		}

		// ---- world blood like the bodies' (planned): what the struck world piece looks like to us. Logged once for
		// each piece blood lands on (up to 40): whether its vertices can be read on the CPU, and whether its texture
		// repeats across it (UVs far outside 0..1), which decides how blood can be kept on it.
		void WorldProbe(RE::NiAVObject* a_obj, const V3& a_at, const V3& a_n)
		{
			static std::unordered_set<const void*> seen;
			if (!a_obj || seen.size() >= 40) return;
			RE::BSTriShape* best = nullptr;
			float bd = 1e30f;
			int shapes = 0;
			RE::BSVisit::TraverseScenegraphGeometries(a_obj, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t) return RE::BSVisit::BSVisitControl::kContinue;
				++shapes;
				const float d = len(P3(t->worldBound.center) - a_at) - t->worldBound.radius;
				if (d < bd) { bd = d; best = t; }
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			if (!best || !seen.insert(best).second) return;
			auto& gd = best->GetGeometryRuntimeData();
			auto* rd = gd.rendererData;
			const auto& td = best->GetTrishapeRuntimeData();
			using VF = RE::BSGraphics::Vertex;
			const auto vd = rd ? rd->vertexDesc : gd.vertexDesc;
			const std::uint64_t desc = *reinterpret_cast<const std::uint64_t*>(&vd);
			const std::uint32_t stride = std::uint32_t(desc & 0xF) * 4;
			float u0 = 1e30f, u1 = -1e30f, v0 = 1e30f, v1 = -1e30f;
			const bool cpu = rd && rd->rawVertexData && rd->rawIndexData;
			if (cpu && vd.HasFlag(VF::VF_UV) && stride) {
				const auto oT = vd.GetAttributeOffset(VF::VA_TEXCOORD0);
				for (std::uint32_t v = 0; v < td.vertexCount; ++v) {
					const auto* h = reinterpret_cast<const std::uint16_t*>(rd->rawVertexData + std::size_t(v) * stride + oT);
					const float u = Half(h[0]), w = Half(h[1]);
					if (!std::isfinite(u) || !std::isfinite(w)) continue;
					u0 = std::min(u0, u); u1 = std::max(u1, u); v0 = std::min(v0, w); v1 = std::max(v1, w);
				}
			}
			std::string chain;
			for (RE::NiAVObject* o = best->parent; o && chain.size() < 120; o = o->parent)
				chain += fmt::format(" < '{}'", o->name.c_str() ? o->name.c_str() : "");
			spdlog::info("world probe: blood landed on '{}' ({} shapes under '{}'): {} vertices, {} triangles, skinned {}, dynamic {}, "
				"vertices on the CPU {}, uv {}, normals {}, full precision {}, radius {:.0f}, surface normal ({:.2f} {:.2f} {:.2f}), "
				"uv range u {:.2f}..{:.2f} v {:.2f}..{:.2f}, parents{}",
				best->name.c_str() ? best->name.c_str() : "", shapes, a_obj->name.c_str() ? a_obj->name.c_str() : "", td.vertexCount, td.triangleCount,
				gd.skinInstance ? "yes" : "no", best->AsDynamicTriShape() ? "yes" : "no", cpu ? "yes" : "no",
				vd.HasFlag(VF::VF_UV) ? "yes" : "no", vd.HasFlag(VF::VF_NORMAL) ? "yes" : "no", vd.HasFlag(VF::VF_FULLPREC) ? "yes" : "no",
				best->worldBound.radius, a_n.x, a_n.y, a_n.z, u0 < 1e29f ? u0 : 0.f, u1 > -1e29f ? u1 : 0.f, v0 < 1e29f ? v0 : 0.f, v1 > -1e29f ? v1 : 0.f, chain);
		}

		void ProcessLandings()
		{
			for (auto& L : g_landings) {
				V3 n;
				if (!L.obj || !SurfaceNormal(L.d, n))
					continue;
				WorldProbe(L.obj.get(), L.d.at<V3>(kOrigin), n);
				L.d.at<V3>(kNormal) = n;
				// Collect() expects the object pointer in the data
				L.d.at<RE::NiAVObject*>(kAvObj) = L.obj.get();
				Collect(&L.d, L.kind);
				L.d.at<void*>(kAvObj) = nullptr;
			}
			g_landings.clear();
		}

		float SinceHit(std::uint32_t a_id);
		// The game's own floor and wall blood says nothing of whose it is, and the game gives draugr red. So a red
		// stain takes the kind of the bleeder nearest to it: the actor hit most lately within 3 s and 250 units,
		// else the nearest within 150 units.
		int KindNear(const V3& a_at, int a_kind)
		{
			if (a_kind != kRed || !s.rottenBlood || !s.monsterBlood) return a_kind;
			RE::Actor* hit = nullptr;
			RE::Actor* closest = nullptr;
			float      hitAge = 3.f, nearD = 150.f;
			auto look = [&](RE::Actor* a) {
				if (!a || !a->Get3D(false)) return;
				const float d = len(P3(a->GetPosition()) - a_at);
				if (d < 250.f)
					if (const float t = SinceHit(a->GetFormID()); t < hitAge) { hitAge = t; hit = a; }
				if (d < nearD) { nearD = d; closest = a; }
			};
			look(RE::PlayerCharacter::GetSingleton());
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get()) look(a.get());
			auto* who = hit ? hit : closest;
			return who && KindOf(who) == kRotten ? kRotten : a_kind;
		}

		struct AddSimpleHook
		{
			static std::int32_t thunk(RE::BGSDecalManager* a_mgr, DecalData* a_data, bool a_flag)
			{
				HookTimer ht;
				bool blood = false;
				// blood restored from a save comes through here too, with its place given in the object's own space
				const bool restored = a_data && a_data->at<std::uint8_t>(0xBE) != 0;
				if (a_data && s.enable && s.hideEngineBlood && IsEngineBlood(a_data->at<const RE::BGSTextureSet*>(kTexSet))) {
					static std::uint32_t n = 0;
					if (!s.worldStains) {
						if (++n <= 5) spdlog::info("world: hid another mod's / the game's blood stain ({} so far)", n);
						return -1;
					}
					// the game's floor and wall blood (Sanguine Symphony's, when it is installed) keeps its place, size
					// and kind, and is drawn with our texture
					if (s.replaceWorldBlood) {
						auto* was = a_data->at<const RE::BGSTextureSet*>(kTexSet);
						const int kind = restored ? KindOfSet(was) : KindNear(a_data->at<V3>(kOrigin), KindOfSet(was));
						if (auto* ours = PickStain(kind)) {
							if (++n <= 8) spdlog::info("world: '{}' drawn as our own blood, kind {}{}", was->textures[0].textureName.c_str() ? was->textures[0].textureName.c_str() : "", kind, restored ? " (from the save)" : "");
							DressWorld(*a_data, ours);
							ShrinkSplat(*a_data);
						}
					}
				}
				// our own marks saved while they were still drawn far too big
				else if (restored && s.enable) {
					auto* ts = a_data->at<const RE::BGSTextureSet*>(kTexSet);
					bool ours = false, pool = false;
					for (int k = 0; ts && k < kKinds; ++k) {
						for (auto* t : g_splatTS[k]) ours = ours || t == ts;
						pool = pool || g_poolTS[k] == ts;
					}
					const float big = std::max(a_data->at<float>(kWidth), a_data->at<float>(0x50));
					if (ours && big > 30.f) ShrinkSplat(*a_data);
					else if (const float most = 2.f * kStumpPoolMaxR * std::max(1.f, s.stumpPoolSize) * s.stainScale; pool && big > most) {
						a_data->at<float>(kWidth) *= most / big;
						a_data->at<float>(0x50) *= most / big;
					}
				}
				if (a_data && s.enable) {
					try {
						blood = IsBloodSet(a_data->at<const RE::BGSTextureSet*>(kTexSet));
						static int frames = 6;
						if (blood && frames > 0) {
							--frames;
							float     sg;
							const int pc = ProjCol(*a_data, sg);
							const V3 n = a_data->at<V3>(kNormal), dr = a_data->at<V3>(kDir);
							spdlog::info("world decal: dir ({:.2f} {:.2f} {:.2f}) normal ({:.2f} {:.2f} {:.2f}) w {:.1f} h {:.1f} projection column {} sign {}",
								dr.x, dr.y, dr.z, n.x, n.y, n.z, a_data->at<float>(kWidth), a_data->at<float>(0x50), pc, sg);
						}
						if (blood && s.splatPhysics) {
							std::scoped_lock l(g_lock);
							ShapeSplat(a_data);
						}
					} catch (...) {}
				}
				const auto r = g_addSimple(a_mgr, a_data, a_flag);
				if (blood && !restored && r != -1 && (s.wallRuns || s.pools)) {
					try {
						std::scoped_lock l(g_lock);
						if (g_landings.size() < 256) {
							Landing L;
							std::memcpy(L.d.raw, a_data->raw, sizeof(L.d.raw));
							L.obj = RE::NiPointer<RE::NiAVObject>(a_data->at<RE::NiAVObject*>(kAvObj));
							L.d.at<void*>(kAvObj) = nullptr;
							L.kind = KindOfSet(a_data->at<const RE::BGSTextureSet*>(kTexSet));
							if (IsEngineBlood(a_data->at<const RE::BGSTextureSet*>(kTexSet))) L.kind = KindNear(a_data->at<V3>(kOrigin), L.kind);
							g_landings.push_back(std::move(L));
						}
					} catch (...) {}
				}
				return r;
			}
		};

		struct AddDecalHook
		{
			static bool thunk(RE::BGSDecalManager* a_mgr, DecalData* a_data)
			{
				HookTimer ht;
				if (a_data && s.enable && s.ownHits && s.hideEngineBlood) {
					// Real Blood draws all blood on people itself: other blood decals on bodies are dropped
					auto* ts = a_data->at<const RE::BGSTextureSet*>(kTexSet);
					if (ts && !FromRealBlood(ts)) {
						static std::uint32_t n = 0;
						if (++n <= 5) spdlog::info("body: hid another mod's / the game's body decal ({} so far)", n);
						return false;
					}
				}
				if (a_data) {
					auto* ts = a_data->at<const RE::BGSTextureSet*>(kTexSet);
					if (ts && g_bruise.contains(ts)) {
						auto* av = a_data->at<RE::NiAVObject*>(kAvObj);
						// every body piece of one hit gets the same data: act on the first only
						static const void* lastData = nullptr;
						static V3          lastOrigin{};
						static float       lastTime = -1.f;
						const V3 o = a_data->at<V3>(kOrigin);
						const bool sameHit = a_data == lastData && len(o - lastOrigin) < 0.01f && g_time - lastTime < 0.5f;
						lastData = a_data;
						lastOrigin = o;
						lastTime = g_time;
						if (s.punchToFace) {
							if (sameHit)
								return false;
							bool r = false;
							const bool ok = PunchToFace(a_mgr, a_data, av, r);
							if (g_bruiseLog) {
								--g_bruiseLog;
								spdlog::info("bruise {:08X} (hit piece '{}'): {}", ts->GetFormID(), av ? av->name.c_str() : "?", ok ? (r ? "placed on the face" : "face decal refused by the engine") : "no head found");
							}
							if (ok)
								return r;
						}
						auto* geo = av ? av->AsGeometry() : nullptr;
						if (!geo || !IsSkinGeometry(geo))
							return false;  // no bruises on clothes or hair
						return g_addDecal(a_mgr, a_data);
					}
				}
				// Sanguine Symphony's painted slashes/blunt marks are replaced by Real Blood's own wound:
				// a thin cut (blades) or a small split (other hits), with TTWVR runs leaving from it.
				auto sheetPiece = [&](DecalData* dd) {
					auto* av = dd->at<RE::NiAVObject*>(kAvObj);
					return s.redSheet && av != nullptr;
				};
				if (a_data && g_cutTS && a_data->at<const RE::BGSTextureSet*>(kTexSet) == g_cutTS) {
					const bool r = sheetPiece(a_data) ? false : g_addDecal(a_mgr, a_data);
					try {
						OnBodyDecal(a_data, true);
					} catch (...) {}
					return r;
				}
				if (a_data && s.replaceHits && g_cutTS) {
					auto* ts = a_data->at<const RE::BGSTextureSet*>(kTexSet);
					if (IsSSBodyHit(ts)) {
						const bool cut = IsBladeCut(ts);
						DecalData d;
						std::memcpy(d.raw, a_data->raw, sizeof(d.raw));
						d.at<const RE::BGSTextureSet*>(kTexSet) = g_cutTS;
						d.at<const RE::BGSTextureSet*>(kTexSet2) = nullptr;
						if (!cut) {  // blunt and arrow hits: a short split, not a long slash
							d.at<float>(kWidth) *= 0.55f;
							if (d.at<float>(0x50) > 0.f) d.at<float>(0x50) *= 0.45f;
						}
						const bool r = sheetPiece(a_data) ? false : g_addDecal(a_mgr, &d);
						try {
							OnBodyDecal(a_data, cut);
						} catch (...) {}
						return r;
					}
				}
				const bool r = g_addDecal(a_mgr, a_data);
				if (a_data) {
					try {
						OnBodyDecal(a_data, false);
					} catch (...) {}
				}
				return r;
			}
		};

		// ================= wounds where the blade actually touched (Precision) or where damage landed =================
		struct BladeHit
		{
			RE::ObjectRefHandle target;
			V3                  pos, vel;
			bool                heavy, blade;
		};
		std::mutex            g_bladeLock;
		std::vector<BladeHit> g_bladeHits;
		struct LateHit
		{
			RE::ObjectRefHandle target, attacker;
			float               due;
			bool                heavy, blade, ranged = false;
			float               t0 = 0.f;      // when the hit happened
			bool                hasPos = false; // arrows: where the projectile was when it hit
			bool                counted = false; // arrows: already checked against repeat hit events
			RE::FormID          arrow = 0;       // arrows: the arrow's own reference, when known
			V3                  pos{}, vel{};
		};
		std::vector<LateHit> g_lateHits;
		bool                 g_precision = false;

		// ---- where arrows really struck: the game's own impact (ArrowProjectile::AddImpact, vtable 0xBD) gives the
		// point and the flight velocity; a ranged hit takes them from here instead of searching for the arrow after
		struct ArrowImpact { RE::ObjectRefHandle target, shooter; RE::FormID arrow; V3 at, vel; float t; };
		std::mutex               g_impactLock;
		std::vector<ArrowImpact> g_arrowImpacts;
		// each arrow wounds once: the game can report one arrow's impact more than once (and a stuck arrow stays
		// near the body), so every arrow that has been turned into a wound, or reported, is remembered for a while.
		// Arrows are told apart by their reference's form id: no handle is made for them here (that takes the
		// game's handle lock, and the impact runs inside the game's projectile update).
		struct SeenArrow { RE::FormID arrow; float t; };
		std::vector<SeenArrow> g_seenArrows;   // under g_impactLock
		constexpr float        kArrowMemory = 3.f;
		bool ArrowSeenLocked(RE::FormID a_arrow)
		{
			if (!a_arrow) return false;
			std::erase_if(g_seenArrows, [](const SeenArrow& a) { return g_time - a.t > kArrowMemory || g_time < a.t; });
			for (auto& a : g_seenArrows)
				if (a.arrow == a_arrow) return true;
			return false;
		}
		void MarkArrowLocked(RE::FormID a_arrow)
		{
			if (!a_arrow || ArrowSeenLocked(a_arrow)) return;
			if (g_seenArrows.size() > 64) g_seenArrows.erase(g_seenArrows.begin());
			g_seenArrows.push_back({ a_arrow, g_time });
		}

		constexpr float kStoppedArrow = 50.f;   // units/s: slower than this, an arrow's velocity says nothing about its flight
		// the way an arrow flew, when its own velocity has dropped to nothing: from the shooter's eyes to where it struck
		V3 ShooterDir(RE::Actor* a_shooter, const V3& a_at)
		{
			if (!a_shooter) return {};
			const V3 d = a_at - P3(a_shooter->GetLookingAtLocation());
			return len(d) > 1.f ? norm(d) : V3{};
		}

		struct ArrowImpactHook
		{
			static void thunk(RE::Projectile* a_this, RE::TESObjectREFR* a_ref, const RE::NiPoint3& a_loc, const RE::NiPoint3& a_vel,
				RE::hkpCollidable* a_col, std::int32_t a_6, std::uint32_t a_7)
			{
				HookTimer ht;
				// the arrow's own flight, read before the game stops it
				V3 flight{};
				RE::ObjectRefHandle shooter;
				RE::FormID arrow = 0;
				const bool onActor = a_ref && a_ref->As<RE::Actor>();
				if (a_this && onActor) {
					auto& rd = a_this->GetProjectileRuntimeData();
					flight = P3(rd.velocity);
					shooter = rd.shooter;
					arrow = a_this->GetFormID();
				}
				func(a_this, a_ref, a_loc, a_vel, a_col, a_6, a_7);
				if (onActor) {
					const RE::ObjectRefHandle target = a_ref->GetHandle();   // (outside our lock)
					V3 v = P3(a_vel);
					if (len(v) < kStoppedArrow && len(flight) >= kStoppedArrow) v = flight;
					std::scoped_lock l(g_impactLock);
					if (ArrowSeenLocked(arrow)) return;   // this arrow has already been reported
					MarkArrowLocked(arrow);
					if (g_arrowImpacts.size() > 32) g_arrowImpacts.erase(g_arrowImpacts.begin());
					g_arrowImpacts.push_back({ target, shooter, arrow, P3(a_loc), v, g_time });
				}
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};
		bool TakeArrowImpact(RE::Actor* a_victim, V3& a_at, V3& a_vel, RE::ObjectRefHandle& a_shooter, RE::FormID& a_arrow)
		{
			std::scoped_lock l(g_impactLock);
			for (auto it = g_arrowImpacts.rbegin(); it != g_arrowImpacts.rend(); ++it) {
				if (g_time - it->t > 1.0f) break;
				auto r = it->target.get();
				if (r.get() == a_victim) {
					a_at = it->at; a_vel = it->vel; a_shooter = it->shooter; a_arrow = it->arrow;
					g_arrowImpacts.erase(std::next(it).base());
					return true;
				}
			}
			return false;
		}
		// ranged hits already turned into a wound (one arrow can send more than one hit event, some frames apart)
		struct RecentArrowHit { RE::ObjectRefHandle target; float t; };
		std::vector<RecentArrowHit> g_recentArrowHits;
		struct FistHit
		{
			RE::ObjectRefHandle target;
			bool                power;
		};
		std::vector<FistHit> g_fistHits;

		bool IsBladeWeapon(const RE::TESObjectWEAP* w)
		{
			if (!w) return false;
			using T = RE::WEAPON_TYPE;
			const auto t = w->GetWeaponType();
			return t == T::kOneHandSword || t == T::kOneHandDagger || t == T::kOneHandAxe || t == T::kTwoHandSword || t == T::kTwoHandAxe;
		}

		// the bone a body point mostly follows (for the log: "arm", "thigh", ...)
		std::string BoneAt(Body& b, std::int32_t tri)
		{
			auto* si = b.geom ? b.geom->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			if (!si || !si->bones || tri < 0) return "?";
			const auto v = b.mesh.idx[tri * 3];
			if (v >= b.bone.size()) return "?";
			int k = 0;
			for (int j = 1; j < 4; ++j) if (b.w[v][j] > b.w[v][k]) k = j;
			const auto gi = b.bone[v][k];
			auto* bn = gi < b.nBones ? si->bones[gi] : nullptr;
			return bn && bn->name.c_str() ? bn->name.c_str() : "?";
		}

		// the visible skinned piece of an actor closest to a point (skin or clothes; not hair, eyes, our layers)
		// skin, not clothes: the body, head, hands or feet (their textures live under textures\actors\character);
		// eyes, brows, mouths and hair are not cut
		bool IsSkinPiece(RE::BSGeometry* g)
		{
			auto* lsp = g ? netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().properties[RE::BSGeometry::States::kEffect].get()) : nullptr;
			auto* mat = lsp ? static_cast<RE::BSLightingShaderMaterialBase*>(lsp->material) : nullptr;
			const char* d = mat && mat->textureSet ? mat->textureSet->GetTexturePath(RE::BSTextureSet::Texture::kDiffuse) : nullptr;
			if (!d) return false;
			std::string l(d);
			for (auto& ch : l) ch = char(std::tolower(static_cast<unsigned char>(ch)));
			std::replace(l.begin(), l.end(), '/', '\\');
			if (l.find("actors\\character") == std::string::npos) return false;
			for (const char* no : { "eye", "brow", "hair", "mouth", "teeth", "lash", "beard", "scar" })
				if (l.find(no) != std::string::npos) return false;
			return true;
		}

		// the worn item a piece belongs to (by the body slot of its skin partition), and whether it is heavy armour
		RE::TESObjectARMO* WornFor(RE::Actor* a, RE::BSGeometry* g)
		{
			auto* sk = g ? netimmerse_cast<RE::BSDismemberSkinInstance*>(g->GetGeometryRuntimeData().skinInstance.get()) : nullptr;
			if (!a || !sk) return nullptr;
			auto& rd = sk->GetRuntimeData();
			for (int i = 0; rd.partitions && i < rd.numPartitions; ++i) {
				const int slot = rd.partitions[i].slot;
				if (slot < 30 || slot > 61) continue;
				if (auto* arm = a->GetWornArmor(static_cast<RE::BGSBipedObjectForm::BipedObjectSlot>(1u << (slot - 30)))) return arm;
			}
			return nullptr;
		}
		bool IsHeavyArmourPiece(RE::Actor* a, RE::BSGeometry* g)
		{
			if (IsSkinPiece(g)) return false;   // bare skin fills the body slot too: it is never the armour
			auto* arm = WornFor(a, g);
			return arm && arm->IsHeavyArmor();
		}

		// is heavy armour the actor wears within maxDist of a point (the armour took the hit, not the body under it)
		bool HeavyArmourAt(RE::Actor* a, RE::NiAVObject* root, const V3& p, float maxDist)
		{
			bool found = false;
			if (!a || !root) return false;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance || !IsHeavyArmourPiece(a, t)) return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				if (len(P3(t->worldBound.center) - p) > t->worldBound.radius + maxDist) return RE::BSVisit::BSVisitControl::kContinue;
				Body* b = GetBody(t);
				if (!b || !PoseOnce(*b)) return RE::BSVisit::BSVisitControl::kContinue;
				std::int32_t tri; V3 bc;
				if (NearestNear(*b, p, maxDist, tri, bc) <= maxDist && tri >= 0) { found = true; return RE::BSVisit::BSVisitControl::kStop; }
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			return found;
		}

		// the skin piece nearest a point on the actor (the body under the armour that was hit)
		Body* NearestSkin(RE::NiAVObject* root, const V3& p, float maxDist, std::int32_t& outTri, V3& outBc)
		{
			Body* best = nullptr;
			float bd = maxDist;
			outTri = -1;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance || !IsSkinPiece(t)) return RE::BSVisit::BSVisitControl::kContinue;
				const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
				if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
					return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				if (len(P3(t->worldBound.center) - p) > t->worldBound.radius + bd) return RE::BSVisit::BSVisitControl::kContinue;
				Body* b = GetBody(t);
				if (!b || !PoseOnce(*b)) return RE::BSVisit::BSVisitControl::kContinue;
				std::int32_t tri; V3 bc;
				const float dd = NearestNear(*b, p, bd, tri, bc);
				if (tri >= 0 && dd < bd) { bd = dd; best = b; outTri = tri; outBc = bc; }
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			return best;
		}

		RE::BSTriShape* NearestPiece(RE::NiAVObject* root, const V3& p, float maxDist, float& outDist)
		{
			RE::BSTriShape* best = nullptr;
			outDist = maxDist;
			for (auto& pc : PiecesOf(root)) {
				auto* t = pc.t.get();
				if (len(P3(t->worldBound.center) - p) > t->worldBound.radius + outDist) continue;
				Body* b = GetBody(t);
				if (!b || !PoseOnce(*b)) continue;
				std::int32_t tri; V3 bc;
				const float dd = NearestNear(*b, p, outDist + 1.6f, tri, bc);
				// clothes win ties with the skin under them (within 1.5 units)
				const bool clothes = pc.feat != 1 && pc.feat != 4;
				if (tri >= 0 && (dd < outDist - (clothes ? 1.5f : 0.f) || (best == nullptr && dd < outDist))) { outDist = dd; best = t; }
			}
			return best;
		}

		// is anything of this person within maxDist of the point? Through the rest pose, like the drops: no full pose and
		// no new grid, so it can be asked every frame
		bool NearBody(RE::NiAVObject* root, const V3& p, float maxDist)
		{
			for (auto& pc : PiecesOf(root)) {
				auto* t = pc.t.get();
				if (len(P3(t->worldBound.center) - p) > t->worldBound.radius + maxDist) continue;
				Body* b = GetBody(t);
				if (!b || !PoseBones(*b)) continue;
				std::int32_t tri; V3 bc;
				NearestRest(*b, WorldToRest(*b, p), maxDist, tri, bc);
				if (tri < 0) continue;
				PoseTri(*b, tri);
				if (len(b->mesh.Point(tri, bc) - p) < maxDist) return true;
			}
			return false;
		}

#include "Scars.inl"
#include "LastingScars.inl"
#include "PlayerBlood.inl"

		// a wound across the blade's path: the cut runs along the swing, the blow goes into the body
		void DumpGore(Body& b, std::int32_t tri, const V3& bc, const V3& pos, const V3& vel, const V3& n, bool heavy, bool blade, const char* why);
		void ProfMark(const char* a_section);   // the frame profiler (defined with it, below)
		void SendGore(Body& b, std::int32_t tri, const V3& bc, const V3& pos, const V3& vel, const V3& n, bool heavy, bool blade, RE::Actor* victim);
		bool BladeWound(RE::Actor* victim, const V3& pos, const V3& vel, bool heavy, bool blade, float maxDist, const char* why)
		{
			auto* root = victim ? victim->Get3D(false) : nullptr;
			if (!root) return false;
			float dist;
			auto* piece = NearestPiece(root, pos, maxDist, dist);
			if (!piece) { Dbg("{}: no body piece within {:.0f} units of the hit", why, maxDist); return false; }
			// an arrow in heavy armour: no blood (it dents - later); clothes and light armour bleed. The body under
			// armour can lie a hair nearer the contact than the armour itself, so armour right at the contact
			// counts as what was hit
			if (std::string_view(why) == "arrow" && (IsHeavyArmourPiece(victim, piece) || HeavyArmourAt(victim, root, pos, 3.f))) {
				Dbg("arrow: stopped by heavy armour at the contact - no blood");
				return true;
			}
			Body* b = GetBody(piece);
			if (!b) return false;
			std::int32_t tri; V3 bc;
			NearestOnMesh(*b, pos, tri, bc);
			if (tri < 0) return false;
			const V3 q = b->mesh.Point(tri, bc);
			const auto i0 = b->mesh.idx[tri * 3], i1 = b->mesh.idx[tri * 3 + 1], i2 = b->mesh.idx[tri * 3 + 2];
			V3 n = norm(cross(b->mesh.pos[i1] - b->mesh.pos[i0], b->mesh.pos[i2] - b->mesh.pos[i0]));
			if (dot(n, b->mesh.nrm[i0] + b->mesh.nrm[i1] + b->mesh.nrm[i2]) < 0.f) n = n * -1.f;
			V3 sweep = vel - n * dot(vel, n);
			if (len(sweep) < 1e-3f) sweep = cross(n, V3{ 0, 0, 1 });
			if (len(sweep) < 1e-3f) sweep = V3{ 1, 0, 0 };
			sweep = norm(sweep);
			const float width = heavy ? 28.f : 20.f;
			const float H = blade ? width * 2.f : width;
			const float up = q.z - P3(victim->GetPosition()).z;
			Dbg("{}: wound on '{}' at bone '{}' ({:.0f} up from the feet, {:.1f} units from the contact)", why, piece->name.c_str(), BoneAt(*b, tri), up, dist);
			if (s.dumpGore) DumpGore(*b, tri, bc, q, vel, n, heavy, blade, why);
			// metal takes the blow (a dent, no blood) until the victim is weak enough for a blade to go through
			if (float weak = 0.f; s.armourDents && PieceToCut(*b) && IsHeavyArmourPiece(victim, piece)) {
				bool first = false;
				if (ArmourHolds(victim, *b, blade, weak, first) && (!first || DentAt(*b, tri, bc, heavy, weak))) return true;
			}
			if (Gore::Enabled()) {
				// skin, clothes and light armour are cut where they were hit; heavy armour dents (later), and only
				// skin showing close under it (a gap at the neck or a joint) is cut
				if (!IsHeavyArmourPiece(victim, piece) && !HeavyArmourAt(victim, root, q, 3.f)) SendGore(*b, tri, bc, q, vel, n, heavy, blade, victim);
				else {
					std::int32_t st; V3 sbc;
					if (Body* sb = NearestSkin(root, q, 4.f, st, sbc)) SendGore(*sb, st, sbc, sb->mesh.Point(st, sbc), vel, n, heavy, blade, victim);
					else Dbg("gore: hit on heavy armour '{}' - no cut (it dents, later)", piece->name.c_str());
				}
			}
			const auto before = g_woundSerial;
			const bool made = WoundAt(piece, q, sweep, H, width, len(vel) > 1e-3f ? norm(vel) : n * -1.f, blade, 4.f, nullptr);
			if (made && g_woundSerial != before) {
				const bool hole = std::string_view(why) == "arrow";
				const int   kind = hole ? RealBloodAPI::kHole : blade ? RealBloodAPI::kCut : RealBloodAPI::kSplit;
				const float sl = hole ? 0.f : blade ? 0.42f * H : 3.f, sw = hole ? 1.5f : blade ? (heavy ? 0.62f : 0.5f) : 0.7f;
				if (auto it = g_bodies.find(piece); it != g_bodies.end()) {
					NoteTaken(victim, *it->second, tri, bc, sweep, kind, sl, sw);
					if (RealBloodAPI::Scar sc; LastingActor(victim) && MakeScar(*it->second, tri, bc, sweep, kind, sl, sw, sc))
						NoteLasting(victim, *it->second, tri, sc, heavy);
				}
			}
			return made;
		}

		// ---- where every attacker's blade has been over the last half second (grip and tip, world space)
		struct BladeSample { float t; V3 grip, tip; };
		std::unordered_map<std::uint32_t, std::deque<BladeSample>> g_bladeHist;

		// ---- debug dump for the offline voxel gore tool (tools/gore_offline): one wounded body piece in its
		// rest (bind) pose with its bones, the hit, and the blade's last half second, all in rest space
		void DumpGore(Body& b, std::int32_t tri, const V3& bc, const V3& pos, const V3& vel, const V3& n, bool heavy, bool blade, const char* why)
		{
			static int left = 4;
			static std::unordered_set<const void*> done;
			if (left <= 0 || !b.geom || done.contains(b.geom.get()) || b.M.size() < b.nBones || tri < 0) return;
			auto* si = b.geom->GetGeometryRuntimeData().skinInstance.get();
			if (!si || !si->skinData || !si->bones) return;
			auto dir = SKSE::log::log_directory();
			if (!dir) return;
			done.insert(b.geom.get());
			const int slot = 4 - left--;
			// world -> rest through the hit vertex's strongest bone
			const auto i0 = b.mesh.idx[tri * 3];
			int kb = 0;
			for (int k = 1; k < 4; ++k) if (b.w[i0][k] > b.w[i0][kb]) kb = k;
			const RE::NiTransform inv = b.M[b.bone[i0][kb]].Invert();
			auto toRestP = [&](const V3& p) { return P3(inv * N3(p)); };
			auto toRestD = [&](const V3& d) { return len(d) > 1e-6f ? norm(P3(inv.rotate * N3(d))) : V3{}; };
			std::ofstream f(*dir / std::format("RealBlood_gore{}.bin", slot), std::ios::binary);
			auto u32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
			auto i32 = [&](std::int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
			auto f3 = [&](const V3& v) { f.write(reinterpret_cast<const char*>(&v), 12); };
			auto str = [&](const char* t, std::size_t n2) { std::string z(n2, char(0)); if (t) z.replace(0, std::min(n2 - 1, std::strlen(t)), t, std::min(n2 - 1, std::strlen(t))); f.write(z.data(), std::streamsize(n2)); };
			f.write("RBGD", 4);
			u32(1);
			const auto nv = std::uint32_t(b.rest.size()), nt = b.mesh.TriCount();
			u32(nv); u32(nt); u32(b.nBones);
			for (auto& v : b.rest) f3(v);
			for (auto& v : b.restN) f3(v);
			for (auto& v : b.bone) f.write(reinterpret_cast<const char*>(v.data()), 8);
			for (auto& v : b.w) f.write(reinterpret_cast<const char*>(v.data()), 16);
			f.write(reinterpret_cast<const char*>(b.mesh.idx.data()), std::streamsize(b.mesh.idx.size() * 4));
			auto* sd = si->skinData.get();
			for (std::uint32_t i = 0; i < b.nBones; ++i) {
				auto* bn = si->bones[i];
				str(bn && bn->name.c_str() ? bn->name.c_str() : "", 64);
				f3(P3(sd->boneData[i].skinToBone.Invert().translate));   // the joint in rest space
				std::int32_t par = -1;
				for (auto* pn = bn ? bn->parent : nullptr; pn && par < 0; pn = pn->parent)
					for (std::uint32_t j = 0; j < b.nBones; ++j)
						if (si->bones[j] == pn) { par = std::int32_t(j); break; }
				i32(par);
			}
			// the hit
			i32(tri);
			f3(bc);
			const auto& rv = b.mesh.idx;
			f3(b.rest[rv[tri * 3]] * bc.x + b.rest[rv[tri * 3 + 1]] * bc.y + b.rest[rv[tri * 3 + 2]] * bc.z);
			f3(toRestD(vel));
			f3(toRestD(n));
			const float speed = len(vel);
			f.write(reinterpret_cast<const char*>(&speed), 4);
			// the blade that made it: the attacker whose blade passed nearest the hit
			const std::deque<BladeSample>* hist = nullptr;
			float bd = 40.f;
			for (auto& [id, dq] : g_bladeHist) {
				if (dq.empty() || g_time - dq.back().t > 0.5f) continue;
				const auto& sm = dq.back();
				const V3 ab = sm.tip - sm.grip;
				const float t = std::clamp(dot(pos - sm.grip, ab) / std::max(dot(ab, ab), 1e-6f), 0.f, 1.f);
				const float d = len(pos - (sm.grip + ab * t));
				if (d < bd) { bd = d; hist = &dq; }
			}
			std::vector<BladeSample> smp;
			if (hist)
				for (auto& sm : *hist) if (g_time - sm.t < 0.5f) smp.push_back(sm);
			u32(std::uint32_t(smp.size()));
			for (auto& sm : smp) {
				const float t = sm.t - g_time;
				f.write(reinterpret_cast<const char*>(&t), 4);
				f3(toRestP(sm.grip));
				f3(toRestP(sm.tip));
			}
			const std::uint8_t fl[2] = { std::uint8_t(blade), std::uint8_t(heavy) };
			f.write(reinterpret_cast<const char*>(fl), 2);
			str(why, 32);
			str(b.geom->name.c_str(), 64);
			spdlog::info("gore dump {}: '{}' {} verts {} tris {} bones, blade samples {} ({:.1f} units from the hit) -> RealBlood_gore{}.bin",
				slot, b.geom->name.c_str(), nv, nt, b.nBones, smp.size(), hist ? bd : -1.f, slot);
		}

		// ---- voxel gore (Gore.h): hand the hit (and, the first time, the person's whole skin) to the worker.
		// Skyrim splits a body into pieces (body, hands, feet, head, add-ons) and each alone is an open shell the
		// voxeliser cannot fill, so all of a person's skin pieces go in together, in one rest space: the
		// piece with the most vertices is the reference, and the others are brought into its space bone by bone
		// (a bone's skin-to-bone transform in each piece, matched by name).
		void SendGore(Body& b, std::int32_t tri, const V3& bc, const V3& pos, const V3& vel, const V3& n, bool heavy, bool blade, RE::Actor* victim)
		{
			auto* root = victim ? victim->Get3D(false) : nullptr;
			if (!Gore::Enabled() || !root || !b.geom || b.M.size() < b.nBones || tri < 0) return;
			ProfMark("hits");
			struct GoreMark { ~GoreMark() { ProfMark("voxel gore"); } } goreMark;
			// The person's volume: their skin pieces and what they wear over it except heavy armour. Skyrim's outfits
			// carry only the skin that shows (there is no body under a shirt), so the shirt is the body's surface
			// there; heavy armour is a metal shell over nothing (it dents - later milestones).
			std::vector<Body*> skins;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance) return RE::BSVisit::BSVisitControl::kContinue;
				if (!IsSkinPiece(t) && (IsHeavyArmourPiece(victim, t) || FeatureOf(t) < 0 || FeatureOf(t) == 6 || FeatureOf(t) == 16))
					return RE::BSVisit::BSVisitControl::kContinue;
				const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
				if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
					return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				if (Body* sb = GetBody(t); sb && Pose(*sb) && sb->M.size() >= sb->nBones) skins.push_back(sb);
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			if (std::find(skins.begin(), skins.end(), &b) == skins.end()) skins.push_back(&b);
			Body* ref = skins.front();
			for (auto* sb : skins) if (sb->rest.size() > ref->rest.size()) ref = sb;
			auto skinOf = [](Body& x) { return x.geom->GetGeometryRuntimeData().skinInstance.get(); };
			auto boneName = [&](Body& x, std::uint32_t i) -> std::string {
				auto* si = skinOf(x);
				auto* bn = si && si->bones ? si->bones[i] : nullptr;
				return bn && bn->name.c_str() ? bn->name.c_str() : "";
			};
			auto* refSi = skinOf(*ref);
			if (!refSi || !refSi->skinData || !refSi->bones) return;
			std::unordered_map<std::string, std::uint32_t> refBone;
			for (std::uint32_t i = 0; i < ref->nBones; ++i) refBone[boneName(*ref, i)] = i;
			// a piece's skin space into the reference's, per bone of the piece
			auto toRefPerBone = [&](Body& x) {
				std::vector<RE::NiTransform> T(x.nBones);
				auto* sd = skinOf(x)->skinData.get();
				RE::NiTransform fallback{};
				bool haveFallback = false;
				for (std::uint32_t i = 0; i < x.nBones; ++i) {
					auto it = refBone.find(boneName(x, i));
					if (it == refBone.end()) continue;
					T[i] = refSi->skinData->boneData[it->second].skinToBone.Invert() * sd->boneData[i].skinToBone;
					if (!haveFallback) { fallback = T[i]; haveFallback = true; }
				}
				for (std::uint32_t i = 0; i < x.nBones; ++i)
					if (refBone.find(boneName(x, i)) == refBone.end()) T[i] = fallback;
				return T;
			};
			auto dominant = [](Body& x, std::size_t v) { int k2 = 0; for (int k = 1; k < 4; ++k) if (x.w[v][k] > x.w[v][k2]) k2 = k; return x.bone[v][k2]; };
			auto G = [](const V3& v) { return gore::V3{ v.x, v.y, v.z }; };
			// world -> reference rest space, through the hit vertex's strongest bone in the piece that was hit
			const auto Tb = toRefPerBone(b);
			const auto hb = dominant(b, b.mesh.idx[tri * 3]);
			const RE::NiTransform w2r = Tb[hb] * b.M[hb].Invert();
			auto toRefP = [&](const V3& p) { return P3(w2r * N3(p)); };
			auto toRefD = [&](const V3& d) { return len(d) > 1e-6f ? norm(P3(w2r.rotate * N3(d))) : V3{}; };
			const void* key = victim;
			std::unique_ptr<Gore::Mesh> mesh;
			if (!Gore::Known(key)) {
				mesh = std::make_unique<Gore::Mesh>();
				mesh->name = victim->GetName() ? victim->GetName() : "";
				// bones: the union of every piece's, by name, joints in reference space
				std::unordered_map<std::string, int> idxOf;
				std::vector<RE::NiAVObject*> boneNode;
				for (auto* sb : skins) {
					const auto T = toRefPerBone(*sb);
					auto* si = skinOf(*sb);
					for (std::uint32_t i = 0; i < sb->nBones; ++i) {
						const std::string nm = boneName(*sb, i);
						if (nm.empty() || idxOf.contains(nm)) continue;
						idxOf[nm] = int(mesh->bones.size());
						boneNode.push_back(si->bones[i]);
						mesh->bones.push_back({ nm, G(P3(T[i] * si->skinData->boneData[i].skinToBone.Invert().translate)), -1 });
					}
				}
				// a bone's parent: the nearest of these up its chain (skeletons such as XPMSE put helper nodes between)
				for (std::size_t i = 0; i < mesh->bones.size(); ++i)
					for (RE::NiNode* pn = boneNode[i] ? boneNode[i]->parent : nullptr; pn; pn = pn->parent)
						if (auto it = pn->name.c_str() ? idxOf.find(pn->name.c_str()) : idxOf.end(); it != idxOf.end()) { mesh->bones[i].parent = it->second; break; }
				// every piece's vertices and triangles, in reference space
				for (auto* sb : skins) {
					const auto T = toRefPerBone(*sb);
					const auto base = std::uint32_t(mesh->pos.size());
					for (std::size_t v = 0; v < sb->rest.size(); ++v) {
						const auto db = dominant(*sb, v);
						mesh->pos.push_back(G(P3(T[db] * N3(sb->rest[v]))));
						mesh->nrm.push_back(G(norm(P3(T[db].rotate * N3(sb->restN[v])))));
						const auto it = idxOf.find(boneName(*sb, db));
						mesh->bone.push_back(std::uint8_t(std::min(254, it != idxOf.end() ? it->second : 0)));
					}
					for (auto i : sb->mesh.idx) mesh->idx.push_back(base + i);
					mesh->pieces.push_back({ sb->geom->name.c_str() ? sb->geom->name.c_str() : "", base, std::uint32_t(sb->rest.size()) });
				}
			}
			Gore::Hit h;
			h.point = G(toRefP(pos));
			h.dir = G(toRefD(vel));
			h.normal = G(toRefD(n));
			h.heavy = heavy;
			h.isBlade = blade;
			h.victim = victim->GetName() ? victim->GetName() : "";
			h.piece = b.geom->name.c_str() ? b.geom->name.c_str() : "";
			// the blade that made it: the attacker whose blade passed nearest the hit, its last half second
			const std::deque<BladeSample>* hist = nullptr;
			float bd = 40.f;
			for (auto& [id, dq] : g_bladeHist) {
				if (dq.empty() || g_time - dq.back().t > 0.5f) continue;
				const auto& sm = dq.back();
				const V3 ab = sm.tip - sm.grip;
				const float t = std::clamp(dot(pos - sm.grip, ab) / std::max(dot(ab, ab), 1e-6f), 0.f, 1.f);
				const float d = len(pos - (sm.grip + ab * t));
				if (d < bd) { bd = d; hist = &dq; }
			}
			if (hist)
				for (auto& sm : *hist)
					if (g_time - sm.t < 0.5f) h.blade.push_back(rbgore::Sample{ sm.t - g_time, G(toRefP(sm.grip)), G(toRefP(sm.tip)) });
			Gore::OnHit(key, std::move(mesh), std::move(h));
		}

		bool BladeNow(RE::Actor* att, V3& grip, V3& tip, bool a_thirdPerson = false)
		{
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cam = RE::PlayerCamera::GetSingleton();
			const bool fp = !a_thirdPerson && att == pc && cam && cam->IsInFirstPerson();
			auto* r3 = fp ? pc->Get3D(true) : att->Get3D(false);
			auto* node = r3 ? r3->GetObjectByName(RE::BSFixedString("WEAPON")) : nullptr;
			if (!node || node->worldBound.radius < 6.f) return false;
			grip = P3(node->world.translate);
			const V3 c = P3(node->worldBound.center);
			V3 axis = c - grip;
			if (len(axis) < 2.f) return false;
			const float reach = len(axis) + node->worldBound.radius * 0.9f;
			tip = grip + norm(axis) * reach;
			return true;
		}

		void RecordBlades()
		{
			std::vector<RE::Actor*> actors;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			if (pc) actors.push_back(pc);
			const V3 pp = pc ? P3(pc->GetPosition()) : V3{};
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get(); a && a->Get3D(false) && len(P3(a->GetPosition()) - pp) < 3000.f) actors.push_back(a.get());
			for (auto* a : actors) {
				auto* eq = a->GetEquippedObject(false);
				auto* w = eq ? eq->As<RE::TESObjectWEAP>() : nullptr;
				if (!a->AsActorState()->IsWeaponDrawn() || !w || !w->IsMelee() || w->GetWeaponType() == RE::WEAPON_TYPE::kHandToHandMelee) { g_bladeHist.erase(a->GetFormID()); g_bladeHist.erase(0xFF000000u | a->GetFormID()); continue; }
				V3 grip, tip;
				if (!BladeNow(a, grip, tip)) continue;
				auto& H = g_bladeHist[a->GetFormID()];
				H.push_back({ g_time, grip, tip });
				while (!H.empty() && g_time - H.front().t > 0.6f) H.pop_front();
				// the player in first person: also the third-person body's blade (it still animates, and may be the
				// one hits are found with); whichever passed nearer a hit is the one the gore uses
				if (a == pc)
					if (auto* cam = RE::PlayerCamera::GetSingleton(); cam && cam->IsInFirstPerson() && BladeNow(a, grip, tip, true)) {
						auto& H3 = g_bladeHist[0xFF000000u | a->GetFormID()];
						H3.push_back({ g_time, grip, tip });
						while (!H3.empty() && g_time - H3.front().t > 0.6f) H3.pop_front();
					}
			}
			if (g_bladeHist.size() > 64) g_bladeHist.clear();
		}

		// the point of the attacker's blade nearest the victim's body around the moment of the hit
		bool BladeContact(RE::Actor* att, RE::Actor* vic, float t0, V3& pos, V3& vel, float& gap)
		{
			auto it = g_bladeHist.find(att->GetFormID());
			auto* root = vic->Get3D(false);
			if (it == g_bladeHist.end() || it->second.size() < 2 || !root) return false;
			const V3 vc = P3(root->worldBound.center);
			const float vr = root->worldBound.radius;
			float best = 24.f;
			bool found = false;
			auto& H = it->second;
			for (std::size_t i = H.size() - 1; i >= 1 && !(found && best < 0.8f); --i) {
				const auto& A = H[i - 1];
				const auto& B = H[i];
				if (B.t < t0 - 0.35f || B.t > t0 + 0.1f) continue;
				const float dt = std::max(1e-3f, B.t - A.t);
				// a few points between the two samples too: fast swings cross a body between frames
				for (int sub = 0; sub < 3; ++sub) {
					const float u = (sub + 1) / 3.f;
					const V3 g = A.grip + (B.grip - A.grip) * u, tp = A.tip + (B.tip - A.tip) * u;
					for (int k = 0; k <= 10; ++k) {
						const float f = 0.15f + 0.85f * float(k) / 10.f;
						const V3 p = g + (tp - g) * f;
						if (len(p - vc) > vr + 4.f) continue;
						float dist;
						if (NearestPiece(root, p, best, dist) && dist < best) {
							best = dist;
							pos = p;
							const V3 pa = A.grip + (A.tip - A.grip) * f, pb = B.grip + (B.tip - B.grip) * f;
							vel = (pb - pa) * (1.f / dt);
							found = true;
						}
					}
				}
				if (i == 1) break;
			}
			gap = best;
			return found;
		}

		// the point on the victim nearest a ray (where the attacker was aiming)
		bool AlongRay(RE::Actor* vic, const V3& from, const V3& dir, float from_s, float to_s, float stepLen, V3& pos, float& gap)
		{
			auto* root = vic->Get3D(false);
			if (!root) return false;
			const V3 vc = P3(root->worldBound.center);
			const float vr = root->worldBound.radius;
			float best = 30.f;
			bool found = false;
			for (float t = from_s; t <= to_s; t += stepLen) {
				const V3 p = from + dir * t;
				if (len(p - vc) > vr + 4.f) continue;
				float dist;
				if (NearestPiece(root, p, best, dist) && dist < best) { best = dist; pos = p; found = true; if (best < 0.8f) break; }
			}
			gap = best;
			return found;
		}

		RE::BSGeometry* FindHead(RE::NiAVObject* a_root, const RE::NiPoint3& a_headPos);

		// a punch: a bruise on the face (Real Blood's own trigger, no impact rules needed)
		void FistToFace(RE::Actor* actor, bool power)
		{
			static Rng rng;
			auto* root = actor ? actor->Get3D() : nullptr;
			auto* headNode = root ? root->GetObjectByName(RE::BSFixedString("NPC Head [Head]")) : nullptr;
			auto* head = headNode ? FindHead(root, headNode->world.translate) : nullptr;
			if (!head || !head->AsTriShape()) { Dbg("punch: no head mesh"); return; }
			if (auto* helm = actor->GetWornArmor(RE::BGSBipedObjectForm::BipedObjectSlot::kHead); helm && (helm->IsHeavyArmor() || helm->IsLightArmor())) {
				Dbg("punch: helmet - no bruise");
				return;
			}
			auto* av = actor->AsActorValueOwner();
			const float hp = av->GetActorValue(RE::ActorValue::kHealth), mx = std::max(1.f, av->GetPermanentActorValue(RE::ActorValue::kHealth));
			const float pct = hp / mx * 100.f;
			int stage = pct > 80.f ? 0 : (pct > 35.f ? 1 : (power ? 3 : 2));
			const float z = actor->GetAngleZ();
			const V3    fwd{ std::sin(z), std::cos(z), 0.f }, up{ 0, 0, 1 };
			const V3    side = cross(fwd, up);
			const V3    hpos = P3(headNode->world.translate);
			struct Spot { float sx, sz; };
			static constexpr Spot kSpots[] = {
				{ -2.2f, 1.6f },  { 2.2f, 1.6f }, { 0.f, 0.2f }, { 0.f, -2.4f }, { -1.4f, -2.3f }, { 1.4f, -2.3f },
				{ -3.2f, -3.4f }, { 3.2f, -3.4f }, { 0.f, -4.4f }, { -3.6f, -0.4f }, { 3.6f, -0.4f },
				{ 0.f, 3.6f }, { -2.4f, 3.4f }, { 2.4f, 3.4f }
			};
			static std::unordered_map<std::uint32_t, int> lastSpot;
			int& last = lastSpot[actor->GetFormID()];
			int  k = int(rng() * std::size(kSpots)) % int(std::size(kSpots));
			if (k == last) k = (k + 1 + int(rng() * (std::size(kSpots) - 1))) % int(std::size(kSpots));
			last = k;
			const float sx = kSpots[k].sx + (rng() - 0.5f) * 0.8f, sz = kSpots[k].sz + (rng() - 0.5f) * 0.8f;
			if (lastSpot.size() > 500) lastSpot.clear();
			if (g_faceHits.size() < 64)
				g_faceHits.push_back({ RE::NiPointer<RE::BSTriShape>(head->AsTriShape()), hpos + fwd * 14.f + up * (2.f + sz) + side * sx, fwd, stage });
			Dbg("punch: stage {} bruise on '{}' ({:.0f}% health)", stage, head->name.c_str(), pct);
		}

		// ---- stuck arrows: the game attaches the arrow model to the body at a rough spot (its collision shapes,
		// not the skin), so the arrow and its hole did not line up. Once the arrow is hanging off the body, it is
		// shifted (along the body, its own angle kept) so the point where it enters the body is the hole.
		struct ArrowFix { RE::FormID arrow; RE::ObjectRefHandle victim; RE::BSTriShape* geom; std::int32_t tri; V3 bc, dir; float t0; };
		std::vector<ArrowFix> g_arrowFixes;
		bool UnderNode(RE::NiAVObject* a_obj, RE::NiAVObject* a_root)
		{
			for (auto* o = a_obj; o; o = o->parent)
				if (o == a_root) return true;
			return false;
		}
		void StepArrowFixes()
		{
			if (g_arrowFixes.empty()) return;
			std::vector<ArrowFix> keep;
			for (auto& f : g_arrowFixes) {
				if (g_time - f.t0 > 1.5f || g_time < f.t0) { Dbg("arrow {:08X}: never seen stuck in the body - left where the game put it", f.arrow); continue; }
				auto vref = f.victim.get();
				auto* victim = vref ? vref->As<RE::Actor>() : nullptr;
				auto* vroot = victim ? victim->Get3D(false) : nullptr;
				auto* ref = RE::TESForm::LookupByID<RE::TESObjectREFR>(f.arrow);
				auto* pr = ref ? ref->As<RE::ArrowProjectile>() : nullptr;
				if (!vroot || !pr) { Dbg("arrow {:08X}: gone before it could be moved", f.arrow); continue; }
				auto* node = pr->Get3D();
				if (!node || !node->parent || !UnderNode(node, vroot)) { keep.push_back(f); continue; }   // not hanging off them yet
				auto bit = g_bodies.find(f.geom);
				if (bit == g_bodies.end() || !PoseOnce(*bit->second)) { Dbg("arrow {:08X}: its wound's body piece is gone", f.arrow); continue; }
				const V3 hole = bit->second->mesh.Point(f.tri, f.bc);
				// the arrow's own axis: the one of its model's axes that lies along its flight
				const auto& R = node->world.rotate;
				int bestC = -1;
				float bestD = 0.7f;
				V3 axis{};
				for (int c = 0; c < 3; ++c) {
					const V3 col{ R.entry[0][c], R.entry[1][c], R.entry[2][c] };
					const float l = len(col);
					if (l < 1e-4f) continue;
					const float d = dot(col * (1.f / l), f.dir);
					if (std::fabs(d) > bestD) { bestD = std::fabs(d); bestC = c; axis = col * ((d < 0.f ? -1.f : 1.f) / l); }
				}
				if (bestC < 0) { Dbg("arrow {:08X}: its model does not lie along its flight - left as it is", f.arrow); continue; }
				// where the game has it going in: along its axis, the first place it meets the body
				const V3 p0 = P3(node->world.translate);
				V3 entry{};
				float gapE = 99.f;
				if (!AlongRay(victim, p0, axis, -60.f, 60.f, 1.f, entry, gapE) || gapE > 4.f) {
					Dbg("arrow {:08X}: could not find where it goes into the body ({:.1f}) - left as it is", f.arrow, gapE);
					continue;
				}
				const V3 delta = hole - entry;
				const float dl = len(delta);
				if (dl < 0.5f) { Dbg("arrow {:08X}: already in its hole", f.arrow); continue; }
				if (dl > s.maxArrowMove) { Dbg("arrow {:08X}: {:.0f} units from its hole - too far, left as it is", f.arrow, dl); continue; }
				const RE::NiPoint3 want = node->world.translate + N3(delta);
				node->local.translate = node->parent->world.Invert() * want;
				RE::NiUpdateData ud{};
				node->Update(ud);
				Dbg("arrow {:08X}: moved {:.1f} units into its hole (on '{}', under '{}')", f.arrow, dl, f.geom->name.c_str(),
					node->parent->name.c_str() ? node->parent->name.c_str() : "?");
			}
			g_arrowFixes.swap(keep);
		}

		void ProcessHits()
		{
			StepArrowFixes();
			std::vector<BladeHit> hits;
			{
				std::scoped_lock l(g_bladeLock);
				hits.swap(g_bladeHits);
			}
			for (auto& h : hits) {
				auto ref = h.target.get();
				auto* a = ref ? ref->As<RE::Actor>() : nullptr;
				if (a) BladeWound(a, h.pos, h.vel, h.heavy, h.blade, 12.f, "Precision contact");
			}
			for (auto& fh : g_fistHits) {
				auto r = fh.target.get();
				if (auto* a = r ? r->As<RE::Actor>() : nullptr) FistToFace(a, fh.power);
			}
			g_fistHits.clear();
			std::vector<LateHit> keep;
			for (auto& lh : g_lateHits) {
				if (lh.due > g_time) { keep.push_back(lh); continue; }
				auto tref = lh.target.get();
				auto* victim = tref ? tref->As<RE::Actor>() : nullptr;
				if (!victim) continue;
				auto aref = lh.attacker.get();
				auto* attacker = aref ? aref->As<RE::Actor>() : nullptr;
				if (lh.ranged && !lh.counted) {
					lh.counted = true;
					// one wound per arrow: a second hit event from the same arrow, frames later, adds nothing
					std::erase_if(g_recentArrowHits, [](const RecentArrowHit& r) { return g_time - r.t > 0.25f || g_time < r.t; });
					bool again = false;
					for (auto& r : g_recentArrowHits)
						if (r.target == lh.target && std::fabs(r.t - lh.t0) < 0.15f) { again = true; break; }
					if (again) { Dbg("arrow: second hit event from the same arrow - skipped"); continue; }
					g_recentArrowHits.push_back({ lh.target, lh.t0 });
				}
				RE::ObjectRefHandle impactShooter;
				if (lh.ranged && !lh.hasPos && TakeArrowImpact(victim, lh.pos, lh.vel, impactShooter, lh.arrow)) {
					lh.hasPos = true;
					// the hit event can come without its cause (or with the wrong one): the arrow's own shooter
					if (!attacker) {
						aref = impactShooter.get();
						attacker = aref ? aref->As<RE::Actor>() : nullptr;
					}
					// (the impact's velocity can be the arrow's after it stopped: its flight is from the shooter)
					if (len(lh.vel) < kStoppedArrow) {
						const V3 d = ShooterDir(attacker, lh.pos);
						lh.vel = len(d) > 0.5f ? d * 1000.f : V3{};
						Dbg("arrow: impact speed near zero - flight taken from the shooter ({})", len(d) > 0.5f ? "found" : "no shooter");
					}
					Dbg("arrow: the game's impact at ({:.0f} {:.0f} {:.0f}), flying {:.0f} units/s", lh.pos.x, lh.pos.y, lh.pos.z, len(lh.vel));
				}
				// the game's impact can be reported a few frames after the hit: wait for it (up to 0.3 s) rather
				// than guess the spot from the shooter's line of sight
				if (lh.ranged && !lh.hasPos && g_time - lh.t0 < 0.3f) { keep.push_back(lh); continue; }
				if (lh.ranged && !lh.hasPos) {
					// the arrow itself: the newest arrow the shooter fired that is at the victim now (stuck in them)
					if (auto* pm = RE::Projectile::Manager::GetSingleton(); pm && attacker) {
						auto* r3 = victim->Get3D(false);
						const V3 c = r3 ? P3(r3->worldBound.center) : P3(victim->GetPosition());
						const float reach = (r3 ? r3->worldBound.radius : 60.f) + 40.f;
						float bestLive = 1e30f;
						RE::FormID chosen = 0;
						// the arrows that already made a wound, read first: our lock is never held inside the game's
						std::vector<RE::FormID> seen;
						{
							std::scoped_lock il(g_impactLock);
							std::erase_if(g_seenArrows, [](const SeenArrow& a) { return g_time - a.t > kArrowMemory || g_time < a.t; });
							for (auto& a : g_seenArrows) seen.push_back(a.arrow);
						}
						{
							RE::BSSpinLockGuard guard(pm->projectileLock);
							for (auto* list : { &pm->limited, &pm->unlimited, &pm->pending })
								for (auto& ph : *list) {
									auto pp = ph.get();
									auto* pr = pp.get();
									if (!pr || !pr->As<RE::ArrowProjectile>()) continue;
									auto& rd = pr->GetProjectileRuntimeData();
									if (rd.shooter.get().get() != attacker) continue;
									const RE::FormID self = pr->GetFormID();
									if (std::find(seen.begin(), seen.end(), self) != seen.end()) continue;   // an arrow that already made its wound (stuck in them from before)
									const V3 at = P3(pr->GetPosition());
									if (len(at - c) > reach || rd.livingTime > bestLive) continue;
									bestLive = rd.livingTime;
									V3 v = P3(rd.velocity);
									if (len(v) < 10.f) {   // stuck: its facing is the way it went in
										const float ax = pr->GetAngleX(), az = pr->GetAngleZ();
										v = V3{ std::sin(az) * std::cos(ax), std::cos(az) * std::cos(ax), -std::sin(ax) } * 1000.f;
									}
									lh.pos = at;
									lh.vel = v;
									lh.hasPos = true;
									chosen = self;
								}
						}
						if (chosen) { std::scoped_lock il(g_impactLock); MarkArrowLocked(chosen); lh.arrow = chosen; }
					}
				}
				if (lh.ranged) {
					// an arrow or bolt: a hole where it went in
					// every arrow gets its own wound: two arrows close together used to share the first one's hole
					// (repeat hit events from one arrow are already dropped above, and BladeWound keeps one wound
					// per spot per 0.4 s)
					const std::uint64_t woundBefore = [&] { auto w0 = g_actorLastWound.find(victim->GetFormID()); return w0 == g_actorLastWound.end() ? std::uint64_t(0) : w0->second.serial; }();
					auto lw = g_actorLastWound.end();
					{
						V3 dir{}, at{};
						float gap = 99.f;
						bool ok = false;
						if (lh.hasPos) {
							dir = len(lh.vel) > 10.f ? norm(lh.vel) : ShooterDir(attacker, lh.pos);
							// 1) where the arrow is: the body surface right at its point (the game's impact, or the stuck arrow)
							auto* vroot = victim->Get3D(false);
							float nearDist = 99.f;
							if (vroot && NearestPiece(vroot, lh.pos, 10.f, nearDist) && nearDist < 10.f) {
								at = lh.pos; gap = nearDist; ok = true;
								Dbg("arrow: wound where the arrow struck ({:.0f} {:.0f} {:.0f}), {:.1f} units from the body", lh.pos.x, lh.pos.y, lh.pos.z, nearDist);
							}
							// 2) a little way along its own flight, either side of that point (never back up the shooter's line)
							if (!ok && len(dir) > 0.5f) {
								ok = AlongRay(victim, lh.pos, dir, -12.f, 12.f, 1.f, at, gap);
								Dbg("arrow: along its flight from ({:.0f} {:.0f} {:.0f}) -> body {} ({:.1f})", lh.pos.x, lh.pos.y, lh.pos.z, ok ? "found" : "not found", gap);
							}
							// 3) the body nearest the arrow itself, not a guess aimed from the shooter at the middle of the body
							if (!ok) { at = lh.pos; gap = 27.f; ok = true; Dbg("arrow: wound at the body nearest the arrow"); }
						}
						if (!ok && attacker) {
							auto* root = victim->Get3D(false);
							const V3 from = P3(attacker->GetLookingAtLocation());
							const V3 c = root ? P3(root->worldBound.center) : P3(victim->GetPosition());
							dir = norm(c - from);
							ok = AlongRay(victim, from, dir, 0.f, len(c - from) + 60.f, 3.f, at, gap);
							Dbg("arrow: no impact and no arrow found - aimed from the shooter's eyes at the middle of the body ({})", ok ? "found" : "not found");
						}
						if (ok) BladeWound(victim, at, dir * 400.f, false, false, gap + 3.f, "arrow");
						else Dbg("arrow: no body surface found for the wound - no blood from this arrow");
						lw = g_actorLastWound.find(victim->GetFormID());
						// a wound from this arrow (made just now), not an older one from another hit
						if (lw != g_actorLastWound.end() && lw->second.serial == woundBefore) {
							Dbg("arrow: no new wound made (heavy armour, or the same spot as a wound a moment ago)");
							lw = g_actorLastWound.end();
						}
					}
					if (lw != g_actorLastWound.end()) {
						auto it = g_bodies.find(lw->second.geom);
						if (it != g_bodies.end()) {
							Rng rr; rr.s = std::uint32_t(g_frame * 2246822519u) | 1u;
							PaintCrater(*it->second, lw->second.tri, lw->second.bc, 0.9f + rr() * 0.4f);
							Dbg("arrow hole on '{}'", lw->second.geom->name.c_str());
							// the game sticks the arrow model in at a rough spot: move it to the hole
							if (s.moveStuckArrows && lh.arrow && len(lh.vel) > 10.f && g_arrowFixes.size() < 32)
								g_arrowFixes.push_back({ lh.arrow, lh.target, lw->second.geom, lw->second.tri, lw->second.bc, norm(lh.vel), g_time });
						}
					}
					continue;
				}
				auto wt = g_actorWoundTime.find(victim->GetFormID());
				if (wt != g_actorWoundTime.end() && g_time - wt->second < 0.4) continue;   // already wounded by this hit (Precision)
				if (!attacker) continue;
				// 1) where the attacker's blade actually was
				V3 pos, vel;
				float gap;
				if (BladeContact(attacker, victim, lh.t0, pos, vel, gap)) {
					BladeWound(victim, pos, vel, lh.heavy, lh.blade, gap + 3.f, "blade contact");
					continue;
				}
				// 2) along the attacker's aim
				V3 from, dirv;
				auto* pc = RE::PlayerCharacter::GetSingleton();
				if (attacker == pc) {
					auto* cam = RE::PlayerCamera::GetSingleton();
					auto* cr = cam ? cam->cameraRoot.get() : nullptr;
					if (!cr) continue;
					from = P3(cr->world.translate);
					dirv = norm(V3{ cr->world.rotate.entry[0][1], cr->world.rotate.entry[1][1], cr->world.rotate.entry[2][1] });
				} else {
					from = P3(attacker->GetLookingAtLocation());
					const float z = attacker->GetAngleZ(), x = attacker->GetAngleX();
					dirv = norm(V3{ std::sin(z) * std::cos(x), std::cos(z) * std::cos(x), -std::sin(x) });
				}
				V3 aim;
				if (!AlongRay(victim, from, dirv, 0.f, 350.f, 3.f, aim, gap)) { Dbg("hit: nothing of the victim near the attacker's blade or aim"); continue; }
				Rng rng; rng.s = std::uint32_t(g_frame * 2654435761u) | 1u;
				const V3 side = norm(cross(dirv, V3{ 0, 0, 1 }));
				const V3 sweep = norm(side * (rng() < 0.5f ? -1.f : 1.f) + V3{ 0, 0, rng() * 1.2f - 0.6f });
				BladeWound(victim, aim, sweep * 300.f + dirv * 120.f, lh.heavy, lh.blade, gap + 3.f, "hit along the aim");
			}
			g_lateHits.swap(keep);
		}

		// ---- the blade itself: wherever an attacker's weapon passes into someone's body, it bleeds there.
		// Covers kill moves (no hit event, no Precision contact) and setups without Precision.
		struct BladeTrack { V3 tip; float t = -1.f; };
		std::unordered_map<std::uint32_t, BladeTrack>  g_bladeTrack;
		std::unordered_map<std::uint64_t, float>       g_bladePairTime;
		std::unordered_map<std::uint64_t, float>       g_bladePairMiss;   // looked closely and made no wound: rest a moment

		void TrackBlades()
		{
			static float acc = 0.f;
			std::vector<RE::Actor*> actors;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cam = RE::PlayerCamera::GetSingleton();
			if (pc && pc->Get3D(false) && !(cam && cam->IsInFirstPerson())) actors.push_back(pc);
			else if (pc) actors.push_back(pc);   // still a victim in first person
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get(); a && a->Get3D(false)) actors.push_back(a.get());
			const bool firstPerson = cam && cam->IsInFirstPerson();
			for (auto* att : actors) {
				if (att == pc && firstPerson) continue;   // the 3rd-person body doesn't swing in 1st person
				auto* w = att->GetEquippedObject(false) ? att->GetEquippedObject(false)->As<RE::TESObjectWEAP>() : nullptr;
				if (!w || !w->IsMelee() || w->GetWeaponType() == RE::WEAPON_TYPE::kHandToHandMelee) { g_bladeTrack.erase(att->GetFormID()); continue; }
				const bool kill = att->IsInKillMove();
				if (!kill && (g_precision || s.ownHits || !att->IsAttacking())) { g_bladeTrack.erase(att->GetFormID()); continue; }
				auto* node = att->GetNodeByName("WEAPON");
				if (!node || node->worldBound.radius < 8.f) continue;
				const V3 grip = P3(node->world.translate), c = P3(node->worldBound.center);
				V3 axis = c - grip;
				if (len(axis) < 2.f) continue;
				const float reach = len(axis) + node->worldBound.radius * 0.9f;
				axis = norm(axis);
				const V3 tip = grip + axis * reach;
				auto& tr = g_bladeTrack[att->GetFormID()];
				V3 vel = tr.t >= 0.f && g_time > tr.t ? (tip - tr.tip) * (1.f / std::max(1e-3f, g_time - tr.t)) : V3{};
				tr.tip = tip; tr.t = g_time;
				if (len(vel) < 20.f) vel = axis * 150.f;   // a held stab: the blow goes along the blade
				for (auto* vic : actors) {
					if (vic == att) continue;
					auto* root = vic->Get3D(false);
					if (!root) continue;
					const V3 vc = P3(root->worldBound.center);
					if (len(vc - (grip + axis * (reach * 0.5f))) > root->worldBound.radius + reach * 0.5f + 5.f) continue;
					const std::uint64_t key = (std::uint64_t(att->GetFormID()) << 32) | vic->GetFormID();
					auto pt = g_bladePairTime.find(key);
					if (pt != g_bladePairTime.end() && g_time - pt->second < (kill ? 0.5f : 0.3f)) continue;
					if (auto ms = g_bladePairMiss.find(key); ms != g_bladePairMiss.end() && g_time >= ms->second && g_time - ms->second < 0.05f) continue;
					bool looked = false, wounded = false;
					// along the blade (not the hilt), about every 5 units
					const int n = std::clamp(int(reach / 5.f), 6, 24);
					for (int i = 0; i <= n; ++i) {
						const V3 p = grip + axis * (reach * (0.22f + 0.78f * float(i) / float(n)));
						if (len(p - vc) > root->worldBound.radius) continue;
						// (the cheap look first, with some slack: a kill move posed the whole victim every frame, 5 ms)
						if (!NearBody(root, p, 5.f)) continue;
						looked = true;
						float dist;
						if (!NearestPiece(root, p, 3.f, dist)) continue;
						if (BladeWound(vic, p, vel, kill || w->GetWeaponType() >= RE::WEAPON_TYPE::kTwoHandSword, IsBladeWeapon(w), 3.f,
								kill ? "kill move blade" : "blade in body")) {
							g_bladePairTime[key] = g_time;
							wounded = true;
							break;
						}
					}
					if (looked && !wounded) {
						if (g_bladePairMiss.size() > 256) g_bladePairMiss.clear();
						g_bladePairMiss[key] = g_time;
					}
				}
			}
			(void)acc;
		}

		// ---- dismemberment: when a body piece's stump cap (a gore partition, slot 100+) switches on, the
		// limb or head has just come off there. The stump spurts in pulses and bleeds down the body.
		struct PartWatch
		{
			std::uint64_t                 vis = 0;
			float                         seen = 0.f;
			RE::NiPointer<RE::BSTriShape> keep;
		};
		std::unordered_map<RE::BSTriShape*, PartWatch> g_partWatch;
		std::unordered_map<std::uint32_t, float>       g_lastHitAt;   // any hit, by victim
		float SinceHit(std::uint32_t a_id)
		{
			std::scoped_lock l(g_lock);
			auto it = g_lastHitAt.find(a_id);
			return it == g_lastHitAt.end() ? 1e9f : g_time - it->second;
		}
		// head parts that switch on and off for reasons other than gore (hair, long hair, circlet, ears)
		bool GoreSlot(std::uint16_t slot)
		{
			if (slot < 100) return false;
			return !(slot == 131 || slot == 141 || slot == 142 || slot == 143);
		}
		float                                          g_partNext = 0.f;

		bool IsGorePiece(RE::BSGeometry* g);
		void SoakStump(RE::Actor* a, const V3& at, const V3& out);
		void OnStump(RE::Actor* a, RE::BSTriShape* t, int pi, std::uint16_t slot)
		{
			Body* b = GetBody(t);
			if (!b || !Pose(*b) || b->partTri.size() < std::size_t(pi) + 2) {
				Dbg("stump: '{}' partition {} (slot {}) - no mesh data for it", t->name.c_str(), pi, slot);
				return;
			}
			const auto t0 = b->partTri[pi], t1 = b->partTri[pi + 1];
			if (t1 <= t0) return;
			V3 c{}, nsum{};
			float area = 0.f;
			for (auto tri = t0; tri < t1; ++tri) {
				const auto i0 = b->mesh.idx[tri * 3], i1 = b->mesh.idx[tri * 3 + 1], i2 = b->mesh.idx[tri * 3 + 2];
				V3 cr = cross(b->mesh.pos[i1] - b->mesh.pos[i0], b->mesh.pos[i2] - b->mesh.pos[i0]);
				if (dot(cr, b->mesh.nrm[i0] + b->mesh.nrm[i1] + b->mesh.nrm[i2]) < 0.f) cr = cr * -1.f;
				const float A = len(cr) * 0.5f;
				c = c + (b->mesh.pos[i0] + b->mesh.pos[i1] + b->mesh.pos[i2]) * (A / 3.f);
				nsum = nsum + cr;
				area += A;
			}
			if (area <= 1e-4f) return;
			c = c * (1.f / area);
			const V3 out = len(nsum) > 1e-4f ? norm(nsum) : V3{ 0, 0, 1 };
			// the cap triangle nearest the middle: the spurt leaves from there
			std::int32_t best = -1;
			float bd = 1e30f;
			for (auto tri = t0; tri < t1; ++tri) {
				const V3 m = b->mesh.Point(std::int32_t(tri), V3{ 1.f / 3, 1.f / 3, 1.f / 3 });
				const float d = len(m - c);
				if (d < bd) { bd = d; best = std::int32_t(tri); }
			}
			if (best < 0) return;
			const V3 bc{ 1.f / 3, 1.f / 3, 1.f / 3 };
			Dbg("stump: {} lost a part on '{}' (slot {}), stump {:.0f} up from the feet, spurting", a->GetName(), t->name.c_str(), slot,
				c.z - P3(a->GetPosition()).z);
			// the stump is soaked and bleeds down the body
			for (auto tri = t0; tri < t1; tri += std::max<std::uint32_t>(1, (t1 - t0) / 40))
				PaintSplat(*b, std::int32_t(tri), bc, out * -60.f, 2.6f);
			b->wounds.push_back(MakeWound(best, bc, 2.6f, true, b->rng));
			b->emits.emplace_back(b->wounds.back().runs.size());
			b->woundTime.push_back(b->clock);
			b->wantSheet = true;
			// one big gush, then arterial pulses that weaken
			Gush(*b, best, bc, out, 18, 1.f);
			if (g_pulses.size() < 64)
				g_pulses.push_back({ t, best, bc, out, 10, g_time + 0.3f, 0.32f, true });
			// and the ring of blood round the cut, on the skin and the clothes there
			SoakStump(a, c, out);
		}

		// ---- Dismembering Framework / Next-Gen Decapitations don't switch partitions: they shrink the limb's
		// bone to nothing (and cull it), so the whole limb collapses into its joint. Watch the limb bones; when
		// one goes away right after a hit, that joint is the stump, and it pulses drops that land and stain.
		constexpr const char* kLimbBones[] = { "NPC Head [Head]", "NPC Neck [Neck]", "NPC L UpperArm [LUar]", "NPC R UpperArm [RUar]",
			"NPC L Forearm [LLar]", "NPC R Forearm [RLar]", "NPC L Hand [LHnd]", "NPC R Hand [RHnd]", "NPC L Thigh [LThg]",
			"NPC R Thigh [RThg]", "NPC L Calf [LClf]", "NPC R Calf [RClf]", "NPC L Foot [Lft ]", "NPC R Foot [Rft ]" };
		constexpr int kNumLimbBones = int(std::size(kLimbBones));
		struct BoneWatch { std::uint32_t gone = 0; float seen = 0.f; };
		std::unordered_map<std::uint32_t, BoneWatch> g_boneWatch;   // by actor FormID
		struct StumpBleed { RE::ActorHandle actor; int bone, left; float next, gap; RE::NiPointer<RE::NiAVObject> piece; };
		std::vector<StumpBleed> g_stumpBleeds;
		Rng                     g_stumpRng;
		std::string             g_stumpModel;   // Dismembering Framework's stump spray, if it is installed

		// the same stump seen twice (its bone shrank and its gore piece showed up): within a second and close by.
		// A different part coming off in the same second (the head, then a calf) is its own stump.
		struct SeenStump { float t; V3 at; };
		std::unordered_map<std::uint32_t, std::vector<SeenStump>> g_lastStump;   // by actor FormID
		// Each limb bleeds as a stump once: the dismemberment mod puts its gore pieces on again with later cuts, which
		// looked like new stumps (the same three limbs were soaked again 35 s later, a second's work in one go).
		// The limb is the limb bone nearest the stump; the head and the neck are one.
		// (with the 3D they were seen on: someone raised from the dead, or reloaded, has their limbs back and can lose
		// them again)
		struct StumpLimbs { const void* root = nullptr; std::uint32_t done = 0; };
		std::unordered_map<std::uint32_t, StumpLimbs> g_stumpLimbs;   // by actor FormID: limbs already done
		int NearestLimb(RE::Actor* a, const V3& at)
		{
			auto* root = a ? a->Get3D(false) : nullptr;
			if (!root) return -1;
			int best = -1;
			float bd = 30.f;   // (farther than this from every limb bone: not a limb stump)
			for (int i = 0; i < kNumLimbBones; ++i)
				if (auto* n = root->GetObjectByName(kLimbBones[i])) {
					const float d = len(P3(n->world.translate) - at);
					if (d < bd) { bd = d; best = i; }
				}
			return best;
		}
		bool StumpTaken(RE::Actor* a, const V3& at)
		{
			if (g_lastStump.size() > 256) g_lastStump.clear();
			if (g_stumpLimbs.size() > 512) g_stumpLimbs.clear();
			auto& v = g_lastStump[a->GetFormID()];
			std::erase_if(v, [](const SeenStump& x) { return g_time - x.t > 1.f; });
			for (auto& x : v)
				if (len(x.at - at) < 20.f) return true;
			int limb = NearestLimb(a, at);
			if (limb == 1) limb = 0;
			auto& sl = g_stumpLimbs[a->GetFormID()];
			if (const void* root = a->Get3D(false); sl.root != root) { sl.root = root; sl.done = 0; }
			auto& done = sl.done;
			if (limb >= 0 && (done & (1u << limb))) {
				Dbg("stump: {} - that limb already bled as a stump; the gore pieces came back with a later cut", a->GetName());
				return true;
			}
			if (limb >= 0) done |= 1u << limb;
			v.push_back({ g_time, at });
			return false;
		}

		bool BoneGone(const RE::NiAVObject* n) { return n && (n->world.scale < 0.05f || n->GetAppCulled()); }

		// which way is out of the body at a point: away from the chest
		V3 OutOfBody(RE::Actor* a, const V3& at)
		{
			auto* root = a ? a->Get3D(false) : nullptr;
			auto* chest = root ? root->GetObjectByName("NPC Spine2 [Spn2]") : nullptr;
			const V3 c = chest ? P3(chest->world.translate) : (root ? P3(root->worldBound.center) : at - V3{ 0, 0, 1 });
			return len(at - c) > 1e-3f ? norm(at - c) : V3{ 0, 0, 1 };
		}

		// the stump: the gore cap the dismemberment mod put there, or the joint the limb collapsed into,
		// and which way is out of the body there
		bool StumpPoint(RE::Actor* a, int bone, V3& at, V3& out, RE::NiAVObject* piece = nullptr)
		{
			if (piece) {
				if (!piece->parent) return false;
				at = P3(piece->worldBound.center);
				out = OutOfBody(a, at);
				return true;
			}
			auto* root = a ? a->Get3D(false) : nullptr;
			auto* n = root ? root->GetObjectByName(kLimbBones[bone]) : nullptr;
			if (!n) return false;
			at = P3(n->world.translate);
			const V3 seg = n->parent ? at - P3(n->parent->world.translate) : V3{ 0, 0, 1 };
			out = len(seg) > 1e-3f ? norm(seg) : V3{ 0, 0, 1 };
			return true;
		}

		// the stump bleeds down the body: a heavy wound on the nearest real surface left on the body (or the
		// clothes over it) at the stump. Collapsed limb triangles (no area) and the gore cap itself are skipped.
		// the ring of blood around a stump: every surviving triangle on the rim of the cut (next to the triangles
		// that collapsed with the lost limb, or on the mesh's own open edge there, like the neck of a body once its
		// head is gone) is soaked, and runs leave from points spread round the rim
		int RingStump(Body& b, const V3& at, const V3& out, float radius, int a_band = 0)
		{
			const auto nt = b.mesh.TriCount();
			if (b.mesh.adj.size() < nt) return 0;
			auto area2 = [&](std::uint32_t k) {
				const V3& p0 = b.mesh.pos[b.mesh.idx[k * 3]];
				return len(cross(b.mesh.pos[b.mesh.idx[k * 3 + 1]] - p0, b.mesh.pos[b.mesh.idx[k * 3 + 2]] - p0));
			};
			const V3 ctr{ 1.f / 3, 1.f / 3, 1.f / 3 };
			std::vector<std::int32_t> rim;
			for (std::uint32_t k = 0; k < nt && rim.size() < 400; ++k) {
				if (area2(k) < 0.02f) continue;                                        // collapsed with the limb
				if (len(b.mesh.Point(std::int32_t(k), ctr) - at) > radius) continue;
				for (int e = 0; e < 3; ++e) {
					const int nb = b.mesh.adj[k][e];
					if (nb < 0 || area2(std::uint32_t(nb)) < 0.02f) { rim.push_back(std::int32_t(k)); break; }
				}
			}
			if (rim.empty()) return 0;
			// soak the rim: a tight band of blood all the way round (stride keeps big rims cheap)
			const std::size_t stride = std::max<std::size_t>(1, rim.size() / 120);
			for (std::size_t i = 0; i < rim.size(); i += stride) {
				const V3 jit{ (b.rng() - 0.5f) * 14.f, (b.rng() - 0.5f) * 14.f, -10.f };
				PaintSplat(b, rim[i], ctr, out * -25.f + jit, 1.5f + b.rng() * 0.8f);
			}
			// a_band: a band of blood a few triangles wide on from the rim (the neck: the cut's own rim sits under the
			// dismemberment mod's cap, so a ring only on it left the skin below the cap clean)
			if (a_band > 0) {
				std::vector<std::uint8_t> seen(nt, 0);
				std::vector<std::int32_t> front = rim, band;
				for (auto k : rim) seen[std::size_t(k)] = 1;
				for (int lv = 0; lv < a_band && !front.empty() && band.size() < 1200; ++lv) {
					std::vector<std::int32_t> next;
					for (auto k : front)
						for (int e = 0; e < 3; ++e) {
							const int nb = b.mesh.adj[std::size_t(k)][e];
							if (nb < 0 || seen[std::size_t(nb)] || area2(std::uint32_t(nb)) < 0.02f) continue;
							seen[std::size_t(nb)] = 1;
							next.push_back(nb);
						}
					band.insert(band.end(), next.begin(), next.end());
					front.swap(next);
				}
				const std::size_t bs = std::max<std::size_t>(1, band.size() / 120);
				for (std::size_t i = 0; i < band.size(); i += bs) {
					const V3 jit{ (b.rng() - 0.5f) * 14.f, (b.rng() - 0.5f) * 14.f, -10.f };
					PaintSplat(b, band[i], ctr, out * -25.f + jit, 1.4f + b.rng() * 0.8f);
				}
			}
			// runs from round the rim: up to five wounds spread along it
			const std::size_t nw = std::min<std::size_t>(5, rim.size());
			for (std::size_t i = 0; i < nw; ++i) {
				const std::int32_t t = rim[(i * rim.size()) / nw + std::size_t(b.rng() * float(std::max<std::size_t>(1, rim.size() / nw - 1)))];
				b.wounds.push_back(MakeWound(t, ctr, 2.2f, true, b.rng));
				if (a_band > 0) for (auto& r : b.wounds.back().runs) { r.lifetime *= 1.6f; r.speed *= 1.2f; }   // down the neck, onto the chest
				b.emits.emplace_back(b.wounds.back().runs.size());
				b.woundTime.push_back(b.clock);
			}
			b.wantSheet = true;
			b.idle = 0.f;
			return int(rim.size());
		}

		// the dismemberment mod's cap over the cut (the flesh-coloured end of the neck or limb), nearest the stump
		RE::BSTriShape* FindCap(RE::NiAVObject* root, const V3& at, float reach, const V3* awayFrom = nullptr)
		{
			RE::BSTriShape* best = nullptr;
			float bd = reach;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !IsGorePiece(t)) return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				const float d = len(P3(t->worldBound.center) - at);
				// (the cap on the part that came off, like the severed head's own cap, is not the stump's)
				if (awayFrom && len(P3(t->worldBound.center) - *awayFrom) < d) return RE::BSVisit::BSVisitControl::kContinue;
				if (d < bd) { bd = d; best = t; }
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			return best;
		}

		// the cut face of a stump's cap: the end of the cap that faces away from the body. It is soaked, its edge
		// gets a ring of blood, and long runs leave from that edge down the cap and on over the body and clothes
		// (the neck: down onto the chest)
		int RingOnCap(Body& cb, const V3& dir)
		{
			const auto nt = cb.mesh.TriCount();
			if (!nt || cb.mesh.adj.size() < nt) return 0;
			float lo = 1e30f, hi = -1e30f;
			for (auto& p : cb.mesh.pos) { const float d = dot(p, dir); lo = std::min(lo, d); hi = std::max(hi, d); }
			if (!(hi > lo)) return 0;
			const V3 ctr{ 1.f / 3, 1.f / 3, 1.f / 3 };
			std::vector<std::uint8_t> top(nt, 0);
			for (std::uint32_t k = 0; k < nt; ++k) {
				const auto i0 = cb.mesh.idx[k * 3], i1 = cb.mesh.idx[k * 3 + 1], i2 = cb.mesh.idx[k * 3 + 2];
				V3 n = cross(cb.mesh.pos[i1] - cb.mesh.pos[i0], cb.mesh.pos[i2] - cb.mesh.pos[i0]);
				if (len(n) < 1e-5f) continue;
				n = norm(n);
				if (dot(n, cb.mesh.nrm[i0] + cb.mesh.nrm[i1] + cb.mesh.nrm[i2]) < 0.f) n = n * -1.f;
				const float h = dot(cb.mesh.Point(std::int32_t(k), ctr), dir);
				if (h > lo + 0.55f * (hi - lo) && dot(n, dir) > 0.3f) top[k] = 1;
			}
			std::vector<std::int32_t> face, rim;
			for (std::uint32_t k = 0; k < nt; ++k) {
				if (!top[k]) continue;
				face.push_back(std::int32_t(k));
				for (int e = 0; e < 3; ++e) {
					const int nb = cb.mesh.adj[k][e];
					if (nb < 0 || !top[nb]) { rim.push_back(std::int32_t(k)); break; }
				}
			}
			if (face.empty()) return 0;
			if (rim.empty()) rim = face;
			const std::size_t fs = std::max<std::size_t>(1, face.size() / 80);
			for (std::size_t i = 0; i < face.size(); i += fs)
				PaintSplat(cb, face[i], ctr, dir * -20.f, 1.6f + cb.rng() * 0.6f);
			const std::size_t rs = std::max<std::size_t>(1, rim.size() / 80);
			for (std::size_t i = 0; i < rim.size(); i += rs) {
				const V3 jit{ (cb.rng() - 0.5f) * 12.f, (cb.rng() - 0.5f) * 12.f, -10.f };
				PaintSplat(cb, rim[i], ctr, dir * -25.f + jit, 1.8f + cb.rng() * 0.8f);
			}
			const std::size_t nw = std::min<std::size_t>(5, rim.size());
			for (std::size_t i = 0; i < nw; ++i) {
				cb.wounds.push_back(MakeWound(rim[(i * rim.size()) / nw], ctr, 2.6f, true, cb.rng));
				for (auto& r : cb.wounds.back().runs) { r.lifetime *= 1.8f; r.speed *= 1.2f; }
				cb.emits.emplace_back(cb.wounds.back().runs.size());
				cb.woundTime.push_back(cb.clock);
			}
			cb.wantSheet = true;
			cb.idle = 0.f;
			return int(rim.size());
		}

		// the rim of the cap: its open edge (where it meets the skin), world points
		std::vector<V3> CapRim(RE::BSTriShape* cap)
		{
			std::vector<V3> rim;
			Body* cb = cap && cap->GetGeometryRuntimeData().skinInstance ? GetBody(cap) : nullptr;
			if (!cb || !Pose(*cb) || cb->mesh.adj.size() < cb->mesh.TriCount()) return rim;
			for (std::uint32_t k = 0; k < cb->mesh.TriCount(); ++k)
				for (int e = 0; e < 3; ++e)
					if (cb->mesh.adj[k][e] < 0) {
						rim.push_back(cb->mesh.pos[cb->mesh.idx[k * 3 + e]]);
						rim.push_back(cb->mesh.pos[cb->mesh.idx[k * 3 + (e + 1) % 3]]);
					}
			if (rim.size() > 96) {
				std::vector<V3> thin;
				const std::size_t st = rim.size() / 96 + 1;
				for (std::size_t i = 0; i < rim.size(); i += st) thin.push_back(rim[i]);
				rim.swap(thin);
			}
			return rim;
		}

		// the rim of a cap that is not skinned (Dismembering Framework's neck caps hang off the neck node as plain
		// meshes): read from its own vertex data, the edges used by only one triangle, in world space
		std::vector<V3> CapRimStatic(RE::BSTriShape* cap)
		{
			std::vector<V3> rim;
			auto* rd = cap ? cap->GetGeometryRuntimeData().rendererData : nullptr;
			if (!rd || !rd->rawVertexData || !rd->rawIndexData) {
				Dbg("stump: the cap '{}' keeps no vertex data to read its edge from", cap ? cap->name.c_str() : "?");
				return rim;
			}
			const auto& td = cap->GetTrishapeRuntimeData();
			const std::uint32_t nv = td.vertexCount, nt = td.triangleCount;
			auto vd = rd->vertexDesc;
			const std::uint64_t desc = *reinterpret_cast<const std::uint64_t*>(&vd);
			const std::uint32_t stride = std::uint32_t(desc & 0xF) * 4;
			using VF = RE::BSGraphics::Vertex;
			if (!nv || !nt || !stride || !vd.HasFlag(VF::VF_VERTEX)) return rim;
			const auto oTd = vd.GetAttributeOffset(VF::VA_TEXCOORD0);
			const bool full = vd.HasFlag(VF::VF_FULLPREC) || (vd.HasFlag(VF::VF_UV) && oTd >= 16);
			std::vector<V3> pos(nv);
			for (std::uint32_t v = 0; v < nv; ++v) {
				const std::uint8_t* q = rd->rawVertexData + std::size_t(v) * stride;
				if (full) { const float* f = reinterpret_cast<const float*>(q); pos[v] = { f[0], f[1], f[2] }; }
				else { const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(q); pos[v] = { Half(h[0]), Half(h[1]), Half(h[2]) }; }
			}
			// weld by position (split UVs leave twin vertices on the same spot), then count each edge's triangles
			std::unordered_map<std::uint64_t, std::uint32_t> weldOf;
			std::vector<std::uint32_t> weld(nv);
			for (std::uint32_t v = 0; v < nv; ++v) {
				const auto qx = std::int64_t(std::lround(pos[v].x * 100.f)) & 0x1FFFFF, qy = std::int64_t(std::lround(pos[v].y * 100.f)) & 0x1FFFFF,
						   qz = std::int64_t(std::lround(pos[v].z * 100.f)) & 0x1FFFFF;
				const std::uint64_t key = std::uint64_t(qx) | (std::uint64_t(qy) << 21) | (std::uint64_t(qz) << 42);
				weld[v] = weldOf.emplace(key, v).first->second;
			}
			std::unordered_map<std::uint64_t, std::uint32_t> edges;   // edge -> how many triangles use it
			std::unordered_map<std::uint64_t, std::array<std::uint32_t, 2>> ends;
			for (std::uint32_t t = 0; t < nt; ++t)
				for (int e = 0; e < 3; ++e) {
					const std::uint32_t a = rd->rawIndexData[t * 3 + e], b2 = rd->rawIndexData[t * 3 + (e + 1) % 3];
					if (a >= nv || b2 >= nv) return rim;
					const std::uint32_t wa = weld[a], wb = weld[b2];
					if (wa == wb) continue;
					const std::uint64_t key = (std::uint64_t(std::min(wa, wb)) << 32) | std::max(wa, wb);
					++edges[key];
					ends[key] = { a, b2 };
				}
			const RE::NiTransform& W = cap->world;
			for (auto& [key, c] : edges)
				if (c == 1) {
					const auto& ab = ends[key];
					rim.push_back(P3(W * N3(pos[ab[0]])));
					rim.push_back(P3(W * N3(pos[ab[1]])));
				}
			if (rim.size() > 96) {
				std::vector<V3> thin;
				const std::size_t st = rim.size() / 96 + 1;
				for (std::size_t i = 0; i < rim.size(); i += st) thin.push_back(rim[i]);
				rim.swap(thin);
			}
			return rim;
		}

		// ---- a plain (unskinned) neck cap cannot take the blood layer, so its ring is made of 3D blood: beads of
		// blood laid round the edge of its cut face, glued to the cap (placed from the cap's own space every frame,
		// so they move with the body), swelling in over the first seconds, a little drawn out down the stump
		struct CapRing
		{
			RE::NiPointer<RE::BSTriShape> cap;
			RE::ActorHandle               actor;
			std::vector<V3>               p, n;   // cap space: points round the cut face's edge, and the outward normal there
			std::vector<RE::NiPointer<RE::BSTempEffectParticle>> fx;
			std::vector<float>            size;
			float                         t0 = 0.f;
		};
		std::vector<CapRing> g_capRings;

		// the edge of a plain cap's cut face (the end facing a_dirWorld), in the cap's own space
		bool CapCutEdgeLocal(RE::BSTriShape* cap, const V3& a_dirWorld, std::vector<V3>& outP, std::vector<V3>& outN)
		{
			auto* rd = cap ? cap->GetGeometryRuntimeData().rendererData : nullptr;
			if (!rd || !rd->rawVertexData || !rd->rawIndexData) return false;
			const auto& td = cap->GetTrishapeRuntimeData();
			const std::uint32_t nv = td.vertexCount, nt = td.triangleCount;
			auto vd = rd->vertexDesc;
			const std::uint64_t desc = *reinterpret_cast<const std::uint64_t*>(&vd);
			const std::uint32_t stride = std::uint32_t(desc & 0xF) * 4;
			using VF = RE::BSGraphics::Vertex;
			if (!nv || !nt || !stride || !vd.HasFlag(VF::VF_VERTEX)) return false;
			const auto oTd = vd.GetAttributeOffset(VF::VA_TEXCOORD0);
			const bool full = vd.HasFlag(VF::VF_FULLPREC) || (vd.HasFlag(VF::VF_UV) && oTd >= 16);
			std::vector<V3> pos(nv);
			V3 mid{};
			for (std::uint32_t v = 0; v < nv; ++v) {
				const std::uint8_t* q = rd->rawVertexData + std::size_t(v) * stride;
				if (full) { const float* f = reinterpret_cast<const float*>(q); pos[v] = { f[0], f[1], f[2] }; }
				else { const std::uint16_t* h = reinterpret_cast<const std::uint16_t*>(q); pos[v] = { Half(h[0]), Half(h[1]), Half(h[2]) }; }
				mid = mid + pos[v];
			}
			mid = mid * (1.f / float(nv));
			// the outward direction in the cap's space
			const RE::NiMatrix3& R = cap->world.rotate;
			V3 dir{ R.entry[0][0] * a_dirWorld.x + R.entry[1][0] * a_dirWorld.y + R.entry[2][0] * a_dirWorld.z,
				R.entry[0][1] * a_dirWorld.x + R.entry[1][1] * a_dirWorld.y + R.entry[2][1] * a_dirWorld.z,
				R.entry[0][2] * a_dirWorld.x + R.entry[1][2] * a_dirWorld.y + R.entry[2][2] * a_dirWorld.z };
			if (len(dir) < 1e-4f) return false;
			dir = norm(dir);
			float lo = 1e30f, hi = -1e30f;
			for (auto& q : pos) { lo = std::min(lo, dot(q, dir)); hi = std::max(hi, dot(q, dir)); }
			if (!(hi > lo)) return false;
			// welded edges -> the triangles on each
			std::unordered_map<std::uint64_t, std::uint32_t> weldOf;
			std::vector<std::uint32_t> weld(nv);
			for (std::uint32_t v = 0; v < nv; ++v) {
				const auto qx = std::int64_t(std::lround(pos[v].x * 100.f)) & 0x1FFFFF, qy = std::int64_t(std::lround(pos[v].y * 100.f)) & 0x1FFFFF,
						   qz = std::int64_t(std::lround(pos[v].z * 100.f)) & 0x1FFFFF;
				weld[v] = weldOf.emplace(std::uint64_t(qx) | (std::uint64_t(qy) << 21) | (std::uint64_t(qz) << 42), v).first->second;
			}
			std::vector<std::uint8_t> top(nt, 0);
			std::vector<V3> cen(nt), nrm(nt);
			std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> onEdge;
			for (std::uint32_t t = 0; t < nt; ++t) {
				const std::uint16_t* ix = rd->rawIndexData + t * 3;
				if (ix[0] >= nv || ix[1] >= nv || ix[2] >= nv) return false;
				const V3 &a = pos[ix[0]], &b2 = pos[ix[1]], &c = pos[ix[2]];
				cen[t] = (a + b2 + c) * (1.f / 3.f);
				V3 n = cross(b2 - a, c - a);
				if (len(n) < 1e-6f) continue;
				n = norm(n);
				if (dot(n, cen[t] - mid) < 0.f) n = n * -1.f;   // outward
				nrm[t] = n;
				if (dot(cen[t], dir) > lo + 0.55f * (hi - lo) && dot(n, dir) > 0.3f) top[t] = 1;
				for (int e = 0; e < 3; ++e) {
					const std::uint32_t wa = weld[ix[e]], wb = weld[ix[(e + 1) % 3]];
					if (wa != wb) onEdge[(std::uint64_t(std::min(wa, wb)) << 32) | std::max(wa, wb)].push_back(t);
				}
			}
			// the cut face's edge: its triangles that share an edge with the side of the stump (or end at an open edge)
			std::vector<std::uint32_t> rim;
			std::vector<std::uint8_t> isRim(nt, 0);
			for (auto& [key, ts] : onEdge) {
				bool anyTop = false, anySide = ts.size() < 2;
				for (auto t : ts) { if (top[t]) anyTop = true; else anySide = true; }
				if (anyTop && anySide)
					for (auto t : ts) if (top[t] && !isRim[t]) { isRim[t] = 1; rim.push_back(t); }
			}
			if (rim.empty()) return false;
			// spread round the edge: order by angle about the cut face's middle, then take up to 16 evenly
			V3 c0{};
			for (auto t : rim) c0 = c0 + cen[t];
			c0 = c0 * (1.f / float(rim.size()));
			V3 ax = cross(dir, std::fabs(dir.x) < 0.9f ? V3{ 1, 0, 0 } : V3{ 0, 1, 0 });
			ax = norm(ax);
			const V3 ay = cross(dir, ax);
			std::sort(rim.begin(), rim.end(), [&](std::uint32_t a, std::uint32_t b2) {
				const V3 da = cen[a] - c0, db = cen[b2] - c0;
				return std::atan2(dot(da, ay), dot(da, ax)) < std::atan2(dot(db, ay), dot(db, ax));
			});
			const std::size_t want = std::min<std::size_t>(16, rim.size());
			for (std::size_t i = 0; i < want; ++i) {
				const auto t = rim[(i * rim.size()) / want];
				outP.push_back(cen[t]);
				// the bead leans out over the side: between the face's normal and outward from the middle
				const V3 side = cen[t] - c0 - dir * dot(cen[t] - c0, dir);
				outN.push_back(norm(nrm[t] + (len(side) > 1e-4f ? norm(side) : V3{})));
			}
			return true;
		}

		void UpdateCapRings()
		{
			if (g_capRings.empty()) return;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			auto* cell = pc ? pc->GetParentCell() : nullptr;
			for (auto& r : g_capRings) {
				auto aref = r.actor.get();
				bool live = cell && s.drawDrops && aref && r.cap && r.cap->parent && g_time - r.t0 < 240.f && g_time >= r.t0;
				for (RE::NiAVObject* o = r.cap.get(); live && o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) live = false;
				if (!live) { for (auto& f : r.fx) KillFx(f); r.fx.clear(); r.cap.reset(); continue; }
				r.fx.resize(r.p.size());
				const int ringKind = KindOf(aref.get());
				const float grow = std::clamp((g_time - r.t0) / 2.5f, 0.25f, 1.f);
				const auto& W = r.cap->world;
				for (std::size_t i = 0; i < r.p.size(); ++i) {
					const V3 at0 = P3(W * N3(r.p[i]));
					V3 n = P3(W.rotate * N3(r.n[i]));
					if (len(n) < 1e-4f) continue;
					n = norm(n);
					V3 f = V3{ 0, 0, -1 } - n * -n.z;   // down, along the stump
					f = len(f) < 0.05f ? norm(cross(n, std::fabs(n.x) < 0.9f ? V3{ 1, 0, 0 } : V3{ 0, 1, 0 })) : norm(f);
					const V3 x = norm(cross(f, n));
					const V3 z = cross(x, f);
					const float scale = r.size[i] * grow * s.dropScale;
					const V3 at = at0 + n * (0.2f * scale) + f * (0.5f * scale);
					RE::NiMatrix3 m;
					m.entry[0][0] = x.x; m.entry[0][1] = f.x; m.entry[0][2] = z.x;
					m.entry[1][0] = x.y; m.entry[1][1] = f.y; m.entry[1][2] = z.y;
					m.entry[2][0] = x.z; m.entry[2][1] = f.z; m.entry[2][2] = z.z;
					auto& fx = r.fx[i];
					if (fx && fx->age > fx->lifetime - 1.f) KillFx(fx);
					if (!fx) {
						fx.reset(SpawnFx(cell, 30.f, DropModel(ringKind), m, N3(at), scale));
						if (!fx) continue;
					}
					auto* obj = LiveFxObject(fx.get());
					if (!obj) continue;
					TintDrop(obj, ringKind);
					RE::NiMatrix3 ms = m;
					for (int k = 0; k < 3; ++k) { ms.entry[k][0] *= 1.1f; ms.entry[k][1] *= 1.9f; ms.entry[k][2] *= 0.45f; }   // a flat smear drawn down the stump
					RE::NiTransform w;
					w.rotate = ms;
					w.translate = N3(at);
					w.scale = scale;
					obj->local = obj->parent ? obj->parent->world.Invert() * w : w;
					obj->GetFlags().reset(RE::NiAVObject::Flag::kHidden);
					RE::NiUpdateData ud{};
					obj->Update(ud);
				}
			}
			std::erase_if(g_capRings, [](const CapRing& r) { return !r.cap; });
		}

		// the blood ring at the cap's rim: every triangle of a skin or clothes piece that touches the rim is soaked,
		// and runs leave from round it (down the neck onto the chest, or down the limb)
		int RingAtRim(Body& b, const std::vector<V3>& rim, const V3& capC, float capR, const V3& out, float tol)
		{
			const V3 ctr{ 1.f / 3, 1.f / 3, 1.f / 3 };
			std::vector<std::int32_t> ring;
			for (std::uint32_t k = 0; k < b.mesh.TriCount() && ring.size() < 400; ++k) {
				const V3& p0 = b.mesh.pos[b.mesh.idx[k * 3]];
				const V3& p1 = b.mesh.pos[b.mesh.idx[k * 3 + 1]];
				const V3& p2 = b.mesh.pos[b.mesh.idx[k * 3 + 2]];
				if (len(p0 - capC) > capR + tol + 4.f) continue;
				if (len(cross(p1 - p0, p2 - p0)) < 0.02f) continue;   // collapsed with the lost part
				// (a rim point farther than tol from every point of the triangle's bounding sphere is skipped)
				const V3 tc = (p0 + p1 + p2) * (1.f / 3.f);
				const float tr = std::max({ len(p0 - tc), len(p1 - tc), len(p2 - tc) }) + tol;
				bool near1 = false;
				for (auto& r : rim) {
					const V3 dv = r - tc;
					if (dot(dv, dv) > tr * tr) continue;
					float d2;
					ClosestBary(r, p0, p1, p2, d2);
					if (d2 < tol * tol) { near1 = true; break; }
				}
				if (near1) ring.push_back(std::int32_t(k));
			}
			if (ring.empty()) return 0;
			const std::size_t stride = std::max<std::size_t>(1, ring.size() / 120);
			for (std::size_t i = 0; i < ring.size(); i += stride) {
				const V3 jit{ (b.rng() - 0.5f) * 14.f, (b.rng() - 0.5f) * 14.f, -10.f };
				PaintSplat(b, ring[i], ctr, out * -25.f + jit, 1.6f + b.rng() * 0.8f);
			}
			const std::size_t nw = std::min<std::size_t>(5, ring.size());
			for (std::size_t i = 0; i < nw; ++i) {
				const std::int32_t t = ring[(i * ring.size()) / nw];
				b.wounds.push_back(MakeWound(t, ctr, 2.6f, true, b.rng));
				// long runs: down the neck and onto the chest (they carry on over the clothes and the next piece)
				for (auto& r : b.wounds.back().runs) { r.lifetime *= 1.6f; r.speed *= 1.2f; }
				b.emits.emplace_back(b.wounds.back().runs.size());
				b.woundTime.push_back(b.clock);
			}
			b.wantSheet = true;
			b.idle = 0.f;
			return int(ring.size());
		}

		// a stump's blood, queued piece by piece and done a few milliseconds a frame
		struct StumpCtx
		{
			RE::ActorHandle               actor;
			V3                            at, out;
			float                         reach = 14.f;
			RE::NiPointer<RE::BSTriShape> cap;
			V3                            capC{};
			float                         capR = 0.f;
			bool                          rimRead = false;
			std::vector<V3>               rim;
			int                           rimPainted = 0;
			bool                          neck = false;
		};
		struct StumpJob { int kind; RE::NiPointer<RE::BSTriShape> piece; std::shared_ptr<StumpCtx> ctx; };
		std::vector<StumpJob> g_stumpJobs;

		// stump pieces that could not be read the moment they appeared: tried again every quarter second
		struct StumpRetry { RE::NiPointer<RE::BSTriShape> piece; RE::ActorHandle actor; float next; int left; };
		std::vector<StumpRetry> g_stumpRetries;
		V3 OutOfBody(RE::Actor* a, const V3& at);
		void StepStumpRetries()
		{
			if (g_stumpRetries.empty()) return;
			using Clock = std::chrono::steady_clock;
			const auto t0 = Clock::now();
			int tried = 0;
			std::vector<StumpRetry> keep;
			for (auto& r : g_stumpRetries) {
				if (r.next > g_time) { keep.push_back(r); continue; }
				// (reading a piece takes a few milliseconds: past the budget the rest wait for the next frame)
				if (tried && (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() > s.stumpBudgetMs || FrameLeft() <= 0.0)) { keep.push_back(r); continue; }
				++tried;
				auto aref = r.actor.get();
				auto* t = r.piece.get();
				bool shown = aref && t && t->parent;
				for (RE::NiAVObject* o = t; shown && o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) shown = false;
				if (!shown) continue;
				Body* sb = GetBody(t, true);
				if (sb && Pose(*sb)) {
					const int n = RingOnCap(*sb, OutOfBody(aref.get(), P3(t->worldBound.center)));
					Dbg("stump: stump piece '{}' read on a later try: blood ring on its cut face ({} rim triangles)", t->name.c_str(), n);
					continue;
				}
				if (--r.left > 0) { r.next = g_time + 0.25f; keep.push_back(r); }
				else Dbg("stump: stump piece '{}' could not be read after several tries ({}) - no blood on it", t->name.c_str(), sb ? "its bones are not there" : g_getBodyWhy);
			}
			g_stumpRetries.swap(keep);
			const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
			if (ms > 2.0) spdlog::info("perf: stump retries {:.2f} ms this frame ({} pieces tried, {} waiting)", ms, tried, g_stumpRetries.size());
		}

		// two skinned pieces driven by the same skeleton bones
		bool SameBones(RE::BSTriShape* x, RE::BSTriShape* y)
		{
			auto* sx = x ? x->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			auto* sy = y ? y->GetGeometryRuntimeData().skinInstance.get() : nullptr;
			if (!sx || !sy || !sx->skinData || !sy->skinData || !sx->bones || !sy->bones) return false;
			const auto n = sx->skinData->bones;
			if (n == 0 || n != sy->skinData->bones || sx->rootParent != sy->rootParent) return false;
			for (std::uint32_t i = 0; i < n; ++i)
				if (sx->bones[i] != sy->bones[i]) return false;
			return true;
		}

		void SoakStump(RE::Actor* a, const V3& a_at, const V3& a_out)
		{
			auto* root = a ? a->Get3D(false) : nullptr;
			if (!root) return;
			V3 at = a_at, out = a_out;
			// a neck stump: the body's side of the cut, not the severed head (which can still hang off the same body)
			V3 bodyAt = at, bodyOut = out, headAt{};
			bool neck = false;
			{
				auto* headN = root->GetObjectByName("NPC Head [Head]");
				auto* neckN = root->GetObjectByName("NPC Neck [Neck]");
				auto* sp2 = root->GetObjectByName("NPC Spine2 [Spn2]");
				auto* sp1 = root->GetObjectByName("NPC Spine1 [Spn1]");
				if (sp2 && (headN || neckN)) {
					const V3 c = P3(sp2->world.translate);
					const V3 nk = neckN ? P3(neckN->world.translate) : c;
					headAt = headN ? P3(headN->world.translate) : nk;
					if (len(at - nk) < 25.f || len(at - headAt) < 25.f) {
						neck = true;
						const V3 up = sp1 && len(c - P3(sp1->world.translate)) > 1e-3f ? norm(c - P3(sp1->world.translate)) : V3{ 0, 0, 1 };
						// the neck joint, unless it went off with the head: then just above the chest
						bodyAt = (neckN && len(nk - c) < 30.f) ? nk : c + up * 14.f;
						bodyOut = up;
						Dbg("stump: neck - the body's side of the cut is {:.0f} units from where the stump was seen", len(bodyAt - at));
					}
				}
			}
			// 1) the neck: the body-side cap's cut face gets the ring, and its runs carry down onto the chest
			if (neck) {
				const bool headOff = len(headAt - bodyAt) > 15.f;
				if (auto* cap = FindCap(root, bodyAt, 22.f, headOff ? &headAt : nullptr)) {
					if (cap->GetGeometryRuntimeData().skinInstance) {
						// (a skinned cap is painted with the other stump pieces, below)
					} else {
						// a plain cap: the ring round its cut face is made of 3D blood that rides the cap
						CapRing cr;
						if (CapCutEdgeLocal(cap, bodyOut, cr.p, cr.n)) {
							cr.cap = RE::NiPointer<RE::BSTriShape>(cap);
							cr.actor = a->GetHandle();
							cr.t0 = g_time;
							Rng rr; rr.s = std::uint32_t(reinterpret_cast<std::uintptr_t>(cap)) | 1u;
							for (std::size_t i = 0; i < cr.p.size(); ++i) cr.size.push_back((0.75f + rr() * 0.5f) * std::clamp(cap->worldBound.radius / 8.f, 0.6f, 1.4f));
							Dbg("stump: neck - the body's cap '{}' is plain: a ring of {} blood beads round its cut face", cap->name.c_str(), cr.p.size());
							if (g_capRings.size() >= 8) { for (auto& f : g_capRings.front().fx) KillFx(f); g_capRings.erase(g_capRings.begin()); }
							g_capRings.push_back(std::move(cr));
						} else Dbg("stump: neck - the body's cap '{}' is plain and its cut face could not be read", cap->name.c_str());
					}
				} else Dbg("stump: neck - no cap on the body's side of the cut");
			}
			const bool headAway = neck && len(headAt - bodyAt) > 15.f;
			if (neck) { at = bodyAt; out = bodyOut; }   // everything below works on the body's side
			// The rest is spread over the next frames (a few milliseconds a frame): reading each new piece, laying
			// its blood layer and painting the ring all at once made every dismemberment stutter.
			const auto t0 = std::chrono::steady_clock::now();
			auto ctx = std::make_shared<StumpCtx>();
			ctx->actor = a->GetHandle();
			ctx->at = at;
			ctx->out = out;
			ctx->reach = out.z > 0.6f ? 18.f : 14.f;   // the neck once the head is gone sits a little below the head joint
			ctx->neck = neck;
			int queued = 0, twins = 0;
			const std::size_t base = g_stumpJobs.size();
			// The dismemberment mod adds the same gore pieces again with each cut (under other nodes, in the same
			// place): one copy each gets the blood, preferably the one already bleeding. Every copy took a blood
			// layer of its own (a limb cut late in a fight took eight) and the 48 layers ran out.
			auto queue = [&](int kind, RE::BSTriShape* t) {
				const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
				const V3 c = P3(t->worldBound.center);
				for (std::size_t i = base; i < g_stumpJobs.size(); ++i) {
					auto& j = g_stumpJobs[i];
					auto* o = j.piece.get();
					if (j.kind != kind || !o || o->worldBound.radius - t->worldBound.radius > 1.f || t->worldBound.radius - o->worldBound.radius > 1.f) continue;
					if (std::string_view(o->name.c_str() ? o->name.c_str() : "") != nm || len(P3(o->worldBound.center) - c) > 1.f) continue;
					// a real copy hangs off the same bones; the severed head's own copy of a neck piece sits in the
					// same place at the moment of the cut but rides the head's bones, and must not stand in for
					// the body's (that left the neck skin clean)
					if (!SameBones(o, t)) continue;
					Dbg("stump: '{}' under '{}' is a copy of the one under '{}' - only one gets the blood", std::string(nm),
						t->parent && t->parent->name.c_str() ? t->parent->name.c_str() : "?", o->parent && o->parent->name.c_str() ? o->parent->name.c_str() : "?");
					if (!g_bodies.contains(o) && g_bodies.contains(t)) j.piece = RE::NiPointer<RE::BSTriShape>(t);
					++twins;
					return;
				}
				g_stumpJobs.push_back({ kind, RE::NiPointer<RE::BSTriShape>(t), ctx });
				++queued;
			};
			// 1) the stump itself: the dismemberment mod's own stump pieces (the neck stump, the cap over the cut)
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance) return RE::BSVisit::BSVisitControl::kContinue;
				std::string nm = t->name.c_str() ? t->name.c_str() : "";
				for (auto& ch : nm) ch = char(std::tolower(static_cast<unsigned char>(ch)));
				if (nm.starts_with("realblood")) return RE::BSVisit::BSVisitControl::kContinue;
				if (!IsGorePiece(t) && nm.find("stump") == std::string::npos) return RE::BSVisit::BSVisitControl::kContinue;
				// the severed head's own gore ('Head:Human:Male:Gore') is not the body's stump
				if (nm.find("head") != std::string::npos && nm.find("neck") == std::string::npos) return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				const V3 c = P3(t->worldBound.center);
				const float d = len(c - at);
				if (d > t->worldBound.radius + 16.f) return RE::BSVisit::BSVisitControl::kContinue;
				if (headAway && len(c - headAt) < d) return RE::BSVisit::BSVisitControl::kContinue;   // the severed head's own
				queue(0, t);
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			// 2) the ring where the dismemberment mod's cap meets the skin and clothes
			if (auto* cap = FindCap(root, at, 24.f, headAway ? &headAt : nullptr)) {
				ctx->cap = RE::NiPointer<RE::BSTriShape>(cap);
				ctx->capC = P3(cap->worldBound.center);
				ctx->capR = cap->worldBound.radius;
				RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
					auto* t = g ? g->AsTriShape() : nullptr;
					if (!t || t == cap || !t->GetGeometryRuntimeData().skinInstance || IsGorePiece(t)) return RE::BSVisit::BSVisitControl::kContinue;
					const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
					if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
						return RE::BSVisit::BSVisitControl::kContinue;
					for (RE::NiAVObject* o = t; o; o = o->parent)
						if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
					const int feat = FeatureOf(t);
					if (feat == 6 || feat == 16 || feat < 0) return RE::BSVisit::BSVisitControl::kContinue;
					if (len(P3(t->worldBound.center) - ctx->capC) > t->worldBound.radius + ctx->capR + 4.f) return RE::BSVisit::BSVisitControl::kContinue;
					queue(1, t);
					return RE::BSVisit::BSVisitControl::kContinue;
				});
			}
			// 3) every visible piece at the stump bleeds down (the skin and the clothes over it), unless the ring
			// round the cap already went on (decided when these jobs run, after the ring's)
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				auto* t = g ? g->AsTriShape() : nullptr;
				if (!t || !t->GetGeometryRuntimeData().skinInstance || IsGorePiece(t)) return RE::BSVisit::BSVisitControl::kContinue;
				const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
				if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
					return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = t; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				const int feat = FeatureOf(t);
				if (feat == 6 || feat == 16 || feat < 0) return RE::BSVisit::BSVisitControl::kContinue;
				if (len(P3(t->worldBound.center) - at) > t->worldBound.radius + ctx->reach) return RE::BSVisit::BSVisitControl::kContinue;
				queue(2, t);
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			if (g_stumpJobs.size() > 256) g_stumpJobs.erase(g_stumpJobs.begin(), g_stumpJobs.begin() + std::ptrdiff_t(g_stumpJobs.size() - 256));
			spdlog::info("perf: stump on {} - {} pieces queued ({} copies of the same piece left out) in {:.2f} ms", a->GetName(), queued, twins,
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
		}

		// one queued piece of a stump's blood (see SoakStump)
		void RunStumpJob(StumpJob& j)
		{
			auto& c = *j.ctx;
			auto aref = c.actor.get();
			auto* a = aref ? aref->As<RE::Actor>() : nullptr;
			auto* t = j.piece.get();
			if (!a || !t || !t->parent) return;
			if (j.kind == 0) {
				Body* sb = GetBody(t, true);
				if (!sb || !Pose(*sb)) {
					const char* why = sb ? "its bones are not there" : g_getBodyWhy;
					if (g_stumpRetries.size() < 32) {
						g_stumpRetries.push_back({ j.piece, c.actor, g_time + 0.25f, 6 });
						Dbg("stump: stump piece '{}' could not be read yet ({}) - trying again shortly", t->name.c_str(), why);
					} else Dbg("stump: stump piece '{}' could not be read ({}) - no blood on it", t->name.c_str(), why);
					return;
				}
				const int n = RingOnCap(*sb, c.out);
				Dbg("stump: blood ring on the cut face of stump piece '{}' ({} rim triangles, {} triangles in all)", t->name.c_str(), n, sb->mesh.TriCount());
				return;
			}
			if (j.kind == 1) {
				if (!c.rimRead) {
					c.rimRead = true;
					if (c.cap) {
						c.rim = CapRim(c.cap.get());
						if (c.rim.empty()) c.rim = CapRimStatic(c.cap.get());
						Dbg("stump: cap '{}' ({}), {} points on its edge", c.cap->name.c_str(), c.cap->GetGeometryRuntimeData().skinInstance ? "skinned" : "not skinned", c.rim.size());
					}
				}
				if (c.rim.empty()) return;
				Body* b = GetBody(t, true);
				if (!b || !PoseOnce(*b)) return;
				int n = RingAtRim(*b, c.rim, c.capC, c.capR, c.out, 2.5f);
				if (!n) n = RingAtRim(*b, c.rim, c.capC, c.capR, c.out, 4.f);
				if (n) Dbg("stump: blood ring where the cap '{}' meets '{}' ({} triangles)", c.cap ? c.cap->name.c_str() : "?", t->name.c_str(), n);
				c.rimPainted += n;
				return;
			}
			// kind 2: bleed down from the nearest surface of this piece (skipped once the ring round the cap went on,
			// except at the neck, where that ring sits under the cap)
			if (c.rimPainted && !c.neck) return;
			Body* b = GetBody(t, true);
			if (!b || !PoseOnce(*b)) return;
			Body*        best = nullptr;
			std::int32_t bt = -1;
			V3           bbc{};
			float        bd = (c.reach - 6.f) * (c.reach - 6.f);
			const auto ntri = std::int32_t(b->mesh.idx.size() / 3);
			for (std::int32_t k = 0; k < ntri; ++k) {
				const V3& p0 = b->mesh.pos[b->mesh.idx[k * 3]];
				const V3& p1 = b->mesh.pos[b->mesh.idx[k * 3 + 1]];
				const V3& p2 = b->mesh.pos[b->mesh.idx[k * 3 + 2]];
				if (len(p0 - c.at) > c.reach) continue;
				if (len(cross(p1 - p0, p2 - p0)) < 0.02f) continue;   // collapsed with the limb
				float d2;
				const V3 bc = ClosestBary(c.at, p0, p1, p2, d2);
				if (d2 < bd) { bd = d2; best = b; bt = k; bbc = bc; }
			}
			if (!best) return;
			const int rim = RingStump(*best, c.at, c.out, c.reach, c.neck ? 5 : 0);
			Dbg("stump: blood ring round the cut on '{}' ({} rim triangles)", best->geom->name.c_str(), rim);
			for (int k = 0; k < 6; ++k)
				PaintSplat(*best, bt, bbc, c.out * -60.f + V3{ (best->rng() - 0.5f) * 30.f, (best->rng() - 0.5f) * 30.f, -20.f }, 2.4f);
			best->wounds.push_back(MakeWound(bt, bbc, 2.6f, true, best->rng));
			best->emits.emplace_back(best->wounds.back().runs.size());
			best->woundTime.push_back(best->clock);
			best->wantSheet = true;
			best->idle = 0.f;
			Dbg("stump: bleeds down '{}' ({:.1f} units from the stump, {} runs)", best->geom->name.c_str(), std::sqrt(bd), best->wounds.back().runs.size());
		}

		// a few milliseconds of stump work each frame (always at least one piece)
		void StepStumpJobs()
		{
			if (g_stumpJobs.empty()) return;
			using Clock = std::chrono::steady_clock;
			const auto t0 = Clock::now();
			std::size_t done = 0;
			while (done < g_stumpJobs.size()) {
				RunStumpJob(g_stumpJobs[done]);
				++done;
				if (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() > s.stumpBudgetMs || FrameLeft() <= 0.0) break;
			}
			const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
			g_stumpJobs.erase(g_stumpJobs.begin(), g_stumpJobs.begin() + std::ptrdiff_t(done));
			if (ms > 1.0) spdlog::info("perf: stump work {:.2f} ms this frame ({} pieces, {} left)", ms, done, g_stumpJobs.size());
		}

		// ---- the pool under a stump: what drains out of the body once the stump has come to rest. Its own pool, apart
		// from the small ones that gather where drops fall, spreading for half a minute to what such a cut leaves.
		struct StumpPool
		{
			RE::ActorHandle               actor;
			int                           bone;
			RE::NiPointer<RE::NiAVObject> piece;
			RE::BSFixedString             name;            // the gore piece's: later cuts swap the pieces for new ones
			bool                          body = false;    // under a dead body's wound, not a stump
			WoundSpot                     spot;            // that wound (no bone: the middle of the body)
			int                           kind;
			float                         maxR;            // units (70 is a metre)
			float                         until;           // gives up when the stump never comes to rest
			float                         next = 0.f;
			V3                            lastAt{};
			int                           still = 0;
			int                           drift = 0;       // checks in a row it moved less than 6 units (a corpse that keeps twitching)
			float                         born = 0.f;
			bool                          on = false;      // it has a place on the ground
			V3                            pos{}, n{}, along{};
			float                         t0 = 0.f, drawn = 0.f, squash = 1.f;
			bool                          done = false;
		};
		std::vector<StumpPool> g_stumpPools;

		void AddStumpPool(RE::Actor* a, int bone, RE::NiPointer<RE::NiAVObject> piece, const char* name)
		{
			if (!s.pools || s.stumpPoolSize <= 0.f || g_stumpPools.size() >= 32) return;
			{
				auto& bw = g_bodyWounds[a->GetFormID()];
				bw.stump = true;
				bw.t = g_time;
			}
			float R = 22.f;
			if (HasText(name, "neck") || HasText(name, "head") || HasText(name, "decapitat")) R = 34.f;
			else if (HasText(name, "thigh")) R = 31.f;
			else if (HasText(name, "upperarm")) R = 25.f;
			else if (HasText(name, "calf")) R = 24.f;
			else if (HasText(name, "forearm")) R = 21.f;
			else if (HasText(name, "hand") || HasText(name, "foot")) R = 14.f;
			StumpPool p;
			p.actor = a->GetHandle();
			p.bone = bone;
			if (piece) p.name = piece->name;
			p.piece = std::move(piece);
			p.kind = KindOf(a);
			p.maxR = std::min(R * (0.88f + g_stumpRng() * 0.24f), kStumpPoolMaxR) * s.stumpPoolSize * s.stainScale;
			p.until = g_time + 90.f;
			p.born = g_time;
			g_stumpPools.push_back(std::move(p));
		}

		// skeletons, draugr, ghosts, stone and ice have nothing in them to pool
		bool BleedsOut(RE::Actor* a)
		{
			auto* race = a->GetRace();
			auto* m = race ? race->bloodImpactMaterial : nullptr;
			if (a->IsGhost()) return false;
			if (!m) return true;
			for (auto* t : { "bone", "stone", "ice", "ghost", "wood" }) if (HasText(m->materialName.c_str(), t)) return false;
			return true;
		}

		void ProcessStreams()
		{
			std::erase_if(g_streamAsks, [](const StreamAsk& q) {
				if (g_time - q.t < 0.15f) return false;
				auto* a = RE::TESForm::LookupByID<RE::Actor>(q.actor);
				auto  ah = g_arrowHitAt.find(q.actor);
				const bool arrow = ah != g_arrowHitAt.end() && std::fabs(ah->second - q.t) < 0.3f;
				if (!a || (!arrow && !q.cut) || g_streams.size() >= 4 || !g_bodies.contains(q.geom) || !BleedsOut(a)) return true;
				for (auto& st : g_streams) if (st.actor == a->GetHandle()) return true;   // one at a time
				float chance = arrow ? s.streamArrow : s.streamBlade;
				auto  bw = g_bodyWounds.find(q.actor);
				const char* at = bw != g_bodyWounds.end() ? bw->second.last.node.c_str() : "";
				const bool neck = HasText(at, "neck");
				if (neck) chance *= 3.f;
				else if (HasText(at, "thigh") || HasText(at, "upperarm")) chance *= 1.4f;
				if (BloodFades(a)) chance *= s.arteryPlayer;   // the player and companions don't spray for seconds at every hit
				else if (HasText(at, "hand") || HasText(at, "foot") || HasText(at, "finger") || HasText(at, "toe")) chance *= 0.3f;
				const float roll = g_stumpRng();
				Dbg("artery: {} hit by {} at '{}' - chance {:.0f}%, {}", a->GetName(), arrow ? "an arrow" : "a blade", at, std::min(chance, 1.f) * 100.f,
					roll < chance ? "opened" : "no");
				if (roll >= chance) return true;
				Stream st{ a->GetHandle(), q.geom, q.tri, q.bc, g_time, (neck ? 6.f : 4.f) + g_stumpRng() * 2.5f,
					(neck ? 145.f : 115.f) * (0.85f + g_stumpRng() * 0.3f) * s.streamPower, 1.5f + g_stumpRng() * 0.5f, g_stumpRng(), g_time };
				g_streams.push_back(st);
				return true;
			});
			for (auto& st : g_streams) {
				const float dt = std::min(g_time - st.last, 0.05f);
				st.last = g_time;
				auto a = st.actor.get();
				auto it = g_bodies.find(st.geom);
				if (!a || it == g_bodies.end() || !Pose(*it->second)) { st.life = 0.f; continue; }
				Body& b = *it->second;
				b.idle = 0.f;
				float age = g_time - st.t0;
				// the heart stops: what is left drains in a couple of beats
				if (!st.dead && a->IsDead()) { st.dead = true; st.life = std::min(st.life, age + 2.5f); }
				if (age >= st.life || dt <= 0.f) continue;
				const auto j0 = b.mesh.idx[st.tri * 3], j1 = b.mesh.idx[st.tri * 3 + 1], j2 = b.mesh.idx[st.tri * 3 + 2];
				V3 fn = cross(b.mesh.pos[j1] - b.mesh.pos[j0], b.mesh.pos[j2] - b.mesh.pos[j0]);
				if (len(fn) < 0.02f) { st.life = 0.f; continue; }   // that part has been cut off
				V3 wn = norm(fn);
				if (dot(wn, b.mesh.nrm[j0] + b.mesh.nrm[j1] + b.mesh.nrm[j2]) < 0.f) wn = wn * -1.f;
				const V3 at = b.mesh.Point(st.tri, st.bc) + wn * 0.8f;
				// a beat: a quick push, then a slow fall to a trickle
				const float ph = age * st.beat + st.phase, fr = ph - std::floor(ph);
				const float beat = fr < 0.18f ? fr / 0.18f : std::pow(1.f - (fr - 0.18f) / 0.82f, 1.4f);
				const float left = std::pow(1.f - age / st.life, 0.6f);
				const float speed = st.power * left * (0.4f + 0.6f * beat);
				const float sway = std::sin(age * 2.3f + st.phase * 6.28f) * 0.08f;
				const V3 side = norm(cross(wn, std::fabs(wn.z) < 0.9f ? V3{ 0, 0, 1 } : V3{ 1, 0, 0 }));
				const V3 dir = norm(wn + V3{ 0, 0, 0.35f } + side * sway);
				st.carry += dt * 60.f;
				while (st.carry >= 1.f && g_drops.size() < 200) {
					st.carry -= 1.f;
					const float back = st.carry / 60.f;   // when in this frame it left: evenly spaced whatever the frame rate
					const bool  stray = g_stumpRng() < 0.1f;
					const float j = stray ? 0.28f : 0.035f;
					const V3 v = norm(dir + V3{ g_stumpRng() - 0.5f, g_stumpRng() - 0.5f, g_stumpRng() - 0.5f } * (2.f * j)) *
					             (speed * (stray ? 0.6f + g_stumpRng() * 0.6f : 0.97f + g_stumpRng() * 0.06f));
					Drop d{ at + v * back + V3{ 0, 0, -343.3f * back * back }, v + V3{ 0, 0, -686.6f * back },
						(stray ? 0.22f : 0.3f) + 0.14f * left * beat, 0.f, st.geom };
					d.kind = b.kind;
					d.mute = ++st.n % 6 != 0;
					g_drops.push_back(std::move(d));
				}
				st.carry = std::min(st.carry, 1.f);
			}
			std::erase_if(g_streams, [](const Stream& st) { return g_time - st.t0 >= st.life; });
		}

		void AddBodyPool(RE::Actor* a, const WoundSpot& w, float R)
		{
			if (g_stumpPools.size() >= 32) return;
			StumpPool p;
			p.actor = a->GetHandle();
			p.bone = 0;
			p.body = true;
			p.spot = w;
			p.kind = KindOf(a);
			p.maxR = std::min(R * (0.9f + g_stumpRng() * 0.2f), kStumpPoolMaxR) * s.stumpPoolSize * s.stainScale;
			p.until = g_time + 90.f;
			p.born = g_time;
			g_stumpPools.push_back(std::move(p));
		}

		// everyone who died of wounds: a pool under the torso, and a smaller one under the last wound when that
		// was on a limb (which has not come off: a stump has its own)
		void WatchDead()
		{
			static float next = 0.f;
			if (g_time < next || !s.pools || s.stumpPoolSize <= 0.f) return;
			next = g_time + 0.5f;
			// killed by a weapon or an arrow with no wound noted on them: a record of its own, the pool under the middle
			for (auto it = g_weaponHitAt.begin(); it != g_weaponHitAt.end();) {
				if (g_time - it->second > 60.f || g_time < it->second) { it = g_weaponHitAt.erase(it); continue; }
				if (g_time - it->second < 20.f && !g_bodyWounds.contains(it->first)) {
					auto* a = RE::TESForm::LookupByID<RE::Actor>(it->first);
					if (a && a->IsDead() && a->Get3D(false)) {
						if (g_bodyWounds.size() > 256) g_bodyWounds.clear();
						g_bodyWounds[it->first].t = g_time;
						spdlog::info("body pool: {} died of a blow that left no wound noted here - the pool goes under the middle of the body", a->GetName());
					}
				}
				++it;
			}
			for (auto it = g_bodyWounds.begin(); it != g_bodyWounds.end();) {
				auto& b = it->second;
				auto* a = RE::TESForm::LookupByID<RE::Actor>(it->first);
				const bool dead = a && a->IsDead();
				if (!a || (!dead && g_time - b.t > 120.f)) { it = g_bodyWounds.erase(it); continue; }
				if (!dead) b.pooled = false;
				else if (!b.pooled && a->Get3D(false)) {
					b.pooled = true;
					if (BleedsOut(a)) {
						AddBodyPool(a, b.torso, b.torsoWounds ? 28.f + 3.f * float(std::min(b.torsoWounds, 4)) : 24.f);
						if (b.lastOnLimb && !b.stump) AddBodyPool(a, b.last, 17.f);
					}
				}
				++it;
			}
		}

		bool SpotPoint(RE::NiAVObject* root, const WoundSpot& w, V3& at)
		{
			auto* n = w.node.empty() ? nullptr : root->GetObjectByName(w.node);
			if (n) { at = P3(n->world * RE::NiPoint3{ w.local.x, w.local.y, w.local.z }); return true; }
			n = root->GetObjectByName("NPC Spine1 [Spn1]");
			at = n ? P3(n->world.translate) : P3(root->worldBound.center);
			return true;
		}

		// the ground straight below, past any body lying in between
		bool GroundUnder(V3 from, float down, WorldHitInfo& h)
		{
			const V3 end = from - V3{ 0, 0, down };
			// (a person in armour lying down is many overlapping parts, often with their dropped weapon, shield or the
			// arrows that killed them under or beside them: four steps were too few, and a loose sword was taken for the
			// floor, the pool then finding no ground within reach of it and never showing)
			for (int i = 0; i < 10 && from.z > end.z + 0.5f; ++i) {
				if (!WorldHit(from, end, h)) return false;
				bool past = false;
				if (h.ref) {
					if (h.ref->As<RE::Actor>()) past = true;
					else if (auto* base = h.ref->GetBaseObject()) {
						const auto ft = base->GetFormType();
						past = ft == RE::FormType::Weapon || ft == RE::FormType::Armor || ft == RE::FormType::Ammo || ft == RE::FormType::Projectile ||
						       ft == RE::FormType::Light || ft == RE::FormType::Misc || ft == RE::FormType::Ingredient || ft == RE::FormType::AlchemyItem ||
						       ft == RE::FormType::Book || ft == RE::FormType::KeyMaster || ft == RE::FormType::SoulGem || ft == RE::FormType::Scroll;
					}
				} else if (h.obj) {
					auto* u = h.obj->GetUserData();
					past = u && u->As<RE::Actor>();
				}
				if (!past) return h.n.z > 0.6f;
				from = h.p - V3{ 0, 0, 2.f };
			}
			return false;
		}

		// one size of the pool, on every floor piece it reaches: floors are laid in tiles, and a mark on only the one
		// under its middle would end in a straight line at the tile's edge
		int DrawStumpPool(const StumpPool& p, float R)
		{
			std::vector<WorldHitInfo> on;
			const V3 side = norm(cross(p.n, p.along));
			for (int i = 0; i < 9; ++i) {
				const float a = float(i) * 0.7853982f;
				const V3 q = i == 8 ? p.pos : p.pos + (p.along * std::cos(a) + side * std::sin(a)) * (R * 0.85f);
				WorldHitInfo h;
				if (!GroundUnder(q + V3{ 0, 0, 12.f }, 24.f, h) || std::fabs(dot(h.p - p.pos, p.n)) > 7.f) continue;
				bool have = false;
				for (auto& o : on) have = have || (h.ref ? o.ref == h.ref : !o.ref && o.obj == h.obj);
				if (!have) on.push_back(h);
			}
			int took = 0;
			for (auto& h : on) {
				auto* cell = h.ref ? h.ref->GetParentCell() : nullptr;
				if (!cell)
					if (auto* tes = RE::TES::GetSingleton()) cell = tes->GetCell(RE::NiPoint3{ h.p.x, h.p.y, h.p.z });
				took += PlaceWorld(h.obj, h.ref ? h.ref->GetHandle() : RE::ObjectRefHandle{}, cell, g_poolTS[p.kind] ? g_poolTS[p.kind] : g_poolTS[kRed],
					p.pos, p.n, p.along, R * 2.f * p.squash, R * 2.f);
			}
			return took;
		}

		void ProcessStumpPools()
		{
			bool drew = false;   // one a frame: each is cut out of the floor's mesh
			for (auto& p : g_stumpPools) {
				if (g_time >= p.next) {
					p.next = g_time + 0.25f;
					auto a = p.actor.get();
					V3   at, out;
					auto* root = a ? a->Get3D(false) : nullptr;
					if (root && !p.name.empty() && (!p.piece || !p.piece->parent))
						if (auto* again = root->GetObjectByName(p.name)) p.piece.reset(again);
					// the limb is back (a save was loaded): nothing bleeds here any more
					const bool whole = root && !a->IsDead() && (p.body || (p.name.empty() ? !BoneGone(root->GetObjectByName(kLimbBones[p.bone])) : !p.piece || !p.piece->parent));
					if (!a || whole) { p.done = true; continue; }
					const bool have = root && (p.body ? SpotPoint(root, p.spot, at) : (p.name.empty() || (p.piece && p.piece->parent)) && StumpPoint(a.get(), p.bone, at, out, p.piece.get()));
					if (have) {
						const float mv = len(at - p.lastAt);
						p.still = mv < 2.f ? p.still + 1 : 0;
						p.drift = mv < 6.f ? p.drift + 1 : 0;
						p.lastAt = at;
					}
					// at rest: still for half a second, or (a ragdoll that keeps twitching, as people's often do) hardly
					// moving for two seconds, four seconds after it fell
					const bool settled = p.still >= 2 || (p.drift >= 8 && g_time - p.born > 4.f);
					if (p.on && have && settled && len(V3{ at.x - p.pos.x, at.y - p.pos.y, 0.f }) > p.maxR + 12.f) {
						// the body was moved: a pool already half grown stays as it is (it was starting again under the
						// body each time it slid, and none ever finished); a young one moves with the body
						if (p.drawn >= p.maxR * 0.5f) p.done = true;
						else {
							p.maxR *= std::sqrt(std::max(0.f, 1.f - (p.drawn / p.maxR) * (p.drawn / p.maxR)));
							p.on = false;
							p.drawn = 0.f;
							if (p.maxR < 6.f) p.done = true;
						}
					}
					WorldHitInfo h;
					if (!p.on && !p.done) {
						if (g_time > p.until) {
							p.done = true;
							spdlog::info("{} pool: none under {} - {}", p.body ? "body" : "stump", a->GetName(),
								!have ? "the wound's place was not found" : !settled ? "the body never came to rest" : "no floor found under it");
						} else if (have && settled && (GroundUnder(at + V3{ 0, 0, 8.f }, 48.f, h) || GroundUnder(at + V3{ 0, 0, 30.f }, 75.f, h))) {
							// a little out from the cut, where the blood runs to
							p.on = true;
							p.n = h.n;
							V3 flat = out - h.n * dot(out, h.n);
							p.pos = h.p + (len(flat) > 0.2f ? norm(flat) * std::min(p.maxR * 0.3f, 9.f) : V3{});
							WorldHitInfo h2;
							if (GroundUnder(p.pos + V3{ 0, 0, 12.f }, 24.f, h2)) { p.pos = h2.p; p.n = h2.n; }
							else p.pos = h.p;
							const float ang = g_stumpRng() * 6.2831853f;
							p.along = norm(cross(p.n, V3{ std::cos(ang), std::sin(ang), 0.f }));
							if (len(p.along) < 0.5f) p.along = V3{ 1, 0, 0 };
							p.squash = 0.82f + g_stumpRng() * 0.18f;
							p.t0 = g_time;
							spdlog::info("{} pool: starts under {}, kind {}, will spread to {:.0f} units across", p.body ? "body" : "stump", a->GetName(), p.kind, p.maxR * 2.f);
						}
					}
				}
				if (!p.on || p.done || drew) continue;
				// a third of its size at once, then spreading, full in about 9 s (it took half a minute, and a pool
				// should show as soon as the body is down)
				const float R = p.maxR * (0.35f + 0.65f * (1.f - std::exp(-(g_time - p.t0) / s.poolSpread)));
				const bool  last = R > p.maxR * 0.97f;
				if (R < p.drawn * 1.2f && !last) continue;
				if (FrameLeft() < 0.5 && g_time - p.t0 < 60.f && R < p.drawn * 1.5f) continue;
				drew = true;
				const int took = DrawStumpPool(p, R);
				if (p.drawn <= 0.f)
					spdlog::info("{} pool: first mark down, {:.0f} units across, on {} floor pieces{}", p.body ? "body" : "stump", R * 2.f, took,
						took ? "" : " - the game refused it");
				p.drawn = R;
				if (last) {
					p.done = true;
					spdlog::info("{} pool: full, {:.0f} units across, on {} pieces", p.body ? "body" : "stump", R * 2.f, took);
				}
			}
			std::erase_if(g_stumpPools, [](const StumpPool& p) { return p.done; });
		}

		void OnBoneStump(RE::Actor* a, int bone)
		{
			V3 at, out;
			if (!StumpPoint(a, bone, at, out)) return;
			if (StumpTaken(a, at)) { Dbg("stump: {} lost '{}' - the same stump as a moment ago", a->GetName(), kLimbBones[bone]); return; }
			Dbg("stump: {} lost '{}' (bone shrunk by a dismemberment mod), stump {:.0f} up from the feet, spurting", a->GetName(),
				kLimbBones[bone], at.z - P3(a->GetPosition()).z);
			SpawnDrops(at, out, out, 18, nullptr, g_stumpRng, KindOf(a));   // the dismemberment mod draws the first spray itself
			SoakStump(a, at, out);
			if (g_stumpBleeds.size() < 32)
				g_stumpBleeds.push_back({ a->GetHandle(), bone, 10, g_time + 0.3f, 0.32f, nullptr });
			AddStumpPool(a, bone, nullptr, kLimbBones[bone]);
		}

		// Next-Gen Decapitations and Dismembering Framework put a separate gore cap on the body where the part
		// came off (the neck cap, a limb cap). A gore piece that shows up on an actor after a hit is a stump.
		struct GoreWatch { std::unordered_set<const void*> vis; float seen = 0.f; };
		std::unordered_map<std::uint32_t, GoreWatch> g_goreWatch;   // by actor FormID
		bool HasGore(const char* a_s)
		{
			if (!a_s) return false;
			std::string l(a_s);
			for (auto& ch : l) ch = char(std::tolower(static_cast<unsigned char>(ch)));
			return l.find("gore") != std::string::npos || l.find("decapitat") != std::string::npos;
		}
		bool IsGorePiece(RE::BSGeometry* g)
		{
			if (HasGore(g->name.c_str())) return true;
			auto* lsp = netimmerse_cast<RE::BSLightingShaderProperty*>(g->GetGeometryRuntimeData().properties[RE::BSGeometry::States::kEffect].get());
			auto* mat = lsp ? static_cast<RE::BSLightingShaderMaterialBase*>(lsp->material) : nullptr;
			return mat && mat->textureSet && HasGore(mat->textureSet->GetTexturePath(RE::BSTextureSet::Texture::kDiffuse));
		}
		void WatchGore(RE::Actor* a, RE::NiAVObject* root)
		{
			std::vector<RE::NiPointer<RE::NiAVObject>> now;
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				if (!g || !IsGorePiece(g)) return RE::BSVisit::BSVisitControl::kContinue;
				for (RE::NiAVObject* o = g; o; o = o->parent)
					if (o->GetFlags().any(RE::NiAVObject::Flag::kHidden) || o->GetAppCulled()) return RE::BSVisit::BSVisitControl::kContinue;
				now.emplace_back(g);
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			auto [it, fresh] = g_goreWatch.try_emplace(a->GetFormID());
			it->second.seen = g_time;
			std::unordered_set<const void*> vis;
			for (auto& g : now) vis.insert(g.get());
			if (!fresh) {
				auto lh = g_lastHitAt.find(a->GetFormID());
				const bool violent = (lh != g_lastHitAt.end() && g_time - lh->second < 4.f) || a->IsDead() || a->IsInKillMove();
				for (auto& g : now) {
					if (it->second.vis.contains(g.get())) continue;
					if (!violent) { Dbg("stump: gore piece '{}' showed on {} without a hit - not a dismemberment", g->name.c_str(), a->GetName()); continue; }
					V3 at, out;
					if (!StumpPoint(a, 0, at, out, g.get())) continue;
					if (StumpTaken(a, at)) { Dbg("stump: gore piece '{}' on {} - the same stump as a moment ago", g->name.c_str(), a->GetName()); continue; }
					Dbg("stump: {} got gore piece '{}' (a part came off), stump {:.0f} up from the feet, spurting", a->GetName(), g->name.c_str(),
						at.z - P3(a->GetPosition()).z);
					SpawnDrops(at, out, out, 18, nullptr, g_stumpRng, KindOf(a));
					SoakStump(a, at, out);
					if (g_stumpBleeds.size() < 32)
						g_stumpBleeds.push_back({ a->GetHandle(), 0, 10, g_time + 0.3f, 0.32f, g });
					AddStumpPool(a, 0, g, g->name.c_str());
				}
			}
			it->second.vis.swap(vis);
		}

		void WatchBones(RE::Actor* a, RE::NiAVObject* root)
		{
			RE::NiAVObject* nodes[kNumLimbBones];
			std::uint32_t   mask = 0;
			for (int i = 0; i < kNumLimbBones; ++i) {
				nodes[i] = root->GetObjectByName(kLimbBones[i]);
				if (BoneGone(nodes[i])) mask |= 1u << i;
			}
			auto [it, fresh] = g_boneWatch.try_emplace(a->GetFormID());
			it->second.seen = g_time;
			const std::uint32_t newly = fresh ? 0u : mask & ~it->second.gone;
			it->second.gone = mask;
			if (!newly) return;
			auto lh = g_lastHitAt.find(a->GetFormID());
			const bool violent = (lh != g_lastHitAt.end() && g_time - lh->second < 4.f) || a->IsDead() || a->IsInKillMove();
			for (int i = 0; i < kNumLimbBones; ++i) {
				if (!(newly >> i & 1)) continue;
				if (nodes[i]->parent && BoneGone(nodes[i]->parent)) continue;   // went with the limb above it
				if (violent) OnBoneStump(a, i);
				else Dbg("stump: '{}' on {} shrank without a hit - not a dismemberment", kLimbBones[i], a->GetName());
			}
		}

		// stumps keep pulsing, weaker each time, from wherever the joint is now (the body may be ragdolling)
		void ProcessStumpBleeds()
		{
			std::vector<StumpBleed> keep;
			for (auto& p : g_stumpBleeds) {
				if (p.next > g_time) { keep.push_back(p); continue; }
				auto a = p.actor.get();
				V3 at, out;
				if (!a || !StumpPoint(a.get(), p.bone, at, out, p.piece.get())) continue;
				const float k = float(p.left) / 10.f;
				SpawnDrops(at, out, out, 3 + int(k * 8.f + g_stumpRng() * 4.f), nullptr, g_stumpRng, KindOf(a.get()));
				if (--p.left > 0) { p.next = g_time + p.gap * (0.8f + g_stumpRng() * 0.4f); p.gap *= 1.2f; keep.push_back(p); }
			}
			g_stumpBleeds.swap(keep);
		}

		void WatchDismember()
		{
			if (!s.dismemberSpurts || g_time < g_partNext) return;
			g_partNext = g_time + 0.1f;
			std::vector<RE::Actor*> actors;
			auto* pc = RE::PlayerCharacter::GetSingleton();
			if (pc) actors.push_back(pc);
			const V3 pp = pc ? P3(pc->GetPosition()) : V3{};
			if (auto* pl = RE::ProcessLists::GetSingleton())
				for (auto& h : pl->highActorHandles)
					if (auto a = h.get(); a && a->Get3D(false) && len(P3(a->GetPosition()) - pp) < 2500.f) actors.push_back(a.get());
			// Only someone just hit or in a kill move can lose a part (see "violent" below), so everyone else is looked at
			// once a second, just to keep what they look like now: walking every piece and limb bone of every person
			// nearby ten times a second cost about 0.7 ms a frame in town, with nobody bleeding.
			static std::unordered_map<std::uint32_t, float> nextLook;
			if (nextLook.size() > 512) nextLook.clear();
			for (auto* a : actors) {
				auto* root = a->Get3D(false);
				if (!root) continue;
				{
					auto lh = g_lastHitAt.find(a->GetFormID());
					const bool hot = (lh != g_lastHitAt.end() && g_time - lh->second < 6.f) || a->IsInKillMove();
					float& nx = nextLook[a->GetFormID()];
					if (!hot && g_time < nx) continue;
					nx = g_time + 1.f;
				}
				RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
					auto* t = g ? g->AsTriShape() : nullptr;
					auto* sk = t ? netimmerse_cast<RE::BSDismemberSkinInstance*>(t->GetGeometryRuntimeData().skinInstance.get()) : nullptr;
					if (!sk) return RE::BSVisit::BSVisitControl::kContinue;
					const std::string_view nm = t->name.c_str() ? t->name.c_str() : "";
					if (nm == "RealBlood Sheet" || nm == "RealBlood Wound" || nm.find("[Ovl") != std::string_view::npos || nm.find("[SOvl") != std::string_view::npos)
						return RE::BSVisit::BSVisitControl::kContinue;
					auto& rd = sk->GetRuntimeData();
					if (!rd.partitions || rd.numPartitions <= 0) return RE::BSVisit::BSVisitControl::kContinue;
					std::uint64_t mask = 0;
					const int np = std::min<int>(rd.numPartitions, 64);
					for (int i = 0; i < np; ++i)
						if (rd.partitions[i].editorVisible) mask |= 1ull << i;
					auto [it, fresh] = g_partWatch.try_emplace(t);
					it->second.seen = g_time;
					if (fresh) { it->second.vis = mask; it->second.keep.reset(t); return RE::BSVisit::BSVisitControl::kContinue; }
					if (mask != it->second.vis) {
						const std::uint64_t shown = mask & ~it->second.vis, hidden = it->second.vis & ~mask;
						std::string st;
						for (int i = 0; i < np; ++i)
							if ((shown | hidden) >> i & 1) st += fmt::format(" {}{}", (shown >> i & 1) ? "+" : "-", rd.partitions[i].slot);
						Dbg("parts: '{}' on {} switched{}", t->name.c_str(), a->GetName(), st);
						// only real cutting: just hit, dying/dead, or in a kill move (not equipping, loading, RaceMenu)
						auto lh = g_lastHitAt.find(a->GetFormID());
						const bool violent = (lh != g_lastHitAt.end() && g_time - lh->second < 4.f) || a->IsDead() || a->IsInKillMove();
						for (int i = 0; i < np; ++i)
							if ((shown >> i & 1) && GoreSlot(rd.partitions[i].slot)) {
								if (violent) OnStump(a, t, i, rd.partitions[i].slot);
								else Dbg("parts: slot {} on {} switched on without a hit - not a dismemberment", rd.partitions[i].slot, a->GetName());
							}
						it->second.vis = mask;
					}
					return RE::BSVisit::BSVisitControl::kContinue;
				});
				WatchBones(a, root);
				WatchGore(a, root);
			}
			for (auto it = g_partWatch.begin(); it != g_partWatch.end();)
				it = g_time - it->second.seen > 5.f ? g_partWatch.erase(it) : std::next(it);
			for (auto it = g_boneWatch.begin(); it != g_boneWatch.end();)
				it = g_time - it->second.seen > 5.f ? g_boneWatch.erase(it) : std::next(it);
			for (auto it = g_goreWatch.begin(); it != g_goreWatch.end();)
				it = g_time - it->second.seen > 5.f ? g_goreWatch.erase(it) : std::next(it);
		}

		struct HitSink : RE::BSTEventSink<RE::TESHitEvent>
		{
			RE::BSEventNotifyControl ProcessEvent(const RE::TESHitEvent* e, RE::BSTEventSource<RE::TESHitEvent>*) override
			{
				HookTimer ht;
				if (!e || !e->target || !e->target->As<RE::Actor>() || !s.enable)
					return RE::BSEventNotifyControl::kContinue;
				if (e->flags.any(RE::TESHitEvent::Flag::kHitBlocked))
					return RE::BSEventNotifyControl::kContinue;
				auto* w = RE::TESForm::LookupByID<RE::TESObjectWEAP>(e->source);
				auto* srcForm = RE::TESForm::LookupByID(e->source);
				const bool ammo = srcForm && srcForm->Is(RE::FormType::Ammo);
				{
					static int hitLog = 20;
					if (hitLog > 0) {
						--hitLog;
						Dbg("hit: {} by {} - source {:08X} (type {}), projectile {:08X}{}", e->target->GetName(), e->cause ? e->cause->GetName() : "?",
							e->source, srcForm ? int(srcForm->GetFormType()) : -1, e->projectile, w ? (w->IsBow() || w->IsCrossbow() ? " bow" : " weapon") : "");
					}
				}
				const bool ranged = ammo || (w && (w->IsBow() || w->IsCrossbow())) || (e->projectile != 0 && !w);
				std::scoped_lock l(g_lock);
				g_lastHitAt[e->target->GetFormID()] = g_time;
				if (g_lastHitAt.size() > 512) g_lastHitAt.clear();
				if (ranged && (w || ammo)) {
					if (g_arrowHitAt.size() > 512) g_arrowHitAt.clear();
					g_arrowHitAt[e->target->GetFormID()] = g_time;
				}
				if (ranged) {
					if (w == nullptr && !ammo) return RE::BSEventNotifyControl::kContinue;   // spells
					NoteWeaponHit(e->target->GetFormID());
					LateHit lh{ e->target->GetHandle(), e->cause ? e->cause->GetHandle() : RE::ObjectRefHandle{}, g_time + 0.05f, false, false };
					lh.ranged = true;
					lh.t0 = g_time;
					// (one arrow can send two hit events: one wound)
					for (auto& o : g_lateHits)
						if (o.ranged && o.target == lh.target && std::fabs(o.t0 - g_time) < 0.1f) return RE::BSEventNotifyControl::kContinue;
					Dbg("arrow: hit on {} (projectile {:08X})", e->target->GetName(), e->projectile);
					// (no search for the arrow object here: the game's reference-range search crashed when called from
					// inside the hit event, and the event's projectile id is 0 anyway - the wound is aimed from the shooter)
					g_lateHits.push_back(lh);
					return RE::BSEventNotifyControl::kContinue;
				}
				if (!w || !w->IsMelee())
					return RE::BSEventNotifyControl::kContinue;
				if (w->GetWeaponType() == RE::WEAPON_TYPE::kHandToHandMelee) {
					if (s.ownHits && s.punchToFace && g_fistHits.size() < 32)
						g_fistHits.push_back({ e->target->GetHandle(), e->flags.any(RE::TESHitEvent::Flag::kPowerAttack) });
					return RE::BSEventNotifyControl::kContinue;
				}
				NoteWeaponHit(e->target->GetFormID());
				LateHit lh{ e->target->GetHandle(), e->cause ? e->cause->GetHandle() : RE::ObjectRefHandle{}, g_time + 0.06f,
					e->flags.any(RE::TESHitEvent::Flag::kPowerAttack), IsBladeWeapon(w) };
				lh.t0 = g_time;
				g_lateHits.push_back(lh);
				return RE::BSEventNotifyControl::kContinue;
			}
		};

	}

	void Install(const std::unordered_set<const RE::BGSTextureSet*>* a_ours)
	{
		LoadSettings();
		g_keepClean = !s.playerBlood;
		{
			std::error_code ec;
			g_haveRottenDrop = std::filesystem::exists("Data/meshes/RealBlood/drop3.nif", ec);
			spdlog::info("blood: draugr bleed {}{}", s.rottenBlood && s.monsterBlood ? "rotten blood" : "red (bRottenBlood=0)",
				s.rottenBlood && !g_haveRottenDrop ? " (drop3.nif not found: their drops use the oil drop's model)" : "");
		}
		LoadBruiseArt();   // (read here, at load: in the first frame of play it was a 10 ms hitch)
		Gore::Configure(s.voxelGore, s.voxelCm, s.voxelBodies);
		if (s.dumpGore)
			if (auto dir = SKSE::log::log_directory()) Gore::SetDumpDir(dir->string());
		g_ours = a_ours;
		if (!REL::Module::IsAE()) {
			spdlog::warn("runs: only Skyrim 1.6 (AE) addresses are known - body runs disabled");
			return;
		}
		REL::Relocation<std::uintptr_t> site{ REL::ID(15252), 0x148 };
		const auto* code = reinterpret_cast<const std::uint8_t*>(site.address());
		std::int32_t rel;
		std::memcpy(&rel, code + 1, 4);
		const auto target = site.address() + 5 + rel;
		const auto expect = REL::ID(15206).address();
		if (code[0] != 0xE8 || target != expect) {
			spdlog::error("runs: decal call site not as expected ({:02X}, {:X} vs {:X}) - body runs disabled", code[0], target, expect);
			return;
		}
		SKSE::AllocTrampoline(128);
		g_addDecal = SKSE::GetTrampoline().write_call<5>(site.address(), AddDecalHook::thunk);
		REL::Relocation<std::uintptr_t> site2{ REL::ID(15252), 0x18C };
		const auto* c2 = reinterpret_cast<const std::uint8_t*>(site2.address());
		std::memcpy(&rel, c2 + 1, 4);
		if (c2[0] == 0xE8 && site2.address() + 5 + rel == REL::ID(15205).address()) {
			g_addSimple = SKSE::GetTrampoline().write_call<5>(site2.address(), AddSimpleHook::thunk);
			spdlog::info("world: hooked AddSimpleDecal (splat shapes, wall runs, pools)");
		} else
			spdlog::error("world: simple decal call site not as expected - world blood off");
		// more room for skin decals per actor (vanilla 25)
		REL::Relocation<std::uint32_t*> perActor{ REL::ID(359370) };
		// (only without the red layer: skin decals are drawn as extra copies of the piece, and a cut-up body
		// carrying 150 of them made the game slow down whenever it was in view)
		const std::uint32_t was = *perActor;
		if (!s.redSheet) *perActor = std::max(*perActor, s.maxSkinDecalsPerActor);
		spdlog::info("runs: hooked AddGeometryDecal; uMaxSkinDecalPerActor {} -> {}", was, *perActor);
	}

	void InstallHitSources()
	{
		static bool impactHooked = false;
		if (!impactHooked) {
			impactHooked = true;
			REL::Relocation<std::uintptr_t> vt{ RE::VTABLE_ArrowProjectile[0] };
			ArrowImpactHook::func = vt.write_vfunc(0xBD, ArrowImpactHook::thunk);
			spdlog::info("arrows: hooked the arrow impact (point and flight of every arrow that hits someone)");
		}
		WoundShader::SetParams(s.woundUnits, s.woundDepth);
		if (s.drawCuts && REL::Module::IsAE()) CutDraw::Install();
		if (!WoundShader::Active())
			if (auto* rd = RE::BSGraphics::Renderer::GetRendererData(); rd && rd->forwarder && rd->context)
				WoundShader::LateHook(rd->forwarder, rd->context);
		InstallCleanKey();
		static HitSink sink;
		if (auto* src = RE::ScriptEventSourceHolder::GetSingleton()) {
			src->AddEventSink<RE::TESHitEvent>(&sink);
			spdlog::info("hits: weapon hits without a wound get one where the attacker was swinging");
		}
		if (auto* dh = RE::TESDataHandler::GetSingleton()) {
			(void)dh;   // no spray models: Real Blood's sprays are its drops (drop.nif has Dismembering Framework's dark blood look)
		}
		spdlog::info("spurts: '{}', drops: '{}'", g_spurtModel, g_dropModel);
		auto* api = reinterpret_cast<PRECISION_API::IVPrecision4*>(PRECISION_API::RequestPluginAPI(PRECISION_API::InterfaceVersion::V4));
		if (!api) { spdlog::info("hits: Precision not found - no blade contact points"); return; }
		const auto res = api->AddPostHitCallback(SKSE::GetPluginHandle(), [](const PRECISION_API::PrecisionHitData& h, const RE::HitData& hd) {
			HookTimer ht;
			if (!h.target || !h.target->As<RE::Actor>()) return;
			if (hd.weapon && (!hd.weapon->IsMelee() || hd.weapon->GetWeaponType() == RE::WEAPON_TYPE::kHandToHandMelee)) return;
			std::scoped_lock l(g_bladeLock);
			if (g_bladeHits.size() < 64)
				g_bladeHits.push_back({ h.target->GetHandle(), P3(h.hitPos), P3(h.hitPointVelocity),
					hd.flags.any(RE::HitData::Flag::kPowerAttack), IsBladeWeapon(hd.weapon) });
		});
		g_precision = res == PRECISION_API::APIResult::OK || res == PRECISION_API::APIResult::AlreadyRegistered;
		spdlog::info("hits: Precision blade contacts {}", g_precision ? "on - wounds where the blade touched" : "could not register");
	}

	std::uint32_t TakenWounds(std::uint32_t a_actor, RealBloodAPI::Scar* a_out, std::uint32_t a_max)
	{
		std::scoped_lock l(g_lock);
		auto it = g_taken.find(a_actor);
		if (it == g_taken.end() || !a_out) return 0;
		std::uint32_t n = 0;
		for (auto w = it->second.rbegin(); w != it->second.rend() && n < a_max; ++w)
			if (g_time - w->t <= 600.f) a_out[n++] = w->scar;
		return n;
	}
	void SetScars(std::uint32_t a_actor, const RealBloodAPI::Scar* a_scars, std::uint32_t a_count)
	{
		std::scoped_lock l(g_lock);
		if (!a_scars || a_count == 0) { g_scars.erase(a_actor); return; }
		std::vector<RealBloodAPI::Scar> v(a_scars, a_scars + std::min<std::uint32_t>(a_count, 32));
		for (auto& sc : v) {
			sc.bone[sizeof(sc.bone) - 1] = 0;
			for (float* f : { &sc.pos[0], &sc.pos[1], &sc.pos[2], &sc.axis[0], &sc.axis[1], &sc.axis[2], &sc.length, &sc.width })
				if (!std::isfinite(*f)) *f = 0.f;
		}
		auto& set = g_scars[a_actor];
		set.scars = std::move(v);
		set.next = 0.f;
		Dbg("scars: actor {:08X} carries {}", a_actor, set.scars.size());
	}
	void InstallScars()
	{
		auto* ser = SKSE::GetSerializationInterface();
		if (!ser) { spdlog::warn("scars: no SKSE co-save - lasting scars are not kept"); return; }
		ser->SetUniqueID('RBLD');
		ser->SetSaveCallback(SaveLasting);
		ser->SetLoadCallback(LoadLasting);
		ser->SetRevertCallback(RevertLasting);
		spdlog::info("scars: lasting scars of the player and companions kept in the SKSE co-save");
	}
	void ClearScars()
	{
		std::scoped_lock l(g_lock);
		g_scars.clear();
		g_taken.clear();
	}

	void SetRunTextureSet(const RE::BGSTextureSet* a_ts) { g_runTS = a_ts; }
	void AddBruiseTextureSet(const RE::BGSTextureSet* a_ts) { g_bruise.insert(a_ts); }
	void SetWorldTextureSets(int a_kind, const RE::BGSTextureSet* const (&a_stains)[3], const RE::BGSTextureSet* a_pool, const RE::BGSTextureSet* a_wall)
	{
		if (a_kind < 0 || a_kind >= kKinds) return;
		for (int i = 0; i < 3; ++i) g_splatTS[a_kind][i] = a_stains[i];
		g_poolTS[a_kind] = a_pool;
		g_wallTS[a_kind] = a_wall;
	}
	void SetCutTextureSet(const RE::BGSTextureSet* a_ts) { g_cutTS = a_ts; }

	// at data load: is the rest of Real Blood installed? Without it blood layers stay off (never purple bodies)
	bool CheckData(bool a_espLoaded)
	{
		const bool tex = PlaceholderThere("textures\\RealBlood\\Masks\\m00.dds") && PlaceholderThere("textures\\RealBlood\\Masks\\m47.dds");
		g_dataMissing = !a_espLoaded || !tex;
		if (g_dataMissing)
			spdlog::warn("Real Blood's {} {} not installed: blood layers are off. Install the full Real Blood download, then any update over it",
				!a_espLoaded && !tex ? "plugin (Real Blood.esp) and textures" : !a_espLoaded ? "plugin (Real Blood.esp)" : "textures", !a_espLoaded && !tex ? "are" : "is");
		return !g_dataMissing;
	}


	namespace
	{
		// The renderer draws the world shifted by a "position adjust" (near the eye). The wound shader works in
		// that shifted space, so it needs the eye there: camera world position minus the adjust of the
		// renderer's camera-state entry for the main camera (1.6: State + 0xA8 array, 0x290 per entry,
		// referenceCamera at +0, posAdjust at +0x260).
		void UpdateEye()
		{
			auto* cam = RE::Main::WorldRootCamera();
			if (!cam) return;
			const auto cw = cam->world.translate;
			RE::NiPoint3 adj{};
			bool found = false;
			static std::uint32_t logged = 0;
			if (REL::Module::IsAE()) {
				const auto st = REL::Relocation<std::uintptr_t>{ RELOCATION_ID(524998, 411479) }.address();
				const auto data = *reinterpret_cast<std::uintptr_t*>(st + 0xA8);
				const auto size = *reinterpret_cast<std::uint32_t*>(st + 0xA8 + 0x10);
				if (data && size > 0 && size < 64)
					for (std::uint32_t i = 0; i < size; ++i) {
						const auto e = data + std::uintptr_t(i) * 0x290;
						if (*reinterpret_cast<RE::NiCamera**>(e) == cam) {
							adj = *reinterpret_cast<RE::NiPoint3*>(e + 0x260);
							found = true;
							break;
						}
					}
				if (logged < 3 && (g_frame % 600) == 5) {
					++logged;
					Dbg("eye: camera ({:.0f} {:.0f} {:.0f}), renderer offset {} ({:.0f} {:.0f} {:.0f}), {} camera entries", cw.x, cw.y, cw.z,
						found ? "found" : "NOT found", adj.x, adj.y, adj.z, size);
				}
			}
			if (found) WoundShader::SetEye(cw.x - adj.x, cw.y - adj.y, cw.z - adj.z);
			else WoundShader::SetEye(0.f, 0.f, 0.f);
		}
	}

	namespace
	{
		// ---- frame profiler: how long each frame took, and how much of it was Real Blood (and which part).
		// A frame over 40 ms (or Real Blood over 6 ms) is logged with the breakdown; every 30 s a summary.
		struct Prof
		{
			using Clock = std::chrono::steady_clock;
			const char*       name[24]{};
			double            ms[24]{};
			int               n = 0;
			Clock::time_point t, start, lastFrame;
			bool              haveLast = false;
			double            sumRB = 0, maxRB = 0, maxFrame = 0, sumFrame = 0;
			int               frames = 0, slow = 0, logged = 0;
			float             since = 0.f;
			void Begin() { n = 0; start = t = Clock::now(); }
			void Mark(const char* nm)
			{
				const auto now = Clock::now();
				const double d = std::chrono::duration<double, std::milli>(now - t).count();
				int i = 0;
				while (i < n && name[i] != nm) ++i;   // the same section again (once per body): added up
				if (i < n) ms[i] += d;
				else if (n < 24) { name[n] = nm; ms[n] = d; ++n; }
				t = now;
			}
			// A frame's length is only known at the next update's start, and it held the update before: so a slow frame is
			// printed with that previous update's Real Blood time and breakdown, plus the game's calls into Real Blood
			// (hooks) in between.
			double      prevRB = 0;
			std::string prevBr;
			std::size_t prevBodies = 0;
			int         skipped = 0;
			void Finish(float dt)
			{
				const auto now = Clock::now();
				const double rb = std::chrono::duration<double, std::milli>(now - start).count();
				const double frame = haveLast ? std::chrono::duration<double, std::milli>(start - lastFrame).count() : 0.0;
				const double hooks = double(g_hookUs.exchange(0)) / 1000.0;
				lastFrame = start;
				const bool had = haveLast;
				haveLast = true;
				++frames; sumRB += rb; maxRB = std::max(maxRB, rb); sumFrame += frame; maxFrame = std::max(maxFrame, frame);
				if (frame > 40.0) ++slow;
				// the frame just measured ran the previous update (prevRB) and the hooks since
				const double held = prevRB + hooks;
				if (had && (frame > 20.0 || held > 6.0)) {
					if (frame > 40.0 || logged < 60) {   // (frames over 40 ms always; the rest at most 60 lines each 30 s)
						++logged;
						spdlog::info("perf: frame {:.0f} ms, Real Blood {:.1f} ms ({} bodies):{}{}", frame, held, prevBodies, prevBr,
							hooks >= 0.5 ? fmt::format(" hooks {:.1f}", hooks) : "");
					} else
						++skipped;
				}
				prevRB = rb;
				prevBodies = g_bodies.size();
				prevBr.clear();
				for (int i = 0; i < n; ++i) if (ms[i] >= 0.5) prevBr += fmt::format(" {} {:.1f}", name[i], ms[i]);
				since += dt;
				if (since >= 30.f && frames) {
					spdlog::info("perf: last {:.0f} s: {} frames, average {:.1f} ms (worst {:.0f}), {} over 40 ms; Real Blood average {:.2f} ms, worst {:.1f} ms{}",
						since, frames, sumFrame / frames, maxFrame, slow, sumRB / frames, maxRB,
						skipped ? fmt::format("; {} slow-frame lines left out", skipped) : "");
					std::size_t layers = 0, wounds = 0, queued = 0;
					for (auto& [k, bp] : g_bodies) {
						if (bp->sheet) { ++layers; if (bp->sheet->wover) ++wounds; }
						queued += bp->pendingSplats.size();
					}
					for (auto& [k, f] : g_frozen) if (f.sheet) { ++layers; if (f.sheet->wover) ++wounds; }
					spdlog::info("perf: drawn now: {} blood layers ({} kept from quiet pieces), {} wound layers, {} drops, {} bodies simulated, {} splats waiting",
						layers, g_frozen.size(), wounds, g_drops.size(), g_bodies.size(), queued);
					since = 0.f; frames = slow = 0; sumRB = maxRB = maxFrame = sumFrame = 0;
					logged = skipped = 0;
				}
			}
		} g_prof;
		void ProfMark(const char* a_section) { g_prof.Mark(a_section); }
	}

	void Update(float a_dt)
	{
		UpdateEye();
		if (!s.enable || a_dt <= 0.f)
			return;
		a_dt = std::min(a_dt, 0.25f);
		std::scoped_lock l(g_lock);
		g_frameT0 = std::chrono::steady_clock::now();
		g_pieces.clear();
		g_prof.Begin();
		struct ProfEnd { float dt; ~ProfEnd() { g_prof.Mark("bodies"); g_prof.Finish(dt); } } profEnd{ a_dt };
		if (g_addSimple.address())
			UpdateWorld(a_dt);
		g_prof.Mark("world");
		StepReadAhead();
		g_prof.Mark("read ahead");
		FillStock();
		g_prof.Mark("layers ahead");
		for (auto& fh : g_faceHits) {
			Body* b = fh.head && fh.head->parent ? GetBody(fh.head.get()) : nullptr;
			if (!b || !Pose(*b)) { Dbg("face: head not usable"); continue; }
			if (!b->sheet && !b->sheetFailed) {
				b->sheetFailed = !CreateSheet(*b);
				if (b->sheetFailed) Dbg("face: no red layer for '{}'", fh.head->name.c_str());
			}
			// the face point: from in front of the face, the closest spot on the head mesh
			std::int32_t t; V3 bc;
			const float gapU = NearestOnMesh(*b, fh.target, t, bc);
			if (t < 0 || gapU > 12.f) { Dbg("face: no face surface near the aim ({:.1f})", gapU); continue; }
			PaintBruise(*b, t, bc, fh.stage, b->rng);
			Dbg("face: bruise stage {} painted ({:.1f} units from the aim)", fh.stage, gapU);
			if (auto* fr = fh.stage >= 2 && fh.head->GetUserData() ? fh.head->GetUserData()->As<RE::Actor>() : nullptr)
			{
				NoteTaken(fr, *b, t, bc, V3{ fh.fwd.y, -fh.fwd.x, 0.35f }, RealBloodAPI::kSplit, 1.8f, 0.42f);
				if (RealBloodAPI::Scar sc; LastingActor(fr) && MakeScar(*b, t, bc, V3{ fh.fwd.y, -fh.fwd.x, 0.35f }, RealBloodAPI::kSplit, 1.8f, 0.42f, sc))
					NoteLasting(fr, *b, t, sc, false);
			}
			// harder punches split the skin and bleed
			if (fh.stage >= 2 || b->rng() < (fh.stage == 1 ? 0.35f : 0.12f)) {
				b->wounds.push_back(MakeWound(t, bc, fh.stage >= 3 ? 2.6f : 1.6f, false, b->rng));
				b->emits.emplace_back(b->wounds.back().runs.size());
				b->woundTime.push_back(b->clock);
				b->pending.push_back({ RunPoint{ t, bc, 1.f, 0.f }, RunPoint{ t, bc, 1.f, 0.f }, fh.stage >= 3 ? 0.5f : 0.3f, true });
				if (s.drops)
					SpawnDrops(b->mesh.Point(t, bc), fh.fwd, fh.fwd * -1.f, 2 + int(b->rng() * 4) + fh.stage, fh.head.get(), b->rng, b->kind);
			}
		}
		g_faceHits.clear();
		g_prof.Mark("faces");
		RecordBlades();
		g_prof.Mark("blades");
		ProcessHits();
		g_prof.Mark("hits");
		TrackBlades();
		g_prof.Mark("blade contacts");
		WatchDismember();
		ProcessPulses();
		ProcessStumpBleeds();
		ProcessStreams();
		WatchDead();
		ProcessStumpPools();
		g_prof.Mark("dismember");
		StepLasting();
		StepScars();
		g_prof.Mark("scars");
		StepPlayerBlood(a_dt);
		g_prof.Mark("player blood");
		std::uint32_t sheetsThisFrame = 0, cutsThisFrame = 0;
		{
			// queued splats, a little each frame for all bodies; each frame a different body goes first, so a
			// body with a long queue (a cut-up corpse) can't keep the next victim's blood waiting
			static std::uint64_t turn = 0;
			std::vector<Body*> want;
			for (auto& [k, bp] : g_bodies)
				if (bp->sheet && !bp->pendingSplats.empty() && bp->geom && bp->geom->parent) want.push_back(bp.get());
			double spent = 0.0;
			const double budget = std::max(0.25, std::min(FrameLeft(), double(s.paintBudgetMs)));
			const auto tp0 = std::chrono::steady_clock::now();
			auto elapsed = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count(); };
			for (std::size_t n = 0; n < want.size() && spent < budget; ++n) {
				Body& b = *want[(n + turn) % want.size()];
				if (!PoseBones(b)) continue;
				std::size_t done = 0;
				const auto until = tp0 + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(budget));
				while (done < b.pendingSplats.size()) {
					auto& sp = b.pendingSplats[done];
					if (sp.tri < 0 || std::size_t(sp.tri) * 3 + 2 >= b.mesh.idx.size()) { ++done; continue; }
					PoseTri(b, sp.tri);   // (a splat only looks at its own triangle)
					if (PaintSplatNow(b, sp, until)) ++done;   // (not finished: its next stamp waits for the next frame)
					spent = elapsed();
					if (spent > budget) break;
				}
				b.pendingSplats.erase(b.pendingSplats.begin(), b.pendingSplats.begin() + std::ptrdiff_t(done));
			}
			++turn;
		}
		g_prof.Mark("splats");
		if (!g_readLater.empty() && FrameLeft() > 3.0) {
			auto t = std::move(g_readLater.front());
			g_readLater.erase(g_readLater.begin());
			if (t && t->parent) GetBody(t.get());
		}
		// Room for whoever bleeds next: past uMaxBodies less a few, the body quiet the longest is put aside (a piece
		// with a blood layer keeps it, see g_frozen). Bodies without a layer are kept for a minute, so a person hit
		// again soon is not read again.
		if (g_bodies.size() + 4 > s.maxBodies) {
			Body* q = nullptr;
			for (auto& [k, bp] : g_bodies) {
				Body& b = *bp;
				if (b.idle < 3.f || !b.pendingSplats.empty() || !b.pending.empty() || !b.pendingCuts.empty() || !b.pendingCraters.empty() || !b.pendingScars.empty()) continue;
				if (b.sheet && (b.sheet->dyn || b.sheet->wx1 >= b.sheet->wx0 || b.sheet->dx1 >= b.sheet->dx0)) continue;
				if (!q || b.idle > q->idle) q = &b;
			}
			if (q) {
				Dbg("body '{}' put aside to make room ({:.0f} s quiet){}", q->geom ? q->geom->name.c_str() : "?", q->idle, q->sheet ? " - its blood layer stays" : "");
				if (q->sheet && q->geom) g_frozen[q->geom.get()] = Frozen{ q->geom, std::move(q->sheet), g_time };
				KeepRestGrid(*q);
				g_bodies.erase(q->geom.get());
			}
		}
		g_prof.Mark("reads");
		for (auto it = g_bodies.begin(); it != g_bodies.end();) {
			Body& b = *it->second;
			b.clock += a_dt;
			bool live = false;
			const bool attached = b.geom && b.geom->parent;
			if (attached && s.redSheet && !b.sheet && !b.sheetFailed && (!b.wounds.empty() || b.wantSheet) && sheetsThisFrame < s.sheetsPerFrame &&
			    g_time >= b.sheetWait && (FrameLeft() > 0.0 || (g_frame & 7) == 0)) {
				// (one new blood layer a frame: a dismemberment wants several at once, and each makes three textures)
				++sheetsThisFrame;
				const auto ts0 = std::chrono::steady_clock::now();
				g_noSlot = false;
				b.sheetFailed = !CreateSheet(b);
				if (b.sheetFailed && g_noSlot) {
					// (no slot free right now: not a lasting failure, so the piece doesn't go to decals for good)
					b.sheetFailed = false;
					b.sheetWait = g_time + 2.f;
					Dbg("sheet: every layer slot is taken - '{}' waits for one", b.geom->name.c_str());
				}
				const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
				if (sms > 2.0) spdlog::info("perf: blood layer for '{}' took {:.1f} ms", b.geom->name.c_str(), sms);
				if (b.sheetFailed) Dbg("sheet: none for '{}' - using decals", b.geom->name.c_str());
			}
			g_prof.Mark("new layers");
			if (attached && b.sheet && !b.pendingScars.empty()) PaintScars(b);
			if (b.sheet && !b.pendingCraters.empty()) {
				auto pc = std::move(b.pendingCraters);
				b.pendingCraters.clear();
				for (auto& c : pc) PaintCrater(b, c.tri, c.bc, c.r);
			}
			if (b.sheet && !b.pendingCuts.empty()) {
				// (each cut whole, in one pass, so its gash stays continuous; the rest wait once the frame is spent)
				std::size_t done = 0;
				while (done < b.pendingCuts.size() && (cutsThisFrame == 0 || FrameLeft() > 0.0)) {
					auto& c = b.pendingCuts[done++];
					b.sheet->noTrench = c.open;
					PaintCut(b, c.pts, c.w, 0, c.pts.size() - 1);
					b.sheet->noTrench = false;
					++cutsThisFrame;
				}
				b.pendingCuts.erase(b.pendingCuts.begin(), b.pendingCuts.begin() + std::ptrdiff_t(done));
			}
			if (b.sheet && !b.pending.empty()) {
				for (auto& m : b.pending) PaintStroke(b, m.a, m.b, m.w, m.w, m.cut);
				b.pending.clear();
			}
			g_prof.Mark("cuts");
			bool anyAlive = false;
			for (auto& w : b.wounds) for (auto& r : w.runs) anyAlive |= r.alive;
			// (runs are painted into the blood layer, so a pose a few times a second is all they need; bodies take
			// turns so the cost is spread over frames)
			const bool poseNow = !b.poseOK || ((g_frame + (reinterpret_cast<std::uintptr_t>(&b) >> 6)) & 3) == 0;
			if (attached && anyAlive && (!poseNow || Pose(b)) && b.poseOK) {
				// fixed 60 Hz steps, like TTWVR
				const int steps = std::max(1, int(std::lround(a_dt * 60.f)));
				for (std::size_t wi = 0; wi < b.wounds.size(); ++wi) {
					for (int k = 0; k < steps; ++k)
						Step(b.wounds[wi], b.mesh, 1.f / 60.f, b.rng);
					EmitRuns(b, wi);
					for (auto& r : b.wounds[wi].runs) {
						if (r.dripped && !r.dripShown && r.tri >= 0 && s.drops) {
							// the run hangs off an edge: it leaves as a thread of falling drops
							r.dripShown = true;
							const V3 at = b.mesh.Point(r.tri, r.bary);
							for (int k2 = 0; k2 < 3 && g_drops.size() < 250; ++k2) {
								g_drops.push_back({ at + V3{ 0, 0, -0.4f - 0.6f * k2 }, V3{ (b.rng() - 0.5f) * 6.f, (b.rng() - 0.5f) * 6.f, -20.f - 25.f * k2 },
									0.35f + b.rng() * 0.3f, 0.f, b.geom.get() });
								g_drops.back().kind = b.kind;
							}
						}
						live |= r.alive;
						if (r.hitEdge && !r.handed && r.age < r.lifetime * 0.95f && r.tri >= 0 && g_hops.size() < 64) {
							r.handed = true;
							if (auto* root = Root(b.geom.get()))
								g_hops.push_back({ RE::NiPointer<RE::NiAVObject>(root), b.geom.get(), b.mesh.Point(r.tri, r.bary), r });
						}
					}
				}
			}
			UpdateBeads(b, attached);
			g_prof.Mark("runs");
			if (b.sheet) {
				SyncDynamic(b);
				EnsureWoundLayer(b);
				UploadSheet(b);
				b.dumpT += a_dt;
				if (s.dumpSheets && b.dumpT > 15.f) { b.dumpT = 0.f; DumpSheet(b); }
			}
			g_prof.Mark("blood layers");
			b.idle = live ? 0.f : b.idle + a_dt;
			// quiet for 20 s with nothing waiting: the layer is kept on the piece, the simulation is dropped
			const bool freeze = attached && b.sheet && !b.sheet->dyn && b.idle > 20.f && b.pendingSplats.empty() && b.pending.empty() &&
			                    b.pendingCuts.empty() && b.pendingCraters.empty() && b.pendingScars.empty() && b.sheet->wx1 < b.sheet->wx0 && b.sheet->dx1 < b.sheet->dx0;
			if (!attached || (b.idle > 60.f && !b.sheet) || freeze) {
				Dbg("body '{}' done: {} wounds, {} streak decals{}", b.geom ? b.geom->name.c_str() : "?", b.wounds.size(), b.decals,
					freeze ? " - its blood layer stays" : "");
				if (freeze) g_frozen[b.geom.get()] = Frozen{ b.geom, std::move(b.sheet), g_time };
				KeepRestGrid(b);
				it = g_bodies.erase(it);
			} else
				++it;
		}
		if ((g_frame % 120) == 7)
			for (auto it = g_frozen.begin(); it != g_frozen.end();) {
				auto* g = it->second.geom.get();
				if (!g || !g->parent || !it->second.sheet || !it->second.sheet->overlay || !it->second.sheet->overlay->parent) it = g_frozen.erase(it);
				else ++it;
			}
		DoHops();
		DoMirrors();
		g_prof.Mark("hops+mirrors");
		SettleFx();
		StepDrops(a_dt);
		g_prof.Mark("drops");
		UpdateCutPieces();
		g_prof.Mark("cut pieces");
		UpdateCapRings();
		g_prof.Mark("cap rings");
		StepStumpRetries();
		g_prof.Mark("stump retries");
		StepStumpJobs();
		g_prof.Mark("stump work");
		g_pieces.clear();
		++g_frame;
	}
}
