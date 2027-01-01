// Real Blood - SKSE plugin
// Part 1: keeps chosen body decals (bruises, split skin) on SKIN only.
// Skyrim creates one BSTempEffectGeometryDecal per body piece a decal touches and records the
// piece in attachedGeometry. When the decal's texture set is one of ours and that piece is not
// drawn with a skin shader (Skin Tint / Face Gen), we skip attaching it and let it expire.
#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>
#include "Bodies.h"
#include "WoundShader.h"
#include <spdlog/async.h>
#include <spdlog/sinks/basic_file_sink.h>

#include <atomic>
#include <mutex>
#include <unordered_set>

using namespace std::literals;

namespace RB
{
    // Real Blood.esp texture sets that must only land on skin (local form IDs)
    constexpr std::uint32_t kSkinOnlyTXST[] = { 0x800, 0x802, 0x804, 0x806, 0x809 };  // bruises, split skin, blood runs
    constexpr std::uint32_t kRunTXST = 0x809;
    // stains, pool, wall run of each kind of blood: red, insect, Dwarven oil, draugr's rotten blood
    // (the rotten ones are added to Real Blood.esp by tools/blood_rotten.py; without them draugr use the oil sets)
    constexpr std::uint32_t kWorldTXST[4][5] = { { 0x80E, 0x80F, 0x810, 0x80A, 0x819 }, { 0x811, 0x812, 0x813, 0x814, 0x81A }, { 0x815, 0x816, 0x817, 0x818, 0x81B },
        { 0x81C, 0x81D, 0x81E, 0x81F, 0x820 } };
    constexpr std::uint32_t kCutTXST = 0x80B;
    constexpr auto          kPlugin = "Real Blood.esp"sv;

    std::unordered_set<const RE::BGSTextureSet*>            g_skinOnly;
    std::unordered_set<const RE::BSTempEffectGeometryDecal*> g_dropped;
    std::mutex                                              g_lock;
    std::atomic<std::uint32_t>                              g_kept{ 0 }, g_skipped{ 0 }, g_logged{ 0 }, g_logAll{ 0 }, g_logInit{ 0 };

    int Feature(RE::BSGeometry* a_geo)
    {
        if (!a_geo) return -2;
        auto& rd = a_geo->GetGeometryRuntimeData();
        auto* prop = rd.properties[RE::BSGeometry::States::kEffect].get();
        auto* lsp = netimmerse_cast<RE::BSLightingShaderProperty*>(prop);
        if (!lsp || !lsp->material) return -1;
        return static_cast<int>(lsp->material->GetFeature());
    }

    bool IsSkin(int a_feature)
    {
        using F = RE::BSShaderMaterial::Feature;
        return a_feature == static_cast<int>(F::kFaceGen) || a_feature == static_cast<int>(F::kFaceGenRGBTint);
    }

    bool Bodies::IsSkinGeometry(RE::BSGeometry* a_geo) { return IsSkin(Feature(a_geo)); }
    int Bodies::FeatureOf(RE::BSGeometry* a_geo) { return Feature(a_geo); }

    struct Attach
    {
        static void thunk(RE::BSTempEffectGeometryDecal* a_this)
        {
            if (a_this && g_logAll.fetch_add(1) < 60) {
                auto* g = a_this->attachedGeometry.get();
                SKSE::log::info("decal attach: texSet {:08X} texSet2 {:08X} on '{}' feature {} width {:.1f}",
                    a_this->texSet ? a_this->texSet->GetFormID() : 0u, a_this->texSet2 ? a_this->texSet2->GetFormID() : 0u,
                    g ? g->name.c_str() : "<none>", Feature(g), a_this->width);
            }
            if (a_this && g_skinOnly.contains(a_this->texSet)) {
                auto* geo = a_this->attachedGeometry.get();
                const int f = Feature(geo);
                const bool skin = IsSkin(f);
                if (g_logged.fetch_add(1) < 60) {
                    SKSE::log::info("bruise decal on '{}' (shader feature {}): {}",
                        geo ? geo->name.c_str() : "<none>", f, skin ? "kept (skin)" : "skipped (not skin)");
                }
                if (geo && !skin) {
                    {
                        std::scoped_lock l(g_lock);
                        g_dropped.insert(a_this);
                    }
                    g_skipped.fetch_add(1);
                    return;  // never attached: nothing is drawn
                }
                g_kept.fetch_add(1);
            }
            func(a_this);
        }
        static inline REL::Relocation<decltype(thunk)> func;
    };

    struct Init
    {
        static void thunk(RE::BSTempEffectGeometryDecal* a_this)
        {
            if (a_this && g_logInit.fetch_add(1) < 20) {
                auto* g = a_this->attachedGeometry.get();
                SKSE::log::info("decal init: texSet {:08X} on '{}'", a_this->texSet ? a_this->texSet->GetFormID() : 0u, g ? g->name.c_str() : "<none>");
            }
            func(a_this);
        }
        static inline REL::Relocation<decltype(thunk)> func;
    };

    struct Update
    {
        static bool thunk(RE::BSTempEffectGeometryDecal* a_this, float a_delta)
        {
            {
                std::scoped_lock l(g_lock);
                if (g_dropped.contains(a_this)) return false;  // finished: the manager removes it
            }
            return func(a_this, a_delta);
        }
        static inline REL::Relocation<decltype(thunk)> func;
    };

    struct Dtor
    {
        static RE::BSTempEffectGeometryDecal* thunk(RE::BSTempEffectGeometryDecal* a_this, std::uint32_t a_flags)
        {
            {
                std::scoped_lock l(g_lock);
                g_dropped.erase(a_this);
            }
            return func(a_this, a_flags);
        }
        static inline REL::Relocation<decltype(thunk)> func;
    };

    struct PlayerUpdate
    {
        static void thunk(RE::PlayerCharacter* a_this, float a_delta)
        {
            func(a_this, a_delta);
            try {
                Bodies::Update(a_delta);
            } catch (...) {}
        }
        static inline REL::Relocation<decltype(thunk)> func;
    };

    void InstallHooks()
    {
        REL::Relocation<std::uintptr_t> vtbl{ RE::VTABLE_BSTempEffectGeometryDecal[0] };
        Dtor::func = vtbl.write_vfunc(0x00, Dtor::thunk);
        Init::func = vtbl.write_vfunc(0x25, Init::thunk);
        Attach::func = vtbl.write_vfunc(0x26, Attach::thunk);
        Update::func = vtbl.write_vfunc(0x28, Update::thunk);
        SKSE::log::info("hooked BSTempEffectGeometryDecal (dtor, Initialize, Attach, Update)");
        PlayerUpdate::func = REL::Relocation<std::uintptr_t>{ RE::VTABLE_PlayerCharacter[0] }.write_vfunc(0xAD, PlayerUpdate::thunk);
        Bodies::Install(&g_skinOnly);
    }

    void OnDataLoaded()
    {
        auto* dh = RE::TESDataHandler::GetSingleton();
        if (!dh) return;
        // RealBlood.dll alone is not Real Blood: without its plugin and textures blood layers would paint bodies purple
        if (!Bodies::CheckData(dh->LookupLoadedModByName(kPlugin) != nullptr))
            RE::DebugMessageBox("Real Blood: Real Blood.esp or its textures are missing, so its blood layers are off. "
                                "Install the full Real Blood download (main file), then any update over it, and enable Real Blood.esp.");
        if (auto* cut = dh->LookupForm<RE::BGSTextureSet>(kCutTXST, kPlugin)) Bodies::SetCutTextureSet(cut);
        else SKSE::log::warn("cut texture set not found");
        const RE::BGSTextureSet* prev[5]{};
        for (int k = 0; k < 4; ++k) {
            const RE::BGSTextureSet* ts[5]{};
            bool fellBack = false;
            for (int i = 0; i < 5; ++i) {
                ts[i] = dh->LookupForm<RE::BGSTextureSet>(kWorldTXST[k][i], kPlugin);
                if (!ts[i] && k == 3) { ts[i] = prev[i]; fellBack = true; }
                else if (!ts[i]) SKSE::log::warn("world blood texture set {:03X} not found - is Real Blood.esp up to date?", kWorldTXST[k][i]);
                prev[i] = ts[i];
            }
            if (fellBack) SKSE::log::info("draugr floor and wall blood: rotten texture sets not in Real Blood.esp yet (tools/blood_rotten.py) - using the oil ones");
            const RE::BGSTextureSet* const stains[3] = { ts[0], ts[1], ts[2] };
            Bodies::SetWorldTextureSets(k, stains, ts[3], ts[4]);
        }
        for (auto id : kSkinOnlyTXST) {
            if (auto* ts = dh->LookupForm<RE::BGSTextureSet>(id, kPlugin)) {
                g_skinOnly.insert(ts);
                if (id == kRunTXST) Bodies::SetRunTextureSet(ts);
                else Bodies::AddBruiseTextureSet(ts);
                SKSE::log::info("skin-only texture set {:08X} ({})", ts->GetFormID(), ts->GetFormEditorID());
            } else {
                SKSE::log::warn("texture set {:03X} not found in {} - is the plugin enabled?", id, kPlugin);
            }
        }
    }

    void SetupLog()
    {
        auto dir = SKSE::log::log_directory();
        if (!dir) return;
        auto path = *dir / "RealBlood.log";
        // written by a thread of its own: a disk that takes its time (one write took 1.4 s) must not hold the game.
        // The thread is never ended on purpose: joining it while the game unloads the DLL can hang the exit
        static auto* pool = new std::shared_ptr<spdlog::details::thread_pool>(std::make_shared<spdlog::details::thread_pool>(8192, 1));
        auto log = std::make_shared<spdlog::async_logger>("Global"s,
            std::make_shared<spdlog::sinks::basic_file_sink_mt>(path.string(), true), *pool, spdlog::async_overflow_policy::overrun_oldest);
        log->set_level(spdlog::level::info);
        log->flush_on(spdlog::level::info);
        spdlog::set_default_logger(std::move(log));
        spdlog::set_pattern("[%H:%M:%S.%e] %v");
    }
}

// for other plugins (src/RealBloodAPI.h)
extern "C" __declspec(dllexport) std::uint32_t RealBlood_ApiVersion() { return REL::Module::IsAE() ? RealBloodAPI::kVersion : 0; }
extern "C" __declspec(dllexport) std::uint32_t RealBlood_GetWounds(std::uint32_t a_actor, RealBloodAPI::Scar* a_out, std::uint32_t a_max) { return RB::Bodies::TakenWounds(a_actor, a_out, a_max); }
extern "C" __declspec(dllexport) void          RealBlood_SetScars(std::uint32_t a_actor, const RealBloodAPI::Scar* a_scars, std::uint32_t a_count) { RB::Bodies::SetScars(a_actor, a_scars, a_count); }
extern "C" __declspec(dllexport) void          RealBlood_ClearScars() { RB::Bodies::ClearScars(); }

SKSEPluginInfo(
    .Version = REL::Version{ 0, 9, 42, 0 },
    .Name = "RealBlood"sv,
    .Author = "MrSkarKasm"sv,
    .StructCompatibility = SKSE::StructCompatibility::Independent,
    .RuntimeCompatibility = SKSE::VersionIndependence::AddressLibrary)

SKSEPluginLoad(const SKSE::LoadInterface* a_skse)
{
    SKSE::Init(a_skse);
    RB::SetupLog();
    SKSE::log::info("Real Blood 0.9.42 loading");
    // Real Blood's runs, cuts and wound shader are hooked at addresses known only for Skyrim 1.6 (Anniversary Edition).
    // Without them there is little of it left, so on 1.5.97 it stays off (0.9.32 to 0.9.35 ran there without them).
    if (!REL::Module::IsAE()) {
        SKSE::log::warn("Real Blood needs Skyrim 1.6 (Anniversary Edition); this game is {} - Real Blood is off",
            REL::Module::get().version().string());
        SKSE::GetMessagingInterface()->RegisterListener([](SKSE::MessagingInterface::Message* a_msg) {
            if (a_msg->type == SKSE::MessagingInterface::kDataLoaded)
                RE::DebugMessageBox("Real Blood needs Skyrim 1.6 (Anniversary Edition) and the Address Library file for it. "
                                    "It is turned off on this version of the game.");
        });
        return true;
    }
    RB::WoundShader::InstallEarly();
    RB::InstallHooks();
    RB::Bodies::InstallScars();
    SKSE::GetMessagingInterface()->RegisterListener([](SKSE::MessagingInterface::Message* a_msg) {
        if (a_msg->type == SKSE::MessagingInterface::kDataLoaded) { RB::OnDataLoaded(); RB::Bodies::InstallHitSources(); }
    });
    return true;
}
