// Real Blood - body blood runs.
// Port of the TTWVR body-run simulation (see docs/TTWVR_BLOOD_RUNS.md, section 10).
// Engine independent: the caller hands in the posed body mesh each frame; runs are stored
// skin-anchored (triangle + barycentrics) so they stay glued to the skin as the body moves.
// Units: Bethesda units (~70 per metre), Z up.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace RB::Runs
{
	struct V3
	{
		float x{}, y{}, z{};
		V3() = default;
		constexpr V3(float a, float b, float c) : x(a), y(b), z(c) {}
		V3 operator+(const V3& o) const { return { x + o.x, y + o.y, z + o.z }; }
		V3 operator-(const V3& o) const { return { x - o.x, y - o.y, z - o.z }; }
		V3 operator*(float s) const { return { x * s, y * s, z * s }; }
		V3& operator+=(const V3& o) { x += o.x; y += o.y; z += o.z; return *this; }
	};
	inline float dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
	inline V3    cross(const V3& a, const V3& b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
	inline float len(const V3& a) { return std::sqrt(dot(a, a)); }
	inline V3    norm(const V3& a) { float l = len(a); return l > 1e-12f ? a * (1.f / l) : V3{}; }

	// TTWVR rand (0x1056dc50): xorshift32, (x % 100000) / 100000.
	struct Rng
	{
		std::uint32_t s{ 0x9E3779B1u };
		float operator()()
		{
			s ^= s << 13; s ^= s >> 17; s ^= s << 5;
			return float(s % 100000u) / 100000.f;
		}
	};

	// Posed body mesh for one frame. Positions/normals in world space.
	// weld[v] = id shared by vertices at the same rest position (UV/normal seams), so runs cross seams.
	struct Mesh
	{
		std::vector<V3>            pos;
		std::vector<V3>            nrm;
		std::vector<std::uint32_t> idx;   // 3 per triangle
		std::vector<std::uint32_t> weld;  // per vertex
		// built by BuildAdjacency(): neighbour triangle across edge e (v[e] -> v[e+1]), -1 = open edge
		std::vector<std::array<std::int32_t, 3>> adj;

		std::uint32_t TriCount() const { return std::uint32_t(idx.size() / 3); }
		void          BuildAdjacency();
		V3            Point(std::int32_t tri, const V3& b) const;
	};

	struct RunPoint
	{
		std::int32_t tri;
		V3           bary;
		float        noise;  // smoothed width noise, ~1
		float        age;    // run age when recorded (older points draw thinner as they soak in)
	};

	struct Run
	{
		// creation parameters (0x1054d810)
		float delay{};      // s before this run starts
		float lifetime{};   // s
		float speed{};      // units / s
		float width{};      // units
		float seed{};       // 0..2pi
		float freq{};       // wobble frequency
		// state
		float        age{};
		float        distSinceLast{};
		float        noiseW{ 1.f };
		std::int32_t startTri{ -1 };  // where on the skin it starts (-1: a short hop from the wound centre)
		V3           startBary{};
		std::int32_t tri{ -1 };
		V3           bary{};
		bool         alive{ true };
		bool         dripped{ false };  // left the body as a falling drop
		bool         dripShown{ false }; // the falling drop has been launched in the world
		bool         hitEdge{ false };  // reached the edge of this mesh piece (may continue on the next piece)
		bool         handed{ false };
		std::vector<RunPoint> pts;
	};

	struct Wound
	{
		std::int32_t     tri;   // triangle hit
		V3               bary;  // where on it
		std::vector<Run> runs;
	};

	struct Params
	{
		float gravityMinSlope = 0.08f;  // below this the run stops (or drips off if facing down)
		float slowSlope = 0.3f;         // below this the run slows down
		float dripNz = -0.3f;
		float minStep = 0.55f;          // units between recorded points (type 0)
		std::size_t maxPoints = 36;
	};

	// Seeds runs for a wound exactly like TTWVR 0x1054d810. size = wound size (TTWVR param, 2.4 = normal).
	Wound MakeWound(std::int32_t tri, const V3& bary, float size, bool heavy, Rng& rng);

	// Advances every run of the wound by dt on the current pose.
	void Step(Wound& w, const Mesh& m, float dt, Rng& rng, const Params& p = {});

	// Drawing width of point i of a run (0x10565190, type 0).
	float DrawWidth(const Run& r, const Mesh& m, std::size_t i);
}
