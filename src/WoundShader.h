#pragma once
// Real Blood - wound depth shader.
// Wounds (arrow holes, sword cuts) are a second see-through copy of each wounded body piece whose texture
// holds only "how deep is the wound here". When the game draws that copy, our own pixel shader replaces
// the game's for that one draw: it traces the view ray into the wound (parallax occlusion) and shades the
// walls and floor it hits, so holes look deep from every angle at no CPU cost.
#include <cstdint>

namespace RB::WoundShader
{
	// SKSEPluginLoad: hooks D3D11 device creation (needed to learn every vertex shader's outputs)
	void InstallEarly();
	// tell the shader which texture views are wound textures (slot 0..47), or clear a slot
	void SetWoundTexture(int a_slot, void* a_srv);
	// world depth of a fully deep wound pixel (game units), and on/off
	void SetParams(float a_maxDepth, bool a_enabled);
	// the eye in the GPU's world space (camera world position minus the renderer's position offset)
	void SetEye(float a_x, float a_y, float a_z);
	bool Active();
	// if device creation could not be watched: hook the live renderer now (shaders made later are still seen)
	void LateHook(void* a_device, void* a_context);
}
