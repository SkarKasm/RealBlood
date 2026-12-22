# Real Blood

Real Blood is an SKSE plugin for Skyrim Special Edition and Anniversary Edition. Blood is simulated instead of
stamped: wounds bleed runs that flow over the skin and clothes, drops fly and stain whoever and whatever they
land on, cuts and punctures get depth, and stumps from dismemberment mods bleed down the body.

## Building

Real Blood builds with CMake, Ninja, MSVC and vcpkg (CommonLibSSE-NG is vendored under `extern/`). On Windows,
`build.cmd` builds the plugin and copies it to your mod folder. It reads two paths from a `build.local.cmd` file
next to it, which is not part of the repository:

```
@echo off
set "RB_VS=<your Visual Studio folder>"
set "RB_DEST=<your mod folder>\SKSE\Plugins"
```

## Credits

- **KUPOkinz:** the Dynamic Blood System of TTWVR, his VR mod for Fallout: New Vegas. Real Blood's design (the
  hidden red layer revealed by a mask, runs, drops, wall runs and pools), its numbers and its bruise art come from
  TTWVR, used with his permission.
- **evilSheep:** the layered gore idea from Max Payne 2 VR, which the voxel gore plan follows.

## Licence

Real Blood is released under the GNU General Public License v3. See `LICENSE`.
