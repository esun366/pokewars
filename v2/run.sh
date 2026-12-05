#!/usr/bin/env bash
# runs python with pip wheels on nixos: libstdc++, zlib and the nvidia driver on the loader path
export LD_LIBRARY_PATH="$(nix build --no-link --print-out-paths nixpkgs#stdenv.cc.cc.lib)/lib:$(nix build --no-link --print-out-paths nixpkgs#zlib)/lib:/run/opengl-driver/lib"
exec nix shell nixpkgs#uv --command uv run -q --python 3.12 --with torch --with numpy --with pandas --with pillow --with scipy python -I "$@"
