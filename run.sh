#!/usr/bin/env bash
# uv run, with the libraries that pip wheels need on nixos
repo="$(cd -- "$(dirname -- "$0")" && pwd)"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
export LD_LIBRARY_PATH="$(nix build --no-link --print-out-paths nixpkgs#stdenv.cc.cc.lib)/lib:$(nix build --no-link --print-out-paths nixpkgs#zlib)/lib:/run/opengl-driver/lib"
exec nix shell nixpkgs#uv --command uv run -q --project "$repo" --python 3.12 "$@"
