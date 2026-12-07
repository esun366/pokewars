#!/usr/bin/env bash
# runs a command in the project environment (pyproject.toml) on nixos, with libstdc++, zlib and
# the nvidia driver on the loader path for the pip wheels; elsewhere use `uv run` directly
# usage: ./run.sh pokewars train ...   |   ./run.sh pytest -q
repo="$(cd -- "$(dirname -- "$0")" && pwd)"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"  # uv's python has no ca bundle here
export LD_LIBRARY_PATH="$(nix build --no-link --print-out-paths nixpkgs#stdenv.cc.cc.lib)/lib:$(nix build --no-link --print-out-paths nixpkgs#zlib)/lib:/run/opengl-driver/lib"
exec nix shell nixpkgs#uv --command uv run -q --project "$repo" --python 3.12 "$@"
