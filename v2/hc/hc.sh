#!/usr/bin/env bash
# runs the hillclimb cli without installing it
# a subscription token saved by `claude setup-token` lets operators run headless over ssh
tok="$HOME/.config/hillclimb/claude-token"
if [ -r "$tok" ]; then export CLAUDE_CODE_OAUTH_TOKEN="$(tr -d '[:space:]' < "$tok")"; fi
exec nix shell nixpkgs#uv nixpkgs#bubblewrap --command uvx --python 3.12 hillclimb "$@"
