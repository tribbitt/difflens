#!/bin/sh
# Install or update DiffLens as an app, on macOS and Linux:
#
#   curl -LsSf https://raw.githubusercontent.com/tribbitt/difflens/main/install.sh | sh
#
# In a copy of the repository, `./install.sh` installs that copy. Nothing needs sudo. What it adds:
#   - uv, if it is missing, in ~/.local/bin
#   - DiffLens with its own Python and PyTorch, in the tool folder of uv
#   - DiffLens.app in ~/Applications, or an entry in the application menu on Linux
set -eu

ARCHIVE="https://github.com/tribbitt/difflens/archive/refs/heads/main.tar.gz"

say() { printf '%s\n' "$*"; }
fail() { printf 'DiffLens was not installed: %s\n' "$*" >&2; exit 1; }

check_system() {
  case "$(uname -s)" in
    Darwin)
      # A terminal that runs with Rosetta says x86_64 on Apple silicon, too.
      [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || fail "it needs a Mac with Apple silicon (M1 or later)."
      [ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || fail "it needs macOS 14 or later."
      ;;
    Linux) ;;
    *) fail "it works on macOS and Linux only." ;;
  esac
}

find_uv() {
  UV="$(command -v uv || true)"
  [ -n "$UV" ] || UV="$HOME/.local/bin/uv"
  if [ ! -x "$UV" ]; then
    say "Installing uv, which gets Python and the packages..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 ||
      fail "uv could not be installed. See https://docs.astral.sh/uv/."
  fi
}

main() {
  check_system
  find_uv
  tool="$("$UV" tool dir)/difflens"
  if pgrep -f "$tool/bin/python.* -m difflens" >/dev/null 2>&1; then fail "DiffLens is open. Quit it, and run this again."; fi

  here="$(cd "$(dirname "$0")" 2>/dev/null && pwd || true)"
  extras="ml"
  set --
  if [ "$(uname -s)" = Linux ]; then
    if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then extras="ml,window"; fi
    # The PyTorch build that fits the GPU. An old uv cannot choose, and takes the default one.
    if "$UV" tool install --help | grep -q -- --torch-backend; then set -- --torch-backend auto; fi
  fi

  package="difflens[$extras] @ $ARCHIVE"
  if [ -f "$here/install.sh" ] && [ -f "$here/src/difflens/__init__.py" ]; then package="$here[$extras]"; fi

  say "Installing DiffLens. PyTorch is large, so the first time can take a few minutes..."
  "$UV" tool install --quiet --force --managed-python --python 3.12 --refresh-package difflens --reinstall-package difflens \
    "$@" "$package" || fail "the packages could not be installed. The lines above say why."

  "$tool/bin/python" -m difflens.cli install-app >/dev/null || fail "the app could not be created."

  if [ "$(uname -s)" = Darwin ]; then
    say "Done. Open DiffLens from Spotlight, or from the Applications folder in your home folder."
    if [ -z "${CI:-}" ]; then open "$HOME/Applications/DiffLens.app" || true; fi
  elif [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
    say "Done. Open DiffLens from the application menu."
  else
    say "Done. This machine has no screen, so start it with: $("$UV" tool dir --bin)/difflens"
  fi
}

# At the end, so a download that stops halfway runs nothing.
main
