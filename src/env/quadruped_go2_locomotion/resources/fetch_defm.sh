#!/usr/bin/env bash
# Fetches the DeFM EfficientNet-B0 depth encoder weights (12 MB) into <repo>/.pretrained_checkpoints/defm/ (git-ignored).
# DeFM: ETH Zurich RSL, Apache-2.0, https://huggingface.co/leggedrobotics/defm. Pinned to a Hugging Face revision and checked
# against a SHA-256, so the encoder cannot change underneath recorded results. Only a public file is downloaded; nothing is sent.
# The model code is vendored in src/env/quadruped_go2_locomotion/modules/defm_encoder.py (no `pip install defm` needed).
#
#   bash src/env/quadruped_go2_locomotion/resources/fetch_defm.sh            # run once, in any container or on the host
#   DEFM_DEST=/some/dir bash .../fetch_defm.sh                                # another folder (the encoder reads $DEFM_WEIGHTS)
set -euo pipefail

REVISION="b6c9eb68ac833ccd93bf2571279235cb9b065251"
FILE="defm_efficientnet_b0.pth"
SHA256="47bf4231d0aac2cbb7ab8965904c79de7c4cc3c877abd99852872c8fa2208595"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
DEST="${DEFM_DEST:-$REPO/.pretrained_checkpoints/defm}"
URL="https://huggingface.co/leggedrobotics/defm/resolve/$REVISION/$FILE"

check() { [ -f "$DEST/$FILE" ] && [ "$(sha256sum "$DEST/$FILE" | cut -d' ' -f1)" = "$SHA256" ]; }

if check; then
  echo "[INFO] $DEST/$FILE already present and verified, nothing to do."
  exit 0
fi

mkdir -p "$DEST"
tmp="$(mktemp "$DEST/.$FILE.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
curl -fsSL --retry 3 -o "$tmp" "$URL"
if [ "$(sha256sum "$tmp" | cut -d' ' -f1)" != "$SHA256" ]; then
  echo "[ERROR] checksum mismatch for $URL (expected $SHA256); not installed." >&2
  exit 1
fi
chmod 644 "$tmp"
mv "$tmp" "$DEST/$FILE"
trap - EXIT
echo "[INFO] Fetched DeFM EfficientNet-B0 ($REVISION) into $DEST/$FILE"
