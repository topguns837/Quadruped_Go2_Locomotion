#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Build the Doxygen API reference for src/ (tests excluded) into docs/api/ (gitignored).
# Runs on the host: Doxygen parses the source statically, so Isaac Sim and the container are not needed.
#
#   bash docs/build_docs.sh
#
# Then open docs/api/html/index.html. Undocumented members and other warnings go to docs/api/doxygen_warnings.log.
set -euo pipefail
cd "$(dirname "$0")/.."

missing=()
command -v doxygen >/dev/null 2>&1 || missing+=(doxygen)
command -v dot >/dev/null 2>&1 || missing+=(graphviz)
if [ "${#missing[@]}" -gt 0 ]; then
    echo "build_docs.sh: missing ${missing[*]}. Install with: sudo apt-get install doxygen graphviz" >&2
    exit 1
fi

# Doxygen opens the warnings log before it creates the output folder.
mkdir -p docs/api
doxygen Doxyfile

warnings=$(grep -c . docs/api/doxygen_warnings.log || true)
echo "API reference: docs/api/html/index.html"
echo "Warnings:      docs/api/doxygen_warnings.log (${warnings} lines)"
