#!/usr/bin/env bash
# Run the deterministic framework contracts used before research iterations.

set -euo pipefail

cd "$(dirname "$0")/../.."
python -m unittest discover -s rhtp/tests -v
