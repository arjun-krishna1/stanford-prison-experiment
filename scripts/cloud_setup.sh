#!/bin/bash
# Install the experiment harness's Python dependencies from the lockfile.
export PATH="/root/.local/bin:$PATH"
if [ -d stanford-prison-experiment ] && command -v uv >/dev/null; then
  (cd stanford-prison-experiment && uv sync --frozen) || true
fi
