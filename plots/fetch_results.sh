#!/usr/bin/env bash
# Copy run results from gs://hpml-team10/results into results/ (same layout as on the VMs).
# Summaries, run metadata, cache configs and prefill profiles are committed; raw per-request logs,
# server logs and Continuum timelines are git-ignored (results/.gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
gcloud storage rsync --recursive --project hpml-project-514602 gs://hpml-team10/results results
echo "results/: $(find results -name summary.json | wc -l | tr -d ' ') sweep runs, $(find results -name prefill_profile.json | wc -l | tr -d ' ') prefill profiles"
