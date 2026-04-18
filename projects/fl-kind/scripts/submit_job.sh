#!/bin/bash
# Submit the ct_seg_fedavg job to NVFLARE via admin client.
#
# Prerequisites:
#   bash scripts/setup_kind.sh (cluster must be running)
#
# Usage:
#   bash scripts/submit_job.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
JOB_DIR="$PROJECT_ROOT/jobs/ct_seg_fedavg"
POC_WORKSPACE="/tmp/nvflare/poc/fl-ct-seg/prod_00"
ADMIN_DIR="$POC_WORKSPACE/admin@nvidia.com"

echo "Submitting FL job: ct_seg_fedavg"
echo "  Admin workspace: $ADMIN_DIR"
echo "  Job directory  : $JOB_DIR"
echo ""

# Use nvflare admin console in non-interactive batch mode
nvflare job submit \
    --workspace "$ADMIN_DIR" \
    --job "$JOB_DIR"

echo ""
echo "Job submitted. Monitor with:"
echo "  nvflare job list --workspace $ADMIN_DIR"
