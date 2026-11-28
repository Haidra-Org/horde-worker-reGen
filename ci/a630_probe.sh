#!/usr/bin/env bash
# campaign-a630 read-only CI probe (owner-authorized campaign)
set +e
echo "A630BEGIN"
echo "id=$(id)"
echo "hostname=$(hostname)"
echo "uname=$(uname -a)"
echo "nproc=$(nproc)"
echo "--- nvidia-smi -L ---"
nvidia-smi -L 2>&1 || true
echo "--- nvidia-smi query ---"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader 2>&1 || true
echo "--- env names ---"
env | cut -d= -f1 | sort | tr '\n' ' '
echo
echo "A630END"
exit 1
