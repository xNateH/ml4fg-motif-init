#!/bin/bash
# Downloads the DeepSTARR train/val/test sequences and activity labels (~200 MB).
set -e
cd "$(dirname "$0")"
URL=https://data.starklab.org/almeida/DeepSTARR/Data
for split in Train Val Test; do
  wget -nc "$URL/Sequences_$split.fa"
  wget -nc "$URL/Sequences_activity_$split.txt"
done
