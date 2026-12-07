#!/usr/bin/env bash
# One-command launcher for macOS / Linux.
#   bash run.sh setup                     create .venv and install requirements
#   bash run.sh predict <image> [out.png] segment one image (saves a figure if out.png is given)
#   bash run.sh video <input.mp4> [out.mp4] segment every frame of a video
#   bash run.sh train                     train a new model (needs the dataset in data/yamaha_v0)
set -e
cd "$(dirname "$0")"

PY=python3
command -v $PY >/dev/null 2>&1 || PY=python

setup() {
  if [ ! -d .venv ]; then
    echo ">> Creating virtual environment in .venv"
    $PY -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  if [ ! -f .venv/.installed ]; then
    echo ">> Installing requirements (first run only)"
    pip install --upgrade pip
    pip install -r requirements.txt
    touch .venv/.installed
  fi
}

cmd="${1:-help}"
case "$cmd" in
  setup)
    setup; echo ">> Ready." ;;
  predict)
    [ -z "$2" ] && { echo "Usage: bash run.sh predict <image> [output.png]"; exit 1; }
    setup
    if [ -n "$3" ]; then python test.py --image "$2" --save "$3"; else python test.py --image "$2"; fi ;;
  video)
    [ -z "$2" ] && { echo "Usage: bash run.sh video <input.mp4> [output.mp4]"; exit 1; }
    setup
    python process_video.py --input "$2" --output "${3:-media/output_segmented.mp4}" ;;
  train)
    setup; python train.py --config config/config.yaml ;;
  *)
    sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
