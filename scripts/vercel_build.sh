#!/usr/bin/env bash
set -euo pipefail

mkdir -p public/models public/static/vendor

curl -fsSL \
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
  -o public/models/face_landmarker.task

curl -fsSL \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" \
  -o public/models/hand_landmarker.task

cp src/driver_monitor/static/vendor/chart.umd.min.js public/static/vendor/chart.umd.min.js
