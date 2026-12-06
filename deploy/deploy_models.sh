#!/usr/bin/env bash
# Copy a tested model set to the Pi hub and restart it with those models, still in
# collection mode (every frame saved). Run from the repository root on the laptop (WSL):
#
#   bash deploy/deploy_models.sh                                  # model set below; Pi found as birdhub.local, else the fallback IP
#   bash deploy/deploy_models.sh --pi jrussell@192.168.4.1        # Pi on its own hotspot
#   bash deploy/deploy_models.sh --deployment-id feeder-tube-2    # new camera placement
#   bash deploy/deploy_models.sh --no-code                        # models only, keep the Pi's server code
#
# Shadow mode: the hub starts with species OFF (collection mode). Turn species on in the
# dashboard (Hub settings -> Species) and the hub writes its guesses to the .inference.json
# sidecars and visits.jsonl. The species contract auto-labels nothing (every visit is
# "review"), so nothing it decides replaces your own labels.
set -euo pipefail

PI=""   # empty: birdhub.local, else the fallback IP in deploy/pi_address.sh
DEPLOYMENT_ID="feeder-test"
UPDATE_CODE=1
NAME="v5_isbird_v4_1_species"
ISBIRD_DIR="Models/runs/esp32_classifiers_v5_20261129T152843Z/isbird"
LOCALIZER_DIR="Models/Multi_Object_Detector/runs/esp32_roi_detector_v4_128_20261128T190235Z/selected_model"
# Species v4.1-CV, not v5-CV: v5 regressed (frame macro recall 0.64 vs 0.89, visit-track
# 0.73 vs 0.97; training-and-deployment plan, 2 Dec 2026).
SPECIES_DIR="Models/runs/esp32_species_v4_1_cv_20261119T165807Z"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pi) PI="$2"; shift 2 ;;
    --deployment-id) DEPLOYMENT_ID="$2"; shift 2 ;;
    --no-code) UPDATE_CODE=0; shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done
[[ "${DEPLOYMENT_ID}" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Deployment ID: letters, numbers, _ and - only" >&2; exit 1; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source deploy/pi_address.sh
[[ -n "${PI}" ]] || PI="jrussell@$(resolve_pi_address)"

ISBIRD_FILES=(model_uint8.tflite inference_contract.json threshold.json labels.txt)
LOCALIZER_FILES=(esp32_detector_int8.tflite esp32_detector_contract.json)
SPECIES_FILES=(model_uint8.tflite labels.txt species_contract.json)
for f in "${ISBIRD_FILES[@]}"; do [[ -f "${ISBIRD_DIR}/${f}" ]] || { echo "missing ${ISBIRD_DIR}/${f}" >&2; exit 1; }; done
for f in "${LOCALIZER_FILES[@]}"; do [[ -f "${LOCALIZER_DIR}/${f}" ]] || { echo "missing ${LOCALIZER_DIR}/${f}" >&2; exit 1; }; done
for f in "${SPECIES_FILES[@]}"; do [[ -f "${SPECIES_DIR}/${f}" ]] || { echo "missing ${SPECIES_DIR}/${f}" >&2; exit 1; }; done

DEST="Models/deployed/${NAME}"   # relative to ~/birdserver on the Pi (the service's working directory)
STAMP="$(date +%Y%m%dT%H%M%S)"
echo "Copying ${NAME} to ${PI}:~/birdserver/${DEST}"
ssh "${PI}" "mkdir -p ~/birdserver/${DEST}/isbird ~/birdserver/${DEST}/localizer ~/birdserver/${DEST}/species ~/birdserver/deploy"
scp "${ISBIRD_FILES[@]/#/${ISBIRD_DIR}/}" "${PI}:birdserver/${DEST}/isbird/"
scp "${LOCALIZER_FILES[@]/#/${LOCALIZER_DIR}/}" "${PI}:birdserver/${DEST}/localizer/"
scp "${SPECIES_FILES[@]/#/${SPECIES_DIR}/}" "${PI}:birdserver/${DEST}/species/"

if [[ ${UPDATE_CODE} -eq 1 ]]; then
  echo "Backing up the Pi's server code to ~/birdserver/server-backup-${STAMP}, then updating it"
  ssh "${PI}" "cp -a ~/birdserver/server ~/birdserver/server-backup-${STAMP}"
  # Every server module, so the Pi never runs a stale import (a hand-kept list missed 7 of them).
  scp server/*.py "${PI}:birdserver/server/"
fi
scp deploy/enable_pi_collection.sh "${PI}:birdserver/deploy/"

echo "Checking the models load on the Pi before restarting the service"
ssh "${PI}" "cd ~/birdserver && ~/.venv/bin/python -c \"
import sys; sys.path.insert(0, 'server')
from pathlib import Path
from bird_inference import BirdInferenceEngine
e = BirdInferenceEngine(Path('${DEST}/isbird/model_uint8.tflite'), Path('${DEST}/species/model_uint8.tflite'),
                        localizer_model=Path('${DEST}/localizer/esp32_detector_int8.tflite'))
print('models OK:', e.decision_rule, '| species classes', len(e.labels))
\""

echo "Restarting the hub with the new models (enter the Pi sudo password if asked)"
ssh -t "${PI}" "cd ~/birdserver && sudo bash deploy/enable_pi_collection.sh ${DEPLOYMENT_ID} -- \
  --is-bird-model ${DEST}/isbird/model_uint8.tflite \
  --localizer-model ${DEST}/localizer/esp32_detector_int8.tflite \
  --species-model ${DEST}/species/model_uint8.tflite \
  --visit-gap-seconds 120"

HOST="${PI#*@}"
echo
echo "Done. Dashboard: http://${HOST}:5000 -> Hub settings -> tick Species -> Apply (shadow mode)."
echo "Check startup: ssh ${PI} journalctl -u birdhub -n 40 --no-pager   (look for 'Bird decision: raw_output >= 72')"
echo "Roll back models: re-run the old enable command without the '-- ...' part:"
echo "  ssh -t ${PI} 'cd ~/birdserver && sudo bash deploy/enable_pi_collection.sh ${DEPLOYMENT_ID}'"
