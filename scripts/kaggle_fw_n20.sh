#!/usr/bin/env bash
# Fine-tune the future-weather models on NOAA-20 (the live sensor), then score them with real IFS
# forecasts on 2025 against the deployed NOAA-20 models: the live setup before and after.
set -euo pipefail
cd "$(dirname "$0")/.."
N="TITIKAPI_FIRE_ARRAYS=data/cube/arrays_noaa20 TITIKAPI_TRAIN_START=2019-01-01 TITIKAPI_DATA_END=2025-12-31"
I="TITIKAPI_FUTURE_WEATHER=data/cube/ifs_future"
R="TITIKAPI_TEST_RANGE=2025-01-01:2025-12-31"
FT="--epochs 6 --lr 2e-4 --dropout 0.2 --weight-decay 0.05"
declare -A ARCH=([unet_reg]="" [unet_crop]="--crop 128" [unet_crop16]="--crop 128 --base 16")
U="unet_reg unet_crop unet_crop16"
args=()
for m in $U; do
  args+=(--cmd "$N $I $R train --name ${m}_fw_n20 --init-from ${m}_fw $FT ${ARCH[$m]}")
  args+=(--cmd "$N $I $R evaluate-model --name ${m}_fw_n20")
  args+=(--cmd "$N $R evaluate-model --name ${m}_n20 --as ${m}_n20_25")
done
args+=(--cmd "$N $I $R score-lgbm --name lgbm_fw --as lgbm_fw_n20")
args+=(--cmd "$N $R score-lgbm --name lgbm --as lgbm_n20_25")
for s in fw_n20 n20_25; do
  args+=(--cmd "$N $R evaluate-ensemble --name ens_unet_$s --members unet_reg_$s unet_crop_$s unet_crop16_$s")
  args+=(--cmd "$N $R evaluate-ensemble --name ens_mix_$s --members unet_reg_$s unet_crop_$s unet_crop16_$s lgbm_$s")
done
args+=(--cmd "$N $I $R evaluate-recalibration --name ens_mix_fw_n20 --windows 60")
uv run python scripts/kaggle_build.py --skip-arrays --kernel titikapi-fw-n20 \
  --dataset titikapi-noaa20 --dataset titikapi-fw-models \
  --source-kernel titikapi-train-v2 --source-kernel titikapi-noaa20-ft \
  --source-kernel titikapi-ifs-archive "${args[@]}"
