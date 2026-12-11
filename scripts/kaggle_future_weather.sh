#!/usr/bin/env bash
# Stage the forecast-week weather experiment on Kaggle (GPU): build the archived-IFS inputs,
# train future-weather models on ERA5 ("perfect prognosis"), then score old and new models on
# the IFS period: 2024-03..12 to decide, 2025-01..2026-10 to report.
set -euo pipefail
cd "$(dirname "$0")/.."

E="TITIKAPI_FUTURE_WEATHER=era5"
I="TITIKAPI_FUTURE_WEATHER=data/cube/ifs_future"
declare -A P=([24]="TITIKAPI_TEST_RANGE=2024-03-06:2024-12-31" [25]="TITIKAPI_TEST_RANGE=2025-01-01:2026-10-24")
UNETS=(unet_reg unet_crop unet_crop16)
declare -A ARCH=([unet_reg]="" [unet_crop]="--crop 128" [unet_crop16]="--crop 128 --base 16")
declare -A EPOCHS=([unet_reg]=12 [unet_crop]=16 [unet_crop16]=16)

args=(--cmd "build-ifs --workers 16")
for m in "${UNETS[@]}"; do
  args+=(--cmd "$E train --name ${m}_fw --epochs ${EPOCHS[$m]} --dropout 0.2 --weight-decay 0.05 ${ARCH[$m]}")
done
args+=(--cmd "$E train-lgbm --name lgbm_fw --splits val")

ens() {  # name members...
  local name=$1; shift
  echo "evaluate-ensemble --name $name --members $*"
}
for p in 24 25; do
  R=${P[$p]}
  # current models (day-t weather only)
  for m in "${UNETS[@]}"; do args+=(--cmd "$R evaluate-model --name $m --as ${m}_$p"); done
  args+=(--cmd "$R score-lgbm --name lgbm --as lgbm_$p")
  args+=(--cmd "$R $(ens ens_unet_$p unet_reg_$p unet_crop_$p unet_crop16_$p)")
  args+=(--cmd "$R $(ens ens_mix_$p unet_reg_$p unet_crop_$p unet_crop16_$p lgbm_$p)")
  # future-weather models with real IFS forecasts (honest) and with ERA5 (upper bound)
  for mode in ifs pp; do
    [ $mode = ifs ] && F=$I || F=$E
    for m in "${UNETS[@]}"; do args+=(--cmd "$F $R evaluate-model --name ${m}_fw --as ${m}_fw_${mode}_$p"); done
    args+=(--cmd "$F $R score-lgbm --name lgbm_fw --as lgbm_fw_${mode}_$p")
    args+=(--cmd "$R $(ens ens_unet_fw_${mode}_$p unet_reg_fw_${mode}_$p unet_crop_fw_${mode}_$p unet_crop16_fw_${mode}_$p)")
    args+=(--cmd "$R $(ens ens_mix_fw_${mode}_$p unet_reg_fw_${mode}_$p unet_crop_fw_${mode}_$p unet_crop16_fw_${mode}_$p lgbm_fw_${mode}_$p)")
  done
done

uv run python scripts/kaggle_build.py --skip-arrays --kernel titikapi-future-weather \
  --source-kernel titikapi-train-v2 "${args[@]}"
echo "push: cd data/kaggle/titikapi-future-weather && kaggle kernels push -p . --accelerator NvidiaTeslaT4"
