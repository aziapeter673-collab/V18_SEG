# Called by run.sh after environment and asset checks.
"$PY" - <<'PYTHON'
import torch

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Use a BF16-capable GPU for this run.")
free, total = torch.cuda.mem_get_info()
print(f"GPU={torch.cuda.get_device_name()}; FREE_GIB={free / 1024**3:.2f}; TOTAL_GIB={total / 1024**3:.2f}")
PYTHON

"$PY" tools/v18_retrain_preflight.py "$CONFIG" "$DS_CONFIG"
if [[ "$MODE" == preflight ]]; then exit 0; fi
if [[ "$MODE" == smoke ]]; then
  export RJ_FLL_V18_MEDSAM3_SMOKE=1 RJ_FLL_TOTAL_ITERS=8
  export RJ_FLL_VAL_MAX_SAMPLES=8 RJ_FLL_VAL_INTERVAL=8 RJ_FLL_VAL_BEGIN=8
  echo 'ITERATIONS=8; VAL_SLICES=8; FORWARDS=24; SAVE_WEIGHTS=NO'
else
  echo 'ITERATIONS=100000; START_ITERATION=0; VAL_EVERY=5000; VAL_SLICES=512; SAVE_WEIGHTS=BEST_3'
fi

"$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
  tools/train.py "$CONFIG" --work-dir "$RUN_DIR" --seed 20260928 \
  --launcher pytorch --deepspeed "$DS_CONFIG"
"$PY" tools/v18_retrain_verify.py "$RUN_DIR" "$MODE"
