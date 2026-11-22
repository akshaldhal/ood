for r in 0.0 0.5 0.75; do for p in 1 3; do
  uv run 16_train_lat_mixture_sae.py --benign_ratio $r --pgd_steps $p
done; done

for r in 0.5 0.75; do for l in sft kl; do for p in 1 3; do
  uv run 20_train_lat_benign_preservation_sae.py --benign_ratio $r --benign_loss $l --pgd_steps $p
done; done; done