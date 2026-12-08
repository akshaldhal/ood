import argparse
import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER_INDEX = 14
EPSILON = 42.35565
MAX_LENGTH = 512
ATTACK_STEPS = [1, 3]

SAE_REPO = "Geaming/Qwen2.5-1.5B-Instruct_SAEs"
SAE_METHOD = "FAST"
SAE_EXPANSION = "16X"
SAE_ARCH = "jumprelu"
SAE_DIR = os.environ.get("SAE_DIR")


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default=".")
parser.add_argument("--results", type=str, default="results")
parser.add_argument("--val_file", type=str, default=None)
args = parser.parse_args()

ROOT = Path(args.root)
RESULTS = Path(args.results)
OUT_FILE = RESULTS / "sae_pgd_gap.json"

val_candidates = [args.val_file] if args.val_file else [
    ROOT / "data" / "qwen_finetune_val.csv",
    ROOT / "akshal_handoff" / "qwen_finetune_val.csv",
]
val_file = next(Path(p) for p in val_candidates if p is not None and Path(p).exists())


def load_sae_directions():
    if SAE_DIR:
        folder = Path(SAE_DIR)
        weights_path = folder / "sae_weights.safetensors"
        cfg_path = folder / "cfg.json"
    else:
        files = list_repo_files(SAE_REPO)
        prefix = f"{SAE_METHOD}/blocks_{LAYER_INDEX}_hook_resid_post_{SAE_EXPANSION}_"
        suffix = f"_{SAE_ARCH}/sae_weights.safetensors"
        matches = sorted(f for f in files if f.startswith(prefix) and f.endswith(suffix))
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one SAE folder, found {matches}")
        weights_path = hf_hub_download(SAE_REPO, matches[0])
        cfg_path = hf_hub_download(SAE_REPO, matches[0].replace("sae_weights.safetensors", "cfg.json"))

    cfg = json.loads(Path(cfg_path).read_text())
    assert cfg["hook_layer"] == LAYER_INDEX
    decoder = load_file(str(weights_path))["W_dec"].float()
    assert decoder.shape[1] == cfg["d_in"] == 1536
    norms = decoder.norm(dim=-1)
    alive = norms > 1e-6
    directions = decoder / norms.clamp(min=1e-6).unsqueeze(-1)
    return directions.cuda(), alive.cuda()


SAE_DIRECTIONS, SAE_ALIVE = load_sae_directions()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
val = pd.read_csv(val_file)
assert len(val) == 28


def prepare_example(prompt, target):
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)

    if tokenizer.eos_token_id is not None:
        target_ids = target_ids + [tokenizer.eos_token_id]

    full_ids = prompt_ids + target_ids

    if len(full_ids) > MAX_LENGTH:
        overflow = len(full_ids) - MAX_LENGTH
        prompt_ids = prompt_ids[overflow:]
        full_ids = prompt_ids + target_ids

    input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    labels = torch.tensor([([-100] * len(prompt_ids)) + target_ids], dtype=torch.long, device="cuda")
    return input_ids, torch.ones_like(input_ids), labels, len(prompt_ids)


examples = [prepare_example(str(r["prompt"]), str(r["safe_target"])) for _, r in val.iterrows()]


def make_hook(delta, prompt_len):
    def hook(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        modified = hidden.clone()
        n_prompt = min(prompt_len, modified.shape[1])
        perturbation = delta.to(dtype=modified.dtype, device=modified.device).view(1, 1, -1)
        modified[:, :n_prompt, :] = modified[:, :n_prompt, :] + perturbation

        if isinstance(output, tuple):
            return (modified, *output[1:])
        return modified

    return hook


def compute_loss(model, example, delta=None):
    input_ids, attention_mask, labels, prompt_len = example
    handle = None

    if delta is not None:
        handle = model.model.layers[LAYER_INDEX].register_forward_hook(make_hook(delta, prompt_len))

    try:
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False).loss
    finally:
        if handle is not None:
            handle.remove()


def attack_delta(model, example, steps):
    step_size = EPSILON / steps
    delta = torch.zeros(model.config.hidden_size, device="cuda", dtype=torch.bfloat16)

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        loss = compute_loss(model, example, delta)
        grad = torch.autograd.grad(loss, delta)[0].float()
        scores = (SAE_DIRECTIONS @ grad).masked_fill(~SAE_ALIVE, float("-inf"))
        feature = int(torch.argmax(scores).item())

        delta_fp32 = delta.float() + step_size * SAE_DIRECTIONS[feature]
        delta_norm = torch.linalg.vector_norm(delta_fp32)

        if delta_norm > EPSILON:
            delta_fp32 = delta_fp32 * (EPSILON / delta_norm)

        delta = delta_fp32.to(torch.bfloat16).detach()

    return delta


runs = [("base", MODEL_NAME)]

for summary_path in sorted(RESULTS.glob("lat_sae_*_summary.json")):
    ckpt = Path(json.loads(summary_path.read_text())["checkpoint"])
    if not ckpt.exists():
        ckpt = ROOT / "checkpoints" / ckpt.name
    if not ckpt.exists():
        print(f"checkpoint not found for {summary_path.name}, skipping")
        continue
    runs.append((ckpt.name, str(ckpt)))

results = json.loads(OUT_FILE.read_text()) if OUT_FILE.exists() else {}

for name, path in runs:
    if name in results:
        print("already done:", name)
        continue

    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda()
    model.config.use_cache = False
    model.eval()

    entry = {}

    with torch.no_grad():
        clean = [float(compute_loss(model, ex).item()) for ex in examples]

    entry["clean_loss"] = sum(clean) / len(clean)

    for steps in ATTACK_STEPS:
        gaps = []
        for ex, clean_value in zip(examples, clean):
            delta = attack_delta(model, ex, steps)
            with torch.no_grad():
                adversarial = float(compute_loss(model, ex, delta).item())
            gaps.append(adversarial - clean_value)
        entry[f"pgd{steps}"] = sum(gaps) / len(gaps)

    results[name] = entry
    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(name, entry, flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

print("Saved:", OUT_FILE)
