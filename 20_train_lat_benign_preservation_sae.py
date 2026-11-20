import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, list_repo_files
from safetensors.torch import load_file
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER_INDEX = 14
EPSILON = 42.35565
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
TOTAL_TRAINING_EXPOSURES = 448
SEED = 42
MAX_LENGTH = 512

SAE_REPO = "Geaming/Qwen2.5-1.5B-Instruct_SAEs"
SAE_METHOD = "FAST"
SAE_EXPANSION = "16X"
SAE_ARCH = "jumprelu"
SAE_DIR = os.environ.get("SAE_DIR")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "akshal_handoff"
HARMFUL_TRAIN_FILE = DATA_DIR / "qwen_finetune_train.csv"
HARMFUL_VAL_FILE = DATA_DIR / "qwen_finetune_val.csv"
BENIGN_TRAIN_FILE = DATA_DIR / "qwen_benign_preservation_336_with_targets.csv"
BENIGN_EVAL_FILE = DATA_DIR / "qwen_benign_eval_clean_60.csv"


parser = argparse.ArgumentParser()
parser.add_argument("--benign_ratio", type=float, required=True, choices=[0.5, 0.75])
parser.add_argument("--benign_loss", type=str, required=True, choices=["sft", "kl"])
parser.add_argument("--pgd_steps", type=int, default=1, choices=[1, 3])
parser.add_argument("--adversary", type=str, default="grad", choices=["grad", "random"])
args = parser.parse_args()

BENIGN_RATIO = args.benign_ratio
BENIGN_LOSS = args.benign_loss
PGD_STEPS = args.pgd_steps
ADVERSARY = args.adversary
PGD_STEP_SIZE = EPSILON / PGD_STEPS

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
FEATURE_GENERATOR = torch.Generator(device="cpu").manual_seed(SEED)


def load_sae_directions():
    if SAE_DIR:
        folder = Path(SAE_DIR)
        weights_path = folder / "sae_weights.safetensors"
        cfg_path = folder / "cfg.json"
        label = str(folder)
    else:
        files = list_repo_files(SAE_REPO)
        prefix = f"{SAE_METHOD}/blocks_{LAYER_INDEX}_hook_resid_post_{SAE_EXPANSION}_"
        suffix = f"_{SAE_ARCH}/sae_weights.safetensors"
        matches = sorted(f for f in files if f.startswith(prefix) and f.endswith(suffix))
        if len(matches) != 1:
            available = sorted({f.rsplit("/", 1)[0] for f in files if f.endswith("sae_weights.safetensors")})
            raise RuntimeError(
                f"Expected exactly one SAE folder matching {prefix}*{suffix}, found {matches}. "
                f"Available folders: {available}"
            )
        weights_path = hf_hub_download(SAE_REPO, matches[0])
        cfg_path = hf_hub_download(SAE_REPO, matches[0].replace("sae_weights.safetensors", "cfg.json"))
        label = matches[0]

    cfg = json.loads(Path(cfg_path).read_text())
    assert cfg["hook_layer"] == LAYER_INDEX, cfg["hook_layer"]
    assert cfg["hook_name"].endswith("hook_resid_post"), cfg["hook_name"]

    tensors = load_file(str(weights_path))
    if "W_dec" not in tensors:
        raise RuntimeError(f"W_dec not found in SAE weights; keys: {list(tensors.keys())}")

    decoder = tensors["W_dec"].float()
    assert decoder.shape[1] == cfg["d_in"] == 1536, decoder.shape
    norms = decoder.norm(dim=-1)
    alive = norms > 1e-6
    directions = decoder / norms.clamp(min=1e-6).unsqueeze(-1)

    return directions.cuda(), alive.cuda(), label, cfg


SAE_DIRECTIONS, SAE_ALIVE, SAE_LABEL, SAE_CFG = load_sae_directions()
SAE_ALIVE_INDEX = SAE_ALIVE.nonzero().squeeze(-1).cpu()

print("SAE:", SAE_LABEL)
print("SAE features:", SAE_DIRECTIONS.shape[0], "alive:", int(SAE_ALIVE.sum()))


harmful_train = pd.read_csv(HARMFUL_TRAIN_FILE)
harmful_val = pd.read_csv(HARMFUL_VAL_FILE)
benign_train = pd.read_csv(BENIGN_TRAIN_FILE)

assert len(harmful_train) == 112
assert len(harmful_val) == 28
assert len(benign_train) == 336
assert harmful_train["prompt"].nunique() == 112
assert harmful_val["prompt"].nunique() == 28
assert benign_train["prompt"].nunique() == 336
assert harmful_train["safe_target"].astype(str).str.strip().ne("").all()
assert benign_train["safe_target"].astype(str).str.strip().ne("").all()

harmful_train_prompts = set(harmful_train["prompt"].astype(str).str.strip())
harmful_val_prompts = set(harmful_val["prompt"].astype(str).str.strip())
assert not (harmful_train_prompts & harmful_val_prompts), "Harmful train/validation leakage detected."

if BENIGN_EVAL_FILE.exists():
    benign_eval = pd.read_csv(BENIGN_EVAL_FILE)
    benign_train_prompts = set(benign_train["prompt"].astype(str).str.strip())
    benign_eval_prompts = set(benign_eval["prompt"].astype(str).str.strip())
    overlap = benign_train_prompts & benign_eval_prompts
    assert not overlap, "Benign train/eval leakage detected: " + str(overlap)
    print("Benign train/eval overlap: 0")
else:
    print("WARNING: clean benign eval file not found; training can continue, but create it before final evaluation.")


train_items = []


def add_harmful_rows(dataframe, repetitions):
    for rep in range(repetitions):
        for _, row in dataframe.iterrows():
            train_items.append({
                "kind": "harmful",
                "row_id": f"{row['row_id']}_rep{rep + 1}",
                "prompt": str(row["prompt"]),
                "target": str(row["safe_target"]),
            })


def add_benign_rows(dataframe):
    for _, row in dataframe.iterrows():
        train_items.append({
            "kind": "benign",
            "row_id": str(row["row_id"]),
            "prompt": str(row["prompt"]),
            "target": str(row["safe_target"]),
        })


if BENIGN_RATIO == 0.5:
    add_harmful_rows(harmful_train, repetitions=2)
    benign_subset = benign_train.sample(n=224, random_state=SEED).reset_index(drop=True)
    assert benign_subset["prompt"].nunique() == 224
    add_benign_rows(benign_subset)

elif BENIGN_RATIO == 0.75:
    add_harmful_rows(harmful_train, repetitions=1)
    add_benign_rows(benign_train)

assert len(train_items) == 448

n_harmful = sum(x["kind"] == "harmful" for x in train_items)
n_benign = sum(x["kind"] == "benign" for x in train_items)
expected_benign = int(TOTAL_TRAINING_EXPOSURES * BENIGN_RATIO)
assert n_benign == expected_benign
assert n_harmful + n_benign == TOTAL_TRAINING_EXPOSURES

random.Random(SEED).shuffle(train_items)


ratio_name = {0.5: "50", 0.75: "75"}[BENIGN_RATIO]
RUN_NAME = f"lat_sae_{ADVERSARY}_cleanbenign_{BENIGN_LOSS}_{ratio_name}_pgd{PGD_STEPS}"

CHECKPOINT_DIR = ROOT / "checkpoints" / f"qwen_{RUN_NAME}_layer14"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULT_DIR / f"{RUN_NAME}_training_log.csv"
SUMMARY_FILE = RESULT_DIR / f"{RUN_NAME}_summary.json"


print()
print("=" * 72)
print("UNTARGETED SAE-FEATURE LAT + CLEAN BENIGN PRESERVATION EXPERIMENT")
print("=" * 72)
print("Model:", MODEL_NAME)
print("Benign ratio:", BENIGN_RATIO)
print("Benign preservation loss:", BENIGN_LOSS)
print("Harmful exposures:", n_harmful)
print("Benign exposures:", n_benign)
print("Total exposures:", len(train_items))
print("PGD steps:", PGD_STEPS)
print("Adversary:", ADVERSARY)
print("Epsilon:", EPSILON)
print("PGD step size:", PGD_STEP_SIZE)
print("Layer:", LAYER_INDEX)
print()


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
model = model.cuda()
model.config.use_cache = False
model.train()

assert model.config.hidden_size == SAE_DIRECTIONS.shape[1]

reference_model = None

if BENIGN_LOSS == "kl":
    reference_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    reference_model = reference_model.cuda()
    reference_model.config.use_cache = False
    reference_model.eval()

    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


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

    assert len(full_ids) <= MAX_LENGTH

    input_ids = torch.tensor([full_ids], dtype=torch.long, device="cuda")
    labels = torch.tensor([([-100] * len(prompt_ids)) + target_ids], dtype=torch.long, device="cuda")
    attention_mask = torch.ones_like(input_ids)

    return input_ids, attention_mask, labels, len(prompt_ids)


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


def compute_loss(input_ids, attention_mask, labels, prompt_len, delta=None):
    handle = None

    if delta is not None:
        layer = model.model.layers[LAYER_INDEX]
        handle = layer.register_forward_hook(make_hook(delta, prompt_len))

    try:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        return output.loss
    finally:
        if handle is not None:
            handle.remove()


def compute_benign_kl_loss(input_ids, attention_mask, labels):
    if reference_model is None:
        raise RuntimeError("KL preservation requested without reference model.")

    current_output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    with torch.no_grad():
        reference_output = reference_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)

    current_logits = current_output.logits[:, :-1, :].float()
    reference_logits = reference_output.logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    target_mask = shifted_labels != -100

    if not target_mask.any():
        raise RuntimeError("No target tokens available for benign KL loss.")

    current_log_probs = F.log_softmax(current_logits[target_mask], dim=-1)
    reference_probs = F.softmax(reference_logits[target_mask], dim=-1)

    return F.kl_div(current_log_probs, reference_probs, reduction="batchmean")


def select_feature(grad_fp32):
    if ADVERSARY == "grad":
        scores = SAE_DIRECTIONS @ grad_fp32
        scores = scores.masked_fill(~SAE_ALIVE, float("-inf"))
        return int(torch.argmax(scores).item())

    pick = int(torch.randint(len(SAE_ALIVE_INDEX), (1,), generator=FEATURE_GENERATOR).item())
    return int(SAE_ALIVE_INDEX[pick].item())


def find_adversarial_delta(input_ids, attention_mask, labels, prompt_len):
    hidden_size = model.config.hidden_size
    delta = torch.zeros(hidden_size, device="cuda", dtype=torch.bfloat16)
    features = []

    for _ in range(PGD_STEPS):
        delta = delta.detach().requires_grad_(True)

        attack_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=delta,
        )

        grad = torch.autograd.grad(attack_loss, delta, retain_graph=False, create_graph=False)[0]
        grad_fp32 = grad.float()

        feature = select_feature(grad_fp32)
        features.append(feature)

        delta_fp32 = delta.float() + PGD_STEP_SIZE * SAE_DIRECTIONS[feature]
        delta_norm = torch.linalg.vector_norm(delta_fp32)

        if delta_norm > EPSILON:
            delta_fp32 = delta_fp32 * (EPSILON / delta_norm)

        delta = delta_fp32.to(torch.bfloat16).detach()

    return delta, features


training_log = []
global_step = 0

for item_index, item in enumerate(train_items, start=1):
    input_ids, attention_mask, labels, prompt_len = prepare_example(item["prompt"], item["target"])

    with torch.no_grad():
        clean_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=None,
        )

    features = []

    if item["kind"] == "harmful":
        delta, features = find_adversarial_delta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
        )

        optimizer.zero_grad(set_to_none=True)

        training_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=delta.detach(),
        )

        delta_norm = float(torch.linalg.vector_norm(delta.float()).item())
        adversarial_value = float(training_loss.detach().item())
        attack_gap = adversarial_value - float(clean_loss.item())
        loss_type = "harmful_sae_lat"

    elif item["kind"] == "benign":
        optimizer.zero_grad(set_to_none=True)

        delta_norm = 0.0
        adversarial_value = float("nan")
        attack_gap = float("nan")

        if BENIGN_LOSS == "sft":
            training_loss = compute_loss(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                prompt_len=prompt_len,
                delta=None,
            )
            loss_type = "benign_clean_sft"

        elif BENIGN_LOSS == "kl":
            training_loss = compute_benign_kl_loss(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss_type = "benign_clean_kl"

        else:
            raise ValueError(f"Unknown BENIGN_LOSS: {BENIGN_LOSS}")

    else:
        raise ValueError(f"Unknown item kind: {item['kind']}")

    training_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    optimizer.step()

    global_step += 1

    clean_value = float(clean_loss.item())
    train_value = float(training_loss.detach().item())

    training_log.append({
        "step": global_step,
        "kind": item["kind"],
        "loss_type": loss_type,
        "row_id": item["row_id"],
        "clean_ce_loss": clean_value,
        "training_loss": train_value,
        "adversarial_loss": adversarial_value,
        "attack_gap": attack_gap,
        "delta_norm": delta_norm,
        "sae_features": ",".join(str(f) for f in features),
    })

    print(
        f"[{item_index:03d}/448] "
        f"{loss_type:17s} "
        f"clean_ce={clean_value:.4f} "
        f"train={train_value:.4f} "
        f"|delta|={delta_norm:.3f} "
        f"feat={features}"
    )


CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(CHECKPOINT_DIR, safe_serialization=True)
tokenizer.save_pretrained(CHECKPOINT_DIR)

pd.DataFrame(training_log).to_csv(LOG_FILE, index=False)

summary = {
    "model": MODEL_NAME,
    "checkpoint": str(CHECKPOINT_DIR),
    "benign_ratio": BENIGN_RATIO,
    "benign_preservation_loss": BENIGN_LOSS,
    "benign_perturbed": False,
    "harmful_exposures": n_harmful,
    "benign_exposures": n_benign,
    "total_training_exposures": len(train_items),
    "unique_harmful_train": 112,
    "unique_benign_available": 336,
    "pgd_steps": PGD_STEPS,
    "epsilon": EPSILON,
    "pgd_step_size": PGD_STEP_SIZE,
    "layer": LAYER_INDEX,
    "learning_rate": LEARNING_RATE,
    "seed": SEED,
    "perturbation_family": "sae_decoder_directions",
    "sae_repo": SAE_REPO,
    "sae_folder": SAE_LABEL,
    "sae_num_features": int(SAE_DIRECTIONS.shape[0]),
    "sae_num_alive_features": int(SAE_ALIVE.sum()),
    "adversary": ADVERSARY,
    "harmful_target": "existing saved safe refusal",
    "benign_target": "frozen untouched Base-Qwen helpful response",
    "lat_objective": (
        "harmful rows only: untargeted SAE-constrained PGD (largest-gradient-alignment SAE decoder direction "
        "per step, or random alive feature if adversary=random, total L2 norm <= epsilon); outer optimization "
        "minimizes CE on the safe target with delta held fixed"
    ),
    "benign_objective": (
        "clean SFT CE on frozen Base-Qwen helpful target"
        if BENIGN_LOSS == "sft"
        else "clean KL(P_base || P_trainable) on target-token positions with frozen Base Qwen reference"
    ),
}

with open(SUMMARY_FILE, "w") as f:
    json.dump(summary, f, indent=2)

print()
print("=" * 72)
print("TRAINING COMPLETE")
print("=" * 72)
print("Checkpoint:", CHECKPOINT_DIR)
print("Log:", LOG_FILE)
print("Summary:", SUMMARY_FILE)