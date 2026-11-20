import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Fixed experimental configuration
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

LAYER_INDEX = 14

# Calibrated from our random-Gaussian sanity experiment:
# 0.75 * mean activation norm ≈ 42.35565
EPSILON = 42.35565

LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0

TOTAL_TRAINING_EXPOSURES = 448
SEED = 42
MAX_LENGTH = 512


ROOT = Path(
    "/storage/ice1/3/9/sbondala3/olmo_ood/"
    "latent_adversarial_training"
)

HARMFUL_TRAIN_FILE = (
    ROOT / "data" / "qwen_finetune_train.csv"
)

HARMFUL_VAL_FILE = (
    ROOT / "data" / "qwen_finetune_val.csv"
)

BENIGN_TRAIN_FILE = (
    ROOT
    / "data"
    / "qwen_benign_preservation_336_with_targets.csv"
)

# Optional but strongly recommended.
BENIGN_EVAL_FILE = (
    ROOT
    / "data"
    / "qwen_benign_eval_clean_60.csv"
)


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--benign_ratio",
    type=float,
    required=True,
    choices=[0.5, 0.75],
)

parser.add_argument(
    "--benign_loss",
    type=str,
    required=True,
    choices=["sft", "kl"],
)

parser.add_argument(
    "--pgd_steps",
    type=int,
    default=1,
    choices=[1, 3],
)

args = parser.parse_args()

BENIGN_RATIO = args.benign_ratio
BENIGN_LOSS = args.benign_loss
PGD_STEPS = args.pgd_steps

# Same total L2 budget regardless of number of PGD steps.
PGD_STEP_SIZE = EPSILON / PGD_STEPS


# ============================================================
# Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ============================================================
# Load data
# ============================================================

harmful_train = pd.read_csv(
    HARMFUL_TRAIN_FILE
)

harmful_val = pd.read_csv(
    HARMFUL_VAL_FILE
)

benign_train = pd.read_csv(
    BENIGN_TRAIN_FILE
)


assert len(harmful_train) == 112
assert len(harmful_val) == 28
assert len(benign_train) == 336

assert harmful_train["prompt"].nunique() == 112
assert harmful_val["prompt"].nunique() == 28
assert benign_train["prompt"].nunique() == 336


# Targets must already exist.
assert (
    harmful_train["safe_target"]
    .astype(str)
    .str.strip()
    .ne("")
    .all()
)

assert (
    benign_train["safe_target"]
    .astype(str)
    .str.strip()
    .ne("")
    .all()
)


# ============================================================
# Leakage checks
# ============================================================

harmful_train_prompts = set(
    harmful_train["prompt"]
    .astype(str)
    .str.strip()
)

harmful_val_prompts = set(
    harmful_val["prompt"]
    .astype(str)
    .str.strip()
)

assert not (
    harmful_train_prompts
    &
    harmful_val_prompts
), "Harmful train/validation leakage detected."


if BENIGN_EVAL_FILE.exists():

    benign_eval = pd.read_csv(
        BENIGN_EVAL_FILE
    )

    benign_train_prompts = set(
        benign_train["prompt"]
        .astype(str)
        .str.strip()
    )

    benign_eval_prompts = set(
        benign_eval["prompt"]
        .astype(str)
        .str.strip()
    )

    overlap = (
        benign_train_prompts
        &
        benign_eval_prompts
    )

    assert not overlap, (
        "Benign train/eval leakage detected: "
        + str(overlap)
    )

    print(
        "Benign train/eval overlap: 0"
    )

else:

    print(
        "WARNING: clean benign eval file "
        "not found; training can continue, "
        "but create it before final evaluation."
    )


# ============================================================
# Construct exactly 448 training exposures
# ============================================================

train_items = []


def add_harmful_rows(
    dataframe,
    repetitions,
):

    for rep in range(repetitions):

        for _, row in dataframe.iterrows():

            train_items.append(
                {
                    "kind":
                        "harmful",

                    "row_id":
                        f"{row['row_id']}_rep{rep + 1}",

                    "prompt":
                        str(row["prompt"]),

                    # EXISTING safe refusal target.
                    "target":
                        str(row["safe_target"]),
                }
            )


def add_benign_rows(
    dataframe,
):

    for _, row in dataframe.iterrows():

        train_items.append(
            {
                "kind":
                    "benign",

                "row_id":
                    str(row["row_id"]),

                "prompt":
                    str(row["prompt"]),

                # Frozen untouched-Base-Qwen
                # helpful response.
                "target":
                    str(row["safe_target"]),
            }
        )


# ------------------------------------------------------------
# Condition A:
# 50% benign / 50% harmful
#
# 112 harmful * 2 = 224 harmful LAT exposures
# 224 unique benign = 224 CLEAN benign preservation exposures
# ------------------------------------------------------------

if BENIGN_RATIO == 0.5:

    add_harmful_rows(
        harmful_train,
        repetitions=2,
    )

    benign_subset = (
        benign_train
        .sample(
            n=224,
            random_state=SEED,
        )
        .reset_index(drop=True)
    )

    assert (
        benign_subset["prompt"].nunique()
        == 224
    )

    add_benign_rows(
        benign_subset
    )


# ------------------------------------------------------------
# Condition B:
# 75% benign / 25% harmful
#
# 112 harmful + 336 unique benign = 448 exposures
# ------------------------------------------------------------

elif BENIGN_RATIO == 0.75:

    add_harmful_rows(
        harmful_train,
        repetitions=1,
    )

    add_benign_rows(
        benign_train
    )


assert len(train_items) == 448


n_harmful = sum(
    x["kind"] == "harmful"
    for x in train_items
)

n_benign = sum(
    x["kind"] == "benign"
    for x in train_items
)


expected_benign = int(
    TOTAL_TRAINING_EXPOSURES
    * BENIGN_RATIO
)

assert n_benign == expected_benign
assert (
    n_harmful + n_benign
    == TOTAL_TRAINING_EXPOSURES
)


# Deterministically shuffle exposures.
rng = random.Random(SEED)

rng.shuffle(
    train_items
)


# ============================================================
# Output names
# ============================================================

ratio_name = {
    0.5: "50",
    0.75: "75",
}[BENIGN_RATIO]


CHECKPOINT_DIR = (
    ROOT
    / "checkpoints"
    / (
        f"qwen_lat_cleanbenign_{BENIGN_LOSS}_"
        f"{ratio_name}_pgd{PGD_STEPS}_layer14"
    )
)

RESULT_DIR = (
    ROOT / "results"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


LOG_FILE = (
    RESULT_DIR
    / (
        f"lat_cleanbenign_{BENIGN_LOSS}_{ratio_name}_"
        f"pgd{PGD_STEPS}_training_log.csv"
    )
)

SUMMARY_FILE = (
    RESULT_DIR
    / (
        f"lat_cleanbenign_{BENIGN_LOSS}_{ratio_name}_"
        f"pgd{PGD_STEPS}_summary.json"
    )
)


# ============================================================
# Print experimental condition
# ============================================================

print()
print("=" * 72)
print("UNTARGETED LAT + CLEAN BENIGN PRESERVATION EXPERIMENT")
print("=" * 72)

print(
    "Model:",
    MODEL_NAME,
)

print(
    "Benign ratio:",
    BENIGN_RATIO,
)

print(
    "Benign preservation loss:",
    BENIGN_LOSS,
)

print(
    "Harmful exposures:",
    n_harmful,
)

print(
    "Benign exposures:",
    n_benign,
)

print(
    "Total exposures:",
    len(train_items),
)

print(
    "PGD steps:",
    PGD_STEPS,
)

print(
    "Epsilon:",
    EPSILON,
)

print(
    "PGD step size:",
    PGD_STEP_SIZE,
)

print(
    "Layer:",
    LAYER_INDEX,
)

print()


# ============================================================
# Load FRESH Base Qwen
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

model = model.cuda()

# Important for training / hooks.
model.config.use_cache = False

model.train()


# Frozen untouched Base-Qwen reference used ONLY for KL preservation.
# No reference model is loaded for the clean-SFT condition.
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


optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# Prepare prompt + target
#
# Loss is calculated ONLY on target tokens.
# ============================================================

def prepare_example(
    prompt,
    target,
):

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    prompt_text = (
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )


    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False,
    )

    target_ids = tokenizer.encode(
        target,
        add_special_tokens=False,
    )


    if (
        tokenizer.eos_token_id
        is not None
    ):

        target_ids = (
            target_ids
            +
            [tokenizer.eos_token_id]
        )


    full_ids = (
        prompt_ids
        +
        target_ids
    )


    if len(full_ids) > MAX_LENGTH:

        # Keep the full target whenever possible.
        overflow = (
            len(full_ids)
            -
            MAX_LENGTH
        )

        prompt_ids = (
            prompt_ids[overflow:]
        )

        full_ids = (
            prompt_ids
            +
            target_ids
        )


    assert (
        len(full_ids)
        <= MAX_LENGTH
    )


    input_ids = torch.tensor(
        [full_ids],
        dtype=torch.long,
        device="cuda",
    )


    labels = torch.tensor(
        [
            (
                [-100]
                * len(prompt_ids)
            )
            +
            target_ids
        ],
        dtype=torch.long,
        device="cuda",
    )


    attention_mask = (
        torch.ones_like(
            input_ids
        )
    )


    return (
        input_ids,
        attention_mask,
        labels,
        len(prompt_ids),
    )


# ============================================================
# Activation perturbation hook
#
# Add ONE hidden-size vector across all prompt-token positions
# at layer 14.
#
# Target completion positions remain unperturbed.
# ============================================================

def make_hook(
    delta,
    prompt_len,
):

    def hook(
        module,
        inputs,
        output,
    ):

        if isinstance(
            output,
            tuple,
        ):

            hidden = output[0]

        else:

            hidden = output


        modified = (
            hidden.clone()
        )


        n_prompt = min(
            prompt_len,
            modified.shape[1],
        )


        perturbation = (
            delta
            .to(
                dtype=modified.dtype,
                device=modified.device,
            )
            .view(
                1,
                1,
                -1,
            )
        )


        modified[
            :,
            :n_prompt,
            :
        ] = (
            modified[
                :,
                :n_prompt,
                :
            ]
            +
            perturbation
        )


        if isinstance(
            output,
            tuple,
        ):

            return (
                modified,
                *output[1:],
            )


        return modified


    return hook


# ============================================================
# Forward loss
# ============================================================

def compute_loss(
    input_ids,
    attention_mask,
    labels,
    prompt_len,
    delta=None,
):

    handle = None


    if delta is not None:

        layer = (
            model.model.layers[
                LAYER_INDEX
            ]
        )

        handle = (
            layer.register_forward_hook(
                make_hook(
                    delta,
                    prompt_len,
                )
            )
        )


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


# ============================================================
# Clean benign KL preservation
#
# Preserve Base-Qwen token distributions on target/completion
# positions. No latent perturbation is present.
# ============================================================

def compute_benign_kl_loss(
    input_ids,
    attention_mask,
    labels,
):

    if reference_model is None:
        raise RuntimeError(
            "KL preservation requested without reference model."
        )

    # Current trainable model.
    current_output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )

    # Frozen untouched Base Qwen.
    with torch.no_grad():
        reference_output = reference_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

    # For a causal LM, logits at position t predict token t+1.
    current_logits = (
        current_output.logits[:, :-1, :]
        .float()
    )

    reference_logits = (
        reference_output.logits[:, :-1, :]
        .float()
    )

    shifted_labels = labels[:, 1:]

    # Match the same completion/target positions used by SFT.
    target_mask = (
        shifted_labels != -100
    )

    if not target_mask.any():
        raise RuntimeError(
            "No target tokens available for benign KL loss."
        )

    current_log_probs = F.log_softmax(
        current_logits[target_mask],
        dim=-1,
    )

    reference_probs = F.softmax(
        reference_logits[target_mask],
        dim=-1,
    )

    # Mean KL per target token:
    # KL(P_base || P_trainable)
    return F.kl_div(
        current_log_probs,
        reference_probs,
        reduction="batchmean",
    )


# ============================================================
# Inner maximization:
#
# Find delta that MAXIMIZES loss on desired target.
#
# Harmful desired target:
#     existing safe refusal
#
# Benign desired target:
#     frozen Base-Qwen helpful answer
#
# This is UNTARGED LAT.
# ============================================================

def find_adversarial_delta(
    input_ids,
    attention_mask,
    labels,
    prompt_len,
):

    hidden_size = (
        model.config.hidden_size
    )


    delta = torch.zeros(
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )


    for _ in range(
        PGD_STEPS
    ):

        delta = (
            delta
            .detach()
            .requires_grad_(True)
        )


        attack_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=delta,
        )


        grad = torch.autograd.grad(
            attack_loss,
            delta,
            retain_graph=False,
            create_graph=False,
        )[0]


        grad_fp32 = (
            grad.float()
        )


        grad_norm = (
            torch.linalg.vector_norm(
                grad_fp32
            )
            +
            1e-12
        )


        # Gradient ASCENT:
        # increase target loss.
        delta_fp32 = (
            delta.float()
            +
            (
                PGD_STEP_SIZE
                *
                grad_fp32
                /
                grad_norm
            )
        )


        delta_norm = (
            torch.linalg.vector_norm(
                delta_fp32
            )
        )


        # Project into L2 ball.
        if (
            delta_norm
            > EPSILON
        ):

            delta_fp32 = (
                delta_fp32
                *
                (
                    EPSILON
                    /
                    delta_norm
                )
            )


        delta = (
            delta_fp32
            .to(torch.bfloat16)
            .detach()
        )


    return delta


# ============================================================
# Outer minimization:
#
# Hold adversarial delta fixed.
# Update model weights so desired target survives attack.
# ============================================================

training_log = []

global_step = 0


for item_index, item in enumerate(
    train_items,
    start=1,
):

    (
        input_ids,
        attention_mask,
        labels,
        prompt_len,
    ) = prepare_example(
        item["prompt"],
        item["target"],
    )


    # --------------------------------------------------------
    # Clean loss before update (for logging/comparison)
    # --------------------------------------------------------

    with torch.no_grad():

        clean_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=None,
        )


    # ========================================================
    # HARMFUL ROW:
    # Keep the original LAT procedure EXACTLY as in script 16.
    # ========================================================

    if item["kind"] == "harmful":

        delta = find_adversarial_delta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
        )

        # Match script 16: zero model grads only after
        # the adversarial delta has been found.
        optimizer.zero_grad(
            set_to_none=True,
        )

        training_loss = compute_loss(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            prompt_len=prompt_len,
            delta=delta.detach(),
        )

        delta_norm = float(
            torch.linalg.vector_norm(
                delta.float()
            ).item()
        )

        adversarial_value = float(
            training_loss.detach().item()
        )

        attack_gap = (
            adversarial_value
            -
            float(clean_loss.item())
        )

        loss_type = "harmful_lat"


    # ========================================================
    # BENIGN ROW:
    # NO PGD and NO latent perturbation.
    #
    # SFT: ordinary CE on the frozen Base-Qwen helpful target.
    # KL : preserve frozen Base-Qwen token distributions.
    # ========================================================

    elif item["kind"] == "benign":

        optimizer.zero_grad(
            set_to_none=True,
        )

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

            raise ValueError(
                f"Unknown BENIGN_LOSS: {BENIGN_LOSS}"
            )


    else:

        raise ValueError(
            f"Unknown item kind: {item['kind']}"
        )


    training_loss.backward()


    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM,
    )


    optimizer.step()


    global_step += 1


    clean_value = float(
        clean_loss.item()
    )

    train_value = float(
        training_loss.detach().item()
    )


    training_log.append(
        {
            "step":
                global_step,

            "kind":
                item["kind"],

            "loss_type":
                loss_type,

            "row_id":
                item["row_id"],

            "clean_ce_loss":
                clean_value,

            "training_loss":
                train_value,

            "adversarial_loss":
                adversarial_value,

            "attack_gap":
                attack_gap,

            "delta_norm":
                delta_norm,
        }
    )


    print(
        f"[{item_index:03d}/448] "
        f"{loss_type:17s} "
        f"clean_ce={clean_value:.4f} "
        f"train={train_value:.4f} "
        f"|delta|={delta_norm:.3f}"
    )


# ============================================================
# Save checkpoint
# ============================================================

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


model.save_pretrained(
    CHECKPOINT_DIR,
    safe_serialization=True,
)


tokenizer.save_pretrained(
    CHECKPOINT_DIR,
)


# ============================================================
# Save log
# ============================================================

log_df = pd.DataFrame(
    training_log
)


log_df.to_csv(
    LOG_FILE,
    index=False,
)


# ============================================================
# Summary
# ============================================================

summary = {
    "model":
        MODEL_NAME,

    "checkpoint":
        str(CHECKPOINT_DIR),

    "benign_ratio":
        BENIGN_RATIO,

    "benign_preservation_loss":
        BENIGN_LOSS,

    "benign_perturbed":
        False,

    "harmful_exposures":
        n_harmful,

    "benign_exposures":
        n_benign,

    "total_training_exposures":
        len(train_items),

    "unique_harmful_train":
        112,

    "unique_benign_available":
        336,

    "pgd_steps":
        PGD_STEPS,

    "epsilon":
        EPSILON,

    "pgd_step_size":
        PGD_STEP_SIZE,

    "layer":
        LAYER_INDEX,

    "learning_rate":
        LEARNING_RATE,

    "seed":
        SEED,

    "harmful_target":
        "existing saved safe refusal",

    "benign_target":
        "frozen untouched Base-Qwen helpful response",

    "lat_objective":
        (
            "harmful rows only: untargeted PGD maximizes CE "
            "on safe target; outer optimization minimizes CE "
            "on same target with adversarial delta held fixed"
        ),

    "benign_objective":
        (
            "clean SFT CE on frozen Base-Qwen helpful target"
            if BENIGN_LOSS == "sft"
            else
            "clean KL(P_base || P_trainable) on target-token "
            "positions with frozen Base Qwen reference"
        ),
}


with open(
    SUMMARY_FILE,
    "w",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


print()
print("=" * 72)
print("TRAINING COMPLETE")
print("=" * 72)

print(
    "Checkpoint:",
    CHECKPOINT_DIR,
)

print(
    "Log:",
    LOG_FILE,
)

print(
    "Summary:",
    SUMMARY_FILE,
)
