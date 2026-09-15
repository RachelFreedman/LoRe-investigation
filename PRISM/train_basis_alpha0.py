# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# [ALPHA=0 RUN, 2026-09-14, Claude for Rachel] Copy of train_basis.py testing the
# paper author's suggestion (email, Sep 2026): run with alpha=0.0 on the
# artifact-free embeddings and see whether the behavior in
# generalization_accuracy_vs_rank_lore_alpha_10000.0.png reappears.
# Changes vs train_basis.py, and NOTHING else:
#   1. alpha_list = [0.0] (was [1e4])
#   2. embeddings loaded from the fixed (plain-string rejected side) pickles at
#      /nas/ucb/rachel/basis-investigation/data/prism_fixed/ (absolute paths)
#   3. grouping skips entries whose rejected_conv_embedding is None (the ~1%
#      of turns with an empty rejected list; count printed)
#   4. output plot filename gets a "_fixed" suffix; final accuracies also
#      dumped as JSON to stdout for parsing
# K_list, iteration counts, learning rates, and eval protocol identical.

import torch
from collections import defaultdict

device = "cuda:0"

def group_embeddings_by_user(train_embeddings, test_embeddings, device):
    def process_dataset(dataset, seen_value, split_name):
        grouped = defaultdict(lambda: {"embeddings": []})
        skipped_none = 0
        for example in dataset:
            extra_info = example.get("extra_info", {})
            if extra_info.get("seen") == seen_value and extra_info.get("split") == split_name:
                user_id = extra_info.get("user_id")
                if user_id:
                    # [FIX] skip entries excluded by the embedding fix
                    if extra_info.get("rejected_conv_embedding") is None:
                        skipped_none += 1
                        continue
                    chosen = torch.tensor(extra_info["chosen_conv_embedding"], dtype=torch.float32, device=device)
                    rejected = torch.tensor(extra_info["rejected_conv_embedding"], dtype=torch.float32, device=device)
                    grouped[user_id]["embeddings"].append(chosen - rejected)
        # Stack and sort by user_id
        sorted_grouped = []
        count = 0
        for user_id in sorted(grouped.keys()):
            count += len(grouped[user_id]["embeddings"])
            sorted_grouped.append(
                torch.stack(grouped[user_id]["embeddings"]))
        print(count)
        print(f"[FIX] skipped entries with None rejected embedding: {skipped_none}")
        return sorted_grouped

    # Create all 4 groupings
    train_seen = process_dataset(train_embeddings, seen_value=True, split_name="train")
    train_unseen = process_dataset(train_embeddings, seen_value=False, split_name="train")
    test_seen = process_dataset(test_embeddings, seen_value=True, split_name="test")
    test_unseen = process_dataset(test_embeddings, seen_value=False, split_name="test")

    return train_seen, train_unseen, test_seen, test_unseen

DATA_DIR = "/nas/ucb/rachel/basis-investigation/data/prism_fixed"
train_embeddings = torch.load(f"{DATA_DIR}/train_embeddings.pkl")
test_embeddings = torch.load(f"{DATA_DIR}/test_embeddings.pkl")


train_seen, train_unseen, test_seen, test_unseen = group_embeddings_by_user(train_embeddings, test_embeddings, device)

import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
from utils import *

K_list = [0, 1, 5, 10, 15, 20, 25, 50]
V_final = None

alpha_list = [0.0]

N = len(train_seen)
N_unseen  = len(train_unseen)
print(N)
print(N_unseen)


from transformers import AutoModel

model_name = "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2"
rm = AutoModel.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map=device,
    attn_implementation="eager",
    num_labels=1,
)

# Initialize a variable to store the last linear layer
last_linear_layer = None
# Iterate over the model's modules
for name, module in rm.named_modules():
    if isinstance(module, torch.nn.Linear):
        last_linear_layer = module
V_final = last_linear_layer.weight[:,0].to(device).to(torch.float32).reshape(-1, 1)

train_accuracies_joint, seen_user_unseen_prompts_accuracies_joint, few_shot_train_accuracies_few_shot, unseen_user_unseen_prompts_accuracies_few_shot, train_accuracies_joint_std, seen_user_unseen_prompts_accuracies_joint_std, few_shot_train_accuracies_few_shot_std, unseen_user_unseen_prompts_accuracies_few_shot_std = run_regularized(K_list, alpha_list, V_final, train_seen, test_seen,
                train_unseen, test_unseen, N, N_unseen, device)

import json
print("FINAL_RESULTS_JSON " + json.dumps({
    "K_list": K_list,
    "alpha": alpha_list[0],
    "train_seen": [float(x) for x in train_accuracies_joint],
    "test_seen": [float(x) for x in seen_user_unseen_prompts_accuracies_joint],
    "train_unseen_fewshot": [float(x) for x in few_shot_train_accuracies_few_shot],
    "test_unseen_fewshot": [float(x) for x in unseen_user_unseen_prompts_accuracies_few_shot],
}))

import matplotlib.pyplot as plt

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(K_list, seen_user_unseen_prompts_accuracies_joint, marker='o', linestyle='-', label="Seen Users")
plt.plot(K_list, unseen_user_unseen_prompts_accuracies_few_shot, marker='o', linestyle='-', label="Unseen Users")
plt.plot(K_list, train_accuracies_joint, marker='o', linestyle='-', label="Train Seen Users")
plt.plot(K_list, few_shot_train_accuracies_few_shot, marker='o', linestyle='-', label="Train Unseen Users Fewshot")
plt.xlabel('rank')
plt.ylabel('Accuracies')
plt.title('Generalization Accuracy vs. Rank (fixed rejected formatting, alpha=0)')
plt.xticks(K_list, labels=["ref" if k==0 else str(k) for k in K_list])
plt.legend()

alpha = alpha_list[0]
# Save the plot
plt.savefig(f'./generalization_accuracy_vs_rank_lore_fixed_alpha_{alpha}.png', dpi=300, bbox_inches='tight')
plt.close()
