# Requires transformers>=4.51.0
# Requires sentence-transformers>=2.7.0

from sentence_transformers import SentenceTransformer
import json
import torch
import numpy as np
from collections import defaultdict

input_json = "/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/grm_rubric/rubricbench/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_gen.jsonl"

rubric_list = []
with open(input_json, "r") as fin:
    for line in fin:
        item = json.loads(line)
        item_rubric_list = [
            r.strip() for r in item["rubric_list"][0].split("\n")
            if r.strip()
        ]
        rubric_list.extend(item_rubric_list)

print("len rubric: ", len(rubric_list))

# Load the model
# model = SentenceTransformer("/workspace/mnt/lxb_work/hqp_work/models/Qwen3-Embedding-4B")

# We recommend enabling flash_attention_2 for better acceleration and memory saving,
# together with setting `padding_side` to "left":
model = SentenceTransformer(
    "/workspace/mnt/lxb_work/hqp_work/models/Qwen3-Embedding-4B",
    model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto", "torch_dtype": torch.bfloat16},
    tokenizer_kwargs={"padding_side": "left"},
)

# The queries and documents to embed

# Encode the queries and documents. Note that queries benefit from using a prompt
# Here we use the prompt called "query" stored under `model.prompts`, but you can
# also pass your own prompt via the `prompt` argument
# query_embeddings = model.encode(queries, prompt_name="query")
rubric_embeddings = model.encode(rubric_list[0:2000], batch_size=64, show_progress_bar=True)
print("embedding done!!!")
# print(query_embeddings)

import hdbscan

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=8,
    min_samples=3,
    metric="euclidean",
    cluster_selection_method="eom"
)

labels = clusterer.fit_predict(rubric_embeddings)
num_clusters = len(set(labels))
print(set(labels))
print(num_clusters)
print(labels)

unique, counts = np.unique(labels, return_counts=True)

for u, c in zip(unique, counts):
    print(f"cluster {u}: {c}")

print("num clusters:", len(unique))

id2rubriclist = dict()
for index in range(len(labels)):
    if labels[index] not in id2rubriclist:
        id2rubriclist[labels[index]] = [rubric_list[index]]
    else:
        id2rubriclist[labels[index]].append(rubric_list[index])
print(id2rubriclist)