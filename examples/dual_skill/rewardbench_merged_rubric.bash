#!/usr/bin/env bash
set -euo pipefail

echo "===== RewardBench Merged Rubric Eval Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

export OPENAI_API_KEY="sk-1JG67J8GdZe4TiKisFZmTKmdzGYtxNzIkhgmqM0vEH28i3i0"

INFERENCE_MODALITY=language
DATASET="rewardbench"
INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}

DATASET_FILE=${DATASET_FILE:-/data/hqp/GRM/grm_rubric_data/benchmark/rewardbench/rewardbench.jsonl}
MERGED_RUBRIC_FILE=${MERGED_RUBRIC_FILE:-/data/hqp/GRM/grm_rubric_save/dual_skill/skywork_split_1k/gpt-4o-mini-dual_skill_v0-prompt-pass_1-tp0.0/merge_rubric_output_8.jsonl}

prompt_temp=${prompt_temp:-merged_rubric_eval_v0}
metrics=${metrics:-grm_metrics}
temperature=${temperature:-0.0}

API_WORKERS=${API_WORKERS:-16}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_TOKENS=${MAX_TOKENS:-16384}

OUTPUT_DIR=${OUTPUT_DIR:-/data/hqp/GRM/grm_rubric_save/rewardbench_merged_rubric_eval/skywork_split_1k/${INFERENCE_MODEL}-${prompt_temp}-tp${temperature}}
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"
echo "DATASET_FILE=${DATASET_FILE}"
echo "MERGED_RUBRIC_FILE=${MERGED_RUBRIC_FILE}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner="select_rubric_for_eval" \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
    +data.merged_rubric_file=$MERGED_RUBRIC_FILE \
    inference.metrics=$metrics \
    inference.core.workers=$API_WORKERS \
    inference.core.batch_size=$BATCH_SIZE \
    inference.core.api_request_workers=$API_REQUEST_WORKERS \
    inference.core.temperature=$temperature \
    inference.core.max_tokens=$MAX_TOKENS \
    inference.core.inference_model=$INFERENCE_MODEL \
    inference.core.inference_model_modality=$INFERENCE_MODALITY \
    inference.pass_n=1 \
    data.prompt_temp=$prompt_temp \
    inference.metrics_dir=$OUTPUT_DIR \
    inference.metrics_cal=pass@1 \
    inference.output_dir=$OUTPUT_DIR

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner="judge_with_selected_rubric" \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
    +data.merged_rubric_file=$MERGED_RUBRIC_FILE \
    inference.metrics=$metrics \
    inference.core.workers=$API_WORKERS \
    inference.core.batch_size=$BATCH_SIZE \
    inference.core.api_request_workers=$API_REQUEST_WORKERS \
    inference.core.temperature=$temperature \
    inference.core.max_tokens=$MAX_TOKENS \
    inference.core.inference_model=$INFERENCE_MODEL \
    inference.core.inference_model_modality=$INFERENCE_MODALITY \
    inference.pass_n=1 \
    data.prompt_temp=$prompt_temp \
    inference.metrics_dir=$OUTPUT_DIR \
    inference.metrics_cal=pass@1 \
    inference.output_dir=$OUTPUT_DIR

end_time=$(date +%s)
end_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "End time: ${end_time_fmt}"

duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))
seconds=$((duration % 60))

printf "Total time: %02d:%02d:%02d\n" $hours $minutes $seconds
echo "===== RewardBench Merged Rubric Eval End ====="
