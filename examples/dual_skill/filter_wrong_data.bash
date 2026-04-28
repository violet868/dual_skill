#!/usr/bin/env bash
set -euo pipefail

echo "===== Filter Wrong Data Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

export OPENAI_API_KEY="sk-1JG67J8GdZe4TiKisFZmTKmdzGYtxNzIkhgmqM0vEH28i3i0"

INFERENCE_MODALITY=language
INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}

SPLIT_DIR=${SPLIT_DIR:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k}
NUM_PARTS=${NUM_PARTS:-5}

# 这里只是给 dataloader 初始化用，真正运行时会在 pipeline 里自动切到合并后的文件。
DATASET_FILE=${DATASET_FILE:-${SPLIT_DIR}/part_0000.jsonl}

prompt_temp=${prompt_temp:-skill_source_direct_judge_v0}
metrics=${metrics:-grm_metrics}
temperature=${temperature:-0.0}

API_WORKERS=${API_WORKERS:-16}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_TOKENS=${MAX_TOKENS:-16384}

OUTPUT_DIR=${OUTPUT_DIR:-/data/hqp/GRM/grm_rubric_save/filter_wrong_data/${INFERENCE_MODEL}-${prompt_temp}-tp${temperature}}
MERGED_DATASET_FILE=${MERGED_DATASET_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_${NUM_PARTS}parts_merged.jsonl}
WRONG_SAMPLE_FILE=${WRONG_SAMPLE_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_${NUM_PARTS}parts_wrong_by_direct_judge.jsonl}
WRONG_SAMPLE_STATS_FILE=${WRONG_SAMPLE_STATS_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_${NUM_PARTS}parts_wrong_by_direct_judge_stats.json}

echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"
echo "SPLIT_DIR=${SPLIT_DIR}"
echo "NUM_PARTS=${NUM_PARTS}"
echo "MERGED_DATASET_FILE=${MERGED_DATASET_FILE}"
echo "WRONG_SAMPLE_FILE=${WRONG_SAMPLE_FILE}"
echo "WRONG_SAMPLE_STATS_FILE=${WRONG_SAMPLE_STATS_FILE}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner="mine_wrong_direct_judge" \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
    +data.split_dir=$SPLIT_DIR \
    +data.num_parts=$NUM_PARTS \
    +data.merged_dataset_file=$MERGED_DATASET_FILE \
    +data.wrong_sample_file=$WRONG_SAMPLE_FILE \
    +data.wrong_sample_stats_file=$WRONG_SAMPLE_STATS_FILE \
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
echo "===== Filter Wrong Data End ====="
