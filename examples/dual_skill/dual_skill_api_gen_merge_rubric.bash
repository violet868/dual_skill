#!/usr/bin/env bash
set -e


### [gen_shared_rubric]
echo "===== Job Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"



INFERENCE_MODALITY=language
DATASET="rewardbench"

# 默认使用 poloai 文档示例中的 gpt-4o；需要换模型时用 INFERENCE_MODEL=xxx 覆盖。
### [gpt-4o-mini]
export OPENAI_API_KEY="sk-1JG67J8GdZe4TiKisFZmTKmdzGYtxNzIkhgmqM0vEH28i3i0"
INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
### [gpt-5-mini-2025-08-07]
# export OPENAI_API_KEY="sk-mq5feSljcQ9SACz6QS80ydaWcWtHO5i3AJIfznJ5YGAYCnDS"
# INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-5-mini-2025-08-07}

OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}
# 这里的 3k 数据默认指 split_1k 的前三个 part 预先合并后的文件。
DATASET_FILE=${DATASET_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_3parts_merged.jsonl}

prompt_temp="dual_skill_v0"
manner="gen_shared_rubric"
metrics=grm_metrics
temperature=0.0

# workers 是样本级 API 并发数；api_request_workers 是单个 batch 内的请求并发数。
API_WORKERS=${API_WORKERS:-16}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_TOKENS=${MAX_TOKENS:-16384}

OUTPUT_DIR=${OUTPUT_DIR:-/data/hqp/GRM/grm_rubric_save/dual_skill/skywork_split_3k/${INFERENCE_MODEL}-${prompt_temp}-prompt-pass_1-tp${temperature}/}
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner=$manner \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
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

# 计算耗时
duration=$((end_time - start_time))

hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))
seconds=$((duration % 60))

printf "Total time: %02d:%02d:%02d\n" $hours $minutes $seconds
echo "===== Job End ====="



### [merge]
echo "===== Job Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

# export OPENAI_API_KEY="sk-1JG67J8GdZe4TiKisFZmTKmdzGYtxNzIkhgmqM0vEH28i3i0"

INFERENCE_MODALITY=language
DATASET="rewardbench"

# 默认使用 poloai 文档示例中的 gpt-4o；需要换模型时用 INFERENCE_MODEL=xxx 覆盖。
# INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}
DATASET_FILE=${DATASET_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_3parts_merged.jsonl}

manner="kt_merge_rubrics"
prompt_temp="dual_skill_v0"
metrics=grm_metrics
temperature=0.0

# workers 是样本级 API 并发数；api_request_workers 是单个 batch 内的请求并发数。
API_WORKERS=${API_WORKERS:-16}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-8}
BATCH_SIZE=${BATCH_SIZE:-8}
MAX_TOKENS=${MAX_TOKENS:-16384}

OUTPUT_DIR=${OUTPUT_DIR:-/data/hqp/GRM/grm_rubric_save/dual_skill/skywork_split_3k/${INFERENCE_MODEL}-${prompt_temp}-prompt-pass_1-tp${temperature}/}
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner=$manner \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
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

# 计算耗时
duration=$((end_time - start_time))

hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))
seconds=$((duration % 60))

printf "Total time: %02d:%02d:%02d\n" $hours $minutes $seconds
echo "===== Job End ====="
