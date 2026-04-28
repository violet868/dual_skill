
#!/usr/bin/env bash
set -e


### [merge]
echo "===== Job Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

# API 模式不需要 CUDA_VISIBLE_DEVICES 和 ray start。
# OPENAI_API_KEY 建议在运行脚本前设置，不要写进脚本里。

if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "ERROR: please export OPENAI_API_KEY before running this script."
    exit 1
fi

INFERENCE_MODALITY=language
DATASET="rewardbench"

# 默认使用 poloai 文档示例中的 gpt-4o；需要换模型时用 INFERENCE_MODEL=xxx 覆盖。
INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}
DATASET_FILE=/data/hqp/GRM/grm_rubric_data/benchmark/rewardbench/rewardbench.jsonl

prompt_temp="fennec_v0"
metrics=grm_metrics
temperature=0.0

# workers 是样本级 API 并发数；api_request_workers 是单个 batch 内的请求并发数。
API_WORKERS=${API_WORKERS:-8}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-4}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_TOKENS=${MAX_TOKENS:-4096}
AGENT_LOOP=${AGENT_LOOP:-null}
AGENT_LOOP_CONCURRENCY=${AGENT_LOOP_CONCURRENCY:-8}
INTERACTION_NAME=${INTERACTION_NAME:-skill_generation}
MAX_TURNS=${MAX_TURNS:-3}

OUTPUT_DIR="/data/hqp/GRM/grm_rubric_save/rewardbench/${INFERENCE_MODEL}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"
echo "AGENT_LOOP=${AGENT_LOOP}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="grm" \
    data.dataset_loader="grm_dataloader" \
    data.dataset_handler="grm_handler" \
    data.dataset_file=$DATASET_FILE \
    inference.metrics=$metrics \
    inference.core.workers=$API_WORKERS \
    inference.core.batch_size=$BATCH_SIZE \
    inference.core.api_request_workers=$API_REQUEST_WORKERS \
    inference.core.temperature=$temperature \
    inference.core.max_tokens=$MAX_TOKENS \
    inference.core.inference_model=$INFERENCE_MODEL \
    inference.core.inference_model_modality=$INFERENCE_MODALITY \
    inference.core.agent_loop=$AGENT_LOOP \
    inference.core.agent_loop_concurrency=$AGENT_LOOP_CONCURRENCY \
    inference.core.interaction_name=$INTERACTION_NAME \
    inference.core.max_turns=$MAX_TURNS \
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