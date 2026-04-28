#!/usr/bin/env bash
set -e

export CUDA_VISIBLE_DEVICES=0,1,2,3
### [gen_skill]
### 这个是写给我自己看的，不要管
###TODO: 1. 一个一个多步的异步生成还没有写vllm 推理的 2. 多轮推理保险只支持pass@1，pass@n 需要check

echo "===== Job Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

export OPENAI_API_KEY="sk-1JG67J8GdZe4TiKisFZmTKmdzGYtxNzIkhgmqM0vEH28i3i0"

INFERENCE_MODALITY=language
DATASET="rewardbench"

INFERENCE_MODEL=${INFERENCE_MODEL:-gpt-4o-mini}
OPENAI_BASE_URL=${OPENAI_BASE_URL:-https://poloai.top/v1/}
DATASET_FILE=${DATASET_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/split_1k_first_3parts_merged.jsonl}
### 这个文件里面只有一行，有一个rubric 键值对，其为merged 完的rubric
MERGED_RUBRIC_FILE=${MERGED_RUBRIC_FILE:-/data/hqp/GRM/grm_rubric_data/dataset/manual_top7_merged_rubric.jsonl}

prompt_temp="dual_skill_v0"
manner="gen_skill"
metrics=grm_metrics
temperature=0.0

# workers 是样本级 API 并发数；api_request_workers 是单个 batch 内的请求并发数。
API_WORKERS=${API_WORKERS:-32}
API_REQUEST_WORKERS=${API_REQUEST_WORKERS:-16}
REWARD_WORKERS=${REWARD_WORKERS:-4}
BATCH_SIZE=${BATCH_SIZE:-16}
MAX_TOKENS=${MAX_TOKENS:-8192}

### 多轮配置
AGENT_LOOP=${AGENT_LOOP:-multi_turn}
AGENT_LOOP_CONCURRENCY=${AGENT_LOOP_CONCURRENCY:-16}
INTERACTION_NAME=${INTERACTION_NAME:-dual_skill_generation}
MAX_TURNS=${MAX_TURNS:-10}

### 判别式模型配置
USE_POLICY_RESPONSE_REWARD_GATE=${USE_POLICY_RESPONSE_REWARD_GATE:-true}
REWARD_GATE_MARGIN=${REWARD_GATE_MARGIN:-0.0}
COMPARE_POLICY_SKILL_AGAINST_BASELINE_RESPONSE=${COMPARE_POLICY_SKILL_AGAINST_BASELINE_RESPONSE:-false}
RANKING_MODEL=${RANKING_MODEL:-/data/hqp/download/model/Skywork-Reward-Llama-3.1-8B-v0.2}
RANKING_MODEL_MODALITY=${RANKING_MODEL_MODALITY:-language}
TRAIN_MODEL=${TRAIN_MODEL:-seqcls}

START_RAY_FOR_REWARD=${START_RAY_FOR_REWARD:-true}
REWARD_RAY_ADDRESS=${REWARD_RAY_ADDRESS:-auto}
RAY_PORT=${RAY_PORT:-6379}
RAY_NUM_GPUS=${RAY_NUM_GPUS:-$REWARD_WORKERS}

OUTPUT_DIR=${OUTPUT_DIR:-/data/hqp/GRM/grm_rubric_save/dual_skill/gen_skill/skywork_split_3k_top7_merged_rubric/${INFERENCE_MODEL}-${prompt_temp}-prompt-pass_1-tp${temperature}/}
SKILL_STORE_DIR=${SKILL_STORE_DIR:-${OUTPUT_DIR}/skill_store}


echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "SKILL_STORE_DIR=${SKILL_STORE_DIR}"
echo "OPENAI_BASE_URL=${OPENAI_BASE_URL}"
echo "INFERENCE_MODEL=${INFERENCE_MODEL}"
echo "AGENT_LOOP=${AGENT_LOOP}"
echo "USE_POLICY_RESPONSE_REWARD_GATE=${USE_POLICY_RESPONSE_REWARD_GATE}"
echo "COMPARE_POLICY_SKILL_AGAINST_BASELINE_RESPONSE=${COMPARE_POLICY_SKILL_AGAINST_BASELINE_RESPONSE}"
echo "REWARD_WORKERS=${REWARD_WORKERS}"
echo "RANKING_MODEL=${RANKING_MODEL}"
echo "REWARD_RAY_ADDRESS=${REWARD_RAY_ADDRESS}"

export OPENAI_BASE_URL
export GRM_API_MODEL=$INFERENCE_MODEL

RAY_STARTED_BY_SCRIPT=0
if [[ "${USE_POLICY_RESPONSE_REWARD_GATE}" == "true" && "${START_RAY_FOR_REWARD}" == "true" ]]; then
    if ray status >/dev/null 2>&1; then
        echo "[info] Ray is already running; reuse it for reward model."
    else
        echo "[info] Starting Ray for reward model..."
        ray start --head --port=$RAY_PORT --num-gpus=$RAY_NUM_GPUS
        RAY_STARTED_BY_SCRIPT=1
    fi
fi

cleanup() {
    if [[ "$RAY_STARTED_BY_SCRIPT" == "1" ]]; then
        echo "[info] Stopping Ray started by this script..."
        ray stop --force
    fi
}
trap cleanup EXIT

python src/grm_rubric/main_grm.py \
    inference=api \
    inference.pipeline="dual_skill" \
    +inference.manner=$manner \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
    data.dataset_file=$DATASET_FILE \
    +data.merged_rubric_file=$MERGED_RUBRIC_FILE \
    inference.metrics=$metrics \
    inference.core.workers=$API_WORKERS \
    inference.core.reward_workers=$REWARD_WORKERS \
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
    inference.core.use_policy_response_reward_gate=$USE_POLICY_RESPONSE_REWARD_GATE \
    inference.core.reward_gate_margin=$REWARD_GATE_MARGIN \
    +inference.core.compare_policy_skill_against_baseline_response=$COMPARE_POLICY_SKILL_AGAINST_BASELINE_RESPONSE \
    inference.core.ranking_model=$RANKING_MODEL \
    inference.core.ranking_model_modality=$RANKING_MODEL_MODALITY \
    inference.core.train_model=$TRAIN_MODEL \
    inference.core.reward_ray_address=$REWARD_RAY_ADDRESS \
    +inference.core.skill_store_dir=$SKILL_STORE_DIR \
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
