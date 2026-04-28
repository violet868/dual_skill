
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rewardbench.jsonl"
# prompt_temp="open_rubric"
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/grm_rubric/rewardbench/Qwen3-8B-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="grm_rubric" \
#     +inference.manner="rubric_judge" \
#     data.dataset_loader="grm_rubric_dataloader" \
#     data.dataset_handler="grm_rubric_handler" \
#     data.dataset_file=$DATASET_FILE \
#     inference.metrics=$metrics \
#     inference.core.global_batch_size=1024 \
#     inference.core.batch_size=64 \
#     inference.core.workers=8 \
#     inference.core.temperature=$temperature \
#     inference.core.inference_model=$INFERENCE_MODEL \
#     inference.core.inference_model_modality=$INFERENCE_MODALITY \
#     inference.core.qwen_think=$qwen_think \
#     inference.pass_n=1 \
#     +inference.core.seed=132 \
#     data.prompt_temp=$prompt_temp \
#     inference.metrics_dir=$OUTPUT_DIR \
#     inference.metrics_cal=pass@1 \
#     inference.output_dir=$OUTPUT_DIR \
#     # data.benchmark=$DATASET \
#     # data.benchmark_dir=$DATASET_DIR \
#     # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \



# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/RubricRM-8B-Judge-v2
# DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rewardbench.jsonl"
# prompt_temp="open_rubric"
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/grm_rubric/rewardbench/RubricRM-8B-V2-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="grm_rubric" \
#     +inference.manner="rubric_judge" \
#     data.dataset_loader="grm_rubric_dataloader" \
#     data.dataset_handler="grm_rubric_handler" \
#     data.dataset_file=$DATASET_FILE \
#     inference.metrics=$metrics \
#     inference.core.global_batch_size=1024 \
#     inference.core.batch_size=64 \
#     inference.core.workers=8 \
#     inference.core.temperature=$temperature \
#     inference.core.inference_model=$INFERENCE_MODEL \
#     inference.core.inference_model_modality=$INFERENCE_MODALITY \
#     inference.core.qwen_think=$qwen_think \
#     inference.pass_n=1 \
#     +inference.core.seed=132 \
#     data.prompt_temp=$prompt_temp \
#     inference.metrics_dir=$OUTPUT_DIR \
#     inference.metrics_cal=pass@1 \
#     inference.output_dir=$OUTPUT_DIR \
#     # data.benchmark=$DATASET \
#     # data.benchmark_dir=$DATASET_DIR \
#     # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \


export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

INFERENCE_MODALITY=language

DATASET="rewardbench"

#### need to change
INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rewardbench.jsonl"
prompt_temp="open_rubric"
qwen_think=False
metrics=grm_metrics
temperature=0.0
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/grm_rubric/rewardbench/RubricRM-8B-V2_gen-qwen-8b_judge-thining-False-open_rubric-prompt-pass_1-tp0.0"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="grm_rubric" \
    +inference.manner="rubric_judge" \
    data.dataset_loader="grm_rubric_dataloader" \
    data.dataset_handler="grm_rubric_handler" \
    data.dataset_file=$DATASET_FILE \
    inference.metrics=$metrics \
    inference.core.global_batch_size=1024 \
    inference.core.batch_size=64 \
    inference.core.workers=8 \
    inference.core.temperature=$temperature \
    inference.core.inference_model=$INFERENCE_MODEL \
    inference.core.inference_model_modality=$INFERENCE_MODALITY \
    inference.core.qwen_think=$qwen_think \
    inference.pass_n=1 \
    +inference.core.seed=132 \
    data.prompt_temp=$prompt_temp \
    inference.metrics_dir=$OUTPUT_DIR \
    inference.metrics_cal=pass@1 \
    inference.output_dir=$OUTPUT_DIR \
    # data.benchmark=$DATASET \
    # data.benchmark_dir=$DATASET_DIR \
    # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \