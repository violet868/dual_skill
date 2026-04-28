
### [gen query]
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
# prompt_temp="gen_query"  ###[rubric_v0, open_rubric, rubric_v0_contrast]
# manner="gen_query"

# DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rubricbench.jsonl"
# qwen_think=False
# metrics=grm_metrics
# temperature=0.8
# top_p=0.9
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/gen_data/rubricbench/Qwen3-32B-FP8-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}-top${top_p}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="gen_data" \
#     +inference.manner=$manner \
#     data.dataset_loader="gen_data_dataloader" \
#     data.dataset_handler="gen_data_handler" \
#     data.prompt_temp=$prompt_temp \
#     data.dataset_file=$DATASET_FILE \
#     inference.metrics=$metrics \
#     inference.core.global_batch_size=1024 \
#     inference.core.batch_size=64 \
#     inference.core.workers=8 \
#     inference.core.temperature=$temperature \
#     inference.core.top_p=$top_p \
#     inference.core.inference_model=$INFERENCE_MODEL \
#     inference.core.inference_model_modality=$INFERENCE_MODALITY \
#     inference.core.qwen_think=$qwen_think \
#     inference.pass_n=1 \
#     +inference.core.seed=132 \
#     inference.metrics_dir=$OUTPUT_DIR \
#     inference.metrics_cal=pass@1 \
#     inference.output_dir=$OUTPUT_DIR \
#     # data.benchmark=$DATASET \
#     # data.benchmark_dir=$DATASET_DIR \
#     # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \

#### [gen rubric] [qwen3-32b-fp8]
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

INFERENCE_MODALITY=language

# DATASET="rewardbench"

#### need to change
INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
prompt_temp="rubric_v1"  ###[rubric_v0, open_rubric, rubric_v0_contrast]
manner="rubric_gen" ###[rubric_gen, rubric_judge]

DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/Skywork-Reward-Preference-80K-v0.2.jsonl"
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/gen_data/Skywork-Reward-Preference-80K-v0.2/qwen3-32b-fp8_rubricbench_gen_query_sft-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="grm_rubric" \
    +inference.manner=$manner \
    data.dataset_loader="grm_rubric_dataloader" \
    data.dataset_handler="grm_rubric_handler" \
    data.prompt_temp=$prompt_temp \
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
    inference.metrics_dir=$OUTPUT_DIR \
    inference.metrics_cal=pass@1 \
    inference.output_dir=$OUTPUT_DIR \
    # data.benchmark=$DATASET \
    # data.benchmark_dir=$DATASET_DIR \
    # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \

#### [gen judge]
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

INFERENCE_MODALITY=language

# DATASET="rewardbench"

#### need to change
INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
prompt_temp="rubric_v1"  ###[rubric_v0, open_rubric, rubric_v0_contrast]
manner="rubric_judge" ###[rubric_gen, rubric_judge]

DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/Skywork-Reward-Preference-80K-v0.2.jsonl"
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/gen_data/Skywork-Reward-Preference-80K-v0.2/qwen3-32b-fp8_rubricbench_gen_query_sft-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="grm_rubric" \
    +inference.manner=$manner \
    data.dataset_loader="grm_rubric_dataloader" \
    data.dataset_handler="grm_rubric_handler" \
    data.prompt_temp=$prompt_temp \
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
    inference.metrics_dir=$OUTPUT_DIR \
    inference.metrics_cal=pass@1 \
    inference.output_dir=$OUTPUT_DIR \
    # data.benchmark=$DATASET \
    # data.benchmark_dir=$DATASET_DIR \
    # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \