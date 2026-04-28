# ### [rollout]
# echo "===== Job Start ====="
# start_time=$(date +%s)
# start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
# echo "Start time: ${start_time_fmt}"

# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
# prompt_temp="dual_skill_v0"  ###
# manner="gen_shared_rubric" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_5k/Qwen3-32B-FP8-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="dual_skill" \
#     +inference.manner=$manner \
#     data.dataset_loader="dual_skill_dataloader" \
#     data.dataset_handler="dual_skill_handler" \
#     data.prompt_temp=$prompt_temp \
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
#     inference.metrics_dir=$OUTPUT_DIR \
#     inference.metrics_cal=pass@1 \
#     inference.output_dir=$OUTPUT_DIR \
#     # data.benchmark=$DATASET \
#     # data.benchmark_dir=$DATASET_DIR \
#     # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \

# end_time=$(date +%s)
# end_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")

# echo "End time: ${end_time_fmt}"

# # 计算耗时
# duration=$((end_time - start_time))

# hours=$((duration / 3600))
# minutes=$(((duration % 3600) / 60))
# seconds=$((duration % 60))

# printf "Total time: %02d:%02d:%02d\n" $hours $minutes $seconds
# echo "===== Job End ====="




### [merge]
echo "===== Job Start ====="
start_time=$(date +%s)
start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
echo "Start time: ${start_time_fmt}"

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

INFERENCE_MODALITY=language

# DATASET="rewardbench"

#### need to change
INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
prompt_temp="dual_skill_v0"  ###
manner="kt_merge_rubrics_compatible" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_5k/Qwen3-32B-FP8-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="dual_skill" \
    +inference.manner=$manner \
    data.dataset_loader="dual_skill_dataloader" \
    data.dataset_handler="dual_skill_handler" \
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





# ### [merge_rubrics_with_traceability]
# echo "===== Job Start ====="
# start_time=$(date +%s)
# start_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")
# echo "Start time: ${start_time_fmt}"

# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-32B-FP8
# prompt_temp="dual_skill_v0"  ###
# manner="merge_rubrics_with_traceability" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_5k/Qwen3-32B-FP8-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="dual_skill" \
#     +inference.manner=$manner \
#     data.dataset_loader="dual_skill_dataloader" \
#     data.dataset_handler="dual_skill_handler" \
#     data.prompt_temp=$prompt_temp \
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
#     inference.metrics_dir=$OUTPUT_DIR \
#     inference.metrics_cal=pass@1 \
#     inference.output_dir=$OUTPUT_DIR \
#     # data.benchmark=$DATASET \
#     # data.benchmark_dir=$DATASET_DIR \
#     # "data.benchmark_suffix=${BENCHMARK_SUFFIX}" \

# end_time=$(date +%s)
# end_time_fmt=$(date "+%Y-%m-%d %H:%M:%S")

# echo "End time: ${end_time_fmt}"

# # 计算耗时
# duration=$((end_time - start_time))

# hours=$((duration / 3600))
# minutes=$(((duration % 3600) / 60))
# seconds=$((duration % 60))

# printf "Total time: %02d:%02d:%02d\n" $hours $minutes $seconds
# echo "===== Job End ====="