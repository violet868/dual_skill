# ###[rollout]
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
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="kt_merge_skill_v1"  ###
# manner="gen_direct_judge" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits_1k/split_0.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_1k/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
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



# ###[extract skills]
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
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="kt_merge_skill_v1"  ###
# manner="extract_skill" ###[gen_rubric, gen_judge, gen_direct_judge, extract_skill, merge_skill, gen_policy_with_skill, gen_reward_with_skill]
# skill_type="reward"
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits_1k/split_0.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_1k/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="dual_skill" \
#     +inference.manner=$manner \
#     +data.skill_type=$skill_type \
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



# ### [merge skills]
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
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="kt_merge_skill_v1"  ###
# manner="kt_merge_skill" ###[gen_rubric, gen_judge, gen_direct_judge, extract_skill, merge_skill, gen_policy_with_skill, gen_reward_with_skill]
# skill_type="reward"
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits_1k/split_0.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_1k/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="dual_skill" \
#     +inference.manner=$manner \
#     +data.skill_type=$skill_type \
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


# ###[rollout without skill]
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
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="kt_merge_skill_v1"  ### [kt_merge_skill_v0、 kt_merge_skill_with_skill_v0]
# manner="gen_direct_judge" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rewardbench.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/rewardbench/skywork_split_0_1k/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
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


###[rollout with skill]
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
INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
prompt_temp="kt_merge_skill_with_skill_v1"  ### [kt_merge_skill、 kt_merge_skill_with_skill_v0]
manner="gen_direct_judge" ###[gen_rubric, gen_judge, gen_direct_judge ,extract_skills, merge_skills, gen_policy_with_skills, gen_reward_with_skills]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rewardbench.jsonl
qwen_think=False
metrics=grm_metrics
temperature=0.0
merge_skill_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/skywork_split_0_1k/qwen3-8b-thining-False-kt_merge_skill_v1-prompt-pass_1-tp0.0/merge_skill_reward/merge_skill_output_8.jsonl
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/dual_skill/rewardbench/skywork_split_0_1k/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="dual_skill" \
    +inference.manner=$manner \
    +data.merge_skill_file=$merge_skill_file \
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
