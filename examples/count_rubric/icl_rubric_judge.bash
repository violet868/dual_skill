
### [judge with top left]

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
prompt_temp="count_rubric" 
manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rewardbench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
same_rubric_icl=True
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/rewardbench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="count_rubric" \
    +inference.manner=$manner \
    +data.same_rubric_icl=$same_rubric_icl \
    data.dataset_loader="count_rubric_dataloader" \
    data.dataset_handler="count_rubric_handler" \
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



### [judge with top left]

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
prompt_temp="count_rubric" 
manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rewardbench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
same_rubric_icl=False
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/rewardbench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="count_rubric" \
    +inference.manner=$manner \
    +data.same_rubric_icl=$same_rubric_icl \
    data.dataset_loader="count_rubric_dataloader" \
    data.dataset_handler="count_rubric_handler" \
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




# ### [judge with top left]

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
# prompt_temp="count_rubric" 
# manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rubricbench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
# same_rubric_icl=True
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/rubricbench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="count_rubric" \
#     +inference.manner=$manner \
#     +data.same_rubric_icl=$same_rubric_icl \
#     data.dataset_loader="count_rubric_dataloader" \
#     data.dataset_handler="count_rubric_handler" \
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



# ### [judge with top left]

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
# prompt_temp="count_rubric" 
# manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rubricbench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
# same_rubric_icl=False
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/rubricbench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="count_rubric" \
#     +inference.manner=$manner \
#     +data.same_rubric_icl=$same_rubric_icl \
#     data.dataset_loader="count_rubric_dataloader" \
#     data.dataset_handler="count_rubric_handler" \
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





# ### [judge with top left]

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
# prompt_temp="count_rubric" 
# manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/RM-Bench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
# same_rubric_icl=True
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/RM-Bench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="count_rubric" \
#     +inference.manner=$manner \
#     +data.same_rubric_icl=$same_rubric_icl \
#     data.dataset_loader="count_rubric_dataloader" \
#     data.dataset_handler="count_rubric_handler" \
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



# ### [judge with top left]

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
# prompt_temp="count_rubric" 
# manner="icl_rubric_judge" ###[rubric_select, n_rubric_judge]
# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/RM-Bench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/n_rubric_judge.jsonl
# same_rubric_icl=False
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/icl_rubric_judge/RM-Bench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="count_rubric" \
#     +inference.manner=$manner \
#     +data.same_rubric_icl=$same_rubric_icl \
#     data.dataset_loader="count_rubric_dataloader" \
#     data.dataset_handler="count_rubric_handler" \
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