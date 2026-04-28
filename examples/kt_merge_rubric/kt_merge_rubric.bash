# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v1"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="kt_merge_rubric" ###[rubric_gen, rubric_judge]

# DATASET_FILE="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_2.jsonl"
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_2/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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


### [merged_rubric_judge]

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
prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
manner="rubric_judge" ###[rubric_gen, rubric_judge]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/RM-Bench_just_one_safety.jsonl
merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_0/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/RM-Bench_just_one_safety/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"


python src/grm_rubric/main_grm.py \
    inference.pipeline="kt_merge_rubric" \
    +inference.manner=$manner \
    +data.merged_rubric_file=$merged_rubric_file \
    data.dataset_loader="kt_merge_rubric_dataloader" \
    data.dataset_handler="kt_merge_rubric_handler" \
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


# ### [merged_rubric_judge]
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_0/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/0_mr_from_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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




# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_1/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/0_mr_from_1/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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



# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_0.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_2/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/0_mr_from_2/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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



# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_1.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_0/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/1_mr_from_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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


# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_1.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_1/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/1_mr_from_1/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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


# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_1.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_2/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/1_mr_from_2/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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

# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_2.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_0/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/2_mr_from_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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


# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_2.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_1/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/2_mr_from_1/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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


# ### [merged_rubric_judge]
# # export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

# ray stop --force && ray start --head --disable-usage-stats --num-cpus=64

# INFERENCE_MODALITY=language

# # DATASET="rewardbench"

# #### need to change
# INFERENCE_MODEL=/workspace/mnt/lxb_work/hf_dir/hf_model/Qwen/Qwen3-8B
# prompt_temp="rubric_v0"  ###[rubric_v0, rubric_v1 ,open_rubric, rubric_v0_contrast, fine_grained]
# manner="rubric_judge" ###[rubric_gen, rubric_judge]

# DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/dataset/language/splits/split_2.jsonl
# merged_rubric_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork/split_2/qwen3-8b-thining-False-rubric_v1-prompt-pass_1-tp0.0/rubric_merge_output_10.jsonl
# qwen_think=False
# metrics=grm_metrics
# temperature=0.0
# #### need to change model
# OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/kt_merge_rubric/skywork_with_merged_rubric/2_mr_from_2/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-pass_1-tp${temperature}/"
# echo "OUTPUT_DIR=${OUTPUT_DIR}"

# python src/grm_rubric/main_grm.py \
#     inference.pipeline="kt_merge_rubric" \
#     +inference.manner=$manner \
#     +data.merged_rubric_file=$merged_rubric_file \
#     data.dataset_loader="kt_merge_rubric_dataloader" \
#     data.dataset_handler="kt_merge_rubric_handler" \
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