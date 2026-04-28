### [judge w/o top left]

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
manner="rubric_based_select_icl_judge" ###[rubric_select, n_rubric_judge]
DATASET_FILE=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-data/benchmark/language/rubricbench.jsonl
benchmark_rubric_select_file=/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rubricbench/mr_from_split_0/qwen3-8b-thining-False-count_rubric-prompt-voting-tp0.0/rubric_select.jsonl
rubric_based_select=False
qwen_think=False
metrics=grm_metrics
temperature=0.0
#### need to change model
OUTPUT_DIR="/workspace/mnt/lxb_work/hqp_work/GRM/grm_rubric-save/count_rubric/rubric_based_select_icl_judge/rubricbench/mr_from_split_0/qwen3-8b-thining-${qwen_think}-${prompt_temp}-prompt-voting-tp${temperature}/"
echo "OUTPUT_DIR=${OUTPUT_DIR}"

python src/grm_rubric/main_grm.py \
    inference.pipeline="count_rubric" \
    +inference.manner=$manner \
    data.dataset_loader="count_rubric_dataloader" \
    data.dataset_handler="count_rubric_handler" \
    +data.benchmark_rubric_select_file=$benchmark_rubric_select_file \
    +data.rubric_based_select=$rubric_based_select \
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
