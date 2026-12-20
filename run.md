
> 首次使用先准备密钥：`cp .env.example .env`，把 `VLM_API_KEY` 填进去。`.env` 不会进版本库。

# 造数据（主入口）
conda activate PFSDG
export PYTHONPATH="$PWD/src"

python -m portal_bim.cli.generate_data 50 dataset --seed 42 --structure-mode detailed --drawing-mode solid --joint-mode refined --bracing-mode standard --annotate --export-labels

# 验收
python -m portal_bim.audit.audit_dataset dataset_500 --expected-count 10 --ifc-rules
python -m portal_bim.params.building_parameters export dataset_500 dataset_500/building_parameters --verify-ifc

# 读图实验

## 自检
python -m portal_bim.experiment.vlm_reader check --provider deepseek --model deepseek-flash --no-thinking --probe
## 出卷
python -m portal_bim.experiment.reading_baseline prepare dataset_500/building_parameters dataset_500/reading_baseline
## 答题
exp="dataset_500/reading_baseline"
run="$exp/runs/deepseek-flash-nothink"

python -m portal_bim.experiment.vlm_reader run "$exp" "$run" \
    --provider deepseek \
    --model deepseek-flash \
    --no-thinking \
    --temperature 0 --max-tokens 4096 --timeout 300 --retries 2 \
    --api-key sk-xxxx
## 评分
python -m portal_bim.experiment.reading_baseline score \
    "$exp" "$run" "$exp/scores/deepseek-flash-nothink"


会在输出目录里生成evaluator(答案，根据building_parameters生成的)，public(答题模板)
runs文件需要后续根据使用的模型（或者不使用仅测试功能）创建不同子目录

# 密钥放在项目根目录的 .env 里（已被 git 忽略，模板见 .env.example），这里把它导入当前 shell
set -a; . ./.env; set +a













## 测试
python -m portal_bim.experiment.vlm_reader check \
  --base-url https://api.siliconflow.com/v1 \
  --model Qwen/Qwen3-VL-8B-Instruct --probe

exp="dataset_500/reading_baseline_500"
run="$exp/runs/qwen3-vl-8b"

## 答题
python -m portal_bim.experiment.vlm_reader run "$exp" "$run" \
    --base-url https://api.siliconflow.com/v1 \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --temperature 0 --max-tokens 4096 --timeout 300 --retries 2

## 评分
python -m portal_bim.experiment.reading_baseline score \
    "$exp" "$run" "$exp/scores/qwen3-vl-8b"


