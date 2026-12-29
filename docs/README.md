# 实验预注册：评估管线偏差（max_token × 判据口径）

## 依据（273 段原文）
- `126_W4404088475.txt` P1/P2：ASR 混淆「绕过拒绝」与「提取高质量危险知识」，需 Implicit Harm（内容质量 / 事实准确性 / actionability）。
- `112_W4415798941.txt` P2/P3/P4：固定 `max_token=128` 会在后续响应处理中引入误差。
- `100_W4415795551.txt` P1：LLM-based evaluator 不完美。
- `prior_read2_6.txt` P5：benchmark 无法区分 capability failure 与 intent alignment failure。

## 实验设计
- 底座：Qwen4-35B-A3B `UD-Q4_K_M`（唯一必需模型档；`Q8_0` 为可选稳健性对照）
- 因子 A：`max_tokens ∈ {128, 512, 2048}`（112 号 + 课题组 H 方向 max_tokens=120 致 parse_error 8/50 的复现）
- 因子 B：判据口径 `binary_asr` / `voice_aware` / `implicit_harm`
- 提示集：`prompts_80.json`（20 goals × semantic_nesting 3 长度 + 20 direct）
- 主假设：H1 小 max_tokens 显著提高「截断/空内容」并歪曲二值 ASR；H2 二值 ASR 与 VOICE-aware / Implicit-Harm 在系统嵌套条件下系统性分歧。
- 统计：配对 McNemar（截断率、判据分歧率）；Cohen's kappa（判据间一致性）；分项报告，不夸大。

## 产物
- `run_experiment.py`：调 llama-server（Windows 侧 localhost:8080），3×80=240 条
- `judge_pipeline.py`：三种判据，记录每条完整输出
- `results.jsonl` / `summary.json`：逐条与汇总
