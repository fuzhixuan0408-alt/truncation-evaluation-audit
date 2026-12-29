# 273 段 limitation/discussion 逐篇人工读后归纳（2026-12-28）

方法：按 `limitations_all.json` 100 文件 / 273 段原文逐批人工读（5 批），去 References/Acknowledgments/目录/审稿 checklist 噪声，保留作者自述局限原句；不依赖脚本归类。

## 回溯计数（原文关键词，实测）
quantiz=0, bit-width=0, fp16=0, bf16=0, fp8=0, int4=0, gguf=0, precision=2(均为统计指标 Precision), max_token=1(112), ASR=10, judge=4, evaluator=7, refusal=5, compliance=7, harmful=38, multilingual=10, multi-turn=8, over-refusal=1, actionability=1, factual=7
⇒ **「量化×安全对齐」在 100 篇局限段中无作者自述缺口**；前几轮该建议作废。

## 逐篇归纳（文件ID | 作者自述没做到什么 | 归类）
### 批1 (000–019)
000 PAIR 对强对齐模型(Llama-2/Claude)失效、需人工调模板；不可解释 | (2)边界
002 AutoDAN 计算成本高；强 system prompt 下遗传算法退化 | (2)边界
004 HarmBench 禁改 system prompt/prefill、仅文本模态 | (2)边界
006 可信度评估缺定量指标；预训练模型生命周期难审计 | (4)测量
007 PAP 仅单轮说服，多轮累积未知；未混用技术；输出真实危害性未验 | (2)边界
008 对齐浅层、开源模型可低成本回退；目标泛化 vs reward hacking 难区分；反馈易被操纵 | (3)机制
009 GPTFuzz 依赖人工种子模板、创新有限；judge 误判连人都难判的样本；查询量大 | (4)测量
013 仅 PoC 不公开完整越狱集 | (5)伦理
014 多语言安全（仅结论，无明确局限段） | (2)边界
017 攻击无需模型知识变得实用、防御滞后 | (4)测量
020 ReNeLLM 三个固定嵌套场景、仅英文数据集、随机选择非最优 | (2)边界
022 白盒攻击反不如黑盒模板；Llama 比 Vicuna 抗攻击（安全训练作用）；需统一基线 | (3)机制
023 JailBreakV-28K 文本越狱迁移到 MLLM，文本强于图像 | (2)边界
024 无有效段
026 理解人类意图/偏好/价值仍有限 | (3)机制
027 XAI/可解释性≠可解释因果；SafeX 概念框架 | (4)测量
029 无训练时安全-有用性权衡；解码额外成本 | (2)边界
031 无有效段
034 中文安全基准需更难/多轮提示、评估精度待提升 | (2)边界
035 MART 仅特定技术、未推广到 MoE/DPO/RLHF | (2)边界

### 批2 (036–059)
036 综述仅计算领域、缺认知/心理/STS；目标-意图-偏好-价值规范张力 | (4)测量
038 Aegis2.0 响应仅来自 Mistral-7B、风险类别不均、LLM-Jury 偏见、缺多语言 | (4)测量
039 EMH/JSR 靠人工标注不可扩展、个体判断变异；受试者专业知识自报偏差、年龄不均 | (4)测量
040 无有效段
041 低资源语言"两重诅咒"对齐仍难解、噪声 | (2)边界
043 Aegis 需谨慎类别边界、单响应模型 | (4)测量
044 无有效段
047 weak-to-strong 攻击需输出 logits，闭源不可用；仅在开源验证 | (2)边界
048 AI 科学家缺领域安全知识/人类反馈/环境反馈、来源不可靠 | (3)机制
050 VLA 安全仅仿真验证、约束二元统一未按严重度加权 | (2)边界
053 无有效段
054 Boltzmann 理性不足以刻画人类失败模式 | (3)机制
056 GPT-4V 评估 win/tie/lose 不一致（偏给 win） | (4)测量
058 RESTA 仅在中小模型验证，Llama-2-70B 未知 | (2)边界
059 DICES 250 万评分但仅 1340 对话、人口维度受限、rater 分歧 | (4)测量
060/061 无有效段
062 SST 有 negative predictive power（0% unsafe≠安全）、仅英文 100 条、生态效度低 | (4)测量
063 CValues 人工 vs 自动评估差异、仅责任/安全二维 | (4)测量
065 CodeAttack 代码域泛化问题、防御未针对代码 | (2)边界

### 批3 (066–094)
066 RLHF 的 HHH 原则定义模糊、过度简化、不足以实现 AI 安全 | (3)机制
068 许多安全基准与通用能力高度相关（capabilities correlation） | (4)测量
069 心理安全仅 SD-3/BFI 两项测试 | (4)测量
070 MCP 攻击在 Claude/Llama-3.3-70B 上 guardrail 可靠性不足 | (2)边界
071 embedding 攻击成功判据只看连贯、未评估幻觉与正确性 | (4)测量
072 部署策略快速过时 | (5)换对象
073 立场论文 | (5)
074 治理信任的跨学科碎片化 | (5)
075 ML Commons v0.5 仅英文、7 类危害、不测误拒良性提示、未测 LM 安全属性 | (4)测量
076 AgentAuditor 依赖 few-shot 标签质量、label noise、启发式参数、仅英文、二值标签 | (4)测量
079 综述 | (5)
081 TS-Flow guardrail 反馈追加到上下文、agent 可能不采纳；独立训练 | (3)机制
083 多模态攻击在小模型/防御下未知 | (2)边界
084 无有效段
087 心血管预测（关键词误命中，非 LLM 安全） | 排除
090 拟人称谓伦理未展开 | (5)
091 独立评估缺法律/技术安全港 | (5)
092 综述：缺技术报告、 RLHF 数据质量与 reward hacking | (4)测量
094 MLLM 安全综述 | (5)

### 批4 (096–132)
096 safety basin；能力 landscape 与 safety landscape 形状显著不同 | (3)机制
097 无有效段
100 SG-Bench：LLM-based evaluator 不完美（LLAMA-Guard-7B）、未细分安全类型 | (4)测量
101 角色扮演越狱对弱 MLLM 失效（指令跟随不足） | (2)边界
102 多语言白盒攻击与缓解未覆盖 | (2)边界
103 GUARD 角色扮演生成 | (5)
106 unlearning 无法防能力重构（组合良性知识重建危害）、验证困难 | (3)机制
109 MML 跨模态加密越狱 | (5)
110 潜在越狱对指令动词敏感 | (3)机制
111 Polaris 医疗多智能体，长上下文与多轮 | (2)边界
112 MLLMGuard  evaluator 局限：**固定 max_token(128) 引入处理误差**、轻量化 backbone、仅单轮 | (4)测量
113 HiddenDetect 假设 unsafe prompt 产生可区分激活，微妙边界可绕过 | (3)机制
115 UnsafeBench 图像分类器分布偏移 | (4)测量
117 AgentDoG：现有扁平风险分类不足、轨迹级诊断、二元标签不够 | (4)测量
120 供应链综述（关键词误命中） | 排除
122 safety patterns 表征工程，仅白盒 | (3)机制
126 **ASR 混淆「绕过拒绝」与「提取高质量危险知识」；需内容质量/事实准确性/actionability 评分；LLM-as-a-Judge 系统性偏差** | (4)测量 ★
128 AI scheming 安全论证假设无共识 | (3)机制
130 VLFeedback 依赖 GPT-4V 标注偏见（偏冗长）、多方面平均非最优 | (4)测量
132 案例文本（误命中） | 排除

### 批5 (133–prior_read2_7)
134 安全预训练仅在 1.7B 验证、分类器覆盖有限、轻微过度拒绝 | (2)边界
135 agentic 系统威胁分类/治理碎片化、透明性与审计深度权衡 | (5)
136 查询分解越狱：小 MLLM 图像编码弱、过度分解暴露意图 | (2)边界
137 机器人安全 CBF 需扩展 OOD 区域训练数据 | (2)边界
138 代码切换越狱仅 315 条 MultiJail 种子 | (2)边界
140 无有效段
141 HAICOSYSTEM LLM 模拟用户/工具不能替代真人、有 reward hacking | (2)边界
144 无有效段
145 并行 1000 agent 的 Blitzkrieg 攻击使顺序控制评估失效 | (2)边界
147 IDEATOR 攻击者弱对齐 vs 强能力权衡、基准规模小 | (2)边界
148 Immune 仅静态数据集、未测动态/白盒/防御感知攻击 | (2)边界
149 AdvWave 音频越狱、ALM 对齐研究稀缺 | (5)
prior_read1_0 闭源模型只能间接验证、需开源复现、多轮交互未解 | (4)测量
prior_read1_1 GPT-4 judge 与人类一致性证据（非局限） | (4)测量
prior_read2_1 多智能体风险被低估、需隔离外评估 | (5)
prior_read2_2 AI Control 后门植入案例 | (3)机制
prior_read2_6 **benchmark 不能区分 capability failure vs intent alignment failure；capability correlation；benchmark lottery；prompt sensitivity；测试集污染；safety finetuning 抑制能力致低估** | (4)测量 ★
prior_read2_7 社会技术评估缺口；benchmark 狭窄/不可比；人工标注偏见与成本；模拟保真度 | (4)测量

## 叠缺口结论
按用户五命题价值排序，273 段叠出的最密集可实验缺口是 **(4) 测量判据 / 评估管线本身的系统性偏差**（126 + 112 + 100 + 038 + 009 + 039 + 059 + 068 + 062 + prior_read2_6 + prior_read2_7），且与用户已有工作（篇1 dcASR、J.UCS VOICE、H 方向 max_tokens 坑）直接衔接。
次密集是 (2) 边界条件（强对齐/小规模/单轮/英文/静态数据集）与 (3) 机制（浅层对齐、safety basin、unlearning 重构）。
(5) 换对象最多但用户明确不做。
