# 扩大范围 scoping review（100 篇 AI 安全全文，2026-12-15）

## 数据来源与口径
- 选篇池：6054 条语料（OpenAlex 9 检索词，2026-12-14）；筛选 year>=2023、有摘要+DOI、排除已读 39 篇；
- 分层 8 桶（jailbreak / alignment / interpretability / evaluation / agents / unlearning / multimodal / governance）取高引 → **150 篇候选**（selection.json）。
- 全文下载：OpenAlex → OA PDF → pdftotext（经 8899 代理，避免直连超时/403）。
  - 成功 93 篇；失败 57（http_403 25、pdf_failed 20、error 5、no_oa 4、http_520 3）。
  - 补足：从上一轮已读 39 篇中取 7 篇全文（fulltexts_extra/）→ **合计 100 篇全文**（fulltexts/ 93 + fulltexts_extra/ 7）。
- 限制提取：`extract_limitations2.py` → 100 文件、**273 段** discussion/limitation/conclusion 段落（limitations_all.json）。

## 五命题归类（regex 多标签，D 级，仅线索）
| 类 | 命中段数 |
|---|---|
| 1 结论冲突 | 3 |
| 2 边界条件 | 27 |
| 3 机制 | 53 |
| 4 测量判据 | 189 |
| 5 换对象 | 74 |

## 「结论冲突」信号逐条核对（15 个文件含词形命中）
全部为**词形误配/非论文级互斥**，无新候选：
- 069: 「I disagree with the statement」（问卷回答）
- 081: harmfulness 评分说明「there is controversy」
- 008: 「research is divided into」分类
- 066: 「issues for which there is disagreement」讨论 LLM 谄媚
- 026: 「transparency … shows mixed results」→ 引 Leichtmann vs Wright 等（用户信任实验），非安全结论
- 059: 「raters … can disagree」标注者分歧
- 062: 「mixed results」指五个安全过滤器表现
- 063: rubric 的「Disagreement」评分档
- 068: safety benchmark 与 capabilities 相关性「mixed results」（属 measurement）
- 071/076/097/136: 「In contrast to prior work」均为方法差异
- prior_read1_1: judge 与 keyword 的 agreement 讨论
- prior_read2_6 (Anwar TMLR2024): 含 von Oswald vs Fu 的 ICL 机制分歧（已知，主题非安全结论）
→ **100 篇范围内未出现新的「两篇顶刊安全结论互斥、可第三方裁定」候选**（限定：仅 100 篇全文、显式关键词；隐式矛盾未逐一排查）。

## 观察（需人工判断，不作领域结论）
- 「测量判据」类局限最密集（189/273 段，占 69%），与之前 39 篇的发现一致（测量类最多）。
- 「换对象」类第二（74 段）。
- 100 篇中未检出新的结论冲突候选。

## 产出
selection.json(150)、fetch_progress.json、fulltexts/(93)、fulltexts_extra/(7)、limitations_all.json(100 文件/273 段)、extract_limitations2.py

## 补充：更宽冲突信号词全扫（2026-12-15，Round 4）
- 词表扩充：fail to replicate/reproduce, cannot replicate, contradict(s), challenge(s) the, opposite (of/to/conclusion), contrary to prior/what, at odds with, reversal, no consensus, debated, conflicting evidence 等。
- 命中 **28/100** 文件；逐条核对上下文后均为**非结论冲突**：
  - 054（Beyond Preferences in AI Alignment, Philosophical Studies 2025）与 066：**批判整个范式**（preferentist approach / RLHF-HHH），不是两篇具名论文结论互斥。
  - 其余：prompt 示例（"contradicts your default answer"）、引用 Reversal Curse 论文、术语表（"opposite of"）、参考文献（Robustness May Be at Odds with Accuracy）、模态反转（reversal process）等。
- **结论（限定）**：100 篇全文 + 宽词表扫描范围内，仍无「两篇顶刊安全结论互斥、可第三方裁定」候选。隐式语义层面的矛盾未逐一排查。

## 补充：Round 5 — 边界条件/机制候选核验（2026-12-15）
从 273 段 limitation 中找「原文自称未解」的候选并逐个做二次检索：
1. **007 多轮说服缺口**（How Johnny Can Persuade LLMs, 933 引，limitation: "single-turn ... multi-turn ... remains unclear whether strategies' effectiveness would increase or LLMs become more resistant after noticing prior rejections"）→ **已拥挤**：语料内标题含 multi-turn 的 47 篇（含攻击/说服），MART 242 引、Reasoning-Augmented Conversation 108、Speak Out of Turn 96、CoSafe 91、Multi-Turn Context 86、RED QUEEN 70 等；2025-2026 新作（MultiTurnPSB 等）持续出现。→ 非空白。
2. **148 Immune 的 dynamic/whitebox 评测缺口**（"remains to be seen how Immune fares against dynamic (e.g., iterative or whitebox) attacks"）→ 相关领域已有大量工作：语料内 adaptive/dynamic + jailbreak/multimodal 91 篇（如 Jailbreaking Leading Safety-Aligned LLMs with Simple Adaptive Attacks 691 引、White-box Multimodal Jailbreaks 131 引），且 2025 年已有若干动态防御（SafeInfer、E²AT 等）。→ 非明确空白（无法证明无人做）。
3. 273 段中明确"unexplored/not studied"的只有 2 篇（023 JailBreakV-28K 自述首创 —— 已知已发表；111 医疗 GenAI 安全评估），无可立项方向。
→ 本轮仍无可立项的实质原创缺口候选。最接近：机制/原因不明类（24 篇提及）多为宽泛表述，尚不能压成可实验的具体命题。

## 补充：Round 6 — 换更细检索式（replication/context-accumulation）核验（2026-12-15）
按用户选择「2」（换更细检索式、扩大 200+），做了 3 组 OpenAlex 定向检索：
- "replication crisis large language models" → 找到 "A Looming Replication Crisis in Evaluating Behavior in Language Models?"(18引, 2024)、"Safety Claims Under Pressure: A Methodological Review of LLM and MLLM Jailbreaks"(2026, CAIBDA) —— **均为方法学综述/评论，不是两篇具名论文结论互斥**。
- "context accumulation" 方向发现两篇声称「上下文本身不导致退化」：
  - Naser 2026 (Neurocomputing, doi:10.1016/j.neucom.2026.135173): 21,200 观察、9 模型/200 场景/1-200 轮；"dominant factor ... not context accumulation but provider training methodology"（53% 方差）；GPT flip 率约 3× Claude/Gemini。
  - Rashidi 2026 (SSRN 预印本, doi:10.2139/ssrn.7301159): "raw benign context length does not by itself erode the boundary (isolation 0.0%)"; "mechanism of accumulation"; leak-while-refusing 90%。
- **是否与「多轮越狱」文献冲突？→ 否（消解）**：多轮越狱代表摘要（Speak Out of Turn 96 引）讲的是「把有害请求拆成子查询、分步诱导」，**不是**「轮数/上下文长度本身导致安全退化」。语料中明确「turns/context length → 风险升高」的摘要仅 4 篇（≤14 引）。→ 两边命题不在同一口径上，**不构成结论冲突；是无人在同一测量口径下做过的空白**（即「上下文长度 vs 累积机制 vs provider」的三方对照）。
- 两篇的 PDF 均 403（ScienceDirect/SSRN），**仅摘要级**（数字来自 OpenAlex 摘要，未读全文）。
