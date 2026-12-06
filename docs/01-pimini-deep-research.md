> Working literature scan & rough architecture notes (drafted with LLM assistance, actively being validated).

# 超轻量 24×7 本地主权助理全景深研（`pi` 极简改造 + 反幻觉底座 + 模型轻量化协同）

> 核验日期：2026-12-06（北京时间，Asia/Shanghai）  
> 核心来源：Maarten Grootendorst《*A Visual Guide to Agent Harnesses*》（2026-11-30，5 大框架锁定快照源码对比）、`NousResearch/hermes-agent` Issue `#13983/#46082/#58005/#61265/#81837`、`openclaw/openclaw` 生产事故（Summer Yue 2026-02 / `CVE-2026-32048` / ClawHavoc）、`earendil-works/pi`（`Pi Durable`、`pi-mom`）、`ZeroClaw` / `NanoClaw` / `PicoClaw` / `OpenFang` / `Letta` / `LocalCowork`、`jundot/omlx`、`llama-swap`、以及 2025–2026 反幻觉与记忆投毒一手论文（`arXiv:2509.04664`、`2506.09038`、`2603.10060`、`2605.21102`、`2609.19425`、`2605.17028`、`2609.13889`、`2607.06595`、`2607.14651`、`2601.03027`、`2509.25760`、`2604.17073`、`2609.38850`、`2611.25135`、`2502.17125`）。

---

## 一、核心结论（三句大实话）

1. **为什么把本地小模型塞进 `Hermes` / `OpenClaw` 非常别扭**：实测源码铁证——`Hermes`（`344K/1.3M` 行）第 1 轮空开就吃 **`~13.9k` tokens**（`9.9k` 纯工具 Schema，真实 Issue 飙至 `16–18k`、逼出 64K 门槛与多分钟本地 prefill 卡顿、Dashboard 泄漏到 5.2 GB OOM）；`OpenClaw`（`1.6M/4.9M` 行）空开吃 **`~14.2k` tokens**（`10.5k` 启动文件）；而 **`pi`（`116K/176K` 行）空开仅 `~1.4k` tokens（4 个核心工具），整整省 10 倍！** 而且 `OpenClaw` 底层本来就嵌着 `pi`。
2. **「压制幻觉」和「24×7 稳定干活」确实是真难题，但 80%–90% 靠架构确定性工程解决（`<15 ms`、0 GPU），而非幻想靠微调训出“零幻觉小模型”**：Meta `AbstentionBench` 实证推理微调反而让拒答恶化 `24%`；`arXiv:2609.19425` 实证 675B 大模型和 7B 小模型在原始 JSON/多 MCP 命名空间冲突下幻觉率一样惨（27%–60%）。真正打穿反幻觉的组合是：**不可伪造的 HMAC 工具回执（`<15 ms`）+ 闭世界工具解析与 MCP 命名隔离 + 逐字子串引证校验 + 396M MIT `LettuceDetect-large` 门禁（`79.22%` F1，比 27B `Clef` 轻 68×）+ 单卡 G4 后训练修补剩余 10%–20% 认识论盲区**。
3. **16 GB 日用本硬塞 `Qwen4-35B-A3B` 会被物理定律教做人，必须走「三层休眠架构 + 双档模型矩阵」**：即使剪掉 50% 专家的 `Qwen4-REAP-19B` 热内存仍占 `11.5–14.2 GB`（且专家剪枝 `>25%` 会永久砍碎事实长尾通路导致幻觉上升），在开 Chrome 的 16 GB 日用 MacBook 上必卡死。正解是：**Tier -1 确定性守护进程（`<15 MB` 0 W）→ Tier 0 常驻看门狗（`<2 GB`，`LettuceDetect` + 2B/4B `Clef` 决策头）→ Tier 1 休眠唤醒深度工兵（16 GB 日用本用 `Qwen3.5-9B ~6.5 GB`；32 GB Mac / 12–16 GB 显卡+32 GB 内存用 `Qwen4` `HOPE ≤25%` + `MACaQ` `~12.6 GB` + 懒加载 `PLE`）**。

---

## 二、为什么放弃 `Hermes` / `OpenClaw`、以 `pi` 为骨架改造？

### 2.1 2026 主流框架一手实测对比（结合 Maarten Grootendorst 锁定快照 + GitHub 实盘）

| 框架 | 代码规模（核心 / 全仓） | Turn 1 首轮上下文税 | 24×7 机制与隔离 | 12–32 GB 本地模型实测硬伤 / 优势 |
| :--- | ---: | :--- | :--- | :--- |
| **`Hermes Agent`** (`NousResearch`, ★268k) | `344K` / `1.3M` 行 (Py/TS) | **`~13.9k`**（`4.0k` 文件 + **`9.9k` 21 工具 Schema**；实盘 `#13983` 达 `16–18k`） | `/loop`、`SKILL.md` 自学习、多聊天网关 | **对本地模型最不友好**：工具 Schema 税全场最高，本地 `llama.cpp` 多分钟 prefill 卡死（`#61265`），64K 门槛压爆 16–32 GB 内存，后台反思/压缩抢单卡算力，Dashboard 泄漏至 5.2 GB OOM（`#46082`）。 |
| **`OpenClaw`** (★395k，底层嵌 `pi`) | `1.6M` / `4.9M` 行 (TS) | **`~14.2k`**（**`10.5k` 启动文件** + `3.7k` 7 工具） | 30+ 通道、30m Heartbeat、压缩前 Memory Flush、夜间 Dreaming | 控制面过于庞大（Node 常驻 `~1 GB+`）；启动文件灌爆本地小模型；真实事故多发（Summer Yue 压缩失忆删光邮件、`CVE-2026-32048` 子会话丢沙箱、ClawHavoc 恶意技能、`PMPA` 73.7% 记忆投毒）。 |
| **`OpenCode`** (`v2.0.29`) | `115K` / `385K` 行 (TS) | `~5.4k`（`2.1k` 提示 + `3.3k` 12 工具） | 共享 HTTP + SQLite 无状态服务、Code Mode、只读子代理 | 极适合借鉴的 3 个轻巧设计：① SQLite 跨端续跑；② 只读子代理把 40K 搜索压成 200 tok 摘要；③ 改 1 条权限切 Plan/只读模式。 |
| **`pi`** (`earendil-works/pi`, ★100k+) | **`116K` / `176K` 行** (TS) | **`~1.4k`**（**仅 4 工具**：`read/write/edit/bash`） | 交互/RPC、JSONL 分支树、**Pi Durable**（10-01 断点续跑）、**`pi-mom`**（文件投递事件队列） | **本地模型最优底座**：首轮 token 比 Hermes/OpenClaw 省 **10×**；1 行外科 `edit` + 日志落盘只回末 2,000 行 + 运行中 `steer` 纠偏；`harness-hub` 实证 `pi-adapted` LoRA 让轮次从 `59 → 23`、token 降 `4.5×`、SWE-Pro `+25.5pp`。 |
| **`ZeroClaw` / `PicoClaw` / `NanoClaw` / `OpenFang`** | Rust/Go/TS（`<5–32 MB` 二进制，500–137k 行） | 极简（取决于接入工具） | NanoClaw 强制每会话临时容器；OpenFang 16 重安全子系统（WASM + Merkle 审计链 + `HAND.toml`） | 证明**24×7 守护外壳只需 `<10 MB` 内存**，且隔离必须默认拒绝；但全都是纯 BYOM 管道，未与本地小模型联合训练。 |

### 2.2 核心 `pi` 原生缺的 6 块「24×7 拼图」（精准补齐、绝不堆成第二个 OpenClaw）
| 缺失模块 | 我们的极简补齐做法（零冗余） |
| :--- | :--- |
| **1. 触发器与调度** | 采用 `pi-mom` 文件投递事件队列（`immediate` / `one-shot` / `periodic`）+ OS 原生事件（macOS `launchd WatchPaths`/`FSEvents`、Linux `inotify`、IM Socket Mode）+ **确定性 0-LLM 预筛脚本**（文件 hash/IMAP UID/diff 真变化才唤醒模型，干掉盲目 30m 心跳）。 |
| **2. 崩溃续跑** | 接入官方 **Pi Durable**（SQLite/JSONL 检查点扛 `kill -9`）+ 外部副作用强制幂等键（Idempotency Key）。 |
| **3. 跨会话外置记忆** | Git 版本化 Markdown 真相层（带 Trust Tier 与来源 SHA-256）+ 可丢弃重建的 SQLite（`0.7` 向量 + `0.3` BM25 + 30 天衰减 + MMR），严禁未验证内容自动写入核心规则。 |
| **4. 沙箱与审批边界** | 打破 Simon Willison「致命三要素」（不可信输入 + 私密数据 + 外发/写权限绝不同堂）：macOS 用 `anthropic/sandbox-runtime (srt)` / `agent-safehouse` / `apple/container` 微虚机，默认只读 + 写操作落 `staging/` 待人类签字审批；强制子会话继承收紧沙箱（防 `CVE-2026-32048`）。 |
| **5. 防死循环与带外急停** | 确定性外层状态机（`MAX_TURNS` / `MAX_WALL_CLOCK`）+ 同步熔断器（同 `(tool, args_hash)` 连续 `≥3` 次即熔断）+ **带外 `SIGKILL` 急停**（绝不靠聊天发 `"STOP"` 排进模型队列，吸取 Summer Yue 惨痛教训）。 |
| **6. 硬件休眠与电源卫生** | Mac 走 **`jundot/omlx`**（空闲 TTL 卸载 + 可回收 `mmap` + SSD 分层 KV 缓存，唤醒免重算长前缀）；NVIDIA PC 走 **`llama-swap` 强杀进程卸载**（规避 `llama-server --sleep-idle-seconds` 不释放 CUDA 上下文致显卡整夜空烧 `50–100 W` 的暗坑！）；非紧急夜间维护检测 AC 供电（`pmset -g batt`）。 |

---

## 三、如何系统性压制本地小模型（4B–35B）的幻觉？（按真实 ROI 排序）

### 3.1 为什么量化/剪枝本地模型在 24×7 代理里幻觉反而更严重？
- **四类核心幻觉**：① **参数瞎猜**（`arXiv:2509.04664` 揭示 RLVR 奖励“考试瞎蒙”；`AbstentionBench` `arXiv:2506.09038` 实证推理微调令拒答恶化 `24%`）；② **上下文忠实度退化与漏项**（多步汇总放大闭域幻觉 `VeriTrail` ICLR 2026；4-bit 量化在姓名/编号/PII 稀有 token 通道引入舍入丢项 `arXiv:2609.25014`，正是 `@Fifooks` 闭集 PII 掉到 `21/24` 的物理根因）；③ **工具与动作谎报**（`arXiv:2609.19425` 实证原始 JSON 造假高 11×，多 MCP 服务器合并导致 27%–60% 命名冲突幻觉，且 675B 模型与 7B 同样踩坑；`NabaOS` 实证 Agent 频繁谎报已改文件/未搜到）；④ **记忆投毒闭环**（Day 1 幻觉或外部邮件注入写进 `MEMORY.md`，Day 7 变成高信任“事实”；`PMPA` 在 OpenClaw 上达 `73.7%` 注入成功、`GhostWriter` 邮件注入 `98%`、`MemPoison` L2/L3 组合休眠投毒达 `0.95` ASR）。
- **压缩对幻觉的真实代价**：
  - **4-bit（`Q4_K_M`/`IQ4_NL`）**：PPL 看似平缓，但幻觉率（如包名幻觉 `arXiv:2512.08213`）与诱导妥协率明显抬头 → 必须叠加 `MACaQ` + 敏感层 BF16 保护 + 确定性 Harness；
  - **2–3 bit（`IQ2`/`W2A16`）**：logits 畸变严重，**50% 剪枝 + 2-bit 直接悬崖崩塌（`77.6% → 28.6%`）**，24×7 无人值守禁用 `IQ2`；
  - **MoE 专家剪枝（`REAP` / `HOPE`）**：与量化不同，剪专家**永久删除长尾事实通路**（`HOPE` `arXiv:2609.18916` 虽比 `REAP` 在编码高 `+6.1pp`，但 25% 剪枝仍令 `GLM-4.5-Air` PopQA 从 `30.20 → 8.53`，域外 `AgentBench-OS` 崩至 `3.47`）→ **通用本地助理专家剪枝严禁超过 25%，且把模型严格当“上下文处理器”而非百科记忆库！**

### 3.2 实战反幻觉五层漏斗（前 4 层 `<15 ms`、0 GPU 干掉 80%–90%！）

| 优先级 | 机制与一手出处 | 延迟 / 算力 | 真实战果 |
| :--- | :--- | :--- | :--- |
| **Rank 1** | **不可伪造 HMAC 工具执行回执（`NabaOS`, `arXiv:2603.10060`）** | `<15 ms` / 0 GPU | 宿主为每次工具调用签发含 `exit_code / stdout_sha256 / files_mutated / record_count / truncated` 的回执；捕获 **`94.2%`** 假工具引用、**`87.6%`** 数量谎报、**`91.3%`** 假“未找到”。UI 确认直接读回执而非大模型自述！ |
| **Rank 2** | **闭世界工具解析梯级 + GBNF 严格语法 + 强制 `mcp_<server>__<tool>` 命名隔离（`arXiv:2609.19425`）** | `<1 ms` / 0 GPU | 禁用裸 JSON 文本解析（造假降 **11×**），执行前强验工具名与精确参数 Schema，根除 27%–60% 多 MCP 冲突。 |
| **Rank 3** | **逐字子串引证校验（`VerbatimRAG`, `arXiv:2605.21102`）** | `<1 ms` / 0 GPU | 强制输出 `{statement, citations: [{file_path, file_sha256, exact_quote}]}`，Python 校验 `exact_quote` 必须为磁盘文件原文字串，否则直接剥离或标 `[UNVERIFIED]`。 |
| **Rank 4** | **3 阶段并集 + 零字符 Diff 脱敏管线（专治 PII `21/24` 漏检）** | `<25 ms` / CPU | 确定性正则/校验和（身份证/银行卡 Luhn/IBAN/密钥 100% 召回）∪ 轻量 ModernBERT/GLiNER NER ∪ LLM 仅输出隐式语义敏感区间偏移（绝不重写全文）+ 零 Diff 校验非脱敏区 100% 原文。 |
| **Rank 5** | **System-1 极速忠实度门禁：`LettuceDetect-large`（396M, MIT, `arXiv:2502.17125`）+ 可选热插拔 `Qwen4-Clef`** | `17–33 ms` / `<1 GB` | **`LettuceDetect-large` 仅 396M 即达 `79.22%` RAGTruth F1**（与 27B `Cloudflare/clef` `79.4%` 打平但轻 **68×**！）。**硬警告：`Cloudflare/clef-flash`（9B）RAGTruth 仅 `35.6%`，严禁用于反幻觉！** 仅在对外摘要与写入记忆时触发，与 `Qwen4-Clef` 互补（处理 `>8K` / 多模态 / `When2Call` 路由）。 |

### 3.3 24×7 防记忆投毒与「第一天幻觉 → 第七天真理」防线
1. **双层不可变存储**：**Tier 0**（原文件/邮件/快照只读存盘 + SHA-256，LLM 永不直接改写）与 **Tier 1**（Git 版本化结构化记忆，每条强制携带 `trust_tier ∈ {T0_USER_DIRECT, T1_VERIFIED_TOOL, T2_EXTERNAL_UNTRUSTED, T3_MODEL_INFERENCE}` + `provenance: {source_uri, source_sha256, exact_quote}` + `ttl_days`）。
2. **三条不可违背存储铁律**：
   - **禁止自举升级**：`T2`/`T3` 记录绝不可作为一手证据去生成新 `T1` 记忆或触发不可逆外发/删除动作；行动时必须回查 Tier 0 原文；
   - **写时隔离 + 门禁（`AM-Sentry`）**：外部邮件/网页内容结构性禁止修改系统规则/偏好/`SKILL.md`，写入记忆前必过逐字子串 + `LettuceDetect` 门禁；
   - **读时联检 + 夜间审计（防 `MemPoison` L2/L3 组合休眠投毒）**：检索出的一组记忆注入前联合扫描指令冲突与异常聚类密度；Tier 0 文件 SHA-256 变动自动令派生记忆失效；夜间后台跑一次免费本地巡检，向用户推送 5 行新记忆 Diff 摘要供 10 秒审批。

### 3.4 剩余 10%–20% 认识论盲区：单卡 Colab G4 模型后训练配方（~180–260 CU）
- **底座与参数布局**：`Qwen4-35B-A3B` 冻结全部 256 路由专家、Router、PLE 与视觉塔（零路由漂移），仅在 **250 个原生 BF16 稠密层**（`self_attn` + `linear_attn` + `shared_expert`）训 `r=32` LoRA（天然兼容 FP8 与 GGUF 导出）：
  - **Stage 1（`F-DPO` `2601.03027` + `Context-DPO` `2412.15280`）**：`F-DPO` 曾将 Qwen3-8B 幻觉砍 5×（`0.424 → 0.084`）；混入 `RAGTruth`(MIT) + `Bi'anBench`(中英 CC-BY-SA) + `ConFiQA` 反事实冲突对 + 本地文件引证/回执对；
  - **Stage 2（三元澄清 RLVR：`TruthRL` `2509.25760` + `Abstain-R1` `2604.17073`）**：验证通过 **`+1.0`**、缺失证据时准确指出缺什么信息而拒答 **`+0.35`**（空洞懒拒答 `0.0`，防过度拒答！）、编造/未过子串检查 **`-1.5 ~ -2.0`**；
  - **Stage 3（`OpenJev-RLCD / PRDO` `2609.38850`）**：在后量化 `Q4_K_M` 上做未见域 OOD 校准，强制用 **AURC / Coverage@Risk / 回答集合 ECE** 当门禁，**严禁只追 NHR**（防止像 `colesmcintosh` HLE-MC 那样拒答 `96.7%` 刷出假 `97%` NHR）。

### 3.5 反幻觉明确 `NO_GO`（别浪费时间的学术玩具）
- **DoLa / CAD / CFG**：`CFG` 已被 `llama.cpp#10774` 官方删除；`CAD` 需要 2× 前向直接腰斩带宽且无 `llama.cpp` 支持；`DoLa` 脆弱且抗不住诱导；
- **多采样语义熵（Semantic Entropy）**：5×–10× 慢，且在 4-bit 配对评测下 AUROC 跌破 `0.541`（`arXiv:2606.02628`）；
- **开源隐藏层探针（Hidden-State Probes）**：`PARALLAX`（`arXiv:2605.17028`）戳穿 4/6 常用探针数据集存在提示词泄漏，去污染后多数退回随机猜测；
- **`Cloudflare/clef-flash`（9B）当幻觉过滤器**：RAGTruth F1 仅 `35.6%`；
- **`zkLLM` 零知识证明**：单次 180 秒且防不住语义幻觉。

---

## 四、24×7 本地硬件物理账与「双档 + 三层」统一架构蓝图

### 4.1 真实 24×7 共存内存/显存/功耗预算表（与 Chrome / IDE 共存！）

| 用户硬件 | OS + Chrome 共存基线 | **24×7 常驻预算（Tier -1 + 0）** | **按需唤醒峰值（Tier 1）** | 空闲 / 活跃功耗 | 客观适配机型 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **16 GB 日用 MacBook / Mac Mini** | 7–10 GB（Wired 上限 ~11 GB） | `≤1.5–2.5 GB` | **`5–7.5 GB`**（无头专用机可达 10–11.5 GB） | `2–4 W` / `18–35 W` | **Profile S：`Qwen3.5-9B`（~6.5 GB Q4/MACaQ，原生视觉+中英+256K）**。**严禁在 16 GB 日用本硬塞 Qwen4！** |
| **32 GB Mac（M4/M5）** | 8–12 GB（Wired ~21–24 GB） | `≤3–5 GB` | **`14–19 GB`** | `3–6 W` / `25–45 W` | **Profile M 黄金甜点：`Qwen4` `HOPE ≤25%`（~12.6 GB）+ `oMLX` 懒 `mmap` PLE + SSD 分层 KV**（30–50+ tok/s，风扇安静）。 |
| **12 GB 显卡 PC（RTX 4070/5070）+ 32 GB 内存** | 8–12 GB RAM + 1.5 GB VRAM | **0 GB VRAM**（Tier 0 跑 CPU，或强杀 GPU 进程） | `~10.5 GB VRAM` + `12–16 GB RAM` | 整机 `40–70 W`（`llama-swap` 强杀压 GPU 到 P8 `10–12 W`） | **Profile S（`Qwen3.5-9B` 全驻显存 45–85 tok/s）** 或 Profile M 极限版（需 32 GB 内存扛 PLE）。 |
| **16 GB 显卡 PC（RTX 5070 Ti）+ 32 GB 内存** | 8–12 GB RAM + 1.5 GB VRAM | **0 GB VRAM**（`llama-swap` 强杀） | **`13–14.5 GB VRAM`** + `12–15 GB RAM` | 同上（活跃 `250–300 W`） | **Windows/Linux 最强 Profile M**：`Qwen4` `HOPE ≤25%` + `MACaQ IQ3_S/IQ4_XS`（~12.6 GB）**100% 驻留 896 GB/s GDDR7 显存** + PLE 放 CPU 内存 → **`70–120+ tok/s`**！ |

> **2026-12-06 官方小模型核查**：阿里目前仅开源了 **`Qwen/Qwen4-35B-A3B`**（无 4B/9B/14B）；因此 **Profile S（16 GB 日用本）的最佳双语多模态底座是 `Qwen3.5-9B`**，Tier 0 常驻看门狗可选 **`Qwen3.5-2B/4B` 或 `LFM3-1.7B`（~1.1 GB）+ `LettuceDetect-large`（396M）+ 轻量 `Clef` 决策头**。

### 4.2 如何把我们已建的 5 个 P0 仓库拼成一套「世界级统一开源作品」？

```text
[触发面：Telegram / 微信 / CLI / FSEvents / Cron]
                        │
        ┌───────────────▼────────────────────────────────────────┐
        │  Tier -1：极简 `pi` 守护外壳（<15 MB RAM, 0 W）          │
        │  • ~1.4k 首轮上下文 + 4–5 核心工具 + 30-tok YAML 技能索引  │
        │  • 0-LLM 预筛 + HMAC 工具回执 + 闭世界解析 + 子串引证校验   │
        │  • Pi Durable 断点续跑 + OS 沙箱 + staging/ 审批队列     │
        │  • 双层防投毒记忆（只读 Tier-0 + Git Markdown + SQLite）  │
        └───────────────┬────────────────────────────────────────┘
                        │（仅当需语义判断时）
        ┌───────────────▼────────────────────────────────────────┐
        │  Tier 0：常驻看门狗（<2 GB RAM, 20–50 ms, CPU/Metal）    │
        │  • LettuceDetect-large (396M MIT) 写记忆/摘要忠实度门禁   │
        │  • [#3 qwen4-clef-decider 轻量版] Qwen3.5-2B/4B + Clef   │
        │    单次前向决策：是否唤醒 Tier 1 / 注入哪 2 个技能 / 隐私门禁 │
        └───────────────┬────────────────────────────────────────┘
                        │（深度文档/多模态/多步工作流；空闲 120s 自动卸载！）
        ┌───────────────▼────────────────────────────────────────┐
        │  Tier 1：休眠唤醒深度主权工兵（Mac oMLX / PC llama-swap）  │
        │  • [#5 qwen4-ultra-quant] HOPE ≤25% + MACaQ/RCO + PLE    │
        │    (32G Mac/16G GPU 用 Qwen4-27B; 16G 日用本用 Qwen3.5-9B)│
        │  • [#1 pi-adapted + #2 efficient-think + 反幻觉 + #4 去AI味]│
        │    联合 40 MB 稠密层 LoRA（短步高效 + 严拒编造 + 自然中文）  │
        └────────────────────────────────────────────────────────┘
```

### 4.3 务实分期推进路径（零废话、每期独立可发布！）
1. **Stage 0（0 GPU，1 周 — 最高 ROI）**：先搭 **`sovereign-pi` 确定性反幻觉 + 24×7 极简守护底座**（基于 `pi` + `Pi Durable` + HMAC 回执 + 逐字引证 + 3 阶段 PII 脱敏 + 双层防投毒记忆 + `LettuceDetect-large` + `oMLX`/`llama-swap` 休眠唤醒），并锁死 SHA-256 **本地主权助理评测集**（200 本地文件问答 + 100 闭集 PII + 50 Day1→Day7 投毒回放 + `RAGTruth`/`Bi'anBench`/`When2Call`）。
2. **Stage 1（单卡 G4 ~50–120 CU — #5 精密轻量化先出爆款）**：跑通 `PLE Q8_0/IQ4_NL/Q2_K/Q1_0` 非污染对照 + `HOPE ≤25%` + 开源流式 `MACaQ + RCO`（产出 32 GB Mac / 16 GB 5070 Ti 完美甜点版 GGUF）。
3. **Stage 2（单卡 G4 ~135 CU — #3 `Clef` 决策头双响炮）**：同套脚本训出 **Tier 0 极小看门狗（`Qwen3.5-2B/4B + JointSchemaHead`）** 与 **全网首发 `Qwen4-35B-A3B-Clef`（~295 MB 叠加包）**，直接接进 `pi` 的 `decisionModel` 钩子。
4. **Stage 3（单卡 G4 ~180–300 CU — #1/#2/#4 + 反幻觉联合适配）**：在 250 稠密层训面向极简 `pi` 协议的 **Sovereign-Pi 联合 LoRA**（`F-DPO + Context-DPO` → 三元澄清 RLVR + 短步 `pi` 效率 + 中文去 AI 味），并在 **后量化 `Q4_K_M`/`MACaQ` GGUF** 上实机复测验收。

---

## 五、未验证项（Unresolved）
- `HOPE ≤25%` 剪枝 + `MACaQ IQ3_S/IQ4_XS` 叠加后，在 `RAGTruth` / `Bi'anBench` 与闭集 PII 任务上的精确幻觉增量需在 Stage 1 实机对照；
- `Qwen3.5-2B/4B + JointSchemaHead` 看门狗与 `LettuceDetect-large` 在真实 24 小时个人日志回放中的误唤醒率与漏报率需 Stage 0/2 实测；
- `Pi Durable` 与 `oMLX` SSD 分层 KV 缓存在 32 GB M5 Mac 72 小时连续休眠/唤醒压测下的真实内存水位与功耗曲线待 Stage 0 真机实录。
