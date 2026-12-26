# DouLoop (`douloop`) 正式架构与训练方案 v2

> **定位**：复用 `junqi-zero` 已验证的 **Rust 高速引擎 + Apple MLX/Metal 融合算子 + `Muon/AdamW` + `JZW1` 零 WASM 纯 TS 部署** 栈，打造单模型兼容多赛制的斗地主 AI，并纳入 **`PerfectDou` (Apache-2.0) + `PerfectDouCPP` (MIT)** 双异血统强教师热启动与外部基准锚点，以及**轮流制三角色 CTDE + `top-k` 反事实基线**消融路线。
>
> **仓库布局**：与 `junqi-zero/` 平行置于本 Monorepo（后续仓库整体更名，前端大厅统一分流 `/junqi`、`/lite` 与 `/doudizhu`）。

---

## 1. 阶段重心（M1 → M2 → M3+）

- **M1（当前启动）**：**3P 标准（经典叫分 / 出牌）+ 3P 腾讯欢乐（叫/抢/明牌/加倍/超级加倍/炸弹/春天/反春/封顶）**
  - 先跑通 Rust 零作弊引擎、复式 3/6 局轮换评测、`PerfectDou` + `PerfectDouCPP` 双异血统教师适配与蒸馏基座。
  - **特征契约从第 1 天即预留 4P 两副牌 (108 张)**（统一 4 相对座位槽位 + `15×9` 点数编码 + `seat_active_mask`），后续扩展 4P 零返工。
- **M2**：`PTIE` 上帝视角 Critic + 轮流制 `top-k` 反事实基线消融（`E0–E4`）+ 历史对手池（GWFP/PFSP）。
- **M3**：扩展 **3P 不洗牌高炸 / 3P 明牌 / 4P 两副牌 (108 张 `1v3`)** 与双规则 `enable_timing_mode ∈ {0, 1}`。
- **M4**：多师/五师 + `TA` 助教桥接蒸馏 → `1 + core×K + 1` Looped 学生 → **`JZW1 INT8`（或 `INT6`）** 纯 TS 浏览器部署。

---

## 2. 核心架构：规则条件化双流 Transformer + 轮流制三角色 CTDE

### 2.1 输入与零作弊隔离契约（Actor 严格盲打）
- **统一 4 相对座位槽位**：`[self, next, across, prev]` + `seat_active_mask`（3P 时屏蔽 `across`）。
- **统一 `15×9` 牌面编码**：15 种点数（`3..A, 2, 小王, 大王`）× 数量 `0..8`（单副牌为前 5 档子集）。
- **静态支路 `S`**：自己手牌、公共已出/未知牌池、底牌（3 张或 8 张，叫牌后可见）、各座位余牌/报单报双、当前倍数、连续 PASS、明牌矩阵（未明牌严格置 `0`）。
- **历史事件序列 `H`（上限 `120 Tokens`）**：`[4 相对座位, 阶段类型, 15 维点数, 牌型ID, 最大点数, 长度, x_time, time_missing]`。
- **合法候选动作 `A`（上限 `M=192`）**：覆盖单/对/三/三带/顺/连对/飞机/四带二/4~8 炸/多王炸/`PASS`/叫/抢/明牌/加倍/超级加倍；通过 **Cross-Action Attention** 横向比较。
- **规则条件向量 `g`（`AdaLN-Zero` 调制）**：`num_players_4p`、`deal_mode_no_shuffle`、`allow_open_cards`、`mode_bidding`、`allow_bomb_double`、`allow_spring_double`、`allow_redouble`、`multiplier_cap_norm`、`scoring_mode`、`enable_timing_mode`、`tournament_ctx`。
- **共享主干 + `role_emb / AdaLN`**：**地主 / 下家农民 / 上家农民** 共享一套主干表征（省 50%+ 部署体积且强化牌理泛化），评估报表仍按三角色独立拆分。

### 2.2 双头价值 + 辅助头（严格限制头预算）
- **`WP Head`**：纯胜率；**`EV Head`**：期望倍数得分（训练期强制 **`PopArt / symlog` 归一化**防炸弹/春天极端倍炸梯度）。
- **`Belief Head`（训练期辅助）**：预测未明牌对手点数分布，强制学会读牌。
- **`Surprise Head`（可选辅助）**：预测浅/深思考 KL 翻案度。
- **预算硬约束（继承 `junqi-zero`）**：全部辅助头总参数占比严格控制在 **`≤ 5%`**，把 **`95%+` 容量留给主干与 Cross-Action Attention**。

### 2.3 三角色 CTDE 与轮流制 `top-k` 反事实基线
斗地主是**轮流行动（Sequential Turn-based）**而非同时出手，因此反事实基线采用**单步 `top-k` 候选反事实**：

$$A_i^{\text{cf}}(s_t, a_{i,t}) = Q_{\text{god}}(s_t, a_{i,t}) - \sum_{a' \in \mathcal{C}_k} \tilde{\pi}_i(a'|o_t)\, Q_{\text{god}}(s_t, a')$$

其中 $\mathcal{C}_k$ 为当前盲打策略的 **`top-k` 合法动作 + `PASS` 锚点**，`God Critic`（仅训练期存在，部署物理丢弃）输入完整三家底牌与轨迹。

**必做消融矩阵**：
| 组别 | 配置 | 验收目的 |
| :--- | :--- | :--- |
| **E0** | 纯盲打自博弈（无上帝） | 算力与吞吐锚点 |
| **E1** | 上帝策略强蒸馏 → 盲打 | 检验模仿陷阱与信息鸿沟 |
| **E2** | 上帝隐层对齐正则（$\beta(t)\to 0$ 退火）→ 盲打 | 特征级迁移净增益 |
| **E3** | `God Critic` + 轮流制 `top-k` 反事实基线 | 农民协同与信用分配净增益 |
| **E4** | E3 + 历史快照对手池（GWFP/PFSP） | 抗坍缩与跨对手泛化 |

---

## 3. 双异血统强教师热启动：`PerfectDou` + `PerfectDouCPP`

- **`Netease-Games-AI-Lab-Guangzhou/PerfectDou`**（Apache-2.0）：官方预训练权重（`2.5×10⁹` 帧）。
- **`esrrhs/PerfectDouCPP`**（MIT）：C++17 + LibTorch 实现，自带高轮次 `checkpoints/`。
- **用途定位**：
  1. **M1 强热启动教师**：在 3P 标准出牌分布上直接提取双异血统软标签，省去数百小时纯冷启动；
  2. **外部固定基准锚点**：从第 1 天即对阵 `PerfectDou` 系做 3/6 局复式轮换评测，彻底避免自博弈非传递性误判。
- **边界**：两者均仅覆盖 `3P 标准出牌`，不含叫/抢/明牌/加倍/不洗牌/4P；这些阶段与变种由自有 Rust 规则教师 SFT + 多变种 `PTIE + RL` 补全与超越。

---

## 4. 直接继承自 `junqi-zero` 的 10 条实证定律

1. **主干占比 `≥ 95%`**：杜绝辅助头（如 `val_fc`）偷吃参数预算。
2. **保留专职首尾块（`1 + core×K + 1` > `0 + core×K + 0`）**：`junqi-zero` 同参数零参差消融 `6/6` 全胜。
3. **警惕高 `K` 过平滑**：实测 `K ∈ {1,2,3,4,6}` 对外战曲线，不预设 `K=6` 最强；必要时采用 **`Fixed-K` + 温度 `T` + 漏招率 `blunderProb`** 做均匀难度阶梯。
4. **SFT 热启动 ≫ 纯从零 RL**：同尺寸领先 `+114.5 ELO`。
5. **两阶段「强基线混排破局 → 纯自博弈提纯」**：先补战术短板再撤规则对手提纯。
6. **五师混血 + `TA` 助教桥接蒸馏**：`~72%` 双强异构 + `~20%` 中型助教 + `~8%` 微量异血统；**忌给弱教师大权重**，且**盯 `pol_loss` 而非假上升的 `top1`**。
7. **防非传递性与噪声误判**：固定外部锚点池 + 定期 Bradley-Terry 全循环排位，标注 `1σ` 误差。
8. **严防偷懒捷径指标失真**：独立监控叫地主率、炸弹率、春天/反春率、农民重复管上率、关键轮让权率、$\Delta\text{WP}_{\text{drop}}$。
9. **从第 1 天对齐 MLX/Metal 融合算子规格**：直接复用 `fused_adaln_rms_norm` 与 `Muon + AdamW`；将 `fused_qknorm_graph_attn` 扩展支持 **padding mask**（按 `T=64/128` 分桶）。
10. **直上 `JZW1 INT8`（谨慎 PTQ `INT4`）**：跳过 ONNX 与 `.wasm`；多层循环模型直接 PTQ `INT4` 会沿循环放大误差（`S5` 实测 `-149.7 ELO`），浏览器默认 **`INT8`/`INT6`**；生产环境纯神经运行，不留启发式兜底包袱。

---

## 5. 工程复用映射

| 模块 | 来源 | 改造 |
| :--- | :--- | :--- |
| `fused_adaln_rms_norm` (MSL 前反向) | `junqi-zero/python/junqi_zero/mlx_fused_kernels.py` | 100% 直接复用 |
| `fused_qknorm_graph_attn` (MSL) | 同上 | 增加 padding mask 支持变长 `H` / `M` |
| `Muon + AdamW` 优化器 | `junqi-zero/python/junqi_zero/optim.py` | 100% 直接复用 |
| `JZW1` 导出与浏览器解包 | `export_jzw.py` + `src/core/jzwParser.ts` | 格式与解包器 100% 直接复用 |
| Rust + PyO3 版本指纹壳 | `junqi-zero/rust/` | 骨架复用，新写斗地主规则与复式评估 |
| 外部教师与锚点 | `douloop/third_party/{PerfectDou,PerfectDouCPP}` | gitignored，仅做离线软标签与评测 |

---

## 6. 严苛验收门禁（M1）

- [ ] Rust 3P 规则引擎（经典叫分 + 腾讯欢乐 + 合法动作枚举 + 3/6 局复式轮换）通过单元测试；
- [ ] **零作弊位级单测**：打乱未明牌暗牌顺序/身份后，Actor 观测与输出逐位一致（bitwise identical）；
- [ ] 成功加载并跑通 `PerfectDou` 与 `PerfectDouCPP` 预训练权重对我们 Rust 引擎的对弈与软标签导出；
- [ ] 在 `3P 标准出牌` 上完成首版双师蒸馏基座验证（记录 `pol_loss`、`WP`、`ADP` 及对双教师胜率）。
