# 军棋 3D (Web 3D PWA) — 架构设计文档

> 工程路径：仓库根目录  
> 技术栈：**Vite + TypeScript + Three.js (`WebGPURenderer`) + SolidJS + `vite-plugin-pwa` + Vitest**  
> 目标平台：iPadOS / 桌面浏览器（全屏离线 PWA，自适应横竖屏）  
> 规则唯一真相源：[陆战棋规则说明.md](./陆战棋规则说明.md)  
> 训练与实验：[junqi-zero/README.md](./junqi-zero/README.md) · [junqi-zero/PAPER.md](./junqi-zero/PAPER.md)

---

## 1. 核心规则与 AI 架构

- **标准 5×12 棋盘（60 节点）**：普通兵站、10 个行营（安全岛，开局留空）、4 个大本营。
- **道路与山界**：公路每次 1 步；铁路无障碍时工兵可任意转弯（BFS 返回有序路径），其余棋子仅限直行；第 5/6 行间仅第 0、2、4 列连通。
- **主模式：翻棋**：开局 50 子全暗随机布阵，先翻定色，翻开后双方可见；`boardViewProjector.ts` 严格屏蔽暗子的 `visibleSide` 与 `visibleRank`。
- **适老化军衔卡**：长按任意明子 `420ms`，底部弹出大字号军衔说明卡。
- **可配置规则（`GameRulesConfig`，位于「规则与设置」弹窗）**：
  - 难度：**5 档单模型梯队**（`新兵 / 排长 / 营长 / 旅长 / 军长`，定义于 [aiDifficulty.ts](./src/core/aiDifficulty.ts)），在独立 Web Worker 内零搜索纯神经网络运行 `JZW1` 模型（生产包已移除启发式 `JunqiAI` 回退，仅保留给 `src/core/__tests__/` 做离线基准评测）。
  - 和棋：连续 70 步未吃子判和 / 不限步数（总步数达 1000 步始终判和）；双向协商和棋由神经网络 **`value` 头** + 步数/冷却/重复局面规则共同驱动（不依赖 `draw_head`）。
  - 大本营：`ProtectedExceptMineAndFlag` / `AllowAttack`。
  - 挖雷/扛旗资格：`EngineerOnly` / `SmallestMovable`。
  - 战斗边界：同级同归于尽；炸弹可炸雷（计入排雷数）；清完 3 颗敌雷前禁攻军旗；炸弹永不可炸军旗。
  - 悔棋粒度：PvE 默认回退整回合（AI + 玩家）；若仅 1 步则回退单步。

---

## 2. 纯 TS 推理与双入口路由

- **紧凑模型格式 `JZW1`**（[jzwParser.ts](./src/core/jzwParser.ts)）：无 protobuf 依赖，支持 `FP16 (dtype=0)`、`INT8` 逐行对称量化（`dtype=1`）、打包 `INT4` 逐行对称量化（`dtype=2`），由 `junqi-zero/python/junqi_zero/export_jzw.py` 导出。
- **纯 TS 推理器**（[junqiTransformer.ts](./src/core/junqiTransformer.ts)）：兼容 `JZW1` 与遗留 `.onnx`（FP16/FP32），在浏览器与 Node 中完全摆脱 14–27 MiB `onnxruntime-web` WASM。
- **双模式单入口路由**（[App.tsx](./src/App.tsx) → [GameCanvas.tsx](./src/ui/GameCanvas.tsx) → [junqiSceneController.ts](./src/scene/junqiSceneController.ts)）：
  - `/`：完整 3D 庭院 PWA，默认加载 **`public/models/junqi_s4_ultra_u6_1_4x2_1_int8.jzw`（`94.09 KB`）**。
  - `/lite`：复用同一套 3D 棋盘与全量交互（`liteMode=true`），去除庭院背景网格与 WebP 下载、雨丝粒子、动态阴影、天气轮询及开场运镜，采用纯色暗底与无阴影平光并自动加载 **`public/models/junqi_s5_egg_int4.jzw`（`16.80 KB`）**。

---

## 3. 3D 视觉、交互与音效设计

1. **纯 3D 弯曲摄影棚庭院（Cyclorama L-Sweep）**：地面水平、墙根平滑弯折、立面垂直无畸变；菜单视角水平正视院子，开局 `2.6s` 平滑低头俯视棋盘。
2. **真实做旧折叠纸质棋盘**：等比 `1318×2048` 离屏画布，配合法线与粗糙度贴图呈现折痕、纤维噪点与破损毛边。
3. **平放翻棋 3D 棋子**：`ExtrudeGeometry` 倒角棋子，`PieceTextureCache` 严格复用最多 25 份纹理。
4. **全自动真实时段光影**：晨露、白天晴/雨随机、黄昏、傍晚煤油灯每 60 秒自动检查平滑过渡。
5. **自适应操作托盘**：含返回箭头、`悔棋`、`求和（含冷却倒计时）`、`认输` 与雷数/步数状态；宽高比 `>= 0.95` 右侧竖排，`< 0.95` 上方横排。
6. **Web Audio 物理音效**：翻子、滑纸、吃子、爆炸、排雷与胜负和弦（±5% 随机微调 + 发声上限 + iPadOS 首触解锁）。

---

## 4. 目录结构

```text
.
├── public/
│   ├── art/                 # 5 张 WebP 庭院时段背景图（Runtime CacheFirst）
│   ├── icons/               # 180 / 192 / 512 PWA 与 Apple Touch 图标
│   └── models/              # 发布态紧凑 JZW1 模型（U6 INT8 94KB / S5 INT4 17KB）
├── src/
│   ├── core/                # 零 DOM/Three/Solid 依赖的规则引擎、AI、编码器与纯 TS 推理
│   │   ├── jzwParser.ts     # JZW1 二进制解包器（FP16 / INT8 / INT4）
│   │   ├── junqiTransformer.ts  # 图偏置 Transformer 纯 TS 推理引擎（兼容遗留 ONNX）
│   │   ├── aiDifficulty.ts  # 5 档难度梯度与 value 头协商和棋策略
│   │   ├── neuralIsmcts.ts  # 零搜索采样/漏招 + 可选 ISMCTS 搜索
│   │   └── __tests__/       # 7 个测试文件（39 项 Vitest 用例 + 基准 Arena）
│   ├── workers/             # ai.worker.ts & onnxEvaluator.ts
│   ├── scene/               # WebGPURenderer 场景、纸盘贴图、相机、天气与 localStorage 持久化
│   ├── audio/               # 常开物理音效管理器
│   ├── ui/                  # styles.css、GameCanvas、DifficultySelector、AiDrawOfferBanner、labels
│   ├── App.tsx              # 主应用入口（/ 完整庭院 · /lite 极简无背景彩蛋）
│   └── index.tsx
├── junqi-zero/              # Rust 引擎 + Apple MLX/PyTorch 训练、蒸馏、导出与论文
│   ├── python/junqi_zero/   # 模型、SFT/PG/v4 Looped 训练、eval_v4、export_jzw、export_onnx
│   ├── rust/                # 高性能二人翻棋规则引擎、G7 启发式教师与并行 ISMCTS
│   ├── scripts/             # 蒸馏/拓扑消融实验脚本（见 scripts/README.md）
│   └── PAPER.md             # 完整实验报告与发现
├── vite.config.ts           # SolidJS + PWA 配置 + Vitest node 环境
└── tsconfig.json
```
