# Junqi-Zero

**单模型规则条件化（Rule-Conditioned）AlphaZero + 公平信念采样 ISMCTS** 训练框架，专为 60 格二人翻棋（中国陆战棋）打造。

## 核心架构亮点
1. **3 种可选骨干网络（默认 60-Token 图偏置 Transformer）**：
   - `--arch transformer`（默认）：专为 60 格陆战棋设计的 **2026 现代图偏置 Transformer**（`RMSNorm` + `QK-Norm` 防爆盾 + `SwiGLU` + `AdaLN-Zero` 规则条件化 + `Muon + AdamW` 混合正交优化器）。内置精确的 `60×60` 棋盘拓扑关系偏置（直连铁路、同直线铁路远程打击、工兵拐弯铁路网、山界断连、行营斜线公路），1 层注意力即可跨全盘直连铁路长线攻防，且严格满足棋盘 4 倍对称不变性。
   - `--arch hybrid`：2 层局部卷积 + 图偏置 Transformer 混合骨干（兼顾局部邻域冷启动与全局铁路视野）。
   - `--arch resnet`：KataGo 风格 FiLM + SE ResNet（推理延迟最低）。
2. **单模型通吃全部 16 种规则组合（KataGo 范式）**：
   - 将 4 项规则开关（`仅工兵 / 最小子` 排雷、`仅工兵 / 最小子` 扛旗、`大本营保护 / 可攻`、`70 步无吃子和棋 / 不限步数`）以及动态无吃子步数进度编码进 32 维全局条件向量，通过 AdaLN-FiLM 注入每一层。
   - 同时提供 `can_clear_mine` / `can_capture_flag` 空间掩码平面 + 合法动作硬掩码，100% 严守规则不违例。
3. **零作弊公平记牌 + Root-Determinized ISMCTS**：
   - 神经网络只看公开明面与 `标准牌堆 - 已阵亡 - 已明面` 推算出的暗子池聚合比例，从不偷看任何单个暗子位置。
   - Rust 引擎实现多局并发批量 `BatchedIsmcts` + 零装箱字节缓冲传输，将所有叶子打包成单次稠密 Tensor 送入 Apple Silicon **MPS**（或 CUDA）GPU 推理。
4. **双线性分解策略头 + 4 倍棋盘精确对称增强**：
   - 动作空间 `3600 = 60 × 60`（对角线为翻子，非对角线为走棋），导出 FP16 ONNX 仅约 **2–4 MB**，可直接部署到 Web PWA（WebGPU / WASM）离线推理。

---

## 快速上手（Apple Silicon M1 Max / 128GB M3 Max）

```bash
cd junqi-zero
uv venv .venv --python 3.13
source .venv/bin/activate
uv pip install -e ".[dev,mlx]"
maturin develop --release
```

### 1. 运行 Rust 单元测试 + Python/MLX 全链路验证
```bash
cargo test --manifest-path rust/Cargo.toml
pytest -v
```

### 2. 在 M1 Max / 128GB M3 Max 上启动极限性能 MLX 原生训练

> **Apple Silicon 强烈推荐 `--device mlx`**：基于 `@mx.compile` 算子融合 + `mx.fast.rms_norm` + 双缓冲 `mx.async_eval` CPU/GPU 异步流水线 + `BF16` 混合精度前反向 / `FP32` Master 权重 & `Muon` 正交优化器，**实测吞吐比优化后的 PyTorch MPS 再快 1.8×（比初始 MPS 快 2.3×）**，且与 PyTorch `.pt` 权重 100% 双向兼容，可直接 `--resume` 接续已有训练并导出 ONNX。

**本机快速试跑（验证管线，约 1 分钟）：**
```bash
python -m junqi_zero.train \
  --device mlx \
  --run-dir runs/smoke \
  --iterations 3 \
  --parallel-games 16 \
  --determinizations 2 \
  --sims-per-det 12 \
  --train-steps-per-iter 32
```

**128GB M3 Max 最佳实践（DeepSeek-R1 / AlphaGo 双阶段：5 分钟 SFT 冷启动 → 纯 MLX 自我对弈超越上限）：**
```bash
# 第一步：用严格零作弊 Rust 战术教师做 ~5 分钟 SFT 冷启动（第 0 轮即可打赢初级启发式 AI）
python -m junqi_zero.mlx_sft \
  --out runs/m3max_tf_v3/sft_init.pt \
  --games 4000 \
  --epochs 6 \
  --batch-size 512 \
  --channels 128 \
  --num-blocks 8 \
  --num-heads 8

# 第二步：接续 sft_init.pt 开启 100% 纯自我对弈 MLX RL（脱离教师天花板，动态 FPU + 防重复作弊）
python -m junqi_zero.train \
  --device mlx \
  --run-dir runs/m3max_tf_v3 \
  --resume runs/m3max_tf_v3/sft_init.pt \
  --arch transformer \
  --optimizer muon \
  --lr 3e-4 \
  --iterations 2000 \
  --parallel-games 128 \
  --determinizations 2 \
  --sims-per-det 32 \
  --replay-capacity 1000000 \
  --batch-size 512 \
  --train-steps-per-iter 64 \
  --channels 128 \
  --num-blocks 8 \
  --num-heads 8
```

*(非 Apple Silicon 或需要训练 `resnet`/`hybrid` 时，把 `--device mlx` 换成 `--device mps` / `cuda` / `auto` 即可。)*

### 3. 公平对称对弈评测（Arena ELO）
```bash
python -m junqi_zero.eval_arena \
  --candidate runs/m3max_v1/latest.pt \
  --baseline runs/m3max_v1/ckpt_0010.pt \
  --pairs 40
```

### 4. 导出紧凑 `JZW1` 模型（INT8 / INT4）或 ONNX 给网页 PWA
```bash
# 推荐：零 protobuf 的 JZW1 二进制权重（~94 KB INT8 / ~17 KB INT4）
python -m junqi_zero.export_jzw \
  --ckpt runs/m3max_v1/latest.pt \
  --out ../public/models/junqi_model_int8.jzw \
  --mode int8

# 遗留：标准 FP16 ONNX（供 ORT-WASM 对比测试）
python -m junqi_zero.export_onnx \
  --ckpt runs/m3max_v1/latest.pt \
  --out ../public/junqi_zero_fp16.onnx \
  --fp16
```

## 进阶模块与实验文档
- **完整实验报告**：[PAPER.md](./PAPER.md)（`v4 Looped-Transformer`、多师/五师蒸馏、拓扑分工消融、`JZW1` 量化与 5 档难度标定）
- **Looped `v4` 训练与评测**：`python -m junqi_zero.mlx_pg_v4` / `python -m junqi_zero.eval_v4`（支持 `gf=32/35` 与无 `draw_head` 模型）
- **蒸馏与消融脚本索引**：[scripts/README.md](./scripts/README.md)
