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
uv pip install -e ".[dev]"
maturin develop --release
```

### 1. 运行 Rust 单元测试 + Python 全链路验证
```bash
cargo test --manifest-path rust/Cargo.toml
pytest -v
```

### 2. 在 M1 Max / 128GB M3 Max 上启动训练

**本机快速试跑（验证管线，约 1 分钟）：**
```bash
python -m junqi_zero.train \
  --run-dir runs/smoke \
  --iterations 3 \
  --parallel-games 8 \
  --determinizations 2 \
  --sims-per-det 12 \
  --train-steps-per-iter 8
```

**128GB M3 Max 正式全速训练推荐配置（图偏置 Transformer）：**
```bash
python -m junqi_zero.train \
  --run-dir runs/m3max_tf_v1 \
  --arch transformer \
  --device mps \
  --iterations 2000 \
  --parallel-games 64 \
  --determinizations 4 \
  --sims-per-det 32 \
  --replay-capacity 1000000 \
  --batch-size 512 \
  --train-steps-per-iter 128 \
  --channels 128 \
  --num-blocks 8 \
  --num-heads 8
```

### 3. 公平对称对弈评测（Arena ELO）
```bash
python -m junqi_zero.eval_arena \
  --candidate runs/m3max_v1/latest.pt \
  --baseline runs/m3max_v1/ckpt_0010.pt \
  --pairs 40
```

### 4. 导出轻量 ONNX 模型给网页 PWA
```bash
python -m junqi_zero.export_onnx \
  --ckpt runs/m3max_v1/latest.pt \
  --out ../public/models/junqi_zero_fp16.onnx \
  --fp16
```
