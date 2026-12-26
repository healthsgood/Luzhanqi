# 军棋 3D (Luzhanqi)

怀旧风格的中国陆战棋（翻棋）3D Web PWA：**Vite + TypeScript + Three.js (`WebGPURenderer`) + SolidJS + `vite-plugin-pwa` + Vitest**，内置零 WASM、无 protobuf 的 **`94.09 KB` 纯二进制图偏置 Transformer 神经 AI** 与 **`/lite` 极简 4-bit 彩蛋页**。

## 特性
- **怀旧庭院 3D 场景**：纯 3D 弯曲摄影棚弧形背景，菜单视角正视院子全景，点击「开始游戏」平滑低头俯视地面棋盘。
- **真实做旧折叠纸质棋盘**：等比 `1318×2048` 程序化旧纸纹理、十字折痕法线贴图、不规则破损毛边与柔和接地影；`行营` 为正圆，`山界`、铁路与军衔清晰锐利。
- **全自动真实时段光影**：根据本地时间自动切换晨露、白天（晴/雨按真实概率随机）、黄昏、傍晚煤油灯。
- **纯 TS 零 WASM 神经 AI（5 档单模型梯队）**：默认加载 `public/models/junqi_s4_ultra_u6_1_4x2_1_int8.jzw`（`83.7K` 参数，`1+4×2+1`，`94.09 KB` raw / `89.21 KB` `gz-9`，纯 TS 4 档基准 `391/3/6 = 98.50%`）。通过「温度 `T` + 漏招概率 `blunderProb`」映射为 **新兵 / 排长 / 营长 / 旅长 / 军长** 5 档（相邻 `ΔELO`：`+354 → +279 → +233 → +161`），并由 **`value` 头驱动双向求和协商**（带冷却与僵持判定）。
- **独立 `/lite` 极简彩蛋模式**：复用同一套 3D 棋盘与交互，去掉庭院弧形背景、WebP 贴图下载、雨丝粒子、动态阴影与天气切换，改为纯色底与无阴影平光并直达对局视角，自动加载 `16.80 KB` `S5 INT4` 彩蛋模型（模型 `gz-9 = 15.46 KB`）。
- **离线 PWA 与物理音效**：支持 iPad Safari「添加到主屏幕」离线游玩；自适应操作托盘；Web Audio 翻子/滑纸/吃子/爆炸/排雷音效常开无底噪。

## 本地开发、测试与构建

```bash
npm install
npm run dev          # 3D 主站: /  |  极简彩蛋: /lite
```

运行单元测试、网页 4 档评测与生产构建：

```bash
npm test             # 7 个测试文件 / 39 项 Vitest 用例
npm run build        # tsc 类型检查 + Vite 生产打包
npm run preview -- --port 4173
```

## 文档
- 规则说明：[陆战棋规则说明.md](./陆战棋规则说明.md)
- 架构说明：[ARCHITECTURE.md](./ARCHITECTURE.md)
- AI 训练框架：[junqi-zero/README.md](./junqi-zero/README.md)
- 蒸馏与拓扑消融论文：[junqi-zero/PAPER.md](./junqi-zero/PAPER.md)

## License
[MIT](./LICENSE)
