# 军棋 3D (Luzhanqi)

怀旧风格的中国陆战棋（翻棋）3D Web PWA：**Vite + TypeScript + Three.js (`WebGPURenderer`) + SolidJS + `vite-plugin-pwa` + Vitest**。

## 特性
- **怀旧庭院 3D 场景**：纯 3D 弯曲摄影棚弧形背景，菜单视角正视院子全景，点击「开始游戏」平滑低头俯视地面棋盘。
- **真实做旧折叠纸质棋盘**：等比 `1318×2048` 程序化旧纸纹理、十字折痕法线贴图、不规则破损毛边与柔和接地影；`行营` 为正圆，`山界`、铁路与军衔清晰锐利。
- **全自动真实时段光影**：根据本地时间自动切换晨露、白天（晴/雨按真实概率随机）、黄昏、傍晚煤油灯。
- **完整翻棋规则与异步 AI**：纯 TS 规则引擎（13 项 Vitest 单元测试），独立 Web Worker 运行三档难度 AI（入门 / 进阶 / 大师）。
- **离线 PWA**：预缓存全部 WebP 背景图、图标与 Worker，支持 iPad Safari「添加到主屏幕」全屏离线游玩。
- **自适应交互与音效**：宽屏右侧竖排、窄屏上方横排操作托盘（返回、悔棋、求和、认输）；Web Audio 物理翻子/滑纸/吃子/爆炸/排雷音效常开，无持续底噪。

## 本地开发与构建

```bash
npm install
npm run dev
```

运行单元测试与生产构建：

```bash
npm test
npm run build
```

## 文档
- 规则说明：[陆战棋规则说明.md](./陆战棋规则说明.md)
- 架构说明：[ARCHITECTURE.md](./ARCHITECTURE.md)

## License
[MIT](./LICENSE)
