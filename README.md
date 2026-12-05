# The Ultra-Scale Playbook 中文版

Hugging Face Nanotron 团队开源教材 [The Ultra-Scale Playbook: Training LLMs on GPU Clusters](https://huggingface.co/spaces/nanotron/ultrascale-playbook)（Nouamane Tazi 等, 2025）的中文版，涵盖单卡基础、DP/ZeRO、TP/SP、CP/Ring Attention、PP、EP/5D 并行、集群调优实测、GPU 底层与 FP8 训练、参考文献及附录 A0–A3 全部内容。

## 在线阅读

- 交互精学版：https://seanium.github.io/ultrascale-playbook-cn/guide/
- 完整译文版：https://seanium.github.io/ultrascale-playbook-cn/

页面顶部支持在同一章节的两个版本之间直接切换。

## 两个版本的区别

- **交互精学版（`/guide/`）**：保留原书全部 80 张图解、17 个交互式 Plotly 基准图表与关键源码，按工程逻辑重新组织排版，补充原书跳步的公式推导，并内置汉化版显存预测器（源自原仓库 `memory.js`）与各章交互计算组件。
- **完整译文版（`/`）**：对应原书逐段完整翻译，保留全部原图、Plotly 图表、代码、注释与参考文献。

## 目录结构

- `content/`：完整译文版 Markdown 源文件
- `content-guide/`：交互精学版 Markdown 源文件
- `site-src/`：页面样式与交互组件脚本
- `build.mjs`：双版本静态站点构建脚本
- `docs/`：静态构建输出（GitHub Pages 发布目录）

## 本地构建

```bash
npm install
npm run build
```

## 原著

原著来自 Hugging Face Nanotron 团队：[nanotron/ultrascale-playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)。
