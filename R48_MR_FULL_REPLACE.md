# R48 MR 完整替换
以 Folirina Core v3.2.0 R47 为底，只把 manga-remake-ui 的完整原像素替换接入现有 MR 模式。

- 蒙版合成改为上游当前完整替换规则：气泡纸面、外部共线保护、变化先验补漏。
- 检测只使用本机已安装的 Koharu（1152 ONNX，或本机 HighRes / 1152 目录），不下载、不改用 manga-remake-ui 的 `koharu.safetensors`。
- 本机若已有 RoMa 权重与运行库，才做分镜残余位移；缺失时跳过，不中断直覆。
- 蒙版内仍是对齐后的供图像素，蒙版外仍是原日文像素。不调用旧 Direct、LaMa 或重新排字。
- 未把 manga-remake-ui 的界面、配对、导出或模型下载并入 Folirina。
