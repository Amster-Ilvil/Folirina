# Folirina v3.1.3

**跨平台漫画高清重制与中文文字迁移工作台**

本次发布基于 Folirina `main` 的 3.1.3 版本，在 v3.0.0 基础上更新桌面工作区、图像处理及网页版。

## 主要更新

- **提取与回贴**：增加独立的文字区域提取、导入、配准、修复与回贴流程，并完善手动复核和工作区状态管理。
- **文字迁移与图像处理**：改善区域边界、字形保护、局部修复及彩色背景、深色气泡和网点纹理的处理。
- **人工复核**：完善选区、局部修复、文字重排、局部对比及项目状态保存。
- **批量与模型运行时**：完善页级缓存、继续处理、Koharu 检测及可选 LaMa 修复路径。
- **网页版**：更新工作台布局和简体中文／日语／英语界面，优化画布与页面列表性能，并加入可选 CTD 批量候选复核。

## 下载对应平台

| 平台 | 文件 |
| --- | --- |
| macOS Apple Silicon (arm64) | `Folirina_3.1.3_macOS_AppleSilicon.dmg`、`.app.zip` |
| macOS Intel (x86_64) | `Folirina_3.1.3_macOS_Intel.dmg`、`.app.zip` |
| Windows x64 | `Folirina_3.1.3_Windows_x64.zip` |
| Linux x64 | `Folirina_3.1.3_Linux_x64.tar.gz` |

另附 `SHA256SUMS.txt` 和 `BUILD-INFO.txt`，可校验安装包及对应构建提交。

## 安装须知

- 安装包不捆绑大型模型权重。可选模型可在模型中心按需配置。
- macOS 构建采用 ad-hoc 签名，未经过 Apple 公证；首次启动可能需要在「隐私与安全性」中允许。
- GPU 加速及可选 OCR、检测和修复功能取决于平台、驱动和模型运行时。
- 报告问题时，请附操作系统、处理模式和匿名化诊断信息，勿上传私人原图、凭据或项目缓存。

完整源码与使用指南见 [Folirina README](https://github.com/Amster-Ilvil/Folirina#readme)。
