# R49 去掉 OCR

以当前 Folirina Core 运行源码为底，删除本项目不再使用的文字识别路径。

- 直接贴图、精准蒙版、挖孔揭示、透明文字和提取回贴都不做 OCR。Koharu 仍只做版面/区域检测，LaMa 仍只做既有清字修补。
- 删除 PaddleOCR、Manga OCR、Baberu、48px、Hayai、NDLOCR-Lite、Apple Live Text、外部 OCR 结果导入，以及 MTU 识字重排模式。
- 删除空的 OCR 运行模块和 Paddle / Hayai / Apple Live Text 等识别配置字段。旧项目文件仍可打开，多余字段会被忽略。
- 模型中心不再下载或安装 OCR 权重。Koharu Layout 与 LaMa Manga 保留。
- 区域复核里原来的 OCR 入口改为手动排字：只接受输入或粘贴中文，不再调用识别引擎。
- 语义版面使用内置启发式分析。
- 旧项目配置仍可打开。旧的 `mtu_replace` 会落到直接贴图。
- 源码包不含模型权重、漫画原图或本机配置。
