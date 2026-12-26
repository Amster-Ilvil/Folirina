# Folirina 3.2.0 R37 — 局部蒙版直贴的深浅交界增强

基于 R36 + PR20 原样继续独立实现。原有 LaMa、白底回传、滤色、字层移动/缩放和其他编辑操作不变。只改变「中日文字图层替换 → 局部蒙版直贴」中已核验的黑底/白供图错配区域。

## 根因与修复
- R36 的局部色调转换逐像素地受纯黑/纯白证明边界限制，并使用固定的较细白边，造成同一笔画跨越深浅交界时描边不够连续；密集字内部笔画显示不清。
- R37 从原字实际白描边和译字墨迹骨架测量自适应边宽；按欧氏距离场输出抗锯齿轮廓、独立计算墨迹 alpha，并在经过验证的有限过渡带内一次性合成，避免硬切换。字形闭孔的内描边受局部距离约束，保留暗色中心，不整块填白。
- 根据模型原始蒙版、连通域及纯色证据筛选边缘，避免从相邻画线生成新描边。纯黑旧底单独恢复；无新字迹证据的极小边缘白片避免覆盖已配准暗线。
- 增加可选「深浅交界框统一白字」。默认关闭，不改变原来黑字白描边风格。勾选时，对符合黑/白纯底证据、实际字形支持足够且没有彩色的同一个框整体输出白字黑边，避免逐字随画面颜色切换。不能通过证据检查时沿用原风格。白字和保留原风格各自生成独立预览文件。
- 原未翻译拟声词仍保持高清原图，蒙版之外逐像素不变，不写成品，不覆盖原图。

## 实现参考
独立实现，没有引入第三方代码或重型模型依赖。参考：
- [BallonsTranslator](https://github.com/dmMaze/BallonsTranslator) — 字形蒙版与文本效果分层、统一排版风格。
- [manga-image-translator](https://github.com/zyddnys/manga-image-translator) — 局部去字与字形渲染独立。
- [FreeType stroker](https://github.com/freetype/freetype/blob/master/src/base/ftstroke.c) — 字形轮廓和笔画外扩思想。
- [libass outline](https://github.com/libass/libass/blob/master/libass/ass_outline.c) — 轮廓描边与图形栅格化。
- [OpenCV distance transform](https://github.com/opencv/opencv/blob/4.x/modules/imgproc/src/distransform.cpp) — 距离场。
- [ImageMagick morphology](https://github.com/ImageMagick/ImageMagick/blob/main/MagickCore/morphology.c) — 形态学与边界保护。

## 验证
同一真实 JP/CN 页面、同一正式配准、同一真实 Koharu 1152 ONNX 推理输出。R37 保留风格仅在问题框内较 R36 改变 7,418 像素；其他所有框及未译拟声词输出逐像素不变。新模式保持 4 组译字成功、1组未翻译保留，蒙版外变化 0。两种模式均实际输出；Qt 中真实模型缓存的按钮、选框、原样保留、白字开关、保存及重开复测通过。完整回归57脚本、4个pytest用例通过；最终版本新增5项描边测试，并重新检查7个受影响入口，235 项控件信号已核验。Mac/Windows及原生高分辨率模型仍待本机验证。
