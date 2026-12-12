import {message} from './messages.js';
const labels = {
  "未配对或已设跳过": ["Unpaired or marked to skip", "未ペアまたはスキップ指定"],
  "按处理结果筛选": ["Filter by outcome", "結果で絞り込み"],
  "所有记录": ["All records", "すべての記録"],
  "点击页码定位，仅切换页面，不会确认结果。": ["Choose a page to inspect it. This never approves a result.", "ページ番号で移動します。結果は承認されません。"],
  "匹配页数": ["Matching pages", "該当ページ数"],
  "素材或配对已变化，已清空上次记录。": ["Inputs or pairing changed. Previous log cleared.", "素材または対応が変わったため、前回の記録を消去しました。"],
  "释放内存": ["Release memory", "メモリを解放"],
  "上次运行记录": ["Last run by page", "直近のページ別記録"],
  "已释放内存，保留模型缓存。": ["Model unloaded. Cache retained.", "モデルを解放し、キャッシュは保持しました。"],
  "区域": ["Regions", "領域"],
  "手动模式无需模型": [
    "Manual: no model needed",
    "手動はモデル不要"
  ],
  "手动模式无需模型。对齐后在 TARGET 画布上标记文字迁移区域。": [
    "Manual editing needs no model. Align first, then mark text on the target.",
    "手動編集はモデル不要。位置合わせ後に文字領域を選択します。"
  ],
  "模型与批量替换": [
    "Models & batch",
    "モデル・一括置換"
  ],
  "可选": [
    "Optional",
    "任意"
  ],
  "文字检测器": [
    "Text detector",
    "文字検出器"
  ],
  "模型直链（可选）": [
    "Model file URL (optional)",
    "モデル直リンク（任意）"
  ],
  "填写模型文件的 HTTPS 链接，留空时点击下载才会访问发布源。文件校验通过后保存在本机。": [
    "Use an HTTPS file URL. Leave blank to use the publisher only when you click Download. Verified files are cached locally.",
    "HTTPS のファイル URL を指定。空欄ならダウンロード時のみ配布元に接続します。検証後、端末内に保存します。"
  ],
  "下载模型": [
    "Download",
    "ダウンロード"
  ],
  "导入模型": [
    "Import file",
    "ファイル読込"
  ],
  "检查缓存": [
    "Check cache",
    "保存状態を確認"
  ],
  "清除此模型": [
    "Clear model",
    "モデルを削除"
  ],
  "替换范围": [
    "Replace on",
    "置換範囲"
  ],
  "仅当前页": [
    "Current page only",
    "現在のページのみ"
  ],
  "全部页面": [
    "All pages",
    "全ページ"
  ],
  "仅替换已配准页面中通过检查的白底文字。跳过已编辑页。请逐页复核后导出。": [
    "Only verified white backgrounds on aligned pages. Edited pages are skipped. Review each result before export.",
    "位置合わせ済みの白背景文字のみを検査し、編集済みページはスキップします。出力前に各ページを確認してください。"
  ],
  "开始替换": [
    "Run replacement",
    "置換を開始"
  ],
  "任务进度": [
    "Task progress",
    "進行状況"
  ],
  "停止任务": [
    "Stop",
    "停止"
  ],
  "逐页记录": [
    "Page log",
    "ページ別の記録"
  ],
  "已缓存": [
    "Cached",
    "保存済み"
  ],
  "已载入": [
    "Loaded",
    "読込済み"
  ],
  "未缓存": [
    "Not cached",
    "未保存"
  ],
  "请先下载或导入模型。": [
    "Download or import a model first.",
    "先にモデルを取得してください。"
  ],
  "手动模式可继续使用。": [
    "Manual editing remains available.",
    "手動編集は引き続き利用できます。"
  ],
  "仅删除此模型的本地缓存？不会删除漫画或工作区。": [
    "Clear this model’s cache? Your images and project will not be deleted.",
    "このモデルのキャッシュのみ削除しますか？画像と作業内容は保持されます。"
  ],
  "请输入不含账号密码的 HTTPS 文件直链。": [
    "Use a direct HTTPS file URL without credentials.",
    "認証情報を含まない HTTPS 直リンクを指定してください。"
  ],
  "模型获取失败，请检查网络、跨域权限、校验值与存储空间。": [
    "Check the connection, CORS, model checksum and free space.",
    "通信、CORS、チェックサム、空き容量を確認してください。"
  ],
  "模型文件与此版本不匹配或无法保存，请检查文件及空间。": [
    "Wrong model file or storage error. Check the file and free space.",
    "ファイルが異なるか保存できません。ファイルと空き容量を確認してください。"
  ],
  "缓存不可用，请检查浏览器存储权限。": [
    "Cache unavailable. Check storage permissions.",
    "保存できません。ブラウザーの保存権限を確認してください。"
  ],
  "模型组件不可用，请刷新后重试。": [
    "Model tools unavailable. Reload and retry.",
    "モデル機能を利用できません。再読み込みしてください。"
  ],
  "正在下载": [
    "Downloading",
    "ダウンロード中"
  ],
  "正在校验": [
    "Verifying",
    "検証中"
  ],
  "正在保存": [
    "Saving",
    "保存中"
  ],
  "正在加载": [
    "Loading",
    "読込中"
  ],
  "正在检测": [
    "Detecting",
    "検出中"
  ],
  "正在处理": [
    "Processing",
    "処理中"
  ],
  "正在停止": [
    "Stopping",
    "停止中"
  ],
  "已停止": [
    "Stopped",
    "停止済み"
  ],
  "已完成": [
    "Finished",
    "完了"
  ],
  "替换失败，请检查模型与页面状态。": [
    "Replacement failed. Check the model and page status.",
    "置換失敗。モデルとページの状態を確認してください。"
  ],
  "已替换": [
    "Applied",
    "置換済み"
  ],
  "已跳过": [
    "Skipped",
    "スキップ"
  ],
  "出错": [
    "Errors",
    "エラー"
  ],
  "像素": [
    "px",
    "画素"
  ],
  "未配对": [
    "Unpaired",
    "未ペア"
  ],
  "尚未配准": [
    "Not aligned",
    "未調整"
  ],
  "已有编辑": [
    "Already edited",
    "編集済み"
  ],
  "未检测到文字": [
    "No text detected",
    "文字なし"
  ],
  "未通过安全检查": [
    "Safety checks failed",
    "安全確認できず"
  ],
  "页面已变化": [
    "Page changed",
    "ページ変更あり"
  ],
  "草稿未提交": [
    "Unsaved draft",
    "未確定の編集"
  ],
  "无可处理页面": [
    "No eligible pages",
    "対象ページなし"
  ],
  "自动候选待复核": [
    "Review automatic result",
    "自動候補を要確認"
  ],
  "导出含未复核的自动候选。确认以当前效果导出？此操作不会标为已复核。": [
    "Export includes unreviewed results. Export as shown? This does not mark them reviewed.",
    "未確認の自動候補を含みます。このまま出力しますか？確認済みにはなりません。"
  ],
  "自动候选待复核，建议放大检查后再导出，可撤销。": [
    "Review the automatic result at higher zoom before exporting. You can undo it.",
    "自動候補を拡大確認してから出力してください。取り消せます。"
  ],
  "批处理进行中，请先停止或等待完成。": [
    "Batch in progress. Stop it or wait until it finishes.",
    "一括処理中です。停止するか終了をお待ちください。"
  ],
  "撤销自动候选后再调配准": ["Undo the automatic candidate before changing alignment.", "自動候補を取り消してから位置合わせを変更してください。"],
  "自动候选的配准已变化，请撤销候选后重新处理。": [
    "Alignment changed. Undo the automatic result before retrying.",
    "位置合わせが変わりました。候補を取り消して再実行してください。"
  ],
  "Folirina Web v0.3.9 · 漫画修复工作台": ["Folirina Web v0.3.9 · Manga editor", "Folirina Web v0.3.9 · 漫画編集"],
  "漫画文字迁移 · 浏览器本地工作台": ["Local manga lettering", "漫画の文字移植"],
  "本地处理 · 不上传图片": ["Local processing · No uploads", "端末内で処理・アップロードなし"],
  "界面语言": ["Interface language", "表示言語"],
  "简体中文": ["简体中文", "简体中文"],
  "日本語": ["日本語", "日本語"],
  "打开工作区": ["Open project", "開く"],
  "保存工作区": ["Save project", "保存"],
  "导出整册 ZIP": ["Export ZIP", "全ページ ZIP"],
  "去复核 ↓": ["Review ↓", "確認 ↓"],
  "参数 ↓": ["Settings ↓", "設定 ↓"],
  "项目素材": ["Project files", "素材"],
  "分别导入两个版本的漫画。原始文件只留在你的浏览器中。": ["Import both editions. Images stay in your browser.", "両方の版を読み込みます。画像はブラウザ内に保存されます。"],
  "导入中文版 SOURCE": ["Import Chinese source", "中国語版を読み込む"],
  "中": ["CN", "中"],
  "已有中文译文": ["Chinese translation", "中国語訳"],
  "点击或拖放图片 / ZIP / CBZ": ["Add images / ZIP / CBZ", "画像・ZIP・CBZ を追加"],
  "0 页": ["0 pages", "0 ページ"],
  "原始译文": ["Translation", "翻訳元"],
  "导入日文 TARGET": ["Import Japanese target", "日本語版を読み込む"],
  "日": ["JP", "日"],
  "高清日文底图": ["Japanese original", "高解像度の日本語版"],
  "最终底图": ["Base image", "元画像"],
  "＋ 中文版文件夹": ["＋ CN folder", "＋ 中国語版"],
  "＋ 日文版文件夹": ["＋ JP folder", "＋ 日本語版"],
  "页面配对与列表": ["Page pairs", "ページ一覧"],
  "页面配对": ["Page pairs", "ページ対応"],
  "智能配对": ["Auto pair", "自動対応"],
  "按自然文件名顺序配对；不确定的页面请手工核对。": ["Paired by filename. Check uncertain matches.", "ファイル名順です。対応を確認してください。"],
  "配对页面列表": ["Paired pages", "対応ページ"],
  "导入两个版本后显示页面": ["Import both editions to see pages", "両方の版を読み込んでください"],
  "← 上一页": ["← Prev", "← 前へ"],
  "下一页 →": ["Next →", "次へ →"],
  "专注模式 (F)": ["Focus mode (F)", "集中モード (F)"],
  "⛶ 专注": ["⛶ Focus", "⛶ 集中"],
  "尚未选择页面": ["No page selected", "ページ未選択"],
  "显示模式": ["View", "表示モード"],
  "合成预览": ["Result", "合成"],
  "叠加检查": ["Overlay", "重ね表示"],
  "日文原图": ["Original", "日本語版"],
  "中文版对照": ["Source", "中国語版"],
  "对最后涂抹的选区分别显示红色 TARGET 清除候选与绿色 SOURCE 字形候选，只诊断不改动图片": ["Inspect removal (red) and source text (green) without changing the image", "赤は消去候補、緑は移植候補。画像は変更されません"],
  "差异掩码": ["Masks", "差分"],
  "修复工具": ["Editing tools", "編集ツール"],
  "涂抹迁移方式": ["Transfer method", "移植方法"],
  "使用局部背景颜色清除原日文，中文保持原色；黑白和彩色纯色气泡均可用，复杂纹理自动保护": ["Remove Japanese ink using the local background and retain Chinese ink colors", "周囲の背景色で日本語を消し、中国語の色を維持"],
  "透明底替换": ["Transparent", "透過置換"],
  "严格在笔刷覆盖区域内清除 TARGET 并迁入中文": ["Replace only inside the brush footprint", "筆跡内のみ消去して移植"],
  "挖孔替换": ["Cutout", "切り抜き"],
  "使用配准后的 SOURCE 真实纹理覆盖手工涂抹区域，仅作用于笔刷内，非纯色气泡也能使用；可能带入 SOURCE 扫描纹理": ["Copy aligned source texture inside strokes. Check for scan artifacts.", "筆跡内に位置合わせした素材を貼り付けます。色差に注意"],
  "纹理直贴": ["Texture", "質感貼付"],
  "原生精准蒙版区域处理（需要本机 Python 桌面引擎）；与桌面版同一 renderer": ["Requires the local Python engine", "ローカル Python エンジンが必要"],
  "精准蒙版(原生)": ["Precise (native)", "精密（ネイティブ）"],
  "左键按笔刷轨迹迁移；右键拖动恢复日文": ["Paint to transfer. Right-drag to restore.", "左で移植、右ドラッグで復元"],
  "自由涂抹": ["Brush", "ブラシ"],
  "拖动选择气泡椭圆区域": ["Drag inside a speech bubble", "吹き出しの内側をドラッグ"],
  "气泡迁移": ["Bubble", "吹き出し"],
  "拖动选择矩形文字区域": ["Drag a rectangular text area", "文字領域を矩形で選択"],
  "矩形迁移": ["Rectangle", "矩形"],
  "画笔涂白日文 / 底色填充": ["Fill with paper color", "背景色で塗りつぶす"],
  "遮罩清除": ["Erase", "消去"],
  "Alt + 单击取样，再画笔克隆": ["Alt-click to sample, then paint", "Alt＋クリックで採取してから描画"],
  "克隆修复": ["Clone", "複製"],
  "画笔恢复原始 TARGET 像素": ["Restore original Japanese pixels", "日本語版の画素を復元"],
  "恢复原图": ["Restore", "復元"],
  "撤销 Ctrl+Z": ["Undo Ctrl+Z", "元に戻す Ctrl+Z"],
  "重做 Ctrl+Shift+Z": ["Redo Ctrl+Shift+Z", "やり直す Ctrl+Shift+Z"],
  "人工复核": ["Manual review", "手動確認"],
  "拖动已放大的画布，不修改笔画或掩码": ["Drag the canvas without editing", "画像を変更せずに移動"],
  "平移": ["Pan", "移動"],
  "先用画笔涂抹需要分析的区域，再切换差异掩码；仅分析，不修改图像": ["Mark an area to inspect differences without editing", "範囲を塗って差分を確認。画像は変更されません"],
  "差异检查": ["Inspect", "差分確認"],
  "笔宽 (px)": ["Size (px)", "太さ (px)"],
  "直接输入画笔大小，单位像素": ["Brush width in pixels", "ブラシ幅（ピクセル）"],
  "+ 中文绿笔": ["+ CN green", "＋ 中国語・緑"],
  "− 中文绿笔": ["− CN green", "− 中国語・緑"],
  "+ 日文红笔": ["+ JP red", "＋ 日本語・赤"],
  "− 日文红笔": ["− JP red", "− 日本語・赤"],
  "撤销掩码": ["Undo mask", "戻す"],
  "重做掩码": ["Redo mask", "やり直す"],
  "放弃候选": ["Discard", "破棄"],
  "预览修复": ["Preview", "プレビュー"],
  "确认应用掩码": ["Apply masks", "マスクを適用"],
  "等待导入中日图片": ["Import both editions", "中国語版と日本語版を読み込む"],
  "分别导入中文版与日文底图。同页配准完成后，用差异检查圈选文字。": ["Choose the translation and the Japanese original. After alignment, use Inspect to mark text.", "両方の版を読み込み、位置合わせ後に「差分確認」で文字を選択します。"],
  "导入中文版": ["Add Chinese", "中国語版を追加"],
  "导入日文版": ["Add Japanese", "日本語版を追加"],
  "无 AI 模型": ["No AI", "AI 不使用"],
  "高清底图保护": ["Original resolution", "解像度維持"],
  "纯浏览器运行": ["Browser only", "ブラウザ内処理"],
  "漫画图像编辑画布": ["Manga canvas", "漫画編集キャンバス"],
  "未加载图片": ["No image", "画像なし"],
  "选择迁移区域时请避开气泡边框和人物线条": ["Keep selections clear of bubble edges and artwork", "吹き出しの枠や人物の線を避けてください"],
  "显示": ["Zoom", "表示"],
  "漫画显示比例": ["Canvas zoom", "表示倍率"],
  "适应窗口": ["Fit window", "全体"],
  "适应宽度": ["Fit width", "幅に合わせる"],
  "自定义显示百分比": ["Custom zoom percentage", "倍率を指定"],
  "返回复核 ↑": ["Review ↑", "確認へ ↑"],
  "局部处理": ["Inspector", "編集設定"],
  "不依赖 OCR / AI。对齐后在 TARGET 画布上标记文字迁移区域。": ["Align first, then mark text on the target.", "位置合わせ後に文字領域を選択します。"],
  "调整": ["Adjust", "調整"],
  "掩码": ["Masks", "マスク"],
  "导出": ["Export", "出力"],
  "对应中文页": ["Source page", "対応する中国語ページ"],
  "无对应页": ["Unpaired", "対応なし"],
  "导出时跳过此页": ["Skip on export", "出力時に除外"],
  "图像对齐": ["Alignment", "位置合わせ"],
  "自动配准": ["Auto align", "自動調整"],
  "重置": ["Reset", "初期化"],
  "水平偏移 X": ["Offset X", "横位置 X"],
  "垂直偏移 Y": ["Offset Y", "縦位置 Y"],
  "相对缩放": ["Scale", "倍率"],
  "操作说明": ["How it works", "操作説明"],
  "页面配对不等于图像配准：选择页面后自动计算特征配准。未对齐前禁止迁移；偏移单位为 TARGET 像素。自动配准可识别画面特征，矫正横纵缩放、轻微旋转与剪切；不使用 AI 或 OCR。复杂非刚性变形建议桌面版。": ["Pages align automatically before transfer. Offsets use target pixels. For complex distortions, use the desktop app.", "ページ選択時に自動で位置合わせを行います。移植は完了後に可能です。オフセットは日本語版の画素単位です。複雑な歪みにはデスクトップ版をご利用ください。"],
  "未配准，选中页面后将自动计算": ["Select a page to align", "選択後に自動調整"],
  "迁移 / 修复参数": ["Transfer & repair", "移植と修復"],
  "中文深色像素阈值": ["Source ink threshold", "中国語の濃度しきい値"],
  "涂抹 / 修复画笔大小": ["Brush size", "ブラシの太さ"],
  "左键拖动：透明底替换或挖孔替换；右键拖动：直接恢复日文原图。两种模式严格限制在画笔覆盖范围，画笔 2–240 px；[ / ] 调整大小。": ["Left-drag to transfer, right-drag to restore. Adjust with [ and ] from 2 to 240 px.", "左で移植、右で復元。[ と ] で 2～240 px の範囲で変更。"],
  "清除底色": ["Paper color", "消去色"],
  "差异检查会以绿色标注 SOURCE 文字候选、红色标注 TARGET 日文清除候选；你可以分别补画/擦除，再预览修复并确认应用。候选掩码不自动应用，建筑与网点可能被误判。「透明底替换」自动估计原图背景色，只清除疑似日文墨迹，并贴上不褪色的中文；「挖孔替换」以估计的原始背景色清除笔刷区域再迁移中文。非纯色背景会改用配准后的 SOURCE 局部纹理（不涂白），边缘做柔和过渡；也可主动选择「纹理直贴」。纹理移植可能带入 SOURCE 的扫描色差，请在叠加检查中先确保配准精确。在本地原生引擎模式下，透明底/挖孔/纹理使用桌面版同名区域处理算法；网页 Lite 为简化实现。编辑都会保存到工作区/导出，切换模式不会自动改写以前的笔画。右键可恢复原始日文。": ["Green marks source text and red marks ink to remove. Check lines before applying. Transparent removes detected ink. Cutout fills the stroke before transfer. Textured areas may use aligned source pixels. Check color differences in Overlay. Changing modes preserves earlier strokes.", "緑は中国語、赤は消去候補です。線画を確認してから適用します。透過置換は文字だけを消し、切り抜きは筆跡を塗ってから移植します。複雑な背景では素材の質感を使用するため、重ね表示で色差を確認してください。変更前の筆跡は保持されます。"],
  "掩码复核设置": ["Mask review", "マスク確認"],
  "辅助识别彩色背景黑字白描边（实验性，默认关闭）": ["Detect white outlines around black text on color (experimental)", "カラー背景の黒文字の白縁を検出（試験機能）"],
  "先用差异检查圈选，再用画布上方的画笔修正掩码。绿色是要保留的中文、红色是要清除的日文。候选可能误选建筑线条；必须先预览再确认，未确认不会更改原图。": ["Mark with Inspect, refine green source and red removal masks, then preview and apply. Check artwork for false detections.", "差分確認で範囲を指定し、緑の中国語と赤の消去候補を修正します。線画の誤検出を確認し、プレビュー後に適用します。"],
  "背景修补方式": ["Background repair", "背景修復"],
  "TARGET 局部邻域修复（默认）": ["Local neighbors (default)", "周辺補間（標準）"],
  "SOURCE 配准纹理（可能有色差）": ["Source texture (check colors)", "素材の質感（色差注意）"],
  "TARGET 定向线条修复（实验性，须预览）": ["Directional lines (experimental)", "線の補間（試験機能）"],
  "此功能只修改人工审核的红绿像素。「TARGET 定向线条修复」是可选实验模式：仅在文字掩码两端找到连续细线证据时才接线，其余维持普通邻域插值。仍可能误连漫画线条，务必预览检查。线条、彩色渐变和网点无法保证完美恢复。右键在掩码视图擦除红色候选。": ["Only reviewed masks change. Directional repair may join unrelated lines. Check gradients and tones in preview. Right-click to erase red marks.", "確認したマスクのみ変更します。線の誤接続、グラデーション、トーンをプレビューで確認してください。右ボタンで赤を消せます。"],
  "成品导出": ["Export settings", "出力設定"],
  "成品图片格式": ["Image format", "画像形式"],
  "PNG · 无损（默认）": ["PNG · Lossless (default)", "PNG・可逆（標準）"],
  "WebP · 可调整质量": ["WebP · Adjustable", "WebP・品質指定"],
  "JPEG · 可调整质量": ["JPEG · Adjustable", "JPEG・品質指定"],
  "压缩质量": ["Quality", "品質"],
  "（PNG 为无损原图输出）": ["(PNG is lossless)", "（PNG は可逆）"],
  "只影响“当前页 / 整册”成品导出，不改变原始 TARGET 分辨率、工作区 ZIP 或已保存的编辑像素。WebP/JPEG 使用浏览器编码器，不调用桌面版 Caesium 或 Upscayl。": ["Only exported images are encoded. Original dimensions, project files and edits are preserved.", "出力画像だけを圧縮します。元の寸法、プロジェクト、編集内容は維持されます。"],
  "当前页面": ["Current page", "現在のページ"],
  "0 次编辑": ["0 edits", "編集 0 件"],
  "清空本页编辑": ["Clear page edits", "編集を消去"],
  "导出当前页 PNG": ["Export page PNG", "このページを PNG で出力"],
  "导出选区中的 SOURCE 字形候选与 TARGET 清除候选，供人工核验": ["Export separate source and removal candidates for review", "移植候補と消去候補を別々に出力"],
  "导出差异掩码 ZIP": ["Export masks ZIP", "差分マスク ZIP"],
  "使用提示": ["Quick guide", "使い方"],
  "① 调整中日图片对应和偏移，查看对照。": ["① Check page pairs and offsets.", "① 対応ページと位置を確認。"],
  "② 点击「自动配准」，用「叠加检查」核对画框。": ["② Auto align, then verify in Overlay.", "② 自動調整後に重ね表示で確認。"],
  "③ 简单气泡可自由涂抹；复杂背景请用「差异检查」修正红绿掩码，并在预览后确认应用。": ["③ Brush simple areas. For complex backgrounds, inspect and preview masks before applying.", "③ 単純な背景はブラシで、複雑な背景は差分を確認してプレビュー後に適用。"],
  "④ 用清除、克隆、恢复画笔微调。克隆笔先按住 Alt 点击取样。": ["④ Use Erase, Clone or Restore. Alt-click to sample.", "④ 消去・複製・復元で調整。Alt＋クリックで採取。"],
  "⑤ 保存工作区 ZIP 可在下次继续编辑。": ["⑤ Save a project ZIP to resume later.", "⑤ 再開するにはプロジェクトを ZIP で保存。"],
  "处理中": ["Processing", "処理中"],
  "请不要关闭页面": ["Keep this page open", "ページを閉じないでください"],
  "原生功能需要启动本机 Folirina Python 服务。GitHub Pages 仍为免费纯浏览器 Lite 版。": ["Start the local Python service for native features. GitHub Pages uses Lite.", "ネイティブ機能にはローカル Python サービスが必要です。"],
  "引擎：浏览器 Lite": ["Engine · Browser Lite", "ブラウザ Lite"],
  "原生功能需要从本机启动 python tools/web_bridge.py": ["Run python tools/web_bridge.py locally", "ローカルで python tools/web_bridge.py を実行"],
  "仅浏览器": ["Browser only", "ブラウザのみ"],
  "原生引擎说明": ["Native engine guide", "ネイティブ版の説明"],
  "浏览器端仿射／透视配准 · 图片不经过服务器": ["Local affine / perspective alignment", "端末内でアフィン・射影変換"],
  "自定义": ["Custom", "カスタム"]
};
const picker=document.getElementById('language');
const dynamic=new Map();
const bindings=[];
let lang='zh-CN';
export function translate(text){
  if(lang==='zh-CN')return text;
  return labels[text]?.[lang==='ja'?1:0] ?? message(text,lang);
}
// Only bind the original interface. User file names and editable values stay untouched.
const walk=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
while(walk.nextNode()){
  const node=walk.currentNode, original=node.data, key=original.trim();
  if(Object.hasOwn(labels,key))bindings.push(()=>node.data=original.replace(key,()=>translate(key)));
}
const title=document.title;
for(const el of document.querySelectorAll('[title],[aria-label]')){
  for(const attr of ['title','aria-label']){
    const key=el.getAttribute(attr);
    if(key)bindings.push(()=>el.setAttribute(attr,translate(key)));
  }
}
export function write(el,key,attr='textContent'){
  dynamic.set(el.id+':'+attr,{el,key,attr});
  const next=translate(key);
  if(el[attr]!==next)el[attr]=next;
}
function apply(){
  lang=picker.value;
  document.documentElement.lang=lang;
  document.title=translate(title);
  for(const update of bindings)update();
  for(const {el,key,attr} of dynamic.values())write(el,key,attr);
}
try{
  const saved=localStorage.getItem('folirina.language');
  if(['en','ja','zh-CN'].includes(saved))picker.value=saved;
}catch{}
apply();
picker.addEventListener('change',()=>{
  apply();
  try{localStorage.setItem('folirina.language',lang);}catch{}
});
