// Keep the Chinese source text as the key. Only translate complete UI messages.
const labels = {
  '没有已导入的图片':['No images imported','画像が読み込まれていません'],
  '图片读取失败':['Could not read the image','画像を読み込めませんでした'],
  '原生引擎未连接':['Native engine disconnected','ネイティブエンジンに接続されていません'],
  '原生引擎操作失败':['Native processing failed','ネイティブ処理に失敗しました'],
  '当前页没有原生透视配准矩阵，请重新执行自动配准':['Missing native perspective transform. Run auto-alignment again.','このページにネイティブの射影変換行列がありません。自動位置合わせをやり直してください。'],
  '这页含浏览器人工复核记录，请切换到 Lite 引擎再预览或导出，以免遗漏已应用的掩码。':['This page has manually reviewed masks. Switch to Lite to include them in previews and exports.','手動で確認したマスクがあります。適用済みのマスクをプレビューや書き出しに含めるには Lite に切り替えてください。'],
  '当前页未完成原生配准，不能迁移文字':['Complete native alignment before transferring text.','文字を移す前にネイティブエンジンで位置合わせを完了してください。'],
  '原生 PNG 解码失败':['Could not decode the native PNG','ネイティブ処理の PNG をデコードできませんでした'],
  '引擎：原生 Python':['Engine · Native Python','ネイティブ Python'],
  '引擎：浏览器 Lite':['Engine · Browser Lite','ブラウザ Lite'],
  '已连接本机原生引擎':['Local engine connected','ローカルエンジンに接続済み'],
  '本机 OpenCV 配准 + 原版 Folirina 区域函数，所有图片仅发送到 127.0.0.1':['Local OpenCV alignment and original Folirina region processing. Images go only to 127.0.0.1.','ローカルの OpenCV と Folirina 本来の領域処理を使用します。画像の送信先は 127.0.0.1 のみです。'],
  '免安装 Lite':['Lite · No installation','Lite · インストール不要'],
  '完整版：在安装了 Folirina 的电脑运行 python tools/web_bridge.py，访问 http://127.0.0.1:8765/':['For the full version, run python tools/web_bridge.py on a computer with Folirina installed and visit http://127.0.0.1:8765/','フル版を使うには、Folirina をインストールしたパソコンで python tools/web_bridge.py を実行し、http://127.0.0.1:8765/ を開いてください。'],
  '切换引擎会改变现有编辑的合成效果。建议先保存工作区，确认切换？':['Switching engines changes how existing edits look. Save your workspace first if needed. Switch engines?','エンジンを切り替えると編集済みの画像の仕上がりが変わります。先に作業内容の保存をおすすめします。切り替えますか？'],
  '原生引擎模式：配准及区域合成使用桌面 Python 代码':['Native mode uses desktop Python for alignment and compositing.','ネイティブモードではデスクトップ版の Python で位置合わせと領域合成を行います。'],
  '已返回纯浏览器 Lite 模式':['Back in browser-only Lite mode','ブラウザのみで動作する Lite モードに戻りました'],
  '自定义':['Custom','カスタム'],
  '精准蒙版需要本地原生 Python 引擎，请先启动 web_bridge.py':['Precise masks require local Python. Start web_bridge.py first.','精密マスクにはローカルの Python が必要です。先に web_bridge.py を起動してください。'],
  '精准蒙版：直接使用桌面 Python 的 Precise Region 处理器':['Precise mask uses the desktop Python Precise Region tool.','精密マスクはデスクトップ版 Python の Precise Region を使用します。'],
  '纹理直贴：复杂背景从已配准的中文 SOURCE 迁入纹理和文字，仅作用于笔刷内':['Texture transfer copies aligned SOURCE texture and text inside the brush on complex backgrounds.','質感貼付では、複雑な背景のブラシ範囲内に位置合わせ済みの SOURCE の質感と文字を移します。'],
  '挖孔替换：纯色气泡清底；复杂背景转为配准纹理移植':['Cutout clears solid bubbles and transfers aligned textures on complex backgrounds.','切り抜き置換では、単色の吹き出しを消去し、複雑な背景には位置合わせ済みのテクスチャを移します。'],
  '透明底替换：纯色气泡清旧字；复杂背景使用柔边 SOURCE 纹理':['Transparent replacement clears old text in solid bubbles and blends SOURCE textures on complex backgrounds.','透過置換では、単色の吹き出しの旧文字を消し、複雑な背景には SOURCE のテクスチャをぼかしてなじませます。'],
  '重新导入将清除尚未保存的编辑。请确认已保存工作区。':['Reimporting clears unsaved edits. Have you saved your workspace?','再読み込みすると未保存の編集が消えます。作業内容を保存しましたか？'],
  '读取图片':['Reading images','画像を読み込み中'],
  '没有找到支持的图片（PNG / JPG / WebP / BMP / GIF）':['No supported images found (PNG / JPG / WebP / BMP / GIF)','対応画像がありません（PNG / JPG / WebP / BMP / GIF）'],
  '单批最多导入 1000 页':['Import up to 1,000 pages at a time','一度に読み込めるのは 1,000 ページまでです'],
  '未命名':['Untitled','無題'],
  '未配对':['Unpaired','未ペア'],
  '已配准':['Aligned','位置合わせ済み'],
  '配准中':['Aligning','位置合わせ中'],
  '配准失败':['Alignment failed','位置合わせ失敗'],
  '待配准':['Pending alignment','位置合わせ待ち'],
  '已跳过':['Skipped','スキップ済み'],
  '导入日文 TARGET 后显示页面':['Import Japanese TARGET images to see pages here.','日本語の TARGET 画像を読み込むとページが表示されます。'],
  '页面配对与列表':['Pages & pairing','ページ一覧とペア設定'],
  '尚未选择页面':['No page selected','ページ未選択'],
  '不配对中文页':['No Chinese page','中国語ページと組み合わせない'],
  '正在自动配准当前页，请等待完成后再涂抹迁移':['Aligning this page. Wait for alignment to finish before brushing.','このページの位置合わせが終わるまでブラシ操作をお待ちください。'],
  '尚未配对中文 SOURCE':['No Chinese SOURCE paired','中国語の SOURCE が未設定です'],
  '尚未对齐：系统将自动计算，未对齐前禁止文字迁移':['Text transfer will be available after automatic alignment.','自動位置合わせが完了すると文字を移せます。'],
  '按自然文件名顺序配对；请手工核对。':['Paired in natural filename order. Check each pair.','ファイル名の自然順で組み合わせます。各ペアを確認してください。'],
  '修改 SOURCE 配对会改变本页已有迁移结果，确定继续？':['Changing SOURCE affects existing transfers on this page. Continue?','SOURCE を変更すると、このページの転写結果が変わります。続けますか？'],
  '重新对齐会改变本页已有文字迁移效果。请先保存工作区，确定重新对齐？':['Realigning changes existing text transfers. Save your workspace first. Realign now?','位置合わせをやり直すと転写結果が変わります。先に作業内容を保存してください。やり直しますか？'],
  '正在重新配准':['Realigning','位置合わせをやり直しています'],
  '匹配 SOURCE 和 TARGET 结构特征...':['Matching SOURCE and TARGET features…','SOURCE と TARGET の特徴点を照合中…'],
  '正在自动配准，暂不可涂抹迁移...':['Aligning automatically. Brush transfer paused…','自動位置合わせ中はブラシ転写を使用できません…'],
  '不可靠的特征匹配':['Unreliable feature matches','特徴点の一致度が低すぎます'],
  '当前页正在配准，请等待':['Aligning this page. Please wait.','このページの位置合わせ中です。お待ちください。'],
  '重置对齐会影响当前页的已有文字迁移，确定继续？':['Resetting alignment affects existing transfers on this page. Continue?','位置合わせをリセットすると、このページの転写結果が変わります。続けますか？'],
  '已重置对齐':['Alignment reset','位置合わせをリセットしました'],
  '智能配对会改变页面对应关系，从而影响已编辑页面的迁移效果。是否继续？':['Smart pairing can change page matches and affect existing transfers. Continue?','スマートペアリングでページの組み合わせや転写結果が変わることがあります。続けますか？'],
  '非 AI 页面结构配对':['Matching page structure without AI','AI を使わずページ構造を照合中'],
  '提取小尺寸结构特征...':['Extracting features from thumbnails…','縮小画像から特徴を抽出中…'],
  '智能配对已完成；相似图片或封面仍可能配错，请核对后导出':['Pairing complete. Check similar images and covers before exporting.','ペア設定が完了しました。書き出す前に類似画像や表紙の組み合わせを確認してください。'],
  '请先配对并自动配准这一页':['Pair and auto-align this page first.','先にこのページのペア設定と自動位置合わせを行ってください。'],
  '先用「◉ 差异检查」涂抹需要分析的区域':['Use ◉ Inspect to mark the area to analyze.','「◉ 差分確認」で分析範囲を塗ってください。'],
  '选区太大，请分成较小区域检查（上限400万像素）':['Check smaller areas of up to 4 million pixels each.','範囲を 400 万ピクセル以内に分けて確認してください。'],
  '请先使用「差异检查」框出需要处理的区域':['Select an area with Inspect first.','先に「差分確認」で処理範囲を囲んでください。'],
  '缺少审阅区域':['No review area','確認範囲がありません'],
  '人工掩码审阅目前仅支持免安装 Lite 引擎。请切换 Lite 后使用':['Switch to Lite to review masks manually.','マスクの手動確認には Lite に切り替えてください。'],
  '当前页没有掩码审阅':['No mask to review on this page','このページに確認用のマスクがありません'],
  '请先用红绿掩码补画/擦除工具进行人工修正，再申请修复':['Add to or erase from the red and green masks before repairing.','修復前に赤と緑のマスクを描き足すか消して修正してください。'],
  '尚有未应用的掩码修订。本次文件只包含已应用的编辑，不包含这份草稿。仍然继续？':['The file will include applied edits only. Your mask draft will be excluded. Continue?','ファイルには適用済みの編集のみが含まれ、未適用のマスク修正は含まれません。続けますか？'],
  '用「差异检查」在已配准页面上画出待核区域。':['Use Inspect to mark an area on an aligned page.','位置合わせ済みのページで「差分確認」を使い、確認範囲を指定してください。'],
  '已显示当前修订的临时预览；核对图像后可确认应用。':['Preview ready. Check the image before applying.','修正のプレビューを表示しています。画像を確認してから適用してください。'],
  '正在生成临时预览…':['Preparing preview…','プレビューを作成中…'],
  '候选尚未应用。选绿笔修中文、红笔修日文。':['Candidates pending. Use green for Chinese and red for Japanese.','候補は未適用です。中国語は緑、日本語は赤で修正してください。'],
  '确认应用刚刚预览的红绿掩码？之后可撤销。':['Apply the previewed red and green masks? You can undo this.','プレビューした赤と緑のマスクを適用しますか？後で元に戻せます。'],
  '已应用人工复核，可撤销':['Reviewed masks applied. You can undo this.','確認済みマスクを適用しました。元に戻せます。'],
  '未加载图片':['No image loaded','画像未読み込み'],
  '已处理':['Processed','処理済み'],
  '纯色区域贴字；建筑／网点等复杂背景自动采用 SOURCE 配准纹理，不会涂白；纹理色差需要人工检查':['Solid areas receive text. Detailed backgrounds use aligned SOURCE textures. Check for color differences.','単色部分には文字を貼り、建物やトーンには位置合わせ済みの SOURCE の質感を使います。色の差を確認してください。'],
  '预览未通过：没有可提交的像素变化或有操作受保护。':['Preview failed. No pixels changed or an operation was blocked.','プレビュー失敗。変更されたピクセルがないか、操作が保護機能で止まりました。'],
  '已使用 SOURCE 配准纹理迁移：未清白背景；请检查画笔边缘是否有扫描色差，必要时右键恢复':['Aligned SOURCE texture transferred. Check brush edges for color shifts. Right-click to restore.','位置合わせした SOURCE の質感を移しました。ブラシの縁に色差があれば右クリックで戻せます。'],
  '刷过的区域没有可迁移的不同文字像素':['No different text pixels in the brushed area','ブラシ範囲に転写できる文字の差分がありません'],
  '请先按住 Alt，在原图的干净背景处单击取样':['Alt-click a clean background area in the original to sample it.','Alt キーを押しながら元画像のきれいな背景をクリックして採取してください。'],
  '当前页面尚未配对 SOURCE，无法迁移中文文字':['Pair a SOURCE page to transfer Chinese text.','中国語を転写するには SOURCE を設定してください。'],
  '配准失败，请检查对应页或使用桌面版':['Alignment failed. Check the page pair or use the desktop app.','位置合わせに失敗しました。ペアを確認するかデスクトップ版を使ってください。'],
  '正在自动配准当前页，完成后才能涂抹迁移':['Wait for auto-alignment to finish before brushing.','自動位置合わせが終わるまでブラシ操作をお待ちください。'],
  '请先使用差异检查圈选区域':['Mark an area with Inspect first.','先に差分確認で範囲を囲んでください。'],
  '差异候选已生成。先调整红绿掩码，预览修复，再显式确认应用。':['Candidates ready. Adjust red and green masks, preview the repair, then confirm to apply.','候補を作成しました。赤と緑のマスクを調整し、修復をプレビューしてから適用してください。'],
  '请先绘制差异检查选区':['Use Inspect to mark an area first.','先に差分確認の範囲を描いてください。'],
  '这次笔画未改变候选掩码':['This stroke did not change the mask.','この操作で候補マスクは変わりませんでした。'],
  '选区太小，请拖动较大的气泡内部区域':['Drag over a larger area inside the bubble.','吹き出しの内側をもっと広くドラッグしてください。'],
  '清空本页全部编辑？可以用撤销恢复。':['Clear all edits on this page? You can undo this.','このページの編集をすべて消しますか？元に戻せます。'],
  '（数值越大画质越高）':['(Higher values improve quality)','（数値が大きいほど高画質）'],
  '（PNG 为无损原图输出）':['(Lossless PNG)','（PNG は可逆圧縮）'],
  '本页含未配准的迁移操作，禁止错位导出；请先自动配准':['Auto-align before exporting to avoid misplaced text.','転写位置のずれを防ぐため、書き出す前に自動位置合わせを行ってください。'],
  '导出图片':['Exporting image','画像を書き出し中'],
  '按原始 TARGET 分辨率合成...':['Compositing at original TARGET resolution…','TARGET の元の解像度で合成中…'],
  '导出整册':['Exporting book','全ページを書き出し中'],
  '正在生成成品图片...':['Rendering final images…','完成画像を作成中…'],
  '所有页面均被跳过':['All pages were skipped','全ページがスキップされました'],
  '压缩 ZIP...':['Creating ZIP…','ZIP を作成中…'],
  '导出差异掩码':['Exporting difference masks','差分マスクを書き出し中'],
  '分别提取 SOURCE / TARGET 的候选字形...':['Extracting SOURCE and TARGET glyph candidates separately…','SOURCE と TARGET の字形候補を個別に抽出中…'],
  '包含人工作出的掩码修订；背景重建仍可能失真':['Includes manual mask changes. Background reconstruction may still introduce artifacts.','手動修正したマスクを含みます。背景の復元に乱れが生じる場合があります。'],
  '仅候选区域，未经检查不得直接擦除':['Candidates only. Review before erasing.','候補のみです。消去前に必ず確認してください。'],
  '已导出 SOURCE／TARGET 独立候选掩码，仅供人工对照':['Separate SOURCE and TARGET masks exported for manual comparison only.','手動比較用に SOURCE と TARGET の候補マスクを個別に書き出しました。'],
  '打包工作区':['Packing workspace','ワークスペースを圧縮中'],
  '保存原图、配对关系、编辑记录...':['Saving originals, pairs and edits…','元画像、ペア、編集履歴を保存中…'],
  '工作区已保存；下次可直接载入 ZIP 继续编辑':['Workspace saved. Open the ZIP to resume editing.','保存しました。ZIP を開くと編集を再開できます。'],
  '打开工作区将替换当前未保存的编辑，是否继续？':['Opening a workspace replaces unsaved edits. Continue?','ワークスペースを開くと未保存の編集が置き換わります。続けますか？'],
  '加载工作区':['Loading workspace','ワークスペースを読み込み中'],
  '读取 project.json 和原始图像...':['Reading project.json and original images…','project.json と元画像を読み込み中…'],
  '找不到 project.json，不是 Folirina 工作区':['Invalid Folirina workspace. Missing project.json.','project.json がないため Folirina ワークスペースとして開けません。'],
  '工作区格式或版本不受支持':['Unsupported workspace format or version','未対応の形式またはバージョンです'],
  '工作区元数据不完整':['Incomplete workspace metadata','ワークスペースのメタデータが不完全です'],
  '工作区图像缺失或路径非法':['Missing workspace image or invalid path','画像がないかパスが無効です'],
  '配对数据错误':['Invalid page pairing data','ペアデータが無効です'],
  '工作区包含无效或过大的人工审核掩码':['Invalid or oversized reviewed mask in workspace','確認済みマスクが無効または大きすぎます'],
  '选区太小，不能确定背景':['Selection too small to identify the background','範囲が小さすぎて背景を特定できません'],
  '笔刷选区过小':['Brush area too small','ブラシ範囲が小さすぎます'],
  '选区内 SOURCE 与 TARGET 像素没有明显差异':['No significant difference between SOURCE and TARGET in this area','範囲内で SOURCE と TARGET に明確な差がありません'],
  '单个 ZIP 最多导入 1000 张图片':['Limit of 1,000 images per ZIP','ZIP ごとに画像は 1,000 枚までです'],
  'ZIP 内有超过 60MB 的图片，请分卷导入':['A ZIP image exceeds 60 MB. Import in smaller batches.','ZIP 内に 60 MB を超える画像があります。分割して読み込んでください。'],
  '透视配准矩阵不可逆':['Singular perspective matrix','射影変換行列の逆行列がありません'],
  '此处不是可确认的纯色气泡：请缩小画笔或用克隆修复':['Could not verify a solid bubble. Use a smaller brush or clone tool','単色の吹き出しと判定できません。ブラシを小さくするかクローンを使ってください'],
  '缺少 TARGET':['Missing TARGET','TARGET がありません'],
  '人工掩码区域越界':['Manual mask out of bounds','手動マスクが範囲外です'],
  '缺少中文源图':['Missing Chinese source image','中国語の元画像がありません'],
  '缺少中文 SOURCE':['Missing Chinese SOURCE','中国語の SOURCE がありません'],
  '无法编码图像':['Image encoding failed','画像をエンコードできません'],
  '不支持的导出格式':['Unsupported export format','未対応の書き出し形式です'],
  '导出质量应为 1–100':['Export quality must be 1–100','書き出し品質は 1〜100 で指定してください'],
  '没有可导出的图像':['No image to export','書き出す画像がありません'],
  '字形掩码输入尺寸不匹配':['Glyph mask size mismatch','字形マスクの入力サイズが一致しません'],
  '选区太小':['Selection too small','範囲が小さすぎます'],
  '两版公共线条较少，配准或版面差异可能较大':['Few shared lines. Check alignment and layout.','共通の線が少ないため位置やレイアウトを確認してください。'],
  '大量像素呈现差异，可能包含背景网点和建筑结构':['Many pixels differ. Check for background tones and architecture.','差分が多く、背景のトーンや建物を含む可能性があります。'],
  '仍可能误判建筑线条、网点或彩色纹理，必须人工检查':['Check manually for misidentified building lines, tones and color textures.','建物の線、トーン、色柄の誤検出を手動で確認してください。'],
  '白描边辅助图尺寸不匹配':['White outline guide size mismatch','白フチ補助画像のサイズが一致しません'],
  '请缩小白描边检查范围':['Reduce the white outline inspection area','白フチの確認範囲を小さくしてください'],
  '透视配准几何退化，未应用不可靠的变换':['Unstable perspective transform rejected','不安定な射影変換は適用されませんでした'],
  '掩码长度不合法':['Invalid mask length','マスク長が無効です'],
  '掩码编码与选区尺寸不匹配':['Encoded mask does not fit selection','マスクと範囲のサイズが一致しません'],
  '没有可确认的审阅掩码':['No reviewed mask to apply','適用できる確認済みマスクがありません'],
  '掩码尺寸无效':['Invalid mask size','マスクサイズが無効です'],
  'SOURCE 与 TARGET 掩码不能留空':['Both masks must contain pixels','両方のマスクにピクセルが必要です'],
  '不支持的背景恢复方式':['Unsupported background repair mode','未対応の背景修復方法です'],
  '掩码源图/底图尺寸不匹配':['Mask source and base image sizes differ','マスクの元画像と下地画像のサイズが異なります'],
  '定向修复像素与掩码尺寸不一致':['Directional repair mask size mismatch','方向指定修復のマスクサイズが一致しません'],
  '定向修复搜索半径不合法':['Invalid directional repair radius','方向指定修復の検索半径が無効です'],
  '局部纯色修复尺寸无效':['Invalid solid repair size','単色修復のサイズが無効です'],
  '切换引擎':['Switch engines','エンジンを切り替え'],
  '更换图片':['Replace images','画像を変更'],
  '切换页面':['Switch pages','ページを移動'],
  '更换 SOURCE':['Change SOURCE','SOURCE を変更'],
  '调整偏移':['Adjust offset','オフセットを変更'],
  '调整缩放':['Adjust scale','倍率を変更'],
  '重新配准':['Realign','位置合わせを再実行'],
  '重置对齐':['Reset alignment','位置合わせをリセット'],
  '重新配对':['Pair again','ペアを再設定'],
  '重新提取候选':['Extract candidates again','候補を再抽出'],
  '放弃候选':['Discard candidates','候補を破棄'],
  '使用其他画笔':['Switch brushes','ブラシを変更'],
  '重新圈选':['Select again','範囲を再選択'],
  '撤销正式编辑':['Undo applied edit','適用済みの編集を取り消し'],
  '重做正式编辑':['Redo applied edit','適用済みの編集をやり直し'],
  '清空本页编辑':['Clear page edits','ページの編集を消去'],
  '打开工作区':['Open workspace','ワークスペースを開く'],
  '导入失败':['Import failed','読み込み失敗'],
  '自动配准失败':['Auto-alignment failed','自動位置合わせ失敗'],
  '智能配对失败':['Smart pairing failed','自動ペア設定失敗'],
  '掩码尚未生成':['Mask unavailable','マスク未生成'],
  '加载页面失败':['Page load failed','ページ読み込み失敗'],
  '导出失败':['Export failed','書き出し失敗'],
  '掩码导出失败':['Mask export failed','マスク書き出し失敗'],
  '保存失败':['Save failed','保存失敗'],
  '加载失败':['Load failed','読み込み失敗'],
  '背景保护已阻止不安全的文字替换':['Background protection blocked the transfer','背景保護のため転写を停止しました'],
  '透视':['Perspective','射影'],
  '仿射':['Affine','アフィン'],
};

// Capture only UI fields. Filenames and unknown error details pass through unchanged.
export function message(text, lang) {
  if ((lang !== 'en' && lang !== 'ja') || typeof text !== 'string') return text;
  const ja = lang === 'ja';
  if (Object.hasOwn(labels, text)) return labels[text][+ja];
  const t = value => message(value, lang);
  const units = (n, unit) => n+' '+unit+(n==='1'?'':'s');
  let m;
  if ((m = text.match(/^页列表 · (.*)$/s))) return (ja?'ページ一覧':'Pages')+' · '+m[1];
  if ((m = text.match(/^SOURCE (\d+|—) · (.+) · (\d+) 次操作$/))) return 'SOURCE '+m[1]+' · '+t(m[2])+' · '+(ja?m[3]+' 件の操作':units(m[3],'edit'));
  if ((m = text.match(/^(?:(\d+ × \d+ px · ))?(\d+) 次编辑$/))) return (m[1]||'')+(ja?'編集 '+m[2]+' 件':units(m[2],'edit'));
  if ((m = text.match(/^(\d+) 页$/))) return ja?m[1]+' ページ':units(m[1],'page');
  if ((m = text.match(/^(\d+ \/ \d+) 页已配对 · (\d+) 页跳过$/))) return m[1]+(ja?' ペア設定済み · スキップ ':' paired · ')+m[2]+(ja?' ページ':' skipped');
  if ((m = text.match(/^解析 (\d+) 个文件\.\.\.$/))) return ja?m[1]+' ファイルを解析中…':'Reading '+units(m[1],'file')+'…';
  if ((m = text.match(/^已导入 (\d+) 张(?:中文|日文) (SOURCE|TARGET)图片$/))) return ja?m[2]+' 画像を '+m[1]+' 枚読み込みました':'Imported '+m[1]+' '+m[2]+' image'+(m[1]==='1'?'':'s');
  if ((m = text.match(/^已配准（(透视|仿射)） · 一致特征 (\d+|\?) 组 · 中位误差 ([\d.]+) px$/))) return t(m[1])+(ja?'変換済み · 一致点 ':' alignment · Inliers ')+m[2]+(ja?' · 誤差の中央値 ':' · Median error ')+m[3]+' px';
  if ((m = text.match(/^本页已(透视|仿射)配准（(\d+) 组特征）；请在叠加检查中确认线条重合$/))) return t(m[1])+(ja?'変換完了。一致点 '+m[2]+' 件。重ねて線のずれを確認してください。':' alignment complete ('+m[2]+' matches). Check lines in overlay view.');
  if ((m = text.match(/^配准失败：(.+)。请核对 SOURCE 页面、重试或手动调整$/s))) return t('配准失败')+(ja?'：':': ')+t(m[1])+(ja?'。SOURCE を確認し、再試行するか手動で調整してください。':'. Check SOURCE, retry or adjust manually.');
  if ((m = text.match(/^(.+)会放弃本页尚未应用的掩码修订。继续并放弃？$/))) return t(m[1])+(ja?'しますか？このページの未適用のマスク修正は破棄されます。':' and discard unapplied mask changes on this page?');
  if ((m = text.match(/^有 (\d+) 笔未应用修订。请重新预览后确认。$/))) return ja?'未適用の修正が '+m[1]+' 件あります。再度プレビューして確認してください。':units(m[1],'pending stroke')+'. Preview again before applying.';
  if ((m = text.match(/^原生 Python 处理 · (.+)；预览与导出调用同一原生区域处理函数；画笔越界写入由桌面源码校验$/))) return (ja?'ネイティブ':'Native')+' Python · '+t(m[1]).replace(/ 处像素变更$/,ja?' ピクセル変更':' pixels changed')+(ja?'。プレビューと書き出しは同じ処理を使用し、デスクトップ版がブラシ範囲を検証します。':'. Preview and export use the same processing. Desktop code checks brush bounds.');
  if ((m = text.match(/^⚠ (.+)。请检查配准或缩小画笔。$/))) return '⚠ '+t(m[1])+(ja?'。位置合わせを確認するかブラシを小さくしてください。':'. Check alignment or reduce the brush size.');
  if ((m = text.match(/^人工掩码临时预览（尚未应用）(?: · 定向连接 (\d+) 像素，普通邻域修复 (\d+) 像素)? · 请检查彩色线条、网点与文字完整度；不满意返回差异掩码修改$/))) return (ja?'マスクプレビュー（未適用）':'Mask preview (unapplied)')+(m[1]?' · '+m[1]+(ja?' px 方向補間 · ':' px bridged · ')+m[2]+(ja?' px 近傍修復':' px repaired from neighbors'):'')+(ja?' · 色線、トーン、文字を確認し、必要なら差分マスクで修正してください。':' · Check colored lines, tones and lettering. Return to the difference mask to adjust.');
  if ((m = text.match(/^已迁移 SOURCE 有效覆盖区域；画笔内 ([\d.]+%) 的像素超出中文版裁边，已安全保留 TARGET 原图。请检查边缘残字。$/))) return ja?'SOURCE 範囲外の '+m[1]+' は TARGET を保持しました。縁の文字残りを確認してください。':'Transferred available SOURCE pixels. Kept TARGET for '+m[1]+' outside the crop. Check edges for leftover text.';
  if ((m = text.match(/^已局部替换：([\d.]+%) 的选区没有中文版对应像素，原图已保留$/))) return ja?'部分置換しました。SOURCE 範囲外の '+m[1]+' は元画像を保持しました。':'Partial transfer. Kept the original for '+m[1]+' outside SOURCE.';
  if ((m = text.match(/^本次未替换：(.+)。可以调整笔刷位置或尺寸。$/))) return (ja?'置換なし：':'No replacement: ')+t(m[1])+(ja?'。ブラシの位置やサイズを調整してください。':'. Adjust brush position or size.');
  if ((m = text.match(/^人工审阅掩码 · 绿 SOURCE 中文候选 (\d+)px · 红 TARGET 日文候选 (\d+)px · 公共结构 (\d+%) · ⚠ (.+)$/))) return (ja?'マスク確認 · 緑 SOURCE ':'Review · Green SOURCE ')+m[1]+(ja?' px · 赤 TARGET ':' px · Red TARGET ')+m[2]+(ja?' px · 共通構造 ':' px · Shared structure ')+m[3]+' · ⚠ '+t(m[4]);
  if ((m = text.match(/^克隆取样点 (\(.+\)) 已设定$/))) return (ja?'クローンの採取点を設定しました ':'Clone sample set at ')+m[1];
  if ((m = text.match(/^已修改 (SOURCE|TARGET) (?:中文|日文)掩码 (\d+) 像素$/))) return m[1]+(ja?' マスクを '+m[2]+' ピクセル変更しました':' mask: '+units(m[2],'pixel')+' changed');
  if ((m = text.match(/^导出当前页 (\w+)$/))) return (ja?'現在のページを書き出す ':'Export page ')+m[1];
  if ((m = text.match(/^本页 (\w+) 已生成（原始 TARGET 尺寸）$/))) return m[1]+(ja?' を TARGET の元サイズで作成しました':' created at original TARGET size');
  if ((m = text.match(/^第 (\d+) 页包含未配准文字迁移，请先自动配准，避免错位导出$/))) return ja?m[1]+' ページの文字がずれないように自動位置合わせを行ってください。':'Auto-align page '+m[1]+' before exporting to avoid misplaced text.';
  if ((m = text.match(/^已导出 (\d+) 页 (\w+)，按 TARGET 原分辨率保存$/))) return ja?m[1]+' ページを TARGET の元解像度で '+m[2]+' に書き出しました':'Exported '+units(m[1],'page')+' as '+m[2]+' at original TARGET resolution';
  if ((m = text.match(/^工作区加载成功，共 (\d+) 页$/))) return ja?'ワークスペースを読み込みました（'+m[1]+' ページ）':'Workspace loaded · '+units(m[1],'page');
  if ((m = text.match(/^(合成页面|压缩 ZIP|打包|匹配画面特征) ([\d/%]+)$/))) return ({'合成页面':['Rendering page','ページ合成中'],'压缩 ZIP':['Creating ZIP','ZIP 作成中'],'打包':['Packing','圧縮中'],'匹配画面特征':['Matching features','特徴点を照合中']})[m[1]][+ja]+' '+m[2];
  if ((m = text.match(/^提取未匹配 (SOURCE|TARGET) 特征 (\d+\/\d+)$/))) return (ja?'未設定の ':'Analyzing unmatched ')+m[1]+(ja?' を解析中 ':' ')+m[2];
  if ((m = text.match(/^文件名精确配对 (\d+\/\d+)，不重新进行视觉重排$/))) return m[1]+(ja?' ファイル名一致。並び順を維持します。':' filenames matched. Keeping page order.');
  if ((m = text.match(/^精确同名匹配 (\d+)，其余仅接受高置信候选；不确定页面留待人工检查$/))) return (ja?'ファイル名一致 ':'Exact filename matches: ')+m[1]+(ja?'。確度の高い候補のみ採用しました。残りを手動で確認してください。':'. Only confident matches accepted. Review the remaining pages.');
  if ((m = text.match(/^纹理较复杂（背景一致度 (\d+%)），自动清除已跳过$/))) return ja?'背景一致度 '+m[1]+' のため自動消去を省略しました':'Skipped automatic clearing on complex texture ('+m[1]+' background consistency)';
  if ((m = text.match(/^中文版配准覆盖率仅 (\d+%)，请核对配对或缩小选区$/))) return ja?'SOURCE のカバー率は '+m[1]+' です。ペアを確認するか範囲を小さくしてください':'SOURCE covers only '+m[1]+'. Check pairing or reduce the selection';
  if ((m = text.match(/^当前浏览器不支持 (\w+) 编码，请选择 PNG$/))) return ja?m[1]+' は非対応です。PNG を選んでください':'Browser cannot encode '+m[1]+'. Choose PNG';
  if ((m = text.match(/^仿射与透视配准都未通过验证（匹配 (\d+) 处），请核对中日页面是否对应$/))) return ja?'アフィン変換と射影変換の検証に失敗（一致 '+m[1]+' 件）。ペアを確認してください':'Affine and perspective checks failed ('+m[1]+' matches). Verify the page pair';
  if ((m = text.match(/^可靠配准证据不足（(\d+\/\d+) 个一致特征）；需要人工核对或桌面版$/))) return ja?'一致点が不足（'+m[1]+'）。手動で確認するかデスクトップ版を使用してください':'Too few inliers ('+m[1]+'). Check manually or use the desktop app';
  if ((m = text.match(/^([^：]+)：(.+)$/s)) && Object.hasOwn(labels,m[1])) return t(m[1])+(ja?'：':': ')+t(m[2]);
  return text;
}
