from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QDialogButtonBox
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage,QPixmap
import numpy as np
from .manual_raster import apply_action
from .manual_review_window import ResponsiveReviewPreview

class PairPreviewDialog(QDialog):
    def __init__(self,book,action,parent=None):
        super().__init__(parent);self.setWindowTitle('独立图层重组 · 最终成品预览');self.resize(900,600);layout=QVBoxLayout(self);layout.addWidget(QLabel('左：当前成品，右：重组后成品。确认后作为一条可撤销操作保存。'))
        before=book.render();after=apply_action(before,action);x,y,u,v=action['box'];h,w=before.shape[:2];x,y,u,v=max(0,x-24),max(0,y-24),min(w,u+24),min(h,v+24);rgb=np.ascontiguousarray(np.concatenate([before[y:v,x:u],after[y:v,x:u]],axis=1)[:,:,::-1]);im=QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],QImage.Format.Format_RGB888).copy();label=ResponsiveReviewPreview();label.setAlignment(Qt.AlignmentFlag.AlignCenter);label.setPixmap(QPixmap.fromImage(im));layout.addWidget(label,1);buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        from .manual_review_window import configure_simple_review_dialog
        configure_simple_review_dialog(self)
