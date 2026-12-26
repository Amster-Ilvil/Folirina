from ..base import ModeContract, ModeSpec


SPEC = ModeSpec(
    key="mtu_replace",
    label="MTU 替换翻译",
    config_root="mtu_replace",
    contract=ModeContract("mtu_replace", may_use_ocr=True, may_render_text=True),
    owned_artifacts=("mtu_replace.json", "mtu_inpainted.png", "mtu_erase_mask.png"),
    owned_paths=("src/manga_hd_transfer/modes/mtu_replace/",),
    workflow=("page_pair", "registration", "mtu_match", "mtu_inpaint", "mtu_render", "mtu_persist"),
)
