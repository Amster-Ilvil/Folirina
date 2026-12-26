# MR replacement mode

The full-page binary overlay compose used by MR mode is adapted from
KeeE-dor/manga-remake-ui (`scripts/koharu_layout.py`), MIT.
Copyright (c) 2026 KeeE-dor / manga-remake-ui contributors.
The upstream license is included in `third_party/manga-remake-ui-MIT.txt`.

The earlier Koharu-only grow/compose from manga-remake-rs remains attributed in
`THIRD_PARTY_NOTICES_R44.md` and `third_party/manga-remake-rs-MIT.txt`.

No upstream Koharu, RoMa, CTD, Bubble UNet, DINOv3, or other model weights are
redistributed. MR detection reuses the Koharu checkpoint already installed on
this machine. Optional RoMa refine runs only when a local `roma.pt` and a local
RoMa/DINOv3 runtime are already present; it is never downloaded by this mode.
