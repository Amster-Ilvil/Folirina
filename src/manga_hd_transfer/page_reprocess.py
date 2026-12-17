"""Fresh single-page processing with archived review state and rollback."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import shutil
import uuid

from .workspace_guard import PageRunGuard
from .storage_clone import publish_independent_file


@contextmanager
def fresh_page_workspace(page_root, final_path, pair, mode):
    root, final = Path(page_root), Path(final_path)
    root.mkdir(parents=True, exist_ok=True)
    with PageRunGuard(root, mode):
        backup = root.parent.parent / "reprocess_history" / root.name / (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
        backup.mkdir(parents=True)
        keep = {".page_processing.lock", ".cache", "source_original.png", "target_original.png",
                "source_authority_original.png"}
        for input_path in (pair.source_path, pair.target_path):
            p = Path(input_path).resolve()
            if p.parent == root.resolve():
                keep.add(p.name)
        moved = []
        original_names = {p.name for p in root.iterdir()}
        retained = backup / "retained_inputs"
        retained.mkdir()
        for name in keep - {".page_processing.lock"}:
            if (root / name).is_file():
                publish_independent_file(root / name, retained / name)
                shutil.copystat(root / name, retained / name)
        had_final = final.is_file()
        if had_final:
            publish_independent_file(final, backup / "published_final.png")
            shutil.copystat(final, backup / "published_final.png")
        try:
            for p in list(root.iterdir()):
                if p.name not in keep:
                    p.rename(backup / p.name)
                    moved.append(p.name)
            from .cache import reuse_page_evidence
            with reuse_page_evidence(root):
                yield backup
        except BaseException:
            # Drop newly generated state before restoring the coherent old page.
            for p in list(root.iterdir()):
                if p.name not in keep and (p.name in moved or p.name not in original_names):
                    if p.is_dir() and not p.is_symlink():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
            for name in moved:
                (backup / name).rename(root / name)
            for p in retained.iterdir():
                publish_independent_file(p, root / p.name)
                shutil.copystat(p, root / p.name)
            if had_final:
                publish_independent_file(backup / "published_final.png", final)
                shutil.copystat(backup / "published_final.png", final)
            elif final.parent.exists():
                final.unlink(missing_ok=True)
            raise
