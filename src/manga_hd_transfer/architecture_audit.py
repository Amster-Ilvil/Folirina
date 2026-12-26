from __future__ import annotations

"""Folirina mode-isolation release audit: retired OCR modes must stay deleted."""
import ast
from pathlib import Path
from .module_contracts import audit_module_contracts
from .modes.registry import ACTIVE_MODE_ORDER, LEGACY_MODE_ORDER, SUPPORTED_MODES, get_mode_spec
from .mode_contracts import MODE_DERIVED_ARTIFACTS, mode_ocr_execution_violations
from .cache import RESUME_SCHEMA
from .workspace_guard import PageRunGuard
from .workspace_integrity import validate_page_workspace
from .run_receipt import write_run_receipt, validate_run_receipt

REMOVED = frozenset({'hybrid', 'reletter'})
REQUIRED_MODES = ('direct_patch','mask_replace','aligned_overlay_reveal','transparent_bubble_reveal','mtu_replace')


def retired_import_violations(root: Path) -> list[str]:
    """AST scan live program code, excluding documentation/legacy-data keys."""
    violations=[]
    for p in root.rglob('*.py'):
        if p.name == 'architecture_audit.py':
            continue
        tree=ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                mod = n.module or ''
                if any(f'modes.{x}' in mod for x in REMOVED):
                    violations.append(f'{p.relative_to(root)}:{n.lineno}:{mod}')
            elif isinstance(n, ast.Import):
                for alias in n.names:
                    if any(f'modes.{x}' in alias.name for x in REMOVED):
                        violations.append(f'{p.relative_to(root)}:{n.lineno}:{alias.name}')
    return sorted(violations)


def run_architecture_audit() -> dict:
    package_root = Path(__file__).resolve().parent
    modes_root = package_root / 'modes'
    module_report = audit_module_contracts(package_root)
    collisions=[]; owner={}
    for name, files in MODE_DERIVED_ARTIFACTS.items():
        for f in files:
            if f in owner: collisions.append(f'{f}:{owner[f]},{name}')
            owner[f]=name
    imports=retired_import_violations(package_root)
    checks={
        'five_active_modes_exact': tuple(ACTIVE_MODE_ORDER)==REQUIRED_MODES,
        'retired_ocr_mode_dirs_absent': not any((modes_root/x).exists() for x in REMOVED),
        'retired_modes_not_registered': not (REMOVED & SUPPORTED_MODES),
        'retired_modes_not_in_legacy': not (REMOVED & set(LEGACY_MODE_ORDER)),
        'retired_modes_no_live_imports': not imports,
        'no_mode_artifact_collisions': not collisions,
        'retired_config_fields_deleted': all(x not in __import__('manga_hd_transfer.config',fromlist=['PipelineConfig']).PipelineConfig.model_fields for x in REMOVED),
        'mtu_mode_owns_renderer': bool(get_mode_spec('mtu_replace').contract.may_render_text),
        'direct_forbids_auto_ocr': mode_ocr_execution_violations('direct_patch',{'ocr_source':'hit'})==['ocr_source'],
        'mask_forbids_auto_ocr': mode_ocr_execution_violations('mask_replace',{'ocr_source':'hit'})==['ocr_source'],
        'mode_private_pixel_stages_preserved': all((modes_root/x/'execution_stage.py').is_file() for x in ('direct_patch','mask_replace')),
        'mtu_worker_preserved': (modes_root/'mtu_replace'/'worker.py').exists(),
        'page_write_guard_present': callable(PageRunGuard.acquire),
        'workspace_validator_present': callable(validate_page_workspace),
        'run_receipt_present': callable(write_run_receipt) and callable(validate_run_receipt),
        'resume_schema_preserved': str(RESUME_SCHEMA)=='folirina-page-resume-v3',
        'module_contracts_pass': bool(module_report.get('pass')),
    }
    return {'pass':all(checks.values()),'checks':checks,'removed_import_violations':imports,
            'duplicate_artifacts':collisions,'module_boundaries':module_report,'remaining_modes':list(ACTIVE_MODE_ORDER+LEGACY_MODE_ORDER)}


def main() -> int:
    import json
    report=run_architecture_audit()
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if report['pass'] else 1


if __name__=='__main__':
    raise SystemExit(main())
