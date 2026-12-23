"""Translate old outline-only presets into the current independent style policy."""
from .roundtrip_ink_fill import validated_ink_fill

LETTERING_STYLE_REVISION = 21


def resolved_fill_mode(edit):
    mode=validated_ink_fill(edit.get("ink_fill","auto"))
    if (mode=="hollow" and edit.get("ink_hollow_lock") is not True
            and edit.get("ink_face","original")=="original"
            and edit.get("ink_palette")=={"sides":"both"}):
        # The pre-v4 inner/outer-outline button used to set hollow implicitly.
        # Only this exact historical preset is migrated; custom hollow and
        # pure black recipes retain their behavior.
        return "auto"
    return mode
