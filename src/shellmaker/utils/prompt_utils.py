"""
Prompt utilities for Trellis text-to-3D generation.

Extracts the architectural style from a user prompt (stripping irrelevant
wall / roof / floor / ceiling descriptions) and composes focused prompts
for window and door generation.
"""

from __future__ import annotations

import re


# Regex patterns that match wall / roof / floor / ceiling material clauses.
# Each pattern is removed from the input prompt so that only the core
# architectural style remains.
_COMPONENT_NOUNS = r"(?:walls?|roofs?|floors?|ceilings?|windows?|doors?)"

_STRIP_PATTERNS: list[re.Pattern] = [
    # "with <adj(s)> wall(s)/roof/floor/ceiling/window(s)/door(s)"
    # "and <adj(s)> wall(s)/roof/floor/ceiling/window(s)/door(s)"
    re.compile(
        rf"\b(?:with|and)\s+[\w\s,/-]+?\b{_COMPONENT_NOUNS}\b", re.IGNORECASE
    ),
    # Standalone "<adj> wall(s)" / "<adj> roof" etc. (no leading with/and)
    re.compile(
        rf"\b\w+\s+{_COMPONENT_NOUNS}\b", re.IGNORECASE
    ),
]

# Filler words stripped from the final result when they are the only
# remaining word (the style should describe *character*, not object type).
_FILLER_WORDS = {"building", "house", "home", "structure", "exterior"}

# Leading article pattern (only when at the very start of the string).
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)


def extract_part_style(style_prompt: str) -> str:
    """Extract the core architectural style from a user prompt.

    Removes clauses that describe wall materials, roof materials, floor
    finishes, and ceiling treatments — information that is irrelevant
    (and misleading) when generating a window or door 3D asset.

    Examples
    --------
    >>> extract_part_style("A bakery with wooden walls and clay roof")
    'bakery'
    >>> extract_part_style("Modern minimalist building with large glass windows")
    'modern minimalist'
    >>> extract_part_style("Victorian cottage")
    'victorian cottage'
    """
    text = style_prompt.strip()
    if not text:
        return "modern"

    # Remove leading article.
    text = _LEADING_ARTICLE.sub("", text)

    # Strip wall / roof / floor / ceiling clauses.
    for pat in _STRIP_PATTERNS:
        text = pat.sub("", text)

    # Collapse whitespace and trailing punctuation.
    text = re.sub(r"\s+", " ", text).strip(" ,;.")

    # Drop filler-only results.
    remaining_words = [w for w in text.lower().split() if w not in _FILLER_WORDS]
    if not remaining_words:
        return "modern"
    text = " ".join(remaining_words)

    return text.lower()


# Default Trellis prompt templates keyed by "<category>_<size>".
# {style} is replaced with the cleaned style descriptor.
DEFAULT_TRELLIS_TEMPLATES: dict[str, str] = {
    "window_standard": (
        "a {style} style standard window with frame and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
    "window_large": (
        "a {style} style large window with frame and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
    "window_small": (
        "a {style} style small window with frame and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
    "door_standard": (
        "a {style} style entrance with a single front door and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
    "door_wide": (
        "a {style} style wide entrance with a front door and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
    "door_double": (
        "a {style} style grand entrance with double doors and appropriate detailing, "
        "isolated architectural element, clean background, no surroundings"
    ),
}


def build_trellis_prompt(
    style: str,
    category: str,
    size: str,
    *,
    templates: dict[str, str] | None = None,
) -> str:
    """Compose a focused Trellis text-to-3D prompt for a part.

    Parameters
    ----------
    style : str
        Cleaned architectural style descriptor (output of
        :func:`extract_part_style`).
    category : str
        ``"window"`` or ``"door"``.
    size : str
        Size variant, e.g. ``"standard"``, ``"large"``, ``"small"``,
        ``"wide"``, ``"double"``.
    templates : dict or None
        Optional template overrides keyed by ``"<category>_<size>"``.

    Returns
    -------
    str
        A clean, descriptive prompt ready for the Trellis pipeline.
    """
    merged = {**DEFAULT_TRELLIS_TEMPLATES, **(templates or {})}
    key = f"{category}_{size}"
    template = merged.get(key, "a {style} style {size} {category}")
    return template.format(style=style, size=size, category=category)
