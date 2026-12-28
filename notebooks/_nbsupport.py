"""
Display and provenance helpers for the research notebooks.

This module contains no scientific implementation. Every number in the notebooks is
either recomputed by a canonical function in ``src/`` or loaded from a verified archived
artifact; this file only resolves paths, labels provenance and renders tables and
figures. Keeping it separate avoids repeating the same boilerplate in eight notebooks.

Provenance is explicit, because a reader cannot otherwise tell a freshly computed number
from an archived one:

``RECOMPUTED``       run now, by a canonical function from ``src/``, on committed inputs
``ARCHIVE_VERIFIED`` loaded from a verified historical artifact, with its source named
``EXISTING_FIGURE``  an existing verified figure, displayed as saved
``USAGE_EXAMPLE``    an original function shown with its real signature and call, not
                     executed here because it needs the full pipeline or a long run

Results trees are large and are not committed, so a notebook finds them through the
``PRIMASE_RESULTS`` and ``PRIMASE_RUNS`` environment variables. When an artifact is
missing the notebook says so and continues: it never substitutes or approximates.
"""
from __future__ import annotations

import io
import os
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display


# --------------------------------------------------------------------------- paths

def repo_root() -> Path:
    """The repository root, found from this file rather than any absolute path."""
    return Path(__file__).resolve().parent.parent


def results_root() -> Path | None:
    """
    The archived results tree, from ``PRIMASE_RESULTS``.

    Returns None when it is not configured or not present, which is the normal state of
    a fresh clone. Notebooks then show their archive-verified values from the outputs
    saved in the notebook rather than recomputing them.
    """
    env = os.environ.get("PRIMASE_RESULTS")
    if env and Path(env).is_dir():
        return Path(env)
    local = repo_root() / "results"
    return local if local.is_dir() else None


def runs_root() -> Path | None:
    """The complete historical run tree, from ``PRIMASE_RUNS``."""
    env = os.environ.get("PRIMASE_RUNS")
    if env and Path(env).is_dir():
        return Path(env)
    local = repo_root() / "runs" / "seed_stability"
    return local if local.is_dir() else None


def _shorten(path: Path) -> str:
    """A path to print: relative to the repository when possible, never a home path."""
    path = Path(path)
    for root, label in ((repo_root(), ""), (results_root(), "<results>"),
                        (runs_root(), "<runs>")):
        if root is None:
            continue
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        return f"{label}/{rel}" if label else str(rel)
    return path.name


# ---------------------------------------------------------------------- provenance

def provenance(kind: str, what: str, source=None, run=None, note=None) -> None:
    """
    State where a result came from, immediately above it.

    kind: RECOMPUTED, ARCHIVE_VERIFIED or EXISTING_FIGURE.
    """
    badges = {
        "RECOMPUTED": "**RECOMPUTED** (run now, canonical function)",
        "ARCHIVE_VERIFIED": "**ARCHIVE-VERIFIED** (loaded from a verified artifact)",
        "EXISTING_FIGURE": "**EXISTING FIGURE** (displayed as saved)",
        "USAGE_EXAMPLE": "**USAGE EXAMPLE** (original function shown, not executed here)",
    }
    if kind not in badges:
        raise ValueError(f"unknown provenance kind: {kind}")
    lines = [f"{badges[kind]} — {what}"]
    if source is not None:
        lines.append(f"- Source: `{_shorten(source)}`")
    if run is not None:
        lines.append(f"- Run: {run}")
    if note is not None:
        lines.append(f"- {note}")
    display(Markdown("\n".join(lines)))


def unavailable(what: str, expected, why: str = "") -> None:
    """Report a missing artifact. Never substitute, approximate or silently skip."""
    msg = [f"**ARTIFACT NOT AVAILABLE** — {what}",
           f"- Expected at: `{_shorten(expected)}`"]
    if why:
        msg.append(f"- {why}")
    msg.append("- No value is shown here. Nothing is substituted or approximated.")
    display(Markdown("\n".join(msg)))


# -------------------------------------------------------------------------- output

def show_table(df: pd.DataFrame, caption: str = "", floatfmt: str = "{:,.4f}",
               max_rows: int = 25) -> None:
    """Render a dataframe as a readable table with an optional caption."""
    if caption:
        display(Markdown(f"*{caption}*"))
    out = df.head(max_rows) if len(df) > max_rows else df
    styled = out.style.format(
        {c: floatfmt for c in out.columns if pd.api.types.is_float_dtype(out[c])}
    ).hide(axis="index")
    display(styled)
    if len(df) > max_rows:
        display(Markdown(f"*(showing {max_rows} of {len(df):,} rows)*"))


# Above this, embedding a figure at full resolution costs more than it shows: the
# notebook renders it at about 800 px wide either way.
_EMBED_BYTES_LIMIT = 1_200_000
_EMBED_MAX_PX = 1600


def show_figure(path, caption: str, width: int = 760) -> None:
    """
    Display an existing verified figure, as saved.

    No figure is regenerated, restyled or invented, and the file on disk is never
    modified. A large image is downsampled **for embedding only**, so the notebook stays
    a reasonable size; the note says so and names the unmodified original. A missing file
    is reported rather than substituted.
    """
    path = Path(path)
    if not path.exists():
        unavailable(f"figure for: {caption}", path)
        return

    size = path.stat().st_size
    if size <= _EMBED_BYTES_LIMIT:
        provenance("EXISTING_FIGURE", caption, source=path)
        display(Image(filename=str(path), width=width))
        return

    try:
        from PIL import Image as PILImage
    except ImportError:
        provenance("EXISTING_FIGURE", caption, source=path)
        display(Image(filename=str(path), width=width))
        return

    with PILImage.open(path) as im:
        original_px = im.size
        im = im.convert("RGB") if im.mode not in ("RGB", "L") else im
        im.thumbnail((_EMBED_MAX_PX, _EMBED_MAX_PX), PILImage.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
    provenance(
        "EXISTING_FIGURE", caption, source=path,
        note=(f"Embedded at reduced resolution ({original_px[0]}x{original_px[1]} px, "
              f"{size/1e6:.2f} MB on disk, shown at {im.size[0]}x{im.size[1]} px). "
              f"The file itself is unchanged; the full-resolution original is the one "
              f"named above."),
    )
    display(Image(data=buf.getvalue(), width=width))


def source_link(relpath: str, line: int | None = None, label: str = "") -> str:
    """A Markdown link to a definition in this repository, for the notebook text."""
    anchor = f"#L{line}" if line else ""
    text = label or (f"`{relpath}`" + (f":{line}" if line else ""))
    return f"[{text}](../{relpath}{anchor})"


def show_source(obj, note: str = "") -> None:
    """
    Print an original function's real signature and where it is defined.

    The signature is read from the live object with ``inspect``, so it cannot drift from
    the code: if the function changes, this output changes with it.
    """
    import inspect

    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        sig = "(...)"
    qual = getattr(obj, "__qualname__", getattr(obj, "__name__", str(obj)))
    try:
        file = Path(inspect.getsourcefile(obj)).resolve()
        line = inspect.getsourcelines(obj)[1]
        where = f"{_shorten(file)}:{line}"
    except (TypeError, OSError):
        where = "(source location unavailable)"
    print(f"{qual}{sig}")
    print(f"    defined at {where}")
    if note:
        print(f"    {note}")


def show_doc(obj, lines: int = 14) -> None:
    """Show the opening of an original function's own docstring, as written in ``src/``."""
    import inspect
    import textwrap

    doc = inspect.getdoc(obj) or "(no docstring)"
    kept = doc.splitlines()[:lines]
    display(Markdown("```text\n" + "\n".join(kept) +
                     ("\n..." if len(doc.splitlines()) > lines else "") + "\n```"))


def section(title: str, body: str = "") -> None:
    """A consistent sub-heading inside an output cell."""
    display(Markdown(f"#### {title}\n\n{body}" if body else f"#### {title}"))
