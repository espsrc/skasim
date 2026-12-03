"""Figures, terminal table and Markdown/JSON reports of a validation run."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .checks import FAIL, PASS, CheckResult

TIMEOUT, ERROR = "TIMEOUT", "ERROR"


@dataclass
class CaseResult:
    name: str
    title: str
    summary: str
    status: str
    elapsed_s: float
    results: list[CheckResult] = field(default_factory=list)
    figure: Optional[str] = None
    caption: str = ""
    message: str = ""

    @property
    def n_pass(self) -> int:
        return sum(r.status == PASS for r in self.results)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "summary": self.summary,
            "status": self.status,
            "elapsed_s": round(self.elapsed_s, 1),
            "figure": self.figure,
            "caption": self.caption,
            "message": self.message,
            "checks": [r.as_dict() for r in self.results],
        }


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #


def case_figure(image, comps: list[dict], out_png: Path, title: str) -> str:
    """Restored image with input positions marked; returns a caption."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    from matplotlib.patches import Circle, Ellipse

    from .checks import robust_rms

    data = image.data * 1e3  # mJy/beam
    ny, nx = data.shape
    cell = image.cell_deg * 60.0  # arcmin
    cx, cy = image.pixel(*_centre(image))
    extent = [cx * cell, (cx - nx) * cell, -cy * cell, (ny - cy) * cell]
    rms = robust_rms(data)
    peak = float(np.nanmax(data))
    linear = max(3 * rms, 1e-3 * abs(peak), 1e-9)
    norm = AsinhNorm(
        linear_width=linear, vmin=-max(3 * rms, 1e-9), vmax=max(peak, 1e-9)
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=110)
    im = ax.imshow(
        data, origin="lower", cmap="inferno", norm=norm, extent=extent, aspect="equal"
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("mJy/beam")

    def offsets(comp):
        x, y = image.pixel(comp["ra_deg"], comp["dec_deg"])
        return (cx - x) * cell, (y - cy) * cell

    reach = 0.0  # furthest extent of any marker from the centre (arcmin)
    for comp in comps:
        ex, ny_ = offsets(comp)
        if comp["kind"] == "gaussian":
            radius = 3 * image.beam_arcsec / 60.0
            ax.add_patch(Circle((ex, ny_), radius, fill=False, color="#4fc3f7", lw=1.0))
            ax.annotate(
                comp["id"].replace("cat-", ""),
                (ex - radius, ny_ + radius),
                color="#4fc3f7",
                fontsize=7,
            )
        else:
            radius = (comp["aperture_arcsec"] + 2 * image.bmaj_deg * 3600) / 60.0
            ax.add_patch(
                Circle((ex, ny_), radius, fill=False, color="#81c784", lw=1.0, ls="--")
            )
            ax.annotate(
                comp["id"],
                (ex, ny_ - radius),
                xytext=(0, -9),
                textcoords="offset points",
                ha="center",
                color="#81c784",
                fontsize=8,
            )
        reach = max(reach, math.hypot(ex, ny_) + radius)

    # zoom on the inputs, keeping the image's aspect and staying inside it
    half = min(max(1.25 * reach, 2.0), abs(extent[1] - extent[0]) / 2)
    ax.set_xlim(half, -half)
    ax.set_ylim(-half, half)
    if image.bmaj_deg:
        ax.add_patch(
            Ellipse(
                (0.88 * half, -0.88 * half),
                image.bmin_deg * 60,
                image.bmaj_deg * 60,
                angle=-image.bpa_deg,
                facecolor="white",
                edgecolor="black",
                lw=0.6,
            )
        )
    ax.set_xlabel("RA offset (arcmin, east to the left)")
    ax.set_ylabel("Dec offset (arcmin)")
    ax.set_title(title, fontsize=11)
    freq = f", {image.freq_hz / 1e6:.2f} MHz" if image.freq_hz else ""
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    beam = (
        f"beam {image.bmaj_deg * 3600:.1f}″ × {image.bmin_deg * 3600:.1f}″"
        if image.bmaj_deg
        else ""
    )
    return (
        f"`{image.label or image.path.name}`{freq}; peak {peak:.3g} mJy/beam, "
        f"robust rms {rms:.3g} mJy/beam, {beam}. "
        "Blue circles: catalogue inputs; dashed green: flux apertures."
    )


def _centre(image) -> tuple[float, float]:
    crval = image.wcs.wcs.crval
    return float(crval[0]), float(crval[1])


# --------------------------------------------------------------------------- #
# terminal
# --------------------------------------------------------------------------- #

_COLOURS = {PASS: "32", FAIL: "31", TIMEOUT: "33", ERROR: "31"}


def _colour(text: str, status: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"\033[{_COLOURS.get(status, '0')}m{text}\033[0m"


def _fmt(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if value == 0 or 1e-3 <= abs(value) < 1e5:
        return f"{value:.4g}"
    return f"{value:.3e}"


def print_case(case: CaseResult) -> None:
    head = f"{case.name} [{case.status}] {case.n_pass}/{len(case.results)} checks, "
    print(_colour(head, case.status) + f"{case.elapsed_s:.0f} s")
    if case.message:
        print(f"    {case.message}")
    for r in case.results:
        if r.level != "science" and r.status == PASS:
            continue
        line = (
            f"    {r.status:<4}  {r.name:<42} {_fmt(r.measured):>11} "
            f"vs {_fmt(r.expected):>11} {r.tolerance:<7} {r.unit}"
        )
        if r.detail and r.status != PASS:
            line += f"  ({r.detail})"
        print(_colour(line, r.status))
    n_hidden = sum(r.level != "science" and r.status == PASS for r in case.results)
    if n_hidden:
        print(f"    PASS  {n_hidden} run and output checks")


def print_summary(cases: list[CaseResult], elapsed: float, budget: float) -> None:
    print()
    print(f"{'case':<20} {'status':<8} {'checks':>8} {'time':>7}")
    for c in cases:
        print(
            _colour(f"{c.name:<20} {c.status:<8}", c.status)
            + f" {c.n_pass:>3}/{len(c.results):<4} {c.elapsed_s:>6.0f}s"
        )
    over = " (over budget!)" if elapsed > budget else ""
    print(f"total {elapsed / 60:.1f} min of {budget / 60:.0f} min budget{over}")


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #


def _md_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_markdown(path: Path, env: dict, cases: list[CaseResult], meta: dict) -> None:
    overall = meta["overall"]
    badge = {"PASS": "✅ PASS", "FAIL": "❌ FAIL"}.get(overall, overall)
    lines = [
        f"# skasim validation report — {badge}",
        "",
        f"- **Date (UTC):** {meta['started_utc']}",
        f"- **Commit:** `{env['git']['commit']}` on `{env['git']['branch']}`"
        + (" — **working tree dirty**" if env["git"]["dirty"] else ""),
        f"- **skasim code:** `{env['skasim_path']}`",
        f"- **Tools:** {', '.join(f'{k} {v}' for k, v in env['tools'].items())}",
        f"- **Duration:** {meta['elapsed_s'] / 60:.1f} min "
        f"(budget {meta['budget_s'] / 60:.0f} min)"
        + (" — ⚠️ over budget" if meta["elapsed_s"] > meta["budget_s"] else ""),
        f"- **Thresholds:** `{meta['thresholds_file']}`",
        "",
        "## Summary",
        "",
        "| Case | What it covers | Status | Checks | Time |",
        "|---|---|---|---|---|",
    ]
    for c in cases:
        lines.append(
            f"| [{c.name}](#{c.name.replace('_', '-')}) | {_md_cell(c.summary)} | "
            f"{_status_md(c.status)} | {c.n_pass}/{len(c.results)} | "
            f"{c.elapsed_s:.0f} s |"
        )
    failures = [(c, r) for c in cases for r in c.results if r.status != PASS]
    if failures or any(c.message for c in cases if c.status != PASS):
        lines += ["", "## Failures", ""]
        for c in cases:
            if c.status != PASS and c.message:
                lines.append(f"- **{c.name}**: {_md_cell(c.message)}")
        for c, r in failures:
            if r.measured is None:
                what = _md_cell(r.detail) or "failed"
            else:
                what = (
                    f"measured {_fmt(r.measured)}, expected {_fmt(r.expected)} "
                    f"{r.tolerance} {r.unit}"
                    + (f" ({_md_cell(r.detail)})" if r.detail else "")
                )
            lines.append(f"- **{c.name}** — {r.name}: {what}")
    for c in cases:
        lines += ["", f"## {c.name}", "", f"**{c.title}** — {c.summary}.", ""]
        if c.message:
            lines += [f"> {_md_cell(c.message)}", ""]
        if c.figure:
            lines += [f"![{c.name}]({c.figure})", "", f"*{c.caption}*", ""]
        if c.results:
            lines += [
                "| Check | Level | Measured | Expected | Tolerance | Status |",
                "|---|---|---|---|---|---|",
            ]
            for r in c.results:
                measured = _fmt(r.measured) if r.measured is not None else r.detail
                lines.append(
                    f"| {_md_cell(r.name)} | {r.level} | {_md_cell(measured)} "
                    f"{r.unit if r.measured is not None else ''} | "
                    f"{_fmt(r.expected)} | {r.tolerance} | {_status_md(r.status)} |"
                )
    path.write_text("\n".join(lines) + "\n")


def _status_md(status: str) -> str:
    return {
        PASS: "✅ PASS",
        FAIL: "❌ FAIL",
        TIMEOUT: "⏱ TIMEOUT",
        ERROR: "💥 ERROR",
    }.get(status, status)


def write_json(path: Path, env: dict, cases: list[CaseResult], meta: dict) -> None:
    payload = {**meta, "environment": env, "cases": [c.as_dict() for c in cases]}
    path.write_text(json.dumps(payload, indent=2, default=str))
