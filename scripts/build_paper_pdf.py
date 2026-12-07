#!/usr/bin/env python3
"""Render `paper/meb_e8_kv.md` + high-res `assets/*.png` into an arXiv-style academic PDF
(`paper/meb_e8_kv.pdf`) via local headless Chromium/Edge (zero external TeX installation needed).

Usage:
    python scripts/build_paper_pdf.py --author "Your Name" --doi "10.5281/zenodo.XXXXXXX"
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MD = ROOT / "paper" / "meb_e8_kv.md"
DEFAULT_PDF = ROOT / "paper" / "meb_e8_kv.pdf"

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]

_GREEK_AND_SYM = [
    (r"\\mathbb\{R\}", "ℝ"),
    (r"\\mathbb\{Z\}", "ℤ"),
    (r"\\mathbb\{E\}", "𝔼"),
    (r"\\mathbb\{N\}", "ℕ"),
    (r"\\mathcal\{N\}", "𝒩"),
    (r"\\mathcal\{O\}", "𝒪"),
    (r"\\mathcal\{L\}", "ℒ"),
    (r"\\mathcal\{B\}", "ℬ"),
    (r"\\mathcal\{S\}", "𝒮"),
    (r"\\mathcal\{P\}", "𝒫"),
    (r"\\mathcal\{D\}", "𝒟"),
    (r"\\mathcal\{A\}", "𝒜"),
    (r"\\alpha(?![a-zA-Z])", "α"),
    (r"\\beta(?![a-zA-Z])", "β"),
    (r"\\gamma(?![a-zA-Z])", "γ"),
    (r"\\delta(?![a-zA-Z])", "δ"),
    (r"\\Delta(?![a-zA-Z])", "Δ"),
    (r"\\varepsilon(?![a-zA-Z])", "ε"),
    (r"\\epsilon(?![a-zA-Z])", "ε"),
    (r"\\lambda(?![a-zA-Z])", "λ"),
    (r"\\Lambda(?![a-zA-Z])", "Λ"),
    (r"\\mu(?![a-zA-Z])", "μ"),
    (r"\\sigma(?![a-zA-Z])", "σ"),
    (r"\\Sigma(?![a-zA-Z])", "Σ"),
    (r"\\pi(?![a-zA-Z])", "π"),
    (r"\\Pi(?![a-zA-Z])", "Π"),
    (r"\\tau(?![a-zA-Z])", "τ"),
    (r"\\theta(?![a-zA-Z])", "θ"),
    (r"\\phi(?![a-zA-Z])", "φ"),
    (r"\\rho(?![a-zA-Z])", "ρ"),
    (r"\\omega(?![a-zA-Z])", "ω"),
    (r"\\chi(?![a-zA-Z])", "χ"),
    (r"\\ell(?![a-zA-Z])", "ℓ"),
    (r"\\infty(?![a-zA-Z])", "∞"),
    (r"\\leq(?![a-zA-Z])", "≤"),
    (r"\\le(?![a-zA-Z])", "≤"),
    (r"\\geq(?![a-zA-Z])", "≥"),
    (r"\\ge(?![a-zA-Z])", "≥"),
    (r"\\neq(?![a-zA-Z])", "≠"),
    (r"\\approx(?![a-zA-Z])", "≈"),
    (r"\\equiv(?![a-zA-Z])", "≡"),
    (r"\\triangleq(?![a-zA-Z])", "≜"),
    (r"\\sim(?![a-zA-Z])", "∼"),
    (r"\\ll(?![a-zA-Z])", "≪"),
    (r"\\gg(?![a-zA-Z])", "≫"),
    (r"\\times(?![a-zA-Z])", "×"),
    (r"\\otimes(?![a-zA-Z])", "⊗"),
    (r"\\cdot(?![a-zA-Z])", "·"),
    (r"\\dots(?![a-zA-Z])", "…"),
    (r"\\ldots(?![a-zA-Z])", "…"),
    (r"\\pm(?![a-zA-Z])", "±"),
    (r"\\perp(?![a-zA-Z])", "⊥"),
    (r"\\top(?![a-zA-Z])", "⊤"),
    (r"\\angle(?![a-zA-Z])", "∠"),
    (r"\\downarrow(?![a-zA-Z])", "↓"),
    (r"\\uparrow(?![a-zA-Z])", "↑"),
    (r"\\cup(?![a-zA-Z])", "∪"),
    (r"\\bigcup(?![a-zA-Z])", "⋃"),
    (r"\\setminus(?![a-zA-Z])", "∖"),
    (r"\\in(?![a-zA-Z])", "∈"),
    (r"\\notin(?![a-zA-Z])", "∉"),
    (r"\\subseteq(?![a-zA-Z])", "⊆"),
    (r"\\subset(?![a-zA-Z])", "⊂"),
    (r"\\sum(?![a-zA-Z])", "∑"),
    (r"\\prod(?![a-zA-Z])", "∏"),
    (r"\\langle(?![a-zA-Z])", "⟨"),
    (r"\\rangle(?![a-zA-Z])", "⟩"),
    (r"\\lceil(?![a-zA-Z])", "⌈"),
    (r"\\rceil(?![a-zA-Z])", "⌉"),
    (r"\\lfloor(?![a-zA-Z])", "⌊"),
    (r"\\rfloor(?![a-zA-Z])", "⌋"),
    (r"\\lvert(?![a-zA-Z])", "|"),
    (r"\\rvert(?![a-zA-Z])", "|"),
    (r"\\mid(?![a-zA-Z])", " | "),
    (r"\\middle\|", " | "),
    (r"\\square(?![a-zA-Z])", "□"),
    (r"\\pmod\{([^}]+)\}", r" (mod \1)"),
    (r"\\to(?![a-zA-Z])", "→"),
    (r"\\rightarrow(?![a-zA-Z])", "→"),
    (r"\\leftarrow(?![a-zA-Z])", "←"),
    (r"\\Rightarrow(?![a-zA-Z])", "⇒"),
    (r"\\forall(?![a-zA-Z])", "∀"),
    (r"\\exists(?![a-zA-Z])", "∃"),
    (r"\\arg\\min(?![a-zA-Z])", "arg min"),
    (r"\\arg\\max(?![a-zA-Z])", "arg max"),
    (r"\\min(?![a-zA-Z])", "min"),
    (r"\\max(?![a-zA-Z])", "max"),
    (r"\\log(?![a-zA-Z])", "log"),
    (r"\\exp(?![a-zA-Z])", "exp"),
    (r"\\sin(?![a-zA-Z])", "sin"),
    (r"\\cos(?![a-zA-Z])", "cos"),
    (r"\\tan(?![a-zA-Z])", "tan"),
    (r"\\det(?![a-zA-Z])", "det"),
    (r"\\operatorname\{([^}]+)\}", r"\1"),
    (r"\\bigl(?![a-zA-Z])", ""),
    (r"\\bigr(?![a-zA-Z])", ""),
    (r"\\Bigl?(?![a-zA-Z])", ""),
    (r"\\Bigr(?![a-zA-Z])", ""),
    (r"\\big(?![a-zA-Z])", ""),
    (r"\\left(?![a-zA-Z])", ""),
    (r"\\right(?![a-zA-Z])", ""),
    (r"\\qquad(?![a-zA-Z])", "    "),
    (r"\\quad(?![a-zA-Z])", "  "),
    (r"\\,", " "),
    (r"\\;", " "),
    (r"\\!", ""),
    (r"\\%", "%"),
]


def _extract_balanced(s: str, start: int) -> tuple[str, int]:
    """Given s[start] == '{', return (inner, end_index_exclusive)."""
    depth = 0
    for j in range(start, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1 : j], j + 1
    return s[start + 1 :], len(s)


def _replace_fracs(s: str, display: bool) -> str:
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        for cmd in ("\\frac{", "\\tfrac{", "\\dfrac{"):
            if s.startswith(cmd, i):
                num, j = _extract_balanced(s, i + len(cmd) - 1)
                if j < n and s[j] == "{":
                    den, k = _extract_balanced(s, j)
                    num_h = _render_math_inner(_replace_fracs(num, False))
                    den_h = _render_math_inner(_replace_fracs(den, False))
                    if display:
                        out.append(f'<span class="mfrac"><span class="mnum">{num_h}</span><span class="mden">{den_h}</span></span>')
                    else:
                        out.append(f"({num_h})/({den_h})")
                    i = k
                    break
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def _render_math_expr(expr: str, display: bool = False) -> str:
    s = html.escape(expr.strip(), quote=False)
    # Safe literal replacements BEFORE regexes (no regex pipe/brace ambiguity!)
    s = s.replace(r"\|", "‖").replace(r"\{", "{").replace(r"\}", "}")
    s = re.sub(r"\\begin\{smallmatrix\}.*?\\end\{smallmatrix\}", "[1, 1; 1, -1]", s, flags=re.S)
    s = re.sub(r"\\stackrel\{\\mathrm\{i\.i\.d\.\}\}\{\\sim\}", " ∼ (i.i.d.) ", s)
    s = re.sub(r"\\stackrel\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\{\\sim\}", " ∼ (i.i.d.) ", s)
    s = _replace_fracs(s, display=display)
    s = _render_math_inner(s)
    cls = "math-display" if display else "math-inline"
    return f'<span class="{cls}">{s}</span>'


def _render_math_inner(s: str) -> str:
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
    s = re.sub(r"\\(?:text|mathrm|texttt|operatorname)\{([^{}]+)\}", r'<span class="mrm">\1</span>', s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r"<b>\1</b>", s)
    # Handle nested braces inside \widehat{...} (e.g. \widehat{\langle q, k\rangle})
    while "\\widehat{" in s:
        idx = s.index("\\widehat{")
        inner, end = _extract_balanced(s, idx + len("\\widehat"))
        s = s[:idx] + f"({inner})&#770;" + s[end:]
    s = re.sub(r"\\hat\{([^{}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\tilde\{([^{}]+)\}", r"\1&#771;", s)
    s = re.sub(r"\\bar\{([^{}]+)\}", r"\1&#772;", s)
    s = re.sub(r"\\vec\{([^{}]+)\}", r"<b>\1</b>", s)
    for pat, rep in _GREEK_AND_SYM:
        s = re.sub(pat, rep, s)
    # Subscripts and superscripts (handle up to 2 passes for nested)
    for _ in range(2):
        s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
        s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9α-ω⊥⊤]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9*′'⊤⊥]+)", r"<sup>\1</sup>", s)
    return s


def _inline_md(text: str) -> str:
    # Protect inline code first
    code_slots: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_slots)
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{idx}\x00"

    t = re.sub(r"`([^`]+)`", _stash_code, text)

    # Protect inline math $...$
    math_slots: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        idx = len(math_slots)
        math_slots.append(_render_math_expr(m.group(1), display=False))
        return f"\x00MATH{idx}\x00"

    t = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", _stash_math, t)

    t = html.escape(t, quote=False)
    # Markdown links [text](url)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
    # Bold & italic
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)

    for idx, val in enumerate(math_slots):
        t = t.replace(f"\x00MATH{idx}\x00", val)
    for idx, val in enumerate(code_slots):
        t = t.replace(f"\x00CODE{idx}\x00", val)
    return t


def _embed_img_tag(img_path: Path, alt: str, caption: str) -> str:
    if not img_path.is_file():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    # Avoid duplicate caption when the markdown paragraph immediately below already starts with *Figure
    if not caption:
        return (
            '<figure class="paper-fig">'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}" />'
            "</figure>"
        )
    return (
        '<figure class="paper-fig">'
        f'<img src="data:image/png;base64,{b64}" alt="{html.escape(alt)}" />'
        f"<figcaption>{_inline_md(caption)}</figcaption>"
        "</figure>"
    )


def _markdown_to_academic_html(
    md_text: str,
    *,
    author: str,
    orcid: str,
    doi: str,
    repo_url: str,
    embed_figures: bool = True,
) -> str:
    lines = md_text.splitlines()
    title = "MEB-E8-KV: Full-Rank E8 Lattice Quantization and Certified Block Skipping for Long-Context KV Caches"
    body_lines = lines
    for i, ln in enumerate(lines):
        if ln.startswith("# "):
            title = ln[2:].strip()
            body_lines = lines[i + 1 :]
            break

    html_parts: list[str] = []
    i = 0
    n = len(body_lines)
    in_ul = False
    in_ol = False
    in_abstract = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    while i < n:
        raw = body_lines[i]
        s = raw.strip()

        # Skip leading metadata lines if author/date already in header
        if i < 6 and (s.startswith("**Authors") or s.startswith("**License") or s.startswith("**Status") or s == "---"):
            i += 1
            continue

        # Display math block $$ ... $$
        if s.startswith("$$"):
            _close_lists()
            if s.endswith("$$") and len(s) > 4:
                expr = s[2:-2]
                i += 1
            else:
                buf = [s[2:]]
                i += 1
                while i < n and not body_lines[i].strip().endswith("$$"):
                    buf.append(body_lines[i])
                    i += 1
                if i < n:
                    buf.append(body_lines[i].strip()[:-2])
                    i += 1
                expr = " ".join(buf)
            html_parts.append(f'<div class="eq-block">{_render_math_expr(expr, display=True)}</div>')
            continue

        # Fenced code block
        if s.startswith("```"):
            _close_lists()
            buf = []
            i += 1
            while i < n and not body_lines[i].strip().startswith("```"):
                buf.append(body_lines[i])
                i += 1
            i += 1
            html_parts.append(f'<pre class="code-block"><code>{html.escape(chr(10).join(buf))}</code></pre>')
            continue

        # Headings
        if s.startswith("## "):
            _close_lists()
            if in_abstract:
                html_parts.append("</div>")
                in_abstract = False
            htxt = s[3:].strip()
            if htxt.lower() == "abstract":
                html_parts.append('<div class="abstract-box"><div class="abstract-title">Abstract</div>')
                in_abstract = True
            else:
                html_parts.append(f"<h2>{_inline_md(htxt)}</h2>")
            i += 1
            continue
        if s.startswith("### "):
            _close_lists()
            html_parts.append(f"<h3>{_inline_md(s[4:].strip())}</h3>")
            i += 1
            continue
        if s.startswith("#### "):
            _close_lists()
            html_parts.append(f"<h4>{_inline_md(s[5:].strip())}</h4>")
            i += 1
            continue

        # Markdown image ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            _close_lists()
            alt, relp = m_img.group(1), m_img.group(2)
            p = (DEFAULT_MD.parent / relp).resolve()
            if not p.is_file():
                p = (ROOT / relp.lstrip("./")).resolve()
            # Check if next non-empty line is already an explicit italicized caption (*Figure ...*)
            j_nxt = i + 1
            while j_nxt < n and not body_lines[j_nxt].strip():
                j_nxt += 1
            has_md_cap = j_nxt < n and body_lines[j_nxt].strip().startswith("*Figure")
            html_parts.append(_embed_img_tag(p, alt, "" if has_md_cap else alt))
            i += 1
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", body_lines[i + 1].strip()):
            _close_lists()
            hdr_cells = [c.strip() for c in s.strip("|").split("|")]
            align_cells = [c.strip() for c in body_lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for ac in align_cells:
                if ac.endswith(":") and ac.startswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < n and body_lines[i].strip().startswith("|"):
                rc = [c.strip() for c in body_lines[i].strip().strip("|").split("|")]
                rows.append(rc)
                i += 1
            tbl = ['<table class="booktabs"><thead><tr>']
            for ci, hc in enumerate(hdr_cells):
                al = aligns[ci] if ci < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{_inline_md(hc)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for ci, val in enumerate(r):
                    al = aligns[ci] if ci < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{_inline_md(val)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            html_parts.append("".join(tbl))
            continue

        # Blockquote (Theorems / Lemmas)
        if s.startswith("> "):
            _close_lists()
            qbuf = []
            while i < n and body_lines[i].strip().startswith(">"):
                qbuf.append(body_lines[i].strip().lstrip(">").strip())
                i += 1
            html_parts.append(f'<div class="theorem-box">{_inline_md(" ".join(qbuf))}</div>')
            continue

        # Lists
        if re.match(r"^[-*]\s+", s):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{_inline_md(re.sub(r'^[-*]\s+', '', s))}</li>")
            i += 1
            continue
        if re.match(r"^\d+\.\s+", s):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                html_parts.append("<ol>")
                in_ol = True
            html_parts.append(f"<li>{_inline_md(re.sub(r'^\d+\.\s+', '', s))}</li>")
            i += 1
            continue

        if not s or s == "---":
            _close_lists()
            i += 1
            continue

        # Paragraph (collect consecutive plain lines)
        _close_lists()
        pbuf = [s]
        i += 1
        while i < n:
            nxt = body_lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "|", ">", "```", "$$", "!["))
                or re.match(r"^[-*]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or nxt == "---"
            ):
                break
            pbuf.append(nxt)
            i += 1
        html_parts.append(f"<p>{_inline_md(' '.join(pbuf))}</p>")

    _close_lists()
    if in_abstract:
        html_parts.append("</div>")

    # Append curated publication figures appendix if markdown did not already embed them
    if embed_figures and "paper-fig" not in "\n".join(html_parts):
        fig_specs = [
            (
                ROOT / "assets" / "meb_e8_pareto_real_qwen4.png",
                "Figure 1: Rate-distortion frontier on real 10-layer Qwen4-35B-A3B (d=256, H_kv=2, 100% data-free).",
            ),
            (
                ROOT / "assets" / "meb_e8_dense28l_qwen25.png",
                "Figure 2: Cross-architecture validation across all 28 dense attention layers of Qwen2.5-7B-Instruct (d=128, H_kv=4, 100% data-free).",
            ),
            (
                ROOT / "assets" / "meb_e8_cuda_1m_t4.png",
                "Figure 3: Compiled sm_75 Tensor-Core CUDA decode latency from 1K to 1M tokens vs. TurboQuant-3b/4b and the measured 240.72 GB/s Tesla T4 HBM floor.",
            ),
        ]
        figs_html = ['<div class="figures-section"><h2>Measured Silicon Figures</h2>']
        for fp, cap in fig_specs:
            if fp.is_file():
                figs_html.append(_embed_img_tag(fp, cap, cap))
        figs_html.append("</div>")
        html_parts.append("\n".join(figs_html))

    meta_bits = [f"<strong>{html.escape(author)}</strong>"]
    if orcid:
        meta_bits.append(f"ORCID: <code>{html.escape(orcid)}</code>")
    if doi:
        meta_bits.append(f"DOI: <code>{html.escape(doi)}</code>")
    if repo_url:
        meta_bits.append(f'Code (Apache 2.0): <a href="{html.escape(repo_url)}">{html.escape(repo_url)}</a>')
    meta_line = " &nbsp;·&nbsp; ".join(meta_bits)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(title)}</title>
<style>
@page {{
  size: A4;
  margin: 18mm 18mm 20mm 18mm;
  @bottom-center {{
    content: counter(page);
    font-family: "Cambria", "Georgia", serif;
    font-size: 9pt;
    color: #444;
  }}
}}
body {{
  font-family: "Cambria", "Latin Modern Roman", "Georgia", "Times New Roman", serif;
  font-size: 10pt;
  line-height: 1.44;
  color: #14171a;
  margin: 0;
}}
.paper-header {{
  text-align: center;
  border-top: 2.2pt solid #111;
  border-bottom: 0.9pt solid #444;
  padding: 12pt 8pt 10pt 8pt;
  margin-bottom: 14pt;
}}
.paper-title {{
  font-size: 15.5pt;
  font-weight: 700;
  line-height: 1.24;
  margin: 0 0 7pt 0;
  color: #0b1220;
}}
.paper-meta {{
  font-size: 9.2pt;
  color: #334155;
}}
.abstract-box {{
  background: #f8fafc;
  border-left: 2.5pt solid #1e3a8a;
  padding: 8pt 12pt;
  margin: 0 12pt 14pt 12pt;
  font-size: 9.4pt;
  line-height: 1.42;
}}
.abstract-title {{
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 8.5pt;
  color: #1e3a8a;
  margin-bottom: 4pt;
}}
h2 {{
  font-size: 12pt;
  font-weight: 700;
  color: #0f172a;
  border-bottom: 0.6pt solid #cbd5e1;
  padding-bottom: 2pt;
  margin: 15pt 0 6pt 0;
  page-break-after: avoid;
}}
h3 {{
  font-size: 10.5pt;
  font-weight: 700;
  color: #1e293b;
  margin: 11pt 0 4pt 0;
  page-break-after: avoid;
}}
h4 {{
  font-size: 10pt;
  font-weight: 700;
  font-style: italic;
  margin: 8pt 0 3pt 0;
  page-break-after: avoid;
}}
p {{
  margin: 0 0 6.5pt 0;
  text-align: justify;
  hyphens: auto;
}}
ul, ol {{
  margin: 3pt 0 7pt 0;
  padding-left: 18pt;
}}
li {{
  margin-bottom: 3pt;
}}
code {{
  font-family: "Consolas", "Cascadia Mono", "Courier New", monospace;
  font-size: 8.5pt;
  background: #f1f5f9;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
}}
pre.code-block {{
  background: #f8fafc;
  border: 0.6pt solid #cbd5e1;
  border-radius: 3pt;
  padding: 7pt 9pt;
  font-size: 8.1pt;
  line-height: 1.35;
  overflow-x: hidden;
  white-space: pre-wrap;
  break-inside: avoid;
}}
pre.code-block code {{
  background: transparent;
  padding: 0;
}}
.eq-block {{
  text-align: center;
  margin: 8pt 0;
  padding: 4pt 0;
  font-size: 10.2pt;
  break-inside: avoid;
}}
.math-inline, .math-display {{
  font-family: "Cambria Math", "Cambria", "Georgia", serif;
  font-style: italic;
}}
.mrm {{
  font-style: normal;
}}
.mfrac {{
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  vertical-align: middle;
  margin: 0 2pt;
  font-size: 9.2pt;
}}
.mnum {{
  border-bottom: 0.6pt solid #111;
  padding: 0 3pt 1pt 3pt;
}}
.mden {{
  padding: 1pt 3pt 0 3pt;
}}
.theorem-box {{
  background: #f8fafc;
  border: 0.6pt solid #94a3b8;
  border-left: 2.5pt solid #0f766e;
  padding: 6.5pt 10pt;
  margin: 8pt 0;
  font-size: 9.5pt;
  break-inside: avoid;
}}
table.booktabs {{
  width: 100%;
  border-collapse: collapse;
  margin: 9pt 0 11pt 0;
  font-size: 8.4pt;
  line-height: 1.3;
  break-inside: avoid;
}}
table.booktabs thead th {{
  border-top: 1.2pt solid #111;
  border-bottom: 0.7pt solid #111;
  padding: 4pt 5pt;
  font-weight: 700;
  background: #f8fafc;
}}
table.booktabs tbody td {{
  padding: 3.3pt 5pt;
  border-bottom: 0.35pt solid #e2e8f0;
}}
table.booktabs tbody tr:last-child td {{
  border-bottom: 1.2pt solid #111;
}}
table.booktabs tbody tr:nth-child(even) {{
  background: #fafcff;
}}
figure.paper-fig {{
  margin: 10pt 0 12pt 0;
  text-align: center;
  break-inside: avoid;
}}
figure.paper-fig img {{
  max-width: 100%;
  max-height: 92mm;
  object-fit: contain;
  border: 0.4pt solid #e2e8f0;
}}
figure.paper-fig figcaption {{
  font-size: 8.5pt;
  color: #334155;
  margin-top: 4pt;
  text-align: left;
  line-height: 1.35;
}}
a {{
  color: #1d4ed8;
  text-decoration: none;
}}
</style>
</head>
<body>
<div class="paper-header">
  <div class="paper-title">{_inline_md(title)}</div>
  <div class="paper-meta">{meta_line}</div>
</div>
{"".join(html_parts)}
</body>
</html>
"""


def _find_browser() -> Path:
    for p in EDGE_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError("Could not find Edge or Chrome executable for headless PDF export.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_MD)
    ap.add_argument("--output", type=Path, default=DEFAULT_PDF)
    ap.add_argument("--author", default="MEB-E8-KV Authors")
    ap.add_argument("--orcid", default="")
    ap.add_argument("--doi", default="")
    ap.add_argument("--repo-url", default="https://github.com/OWNER/meb-e8-kv")
    args = ap.parse_args(argv)

    md_text = args.input.read_text(encoding="utf-8")
    doc_html = _markdown_to_academic_html(
        md_text,
        author=args.author,
        orcid=args.orcid,
        doi=args.doi,
        repo_url=args.repo_url,
    )
    browser = _find_browser()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "paper.html"
        html_path.write_text(doc_html, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={args.output.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not args.output.is_file():
            raise RuntimeError(f"PDF render failed (rc={res.returncode}): {res.stderr}")
    sz_kb = args.output.stat().st_size / 1024.0
    print(f"[build_paper_pdf] Wrote {args.output} ({sz_kb:.1f} KiB) via {browser.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
