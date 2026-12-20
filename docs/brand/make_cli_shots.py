#!/usr/bin/env python3
"""Render real Arcane CLI output as branded terminal screenshots.

Runs ./arcane with the given arguments, captures stdout/stderr, wraps the
output in an Arcane-styled terminal HTML page and screenshots it with headless
Chrome. No output text is invented.
"""
import html
import re
import subprocess
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s):
    return ANSI.sub("", s)


def colorize(line):
    esc = html.escape(line)
    if re.match(r"^(PASS)\b", line):
        return f'<span class="ok">PASS</span>' + esc[4:]
    if re.match(r"^(FAIL)\b", line):
        return f'<span class="bad">FAIL</span>' + esc[4:]
    if re.match(r"^(WARN)\b", line):
        return f'<span class="warn">WARN</span>' + esc[4:]
    if re.match(r"^(SKIP)\b", line):
        return f'<span class="dim">SKIP</span>' + esc[4:]
    if line.startswith("usage:"):
        return '<span class="cy">' + esc + "</span>"
    if line.strip().startswith("fix:"):
        return '<span class="fx">' + esc + "</span>"
    if line.startswith("  "):
        return '<span class="dim">' + esc + "</span>"
    return esc


def run(args, title, out_name, width=1180):
    p = subprocess.run([str(ROOT / "arcane"), *args], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=60)
    text = strip_ansi((p.stdout or "") + (p.stderr or "")).rstrip("\n")
    raw_lines = text.splitlines()
    lines = []
    for line in raw_lines:
        line = re.sub(r"/home/[^\s]+/engines/arcane/arcane", "./arcane", line)
        if len(line) > 112:
            wrapped = textwrap.wrap(line, width=112, subsequent_indent="      ", break_long_words=True, break_on_hyphens=False)
            lines.extend(wrapped or [""])
        else:
            lines.append(line)
    if len(lines) > 30:
        lines = lines[:29] + ["  ... (see ./arcane setup --help for all options)"]
    rendered = [f"<div>{colorize(line)}</div>" for line in lines]
    body = "\n".join(rendered)
    prompt = f"❯ ./arcane {' '.join(args)}"
    height = 128 + len(lines) * 21 + 44
    page = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&display=swap');
*{{box-sizing:border-box}} html,body{{margin:0;background:#070418;font-family:'JetBrains Mono',ui-monospace,monospace}}
.frame{{width:{width}px;height:{height}px;padding:26px;background:
 radial-gradient(700px 300px at 85% -10%,rgba(139,107,255,.30),transparent 70%),
 radial-gradient(500px 260px at 5% 110%,rgba(56,189,248,.18),transparent 70%),#070418;}}
.term{{border:1px solid #3a2b78;border-radius:16px;overflow:hidden;background:#0a0620;
 box-shadow:0 30px 80px -40px rgba(100,70,230,.9)}}
.bar{{display:flex;align-items:center;gap:8px;padding:12px 16px;background:#130c36;border-bottom:1px solid #2a1f5e}}
.bar i{{width:11px;height:11px;border-radius:50%;display:inline-block}}
.bar .t{{margin-left:10px;font-size:12px;color:#8a7fb8}}
.body{{padding:20px 24px 24px;font-size:13.5px;line-height:21px;color:#dcd5f7;white-space:pre;overflow:hidden}}
.cmd{{color:#5fe4ff;font-weight:600}}
.cmd::before{{content:'❯ ';color:#e06bff;font-weight:700}}
.ok{{color:#7ff0c4;font-weight:700}} .bad{{color:#ff7a9a;font-weight:700}}
.warn{{color:#ffd166;font-weight:700}} .dim{{color:#8a7fb8}} .cy{{color:#5fe4ff}}
.fx{{color:#e3c6ff}}
</style></head><body><div class="frame"><div class="term">
<div class="bar"><i style="background:#ff5f57"></i><i style="background:#febc2e"></i><i style="background:#28c840"></i><span class="t">{html.escape(title)}</span></div>
<div class="body"><div class="cmd">{html.escape(prompt)}</div>
{body}
<div class="cmd" style="margin-top:6px"> </div></div></div></div></body></html>"""
    html_path = Path(tempfile.mkdtemp()) / f"{out_name}.html"
    html_path.write_text(page)
    png = OUT / f"{out_name}.png"
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                    "--hide-scrollbars", "--force-device-scale-factor=1",
                    f"--window-size={width},{height}", "--virtual-time-budget=5000",
                    f"--screenshot={png}", f"file://{html_path}"],
                   check=True, capture_output=True, timeout=90)
    print("wrote", png)


run(["--help"], "arcane — help", "cli-help")
run(["doctor"], "arcane — doctor", "cli-doctor")
run(["setup", "--help"], "arcane — setup", "cli-setup")
