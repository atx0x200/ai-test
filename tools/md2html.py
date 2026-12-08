#!/usr/bin/env python3
"""md2html.py - convert one of this repository's Markdown files to HTML.

    python3 tools/md2html.py in.md out.html      # what `make html` runs

The .md files are the source of truth; the .html files are generated and
`make clean` deletes them. Don't edit an .html file by hand.

Standard library only, so it runs on the board without installing anything.
It handles the Markdown this repository uses: ATX headings (with GitHub-style
anchors), paragraphs, fenced code blocks, pipe tables, block quotes, nested
ordered and unordered lists, horizontal rules, and inline code, bold, italic,
links and <autolinks>. Links to other .md files are rewritten to .html, so the
generated pages link to each other.
"""
import html, os, re, sys

# ---------------------------------------------------------------- inline ----

def slug(text):
    """GitHub-style heading anchor: lower case, punctuation dropped, spaces -> '-'."""
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text, flags=re.UNICODE)
    return text.replace(" ", "-")


def link_target(url):
    """Point links at other Markdown files to their generated HTML."""
    if re.match(r"[a-z]+:", url):
        return url
    path, sep, frag = url.partition("#")
    if path.endswith(".md"):
        path = path[:-3] + ".html"
    return path + sep + frag


def inline(text):
    """Render inline Markdown. Code spans are cut out first so nothing inside
    them is interpreted, then everything else is escaped and formatted."""
    spans = []

    def keep(s):
        spans.append(s)
        return f"\x00{len(spans) - 1}\x00"

    text = re.sub(r"(`+)(.+?)\1", lambda m: keep("<code>" + html.escape(m.group(2).strip(" ")) + "</code>"), text)
    text = re.sub(r"<(https?://[^>\s]+)>", lambda m: keep(f'<a href="{html.escape(m.group(1))}">{html.escape(m.group(1))}</a>'), text)
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|<>])", lambda m: keep(html.escape(m.group(1))), text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
                  lambda m: f'<a href="{html.escape(link_target(m.group(2)))}">{m.group(1)}</a>', text)
    text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"(?<![\w])_(?=\S)(.+?)(?<=\S)_(?![\w])", r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], text)

# ----------------------------------------------------------------- blocks ---

FENCE = re.compile(r"^(\s*)(```+|~~~+)\s*([\w+-]*)\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
ITEM = re.compile(r"^(\s*)([*+-]|\d+[.)])\s+(.*)$")
HR = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def indent(line):
    return len(line) - len(line.lstrip(" "))


def cells(row):
    """Split a table row on '|', ignoring pipes inside code spans or escaped."""
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    out, cur, tick = [], "", False
    i = 0
    while i < len(row):
        c = row[i]
        if c == "\\" and i + 1 < len(row) and row[i + 1] == "|":
            cur += "\\|"; i += 2; continue
        if c == "`":
            tick = not tick
        if c == "|" and not tick:
            out.append(cur.strip()); cur = ""
        else:
            cur += c
        i += 1
    out.append(cur.strip())
    return out


def starts_block(line):
    return bool(FENCE.match(line) or HEADING.match(line) or ITEM.match(line)
                or HR.match(line) or line.lstrip().startswith(">") or line.lstrip().startswith("|"))


def render(lines, out, ids):
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        m = FENCE.match(line)
        if m:                                           # fenced code block
            pad, fence, lang = m.groups()
            body, i = [], i + 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                l = lines[i]
                body.append(l[len(pad):] if l.startswith(pad) else l.lstrip())
                i += 1
            cls = f' class="language-{lang}"' if lang else ""
            out.append(f"<pre><code{cls}>" + html.escape("\n".join(body)) + "</code></pre>")
            i += 1
            continue

        m = HEADING.match(line)
        if m:
            level, text = len(m.group(1)), inline(m.group(2))
            base = slug(text) or "section"
            hid, n = base, 1
            while hid in ids:
                hid, n = f"{base}-{n}", n + 1
            ids.add(hid)
            out.append(f'<h{level} id="{hid}"><a class="anchor" href="#{hid}">#</a>{text}</h{level}>')
            i += 1
            continue

        if HR.match(line) and not ITEM.match(line):
            out.append("<hr>")
            i += 1
            continue

        if line.lstrip().startswith(">"):               # block quote: render its contents
            body = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                body.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            out.append("<blockquote>")
            render(body, out, ids)
            out.append("</blockquote>")
            continue

        if "|" in line and i + 1 < len(lines) and TABLE_SEP.match(lines[i + 1]):
            head = cells(line)
            aligns = []
            for c in cells(lines[i + 1]):
                c = c.strip()
                aligns.append("center" if c.startswith(":") and c.endswith(":")
                              else "right" if c.endswith(":") else "left" if c.startswith(":") else "")
            def row(cs, tag):
                tds = []
                for k, c in enumerate(cs):
                    a = aligns[k] if k < len(aligns) and aligns[k] else ""
                    style = f' style="text-align:{a}"' if a else ""
                    tds.append(f"<{tag}{style}>{inline(c)}</{tag}>")
                return "<tr>" + "".join(tds) + "</tr>"
            out.append('<div class="table"><table><thead>' + row(head, "th") + "</thead><tbody>")
            i += 2
            while i < len(lines) and lines[i].strip() and "|" in lines[i]:
                out.append(row(cells(lines[i]), "td"))
                i += 1
            out.append("</tbody></table></div>")
            continue

        m = ITEM.match(line)
        if m:                                           # a list, possibly nested
            base = indent(line)
            ordered = m.group(2)[0].isdigit()
            start = int(re.match(r"\d+", m.group(2)).group()) if ordered else 1
            out.append(f'<ol start="{start}">' if ordered and start != 1 else "<ol>" if ordered else "<ul>")
            while i < len(lines):
                m = ITEM.match(lines[i])
                if not m or indent(lines[i]) != base:
                    break
                body_indent = len(m.group(1)) + len(m.group(2)) + 1
                body, i = [m.group(3)], i + 1
                while i < len(lines):           # the item's own lines: indented, or lazy continuation
                    l = lines[i]
                    if not l.strip():
                        if i + 1 < len(lines) and lines[i + 1].strip() and indent(lines[i + 1]) > base:
                            body.append(""); i += 1; continue
                        break
                    if indent(l) > base:
                        body.append(l[min(body_indent, indent(l)):]); i += 1; continue
                    if starts_block(l):
                        break
                    body.append(l.strip()); i += 1
                item = []
                render(body, item, ids)
                if len(item) >= 1 and item[0].startswith("<p>") and "" not in body:
                    item[0] = item[0][3:-4]             # tight list: no <p> around the text
                out.append("<li>" + "\n".join(item) + "</li>")
                while i < len(lines) and not lines[i].strip():
                    nxt = lines[i + 1] if i + 1 < len(lines) else ""
                    if ITEM.match(nxt) and indent(nxt) == base:
                        i += 1
                    else:
                        break
            out.append("</ol>" if ordered else "</ul>")
            continue

        para = []                                       # paragraph
        while i < len(lines) and lines[i].strip() and (not para or not starts_block(lines[i])):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")

# ----------------------------------------------------------------- page -----

CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --code-bg:#f6f8fa;
        --link:#0969da; --quote:#59636e; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --line:#3d444d; --code-bg:#151b23;
          --link:#4493f8; --quote:#9198a1; } }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:16px/1.6 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width:980px; margin:0 auto; padding:24px 16px 64px; }
nav { font-size:14px; color:var(--muted); margin-bottom:8px; }
a { color:var(--link); text-decoration:none; } a:hover { text-decoration:underline; }
h1, h2 { border-bottom:1px solid var(--line); padding-bottom:.3em; }
h1, h2, h3, h4 { line-height:1.25; margin:1.5em 0 .6em; position:relative; }
.anchor { position:absolute; left:-1em; padding-right:.2em; opacity:0; color:var(--muted); }
h1:hover .anchor, h2:hover .anchor, h3:hover .anchor, h4:hover .anchor { opacity:1; }
code { font:85% ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
       background:var(--code-bg); padding:.15em .35em; border-radius:4px; }
pre { background:var(--code-bg); padding:14px 16px; border-radius:6px; overflow-x:auto;
      line-height:1.4; }
pre code { background:none; padding:0; font-size:13.5px; white-space:pre; }
blockquote { margin:1em 0; padding:0 1em; color:var(--quote); border-left:4px solid var(--line); }
.table { overflow-x:auto; margin:1em 0; }
table { border-collapse:collapse; }
th, td { border:1px solid var(--line); padding:6px 12px; vertical-align:top; }
th { background:var(--code-bg); }
hr { border:0; border-top:1px solid var(--line); margin:2em 0; }
"""


def convert(src, dst):
    text = open(src, encoding="utf-8").read()
    lines = text.replace("\t", "    ").split("\n")
    body = []
    render(lines, body, set())
    m = re.search(r"^#\s+(.*)$", text, re.M)
    title = re.sub(r"[`*_]", "", m.group(1)) if m else os.path.basename(src)
    page = (f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html.escape(title)}</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n"
            f"<nav>Generated from <code>{html.escape(os.path.basename(src))}</code>; edit that file, "
            f"not this one.</nav>\n" + "\n".join(body) + "\n</main>\n</body>\n</html>\n")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: md2html.py in.md out.html")
    convert(sys.argv[1], sys.argv[2])
