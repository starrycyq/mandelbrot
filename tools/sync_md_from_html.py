# -*- coding: utf-8 -*-
"""把 docs/JOURNEY.html 反向同步回 docs/JOURNEY.md。

现在的底稿是 HTML：你在网页里（或文本编辑器里）改字，改完运行
    python tools/sync_md_from_html.py
Markdown 就会按网页内容重新生成，两者保持同序同声。

约定：只改标签之间的文字，不要动标签本身。
"""
import re, html, io, os, sys

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')
HTML = os.path.join(DOCS, 'JOURNEY.html')
MD = os.path.join(DOCS, 'JOURNEY.md')

src = io.open(HTML, encoding='utf-8').read()


def inline(s):
    s = re.sub(r'<code>(.*?)</code>', lambda m: '`%s`' % m.group(1), s, flags=re.S)
    s = re.sub(r'<strong>(.*?)</strong>', lambda m: '**%s**' % m.group(1), s, flags=re.S)
    s = re.sub(r'<span class="lb">.*?</span>', '', s, flags=re.S)
    s = re.sub(r'<[^>]+>', '', s)
    s = html.unescape(s)
    return re.sub(r'\s+', ' ', s).strip()


# ── 页首 ──────────────────────────────────────────────
hero = re.search(r'<header class="hero">(.*?)</header>', src, re.S).group(1)
h1 = re.search(r'<h1>(.*?)<small>(.*?)</small></h1>', hero, re.S)
title = inline(h1.group(1))
subtitle = inline(h1.group(2))
note = re.search(r'<p class="note">(.*?)</p>', hero, re.S)
note = inline(note.group(1)) if note else ''

# ── 正文 ──────────────────────────────────────────────
main = re.search(r'<main>(.*?)</main>', src, re.S).group(1)

BLOCK = re.compile(
    r'<h3[^>]*>(?P<h3>.*?)</h3>'
    r'|<p class="note[^"]*"[^>]*>(?P<note>.*?)</p>'
    r'|<p class="once[^"]*"[^>]*>(?P<once>.*?)</p>'
    r'|<p class="rv[^"]*"[^>]*>(?P<p>.*?)</p>'
    r'|<aside class="box[^"]*"[^>]*>(?P<aside>.*?)</aside'
    r'|<pre class="rv[^"]*"[^>]*><code>(?P<pre>.*?)</code></pre>'
    r'|<table class="rv[^"]*"[^>]*>(?P<table>.*?)</table>'
    r'|<ol class="rv[^"]*"[^>]*>(?P<ol>.*?)</ol>'
    r'|<ul class="rv[^"]*"[^>]*>(?P<ul>.*?)</ul>'
    r'|<div class="doit[^"]*"[^>]*>(?P<doit>.*?)</div></div>',
    re.S,
)

out = []
if title:
    out.append('# %s' % title)
    out.append('')
if subtitle:
    out.append('## %s' % subtitle)
    out.append('')
if note:
    out.append('> %s' % note)
    out.append('')
out.append('---')
out.append('')

for sec_i, sec in enumerate(re.finditer(r'<section id="s[0-9b]+">(.*?)</section>', main, re.S)):
    body = sec.group(1)
    h2 = re.search(r'<h2[^>]*>(.*?)</h2>', body, re.S)
    if not h2:
        continue
    if sec_i > 0:
        out.append('---')
        out.append('')
    out.append('## %s' % inline(h2.group(1)))
    out.append('')

    for m in BLOCK.finditer(body):
        kind = m.lastgroup
        val = m.group(kind)
        if kind == 'h3':
            out.append('### %s' % inline(val))
            out.append('')
        elif kind == 'note':
            out.append('> %s' % inline(val))
            out.append('')
        elif kind == 'once':
            out.append(inline(val))
            out.append('')
        elif kind == 'p':
            out.append(inline(val))
            out.append('')
        elif kind == 'aside':
            lb = re.search(r'<span class="lb">(.*?)</span>', val, re.S)
            if lb:
                out.append('> 【%s】%s' % (inline(lb.group(1)), inline(val[lb.end():])))
            else:
                out.append('> %s' % inline(val))
            out.append('')
        elif kind == 'pre':
            code = html.unescape(val).strip('\n')
            lang = 'bash' if re.search(r'nvidia-smi|bash engine/|echo "', code) else 'text'
            out.append('```%s' % lang)
            out.append(code)
            out.append('```')
            out.append('')
        elif kind == 'table':
            rows = []
            for tr in re.finditer(r'<tr>(.*?)</tr>', val, re.S):
                cells = [inline(c) for c in re.findall(r'<t[hd]>(.*?)</t[hd]>', tr.group(1), re.S)]
                if cells:
                    rows.append('| ' + ' | '.join(cells) + ' |')
                if len(rows) == 1:
                    rows.append('|' + '---|' * len(cells))
            out.extend(rows)
            out.append('')
        elif kind in ('ol', 'ul'):
            items = re.findall(r'<li>(.*?)</li>', val, re.S)
            for n, it in enumerate(items, 1):
                out.append(('%d. %s' if kind == 'ol' else '- %s') % (n, inline(it)) if kind == 'ol' else '- %s' % inline(it))
            out.append('')
        elif kind == 'doit':
            out.append('所以，do it！')
            out.append('')

md = '\n'.join(out).rstrip() + '\n'
md = re.sub(r'\n{3,}', '\n\n', md)
io.open(MD, 'w', encoding='utf-8', newline='\n').write(md)
print('sections 回写完成 -> %s (%d 字)' % (MD, len(md)))