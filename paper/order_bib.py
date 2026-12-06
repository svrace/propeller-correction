"""Reorder \\bibitem entries by first citation (IEEE numbering) and report missing/uncited keys.

Usage:  python paper/order_bib.py paper/paper.tex
"""
import re
import sys

path = sys.argv[1]
tex = open(path, encoding="utf-8").read()
begin, end = tex.index(r"\begin{thebibliography}"), tex.index(r"\end{thebibliography}")
head = tex[:begin]
bib = tex[begin:end]
items = re.split(r"(?=\\bibitem\{)", bib)
preamble, entries = items[0], {}
for it in items[1:]:
    key = re.match(r"\\bibitem\{([^}]+)\}", it).group(1)
    entries[key] = it.rstrip() + "\n"
order = []
for m in re.finditer(r"\\cite\{([^}]*)\}", head):
    for k in m.group(1).split(","):
        k = k.strip()
        if k and k not in order:
            order.append(k)
missing = [k for k in order if k not in entries]
unused = [k for k in entries if k not in order]
if missing:
    sys.exit(f"missing bib entries: {missing}")
new_bib = preamble.rstrip() + "\n" + "".join(entries[k] for k in order)
open(path, "w", encoding="utf-8").write(head + new_bib + tex[end:])
print("order:", order)
print("uncited (dropped):", unused)
