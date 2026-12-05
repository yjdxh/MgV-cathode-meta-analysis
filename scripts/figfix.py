"""Typographic fixes applied to every matplotlib text before saving: hyphen-minus before digits -> U+2212; 'p =' -> italic p."""
import re, matplotlib.figure, matplotlib.text
_orig = matplotlib.figure.Figure.savefig
def _fix(s):
    parts = s.split("$")
    for i in range(0, len(parts), 2):  # only outside math mode
        parts[i] = re.sub(r"(?<![\w])-(?=\d|\.\d)", "−", parts[i])
        parts[i] = re.sub(r"(?<![\w])p = ", "\x00p\x00 = ", parts[i])
    return "$".join(parts).replace("\x00p\x00", "$p$")
def savefig(self, *a, **k):
    for t in self.findobj(matplotlib.text.Text):
        txt = t.get_text()
        if txt: t.set_text(_fix(txt))
    return _orig(self, *a, **k)
matplotlib.figure.Figure.savefig = savefig
