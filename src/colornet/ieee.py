"""Minimal IEEE-conference-style layout engine on ReportLab: two columns, column and page-wide
floats, automatic figure/table/citation numbering, embedded STIX (Times-like) fonts."""
import io, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib.colors import black
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (ActionFlowable, BaseDocTemplate, CondPageBreak, Flowable, Frame, Image,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

W, H = letter
MX, TOP, BOT, GUT = 45, 54, 60, 18
COLW = (W - 2 * MX - GUT) / 2
TEXTW = W - 2 * MX

_d = os.path.join(matplotlib.get_data_path(), "fonts/ttf/")
for n, f in (("Tx", "STIXGeneral"), ("Tx-B", "STIXGeneralBol"), ("Tx-I", "STIXGeneralItalic"), ("Tx-BI", "STIXGeneralBolIta")):
    pdfmetrics.registerFont(TTFont(n, _d + f + ".ttf"))
pdfmetrics.registerFontFamily("Tx", normal="Tx", bold="Tx-B", italic="Tx-I", boldItalic="Tx-BI")


def st(name, **k):
    base = dict(fontName="Tx", fontSize=10, leading=11.6, alignment=TA_JUSTIFY, textColor=black,
                hyphenationLang="en_US", uriWasteReduce=0.3, allowWidows=0, allowOrphans=0)
    base.update(k)
    return ParagraphStyle(name, **base)


BODY = st("body", firstLineIndent=10)
NOIND = st("noind")   # continuation of a sentence after an equation
S = dict(
    title=st("title", fontSize=22, leading=26, alignment=TA_CENTER, spaceAfter=10, hyphenationLang=""),
    author=st("author", fontSize=11, leading=13, alignment=TA_CENTER, hyphenationLang=""),
    abstract=st("abs", fontName="Tx-B", fontSize=9, leading=10.4, firstLineIndent=10, spaceAfter=5),
    h1=st("h1", alignment=TA_CENTER, spaceBefore=9, spaceAfter=4, keepWithNext=1, hyphenationLang=""),
    h2=st("h2", fontName="Tx-I", alignment=TA_LEFT, spaceBefore=6, spaceAfter=3, keepWithNext=1, hyphenationLang=""),
    cap=st("cap", fontSize=8, leading=9.2),
    tcap=st("tcap", fontSize=8, leading=9.4, alignment=TA_CENTER, hyphenationLang=""),
    cell=st("cell", fontSize=8, leading=9.2, alignment=TA_LEFT, hyphenationLang=""),
    ref=st("ref", hyphenationLang="", fontSize=8, leading=9.2, leftIndent=16, firstLineIndent=-16, spaceAfter=1.5),
)


class Group(Flowable):
    """Unsplittable vertical stack used for floats."""
    def __init__(self, items, wide=False):
        super().__init__(); self.items, self.wide = items, wide

    def wrap(self, aw, ah):
        self.dims = [f.wrap(aw, ah) for f in self.items]; self.aw = aw
        return aw, sum(d[1] for d in self.dims)

    def draw(self):
        y = sum(d[1] for d in self.dims)
        for f, (w, h) in zip(self.items, self.dims):
            y -= h
            f.drawOn(self.canv, (self.aw - w) / 2, y)


class Flush(Flowable):
    """Marks the point before which all pending floats must be placed."""
    def wrap(self, *a): return 0, 0
    def draw(self): pass


class Paper(BaseDocTemplate):
    """Column floats go in place if they fit, otherwise to the top of the next column; text keeps
    flowing meanwhile. Page-wide floats are placed at the top of the next page."""
    def __init__(self, path, header, **k):
        super().__init__(path, pagesize=letter, leftMargin=MX, rightMargin=MX, topMargin=TOP, bottomMargin=BOT, **k)
        hh = sum(f.wrap(TEXTW, H)[1] + f.getSpaceAfter() for f in header) + 14
        self.pending, self.wides = [], []
        self.addPageTemplates([
            PageTemplate("first", [self._fr(MX, H - TOP - hh, TEXTW, hh)] + self._cols(hh), onPage=self._foot),
            PageTemplate("body", self._cols(0), onPage=self._foot)])
        self.header = header

    def _fr(self, x, y, w, h):
        return Frame(x, y, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    def _cols(self, off):
        return [self._fr(MX + i * (COLW + GUT), BOT, COLW, H - TOP - BOT - off) for i in (0, 1)]

    def _foot(self, c, doc):
        c.setFont("Tx", 8); c.drawCentredString(W / 2, 34, str(doc.page))

    def handle_pageBegin(self):
        # Select a template with room for a waiting page-wide float.
        if self.wides and self.page >= 1:
            g = self.wides.pop(0); h = g.wrap(TEXTW, H)[1] + 10

            def on(c, doc, g=g, h=h):
                self._foot(c, doc); g.wrap(TEXTW, H); g.drawOn(c, MX, H - TOP - h + 10)
            t = PageTemplate(f"wide{self.page}", self._cols(h), onPage=on); t.autoNextPageTemplate = "body"
            t.pagesize = self.pagesize
            self.pageTemplates.append(t); self.pageTemplate = t
        super().handle_pageBegin()

    def handle_flowable(self, fl):
        f = fl[0]
        if self.pending and self.frame is not None and self.frame._atTop and not isinstance(f, ActionFlowable):
            fl.insert(0, self.pending.pop(0)); f = fl[0]; f.placed = True
        if isinstance(f, Flush):
            fl.pop(0)
            if self.pending:
                fl.insert(0, f); g = self.pending.pop(0); g.placed = True; fl.insert(0, g)
            return
        if isinstance(f, Group) and self.frame is not None:
            if f.wide:
                self.wides.append(fl.pop(0)); return
            h = f.wrap(COLW, H)[1]
            if not getattr(f, "placed", False) and (self.pending or h + 4 > self.frame._y - self.frame._y1p):
                self.pending.append(fl.pop(0)); return
        super().handle_flowable(fl)


def equation(tex, num, size=10):
    """Typeset with matplotlib mathtext at 600 dpi, grayscale."""
    fig = plt.figure(figsize=(3, 1))
    with plt.rc_context({"mathtext.fontset": "stix", "figure.constrained_layout.use": False}):
        fig.text(0, 0.5, f"${tex}$", fontsize=size)
        b = io.BytesIO(); fig.savefig(b, dpi=600, bbox_inches="tight", pad_inches=0.01, facecolor="white"); plt.close(fig)
    im = PILImage.open(b).convert("L"); o = io.BytesIO(); im.save(o, "PNG"); o.seek(0)
    i = Image(o, im.width * 72 / 600, im.height * 72 / 600)
    t = Table([["", i, Paragraph(f"({num})", st("eq", alignment=2))]], colWidths=[18, COLW - 36, 18])
    t.setStyle(TableStyle([("ALIGN", (1, 0), (1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return t


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


class Builder:
    """Collects the story. Inline markup: {fig:key}, {tab:key}, {cite:a,b} are numbered in order
    of first mention, as IEEE style requires."""
    def __init__(self, refs, figdir):
        self.refs, self.figdir = refs, figdir
        self.story, self.n = [], dict(fig=[], tab=[], cite=[])
        self.sec = self.sub = self.eqs = 0; self.made = dict(fig=[], tab=[])

    def num(self, kind, key):
        if key not in self.n[kind]: self.n[kind].append(key)
        return self.n[kind].index(key) + 1

    def x(self, t):
        def r(m):
            k, v = m.group(1), m.group(2)
            if k == "fig": return f"Fig.\u00a0{self.num(k, v)}"
            if k == "tab": return f"Table\u00a0{ROMAN[self.num(k, v) - 1]}"
            for q in v.split(","): assert q in self.refs, q
            return ", ".join(f"[{i}]" for i in sorted(self.num(k, q) for q in v.split(",")))
        return re.sub(r"\{(fig|tab|cite):([\w,]+)\}", r, t)

    def add(self, *f): self.story.extend(f)

    def p(self, t, style=BODY):
        t = self.x(" ".join(t.split())).replace("<sub>", '<sub rise="1.8" size="7">')
        if style is BODY and t.startswith("where "): style = NOIND
        self.add(Paragraph(t, style))

    def abstract(self, t): self.p(t, S["abstract"])

    @staticmethod
    def caps(t):
        return re.sub(r"[a-z]+", lambda m: f'<font size="8">{m[0].upper()}</font>', t)

    def h1(self, t, numbered=True):
        self.sub = 0
        if numbered: self.sec += 1
        self.add(CondPageBreak(48), Paragraph((ROMAN[self.sec - 1] + ". " if numbered else "") + self.caps(t), S["h1"]))

    def h2(self, t):
        self.sub += 1
        self.add(CondPageBreak(40), Paragraph(f"{chr(64 + self.sub)}. {t}", S["h2"]))

    def eq(self, tex):
        self.eqs += 1; self.add(Spacer(1, 3), equation(tex, self.eqs), Spacer(1, 3))

    def figure(self, key, file, caption, wide=False):
        n = self.num("fig", key); self.made["fig"].append(key)
        im = PILImage.open(self.figdir / f"{file}.png"); assert im.mode == "L", file
        w = TEXTW if wide else COLW
        self.add(Group([Spacer(1, 4), Image(str(self.figdir / f"{file}.png"), w, w * im.height / im.width), Spacer(1, 3),
                        Paragraph(self.x(f"Fig. {n}. {caption}"), S["cap"]), Spacer(1, 8)], wide))

    def table(self, key, caption, rows, widths, align=None):
        n = self.num("tab", key); self.made["tab"].append(key)
        body = [[Paragraph(f"<b>{c}</b>" if i == 0 else str(c),
                           ParagraphStyle("c", parent=S["cell"], alignment=TA_LEFT if j == 0 or (align and align[j] == "l") else TA_CENTER))
                 for j, c in enumerate(r)] for i, r in enumerate(rows)]
        t = Table(body, colWidths=[COLW * w / sum(widths) for w in widths])
        t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, black),
                               ("LINEBELOW", (0, -1), (-1, -1), 0.8, black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                               ("LEFTPADDING", (0, 0), (-1, -1), 2.5), ("RIGHTPADDING", (0, 0), (-1, -1), 2.5)]))
        self.add(Group([Spacer(1, 4), Paragraph(f"TABLE {ROMAN[n - 1]}", S["tcap"]), Paragraph(self.caps(caption).replace('size="8"', 'size="6.4"'), S["tcap"]),
                        Spacer(1, 3), t, Spacer(1, 9)]))

    def references(self):
        self.add(Flush()); self.h1("References", False)
        for i, k in enumerate(self.n["cite"], 1): self.add(Paragraph(f"[{i}] {self.refs[k]}", S["ref"]))
        unused = set(self.refs) - set(self.n["cite"]); assert not unused, f"uncited: {unused}"
        for k in ("fig", "tab"):
            assert self.made[k] == self.n[k], f"{k} order: mentioned {self.n[k]}, placed {self.made[k]}"
