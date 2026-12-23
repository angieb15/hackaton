"""The lab report as an Excel file in the app's colours, with the logo on top.

write_xlsx(path, rows, ...) takes the rows of app.report_rows() (one dict per sample,
keyed by the report columns) and writes a single-sheet .xlsx: a header band with the
logo, a short summary, then the table (frozen header, filters, coloured verdicts).
"""
import os
import time

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.utils.units import pixels_to_EMU
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins

# the app's palette (static/app.css), the colours of the logo
BAR = "132343"          # navy: the header band, so the blue logo stands out
BRAND = "3450D7"
BRAND_SOFT = "E9EDFC"
INK = "132343"
INK_2 = "435178"
MUTED = "5F6B8A"
LINE = "E2E7F6"
ZEBRA = "F6F8FE"
OK, OK_SOFT = "14804A", "E5F5EC"
BAD, BAD_SOFT = "C2342B", "FDECEA"
WARN, WARN_SOFT = "B26A00", "FFF4E0"
CORAL = "FF696D"        # the logo's accent

FONT = "Calibri"
WIDTHS = {"Test set": 14, "Sample": 9, "Date & time": 19, "Interpreter": 18, "Lab worker result": 30,
          "Computer result": 32, "Computer correct?": 18, "Final result": 30, "Notes": 34}
NOT_READ = {"Not read yet", "Hidden until read", "Not shown (repeat test)"}
VERDICT_STYLE = {"Correct": (OK, OK_SOFT, "✓ Correct"), "Incorrect": (BAD, BAD_SOFT, "✗ Incorrect"),
                 "Inconclusive": (WARN, WARN_SOFT, "? Inconclusive")}


def _fill(hex_):
    return PatternFill("solid", start_color=hex_, end_color=hex_)


def _font(size=11, bold=False, color=INK, italic=False):
    return Font(name=FONT, size=size, bold=bold, color=color, italic=italic)


def write_xlsx(path, rows, columns, logo=None, exported_by=None, stats=None):
    wb = Workbook()
    ws = wb.active
    ws.title = "Report"
    ws.sheet_view.showGridLines = False
    G = 1                                   # a narrow margin column on the left
    n = len(columns) + G
    last = get_column_letter(n)
    ws.column_dimensions["A"].width = 2.5
    for i, c in enumerate(columns, 1 + G):
        ws.column_dimensions[get_column_letter(i)].width = WIDTHS.get(c, 18)

    # ---- header band: logo, name, subtitle
    for r in (1, 2, 3):
        for c in range(1, n + 1):
            ws.cell(r, c).fill = _fill(BAR)
    ws.row_dimensions[1].height = 36
    ws.row_dimensions[2].height = 24
    ws.row_dimensions[3].height = 14
    if logo and os.path.exists(logo):
        img = XLImage(logo)
        size = 62
        img.anchor = OneCellAnchor(_from=AnchorMarker(col=1, colOff=0, row=0, rowOff=pixels_to_EMU(11)),
                                   ext=XDRPositiveSize2D(pixels_to_EMU(size), pixels_to_EMU(size)))
        ws.add_image(img)
    ws["C1"] = "Second Look"
    ws["C1"].font = _font(24, True, "FFFFFF")
    ws["C1"].alignment = Alignment(vertical="bottom")
    ws["C2"] = "Immunofixation (IFE) report"
    ws["C2"].font = _font(12, False, "C9D2F5")
    ws["C2"].alignment = Alignment(vertical="top")
    when = time.strftime("%d/%m/%Y %H:%M")
    ws[f"{last}1"] = f"Exported {when}"
    ws[f"{last}2"] = f"by {exported_by}" if exported_by else ""
    for ref in (f"{last}1", f"{last}2"):
        ws[ref].font = _font(10, False, "C9D2F5")
        ws[ref].alignment = Alignment(horizontal="right", vertical="bottom" if ref.endswith("1") else "top")
    # thin coral line under the band (the logo's accent)
    for c in range(1, n + 1):
        ws.cell(4, c).fill = _fill(CORAL)
    ws.row_dimensions[4].height = 3

    # ---- summary cards
    read = [r for r in rows if r["Lab worker result"] not in NOT_READ]
    judged = [r for r in read if r["Computer correct?"] in ("Correct", "Incorrect")]
    agree = (stats or {}).get("match_rate")
    cards = [
        ("Samples", str(len(rows))),
        ("Read", f"{len(read)} / {len(rows)}"),
        ("Reader ↔ computer agreement", f"{round(agree * 100)}%" if agree is not None else "—"),
        ("Computer correct", f"{round(100 * sum(r['Computer correct?'] == 'Correct' for r in judged) / len(judged))}%"
         if judged else "—"),
    ]
    ws.row_dimensions[5].height = 10
    ws.row_dimensions[6].height = 18
    ws.row_dimensions[7].height = 30
    spans = [(2, 3), (4, 5), (6, 7), (8, 9)] if n >= 9 else [(i, i) for i in range(2, 6)]
    thin = Side(style="thin", color=LINE)
    for (a, b), (label, value) in zip(spans, cards):
        for r in (6, 7):
            if b > a:
                ws.merge_cells(start_row=r, start_column=a, end_row=r, end_column=b)
            for c in range(a, b + 1):
                cell = ws.cell(r, c)
                cell.fill = _fill(BRAND_SOFT)
                cell.border = Border(top=thin if r == 6 else None, bottom=thin if r == 7 else None,
                                     left=thin if c == a else None, right=thin if c == b else None)
        ws.cell(6, a, label).font = _font(9, True, INK_2)
        ws.cell(6, a).alignment = Alignment(indent=1, vertical="bottom")
        ws.cell(7, a, value).font = _font(18, True, BRAND)
        ws.cell(7, a).alignment = Alignment(indent=1, vertical="center")
    ws.row_dimensions[8].height = 12

    # ---- the table
    top = 9
    ws.row_dimensions[top].height = 26
    for i, c in enumerate(columns, 1 + G):
        cell = ws.cell(top, i, c)
        cell.fill = _fill(BRAND)
        cell.font = _font(11, True, "FFFFFF")
        cell.alignment = Alignment(vertical="center", indent=1)
    line = Border(bottom=Side(style="thin", color=LINE))
    for k, row in enumerate(rows):
        r = top + 1 + k
        ws.row_dimensions[r].height = 22
        unread = row["Lab worker result"] in NOT_READ
        for i, c in enumerate(columns, 1 + G):
            v = row.get(c, "")
            cell = ws.cell(r, i, v)
            if isinstance(v, str) and v.startswith("="):
                cell.data_type = "s"                # a note that starts with "=" is text, not a formula
            cell.border = line
            cell.alignment = Alignment(vertical="center", indent=1, wrap_text=(c == "Notes"))
            cell.font = _font(11, c == "Final result" and not unread, INK)
            if k % 2:
                cell.fill = _fill(ZEBRA)
            if v in NOT_READ:
                cell.font = _font(11, False, MUTED, italic=True)
            if c == "Computer correct?" and v in VERDICT_STYLE:
                color, soft, text = VERDICT_STYLE[v]
                cell.value = text
                cell.fill = _fill(soft)
                cell.font = _font(11, True, color)
                cell.alignment = Alignment(horizontal="center", vertical="center")
    end = top + len(rows)
    ws.freeze_panes = ws.cell(top + 1, 1)
    if rows:
        ws.auto_filter.ref = f"B{top}:{last}{end}"

    # ---- footer
    f = end + 2
    ws.cell(f, 2, "Prototype — not for clinical use. The computer's answer is shown only after a person "
                  "has read the sample.").font = _font(9, False, MUTED, italic=True)

    # ---- printing: landscape, one page wide, header repeated
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = f"{top}:{top}"
    ws.page_margins = PageMargins(left=0.4, right=0.4, top=0.5, bottom=0.5)
    ws.oddFooter.center.text = "Second Look · page &P of &N"

    wb.properties.title = "Second Look report"
    wb.properties.creator = "Second Look"
    wb.save(path)
