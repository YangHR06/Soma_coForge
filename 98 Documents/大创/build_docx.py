# -*- coding: utf-8 -*-
import re, os, sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml, OxmlElement

BASE = r"E:\Soma_coForge\98 Documents\大创"
MD = os.path.join(BASE, "立项书_正文.md")
DOCX = os.path.join(BASE, "立项书_正文.docx")

REFS = {
"nbs": "国家统计局. 2024年农民工监测调查报告[R/OL]. (2025-04-30). https://www.stats.gov.cn/sj/zxfb/202504/t20250430_1959523.html.",
"gongkong": "工控网. 柔性上料破解微型端子上料困局[EB/OL]. (2025-11-25). http://www.gongkong.com/article/202511/111756.html.",
"policy1": "工业和信息化部, 等. “机器人+”应用行动实施方案[Z]. 2023.",
"policy2": "工业和信息化部, 等. 机械工业数字化转型实施方案[Z]. 2025.",
"policy3": "国家数据局. 数字中国发展报告（2024）[R]. 2025.",
"mechmind": "MECH-MIND. Mech-Station InstaPick: robotic station for bin picking and precision loading[EB/OL]. (2026). https://www.mech-mind.com/.",
"pcn": "YUAN W, KHOT T, HELD D, et al. PCN: point completion network[C]//2018 International Conference on 3D Vision (3DV). 2018: 728-737.",
"pointr": "YU X, RAO Y, WANG Z, et al. PoinTr: diverse point cloud completion with geometry-aware transformers[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2021: 12498-12507.",
"pcsurvey": "TESEMA K W, HILL L, JONES M W, et al. Point cloud completion: a survey[J]. IEEE Transactions on Visualization and Computer Graphics, 2024, 30(10): 6880-6899.",
"shapeformer": "YAN X, LIN L, MITRA N J, et al. ShapeFormer: transformer-based shape completion via sparse representation[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2022: 6239-6249.",
"pvd": "ZHOU L, DU Y, WU J. 3D shape generation and completion through point-voxel diffusion[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2021: 5826-5835.",
"bajcsy": "BAJCSY R. Active perception[J]. Proceedings of the IEEE, 1988, 76(8): 966-1005.",
"e3": "DUMITRESCU A, KORPELA D, HEINONEN M, et al. E(3)-equivariant models cannot learn chirality: field-based molecular generation[C]//International Conference on Learning Representations (ICLR). 2025.",
"chi": "WANG W, WEISSBERG T, EL AMRANI N, et al. χ: symmetry understanding of 3D shapes via chirality disentanglement[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2025: 28292-28302.",
"anygrasp": "FANG H S, WANG C, FANG H, et al. AnyGrasp: robust and efficient grasp perception in spatial and temporal domains[J]. IEEE Transactions on Robotics, 2023, 39(5): 3929-3945.",
"contactgrasp": "SUNDERMEYER M, MOUSAVIAN A, TRIEBEL R, et al. Contact-GraspNet: efficient 6-DoF grasp generation in cluttered scenes[C]//IEEE International Conference on Robotics and Automation (ICRA). 2021: 13438-13444.",
"mason": "MASON M T. Progress in nonprehensile manipulation[J]. The International Journal of Robotics Research, 1999, 18(11): 1129-1141.",
"neuralactuator": "DOU Z, ONYEMELUKWE J U, ZHANG H, et al. NeuralActuator: neural actuation modeling for robot dynamics and external force perception[R]. arXiv:2607.11734, 2026.",
"gerkey": "GERKEY B P, MATARIĆ M J. A formal analysis and taxonomy of task allocation in multi-robot systems[J]. The International Journal of Robotics Research, 2004, 23(9): 939-954.",
"korsah": "KORSAH G A, STENTZ A, DIAS M B. A comprehensive taxonomy for multi-robot task allocation[J]. The International Journal of Robotics Research, 2013, 32(12): 1495-1512.",
"zhang2024": "张振国, 毛建旭, 谭浩然, 等. 重大装备制造多机器人任务分配与运动规划技术研究综述[J]. 自动化学报, 2024, 50(1): 21-41.",
"spivak": "SPIVAK D I. Category theory for the sciences[M]. Cambridge: MIT Press, 2014.",
"leinster": "LEINSTER T. Higher operads, higher categories[M]. Cambridge: Cambridge University Press, 2004.",
"stacking": "OLSEN M, ANDERSEN L N, GROSS A. An asymptotically optimal algorithm for online stacking[J]. Mathematical Methods of Operations Research, 2023, 97: 161-178.",
"soma": "CHEN H, WAN W, KOYAMA K, et al. Planning to build Soma blocks using a dual-arm robot[C]//IEEE International Conference on Development and Learning (ICDL). 2021.",
"dexnet": "MAHLER J, LIANG J, NIYAZ S, et al. Dex-Net 2.0: deep learning to plan robust grasps with synthetic point clouds and analytic grasp metrics[C]//Robotics: Science and Systems (RSS). 2017.",
"roth": "ROTH Z, MOORING B, RAVANI B. An overview of robot calibration[J]. IEEE Journal on Robotics and Automation, 1987, 3(5): 377-385.",
"worldmodels": "HA D, SCHMIDHUBER J. World models[J]. arXiv:1803.10122, 2018.",
"lecun": "LECUN Y. A path towards autonomous machine intelligence[Z]. 2022.",
}

# ---------- citation numbering ----------
raw = open(MD, encoding="utf-8-sig").read()
raw = raw.replace("[[refs]]", "@@REFS_PLACEHOLDER@@")

order = []
def _first(keys):
    for k in keys:
        if k not in REFS:
            raise KeyError("Undefined ref: " + k)
        if k not in order:
            order.append(k)

for m in re.finditer(r"(?:\[\[[A-Za-z0-9_]+\]\])+", raw):
    keys = re.findall(r"\[\[([A-Za-z0-9_]+)\]\]", m.group(0))
    _first(keys)

num = {k: i + 1 for i, k in enumerate(order)}

def cite_sub(m):
    keys = re.findall(r"\[\[([A-Za-z0-9_]+)\]\]", m.group(0))
    nums = sorted({num[k] for k in keys})
    return "[" + ",".join(str(n) for n in nums) + "]"

raw = re.sub(r"(?:\[\[[A-Za-z0-9_]+\]\])+", cite_sub, raw)
open(os.path.join(BASE, "立项书_正文_编号.md"), "w", encoding="utf-8").write(raw)

# ---------- docx helpers ----------
doc = Document()

# page setup
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.top_margin = Cm(2.54)
sec.bottom_margin = Cm(2.54)
sec.left_margin = Cm(3.0)
sec.right_margin = Cm(3.0)
sec.header_distance = Cm(1.5)
sec.footer_distance = Cm(1.5)
sec.different_first_page_header_footer = True

def set_run_font(run, name_cn="宋体", name_en="Times New Roman", size=12, bold=None, color=None):
    run.font.name = name_en
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), name_en)
    rFonts.set(qn("w:hAnsi"), name_en)
    rFonts.set(qn("w:eastAsia"), name_cn)
    if color:
        run.font.color.rgb = RGBColor(*color)

def add_para(text="", style=None, size=12, bold=False, align=None, indent=True,
             space_before=0, space_after=0, line=1.5, cn="宋体", en="Times New Roman",
             keep_next=False, color=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    if align is not None:
        p.alignment = align
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if keep_next:
        pf.keep_with_next = True
    # parse **bold** inline
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = p.add_run(part[2:-2])
            set_run_font(r, cn, en, size, True, color)
        else:
            r = p.add_run(part)
            set_run_font(r, cn, en, size, bold, color)
    return p

def shade_cell(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(r'<w:shd {} w:val="clear" w:color="auto" w:fill="{}"/>'.format(nsdecls("w"), hexcolor))
    tcPr.append(shd)

def add_table(headers, rows, widths=None, row_height=420):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.allow_autofit = False
    if widths:
        for i, w in enumerate(widths):
            table.columns[i].width = Cm(w)
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        p = hdr[i].paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(h)
        set_run_font(r, "黑体", "Times New Roman", 10.5, True)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade_cell(hdr[i], "DCE6F1")
        if widths:
            hdr[i].width = Cm(widths[i])
    # repeat header row on each page
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    row_h = OxmlElement("w:trHeight")
    row_h.set(qn("w:val"), str(row_height))
    row_h.set(qn("w:hRule"), "atLeast")
    trPr.append(row_h)
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    for row in rows:
        cells = table.add_row().cells
        trPr = table.rows[-1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        row_h = OxmlElement("w:trHeight")
        row_h.set(qn("w:val"), str(row_height))
        row_h.set(qn("w:hRule"), "atLeast")
        trPr.append(row_h)
        for i, val in enumerate(row):
            p = cells[i].paragraphs[0]
            for r in list(p.runs):
                r._r.getparent().remove(r._r)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(val)
            set_run_font(r, "宋体", "Times New Roman", 10.5, False)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if widths:
                cells[i].width = Cm(widths[i])
    # spacing after table
    add_para("", indent=False, space_after=6, line=1.0)
    return table

def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("— ")
    set_run_font(run, "宋体", "Times New Roman", 9)
    fldChar1 = OxmlElement("w:fldChar"); fldChar1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar"); fldChar2.set(qn("w:fldCharType"), "end")
    run2 = p.add_run()
    set_run_font(run2, "宋体", "Times New Roman", 9)
    run2._r.append(fldChar1)
    run2._r.append(instr)
    run2._r.append(fldChar2)
    run3 = p.add_run(" —")
    set_run_font(run3, "宋体", "Times New Roman", 9)

# header
header = sec.header
hp = header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
hr = hp.add_run("2027 年清华大学“大创”创新训练项目立项书")
set_run_font(hr, "楷体", "Times New Roman", 9, color=(0x66, 0x66, 0x66))
add_page_number_footer(sec)

# ---------- parse markdown ----------
lines = raw.splitlines()
i = 0
first_title_done = False
in_refs = False
ref_index = 0

while i < len(lines):
    line = lines[i].rstrip()
    s = line.strip()

    if s == "---" or s == "":
        i += 1
        continue

    if s.startswith("# "):
        if not first_title_done:
            add_para(s[2:].strip(), size=22, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                     indent=False, space_before=6, space_after=6, line=1.3, cn="黑体", keep_next=True)
            first_title_done = True
        i += 1
        continue

    if s.startswith("## "):
        title = s[3:].strip()
        if title.startswith("参考文献"):
            add_para(title, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                     space_before=18, space_after=10, line=1.3, cn="黑体", keep_next=True)
            in_refs = True
        else:
            add_para(title, size=16, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False,
                     space_before=16, space_after=8, line=1.3, cn="黑体", keep_next=True)
        i += 1
        continue

    if s.startswith("### "):
        add_para(s[4:].strip(), size=14, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False,
                 space_before=10, space_after=4, line=1.3, cn="黑体", keep_next=True)
        i += 1
        continue

    if in_refs and s == "@@REFS_PLACEHOLDER@@":
        for k in order:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.line_spacing = 1.25
            pf.space_before = Pt(0)
            pf.space_after = Pt(2)
            pf.left_indent = Pt(24)
            pf.first_line_indent = Pt(-24)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run("[{}] {}".format(num[k], REFS[k]))
            set_run_font(r, "宋体", "Times New Roman", 10.5)
        i += 1
        continue

    if s.startswith("|"):
        block = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            block.append(lines[i].strip())
            i += 1
        if len(block) >= 2:
            def cells(row):
                return [c.strip() for c in row.strip().strip("|").split("|")]
            headers = cells(block[0])
            rows = [cells(r) for r in block[2:]]
            # pad rows
            rows = [r + [""] * (len(headers) - len(r)) for r in rows]
            widths = None
            row_height = 420
            if headers and headers[0] == "类别":
                widths = [2.6, 7.4, 5.0]
            elif headers and headers[0] == "成员":
                widths = [2.2, 5.8, 7.0]
                row_height = 1000
            elif len(headers) == 4:
                widths = [1.4, 3.4, 5.4, 4.8]
                row_height = 1000
            add_table(headers, [r[:len(headers)] for r in rows], widths=widths, row_height=row_height)
        continue

    if s.startswith("- "):
        add_para("• " + s[2:].strip(), size=12, indent=False, space_after=0, line=1.5,
                 space_before=0)
        p = doc.paragraphs[-1]
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-12)
        i += 1
        continue

    # image
    m = re.match(r"!\[.*?\]\((.+?)\)", s)
    if m:
        img_path = m.group(1)
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(MD), img_path)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.first_line_indent = Pt(0)
        run = p.add_run()
        run.add_picture(img_path, width=Cm(15))
        i += 1
        continue

    # bold caption line
    if (s.startswith("**表 ") or s.startswith("**图 ")) and s.endswith("**"):
        add_para(s, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 space_before=8, space_after=2, line=1.2, cn="黑体", keep_next=True)
        i += 1
        continue

    # subtitle (bold line right after title)
    if s.startswith("**（") and s.endswith("）**"):
        add_para(s, size=14, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                 space_before=0, space_after=14, line=1.3, cn="楷体")
        i += 1
        continue

    add_para(s, size=12, indent=True, space_after=0, line=1.5)
    i += 1

doc.save(DOCX)
print("saved", DOCX)
print("refs used:", len(order))
print("order:", order)

