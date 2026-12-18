"""Export report/capstone_paper.md to a print-ready Chinese university Word (.docx) thesis/report.

Strictly adheres to standard undergraduate capstone report formatting specifications:
  - Preserves uploaded cover page template (if --template is provided) with blank personal fields.
  - Multi-section pagination:
      * Section 0 (Cover): no page number.
      * Section 1 (Chinese & English Abstracts): uppercase Roman numerals (I, II, III), TNR 9pt centered.
      * Section 2 (Table of Contents): lowercase Roman numerals (i, ii, iii), TNR 9pt centered, live Word TOC field.
      * Section 3 (Body, References, Appendices): Arabic numerals starting at 1, TNR 9pt centered.
  - Typography:
      * Heading 1 (第一章 .. 第九章 / 参考文献 / 附  录): SimHei 15pt (小三), centered, 1-line space before/after, page break before each chapter.
      * Heading 2 (1.1 ..): SimHei 14pt (四号), left-aligned, space between number and title.
      * Heading 3 (1.1.1 ..): SimHei 12pt (小四), left-aligned, space between number and title.
      * Body: SimSun 12pt (小四) + Times New Roman 12pt for all ASCII letters/digits/units, exact 25pt line spacing, 2-char first-line indent.
      * Figures: centered PNG, caption below (图 N  Title, SimSun/TNR 10.5pt centered), source/note on next line centered.
      * Tables: caption above (表 N  Title, SimSun/TNR 10.5pt centered), three-line academic border (三线表), single-spaced cells, source/note below left-aligned.
      * Native Microsoft Word OMML equations converted from LaTeX via latex2mathml + Office MML2OMML.XSL.
"""

from __future__ import annotations

import argparse
import copy
import os
import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
import latex2mathml.converter

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = ROOT / "report/capstone_paper.md"
DEFAULT_OUT = ROOT / "report/人工智能结课报告_提交版.docx"

CN_CHAPTER_NUMS = {
    "1": "第一章",
    "2": "第二章",
    "3": "第三章",
    "4": "第四章",
    "5": "第五章",
    "6": "第六章",
    "7": "第七章",
    "8": "第八章",
    "9": "第九章",
}

# Concise authoritative source lines for tables that do not carry a custom footnote in Markdown
DEFAULT_TABLE_SOURCES: dict[str, str] = {
    "表 1": "资料来源：本文根据本科《人工智能》课程教学大纲与项目系统架构整理。",
    "表 3": "资料来源：项目实验配置文件与训练评测脚本（src/tts_edge/ 与 scripts/）参数汇总。",
    "表 5": "资料来源：全量 MATH-500 零样本校准审计日志 results/full_math500/statistical_audit_full500.json。",
    "表 6": "资料来源：控制变量 GRPO 消融实测日志 results/step7_grpo/eval/ 与 checkpoints/grpo_qwen35_2b_*。",
    "表 8": "资料来源：全量 MATH-500 阈值帕累托扫描结果 results/full_math500/statistical_audit_full500.json。",
    "表 9": "资料来源：AMC23 分布外竞赛实测日志 results/search_amc23_prm/ 与 results/step7_grpo/eval/。",
    "表 11": "资料来源：本文结课设计提交材料与开源工程目录核对整理。",
}

FIGURE_SHORT_TITLES: dict[str, tuple[str, str]] = {
    "图 1": (
        "图 1  Qwen3.5-2B 与 9B 在 MATH-500 Pilot-50 上的「过度思考坍缩」实证诊断",
        "资料来源：项目先导诊断实测日志 results/pilot/；(a) 随难度 L1–L5 准确率对比，(b) 未闭合 </think> 率、病态循环率与最终准确率三维诊断。",
    ),
    "图 2": (
        "图 2  MATH-500 Pilot-50 全范式帕累托前沿与微步/宏步「视界饥饿」消融",
        "资料来源：项目搜索评测归档 results/search_pilot_heuristic/、results/search_pilot_prm/ 与 results/step7_grpo/；(a) 全范式准确率–Token 帕累托前沿及 ~2,925 Token 等预算对比，(b) 24t 微步与 120t 宏步粒度消融。",
    ),
    "图 3": (
        "图 3  0.8B LoRA PRM 训练收敛曲线与全量 MATH-500 零样本校准鸿沟",
        "资料来源：PRM 训练日志 checkpoints/prm_qwen35_0.8b/train_history.json 及全量审计 results/full_math500/statistical_audit_full500.json；(a) 留出验证集 AUROC/Acc/ECE 收敛，(b) 全量 500 题校准对比（ECE 降低 8.25×）。",
    ),
    "图 4": (
        "图 4  控制变量 GRPO 强化学习训练动态与 2K/4K 跨预算消融对比",
        "资料来源：控制变量 GRPO 训练日志 checkpoints/grpo_qwen35_2b_* 与评测汇总 results/step7_grpo/eval/；(a) 96 步（12 轮）自疑次数演变，(b) Pilot-50 2K/4K 准确率与循环率对比。",
    ),
    "图 5": (
        "图 5  全量 MATH-500 (N=500) 5:0 反超 9B、AMC23 OOD 迁移与 8 GiB 显存壁垒",
        "资料来源：全量主实验日志 results/full_math500/、results/search_amc23_prm/ 与 results/edge_4060/rtx4060_benchmark.json；(a) L1–L5 准确率及单调递增 System-2 升级率，(b) AMC23 竞赛泛化与 8 GiB 显存对比。",
    ),
    "图 6": (
        "图 6  真实 MATH-500 Level 5 数论难题 #769 的 Hybrid Macro-A* 搜索树解剖",
        "资料来源：全量实测搜索轨迹 app/showcase_trees.json（test/number_theory/769.json）；(a) 19 节点 A* 搜索树与 8 节点剪枝边界，(b) 双系统路由遥测与 6 宏步挽救摘要。",
    ),
}

# Extra section 1.4 dynamically integrating headline tech stack, platform & deliverables into Ch.1
CH1_EXTRA_SECTION_14 = (
    "1.4 核心技术栈、实验平台与论文组织结构",
    [
        "围绕上述研究目标与核心贡献，本文构建了面向边缘端部署的软硬件协同技术体系。在模型与算法技术栈方面，本文以原生 BF16 精度的 Qwen3.5-2B 作为边缘策略模型，以经 Math-Shepherd 蒙特卡洛软标签微调的 Qwen3.5-0.8B LoRA 过程奖励模型（9.34M 可训练参数）作为轻量校准验证器，并与 4.5× 参数量的同族大模型参照 Qwen3.5-9B 展开全维度横向对决；在软件工程栈方面，基于 PyTorch、Transformers、PEFT、TRL、math-verify 与 SymPy 自主构建了多树锁步 GPU 批处理经典搜索引擎与预算感知强化学习训练管线。",
        "在实验硬件平台方面，本文采用「云端大规模训练评测 + 消费级端侧真实部署」双平台协同方案：大规模 PRM 蒙特卡洛标注、控制变量 GRPO 消融训练与全量 500 题 MATH-500 基准测试在 Google Colab NVIDIA A100-SXM4-40GB 与 L4-24GB 上完成；消费级边缘端显存共驻、单步 PRM 延迟与实时 Hybrid Macro-A* 推理剖析则在本地笔记本 NVIDIA GeForce RTX 4060 Laptop GPU（8.00 GiB VRAM，Windows 11，CUDA 12.8）上离线实测验证。除本结课学术报告外，本项目同步配套提交完整可复现源码与离线单元测试、全量脱敏 GPU 训练与评测日志、零后端交互式搜索树可视化系统及 3 分钟高密度研究演示视频，完整提交材料核对清单与一键复现指引详见附录 A。",
        "全文后续章节安排如下：第二章梳理经典启发式图搜索、测试时计算扩展、过程奖励模型与 GRPO 的研究脉络，并建立本文各模块与本科《人工智能》课程大纲的系统理论映射；第三章完成预算受限数学推理的形式化建模并汇报 Pilot-50 先导诊断实验；第四章详述宏观步长锁步批处理经典搜索引擎、低显存 0.8B LoRA PRM、混合过程验证器、预算与循环感知 GRPO 及双系统自适应路由的方法设计；第五章给出数据集防泄露协议、实验平台配置与核心超参数；第六章呈现从 Pilot-50 到全量 500 题 MATH-500、AMC23 OOD 迁移及 RTX 4060 端侧实测的系统实验与统计显著性分析；第七章结合真实 Level 5 案例与交互式可视化工具解剖搜索树微观行为；第八章与第九章分别总结研究局限性、工程教训与全文核心结论。",
    ],
)

DELIVERABLES_TABLE = (
    "表 11  《人工智能》结课设计完整提交材料核对清单",
    ["材料类别", "核心文件 / 目录路径", "主要内容与验证说明"],
    [
        ["学术研究报告", "`report/`（Word 提交版、PDF 与 Markdown 留档）", "完整学术架构，含 10 组核心公式、11 张三线表与 6 张 300-DPI 实证配图"],
        ["核心源码与单测", "`src/tts_edge/` 与 `scripts/test_*.py`", "模块化搜索/验证/PRM/GRPO 源码；通过 9/9 搜索引擎与 6/6 符号验证离线单测"],
        ["真实实验日志", "`results/` 与 `checkpoints/**/*.json*`", "全量脱敏 JSON/JSONL 实测轨迹、McNemar 审计与 RTX 4060 8 GiB 遥测日志"],
        ["交互式可视化", "`app/tree_visualizer.html`", "零后端单文件 HTML，内嵌 4 棵全量 500 题 L5 击败 9B 的真实搜索树动态回放"],
        ["演示视频配套", "`docs/DEMO_VIDEO_SCRIPT.md` 与 3 分钟演示视频", "高密度科研演示分镜与逐字稿，直观展示双系统路由与消费级 8 GiB 端侧实测"],
    ],
)


def _find_mml2omml_xsl() -> Path | None:
    env_roots = [
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ]
    subpaths = [
        r"Microsoft Office\Root\Office16\MML2OMML.XSL",
        r"Microsoft Office\Office16\MML2OMML.XSL",
        r"Microsoft Office\Office15\MML2OMML.XSL",
    ]
    for root in env_roots:
        if not root:
            continue
        for sub in subpaths:
            cand = Path(root) / sub
            if cand.exists():
                return cand
    return None


class OmmlConverter:
    """Converts LaTeX math strings into native Microsoft Word OMML (<m:oMath>) elements."""

    def __init__(self) -> None:
        xsl_path = _find_mml2omml_xsl()
        self.xslt = etree.XSLT(etree.parse(str(xsl_path))) if xsl_path else None
        self.converted = 0
        self.fallbacks = 0

    @staticmethod
    def _clean_latex(tex: str) -> str:
        tex = tex.strip()
        tex = re.sub(r"\\tag\{[^}]*\}", "", tex)
        tex = tex.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "")
        tex = re.sub(r"(?<!\\)&", " ", tex)
        tex = tex.replace(r"\mathbb{I}", r"\mathbf{I}")
        # Ensure upright math operators (avoid italic min/max or raw \argmax in MML2OMML)
        tex = tex.replace(r"\arg\max", r"\mathrm{arg\,max}")
        tex = tex.replace(r"\argmax", r"\mathrm{arg\,max}")
        tex = re.sub(r"\\min\b", r"\\mathrm{min}", tex)
        tex = re.sub(r"\\max\b", r"\\mathrm{max}", tex)
        # Convert \text{...} and \operatorname{...} to \mathrm{...} cleanly for MathML
        tex = re.sub(r"\\(?:text|operatorname)\{([^{}]+)\}", r"\\mathrm{\1}", tex)
        tex = tex.replace(r"\quad", r"\;")
        tex = re.sub(r"\\pmod\{([^}]+)\}", lambda m: r"\;(\mathrm{mod}\;" + m.group(1) + ")", tex)
        return tex.strip()

    def to_omml(self, tex: str, size_pt: float | None = None) -> Any | None:
        if self.xslt is None:
            self.fallbacks += 1
            return None
        cleaned = self._clean_latex(tex)
        if not cleaned:
            return None
        try:
            mml = latex2mathml.converter.convert(cleaned)
            mml_tree = etree.fromstring(mml.encode("utf-8"))
            omml_tree = self.xslt(mml_tree)
            root = omml_tree.getroot()
            if root is None:
                self.fallbacks += 1
                return None
            # Harmonize font size inside compact tables / footnotes if requested
            if size_pt is not None and size_pt < 11.5:
                half_pt = str(int(round(size_pt * 2)))
                m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
                w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                for mr in root.iter(f"{{{m_ns}}}r"):
                    wrpr = mr.find(f"{{{w_ns}}}rPr")
                    if wrpr is None:
                        wrpr = etree.Element(f"{{{w_ns}}}rPr")
                        mr.insert(0, wrpr)
                    for tag in ("sz", "szCs"):
                        el = wrpr.find(f"{{{w_ns}}}{tag}")
                        if el is None:
                            el = etree.SubElement(wrpr, f"{{{w_ns}}}{tag}")
                        el.set(f"{{{w_ns}}}val", half_pt)
            # Convert lxml element into python-docx OxmlElement via XML serialization
            xml_str = etree.tostring(root, encoding="unicode")
            self.converted += 1
            return parse_xml(xml_str)
        except Exception:
            self.fallbacks += 1
            return None


def set_run_fonts(
    run: Any,
    *,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    bold: bool | None = None,
    italic: bool | None = None,
    color_rgb: tuple[int, int, int] | None = (0, 0, 0),
) -> None:
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)

    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:cs"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)


def set_para_spacing(
    p: Any,
    *,
    line_pt: float | None = 25.0,
    single: bool = False,
    before_pt: float = 0.0,
    after_pt: float = 0.0,
    first_indent_pt: float | None = None,
    left_indent_pt: float | None = None,
    align: Any = None,
    keep_with_next: bool = False,
    page_break_before: bool = False,
) -> None:
    pf = p.paragraph_format
    pf.space_before = Pt(before_pt)
    pf.space_after = Pt(after_pt)
    if single:
        pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        pf.line_spacing = 1.0
    elif line_pt is not None:
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(line_pt)
    if first_indent_pt is not None:
        pf.first_line_indent = Pt(first_indent_pt)
    if left_indent_pt is not None:
        pf.left_indent = Pt(left_indent_pt)
    if align is not None:
        p.alignment = align
    if keep_with_next:
        pf.keep_with_next = True
    if page_break_before:
        pf.page_break_before = True


def _strip_md_links(text: str) -> str:
    """Turn [label](relative/or/url) into clean label text for print."""
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)


def _clean_md_escapes(text: str) -> str:
    return text.replace("\x00STAR\x00", "*").replace("\x00UND\x00", "_").replace(r"\*", "*").replace(r"\_", "_")


# Inline token regex: code & math first, then bold, then italic (never matching escaped sentinels!)
INLINE_TOKEN_RE = re.compile(
    r"(?P<code>`[^`\n]+`)"
    r"|(?P<math>(?<!\\)\$(?!\s)[^$\n]+?(?<!\s)(?<!\\)\$)"
    r"|(?P<bold>\*\*(?:[^*\n]|\*(?!\*))+?\*\*)"
    r"|(?P<italic>(?<!\*)\*(?!\*)[^*\n]+?(?<!\*)\*(?!\*))"
)


def append_rich_text(
    p: Any,
    text: str,
    omml: OmmlConverter,
    *,
    cn_font: str = "宋体",
    en_font: str = "Times New Roman",
    size_pt: float = 12.0,
    base_bold: bool = False,
    base_italic: bool = False,
    color_rgb: tuple[int, int, int] = (0, 0, 0),
    _protected: bool = False,
) -> None:
    """Parse Markdown inline formatting (bold, italic, inline code, links, $math$) into Word runs & OMML."""
    if not _protected:
        text = _strip_md_links(text)
        # Protect escaped \* and \_ OUTSIDE code/math spans so A\* never triggers italic/bold pairing!
        parts = re.split(r"(`[^`\n]+`|(?<!\\)\$(?!\s)[^$\n]+?(?<!\s)(?<!\\)\$)", text)
        for idx in range(0, len(parts), 2):
            parts[idx] = parts[idx].replace(r"\*", "\x00STAR\x00").replace(r"\_", "\x00UND\x00")
        text = "".join(parts)

    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            plain = _clean_md_escapes(text[pos : m.start()])
            if plain:
                r = p.add_run(plain)
                set_run_fonts(
                    r,
                    cn_font=cn_font,
                    en_font=en_font,
                    size_pt=size_pt,
                    bold=base_bold,
                    italic=base_italic,
                    color_rgb=color_rgb,
                )
        kind = m.lastgroup
        token = m.group(0)
        if kind == "math":
            inner = token[1:-1]
            elem = omml.to_omml(inner, size_pt=size_pt)
            if elem is not None:
                p._p.append(elem)
            else:
                r = p.add_run(inner)
                set_run_fonts(
                    r, cn_font=cn_font, en_font=en_font, size_pt=size_pt, bold=base_bold, italic=True, color_rgb=color_rgb
                )
        elif kind == "code":
            inner = token[1:-1]
            r = p.add_run(inner)
            set_run_fonts(
                r,
                cn_font=cn_font,
                en_font=en_font,
                size_pt=size_pt,
                bold=base_bold,
                italic=base_italic,
                color_rgb=color_rgb,
            )
        elif kind == "bold":
            inner = token[2:-2]
            append_rich_text(
                p,
                inner,
                omml,
                cn_font=cn_font,
                en_font=en_font,
                size_pt=size_pt,
                base_bold=True,
                base_italic=base_italic,
                color_rgb=color_rgb,
                _protected=True,
            )
        elif kind == "italic":
            inner = token[1:-1]
            append_rich_text(
                p,
                inner,
                omml,
                cn_font=cn_font,
                en_font=en_font,
                size_pt=size_pt,
                base_bold=base_bold,
                base_italic=True,
                color_rgb=color_rgb,
                _protected=True,
            )
        pos = m.end()

    if pos < len(text):
        tail = _clean_md_escapes(text[pos:])
        if tail:
            r = p.add_run(tail)
            set_run_fonts(
                r,
                cn_font=cn_font,
                en_font=en_font,
                size_pt=size_pt,
                bold=base_bold,
                italic=base_italic,
                color_rgb=color_rgb,
            )


def _configure_section_margins(section: Any) -> None:
    """Match the school template's A4 body page geometry (210x297mm, T/B=21mm, L=20mm+5mm gutter, R=25mm)."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.1)
    section.bottom_margin = Cm(2.1)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.5)
    section.gutter = Cm(0.5)
    section.header_distance = Cm(1.6)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = False


def _clear_header_footer(hf: Any, doc: Any | None = None) -> None:
    hf.is_linked_to_previous = False
    for p in list(hf.paragraphs):
        p._element.getparent().remove(p._element)
    p = hf.add_paragraph()
    if doc is not None:
        p.style = doc.styles["Normal"]
    # Explicitly suppress any bottom rule so no stray header line ever appears!
    pPr = p._p.get_or_add_pPr()
    pPr.append(
        parse_xml(
            f"<w:pBdr {nsdecls('w')}>"
            '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
            "</w:pBdr>"
        )
    )


def _set_section_page_number(section: Any, fmt: str | None, start: int | None = None, doc: Any | None = None) -> None:
    """Configure footer page number (TNR 9pt centered) and <w:pgNumType>."""
    # Remove any inherited template headerReference completely so Cover & Body have zero header border!
    sectPr = section._sectPr
    for href in list(sectPr.findall(qn("w:headerReference"))):
        sectPr.remove(href)
    _clear_header_footer(section.footer, doc=doc)

    for old in sectPr.findall(qn("w:pgNumType")):
        sectPr.remove(old)

    if fmt is None:
        return

    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))
    sectPr.append(pgNumType)

    p = section.footer.paragraphs[0]
    set_para_spacing(p, single=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    r_begin = p.add_run()
    set_run_fonts(r_begin, cn_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r_begin._r.append(fld1)

    r_instr = p.add_run()
    set_run_fonts(r_instr, cn_font="宋体", en_font="Times New Roman", size_pt=9.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    r_instr._r.append(instr)

    r_sep = p.add_run()
    set_run_fonts(r_sep, cn_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    r_sep._r.append(fld2)

    r_val = p.add_run("1")
    set_run_fonts(r_val, cn_font="宋体", en_font="Times New Roman", size_pt=9.0)

    r_end = p.add_run()
    set_run_fonts(r_end, cn_font="宋体", en_font="Times New Roman", size_pt=9.0)
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r_end._r.append(fld3)


def _enable_update_fields_on_open(doc: Any) -> None:
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        settings.append(upd)


def _configure_heading_styles(doc: Any) -> None:
    """Configure Word built-in Heading 1/2/3 & Normal styles strictly matching template specs."""
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12.0)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    rPr = normal._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman")
    rFonts.set(qn("w:hAnsi"), "Times New Roman")
    rFonts.set(qn("w:cs"), "Times New Roman")
    rFonts.set(qn("w:eastAsia"), "宋体")

    specs = [
        ("Heading 1", 15.0, WD_ALIGN_PARAGRAPH.CENTER, 0),
        ("Heading 2", 14.0, WD_ALIGN_PARAGRAPH.LEFT, 1),
        ("Heading 3", 12.0, WD_ALIGN_PARAGRAPH.LEFT, 2),
    ]
    existing_names = {s.name for s in doc.styles}
    for name, sz, align, outline_lvl in specs:
        if name in existing_names:
            st = doc.styles[name]
        else:
            st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = doc.styles["Normal"]
        st.font.name = "黑体"
        st.font.size = Pt(sz)
        st.font.bold = False
        st.font.color.rgb = RGBColor(0, 0, 0)
        srPr = st._element.get_or_add_rPr()
        srFonts = srPr.find(qn("w:rFonts"))
        if srFonts is None:
            srFonts = OxmlElement("w:rFonts")
            srPr.insert(0, srFonts)
        srFonts.set(qn("w:ascii"), "Times New Roman" if name != "Heading 1" else "黑体")
        srFonts.set(qn("w:hAnsi"), "Times New Roman" if name != "Heading 1" else "黑体")
        srFonts.set(qn("w:cs"), "Times New Roman")
        srFonts.set(qn("w:eastAsia"), "黑体")
        # Keep Black color & remove theme color overrides
        for col in srPr.findall(qn("w:color")):
            srPr.remove(col)
        col = OxmlElement("w:color")
        col.set(qn("w:val"), "000000")
        srPr.append(col)
        # Ensure outlineLvl is set for Word auto-TOC
        spPr = st._element.get_or_add_pPr()
        for ol in spPr.findall(qn("w:outlineLvl")):
            spPr.remove(ol)
        ol = OxmlElement("w:outlineLvl")
        ol.set(qn("w:val"), str(outline_lvl))
        spPr.append(ol)
        st.paragraph_format.alignment = align
        st.paragraph_format.first_line_indent = Pt(0)
        st.paragraph_format.keep_with_next = True

    # Also remove any bottom border from built-in Header style in template just in case
    for st in doc.styles:
        if st.name.lower() in ("header", "页眉") or st.style_id == "a6":
            pPr = st._element.get_or_add_pPr()
            for old_bdr in list(pPr.findall(qn("w:pBdr"))):
                pPr.remove(old_bdr)
            pPr.append(
                parse_xml(
                    f"<w:pBdr {nsdecls('w')}>"
                    '<w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                    '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
                    "</w:pBdr>"
                )
            )

    # Configure TOC 1/2/3 styles (case-insensitive) so the entire auto-generated TOC fits on 1 page (i)!
    existing_lower = {s.name.lower(): s for s in doc.styles}
    for toc_lvl, left_in, bold_toc in [("toc 1", 0.0, True), ("toc 2", 14.0, False), ("toc 3", 28.0, False)]:
        if toc_lvl in existing_lower:
            tst = existing_lower[toc_lvl]
        else:
            tst = doc.styles.add_style(toc_lvl, WD_STYLE_TYPE.PARAGRAPH)
            tst.base_style = doc.styles["Normal"]
        tst.font.name = "Times New Roman"
        tst.font.size = Pt(10.0)
        tst.font.bold = bold_toc
        tst.font.color.rgb = RGBColor(0, 0, 0)
        trPr = tst._element.get_or_add_rPr()
        trFonts = trPr.find(qn("w:rFonts"))
        if trFonts is None:
            trFonts = OxmlElement("w:rFonts")
            trPr.insert(0, trFonts)
        trFonts.set(qn("w:ascii"), "Times New Roman")
        trFonts.set(qn("w:hAnsi"), "Times New Roman")
        trFonts.set(qn("w:cs"), "Times New Roman")
        trFonts.set(qn("w:eastAsia"), "宋体")
        tst.paragraph_format.space_before = Pt(1.0 if toc_lvl == "toc 1" else 0.0)
        tst.paragraph_format.space_after = Pt(0.5)
        tst.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        tst.paragraph_format.line_spacing = Pt(15.0)
        tst.paragraph_format.left_indent = Pt(left_in)
        tst.paragraph_format.first_line_indent = Pt(0)


def _add_toc_field(doc: Any) -> None:
    """Insert a genuine dynamic Microsoft Word TOC field (levels 1-3)."""
    p = doc.add_paragraph()
    set_para_spacing(p, line_pt=22.0, align=WD_ALIGN_PARAGRAPH.LEFT)

    r1 = p.add_run()
    set_run_fonts(r1, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    r1._r.append(fld1)

    r2 = p.add_run()
    set_run_fonts(r2, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    r2._r.append(instr)

    r3 = p.add_run()
    set_run_fonts(r3, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    r3._r.append(fld2)

    r4 = p.add_run("（在 Microsoft Word 中右键此处选择“更新域”即可刷新目录与页码）")
    set_run_fonts(r4, cn_font="宋体", en_font="Times New Roman", size_pt=10.5, color_rgb=(100, 116, 139))

    r5 = p.add_run()
    set_run_fonts(r5, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    r5._r.append(fld3)


def _add_display_equation(doc: Any, raw_latex: str, omml: OmmlConverter) -> None:
    """Render display equation in a borderless 2-column table: centered OMML + right-aligned (N)."""
    tag_m = re.search(r"\\tag\{([^}]+)\}", raw_latex)
    eq_num = f"({tag_m.group(1)})" if tag_m else ""

    inner = re.sub(r"\\tag\{[^}]*\}", "", raw_latex).strip()
    inner = inner.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "").strip()
    eq_lines = [ln.strip() for ln in re.split(r"\\\\", inner) if ln.strip()]
    if not eq_lines:
        eq_lines = [inner]

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Strip all table borders cleanly
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Set widths: 14.3cm equation + 1.7cm equation number = 16.0cm
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width, c1.width = Cm(14.3), Cm(1.7)
    c0.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c1.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # Prevent row split across pages
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    for idx, ln in enumerate(eq_lines):
        p = c0.paragraphs[0] if idx == 0 else c0.add_paragraph()
        set_para_spacing(p, single=True, before_pt=3.0 if idx == 0 else 1.5, after_pt=3.0 if idx == len(eq_lines) - 1 else 1.5, align=WD_ALIGN_PARAGRAPH.CENTER)
        elem = omml.to_omml(ln)
        if elem is not None:
            p._p.append(elem)
        else:
            r = p.add_run(ln)
            set_run_fonts(r, cn_font="宋体", en_font="Times New Roman", size_pt=11.0, italic=True)

    p_num = c1.paragraphs[0]
    set_para_spacing(p_num, single=True, before_pt=3.0, after_pt=3.0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    if eq_num:
        r = p_num.add_run(eq_num)
        set_run_fonts(r, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell: Any, top: int = 55, bottom: int = 55, left: int = 80, right: int = 80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f"<w:tcMar {nsdecls('w')}>"
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        "</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_row_borders(row: Any, *, top: str | None = None, bottom: str | None = None) -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        for old in tcPr.findall(qn("w:tcBorders")):
            tcPr.remove(old)
        parts = ['<w:left w:val="none"/>', '<w:right w:val="none"/>']
        parts.append(f'<w:top {top}/>' if top else '<w:top w:val="none"/>')
        parts.append(f'<w:bottom {bottom}/>' if bottom else '<w:bottom w:val="none"/>')
        tcPr.append(parse_xml(f"<w:tcBorders {nsdecls('w')}>{''.join(parts)}</w:tcBorders>"))


def _add_three_line_table(
    doc: Any,
    headers: list[str],
    rows: list[list[str]],
    omml: OmmlConverter,
) -> None:
    """Create a classic Chinese/IEEE academic three-line table (三线表) with single-spaced cells."""
    ncols = len(headers)
    tbl = doc.add_table(rows=1 + len(rows), cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    # Full printable width = 16.0 cm = 9072 dxa
    total_dxa = 9072
    tblPr = tbl._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>')
    tblPr.append(tblW)
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="autofit"/>')
    tblPr.append(tblLayout)
    tblBorders = parse_xml(
        f"<w:tblBorders {nsdecls('w')}>"
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(tblBorders)

    # Smart font sizing: 9.5pt for dense <=5 col tables, 9.0pt for 6-8 cols, 8.0pt for 9-11 cols
    if ncols <= 4:
        cell_pt = 9.5
        pad_lr = 80
        pad_tb = 36
    elif ncols <= 6:
        cell_pt = 9.0
        pad_lr = 60
        pad_tb = 36
    elif ncols <= 8:
        cell_pt = 8.8
        pad_lr = 48
        pad_tb = 38
    else:
        cell_pt = 8.0
        pad_lr = 34
        pad_tb = 38

    # Compute intelligent column weights based on content lengths
    col_weights = []
    for ci in range(ncols):
        max_len = len(re.sub(r"[`*]", "", headers[ci]))
        for r in rows:
            if ci < len(r):
                max_len = max(max_len, min(38, len(re.sub(r"[`*]", "", r[ci]))))
        col_weights.append(max(4.0, float(max_len) ** 0.72))
    w_sum = sum(col_weights)
    col_dxas = [int(round(total_dxa * w / w_sum)) for w in col_weights]
    col_dxas[-1] += total_dxa - sum(col_dxas)

    # Header row
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))
    _set_row_borders(
        hdr_row,
        top='w:val="single" w:sz="12" w:space="0" w:color="000000"',
        bottom='w:val="single" w:sz="6" w:space="0" w:color="000000"',
    )
    for ci, htext in enumerate(headers):
        cell = hdr_row.cells[ci]
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{col_dxas[ci]}" w:type="dxa"/>'))
        _set_cell_shading(cell, "F5F7FA")
        _set_cell_margins(cell, top=pad_tb + 8, bottom=pad_tb + 8, left=pad_lr, right=pad_lr)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        set_para_spacing(
            p,
            single=True,
            before_pt=1.5,
            after_pt=1.5,
            align=WD_ALIGN_PARAGRAPH.LEFT if ci == 0 and ncols <= 5 else WD_ALIGN_PARAGRAPH.CENTER,
        )
        append_rich_text(p, htext.strip(), omml, cn_font="宋体", en_font="Times New Roman", size_pt=cell_pt, base_bold=True)

    # Data rows
    for ri, rdata in enumerate(rows):
        row = tbl.rows[ri + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        is_last = ri == len(rows) - 1
        _set_row_borders(
            row,
            top=None,
            bottom='w:val="single" w:sz="12" w:space="0" w:color="000000"' if is_last else None,
        )
        for ci in range(ncols):
            val = rdata[ci].strip() if ci < len(rdata) else ""
            cell = row.cells[ci]
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{col_dxas[ci]}" w:type="dxa"/>'))
            _set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            # Left-align text columns (first column, or last column when it's a prose notes column)
            is_text_col = (ci == 0) or (ci == ncols - 1 and ncols >= 5 and len(val) > 10) or (ncols <= 3)
            set_para_spacing(
                p,
                single=True,
                before_pt=1.2,
                after_pt=1.2,
                align=WD_ALIGN_PARAGRAPH.LEFT if is_text_col else WD_ALIGN_PARAGRAPH.CENTER,
            )
            append_rich_text(p, val, omml, cn_font="宋体", en_font="Times New Roman", size_pt=cell_pt)


def _add_algorithm_or_code_box(
    doc: Any,
    title: str | None,
    code_lines: list[str],
    omml: OmmlConverter,
) -> None:
    """Render an academic algorithm pseudocode box or Appendix code block cleanly without page splitting."""
    tbl = doc.add_table(rows=2 if title else 1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    total_dxa = 9072
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(
        parse_xml(
            f"<w:tblBorders {nsdecls('w')}>"
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="single" w:sz="6" w:space="0" w:color="475569"/>'
            '<w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )

    body_row_idx = 0
    if title:
        r0 = tbl.rows[0]
        r0._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        c0 = r0.cells[0]
        c0._tc.get_or_add_tcPr().append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
        _set_cell_shading(c0, "F1F5F9")
        _set_cell_margins(c0, top=60, bottom=60, left=120, right=120)
        p0 = c0.paragraphs[0]
        set_para_spacing(p0, single=True, before_pt=1.5, after_pt=1.5, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True)
        append_rich_text(p0, title, omml, cn_font="黑体", en_font="Times New Roman", size_pt=10.5, base_bold=True)
        body_row_idx = 1

    rb = tbl.rows[body_row_idx]
    if len(code_lines) <= 28:
        rb._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cb = rb.cells[0]
    cb._tc.get_or_add_tcPr().append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    _set_cell_shading(cb, "F8FAFC")
    _set_cell_margins(cb, top=70, bottom=70, left=120, right=120)

    for idx, ln in enumerate(code_lines):
        p = cb.paragraphs[0] if idx == 0 else cb.add_paragraph()
        set_para_spacing(p, single=True, before_pt=0.5, after_pt=0.5, align=WD_ALIGN_PARAGRAPH.LEFT)
        r = p.add_run(ln)
        set_run_fonts(r, cn_font="宋体", en_font="Consolas", size_pt=8.8)

    # Small spacer after box
    sp = doc.add_paragraph()
    set_para_spacing(sp, line_pt=8.0)


def _format_table_caption_text(raw: str) -> tuple[str, str]:
    """Normalize '**表 1：Title**' -> ('表 1', '表 1  Title')."""
    s = raw.strip()
    if s.startswith("**") and s.endswith("**"):
        s = s[2:-2].strip()
    m = re.match(r"^(表\s*\d+)\s*[：:]\s*(.+)$", s)
    if m:
        num = re.sub(r"\s+", " ", m.group(1).strip())
        return num, f"{num}  {m.group(2).strip()}"
    return "", s


def _parse_markdown_table(lines: list[str], start: int) -> tuple[list[str], list[list[str]], int]:
    """Parse GFM pipe table starting at lines[start]."""
    def _split_row(ln: str) -> list[str]:
        ln = ln.strip()
        if ln.startswith("|"):
            ln = ln[1:]
        if ln.endswith("|"):
            ln = ln[:-1]
        return [c.strip() for c in ln.split("|")]

    headers = _split_row(lines[start])
    i = start + 2  # skip separator row | :--- | ... |
    rows: list[list[str]] = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        rows.append(_split_row(lines[i]))
        i += 1
    return headers, rows, i


def _init_from_template(template_path: Path | None) -> Any:
    """Load uploaded school template preserving Cover Page (P00-P15 + Table 0) verbatim, removing sample pages."""
    if template_path is None or not template_path.exists():
        doc = Document()
        _configure_heading_styles(doc)
        _enable_update_fields_on_open(doc)
        return doc

    doc = Document(str(template_path))
    body = doc.element.body

    # 1. Update cover title P10: 《XXXX》结课报告 -> 《人工智能》结课报告
    for p in doc.paragraphs[:16]:
        if "XXXX" in p.text:
            for r in p.runs:
                if "XXXX" in r.text:
                    r.text = r.text.replace("XXXX", "人工智能")

    # 2. Fill Cover Table 0 Row 0 ("题 目") with our full report title; leave personal fields blank!
    if doc.tables:
        cover_tbl = doc.tables[0]
        title_cell = cover_tbl.rows[0].cells[2]
        p = title_cell.paragraphs[0]
        p.text = ""
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run("显式经典搜索与隐式长思维链的对比研究：\n面向边缘大语言模型的预算感知自适应测试时扩展")
        set_run_fonts(r, cn_font="宋体", en_font="Times New Roman", size_pt=11.5, bold=True)

    # 3. Trim everything in body AFTER the cover section break (keep cover paragraphs + Table 0 + cover sectPr)
    children = list(body)
    cover_tbl_elem = doc.tables[0]._tbl if doc.tables else None
    cut_idx = None
    for idx, child in enumerate(children):
        if cover_tbl_elem is not None and child is cover_tbl_elem:
            # Find the paragraph right after cover_tbl_elem that holds the Section 0 sectPr
            for j in range(idx + 1, len(children)):
                pPr = children[j].find(qn("w:pPr"))
                if pPr is not None and pPr.find(qn("w:sectPr")) is not None:
                    cut_idx = j
                    break
            break

    if cut_idx is not None:
        # Remove all elements after cut_idx EXCEPT the final body <w:sectPr>
        for elem in children[cut_idx + 1 :]:
            if elem.tag != qn("w:sectPr"):
                body.remove(elem)
        # Also remove the cover paragraph's embedded sectPr so we control section breaks cleanly via add_section()
        cover_sect_p = children[cut_idx]
        body.remove(cover_sect_p)

    # Configure Section 0 (Cover page): keep cover margins, no page numbers
    sec0 = doc.sections[0]
    sec0.page_width = Cm(21.0)
    sec0.page_height = Cm(29.7)
    sec0.top_margin = Cm(3.0)
    sec0.bottom_margin = Cm(3.6)
    sec0.left_margin = Cm(3.18)
    sec0.right_margin = Cm(3.18)
    sec0.gutter = Cm(0.0)
    _set_section_page_number(sec0, fmt=None)

    _configure_heading_styles(doc)
    _enable_update_fields_on_open(doc)
    return doc


def _add_h1(doc: Any, text: str, *, page_break: bool = True) -> Any:
    """一级标题：黑体小三号(15pt)居中，上下空一行，自占一行，分章换页。"""
    p = doc.add_paragraph(style="Heading 1")
    set_para_spacing(
        p,
        line_pt=25.0,
        before_pt=14.0,
        after_pt=14.0,
        first_indent_pt=0.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        keep_with_next=True,
        page_break_before=page_break,
    )
    r = p.add_run(text)
    set_run_fonts(r, cn_font="黑体", en_font="黑体", size_pt=15.0, bold=False)
    return p


def _add_h2(doc: Any, text: str, omml: OmmlConverter) -> Any:
    """二级标题：黑体四号(14pt)左顶格，数字与文字间空一格，自占一行。"""
    p = doc.add_paragraph(style="Heading 2")
    set_para_spacing(
        p,
        line_pt=25.0,
        before_pt=8.0,
        after_pt=4.0,
        first_indent_pt=0.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        keep_with_next=True,
    )
    append_rich_text(p, text, omml, cn_font="黑体", en_font="Times New Roman", size_pt=14.0, base_bold=False)
    return p


def _add_h3(doc: Any, text: str, omml: OmmlConverter) -> Any:
    """三级标题：黑体小四号(12pt)左顶格，数字与文字间空一格，自占一行。"""
    p = doc.add_paragraph(style="Heading 3")
    set_para_spacing(
        p,
        line_pt=25.0,
        before_pt=4.0,
        after_pt=2.0,
        first_indent_pt=0.0,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        keep_with_next=True,
    )
    append_rich_text(p, text, omml, cn_font="黑体", en_font="Times New Roman", size_pt=12.0, base_bold=False)
    return p


def _add_body_para(
    doc: Any,
    text: str,
    omml: OmmlConverter,
    *,
    indent_pt: float = 24.0,
    left_indent_pt: float = 0.0,
    align: Any = WD_ALIGN_PARAGRAPH.JUSTIFY,
    size_pt: float = 12.0,
    line_pt: float = 25.0,
) -> Any:
    p = doc.add_paragraph(style="Normal")
    set_para_spacing(
        p,
        line_pt=line_pt,
        first_indent_pt=indent_pt,
        left_indent_pt=left_indent_pt,
        align=align,
    )
    append_rich_text(p, text, omml, cn_font="宋体", en_font="Times New Roman", size_pt=size_pt)
    return p


def _extract_sections_from_md(md_text: str) -> tuple[list[str], str, list[str], str, list[str]]:
    """Split capstone_paper.md into Chinese Abstract, CN Keywords, English Abstract, EN Keywords, and Body lines."""
    lines = md_text.splitlines()
    cn_abs: list[str] = []
    cn_kw = ""
    en_abs: list[str] = []
    en_kw = ""
    body_start = 0

    mode = "preamble"
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s == "## 摘要":
            mode = "cn_abs"
            continue
        if s == "## Abstract":
            mode = "en_abs"
            continue
        if s.startswith("## 1."):
            body_start = idx
            break
        if s == "---" or not s:
            continue
        if mode == "cn_abs":
            if s.startswith("**关键词**"):
                cn_kw = re.sub(r"^\*\*关键词\*\*[：:]\s*", "", s).strip()
            else:
                cn_abs.append(s)
        elif mode == "en_abs":
            if s.startswith("**Keywords**"):
                en_kw = re.sub(r"^\*\*Keywords\*\*[：:]\s*", "", s).strip()
            else:
                en_abs.append(s)

    return cn_abs, cn_kw, en_abs, en_kw, lines[body_start:]


def build_word_report(md_path: Path, template_path: Path | None, out_path: Path) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    cn_abs, cn_kw, en_abs, en_kw, body_lines = _extract_sections_from_md(md_text)

    doc = _init_from_template(template_path)
    omml = OmmlConverter()

    # =========================================================================
    # SECTION 1: Chinese Abstract & English Abstract (Page numbers: I, II, III)
    # =========================================================================
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_margins(sec1)
    _set_section_page_number(sec1, fmt="upperRoman", start=1)

    p_cn_t = doc.add_paragraph(style="Normal")
    set_para_spacing(p_cn_t, line_pt=22.0, before_pt=0.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p_cn_t.add_run("摘  要")
    set_run_fonts(r, cn_font="黑体", en_font="黑体", size_pt=15.0, bold=False)

    for para_txt in cn_abs:
        _add_body_para(doc, para_txt, omml, indent_pt=24.0, size_pt=12.0, line_pt=24.0)

    p_ckw = doc.add_paragraph(style="Normal")
    set_para_spacing(p_ckw, line_pt=24.0, before_pt=6.0, after_pt=0.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_k = p_ckw.add_run("关键词：")
    set_run_fonts(r_k, cn_font="黑体", en_font="Times New Roman", size_pt=12.0, bold=False)
    append_rich_text(p_ckw, cn_kw, omml, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)

    # English Abstract on next page (still Section 1 -> Roman numeral II/III)
    p_en_t = doc.add_paragraph(style="Normal")
    set_para_spacing(
        p_en_t,
        line_pt=25.0,
        before_pt=12.0,
        after_pt=14.0,
        first_indent_pt=0.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        page_break_before=True,
    )
    r = p_en_t.add_run("Abstract")
    set_run_fonts(r, cn_font="Times New Roman", en_font="Times New Roman", size_pt=15.0, bold=True)

    for para_txt in en_abs:
        _add_body_para(doc, para_txt, omml, indent_pt=24.0, size_pt=12.0, line_pt=25.0)

    p_ekw = doc.add_paragraph(style="Normal")
    set_para_spacing(p_ekw, line_pt=25.0, before_pt=10.0, after_pt=0.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    r_ek = p_ekw.add_run("Key words: ")
    set_run_fonts(r_ek, cn_font="Times New Roman", en_font="Times New Roman", size_pt=12.0, bold=True)
    append_rich_text(p_ekw, en_kw, omml, cn_font="宋体", en_font="Times New Roman", size_pt=12.0)

    # =========================================================================
    # SECTION 2: Table of Contents (Page numbers: i, ii, iii)
    # =========================================================================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_margins(sec2)
    _set_section_page_number(sec2, fmt="lowerRoman", start=1)

    p_toc_t = doc.add_paragraph(style="Normal")
    set_para_spacing(p_toc_t, line_pt=20.0, before_pt=0.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    r = p_toc_t.add_run("目  录")
    set_run_fonts(r, cn_font="黑体", en_font="黑体", size_pt=15.0, bold=True)
    _add_toc_field(doc)

    # =========================================================================
    # SECTION 3: Main Body, References & Appendices (Page numbers: 1, 2, 3...)
    # =========================================================================
    sec3 = doc.add_section(WD_SECTION.NEW_PAGE)
    _configure_section_margins(sec3)
    _set_section_page_number(sec3, fmt="decimal", start=1)

    in_references = False
    in_appendix = False
    first_h1 = True
    pending_table_num = ""
    pending_algo_title: str | None = None
    inserted_ch1_14 = False
    inserted_app_deliverables = False

    i = 0
    n = len(body_lines)
    while i < n:
        raw = body_lines[i]
        s = raw.strip()

        if not s or s == "---":
            i += 1
            continue

        # 1. Level-1 Chapter headings (## ...)
        if s.startswith("## "):
            # Before starting Chapter 2, dynamically insert Section 1.4!
            if s.startswith("## 2.") and not inserted_ch1_14:
                _add_h2(doc, CH1_EXTRA_SECTION_14[0], omml)
                for ptxt in CH1_EXTRA_SECTION_14[1]:
                    _add_body_para(doc, ptxt, omml)
                inserted_ch1_14 = True

            heading_raw = s[3:].strip()
            in_references = heading_raw == "参考文献"
            in_appendix = heading_raw == "附录"
            m_ch = re.match(r"^(\d+)\.\s*(.+)$", heading_raw)
            if m_ch:
                ch_label = CN_CHAPTER_NUMS.get(m_ch.group(1), f"第{m_ch.group(1)}章")
                ch_title = f"{ch_label}  {m_ch.group(2).strip()}"
            elif heading_raw == "附录":
                ch_title = "附  录"
            else:
                ch_title = heading_raw
            _add_h1(doc, ch_title, page_break=not first_h1)
            first_h1 = False
            i += 1
            continue

        # 2. Level-2 Section headings (### ...)
        if s.startswith("### "):
            h2_raw = s[4:].strip()
            h2_raw = re.sub(r"^附录\s*([AB])[：:]\s*", r"附录 \1  ", h2_raw)
            if h2_raw.startswith("附录 A") and not inserted_app_deliverables:
                h2_raw = "附录 A  提交材料清单、工程目录结构与一键复现命令"
            _add_h2(doc, h2_raw, omml)
            if h2_raw.startswith("附录 A") and not inserted_app_deliverables:
                # Insert Deliverables Table (表 11) cleanly right at the start of Appendix A!
                cap_p = doc.add_paragraph(style="Normal")
                set_para_spacing(cap_p, single=True, before_pt=6.0, after_pt=3.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True)
                append_rich_text(cap_p, DELIVERABLES_TABLE[0], omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
                _add_three_line_table(doc, DELIVERABLES_TABLE[1], DELIVERABLES_TABLE[2], omml)
                src_p = doc.add_paragraph(style="Normal")
                set_para_spacing(src_p, single=True, before_pt=3.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.LEFT)
                append_rich_text(src_p, DEFAULT_TABLE_SOURCES["表 11"], omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
                inserted_app_deliverables = True
            i += 1
            continue

        # 3. Level-3 Subsection headings (#### ...)
        if s.startswith("#### "):
            h3_raw = s[5:].strip()
            # Ensure unnumbered OOD subsection in 6.4 gets clean 6.4.1 numbering!
            if not re.match(r"^\d+\.\d+\.\d+\s+", h3_raw):
                if "AMC23" in h3_raw:
                    h3_raw = f"6.4.1 {h3_raw}"
            _add_h3(doc, h3_raw, omml)
            i += 1
            continue

        # 4. Display math block ($$ ... $$)
        if s.startswith("$$"):
            if s.endswith("$$") and len(s) > 4:
                math_raw = s[2:-2]
                i += 1
            else:
                buf = [s[2:]]
                i += 1
                while i < n and not body_lines[i].strip().endswith("$$"):
                    buf.append(body_lines[i])
                    i += 1
                if i < n:
                    end_ln = body_lines[i].strip()
                    buf.append(end_ln[:-2])
                    i += 1
                math_raw = "\n".join(buf)
            _add_display_equation(doc, math_raw, omml)
            continue

        # 5. Algorithm caption before fenced code block
        if s.startswith("**算法") and s.endswith("**"):
            pending_algo_title = s[2:-2].strip()
            pending_algo_title = re.sub(r"^(算法\s*\d+)[：:]\s*", r"\1  ", pending_algo_title)
            i += 1
            continue

        # 6. Fenced code block (``` ... ```)
        if s.startswith("```"):
            code_buf: list[str] = []
            i += 1
            while i < n and not body_lines[i].strip().startswith("```"):
                code_buf.append(body_lines[i])
                i += 1
            i += 1  # skip closing ```
            _add_algorithm_or_code_box(doc, pending_algo_title, code_buf, omml)
            pending_algo_title = None
            continue

        # 7. Table caption (**表 N：...**)
        if s.startswith("**表") and s.endswith("**"):
            tbl_num, cap_txt = _format_table_caption_text(s)
            pending_table_num = tbl_num
            cap_p = doc.add_paragraph(style="Normal")
            set_para_spacing(
                cap_p,
                single=True,
                before_pt=8.0,
                after_pt=3.5,
                first_indent_pt=0.0,
                align=WD_ALIGN_PARAGRAPH.CENTER,
                keep_with_next=True,
            )
            append_rich_text(cap_p, cap_txt, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
            i += 1
            continue

        # 8. GFM Pipe Table (| ... |)
        if s.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", body_lines[i + 1].strip()):
            headers, rows, next_i = _parse_markdown_table(body_lines, i)
            _add_three_line_table(doc, headers, rows, omml)
            i = next_i
            # Check if immediately followed by italic footnote (*注：...* or *\*...*)
            j = i
            while j < n and not body_lines[j].strip():
                j += 1
            has_md_note = False
            if j < n:
                nxt = body_lines[j].strip()
                if nxt.startswith("*") and nxt.endswith("*") and not nxt.startswith("**"):
                    note_txt = nxt[1:-1].strip()
                    # Keep escaped \* intact for append_rich_text! Strip leading \* if it's the footnote asterisk
                    note_txt = re.sub(r"^\\\*", "*", note_txt)
                    note_txt = re.sub(r"^\*注", "注", note_txt)
                    if not note_txt.startswith(("资料来源", "注", "*")):
                        note_txt = f"注：{note_txt}"
                    # Protect leading footnote '*' so it cannot pair with any inner '*' as italic
                    if note_txt.startswith("*"):
                        note_txt = r"\*" + note_txt[1:]
                    src_p = doc.add_paragraph(style="Normal")
                    set_para_spacing(src_p, single=True, before_pt=3.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.LEFT)
                    append_rich_text(src_p, note_txt, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
                    i = j + 1
                    has_md_note = True
            if not has_md_note:
                src_line = DEFAULT_TABLE_SOURCES.get(pending_table_num, "")
                if src_line:
                    src_p = doc.add_paragraph(style="Normal")
                    set_para_spacing(src_p, single=True, before_pt=3.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.LEFT)
                    append_rich_text(src_p, src_line, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
                else:
                    sp = doc.add_paragraph()
                    set_para_spacing(sp, line_pt=6.0)
            pending_table_num = ""
            continue

        # 9. Figure (![alt](path)) + following *caption* line
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            alt_txt, rel_src = m_img.group(1), m_img.group(2)
            img_path = (md_path.parent / rel_src).resolve()
            # Consume optional italic caption line right after image
            fig_note_raw = ""
            if i + 1 < n and body_lines[i + 1].strip().startswith("*") and body_lines[i + 1].strip().endswith("*"):
                fig_note_raw = body_lines[i + 1].strip()[1:-1].strip()
                i += 2
            else:
                i += 1

            if img_path.exists():
                p_img = doc.add_paragraph(style="Normal")
                set_para_spacing(p_img, single=True, before_pt=6.0, after_pt=4.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True)
                p_img.add_run().add_picture(str(img_path), width=Cm(15.2))

            m_fnum = re.match(r"^(图\s*\d+)", alt_txt.strip())
            fnum_key = re.sub(r"\s+", " ", m_fnum.group(1)) if m_fnum else ""
            if fnum_key in FIGURE_SHORT_TITLES:
                ftitle, fsource = FIGURE_SHORT_TITLES[fnum_key]
            else:
                ftitle = re.sub(r"^(图\s*\d+)[：:]\s*", r"\1  ", alt_txt.strip())
                fsource = f"资料来源：{fig_note_raw}" if fig_note_raw else ""

            p_ft = doc.add_paragraph(style="Normal")
            set_para_spacing(p_ft, single=True, before_pt=2.0, after_pt=2.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=bool(fsource))
            append_rich_text(p_ft, ftitle, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)

            if fsource:
                p_fs = doc.add_paragraph(style="Normal")
                set_para_spacing(p_fs, single=True, before_pt=1.0, after_pt=8.0, first_indent_pt=0.0, align=WD_ALIGN_PARAGRAPH.CENTER)
                append_rich_text(p_fs, fsource, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
            continue

        # 10. References entries ([1] ... [20])
        if in_references and re.match(r"^\[\d+\]\s+", s):
            p_ref = doc.add_paragraph(style="Normal")
            set_para_spacing(
                p_ref,
                line_pt=20.0,
                before_pt=0.0,
                after_pt=2.0,
                left_indent_pt=24.0,
                first_indent_pt=-24.0,
                align=WD_ALIGN_PARAGRAPH.JUSTIFY,
            )
            append_rich_text(p_ref, s, omml, cn_font="宋体", en_font="Times New Roman", size_pt=10.5)
            i += 1
            continue

        # 11. Unordered list items (- ...)
        if s.startswith("- "):
            item_txt = f"•  {s[2:].strip()}"
            _add_body_para(doc, item_txt, omml, left_indent_pt=24.0, indent_pt=-10.0)
            i += 1
            continue

        # 12. Ordered list items (1. ... / 2. ...)
        m_ol = re.match(r"^(\d+)\.\s+(.+)$", s)
        if m_ol:
            item_txt = f"（{m_ol.group(1)}）{m_ol.group(2).strip()}"
            _add_body_para(doc, item_txt, omml, indent_pt=24.0)
            i += 1
            continue

        # 13. Standard body paragraph
        _add_body_para(doc, s, omml, indent_pt=24.0)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Saved Word report: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"OMML equations converted: {omml.converted} (fallbacks: {omml.fallbacks})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export capstone_paper.md to school Word (.docx) format.")
    parser.add_argument("--md", type=Path, default=DEFAULT_MD, help="Input Markdown paper path.")
    parser.add_argument("--template", type=Path, default=None, help="Optional Word cover template (.docx).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output Word (.docx) path.")
    args = parser.parse_args()
    build_word_report(args.md, args.template, args.out)


if __name__ == "__main__":
    main()
