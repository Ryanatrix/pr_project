from pathlib import Path
from docx import Document
from docx.shared import Inches, Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "PR_Project_Report_Draft.docx"
FIG = ROOT / "results" / "figures"
MONTH = "November 2026"
BRANCH = "Artificial Intelligence Engineering"
INSTITUTE = "Amrita School of Engineering, Bengaluru"


def set_font(run, size=12, bold=None, italic=None, name="Times New Roman"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill="D9E2F3"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_table_borders(table, color="777777", size="6"):
    tbl = table._tbl
    pr = tbl.tblPr
    borders = pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_field(paragraph, instruction):
    r = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    r._r.extend([begin, instr, separate, text, end])


def set_page_layout(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(4)
    section.right_margin = Cm(3)
    section.top_margin = Cm(3.5)
    section.bottom_margin = Cm(3)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)


def configure_header_footer(section, left_text):
    section.header.is_linked_to_previous = False
    hp = section.header.paragraphs[0]
    hp.clear()
    hp.paragraph_format.space_after = Pt(0)
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(13.2), WD_TAB_ALIGNMENT.RIGHT)
    set_font(hp.add_run(left_text), 9, bold=True)
    set_font(hp.add_run("\t" + MONTH), 9)

    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    fp.clear()
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    fp.paragraph_format.tab_stops.add_tab_stop(Cm(13.2), WD_TAB_ALIGNMENT.RIGHT)
    set_font(fp.add_run(f"{BRANCH}, ASE Bengaluru\t"), 9)
    set_font(fp.add_run("Page "), 9)
    add_field(fp, "PAGE")


def add_body(doc, text, first_bold=None):
    p = doc.add_paragraph(style="Normal")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if first_bold and text.startswith(first_bold):
        set_font(p.add_run(first_bold), 12, bold=True)
        set_font(p.add_run(text[len(first_bold):]), 12)
    else:
        set_font(p.add_run(text), 12)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(8 if level == 1 else 5)
    set_font(p.add_run(text.upper() if level == 1 else text), 16 if level == 1 else 14, bold=True)
    return p


def add_table(doc, headers, rows, widths=None, font_size=10):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if widths:
        for col, width in zip(table.columns, widths):
            col.width = Inches(width)
    header = table.rows[0]
    set_repeat_table_header(header)
    for i, text in enumerate(headers):
        cell = header.cells[i]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_shading(cell, "D9E2F3")
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        set_font(p.add_run(str(text)), font_size, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if widths:
                cells[i].width = Inches(widths[i])
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            set_font(p.add_run(str(text)), font_size)
    set_table_borders(table)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    set_font(p.add_run(text), 10, italic=True)


def add_figure(doc, path, caption, width=5.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def start_new_page(doc):
    doc.add_page_break()


def page(doc, heading, paragraphs, table=None, image=None, caption=None, table_font=10):
    start_new_page(doc)
    add_heading(doc, heading, 2)
    for para in paragraphs:
        add_body(doc, para)
    if table:
        headers, rows = table
        add_table(doc, headers, rows, font_size=table_font)
    if image:
        add_figure(doc, image, caption or "")


def set_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        st = styles[name]
        st.font.name = "Times New Roman"
        st._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        st._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)


def add_cover(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(25)
    set_font(p.add_run("AMRITA VISHWA VIDYAPEETHAM"), 16, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("AMRITA SCHOOL OF ENGINEERING, BENGALURU"), 14, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("BENGALURU 560 035"), 12)
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    set_font(p.add_run("BAYESIAN MRF SEGMENTATION OF BRAIN TUMOURS"), 20, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("USING MARKOV CHAIN MONTE CARLO"), 20, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    set_font(p.add_run("A PROJECT REPORT"), 15, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    set_font(p.add_run("Submitted in partial fulfilment of the requirements for the degree of"), 12, italic=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("BACHELOR OF TECHNOLOGY"), 16, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(f"in {BRANCH}"), 14, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    set_font(p.add_run("Course 22AIE301 · Probabilistic Reasoning · Team 03"), 12, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("Course Instructor: Dr. Nagesh Subanna"), 12)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    set_font(p.add_run("Submitted by"), 12, italic=True)
    add_table(doc, ["Registration number", "Student name"], [
        ["BL.SC.U4AIE24043", "Rohan U"],
        ["BL.SC.U4AIE24049", "Sreehari Sathyajith"],
        ["BL.SC.U4AIE24051", "Swarna Sri Ashwika"],
    ], widths=[2.15, 3.35], font_size=11)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    set_font(p.add_run(INSTITUTE), 12, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("AMRITA VISHWA VIDYAPEETHAM"), 12, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(MONTH), 12)


def add_certificate(doc):
    add_heading(doc, "Bonafide Certificate", 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("AMRITA VISHWA VIDYAPEETHAM\nAMRITA SCHOOL OF ENGINEERING, BENGALURU 560 035"), 13, bold=True)
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("BONAFIDE CERTIFICATE"), 14, bold=True)
    add_body(doc, "This is to certify that the project report entitled “Bayesian MRF Segmentation of Brain Tumours Using Markov Chain Monte Carlo”, submitted by the students listed below in partial fulfilment of the requirements for the Bachelor of Technology in Artificial Intelligence Engineering, is a record of work carried out as a Probabilistic Reasoning course project under the supervision of the undersigned.")
    add_table(doc, ["Registration number", "Student name"], [
        ["BL.SC.U4AIE24043", "Rohan U"],
        ["BL.SC.U4AIE24049", "Sreehari Sathyajith"],
        ["BL.SC.U4AIE24051", "Swarna Sri Ashwika"],
    ], widths=[2.15, 3.35], font_size=11)
    add_body(doc, "Course: 22AIE301 Probabilistic Reasoning     Team: 03     Course instructor: Dr. Nagesh Subanna")
    add_body(doc, "Faculty guide / supervisor: __________________________________________")
    add_body(doc, "Designation and department: ________________________________________")
    add_body(doc, "External supervisor / organization, if applicable: ______________________")
    doc.add_paragraph("\n")
    add_table(doc, ["Supervisor", "External supervisor"], [
        ["Signature: ____________________", "Signature: ____________________"],
        ["Name: ________________________", "Name: ________________________"],
        ["Date: _________________________", "Date: _________________________"],
    ], widths=[2.75, 2.75], font_size=10)
    add_body(doc, "Chairperson signature and date: ____________________________________")
    add_body(doc, "This project report was evaluated on: _________________________________")
    add_body(doc, "Internal examiner: ____________________     External examiner: ____________________")


def add_prelim(doc):
    start_new_page(doc)
    add_heading(doc, "Declaration", 1)
    add_body(doc, "We declare that this report describes our work for the course 22AIE301 Probabilistic Reasoning. The implementation, experiments, and results are reported with their experimental settings and limitations. The cited papers and dataset documentation are acknowledged in the references. The report does not claim clinical validation or complete three-dimensional clinical segmentation.")
    add_body(doc, "The likelihood model uses Gaussian mixture components fitted from the training patients. The spatial prior and posterior inference are expressed as a hidden Markov random field and sampled using Gibbs MCMC. No neural network or deep-learning model is used. The distinction between a mathematical probabilistic model and the data-fitted mixture likelihood is stated explicitly in the methods and limitations.")
    add_body(doc, "We understand that this report is submitted for academic evaluation and that the final certificate and signatures are to be completed by the department.")
    add_body(doc, "\nRohan U  ____________________    Sreehari Sathyajith  ____________________")
    add_body(doc, "Swarna Sri Ashwika  ____________________    Date: ____________________")

    start_new_page(doc)
    add_heading(doc, "Acknowledgements", 1)
    add_body(doc, "We thank Dr. Nagesh Subanna for the Probabilistic Reasoning course and for framing the project around probabilistic inference and Monte Carlo methods. The project provided an opportunity to connect graphical-model assumptions, posterior computation, and empirical evaluation on a challenging multimodal imaging problem.")
    add_body(doc, "We acknowledge the BraTS 2013 benchmark organizers and the contributors who prepared the MRI volumes and expert annotations. We also acknowledge the authors of the methodological papers cited in this report, whose work informed the hidden-MRF formulation, posterior-sampling perspective, and evaluation context.")
    add_body(doc, "Finally, we thank our teammates for contributions to data handling, mathematical modelling, implementation, experiment design, and review of results. The report records the work completed by Team 03 and distinguishes validation findings from exploratory slice demonstrations.")
    add_body(doc, "\nTeam 03")

    start_new_page(doc)
    add_heading(doc, "Abstract", 1)
    add_body(doc, "This project studies probabilistic segmentation of glioma subregions in multimodal brain MRI using a hidden Markov random field (MRF) and Markov chain Monte Carlo (MCMC). The input consists of four co-registered modalities—FLAIR, T1, T1-contrast, and T2—from the BRATS 2013 high-grade glioma data. Each brain pixel receives one of five labels: healthy tissue, necrosis, edema, non-enhancing tumour, or enhancing tumour. These labels define nested whole-tumour, tumour-core, and enhancing regions.")
    add_body(doc, "The model combines a class-conditional Gaussian-mixture likelihood over normalized intensity and local-context features with a four-neighbour Potts spatial prior. A hierarchical Potts variant assigns separate smoothness weights to the nested regions. Posterior label marginals are approximated with checkerboard Gibbs sampling. Region masks are obtained by thresholding posterior region probabilities at 0.5, which preserves their nesting. Entropy, area traces, split R-hat, effective sample size, and Dice are used to study uncertainty, convergence, and segmentation quality.")
    add_body(doc, "Validation-based experiments showed that likelihood design had a larger effect than the spatial prior: robustly normalized context features and mixtures improved the four-patient validation mean from about 0.19 to 0.52 before spatial regularization. A hierarchical prior increased the earlier validation all-region mean to 0.68; an earlier test comparison on four patients showed a modest +0.021 all-region mean change, with substantial patient variability. In a later four-patient Bayesian-parameter comparison using M12/T2/context-7 features and hier(1,0,0), sampled Gaussian means and covariances improved mean whole-tumour Dice from 0.799 to 0.837, while core and enhancing means decreased from 0.631 to 0.586 and 0.677 to 0.653. Parameter-chain diagnostics were acceptable in that run, but region-area effective sample sizes were lower.")
    add_body(doc, "The results support probabilistic MRF inference as a useful modelling framework, but they do not establish a universally better segmenter. Small patient counts, highly variable subregion scores, slice selection, fixed class weights, and limited spatial sampling constrain the conclusions. No deep-learning model is used; the emission mixtures are nevertheless fitted from training examples.")

    start_new_page(doc)
    add_heading(doc, "Contents", 1)
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "Open in Word and update this field to refresh page numbers."
    fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
    r._r.extend([fld1, instr, fld2, t, fld3])
    add_body(doc, "The table of contents is a Word field. If page numbers appear stale in the rendered copy, update the field in Word before submission.")

    start_new_page(doc)
    add_heading(doc, "List of Figures, Tables, and Abbreviations", 1)
    add_heading(doc, "Figures", 2)
    for t in ["1.1 Project pipeline", "5.1 Gibbs error versus burn-in in the 1D toy experiment", "7.1 Validation likelihood ablation", "7.2 Hierarchical-prior test comparison", "8.1 HG/0015 qualitative segmentation and uncertainty", "8.2 HG/0025 failure case and uncertainty"]:
        add_body(doc, t)
    add_heading(doc, "Abbreviations", 2)
    add_table(doc, ["Abbreviation", "Meaning"], [
        ["BRATS", "Brain Tumor Segmentation benchmark"], ["DICE", "Sørensen–Dice overlap coefficient"],
        ["ESS", "Effective sample size"], ["FLAIR", "Fluid-attenuated inversion recovery"],
        ["GMM", "Gaussian mixture model"], ["HG / LG", "High-grade / low-grade glioma"],
        ["MCMC", "Markov chain Monte Carlo"], ["MRF", "Markov random field"],
        ["NIW", "Normal-inverse-Wishart"], ["R-hat", "Split potential scale reduction diagnostic"],
    ], widths=[1.3, 4.2], font_size=10)


def make_page(chapter, title, paragraphs, **options):
    return chapter, title, paragraphs, options


PAGES = [
    ("CHAPTER 1  INTRODUCTION", "1.1 Clinical and computational context", [
        "Glioma segmentation is a structured image-analysis problem: the objective is to infer a spatial map of tissue classes from several MRI contrasts, while the class boundaries are uncertain and the labels are anatomically related. Manual annotation is expensive, and segmentation outputs can affect volumetric summaries. A probabilistic formulation makes uncertainty visible instead of returning only a single hard mask.",
        "This project uses the BRATS 2013 challenge data as a research benchmark. The data provides four co-registered, skull-stripped MRI modalities and expert voxel labels. The task is to recover the whole tumour, the tumour core, and the enhancing part of the tumour. The three target regions are nested, so a method should produce masks that obey whole tumour containing core and core containing enhancing tumour.",
        "The project is framed around probabilistic reasoning rather than end-to-end neural prediction. A hidden MRF represents spatial dependence between labels; MCMC approximates posterior distributions over label maps. A Gaussian mixture model supplies class-conditional evidence from image features. This gives a model whose assumptions can be written down, whose sampler can be checked on small exact examples, and whose posterior uncertainty can be compared with segmentation errors."
    ]),
    ("CHAPTER 1  INTRODUCTION", "1.2 Problem statement", [
        "Let an observed MRI volume contain four modalities, and let each in-brain pixel have a latent class in {0,1,2,3,4}. The task is to estimate posterior probabilities for the latent classes and derive nested tumour-region masks. The main challenge is class imbalance: healthy tissue occupies most brain pixels, while necrosis and enhancing tumour can be small. In addition, some labels have overlapping signal distributions, especially non-enhancing tumour and edema.",
        "A purely independent pixel classifier ignores local spatial organization. A strong spatial prior can suppress speckle, but excessive smoothing can erase thin enhancing structures or miss low-contrast disease. The model must balance local image evidence with neighbourhood agreement. The project therefore compares no spatial prior, a single-parameter Potts prior, and a hierarchical prior with distinct smoothness weights for nested regions.",
        "The reported objectives are: derive a coherent posterior; implement Gibbs updates; verify the sampler against exact enumeration on small grids; tune likelihood and prior settings using training and validation patients; report Dice and uncertainty diagnostics; and evaluate a Bayesian extension that samples Gaussian means and covariances. The present report focuses on high-grade data and the fixed patient split described in Chapter 3."
    ]),
    ("CHAPTER 1  INTRODUCTION", "1.3 Objectives and research questions", [
        "The first question is whether a simple probabilistic model can express the relationships among MRI evidence, tissue labels, and spatial structure without hiding its assumptions. The second is how much Gibbs sampling improves posterior summaries over a single maximum-posterior map, and whether chain diagnostics are informative at realistic image sizes. The third is whether separate smoothness weights for nested tumour regions help more than a single Potts parameter.",
        "A fourth question concerns parameter uncertainty. A Gaussian mixture fitted on training data gives fixed component means and covariances. The Bayesian extension uses those training estimates as informative prior centres and samples means and covariance matrices jointly with slice labels. The experiment asks whether this marginalization changes regional overlap and whether the parameter and area traces mix sufficiently for the comparisons to be interpretable.",
        "The evaluation is deliberately separated by patient. Ten HG patients fit the likelihood model, four distinct patients guide modelling decisions, and four further patients were reserved for one earlier comparison of the chosen hierarchical prior. The new Bayesian-parameter sweep is validation-only. This separation reduces leakage, though the small number of patients leaves wide uncertainty in mean Dice estimates."
    ]),
    ("CHAPTER 1  INTRODUCTION", "1.4 Scope and contributions", [
        "The implementation contributes a BRATS MetaIO loader, per-volume intensity normalization, local-mean context features, class-conditional mixture likelihoods, hidden Potts MRF inference, hierarchical region smoothness, posterior region decisions, and MCMC diagnostics. The 1D toy experiment compares Gibbs marginals with exact forward-backward inference; the 2D sampler is checked by brute force on tiny grids. A desktop Tkinter interface supports qualitative inspection of modalities, expert labels, posterior regions, entropy, Dice, and area traces.",
        "The report does not claim that the model is clinically deployable, that its posterior is perfectly calibrated, or that a four-patient validation mean generalizes across institutions. Only HG has been explored in the reported real-data tuning. Full-volume cross-validation, low-grade evaluation, simulated-case evaluation, and 2D-versus-3D comparisons remain future work. The one-slice figures are demonstrations and are not unbiased patient-level test estimates.",
        "No deep neural network is used. However, the class-conditional Gaussian mixtures are fitted on labelled training voxels; this is data-driven statistical estimation. The MRF and MCMC specify the probabilistic structure and inference procedure, but the complete pipeline should not be described as having no learned or fitted component."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.1 MRI modalities and tumour labels", [
        "The four modalities provide complementary image evidence. FLAIR suppresses free-fluid signal and often makes edema conspicuous. T1 provides anatomical structure, T1-contrast highlights regions with contrast enhancement, and T2 is sensitive to water content. The data are preprocessed and co-registered, so corresponding voxels across modalities can be represented as a vector rather than treated as separate images.",
        "The BRATS labels used here are 0 for healthy tissue, 1 for necrosis, 2 for edema, 3 for non-enhancing tumour, and 4 for enhancing tumour. The whole-tumour evaluation region is labels 1 through 4; core is labels 1, 3, and 4; enhancing is label 4. These regions are nested by construction. The label-3 convention was not confirmed visually in the initial inspection note, so interpretation of that sublabel should remain cautious.",
        "The focus on nested regions matters for decisions. Predicting each class independently and then thresholding could create inconsistent masks. Instead, posterior probability is summed over the labels belonging to each evaluation region, and each region is thresholded at 0.5. This ensures the region outputs remain nested even if individual class probabilities are uncertain."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.2 Markov random fields", [
        "A Markov random field is a probability model on variables attached to a graph. Each label depends on its neighbours through local factors, while an energy or potential defines how likely a complete label map is. For image segmentation, a grid graph is natural: pixels are vertices and nearby pixels are connected by edges. Conditional independence given neighbours makes the model local even though the joint posterior couples the entire image.",
        "In the hidden-MRF view, image intensities are observations and tissue classes are hidden variables. The unary factor scores how well a pixel's feature vector matches a class; pairwise factors encode spatial compatibility. The posterior combines both sources of information. In a medical image, the spatial prior is not a substitute for evidence: it only regularizes ambiguity and can worsen predictions when its strength is poorly chosen.",
        "The project uses a 2D four-neighbour graph independently on each axial slice. This keeps inference and exact tiny-grid testing manageable. A volumetric 3D graph would connect adjacent slices as well, but would alter the computation and temporal/geometric assumptions. No 3D neighbourhood result is claimed in this report."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.3 Potts interaction", [
        "The Potts model is a multi-class generalization of the Ising interaction. For neighbouring pixels i and j, a nonnegative beta rewards equal labels. The pairwise log-potential is beta times the indicator that the two labels agree. At beta equal to zero, pixels are conditionally independent given the unary evidence. Larger beta encourages smoother regions and can suppress isolated label changes.",
        "The Potts term has a simple interpretation but one strength controls every boundary. Whole-tumour extent, core structure, and enhancing rims have different geometric scales. Uniform smoothing may improve large regions and damage thin structures. The validation curves in this project show this tension: whole and core Dice generally rose as beta increased, while enhancing Dice tended to fall at stronger smoothing.",
        "The model is defined only on in-brain edges, so background pixels do not exert pairwise influence. The prior is fixed during inference. Beta is selected from a validation grid rather than learned from each test image, and this selection uncertainty should be remembered when interpreting the validation gains."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.4 Bayesian inference and MCMC", [
        "Bayesian inference combines a likelihood and prior to produce a posterior distribution. In segmentation, a posterior over complete label maps is too large to enumerate for a realistic image. MCMC constructs a Markov chain whose stationary distribution is the desired posterior; after burn-in, sample averages approximate posterior expectations and marginal probabilities.",
        "Gibbs sampling updates a variable from its conditional distribution given the current values of all other variables. For a grid MRF, the conditional of one pixel depends only on its observed features and neighbouring labels. The sampler is simple to derive and implement, but local updates can mix slowly when strong spatial couplings create large coherent regions. Multiple chains and trace diagnostics help identify, but do not eliminate, this risk.",
        "The project uses ordinary Gibbs sampling, not the perfect-sampling FA-BC method described by one of the reference papers. This matches the course guidance recorded in the project context. The report treats R-hat and ESS as empirical diagnostics rather than mathematical guarantees that all chains have reached stationarity."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.5 Gaussian mixtures as emission models", [
        "A Gaussian density models a continuous feature vector through a mean and covariance. A Gaussian mixture combines several such densities with nonnegative weights summing to one. The mixture can represent multiple appearance modes within a tissue class, such as different healthy-tissue intensity populations or heterogeneous tumour signal. The number of components controls model flexibility and computational cost.",
        "In this project, class mixture parameters are fitted from voxels belonging to training-patient labels. The fitting procedure is maximum-likelihood mixture estimation using the implementation's standard mixture-fitting routine. At inference time, the fitted mixture yields a class-conditional log likelihood for each voxel. Thus the probabilistic formulation is explicit, while the likelihood parameters are data-fitted.",
        "Mixtures are not automatically superior. Too few components underfit heterogeneous signal; too many components can overfit sparse labels and increase compute. Validation sweeps compared healthy and tumour component counts and context widths. The selected configuration used twelve healthy components and two tumour components for the Bayesian comparison; this was a practical follow-up setting, not a claim of globally optimal mixture complexity."
    ]),
    ("CHAPTER 2  BACKGROUND", "2.6 Related segmentation work", [
        "Awate, Garg, and Jena studied uncertainty estimation for MRF-based image segmentation using a perfect-MCMC approach [1]. The present project shares the hidden-MRF and posterior-uncertainty motivation, but uses ordinary Gibbs sampling with multi-chain diagnostics. The reference paper is relevant because it emphasizes that a single MAP labeling can conceal uncertainty and that burn-in matters for posterior estimates.",
        "Iglesias, Sabuncu, and Van Leemput considered improved Bayesian segmentation inference by Monte Carlo sampling in hippocampal subfield volumetry [2]. Their work motivates integrating parameter uncertainty into segmentation rather than conditioning on one optimized parameter setting. The current extension uses conjugate Normal-Inverse-Wishart updates for Gaussian means and covariances centred at training-set mixture parameters.",
        "Menze and colleagues describe the BRATS multimodal brain tumour benchmark and its evaluation context [3]. This project uses the dataset's nested-region framing and Dice-based comparisons. It is a course-scale reproduction and extension, not a benchmark submission. Journal quartile status should be checked against the ranking source specified by the course before claiming compliance with a Q1-paper requirement."
    ]),
    ("CHAPTER 3  DATA AND PREPROCESSING", "3.1 BRATS 2013 data", [
        "The real-data experiments use the BRATS 2013 Image_Data collection. High-grade and low-grade patients are stored in separate grade directories. Each patient provides four co-registered MRI modalities and an expert segmentation in MetaIO .mha format. The images used by the loader are bias-corrected N4 volumes when available, together with the multi-label annotation.",
        "The loaded volume shape recorded in the project context is 176 by 216 by 160 voxels. Axis 0 is treated as the axial slice direction. The data are several gigabytes and are intentionally excluded from version control. The repository expects the BRATS folder hierarchy under data/BRATS2013/Image_Data with HG and LG subdirectories.",
        "The report uses only patient identifiers and aggregate metrics. Images and expert masks are processed locally. The dataset is distributed under the license recorded in the project context, CC BY-NC 3.0; use and redistribution must follow the dataset's terms. No patient names or direct identifiers are included in the report."
    ]),
    ("CHAPTER 3  DATA AND PREPROCESSING", "3.2 Patient split and leakage control", [
        "The fixed high-grade split assigns patients 0001–0010 to training, 0011–0014 to validation, and 0015, 0022, 0024, and 0025 to test. Splits are by patient, not by slice. This prevents adjacent slices from the same subject appearing in both fitting and evaluation partitions, which would give an overly optimistic estimate of generalization.",
        "Likelihood component counts, context widths, and spatial-prior parameters are selected using validation patients. The test set was used once for the earlier comparison of the selected no-prior, Potts, and hierarchical models. The later Bayesian parameter-sampling comparison is validation-only and uses no test patients. This distinction is important: its results are model-development evidence, not an unbiased final test estimate.",
        "A future evaluation should use patient-level cross-validation across the high-grade and low-grade cohorts. Four validation patients are insufficient to estimate population variability precisely, especially for small core and enhancing regions. The standard deviations in this report show substantial patient-to-patient variation and should be foregrounded alongside mean scores."
    ]),
    ("CHAPTER 3  DATA AND PREPROCESSING", "3.3 Intensity normalization", [
        "Intensity values can vary across scans. Each patient volume is normalized independently so that the class model fitted on training cases sees features on a comparable scale. The project supports z-score normalization and robust normalization based on the median and median absolute deviation. Values outside the brain mask are set to zero after normalization.",
        "The robust transform reduces the influence of extreme intensities. It is computed per modality and per volume, not across the whole dataset. The classifier experiments found z-score and robust normalization to be close in the tested setting; robust normalization was retained for the later Bayesian comparison. Because normalization is estimated from each full image, it uses the image intensities at inference but not its labels.",
        "Normalization choice is part of the model specification. Reproducible reporting must state it alongside the mixture sizes and context features. It should not be changed after inspecting test labels. The later M12/T2/context-7 result uses robust normalization consistently for training and validation patients."
    ]),
    ("CHAPTER 3  DATA AND PREPROCESSING", "3.4 Context features", [
        "A voxel's intensity alone may not distinguish tumour from surrounding tissue. Context features add local means computed inside a cubic neighbourhood. A context width of seven corresponds to a 7 by 7 by 7 window, one mean feature per modality. The feature vector therefore contains four normalized center intensities plus four context means for a single context scale.",
        "Local averages are computed using brain voxels only so that the skull-stripped boundary does not bias the mean. In multi-scale experiments, features from more than one window are concatenated. Validation sweeps found context width seven better than widths five, nine, or eleven in the M8/T2 comparison; the combined 3+7 and 5+7 scales did not improve over the single width-seven setting.",
        "Context windows overlap, so nearby feature vectors share evidence. When those same pixels are also coupled by the MRF, some information is counted in both the likelihood and the spatial prior. This is a known modelling limitation and a reason not to interpret the posterior as perfectly calibrated uncertainty."
    ]),
    ("CHAPTER 3  DATA AND PREPROCESSING", "3.5 Label frequencies and class imbalance", [
        "The recorded frequency of labels in one high-grade brain volume is approximately 91.64% healthy, 0.90% necrosis, 5.09% edema, 0.72% non-enhancing tumour, and 1.66% enhancing tumour. These proportions explain why a classifier can achieve high raw accuracy while missing clinically relevant tumour labels. The objective therefore uses class-conditional evidence with class-frequency priors and evaluates nested-region Dice rather than overall accuracy alone.",
        "A training-derived class-frequency vector contributes a unary prior term. The prior discourages assigning rare labels everywhere, but can also make tumour false negatives more likely. Validation results show a substantial fraction of tumour voxels predicted as healthy, especially in the no-context baseline. Region-specific Dice, precision, and recall are reported to expose this behavior.",
        "The imbalance also affects mixture fitting. Rare classes provide fewer voxels per component, so increasing the number of components indiscriminately can produce unstable estimates. The selected tumour mixture count remained two in the compared variants. The project does not claim that the imbalance has been solved; it remains an important source of uncertainty and error."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.1 Variables and graph", [
        "For a slice, let V be the set of in-brain pixels and E the set of horizontal and vertical neighbour pairs. The observed feature vector at pixel i is y_i in R^D. The hidden class label x_i belongs to {0,1,2,3,4}. A complete segmentation is x=(x_i : i in V). The graph structure defines which pairs interact in the spatial prior.",
        "The model is a conditional distribution over labels given image features. It is proportional to a product of class priors, class-conditional feature likelihoods, and pairwise compatibility potentials. A partition function normalizes this distribution but is not computed explicitly for realistic grids. Gibbs conditionals cancel terms that do not depend on the pixel being updated, which makes sampling possible without evaluating the partition function.",
        "The graph is four-connected in each 2D slice. Checkerboard coloring divides pixels into two sets such that no two pixels of the same color are neighbours. Conditional on the other color, all pixels of one color can be updated in parallel while preserving the exact Gibbs transition for the specified 2D model."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.2 Unary likelihood and class prior", [
        "For class k, the emission density is a Gaussian mixture p(y_i | x_i=k)=sum_m w_km N(y_i; mu_km, Sigma_km). The mixture weights, means, and covariance matrices define multiple appearance modes within a class. For fixed-parameter inference, these parameters are estimated from the training patients and then held fixed.",
        "The class prior pi_k is estimated from training labels. The unnormalized unary log score is log pi_k plus log p(y_i|k). A configurable prior power can temper the class prior, but experiments did not find that weakening it improved the reported validation outcomes. The Bayesian parameter comparison retains the mixture weights and class frequencies while sampling component means and covariances.",
        "The Gaussian density is evaluated in log space to avoid numerical underflow. Mixture likelihoods use a log-sum-exp operation across components. Covariance matrices must remain positive definite; the Bayesian extension uses a conjugate Normal-Inverse-Wishart distribution and small diagonal stabilization during sampling."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.3 Pairwise Potts prior", [
        "The plain Potts pair potential is E_beta(x_i,x_j)=beta I[x_i=x_j]. Summing over edges gives a reward for equal neighbouring labels. With beta greater than zero, the prior favours locally coherent maps. With beta zero, the posterior reduces to independent unary classifications, although posterior uncertainty can still be calculated for each voxel.",
        "The pairwise potential acts across all five labels equally. It does not impose a semantic order or a special transition cost between particular tissue classes. This simplicity makes the conditional easy to derive and the sampler easy to verify, but it cannot encode all anatomical boundary properties.",
        "The tested beta grid included 0, 0.2, 0.4, 0.6, 0.8, and 1.0. The best plain-Potts validation score in the earlier M8/T2/context-5 study was near beta 0.4, while later context-7 and hierarchical sweeps selected stronger whole-region smoothing. These results are configuration-specific and should not be combined as if obtained under a single identical experiment."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.4 Hierarchical region-wise smoothness", [
        "The hierarchical Potts model uses nested membership indicators. Let R_w be labels 1–4, R_c labels 1, 3, and 4, and R_e label 4. For a neighbouring pair, the energy adds beta_w when both are inside or both outside the whole region, beta_c when their core membership agrees, and beta_e when their enhancing membership agrees. This gives distinct rewards to agreement at the three nested scales.",
        "The term hierarchical refers to the nested region structure in the pairwise potential. It is not a separate latent-field model with one label map per region. A single flat five-class field is sampled, and nested region probabilities are obtained by summing the class marginals. The distinction is necessary to describe the implementation accurately.",
        "Validation grids showed that whole-tumour smoothness was most influential. In the M8/T2/context-5 study, hier(0.8,0.4,0) produced the best mean across the three regions, while a simpler hier(0.8,0,0) was nearly tied. A later context-7/M12 Bayesian comparison used hier(1,0,0), selected during a follow-up validation sweep. The parameter is fixed within each run; it is not sampled."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.5 Posterior distribution", [
        "Combining the unary and pairwise terms gives p(x|y) proportional to product over pixels of pi_{x_i} p(y_i|x_i), multiplied by exp of the sum of pair energies over neighbouring pairs. This expression defines the posterior up to a normalizing constant. The log posterior is the sum of unary log scores and pairwise energies, plus a constant independent of x.",
        "The posterior is multimodal in large image grids. Many coherent label maps may have comparable probability, particularly when intensities are ambiguous and the prior favours contiguous regions. A single maximum a posteriori map suppresses this uncertainty. MCMC instead yields samples whose empirical frequencies approximate marginal posterior probabilities if the chains have mixed and reached stationarity.",
        "A separate posterior is formed for each slice in fixed-parameter sampling. In parameter sampling, multiple selected slices for one patient share Gaussian emission parameters while their label fields remain conditionally separate given those parameters. This patient-level sharing allows parameter uncertainty to respond to multiple slices rather than one image."
    ]),
    ("CHAPTER 4  PROBABILISTIC MODEL", "4.6 Nested-region posterior decisions", [
        "Given class marginals q_i(k)=P(x_i=k|y), the whole-tumour probability is the sum over k in {1,2,3,4}; core probability is the sum over {1,3,4}; enhancing probability is q_i(4). A region-wise decision labels a pixel as part of region R when P(R|y)>0.5. Because core labels form a subset of whole labels and enhancing is a subset of core, these summed probabilities are ordered and their thresholded masks remain nested.",
        "The region-wise rule aligns the prediction with the benchmark's three evaluation regions. A conventional single-label argmax map is also reported in some slice demonstrations. The two rules answer different questions: argmax selects one mutually exclusive tissue class, while region thresholding independently minimizes pixelwise error for each nested event under equal false-positive and false-negative costs.",
        "The 0.5 threshold is a decision rule, not a claim that the cost of a false negative equals the cost of a false positive in clinical use. Alternate thresholds could trade recall and precision, but would require a pre-specified validation analysis. No thresholds are selected on test patients in this report."
    ]),
    ("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.1 Deriving the label Gibbs conditional", [
        "To update pixel i, hold all other labels fixed. Every unary factor not involving x_i and every pairwise factor not touching i is constant across candidate class values and cancels from the conditional. The remaining terms are the class prior, feature likelihood, and interactions with the four neighbours. Therefore P(x_i=k|x_{-i},y) is proportional to exp(log pi_k + log p(y_i|k) + sum over j in N(i) of E(k,x_j)).", 
        "Normalizing the five candidate scores with softmax gives a categorical distribution. The sampler draws one class from this conditional, repeats over one checkerboard color, then the other. A full pair of color updates is one Gibbs sweep. The implementation uses the model's log scores and a Gumbel-max categorical draw, avoiding explicit cumulative probability loops.",
        "The conditional is exact for the chosen finite-grid posterior. This exactness is conditional on the model specification; it does not imply that a finite chain has converged, that the emission model is correct, or that the sampled segmentation matches the expert annotation."
    ]),
    ("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.2 Checkerboard updates and Gumbel-max", [
        "A checkerboard coloring assigns alternating parity to grid coordinates. No two same-color sites share an edge, so their full conditionals factor given the opposite color. Sampling all black sites in parallel and then all white sites preserves the posterior distribution. The implementation uses masks and vectorized class scores for each parity rather than updating pixels in arbitrary sequence.",
        "For categorical probabilities proportional to exp(a_k), the Gumbel-max identity samples argmax_k(a_k+g_k), where independent standard Gumbel noise is added to each score. This produces an exact draw from the softmax distribution. The method is convenient for vectorized arrays of pixels and is tested on tiny exact problems.",
        "Random-number generators are created explicitly. The Bayesian evaluator now derives random seeds from patient identifiers so a patient's chain starts are unchanged when the validation list is reduced to a subset. The fix matters because otherwise a targeted rerun could accidentally use a different random stream and confound a comparison of sampler settings."
    ]),
    make_page("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.3 Burn-in, samples, and multi-chain diagnostics", [
        "The 1D toy experiment compares Gibbs estimates with exact forward-backward marginals. For beta 1 and noise sigma 0.6, the mean marginal error was 0.0914 after one sweep from a random start and 0.1543 from an all-zero start. By five sweeps, the errors were 0.0053 and 0.0063, close to the estimated exact-sampling noise floor of 0.0049. With beta 2, about twenty sweeps were needed to reach that floor.",
        "This experiment demonstrates that burn-in depends on coupling strength and initialization. Real images use several chains with different starts, a discarded burn-in, and retained samples. The chain trace of a scalar summary such as region area can reveal gross drift and chain disagreement, but no finite diagnostic proves exact convergence.",
        "The split R-hat diagnostic divides each chain into two halves and compares between-half variation with within-half variation. Values close to one suggest that the chains agree for the monitored statistic. Effective sample size estimates how many independent-equivalent draws remain after accounting for serial correlation. Both metrics depend on the chosen trace summary; the project monitors region area and compact parameter summaries, not every pixel's label indicator."
    ], image=FIG / "toy_burnin_error.png", caption="Figure 5.1. Gibbs marginal error approaches the exact-sampling noise floor as burn-in increases."),
    ("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.4 Label posterior summaries and uncertainty", [
        "For each pixel, the empirical frequency of each class among retained samples estimates its posterior marginal. Summing those marginals gives posterior probabilities for the nested tumour regions. The report uses whole-tumour entropy as a pixelwise uncertainty summary. For a binary event with probability p, entropy is -p log p -(1-p) log(1-p); it is small near probabilities zero and one and largest near one half.",
        "The entropy analysis groups pixels into bins and measures the fraction of hard whole-tumour decisions that disagree with the expert mask. In displayed slice runs, error rates generally increased with entropy. This is evidence that uncertainty ranking is informative in those examples, not a full calibration analysis. Reliability diagrams, Brier scores, and patient-level calibration across a larger cohort remain outstanding.",
        "Area intervals are empirical posterior intervals from sampled region area. They describe uncertainty under the specified model and sampler. If the expert area falls outside a narrow interval, the model may be confidently wrong because its likelihood or prior is misspecified. A posterior interval is not a frequentist confidence interval and does not cover all sources of uncertainty such as model choice or annotation variability."
    ]),
    ("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.5 Bayesian Gaussian parameter sampling", [
        "The Bayesian extension samples class-conditional Gaussian means and covariances rather than holding every component fixed. The fitted training GMM provides prior centres and covariance scales. Component weights and class frequencies remain fixed. For each retained transition, the sampler updates label fields, latent mixture-component assignments, and Gaussian parameters. The selected slices for one patient share the sampled parameters.",
        "A Normal-Inverse-Wishart prior is conjugate for an unknown Gaussian mean and covariance. If component observations have sample mean y-bar and scatter matrix S, the posterior updates the mean strength, degrees of freedom, location, and scale by adding the assigned observations and their scatter. The covariance is drawn from an inverse-Wishart distribution; the mean is drawn conditionally from a multivariate normal with covariance scaled by the posterior mean strength.",
        "In the reported comparison, the prior uses kappa0=10000 and degrees-of-freedom offset 1000, making the training model informative. These are empirical-Bayes settings, not a diffuse prior. Sensitivity to prior strength and more complete parameter-wise convergence diagnostics are necessary before claiming that the Bayesian extension is generally superior."
    ]),
    ("CHAPTER 5  INFERENCE AND PARAMETER UNCERTAINTY", "5.6 Why more samples do not fix model error", [
        "Increasing burn-in and retained draws can reduce Monte Carlo error and expose poor chain mixing. It cannot correct an inappropriate feature representation, a bad class likelihood, a wrong neighbourhood graph, or a mismatch between training and validation patients. This distinction is visible in the project: some slices have reasonable chain diagnostics while the expert tumour area remains far outside the model's posterior area interval.",
        "For example, HG/0025 slice 123 had poor whole, core, and enhancing Dice under the displayed hierarchical model. The model predicted far fewer tumour pixels than the expert annotation, with recall 0.168 in the reported run. Its R-hat values were near one and area ESS values were in the hundreds. This is a case where the chain can sample the model consistently while the model itself is wrong for the image.",
        "Accordingly, the report evaluates predictive agreement and sampler behavior separately. Dice and confusion matrices assess segmentation agreement; R-hat and ESS assess finite-chain behavior for selected summaries; entropy and area intervals assess model-based uncertainty. None of these alone establishes complete correctness."
    ]),
    ("CHAPTER 6  IMPLEMENTATION AND EXPERIMENT DESIGN", "6.1 Repository architecture", [
        "The project separates data access, models, metrics, diagnostics, experiments, and interface code. The data loader identifies the four modality files and label file, reads MetaIO volumes, and constructs nested-region masks. The 1D MRF module provides exact forward-backward inference, exact sampling, and Gibbs utilities for toy validation. The 2D MRF module implements normalization, context extraction, likelihood fitting, region probabilities, pairwise energies, and checkerboard sampling.",
        "The Bayesian module performs conjugate Gaussian parameter updates and returns label marginals, area traces, and compact parameter traces. The metrics module computes Dice, entropy, unalikeability, error-by-entropy, and precision/recall. Experiment scripts isolate likelihood tuning, beta selection, single-slice exploration, and Bayesian parameter comparisons. The Tkinter application provides a basic interactive view for a selected patient and slice.",
        "The data files are not versioned. Results and figures are generated by scripts; cache files are local. The repository's README remains a minimal run guide in this draft stage. The project context document is the current detailed experiment log and should be reconciled with this report after all final experiments are complete."
    ]),
    ("CHAPTER 6  IMPLEMENTATION AND EXPERIMENT DESIGN", "6.2 Experimental protocol", [
        "The main experimental protocol fits class models on the ten training patients, evaluates variants on the four validation patients, and reserves the four test patients for a single selected-configuration comparison. Classifier sweeps use every second axial slice to control runtime and memory. Spatial-prior evaluations use a fixed number of tumour-bearing slices per patient and pool overlap counts before computing Dice.",
        "Patient-level pooled Dice is defined as twice the total intersection divided by the sum of predicted and expert voxel counts over the selected slices. This differs from averaging per-slice Dice, which can behave erratically on slices with empty or tiny target regions. The evaluation prints mean results over patients and, where applicable, standard deviations.",
        "Model choices were staged: first normalization and mixture structure, then context width, then spatial prior, then parameter sampling. The exact configuration must be attached to each result. The earlier test comparison used M8/T2/context5 with a hierarchical prior; the latest Bayesian comparison used M12/T2/context7 with hier(1,0,0). Those results are not directly interchangeable."
    ]),
    ("CHAPTER 6  IMPLEMENTATION AND EXPERIMENT DESIGN", "6.3 Validation tuning and reproducibility", [
        "All tuning choices in the reported experiments use validation patients, not test patients. The validation set is small, so the maximum over many parameter combinations is likely optimistic. Grid results are treated as evidence about tendencies—such as the importance of context and whole-region smoothing—rather than precise estimates of the best achievable score.",
        "Random seeds are part of the experimental protocol. The Bayesian evaluator was revised to tie seeds to patient identifiers instead of the patient's position in the validation list. Targeted runs and full validation runs now use the same random stream for a given patient, enabling reproducible debugging and comparison.",
        "The source code and generated figures should be committed with a version identifier. The current reproducibility fix and NIW defaults were committed locally as 5d27d51; the remote push is handled by the student. Data are excluded because of size and licensing. A final run should record software versions, machine details, seeds, and exact command lines."
    ]),
    ("CHAPTER 6  IMPLEMENTATION AND EXPERIMENT DESIGN", "6.4 Software verification", [
        "The user-reported test run of tests/test_mrf2d.py passed checks for two-dimensional Gibbs sampling against brute-force enumeration, split R-hat, ESS on an autoregressive chain, metrics, hierarchical Gibbs against brute force, and hierarchical smoothness logits. The project context also records tests for exact 1D inference, likelihood formulas, mixture fitting, context-feature arithmetic, and nested region decisions.",
        "Tiny-grid exact enumeration is especially valuable because it checks the conditional distribution and energy bookkeeping independently of real-data performance. It can detect mistakes in the hierarchical region indicators that would otherwise be hidden by plausible-looking segmentation images. Synthetic-chain checks verify diagnostic behavior for known autocorrelation patterns.",
        "These reported tests validate implementation components, not predictive performance or clinical utility. This report records the author's previously supplied test output and does not claim that the test suite was rerun while preparing this document. A final software release should rerun all tests from a clean environment and record the complete result."
    ]),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.1 Gibbs burn-in toy experiment", [
        "The toy study uses a 26-voxel one-dimensional edge problem with beta=1, Gaussian noise sigma=0.6, seventy noisy observations, and 2,000 chains per setting. Exact forward-backward inference provides the reference posterior marginals. Gibbs marginal error is averaged over voxels and repeated data instances, allowing burn-in bias to be compared against exact sampling variability.",
        "At one sweep, random-start error is 0.0914 and all-zero-start error is 0.1543, compared with a 0.0049 noise floor. At two sweeps, the errors fall to 0.0268 and 0.0538; at three, 0.0103 and 0.0208. By five sweeps, they are 0.0053 and 0.0063. For beta=2, approximately twenty sweeps are needed to reach the same noise floor.",
        "This provides a controlled demonstration that the chain's starting state and coupling strength affect convergence speed. The toy experiment does not establish a sufficient burn-in for a two-dimensional brain image; it motivates multiple starts and diagnostics on the actual posterior summaries."
    ], table=(["Burn-in", "Random start error", "All-zero start error", "Noise floor"], [["1", "0.0914", "0.1543", "0.0049"], ["2", "0.0268", "0.0538", "0.0049"], ["3", "0.0103", "0.0208", "0.0049"], ["5", "0.0053", "0.0063", "0.0049"], ["10–100", "≈0.005", "≈0.005", "0.0049"]]), image=FIG / "toy_burnin_error.png", caption="Figure 7.1. Error versus burn-in for the one-dimensional toy problem."),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.2 Likelihood ablation", [
        "Before adding a spatial prior, the likelihood model was improved through staged ablations on the validation patients 0011–0014. One Gaussian per label performed poorly, with mean Dice 0.193 over the three nested regions. A four-component healthy mixture raised the mean to 0.355, showing that modelling healthy tissue heterogeneity was important for avoiding tumour absorption into a single broad healthy distribution.",
        "Adding two tumour components raised mean Dice to 0.370. Context features caused a larger improvement: healthy M=4 with context width five achieved mean 0.467, and adding two tumour components achieved 0.501. The M8/T2/context5 configuration reached 0.512. These experiments show that local neighbourhood statistics were more influential than the spatial prior in early stages.",
        "A later context-width sweep for M8/T2 found context seven slightly better than context five, while nine and eleven declined. Multi-scale 3+7 and 5+7 features did not improve over seven alone. In that c7 sweep, healthy M=8/T2 achieved validation whole/core/enhancing Dice 0.595/0.475/0.491 without a spatial prior."
    ], table=(["Model variant", "Whole", "Core", "Enhancing", "Mean"], [["1 Gaussian / class", "0.254", "0.131", "0.194", "0.193"], ["Healthy M=4", "0.419", "0.287", "0.358", "0.355"], ["Healthy M=4, tumour M=2", "0.433", "0.300", "0.377", "0.370"], ["Context 5, healthy M=4", "0.540", "0.435", "0.426", "0.467"], ["Context 5, healthy M=4, tumour M=2", "0.551", "0.451", "0.501", "0.501"], ["Context 5, healthy M=8, tumour M=2", "0.572", "0.475", "0.489", "0.512"]])),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.3 Class confusion and four-class merging", [
        "The five-class validation confusion matrix shows that healthy pixels are classified correctly at about 98.4%, but tumour labels are frequently confused with healthy tissue or edema. In the M8/T2/context7 model, only 48.3% of necrosis, 60.1% of edema, 3.4% of non-enhancing tumour, and 56.7% of enhancing voxels were assigned to their exact class by argmax. Non-enhancing tumour was especially difficult to identify separately.",
        "A four-class experiment merged labels 1 and 3 into a core non-enhancing class. The best tested merged-label configuration, healthy M=8, tumour M=2, context5, produced a validation region-rule mean of 0.512. The later unmerged five-class M8/T2/context7 configuration produced 0.521. The merged model therefore did not demonstrate a clear improvement under the reported grid, and the five-class representation was retained for region-level work.",
        "The four-class experiment does not imply that labels 1 and 3 are biologically equivalent. It is an evaluation of whether class aggregation improves the operational segmentation objective. A more systematic merge study would require matched context and mixture settings, adequate patient count, and assessment of both the core region and each class-specific confusion pattern."
    ], table=(["Expert class", "Healthy pred.", "Necrosis", "Edema", "Non-enh.", "Enhancing"], [["Healthy", "98.4", "0.1", "1.0", "0.1", "0.4"], ["Necrosis", "16.6", "48.3", "13.7", "18.0", "3.3"], ["Edema", "31.7", "2.9", "60.1", "1.8", "3.5"], ["Non-enhancing", "29.4", "4.2", "45.7", "3.4", "17.4"], ["Enhancing", "27.6", "1.7", "10.2", "3.8", "56.7"]]), table_font=9),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.4 Potts prior tuning", [
        "For the earlier M8/T2/context5 likelihood, six plain-Potts values were compared on validation. Mean Dice across whole, core, and enhancing regions peaked at 0.665 for beta=0.4, compared with 0.649 at beta=0. Larger beta continued to raise whole and core Dice but reduced enhancing Dice, consistent with the risk of smoothing thin structures.",
        "The same spatial prior was not universally helpful. With the weaker no-context likelihood, positive beta values worsened results. This indicates that spatial regularization cannot compensate for poor unary evidence and may propagate systematic mistakes. On the earlier test set, beta=0.4 changed whole, core, and enhancing mean Dice by -0.003, +0.001, and +0.013 respectively—small effects relative to patient variability.",
        "Later context-seven experiments used a broader hierarchical grid. This change of likelihood configuration produced different baseline scores. The results are presented as separate studies rather than concatenated into one tuning curve."
    ], table=(["Beta", "Whole", "Core", "Enhancing", "Mean"], [["0", "0.720", "0.586", "0.641", "0.649"], ["0.2", "0.733", "0.599", "0.647", "0.659"], ["0.4", "0.741", "0.606", "0.648", "0.665"], ["0.6", "0.747", "0.611", "0.635", "0.664"], ["0.8", "0.751", "0.615", "0.619", "0.662"], ["1.0", "0.754", "0.615", "0.599", "0.656"]])),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.5 Hierarchical prior tuning", [
        "The hierarchical validation grid compared separate smoothness values for whole, core, and enhancing membership. In the M8/T2/context5 study, the none baseline mean was 0.651. The best plain Potts mean was 0.667 at beta=0.6. The best tested hierarchical triple was hier(0.8,0.4,0), with mean 0.682, while the simpler hier(0.8,0,0) reached 0.681.",
        "Matched comparisons showed that adding enhancing-boundary smoothing often reduced enhancing Dice. The modest difference between the best triple and the simpler whole-only prior suggests that a lower-dimensional model may be preferable unless broader validation supports the extra parameter. The whole-region smoothness of 0.8 was the upper end of that grid, so the maximum may not have been located.",
        "A subsequent context-seven and M12 experiment selected hier(1,0,0) for Bayesian parameter comparisons. Its motivation was strong whole-tumour smoothing with no extra core or enhancing regularization. Since this setting was selected on the validation set, the resulting validation score is exploratory and not a held-out estimate."
    ], table=(["Prior", "Whole", "Core", "Enhancing", "Mean"], [["None", "0.704", "0.584", "0.666", "0.651"], ["Potts 0.6", "0.727", "0.605", "0.668", "0.667"], ["hier(0.4,0.4,0)", "0.737", "0.620", "0.668", "0.675"], ["hier(0.8,0,0)", "0.747", "0.623", "0.673", "0.681"], ["hier(0.8,0.4,0)", "0.748", "0.627", "0.670", "0.682"]])),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.6 Earlier held-out test comparison", [
        "An earlier selected-configuration comparison used four held-out HG test patients and the M8/T2/context5 likelihood. The no-prior, Potts 0.6, and hier(0.8,0.4,0) means were 0.607/0.586/0.621, 0.603/0.593/0.637, and 0.618/0.619/0.640 for whole/core/enhancing Dice. The hierarchical model's average across the three regions improved by 0.021 relative to no prior; the plain Potts model improved by 0.006.",
        "The hierarchical model helped three of four patients under the all-region average, while the plain Potts model helped two of four. The hierarchical prior did not help patient 0025. Standard deviations of the per-region changes were comparable with the mean gains, so the result is supportive rather than conclusive. The test comparison was performed once for the selected configuration.",
        "This held-out test study predates the M12/T2/context7 Bayesian parameter comparison. It is reported as evidence for the earlier hierarchical-prior configuration and must not be presented as a test result for the later M12 model or sampled-parameter model."
    ], table=(["Patient", "No prior W/C/E", "Potts 0.6 W/C/E", "Hierarchical W/C/E"], [["0015", "0.643/0.841/0.881", "0.629/0.849/0.886", "0.643/0.865/0.893"], ["0022", "0.665/0.508/0.486", "0.665/0.509/0.511", "0.686/0.549/0.516"], ["0024", "0.654/0.739/0.786", "0.666/0.774/0.806", "0.683/0.808/0.825"], ["0025", "0.464/0.259/0.333", "0.451/0.242/0.345", "0.460/0.255/0.325"], ["Mean", "0.607/0.586/0.621", "0.603/0.593/0.637", "0.618/0.619/0.640"]]), table_font=9),
    ("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.7 Bayesian parameter comparison protocol", [
        "The Bayesian comparison uses robust normalization, twelve healthy mixture components, two tumour components, context width seven, hierarchical beta=(1,0,0), and the fixed split of ten training and four validation patients. Four tumour-bearing slices are selected per validation patient. For each patient, the fixed-parameter baseline runs Gibbs sampling on the same selected slices, while the Bayesian chain shares Gaussian parameters across those slices.",
        "Two chains were run with 300 burn-in updates and 800 retained draws per chain. The NIW settings were kappa0=10000 and degrees-of-freedom offset 1000. Patient-based seed values ensure that a targeted subset rerun matches that patient's stream in full validation. The evaluator reports pooled Dice for no prior, fixed parameters, and sampled parameters, together with area and parameter diagnostics.",
        "This protocol is validation-only. It is not a final test comparison. The four selected slices per patient are chosen from tumour-bearing slices, so the experiment summarizes a selected subset rather than all tumour slices or the full volume. A broader full-volume evaluation is still required before making strong generalization claims."
    ]),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.8 Bayesian parameter comparison results", [
        "Across four validation patients, the fixed-parameter MRF achieved mean whole/core/enhancing Dice of 0.799/0.631/0.677. Sampling Gaussian means and covariances changed those means to 0.837/0.586/0.653. The whole-tumour mean improved by 0.038, while core decreased by 0.045 and enhancing decreased by 0.024. Averaging the three regional means equally gives 0.702 for fixed parameters and 0.692 for sampled parameters.",
        "The patient-level response was heterogeneous. HG/0011 and HG/0013 improved all or nearly all regions. HG/0012 gained whole Dice but retained very low core Dice and lost enhancing Dice. HG/0014 improved whole Dice but core and enhancing fell substantially. The sample standard deviations were 0.074–0.403 for the Bayesian scores, emphasizing how strongly the patient case affected the average.",
        "The result does not support the statement that parameter sampling improves segmentation overall. It supports a narrower conclusion: parameter sampling improved whole-region overlap in this validation split, while subregion performance was mixed and the equally weighted three-region average decreased slightly. The Bayesian component remains a useful modelling extension but requires more evaluation and perhaps a better prior or parameterization."
    ], table=(["Method", "Whole mean±SD", "Core mean±SD", "Enhancing mean±SD"], [["No prior", "0.752±0.107", "0.602±0.367", "0.654±0.276"], ["Fixed parameters", "0.799±0.098", "0.631±0.385", "0.677±0.282"], ["Sampled parameters", "0.837±0.074", "0.586±0.403", "0.653±0.308"]])),
    make_page("CHAPTER 7  EXPERIMENTS AND RESULTS", "7.9 Patient-level Bayesian results", [
        "HG/0011 scored 0.885/0.820/0.893 with fixed parameters and 0.890/0.859/0.868 with sampled parameters. Its core Dice increased by 0.039, while enhancing decreased by 0.025. HG/0012 moved from 0.661/0.060/0.333 to 0.732/0.062/0.290; its core remains extremely low under both methods.",
        "HG/0013 improved from 0.841/0.897/0.922 to 0.889/0.942/0.945, gaining in all three regions. HG/0014 moved from 0.810/0.745/0.559 to 0.839/0.481/0.509. This last case drives the mean core regression and shows why reporting only whole-tumour performance would be misleading.",
        "The table uses the same order throughout: whole, core, enhancing. Values are patient-level pooled Dice across four selected tumour slices. The reported standard deviations are across four patients, not across slices or Monte Carlo draws. The selected-patient count remains too small for a stable estimate of subgroup behavior."
    ], table=(["Patient", "Fixed W/C/E", "Sampled W/C/E", "Change W/C/E"], [["0011", "0.885/0.820/0.893", "0.890/0.859/0.868", "+0.005/+0.039/-0.025"], ["0012", "0.661/0.060/0.333", "0.732/0.062/0.290", "+0.071/+0.002/-0.043"], ["0013", "0.841/0.897/0.922", "0.889/0.942/0.945", "+0.048/+0.045/+0.023"], ["0014", "0.810/0.745/0.559", "0.839/0.481/0.509", "+0.029/-0.264/-0.050"]]), table_font=9),
    make_page("CHAPTER 8  QUALITATIVE RESULTS AND UNCERTAINTY", "8.1 HG/0015 illustrative slice", [
        "The HG/0015 slice 108 demonstration uses M8 healthy components, two tumour components, context width five, and a hierarchical prior hier(0.8,0.4,0). It is a largest-tumour slice selected for visualization, not a random test slice. The expert map contains 4,801 tumour pixels. Under the displayed hierarchical run, the model predicts about 2,618 whole-tumour pixels, giving precision 0.989 and recall 0.539.",
        "Region-rule Dice on the slice was 0.702/0.889/0.924 without a spatial prior and 0.698/0.901/0.928 with the hierarchical prior for whole/core/enhancing. The whole area is under-estimated even though the core and enhancing regions align more closely. This illustrates that subregion performance and whole-region extent can diverge.",
        "The figure also displays posterior whole-tumour probability, entropy, expert nested regions, the selected hard prediction, and area traces. Its evidence is qualitative and tied to context five and a different model from the latest Bayesian comparison. It is included to explain what the interface and uncertainty outputs show, not to support the final M12/context-seven mean."
    ], image=FIG / "slice_HG_0015_z108_hier0.8_0.4_0.png", caption="Figure 8.1. HG/0015 slice 108, context 5, hier(0.8,0.4,0): an illustrative posterior and area trace."),
    make_page("CHAPTER 8  QUALITATIVE RESULTS AND UNCERTAINTY", "8.2 HG/0025 failure case", [
        "HG/0025 slice 123 is a clear failure case in the context-five hierarchical demonstration. The expert annotation contains 3,282 whole-tumour pixels, while the hierarchical prediction contains 831. Whole-tumour precision is 0.662 and recall is 0.168. Region-rule Dice falls from 0.344/0.186/0.103 without the prior to 0.267/0.142/0.061 with hier(0.8,0.4,0).",
        "The error is predominantly under-segmentation. Posterior entropy is higher around ambiguous regions and error rises with entropy bins, but the MCMC area trace is concentrated around an area much smaller than the expert region. This is a model-mismatch warning: convergence to a narrow posterior does not imply that the expert area lies within that posterior.",
        "This case suggests that intensity distributions in a validation or test patient may differ from the training mixture. That explanation is plausible but not verified by a dedicated distribution-shift analysis. The report therefore describes the observed failure and treats its cause as a hypothesis."
    ], image=FIG / "slice_HG_0025_z123_hier0.8_0.4_0.png", caption="Figure 8.2. HG/0025 slice 123, context 5: severe under-segmentation despite apparently stable chains."),
    ("CHAPTER 8  QUALITATIVE RESULTS AND UNCERTAINTY", "8.3 Entropy and error relationship", [
        "In the single-slice examples, pixels are ranked by posterior entropy of the whole-tumour event and divided into five bins. Error rates increase from low-entropy to high-entropy bins. In the validated-beta HG/0015 run, error rates were approximately 0.021, 0.015, 0.052, 0.194, and 0.435 from the lowest to highest entropy bin. This ordering suggests that entropy can identify difficult pixels.",
        "The bins contain equal numbers of pixels, so their thresholds are data-dependent and should not be interpreted as calibrated probability levels. Entropy can be low for a confidently wrong region when all chains share a model bias. Calibration requires comparing predicted probabilities with empirical frequencies across many held-out patients, not just checking that errors rise with entropy in a few examples.",
        "Future uncertainty analysis should report reliability curves for whole, core, and enhancing events; Brier score or log score; area/volume interval coverage; and selective risk as high-entropy voxels are deferred. Such analyses require full validation data and careful patient-level aggregation."
    ]),
    make_page("CHAPTER 8  QUALITATIVE RESULTS AND UNCERTAINTY", "8.4 Convergence results", [
        "The long Bayesian comparison used two chains with 300 burn-in updates and 800 retained draws per chain, giving 1,600 nominal draws. The worst parameter-summary R-hat across patients was 1.007, and the smallest parameter ESS was 650. The worst monitored area R-hat was 1.014, with minimum area ESS 143. These indicate good between-chain agreement for compact parameter summaries and more persistent autocorrelation in some area traces.",
        "HG/0012 required a longer run to resolve an earlier high healthy-class parameter R-hat observed with shorter chains. The 300/800 run reduced its parameter R-hat to 1.003 and reproduced exactly in the full validation pass, confirming the patient-seed fix. This suggests that the shorter-run instability was at least partly finite-chain behavior rather than a deterministic coding issue.",
        "The diagnostics monitor only aggregate class means/covariance traces and regional area. More detailed diagnostics should examine individual mixture-component means, covariance eigenvalues, component occupancies, and multiple pixel-level summaries. Even good R-hat does not prove stationarity or model validity."
    ], table=(["Diagnostic", "Worst across patients", "Interpretation"], [["Area split R-hat", "1.014", "Chains agree reasonably for monitored area"], ["Area ESS", "143 / 1,600", "Some area traces remain autocorrelated"], ["Parameter split R-hat", "1.007", "Compact parameter summaries agree"], ["Parameter ESS", "650 / 1,600", "Usable but far below nominal draws"]])),
    ("CHAPTER 9  DISCUSSION", "9.1 Main findings", [
        "Three findings stand out. First, likelihood representation matters greatly: introducing healthy-tissue mixtures and local context produced a much larger validation gain than early spatial smoothing. Second, spatial regularization is region-sensitive: stronger whole-tumour smoothing helps the broad region, while enhancing boundaries can be harmed by indiscriminate smoothing. Third, Bayesian parameter sampling changes the balance across regions rather than uniformly improving all scores.",
        "The final Bayesian comparison improved whole Dice on each of the four validation patients, but this does not establish a universal benefit because the comparison is small and the settings were chosen on the same validation set. Core and enhancing results were mixed; the four-region? No—the three evaluated regions—equally weighted aggregate decreased slightly. The report therefore emphasizes the per-region numbers and patient-level variation.",
        "The model's uncertainty outputs are useful for identifying some ambiguous pixels and under-segmented areas, but the model can remain confidently wrong. The project demonstrates how MCMC diagnostics and expert comparison provide complementary evidence: convergence concerns the computation, while segmentation metrics concern agreement with annotations."
    ]),
    ("CHAPTER 9  DISCUSSION", "9.2 Limitations", [
        "The real-data evaluation is small: ten training, four validation, and four test high-grade patients. No low-grade cohort, simulated cases, full-volume cross-validation, or 3D neighbourhood model is included. The test comparison applies to an earlier M8/context-five configuration; the later M12/context-seven Bayesian comparison has not been evaluated on test patients.",
        "Slice selection is another limitation. Spatial-prior and Bayesian comparisons use four or five tumour-bearing slices per patient, while qualitative demos select the largest-tumour slice. These are not full-volume scores and may overrepresent visible tumour. The class likelihoods are fitted from a relatively small patient cohort, and one label convention remains unverified in the project notes.",
        "The model assumes that local context features and an MRF can represent spatial structure adequately. Overlapping context windows create correlated evidence. Gaussian mixture fitting is data-driven; class frequencies and mixture weights are fixed during Bayesian parameter sampling; and NIW prior strength is selected rather than inferred. MCMC is computationally expensive, and area ESS can remain modest despite long runs."
    ]),
    ("CHAPTER 9  DISCUSSION", "9.3 Threats to validity", [
        "Internal validity is affected by tuning many candidates on four validation patients. Selecting the best grid point can overstate performance on those same patients. The report mitigates this by keeping the test set separate and by identifying which studies are validation-only, but a larger cross-validation study is necessary for reliable model selection.",
        "Construct validity concerns whether the chosen labels and metrics match the intended task. Dice emphasizes overlap and can obscure small structures; classwise confusion reveals errors hidden by region aggregation. A region-wise 0.5 threshold assumes symmetric pixelwise costs. Clinical decision-making may assign different costs to missed tumour and false-positive tissue, but no clinical utility analysis is performed.",
        "External validity is limited to the BRATS 2013 data preprocessing and high-grade patients used here. Results may not transfer to other scanners, acquisition protocols, institutions, or modern cohorts. The report is a course research prototype, not a medical device evaluation."
    ]),
    ("CHAPTER 9  DISCUSSION", "9.4 Practical and ethical considerations", [
        "Brain MRI segmentation is a medical-imaging research task. The system should not be used to make diagnosis or treatment decisions. The model's posterior reflects its specified likelihood, prior, and sampled parameters; it is not an objective measure of clinical uncertainty. Expert review remains essential, especially for cases with low recall or posterior areas far from the reference mask.",
        "The dataset's license and access terms govern any redistribution. The repository does not contain the raw MRI volumes. This report includes only rendered example figures and aggregate scores; it does not include a complete copy of the dataset. Before public release, figure redistribution and institutional formatting requirements should be checked.",
        "A basic desktop UI is provided to help inspect predictions and uncertainty, but it is an engineering interface rather than a validated clinical workflow. It lacks clinical authentication, audit logging, privacy controls for deployment, DICOM integration, and formal usability evaluation."
    ]),
    ("CHAPTER 10  CONCLUSION AND FUTURE WORK", "10.1 Conclusion", [
        "This project implemented a probabilistic brain-tumour segmentation pipeline combining Gaussian-mixture image likelihoods, a hidden Potts MRF, and Gibbs MCMC. It derives posterior class marginals and nested region masks, and reports uncertainty and chain diagnostics. Exact toy inference and brute-force tiny-grid checks provide evidence that key sampler components implement their intended distributions.",
        "Validation experiments show that context and mixture design are central to predictive performance. Earlier hierarchical-prior testing improved the all-region test average modestly on four patients. The more recent Bayesian parameter-sampling validation improved whole-tumour Dice but decreased core and enhancing means relative to fixed parameters. Its parameter chains mixed better under longer runs, while area ESS remained moderate.",
        "The main conclusion is therefore methodological rather than clinical: MRF and MCMC provide a transparent way to combine image evidence, spatial structure, and model-based uncertainty, but useful segmentation depends on likelihood quality and sufficient evaluation. The current results are promising in selected respects, inconsistent across nested regions, and too limited to support a broad performance claim."
    ]),
    ("CHAPTER 10  CONCLUSION AND FUTURE WORK", "10.2 Future work", [
        "The next technical step is a held-out test comparison for the final M12/T2/context-seven Bayesian configuration, followed by patient-level cross-validation across all available high-grade patients. Low-grade patients should be analysed separately. Full tumour-bearing volume evaluation should replace selected-slice estimates, and the 2D four-neighbour prior should be compared with a 3D six-neighbour prior at controlled compute budgets.",
        "Bayesian sampling work should expand diagnostics to component occupancy and covariance summaries, examine sensitivity to kappa0 and degrees-of-freedom offset, increase area ESS, and compare parameter marginalization with fixed parameters across more patients. Calibration should use reliability curves, Brier scores, and interval coverage. Alternative likelihoods or intensity adaptation may help cases such as HG/0025, but must be chosen using validation only.",
        "Course extensions include a decision network that routes high-uncertainty cases for expert review and a Bayesian grade network that marginalizes over sampled segmentation volumes. Optional ICM or mean-field comparisons could clarify the role of stochastic posterior sampling. These extensions are not implemented in the reported results and should be described as future work."
    ]),
    ("APPENDIX A  MATHEMATICAL DERIVATION", "A.1 Joint distribution and energy", [
        "Define a feature vector y_i for each in-brain pixel and a label x_i. Let phi_i(k)=pi_k p(y_i|k) be its unary potential. Let psi_ij(k,l)=exp(E(k,l)) be a positive pairwise potential. The conditional random field is p(x|y)=Z(y)^{-1} product_i phi_i(x_i) product_(i,j in E) psi_ij(x_i,x_j). The partition function sums this unnormalized score over every label assignment.",
        "Taking logs gives log p(x|y)=constant + sum_i[log pi_{x_i}+log p(y_i|x_i)] + sum_(i,j)E(x_i,x_j). Maximizing this log posterior is equivalent to minimizing the negative energy. Sampling, however, aims to represent the full distribution rather than only the maximizer.",
        "For a Potts model, E(x_i,x_j)=beta I[x_i=x_j]. For the hierarchical prior, define membership vectors r(k)=(I[k in R_w], I[k in R_c], I[k in R_e]); then E(k,l)=beta_w I[r_w(k)=r_w(l)] + beta_c I[r_c(k)=r_c(l)] + beta_e I[r_e(k)=r_e(l)]. This compact form shows that the interaction rewards agreement at each nested-region level."
    ]),
    ("APPENDIX A  MATHEMATICAL DERIVATION", "A.2 Full conditional derivation", [
        "To derive the full conditional for x_i, factor the joint posterior into terms involving i and terms not involving i. The latter do not depend on the candidate k and cancel when the conditional is normalized. The unnormalized conditional is phi_i(k) times the product over j in N(i) of psi_ij(k,x_j). Taking logarithms gives a_k=log pi_k+log p(y_i|k)+sum_j E(k,x_j).",
        "The normalized conditional is P(x_i=k|x_-i,y)=exp(a_k)/sum_l exp(a_l). In implementation, subtracting max_k a_k before exponentiation improves numerical stability without changing the probabilities. A categorical sample from these probabilities completes the site update.",
        "For checkerboard updates, condition on all white labels and update all black sites; then condition on the new black labels and update all white sites. Since no two black sites interact directly, their conditionals factor. The sequence is a valid Gibbs kernel for the posterior, though systematic scan can have different autocorrelation from random scan."
    ]),
    ("APPENDIX A  MATHEMATICAL DERIVATION", "A.3 Gaussian mixture likelihood", [
        "For class k with M_k components, p(y|k)=sum_{m=1}^{M_k} w_{km} (2 pi)^{-D/2}|Sigma_{km}|^{-1/2} exp[-0.5(y-mu_{km})^T Sigma_{km}^{-1}(y-mu_{km})]. Weights satisfy w_{km}>=0 and sum_m w_{km}=1. The Gaussian feature dimension D is four for intensity-only features and eight for one context scale of four modality means.",
        "In log space, log p(y|k)=logsumexp_m[log w_{km}+log N(y;mu_{km},Sigma_{km})]. Cholesky factorization evaluates the quadratic form and log determinant stably. For a component with covariance L L^T, solve L z=(y-mu) and use z^T z for the Mahalanobis term.",
        "The fixed likelihood is fit on training labels. In Bayesian sampling, the component assignment is drawn conditional on the current label and current component parameters; the Gaussian component parameters are then updated conditional on assigned features and their class/component membership. Empty components draw from their prior conditional."
    ]),
    ("APPENDIX A  MATHEMATICAL DERIVATION", "A.4 Normal-Inverse-Wishart conditional", [
        "For one Gaussian component, place an inverse-Wishart prior Sigma~IW(nu0,Psi0) and a conditional normal prior mu|Sigma~N(mu0,Sigma/kappa0). Given n assigned observations with mean y-bar and scatter S, the posterior strength is kappa_n=kappa0+n, degrees of freedom nu_n=nu0+n, and location mu_n=(kappa0 mu0+n y-bar)/(kappa0+n).",
        "The posterior scale is Psi_n=Psi0+S+(kappa0 n/(kappa0+n))(y-bar-mu0)(y-bar-mu0)^T. Then Sigma is drawn from IW(nu_n,Psi_n) and mu from N(mu_n,Sigma/kappa_n). When n=0, the posterior equals the prior. The implementation chooses Psi0 so that cov0 is near the prior expected covariance under its degrees-of-freedom convention and adds a small diagonal term for numerical stability.",
        "This conjugacy gives exact conditional parameter updates for the specified model. It does not mean the entire joint posterior is sampled independently: labels, assignments, and parameters are strongly coupled, so mixing of the alternating Gibbs chain must be checked."
    ]),
    make_page("APPENDIX B  EXPERIMENT SETTINGS", "B.1 Main configuration summary", [
        "The report contains several experiments performed at different stages. To avoid mixing their results, the table below identifies the main settings. The historical hierarchical-prior test comparison uses M8/T2/context5; the current Bayesian parameter comparison uses M12/T2/context7. The former is the only held-out test comparison among these configurations.",
        "All parameter tuning is performed on validation patients. The selected test configuration in the earlier study was evaluated once. The new Bayesian setting remains validation-only. Commands in Appendix D provide representative invocations; exact option names should be checked against the checked-out source before rerunning.",
        "The data split is by patient: training 0001–0010, validation 0011–0014, and test 0015, 0022, 0024, 0025. The split is for HG. Low-grade runs and full patient-level cross-validation are not part of the reported results."
    ], table=(["Study", "Features", "Prior", "Evaluation"], [["Classifier/context", "M8/T2, context 5 or 7", "None", "Validation"], ["Earlier prior test", "M8/T2, context 5", "hier(0.8,0.4,0)", "4 val + 4 test"], ["Current Bayesian", "M12/T2, context 7", "hier(1,0,0)", "4 val only"], ["Slice demos", "Usually M8/T2, context 5", "Run-specific", "Illustrative slices"]])),
    make_page("APPENDIX B  EXPERIMENT SETTINGS", "B.2 Selected validation numbers", [
        "The following values summarize configuration-specific results and should retain their labels when quoted. M8/T2/context7 no-prior validation mean Dice was 0.521, with whole/core/enhancing 0.595/0.475/0.491. A later M12/T2/context7 no-prior estimate was 0.752/0.599/0.666 in the Bayesian evaluator; fixed hierarchical parameters yielded 0.799/0.631/0.677.",
        "The Bayesian sampled-parameter comparison used the same four validation patients and selected slices. It produced 0.837/0.586/0.653. Differences in slice selection, posterior sampling, and settings mean these values should only be compared within their experiment. The broad point is that whole Dice improved while subregion results did not.",
        "The high-grade test mean 0.618/0.619/0.640 belongs to the earlier context-five hierarchical comparison. It must not be combined with the later validation-only means."
    ], table=(["Metric set", "Whole", "Core", "Enhancing", "Scope"], [["M8/T2/c7 no prior", "0.595", "0.475", "0.491", "Validation"], ["M12/T2/c7 no prior", "0.752", "0.599", "0.666", "Bayesian study baseline"], ["M12/T2/c7 fixed hier", "0.799", "0.631", "0.677", "4 validation patients"], ["M12/T2/c7 sampled", "0.837", "0.586", "0.653", "4 validation patients"], ["M8/T2/c5 test hier", "0.618", "0.619", "0.640", "4 test patients"]])),
    ("APPENDIX C  TEST AND VERIFICATION RECORD", "C.1 Exact-inference checks", [
        "The one-dimensional model supports exact forward-backward marginals and exact samples. These provide ground-truth distributions for checking Gibbs output on small chains. The toy experiment compares posterior marginals across different burn-in lengths and initial states, showing the effect of initialization and interaction strength.",
        "The two-dimensional tests enumerate complete labelings on tiny grids and compare empirical Gibbs frequencies with exact distributions. The same style of test is used for the hierarchical smoothness logits and hierarchical Gibbs sampler. These tests are small by design; their value is exactness, not image realism.",
        "The reported user test output for tests/test_mrf2d.py included six passing checks: 2D Gibbs versus brute force, split R-hat, ESS on AR(1), metrics, hierarchical Gibbs versus brute force, and smoothness logits. This was the supplied run output, not a run performed during report generation."
    ]),
    ("APPENDIX C  TEST AND VERIFICATION RECORD", "C.2 Data and model checks", [
        "The codebase includes checks for likelihood calculations against SciPy, mixture-model fitting, context-window arithmetic, and nested region decisions. Data inspection was performed for a real BRATS patient to confirm volume orientation and the appearance of several labels. The project context notes that label 3 was not observed in that chosen slice and should be considered unconfirmed.",
        "The model checks target mathematical invariants: normalized class probabilities, positive covariance matrices, valid mixture weights, and the ordering of region probabilities. The MRF conditional uses only local neighbours. Region predictions should satisfy enhancing contained in core and core contained in whole.",
        "A final release should run the entire test suite, including tests/test_mrf1d.py, tests/test_mrf2d.py, and tests/test_models.py, from a clean environment. The current report does not silently convert a partial supplied test log into a claim that every test file passed during this revision."
    ]),
    ("APPENDIX C  TEST AND VERIFICATION RECORD", "C.3 Reproducibility checklist", [
        "For every reported run, retain the exact command, repository commit, random seed, patient split, selected slice rule, normalization, mixture counts, context specification, beta values, chain count, burn-in, retained samples, thinning, and parameter prior settings. This is especially important for Bayesian runs because chain starts and patient-level shared parameters affect the result.",
        "The report and scripts should distinguish validation from test, patient-level means from slice-level metrics, and region-rule decisions from argmax labels. Each figure caption should state patient, slice, beta, context, and decision rule. Generated caches should not be mistaken for raw data or committed accidentally.",
        "The local commit 5d27d51 contains the stable patient-seed fix and aligned NIW sampler defaults. The commit was made locally; the student controls when to push it to the remote repository."
    ]),
    ("APPENDIX D  REPRODUCIBILITY COMMANDS", "D.1 Core model and slice commands", [
        "The project is run from the repository root after installing the requirements and placing BRATS data in the expected directory. The following commands illustrate the main workflow; long evaluation commands can take many minutes. The real data are not included in the repository.",
        "The basic single-slice command accepts patient grade and ID, robust normalization, component counts, context width, and a Potts or hierarchical beta configuration. It produces posterior region scores, area diagnostics, entropy summaries, Dice, and a figure for the selected slice. The slice used by the demo is selected by tumour area and should be described as illustrative.",
        "A typical validated hierarchical demonstration and the current Bayesian comparison command are shown in the next page. Keep output logs with the report source so values can be regenerated and audited."
    ]),
    ("APPENDIX D  REPRODUCIBILITY COMMANDS", "D.2 Evaluation commands", [
        "Classifier tuning uses validation-only mode and a grid of contexts and mixture counts. Beta tuning uses validation-only mode and compares Potts values with hierarchical triples. The Bayesian parameter evaluator uses the same patient split but samples Gaussian parameters and prints convergence diagnostics. Do not add test evaluation to a model-selection run.",
        "Representative commands are provided below. They assume the local data root is configured and that the project environment has the required Python packages. Timings depend on CPU clock, thread count, thermal state, and background load.",
        "After final settings are frozen, run one held-out test evaluation. For the latest Bayesian M12/context-seven model, that test evaluation remains to be done and should be reported as a future step until completed."
    ]),
    ("APPENDIX D  REPRODUCIBILITY COMMANDS", "D.3 Command reference", [
        "The commands below reflect the current repository scripts and final validation settings. They are examples and should be checked against the local commit before use. The first command runs the five-class classifier grid, and the second performs a validation-only Bayesian parameter comparison.",
        "The Bayesian command is intentionally validation-only: it evaluates four tumour-bearing slices per validation patient, uses two chains, 300 burn-in and 800 retained draws, and sets the NIW prior strengths used in this report. It does not run on the test IDs.",
        "python experiments/eval_classifier.py HG --validation-only --n-train 10 --n-val 4 --n-test 4 --z-stride 2 --contexts 5 7 9 11 --healthy-mixtures 8 --tumour-mixtures 2\npython experiments/eval_bayesian_params.py HG --norm robust --healthy-components 12 --tumour-components 2 --context 7 --beta-hier 1 0 0 --n-train 10 --n-val 4 --slices 4 --chains 2 --burn 300 --samples 800 --kappa0 10000 --dof-offset 1000"
    ]),
    ("APPENDIX E  ADDITIONAL RESULT INTERPRETATION", "E.1 Dice and uncertainty metrics", [
        "For predicted set A and expert set B, Dice is 2|A intersect B|/(|A|+|B|). It ranges from zero to one, with one indicating exact overlap. When both sets are empty, the implementation defines Dice as one, though the reported pooled tumour-bearing slices are intended to avoid degenerate empty-region cases.",
        "Precision is TP/(TP+FP), and recall is TP/(TP+FN). High precision with low recall means the prediction is conservative and misses expert tumour; low precision means healthy tissue is overcalled. Dice combines these quantities but does not identify which failure mode dominates, so the report includes precision and recall for selected slices.",
        "Entropy measures uncertainty in the binary region event, not uncertainty over all five labels. Its relation to error is empirical. The 95% area interval is based on MCMC samples and is conditional on the model. It should be interpreted as model-based posterior uncertainty, not as a guarantee of expert-mask coverage."
    ]),
    ("APPENDIX E  ADDITIONAL RESULT INTERPRETATION", "E.2 Patient variability and pooled evaluation", [
        "Patient-level standard deviations are large for core and enhancing Dice because tumour size, contrast, and label composition vary substantially. A mean alone can hide that one patient benefits while another degrades. The Bayesian comparison is a clear example: HG/0013 improves all regions, whereas HG/0014 loses 0.264 core Dice.",
        "Pooled Dice sums intersections and set sizes over the selected slices for one patient, then computes one overlap coefficient. This gives larger slices and larger regions more influence than a macro-average of per-slice scores. It matches the chosen patient-level reporting protocol, but it does not imply equal contribution from every slice.",
        "Cross-validation should report per-patient score distributions, confidence intervals for paired changes, and perhaps bootstrap intervals resampled at the patient level. Bootstrapping pixels would underestimate uncertainty because pixels within a patient are spatially correlated."
    ]),
    ("APPENDIX E  ADDITIONAL RESULT INTERPRETATION", "E.3 What the current evidence supports", [
        "The data support the claim that context features and healthy-tissue mixtures improved validation segmentation relative to the initial single-Gaussian baseline. They support a modest benefit of the hierarchical spatial prior in an earlier selected test comparison. They also support the feasibility of conjugate Gaussian parameter sampling and show that longer chains can produce acceptable compact parameter diagnostics.",
        "The data do not support the claim that the Bayesian parameter sampler improves all regions, that uncertainty is calibrated across the population, that the chosen hyperparameters are globally optimal, or that the model generalizes to low-grade glioma. They do not support a clinical-use claim.",
        "This distinction between supported and unsupported statements is central to a credible project report. It preserves the mathematical contribution while being direct about the limits of the current sample size and experiment scope."
    ]),
]


def main():
    doc = Document()
    set_styles(doc)
    set_page_layout(doc.sections[0])
    doc.sections[0].different_first_page_header_footer = True
    doc.core_properties.title = "Bayesian MRF Segmentation of Brain Tumours Using MCMC"
    doc.core_properties.subject = "22AIE301 Probabilistic Reasoning Project Report"
    doc.core_properties.author = "Team 03"
    doc.core_properties.keywords = "BRATS, hidden Markov random field, Gibbs sampling, MCMC, uncertainty"
    add_cover(doc)

    front = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_layout(front)
    configure_header_footer(front, "PROJECT REPORT")
    add_certificate(doc)
    add_prelim(doc)

    current_section = None
    for chapter, title, paragraphs, *extras in PAGES:
        if chapter != current_section:
            sec = doc.add_section(WD_SECTION.NEW_PAGE)
            set_page_layout(sec)
            configure_header_footer(sec, chapter)
            current_section = chapter
            add_heading(doc, chapter, 1)
            add_heading(doc, title, 2)
            for para in paragraphs:
                add_body(doc, para)
            if extras:
                options = extras[0]
                if "table" in options:
                    add_table(doc, *options["table"], font_size=options.get("table_font", 10))
                if "image" in options:
                    add_figure(doc, options["image"], options.get("caption", ""))
        else:
            options = extras[0] if extras else {}
            page(doc, title, paragraphs, table=options.get("table"), image=options.get("image"),
                 caption=options.get("caption"), table_font=options.get("table_font", 10))

    doc.save(OUT)
    print(f"Created {OUT}")
    print(f"Content-page blocks: {len(PAGES)}")


if __name__ == "__main__":
    main()
