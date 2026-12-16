from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


OUT = "mcformer_dissertation_progress_review_clean.pptx"

NAVY = RGBColor(18, 43, 77)
BLUE = RGBColor(38, 104, 194)
BLUE_SOFT = RGBColor(229, 240, 255)
GREEN = RGBColor(35, 151, 96)
GREEN_SOFT = RGBColor(229, 248, 239)
ORANGE = RGBColor(232, 145, 52)
ORANGE_SOFT = RGBColor(255, 245, 232)
PURPLE = RGBColor(111, 82, 188)
PURPLE_SOFT = RGBColor(243, 239, 255)
TEAL = RGBColor(28, 145, 157)
TEAL_SOFT = RGBColor(228, 247, 249)
GRAY = RGBColor(96, 110, 130)
GRAY_SOFT = RGBColor(246, 248, 251)
WHITE = RGBColor(255, 255, 255)
BLACK = RGBColor(30, 38, 50)


def prs_setup():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor(250, 252, 255)
    return s


def run_style(run, size=10, bold=False, color=BLACK):
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def textbox(s, x, y, w, h, text, size=10, bold=False, color=BLACK, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.clear()
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    run_style(r, size, bold, color)
    return tb


def title(s, heading, subtitle=""):
    textbox(s, 0.38, 0.18, 12.4, 0.34, heading, 19, True, NAVY)
    if subtitle:
        textbox(s, 0.40, 0.55, 12.3, 0.24, subtitle, 9.2, False, GRAY)
    line(s, 0.38, 0.86, 12.95, 0.86, RGBColor(219, 227, 238), 1)


def shape_text(shp, text, size=9, bold=False, color=BLACK, align=PP_ALIGN.CENTER):
    shp.text = text
    tf = shp.text_frame
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for p in tf.paragraphs:
        p.alignment = align
        for r in p.runs:
            run_style(r, size, bold, color)


def block(s, x, y, w, h, text, fill=WHITE, stroke=BLUE, size=9, bold=False, color=BLACK):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid()
    b.fill.fore_color.rgb = fill
    b.line.color.rgb = stroke
    b.line.width = Pt(1.25)
    shape_text(b, text, size, bold, color)
    return b


def pill(s, x, y, w, h, text, fill, size=9):
    return block(s, x, y, w, h, text, fill, fill, size, True, WHITE)


def panel(s, x, y, w, h, label, fill, stroke):
    b = block(s, x, y, w, h, "", fill, stroke)
    b.line.width = Pt(0.9)
    textbox(s, x + 0.16, y + 0.10, w - 0.3, 0.25, label, 10.2, True, stroke)
    return b


def arrow(s, x1, y1, x2, y2, color=GRAY, width=1.25):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    c.line.end_arrowhead = True
    return c


def line(s, x1, y1, x2, y2, color=GRAY, width=1):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def matrix(s, x, y, text, w=1.25):
    return block(s, x, y, w, 0.34, text, ORANGE_SOFT, ORANGE, 7.2, True)


def icon(s, x, y, text, fill=BLUE):
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.38), Inches(0.38))
    o.fill.solid()
    o.fill.fore_color.rgb = fill
    o.line.color.rgb = fill
    shape_text(o, text, 9, True, WHITE)
    return o


def footer(s):
    textbox(s, 0.42, 7.12, 4.5, 0.2, "Blue = Original Mcformer | Green = Our Contribution | Orange = Proposed/Future/Matrix", 7.1, False, GRAY)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def add_table(s, x, y, w, h, headers, rows, font=7.5):
    tbl = s.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h)).table
    for i, head in enumerate(headers):
        cell = tbl.cell(0, i)
        cell.text = head
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                run_style(r, font, True, WHITE)
    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r_idx % 2 else GRAY_SOFT
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run_style(run, font, False, BLACK)
    return tbl


def agenda_slide(prs):
    s = slide(prs)
    title(s, "Agenda", "Progress review structure")
    items = [
        "Introduction", "Problem Statement", "Original Paper", "Architecture", "Matrices",
        "Our Implementation", "Experimental Results", "Paper vs Implementation",
        "Complaint Intelligence Layer", "RAG", "Future Work", "Conclusion",
    ]
    for i, item in enumerate(items):
        x = 0.8 + (i % 3) * 4.0
        y = 1.25 + (i // 3) * 1.25
        icon(s, x, y + 0.05, str(i + 1), BLUE if i < 8 else GREEN)
        block(s, x + 0.52, y, 2.9, 0.50, item, BLUE_SOFT if i < 8 else GREEN_SOFT, BLUE if i < 8 else GREEN, 9, True)
    notes(s, "Introduce the review flow. The presentation starts with the original Mcformer paper, moves into our implementation and audit, then presents the proposed Complaint Intelligence and RAG extension.")
    footer(s)


def title_slide(prs):
    s = slide(prs)
    block(s, 0.0, 0.0, 13.333, 7.5, "", WHITE, WHITE)
    pill(s, 0.7, 0.72, 2.05, 0.35, "MSc Dissertation Progress Review", BLUE, 8.5)
    textbox(s, 0.72, 1.45, 11.5, 0.95, "Mcformer-Based Purchase Prediction with Complaint Intelligence Layer and Retrieval-Augmented Generation", 25, True, NAVY)
    line(s, 0.75, 2.65, 12.2, 2.65, RGBColor(213, 224, 238), 1.2)
    block(s, 0.85, 3.15, 3.2, 0.55, "Student: Nidhish Nair", BLUE_SOFT, BLUE, 10, True)
    block(s, 4.35, 3.15, 3.2, 0.55, "Guide: To be added", GRAY_SOFT, GRAY, 10, True)
    block(s, 7.85, 3.15, 3.2, 0.55, "Department / Institute", GRAY_SOFT, GRAY, 10, True)
    block(s, 4.05, 4.55, 5.1, 0.70, "Original Mcformer + Implementation Audit + Proposed Complaint Intelligence/RAG Extension", GREEN_SOFT, GREEN, 11, True)
    textbox(s, 5.2, 6.55, 3.0, 0.25, "Date: July 17, 2026", 9, False, GRAY, PP_ALIGN.CENTER)
    notes(s, "Open with the project title and scope. Clarify that the work compares the original Mcformer paper, our trained implementation, and the proposed post-Mcformer Complaint Intelligence plus RAG extension.")


def problem_slide(prs):
    s = slide(prs)
    title(s, "Problem Statement", "Sequential purchase prediction and customer behaviour modelling")
    cards = [
        ("Sequential Recommendation", "Models user actions as ordered event sequences rather than isolated clicks."),
        ("Purchase Prediction", "Estimates whether a customer will buy based on recent behaviour."),
        ("Customer Behaviour Modelling", "Learns intent signals from item, category, behaviour type, and time patterns."),
        ("Why It Matters", "Improves personalization, conversion, inventory decisions, and service prioritization."),
        ("Why Transformers", "Self-attention captures long-range dependencies better than recurrent-only models."),
        ("Research Gap", "Purchase prediction alone does not explain or resolve post-purchase customer friction."),
    ]
    for i, (h, b) in enumerate(cards):
        x = 0.65 + (i % 3) * 4.1
        y = 1.25 + (i // 3) * 2.15
        block(s, x, y, 3.35, 1.45, f"{h}\n\n{b}", BLUE_SOFT if i < 5 else GREEN_SOFT, BLUE if i < 5 else GREEN, 8.7, h == "Research Gap")
    notes(s, "Explain the motivation. The original problem is sequential purchase prediction. The extension addresses a broader business question: after predicting intent, how can we identify customer friction and respond intelligently?")
    footer(s)


def original_paper_slide(prs):
    s = slide(prs)
    title(s, "Original Mcformer Paper", "Purpose, novelty, and architectural concept")
    panel(s, 0.55, 1.15, 4.0, 5.5, "Core Ideas", BLUE_SOFT, BLUE)
    bullets = [
        "Purchase intention prediction from behaviour sequences",
        "Multi-channel learning over item, category, and behaviour streams",
        "Transformer-based sequence modelling",
        "Cross fusion to combine interaction information",
        "Binary purchase probability output",
    ]
    for i, b in enumerate(bullets):
        block(s, 0.95, 1.65 + i * 0.82, 3.15, 0.45, b, WHITE, BLUE, 8.3)
    panel(s, 5.0, 1.15, 7.6, 5.5, "Clean Architecture Sketch", BLUE_SOFT, BLUE)
    flow = [("Behaviour Sequence", 5.55), ("Embedding", 6.75), ("3 Transformers", 7.95), ("Cross Fusion", 9.15), ("Classifier", 10.35), ("Probability", 11.55)]
    for txt, x in flow:
        block(s, x, 3.25, 0.95, 0.55, txt, WHITE, BLUE, 7.4, True)
    for i in range(len(flow) - 1):
        arrow(s, flow[i][1] + 0.95, 3.52, flow[i + 1][1], 3.52, BLUE)
    notes(s, "Summarize the original paper without overloading the slide. Emphasize that Mcformer is a purchase-intention model using multi-channel Transformer representations and a cross-fusion layer.")
    footer(s)


def original_arch_slide(prs):
    s = slide(prs)
    title(s, "Original Mcformer Architecture", "Editable architecture diagram reconstructed from the paper-level flow")
    panel(s, 0.45, 1.05, 2.8, 5.75, "Embedding", BLUE_SOFT, BLUE)
    panel(s, 3.65, 1.05, 5.3, 5.75, "Multi-Channel Features", PURPLE_SOFT, PURPLE)
    panel(s, 9.35, 1.05, 3.0, 5.75, "Prediction", ORANGE_SOFT, ORANGE)
    block(s, 0.88, 1.52, 1.9, 0.45, "User Behaviour", WHITE, BLUE, 8.5, True)
    block(s, 0.72, 2.34, 2.2, 0.45, "Embedding Layer", WHITE, BLUE, 8.5, True)
    for i, e in enumerate(["Item Embedding", "Category Embedding", "Behaviour Embedding"]):
        block(s, 0.72, 3.05 + i * 0.58, 2.2, 0.38, e, WHITE, BLUE, 7.7)
    matrix(s, 0.93, 4.90, "Embedding Matrices", 1.75)
    block(s, 4.05, 1.72, 4.1, 0.45, "Multi-channel Features", WHITE, PURPLE, 8.5, True)
    channels = [("Item\nTransformer", 4.1), ("Category\nTransformer", 5.8), ("Behaviour\nTransformer", 7.5)]
    for c, x in channels:
        block(s, x, 2.78, 1.25, 1.05, c, WHITE, PURPLE, 7.7, True)
        matrix(s, x + 0.08, 4.05, "Q/K/V")
        matrix(s, x + 0.08, 4.43, "FFN")
    block(s, 9.73, 1.70, 2.25, 0.54, "Cross Fusion Layer", WHITE, PURPLE, 8.2, True)
    block(s, 9.73, 3.00, 2.25, 0.48, "Classifier", WHITE, ORANGE, 8.2, True)
    block(s, 9.73, 4.14, 2.25, 0.48, "Sigmoid", WHITE, BLUE, 8.2, True)
    block(s, 9.73, 5.28, 2.25, 0.54, "Purchase Probability", BLUE_SOFT, BLUE, 8.2, True)
    arrow(s, 1.82, 1.97, 1.82, 2.34, BLUE)
    arrow(s, 2.92, 3.65, 4.05, 1.95, BLUE)
    for _, x in channels:
        arrow(s, 6.1, 2.17, x + 0.62, 2.78, PURPLE)
        arrow(s, x + 0.62, 3.83, 9.73, 1.97, PURPLE)
    arrow(s, 10.85, 2.24, 10.85, 3.00, ORANGE)
    arrow(s, 10.85, 3.48, 10.85, 4.14, ORANGE)
    arrow(s, 10.85, 4.62, 10.85, 5.28, BLUE)
    notes(s, "Walk through the original Mcformer architecture from user sequence to purchase probability. Point out the role of embeddings, Transformers, cross fusion, and classifier.")
    footer(s)


def matrix_original_slide(prs):
    s = slide(prs)
    title(s, "Matrices Used in Original Paper - Embedding and Attention", "Conceptual matrices and where they appear")
    rows = [
        ("Item Embedding", "Maps item IDs to dense vectors", "|I| x d", "Yes", "Embedding"),
        ("Category Embedding", "Maps category IDs to dense vectors", "|C| x d", "Yes", "Embedding"),
        ("Behaviour Embedding", "Encodes action type", "|B| x d", "Yes", "Embedding"),
        ("Positional Embedding/Encoding", "Adds order information", "L x d", "Depends", "Sequence input"),
        ("Projection Matrix", "Projects features to model dim", "d_model x d_in", "Yes", "Channel input"),
        ("Query Matrix", "Creates attention queries", "d x d", "Yes", "Attention"),
    ]
    add_table(s, 0.65, 1.25, 12.0, 4.65, ["Matrix", "Purpose", "Shape", "Trainable", "Where Used"], rows, 8.8)
    block(s, 1.0, 6.18, 11.25, 0.42, "Reading guide: embedding matrices create dense features; attention matrices decide which sequence positions matter.", BLUE_SOFT, BLUE, 8.6, True)
    notes(s, "Explain the first group of conceptual paper matrices: embeddings, positional information, projection, and query matrix.")
    footer(s)

    s = slide(prs)
    title(s, "Matrices Used in Original Paper - Transformer, Fusion, Classifier", "Conceptual matrices and where they appear")
    rows = [
        ("Key Matrix", "Creates attention keys", "d x d", "Yes", "Attention"),
        ("Value Matrix", "Creates attention values", "d x d", "Yes", "Attention"),
        ("Output Projection", "Projects attention output", "d x d", "Yes", "Attention"),
        ("Feed Forward", "Token-wise nonlinear transform", "4d x d; d x 4d", "Yes", "Transformer"),
        ("Fusion Matrix/Weights", "Combines channels", "model-specific", "Yes", "Fusion"),
        ("Classifier Matrix", "Maps fused vector to logit", "1 x d", "Yes", "Prediction"),
    ]
    add_table(s, 0.65, 1.25, 12.0, 4.65, ["Matrix", "Purpose", "Shape", "Trainable", "Where Used"], rows, 8.8)
    block(s, 1.0, 6.18, 11.25, 0.42, "Reading guide: transformer matrices learn context; fusion and classifier matrices convert learned context into purchase probability.", ORANGE_SOFT, ORANGE, 8.4, True)
    notes(s, "Explain the second group of conceptual paper matrices: key/value/output projection, feed-forward, fusion, and classifier.")
    footer(s)


def implementation_slide(prs):
    s = slide(prs)
    title(s, "Our Mcformer Implementation", "Actual implemented modules inspected from code and checkpoint")
    items = [
        ("item_emb", "Item embedding matrix"),
        ("cate_emb", "Category embedding matrix"),
        ("action_emb", "Behaviour/action embedding"),
        ("hour_emb", "Added time-of-day embedding"),
        ("projection layers", "Project concatenated channel features"),
        ("sinusoidal PE", "Fixed, non-trainable position encoding"),
        ("item/category/action transformers", "Encoder-decoder Transformer channels"),
        ("cross_fusion", "Parameter-free interaction attention + 5 weights"),
        ("classifier", "Linear purchase logit head"),
    ]
    for i, (h, b) in enumerate(items):
        x = 0.65 + (i % 3) * 4.1
        y = 1.18 + (i // 3) * 1.62
        fill = BLUE_SOFT if i < 6 else PURPLE_SOFT
        stroke = BLUE if i < 6 else PURPLE
        block(s, x, y, 3.35, 0.95, f"{h}\n{b}", fill, stroke, 8.2, True)
    block(s, 1.1, 6.25, 11.1, 0.42, "Highlights: Hour Embedding | Packed Q/K/V | Sinusoidal Position Encoding | 5 Fusion Weights | Extra LayerNorm in checkpoints", GREEN_SOFT, GREEN, 8.4, True)
    notes(s, "Explain that this slide reflects the actual PyTorch implementation and checkpoint audit, not only the paper architecture. Highlight implementation-specific details.")
    footer(s)


def our_arch_slide(prs):
    s = slide(prs)
    title(s, "Architecture of Our Model", "Editable diagram of the trained implementation")
    panel(s, 0.45, 1.08, 3.15, 5.6, "Input Encoding", BLUE_SOFT, BLUE)
    panel(s, 4.05, 1.08, 4.05, 5.6, "Parallel Transformer Channels", PURPLE_SOFT, PURPLE)
    panel(s, 8.62, 1.08, 3.7, 5.6, "Fusion and Prediction", ORANGE_SOFT, ORANGE)

    block(s, 0.85, 1.42, 2.35, 0.42, "User Behaviour Sequence", WHITE, BLUE, 8.3, True)
    for i, e in enumerate(["Item Embedding", "Category Embedding", "Action Embedding", "Hour Embedding"]):
        block(s, 0.78, 2.10 + i * 0.46, 2.48, 0.32, e, WHITE, BLUE, 7.5)
    block(s, 0.78, 4.18, 2.48, 0.40, "Projection Layers", WHITE, ORANGE, 8.0, True)
    block(s, 0.78, 4.95, 2.48, 0.40, "Sinusoidal Positional Encoding", GRAY_SOFT, GRAY, 7.5, True)
    block(s, 0.78, 5.72, 2.48, 0.40, "Channel Inputs", BLUE_SOFT, BLUE, 8.0, True)

    channels = [
        ("Item Transformer", 1.42),
        ("Category Transformer", 3.05),
        ("Action Transformer", 4.68),
    ]
    for name, y in channels:
        block(s, 4.42, y, 1.60, 0.48, name, WHITE, PURPLE, 7.8, True)
        block(s, 6.18, y - 0.10, 1.52, 0.68, "Encoder + Decoder\nSelf/Cross Attention\nFFN + LayerNorm", WHITE, PURPLE, 6.7)
        matrix(s, 5.02, y + 0.70, "Packed Q/K/V", 1.30)
        arrow(s, 3.26, 5.92, 4.42, y + 0.24, PURPLE)
        arrow(s, 6.02, y + 0.24, 6.18, y + 0.24, PURPLE)
        arrow(s, 7.70, y + 0.24, 8.98, 2.59, PURPLE)

    block(s, 8.98, 2.28, 2.78, 0.62, "Cross Fusion Layer\n5 learned fusion weights", WHITE, PURPLE, 8.0, True)
    block(s, 8.98, 3.70, 2.78, 0.55, "Classifier\n1 x 256", WHITE, ORANGE, 8.0, True)
    block(s, 8.98, 5.05, 2.78, 0.55, "Purchase Probability", BLUE_SOFT, BLUE, 8.2, True)

    arrow(s, 2.02, 1.84, 2.02, 2.10, BLUE)
    arrow(s, 2.02, 3.88, 2.02, 4.18, ORANGE)
    arrow(s, 2.02, 4.58, 2.02, 4.95, GRAY)
    arrow(s, 2.02, 5.35, 2.02, 5.72, BLUE)
    arrow(s, 10.37, 2.90, 10.37, 3.70, ORANGE)
    arrow(s, 10.37, 4.25, 10.37, 5.05, BLUE)
    notes(s, "Describe the actual implementation architecture. Inputs are encoded, projected, and position-enriched before being processed by three parallel encoder-decoder Transformer channels. Their outputs feed the cross-fusion layer and classifier.")
    footer(s)


def paper_vs_ours_slide(prs):
    s = slide(prs)
    title(s, "Paper vs Our Implementation - Architecture Choices", "Implementation-level comparison")
    rows = [
        ("Embeddings", "Item, category, behaviour", "Item, category, action, hour", "Hour embedding added"),
        ("Position Encoding", "Position representation", "Sinusoidal PE", "Fixed, non-trainable"),
        ("Transformer", "Multi-channel Transformer", "3 encoder-decoder channels", "Implemented in PyTorch"),
        ("Cross Fusion", "Cross-channel fusion", "Parameter-free attention + 5 weights", "Fewer fusion params"),
        ("Attention", "Q/K/V matrices", "Packed in_proj_weight", "PyTorch storage detail"),
    ]
    add_table(s, 0.65, 1.25, 12.0, 4.85, ["Aspect", "Original Paper", "Our Model", "Difference"], rows, 8.6)
    block(s, 1.05, 6.35, 11.15, 0.34, "Core message: the trained model keeps the Mcformer backbone but includes practical implementation details visible in code/checkpoints.", GREEN_SOFT, GREEN, 8.0, True)
    notes(s, "Compare architecture-level choices. Emphasize that packed Q/K/V is a PyTorch storage detail, while hour embedding and sinusoidal PE are actual implementation choices.")
    footer(s)

    s = slide(prs)
    title(s, "Paper vs Our Implementation - Training and Checkpoints", "Implementation-level comparison")
    rows = [
        ("LayerNorm", "Transformer norms", "Transformer norms + checkpoint extras", "Extra norms in checkpoint"),
        ("Training", "Paper setup", "AdamW/BCE/mixed precision", "Hardware-optimized"),
        ("Checkpoint", "Paper model", "Saved bin-specific checkpoints", "Vocabulary varies by bin"),
        ("Advantage", "Strong architecture", "Reproducible implementation", "Auditable matrices"),
        ("Limitation", "Paper target only", "AUC below paper", "Needs tuning/data alignment"),
    ]
    add_table(s, 0.65, 1.25, 12.0, 4.85, ["Aspect", "Original Paper", "Our Model", "Difference"], rows, 8.6)
    block(s, 1.05, 6.35, 11.15, 0.34, "Core message: the implementation is reproducible and auditable, but exact paper parity depends on preprocessing, training budget, and checkpoint details.", BLUE_SOFT, BLUE, 8.0, True)
    notes(s, "Compare training and checkpoint-level differences. State limitations carefully without overclaiming.")
    footer(s)


def matrix_flow_slide(prs):
    s = slide(prs)
    title(s, "Matrix Flow Diagram", "Where each matrix is used in purchase prediction")
    left = [("User IDs", "Item Embedding\n602354 x 64\nTrainable: Yes"), ("Category IDs", "Category Embedding\n7061 x 64\nTrainable: Yes"), ("Behaviour", "Action Embedding\n7 x 64\nTrainable: Yes"), ("Hour", "Hour Embedding\n27 x 64\nTrainable: Yes")]
    for i, (src, mat) in enumerate(left):
        y = 1.20 + i * 1.05
        block(s, 0.65, y, 1.30, 0.42, src, BLUE_SOFT, BLUE, 7.6, True)
        arrow(s, 1.95, y + 0.21, 2.25, y + 0.21, BLUE)
        block(s, 2.25, y - 0.08, 2.0, 0.62, mat, ORANGE_SOFT, ORANGE, 7.0, True)
    chain = [("Projection Matrices\n3 x 256 x 129\nPurpose: align features", 4.9, 1.40, ORANGE), ("Transformer\nQ/K/V + WO\nPurpose: attention", 7.35, 1.40, PURPLE), ("Feed Forward\n1024x256 + 256x1024\nPurpose: nonlinear transform", 7.35, 3.15, PURPLE), ("Fusion Weights\n5 scalars\nPurpose: combine streams", 9.95, 2.20, GREEN), ("Classifier Matrix\n1 x 256\nPurpose: logit", 9.95, 3.85, ORANGE), ("Purchase Probability", 9.95, 5.25, BLUE)]
    for text, x, y, col in chain:
        fill = ORANGE_SOFT if col == ORANGE else PURPLE_SOFT if col == PURPLE else GREEN_SOFT if col == GREEN else BLUE_SOFT
        block(s, x, y, 2.05, 0.72, text, fill, col, 7.5, True)
    arrow(s, 4.25, 3.05, 4.9, 1.76, ORANGE)
    arrow(s, 6.95, 1.76, 7.35, 1.76, PURPLE)
    arrow(s, 8.38, 2.12, 8.38, 3.15, PURPLE)
    arrow(s, 9.40, 3.50, 9.95, 2.55, GREEN)
    arrow(s, 10.97, 2.92, 10.97, 3.85, ORANGE)
    arrow(s, 10.97, 4.57, 10.97, 5.25, BLUE)
    notes(s, "Trace the matrix flow from raw IDs to purchase probability. Emphasize that embeddings dominate parameters, while classifier and fusion are small but important decision layers.")
    footer(s)


def parameter_analysis_slide(prs):
    s = slide(prs)
    title(s, "Parameter Analysis", "Audit summary for the 5-20 checkpoint")
    block(s, 0.55, 1.10, 2.5, 0.72, "Total Parameters\n≈ 50.16 Million", BLUE_SOFT, BLUE, 12, True)
    block(s, 3.25, 1.10, 2.5, 0.72, "Largest Matrix\nItem Embedding", ORANGE_SOFT, ORANGE, 12, True)
    block(s, 5.95, 1.10, 2.5, 0.72, "Item Embedding\n≈ 38.5M / 77%", ORANGE_SOFT, ORANGE, 12, True)
    block(s, 8.65, 1.10, 2.5, 0.72, "Fusion + Classifier\n< 0.001%", GREEN_SOFT, GREEN, 12, True)
    chart_data = CategoryChartData()
    chart_data.categories = ["Item Emb", "Item TF", "Cat TF", "Action TF", "Cat Emb", "Other"]
    chart_data.add_series("Parameters (%)", (76.85, 7.35, 7.35, 7.35, 0.90, 0.20))
    chart = s.shapes.add_chart(XL_CHART_TYPE.PIE, Inches(0.75), Inches(2.25), Inches(4.3), Inches(3.45), chart_data).chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.RIGHT
    rows = [
        ("item_emb", "38,550,656", "76.849%"),
        ("item_tf", "3,686,400", "7.349%"),
        ("cate_tf", "3,686,400", "7.349%"),
        ("action_tf", "3,686,400", "7.349%"),
        ("cate_emb", "451,904", "0.901%"),
        ("projection layers", "99,840", "0.199%"),
        ("fusion + classifier", "262", "~0.001%"),
    ]
    add_table(s, 5.45, 2.15, 6.95, 3.9, ["Module", "Parameters", "Share"], rows, 8.0)
    notes(s, "Present the key audit finding: most parameters are in the item embedding matrix, while fusion and classifier are tiny. This helps explain memory and training cost.")
    footer(s)


def training_pipeline_slide(prs):
    s = slide(prs)
    title(s, "Training Pipeline", "Taobao UserBehavior to Mcformer checkpoint")
    steps = ["Dataset\nTaobao UserBehavior\n100M+ interactions", "Preprocessing\nID mapping + sorting", "Sequence Construction\nbehaviour subsequences", "Train/Val/Test Split\n70/20/10", "Mcformer Training\nAdamW + BCE", "Checkpoint\nbest model per bin", "Evaluation\nAccuracy/F1/AUC"]
    xs = [0.4, 2.15, 3.9, 5.65, 7.4, 9.15, 10.9]
    for i, (x, txt) in enumerate(zip(xs, steps)):
        col = BLUE if i < 4 else GREEN if i < 6 else ORANGE
        fill = BLUE_SOFT if i < 4 else GREEN_SOFT if i < 6 else ORANGE_SOFT
        block(s, x, 2.45, 1.35, 1.05, txt, fill, col, 7.2, True)
        if i < len(xs) - 1:
            arrow(s, x + 1.35, 2.98, xs[i + 1], 2.98, GRAY)
    details = [("GPU", "Tesla T4"), ("Optimizer", "AdamW"), ("Loss", "Binary Cross Entropy"), ("Precision", "Mixed Precision"), ("Training Time", "≈ 3.31 Hours")]
    for i, (k, v) in enumerate(details):
        block(s, 1.1 + i * 2.25, 4.75, 1.85, 0.55, f"{k}\n{v}", WHITE, BLUE, 8.0, True)
    notes(s, "Explain the end-to-end training process. Mention the dataset, preprocessing, sequence construction, split, optimizer, loss, GPU, and training time.")
    footer(s)


def results_slide(prs):
    s = slide(prs)
    title(s, "Experimental Results", "Part 1: Mcformer purchase prediction")
    bins = ["5-20", "20-40", "40-60", "60-80", "80-100", "100-120"]
    acc = [0.7571, 0.6967, 0.7245, 0.7206, 0.6920, 0.6896]
    f1 = [0.8394, 0.7488, 0.7745, 0.7538, 0.7328, 0.6977]
    auc = [0.7582, 0.7646, 0.7891, 0.7956, 0.7722, 0.7643]
    rows = [(b, "Not Reported", f"{a:.4f}", f"{f:.4f}", f"{u:.4f}") for b, a, f, u in zip(bins, acc, f1, auc)]
    add_table(s, 0.45, 1.15, 5.55, 3.0, ["Bin", "Original Paper", "Accuracy", "F1", "AUC"], rows, 7.4)
    chart_data = CategoryChartData()
    chart_data.categories = bins
    chart_data.add_series("AUC", auc)
    chart = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(6.35), Inches(1.15), Inches(5.8), Inches(2.65), chart_data).chart
    chart.has_legend = False
    line_data = CategoryChartData()
    line_data.categories = bins
    line_data.add_series("Accuracy", acc)
    line_data.add_series("F1", f1)
    line_data.add_series("AUC", auc)
    chart2 = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(1.05), Inches(4.65), Inches(10.9), Inches(1.85), line_data).chart
    chart2.has_legend = True
    chart2.legend.position = XL_LEGEND_POSITION.BOTTOM
    block(s, 6.6, 4.05, 4.9, 0.38, "Average AUC ≈ 0.774 | Best AUC = 0.7956 for 60-80 bin | Training Time ≈ 3.31 Hours", GREEN_SOFT, GREEN, 8.3, True)
    notes(s, "Present reported results only. Do not invent original paper metrics. Highlight average AUC and best-performing sequence-length bin.")
    footer(s)


def discussion_slide(prs):
    s = slide(prs)
    title(s, "Performance Discussion", "Strengths, weaknesses, and reasonable explanations")
    cards = [
        ("Strengths", "Successful reproduction pipeline\nAverage AUC ≈ 0.774\nBest AUC 0.7956"),
        ("Weaknesses", "Lower than paper benchmark\nSensitive to binning and preprocessing\nLarge embedding memory cost"),
        ("Possible Reasons", "Dataset sampling differences\nHyperparameter differences\nHardware/training constraints"),
        ("Practical Learning", "Implementation is auditable\nMatrices identified\nExtension can use frozen Mcformer"),
    ]
    for i, (h, b) in enumerate(cards):
        x = 0.85 + (i % 2) * 6.1
        y = 1.45 + (i // 2) * 2.35
        block(s, x, y, 5.15, 1.55, f"{h}\n\n{b}", BLUE_SOFT if i < 2 else GREEN_SOFT, BLUE if i < 2 else GREEN, 9.0, True)
    notes(s, "Discuss results carefully. Keep explanations reasonable: preprocessing, hyperparameters, sampling, and hardware can affect reproduction performance.")
    footer(s)


def extension_slide(prs):
    s = slide(prs)
    title(s, "Our Proposed Extension", "Complaint Intelligence Layer + Retrieval-Augmented Generation")
    panel(s, 0.45, 1.05, 2.7, 5.75, "Original Paper", BLUE_SOFT, BLUE)
    panel(s, 3.45, 1.05, 4.0, 5.75, "Our Contribution", GREEN_SOFT, GREEN)
    panel(s, 7.75, 1.05, 4.8, 5.75, "RAG + Response", ORANGE_SOFT, ORANGE)
    for y, txt in [(1.55, "User Behaviour"), (2.45, "Mcformer"), (3.35, "Purchase Probability")]:
        block(s, 0.85, y, 1.9, 0.5, txt, WHITE, BLUE, 8.2, True)
    arrow(s, 1.8, 2.05, 1.8, 2.45, BLUE)
    arrow(s, 1.8, 2.95, 1.8, 3.35, BLUE)
    block(s, 3.95, 1.55, 2.95, 2.6, "Complaint Intelligence Layer\n\nComplaint Propensity\nComplaint Detection\nSeverity Prediction\nPriority Assignment\nResolution Recommendation", WHITE, GREEN, 8.0, True)
    arrow(s, 2.75, 3.60, 3.95, 2.85, GREEN)
    for y, txt in [(1.55, "Embedding Model"), (2.45, "Vector Database\nFAISS"), (3.35, "Top-k Retrieval"), (4.25, "Prompt Construction"), (5.15, "Large Language Model"), (6.05, "Automated Response")]:
        block(s, 8.35, y, 2.8, 0.5, txt, WHITE, ORANGE if y < 4.0 else GREEN, 8.0, True)
    arrow(s, 6.90, 2.85, 8.35, 1.80, GREEN)
    for y in [2.05, 2.95, 3.85, 4.75, 5.65]:
        arrow(s, 9.75, y, 9.75, y + 0.40, ORANGE)
    notes(s, "Introduce the main contribution. Mcformer stays unchanged. Its purchase probability becomes a behavioural input to complaint intelligence, which then connects to retrieval and response generation.")
    footer(s)


def complaint_layer_slide(prs):
    s = slide(prs)
    title(s, "Complaint Intelligence Layer", "Behaviour-aware post-Mcformer customer friction modelling")
    modules = [
        ("Complaint Mapping", "Maps behavioural/session features to complaint risk."),
        ("Complaint Propensity", "Predicts likelihood of customer friction."),
        ("Complaint Severity", "Classifies Low / Medium / High severity."),
        ("Resolution Recommendation", "Suggests self-service, chat, refund, escalation, or incentive."),
        ("Historical Complaint Search", "Connects predictions to similar historical cases."),
    ]
    for i, (h, b) in enumerate(modules):
        x = 0.7 + (i % 3) * 4.05
        y = 1.35 + (i // 3) * 2.2
        block(s, x, y, 3.35, 1.35, f"{h}\n\n{b}", GREEN_SOFT, GREEN, 8.5, True)
    block(s, 3.5, 6.0, 6.2, 0.45, "Independent of Mcformer training: operates after frozen Mcformer inference", BLUE_SOFT, BLUE, 8.7, True)
    notes(s, "Explain that the complaint layer is a post-hoc supervised module. It does not modify the original Mcformer architecture or loss.")
    footer(s)


def rag_slide(prs):
    s = slide(prs)
    title(s, "Retrieval-Augmented Generation (RAG)", "Grounding customer responses in similar historical complaint cases")
    steps = ["Complaint", "Embedding Model", "Vector Database", "Top-k Similar Complaints", "Historical Resolution", "Prompt Construction", "LLM", "Automated Response"]
    xs = [0.45, 1.95, 3.45, 4.95, 6.45, 7.95, 9.45, 10.95]
    for i, (x, txt) in enumerate(zip(xs, steps)):
        col = TEAL if i < 5 else GREEN
        fill = TEAL_SOFT if i < 5 else GREEN_SOFT
        block(s, x, 2.55, 1.15, 0.92, txt, fill, col, 7.1, True)
        if i < len(xs) - 1:
            arrow(s, x + 1.15, 3.01, xs[i + 1], 3.01, col)
    block(s, 1.2, 4.55, 10.8, 0.72, "RAG role: retrieve evidence first, then generate a concise support response grounded in historical cases. This reduces unsupported policy hallucination.", GREEN_SOFT, GREEN, 9.0, True)
    notes(s, "Explain each RAG block. The vector database retrieves similar cases and resolutions; the LLM uses retrieved evidence to construct a professional response.")
    footer(s)


def part2_metrics_slide(prs):
    s = slide(prs)
    title(s, "Part 2 Metrics - Complaint Intelligence", "Current supervised evaluation status")
    rows = [
        ("Complaint Detection Accuracy", "1.0000", "Evaluated on 109-row holdout"),
        ("Complaint Classification Precision", "1.0000", "Evaluated on 109-row holdout"),
        ("Complaint Classification Recall", "1.0000", "Evaluated on 109-row holdout"),
        ("Complaint Classification F1", "1.0000", "Evaluated on 109-row holdout"),
        ("Severity Prediction Accuracy", "0.8532", "Evaluated on labelled holdout rows"),
        ("Resolution Recommendation Accuracy", "0.2857", "Complaint rows only"),
        ("Average Complaint Prediction Time", "≈ 8.28 ms", "Local offline timing"),
    ]
    add_table(s, 0.85, 1.25, 11.65, 4.8, ["Metric", "Current Result", "Status / Basis"], rows, 8.2)
    block(s, 1.1, 6.25, 11.1, 0.42, "Interpretation: complaint detection is strong on the current small dataset; resolution recommendation needs more labelled cases.", GREEN_SOFT, GREEN, 8.4, True)
    notes(s, "Report supervised complaint-layer status. Point out that perfect detection should be interpreted cautiously because the dataset is small and synthetic/limited, while resolution recommendation is much weaker.")
    footer(s)

    s = slide(prs)
    title(s, "Part 2 Metrics - RAG and Response Generation", "Current retrieval and generation evaluation status")
    rows = [
        ("Precision@3", "0.3424", "Relevant = same resolution type"),
        ("Recall@3", "0.0334", "Leave-one-out retrieval"),
        ("MRR@3", "0.4712", "Leave-one-out retrieval"),
        ("NDCG@3", "0.3392", "Leave-one-out retrieval"),
        ("BLEU-1", "0.0858", "Proxy vs historical resolution text"),
        ("ROUGE-L", "0.1108", "Proxy vs historical resolution text"),
        ("Average Retrieval Time", "≈ 0.003 ms", "Local ranking timing"),
        ("Average Template Generation Time", "≈ 0.002 ms", "Offline template timing"),
    ]
    add_table(s, 0.85, 1.25, 11.65, 4.8, ["Metric", "Current Result", "Status / Basis"], rows, 8.2)
    block(s, 1.1, 6.25, 11.1, 0.42, "Interpretation: retrieval is operational but relevance can improve; BLEU/ROUGE are only proxy scores, not final LLM quality.", ORANGE_SOFT, ORANGE, 8.2, True)
    notes(s, "Report RAG and generation status. Explain that retrieval relevance is measured by matching resolution type, and BLEU/ROUGE are proxies against historical resolution text.")
    footer(s)

    s = slide(prs)
    title(s, "Part 2 Metrics - Pending Human or LLM Judge Evaluation", "Metrics requiring semantic or policy-grounding assessment")
    rows = [
        ("BERTScore", "Pending", "Requires BERTScore/evaluator setup"),
        ("Hallucination Rate", "Pending", "Requires human/LLM grounding judge"),
        ("Faithfulness", "Pending", "Requires evidence-grounding rubric"),
        ("Response Relevance", "Pending", "Requires human/LLM relevance rubric"),
    ]
    add_table(s, 1.25, 1.55, 10.85, 3.3, ["Metric", "Current Result", "Status / Basis"], rows, 9.0)
    block(s, 1.3, 5.65, 10.75, 0.70, "Next step: define a response-quality rubric, use retrieved evidence as ground truth, and evaluate LLM responses with human or calibrated LLM judges.", GREEN_SOFT, GREEN, 9.0, True)
    notes(s, "Clarify which metrics remain pending and why. These cannot be responsibly reported without a semantic evaluator or human annotation protocol.")
    footer(s)


def future_work_slide(prs):
    s = slide(prs)
    title(s, "Future Work", "Next research and engineering directions")
    items = ["Improve AUC", "Fine Tune Fusion", "Real Complaint Dataset", "Knowledge Graph", "Graph Neural Networks", "Better Retrieval", "Multi-modal Customer Analytics"]
    for i, item in enumerate(items):
        x = 0.9 + (i % 4) * 3.0
        y = 1.45 + (i // 4) * 2.0
        block(s, x, y, 2.35, 1.1, item, ORANGE_SOFT if i < 2 else GREEN_SOFT, ORANGE if i < 2 else GREEN, 9.2, True)
    notes(s, "Discuss practical future directions: improving Mcformer performance, strengthening the fusion mechanism, collecting real complaint data, and expanding retrieval with knowledge graphs or graph neural networks.")
    footer(s)


def conclusion_slide(prs):
    s = slide(prs)
    title(s, "Conclusion", "Summary of progress and contribution")
    points = [
        "Successfully reproduced and trained Mcformer.",
        "Analysed implementation architecture and trainable matrices.",
        "Compared original paper vs actual implementation.",
        "Achieved average AUC ≈ 0.774.",
        "Designed Complaint Intelligence Layer.",
        "Designed RAG-based support response extension.",
        "Part 2 has initial metrics; semantic response-quality evaluation remains future work.",
    ]
    for i, p in enumerate(points):
        block(s, 1.1, 1.18 + i * 0.72, 11.0, 0.44, p, BLUE_SOFT if i < 4 else GREEN_SOFT, BLUE if i < 4 else GREEN, 8.8, True)
    notes(s, "Close by connecting progress to contribution. The project preserves Mcformer while extending its usefulness beyond purchase prediction into complaint intelligence and customer support automation.")
    footer(s)


def references_slide(prs):
    s = slide(prs)
    title(s, "References", "Key papers, libraries, and systems")
    refs = [
        "Feng & Liu, 'Next, browse or purchase - A sequential and interpretable deep learning approach for predicting customer purchase intention', Information Sciences, 2026.",
        "Vaswani et al., 'Attention Is All You Need', NeurIPS, 2017.",
        "Lewis et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks', NeurIPS, 2020.",
        "PyTorch Documentation: TransformerEncoderLayer, TransformerDecoderLayer, MultiheadAttention.",
        "Reimers & Gurevych, Sentence-BERT / Sentence Transformers.",
        "Johnson, Douze, and Jégou, FAISS: A Library for Efficient Similarity Search.",
    ]
    for i, ref in enumerate(refs):
        block(s, 0.75, 1.15 + i * 0.82, 11.8, 0.50, ref, WHITE, BLUE if i < 4 else GREEN, 7.8)
    notes(s, "Use this slide to credit the original Mcformer paper, Transformer foundation, RAG method, and key implementation libraries.")
    footer(s)


def main():
    prs = prs_setup()
    title_slide(prs)
    agenda_slide(prs)
    problem_slide(prs)
    original_paper_slide(prs)
    original_arch_slide(prs)
    matrix_original_slide(prs)
    implementation_slide(prs)
    our_arch_slide(prs)
    paper_vs_ours_slide(prs)
    matrix_flow_slide(prs)
    parameter_analysis_slide(prs)
    training_pipeline_slide(prs)
    results_slide(prs)
    discussion_slide(prs)
    extension_slide(prs)
    complaint_layer_slide(prs)
    rag_slide(prs)
    part2_metrics_slide(prs)
    future_work_slide(prs)
    conclusion_slide(prs)
    references_slide(prs)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
