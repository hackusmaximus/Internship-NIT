from pptx import Presentation
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


OUT = "mcformer_architecture_diagrams.pptx"

NAVY = RGBColor(18, 42, 72)
BLUE = RGBColor(43, 111, 201)
BLUE_SOFT = RGBColor(229, 240, 255)
GREEN = RGBColor(34, 153, 99)
GREEN_SOFT = RGBColor(229, 248, 238)
ORANGE = RGBColor(236, 153, 60)
ORANGE_SOFT = RGBColor(255, 245, 231)
PURPLE = RGBColor(112, 80, 190)
PURPLE_SOFT = RGBColor(242, 238, 253)
TEAL = RGBColor(31, 158, 166)
TEAL_SOFT = RGBColor(228, 247, 249)
GRAY = RGBColor(104, 116, 132)
GRAY_SOFT = RGBColor(246, 248, 251)
WHITE = RGBColor(255, 255, 255)
BLACK = RGBColor(32, 38, 46)
RED = RGBColor(190, 70, 70)


def prs_setup():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def add_slide(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(250, 252, 255)
    return slide


def set_run(run, size=10, bold=False, color=BLACK):
    run.font.name = "Aptos"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def format_shape_text(shape, size=10, bold=False, color=BLACK, align=PP_ALIGN.CENTER):
    text = shape.text
    tf = shape.text_frame
    tf.clear()
    tf.margin_left = Inches(0.07)
    tf.margin_right = Inches(0.07)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run(r, size=size, bold=bold, color=color)


def textbox(slide, x, y, w, h, text, size=10, bold=False, color=BLACK, align=PP_ALIGN.LEFT):
    s = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = s.text_frame
    tf.clear()
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run(r, size=size, bold=bold, color=color)
    return s


def title(slide, text, subtitle):
    textbox(slide, 0.38, 0.18, 12.2, 0.36, text, size=20, bold=True, color=NAVY)
    textbox(slide, 0.40, 0.55, 12.2, 0.22, subtitle, size=9.2, color=GRAY)
    line(slide, 0.38, 0.84, 12.95, 0.84, RGBColor(221, 228, 238), 1)


def block(slide, x, y, w, h, text, fill=WHITE, stroke=BLUE, font=9.5, bold=False, color=BLACK):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = stroke
    s.line.width = Pt(1.3)
    s.text = text
    format_shape_text(s, size=font, bold=bold, color=color)
    return s


def capsule(slide, x, y, w, h, text, fill, font=9.5):
    return block(slide, x, y, w, h, text, fill=fill, stroke=fill, font=font, bold=True, color=WHITE)


def panel(slide, x, y, w, h, title_text, fill, stroke):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = stroke
    s.line.width = Pt(1)
    textbox(slide, x + 0.18, y + 0.12, w - 0.35, 0.25, title_text, size=10.5, bold=True, color=stroke)
    return s


def matrix_tag(slide, x, y, text, w=1.12):
    return block(slide, x, y, w, 0.30, text, fill=ORANGE_SOFT, stroke=ORANGE, font=7.4, bold=True)


def icon_circle(slide, x, y, text, fill):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.34), Inches(0.34))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = fill
    s.text = text
    format_shape_text(s, size=8, bold=True, color=WHITE)
    return s


def arrow(slide, x1, y1, x2, y2, color=GRAY, width=1.3):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    c.line.end_arrowhead = True
    return c


def line(slide, x1, y1, x2, y2, color=GRAY, width=1):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    return c


def legend(slide):
    y = 7.08
    items = [("Unchanged Mcformer", BLUE), ("Project addition", GREEN), ("Trainable matrix", ORANGE), ("Fixed/buffer", GRAY)]
    x = 0.42
    for label, color in items:
        slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(0.22), Inches(0.12)).fill.solid()
        slide.shapes[-1].fill.fore_color.rgb = color
        slide.shapes[-1].line.color.rgb = color
        textbox(slide, x + 0.28, y - 0.045, 2.2, 0.22, label, size=7.4, color=GRAY)
        x += 2.08


def slide_original(prs):
    s = add_slide(prs)
    title(s, "1. Original Mcformer Paper Architecture", "High-level paper architecture: embeddings, multi-channel Transformers, fusion, classifier, and purchase probability.")

    panel(s, 0.38, 1.0, 2.75, 5.72, "Input + Embeddings", BLUE_SOFT, BLUE)
    panel(s, 3.45, 1.0, 5.1, 5.72, "Multi-Channel Transformer Representation", PURPLE_SOFT, PURPLE)
    panel(s, 8.9, 1.0, 3.95, 5.72, "Fusion + Prediction", ORANGE_SOFT, ORANGE)

    block(s, 0.82, 1.52, 1.85, 0.50, "User Behaviour\nSequence", BLUE_SOFT, BLUE, bold=True)
    arrow(s, 1.75, 2.02, 1.75, 2.34, BLUE)
    block(s, 0.70, 2.34, 2.10, 0.46, "Embedding Layer", WHITE, BLUE, bold=True)
    embs = [("Item", "E_item"), ("Category", "E_cat"), ("Behaviour", "E_beh"), ("Position", "PE")]
    for i, (name, tag) in enumerate(embs):
        y = 3.03 + i * 0.54
        block(s, 0.58, y, 1.36, 0.38, name, WHITE, BLUE, font=8.2)
        matrix_tag(s, 2.02, y + 0.04, tag, w=0.68)

    block(s, 4.45, 1.43, 3.1, 0.52, "Multi-Channel Representation", WHITE, PURPLE, bold=True)
    arrow(s, 2.80, 2.57, 4.45, 1.70, BLUE)

    channels = [("Item\nTransformer", 3.85), ("Category\nTransformer", 5.42), ("Behaviour\nTransformer", 6.99)]
    for label, x in channels:
        block(s, x, 2.35, 1.2, 1.28, label, WHITE, PURPLE, font=8.3, bold=True)
        matrix_tag(s, x + 0.08, 3.80, "Q/K/V", 1.04)
        matrix_tag(s, x + 0.08, 4.15, "WO", 1.04)
        matrix_tag(s, x + 0.08, 4.50, "FFN", 1.04)
        arrow(s, 6.0, 1.95, x + 0.60, 2.35, PURPLE)

    block(s, 9.55, 1.62, 2.50, 0.66, "Cross Fusion Layer", WHITE, PURPLE, bold=True)
    matrix_tag(s, 10.22, 2.48, "Fusion Layer", 1.18)
    block(s, 9.55, 3.15, 2.50, 0.56, "Fully Connected Layer", WHITE, ORANGE, bold=True)
    matrix_tag(s, 10.22, 3.90, "W_cls", 1.18)
    block(s, 9.78, 4.62, 2.04, 0.48, "Sigmoid", WHITE, BLUE, bold=True)
    block(s, 9.55, 5.65, 2.50, 0.58, "Purchase Probability", BLUE_SOFT, BLUE, bold=True)

    for _, x in channels:
        arrow(s, x + 0.60, 3.63, 9.55, 1.95, PURPLE)
    arrow(s, 10.80, 2.28, 10.80, 3.15, ORANGE)
    arrow(s, 10.80, 3.71, 10.80, 4.62, ORANGE)
    arrow(s, 10.80, 5.10, 10.80, 5.65, BLUE)

    block(s, 3.78, 5.45, 4.4, 0.78, "Key idea: three behaviour streams are encoded separately, then fused before binary purchase prediction.", WHITE, GRAY, font=8.6)
    legend(s)


def slide_implementation(prs):
    s = add_slide(prs)
    title(s, "2. Our Trained Mcformer Implementation", "Actual implementation/checkpoint audit: extra time embedding, sinusoidal positions, packed attention matrices, and learned scalar fusion.")

    panel(s, 0.35, 1.02, 3.15, 5.72, "Feature Construction", BLUE_SOFT, BLUE)
    panel(s, 3.82, 1.02, 5.38, 5.72, "Three Parallel Transformer Channels", PURPLE_SOFT, PURPLE)
    panel(s, 9.52, 1.02, 3.35, 5.72, "Prediction Head", ORANGE_SOFT, ORANGE)

    block(s, 0.82, 1.42, 2.05, 0.45, "User Behaviour", BLUE_SOFT, BLUE, bold=True)
    arrow(s, 1.84, 1.87, 1.84, 2.15, BLUE)
    block(s, 0.62, 2.15, 2.48, 0.44, "Embeddings", WHITE, BLUE, bold=True)
    rows = [
        ("Item", "602354 x 64"),
        ("Category", "7061 x 64"),
        ("Action", "7 x 64"),
        ("Hour", "27 x 64"),
    ]
    for i, (name, shp) in enumerate(rows):
        y = 2.86 + i * 0.45
        block(s, 0.60, y, 1.18, 0.32, name, WHITE, BLUE, font=7.7)
        matrix_tag(s, 1.90, y + 0.01, shp, 1.00)

    block(s, 0.62, 4.95, 2.48, 0.45, "Projection Layers", WHITE, ORANGE, bold=True)
    matrix_tag(s, 1.10, 5.55, "3 x 256 x 129", 1.46)
    block(s, 0.62, 6.05, 2.48, 0.42, "Sinusoidal Position Encoding", GRAY_SOFT, GRAY, font=8.0, bold=True)

    chans = [("Item", 4.15), ("Category", 5.92), ("Action", 7.69)]
    for idx, (name, x) in enumerate(chans, 1):
        icon_circle(s, x + 0.48, 1.45, str(idx), PURPLE)
        block(s, x, 1.88, 1.35, 0.48, f"{name}\nTransformer", WHITE, PURPLE, font=8.3, bold=True)
        block(s, x, 2.68, 1.35, 0.44, "Encoder", WHITE, PURPLE, font=7.8)
        block(s, x, 3.25, 1.35, 0.44, "Decoder", WHITE, PURPLE, font=7.8)
        block(s, x, 3.95, 1.35, 0.88, "Self Attention\nCross Attention\nFFN\nLayerNorm\nResidual", WHITE, PURPLE, font=7.1)
        matrix_tag(s, x + 0.05, 5.10, "Packed Q/K/V", 1.25)
        matrix_tag(s, x + 0.05, 5.47, "WO + FFN", 1.25)
        arrow(s, 3.10, 5.18, x + 0.67, 1.88, PURPLE)

    block(s, 10.05, 1.70, 2.30, 0.64, "Cross Fusion", WHITE, PURPLE, bold=True)
    matrix_tag(s, 10.49, 2.55, "5 learned weights", 1.42)
    block(s, 10.05, 3.36, 2.30, 0.56, "Classifier", WHITE, ORANGE, bold=True)
    matrix_tag(s, 10.55, 4.12, "1 x 256", 1.30)
    block(s, 10.05, 5.05, 2.30, 0.56, "Purchase Probability", BLUE_SOFT, BLUE, bold=True)

    for _, x in chans:
        arrow(s, x + 0.67, 4.83, 10.05, 2.02, PURPLE)
    arrow(s, 11.20, 2.34, 11.20, 3.36, ORANGE)
    arrow(s, 11.20, 3.92, 11.20, 5.05, BLUE)

    block(s, 3.98, 6.05, 5.0, 0.46, "Implementation differences: Hour Embedding + Sinusoidal PE + Packed Q/K/V + Parameter-free Fusion Attention + Extra LayerNorm in checkpoints", GREEN_SOFT, GREEN, font=7.6, bold=True)
    legend(s)


def slide_final(prs):
    s = add_slide(prs)
    title(s, "3. Proposed Final Architecture: Mcformer + Complaint Intelligence + RAG", "Main project novelty: purchase intent becomes a behavioural signal for complaint severity, resolution recommendation, retrieval, and response generation.")

    panel(s, 0.42, 1.02, 3.0, 5.72, "Purchase Intent Backbone", BLUE_SOFT, BLUE)
    panel(s, 3.72, 1.02, 3.55, 5.72, "Complaint Intelligence", GREEN_SOFT, GREEN)
    panel(s, 7.58, 1.02, 2.35, 5.72, "Retrieval", TEAL_SOFT, TEAL)
    panel(s, 10.25, 1.02, 2.65, 5.72, "Generation", GREEN_SOFT, GREEN)

    block(s, 0.92, 1.52, 1.95, 0.48, "User Behaviour", BLUE_SOFT, BLUE, bold=True)
    block(s, 0.92, 2.45, 1.95, 0.66, "Mcformer\nPurchase Prediction", BLUE_SOFT, BLUE, bold=True)
    block(s, 0.92, 3.60, 1.95, 0.50, "Purchase Probability", BLUE_SOFT, BLUE, font=8.8, bold=True)
    arrow(s, 1.90, 2.00, 1.90, 2.45, BLUE)
    arrow(s, 1.90, 3.11, 1.90, 3.60, BLUE)

    block(s, 4.08, 1.48, 2.85, 3.38, "Complaint Intelligence Layer\n\nComplaint Mapping\nComplaint Propensity\nSeverity Prediction\nResolution Prediction\nPriority Assignment", WHITE, GREEN, font=9.0, bold=True)
    arrow(s, 2.87, 3.85, 4.08, 3.15, GREEN)
    block(s, 4.25, 5.55, 2.48, 0.48, "Severity + Resolution + ETA", GREEN_SOFT, GREEN, font=8.5, bold=True)
    arrow(s, 5.50, 4.86, 5.50, 5.55, GREEN)

    block(s, 7.88, 1.45, 1.75, 0.52, "Embedding\nModel", WHITE, TEAL, bold=True)
    block(s, 7.88, 2.55, 1.75, 0.52, "Vector DB\nFAISS", WHITE, TEAL, bold=True)
    block(s, 7.78, 3.65, 1.95, 1.10, "Retrieve\nSimilar Complaints\nResolutions\nHistorical Cases", WHITE, TEAL, font=7.8, bold=True)
    arrow(s, 6.93, 3.12, 7.88, 1.72, TEAL)
    arrow(s, 8.76, 1.97, 8.76, 2.55, TEAL)
    arrow(s, 8.76, 3.07, 8.76, 3.65, TEAL)

    block(s, 10.55, 1.58, 2.03, 0.58, "Prompt\nConstruction", WHITE, GREEN, bold=True)
    block(s, 10.55, 2.78, 2.03, 0.58, "Large Language\nModel", WHITE, GREEN, bold=True)
    block(s, 10.55, 3.98, 2.03, 0.66, "Automated Customer\nResponse", WHITE, GREEN, font=8.8, bold=True)
    block(s, 10.55, 5.35, 2.03, 0.46, "Customer", BLUE_SOFT, BLUE, bold=True)
    arrow(s, 9.73, 4.20, 10.55, 1.87, GREEN)
    arrow(s, 11.57, 2.16, 11.57, 2.78, GREEN)
    arrow(s, 11.57, 3.36, 11.57, 3.98, GREEN)
    arrow(s, 11.57, 4.64, 11.57, 5.35, BLUE)

    block(s, 0.75, 5.60, 2.35, 0.55, "Mcformer remains\nunchanged", WHITE, BLUE, font=8.1, bold=True)
    block(s, 3.95, 6.15, 8.5, 0.38, "Novelty: behavioural-aware complaint prediction + FAISS retrieval + evidence-grounded customer response generation", GREEN, GREEN, font=8.3, bold=True, color=WHITE)
    legend(s)


def slide_comparison(prs):
    s = add_slide(prs)
    title(s, "4. Side-by-Side Architecture Comparison", "A defense-friendly view of what stayed unchanged and what the proposed system adds.")

    cols = [
        ("Original Paper", BLUE, BLUE_SOFT, ["Mcformer", "Embedding Matrices", "Multi-Channel Transformers", "Q/K/V Attention", "Cross Fusion", "Classifier + Sigmoid"]),
        ("Our Model", PURPLE, PURPLE_SOFT, ["Mcformer Implementation", "Item/Category/Action/Hour Embeddings", "Projection Layers", "Sinusoidal PE", "Packed Q/K/V", "Checkpoint LayerNorm"]),
        ("Proposed Final Model", GREEN, GREEN_SOFT, ["Mcformer + Complaint Intelligence + RAG", "Complaint Propensity", "Severity Prediction", "Resolution Recommendation", "FAISS Retrieval", "LLM Response"]),
    ]
    xs = [0.65, 4.55, 8.45]
    for x, (head, color, fill, items) in zip(xs, cols):
        panel(s, x, 1.08, 3.25, 5.65, head, fill, color)
        block(s, x + 0.30, 1.62, 2.65, 0.62, items[0], WHITE, color, font=9, bold=True)
        for i, item in enumerate(items[1:]):
            block(s, x + 0.30, 2.52 + i * 0.62, 2.65, 0.42, item, WHITE, color, font=8.4)

    arrow(s, 3.90, 3.72, 4.55, 3.72, GRAY)
    arrow(s, 7.80, 3.72, 8.45, 3.72, GRAY)
    block(s, 0.90, 6.35, 11.55, 0.30, "Blue/Purple = Mcformer lineage | Green = proposed contribution beyond purchase prediction", GREEN_SOFT, GREEN, font=8.3, bold=True)
    legend(s)


def slide_matrix_flow(prs):
    s = add_slide(prs)
    title(s, "5. Matrix Flow Diagram", "Where each matrix is used; shapes and percentages shown for the audited 5_20 checkpoint.")

    panel(s, 0.38, 1.02, 3.75, 5.75, "Input ID to Embedding Matrix", BLUE_SOFT, BLUE)
    rows = [
        ("User/Item IDs", "Item Embedding\n602354 x 64\nTrainable: Yes\n76.849%"),
        ("Category IDs", "Category Embedding\n7061 x 64\nTrainable: Yes\n0.901%"),
        ("Behaviour", "Action Embedding\n7 x 64\nTrainable: Yes\n0.001%"),
        ("Hour", "Hour Embedding\n27 x 64\nTrainable: Yes\n0.003%"),
    ]
    for i, (inp, mat) in enumerate(rows):
        y = 1.58 + i * 1.04
        block(s, 0.70, y, 1.25, 0.44, inp, WHITE, BLUE, font=7.7, bold=True)
        arrow(s, 1.95, y + 0.22, 2.18, y + 0.22, BLUE)
        block(s, 2.18, y - 0.08, 1.55, 0.62, mat, ORANGE_SOFT, ORANGE, font=6.9, bold=True)

    panel(s, 4.45, 1.02, 2.55, 5.75, "Projection + Position", ORANGE_SOFT, ORANGE)
    block(s, 4.75, 1.85, 1.95, 0.72, "Projection Matrices\n3 x 256 x 129\nTrainable: Yes\n~0.197%", WHITE, ORANGE, font=7.6, bold=True)
    block(s, 4.75, 3.18, 1.95, 0.72, "Sinusoidal PE\n1 x 20 x 256\nTrainable: No\n0%", GRAY_SOFT, GRAY, font=7.6, bold=True)
    arrow(s, 3.73, 3.15, 4.75, 2.20, ORANGE)

    panel(s, 7.35, 1.02, 2.35, 5.75, "Transformer Matrices", PURPLE_SOFT, PURPLE)
    mats = ["Q Matrix\npacked", "K Matrix\npacked", "V Matrix\npacked", "Output WO\n256 x 256", "FFN\n1024x256\n256x1024"]
    for i, m in enumerate(mats):
        block(s, 7.72, 1.62 + i * 0.78, 1.60, 0.50, m, WHITE, PURPLE, font=7.1, bold=True)
    block(s, 7.55, 5.85, 1.95, 0.42, "All trainable", PURPLE, PURPLE, font=8, bold=True, color=WHITE)
    arrow(s, 6.70, 3.54, 7.35, 3.25, PURPLE)

    panel(s, 10.12, 1.02, 2.82, 5.75, "Fusion + Prediction", GREEN_SOFT, GREEN)
    block(s, 10.48, 1.80, 2.05, 0.68, "Cross Fusion Weights\n5 scalars\nTrainable: Yes\n~0.00001%", WHITE, GREEN, font=7.6, bold=True)
    block(s, 10.48, 3.10, 2.05, 0.68, "Classifier Matrix\n1 x 256\nTrainable: Yes\n0.0005%", WHITE, ORANGE, font=7.6, bold=True)
    block(s, 10.48, 4.50, 2.05, 0.56, "Purchase Probability", BLUE_SOFT, BLUE, font=8.6, bold=True)
    arrow(s, 9.70, 3.45, 10.48, 2.14, GREEN)
    arrow(s, 11.50, 2.48, 11.50, 3.10, GREEN)
    arrow(s, 11.50, 3.78, 11.50, 4.50, BLUE)

    block(s, 0.72, 6.52, 11.85, 0.25, "Summary: embeddings dominate parameter count; attention/FFN learn sequential context; fusion weights combine streams; classifier converts fused vector into purchase probability.", WHITE, GRAY, font=7.8)
    legend(s)


def main():
    prs = prs_setup()
    slide_original(prs)
    slide_implementation(prs)
    slide_final(prs)
    slide_comparison(prs)
    slide_matrix_flow(prs)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
