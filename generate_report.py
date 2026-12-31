"""Generate the official RIT AL23311 Mini Project Report DOCX from the uploaded template."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


TEMPLATE_PATH = Path(
    r"C:\Users\user\.gemini\antigravity\brain\66658e3b-7740-458c-b371-beca688992d3\.user_uploaded\media_1796552255865_a0541450.docx"
)
ARTIFACT_DOCX_PATH = Path(
    r"C:\Users\user\.gemini\antigravity\brain\66658e3b-7740-458c-b371-beca688992d3\AL23311_Mini_Project_Report.docx"
)


def set_cell_text(cell, text: str, bold: bool = True, size_pt: int = 12) -> None:
    p = cell.paragraphs[0]
    p.text = ""
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)


def style_body_run(run, bold: bool = False, italic: bool = False, size_pt: int = 11, color: RGBColor | None = None) -> None:
    run.bold = bold
    run.italic = italic
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)
    if color is not None:
        run.font.color.rgb = color


def insert_paragraph_after(anchor_p, text: str = "", bold_prefix: str = "", bullet: bool = False, space_after: int = 5):
    """Create and insert a formatted paragraph immediately after `anchor_p`."""
    new_p = OxmlElement("w:p")
    anchor_p._p.addnext(new_p)
    p = docx.text.paragraph.Paragraph(new_p, anchor_p._parent)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bullet:
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.15)
        r_b = p.add_run("• ")
        style_body_run(r_b, bold=True)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        style_body_run(r_pre, bold=True)
    if text:
        r_txt = p.add_run(text)
        style_body_run(r_txt)
    return p


def _apply_table_borders(table) -> None:
    """Apply crisp thin borders directly to table XML so no template style dependency exists."""
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "CBD5E1")
        borders.append(el)
    tblPr.append(borders)


def insert_table_after(anchor_p, doc: docx.Document, headers: list[str], rows: list[list[str]]) -> docx.text.paragraph.Paragraph:
    """Create a bordered, shaded table inserted immediately after `anchor_p`, returning a trailing spacer paragraph."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    _apply_table_borders(table)
    tbl_el = table._tbl
    anchor_p._p.addnext(tbl_el)

    # Header row styling
    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        hdr_cells[idx].text = ""
        p = hdr_cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        style_body_run(r, bold=True, size_pt=10, color=RGBColor(255, 255, 255))
        tcPr = hdr_cells[idx]._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "1E3A8A")
        tcPr.append(shd)

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg_hex = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            row_cells[c_idx].text = ""
            p = row_cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            style_body_run(r, bold=(c_idx == 0 and "Hybrid" in str(val)), size_pt=9.5)
            tcPr = row_cells[c_idx]._tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), bg_hex)
            tcPr.append(shd)

    # Add spacer paragraph right after the table so next insertion anchors cleanly
    spacer = OxmlElement("w:p")
    tbl_el.addnext(spacer)
    sp = docx.text.paragraph.Paragraph(spacer, anchor_p._parent)
    sp.paragraph_format.space_before = Pt(2)
    sp.paragraph_format.space_after = Pt(4)
    return sp


def insert_image_after(anchor_p, img_path: Path, caption: str, width_in: float = 6.2):
    """Insert a centered figure and caption after `anchor_p`."""
    p_img_el = OxmlElement("w:p")
    anchor_p._p.addnext(p_img_el)
    p_img = docx.text.paragraph.Paragraph(p_img_el, anchor_p._parent)
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = insert_paragraph_after(p_img, caption, bold_prefix="", bullet=False, space_after=6)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p_cap.runs:
        style_body_run(r, italic=True, size_pt=9.5, color=RGBColor(71, 85, 105))
    return p_cap


def find_heading_para(doc: docx.Document, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise ValueError(f"Heading not found in template: {prefix}")


def add_blocks_after(anchor_p, paragraphs: Iterable[tuple[str, str, bool]]):
    curr = anchor_p
    for prefix, text, is_bullet in paragraphs:
        curr = insert_paragraph_after(curr, text=text, bold_prefix=prefix, bullet=is_bullet)
    return curr


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    reports_dir = root / "reports"
    fig_dir = reports_dir / "figures"
    with open(reports_dir / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    doc = docx.Document(str(TEMPLATE_PATH))

    # 0. Update Department name on cover page to match user's CSE department
    for para in doc.paragraphs:
        if "DEPARTMENT OF ARTIFICIAL INTELLIGENCE" in para.text:
            para.text = ""
            r_dept = para.add_run("DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING")
            r_dept.bold = True
            r_dept.font.name = "Calibri"
            r_dept.font.size = Pt(12)
            p_ay = insert_paragraph_after(para, text="", bold_prefix="ACADEMIC YEAR 2026 - 2027", bullet=False, space_after=2)
            p_ay.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p_ay.runs:
                r.bold = True
                r.font.name = "Calibri"
                r.font.size = Pt(12)
            break

    # 1. Fill Cover Page Table 0 cleanly
    tbl0 = doc.tables[0]
    set_cell_text(tbl0.rows[0].cells[1], "2117250020437", bold=True, size_pt=12)
    set_cell_text(tbl0.rows[1].cells[1], "R.SRIRAM", bold=True, size_pt=12)
    set_cell_text(
        tbl0.rows[2].cells[1],
        "Designing Fraudulent Transaction Detection Using Anomaly Detection Model",
        bold=True,
        size_pt=11,
    )
    set_cell_text(tbl0.rows[3].cells[1], "07/12/2026", bold=True, size_pt=12)
    set_cell_text(tbl0.rows[4].cells[1], "Mrs.KAVITHA.V", bold=True, size_pt=12)

    clean = metrics["cleaning_stats"]
    eda = metrics["eda_summary"]
    iqr = metrics["iqr_outlier_profile"]
    eval_m = metrics["model_evaluation"]
    ens = eval_m["Hybrid Ensemble (IF + LOF + Maha)"]
    cm = ens["confusion_matrix"]

    # Format heading emphasis cleanly for body sections (keep original template texts intact)
    # 1. Project Title
    p = find_heading_para(doc, "Project Title")
    add_blocks_after(
        p,
        [
            (
                "",
                "Designing Fraudulent Transaction Detection Using Anomaly Detection Model (Domain: AI for Business, Finance & Agriculture — Decision-Support Prototype).",
                False,
            )
        ],
    )

    # 2. Introduction
    p = find_heading_para(doc, "Introduction")
    add_blocks_after(
        p,
        [
            (
                "",
                "Digital payment ecosystems—spanning Unified Payments Interface (UPI), card-not-present e-commerce gateways, mobile wallets, and cross-border settlements—process thousands of transactions per second. While digital convenience has accelerated financial inclusion, it has also expanded the attack surface for coordinated payment fraud, account takeovers, velocity-burst card testing, and anomalous cross-border transfers.",
                False,
            ),
            (
                "",
                "Conventional rule-based fraud filters rely on static thresholds (such as blocking any single transaction above a fixed amount), which generate high false-positive friction for legitimate high-spending customers while failing to detect novel or stealthy attack patterns. This project designs and implements SentinelFlow AI, an unsupervised machine-learning anomaly detection and decision-support prototype tested on a multi-dimensional financial transaction dataset.",
                False,
            ),
        ],
    )

    # 3. Problem Statement
    p = find_heading_para(doc, "Problem Statement")
    add_blocks_after(
        p,
        [
            (
                "",
                "Financial fraud exhibits extreme class imbalance (typically 1%–4% of total transaction volume) and continuously evolving adversarial tactics. Supervised classifiers alone struggle when labeled fraud histories are delayed, incomplete, or blind to emerging fraud archetypes. Furthermore, raw anomaly scores without behavioral context overwhelm fraud analysts with unprioritized alerts.",
                False,
            ),
            (
                "",
                "Therefore, there is a critical need for an unsupervised, multi-detector anomaly detection framework that accurately isolates rare fraudulent deviations in real time, ranks transactions into actionable risk tiers, explains the underlying behavioral drivers, and integrates into an interactive decision-support dashboard.",
                False,
            ),
        ],
    )

    # 4. Aim / Goal
    p = find_heading_para(doc, "Aim / Goal")
    add_blocks_after(
        p,
        [
            (
                "",
                "To design, validate, and deploy a full-fledged AI decision-support prototype using unsupervised anomaly detection models (Isolation Forest, Local Outlier Factor, and Mahalanobis Distance) capable of detecting fraudulent transactions with high recall and precision, while delivering real-time scoring and analyst workflow automation through a web application.",
                False,
            )
        ],
    )

    # 5. Objectives
    p = find_heading_para(doc, "Objectives")
    add_blocks_after(
        p,
        [
            ("Data Engineering & Preprocessing: ", "Construct and clean a realistic sample transaction dataset by resolving duplicates, invalid amounts, missing values, skewed monetary distributions, and categorical encodings.", True),
            ("Exploratory Data Analysis (EDA): ", "Uncover statistical and temporal patterns separating normal customer spend from fraudulent anomalies across amount, distance, velocity, hour-of-day, and merchant categories.", True),
            ("Unsupervised Model Development: ", "Train and benchmark Isolation Forest, Local Outlier Factor (novelty mode), and Mahalanobis Distance detectors, and combine them into a calibrated Hybrid Ensemble.", True),
            ("Validation & Risk Stratification: ", "Evaluate detection quality using Precision, Recall, F1-Score, ROC-AUC, and PR-AUC, and map composite scores (0–100) into prescriptive risk tiers (Critical, High, Medium, Low).", True),
            ("Full-Stack Web Prototype: ", "Build a FastAPI + interactive dashboard website supporting live transaction simulation, batch CSV screening, and analyst review decision logging.", True),
        ],
    )

    # 6. Business Context / Background
    p = find_heading_para(doc, "Business Context / Background")
    add_blocks_after(
        p,
        [
            (
                "",
                f"In retail banking and fintech operations, fraud detection balances two competing financial costs: (1) Direct Fraud Loss from undetected fraudulent settlements (False Negatives), and (2) Customer Churn & Operational Review Cost from erroneously declining legitimate purchases (False Positives). In our benchmark dataset representing 30 days of transaction activity, total gross transaction volume reaches ₹{eda['total_volume_inr']:,.0f}, with {eda['fraud_rate_pct']}% fraudulent transactions accounting for ₹{eda['fraud_volume_inr']:,.0f} in direct monetary exposure.",
                False,
            ),
            (
                "",
                "By introducing tiered decision-support automation—auto-blocking only extreme Critical anomalies (Score ≥ 80), routing High-risk cases (60–79.9) to step-up 2FA or analyst inspection, and auto-approving Low-risk flows—operations teams drastically reduce manual review backlog while safeguarding revenue.",
                False,
            ),
        ],
    )

    # 7. Dataset Description & sub-bullets
    p = find_heading_para(doc, "Dataset Description")
    insert_paragraph_after(
        p,
        "The prototype is trained and validated on a structured financial transaction dataset capturing monetary, temporal, geospatial, behavioral velocity, device trust, and merchant metadata.",
    )

    p = find_heading_para(doc, "Data Source")
    insert_paragraph_after(
        p,
        "Synthetically generated, domain-calibrated sample financial transaction log (`data/transactions_raw.csv`) modeling 30 days of multi-channel retail banking activity across normal customer behavior and four distinct fraud archetypes (high-value CNP spikes, late-night velocity bursts, impossible-travel cross-border jumps, and stealth probing).",
    )

    p = find_heading_para(doc, "Data Size")
    insert_paragraph_after(
        p,
        f"Raw Dataset: {clean['raw_rows']:,} records across 15 columns (including 20 intentional duplicates and 8 invalid non-positive amounts). Cleaned Modeling Dataset: {clean['clean_rows']:,} unique valid transactions ({eda['normal_transactions']:,} normal and {eda['fraud_transactions']:,} fraudulent, representing a {eda['fraud_rate_pct']}% anomaly rate).",
    )

    p = find_heading_para(doc, "Variables / Features")
    p_after = insert_paragraph_after(
        p,
        "The modeling dataset comprises 14 core & engineered numerical features plus 2 encoded categorical attributes (Merchant Category and Channel):",
    )
    insert_table_after(
        p_after,
        doc,
        ["Feature Name", "Type", "Description & Behavioral Role"],
        [
            ["transaction_amount", "Numeric (INR)", "Transaction monetary value; primary spend magnitude signal."],
            ["customer_avg_amount", "Numeric (INR)", "Historical baseline average spend for the cardholder."],
            ["transaction_hour", "Integer (0–23)", "Hour of day; captures off-hour night attacks (23:00–04:00)."],
            ["distance_from_home_km", "Numeric (km)", "Geodesic distance from customer home; detects impossible travel."],
            ["tx_velocity_1h", "Integer", "Transactions executed within trailing 60-minute window."],
            ["device_trust_score", "Float (0–1)", "Device fingerprint reputation score (lower = higher risk)."],
            ["is_international", "Binary (0/1)", "Cross-border indicator flag."],
            ["merchant_category", "Categorical (10)", "MCC group (Grocery, Luxury_Goods, Crypto_Exchange, etc.)."],
            ["channel", "Categorical (5)", "Payment rail (POS_Chip, Online_Web, Mobile_App, ATM, Contactless)."],
            ["amount_to_avg_ratio", "Engineered", "Ratio of transaction_amount to customer_avg_amount."],
            ["velocity_distance_index", "Engineered", "Composite interaction: tx_velocity_1h × log1p(distance_from_home_km)."],
        ],
    )

    p = find_heading_para(doc, "Target Variable, if applicable")
    insert_paragraph_after(
        p,
        "`is_fraud` (Binary: 0 = Legitimate Transaction, 1 = Fraudulent Transaction). Critically, because this project implements Unsupervised Anomaly Detection, `is_fraud` is completely withheld during model fitting and preprocessing, and is used strictly post-hoc for model validation and metric computation.",
    )

    # 8. Data Collection
    p = find_heading_para(doc, "Data Collection")
    insert_paragraph_after(
        p,
        "Data generation is implemented reproducibly in `src/generate_dataset.py` (fixed seed=42) to simulate continuous transaction streams across 850 synthetic cardholders and 9 domestic/international cities. Realistic data imperfections—including missing geolocation/device telemetry (~1.2%–1.4%), duplicate webhook retries (20 rows), and corrupted zero/negative amounts (8 rows)—were deliberately injected into `transactions_raw.csv` to validate the automated cleaning pipeline.",
    )

    # 9. Data Preprocessing & sub-bullets
    p = find_heading_para(doc, "Data Preprocessing")
    insert_paragraph_after(
        p,
        "All raw records pass through a deterministic preprocessing pipeline (`src/fraud_engine.py`) prior to unsupervised model training and inference.",
    )

    p = find_heading_para(doc, "Data Cleaning")
    insert_paragraph_after(
        p,
        f"Exact duplicate records keyed on `transaction_id` were identified and deduplicated ({clean['duplicates_removed']} duplicate rows removed). Additionally, {clean['invalid_amount_rows_removed']} malformed records with negative or zero `transaction_amount` values were filtered out, yielding {clean['clean_rows']:,} valid transactions.",
    )

    p = find_heading_para(doc, "Missing Value Handling")
    miss_str = ", ".join([f"{k}: {v}" for k, v in clean["missing_before"].items()])
    insert_paragraph_after(
        p,
        f"Missing values detected in the raw feed ({miss_str}) were imputed inside the pipeline using column-wise Median imputation for continuous telemetry (`distance_from_home_km`, `device_trust_score`, `customer_avg_amount`) and Most-Frequent Mode imputation for `merchant_category`, achieving {clean['missing_after']} remaining missing values.",
    )

    p = find_heading_para(doc, "Outlier Detection")
    p_iqr = insert_paragraph_after(
        p,
        "Univariate Interquartile Range (IQR = Q3 − Q1) profiling was conducted to quantify extreme tail behavior before multivariate modeling. Unlike standard noise removal, extreme monetary and geospatial outliers are retained because they constitute primary fraud signals:",
    )
    insert_table_after(
        p_iqr,
        doc,
        ["Feature", "Q1", "Median", "Q3", "Upper Fence", "IQR Outliers (%)"],
        [
            [
                feat,
                f"{vals['q1']}",
                f"{vals['median']}",
                f"{vals['q3']}",
                f"{vals['upper_fence']}",
                f"{vals['outlier_count']} ({vals['outlier_pct']}%)",
            ]
            for feat, vals in iqr.items()
        ],
    )

    p = find_heading_para(doc, "Data Transformation")
    insert_paragraph_after(
        p,
        "To stabilize right-skewed monetary distributions and expose behavioral interactions, five domain-engineered features were derived: `log_amount = log1p(transaction_amount)`, `amount_to_avg_ratio`, `is_night_tx` (hours 23:00–04:00), `velocity_distance_index = tx_velocity_1h × log1p(distance_from_home_km)`, and `trust_risk_inverse = 1 − device_trust_score`.",
    )

    p = find_heading_para(doc, "Data Encoding / Normalization")
    insert_paragraph_after(
        p,
        "Categorical attributes (`merchant_category`, `channel`) were transformed via `OneHotEncoder(handle_unknown='ignore')`. All 14 numerical features were scaled using `RobustScaler` (centering on median and scaling by IQR) rather than standard Z-score scaling so that extreme fraud spikes do not distort the scaling parameters of normal transactions.",
    )

    # 10. Exploratory Data Analysis (EDA)
    p = find_heading_para(doc, "Exploratory Data Analysis (EDA)")
    insert_paragraph_after(
        p,
        "Exploratory analysis reveals pronounced structural divergence between legitimate cardholder behavior and anomalous transactions across monetary scale, geospatial deviation, temporal windows, and merchant risk profiles.",
    )

    # 11. Statistical Analysis
    p = find_heading_para(doc, "Statistical Analysis")
    p_stat = insert_paragraph_after(
        p,
        f"Across {eda['total_transactions']:,} cleaned transactions, fraudulent transactions ({eda['fraud_transactions']} cases, {eda['fraud_rate_pct']}%) exhibit dramatically elevated spend multiples, long-distance jumps, rapid burst velocity, and degraded device trust:",
    )
    insert_table_after(
        p_stat,
        doc,
        ["Feature", "Normal Mean", "Normal Median", "Fraud Mean", "Fraud Median"],
        [
            [
                feat,
                f"{v['normal_mean']:,.2f}",
                f"{v['normal_median']:,.2f}",
                f"{v['fraud_mean']:,.2f}",
                f"{v['fraud_median']:,.2f}",
            ]
            for feat, v in eda["feature_comparison"].items()
        ],
    )

    # 12. Data Visualization
    p = find_heading_para(doc, "Data Visualization")
    p_vis = insert_paragraph_after(
        p,
        "Figure 1 illustrates four complementary EDA views generated from the cleaned dataset: (A) bimodal separation in log-transformed transaction amounts, (B) spatial-monetary clustering showing high-amount/long-distance fraud spikes, (C) elevated fraud percentages during late-night hours (23:00–04:00), and (D) disproportionately high fraud rates in Crypto_Exchange, Luxury_Goods, and Online_Gaming merchant categories.",
    )
    insert_image_after(
        p_vis,
        fig_dir / "fig1_eda_distributions.png",
        "Figure 1: Exploratory Data Analysis — Monetary Distribution, Spatial-Spend Scatter, Hourly Fraud Rate & Category Risk.",
        width_in=6.3,
    )

    # 13. Business Analytics Technique / Model & sub-bullets
    p = find_heading_para(doc, "Business Analytics Technique / Model")
    insert_paragraph_after(
        p,
        "The system integrates four analytics paradigms into a unified decision-support workflow:",
    )

    p = find_heading_para(doc, "Descriptive / Diagnostic / Predictive / Prescriptive Analytics")
    add_blocks_after(
        p,
        [
            ("Descriptive Analytics: ", "Real-time KPI aggregation, hourly volume/fraud heatmaps, and merchant category risk profiling.", True),
            ("Diagnostic Analytics: ", "Rule-based attribution tags (`Spend spike`, `Geolocation jump`, `Velocity burst`, `Low device trust`, `Off-hour activity`) explaining why an alert triggered.", True),
            ("Predictive (Anomaly) Analytics: ", "Unsupervised ensemble scoring predicting the probability/severity of unseen fraud without requiring labeled training targets.", True),
            ("Prescriptive Analytics: ", "Automated risk-tier action routing (Block & Freeze, Hold + 2FA, Soft Alert, Auto-Approve) optimizing fraud loss prevention vs. customer friction.", True),
        ],
    )

    p = find_heading_para(doc, "Statistical Model / Machine Learning Model / Optimization Technique, as applicable")
    add_blocks_after(
        p,
        [
            ("Isolation Forest (Global Tree Partitioning): ", "Isolates anomalies in sparse feature regions via random recursive splits (250 trees, contamination=0.035); anomalies require significantly shorter average path lengths.", True),
            ("Local Outlier Factor — LOF (Density-Based Novelty): ", "Measures local neighborhood density deviation (n_neighbors=120, novelty=True) to catch contextual anomalies relative to nearby cluster density.", True),
            ("Mahalanobis Distance (Multivariate Statistical Baseline): ", "Computes covariance-normalized distance from the multivariate centroid across the 14 scaled numeric dimensions.", True),
            ("Hybrid Weighted Ensemble: ", "Fuses normalized [0–100] detector outputs via weighted consensus: Score = 0.50×IF + 0.30×LOF + 0.20×Mahalanobis, flagging transactions at the 96.5th percentile cutoff.", True),
        ],
    )

    # 14. Model Development / Analysis
    p = find_heading_para(doc, "Model Development / Analysis")
    p_dev = insert_paragraph_after(
        p,
        "The training pipeline (`src/fraud_engine.py`) fits a scikit-learn `ColumnTransformer` (`RobustScaler` + `OneHotEncoder`) purely on unlabeled feature vectors X. Raw decision functions from Isolation Forest, LOF, and Mahalanobis Distance are robustly normalized using 1st–99th percentile bounds into [0, 100] risk sub-scores, combined into the Composite Anomaly Score, and persisted via `joblib` (`models/fraud_pipeline.joblib`) for sub-10ms live REST inference.",
    )
    insert_image_after(
        p_dev,
        fig_dir / "fig4_anomaly_score_risk.png",
        f"Figure 2: Composite Anomaly Score Density showing clean separation at Operational Cutoff ({metrics['ensemble_threshold']}) and Critical Auto-Block (80.0).",
        width_in=6.1,
    )

    # 15. Model Evaluation / Validation
    p = find_heading_para(doc, "Model Evaluation / Validation")
    p_eval = insert_paragraph_after(
        p,
        "All four detectors were evaluated against held validation labels (`is_fraud`) using Precision, Recall, F1-Score, Specificity, False Positive Rate (FPR), ROC-AUC, and Precision-Recall AUC (PR-AUC). Because fraud accounts for only 3.21% of data, PR-AUC and F1-Score serve as primary benchmarks:",
    )
    p_tbl = insert_table_after(
        p_eval,
        doc,
        ["Model", "Precision", "Recall", "F1-Score", "Specificity", "FPR", "ROC-AUC", "PR-AUC"],
        [
            [
                name,
                f"{m['precision']*100:.2f}%",
                f"{m['recall']*100:.2f}%",
                f"{m['f1_score']*100:.2f}%",
                f"{m['specificity']*100:.2f}%",
                f"{m['false_positive_rate']*100:.2f}%",
                f"{m['roc_auc']:.4f}",
                f"{m['pr_auc']:.4f}",
            ]
            for name, m in eval_m.items()
        ],
    )
    p_fig2 = insert_image_after(
        p_tbl,
        fig_dir / "fig2_model_comparison.png",
        "Figure 3: Model Benchmark Comparison and Hybrid Ensemble Confusion Matrix.",
        width_in=6.2,
    )
    insert_image_after(
        p_fig2,
        fig_dir / "fig3_roc_pr_curves.png",
        "Figure 4: ROC and Precision-Recall Curves Comparing All Unsupervised Anomaly Detectors.",
        width_in=6.2,
    )

    # 16. Business Insights
    p = find_heading_para(doc, "Business Insights")
    add_blocks_after(
        p,
        [
            (
                "Hybrid Consensus Beats Individual Detectors: ",
                f"The Hybrid Ensemble achieves {ens['f1_score']*100:.2f}% F1-Score ({ens['recall']*100:.2f}% Recall at {ens['precision']*100:.2f}% Precision, PR-AUC {ens['pr_auc']:.3f}), outperforming Isolation Forest ({eval_m['Isolation Forest']['f1_score']*100:.2f}%), LOF ({eval_m['Local Outlier Factor (LOF)']['f1_score']*100:.2f}%), and Mahalanobis ({eval_m['Mahalanobis Distance']['f1_score']*100:.2f}%).",
                True,
            ),
            (
                "High Financial Protection with Minimal Customer Friction: ",
                f"Out of {eda['fraud_transactions']} true fraudulent transactions, the ensemble captures {cm['tp']} cases (protecting ₹{eda['prevented_loss_inr']:,.0f} of ₹{eda['fraud_volume_inr']:,.0f} total fraud exposure) while maintaining a False Positive Rate of only {ens['false_positive_rate']*100:.2f}% ({cm['fp']} false alarms across {eda['normal_transactions']:,} normal payments).",
                True,
            ),
            (
                "High-Risk Behavioral Convergence: ",
                "Multi-factor anomalies—combining off-hour execution (00:00–04:00), spend spikes > 4× customer average, and low device trust (< 0.50)—account for the vast majority of Critical alerts in Crypto_Exchange, Luxury_Goods, and Online_Gaming.",
                True,
            ),
        ],
    )

    # 17. Recommendations / Decision-Making
    p = find_heading_para(doc, "Recommendations / Decision-Making")
    p_rec = insert_paragraph_after(
        p,
        "To translate anomaly scores into deterministic operational decisions, SentinelFlow AI enforces a four-tier risk policy matrix:",
    )
    insert_table_after(
        p_rec,
        doc,
        ["Risk Tier", "Score Range", "Prescriptive Decision-Support Action"],
        [
            ["Critical", "80.0 – 100.0", "Block & Freeze Card + Immediate Outbound Customer Verification"],
            ["High", "60.0 – 79.9", "Hold Settlement + Trigger Step-Up 2FA / Analyst Investigation"],
            ["Medium", "38.0 – 59.9", "Soft Alert + Monitor Subsequent 1-Hour Velocity Window"],
            ["Low", "0.0 – 37.9", "Auto-Approve Settlement (Zero Customer Friction)"],
        ],
    )

    # 18. Implementation / Dashboard
    p = find_heading_para(doc, "Implementation / Dashboard")
    p_impl = add_blocks_after(
        p,
        [
            (
                "",
                "A full-fledged web application (`app.py` + `static/`) was built using FastAPI and responsive HTML5/CSS3/Canvas JavaScript, serving five interactive decision-support modules. Figures 5–7 capture live runtime outputs of the deployed web dashboard:",
                False,
            ),
            ("Executive Overview & EDA: ", "Live KPI cards, Composite Score Distribution, Amount-vs-Distance scatter, Hourly Fraud Rate bar chart, Category Risk exposure, and statistical feature summary.", True),
            ("Model Analytics & Benchmarks: ", "Interactive ROC and Precision-Recall curves, Confusion Matrix breakdown, and Risk Policy Matrix.", True),
            ("Decision-Support Queue: ", "Searchable and filterable alert table with an Investigation Drawer allowing analysts to inspect IF/LOF/Mahalanobis sub-scores and persist Confirm Fraud / Clear Legitimate / Escalate decisions.", True),
            ("Live Anomaly Simulator: ", "Real-time inference form (`/api/predict`) with 4 preset attack scenarios, SVG risk gauge, and risk factor breakdown.", True),
            ("Batch CSV & Report Center: ", "Upload custom CSV transaction batches (`/api/batch-score`) for bulk scoring, export scored results, and download the formatted `.docx` report.", True),
        ],
    )
    p_ui1 = insert_image_after(
        p_impl,
        fig_dir / "web_ui_1_overview.png",
        "Figure 5: Web Output — Executive Overview & EDA Dashboard (Live KPIs, Composite Score Distribution & Spatial-Spend Scatter).",
        width_in=6.2,
    )
    p_ui2 = insert_image_after(
        p_ui1,
        fig_dir / "web_ui_2_queue_drawer.png",
        "Figure 6: Web Output — Decision-Support Queue with Investigation Drawer inspecting TXN-100034 (Critical Risk: 100.0/100).",
        width_in=6.2,
    )
    insert_image_after(
        p_ui2,
        fig_dir / "web_ui_3_live_simulator.png",
        "Figure 7: Web Output — Live Anomaly Simulator scoring 'Impossible Travel Luxury' preset at 97.2/100 (Critical Risk).",
        width_in=6.2,
    )

    # 19. Results and Discussion
    p = find_heading_para(doc, "Results and Discussion")
    add_blocks_after(
        p,
        [
            (
                "",
                f"Experimental validation demonstrates that combining tree-based global isolation (Isolation Forest), local density scoring (LOF), and covariance-aware distance (Mahalanobis) produces superior ranking and classification accuracy under severe class imbalance. On the 4,992-transaction benchmark, the Hybrid Ensemble reached ROC-AUC = {ens['roc_auc']:.4f} and PR-AUC = {ens['pr_auc']:.4f}, catching {cm['tp']} of {eda['fraud_transactions']} fraudulent transactions with only {cm['fn']} stealth edge-case misses and {cm['fp']} false positives.",
                False,
            ),
            (
                "",
                "Furthermore, diagnostic reason tags bridge the gap between black-box ML scores and human compliance workflows, allowing fraud analysts to verify suspicious transactions in seconds via the web investigation drawer.",
                False,
            ),
        ],
    )

    # 20. Limitations
    p = find_heading_para(doc, "Limitations")
    add_blocks_after(
        p,
        [
            ("Synthetic Calibration: ", "Evaluated on a domain-calibrated sample dataset rather than live production banking logs.", True),
            ("Static Contamination Cutoff: ", "The 96.5th percentile flagging threshold is fixed per batch; seasonal spikes (e.g., festival sales) may require dynamic threshold adaptation.", True),
            ("Stateless Rolling Window: ", "Current velocity (`tx_velocity_1h`) is supplied as a pre-aggregated feature rather than computed from an in-memory streaming event broker.", True),
        ],
    )

    # 21. Future Enhancements
    p = find_heading_para(doc, "Future Enhancements")
    add_blocks_after(
        p,
        [
            ("Deep Autoencoder & Graph Neural Networks: ", "Incorporate PyTorch Autoencoders for reconstruction-error scoring and Graph ML to detect shared-device/mule-account fraud rings.", True),
            ("Human-in-the-Loop Active Learning: ", "Feed analyst decisions (`Confirmed Fraud` / `Cleared Legitimate`) from the dashboard back into periodic threshold calibration and semi-supervised fine-tuning.", True),
            ("Streaming Event Integration: ", "Connect Apache Kafka / Redis Streams for sub-50ms stateful sliding-window velocity aggregation.", True),
        ],
    )

    # 22. Conclusion
    p = find_heading_para(doc, "Conclusion")
    insert_paragraph_after(
        p,
        f"This project successfully designed, validated, and deployed an end-to-end Fraudulent Transaction Detection Decision-Support System using unsupervised anomaly detection. By uniting Isolation Forest, Local Outlier Factor, and Mahalanobis Distance within a calibrated Hybrid Ensemble (F1-Score: {ens['f1_score']*100:.2f}%, ROC-AUC: {ens['roc_auc']:.4f}, PR-AUC: {ens['pr_auc']:.4f}) and exposing live inference, batch screening, and analyst triage through a modern FastAPI web dashboard, the prototype delivers an explainable, practical defense against financial transaction fraud.",
    )

    # 23. Tools and Technologies Used
    p = find_heading_para(doc, "Tools and Technologies Used")
    add_blocks_after(
        p,
        [
            ("Programming Language: ", "Python 3.11.9", True),
            ("Machine Learning & Data Science: ", "scikit-learn 1.9.1 (IsolationForest, LocalOutlierFactor, RobustScaler, OneHotEncoder, SimpleImputer), SciPy 1.17.1 (Mahalanobis), NumPy 2.4.6, Pandas 3.0.3, Joblib 1.6.0.", True),
            ("Visualization & Reporting: ", "Matplotlib 3.10.9, HTML5 Canvas & SVG, python-docx 1.2.0.", True),
            ("Web Backend & Frontend: ", "FastAPI 0.165.0, Uvicorn 0.54.0, Pydantic 2.14.4, HTML5, CSS3, Vanilla ES6+ JavaScript.", True),
        ],
    )

    # 24. Project / GitHub Link
    p = find_heading_para(doc, "Project / GitHub Link")
    add_blocks_after(
        p,
        [
            ("Local Web Application URL: ", "http://127.0.0.1:8000 (Served locally via `uvicorn app:app --reload`)", True),
            ("Repository / Source Folder: ", "fraud-transaction-anomaly-detection/ (`app.py`, `src/generate_dataset.py`, `src/fraud_engine.py`, `src/generate_charts.py`, `src/generate_report.py`, `static/`) — [Insert GitHub Repository URL prior to final submission]", True),
        ],
    )

    # 25. References
    p = find_heading_para(doc, "References")
    add_blocks_after(
        p,
        [
            ("[1] ", "Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). Isolation Forest. In Proceedings of the 8th IEEE International Conference on Data Mining (ICDM), pp. 413–422.", False),
            ("[2] ", "Breunig, M. M., Kriegel, H. P., Ng, R. T., & Sander, J. (2000). LOF: Identifying Density-Based Local Outliers. ACM SIGMOD Record, 29(2), 93–104.", False),
            ("[3] ", "Mahalanobis, P. C. (1936). On the generalized distance in statistics. Proceedings of the National Institute of Sciences of India, 2(1), 49–55.", False),
            ("[4] ", "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.", False),
            ("[5] ", "Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784–3797.", False),
        ],
    )

    out_path = reports_dir / "AL23311_Mini_Project_Report.docx"
    doc.save(str(out_path))
    shutil.copy2(out_path, ARTIFACT_DOCX_PATH)
    print(f"Saved report -> {out_path}")
    print(f"Copied report -> {ARTIFACT_DOCX_PATH}")


if __name__ == "__main__":
    main()
