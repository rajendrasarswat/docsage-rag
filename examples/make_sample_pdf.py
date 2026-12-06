"""Generate a small, entirely fictional policy PDF (headings, prose and a table)
used for the demo, the tests and the sample evaluation set.

    python examples/make_sample_pdf.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).with_name("sample_policy.pdf")

SECTIONS = [
    ("1 Purpose and Scope", [
        "This document sets out the lending policy of Northwind Home Finance, a fictional housing finance company "
        "created for this demo. It applies to all home loans, home improvement loans and loans against property.",
        "Any deviation from this policy must be approved by the Credit Committee (CC) and recorded in the loan file.",
    ]),
    ("2 Eligibility", [
        "Applicants must be at least 21 years old at the time of application and not older than 65 years at loan maturity. "
        "Non-financial co-applicants may be 18 years or older.",
        "Salaried applicants need a minimum of two years of total work experience, including six months with the current employer. "
        "Self-employed applicants must show three years of business continuity supported by income tax returns.",
        "A Know Your Customer (KYC) check is mandatory for every applicant and co-applicant before sanction.",
    ]),
    ("3 Loan to Value", [
        "The Loan to Value (LTV) ratio is the loan amount divided by the market value of the property. "
        "The maximum LTV depends on the loan size as shown in the table below.",
    ]),
    ("4 Income Assessment", [
        "The Fixed Obligation to Income Ratio (FOIR) is the share of monthly income used for all EMIs including the proposed loan. "
        "FOIR must not exceed 50% for monthly income up to Rs 50,000 and 60% for monthly income above Rs 50,000.",
        "Variable pay such as bonus or incentives is considered at 50% of the average of the last two years.",
    ]),
    ("5 Fees and Charges", [
        "A processing fee of 0.50% of the loan amount, subject to a minimum of Rs 5,000, is charged at login. "
        "No prepayment penalty applies to floating-rate home loans taken by individuals.",
        "A late payment charge of 2% per month is levied on the overdue EMI amount.",
    ]),
    ("6 Credit Bureau Norms", [
        "A bureau score of 700 or above is required for standard approval. Applicants with a score between 650 and 699 "
        "may be approved with Credit Committee (CC) approval and a maximum LTV 10 percentage points lower than the standard grid. "
        "Applicants with no credit history are assessed on banking behaviour for the last 12 months.",
    ]),
]

LTV_TABLE = [
    ["Loan amount", "Maximum LTV", "Maximum tenure"],
    ["Up to Rs 30 lakh", "90%", "30 years"],
    ["Rs 30 lakh to Rs 75 lakh", "80%", "30 years"],
    ["Above Rs 75 lakh", "75%", "25 years"],
]


def main():
    styles = getSampleStyleSheet()
    story = [Paragraph("Northwind Home Finance – Sample Lending Policy (fictional)", styles["Title"]), Spacer(1, 12)]
    for i, (head, paras) in enumerate(SECTIONS):
        story.append(Paragraph(head, styles["Heading2"]))
        for p in paras:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 6))
        if head.startswith("3"):
            t = Table(LTV_TABLE)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
            story += [t, Spacer(1, 10)]
        if i == 2:
            story.append(PageBreak())
    SimpleDocTemplate(str(OUT), pagesize=A4).build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
