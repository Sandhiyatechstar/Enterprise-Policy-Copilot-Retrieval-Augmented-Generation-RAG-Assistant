"""
Synthetic Document Fixture Generator for Enterprise Policy Copilot.

Generates synthetic, unclassified test documents across all supported formats:
- HTML (.html)
- DOCX (.docx)
- XLSX (.xlsx)
- Native PDF (.pdf)
- Scanned PDF (.pdf)
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path


def create_synthetic_html(output_path: Path) -> None:
    """Create a synthetic HTML policy document with metadata, headings, tables, and boilerplate."""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="doc_id" content="POL-RW-001">
    <meta name="version" content="2.0">
    <meta name="effective_date" content="2025-02-01">
    <title>Remote Work Policy</title>
</head>
<body>
    <header>
        <div class="logo">Enterprise Portal</div>
        <p>Internal Company Header - Confidential Notice</p>
    </header>
    <nav>
        <ul>
            <li><a href="/home">Home</a></li>
            <li><a href="/policies">Policies</a></li>
            <li><a href="/hr">HR Portal</a></li>
        </ul>
    </nav>
    <main>
        <h1>Remote Work Policy</h1>
        <p>Doc ID: POL-RW-001 | Version: 2.0 | Effective Date: 2025-02-01</p>

        <h2>1. Scope and Eligibility</h2>
        <p>This policy applies to all full-time regular employees with at least 3 months of continuous tenure. Contract personnel and interns must obtain division director approval for remote working arrangements.</p>

        <h2>2. Core Working Hours and Availability</h2>
        <p>Remote employees must remain accessible via internal messaging platforms and corporate email between 10:00 AM and 4:00 PM local time. All meetings must be logged in corporate calendars with video conferencing links.</p>

        <h2>3. Equipment and Home Office Allowance</h2>
        <p>The company provides a standard ergonomic workstation setup or reimbursement up to the established threshold as listed below:</p>
        <table>
            <thead>
                <tr>
                    <th>Item Category</th>
                    <th>Allowance Cap</th>
                    <th>Frequency</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>External Monitor and Dock</td>
                    <td>$350</td>
                    <td>Once every 3 years</td>
                </tr>
                <tr>
                    <td>Ergonomic Desk Chair</td>
                    <td>$250</td>
                    <td>Once every 3 years</td>
                </tr>
                <tr>
                    <td>High-Speed Internet Subsidy</td>
                    <td>$50</td>
                    <td>Monthly</td>
                </tr>
            </tbody>
        </table>
    </main>
    <footer>
        <p>&copy; 2025 Enterprise Policy System. All rights reserved.</p>
        <script>console.log("Analytics tracker script - should be removed");</script>
    </footer>
</body>
</html>
"""
    output_path.write_text(html_content, encoding="utf-8")


def create_synthetic_docx(output_path: Path) -> None:
    """Create a synthetic DOCX file with headings, paragraphs, and tables."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
    <Default Extension="xml" ContentType="application/xml"/>
    <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    # Build document.xml with Headings and Table
    doc_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{w_ns}">
    <w:body>
        <w:p>
            <w:pPr><w:pStyle w:val="Title"/></w:pPr>
            <w:r><w:t>Travel and Expense Policy</w:t></w:r>
        </w:p>
        <w:p>
            <w:r><w:t>Doc ID: POL-TE-002 | Version: 1.5 | Effective Date: 2025-03-15</w:t></w:r>
        </w:p>
        <w:p>
            <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
            <w:r><w:t>1. Meal Per Diem Allowances</w:t></w:r>
        </w:p>
        <w:p>
            <w:r><w:t>Employees traveling on authorized company business are eligible for daily meal per diem subsidies based on standard destination rates. Daily per diem does not require itemized receipts unless exceeding standard limits.</w:t></w:r>
        </w:p>
        <w:p>
            <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
            <w:r><w:t>2. Expense Reimbursement Schedule</w:t></w:r>
        </w:p>
        <w:tbl>
            <w:tr>
                <w:tc><w:p><w:r><w:t>Expense Type</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>Daily Limit</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>Receipt Required</w:t></w:r></w:p></w:tc>
            </w:tr>
            <w:tr>
                <w:tc><w:p><w:r><w:t>Breakfast</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>$20.00</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>No</w:t></w:r></w:p></w:tc>
            </w:tr>
            <w:tr>
                <w:tc><w:p><w:r><w:t>Lunch</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>$30.00</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>No</w:t></w:r></w:p></w:tc>
            </w:tr>
            <w:tr>
                <w:tc><w:p><w:r><w:t>Dinner</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>$50.00</w:t></w:r></w:p></w:tc>
                <w:tc><w:p><w:r><w:t>Yes</w:t></w:r></w:p></w:tc>
            </w:tr>
        </w:tbl>
        <w:p>
            <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
            <w:r><w:t>3. Submission Guidelines</w:t></w:r>
        </w:p>
        <w:p>
            <w:r><w:t>Expense claims must be submitted within 30 calendar days of trip conclusion via the corporate expense portal. Failure to submit within 60 days forfeits reimbursement rights.</w:t></w:r>
        </w:p>
    </w:body>
</w:document>"""

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", doc_xml)


def create_synthetic_xlsx(output_path: Path) -> None:
    """Create a synthetic XLSX workbook with multiple sheets and shared strings."""
    s_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"

    content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
    <Default Extension="xml" ContentType="application/xml"/>
    <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
    <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
    <Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
    <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>"""

    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""

    workbook_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<s:workbook xmlns:s="{s_ns}">
    <s:sheets>
        <s:sheet name="Salary Bands" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>
        <s:sheet name="Allowances Schedule" sheetId="2" r:id="rId2" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>
    </s:sheets>
</s:workbook>"""

    # Shared strings list
    strings = [
        "Doc ID: POL-SB-003",
        "Compensation and Salary Band Policy",
        "Version: 3.0",
        "Effective Date: 2025-01-01",
        "Band Level",
        "Job Title Range",
        "Min Salary ($)",
        "Midpoint ($)",
        "Max Salary ($)",
        "Band 1",
        "Associate Analyst",
        "65000",
        "75000",
        "85000",
        "Band 2",
        "Senior Analyst / Lead",
        "90000",
        "105000",
        "120000",
        "Band 3",
        "Principal / Manager",
        "130000",
        "150000",
        "170000",
        # Sheet 2 strings
        "Allowance Type",
        "Eligibility",
        "Monthly Amount ($)",
        "Shift Differential",
        "Night shifts only",
        "400",
        "On-Call Standby",
        "Engineering teams",
        "300",
    ]

    sst_entries = "".join(f"<s:si><s:t>{s}</s:t></s:si>" for s in strings)
    shared_strings_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<s:sst xmlns:s="{s_ns}" count="{len(strings)}" uniqueCount="{len(strings)}">
    {sst_entries}
</s:sst>"""

    # Sheet 1: Salary Bands
    sheet1_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<s:worksheet xmlns:s="{s_ns}">
    <s:sheetData>
        <s:row r="1">
            <s:c r="A1" t="s"><s:v>0</s:v></s:c>
            <s:c r="B1" t="s"><s:v>1</s:v></s:c>
            <s:c r="C1" t="s"><s:v>2</s:v></s:c>
            <s:c r="D1" t="s"><s:v>3</s:v></s:c>
        </s:row>
        <s:row r="2">
            <s:c r="A2" t="s"><s:v>4</s:v></s:c>
            <s:c r="B2" t="s"><s:v>5</s:v></s:c>
            <s:c r="C2" t="s"><s:v>6</s:v></s:c>
            <s:c r="D2" t="s"><s:v>7</s:v></s:c>
            <s:c r="E2" t="s"><s:v>8</s:v></s:c>
        </s:row>
        <s:row r="3">
            <s:c r="A3" t="s"><s:v>9</s:v></s:c>
            <s:c r="B3" t="s"><s:v>10</s:v></s:c>
            <s:c r="C3" t="s"><s:v>11</s:v></s:c>
            <s:c r="D3" t="s"><s:v>12</s:v></s:c>
            <s:c r="E3" t="s"><s:v>13</s:v></s:c>
        </s:row>
        <s:row r="4">
            <s:c r="A4" t="s"><s:v>14</s:v></s:c>
            <s:c r="B4" t="s"><s:v>15</s:v></s:c>
            <s:c r="C4" t="s"><s:v>16</s:v></s:c>
            <s:c r="D4" t="s"><s:v>17</s:v></s:c>
            <s:c r="E4" t="s"><s:v>18</s:v></s:c>
        </s:row>
        <s:row r="5">
            <s:c r="A5" t="s"><s:v>19</s:v></s:c>
            <s:c r="B5" t="s"><s:v>20</s:v></s:c>
            <s:c r="C5" t="s"><s:v>21</s:v></s:c>
            <s:c r="D5" t="s"><s:v>22</s:v></s:c>
            <s:c r="E5" t="s"><s:v>23</s:v></s:c>
        </s:row>
    </s:sheetData>
</s:worksheet>"""

    # Sheet 2: Allowances
    sheet2_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<s:worksheet xmlns:s="{s_ns}">
    <s:sheetData>
        <s:row r="1">
            <s:c r="A1" t="s"><s:v>24</s:v></s:c>
            <s:c r="B1" t="s"><s:v>25</s:v></s:c>
            <s:c r="C1" t="s"><s:v>26</s:v></s:c>
        </s:row>
        <s:row r="2">
            <s:c r="A2" t="s"><s:v>27</s:v></s:c>
            <s:c r="B2" t="s"><s:v>28</s:v></s:c>
            <s:c r="C2" t="s"><s:v>29</s:v></s:c>
        </s:row>
        <s:row r="3">
            <s:c r="A3" t="s"><s:v>30</s:v></s:c>
            <s:c r="B3" t="s"><s:v>31</s:v></s:c>
            <s:c r="C3" t="s"><s:v>32</s:v></s:c>
        </s:row>
    </s:sheetData>
</s:worksheet>"""

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)


def create_synthetic_pdf(output_path: Path) -> None:
    """Create a minimal valid synthetic PDF file with text content streams."""
    # Text stream content
    content_stream = (
        b"BT\n"
        b"/F1 14 Tf\n"
        b"50 750 Td\n"
        b"(Information Security Policy) Tj\n"
        b"0 -25 Td\n"
        b"(Doc ID: POL-SEC-004 | Version: 2.2 | Effective Date: 2025-04-01) Tj\n"
        b"0 -35 Td\n"
        b"(1. Password Complexity Requirements) Tj\n"
        b"0 -20 Td\n"
        b"(All corporate passwords must be at least 14 characters long and include numbers and symbols.) Tj\n"
        b"0 -20 Td\n"
        b"(Multi-factor authentication is mandatory on all external logins without exception.) Tj\n"
        b"0 -35 Td\n"
        b"(2. Security Incident Notification) Tj\n"
        b"0 -20 Td\n"
        b"(Any suspected breach or credential compromise must be reported to the SOC within 1 hour.) Tj\n"
        b"ET\n"
    )

    compressed = zlib.compress(content_stream)

    pdf_body = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\nstream\n"
        + compressed +
        b"\nendstream\nendobj\n"
        b"xref\n0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000210 00000 n \n"
        b"trailer\n<< /Size 5 /Root 1 0 R >>\n"
        b"startxref\n350\n"
        b"%%EOF\n"
    )
    output_path.write_bytes(pdf_body)


def create_synthetic_scanned_pdf(output_path: Path) -> None:
    """Create a minimal valid synthetic PDF representing a scanned document (image-only / minimal text)."""
    # Stream with no real text (empty stream or pure graphic rectangle)
    content_stream = b"q 100 100 200 200 re f Q\n"
    compressed = zlib.compress(content_stream)

    pdf_body = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n"
        b"4 0 obj\n<< /Length " + str(len(compressed)).encode("ascii") + b" /Filter /FlateDecode >>\nstream\n"
        + compressed +
        b"\nendstream\nendobj\n"
        b"xref\n0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000210 00000 n \n"
        b"trailer\n<< /Size 5 /Root 1 0 R >>\n"
        b"startxref\n320\n"
        b"%%EOF\n"
    )
    output_path.write_bytes(pdf_body)


def generate_all_fixtures(fixtures_dir: Path) -> None:
    """Generate all synthetic test fixtures in the designated directory."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    create_synthetic_html(fixtures_dir / "sample_remote_work_policy.html")
    create_synthetic_docx(fixtures_dir / "sample_expense_policy.docx")
    create_synthetic_xlsx(fixtures_dir / "sample_salary_bands.xlsx")
    create_synthetic_pdf(fixtures_dir / "sample_security_policy.pdf")
    create_synthetic_scanned_pdf(fixtures_dir / "sample_scanned_policy.pdf")
    print(f"Generated 5 synthetic test fixtures in {fixtures_dir}")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    generate_all_fixtures(base_dir)
