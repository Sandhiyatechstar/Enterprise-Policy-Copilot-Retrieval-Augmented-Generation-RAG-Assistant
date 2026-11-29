"""Create legacy_travel_policy.docx synthetic fixture."""
import zipfile
from pathlib import Path

docx_path = Path("data/sample/fixtures/versions/legacy_travel_policy.docx")
w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
    <Default Extension="xml" ContentType="application/xml"/>
    <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""

rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

doc_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="{w_ns}">
    <w:body>
        <w:p>
            <w:pPr><w:pStyle w:val="Title"/></w:pPr>
            <w:r><w:t>Legacy Travel Policy (Archived)</w:t></w:r>
        </w:p>
        <w:p>
            <w:r><w:t>Doc ID: POL-OLD-999 | Version: 0.9 | Effective Date: 2019-01-01</w:t></w:r>
        </w:p>
        <w:p>
            <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
            <w:r><w:t>1. Obsolete Per Diem</w:t></w:r>
        </w:p>
        <w:p>
            <w:r><w:t>Archived rule: Legacy $15 meal allowance from 2019.</w:t></w:r>
        </w:p>
    </w:body>
</w:document>"""

with zipfile.ZipFile(docx_path, "w") as zf:
    zf.writestr("[Content_Types].xml", content_types)
    zf.writestr("_rels/.rels", rels)
    zf.writestr("word/document.xml", doc_xml)

print("Created:", docx_path, "size:", docx_path.stat().st_size)
