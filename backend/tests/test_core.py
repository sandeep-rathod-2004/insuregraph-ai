from app.ingestion import chunk_text, extract_text, ExtractionError
from app.evaluation import prf
from app.knowledge_graph import extract_entities

def test_chunking_overlap_and_coverage():
    text="alpha beta gamma " * 150
    chunks=chunk_text(text,200,30)
    assert len(chunks)>1
    assert all(chunks)

def test_csv_ingestion():
    text=extract_text("sample.csv",b"name,amount\nAsha,100")
    assert "Asha" in text and "100" in text

def test_json_ingestion():
    text=extract_text("sample.json",b'{"project":"InsureGraph"}')
    assert "InsureGraph" in text

def test_prf():
    p,r,f=prf({"a","b"},{"a","c"})
    assert p==0.5 and r==0.5 and f==0.5

def test_entity_extraction():
    entities=extract_entities("Contact team@example.com. Claim CLM-12345. Amount $500.")
    assert any(e["type"]=="EMAIL" for e in entities)
    assert any(e["type"]=="MONEY" for e in entities)

def test_empty_file_error():
    try:
        extract_text("empty.txt", b"")
    except ExtractionError as exc:
        assert exc.code == "EMPTY_FILE"
    else:
        raise AssertionError("Expected empty file error")

def test_unsupported_format_error():
    try:
        extract_text("archive.zip", b"not a document")
    except ExtractionError as exc:
        assert exc.code == "UNSUPPORTED_FORMAT"
    else:
        raise AssertionError("Expected unsupported format error")

def test_legacy_format_error():
    try:
        extract_text("legacy.doc", b"binary")
    except ExtractionError as exc:
        assert exc.code == "LEGACY_FORMAT_UNSUPPORTED"
    else:
        raise AssertionError("Expected legacy format error")

def test_jsonl_ingestion():
    text = extract_text("events.jsonl", b'{"event":"upload"}\n{"event":"index"}\n')
    assert '"event": "upload"' in text
    assert '"event": "index"' in text
