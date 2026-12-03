"""Test script for Step 3: Document Ingestion Pipeline."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_pdf_parsing():
    """Test PDF parsing with unstructured."""
    print("Testing PDF parsing...")
    try:
        from ingestion import parse_pdf

        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
        elements = parse_pdf(str(pdf_path))

        print(f"  [OK] Parsed {len(elements)} elements")

        # Check element types
        text_count = sum(1 for e in elements if e.element_type == "text")
        table_count = sum(1 for e in elements if e.element_type == "table")
        image_count = sum(1 for e in elements if e.element_type == "image")

        print(f"       Text: {text_count}, Tables: {table_count}, Images: {image_count}")

        # Verify content
        if text_count > 0:
            print(f"  [OK] First text element: {elements[0].content[:100]}...")

        return len(elements) > 0

    except Exception as e:
        print(f"  [FAIL] PDF parsing failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_table_extraction():
    """Test table extraction."""
    print("\nTesting table extraction...")
    try:
        from ingestion import parse_pdf, extract_table_from_element

        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
        elements = parse_pdf(str(pdf_path))

        table_elements = [e for e in elements if e.element_type == "table"]

        if not table_elements:
            print("  [WARN] No tables found in PDF")
            return True

        for i, elem in enumerate(table_elements[:3]):
            table_data = extract_table_from_element(elem)
            print(f"  [OK] Table {i+1}: {len(table_data.headers)} headers, {len(table_data.rows)} rows")
            if table_data.markdown:
                print(f"       Markdown preview: {table_data.markdown[:200]}...")

        return True

    except Exception as e:
        print(f"  [FAIL] Table extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_chunking():
    """Test text chunking."""
    print("\nTesting text chunking...")
    try:
        from ingestion import parse_pdf, create_chunker

        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
        elements = parse_pdf(str(pdf_path))

        text_elements = [e for e in elements if e.element_type == "text"]

        chunker = create_chunker(chunk_size=512, chunk_overlap=50)
        chunks = chunker.chunk_elements(text_elements, "test")

        print(f"  [OK] Created {len(chunks)} chunks from {len(text_elements)} text elements")

        if chunks:
            print(f"       First chunk: {chunks[0].content[:100]}...")
            print(f"       Chunk metadata: {chunks[0].metadata}")

        return len(chunks) > 0

    except Exception as e:
        print(f"  [FAIL] Chunking failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_image_describer():
    """Test image describer (requires Groq API key)."""
    print("\nTesting image describer...")
    try:
        from ingestion import ImageDescriber, parse_pdf
        import os

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key == "your_groq_api_key_here":
            print("  [WARN] GROQ_API_KEY not set - skipping image description test")
            return True

        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
        elements = parse_pdf(str(pdf_path))

        image_elements = [e for e in elements if e.element_type == "image"]

        if not image_elements:
            print("  [WARN] No images found in PDF")
            return True

        # Test with first image that has base64 data
        describer = ImageDescriber()
        for elem in image_elements[:1]:
            img_b64 = elem.metadata.get("image_base64", "")
            if img_b64:
                desc = describer.describe_image(img_b64)
                print(f"  [OK] Image description: {desc.description[:200]}...")
                return True

        print("  [WARN] No image with base64 data found")
        return True

    except Exception as e:
        print(f"  [FAIL] Image describer failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline():
    """Test full ingestion pipeline."""
    print("\nTesting full ingestion pipeline...")
    try:
        from ingestion import IngestionPipeline, ingest_pdf
        import os

        pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"

        # Check if Groq API key is available
        api_key = os.getenv("GROQ_API_KEY")
        describe_images = bool(api_key and api_key != "your_groq_api_key_here")

        if not describe_images:
            print("  [WARN] GROQ_API_KEY not set - running without image descriptions")

        doc = ingest_pdf(str(pdf_path), describe_images=describe_images)

        print(f"  [OK] Document ingested: {doc.document_id}")
        print(f"       Text chunks: {len(doc.text_chunks)}")
        print(f"       Table chunks: {len(doc.table_chunks)}")
        print(f"       Image chunks: {len(doc.image_chunks)}")
        print(f"       Total chunks: {doc.total_chunks}")

        # Verify chunks have content
        for chunk_type, chunks in [("text", doc.text_chunks), ("table", doc.table_chunks), ("image", doc.image_chunks)]:
            if chunks:
                print(f"       Sample {chunk_type}: {chunks[0].content[:100]}...")

        return doc.total_chunks > 0

    except Exception as e:
        print(f"  [FAIL] Full pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all ingestion tests."""
    print("=" * 60)
    print("Step 3: Document Ingestion Pipeline Verification")
    print("=" * 60)

    results = []
    results.append(("PDF Parsing", test_pdf_parsing()))
    results.append(("Table Extraction", test_table_extraction()))
    results.append(("Text Chunking", test_chunking()))
    results.append(("Image Describer", test_image_describer()))
    results.append(("Full Pipeline", test_full_pipeline()))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n[PASS] Step 3 verification PASSED - Ready for Step 4!")
        return 0
    else:
        print("\n[FAIL] Step 3 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())