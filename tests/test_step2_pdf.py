"""Test script for Step 2: PDF Document Verification."""

import sys
from pathlib import Path

def test_pdf_validity():
    """Test that the PDF is valid and has content."""
    print("Testing PDF validity...")
    pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"

    if not pdf_path.exists():
        print(f"  [FAIL] PDF not found at {pdf_path}")
        return False

    file_size = pdf_path.stat().st_size
    print(f"  [OK] PDF found: {pdf_path}")
    print(f"  [OK] File size: {file_size / 1024:.1f} KB")

    if file_size < 100 * 1024:  # Less than 100KB
        print("  [WARN] PDF seems too small")
        return False

    return True


def test_pdf_content():
    """Test PDF content using PyMuPDF."""
    print("\nTesting PDF content extraction...")
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("  [WARN] PyMuPDF not installed - installing...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "pymupdf"], check=True)
        import fitz

    pdf_path = Path(__file__).parent.parent / "data" / "raw" / "attention_is_all_you_need.pdf"
    doc = fitz.open(pdf_path)

    print(f"  [OK] Pages: {doc.page_count}")

    if doc.page_count < 5:
        print("  [WARN] PDF has fewer than 5 pages")
        doc.close()
        return False

    # Check first few pages for text
    text_found = False
    tables_found = False
    images_found = False

    for page_num in range(min(5, doc.page_count)):
        page = doc[page_num]
        text = page.get_text()
        if text.strip():
            text_found = True

        # Check for images
        images = page.get_images()
        if images:
            images_found = True

        # Simple table detection (look for tabular patterns)
        if "|" in text or "\t" in text:
            tables_found = True

    doc.close()

    print(f"  [OK] Text content: {'Found' if text_found else 'Not found'}")
    print(f"  [OK] Images: {'Found' if images_found else 'Not found'}")
    print(f"  [OK] Tables: {'Potentially found' if tables_found else 'Not detected in first 5 pages'}")

    return True


def main():
    """Run PDF verification tests."""
    print("=" * 60)
    print("Step 2: PDF Document Verification")
    print("=" * 60)

    results = []
    results.append(("PDF Validity", test_pdf_validity()))
    results.append(("PDF Content", test_pdf_content()))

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
        print("\n[PASS] Step 2 verification PASSED - Ready for Step 3!")
        return 0
    else:
        print("\n[FAIL] Step 2 verification FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())