import pymupdf
#import fitz
def extract_text_from_pdf(pdf_path):

    document = pymupdf.open(pdf_path)
    pages = []
    for page_number, page in enumerate(document):
        text = page.get_text()
        if text.strip():
            pages.append({
                "page_number": page_number + 1,
                "text": text
            })
    document.close()
    return pages


if __name__ == "__main__":
    pdf_path = "data/raw/making-sense-of-animal-research-march-2008.pdf"
    pages = extract_text_from_pdf(pdf_path)
    print(f"Extracted {len(pages)} pages")
    for page in pages[:2]:
        print("\n==============================")
        print(f"PAGE {page['page_number']}")
        print("==============================")
        print(page["text"][:1000])