import io

try:
    from fpdf import FPDF 
    _FPDF_AVAILABLE = True
except ImportError as e:
    print(f"[PDF] Import error: {e}")
    _FPDF_AVAILABLE = False
except Exception as e:
    print(f"[PDF] Unexpected initialization error: {e}")
    _FPDF_AVAILABLE = False


def generate_prediction_pdf(details: dict) -> bytes:
    """
    Generate a PDF containing prediction details.

    Parameters
    ----------
    details : dict
        Key-value pairs to print in the PDF.

    Returns
    -------
    bytes
        PDF file content as bytes.
    """
    if not _FPDF_AVAILABLE:
        raise RuntimeError(
            "fpdf is not available. Install with: pip install fpdf2"
        )

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Helvetica", size=16)
        try:
            pdf.cell(0, 10, text="Car Price Prediction", new_x="LMARGIN", new_y="NEXT")
        except TypeError:
            pdf.cell(0, 10, "Car Price Prediction", ln=True)

        pdf.set_font("Helvetica", size=12)
        for key, value in details.items():
            safe_value = str(value).replace("₹", "Rs.")
            try:
                pdf.cell(0, 8, text=f"{key}: {safe_value}", new_x="LMARGIN", new_y="NEXT")
            except TypeError:
                pdf.cell(0, 8, f"{key}: {safe_value}", ln=True)

        # Output as bytes (fpdf2 returns bytes by default; PyFPDF returns str)
        try:
            pdf_bytes = pdf.output()  # fpdf2
            if isinstance(pdf_bytes, str):
                pdf_bytes = pdf_bytes.encode("latin1")
        except TypeError:
            # PyFPDF
            pdf_bytes = pdf.output(dest="S")
            if isinstance(pdf_bytes, str):
                pdf_bytes = pdf_bytes.encode("latin1")

        return pdf_bytes

    except Exception as e:
        raise RuntimeError(f"PDF generation failed: {e}")


def test_pdf_generation():
    """
    Simple test to verify PDF generation works and prints byte size.
    """
    test_details = {
        "Car Name": "Test Car",
        "Year": "2020",
        "Predicted Price": "Rs.5,00,000",
    }
    try:
        pdf_bytes = generate_prediction_pdf(test_details)
        print(f"[PDF] Generation successful ({len(pdf_bytes)} bytes)")
        return True
    except Exception as e:
        print(f"[PDF] Generation failed: {e}")
        return False


if __name__ == "__main__":
    test_pdf_generation()
