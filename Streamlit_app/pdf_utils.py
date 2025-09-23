import io

try:
    from fpdf import FPDF   # pyright: ignore[reportMissingModuleSource]
    _FPDF_AVAILABLE = True
except ImportError as e:
    print(f"FPDF import error: {e}")
    _FPDF_AVAILABLE = False
except Exception as e:
    print(f"FPDF initialization error: {e}")
    _FPDF_AVAILABLE = False


def generate_prediction_pdf(details: dict) -> bytes:
    if not _FPDF_AVAILABLE:
        raise RuntimeError("fpdf not installed")
    
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        
        # Use Helvetica font (standard PDF font that supports basic characters)
        pdf.set_font("Helvetica", size=16)
        # Be compatible with both PyFPDF (txt/ln) and fpdf2 (text/new_x/new_y)
        try:
            pdf.cell(0, 10, text="Car Price Prediction", new_x="LMARGIN", new_y="NEXT")
        except TypeError:
            pdf.cell(0, 10, "Car Price Prediction", ln=True)
        
        pdf.set_font("Helvetica", size=12)
        
        for key, value in details.items():
            # Replace rupee symbol with "Rs." for PDF compatibility
            safe_value = str(value).replace("₹", "Rs.")
            try:
                pdf.cell(0, 8, text=f"{key}: {safe_value}", new_x="LMARGIN", new_y="NEXT")
            except TypeError:
                pdf.cell(0, 8, f"{key}: {safe_value}", ln=True)
        
        # Return bytes in a way that works for both libraries
        try:
            pdf_bytes = pdf.output()
            # fpdf2 returns bytes; PyFPDF returns str
            if isinstance(pdf_bytes, str):
                pdf_bytes = pdf_bytes.encode('latin1')
        except TypeError:
            # Older PyFPDF signature
            pdf_bytes = pdf.output(dest='S')
            if isinstance(pdf_bytes, str):
                pdf_bytes = pdf_bytes.encode('latin1')
        return pdf_bytes
    except Exception as e:
        raise RuntimeError(f"PDF generation failed: {str(e)}")


def test_pdf_generation():
    """Test function to verify PDF generation works"""
    test_details = {
        "Car Name": "Test Car",
        "Year": "2020",
        "Predicted Price": "Rs.5,00,000"
    }
    try:
        pdf_bytes = generate_prediction_pdf(test_details)
        print(f"PDF generation successful. Generated {len(pdf_bytes)} bytes")
        return True
    except Exception as e:
        print(f"PDF generation test failed: {e}")
        return False


if __name__ == "__main__":
    # Test PDF generation when run directly
    test_pdf_generation()


