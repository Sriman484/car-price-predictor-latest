import io

try:
    from fpdf import FPDF
    _FPDF_AVAILABLE = True
except Exception:
    _FPDF_AVAILABLE = False


def generate_prediction_pdf(details: dict) -> bytes:
    if not _FPDF_AVAILABLE:
        raise RuntimeError("fpdf not installed")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_font("Arial", size=16)
    pdf.cell(0, 10, txt="Car Price Prediction", ln=True)
    pdf.set_font("Arial", size=12)
    for key, value in details.items():
        pdf.cell(0, 8, txt=f"{key}: {value}", ln=True)
    # Correct way to get PDF as bytes
    pdf_bytes = pdf.output(dest='S').encode('latin1')
    return pdf_bytes


