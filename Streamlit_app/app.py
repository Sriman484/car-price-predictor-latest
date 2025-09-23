import streamlit as st
import requests
from requests.exceptions import RequestException, ConnectionError, Timeout
import json
import pandas as pd
from pdf_utils import generate_prediction_pdf

API_URL = "http://127.0.0.1:8000" 

import pandas as pd
import os

dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Data", "cleaned_car_data.csv")

try:
    possible_paths = [
        dataset_path,
        os.path.join("Data", "cleaned_car_data.csv"),
        os.path.join("..", "Data", "cleaned_car_data.csv"),
        os.path.join(os.getcwd(), "Data", "cleaned_car_data.csv")
    ]
    
    df = None
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            print(f"Successfully loaded dataset from: {path}")
            break
    
    if df is not None:
        CAR_NAMES = sorted(df['Car_Name'].unique().tolist())
        print(f"Loaded {len(CAR_NAMES)} car names from dataset")
    else:
        raise Exception("Could not find dataset file")
        
except Exception as e:
    print(f"Error loading car names: {e}")
    CAR_NAMES = [
        'Maruti 800 AC', 'Maruti Wagon R LXI Minor', 'Hyundai Verna 1.6 SX',
        'Datsun RediGO T Option', 'Honda Amaze VX i-DTEC', 'Maruti Alto LX BSIII',
        'Hyundai Xcent 1.2 Kappa S', 'Tata Indigo Grand Petrol', 'Hyundai Creta 1.6 VTVT S',
        'Maruti Celerio Green VXI', 'Chevrolet Sail 1.2 Base'
    ]

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Car Price Prediction")

# Display car count
st.info(f"📊 **{len(CAR_NAMES)}** car models available in our database")

# Sidebar for inputs
st.sidebar.header("Input Car Features")

car_name = st.sidebar.selectbox("Car Name", options=CAR_NAMES)

# Year with current year as max
from datetime import datetime
current_year = datetime.now().year
year = st.sidebar.number_input("Year", min_value=1900, max_value=current_year, value=2015)

# Better labeling and validation for price (updated for new dataset range)
present_price_input = st.sidebar.text_input("Present Price (in rupees)", value="5,00,000", help="Use Indian format: 5,00,000 (5 lakhs)")

# Convert comma-separated input to float
try:
    present_price = float(present_price_input.replace(",", ""))
    if present_price < 0 or present_price > 5000000:
        st.sidebar.warning("Price should be between ₹0 and ₹50,00,000")
        present_price = max(0, min(present_price, 5000000))
except ValueError:
    present_price = 500000.0  # Default to 5 lakhs if invalid input
    st.sidebar.error("Invalid price format. Using default: ₹5,00,000")

# Driven KMs with comma-separated format
driven_kms_input = st.sidebar.text_input("Driven KMs", value="30,000", help="Use Indian format: 30,000")

# Convert comma-separated input to int
try:
    driven_kms = int(driven_kms_input.replace(",", ""))
    if driven_kms < 0 or driven_kms > 1000000:
        st.sidebar.warning("KMs should be between 0 and 10,00,000")
        driven_kms = max(0, min(driven_kms, 1000000))
except ValueError:
    driven_kms = 30000  # Default to 30,000 if invalid input
    st.sidebar.error("Invalid KMs format. Using default: 30,000")

# Mileage (fuel efficiency) input – informational only; not sent to API
def format_indian_number(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    last3 = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts + [last3])

mileage_kmpl = st.sidebar.number_input(
    "Mileage (km/l)", min_value=5.0, max_value=35.0, value=15.0, step=0.5,
    help="Vehicle fuel efficiency. Higher mileage can slightly increase price."
)

# Dropdown options
fuel_type = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
selling_type = st.sidebar.selectbox("Selling Type", ["Dealer", "Individual"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])

# Owner with better labels
owner_options = {
    "First Owner": 0,
    "Second Owner": 1,
    "Third Owner": 2,
    "Fourth & Above Owner": 3
}
owner_label = st.sidebar.selectbox("Owner", list(owner_options.keys()))
owner = owner_options[owner_label]

# Validation
if st.sidebar.button("Validate Inputs"):
    if not car_name.strip():
        st.sidebar.error("Please enter a car name")
    elif year > current_year:
        st.sidebar.error(f"Year cannot be greater than {current_year}")
    elif present_price <= 0:
        st.sidebar.error("Present price must be greater than 0")
    elif driven_kms < 0:
        st.sidebar.error("Driven KMs cannot be negative")
    else:
        st.sidebar.success("All inputs are valid!")

# Prepare input data
input_data = {
    "Car_Name": car_name.strip(),
    "Year": int(year),
    "Present_Price": float(present_price),
    "Driven_kms": int(driven_kms),
    "Fuel_Type": fuel_type,
    "Selling_type": selling_type,
    "Transmission": transmission,
    "Owner": int(owner)
}
input_data["Mileage_kmpl"] = float(mileage_kmpl)

# Display input data
st.subheader("📋 Input Summary")
col1, col2 = st.columns(2)

with col1:
    st.write(f"**Car Name:** {input_data['Car_Name']}")
    st.write(f"**Year:** {input_data['Year']}")
    st.write(f"**Present Price:** ₹{input_data['Present_Price']:,.0f}")
    st.write(f"**Driven KMs:** {input_data['Driven_kms']:,} km")
    # Indian formatting for KMs
    st.write(f"**Driven KMs (India):** {format_indian_number(input_data['Driven_kms'])} km")

with col2:
    st.write(f"**Fuel Type:** {input_data['Fuel_Type']}")
    st.write(f"**Selling Type:** {input_data['Selling_type']}")
    st.write(f"**Transmission:** {input_data['Transmission']}")
    st.write(f"**Owner:** {owner_label}")
    st.write(f"**Mileage:** {mileage_kmpl:.1f} km/l")

# Prediction buttons
st.subheader("🔮 Predictions")
col1, col2 = st.columns(2)

with col1:
    predict_btn = st.button("🎯 Predict Best Model", use_container_width=True)

# Hint about effect of mileage on price
st.caption("Note: Increasing Driven KMs will generally decrease the predicted price.")

# Helper function for API calls
def make_api_request(endpoint, data):
    """Make API request with proper error handling"""
    try:
        response = requests.post(
            f"{API_URL}/{endpoint}", 
            json=data, 
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()  # Raises an HTTPError for bad responses
        return response.json(), None
    except ConnectionError:
        return None, "❌ Cannot connect to the API server. Please check if the FastAPI server is running."
    except Timeout:
        return None, "⏱️ Request timed out. The server might be busy."
    except requests.exceptions.HTTPError as e:
        if response.status_code == 422:
            return None, f"❌ Invalid input data: {response.text}"
        else:
            return None, f"❌ Server error ({response.status_code}): {response.text}"
    except RequestException as e:
        return None, f"❌ Request failed: {str(e)}"
    except json.JSONDecodeError:
        return None, "❌ Invalid response format from server"

# Validation before making requests
def validate_inputs():
    """Validate inputs before making API calls"""
    errors = []
    
    if not input_data['Car_Name'].strip():
        errors.append("Car name is required")
    
    if input_data['Year'] > current_year:
        errors.append(f"Year cannot be greater than {current_year}")

    if input_data['Present_Price'] <= 0:
        errors.append("Present price must be greater than 0")

    if input_data['Driven_kms'] < 0:
        errors.append("Driven KMs cannot be negative")
    
    return errors

# Handle best model prediction
if predict_btn:
    validation_errors = validate_inputs()
    
    if validation_errors:
        st.error("Please fix the following issues:")
        for error in validation_errors:
            st.error(f"• {error}")
    else:
        with st.spinner("🔍 Finding the best model..."):
            result, error = make_api_request("predict/best", input_data)
            
            if error:
                st.error(error)
            elif result:
                st.success("✅ Prediction completed!")
                
                # Display best model result
                st.subheader("🏆 Best Model Result")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        label="Best Model",
                        value=result['best_model'].replace('_', ' ').title()
                    )
                
                with col2:
                    # Indian currency formatting
                    price_val = int(result['predicted_price'])
                    st.metric(label="Predicted Price", value=f"₹{format_indian_number(price_val)}")
                
                with col3:
                    st.metric(
                        label="Confidence",
                        value=f"{result['confidence']*100:.2f}%"
                    )
                
                # Show all results in expandable section
                with st.expander("📊 All Model Results"):
                    for model, res in result["all_results"].items():
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.write(f"**{model.replace('_', ' ').title()}**")
                        with col2:
                            st.write(f"₹{format_indian_number(int(res['prediction']))} ({res['confidence']*100:.2f}%)")

                # Download PDF (no model name)
                pdf_details = {
                    "Car Name": input_data['Car_Name'],
                    "Year": input_data['Year'],
                    "Present Price": f"₹{format_indian_number(int(input_data['Present_Price']))}",
                    "Driven KMs": format_indian_number(int(input_data['Driven_kms'])),
                    "Fuel Type": input_data['Fuel_Type'],
                    "Selling Type": input_data['Selling_type'],
                    "Transmission": input_data['Transmission'],
                    "Owner": owner_label,
                    "Mileage": f"{mileage_kmpl:.1f} km/l",
                    "Predicted Price": f"₹{format_indian_number(int(result['predicted_price']))}",
                    "Confidence": f"{result['confidence']*100:.2f}%",
                }
                try:
                    pdf_bytes = generate_prediction_pdf(pdf_details)
                    st.download_button(
                        label="⬇️ Download Prediction PDF",
                        data=bytes(pdf_bytes),
                        file_name="car_price_prediction.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"PDF generation failed: {str(e)}")
                    st.info("If you see 'fpdf not installed', please install it with: pip install fpdf2")

# Footer
st.markdown("---")
st.markdown("*Make sure your FastAPI server is running on the specified URL before making predictions.*")