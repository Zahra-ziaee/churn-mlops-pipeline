
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict, model_validator


# --------------------------------------------------
# Project Path
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict_churn
from src.train import load_model


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "A FastAPI service for predicting telecom "
        "customer churn risk using a 25-feature model."
    ),
    version="1.1.0",
)


# --------------------------------------------------
# Customer Input Schema - 25 Required Features
# --------------------------------------------------

InternetServiceOption = Literal["Yes", "No", "No Internet Service"]


class CustomerInput(BaseModel):

    # Reject unknown or extra input fields
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Demographic features
    gender: Literal["Male", "Female"] = Field(...)
    age: int = Field(..., ge=18, le=100)
    married: Literal["Yes", "No"] = Field(...)
    number_of_dependents: int = Field(..., ge=0)

    # Customer relationship features
    number_of_referrals: int = Field(..., ge=0)
    tenure_in_months: int = Field(..., ge=0)
    offer: Literal["No Offer", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"] = Field(...)

    # Phone services
    phone_service: Literal["Yes", "No"] = Field(...)
    avg_monthly_long_distance_charges: float = Field(
        ..., ge=0
    )
    multiple_lines: Literal["Yes", "No", "No Phone Service"] = Field(...)

    # Internet services
    internet_service: Literal["Yes", "No"] = Field(...)
    internet_type: Literal["Cable", "DSL", "Fiber Optic", "No Internet Service"] = Field(...)
    avg_monthly_gb_download: float = Field(..., ge=0)

    # Additional services
    online_security: InternetServiceOption = Field(...)
    online_backup: InternetServiceOption = Field(...)
    device_protection_plan: InternetServiceOption = Field(...)
    premium_tech_support: InternetServiceOption = Field(...)

    # Streaming services
    streaming_tv: InternetServiceOption = Field(...)
    streaming_movies: InternetServiceOption = Field(...)
    streaming_music: InternetServiceOption = Field(...)
    unlimited_data: InternetServiceOption = Field(...)

    # Contract and billing
    contract: Literal["Month-to-Month", "One Year", "Two Year"] = Field(...)
    paperless_billing: Literal["Yes", "No"] = Field(...)
    payment_method: Literal["Bank Withdrawal", "Credit Card", "Mailed Check"] = Field(...)
    monthly_charge: float = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_service_consistency(self):
        has_phone = self.phone_service == "Yes"
        if has_phone == (self.multiple_lines == "No Phone Service"):
            raise ValueError("Multiple Lines must agree with Phone Service.")
        if not has_phone and self.avg_monthly_long_distance_charges != 0:
            raise ValueError("Long-distance charges must be zero without phone service.")

        has_internet = self.internet_service == "Yes"
        internet_fields = (
            self.internet_type, self.online_security, self.online_backup,
            self.device_protection_plan, self.premium_tech_support,
            self.streaming_tv, self.streaming_movies, self.streaming_music,
            self.unlimited_data,
        )
        if any(has_internet == (value == "No Internet Service")
               for value in internet_fields):
            raise ValueError("Internet type and add-ons must agree with Internet Service.")
        if not has_internet and self.avg_monthly_gb_download != 0:
            raise ValueError("Monthly GB download must be zero without internet service.")
        return self


# --------------------------------------------------
# Convert API Input to Model Input
# --------------------------------------------------

def convert_api_input_to_model_input(
    customer: CustomerInput,
) -> dict:
    """
    Convert snake_case API fields to the original
    dataset column names expected by the trained
    25-feature churn model.
    """

    return {
        "Gender": customer.gender,
        "Age": customer.age,
        "Married": customer.married,
        "Number of Dependents": customer.number_of_dependents,
        "Number of Referrals": customer.number_of_referrals,
        "Tenure in Months": customer.tenure_in_months,
        "Offer": customer.offer,
        "Phone Service": customer.phone_service,
        "Avg Monthly Long Distance Charges": (
            customer.avg_monthly_long_distance_charges
        ),
        "Multiple Lines": customer.multiple_lines,
        "Internet Service": customer.internet_service,
        "Internet Type": customer.internet_type,
        "Avg Monthly GB Download": (
            customer.avg_monthly_gb_download
        ),
        "Online Security": customer.online_security,
        "Online Backup": customer.online_backup,
        "Device Protection Plan": (
            customer.device_protection_plan
        ),
        "Premium Tech Support": (
            customer.premium_tech_support
        ),
        "Streaming TV": customer.streaming_tv,
        "Streaming Movies": customer.streaming_movies,
        "Streaming Music": customer.streaming_music,
        "Unlimited Data": customer.unlimited_data,
        "Contract": customer.contract,
        "Paperless Billing": customer.paperless_billing,
        "Payment Method": customer.payment_method,
        "Monthly Charge": customer.monthly_charge,
    }


# --------------------------------------------------
# Root Endpoint
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Customer Churn Prediction API is running.",
        "docs": "/docs",
    }


# --------------------------------------------------
# Health Check Endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():
    try:
        model = load_model()
        if (len(model.feature_names_in_) != 25
                or list(model.classes_) != [0, 1]
                or not callable(model.predict_proba)):
            raise ValueError("Unexpected model contract")
    except Exception:
        raise HTTPException(status_code=503, detail="Model unavailable") from None
    return {
        "status": "healthy",
        "model": "Gradient Boosting churn model",
        "feature_count": 25,
    }


# --------------------------------------------------
# Prediction Endpoint
# --------------------------------------------------

@app.post("/predict")
def predict(customer: CustomerInput):
    """
    Validate customer input, convert field names,
    and return churn prediction results.
    """

    customer_data = convert_api_input_to_model_input(
        customer
    )

    prediction_result = predict_churn(customer_data)

    return prediction_result
