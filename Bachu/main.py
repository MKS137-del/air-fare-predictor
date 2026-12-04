from pathlib import Path
from datetime import datetime, date
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from database import get_db_connection

app = FastAPI(
    title="Indian Domestic Airfare Predictor API",
    description="Predict domestic Indian flight airfares across all operating airlines with automatic booking lead time, weekend surcharge calculation, and MySQL persistence."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
if not FRONTEND_DIR.exists():
    FRONTEND_DIR = BASE_DIR.parent.parent
MODEL_PATH = BASE_DIR / "app" / "rf_airfare_model.pkl"
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / "rf_airfare_model.pkl"

# Load the serialized Random Forest pipeline once at startup
model = joblib.load(MODEL_PATH)


class FlightInput(BaseModel):
    travel_date: str = Field(
        ...,
        description="Travelling date in YYYY-MM-DD format",
        json_schema_extra={"example": "2026-12-20"}
    )
    source: str = Field(
        ...,
        description="Origin city (e.g., Delhi, Mumbai, Bengaluru, Hyderabad, Kolkata, Chennai, Cochin)",
        json_schema_extra={"example": "Delhi"}
    )
    destination: str = Field(
        ...,
        description="Destination city (e.g., Mumbai, Delhi, Bengaluru, Hyderabad, Ahmedabad, Goa, Cochin)",
        json_schema_extra={"example": "Mumbai"}
    )
    cabin_class: str = Field(
        default="Economy",
        description="Cabin class ('Economy' or 'Business')",
        json_schema_extra={"example": "Economy"}
    )
    departure_time: str = Field(
        default="Morning (6AM-12PM)",
        description="Departure window ('Early Morning (12AM-6AM)', 'Morning (6AM-12PM)', 'Afternoon (12PM-6PM)', 'Evening (6PM-12AM)')",
        json_schema_extra={"example": "Morning (6AM-12PM)"}
    )
    total_stops: str = Field(
        default="non-stop",
        description="Flight stops ('non-stop', '1-stop', '2-stops')",
        json_schema_extra={"example": "non-stop"}
    )
    days_left: int | None = Field(
        default=None,
        ge=1,
        le=90,
        description="Optional booking lead time override (1-90 days) for Book Now vs. Wait window simulation."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "travel_date": "2026-12-20",
                "source": "Delhi",
                "destination": "Mumbai",
                "cabin_class": "Economy",
                "departure_time": "Morning (6AM-12PM)",
                "total_stops": "non-stop"
            }
        }
    }


class AlertRequest(BaseModel):
    user_email: str = Field(
        ...,
        description="Email address for the fare alert",
        json_schema_extra={"example": "traveller@example.com"}
    )
    source_city: str = Field(
        ...,
        description="Origin city",
        json_schema_extra={"example": "Hyderabad"}
    )
    destination_city: str = Field(
        ...,
        description="Destination city",
        json_schema_extra={"example": "Delhi"}
    )
    flight_date: str = Field(
        ...,
        description="Flight date in YYYY-MM-DD format",
        json_schema_extra={"example": "2026-12-20"}
    )
    target_price: float = Field(
        ...,
        gt=0,
        description="Target airfare in INR",
        json_schema_extra={"example": 4500.0}
    )


def log_prediction_to_db(
    source: str,
    destination: str,
    airline: str,
    cabin_class: str,
    total_stops: str,
    flight_date: str,
    days_left: int,
    predicted_price: float,
    recommendation: str
):
    """Logs the best-value prediction into MySQL without blocking the API response on DB errors."""
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        query = """
            INSERT INTO prediction_logs
            (source_city, destination_city, airline, cabin_class, total_stops,
             flight_date, days_left, predicted_price, recommendation)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (
            source,
            destination,
            airline,
            cabin_class,
            total_stops,
            flight_date,
            int(days_left),
            float(predicted_price),
            recommendation
        ))
        conn.commit()
    except Exception as e:
        print(f"MySQL logging error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Airfare prediction API is running with automated date, multi-airline estimation, and MySQL persistence."
    }


@app.get("/", include_in_schema=False)
def serve_dashboard():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/index.html", include_in_schema=False)
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/results.html", include_in_schema=False)
def serve_results():
    return FileResponse(FRONTEND_DIR / "results.html")


@app.get("/styles.css", include_in_schema=False)
def serve_styles():
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_script():
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")


@app.post("/predict")
def predict_fare(flight: FlightInput):
    # 1. Parse and validate travel date
    try:
        travel_dt = datetime.strptime(flight.travel_date, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid travel_date format. Please provide a valid date formatted as YYYY-MM-DD."
        )

    # 2. Automated calendar calculations
    current_date = date.today()
    raw_days_left = (travel_dt - current_date).days
    effective_days_left = flight.days_left if flight.days_left is not None else raw_days_left
    days_left = max(1, min(90, effective_days_left))
    journey_month = travel_dt.month

    # In this dataset, Friday (4) and Sunday (6) capture peak weekend travel surcharges
    is_weekend = 1 if travel_dt.weekday() in [4, 6] else 0

    # 3. Determine available airlines based on cabin class
    # (Only Air India and Vistara offer Business Class cabins; all 5 airlines operate Economy)
    if flight.cabin_class.strip().title() == "Business":
        available_airlines = ["Air India", "Vistara"]
    else:
        available_airlines = ["Air India", "Akasa Air", "IndiGo", "SpiceJet", "Vistara"]

    # 4. Predict fare across each operating airline
    airline_offers = []
    for airline in available_airlines:
        flight_record = pd.DataFrame([{
            "airline": airline,
            "source": flight.source,
            "destination": flight.destination,
            "cabin_class": flight.cabin_class,
            "departure_time": flight.departure_time,
            "total_stops": flight.total_stops,
            "days_left": days_left,
            "journey_month": journey_month,
            "is_weekend": is_weekend
        }])

        pred_fare = float(model.predict(flight_record)[0])
        tier = "Full-Service Carrier" if airline in ["Air India", "Vistara"] else "Low-Cost Carrier"

        airline_offers.append({
            "airline": airline,
            "carrier_type": tier,
            "predicted_fare_inr": round(pred_fare, 2),
            "formatted_fare": f"₹{pred_fare:,.2f}"
        })

    # Sort offers by lowest fare
    airline_offers = sorted(airline_offers, key=lambda x: x["predicted_fare_inr"])
    for rank, offer in enumerate(airline_offers, 1):
        offer["rank"] = rank

    # 5. Derive booking recommendation and log the best-value prediction to MySQL
    if days_left < 15:
        recommendation = "BOOK NOW"
    elif days_left > 45:
        recommendation = "WAIT"
    else:
        recommendation = "FAIR"

    best_offer = airline_offers[0]
    log_prediction_to_db(
        source=flight.source,
        destination=flight.destination,
        airline=best_offer["airline"],
        cabin_class=flight.cabin_class,
        total_stops=flight.total_stops,
        flight_date=flight.travel_date,
        days_left=days_left,
        predicted_price=best_offer["predicted_fare_inr"],
        recommendation=recommendation
    )

    return {
        "status": "success",
        "flight_summary": {
            "route": f"{flight.source} -> {flight.destination}",
            "travel_date": flight.travel_date,
            "day_of_week": travel_dt.strftime("%A"),
            "current_date": str(current_date),
            "booking_lead_days": raw_days_left,
            "effective_days_left": days_left,
            "journey_month": journey_month,
            "is_weekend_surge": bool(is_weekend),
            "cabin_class": flight.cabin_class,
            "departure_time": flight.departure_time,
            "total_stops": flight.total_stops
        },
        "best_value_airline": best_offer["airline"],
        "lowest_fare_formatted": best_offer["formatted_fare"],
        "recommendation": recommendation,
        "all_airline_offers": airline_offers
    }


# ==========================================================
# MySQL Database Endpoints (Routes, History & Price Alerts)
# ==========================================================

@app.get("/routes")
def get_routes():
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT route_code, source_city, destination_city, base_duration_mins FROM routes ORDER BY route_code"
        )
        return {"routes": cursor.fetchall()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@app.get("/history")
def get_history(limit: int = Query(default=10, ge=1, le=50)):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """
            SELECT prediction_id, source_city, destination_city, airline,
                   cabin_class, total_stops, flight_date, days_left,
                   predicted_price, recommendation, created_at
            FROM prediction_logs
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (limit,)
        )
        return {"history": cursor.fetchall()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@app.post("/alerts")
def create_alert(alert: AlertRequest):
    try:
        datetime.strptime(alert.flight_date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid flight_date format. Use YYYY-MM-DD."
        )

    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO price_alerts (user_email, source_city, destination_city, flight_date, target_price)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                alert.user_email,
                alert.source_city,
                alert.destination_city,
                alert.flight_date,
                alert.target_price
            )
        )
        conn.commit()
        return {"status": "success", "message": "Price alert saved", "alert_id": cursor.lastrowid}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@app.get("/alerts")
def get_alerts():
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM price_alerts ORDER BY created_at DESC")
        return {"alerts": cursor.fetchall()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()


@app.delete("/alerts/{alert_id}")
def delete_alert(alert_id: int):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM price_alerts WHERE alert_id = %s", (alert_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found")
        return {"status": "success", "message": f"Alert {alert_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()