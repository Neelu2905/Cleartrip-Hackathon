import json
import os
import serpapi
from agno.agent import Agent
from agno.tools.serpapi import SerpApiTools
from agno.models.google import Gemini
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

SERPAPI_KEY = os.getenv("SERPAPI_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is missing. Add it to .env and restart the app."
    )
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

def format_datetime(iso_string):
    """Formats a datetime string to a readable format.
    Accepts 'YYYY-%m-%d %H:%M' and ISO-8601 like 'YYYY-%m-%dT%H:%M[:%S][%z]'.
    """
    if not iso_string:
        return "N/A"
    s = str(iso_string).strip()
    # Try original format
    try:
        dt = datetime.strptime(s, "%Y-%m-%d %H:%M")
        return dt.strftime("%b-%d, %Y | %I:%M %p")
    except Exception:
        pass
    # Try ISO-8601 variants
    try:
        # Normalize trailing Z
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        # If no timezone and has 'T', fromisoformat still works for naive
        dt = datetime.fromisoformat(s)
        return dt.strftime("%b-%d, %Y | %I:%M %p")
    except Exception:
        return "N/A"

def fetch_flights(source, destination, departure_date, return_date):
    """Fetches flight data from the Google Flights API via SerpApi."""
    params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "return_date": str(return_date),
        "currency": "INR",
        "hl": "en",
        "api_key": SERPAPI_KEY
    }
    try:
        search = serpapi.search(params)
        results = search.as_dict()
        return results
    except Exception as e:
        print(f"Error fetching flights: {e}")
        return {}

def extract_cheapest_flights(flight_data):
    """Extracts the top 3 cheapest flights from the flight data."""
    candidates = list(flight_data.get("best_flights") or [])
    # Fallback pools that sometimes appear in SerpApi responses
    fallback_pools = []
    for key in [
        "other_flights",
        "results",
        "search_results",
        "flights",
    ]:
        val = flight_data.get(key)
        if isinstance(val, list):
            fallback_pools.extend(val)
        elif isinstance(val, dict):
            # Try to harvest lists from nested dicts if any
            for v in val.values():
                if isinstance(v, list):
                    fallback_pools.extend(v)
    # Deduplicate while preserving order
    seen = set()
    def _key(f):
        # Use tuple of airline + times + price where possible
        flights = (f or {}).get("flights") or []
        first = flights[0] if flights else {}
        last = flights[-1] if flights else {}
        return (
            first.get("airline"),
            first.get("departure_airport", {}).get("time"),
            last.get("arrival_airport", {}).get("time"),
            (f or {}).get("price"),
        )
    for f in fallback_pools:
        k = _key(f)
        if k not in seen:
            seen.add(k)
            candidates.append(f)
    # Sort and take top 3 by price
    try:
        sorted_flights = sorted(candidates, key=lambda x: x.get("price", float("inf")))
    except Exception:
        sorted_flights = candidates
    return sorted_flights[:3]

def fetch_booking_token(flight_details, params):
    """Fetches a booking token for a specific flight."""
    try:
        departure_token = flight_details.get("departure_token", "")
        if departure_token:
            params_with_token = {
                **params,
                "departure_token": departure_token
            }
            search_with_token = serpapi.search(params_with_token)
            results_with_booking = search_with_token.as_dict()
            booking_token = results_with_booking['best_flights'][0]['booking_token']
            return booking_token
    except Exception as e:
        print(f"Error fetching booking token: {e}")
        return None

# Initialize AI Agents
researcher = Agent(
    name="Researcher",
    instructions=[
        "Identify the travel destination specified by the user.",
        "Gather detailed information on the destination, including climate, culture, and safety tips.",
        "Find popular attractions, landmarks, and must-visit places.",
        "Search for activities that match the user’s interests and travel style.",
        "Prioritize information from reliable sources and official travel guides.",
        "Provide well-structured summaries with key insights and recommendations."
    ],
    model=Gemini(id="gemini-1.5-flash"),
    tools=[SerpApiTools(api_key=SERPAPI_KEY)],
    add_datetime_to_instructions=True,
)

planner = Agent(
    name="Planner",
    instructions=[
        "Gather details about the user's travel preferences and budget.",
        "Create a detailed itinerary with scheduled activities and estimated costs.",
        "Ensure the itinerary includes transportation options and travel time estimates.",
        "Optimize the schedule for convenience and enjoyment.",
        "Present the itinerary in a structured format.",
        # Strong output constraints to ensure parsable itinerary
        "Always output a day-by-day plan with headings: 'Day 1:', 'Day 2:', etc.",
        "Under each day, include 5–8 items with explicit 24h times formatted as 'HH:MM-HH:MM Activity name'.",
        "Do not ask the user questions or request more information. If any detail is missing, infer reasonable defaults and proceed.",
        "Do not include introductions, explanations, or closing remarks. Output only the itinerary days and items.",
    ],
    model=Gemini(id="gemini-1.5-flash"),
    add_datetime_to_instructions=True,
)

hotel_restaurant_finder = Agent(
    name="Hotel & Restaurant Finder",
    instructions=[
        "Identify key locations in the user's travel itinerary.",
        "Search for highly rated hotels near those locations.",
        "Search for top-rated restaurants based on cuisine preferences and proximity.",
        "Prioritize results based on user preferences, ratings, and availability.",
        "Provide direct booking links or reservation options where possible.",
        "Mention hotel and restaurant names explicitly."
    ],
    model=Gemini(id="gemini-1.5-flash"),
    tools=[SerpApiTools(api_key=SERPAPI_KEY)],
    add_datetime_to_instructions=True,
)

# -------- Live data via SerpApi (Google Hotels / Google Local) --------
def fetch_hotels_live(city: str, check_in_date: str, check_out_date: str, adults: int = 2, currency: str = "INR"):
    """Fetch hotels from SerpApi Google Hotels. Returns simplified list of dicts."""
    params = {
        "engine": "google_hotels",
        "q": f"hotels in {city}",
        "check_in_date": str(check_in_date),
        "check_out_date": str(check_out_date),
        "adults": adults,
        "currency": currency,
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }
    try:
        search = serpapi.search(params)
        data = search.as_dict() or {}
        props = data.get("properties") or []
        results = []
        for p in props:
            links = p.get("booking_links") or []
            book_link = links[0].get("link") if links else p.get("link")
            price = p.get("rate_per_night") or p.get("price") or p.get("rate_per_night_extracted")
            coords = p.get("gps_coordinates") or {}
            results.append({
                "name": p.get("name"),
                "rating": p.get("overall_rating"),
                "reviews": p.get("reviews"),
                "price": price,
                "address": p.get("address"),
                "link": book_link,
                "lat": coords.get("latitude"),
                "lng": coords.get("longitude"),
            })
        return results
    except Exception as e:
        print(f"Error fetch_hotels_live: {e}")
        return []

def fetch_restaurants_live(city: str, cuisine: str = "", limit: int = 10):
    """Fetch restaurants from SerpApi Google Local. Returns simplified list of dicts."""
    q = f"{cuisine} restaurants in {city}".strip()
    params = {
        "engine": "google_local",
        "q": q,
        "hl": "en",
        "api_key": SERPAPI_KEY,
    }
    try:
        search = serpapi.search(params)
        data = search.as_dict() or {}
        items = data.get("local_results") or []
        results = []
        for it in items[:limit]:
            results.append({
                "name": it.get("title"),
                "rating": it.get("rating"),
                "reviews": it.get("reviews"),
                "price_level": it.get("price"),
                "address": it.get("address"),
                "hours": it.get("hours"),
                "website": it.get("website") or it.get("link"),
                "phone": it.get("phone"),
            })
        return results
    except Exception as e:
        print(f"Error fetch_restaurants_live: {e}")
        return []