import streamlit as st
import json
import os
from datetime import datetime, timedelta
import re
import pandas as pd
import plotly.express as px
import io
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from agents import (
    fetch_flights, 
    extract_cheapest_flights, 
    format_datetime, 
    researcher, 
    planner, 
    hotel_restaurant_finder,
    fetch_booking_token,
    fetch_hotels_live,
    fetch_restaurants_live,
)

# Set up Streamlit UI with a travel-friendly theme
st.set_page_config(page_title="🌍 Cleartrip Travel Planner", layout="wide")

"""
Session state initialization for persistent context and chat updates
"""
if "plan_ready" not in st.session_state:
    st.session_state.plan_ready = False
if "context" not in st.session_state:
    st.session_state.context = {}
if "research" not in st.session_state:
    st.session_state.research = ""
if "hotels" not in st.session_state:
    st.session_state.hotels = ""
if "flights" not in st.session_state:
    st.session_state.flights = []
if "flight_data" not in st.session_state:
    st.session_state.flight_data = {}
if "itinerary" not in st.session_state:
    st.session_state.itinerary = ""
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

st.markdown(
    """
    <style>
        .title {
            text-align: center;
            font-size: 36px;
            font-weight: bold;
            color: #ff5733;
        }
        .subtitle {
            text-align: center;
            font-size: 20px;
            color: #555;
        }
        .stSlider > div {
            background-color: #f9f9f9;
            padding: 10px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Helpers for visualization ----------
@st.cache_data(show_spinner=False, ttl=1800)
def cached_fetch_flights(src: str, dst: str, dep, ret):
    return fetch_flights(src, dst, dep, ret)

@st.cache_data(show_spinner=False, ttl=3600)
def cached_run_agent(agent_key: str, prompt: str) -> str:
    if agent_key == "researcher":
        return researcher.run(prompt, stream=False).content
    if agent_key == "hotels":
        return hotel_restaurant_finder.run(prompt, stream=False).content
    if agent_key == "planner":
        return planner.run(prompt, stream=False).content
    return ""
@st.cache_data(show_spinner=False, ttl=1800)
def cached_fetch_hotels_live(city: str, check_in_date, check_out_date, adults: int = 2, currency: str = "INR"):
    return fetch_hotels_live(city, str(check_in_date), str(check_out_date), adults, currency)

@st.cache_data(show_spinner=False, ttl=1800)
def cached_fetch_restaurants_live(city: str, cuisine: str = "", limit: int = 12):
    return fetch_restaurants_live(city, cuisine, limit)

def iata_to_city(iata: str) -> str:
    """Best-effort mapping of common IATA codes to city names for SerpApi queries.
    Falls back to the input if not recognized or not an IATA code.
    """
    if not iata:
        return ""
    code = str(iata).strip().upper()
    if len(code) != 3 or not code.isalpha():
        return iata
    mapping = {
        "DEL": "Delhi",
        "BOM": "Mumbai",
        "BLR": "Bengaluru",
        "MAA": "Chennai",
        "HYD": "Hyderabad",
        "CCU": "Kolkata",
        "PNQ": "Pune",
        "GOI": "Goa",
        "IDR":"Indore",
        "IXC": "Chandigarh",
        "AMD": "Ahmedabad",
        "JAI": "Jaipur",
        "COK": "Kochi",
        "TRV": "Thiruvananthapuram",
        "BBI": "Bhubaneswar",
        "LKO": "Lucknow",
        "VNS": "Varanasi",
        "DXB": "Dubai",
        "SIN": "Singapore",
        "BKK": "Bangkok",
        "HKG": "Hong Kong",
        "KUL": "Kuala Lumpur",
        "LHR": "London",
        "CDG": "Paris",
        "JFK": "New York",
        "SFO": "San Francisco",
        "LAX": "Los Angeles",
        "SYD": "Sydney",
        "TYO": "Tokyo",
    }
    return mapping.get(code, iata)

def _gather_flights_top3(flight_data: dict) -> list:
    """Collect up to 3 flights for display by combining best and fallback pools.
    Ensures deduplication and keeps the cheapest first when possible.
    """
    primary = extract_cheapest_flights(flight_data) or []
    if len(primary) >= 3:
        return primary[:3]
    # gather more from other keys
    pools = []
    for key in [
        "best_flights", "other_flights", "results", "search_results", "flights"
    ]:
        val = flight_data.get(key)
        if isinstance(val, list):
            pools.extend(val)
        elif isinstance(val, dict):
            for v in val.values():
                if isinstance(v, list):
                    pools.extend(v)
    # Dedup preserving order
    seen = set()
    def _k(f):
        flights = (f or {}).get("flights") or []
        first = flights[0] if flights else {}
        last = flights[-1] if flights else {}
        return (
            first.get("airline"),
            first.get("departure_airport", {}).get("time"),
            last.get("arrival_airport", {}).get("time"),
            (f or {}).get("price"),
        )
    ordered = []
    for f in primary + pools:
        k = _k(f)
        if k not in seen:
            seen.add(k)
            ordered.append(f)
    # Sort by price when available
    try:
        ordered.sort(key=lambda x: x.get("price", float("inf")))
    except Exception:
        pass
    return ordered[:3]

def _price_to_int(val) -> int:
    """Parse a price (e.g., '₹7,500', '7500', 7500) to integer INR. Unknown -> very large to push to end."""
    try:
        if val is None:
            return 10**12
        if isinstance(val, (int, float)):
            return int(val)
        s = str(val)
        # keep digits only
        s = re.sub(r"[^0-9]", "", s)
        return int(s) if s else 10**12
    except Exception:
        return 10**12

def filter_hotels_by_budget(hotels: list, budget: str, limit: int = 12) -> list:
    """Return hotels sorted and filtered based on budget preference.
    - Economy: lowest prices first
    - Standard: middle band
    - Luxury: highest prices first
    """
    if not hotels:
        return []
    with_prices = [
        {**h, "_price_val": _price_to_int(h.get("price"))}
        for h in hotels
    ]
    with_prices.sort(key=lambda x: x["_price_val"])  # ascending
    n = len(with_prices)
    if budget == "Luxury":
        sel = list(reversed(with_prices))[:limit]
    elif budget == "Standard":
        start = max(0, n // 3)
        end = min(n, start + limit)
        sel = with_prices[start:end]
    else:  # Economy
        sel = with_prices[:limit]
    # strip helper field
    for h in sel:
        h.pop("_price_val", None)
    return sel

def md_links_to_text(md: str) -> str:
    """Convert Markdown links [Name](URL) to 'Name (URL)' for PDF text export."""
    try:
        return re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"\1 (\2)", md or "")
    except Exception:
        return md or ""

def create_pdf_bytes(title: str, text: str) -> bytes:
    """Render text into a simple multi-page PDF and return bytes."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    left = 40
    top = height - 40
    line_height = 14
    # Title
    c.setFont("Helvetica-Bold", 14)
    c.drawString(left, top, title or "Itinerary")
    y = top - 24
    c.setFont("Helvetica", 11)
    for raw in (text or "").splitlines():
        # simple wrapping
        words = raw.split(" ")
        curr = ""
        for w in words:
            test = (curr + (" " if curr else "") + w).strip()
            if c.stringWidth(test, "Helvetica", 11) > (width - 80):
                c.drawString(left, y, curr)
                y -= line_height
                curr = w
                if y < 40:
                    c.showPage(); y = top; c.setFont("Helvetica", 11)
            else:
                curr = test
        if curr:
            c.drawString(left, y, curr)
            y -= line_height
            if y < 40:
                c.showPage(); y = top; c.setFont("Helvetica", 11)
    c.showPage()
    c.save()
    buf.seek(0)
    return buf.read()
def _parse_json_loose(text: str):
    """Attempt to parse JSON from LLM output. Returns dict or None."""
    try:
        return json.loads(text)
    except Exception:
        # Try to extract JSON block
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end+1])
            except Exception:
                return None
        return None

def ensure_structured_itinerary(itinerary_text: str, destination: str, num_days: int):
    """Get a structured itinerary without extra LLM calls.

    1) Try to parse JSON already present in the itinerary text.
    2) Else, fall back to a simple heuristic parser.
    """
    data = _parse_json_loose(itinerary_text or "")
    if isinstance(data, dict) and isinstance(data.get("days"), list) and data["days"]:
        return data
    return fallback_structure_from_text(itinerary_text, num_days)

def fallback_structure_from_text(text: str, num_days: int) -> dict:
    """Parse free text into days by detecting 'Day N' sections, otherwise split evenly.

    Uses a robust regex that captures each Day header and its following block until the
    next Day header or end of text. Then extracts timed items per block.
    """
    days = []
    if not text:
        return {"days": days}
    pattern = re.compile(r"^\s*day\s*(\d+)\b[^\n]*\n((?:.*\n)*?)(?=^\s*day\s*\d+\b|\Z)", re.IGNORECASE | re.MULTILINE)
    matches = list(pattern.finditer(text))
    if matches:
        for m in matches:
            try:
                dnum = int(m.group(1))
            except Exception:
                continue
            content = m.group(2) or ""
            items = _extract_items_from_text_block(content)
            days.append({"day": dnum, "items": items})
    else:
        # No explicit day headers; distribute items roughly evenly across num_days
        items = _extract_items_from_text_block(text)
        if num_days and num_days > 1 and len(items) > 1:
            n = max(1, int(num_days))
            chunk = max(1, round(len(items) / n))
            for d in range(1, n + 1):
                start = (d - 1) * chunk
                end = len(items) if d == n else min(len(items), d * chunk)
                days.append({"day": d, "items": items[start:end]})
        else:
            days.append({"day": 1, "items": items})
    # Ensure exactly num_days tabs by filling empties if necessary
    if num_days and len(days) < num_days:
        existing = {d.get("day") for d in days}
        for i in range(1, num_days + 1):
            if i not in existing:
                days.append({"day": i, "items": []})
    # Sort by day
    days.sort(key=lambda x: int(x.get("day", 1)))
    return {"days": days}

def _extract_items_from_text_block(block: str) -> list:
    # Normalize and split, filter out narrative/section lines
    raw_lines = [l.strip(" -*\t") for l in block.splitlines() if l.strip()]
    lines = []
    for l in raw_lines:
        lc = l.lower()
        # skip headings and narrative sentences without times
        if any(p in lc for p in [
            "okay, let's plan", "step:", "option:", "options:", "return flight", "hotel options", "beach alternative",
            "research:", "note:", "tip:", "to create a more accurate itinerary", "based on your preferences"
        ]):
            continue
        # discard very long lines with no time info
        if not re.search(r"(\b\d{1,2}):(\d{2})", l) and len(l.split()) > 12:
            continue
        lines.append(l)
    items = []
    cur = datetime.combine(datetime.today().date(), datetime.min.time()) + timedelta(hours=9)
    for line in lines:
        # Pull explicit HH:MM if present
        m = re.search(r"(\b\d{1,2}):(\d{2})", line)
        if m:
            hh = int(m.group(1))
            mm = int(m.group(2))
            start = f"{hh:02d}:{mm:02d}"
            end_dt = datetime.combine(datetime.today().date(), datetime.min.time()) + timedelta(hours=hh, minutes=mm) + timedelta(minutes=90)
            end = end_dt.strftime("%H:%M")
            name = re.sub(r"\b\d{1,2}:\d{2}\b", "", line).strip(" -:•.\t")
        else:
            start = cur.strftime("%H:%M")
            end_dt = cur + timedelta(minutes=90)
            end = end_dt.strftime("%H:%M")
            name = line
        # Clean and clamp overly long names
        name = re.sub(r"\s+", " ", name).strip()
        if len(name) > 80:
            name = name[:80] + "…"
        cat = _guess_category_from_text(name)
        items.append({"name": name, "start": start, "end": end, "category": cat})
        cur = end_dt + timedelta(minutes=15)
    return items

def _guess_category_from_text(name: str) -> str:
    n = (name or "").lower()
    if any(k in n for k in ["breakfast", "lunch", "dinner", "cafe", "restaurant", "food"]):
        return "food"
    if any(k in n for k in ["museum", "temple", "fort", "palace", "monument", "gallery", "park", "garden", "beach"]):
        return "sightseeing"
    if any(k in n for k in ["hotel", "check-in", "check in", "check-out", "check out"]):
        return "accommodation"
    if any(k in n for k in ["airport", "flight", "train", "metro", "bus", "cab", "taxi"]):
        return "transport"
    return "activity"

def _emoji_for_category(cat: str) -> str:
    c = (cat or "").lower()
    if any(k in c for k in ["food", "restaurant", "dinner", "lunch", "cafe"]):
        return "🍽️"
    if any(k in c for k in ["museum", "gallery", "history", "art", "culture", "monument"]):
        return "🏛️"
    if any(k in c for k in ["park", "beach", "nature", "outdoor", "hike"]):
        return "🌳"
    if any(k in c for k in ["shopping", "market", "mall"]):
        return "🛍️"
    if any(k in c for k in ["nightlife", "bar", "club"]):
        return "🎉"
    if any(k in c for k in ["temple", "church", "mosque", "spiritual"]):
        return "🛕"
    return "📍"

def _color_for_category(cat: str) -> str:
    c = (cat or "").lower()
    if any(k in c for k in ["food", "restaurant", "dinner", "lunch", "cafe"]):
        return "#ffe4c4"  # bisque
    if any(k in c for k in ["museum", "gallery", "history", "art", "culture", "monument"]):
        return "#cfe8ff"  # light blue
    if any(k in c for k in ["park", "beach", "nature", "outdoor", "hike"]):
        return "#d9f2d9"  # light green
    if any(k in c for k in ["shopping", "market", "mall"]):
        return "#ffd6e0"  # pink
    if any(k in c for k in ["nightlife", "bar", "club"]):
        return "#f3d1ff"  # lavender
    if any(k in c for k in ["temple", "church", "mosque", "spiritual"]):
        return "#fff3b0"  # light yellow
    return "#e8e8e8"      # default gray

def _time_to_minutes(hhmm: str):
    try:
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return None

def _wrap_text(text: str, width: int = 22) -> str:
    """Wrap text with actual newlines so Graphviz can render line breaks."""
    if not text:
        return ""
    words = str(text).split()
    lines = []
    cur = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if cur else 0) > width:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += len(w) + (1 if cur_len else 0)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)

def _gv_escape(text: str) -> str:
    """Escape text for use inside Graphviz double-quoted labels."""
    s = str(text)
    s = s.replace("\\", "\\\\")
    s = s.replace("\"", "\\\"")
    s = s.replace("\n", "\\n")
    return s

def _shorten(text: str, max_chars: int = 42) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return (s[: max_chars - 1] + "…") if len(s) > max_chars else s

def _strip_itinerary_preamble(text: str) -> str:
    """Remove any intro/explanation above the first Day header to keep only the plan."""
    if not text:
        return text
    m = re.search(r"(?im)^\s*day\s*1\b", text)
    if not m:
        m = re.search(r"(?im)^\s*day\s*\d+\b", text)
    return text[m.start():] if m else text

def build_offline_itinerary_md(destination: str, num_days: int, preferences: str) -> str:
    """Create a simple offline itinerary to avoid API usage when save_api_usage is ON."""
    days = []
    pref = preferences or "sightseeing, food"
    for d in range(1, max(1, int(num_days)) + 1):
        days.append(
            f"Day {d}:\n"
            f"- 09:00-10:00 Breakfast near {destination} city center\n"
            f"- 10:15-12:00 Main {destination} landmark (sightseeing)\n"
            f"- 12:30-13:30 Local lunch ({pref})\n"
            f"- 14:00-16:00 Museum/park time\n"
            f"- 16:30-18:00 Stroll/market\n"
            f"- 19:00-20:30 Dinner ({pref})\n"
        )
    header = f"## Offline Itinerary for {destination}\n\n(Generated without calling external APIs)\n\n"
    return header + "\n".join(days)

def build_offline_structured_itinerary(destination: str, num_days: int, preferences: str) -> dict:
    """Return a deterministic structured itinerary without any API/LLM calls."""
    pref = preferences or "sightseeing, food"
    days = []
    for d in range(1, max(1, int(num_days)) + 1):
        items = [
            {"name": f"Breakfast near {destination} center", "start": "09:00", "end": "10:00", "category": "food"},
            {"name": f"Main {destination} landmark (sightseeing)", "start": "10:15", "end": "12:00", "category": "sightseeing"},
            {"name": f"Local lunch ({pref})", "start": "12:30", "end": "13:30", "category": "food"},
            {"name": "Museum / Park time", "start": "14:00", "end": "16:00", "category": "sightseeing"},
            {"name": "Market stroll", "start": "16:30", "end": "18:00", "category": "shopping"},
            {"name": f"Dinner ({pref})", "start": "19:00", "end": "20:30", "category": "food"},
        ]
        days.append({"day": d, "items": items})
    return {"days": days}

def build_graphviz_dot(struct: dict, title: str):
    """Create a colorful Graphviz DOT graph with clusters per day and POI nodes."""
    title_s = _gv_escape(title)
    lines = [
        "digraph Itinerary {",
        "  graph [bgcolor=\"#fffaf5\", label=\"" + title_s + "\", labelloc=t, fontsize=18, fontcolor=\"#ff5733\", ranksep=0.25, nodesep=0.2, rankdir=LR];",
        "  node [shape=box, style=\"filled,rounded\", penwidth=0.8, fontname=\"Helvetica\", fontsize=10, margin=\"0.05,0.03\"];",
        "  edge [color=\"#888\", fontname=\"Helvetica\", fontsize=9, arrowsize=0.6];",
    ]
    day_colors = ["#fde2e4", "#bee1e6", "#ffdfba", "#cdeac0", "#c3bef0", "#f1f0c0", "#ffd6e0"]
    prev_last_node = None
    for i, day in enumerate(struct.get("days", []), start=1):
        color = day_colors[(i-1) % len(day_colors)]
        lines.append(f"  subgraph cluster_day{i} {{")
        lines.append(f"    label=\"Day {day.get('day', i)}\"; style=filled; color=\"{color}\";")
        last_node = None
        last_end_minutes = None
        for j, item in enumerate(day.get("items", []), start=1):
            node_id = f"d{i}n{j}"
            wrapped_name = _wrap_text(item.get('name','POI'), 20)
            label = f"{_emoji_for_category(item.get('category'))} {wrapped_name}\n⏱ {item.get('start','--:--')} → {item.get('end','--:--')}"
            label_s = _gv_escape(label)
            node_fill = _color_for_category(item.get('category'))
            lines.append(f"    {node_id} [label=\"{label_s}\", color=\"#cccccc\", fillcolor=\"{node_fill}\", fontcolor=\"#333\"];")
            # edge with travel time label
            if last_node:
                travel_label = ""
                curr_start = _time_to_minutes(item.get('start') or "")
                if last_end_minutes is not None and curr_start is not None:
                    delta = max(0, curr_start - last_end_minutes)
                    if delta > 0:
                        travel_label = f" [label=\"🚗 {delta} min\", color=\"#999\"]"
                lines.append(f"    {last_node} -> {node_id}{travel_label};")
            last_node = node_id
            # update last_end_minutes for next edge
            last_end_minutes = _time_to_minutes(item.get('end') or "")
        lines.append("  }")
        if prev_last_node and last_node:
            lines.append(f"  {prev_last_node} -> {last_node} [style=dashed, color=\"#aaa\"];")
        if last_node:
            prev_last_node = last_node
    lines.append("}")
    return "\n".join(lines)

def build_timeline_fig(struct: dict, trip_start_date: str):
    """Return a Plotly timeline figure per item across days."""
    try:
        base_date = datetime.strptime(trip_start_date, "%Y-%m-%d")
    except Exception:
        # fallback to today if parsing fails
        base_date = datetime.today()
    rows = []
    for d in struct.get("days", []):
        day_index = int(d.get("day", 1)) - 1
        date = base_date + timedelta(days=day_index)
        for it in d.get("items", []):
            start = it.get("start") or "09:00"
            end = it.get("end") or "10:30"
            try:
                start_dt = datetime.strptime(f"{date.date()} {start}", "%Y-%m-%d %H:%M")
            except Exception:
                start_dt = datetime.combine(date.date(), datetime.min.time()) + timedelta(hours=9)
            try:
                end_dt = datetime.strptime(f"{date.date()} {end}", "%Y-%m-%d %H:%M")
            except Exception:
                end_dt = start_dt + timedelta(minutes=90)
            rows.append({
                "Day": f"Day {d.get('day', 1)}",
                "POI": f"{_emoji_for_category(it.get('category'))} {it.get('name')}",
                "Category": (it.get("category") or "misc").title(),
                "Start": start_dt,
                "End": end_dt,
            })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    # color by category and align with node colors
    color_map = {
        "Food": "#ffe4c4",
        "Restaurant": "#ffe4c4",
        "Dinner": "#ffe4c4",
        "Lunch": "#ffe4c4",
        "Cafe": "#ffe4c4",
        "Museum": "#cfe8ff",
        "Gallery": "#cfe8ff",
        "History": "#cfe8ff",
        "Art": "#cfe8ff",
        "Culture": "#cfe8ff",
        "Monument": "#cfe8ff",
        "Park": "#d9f2d9",
        "Beach": "#d9f2d9",
        "Nature": "#d9f2d9",
        "Outdoor": "#d9f2d9",
        "Hike": "#d9f2d9",
        "Shopping": "#ffd6e0",
        "Market": "#ffd6e0",
        "Mall": "#ffd6e0",
        "Nightlife": "#f3d1ff",
        "Bar": "#f3d1ff",
        "Club": "#f3d1ff",
        "Temple": "#fff3b0",
        "Church": "#fff3b0",
        "Mosque": "#fff3b0",
        "Spiritual": "#fff3b0",
    }
    fig = px.timeline(df, x_start="Start", x_end="End", y="Day", color="Category", color_discrete_map=color_map, hover_data=["POI", "Category"]) 
    fig.update_layout(
        template="plotly",
        title="Daily Timeline",
        paper_bgcolor="#fffaf5",
        plot_bgcolor="#fffaf5",
        legend_title_text="Activities",
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(font=dict(size=10))
    )
    fig.update_xaxes(tickfont=dict(size=10))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    return fig

def build_graphviz_dot_for_day(day: dict, title: str):
    """Smaller, single-day Graphviz to fit within one page/container."""
    title_s = _gv_escape(title)
    lines = [
        "digraph ItineraryDay {",
        "  graph [bgcolor=\"#fffaf5\", label=\"" + title_s + "\", labelloc=t, fontsize=11, fontcolor=\"#ff5733\", ranksep=0.22, nodesep=0.12, rankdir=LR, dpi=96, splines=polyline, concentrate=true];",
        "  node [shape=box, style=\"filled,rounded\", penwidth=0.5, fontname=\"Helvetica\", fontsize=8, margin=\"0.012,0.01\"];",
        "  edge [color=\"#888\", fontname=\"Helvetica\", fontsize=6.5, arrowsize=0.38];",
    ]
    last_node = None
    last_end_minutes = None
    for j, item in enumerate(day.get("items", []), start=1):
        node_id = f"n{j}"
        # Clean name to plain single-line and clamp
        name_short = _shorten(item.get('name','POI'), 46)
        # single-line label to avoid \n rendering issues
        label = f"{_emoji_for_category(item.get('category'))} {name_short} · {item.get('start','--:--')}→{item.get('end','--:--')}"
        label_s = _gv_escape(label)  # only quotes/backslashes escaped
        node_fill = _color_for_category(item.get('category'))
        lines.append(f"  {node_id} [label=\"{label_s}\", color=\"#cccccc\", fillcolor=\"{node_fill}\", fontcolor=\"#333\"];")
        if last_node:
            travel_label = ""
            curr_start = _time_to_minutes(item.get('start') or "")
            if last_end_minutes is not None and curr_start is not None:
                delta = max(0, curr_start - last_end_minutes)
                if delta >= 10:
                    travel_label = f" [label=\"🚗 {delta} min\", color=\"#999\"]"
        lines.append(f"  {last_node} -> {node_id}{travel_label};")
        last_node = node_id
        last_end_minutes = _time_to_minutes(item.get('end') or "")
    lines.append("}")
    return "\n".join(lines)

def build_timeline_fig_for_day(day: dict, base_date: str, day_index: int):
    """Timeline for a single day only."""
    try:
        base_dt = datetime.strptime(base_date, "%Y-%m-%d")
    except Exception:
        base_dt = datetime.today()
    date = base_dt + timedelta(days=day_index - 1)
    rows = []
    for it in day.get("items", []):
        start = it.get("start") or "09:00"
        end = it.get("end") or "10:30"
        try:
            start_dt = datetime.strptime(f"{date.date()} {start}", "%Y-%m-%d %H:%M")
        except Exception:
            start_dt = datetime.combine(date.date(), datetime.min.time()) + timedelta(hours=9)
        try:
            end_dt = datetime.strptime(f"{date.date()} {end}", "%Y-%m-%d %H:%M")
        except Exception:
            end_dt = start_dt + timedelta(minutes=90)
        name_text = str(it.get('name') or 'POI')
        name_clean = re.sub(r"\s+", " ", name_text).strip()
        poi_full = f"{_emoji_for_category(it.get('category'))} {name_clean}"
        poi_short = _shorten(poi_full, 32)
        rows.append({
            "POI": poi_full,
            "POIShort": poi_short,
            "Category": (it.get("category") or "misc").title(),
            "Start": start_dt,
            "End": end_dt,
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    color_map = {
        "Food": "#ffe4c4", "Restaurant": "#ffe4c4", "Dinner": "#ffe4c4", "Lunch": "#ffe4c4", "Cafe": "#ffe4c4",
        "Museum": "#cfe8ff", "Gallery": "#cfe8ff", "History": "#cfe8ff", "Art": "#cfe8ff", "Culture": "#cfe8ff", "Monument": "#cfe8ff",
        "Park": "#d9f2d9", "Beach": "#d9f2d9", "Nature": "#d9f2d9", "Outdoor": "#d9f2d9", "Hike": "#d9f2d9",
        "Shopping": "#ffd6e0", "Market": "#ffd6e0", "Mall": "#ffd6e0",
        "Nightlife": "#f3d1ff", "Bar": "#f3d1ff", "Club": "#f3d1ff",
        "Temple": "#fff3b0", "Church": "#fff3b0", "Mosque": "#fff3b0", "Spiritual": "#fff3b0",
    }
    fig = px.timeline(df, x_start="Start", x_end="End", y="POIShort", color="Category", color_discrete_map=color_map, hover_data=["POI", "Category"]) 
    # compact height based on number of items (smaller overall)
    calc_height = min(260, 110 + 16 * max(1, len(rows)))
    fig.update_layout(
        template="plotly",
        title=f"Daily Timeline",
        paper_bgcolor="#fffaf5",
        plot_bgcolor="#fffaf5",
        legend_title_text="Activities",
        height=calc_height,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(font=dict(size=10))
    )
    fig.update_xaxes(tickfont=dict(size=10))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10))
    return fig

def render_visualizations():
    ctx = st.session_state.get("context", {})
    dest = ctx.get("destination", "Trip")
    # Always recompute from latest itinerary text (cheap, no LLM call inside)
    struct = ensure_structured_itinerary(
        st.session_state.itinerary, dest, ctx.get("num_days", 1)
    )
    st.session_state.structured_itinerary = struct
    days = struct.get("days", [])
    # If all days are empty, try a last-chance fallback from the whole text
    if days and all(not d.get("items") for d in days):
        inferred = _extract_items_from_text_block(st.session_state.itinerary)
        if inferred:
            total = ctx.get("num_days", max(1, len(days)))
            days = [{"day": i+1, "items": (inferred if i == 0 else [])} for i in range(total)]
            st.session_state.structured_itinerary = {"days": days}
    if not days:
        st.info("No structured itinerary to visualize yet.")
        return
    st.markdown("#### 📊 Visual Itinerary")
    debug_viz = st.checkbox("🔧 Show visual debug", value=False, key="viz_debug_checkbox")
    # Create a tab per day to keep visuals compact and one-page
    tab_labels = [f"Day {i}" for i, _ in enumerate(days, start=1)]
    tabs = st.tabs(tab_labels)
    base_date = ctx.get("departure_date", str(datetime.today().date()))
    for i, (tab, day) in enumerate(zip(tabs, days), start=1):
        with tab:
            if not day.get("items"):
                st.info("No activities parsed for this day.")
                continue
            st.caption(f"{len(day.get('items', []))} activities")
            # Basic, reliable visualization: timeline only
            try:
                fig = build_timeline_fig_for_day(day, base_date, i)
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True, key=f"timeline_day_{i}")
                else:
                    st.warning("No timeline data for this day.")
            except Exception as e:
                st.error(f"Timeline error: {e}")
                if debug_viz:
                    st.json(day)
            # Always show a simple list as a fallback below charts
            with st.expander("View activities list", expanded=False):
                rows = [
                    {
                        "Start": it.get("start", "--:--"),
                        "End": it.get("end", "--:--"),
                        "Category": (it.get("category") or "").title(),
                        "Name": str(it.get("name") or "POI"),
                    }
                    for it in day.get("items", [])
                ]
                if rows:
                    st.dataframe(pd.DataFrame(rows))

# Title and subtitle
st.markdown('<h1 class="title">✈️ Cleartrip-Powered Travel Planner</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Plan your dream trip with Cleartrip! Get personalized recommendations for flights, hotels, and activities.</p>', unsafe_allow_html=True)

# User Inputs Section
st.markdown("### 🌍 Where are you headed?")
source = st.text_input("🛫 Departure City (IATA Code):", "BOM")  # Example: BOM for Mumbai
destination = st.text_input("🛬 Destination (IATA Code):", "DEL")  # Example: DEL for Delhi

st.markdown("### 📅 Plan Your Adventure")
num_days = st.slider("🕒 Trip Duration (days):", 1, 14, 3)
st.caption("Note: Itinerary days are auto-calculated from your Departure and Return dates. The slider is for display only.")
travel_theme = st.selectbox(
    "🎭 Select Your Travel Theme:",
    ["👨‍👩‍👧‍👦 Family Vacation", "💑 Couple Getaway", "🏔️ Adventure Trip", "🧳 Solo Exploration"]
)

# Divider for aesthetics
st.markdown("---")

st.markdown(
    f"""
    <div style="
        text-align: center; 
        padding: 15px; 
        background-color: #ffecd1;
        border-radius: 10px; 
        margin-top: 20px;
    ">
        <h3 style="color: black;">🌟 Your {travel_theme} to {destination} is about to begin! 🌟</h3>
        <p style="color: black;">Let's find the best flights, stays, and experiences for your unforgettable journey.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

activity_preferences = st.text_area(
    "🌍 What activities do you enjoy? (e.g., relaxing on the beach, exploring historical sites, nightlife, adventure)",
    "Relaxing on the beach, exploring historical sites"
)

departure_date = st.date_input("Departure Date")
return_date = st.date_input("Return Date")

# Sidebar Setup
st.sidebar.title("🌎 Travel Assistant")
st.sidebar.subheader("Personalize Your Trip")

# Travel Preferences
budget = st.sidebar.radio("💰 Budget Preference:", ["Economy", "Standard", "Luxury"])
flight_class = st.sidebar.radio("✈️ Flight Class:", ["Economy", "Business", "First Class"])
hotel_rating = st.sidebar.selectbox("🏨 Preferred Hotel Rating:", ["Any", "3⭐", "4⭐", "5⭐"])

# Packing Checklist
st.sidebar.subheader("🎒 Packing Checklist")
packing_list = {
    "👕 Clothes": True,
    "🩴 Comfortable Footwear": True,
    "🕶️ Sunglasses & Sunscreen": False,
    "📖 Travel Guidebook": False,
    "💊 Medications & First-Aid": True
}
for item, checked in packing_list.items():
    st.sidebar.checkbox(item, value=checked)

# Travel Essentials
st.sidebar.subheader("🛂 Travel Essentials")
visa_required = st.sidebar.checkbox("🛃 Check Visa Requirements")
travel_insurance = st.sidebar.checkbox("🛡️ Get Travel Insurance")
currency_converter = st.sidebar.checkbox("💱 Currency Exchange Rates")
st.sidebar.subheader("⚙️ Settings")

# Generate Travel Plan
if st.button("🚀 Generate Travel Plan"):
    # Ensure trip duration matches selected dates
    try:
        trip_days = max(1, (return_date - departure_date).days + 1)
    except Exception:
        # Fallback to 1 day if dates are invalid; do not use slider
        trip_days = 1
    num_days_effective = trip_days
    if num_days_effective != num_days:
        st.info(f"Adjusted trip duration to {num_days_effective} days to match your selected dates.")
    with st.spinner("✈️ Fetching best flight options..."):
        flight_data = fetch_flights(source, destination, departure_date, return_date)
        cheapest_flights = _gather_flights_top3(flight_data)

    # Build SerpApi search params for follow-up booking token requests
    search_params = {
        "engine": "google_flights",
        "departure_id": source,
        "arrival_id": destination,
        "outbound_date": str(departure_date),
        "return_date": str(return_date),
        "currency": "INR",
        "hl": "en",
        "api_key": os.getenv("SERPAPI_KEY")
    }

    # AI Processing (online mode)
    with st.spinner("🔍 Researching best attractions & activities..."):
        research_prompt = (
            f"Research the best attractions and activities in {destination} for a {num_days_effective}-day {travel_theme.lower()} trip. "
            f"The traveler enjoys: {activity_preferences}. Budget: {budget}. Flight Class: {flight_class}. "
            f"Hotel Rating: {hotel_rating}. Visa Requirement: {visa_required}. Travel Insurance: {travel_insurance}."
        )
        research_content = researcher.run(research_prompt, stream=False).content

    with st.spinner("🏨 Searching for hotels & restaurants..."):
        hotel_restaurant_prompt = (
            f"Find the best hotels and restaurants near popular attractions in {destination} for a {travel_theme.lower()} trip. "
            f"Budget: {budget}. Hotel Rating: {hotel_rating}. Preferred activities: {activity_preferences}."
        )
        hotel_content = hotel_restaurant_finder.run(hotel_restaurant_prompt, stream=False).content

    # Live data (SerpApi): hotels and restaurants
    with st.spinner("🔎 Fetching live hotels and restaurants..."):
        city_for_local = iata_to_city(destination)
        live_hotels = cached_fetch_hotels_live(city_for_local, departure_date, return_date, adults=2, currency="INR")
        live_restaurants = cached_fetch_restaurants_live(city_for_local, activity_preferences, 12)
    # Filter hotels by budget preference
    filtered_hotels = filter_hotels_by_budget(live_hotels or [], budget, 12)
    # Prefer the first filtered hotel for Day 1 check-in hint
    preferred_hotel = (filtered_hotels[0] if filtered_hotels else {})
    preferred_hotel_name = (preferred_hotel.get("name") or "Hotel").strip()
    preferred_hotel_link = preferred_hotel.get("link") or "#"
    hotel_names = ", ".join([h.get("name") for h in (filtered_hotels or []) if h.get("name")][:6])
    restaurant_names = ", ".join([r.get("name") for r in (live_restaurants or []) if r.get("name")][:6])
    # Build markdown lists with links for the planner to use directly
    hotels_links_md = "\n".join([
        f"- [{(h.get('name') or 'Hotel').strip()}]({(h.get('link') or '#')}) — ⭐ {h.get('rating') or 'N/A'} {('· ' + (h.get('address') or '')) if h.get('address') else ''}"
        for h in (filtered_hotels or []) if h.get("name")
    ])
    restaurants_links_md = "\n".join([
        f"- [{(r.get('name') or 'Restaurant').strip()}]({(r.get('website') or '#')}) — ⭐ {r.get('rating') or 'N/A'} {('· ' + (r.get('address') or '')) if r.get('address') else ''}"
        for r in (live_restaurants or []) if r.get("name")
    ])

    with st.spinner("🗺️ Creating your personalized itinerary..."):
        planning_prompt = (
            f"Based on the following data, create a {num_days_effective}-day itinerary for a {travel_theme.lower()} trip to {destination}. "
            f"The traveler enjoys: {activity_preferences}. Budget: {budget}. Flight Class: {flight_class}. Hotel Rating: {hotel_rating}. "
            f"Visa Requirement: {visa_required}. Travel Insurance: {travel_insurance}. Research: {research_content}. "
            f"Flights: {json.dumps(cheapest_flights)}. Hotels & Restaurants (LLM summary): {hotel_content}.\n"
            f"Live Hotels (sample names): {hotel_names}.\n"
            f"Live Restaurants (sample names): {restaurant_names}.\n\n"
            f"Day 1 structure (mandatory):\n"
            f"- Start with 'HH:MM-HH:MM Arrival at {city_for_local} ({destination}) Airport'.\n"
            f"- Then 'HH:MM-HH:MM Transfer to [{preferred_hotel_name}]({preferred_hotel_link}) — Check-in'.\n"
            f"- After check-in, continue with planned activities.\n\n"
            "You must incorporate nearby hotels and restaurants into the day-by-day plan.\n"
            "Rules for links: When recommending a hotel or restaurant, include a Markdown link in the form [Name](URL). Use the links from the lists below.\n\n"
            f"Hotels to prefer (with links, filtered for budget = {budget}):\n" + hotels_links_md + "\n\n"
            "Restaurants to prefer (with links):\n" + restaurants_links_md + "\n\n"
            "For each day: add at least one nearby lunch and dinner restaurant with links, and one hotel suggestion (with link) near that day's main area.\n"
            "Output format requirements:\n"
            f"- Use headings 'Day 1:', 'Day 2:', ..., up to 'Day {num_days_effective}:'.\n"
            "- Under each day, list 5–8 items as 'HH:MM-HH:MM Activity name' (24h times).\n"
            "- Do not ask questions. If info is missing, infer defaults and proceed.\n"
            "- Output only the itinerary days and items. No introductions or explanations."
        )
        itinerary_text = planner.run(planning_prompt, stream=False).content
        itinerary_text = _strip_itinerary_preamble(itinerary_text)

    # Persist data for chat-based updates
    st.session_state.plan_ready = True
    st.session_state.context = {
        "source": source,
        "destination": destination,
        "num_days": num_days_effective,
        "travel_theme": travel_theme,
        "activity_preferences": activity_preferences,
        "budget": budget,
        "flight_class": flight_class,
        "hotel_rating": hotel_rating,
        "visa_required": visa_required,
        "travel_insurance": travel_insurance,
        "departure_date": str(departure_date),
        "return_date": str(return_date),
    }
    st.session_state.research = research_content
    st.session_state.hotels = hotel_content
    st.session_state.live_hotels = filtered_hotels
    st.session_state.live_restaurants = live_restaurants
    st.session_state.flights = cheapest_flights
    st.session_state.flight_data = flight_data
    st.session_state.itinerary = itinerary_text
    if not st.session_state.chat_messages:
        st.session_state.chat_messages = [
            {"role": "assistant", "content": "I generated your itinerary. Tell me what you'd like to change (e.g., add a day trip, swap museums for food tour, adjust budget)."}
        ]

    # Display Results
    st.subheader("✈️ Flight Options")
    if cheapest_flights:
        if len(cheapest_flights) < 3:
            st.info(f"Showing {len(cheapest_flights)} flight(s). More options may appear with different dates or if API quota allows.")
        cols = st.columns(len(cheapest_flights))
        for idx, flight in enumerate(cheapest_flights):
            with cols[idx]:
                airline_logo = flight.get("airline_logo", "")
                airline_name = flight.get("airline", "Unknown Airline")
                price = flight.get("price", "Not Available")
                total_duration = flight.get("total_duration", "N/A")
                
                flights_info = flight.get("flights", [{}])
                departure = flights_info[0].get("departure_airport", {})
                arrival = flights_info[-1].get("arrival_airport", {})
                airline_name = flights_info[0].get("airline", "Unknown Airline") 
                
                departure_time = format_datetime(departure.get("time", "N/A"))
                arrival_time = format_datetime(arrival.get("time", "N/A"))
                
                booking_token = fetch_booking_token(flight, search_params)
                booking_link = f"https://www.google.com/travel/flights?tfs={booking_token}" if booking_token else "#"
                
                # Flight card layout
                st.markdown(
                    f"""
                    <div style="
                        border: 2px solid #ddd; 
                        border-radius: 10px; 
                        padding: 15px; 
                        text-align: center;
                        box-shadow: 2px 2px 10px rgba(0, 0, 0, 0.1);
                        background-color: #f9f9f9;
                        margin-bottom: 20px;
                    ">
                        <img src="{airline_logo}" width="100" alt="Flight Logo" />
                        <h3 style="margin: 10px 0;">{airline_name}</h3>
                        <p><strong>Departure:</strong> {departure_time}</p>
                        <p><strong>Arrival:</strong> {arrival_time}</p>
                        <p><strong>Duration:</strong> {total_duration} min</p>
                        <h2 style="color: #008000;">💰 {price}</h2>
                        <a href="{booking_link}" target="_blank" style="
                            display: inline-block;
                            padding: 10px 20px;
                            font-size: 16px;
                            font-weight: bold;
                            color: #fff;
                            background-color: #007bff;
                            text-decoration: none;
                            border-radius: 5px;
                            margin-top: 10px;
                        ">🔗 Book Now</a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.warning("⚠️ No flight data available.")

    # Removed separate Hotels & Restaurants sections per user request.

    st.subheader("🗺️ Your Personalized Itinerary")
    st.markdown(_strip_itinerary_preamble(itinerary_text))
    # Download final itinerary as PDF (initial)
    try:
        ctx = st.session_state.context
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        pdf_title = f"Itinerary for {ctx.get('destination')} ({ctx.get('departure_date')} to {ctx.get('return_date')})"
        pdf_text = f"Generated at: {generated_at}\n\n" + md_links_to_text(st.session_state.itinerary)
        pdf_bytes = create_pdf_bytes(pdf_title, pdf_text)
        pdf_name = f"itinerary_{ctx.get('destination','trip')}_{ctx.get('departure_date','')}_to_{ctx.get('return_date','')}.pdf"
        st.download_button(
            label="⬇️ Download Itinerary (PDF)",
            data=pdf_bytes,
            file_name=pdf_name,
            mime="application/pdf",
        )
    except Exception:
        pass

    st.success("✅ Travel plan generated successfully!")

    # Visualize itinerary (initial)
render_visualizations()

# =========================
# Chat with us: Post-plan updates
# =========================
if st.session_state.get("plan_ready", False):
    st.markdown("### 💬 Chat with us to refine your itinerary")

    # Render chat history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Collect new user request
    user_msg = st.chat_input("Ask to modify your plan (e.g., add a beach day, change to budget hotels, include nightlife)...")
    if user_msg:
        st.session_state.chat_messages.append({"role": "user", "content": user_msg})

        # Build updated planning prompt with previous context
        ctx = st.session_state.context
        live_hotels_chat = st.session_state.get("live_hotels") or []
        live_restaurants_chat = st.session_state.get("live_restaurants") or []
        hotels_links_md_chat = "\n".join([
            f"- [{(h.get('name') or 'Hotel').strip()}]({(h.get('link') or '#')}) — ⭐ {h.get('rating') or 'N/A'} {('· ' + (h.get('address') or '')) if h.get('address') else ''}"
            for h in live_hotels_chat if h.get("name")
        ])
        restaurants_links_md_chat = "\n".join([
            f"- [{(r.get('name') or 'Restaurant').strip()}]({(r.get('website') or '#')}) — ⭐ {r.get('rating') or 'N/A'} {('· ' + (r.get('address') or '')) if r.get('address') else ''}"
            for r in live_restaurants_chat if r.get("name")
        ])
        city_for_local_chat = iata_to_city(ctx.get("destination"))
        preferred_chat = (live_hotels_chat[0] if live_hotels_chat else {})
        preferred_hotel_name_chat = (preferred_chat.get("name") or "Hotel").strip()
        preferred_hotel_link_chat = preferred_chat.get("link") or "#"
        updated_prompt = (
            f"Update and refine the existing {ctx.get('num_days')}-day itinerary for a {ctx.get('travel_theme').lower()} trip to {ctx.get('destination')}. "
            f"New user request: {user_msg}. Keep original constraints and preferences unless explicitly changed. "
            f"Return only the updated itinerary, well-structured by days.\n\n"
            f"Previous itinerary: {st.session_state.itinerary}\n\n"
            f"Research context: {st.session_state.research}\n\n"
            f"Flights (cheapest options): {json.dumps(st.session_state.flights)}\n\n"
            f"Hotels & Restaurants context (LLM summary): {st.session_state.hotels}\n\n"
            f"Day 1 structure (mandatory):\n"
            f"- Start with 'HH:MM-HH:MM Arrival at {city_for_local_chat} ({ctx.get('destination')}) Airport'.\n"
            f"- Then 'HH:MM-HH:MM Transfer to [{preferred_hotel_name_chat}]({preferred_hotel_link_chat}) — Check-in'.\n"
            f"- After check-in, continue with planned activities.\n\n"
            "You must incorporate nearby hotels and restaurants into the day-by-day plan.\n"
            "Rules for links: When recommending a hotel or restaurant, include a Markdown link in the form [Name](URL). Use the links from the lists below.\n\n"
            f"Hotels to prefer (with links, filtered for budget = {ctx.get('budget')}):\n" + hotels_links_md_chat + "\n\n"
            "Restaurants to prefer (with links):\n" + restaurants_links_md_chat + "\n\n"
        )

        with st.spinner("♻️ Updating your itinerary..."):
            updated = planner.run(updated_prompt, stream=False)

        st.session_state.itinerary = updated.content
        st.session_state.chat_messages.append({"role": "assistant", "content": updated.content})
        # Reset structured itinerary so visuals regenerate with new content
        st.session_state.structured_itinerary = {"days": []}

        # Re-render last assistant message immediately
        with st.chat_message("assistant"):
            st.markdown(updated.content)

    # Always show the latest itinerary below chat
    st.markdown("\n")
    st.subheader("🗺️ Your Personalized Itinerary (Live)")
    st.markdown(st.session_state.itinerary)
    # Download final itinerary as PDF (live)
    try:
        ctx = st.session_state.context
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        pdf_title = f"Itinerary for {ctx.get('destination')} ({ctx.get('departure_date')} to {ctx.get('return_date')})"
        pdf_text = f"Generated at: {generated_at}\n\n" + md_links_to_text(st.session_state.itinerary)
        pdf_bytes = create_pdf_bytes(pdf_title, pdf_text)
        pdf_name = f"itinerary_{ctx.get('destination','trip')}_{ctx.get('departure_date','')}_to_{ctx.get('return_date','')}.pdf"
        st.download_button(
            label="⬇️ Download Itinerary (PDF)",
            data=pdf_bytes,
            file_name=pdf_name,
            mime="application/pdf",
            key="download_live_itinerary",
        )
    except Exception:
        pass