import folium
import json
import os
import pandas as pd
from db.database import get_all_violations

# Hardcoded sample locations for demo (lat/lon for major Indian cities)
LOCATION_COORDS = {
    "Zone A - MG Road":      (12.9716, 77.5946),
    "Zone B - Anna Nagar":   (13.0850, 80.2101),
    "Zone C - Connaught":    (28.6315, 77.2167),
    "Zone D - Juhu Beach":   (19.0990, 72.8265),
    "Zone E - Park Street":  (22.5535, 88.3511),
    "Unknown":               (13.0827, 80.2707),
}

def generate_heatmap(output_dir: str = "outputs") -> dict:
    """
    Tool: generate_heatmap
    Generates an interactive Folium heatmap of all violations logged in the DB.
    Returns path to HTML heatmap file.
    """
    violations = get_all_violations()
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "violation_heatmap.html")

    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5,
                   tiles="CartoDB positron")

    risk_colors = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green", "NONE": "blue"}

    for v in violations:
        loc = v.get("location", "Unknown")
        coords = LOCATION_COORDS.get(loc, LOCATION_COORDS["Unknown"])
        color = risk_colors.get(v.get("risk_level", "LOW"), "blue")
        popup_html = f"""
        <b>Plate:</b> {v['plate']}<br>
        <b>Violation:</b> {v['violation_type']}<br>
        <b>Risk:</b> {v['risk_level']}<br>
        <b>Time:</b> {v['timestamp']}
        """
        folium.CircleMarker(
            location=coords,
            radius=10 if v.get("risk_level") == "HIGH" else 7,
            color=color, fill=True, fill_color=color, fill_opacity=0.7,
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(m)

    # Add legend
    legend_html = """
    <div style="position:fixed;bottom:30px;left:30px;z-index:9999;
                background:white;padding:12px;border-radius:8px;
                border:1px solid #ccc;font-size:13px;">
    <b>Risk Level</b><br>
    <span style="color:red">&#9679;</span> HIGH<br>
    <span style="color:orange">&#9679;</span> MEDIUM<br>
    <span style="color:green">&#9679;</span> LOW
    </div>"""
    m.get_root().html.add_child(folium.Element(legend_html))
    m.save(out_path)

    return {
        "success": True,
        "heatmap_path": out_path,
        "violations_plotted": len(violations),
        "message": f"Heatmap generated with {len(violations)} violation(s) plotted."
    }
