"""Season storyline events, captions, and static matplotlib PNGs.

The storyline window is Apr 15 - Oct 15. Events describe the observed season
only; they are not forecasts. Static PNGs use the same four aligned panels as
the interactive dashboard storyline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import metrics  # noqa: E402


def _counted(count: int, singular: str, plural: str | None = None) -> str:
    """Write '1 day' or '3 days' instead of 'day(s)'."""
    noun = singular if int(count) == 1 else (plural or singular + "s")
    return f"{int(count)} {noun}"


def _longest_bool_run(flags: list[bool]) -> tuple[int, int, int]:
    best_len, best_start, best_end = 0, -1, -1
    cur_len, cur_start = 0, 0
    for index, flag in enumerate(flags):
        if flag:
            if cur_len == 0:
                cur_start = index
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start, best_end = cur_len, cur_start, index
        else:
            cur_len = 0
    return best_len, best_start, best_end


def _window_weather(
    weather: pd.DataFrame | None,
    year: int,
    start: tuple[int, int] = metrics.STORY_START,
    end: tuple[int, int] = metrics.STORY_END,
) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    full_dates = pd.date_range(
        start=pd.Timestamp(year=int(year), month=start[0], day=start[1]),
        end=pd.Timestamp(year=int(year), month=end[0], day=end[1]),
        freq="D",
    )
    if weather is None or len(weather) == 0 or "date" not in weather.columns:
        return full_dates, pd.DataFrame(index=full_dates)
    frame = weather.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.loc[
        frame["date"].notna()
        & (frame["date"].dt.year == int(year))
        & metrics.date_window_mask(frame["date"], start, end)
    ]
    frame = frame.drop_duplicates("date", keep="first").sort_values("date")
    for column in ("PRECTOTCORR", "T2M_MAX", "T2M_MIN"):
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    indexed = frame.set_index("date")[["PRECTOTCORR", "T2M_MAX", "T2M_MIN"]]
    indexed = indexed.reindex(full_dates)
    return full_dates, indexed


def extract_season_events(
    weather: pd.DataFrame | None,
    ndvi: pd.DataFrame | None,
    year: int,
    start: tuple[int, int] = metrics.STORY_START,
    end: tuple[int, int] = metrics.STORY_END,
) -> list[dict[str, Any]]:
    """Extract descriptive events within the Apr 15 - Oct 15 storyline window."""
    full_dates, daily = _window_weather(weather, year, start, end)
    events: list[dict[str, Any]] = []

    rain = daily["PRECTOTCORR"] if "PRECTOTCORR" in daily.columns else pd.Series(np.nan, index=full_dates)
    tmax = daily["T2M_MAX"] if "T2M_MAX" in daily.columns else pd.Series(np.nan, index=full_dates)

    # Largest 2 rain days >= 25 mm.
    rain_candidates = [
        (pd.Timestamp(date).date().isoformat(), float(amount))
        for date, amount in rain.items()
        if not pd.isna(amount) and float(amount) >= metrics.HEAVY_RAIN_MM
    ]
    rain_candidates.sort(key=lambda item: (-item[1], item[0]))
    for date_text, amount in rain_candidates[:2]:
        events.append(
            {
                "type": "heavy_rain",
                "panel": "rain",
                "date": date_text,
                "value_mm": round(amount, 2),
                "label": f"{amount:.1f} mm rain",
            }
        )

    # Longest run of days with Tmax >= 32 C.
    heat_flags = [(not pd.isna(v)) and float(v) >= metrics.HEAT_TMAX_C for v in tmax]
    heat_len, heat_start, heat_end = _longest_bool_run(heat_flags)
    if heat_len > 0:
        run_tmax = pd.to_numeric(tmax.iloc[heat_start : heat_end + 1], errors="coerce")
        events.append(
            {
                "type": "heat_run",
                "panel": "temp",
                "date": pd.Timestamp(full_dates[heat_start]).date().isoformat(),
                "start_date": pd.Timestamp(full_dates[heat_start]).date().isoformat(),
                "end_date": pd.Timestamp(full_dates[heat_end]).date().isoformat(),
                "days": int(heat_len),
                "max_tmax_c": round(float(run_tmax.max()), 2),
                "label": f"{_counted(heat_len, 'day')} Tmax ≥32°C",
            }
        )

    # Longest dry spell (rain < 1 mm), reported when >= 10 days.
    dry_flags = [(not pd.isna(v)) and float(v) < metrics.DRY_RAIN_MM for v in rain]
    dry_len, dry_start, dry_end = _longest_bool_run(dry_flags)
    if dry_len >= 10 and dry_start >= 0:
        events.append(
            {
                "type": "dry_spell",
                "panel": "rain",
                "date": pd.Timestamp(full_dates[dry_start]).date().isoformat(),
                "start_date": pd.Timestamp(full_dates[dry_start]).date().isoformat(),
                "end_date": pd.Timestamp(full_dates[dry_end]).date().isoformat(),
                "days": int(dry_len),
                "label": f"{dry_len}-day dry spell",
            }
        )

    # NDVI events from kept scenes inside the storyline window.
    ndvi_frame = pd.DataFrame(columns=["date", "mean_ndvi", "std_ndvi", "clear_pct"])
    if ndvi is not None and len(ndvi) > 0 and "date" in ndvi.columns:
        frame = ndvi.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        if "kept" in frame.columns:
            frame = frame.loc[frame["kept"].astype(bool)]
        frame = frame.loc[
            frame["date"].notna()
            & (frame["date"].dt.year == int(year))
            & metrics.date_window_mask(frame["date"], start, end)
        ]
        frame = frame.loc[pd.to_numeric(frame["mean_ndvi"], errors="coerce").notna()]
        ndvi_frame = frame.sort_values("date").reset_index(drop=True)

    # Peak NDVI uses the Jun 1 - Sep 15 peak window everywhere, including
    # the storyline panel and captions.
    peak = None
    if len(ndvi_frame) > 0:
        in_peak_window = metrics.date_window_mask(
            ndvi_frame["date"], metrics.PEAK_NDVI_START, metrics.PEAK_NDVI_END
        )
        peak_candidates = ndvi_frame.loc[in_peak_window]
        if len(peak_candidates) > 0:
            peak = peak_candidates.loc[
                pd.to_numeric(peak_candidates["mean_ndvi"]).idxmax()
            ]
    if peak is not None:
        peak_date = pd.Timestamp(peak["date"]).date().isoformat()
        events.append(
            {
                "type": "peak_ndvi",
                "panel": "ndvi",
                "date": peak_date,
                "value": round(float(peak["mean_ndvi"]), 4),
                "std_ndvi": (
                    round(float(peak["std_ndvi"]), 4)
                    if "std_ndvi" in peak and not pd.isna(peak["std_ndvi"])
                    else None
                ),
                "clear_pct": (
                    round(float(peak["clear_pct"]), 1)
                    if "clear_pct" in peak and not pd.isna(peak["clear_pct"])
                    else None
                ),
                "label": f"Peak NDVI {float(peak['mean_ndvi']):.2f}",
            }
        )
    if len(ndvi_frame) >= 2:
        dates = pd.to_datetime(ndvi_frame["date"]).tolist()
        values = pd.to_numeric(ndvi_frame["mean_ndvi"]).astype(float).tolist()
        deltas = [values[i] - values[i - 1] for i in range(1, len(values))]
        best_pos = int(np.argmax(np.abs(deltas)))
        delta = deltas[best_pos]
        if abs(delta) >= 0.15:
            start_text = pd.Timestamp(dates[best_pos]).date().isoformat()
            end_text = pd.Timestamp(dates[best_pos + 1]).date().isoformat()
            direction = "rise" if delta > 0 else "drop"
            events.append(
                {
                    "type": "ndvi_change",
                    "panel": "ndvi",
                    "date": end_text,
                    "start_date": start_text,
                    "end_date": end_text,
                    "delta": round(float(delta), 4),
                    "direction": direction,
                    "from_value": round(float(values[best_pos]), 4),
                    "to_value": round(float(values[best_pos + 1]), 4),
                    "label": f"NDVI {direction} {abs(delta):.2f}",
                }
            )
    return events


def storyline_captions(
    weather: pd.DataFrame | None,
    ndvi: pd.DataFrame | None,
    events: list[dict[str, Any]],
    year: int,
) -> list[str]:
    """Return 3-5 short descriptive captions generated from the season numbers."""
    full_dates, daily = _window_weather(weather, year)
    rain = daily["PRECTOTCORR"] if "PRECTOTCORR" in daily.columns else pd.Series(dtype=float)
    tmax = daily["T2M_MAX"] if "T2M_MAX" in daily.columns else pd.Series(dtype=float)
    rain_valid = pd.to_numeric(rain, errors="coerce")
    tmax_valid = pd.to_numeric(tmax, errors="coerce")

    peak_event = next((e for e in events if e["type"] == "peak_ndvi"), None)
    if peak_event:
        clear = peak_event.get("clear_pct")
        clear_text = f" ({clear:.0f}% clear)" if clear is not None else ""
        caption_ndvi = (
            f"Peak NDVI {peak_event['value']:.2f} on "
            f"{pd.Timestamp(peak_event['date']).strftime('%b %d')}{clear_text}."
        )
    else:
        caption_ndvi = "No kept NDVI scenes in the Jun 1–Sep 15 peak window."

    if rain_valid.notna().any():
        total_rain = float(rain_valid.sum())
        heavy_days = int((rain_valid >= metrics.HEAVY_RAIN_MM).sum())
        caption_rain = (
            f"Season rain totalled {total_rain:.1f} mm; "
            f"{_counted(heavy_days, 'day')} reached 25 mm or more."
        )
    else:
        caption_rain = "No daily rain observations in the Apr 15–Oct 15 window."

    heat_event = next((e for e in events if e["type"] == "heat_run"), None)
    if heat_event:
        start_label = pd.Timestamp(heat_event["start_date"]).strftime("%b %d")
        end_label = pd.Timestamp(heat_event["end_date"]).strftime("%b %d")
        caption_heat = (
            f"Longest Tmax ≥32°C run was {_counted(heat_event['days'], 'day')}, "
            f"{start_label} to {end_label}."
        )
    elif tmax_valid.notna().any():
        caption_heat = "No day reached Tmax ≥32°C in the season window."
    else:
        caption_heat = "No daily temperature observations in the season window."

    dry_event = next((e for e in events if e["type"] == "dry_spell"), None)
    if dry_event:
        caption_dry = (
            f"Longest dry spell (<1 mm) was {_counted(dry_event['days'], 'day')}, "
            f"ending {pd.Timestamp(dry_event['end_date']).strftime('%b %d')}."
        )
    else:
        dry_flags = [
            (not pd.isna(v)) and float(v) < metrics.DRY_RAIN_MM for v in rain
        ]
        longest_dry, _, _ = _longest_bool_run(dry_flags)
        caption_dry = (
            f"Longest dry spell (<1 mm) was {_counted(longest_dry, 'day')}, "
            "below the 10-day event threshold."
        )

    gdd = metrics.daily_gdd(daily.get("T2M_MAX"), daily.get("T2M_MIN"))
    if gdd.notna().any():
        caption_gdd = (
            f"Cumulative GDD reached {float(gdd.sum()):.0f}°C-days "
            "(Tmax cap 30°C, Tmin floor 10°C, base 10°C)."
        )
    else:
        caption_gdd = "No daily temperature observations for cumulative GDD."

    captions = [caption_ndvi, caption_rain, caption_heat, caption_dry, caption_gdd]
    return captions[:5]


_EVENT_COLORS = {
    "heavy_rain": "#2563eb",
    "dry_spell": "#92400e",
    "heat_run": "#dc2626",
    "peak_ndvi": "#15803d",
    "ndvi_change": "#7c3aed",
}


def write_storyline_png(
    path: Path,
    field_id: str,
    year: int,
    crop_name: str | None,
    weather: pd.DataFrame | None,
    ndvi: pd.DataFrame | None,
    events: list[dict[str, Any]],
    captions: list[str],
    dpi: int = 150,
) -> Path:
    """Write one four-panel season storyline PNG at 150 dpi."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    daily = metrics.daily_season_series(weather if weather is not None else pd.DataFrame(), year)
    story_start = pd.Timestamp(year=int(year), month=4, day=15)
    story_end = pd.Timestamp(year=int(year), month=10, day=15)

    ndvi_frame = pd.DataFrame(columns=["date", "mean_ndvi", "std_ndvi", "clear_pct"])
    if ndvi is not None and len(ndvi) > 0 and "date" in ndvi.columns:
        frame = ndvi.copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        if "kept" in frame.columns:
            frame = frame.loc[frame["kept"].astype(bool)]
        frame = frame.loc[
            frame["date"].notna()
            & (frame["date"].dt.year == int(year))
            & metrics.date_window_mask(frame["date"], metrics.STORY_START, metrics.STORY_END)
        ]
        frame = frame.loc[pd.to_numeric(frame["mean_ndvi"], errors="coerce").notna()]
        ndvi_frame = frame.sort_values("date").reset_index(drop=True)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(11.0, 11.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 0.9, 1.0, 0.9]},
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.17, hspace=0.36)
    ax_ndvi, ax_rain, ax_temp, ax_gdd = axes

    # Panel 1: kept NDVI points joined with a thin line, fixed 0-1 axis.
    if len(ndvi_frame) > 0:
        ndvi_dates = pd.to_datetime(ndvi_frame["date"])
        ndvi_values = pd.to_numeric(ndvi_frame["mean_ndvi"], errors="coerce")
        ax_ndvi.plot(
            ndvi_dates,
            ndvi_values,
            color="#15803d",
            linewidth=0.8,
            zorder=2,
        )
        ax_ndvi.scatter(
            ndvi_dates,
            ndvi_values,
            s=22,
            color="#15803d",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="Field mean NDVI (kept scenes)",
        )
        ax_ndvi.set_ylabel("NDVI")
        ax_ndvi.legend(loc="upper left", fontsize=7, frameon=False)
    else:
        ax_ndvi.text(
            0.5,
            0.55,
            "No kept NDVI scenes",
            transform=ax_ndvi.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#666666",
        )
        ax_ndvi.set_ylabel("NDVI")
    ax_ndvi.set_ylim(0.0, 1.0)
    ax_ndvi.set_title("Field mean NDVI (kept scenes, ≥60% clear)", loc="left", fontsize=9, fontweight="bold")

    # Panel 2: daily rain bars.
    if len(daily) > 0 and daily["PRECTOTCORR"].notna().any():
        rain_values = pd.to_numeric(daily["PRECTOTCORR"], errors="coerce")
        ax_rain.bar(
            pd.to_datetime(daily["date"]),
            rain_values,
            width=0.8,
            color="#3b82f6",
            alpha=0.8,
            label="Daily rain",
        )
        ax_rain.set_ylabel("Rain (mm)")
        ax_rain.legend(loc="upper left", fontsize=7, frameon=False)
    else:
        ax_rain.text(
            0.5,
            0.55,
            "No weather observations",
            transform=ax_rain.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#666666",
        )
        ax_rain.set_ylabel("Rain (mm)")
    ax_rain.set_title("Daily rainfall", loc="left", fontsize=9, fontweight="bold")

    # Panel 3: Tmax and Tmin with 32 C threshold.
    if len(daily) > 0 and daily["T2M_MAX"].notna().any():
        ax_temp.plot(
            pd.to_datetime(daily["date"]),
            pd.to_numeric(daily["T2M_MAX"], errors="coerce"),
            color="#dc2626",
            linewidth=1.0,
            label="Tmax (°C)",
        )
        ax_temp.plot(
            pd.to_datetime(daily["date"]),
            pd.to_numeric(daily["T2M_MIN"], errors="coerce"),
            color="#2563eb",
            linewidth=1.0,
            label="Tmin (°C)",
        )
        ax_temp.axhline(
            metrics.HEAT_TMAX_C,
            color="#7f1d1d",
            linestyle="--",
            linewidth=0.9,
            label="32°C threshold",
        )
        ax_temp.set_ylabel("Temp (°C)")
        ax_temp.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)
    else:
        ax_temp.text(
            0.5,
            0.55,
            "No weather observations",
            transform=ax_temp.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#666666",
        )
        ax_temp.set_ylabel("Temp (°C)")
    ax_temp.set_title("Daily temperature extremes", loc="left", fontsize=9, fontweight="bold")

    # Panel 4: cumulative GDD.
    if len(daily) > 0 and daily["cumulative_gdd_c"].notna().any():
        ax_gdd.plot(
            pd.to_datetime(daily["date"]),
            pd.to_numeric(daily["cumulative_gdd_c"], errors="coerce"),
            color="#0f766e",
            linewidth=1.2,
            label="GDD (°C-days)",
        )
        ax_gdd.set_ylabel("GDD (°C-days)")
        ax_gdd.legend(loc="upper left", fontsize=7, frameon=False)
    else:
        ax_gdd.text(
            0.5,
            0.55,
            "No weather observations",
            transform=ax_gdd.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color="#666666",
        )
        ax_gdd.set_ylabel("GDD (°C-days)")
    ax_gdd.set_title(
        "Cumulative GDD (Tmax cap 30°C, Tmin floor 10°C, base 10°C)",
        loc="left",
        fontsize=9,
        fontweight="bold",
    )
    ax_gdd.set_xlabel("Date (Apr 15 – Oct 15)")

    ax_gdd.xaxis.set_major_locator(mdates.MonthLocator())
    ax_gdd.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax_gdd.xaxis.set_minor_locator(mdates.DayLocator(bymonthday=[1, 15]))
    for ax in axes:
        ax.set_xlim(story_start, story_end)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        is_bottom = ax is ax_gdd
        ax.tick_params(axis="both", labelsize=8)
        ax.tick_params(
            axis="x",
            bottom=is_bottom,
            labelbottom=is_bottom,
            which="both",
        )

    panel_map = {
        "rain": ax_rain,
        "temp": ax_temp,
        "ndvi": ax_ndvi,
    }
    events_by_panel: dict[str, list[dict[str, Any]]] = {"rain": [], "temp": [], "ndvi": []}
    for event in events:
        panel_name = event.get("panel") or {
            "heavy_rain": "rain",
            "dry_spell": "rain",
            "heat_run": "temp",
            "peak_ndvi": "ndvi",
            "ndvi_change": "ndvi",
        }.get(event.get("type", ""), "rain")
        events_by_panel.setdefault(panel_name, []).append(event)

    # Annotation lanes sit above each panel (inside the panel's own gap), never
    # over plotted NDVI points or rain bars and never touching the next panel.
    lane_ys = [1.04, 1.16, 1.28]
    for panel_name, panel_events in events_by_panel.items():
        ax = panel_map.get(panel_name, ax_rain)
        ordered = sorted(panel_events, key=lambda item: (item.get("date", ""), item.get("type", "")))
        for index, event in enumerate(ordered):
            color = _EVENT_COLORS.get(event.get("type", ""), "#374151")
            start_text = event.get("start_date") or event.get("date")
            end_text = event.get("end_date") or event.get("date")
            if not start_text:
                continue
            start_dt = pd.Timestamp(start_text)
            end_dt = pd.Timestamp(end_text)
            if end_dt > start_dt:
                ax.axvspan(start_dt, end_dt, color=color, alpha=0.10, zorder=0)
                x_pos = start_dt + (end_dt - start_dt) / 2
            else:
                ax.axvline(start_dt, color=color, linestyle=":", linewidth=0.9, alpha=0.75, zorder=1)
                x_pos = start_dt
            if event.get("type") == "peak_ndvi" and event.get("value") is not None:
                ax.scatter(
                    [start_dt],
                    [float(event["value"])],
                    s=95,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.3,
                    zorder=4,
                )
            y_lane = lane_ys[min(index, len(lane_ys) - 1)]
            date_fraction = (x_pos - story_start) / (story_end - story_start)
            ha = "right" if date_fraction > 0.68 else "left"
            ax.text(
                x_pos,
                y_lane,
                event.get("label", event.get("type", "event")),
                transform=ax.get_xaxis_transform(),
                ha=ha,
                va="bottom",
                fontsize=7.2,
                color="#1f2937",
                zorder=6,
                clip_on=False,
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "white",
                    "edgecolor": color,
                    "linewidth": 0.6,
                    "alpha": 0.95,
                },
            )

    title_crop = crop_name if crop_name else "No CDL crop"
    fig.suptitle(
        f"{field_id} — {year} — {title_crop}",
        x=0.085,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.085,
        0.955,
        "Season storyline (Apr 15 – Oct 15). Descriptive observed data only.",
        ha="left",
        fontsize=8,
        color="#4b5563",
    )
    caption_text = "\n".join(f"• {caption}" for caption in captions[:5])
    fig.text(
        0.012,
        0.015,
        caption_text,
        ha="left",
        va="bottom",
        fontsize=10,
        color="#1f2937",
        linespacing=1.35,
    )
    fig.savefig(path, dpi=int(dpi), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def write_events_json(
    path: Path,
    field_id: str,
    years_payload: dict[str, dict[str, Any]],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "field_id": field_id,
        "storyline_window": "Apr 15 - Oct 15",
        "definitions": {
            "heavy_rain_days": "largest 2 days with PRECTOTCORR ≥ 25 mm",
            "heat_run": "longest run of days with Tmax ≥ 32°C",
            "dry_spell": "longest run of days with rain < 1 mm, reported when ≥ 10 days",
            "peak_ndvi": "kept NDVI scene with maximum field mean NDVI in Jun 1 – Sep 15",
            "ndvi_change": (
                "largest absolute change between consecutive kept NDVI scenes, "
                "reported when ≥ 0.15"
            ),
        },
        "years": years_payload,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
