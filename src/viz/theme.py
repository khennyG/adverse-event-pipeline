"""Visual identity for the pipeline: the signal control room.

Pharmacovigilance talks about "signals" rising above "background noise",
so the visual system takes that literally: a deep night-shift control room
ground, quiet slate ink for the noise floor, and seven saturated hues that
mark system organ classes the way channels light up on a monitoring desk.

The categorical palette was validated with the six-check palette validator
(lightness band, chroma floor, CVD adjacent-pair separation, normal-vision
floor, surface contrast) on both the dark ground #0E1420 and the light
ground #FAF7F2. All checks pass on dark; on light, three hues sit at
~2.9:1 contrast, which is compensated everywhere by direct labels.

Color follows the entity: each major SOC owns its hue permanently
(SOC_COLORS), regardless of filtering or rank. SOCs outside the seven get
the neutral slate and fold into "Other" in legends.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# --- Grounds and ink ---------------------------------------------------

DARK_BG = "#0E1420"        # control-room ground (README + dashboard default)
DARK_PANEL = "#161E2E"
LIGHT_BG = "#FAF7F2"       # paper ground (light mode)

INK = "#E8EDF5"            # primary ink on dark
INK_MUTED = "#8A93A6"      # secondary ink / noise floor / "Other"
INK_FAINT = "#3A4356"      # gridlines, frames
NOISE = "#4A5468"          # sub-threshold marks: present but quiet

# --- Categorical: one hue per major SOC, fixed forever -----------------

SOC_COLORS: dict[str, str] = {
    "General disorders and administration site conditions": "#1E9BD1",  # cyan
    "Nervous system disorders": "#7A63E6",                              # violet
    "Gastrointestinal disorders": "#C9821B",                            # amber
    "Cardiac disorders": "#E05537",                                     # red-orange
    "Blood and lymphatic system disorders": "#D9538D",                  # magenta
    "Skin and subcutaneous tissue disorders": "#2FA968",                # green
    "Infections and infestations": "#14A08A",                           # teal
}
OTHER_SOC = "#8A93A6"

# --- Reserved status hue ----------------------------------------------

SIGNAL_RED = "#FF4D5E"     # flagged-signal accent; never used as a series color

# --- Sequential and diverging -----------------------------------------

SEQUENTIAL = ["#13293D", "#155377", "#1E7DAB", "#3FA8D5", "#7ACCEC", "#BEE8F8"]
DIVERGING = ["#1E7DAB", "#5E7A8C", "#8A93A6", "#B07A55", "#E05537"]  # cool -> neutral -> warm

FONT_MONO = "Menlo, DejaVu Sans Mono, Consolas, monospace"
FONT_BODY = "Avenir Next, Helvetica Neue, DejaVu Sans, Arial, sans-serif"


def soc_color(soc: str | None) -> str:
    """Stable hue for a SOC; unknown or minor SOCs share the neutral slate."""
    return SOC_COLORS.get(soc or "", OTHER_SOC)


def register_template() -> None:
    """Register and activate the 'faers_dark' plotly template."""
    pio.templates["faers_dark"] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_BG,
            font={"family": FONT_BODY, "color": INK, "size": 13},
            title={"font": {"family": FONT_MONO, "size": 17, "color": INK}, "x": 0.02},
            xaxis={
                "gridcolor": INK_FAINT, "gridwidth": 0.5, "zeroline": False,
                "linecolor": INK_FAINT, "ticks": "outside", "tickcolor": INK_FAINT,
                "tickfont": {"family": FONT_MONO, "size": 11, "color": INK_MUTED},
                "title": {"font": {"family": FONT_MONO, "size": 12, "color": INK_MUTED}},
            },
            yaxis={
                "gridcolor": INK_FAINT, "gridwidth": 0.5, "zeroline": False,
                "linecolor": INK_FAINT, "ticks": "outside", "tickcolor": INK_FAINT,
                "tickfont": {"family": FONT_MONO, "size": 11, "color": INK_MUTED},
                "title": {"font": {"family": FONT_MONO, "size": 12, "color": INK_MUTED}},
            },
            legend={
                "bgcolor": "rgba(0,0,0,0)",
                "font": {"family": FONT_MONO, "size": 11, "color": INK},
            },
            hoverlabel={
                "bgcolor": DARK_PANEL,
                "bordercolor": INK_FAINT,
                "font": {"family": FONT_MONO, "size": 12, "color": INK},
            },
            colorway=list(SOC_COLORS.values()),
            margin={"l": 70, "r": 30, "t": 70, "b": 60},
        )
    )
    pio.templates.default = "faers_dark"
