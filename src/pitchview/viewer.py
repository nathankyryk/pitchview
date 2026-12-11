"""PitchView's demo viewer: pre-rendered clips with their scores and match stats.

It reads a bundle folder made by `pitchview bundle` and runs no model:

    <bundle>/manifest.json            tabs, clips, scores and stats
    <bundle>/videos/<tab>/<clip>.mp4  one rendered video per tab and clip

`pitchview viewer` serves it with Gradio. For the free Hugging Face Space, `pitchview space` writes the
same viewer as one static page (space_page.html) with the bundle beside it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

# Every tab the viewer knows, in display order: (title, what it shows). A tab appears once the
# bundle has its videos; the viewer opens on "full".
TABS = {
    "truth": (
        "Ground truth",
        (
            "SoccerNet's labels: every person's box, role, team, jersey number and pitch position. "
            "Every other tab is scored against these."
        ),
    ),
    "specialist": (
        "Specialist",
        (
            "The fine-tuned RF-DETR detector with ByteTrack: boxes for players, goalkeepers, referees and "
            "the ball, each with a track id. No teams, numbers or pitch positions yet."
        ),
    ),
    "foundation": (
        "Foundation",
        (
            'SAM 3.1 out of the box, with no training: one text prompt, "person", gives a mask and a track '
            "for everyone it finds, spectators included. No roles, ball, teams or numbers."
        ),
    ),
    "full": (
        "Full system",
        (
            "SAM 3.1 masks and tracks every person; the fine-tuned RF-DETR detector gives each mask its role "
            "(player, goalkeeper or referee) and finds the ball. Teams come from the masked kit colours, each "
            "jersey number is voted over the whole track and tied to that mask, and the fine-tuned pitch model "
            "places everyone on the radar."
        ),
    ),
}
TEAM_NAMES = {"left": "Left team", "right": "Right team"}


def load_manifest(bundle: Path) -> dict:
    return json.loads((Path(bundle) / "manifest.json").read_text())


def video_path(bundle: Path, tab: str, clip: str) -> str | None:
    path = Path(bundle) / "videos" / tab / f"{clip}.mp4"
    return str(path) if path.is_file() else None


def clip_label(manifest: dict, clip: str) -> str:
    game = manifest["clips"][clip].get("game")
    return f"{clip} (game {game})" if game else clip


REPO = "https://github.com/nathankyryk/pitchview"

# Shown under the app and in the Space's README. The SAM License asks that published results
# acknowledge SAM; the clips' broadcast rights stay with the leagues and broadcasters.
CREDITS = (
    "**Credits.** Clips: SoccerNet Game State Reconstruction (SN-GSR-2024, GPL-3.0; Somers et al., CVPR "
    "Workshops 2024). The footage belongs to its leagues and broadcasters and is shown in short, compressed, "
    "annotated excerpts for research and demonstration; the clips keep their source's terms, not this "
    "page's license. Models: SAM 3.1 (Meta, SAM License), RF-DETR (Roboflow, Apache-2.0), a pitch keypoint "
    "model fine-tuned from Roboflow's sports weights with Ultralytics (AGPL-3.0), PARSeq (Apache-2.0) and "
    "SigLIP (Google, Apache-2.0). Baseline: sn-gamestate (GPL-3.0), rescored with SoccerNet's sn-trackeval. "
    f"Code and full results: {REPO}"
)

SPACE_README = """---
title: PitchView
emoji: ⚽
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: Soccer game state from broadcast video, on SoccerNet GSR
---

# PitchView

Broadcast soccer video in, game state out: every player's team, role, jersey number and position
on the pitch, frame by frame, scored on SoccerNet's Game State Reconstruction benchmark.

This Space is one static page that plays pre-rendered test clips; it runs no model. Code, method and
full results: {repo}

The page's code is AGPL-3.0; the clips and models credited below keep their own licenses.

{credits}
"""


def compare_pair(tabs: list[str]) -> tuple[str, str]:
    """The two tabs Compare opens with: the untrained foundation model against the full system."""
    return ("foundation", tabs[-1]) if "foundation" in tabs else (tabs[0], tabs[-1])


def static_page(bundle: Path) -> str:
    """The viewer as one static HTML page (space_page.html) for a free Hugging Face Space: the
    same tabs, cards and Compare, with the cards rendered here by the functions the Gradio app uses."""
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": False})
    bundle = Path(bundle)
    manifest = load_manifest(bundle)
    clips = list(manifest["clips"])
    tabs = [t for t in TABS if any(video_path(bundle, t, c) for c in clips)]
    link = f'<a href="{REPO}">{REPO}</a>'
    data = {
        "header": md.renderInline(header(manifest)),
        "credits": md.render(CREDITS).replace(REPO, link, 1),
        "tabs": [{"id": t, "title": TABS[t][0], "blurb": md.render(TABS[t][1])} for t in tabs],
        "first_tab": "full" if "full" in tabs else tabs[0],
        "compare": compare_pair(tabs),
        "clips": [{"id": c, "label": clip_label(manifest, c)} for c in clips],
        "cards": {
            c: {
                "stats": md.render(stats_card(manifest, c)),
                "score": {t: md.render(score_card(manifest, c, t)) for t in tabs},
            }
            for c in clips
        },
        "videos": {t: {c: f"demo/videos/{t}/{c}.mp4" for c in clips if video_path(bundle, t, c)} for t in tabs},
    }
    # "</" would end the <script> block early; "<\/" reads the same in JSON.
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (Path(__file__).parent / "space_page.html").read_text(encoding="utf-8").replace("__DATA__", blob)


def make_space(bundle: Path, out: Path) -> int:
    """A static Hugging Face Space folder: index.html (the viewer as one page), a README with the
    Space settings and credits, the bundle as demo/, and Git LFS rules for the videos. Static Spaces
    are free; Gradio ones need a paid plan. Returns the folder's size in bytes."""
    bundle, out = Path(bundle), Path(out)
    if not (bundle / "manifest.json").exists():
        raise FileNotFoundError(f"{bundle} has no manifest.json: run `pitchview bundle ... --out {bundle}` first")
    out.mkdir(parents=True, exist_ok=True)
    for old in ("app.py", "viewer.py"):  # left by the Gradio version of this folder
        (out / old).unlink(missing_ok=True)
    shutil.copytree(bundle, out / "demo", dirs_exist_ok=True)
    files = {
        "index.html": static_page(bundle),
        "README.md": SPACE_README.format(repo=REPO, credits=CREDITS),
        ".gitattributes": "*.mp4 filter=lfs diff=lfs merge=lfs -text\n",
    }
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    return sum(f.stat().st_size for f in out.rglob("*") if f.is_file())


def header(manifest: dict) -> str:
    o = manifest["overall"]
    return (
        "**PitchView** Every player's team, role, jersey number and pitch position, from broadcast video. "
        f"**{o['gs_hota']:.1f} GS-HOTA** on the SoccerNet GSR {o['split']} split ({o['clips']} clips), "
        f"against {o['baseline']:.1f} for the official baseline."
    )


def score_card(manifest: dict, clip: str, tab: str) -> str:
    """This clip's score for one tab: a label, the number large, then the baseline."""
    s = manifest["clips"][clip].get("scores", {}).get(tab)
    if not s:
        return ""
    if s.get("gs_hota") is None:
        return ""
    lines = ["GS-HOTA on this clip", f"# {s['gs_hota']:.1f}"]
    if s.get("baseline") is not None:
        lines.append(f"Official baseline {s['baseline']:.1f}")
    if s.get("note"):
        lines.append(s["note"])
    return "\n\n".join(lines)


def stats_card(manifest: dict, clip: str) -> str:
    """The clip's stats, labelled as the clip's: a GSR clip is 30 seconds of one match. Each stat
    is a small heading over its value; what they measure is in the last line."""
    entry = manifest["clips"][clip]
    st = entry.get("stats") or {}
    names = {**TEAM_NAMES, **(entry.get("teams") or {})}
    seconds = entry.get("seconds")
    span = f"this clip's {seconds:.0f} seconds" if seconds else "this clip"
    lines, notes = [], [f"From {span} only and only counting the players in view."]
    if share := st.get("possession_pct"):
        lines.append("#### Possession\n" + " · ".join(f"{names.get(t, t)} {p:.0f}%" for t, p in share.items()))
        notes.append("Possession: share of the clip each team had the player nearest the ball.")
    if fast := st.get("fastest"):
        team = names.get(fast.get("team"), "unknown team")
        number = f"#{fast['jersey']}" if fast.get("jersey") else ""
        if fast.get("name"):
            who = f"{fast['name']} ({number}, {team})" if number else f"{fast['name']} ({team})"
        else:
            who = f"{number or 'a player'} ({team})"
        lines.append(f"#### Fastest player\n{who}, {fast['top_speed_kmh']:.1f} km/h")
    if "median_top_speed_kmh" in st:
        lines.append(f"#### Median top speed\n{st['median_top_speed_kmh']:.1f} km/h")
        notes.append("Median top speed: players tracked for 5 s or more.")
    return "\n\n".join([*lines, "\\\n".join(notes)])  # one note per line: a backslash is a markdown line break


def _tab(gr, bundle: Path, manifest: dict, tab: str, clip: str) -> tuple:
    title, blurb = TABS[tab]
    with gr.Tab(title, id=tab), gr.Row(elem_classes="pv-row"):
        video = gr.Video(value=video_path(bundle, tab, clip), show_label=False, elem_classes="pv-video")
        with gr.Column(min_width=260, elem_classes="pv-side"):
            score = gr.Markdown(score_card(manifest, clip, tab), elem_classes="pv-score")
            stats = gr.Markdown(stats_card(manifest, clip), elem_classes="pv-stats")
            gr.Markdown(blurb, elem_classes="pv-note")
    return tab, video, score, stats


# Play both compare videos in step from the left one's time, or from the start once it has ended
# (they are separate players, so this is how they line up).
PLAY_BOTH = """() => {
  const videos = ["#compare-a video", "#compare-b video"].map((s) => document.querySelector(s)).filter(Boolean);
  if (!videos.length) return;
  const t = videos[0].ended ? 0 : videos[0].currentTime;
  videos.forEach((v) => { v.pause(); v.currentTime = t; });
  videos.forEach((v) => v.play());
}"""
PAUSE_BOTH = """() => {
  ["#compare-a video", "#compare-b video"].forEach((s) => document.querySelector(s)?.pause());
}"""


def _compare(gr, bundle: Path, tabs: list[str], clip: str) -> tuple:
    """Any two tabs side by side on the same clip."""
    titles = [(TABS[t][0], t) for t in tabs]
    left, right = compare_pair(tabs)
    with gr.Tab("Compare", id="compare"):
        # One slim row: each picker sits over its video, the buttons between them.
        with gr.Row(elem_classes="pv-controls"):
            pick = {"choices": titles, "show_label": False, "container": False, "min_width": 200}
            pick_a = gr.Dropdown(value=left, label="Left", **pick)
            play = gr.Button("Play both", variant="primary", scale=0, min_width=120)
            pause = gr.Button("Pause both", scale=0, min_width=120)
            pick_b = gr.Dropdown(value=right, label="Right", **pick)
        with gr.Row(elem_classes="pv-compare"):
            video_a = gr.Video(value=video_path(bundle, left, clip), show_label=False, elem_id="compare-a")
            video_b = gr.Video(value=video_path(bundle, right, clip), show_label=False, elem_id="compare-b")
    play.click(None, js=PLAY_BOTH)
    pause.click(None, js=PAUSE_BOTH)
    return pick_a, pick_b, video_a, video_b


def build(bundle: Path):
    """The Gradio app for a bundle. Call .launch() on the result."""
    import gradio as gr

    bundle = Path(bundle)
    manifest = load_manifest(bundle)
    clips = list(manifest["clips"])
    tabs = [t for t in TABS if any(video_path(bundle, t, c) for c in clips)]
    first = clips[0]

    with gr.Blocks(title="PitchView", fill_width=True) as app:
        with gr.Row(equal_height=True, elem_id="pv-head"):
            gr.Markdown(header(manifest), elem_id="pv-title")
            clip = gr.Dropdown(
                choices=[(clip_label(manifest, c), c) for c in clips],
                value=first,
                label="Clip",
                show_label=False,
                container=False,
                scale=0,
                min_width=220,
            )
        with gr.Tabs(selected="full" if "full" in tabs else None):
            widgets = [_tab(gr, bundle, manifest, tab, first) for tab in tabs]
            compare = _compare(gr, bundle, tabs, first) if len(tabs) > 1 else None

        def show(name: str, *picks: str) -> list:
            out = []
            for tab, *_ in widgets:
                out += [video_path(bundle, tab, name), score_card(manifest, name, tab), stats_card(manifest, name)]
            return out + [video_path(bundle, tab, name) for tab in picks]

        outputs = [w for _, *ws in widgets for w in ws]
        if compare:
            pick_a, pick_b, video_a, video_b = compare
            clip.change(show, [clip, pick_a, pick_b], outputs + [video_a, video_b])
            pick_a.change(lambda name, tab: video_path(bundle, tab, name), [clip, pick_a], video_a)
            pick_b.change(lambda name, tab: video_path(bundle, tab, name), [clip, pick_b], video_b)
        else:
            clip.change(show, clip, outputs)
        gr.Markdown(CREDITS, elem_id="pv-credits")
    return app


# Gradio 6 takes CSS at launch. The page is one screen: the video takes the height left under the
# header and tabs (PV_CHROME), the side panel the width left over. Gradio 6.30's semi-bold font file
# holds only 55 glyphs (an "A" but no "G", "S" or "T"), so bold text mixed two fonts; its full bold
# file is mapped to both weights here.
PV_CHROME = "200px"
CSS = f"""
@font-face {{ font-family: "Source Sans Pro"; font-weight: 600 700; font-style: normal;
  src: url("static/fonts/SourceSansPro/SourceSansPro-Bold.woff2") format("woff2"); }}
.gradio-container .main {{ padding-top: 12px; padding-bottom: 12px; }}
#pv-head {{ align-items: center; }}
#pv-title p {{ margin: 0; color: var(--body-text-color-subdued); }}
#pv-title p > strong:first-child {{ font-size: 1.4rem; color: var(--body-text-color); margin-right: 0.6rem; }}
.pv-row {{ flex-wrap: wrap; align-items: flex-start; }}
.pv-row > .pv-video {{ flex: 0 1 calc((100vh - {PV_CHROME}) * 16 / 9) !important; min-width: min(100%, 480px) !important; }}
.pv-row > .pv-side {{ flex: 1 1 260px !important; max-width: 520px; }}
.pv-score p {{ margin: 0; color: var(--body-text-color-subdued); }}
.pv-score h1 {{ font-size: 3.2rem; line-height: 1.1; margin: 2px 0 4px; }}
.pv-stats h4 {{ margin: 18px 0 2px; font-size: 0.8rem; font-weight: 400; letter-spacing: 0.04em;
  text-transform: uppercase; color: var(--body-text-color-subdued); }}
.pv-stats p {{ margin: 0; }}
.pv-stats p:last-child, .pv-note p, #pv-credits p {{ font-size: 0.8rem; color: var(--body-text-color-subdued); }}
.pv-stats p:last-child {{ margin-top: 18px; }}
.pv-controls {{ align-items: center; }}
.pv-compare video {{ max-height: calc(100vh - {PV_CHROME} - 60px); }}
"""


def serve(bundle: Path, **launch) -> None:
    """Build the app for a bundle and serve it with the viewer's styling and no Gradio footer."""
    build(bundle).launch(css=CSS, footer_links=[], **launch)
