"""Static guards for the Dashboard's contrast and keyboard operability.

There is no browser in the suite, so these pin the two things that regress
silently from an ordinary edit: a colour token that drops below WCAG AA, and a
new clickable <div> nobody added to app.js's INTERACTIVE_SELECTOR."""

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "claude_unlimited" / "static"
PAGE = (STATIC / "index.html").read_text(encoding="utf-8")
APP_JS = (STATIC / "app.js").read_text(encoding="utf-8")

THEMES = {"dark": r":root \{(.*?)\n  \}", "light": r"html\.light-theme, \.app\.light-theme \{(.*?)\n  \}"}


def _tokens(theme):
    block = re.search(THEMES[theme], PAGE, re.S).group(1)
    return dict(re.findall(r"--([\w-]+): ([^;]+);", block))


def _rgba(value):
    if value.startswith("#"):
        return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5)) + (1.0,)
    r, g, b, a = re.match(r"rgba\(([^)]+)\)", value).group(1).split(",")
    return int(r), int(g), int(b), float(a)


def _over(top, bottom):
    a = top[3]
    return tuple(t * a + b * (1 - a) for t, b in zip(top[:3], bottom[:3])) + (1.0,)


def _luminance(colour):
    channels = [c / 255 for c in colour[:3]]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("text", ["text", "text-dim", "text-faint"])
@pytest.mark.parametrize("surface", ["bg", "bg-rail", "bg-panel", "bg-panel-alt", "bg-field"])
def test_text_tokens_meet_aa_on_every_surface(theme, text, surface):
    tokens = _tokens(theme)
    assert _contrast(_rgba(tokens[text]), _rgba(tokens[surface])) >= 4.5


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("name", ["accent", "good", "warn", "bad", "codex"])
def test_status_colours_meet_aa_on_a_panel_and_on_their_own_tint(theme, name):
    tokens = _tokens(theme)
    panel = _rgba(tokens["bg-panel"])
    colour = _rgba(tokens[name])
    assert _contrast(colour, panel) >= 4.5
    assert _contrast(colour, _over(_rgba(tokens[f"{name}-soft"]), panel)) >= 4.5


def test_every_clickable_div_is_keyboard_operable():
    selector = re.search(r"const INTERACTIVE_SELECTOR = \[(.*?)\]\.join", APP_JS, re.S).group(1)
    covered = set(re.findall(r"\.([\w-]+)", re.sub(r"//.*", "", selector)))
    # Wired by setupSelectInput / wirePopupKeys instead.
    covered |= {"select-input", "rail-lang", "menu-item", "select-pop-item"}
    pointer = {m.group(1) for m in re.finditer(r"^  \.([\w-]+) \{[^}]*cursor: pointer", PAGE, re.M)}
    divs = {c for m in re.finditer(r'<(?:div|span)\b[^>]*class="([^"]+)"', PAGE + APP_JS) for c in m.group(1).split()}
    assert pointer & divs, "the CSS or markup shape changed and this test no longer sees anything"
    assert (pointer & divs) - covered == set()


def test_icon_only_dialog_controls_have_translated_names():
    controls = re.findall(r'<div class="(?:close-btn|stepper-btn)"[^>]*>', PAGE)
    assert controls
    assert [c for c in controls if "data-i18n-aria-label=" not in c] == []


def test_daemon_status_is_never_a_hard_coded_running():
    """Both indicators used to say "running" in the HTML and nothing ever
    changed them, so they stayed green with the daemon stopped."""
    assert 'id="railDot"' in PAGE and 'id="daemonStatusPill"' in PAGE
    assert "daemon running" not in PAGE
    check = re.search(r"async function checkConnection\(\) \{(.*?)\n\}\n", APP_JS, re.S).group(1)
    healthy, failed = check.split("} catch (e) {\n    _connectionOk = false;")
    assert "renderDaemonStatus()" in healthy and "renderDaemonStatus()" in failed


def test_phone_layout_comes_last_in_the_stylesheet():
    """Its rules have the same specificity as the ones they override, so a rule
    added after them would silently undo part of the phone layout."""
    css = PAGE[PAGE.index("<style>"):PAGE.index("</style>")]
    phone = css.rindex("@media (max-width: 760px)")
    assert re.search(r"\n  \}\n$", css[phone:]) and css[phone:].count("\n  }\n") == 1


def test_no_text_is_set_below_eleven_pixels():
    sizes = [float(n) for n in re.findall(r"(?:font-size: ?|--fs-[a-z]+: )([\d.]+)px", PAGE + APP_JS)]
    assert sizes
    assert min(sizes) >= 11


def test_profile_controls_say_which_account_they_act_on():
    rows = re.findall(r'<div class="(?:kebab-btn"|toggle [^\n]*? toggle-enabled")[^\n]*', APP_JS)
    assert len(rows) == 4   # a switch and a menu button, on the card and in the table
    assert all('aria-label="${esc(' in r and "p.name" in r for r in rows)


def test_every_switch_in_the_page_has_a_label_beside_it():
    """labelFromRow() names a switch from the title in its row; one placed
    outside such a row would be announced as just "switch"."""
    for m in re.finditer(r'<div class="toggle(?: off)?" id="(\w+)"', PAGE):
        before = PAGE[:m.start()]
        row = max(before.rfind('class="field-row'), before.rfind('class="toggle-row"'))
        assert re.search(r'class="(?:field-title|toggle-row-title)"', before[row:]), m.group(1)


def test_nothing_but_overlays_floats_over_the_page():
    """Fixed links used to sit on top of the usage figures."""
    fixed = set(re.findall(r"\n  \.([\w-]+) \{[^}]*position: fixed", PAGE[:PAGE.index("</style>")]))
    assert fixed <= {"ambient-glow", "cursor-glow", "modal-scrim", "toast-container", "js-tooltip", "select-pop"}
