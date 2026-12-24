"""Tables for notebooks: what a Fit and a Result show when displayed."""

import html
import math

import numpy as np

from .model import PARAMETERS
from .priors import Normal

__all__ = ["format_value", "light_curve_table", "fit_html", "result_html"]

_STYLE = ("border-collapse:collapse;margin:0.3em 0 0.9em 0;"
          "font-variant-numeric:tabular-nums;")
_CELL = "padding:0.15em 0.9em 0.15em 0;text-align:left;vertical-align:top;"
_HEAD = _CELL + "border-bottom:1px solid currentColor;font-weight:600;"
_QUIET = "opacity:0.65;"
_NOTE = "margin:0.2em 0 0.6em 0;"


def _decimals(error):
    """Decimal places that show ``error`` to two significant figures."""
    if not error > 0.0 or not math.isfinite(error):
        return 4
    return max(0, 1 - int(math.floor(math.log10(error))))


def format_value(value, plus, minus, html_output=False):
    """``value`` with its uncertainties, rounded to suit them.

    Symmetric uncertainties (within 10%) are written ± once. Very small or
    very large numbers share a power of ten.
    """
    if not math.isfinite(value):
        return "—" if html_output else "nan"
    error = min(plus, minus) if min(plus, minus) > 0 else max(plus, minus)
    size = max(abs(value), error)
    power = 0
    if size > 0 and (size < 1e-3 or size >= 1e7):
        power = int(math.floor(math.log10(size)))
        value, plus, minus, error = (x / 10**power for x in (value, plus, minus, error))
    places = _decimals(error)
    num = lambda x: f"{x:.{places}f}"
    if error == 0.0:
        text = num(value)
    elif abs(plus - minus) <= 0.1 * max(plus, minus):
        text = f"{num(value)} ± {num(0.5 * (plus + minus))}"
    elif html_output:
        text = (f"{num(value)}<span style='display:inline-block;"
                f"vertical-align:middle;font-size:0.75em;line-height:1.05;"
                f"margin-left:0.15em'>+{num(plus)}<br>−{num(minus)}</span>")
    else:
        text = f"{num(value)} +{num(plus)} / −{num(minus)}"
    if power:
        if html_output:
            return f"({text}) × 10<sup>{power}</sup>"
        return f"({text}) × 1e{power}"
    return text


def _table(header, rows, quiet_columns=()):
    out = [f"<table style='{_STYLE}'><thead><tr>"]
    out += [f"<th style='{_HEAD}'>{h}</th>" for h in header]
    out.append("</tr></thead><tbody>")
    for row in rows:
        out.append("<tr>")
        for i, cell in enumerate(row):
            style = _CELL + (_QUIET if i in quiet_columns else "")
            out.append(f"<td style='{style}'>{cell}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _title(text):
    return f"<div style='font-weight:600;margin-top:0.4em'>{text}</div>"


def _esc(value):
    return html.escape(str(value))


def light_curve_table(light_curves, coverage=None):
    rows = []
    for lc in light_curves:
        span = 24.0 * (lc.time.max() - lc.time.min())
        row = [f"<code>{_esc(lc.name)}</code>", _esc(lc.band or "—"),
               str(lc.size), f"{lc.time.min():.4f}", f"{span:.1f} h",
               ", ".join(_esc(t) for t in lc.terms)]
        if coverage is not None:
            transit, eclipse = coverage[lc.name]
            row.insert(5, " and ".join(w for w, c in (("transit", transit),
                                                      ("eclipse", eclipse)) if c))
        rows.append(row)
    header = ["Light curve", "Band", "Points", "Starts", "Lasts", "Baseline"]
    if coverage is not None:
        header.insert(5, "Covers")
    return _ascii(_table(header, rows))


def _prior_text(entry):
    if entry.free:
        text = f"<code>{_esc(repr(entry.prior))}</code>"
    else:
        text = f"fixed at <code>{_esc(repr(entry.prior))}</code>"
    if entry.default:
        text += f" <span style='{_QUIET}'>(default)</span>"
    return text


def _meaning(kind):
    meaning, unit = PARAMETERS[kind][:2]
    return meaning + (f" ({unit})" if unit and unit != "flux" else
                      " (flux units)" if unit == "flux" else "")


def _ascii(text):
    """Non-ASCII characters as HTML entities, so the page reads correctly
    whatever character set the notebook or browser assumes."""
    return text.encode("ascii", "xmlcharrefreplace").decode("ascii")


def fit_html(fit):
    n_free = len(fit.free)
    parts = [f"<div><div style='font-size:1.1em;font-weight:600'>syzypy fit: "
             f"{len(fit.light_curves)} light curve"
             f"{'s' if len(fit.light_curves) != 1 else ''}, {n_free} free "
             f"parameter{'s' if n_free != 1 else ''}</div>",
             light_curve_table(fit.light_curves, fit._coverage)]
    rows = []
    for key, entry in fit.entries.items():
        everyone = len(entry.used_by) == len(fit.light_curves)
        users = "all" if everyone and len(fit.light_curves) > 1 else ", ".join(
            entry.used_by)
        rows.append([f"<code>{_esc(key)}</code>", _prior_text(entry),
                     _esc(_meaning(entry.kind)), _esc(users)])
    parts += [_title("Parameters"),
              _table(["Parameter", "Prior", "Meaning", "Applies to"], rows,
                     quiet_columns=(2,))]
    rows = []
    for part in fit._parts:
        for term, mean, sd in zip(part.lc.terms, part.weight_mean, part.weight_sd):
            default = (f" <span style='{_QUIET}'>(default)</span>"
                       if term in part.default_weights else "")
            rows.append([f"<code>{_esc(part.lc.name)}:{_esc(term)}</code>",
                         f"<code>{_esc(repr(Normal(mean, sd)))}</code>{default}"])
    opened = " open" if len(rows) <= 6 else ""
    parts.append(f"<details{opened}><summary style='cursor:pointer;font-weight:600'>"
                 f"Baseline weights, integrated over ({len(rows)} terms)</summary>"
                 + _table(["Term", "Prior"], rows) + "</details>")
    notes = []
    if "r_star" not in fit.entries and any(e for _, e in fit._coverage.values()):
        notes.append("The light-travel delay across the orbit is left out; give "
                     "<code>r_star</code> to include it.")
    if any(term != "constant" for part in fit._parts
           for term in part.default_weights):
        notes.append("Default weight priors allow changes of about 1% of the "
                     "flux per standard deviation of a regressor, or across half "
                     "the light curve for time. Their widths affect ln Z.")
    parts += [f"<div style='{_NOTE}{_QUIET}'>{n}</div>" for n in notes]
    parts.append("</div>")
    return _ascii("".join(parts))


def result_html(result):
    fit = result.fit
    rows_by_group = {"fitted": [], "derived": [], "baseline": []}
    for row in result.table():
        value = format_value(row["median"], row["plus"], row["minus"], True)
        key = row["key"]
        if row["group"] == "fitted":
            extra = _prior_text(fit.entries[key])
        else:
            extra = _esc(_display_meaning(row["kind"]))
        rows_by_group[row["group"]].append(
            [f"<code>{_esc(key)}</code>", value, _esc(row["unit"]), extra])

    parts = [f"<div><div style='font-size:1.1em;font-weight:600'>syzypy result</div>"
             f"<div style='{_NOTE}'>ln Z = {result.log_evidence:.2f} ± "
             f"{result.log_evidence_err:.2f} <span style='{_QUIET}'>· "
             f"{result.n_calls:,} likelihood calls in {result.elapsed:.1f} s · "
             f"{len(next(iter(result.samples.values()))):,} samples</span></div>"]
    parts += [_title("Fitted"),
              _table(["Parameter", "Value", "Unit", "Prior"],
                     rows_by_group["fitted"], quiet_columns=(3,))]
    if rows_by_group["derived"]:
        parts += [_title("Derived"),
                  _table(["Quantity", "Value", "Unit", "Meaning"],
                         rows_by_group["derived"], quiet_columns=(3,))]
    fixed = [f"<code>{_esc(k)}</code> = {_esc(repr(e.prior))}"
             for k, e in fit.entries.items() if not e.free]
    if fixed:
        parts.append(f"<div style='{_NOTE}'><span style='font-weight:600'>Fixed:"
                     f"</span> {', '.join(fixed)}</div>")

    rows = []
    for name, c in result.curves.items():
        when = (f"{c.eclipse_time:.5f}" if c.eclipse_time is not None else "—")
        rows.append([f"<code>{_esc(name)}</code>", str(c.light_curve.size),
                     f"{c.chi2:.1f}", f"{c.rms_ppm:.0f}", f"{c.beta:.2f}", when])
    parts += [_title("Best fit, per light curve"),
              _table(["Light curve", "Points", "χ²", "rms (ppm)", "β",
                      "Mid-eclipse (BJD_TDB)"], rows)]
    parts.append(f"<details><summary style='cursor:pointer;font-weight:600'>"
                 f"Baseline weights</summary>"
                 + _table(["Term", "Value", "Unit", "Meaning"],
                          rows_by_group["baseline"], quiet_columns=(3,))
                 + "</details>")
    notes = []
    for name, c in result.curves.items():
        if name in result.beta_applied:
            notes.append(f"The error bars of <code>{_esc(name)}</code> were "
                         f"multiplied by β = {result.beta_applied[name]:.2f} "
                         "before this fit, to allow for correlated noise.")
        elif c.beta > 1.25:
            notes.append(f"The residuals of <code>{_esc(name)}</code> scatter "
                         f"{c.beta:.2f} times more on 5–30 minute scales than "
                         "white noise would: the noise is correlated, and the "
                         "uncertainties above are probably too small. "
                         "<code>result.plot_noise()</code> shows it.")
    notes.append("β compares binned residuals with white noise (Winn et al. "
                 "2008); about 1 means no correlated noise. ln Z compares models "
                 "of the same data.")
    parts += [f"<div style='{_NOTE}{_QUIET if i == len(notes) - 1 else ''}'>{n}</div>"
              for i, n in enumerate(notes)]
    parts.append("</div>")
    return _ascii("".join(parts))


def _display_meaning(kind):
    from .results import DISPLAY
    return DISPLAY.get(kind, (None, None, ""))[2] or ""
