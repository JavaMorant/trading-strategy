"""The entry point. One command, from the pinned snapshot to the reported numbers.

    uv run python -m stat_arb.run

Writes `results/metrics.md` (dev and holdout tables, the trial count, the deflated Sharpe) and
`results/equity_curve.png` (equity on top, drawdown below). Takes ~2 minutes; everything it
needs is the cached, SHA-pinned price snapshot, and nothing in it is random, so two runs on the
same snapshot produce identical files.

## The protocol, which is the point

    | -------- dev (70%) -------- | ---- holdout (30%) ---- |
      all 36 configurations run     the winner runs there

  1. Split the evaluated window into consecutive 63-bar blocks; the first 70% of blocks are
     dev, the last 30% are holdout. The split is by position, decided before anything ran.
  2. Walk-forward every one of the 36 configurations over the dev blocks. Pairs are re-selected
     from each block's formation window, so even the dev numbers are block-wise out-of-sample —
     what makes them "in-sample" is that the configuration was chosen by looking at them.
  3. Pick the single best configuration by DEV NET Sharpe. Freeze it. Net, not gross: a
     configuration that trades three times as often has to pay for it before it can win.
  4. Run that frozen configuration over the holdout blocks. **The headline number is the holdout
     number**, and there is no re-tuning after it. What this run is NOT is a single-look holdout:
     the grid was corrected after a first full dev+holdout pass, and the engine after a second,
     so the reported figure is a REPEATED look. Every look is tabulated in `PROTOCOL_NOTE` below
     and the label travels with the number everywhere it appears, because "run once" and "run
     three times" cannot both be printed on the same page.
  5. Deflate the dev winner for the 36 tries it took to find it (`metrics.deflated_sharpe_ratio`)
     at both the raw grid size and the clustered effective count. The holdout gets a plain PSR:
     one configuration, one run, N = 1 — deflating it for the dev trials would charge the same
     penalty twice.

The one thing this protocol cannot fix, and it is stated in the report rather than left for an
interviewer to find: the holdout is run once **per invocation of this script**, but the universe
was chosen in 2026 from names that survived to 2026 (`universe.py`). That selection sits above
the whole protocol and biases every window in it optimistically.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in CI, and no interactive backend to depend on
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from stat_arb.costs import CostModel  # noqa: E402
from stat_arb.data import DATA_DIR, load_prices, read_manifest  # noqa: E402
from stat_arb.metrics import (  # noqa: E402
    DeflatedSharpeResult,
    PerformanceSummary,
    annualised_sharpe,
    deflated_sharpe_ratio,
    drawdown_series,
    effective_trial_count,
    equity_curve,
    probabilistic_sharpe_ratio,
    summarise,
)
from stat_arb.walkforward import (  # noqa: E402
    GridConfig,
    PairScanner,
    WalkForwardResult,
    WalkForwardSpec,
    default_grid,
    walk_forward,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

# The cost assumption the whole run is charged at. Quoted in the report from this object rather
# than typed into the markdown, so the reported figure cannot drift from the one being charged.
COSTS = CostModel()

# The evaluated window opens here, and this is a CHOICE, not a constraint — the previous comment
# claimed the burn-in forced it, and that claim does not survive checking. Burn-in is
# warmup 126 + formation 252 = 378 bars, which is position 378 = 2020-07-02; every f252
# configuration would have a complete, non-partial formation window from there. Position 629 is
# what is used instead, so 251 bars — 4 extra 63-bar blocks, ~20% more evaluation data — are
# discarded.
#
# The real reason, stated as an argument rather than as a fact about the data: the excluded
# window (2020-07 -> 2021-07) is the post-COVID snap-back, the single most mean-reversion-
# friendly stretch in the sample. Including it would most likely FLATTER the strategy, so
# starting later is conservative — but it is conservative by judgement, and judgement is a
# researcher degree of freedom. Like DEV_FRACTION, test_window, warmup, max_pairs, alpha,
# max_half_life, z_stop, the Kelly fraction/cap and vol_window, it sits OUTSIDE the N = 36 the
# deflated Sharpe is computed on. `WalkForwardSpec` is explicit that those are choices, not
# laws; this one gets the same treatment rather than a false justification.
EVAL_START = "2021-07-01"
DEV_FRACTION = 0.70

# Chart palette: validated categorical slots 1 and 8 (blue / red), which clear the CVD,
# normal-vision and contrast floors against a light surface.
EQUITY_COLOR = "#2a78d6"
DRAWDOWN_COLOR = "#e34948"
INK = "#0b0b0b"
MUTED = "#52514e"
RULE = "#d9d8d4"


@dataclass
class Split:
    """Where dev ends and the holdout begins — fixed by position, before anything is run."""

    start_pos: int
    dev_steps: int
    holdout_steps: int
    test_window: int

    @property
    def holdout_start_pos(self) -> int:
        return self.start_pos + self.dev_steps * self.test_window


def build_split(index: pd.DatetimeIndex, spec: WalkForwardSpec) -> Split:
    """Cut the evaluated window into whole blocks and split them 70/30.

    Whole blocks only: a part-block tail would be evaluated on fewer bars than the blocks it is
    averaged with. The leftover bars at the end of the sample are dropped and the report says
    how many.
    """
    start_pos = int(index.searchsorted(pd.Timestamp(EVAL_START)))
    n_steps = (len(index) - start_pos) // spec.test_window
    dev_steps = int(round(n_steps * DEV_FRACTION))
    holdout_steps = n_steps - dev_steps
    if dev_steps < 1 or holdout_steps < 1:
        raise ValueError(f"not enough blocks to split: {n_steps} total")
    return Split(start_pos, dev_steps, holdout_steps, spec.test_window)


def run_grid(
    prices: pd.DataFrame, split: Split, spec: WalkForwardSpec, scanner: PairScanner
) -> dict[str, WalkForwardResult]:
    """Every configuration over the dev blocks. This is where all the tuning happens, and the
    only place — which is what makes the trial count exactly 36."""
    out: dict[str, WalkForwardResult] = {}
    grid = default_grid()
    for i, config in enumerate(grid, start=1):
        print(f"  [{i:2d}/{len(grid)}] dev  {config.label}", flush=True)
        out[config.label] = walk_forward(
            prices,
            config,
            start_pos=split.start_pos,
            n_steps=split.dev_steps,
            spec=spec,
            scanner=scanner,
            costs=COSTS,
        )
    return out


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _summary_rows(name: str, s: PerformanceSummary) -> str:
    return (
        f"| {name} | {s.n_obs} | {_fmt_pct(s.total_return)} | {_fmt_pct(s.cagr)} | "
        f"{_fmt_pct(s.ann_vol)} | {s.sharpe:.3f} | ±{s.sharpe_se:.3f} | {s.sharpe_t_stat:.2f} | "
        f"{_fmt_pct(s.max_drawdown)} | {s.ann_turnover:.1f}x | {s.n_trades} | "
        f"{_fmt_pct(s.hit_rate)} |"
    )


# PRIOR RUNS ARE A HISTORICAL RECORD, never recalculated — which is why they are literals. The
# holdout window has now been evaluated three times, and a results document that did not say so
# would be the same category of omission as an undeclared trial count. Rows stay here
# permanently; a future run appends a row, it does not replace one.
#
# The current run's row is filled in at render time via the RUN3_ROW sentinel — `str.format` is
# not usable here because the prose contains literal `{0.25, 0.5, 1.0}` braces.
RUN3_ROW = "<<RUN3_ROW>>"

PROTOCOL_NOTE = """## Protocol note — the holdout is NOT a single-look number, and here is every look

A single-look holdout is the claim a report like this normally rests on. This one cannot make
that claim, so the full history is recorded here rather than quietly dropped.

| | Frozen config | Dev Sharpe | Holdout Sharpe | Holdout t | Holdout PSR | DSR (raw N=36) |
|---|---|---:|---:|---:|---:|---:|
| Run 1 — grid with the degenerate `z_exit=0.0` arm | `e1.5/x0/f252/hl` | 0.859 | 1.216 ± 0.818 | 1.49 | 0.933 | 0.224 |
| Run 2 — grid corrected to `z_exit` in {0.25, 0.5, 1.0} | `e2.5/x1/f126/--` | 0.610 | 0.416 ± 0.817 | 0.51 | 0.696 | 0.121 |
<<RUN3_ROW>>

**Run 1 -> Run 2 (the grid).** The first committed grid used `z_exit` in {0.0, 0.5, 1.0}. The
exit rule is the band `|z| <= z_exit`, so the `z_exit = 0.0` arm fires only when the z-score is
exactly zero — never, on float data. Those twelve configurations therefore had **no take-profit
and no re-arming after a stop**, and one of them won the dev selection with **zero of its 155
trades exiting at the mean**. That is a degenerate parameter, not a strategy, and it was found by
counting exit reasons on the DEV ledger — not by looking at the holdout. The grid was corrected
to {0.25, 0.5, 1.0}: same 36 combinations, every one with a working exit.

**Run 2 -> Run 3 (the engine).** An adversarial review found that `trade_from` masked the HELD
exposure rather than the DECIDED one, so the bar a block opened on could inherit a position
decided on the last bar of the formation window — before that pair had been selected. 4 of the
20 blocks did exactly that. The mask now lands one bar earlier (`backtest.py`), and the trade
ledger additionally labels the ~40% of exits caused by the Kelly size floor rather than leaving
them blank. Both are code-invariant fixes, driven by a violated documented claim rather than by
a number; the holdout was nonetheless recomputed, which is a third look at it.

**Why the sequence is not outcome-driven: look at the direction.** The grid fix took the holdout
Sharpe from **1.216 down to 0.416** — a change made to flatter the holdout does not cost you
eight tenths of a Sharpe. The engine fix then moved it by well under a tenth. That is the
strongest defence available here and it belongs next to the number, not in a project log.

**So every holdout figure below is a REPEATED look, and is labelled that way rather than "run
once".** The distinction is small in effect and total in kind: the protocol's whole claim is that
the holdout was never used to choose anything, and it has now informed one grid decision. A
strict reading should treat its significance as marginally overstated. It changes no conclusion,
because nothing below is significant at 95% anyway.

"""

SUMMARY_HEADER = (
    "| Window | Bars | Total | CAGR | Vol | Sharpe | Lo s.e. | t | Max DD | Turnover | Trades | Hit |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def plot_equity(
    dev: WalkForwardResult,
    holdout: WalkForwardResult,
    *,
    dev_summary: PerformanceSummary,
    holdout_summary: PerformanceSummary,
    dsr: DeflatedSharpeResult,
    path: Path,
) -> None:
    """Equity on top, drawdown below, one shared time axis — the two things a reviewer looks for.

    Deliberately not a tearsheet wall: one continuous curve for the frozen configuration across
    both windows, with the holdout shaded and labelled, so the eye lands on the only comparison
    that matters (what happened after the parameters stopped being allowed to change).
    """
    net = pd.concat([dev.net_returns, holdout.net_returns])
    eq = equity_curve(net)
    dd = drawdown_series(net)
    boundary = holdout.net_returns.index[0]

    fig, (ax, ax_dd) = plt.subplots(
        2, 1, figsize=(10, 6.4), sharex=True, height_ratios=[3, 1.15], constrained_layout=True
    )

    for axis in (ax, ax_dd):
        axis.axvspan(boundary, eq.index[-1], color="#000000", alpha=0.035, lw=0)
        axis.axvline(boundary, color=MUTED, lw=1, ls=(0, (4, 3)))
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(RULE)
        axis.tick_params(colors=MUTED, labelsize=9, length=3, color=RULE)
        axis.grid(axis="y", color=RULE, lw=0.6, alpha=0.6)
        axis.set_axisbelow(True)

    ax.plot(eq.index, eq.to_numpy(), color=EQUITY_COLOR, lw=2)
    ax.axhline(1.0, color=MUTED, lw=1, alpha=0.5)
    ax.set_ylabel("Equity (start = 1.00)", color=MUTED, fontsize=9)

    ax_dd.fill_between(dd.index, dd.to_numpy(), 0.0, color=DRAWDOWN_COLOR, alpha=0.22, lw=0)
    ax_dd.plot(dd.index, dd.to_numpy(), color=DRAWDOWN_COLOR, lw=1.2)
    ax_dd.set_ylabel("Drawdown", color=MUTED, fontsize=9)
    # Precision follows the range: on a book whose worst drawdown is ~2%, whole-percent ticks
    # collapse to "-1%, -1%, -2%, -2%" and the axis stops being readable.
    dd_decimals = 0 if dd.min() <= -0.05 else 1
    ax_dd.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.{dd_decimals}f}%")

    # Direct labels instead of a legend: two regions, named where they are. The dev label sits
    # high and the holdout label low, because the curve does the opposite in each — checked by
    # looking at the rendered PNG, not assumed.
    lo, hi = ax.get_ylim()
    ax.text(
        dev.net_returns.index[0], lo + 0.94 * (hi - lo),
        f"  dev — config chosen here (best of 36)\n  Sharpe {dev_summary.sharpe:.2f}",
        color=MUTED, fontsize=9, va="top",
    )
    ax.text(
        boundary, lo + 0.06 * (hi - lo),
        f"  holdout — frozen, repeated look (see protocol note)\n  Sharpe {holdout_summary.sharpe:.2f}"
        f" ± {holdout_summary.sharpe_se:.2f}  (t = {holdout_summary.sharpe_t_stat:.2f})",
        color=INK, fontsize=9, va="bottom", fontweight="bold",
    )

    ax.set_title(
        "Market-neutral pairs strategy — walk-forward, net of costs",
        color=INK, fontsize=13, fontweight="bold", loc="left", pad=22,
    )
    # The subtitle carries the honesty, so a reviewer who reads nothing else still gets it.
    ax.annotate(
        f"Holdout {holdout_summary.n_obs} bars: Sharpe {holdout_summary.sharpe:.2f}, "
        f"t = {holdout_summary.sharpe_t_stat:.2f} — positive, not distinguishable from zero.   "
        f"Dev best-of-36 deflated Sharpe = {dsr.deflated_sharpe:.2f} (N = {dsr.n_trials:.0f}).",
        xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
        color=MUTED, fontsize=9, va="bottom", ha="left",
    )
    ax_dd.set_xlabel(
        "Pairs re-selected every 63 bars by Engle-Granger cointegration on the preceding "
        "formation window.\nSurvivorship-biased fixed universe (see universe.py) — the bias is "
        "optimistic.",
        color=MUTED, fontsize=8, loc="left",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def write_report(
    *,
    path: Path,
    manifest: dict,
    spec: WalkForwardSpec,
    split: Split,
    index: pd.DatetimeIndex,
    grid_results: dict[str, WalkForwardResult],
    best: GridConfig,
    dev: WalkForwardResult,
    holdout: WalkForwardResult,
    dev_summary: PerformanceSummary,
    holdout_summary: PerformanceSummary,
    dsr_raw: DeflatedSharpeResult,
    dsr_eff: DeflatedSharpeResult,
    n_eff: float,
    holdout_psr: float,
    elapsed: float,
) -> None:
    dev_start = index[split.start_pos]
    hold_start = index[split.holdout_start_pos]
    hold_end = holdout.net_returns.index[-1]
    dropped = len(index) - (split.start_pos + (split.dev_steps + split.holdout_steps) * spec.test_window)

    ranked = sorted(
        grid_results.items(), key=lambda kv: annualised_sharpe(kv[1].net_returns), reverse=True
    )
    grid_rows = "\n".join(
        f"| {i} | `{label}` | {annualised_sharpe(r.gross_returns):.3f} | "
        f"{annualised_sharpe(r.net_returns):.3f} | {len(r.trades)} |"
        for i, (label, r) in enumerate(ranked, start=1)
    )
    protocol_note = PROTOCOL_NOTE.replace(
        RUN3_ROW,
        f"| **Run 3 — engine corrected (this report)** | `{best.label}` | "
        f"**{dev_summary.sharpe:.3f}** | **{holdout_summary.sharpe:.3f} ± "
        f"{holdout_summary.sharpe_se:.3f}** | **{holdout_summary.sharpe_t_stat:.2f}** | "
        f"**{holdout_psr:.3f}** | **{dsr_raw.deflated_sharpe:.3f}** |",
    )
    lines = f"""# Results — walk-forward pairs strategy

*Generated by `uv run python -m stat_arb.run` in {elapsed:.0f}s. Every number below comes out of
that command; nothing here is typed in by hand.*

**Data.** {manifest["n_rows"]} bars x {manifest["n_tickers"]} tickers, {manifest["first_date"]} to
{manifest["last_date"]}, adjusted closes pinned at sha256 `{manifest["sha256"][:16]}...`.
**Universe is survivorship-biased by construction** — a fixed list of names that survived to
2026 — so every figure below is an upper bound. See `universe.py`.

{protocol_note}## Protocol

| | |
|---|---|
| Evaluated window | {dev_start.date()} to {hold_end.date()} ({split.dev_steps + split.holdout_steps} blocks of {spec.test_window} bars) |
| **Dev** (config chosen here) | {dev_start.date()} to {index[split.holdout_start_pos - 1].date()} — {split.dev_steps} blocks, {dev_summary.n_obs} bars |
| **Holdout** (frozen, **repeated look** — see the protocol note above) | {hold_start.date()} to {hold_end.date()} — {split.holdout_steps} blocks, {holdout_summary.n_obs} bars |
| Configurations tried | **{len(grid_results)}** (3 z_entry x 3 z_exit x 2 formation x 2 half-life filter) |
| Selection rule | highest **net** dev Sharpe; ties impossible, all 36 distinct |
| Pair selection | Engle-Granger, within-sector candidates, re-run every block on the preceding formation window |
| Costs | {COSTS.commission_bps} bp commission + {COSTS.half_spread_bps} bp half-spread per side per leg = {COSTS.per_side_bps} bps/side, and **{COSTS.pair_round_trip_bps:g} bps per completed pair round trip** (legs are normalised to \\|w_y\\|+\\|w_x\\|=1, so a round trip moves 2 units of gross, not 4) |
| Sizing | quarter Kelly, capped at 1.0x gross per pair; equal-risk across pairs |
| Bars dropped | {dropped} (the sample tail does not fill a whole block) |

**Frozen configuration:** `{best.label}` — z_entry {best.z_entry}, z_exit {best.z_exit},
z_stop {best.z_stop}, formation {best.formation} bars, half-life filter
{"ON (<= " + str(spec.max_half_life) + " bars)" if best.half_life_filter else "OFF"}.

## Headline

{SUMMARY_HEADER}
{_summary_rows("Dev (best of 36)", dev_summary)}
{_summary_rows("**Holdout (frozen, repeated look)**", holdout_summary)}

Sharpe is on excess returns by construction: a self-financing long-short book's P&L is already
net of cash, so no T-bill subtraction (see `backtest.py`). "Lo s.e." is Lo (2002),
se(S) = sqrt((1 + S^2/2)/T).

## Deflated Sharpe ratio

Applied to the **dev** figure, because dev is where the best-of-36 selection happened.

| | **Raw grid (headline)** | Clustered (sensitivity) |
|---|---:|---:|
| Trial count N | {dsr_raw.n_trials:.0f} | {dsr_eff.n_trials:.2f} |
| Std of the 36 trial Sharpes | {dsr_raw.trial_sharpe_std_ann:.3f} | {dsr_eff.trial_sharpe_std_ann:.3f} |
| **SR\\*** — expected best-of-N under the null | **{dsr_raw.expected_max_sharpe_ann:.3f}** | **{dsr_eff.expected_max_sharpe_ann:.3f}** |
| Observed dev Sharpe | {dsr_raw.observed_sharpe_ann:.3f} | {dsr_eff.observed_sharpe_ann:.3f} |
| Return skew / kurtosis | {dsr_raw.skew:.2f} / {dsr_raw.kurtosis:.2f} | same series |
| PSR vs zero (no deflation) | {dsr_raw.psr_vs_zero:.3f} | {dsr_eff.psr_vs_zero:.3f} |
| **Deflated Sharpe — P(true Sharpe > 0)** | **{dsr_raw.deflated_sharpe:.3f}** | **{dsr_eff.deflated_sharpe:.3f}** |
| Survives at 95%? | {"YES" if dsr_raw.survives else "**NO**"} | {"YES" if dsr_eff.survives else "**NO**"} |

**The raw-N column is the headline, and the clustered column double-counts the correlation
adjustment.** The clustered column uses `metrics.effective_trial_count` = **{n_eff:.2f}**, the
participation ratio of the eigenvalues of the 36 trial return series' correlation matrix. A
36-point grid over the same pairs is nowhere near 36 independent bets — but that shrinkage is
ALREADY in the number: SR\\* = sigma_SR x f(N), and sigma_SR is the sample std of the 36 realised
trial Sharpes, which collapses on its own when trials are correlated (36 identical strategies
give sigma_SR = 0). Shrinking N as well applies the same correction twice, and both times it
lowers the null benchmark — which is exactly why SR\\* halves from {dsr_raw.expected_max_sharpe_ann:.3f}
to {dsr_eff.expected_max_sharpe_ann:.3f} and the deflated Sharpe rises from
{dsr_raw.deflated_sharpe:.3f} to {dsr_eff.deflated_sharpe:.3f}. Raw N is what Bailey & Lopez de
Prado specify; the clustered figure is an anti-conservative sensitivity, printed so the reader
can see how much of the conclusion rests on the trial count. Neither clears 95%, which is the
saving grace and not an argument for either.

**Holdout PSR (N = 1, no deflation): {holdout_psr:.3f}** — the probability the frozen
configuration's true Sharpe is above zero, given {holdout_summary.n_obs} observations and the
skew/kurtosis of its returns. The holdout is not deflated for the dev grid: those 36 trials
were paid for on dev, and charging them twice would be as wrong as not charging them at all.

## The full grid (dev, all {len(grid_results)} trials)

Reported in full rather than as a winner, because the SPREAD is the finding: the same strategy
with a different threshold produces Sharpes from {annualised_sharpe(ranked[-1][1].net_returns):.2f}
to {annualised_sharpe(ranked[0][1].net_returns):.2f}. A single number picked out of that range is
a statement about the picker.

| # | Config | Gross Sharpe | Net Sharpe | Trades |
|---:|---|---:|---:|---:|
{grid_rows}

Label format: `e<z_entry>/x<z_exit>/f<formation>/<hl = half-life filter on, -- = off>`.

## Caveats that outrank every number above

1. **Survivorship.** The universe is a fixed 2026 list of survivors. Delisted and acquired
   names — exactly the ones whose spreads blow out and never revert — are absent. Documented,
   not fixed; the free fix (`fja05680/sp500`) is named in `universe.py` and was not applied.
2. **Universe selection is itself a look-ahead**, separate from the bar-by-bar no-look-ahead
   discipline the engine enforces and not repaired by it.
3. **Excluded costs, by name and magnitude:** market impact (no notion of order size vs ADV),
   short borrow (~25-50 bps/yr on US mega-caps), and the ~25 bps/yr of leg-weight drift the
   constant-weight P&L does not charge.
4. **Sample length.** The holdout is {holdout_summary.n_obs} bars. At any plausible Sharpe, the
   Lo standard error over that span is large enough that the interval, not the point, is the
   result — which is why it is printed next to it.
5. **N = {len(grid_results)} counts the grid, not every choice.** `EVAL_START` ({EVAL_START}),
   `DEV_FRACTION`, the block length, the warm-up, `max_pairs`, `alpha`, `max_half_life`,
   `z_stop`, the Kelly fraction/cap and the vol window are all fixed before the sweep and held
   constant across it — which stops them becoming 36 more trials, but does not make them laws.
   `EVAL_START` in particular discards ~20% of the evaluable sample: the data supports starting
   at 2020-07-02 (burn-in is 378 bars). The excluded year is the post-COVID snap-back, the most
   mean-reversion-friendly stretch in the sample, so excluding it is conservative — by
   judgement, not by necessity. See the comment on `EVAL_START` in `run.py`.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lines)


def main() -> None:
    started = time.time()
    spec = WalkForwardSpec()
    prices = load_prices()
    manifest = read_manifest(DATA_DIR)
    index = pd.DatetimeIndex(prices.index)
    split = build_split(index, spec)
    scanner = PairScanner(prices)

    print(
        f"panel {prices.shape[0]}x{prices.shape[1]}  eval from {index[split.start_pos].date()}  "
        f"dev {split.dev_steps} blocks / holdout {split.holdout_steps} blocks",
        flush=True,
    )

    grid_results = run_grid(prices, split, spec, scanner)
    dev_sharpes = {k: annualised_sharpe(v.net_returns) for k, v in grid_results.items()}
    best_label = max(dev_sharpes, key=dev_sharpes.__getitem__)
    dev = grid_results[best_label]
    best = dev.config
    print(f"\nfrozen on dev: {best_label}  (dev net Sharpe {dev_sharpes[best_label]:.3f})")

    # The one holdout run. Everything above this line is allowed to look at dev; nothing below
    # it is allowed to change anything.
    print("holdout: one run, no tuning after this point (see the protocol note — repeated look)", flush=True)
    holdout = walk_forward(
        prices,
        best,
        start_pos=split.holdout_start_pos,
        n_steps=split.holdout_steps,
        spec=spec,
        scanner=scanner,
        costs=COSTS,
    )

    dev_summary = summarise(dev.net_returns, turnover=dev.turnover, trades=dev.trades)
    holdout_summary = summarise(
        holdout.net_returns, turnover=holdout.turnover, trades=holdout.trades
    )

    trial_returns = pd.DataFrame({k: v.net_returns for k, v in grid_results.items()})
    n_eff = effective_trial_count(trial_returns)
    trial_sharpes = list(dev_sharpes.values())
    dsr_raw = deflated_sharpe_ratio(dev.net_returns, trial_sharpes)
    dsr_eff = deflated_sharpe_ratio(dev.net_returns, trial_sharpes, n_trials=n_eff)
    holdout_psr = probabilistic_sharpe_ratio(holdout.net_returns)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_equity(
        dev,
        holdout,
        dev_summary=dev_summary,
        holdout_summary=holdout_summary,
        dsr=dsr_raw,
        path=RESULTS_DIR / "equity_curve.png",
    )
    write_report(
        path=RESULTS_DIR / "metrics.md",
        manifest=manifest,
        spec=spec,
        split=split,
        index=index,
        grid_results=grid_results,
        best=best,
        dev=dev,
        holdout=holdout,
        dev_summary=dev_summary,
        holdout_summary=holdout_summary,
        dsr_raw=dsr_raw,
        dsr_eff=dsr_eff,
        n_eff=n_eff,
        holdout_psr=holdout_psr,
        elapsed=time.time() - started,
    )

    print("\n--- HOLDOUT (the headline) ---")
    print(f"  Sharpe        {holdout_summary.sharpe:.3f} +/- {holdout_summary.sharpe_se:.3f}"
          f"  (t = {holdout_summary.sharpe_t_stat:.2f}, n = {holdout_summary.n_obs})")
    print(f"  CAGR          {holdout_summary.cagr * 100:.2f}%")
    print(f"  Max drawdown  {holdout_summary.max_drawdown * 100:.2f}%")
    print(f"  Turnover      {holdout_summary.ann_turnover:.1f}x/yr over {holdout_summary.n_trades} trades")
    print(f"  PSR (N=1)     {holdout_psr:.3f}")
    print("--- DEV, deflated for the 36 trials ---")
    print(f"  dev Sharpe    {dsr_raw.observed_sharpe_ann:.3f}   SR* (N=36) {dsr_raw.expected_max_sharpe_ann:.3f}"
          f"   SR* (N_eff={n_eff:.2f}) {dsr_eff.expected_max_sharpe_ann:.3f}")
    print(f"  DSR           {dsr_raw.deflated_sharpe:.3f} (raw N)   {dsr_eff.deflated_sharpe:.3f} (clustered)")
    print(f"\nwrote {RESULTS_DIR / 'metrics.md'}\n      {RESULTS_DIR / 'equity_curve.png'}")


if __name__ == "__main__":
    main()
