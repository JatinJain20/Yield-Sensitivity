"""
╔══════════════════════════════════════════════════════════════════════╗
║         FX SWAP DV01 CALCULATOR  —  Finastra Summit Approach        ║
╠══════════════════════════════════════════════════════════════════════╣
║  Computes:                                                           ║
║    • MTM NPV of the FX Swap in domestic currency                     ║
║    • DV01 Up   = NPV(dom_curve + 1bp) − NPV(base)                   ║
║    • DV01 Down = NPV(dom_curve − 1bp) − NPV(base)                   ║
║                                                                      ║
║  Summit treats the FX swap as a single instrument and reports DV01   ║
║  as sensitivity to a 1bp parallel shift in the domestic zero curve.  ║
║  Foreign curve DV01 and net swap-points DV01 are also computed for   ║
║  cross-checking and reconciliation purposes.                         ║
╚══════════════════════════════════════════════════════════════════════╝

INPUTS YOU PROVIDE:
  ─ Zero rate curves (1D–30Y) for both currency legs as of valuation date
  ─ Notional in both currencies
  ─ Currency pair identifiers
  ─ Start date (near leg settlement date)
  ─ Valuation date
  ─ Maturity date (far leg settlement date)
  ─ Day count convention (per leg)
  ─ Compounding convention
  ─ Spot rate at inception (near leg rate)
  ─ Contracted forward rate (far leg rate)
  ─ Current spot rate (as of valuation date)
  ─ Direction (buy / sell foreign currency on far leg)

PRICING FORMULA:
  NPV (in DOM ccy) = Notional_FOR × S_current × df_for(T)
                   − Notional_DOM × df_dom(T)

  Which is equivalent to:
  NPV = (F_market − F_contracted) × Notional_FOR × df_dom(T)

  Where F_market = S_current × df_for(T) / df_dom(T)  [Covered Interest Parity]
"""

import math
from datetime import date
from typing import Dict, Tuple


# ══════════════════════════════════════════════════════════════════════
# SECTION 1  —  TENOR MAPPING
# ══════════════════════════════════════════════════════════════════════

# Approximate days per standard tenor label.
# These are used solely for interpolation on the zero curve.
# Actual cashflow dates are computed from calendar dates you provide.
_TENOR_DAYS: Dict[str, int] = {
    "1D":  1,   "1W":  7,   "2W":  14,  "3W":  21,
    "1M":  30,  "2M":  61,  "3M":  91,  "4M":  122, "5M":  152,
    "6M":  182, "7M":  213, "8M":  243, "9M":  274, "10M": 304,
    "11M": 335, "1Y":  365, "18M": 548, "2Y":  730,
    "3Y":  1095,"4Y":  1461,"5Y":  1826,"6Y":  2191,"7Y":  2556,
    "8Y":  2922,"9Y":  3287,"10Y": 3652,"12Y": 4383,"15Y": 5479,
    "20Y": 7305,"25Y": 9131,"30Y": 10958,
}

def _tenor_to_days(tenor: str) -> int:
    key = tenor.upper().strip()
    if key not in _TENOR_DAYS:
        raise ValueError(
            f"Unknown tenor '{tenor}'. Add it to _TENOR_DAYS or use a key from: "
            + ", ".join(_TENOR_DAYS.keys())
        )
    return _TENOR_DAYS[key]


# ══════════════════════════════════════════════════════════════════════
# SECTION 2  —  DAY COUNT & COMPOUNDING
# ══════════════════════════════════════════════════════════════════════

def day_count_fraction(d1: date, d2: date, convention: str) -> float:
    """
    Compute the day count fraction between two dates.

    Supported conventions:
      ACT/365  (or ACT365, ACTUAL/365)  — most common for INR/EM
      ACT/360  (or ACT360, ACTUAL/360)  — common for USD money market
      30/360   (or 30360)               — common for bond markets
    """
    if d2 < d1:
        raise ValueError(f"End date {d2} is before start date {d1}.")

    c = convention.upper().replace(" ", "").replace("_", "/").replace("ACTUAL", "ACT")

    if c in ("ACT/365", "ACT365"):
        return (d2 - d1).days / 365.0

    elif c in ("ACT/360", "ACT360"):
        return (d2 - d1).days / 360.0

    elif c in ("30/360", "30360"):
        y1, m1, d1_ = d1.year, d1.month, min(d1.day, 30)
        y2, m2, d2_ = d2.year, d2.month, d2.day
        if d1.day >= 30:
            d2_ = min(d2.day, 30)
        return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2_ - d1_)) / 360.0

    else:
        raise ValueError(
            f"Unknown day count convention '{convention}'. "
            "Use one of: ACT/365, ACT/360, 30/360."
        )


def _zero_rate_to_df(rate: float, dcf: float, compounding: str) -> float:
    """
    Convert a zero rate to a discount factor.

    Compounding options:
      continuous  — e^(−r × t)           [default, most common in quant systems]
      simple      — 1 / (1 + r × t)      [money market convention]
      annual      — 1 / (1 + r)^t
      semi-annual — 1 / (1 + r/2)^(2t)
    """
    c = compounding.lower().replace("-", "").replace(" ", "")

    if c == "continuous":
        return math.exp(-rate * dcf)
    elif c == "simple":
        return 1.0 / (1.0 + rate * dcf)
    elif c == "annual":
        return 1.0 / (1.0 + rate) ** dcf
    elif c == "semiannual":
        return 1.0 / (1.0 + rate / 2.0) ** (2.0 * dcf)
    else:
        raise ValueError(
            f"Unknown compounding '{compounding}'. "
            "Use one of: continuous, simple, annual, semi-annual."
        )


# ══════════════════════════════════════════════════════════════════════
# SECTION 3  —  ZERO CURVE INTERPOLATION & DISCOUNT FACTORS
# ══════════════════════════════════════════════════════════════════════

def _interpolate_zero_rate(
    valuation_date: date,
    target_date: date,
    zero_curve: Dict[str, float],
) -> float:
    """
    Linearly interpolate zero rate for target_date from the zero curve.
    Flat extrapolation beyond curve endpoints.

    Args:
        valuation_date : Today / curve anchor date.
        target_date    : Date for which to find the zero rate.
        zero_curve     : Dict of {tenor_label: rate}, e.g. {"3M": 0.065, "1Y": 0.070}.
                         Rates should be in decimal, not percent (e.g. 6.5% → 0.065).
    """
    target_days = (target_date - valuation_date).days

    # Build sorted list of (days_from_today, rate)
    pts = sorted((_tenor_to_days(t), r) for t, r in zero_curve.items())

    # Flat extrapolation at the short end
    if target_days <= pts[0][0]:
        return pts[0][1]

    # Flat extrapolation at the long end
    if target_days >= pts[-1][0]:
        return pts[-1][1]

    # Linear interpolation between adjacent pillars
    for i in range(len(pts) - 1):
        t0, r0 = pts[i]
        t1, r1 = pts[i + 1]
        if t0 <= target_days <= t1:
            weight = (target_days - t0) / (t1 - t0)
            return r0 + weight * (r1 - r0)

    return pts[-1][1]  # fallback (should not reach here)


def get_discount_factor(
    valuation_date: date,
    target_date: date,
    zero_curve: Dict[str, float],
    day_count: str,
    compounding: str,
) -> float:
    """
    Compute discount factor from valuation_date to target_date.
    Returns 1.0 if target_date <= valuation_date (already settled).
    """
    if target_date <= valuation_date:
        return 1.0

    rate = _interpolate_zero_rate(valuation_date, target_date, zero_curve)
    dcf  = day_count_fraction(valuation_date, target_date, day_count)
    return _zero_rate_to_df(rate, dcf, compounding)


# ══════════════════════════════════════════════════════════════════════
# SECTION 4  —  FX SWAP NPV ENGINE
# ══════════════════════════════════════════════════════════════════════

def compute_npv(
    # ── Date parameters ───────────────────────────────────────────────
    valuation_date     : date,
    start_date         : date,   # Near leg settlement (spot date at inception)
    maturity_date      : date,   # Far leg settlement date
    # ── Notionals ─────────────────────────────────────────────────────
    notional_for       : float,  # Foreign currency notional (e.g. USD 1,000,000)
    notional_dom       : float,  # Domestic currency notional (= Notional_FOR × forward)
    # ── Rates ─────────────────────────────────────────────────────────
    spot_inception     : float,  # Spot rate at trade inception   (DOM per FOR)
    contracted_forward : float,  # Contracted forward rate         (DOM per FOR)
    current_spot       : float,  # Current market spot rate        (DOM per FOR)
    # ── Curves ────────────────────────────────────────────────────────
    dom_curve          : Dict[str, float],
    for_curve          : Dict[str, float],
    # ── Conventions ───────────────────────────────────────────────────
    dom_day_count      : str,
    for_day_count      : str,
    compounding        : str,
    # ── Direction ─────────────────────────────────────────────────────
    direction          : str,    # 'buy_for'  = receive FOR / pay DOM on far leg
                                 # 'sell_for' = pay FOR   / receive DOM on far leg
) -> Tuple[float, float]:
    """
    Compute FX Swap NPV in domestic currency (DOM).

    Quoting convention: DOM/FOR (e.g. INR per USD → DOM = INR, FOR = USD)

    ── FAR LEG ──────────────────────────────────────────────────────────
    For 'buy_for' (long foreign on far leg):
      Receive: Notional_FOR at maturity → PV(DOM) = Notional_FOR × S × df_for(T)
      Pay:     Notional_DOM at maturity → PV(DOM) = Notional_DOM × df_dom(T)
      NPV_far  = Notional_FOR × S × df_for(T) − Notional_DOM × df_dom(T)

    Equivalently (via CIP):
      NPV_far  = (F_market − F_contracted) × Notional_FOR × df_dom(T)

    ── NEAR LEG ─────────────────────────────────────────────────────────
    Included only if start_date > valuation_date (near leg not yet settled).
    Near leg is opposite direction to far leg:
      Pay:     Notional_FOR at start  → PV(DOM) = Notional_FOR × S × df_for(start)
      Receive: Notional_FOR × spot_inception at start → PV(DOM) = ... × df_dom(start)

    ── MARKET FORWARD (CIP) ─────────────────────────────────────────────
      F_market = S_current × df_for(T) / df_dom(T)

    Returns:
      (total_npv_in_dom, market_forward_rate)
    """
    # Discount factors at maturity
    df_dom_T = get_discount_factor(valuation_date, maturity_date, dom_curve, dom_day_count, compounding)
    df_for_T = get_discount_factor(valuation_date, maturity_date, for_curve, for_day_count, compounding)

    # Current market forward rate (Covered Interest Parity)
    # F = S × (growth_dom / growth_for) = S × (1/df_dom) / (1/df_for) = S × df_for / df_dom
    if df_dom_T == 0:
        raise ZeroDivisionError("df_dom at maturity is zero — check your curves.")
    mkt_forward = current_spot * df_for_T / df_dom_T

    # Direction sign: +1 for buy_for, -1 for sell_for
    if direction.lower() in ("buy_for", "buy for", "long"):
        sign = +1
    elif direction.lower() in ("sell_for", "sell for", "short"):
        sign = -1
    else:
        raise ValueError(f"Unknown direction '{direction}'. Use 'buy_for' or 'sell_for'.")

    # ── Far Leg NPV ──────────────────────────────────────────────────
    npv_far = sign * (
        notional_for * current_spot * df_for_T   # PV of FOR received  (in DOM)
        - notional_dom * df_dom_T                # PV of DOM paid      (in DOM)
    )

    # ── Near Leg NPV (only if not yet settled) ───────────────────────
    npv_near = 0.0
    if start_date > valuation_date:
        df_dom_s = get_discount_factor(valuation_date, start_date, dom_curve, dom_day_count, compounding)
        df_for_s = get_discount_factor(valuation_date, start_date, for_curve, for_day_count, compounding)

        # Near leg is opposite: pay FOR, receive DOM (at inception spot)
        near_dom_amount = notional_for * spot_inception   # DOM cash flow on near leg

        npv_near = sign * (
            near_dom_amount * df_dom_s                   # PV of DOM received (near)
            - notional_for * current_spot * df_for_s     # PV of FOR paid     (near, in DOM)
        )

    total_npv = npv_far + npv_near
    return total_npv, mkt_forward


# ══════════════════════════════════════════════════════════════════════
# SECTION 5  —  PARALLEL CURVE BUMP
# ══════════════════════════════════════════════════════════════════════

def _bump_curve(curve: Dict[str, float], bps: float) -> Dict[str, float]:
    """
    Parallel shift all zero rates by `bps` basis points.
    e.g. bps = +1.0 → shift up by 1bp; bps = -1.0 → shift down by 1bp.
    """
    shift = bps / 10_000.0
    return {tenor: rate + shift for tenor, rate in curve.items()}


# ══════════════════════════════════════════════════════════════════════
# SECTION 6  —  DV01 CALCULATOR
# ══════════════════════════════════════════════════════════════════════

def calculate_dv01(
    # ── Date parameters ───────────────────────────────────────────────
    valuation_date     : date,
    start_date         : date,
    maturity_date      : date,
    # ── Notionals ─────────────────────────────────────────────────────
    notional_for       : float,
    notional_dom       : float,
    # ── Rates ─────────────────────────────────────────────────────────
    spot_inception     : float,
    contracted_forward : float,
    current_spot       : float,
    # ── Curves ────────────────────────────────────────────────────────
    dom_curve          : Dict[str, float],
    for_curve          : Dict[str, float],
    # ── Conventions ───────────────────────────────────────────────────
    dom_day_count      : str   = "ACT/365",
    for_day_count      : str   = "ACT/365",
    compounding        : str   = "continuous",
    # ── Direction & bump ──────────────────────────────────────────────
    direction          : str   = "buy_for",
    bump_bps           : float = 1.0,
) -> Dict:
    """
    Compute DV01 Up and DV01 Down for an FX Swap — Summit Approach.

    ── SUMMIT METHODOLOGY ───────────────────────────────────────────────
    Summit reports a SINGLE DV01 = sensitivity of NPV to a 1bp parallel
    shift of the DOMESTIC zero curve (one-sided bumps):

      DV01 Up   = NPV(dom_curve + 1bp) − NPV(base)   [what Summit shows]
      DV01 Down = NPV(dom_curve − 1bp) − NPV(base)

    This function also computes:
      • Foreign curve DV01 (for decomposition / cross-check)
      • Net / swap-points DV01 (dom+1bp & for−1bp simultaneously)

    ── SIGN CONVENTION ──────────────────────────────────────────────────
      DV01 Up  > 0  → NPV increases when domestic rates rise
      DV01 Up  < 0  → NPV decreases when domestic rates rise

    Returns a dict with NPV, DV01s and diagnostic fields.
    """
    # Helper: reprice with given curves
    def _price(dc, fc):
        return compute_npv(
            valuation_date, start_date, maturity_date,
            notional_for, notional_dom,
            spot_inception, contracted_forward, current_spot,
            dc, fc,
            dom_day_count, for_day_count, compounding, direction,
        )

    # ── Base NPV ────────────────────────────────────────────────────
    npv_base, mkt_fwd = _price(dom_curve, for_curve)

    # ── Domestic Curve Bumps  ←  Summit's DV01 ──────────────────────
    npv_dom_up,   _ = _price(_bump_curve(dom_curve, +bump_bps), for_curve)
    npv_dom_down, _ = _price(_bump_curve(dom_curve, -bump_bps), for_curve)

    dv01_dom_up   = npv_dom_up   - npv_base   # Summit DV01 Up
    dv01_dom_down = npv_dom_down - npv_base   # Summit DV01 Down

    # ── Foreign Curve Bumps  (decomposed, for cross-check) ──────────
    npv_for_up,   _ = _price(dom_curve, _bump_curve(for_curve, +bump_bps))
    npv_for_down, _ = _price(dom_curve, _bump_curve(for_curve, -bump_bps))

    dv01_for_up   = npv_for_up   - npv_base
    dv01_for_down = npv_for_down - npv_base

    # ── Net / Swap-Points DV01 (dom↑ & for↓ together) ───────────────
    # Represents sensitivity to a 1bp widening of the interest rate
    # differential (r_dom − r_for), i.e. a pure swap-points shift.
    npv_net_up,   _ = _price(_bump_curve(dom_curve, +bump_bps),
                              _bump_curve(for_curve, -bump_bps))
    npv_net_down, _ = _price(_bump_curve(dom_curve, -bump_bps),
                              _bump_curve(for_curve, +bump_bps))

    dv01_net_up   = npv_net_up   - npv_base
    dv01_net_down = npv_net_down - npv_base

    # ── Swap Points ─────────────────────────────────────────────────
    contracted_swap_pts = contracted_forward - spot_inception
    mkt_swap_pts        = mkt_fwd - current_spot

    # ── Interpolated rates at maturity (for transparency) ───────────
    dom_rate_at_mat = _interpolate_zero_rate(valuation_date, maturity_date, dom_curve)
    for_rate_at_mat = _interpolate_zero_rate(valuation_date, maturity_date, for_curve)
    dcf_dom         = day_count_fraction(valuation_date, maturity_date, dom_day_count)
    dcf_for         = day_count_fraction(valuation_date, maturity_date, for_day_count)

    return {
        # ── MTM ─────────────────────────────────────────────────────
        "npv_base"            : round(npv_base, 2),
        "mkt_forward"         : round(mkt_fwd, 6),
        "contracted_forward"  : contracted_forward,
        "mkt_swap_points"     : round(mkt_swap_pts, 6),
        "contracted_swap_pts" : round(contracted_swap_pts, 6),

        # ── Summit DV01 (domestic curve ±1bp) ───────────────────────
        "dv01_up"             : round(dv01_dom_up, 2),     # ← Summit DV01 Up
        "dv01_down"           : round(dv01_dom_down, 2),   # ← Summit DV01 Down

        # ── Decomposed sensitivity ───────────────────────────────────
        "dv01_dom_up"         : round(dv01_dom_up, 2),
        "dv01_dom_down"       : round(dv01_dom_down, 2),
        "dv01_for_up"         : round(dv01_for_up, 2),
        "dv01_for_down"       : round(dv01_for_down, 2),
        "dv01_net_up"         : round(dv01_net_up, 2),
        "dv01_net_down"       : round(dv01_net_down, 2),

        # ── Bumped NPVs (for audit / debugging) ─────────────────────
        "npv_dom_up"          : round(npv_dom_up, 2),
        "npv_dom_down"        : round(npv_dom_down, 2),
        "npv_for_up"          : round(npv_for_up, 2),
        "npv_for_down"        : round(npv_for_down, 2),

        # ── Diagnostic rates ─────────────────────────────────────────
        "dom_zero_rate_at_mat": round(dom_rate_at_mat * 100, 6),   # in %
        "for_zero_rate_at_mat": round(for_rate_at_mat * 100, 6),   # in %
        "dcf_dom"             : round(dcf_dom, 6),
        "dcf_for"             : round(dcf_for, 6),
        "bump_bps"            : bump_bps,
    }


# ══════════════════════════════════════════════════════════════════════
# SECTION 7  —  PRETTY PRINTER
# ══════════════════════════════════════════════════════════════════════

def print_results(
    result      : Dict,
    dom_ccy     : str,
    for_ccy     : str,
    direction   : str,
    notional_for: float,
    notional_dom: float,
):
    W = 64
    far_action = f"Buy {for_ccy} / Sell {dom_ccy}" if "buy" in direction.lower() \
                 else f"Sell {for_ccy} / Buy {dom_ccy}"

    print("═" * W)
    print("  FX SWAP DV01 CALCULATOR  —  Finastra Summit Approach")
    print("═" * W)
    print(f"  Pair           :  {dom_ccy}/{for_ccy}")
    print(f"  Far Leg        :  {far_action}")
    print(f"  Notional FOR   :  {for_ccy} {notional_for:>20,.2f}")
    print(f"  Notional DOM   :  {dom_ccy} {notional_dom:>20,.2f}")
    print(f"  Bump Size      :  {result['bump_bps']} bp")
    print()
    print("── CURVE DIAGNOSTICS (at maturity) ─────────────────────────")
    print(f"  DOM ({dom_ccy}) zero rate  :  {result['dom_zero_rate_at_mat']:.4f}%  "
          f"  DCF: {result['dcf_dom']:.6f}")
    print(f"  FOR ({for_ccy}) zero rate  :  {result['for_zero_rate_at_mat']:.4f}%  "
          f"  DCF: {result['dcf_for']:.6f}")
    print()
    print("── FORWARD RATES ────────────────────────────────────────────")
    print(f"  Contracted Fwd :  {result['contracted_forward']:.6f}  "
          f"(swap pts: {result['contracted_swap_pts']:+.6f})")
    print(f"  Market Fwd     :  {result['mkt_forward']:.6f}  "
          f"(swap pts: {result['mkt_swap_points']:+.6f})")
    print()
    print("── MTM NPV ──────────────────────────────────────────────────")
    print(f"  NPV (base)     :  {dom_ccy} {result['npv_base']:>18,.2f}")
    print()
    print("── SUMMIT DV01  (domestic zero curve ±1bp, one-sided) ───────")
    print(f"  DV01 Up        :  {dom_ccy} {result['dv01_up']:>18,.2f}   "
          f"[NPV @ +{result['bump_bps']}bp: {result['npv_dom_up']:,.2f}]")
    print(f"  DV01 Down      :  {dom_ccy} {result['dv01_down']:>18,.2f}   "
          f"[NPV @ -{result['bump_bps']}bp: {result['npv_dom_down']:,.2f}]")
    print()
    print("── DECOMPOSED SENSITIVITY ───────────────────────────────────")
    print(f"  DOM curve +1bp :  {dom_ccy} {result['dv01_dom_up']:>18,.2f}")
    print(f"  DOM curve -1bp :  {dom_ccy} {result['dv01_dom_down']:>18,.2f}")
    print(f"  FOR curve +1bp :  {dom_ccy} {result['dv01_for_up']:>18,.2f}")
    print(f"  FOR curve -1bp :  {dom_ccy} {result['dv01_for_down']:>18,.2f}")
    print(f"  Net (swap pts) +1bp :  {dom_ccy} {result['dv01_net_up']:>12,.2f}  "
          "(dom↑ + for↓)")
    print(f"  Net (swap pts) -1bp :  {dom_ccy} {result['dv01_net_down']:>12,.2f}  "
          "(dom↓ + for↑)")
    print("═" * W)


# ══════════════════════════════════════════════════════════════════════
# SECTION 8  —  EXAMPLE USAGE  (edit inputs here)
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ─────────────────────────────────────────────────────────────────
    # TRADE INPUTS  ←  EDIT THESE
    # ─────────────────────────────────────────────────────────────────

    # Currency pair: DOM/FOR means "X units of DOM per 1 unit of FOR"
    # Example: INR/USD → INR is domestic, USD is foreign
    DOM_CCY = "INR"
    FOR_CCY = "USD"

    # Notional in each currency (far leg amounts)
    NOTIONAL_FOR = 1_000_000.00    # USD 1,000,000
    NOTIONAL_DOM = 83_500_000.00   # INR 83,500,000  (= Notional_FOR × contracted_forward)

    # Key dates
    TRADE_DATE      = date(2024, 9, 30)   # trade booking date (informational)
    VALUATION_DATE  = date(2024, 12, 31)  # as-of date for MTM
    START_DATE      = date(2024, 10, 2)   # near leg settlement (T+2 of trade date)
    MATURITY_DATE   = date(2025, 4, 2)    # far leg settlement (6-month swap)

    # Rates
    SPOT_INCEPTION      = 83.00    # spot rate when trade was done (INR per USD)
    CONTRACTED_FORWARD  = 83.50    # locked-in forward rate for far leg (INR per USD)
    CURRENT_SPOT        = 84.20    # today's (valuation date) spot rate (INR per USD)

    # Direction on far leg:
    #   'buy_for'  = you buy USD / sell INR  at maturity  (long USD forward)
    #   'sell_for' = you sell USD / buy INR  at maturity  (short USD forward)
    DIRECTION = "sell_for"

    # Day count conventions (per leg)
    # Common choices:
    #   INR (OM/OIS curves)  → ACT/365
    #   USD (SOFR/LIBOR)     → ACT/360
    DOM_DAY_COUNT = "ACT/365"
    FOR_DAY_COUNT = "ACT/360"

    # Compounding convention for zero rates
    # 'continuous'  → e^(−r×t)           [standard in most risk engines]
    # 'simple'      → 1/(1+r×t)          [money market]
    # 'annual'      → 1/(1+r)^t
    COMPOUNDING = "continuous"

    # DV01 bump size (default = 1 basis point)
    BUMP_BPS = 1.0

    # ─────────────────────────────────────────────────────────────────
    # ZERO RATE CURVES  ←  REPLACE WITH YOUR ACTUAL CURVES
    # As of VALUATION_DATE; rates in decimal (e.g. 6.5% → 0.065)
    # ─────────────────────────────────────────────────────────────────

    # INR Zero Curve (domestic)
    INR_ZERO_CURVE: Dict[str, float] = {
        "1D" : 0.0650,
        "1W" : 0.0652,
        "2W" : 0.0655,
        "1M" : 0.0660,
        "2M" : 0.0663,
        "3M" : 0.0667,
        "6M" : 0.0672,
        "9M" : 0.0675,
        "1Y" : 0.0678,
        "2Y" : 0.0680,
        "3Y" : 0.0682,
        "5Y" : 0.0685,
        "7Y" : 0.0688,
        "10Y": 0.0692,
        "15Y": 0.0698,
        "20Y": 0.0700,
        "30Y": 0.0702,
    }

    # USD Zero Curve (foreign)
    USD_ZERO_CURVE: Dict[str, float] = {
        "1D" : 0.0530,
        "1W" : 0.0532,
        "2W" : 0.0533,
        "1M" : 0.0535,
        "2M" : 0.0536,
        "3M" : 0.0538,
        "6M" : 0.0540,
        "9M" : 0.0538,
        "1Y" : 0.0535,
        "2Y" : 0.0525,
        "3Y" : 0.0515,
        "5Y" : 0.0500,
        "7Y" : 0.0490,
        "10Y": 0.0480,
        "15Y": 0.0470,
        "20Y": 0.0465,
        "30Y": 0.0460,
    }

    # ─────────────────────────────────────────────────────────────────
    # RUN CALCULATION
    # ─────────────────────────────────────────────────────────────────

    result = calculate_dv01(
        valuation_date     = VALUATION_DATE,
        start_date         = START_DATE,
        maturity_date      = MATURITY_DATE,
        notional_for       = NOTIONAL_FOR,
        notional_dom       = NOTIONAL_DOM,
        spot_inception     = SPOT_INCEPTION,
        contracted_forward = CONTRACTED_FORWARD,
        current_spot       = CURRENT_SPOT,
        dom_curve          = INR_ZERO_CURVE,
        for_curve          = USD_ZERO_CURVE,
        dom_day_count      = DOM_DAY_COUNT,
        for_day_count      = FOR_DAY_COUNT,
        compounding        = COMPOUNDING,
        direction          = DIRECTION,
        bump_bps           = BUMP_BPS,
    )

    print_results(
        result       = result,
        dom_ccy      = DOM_CCY,
        for_ccy      = FOR_CCY,
        direction    = DIRECTION,
        notional_for = NOTIONAL_FOR,
        notional_dom = NOTIONAL_DOM,
    )

    # ── Access individual fields programmatically ──────────────────
    print()
    print("── RAW RESULT DICT (programmatic access) ────────────────────")
    for k, v in result.items():
        print(f"  {k:<28}: {v}")