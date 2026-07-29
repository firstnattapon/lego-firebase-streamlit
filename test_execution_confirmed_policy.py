"""execution_confirmed_v1 on the dashboard side: a decision is not an execution.

The engine's accounting moved from gated_theoretical_v2 (a READY_* decision
advances Aₙ) to execution_confirmed_v1 (only a broker-confirmed fill does), and
this file pins what that means for the read-only side.

The rename alone was enough to disarm this module. `_gated_flags` matched the
one literal "gated_theoretical_v2", so every row the current engine writes fell
into the "semantics we do not know, leave it alone" branch: E4 and E6 skipped,
`recompute_gated_ledger` a no-op, and the "engine เขียน ledger ผิด" banner
silent. The check that exists to catch a PASS row that still acted was switched
off by the change that stopped PASS rows acting — which is exactly when a stale
deployment writing the old way becomes undetectable here.

The chain in these tests is the AAPL export of 2026-07-29 that found that bug.
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from lego_dash_core import (EXECUTION_SEMANTICS, GATED_SEMANTICS,
                            count_ledger_corrections, integrity_report,
                            order_columns, recompute_gated_ledger)

FIX_C = 3000.0
P0 = 340.08
FILLED_PRICE = 341.54
PASS_PRICE = 341.23
TARGET_RUN_ID = "a65b25831b8a49db85c980b828367816"

# The export, verbatim. ΔAₙ = −2.72 on a PASS row is the whole incident.
INCIDENT = [
    # step, price,  holdings, status,           qty,   R,     dA,     A,     E
    (0, 340.08, 9.14492, "READY_SELL", 0.323, 0.0, 0.0, 0.0, 0.0),
    (1, 341.54, 9.14492, "READY_SELL", 0.361, 12.85, 12.88, 12.88, 0.03),
    (2, 341.23, 8.78392, "PASS_THRESHOLD", 0.0, 10.13, -2.72, 10.16, 0.03),
    (3, 342.68, 8.78392, "READY_SELL", 0.03, 22.89, 12.79, 22.95, 0.06),
]
RUN_IDS = ["0081de2771e6e03fe68c91c834e69aa9", "727e475cbfe68ea0eaaf9495a556892d",
           TARGET_RUN_ID, "798b5813468b095ff357b8ee8ee4a08f"]


def _frame(semantics: str = EXECUTION_SEMANTICS, rows=None) -> pd.DataFrame:
    records = []
    for run_id, (step, price, holdings, status, qty, r, da, a, e) in zip(
            RUN_IDS, rows or INCIDENT):
        value = holdings * price
        records.append({
            "เวลา (UTC)": f"2026-07-29T13:{35 + step * 15:02d}:00Z",
            "สินทรัพย์": "AAPL",
            "สถานะ": status,
            "DNA step": step,
            "DNA signal": 1,
            "ราคา Pₙ (USD)": price,
            "จำนวนถือครอง (หุ้น)": holdings,
            "คำสั่ง": "PASS" if status.startswith("PASS") else "TRIGGER_ACTION",
            "ฝั่ง": "" if status.startswith("PASS") else "SELL",
            "เหตุผล": status,
            "จำนวนสั่ง (หุ้น)": qty,
            "มูลค่าพอร์ต (USD)": value,
            "ส่วนต่างเป้าหมาย (USD)": FIX_C - value,
            "Rₙ อ้างอิง (USD)": r,
            "ΔAₙ ต่อสเต็ป (USD)": da,
            "Aₙ สะสม (USD)": a,
            "Eₙ ส่วนเกินสะสม (USD)": e,
            "run_id": run_id,
            "chain_key": "AAPL_b33f0e5116a7",
            "version": step + 1,
            "committed": True,
            "semantics": semantics,
        })
    return pd.DataFrame(records)


def _confirm_fill(df: pd.DataFrame, index: int, price: float, quantity: float,
                  holdings_after: float) -> pd.DataFrame:
    for column, value in (("cashflow_status", "FINALIZED"),
                          ("execution_price", price),
                          ("execution_quantity", quantity),
                          ("post_execution_holdings", holdings_after)):
        if column not in df.columns:
            df[column] = None
        df.loc[index, column] = value
    return df


# --- the detector must be armed for the semantics the engine actually writes ---

def test_execution_confirmed_rows_are_checked_not_skipped():
    """E4 used to report "ข้าม 3 แถว" here — every row, for want of a name."""
    report, ok = integrity_report(_frame(), p0_hint=P0)
    e4 = report.loc[report["ข้อ"] == "E4"].iloc[0]

    assert "ข้าม" not in str(e4["หมายเหตุ"])
    assert bool(e4["ผ่าน"]) is False
    assert ok is False


def test_the_pass_row_is_corrected_back_to_the_frozen_ledger():
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.361, 8.78392)
    fixed = recompute_gated_ledger(df, p0=P0)
    row = fixed.loc[fixed["run_id"] == TARGET_RUN_ID].iloc[0]

    assert float(row["ΔAₙ ต่อสเต็ป (USD)"]) == 0.0
    assert float(row["Aₙ สะสม (USD)"]) == pytest.approx(12.88, abs=5e-3)
    assert float(row["Eₙ ส่วนเกินสะสม (USD)"]) == pytest.approx(0.03, abs=5e-3)
    # Rₙ is a market reference and keeps tracking the live price on a PASS row.
    assert float(row["Rₙ อ้างอิง (USD)"]) == pytest.approx(
        FIX_C * math.log(PASS_PRICE / P0))


def test_the_correction_banner_counts_the_contaminated_rows():
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.361, 8.78392)
    fixed = recompute_gated_ledger(df, p0=P0)
    assert count_ledger_corrections(df, fixed) == 3


def test_a_ready_row_without_a_fill_is_frozen_like_a_pass():
    """The rule the old semantics did not have: intent moves nothing."""
    df = _frame()
    fixed = recompute_gated_ledger(df, p0=P0)

    assert list(fixed["ΔAₙ ต่อสเต็ป (USD)"].astype(float)) == [0.0] * 4
    assert set(fixed["Aₙ สะสม (USD)"].astype(float)) == {0.0}


def test_a_confirmed_fill_books_the_filled_price_not_the_decision_price():
    """341.30 filled against a 341.54 quote is a different ΔAₙ, and the real one."""
    df = _confirm_fill(_frame(), 1, 341.30, 0.361, 8.78392)
    fixed = recompute_gated_ledger(df, p0=P0)
    booked = float(fixed.iloc[1]["ΔAₙ ต่อสเต็ป (USD)"])

    assert booked == pytest.approx(FIX_C * (341.30 / P0 - 1.0))
    assert booked != pytest.approx(FIX_C * (FILLED_PRICE / P0 - 1.0))
    # and P_acted moved to the filled price, so the next row freezes against it
    assert float(fixed.iloc[2]["Eₙ ส่วนเกินสะสม (USD)"]) == pytest.approx(
        booked - FIX_C * math.log(341.30 / P0))


def test_a_partial_fill_quantity_is_still_a_fill():
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.2, 8.94)
    df.loc[1, "cashflow_status"] = "PENDING_EXECUTION"      # still polling
    fixed = recompute_gated_ledger(df, p0=P0)
    assert float(fixed.iloc[1]["ΔAₙ ต่อสเต็ป (USD)"]) == pytest.approx(
        FIX_C * (FILLED_PRICE / P0 - 1.0))


def test_a_zero_quantity_fill_record_is_not_a_fill():
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.0, 9.14492)
    df.loc[1, "cashflow_status"] = "PENDING_EXECUTION"
    fixed = recompute_gated_ledger(df, p0=P0)
    assert float(fixed.iloc[1]["ΔAₙ ต่อสเต็ป (USD)"]) == 0.0


def test_a_corrected_chain_passes_every_check():
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.361, 8.78392)
    fixed = recompute_gated_ledger(df, p0=P0)
    report, ok = integrity_report(fixed, p0_hint=P0)
    assert ok, report.to_string()


# --- the old semantics keeps its old meaning --------------------------------

def test_gated_rows_still_use_the_decision_rule():
    """Rows written under the previous name must not be re-judged by the new one.

    Their ΔAₙ was booked from a decision, and reading them as unfilled would
    rewrite history the engine of the day recorded correctly for what it meant.
    """
    df = _frame(semantics=GATED_SEMANTICS)
    fixed = recompute_gated_ledger(df, p0=P0)

    assert float(fixed.iloc[1]["ΔAₙ ต่อสเต็ป (USD)"]) == pytest.approx(
        FIX_C * (FILLED_PRICE / P0 - 1.0))
    assert float(fixed.iloc[2]["ΔAₙ ต่อสเต็ป (USD)"]) == 0.0   # PASS still frozen


def test_an_unknown_semantics_is_still_left_untouched():
    df = _frame(semantics="some_branch_v9")
    fixed = recompute_gated_ledger(df, p0=P0)
    assert float(fixed.iloc[2]["ΔAₙ ต่อสเต็ป (USD)"]) == -2.72
    assert count_ledger_corrections(df, fixed) == 0


def test_fill_provenance_survives_the_column_ordering():
    """An export without these columns cannot be audited away from the database."""
    df = _confirm_fill(_frame(), 1, FILLED_PRICE, 0.361, 8.78392)
    ordered = order_columns(df)
    for column in ("cashflow_status", "execution_price", "execution_quantity"):
        assert column in ordered.columns
    assert list(ordered.columns)[:17] == list(df.columns)[:17]
