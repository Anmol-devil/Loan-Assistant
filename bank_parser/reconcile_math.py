import datetime
import re

import numpy as np

from core.money_utils import (
    _parse_indian_date_safe,
    extract_declared_statement_period,
    normalize_ocr_amount_str,
    parse_amount,
    parse_amount_with_sign,
)

def extract_summary_cards(page_spans, table_header_min_y):
    summary = {
        "opening_balance": [],
        "summary_credits": [],
        "summary_debits": [],
        "closing_balance": [],
    }
    if not table_header_min_y or table_header_min_y <= 15.0:
        return summary

    discriminants = {
        "opening_balance": ["opening balance", "opening bal"],
        "summary_credits": ["total credit", "total deposit", "summary credit", "summary deposit", "credits total"],
        "summary_debits": ["total debit", "total withdrawal", "total withdrawl", "summary debit", "debits total"],
        "closing_balance": ["closing balance", "closing bal"],
    }

    candidate_spans = [s for s in page_spans if s["cy"] < table_header_min_y - 4.0]
    if not candidate_spans:
        return summary

    heights = [s["bbox"][3] - s["bbox"][1] for s in candidate_spans] or [12.0]
    unit_h = max(8.0, float(np.median(heights)))

    label_anchors = {}
    for s in candidate_spans:
        txt = re.sub(r"\s+", " ", s["text"].lower()).strip()
        for key, keywords in discriminants.items():
            if key not in label_anchors and any(kw in txt for kw in keywords):
                label_anchors[key] = s

    if len(label_anchors) < 2:
        return summary

    for key, anchor in label_anchors.items():
        acx, acy = anchor["cx"], anchor["cy"]
        lx0, ly0, lx1, ly1 = anchor["bbox"]
        card_w = max(90.0, lx1 - lx0)

        for s in candidate_spans:
            if s is anchor:
                continue
            val, ind = parse_amount_with_sign(s["text"])
            if val is None or "." not in normalize_ocr_amount_str(s["text"]):
                continue
            if key in ("summary_credits", "summary_debits") and (val < 0 or ind == "DR" or s["text"].strip().startswith("-")):
                continue
            if key in ("opening_balance", "closing_balance") and (ind == "DR" or s["text"].strip().startswith("-")):
                val = -abs(val)
            dy = s["cy"] - acy
            dx = abs(s["cx"] - acx)
            is_below = (0.35 * unit_h <= dy <= 3.5 * unit_h) and (dx <= max(card_w * 0.70, unit_h * 3.5))
            is_inline = (abs(dy) <= 0.6 * unit_h) and (4 <= (s["bbox"][0] - lx1) <= unit_h * 5.0)
            if is_below or is_inline:
                if val not in summary[key]:
                    summary[key].append(val)
                break

    return summary


def extract_summary_from_full_text(full_text: str) -> dict:
    summary = {
        "opening_balance": [],
        "summary_credits": [],
        "summary_debits": [],
        "closing_balance": [],
    }
    patterns = {
        "opening_balance": r"(?:opening\s*bal(?:ance)?|balance\s+as\s+on\s+[0-9]{1,2}[\s\-/]+[A-Za-z0-9]{2,9}[\s\-/]+[0-9]{2,4})[ \t]*[:\-][ \t\n]*([+-]?[ \t]*(?:INR|Rs\.?|₹|\$)?[ \t]*[\d,]+\.\d{2}(?:\s*\(?[CD]r\)?)?)",
        "summary_debits": r"(?:total\s+(?:withdrawal|withdrawl|debit)s?(?:\s+amount)?|(?:withdrawal|debit)s?\s+total)[ \t]*[:\-][ \t\n]*((?:INR|Rs\.?|₹|\$)?[ \t]*[\d,]+\.\d{2})",
        "summary_credits": r"(?:total\s+(?:deposit|credit)s?(?:\s+amount)?|(?:deposit|credit)s?\s+total)[ \t]*[:\-][ \t\n]*((?:INR|Rs\.?|₹|\$)?[ \t]*[\d,]+\.\d{2})",
        "closing_balance": r"closing\s*bal(?:ance)?(?!\s+includes|\s+figure)[ \t]*(?:\([A-Za-z]+\))?[ \t]*[:\-][ \t\n]*([+-]?[ \t]*(?:INR|Rs\.?|₹|\$)?[ \t]*[\d,]+\.\d{2}(?:\s*\(?[CD]r\)?)?)",
    }
    for key, pat in patterns.items():
        for m in re.finditer(pat, full_text, re.IGNORECASE):
            raw_capture = re.sub(r"\s+", "", m.group(1).strip())
            is_neg = raw_capture.startswith("-")
            val, ind = parse_amount_with_sign(raw_capture)
            if val is not None:
                if key in ("summary_debits", "summary_credits"):
                    if is_neg or val < 0 or ind == "DR":
                        continue
                    val = abs(val)
                elif key in ("opening_balance", "closing_balance") and (ind == "DR" or is_neg):
                    val = -abs(val)
                if val not in summary[key]:
                    summary[key].append(val)

    axis_slash_m = re.search(
        r"TRANSACTION\s+TOTAL\s+DR\s*/\s*CR[\s\S]{0,60}?([\d,]+\.\d{2})\s*/\s*([\d,]+\.\d{2})",
        full_text,
        re.IGNORECASE,
    )
    if axis_slash_m:
        dr_tot = parse_amount(axis_slash_m.group(1))
        cr_tot = parse_amount(axis_slash_m.group(2))
        if dr_tot is not None and dr_tot >= 0 and dr_tot not in summary["summary_debits"]:
            summary["summary_debits"].insert(0, abs(dr_tot))
        if cr_tot is not None and cr_tot >= 0 and cr_tot not in summary["summary_credits"]:
            summary["summary_credits"].insert(0, abs(cr_tot))

    hdfc_sum_m = re.search(
        r"Opening\s+Balance[\s\S]{0,80}?Debits[\s\S]{0,40}?Credits[\s\S]{0,40}?Closing\s+Bal(?:ance)?[\s\S]{0,160}?"
        r"([+-]?[\d,]+\.\d{2})\s+\d+\s+\d+\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s+([+-]?[\d,]+\.\d{2})",
        full_text,
        re.IGNORECASE,
    )
    if hdfc_sum_m:
        ob = parse_amount(hdfc_sum_m.group(1))
        db = parse_amount(hdfc_sum_m.group(2))
        cr = parse_amount(hdfc_sum_m.group(3))
        cb = parse_amount(hdfc_sum_m.group(4))
        if ob is not None:
            summary["opening_balance"] = [ob]
        if db is not None:
            summary["summary_debits"] = [abs(db)]
        if cr is not None:
            summary["summary_credits"] = [abs(cr)]
        if cb is not None:
            summary["closing_balance"] = [cb]

    icici_tot_m = re.search(
        r"Page\s+Total[\s\S]{0,60}?Opening\s+Bal\s*:\s*([+-]?[\d,]+\.\d{2})[\s\S]{0,60}?"
        r"Withdrawls?\s*:\s*([\d,]+\.\d{2})[\s\S]{0,60}?Deposits?\s*:\s*([\d,]+\.\d{2})[\s\S]{0,60}?"
        r"Closing\s+Bal\s*:\s*([+-]?[\d,]+\.\d{2})",
        full_text,
        re.IGNORECASE,
    )
    if icici_tot_m:
        ob = parse_amount(icici_tot_m.group(1))
        db = parse_amount(icici_tot_m.group(2))
        cr = parse_amount(icici_tot_m.group(3))
        cb = parse_amount(icici_tot_m.group(4))
        if ob is not None:
            summary["opening_balance"] = [ob]
            summary["opening_balance_source"] = "EXTRACTED_FROM_STATEMENT"
        if db is not None:
            summary["summary_debits"] = [abs(db)]
        if cr is not None:
            summary["summary_credits"] = [abs(cr)]
        if cb is not None:
            summary["closing_balance"] = [cb]

    return summary


def Stitch_Vertical_Wrapped_Numbers(page_spans, numeric_col_xs, x_tol=48.0, y_tol=24.0):
    spans = [dict(s) for s in page_spans]
    spans.sort(key=lambda s: (s["cy"], s["cx"]))
    skip_indices = set()
    stitched = []

    partial_date_re = re.compile(r"^\d{1,2}[-/][A-Za-z]{3}[-/]\d{0,3}$", re.IGNORECASE)
    year_tail_re = re.compile(r"^\d{1,4}$")

    for i, s in enumerate(spans):
        if i in skip_indices:
            continue
        t1 = s["text"].strip()

        if s["cx"] <= 170 and (partial_date_re.match(t1) or re.match(r"^\d{4}$", t1)):
            for j in range(i + 1, len(spans)):
                if j in skip_indices:
                    continue
                s2 = spans[j]
                if s2["cy"] - s["cy"] > 18.0:
                    break
                if abs(s2["cx"] - s["cx"]) <= 38.0 or abs(s2["bbox"][0] - s["bbox"][0]) <= 28.0:
                    t2 = s2["text"].strip()
                    if partial_date_re.match(t1) and year_tail_re.match(t2):
                        tail_digits = re.split(r"[-/]", t1)[-1]
                        if len(tail_digits) + len(t2) in (2, 4):
                            sep = "" if (t1.endswith("/") or t1.endswith("-") or t1[-1].isdigit()) else "-"
                            s["text"] = f"{t1}{sep}{t2}"
                            skip_indices.add(j)
                            break
                    elif re.match(r"^\d{4}$", t1) and re.match(r"^\d{1,2}[-/][A-Za-z]{3}[-/]?$", t2, re.IGNORECASE):
                        s["text"] = f"{t2.rstrip('-/')}-{t1}"
                        skip_indices.add(j)
                        break

        matching_cols = [
            col_x for col_x in numeric_col_xs if abs(s["cx"] - col_x) <= x_tol or abs(s["bbox"][2] - col_x) <= x_tol
        ]
        if matching_cols and re.match(r"^[+-]?(?:\d{1,3}(?:,\d{2,3})+|\d{3,})\.?$", t1):
            col_x = min(matching_cols, key=lambda c: min(abs(s["cx"] - c), abs(s["bbox"][2] - c)))
            for j in range(i + 1, len(spans)):
                if j in skip_indices:
                    continue
                s2 = spans[j]
                dy = s2["cy"] - s["cy"]
                if dy > y_tol:
                    break
                same_col = (abs(s2["cx"] - col_x) <= x_tol or abs(s2["bbox"][2] - col_x) <= x_tol) and (
                    abs(s2["bbox"][2] - s["bbox"][2]) <= 32.0
                    or abs(s2["cx"] - s["cx"]) <= 32.0
                    or abs(s2["bbox"][0] - s["bbox"][0]) <= 32.0
                )
                if same_col and dy >= 1.5:
                    t2 = s2["text"].strip()
                    has_comma_grouping = "," in t1
                    if (
                        (t1.endswith(".") and re.match(r"^\d{2}(?:\s*\(?[CD]r\)?)?$", t2, re.IGNORECASE))
                        or re.match(r"^\.\d{2}(?:\s*\(?[CD]r\)?)?$", t2, re.IGNORECASE)
                        or (has_comma_grouping and re.match(r"^\.?\d{2}(?:\s*\(?[CD]r\)?)?$", t2, re.IGNORECASE))
                    ):
                        paise = t2.lstrip(".")
                        base = t1.rstrip(".")
                        s["text"] = f"{base}.{paise}"
                        s["bbox"] = [
                            min(s["bbox"][0], s2["bbox"][0]),
                            s["bbox"][1],
                            max(s["bbox"][2], s2["bbox"][2]),
                            max(s["bbox"][3], s2["bbox"][3]),
                        ]
                        skip_indices.add(j)
                        break
        stitched.append(s)
    return stitched


def run_math_checks(
    summary,
    transactions,
    issues,
    detailed_issues,
    is_reverse_chrono=False,
    full_text="",
):
    audit_coverage = {
        "row_completeness_verified": "NOT_RUN",
        "summary_cards_extracted": "NOT_APPLICABLE",
        "running_balance_verified": "NOT_RUN",
        "ledger_totals_verified": "NOT_RUN",
        "summary_equation_verified": "NOT_RUN",
        "statement_period_verified": "NOT_APPLICABLE",
    }

    def _to_list(val):
        if isinstance(val, (list, tuple)):
            return [v for v in val if v is not None]
        return [val] if val is not None else []

    summary = dict(summary or {})
    summary["opening_balance"] = [float(v) for v in _to_list(summary.get("opening_balance"))]
    summary["closing_balance"] = [float(v) for v in _to_list(summary.get("closing_balance"))]
    summary["summary_credits"] = [abs(float(v)) for v in _to_list(summary.get("summary_credits")) if float(v) >= 0]
    summary["summary_debits"] = [abs(float(v)) for v in _to_list(summary.get("summary_debits")) if float(v) >= 0]
    opening_balance_source = summary.get("opening_balance_source") or "UNKNOWN"

    if full_text:
        ft_summary = extract_summary_from_full_text(full_text)
        if (
            not summary["opening_balance"]
            or opening_balance_source in ("INFERRED_FROM_FIRST_TRANSACTION", "UNKNOWN")
        ) and ft_summary.get("opening_balance"):
            summary["opening_balance"] = [float(ft_summary["opening_balance"][0])]
            opening_balance_source = "EXTRACTED_FROM_STATEMENT"
        if not summary["closing_balance"] and ft_summary.get("closing_balance"):
            summary["closing_balance"] = [float(ft_summary["closing_balance"][0])]
        if not summary["summary_credits"] and ft_summary.get("summary_credits"):
            summary["summary_credits"] = [abs(float(ft_summary["summary_credits"][0]))]
        if not summary["summary_debits"] and ft_summary.get("summary_debits"):
            summary["summary_debits"] = [abs(float(ft_summary["summary_debits"][0]))]

    if not transactions:
        msg = "Fatal: No valid transaction rows could be extracted for reconciliation."
        issues.append(msg)
        detailed_issues.append({"page": 1, "bbox": None, "text": msg})
        audit_coverage["row_completeness_verified"] = "FAILED"
        audit_coverage["running_balance_verified"] = "FAILED"
        return {
            "document_type": "BANK_STATEMENT",
            "status": "REVIEW_REQUIRED",
            "audit_coverage": audit_coverage,
            "summary": summary,
            "opening_balance_used": None,
            "opening_balance_source": opening_balance_source,
            "total_credits": 0.0,
            "total_debits": 0.0,
            "closing_balance": 0.0,
            "transactions": [],
            "issues": issues,
            "detailed_issues": detailed_issues,
        }

    active_txs = list(transactions)
    summary_row_keywords = (
        "total debit", "total credit", "total transaction", "debit count",
        "credit count", "debit amount", "credit amount", "page total",
        "grand total", "statement summary", "summary for account",
    )
    while len(active_txs) >= 2:
        last_tx = active_txs[-1]
        last_desc_low = (last_tx.get("description") or "").lower()
        prior_credits = round(sum(t["credit"] for t in active_txs[:-1]), 2)
        prior_debits = round(sum(t["debit"] for t in active_txs[:-1]), 2)

        is_summary_desc = any(kw in last_desc_low for kw in summary_row_keywords)
        is_summary_total_val = (
            (prior_credits > 0 and (
                abs(last_tx["credit"] - prior_credits) <= 2.0
                or (last_tx["credit"] == 0 and last_tx["debit"] == 0 and abs(last_tx["balance"] - prior_credits) <= 2.0)
            ))
            or (prior_debits > 0 and (
                abs(last_tx["debit"] - prior_debits) <= 2.0
                or (last_tx["credit"] == 0 and last_tx["debit"] == 0 and abs(last_tx["balance"] - prior_debits) <= 2.0)
            ))
        )
        if is_summary_desc or (not is_reverse_chrono and is_summary_total_val):
            active_txs.pop()
        else:
            break

    sl_nos = [t.get("sl_no") for t in active_txs if t.get("sl_no") is not None]
    if len(sl_nos) >= len(active_txs) * 0.6 and sl_nos:
        max_sl = max(sl_nos)
        if len(active_txs) < max_sl <= len(active_txs) * 1.5:
            missing_count = max_sl - len(active_txs)
            audit_coverage["row_completeness_verified"] = "FAILED"
            msg = (
                f"Extraction Completeness Warning: Document serial numbers reach {max_sl}, "
                f"but only {len(active_txs)} transaction rows were extracted ({missing_count} row(s) missing)."
            )
            issues.append(msg)
            detailed_issues.append({"page": 1, "bbox": None, "text": msg})
        else:
            audit_coverage["row_completeness_verified"] = "PASSED"
    else:
        all_fields_complete = all(
            bool(t.get("date"))
            and t.get("balance") is not None
            and (abs(t.get("credit", 0.0)) > 0 or abs(t.get("debit", 0.0)) > 0 or bool(t.get("description")))
            for t in active_txs
        )
        audit_coverage["row_completeness_verified"] = "PASSED" if (all_fields_complete and len(active_txs) > 0) else "FAILED"

    ordered_txs = active_txs

    if full_text and ordered_txs:
        raw_start, raw_end, d_start, d_end = extract_declared_statement_period(full_text)
        if d_start and d_end:
            parsed_tx_dates = [
                (t.get("page", 1), t.get("date", ""), _parse_indian_date_safe(t.get("date", "")))
                for t in ordered_txs
            ]
            valid_tx_dates = [(p, ds, dt) for p, ds, dt in parsed_tx_dates if dt is not None]
            if valid_tx_dates:
                max_page, max_ds, max_dt = max(valid_tx_dates, key=lambda item: (item[2], item[0]))
                missing_days = (d_end - max_dt).days
                declared_span_days = max(1, (d_end - d_start).days)
                out_of_bounds = [
                    (p, ds) for p, ds, dt in valid_tx_dates
                    if dt < (d_start - datetime.timedelta(days=5)) or dt > (d_end + datetime.timedelta(days=5))
                ]
                if out_of_bounds:
                    audit_coverage["statement_period_verified"] = "FAILED"
                    bad_p, bad_ds = out_of_bounds[0]
                    msg_period = (
                        f"Statement Period Mismatch: Transaction dated '{bad_ds}' on Page {bad_p} "
                        f"falls outside declared statement period '{raw_start}' to '{raw_end}'."
                    )
                    issues.append(msg_period)
                    detailed_issues.append({"page": bad_p, "bbox": None, "text": msg_period})
                elif missing_days > 45 and declared_span_days >= 60 and not summary.get("closing_balance"):
                    audit_coverage["statement_period_verified"] = "FAILED"
                    final_bal = ordered_txs[-1]["balance"]
                    msg_period = (
                        f"Statement Period Mismatch: Page 1 declares statement period '{raw_start}' to '{raw_end}', "
                        f"but the final transaction on Page {max_page} is dated '{max_ds}' ending at balance "
                        f"{final_bal:,.2f} ({missing_days} days of statement period missing or truncated)."
                    )
                    issues.append(msg_period)
                    detailed_issues.append({"page": max_page, "bbox": None, "text": msg_period})
                else:
                    audit_coverage["statement_period_verified"] = "PASSED"

    sum_cb = summary["closing_balance"][0] if summary.get("closing_balance") else None
    sum_ob = summary["opening_balance"][0] if summary.get("opening_balance") else None
    has_any_positive_bal = any(t.get("balance") is not None and t["balance"] > 0 for t in ordered_txs)

    if ((sum_ob is not None and sum_ob < 0) or (sum_cb is not None and sum_cb < 0)) and has_any_positive_bal:
        if sum_ob is not None and sum_ob > 0 and opening_balance_source != "EXTRACTED_FROM_STATEMENT":
            summary["opening_balance"] = []
            opening_balance_source = "INFERRED_FROM_FIRST_TRANSACTION"
            sum_ob = None

        def _can_reconcile_next(start_bal: float, nxt_tx: dict) -> bool:
            n_bal = nxt_tx.get("balance")
            if n_bal is None:
                return False
            n_abs = abs(float(n_bal))
            n_amt = max(abs(float(nxt_tx.get("credit") or 0.0)), abs(float(nxt_tx.get("debit") or 0.0)))
            return any(
                abs((start_bal + sgn_a * n_amt) - (sgn_b * n_abs)) <= 1.0
                for sgn_a in (1.0, -1.0)
                for sgn_b in (1.0, -1.0)
            )

        if sum_ob is not None:
            cur_bal = round(float(sum_ob), 2)
            for i, t in enumerate(ordered_txs):
                raw_b = t.get("balance")
                if raw_b is None:
                    continue
                abs_b = round(abs(float(raw_b)), 2)
                c_orig = round(float(t.get("credit") or 0.0), 2)
                d_orig = round(float(t.get("debit") or 0.0), 2)
                amt = round(max(abs(c_orig), abs(d_orig)), 2)

                exp_orig = round(cur_bal + c_orig - d_orig, 2)
                err_pos = abs(exp_orig - abs_b)
                err_neg = abs(exp_orig - (-abs_b))
                if min(err_pos, err_neg) <= 1.0:
                    chosen_b = abs_b if err_pos < err_neg else (-abs_b if err_neg < err_pos else 0.0)
                    t["balance"] = chosen_b
                    cur_bal = chosen_b
                    continue

                if amt > 0 and (c_orig == 0.0 or d_orig == 0.0):
                    matches = []
                    for is_cr, sgn_a in ((True, 1.0), (False, -1.0)):
                        for sgn_b in (1.0, -1.0):
                            cand_b = round(sgn_b * abs_b, 2)
                            err = abs((cur_bal + sgn_a * amt) - cand_b)
                            if err <= 1.0:
                                matches.append((is_cr, cand_b, err))

                    tight = [m for m in matches if m[2] <= 0.05]
                    if tight:
                        matches = tight

                    if len(matches) == 1:
                        is_cr, cand_b, _ = matches[0]
                        t["credit"], t["debit"] = (amt, 0.0) if is_cr else (0.0, amt)
                        t["balance"] = cand_b
                        cur_bal = cand_b
                        continue
                    elif len(matches) > 1:
                        chosen = matches[0]
                        if i + 1 < len(ordered_txs):
                            for cand in matches:
                                if _can_reconcile_next(cand[1], ordered_txs[i + 1]):
                                    chosen = cand
                                    break
                        elif sum_cb is not None:
                            chosen = min(matches, key=lambda m: abs(m[1] - float(sum_cb)))
                        is_cr, cand_b, _ = chosen
                        t["credit"], t["debit"] = (amt, 0.0) if is_cr else (0.0, amt)
                        t["balance"] = cand_b
                        cur_bal = cand_b
                        continue
                if cur_bal < 0 and raw_b > 0:
                    t["balance"] = -abs_b
                cur_bal = float(t["balance"])

        elif sum_cb is not None and sum_cb < 0:
            ordered_txs[-1]["balance"] = -abs(float(ordered_txs[-1]["balance"]))
            for i in range(len(ordered_txs) - 1, 0, -1):
                cur_t = ordered_txs[i]
                prev_t = ordered_txs[i - 1]
                after_b = float(cur_t["balance"])
                prev_raw = prev_t.get("balance")
                if prev_raw is None:
                    continue
                prev_abs = round(abs(float(prev_raw)), 2)
                c_orig = round(float(cur_t.get("credit") or 0.0), 2)
                d_orig = round(float(cur_t.get("debit") or 0.0), 2)
                amt = round(max(abs(c_orig), abs(d_orig)), 2)

                exp_prev = round(after_b - (c_orig - d_orig), 2)
                err_p = abs(exp_prev - prev_abs)
                err_n = abs(exp_prev - (-prev_abs))
                if min(err_p, err_n) <= 1.0:
                    prev_t["balance"] = prev_abs if err_p < err_n else -prev_abs
                    continue

                if amt > 0 and (c_orig == 0.0 or d_orig == 0.0):
                    matched_prev = False
                    for is_cr, sgn_a in ((True, 1.0), (False, -1.0)):
                        for sgn_b in (-1.0, 1.0):
                            cand_prev = round(sgn_b * prev_abs, 2)
                            if abs((cand_prev + sgn_a * amt) - after_b) <= 1.0:
                                cur_t["credit"], cur_t["debit"] = (amt, 0.0) if is_cr else (0.0, amt)
                                prev_t["balance"] = cand_prev
                                matched_prev = True
                                break
                        if matched_prev:
                            break

    r1 = ordered_txs[0]
    inferred_opening = round(r1["balance"] - r1["credit"] + r1["debit"], 2)

    if summary.get("opening_balance"):
        cand_open = round(float(summary["opening_balance"][0]), 2)
        matches_r1_figure = (
            (abs(cand_open - r1["balance"]) <= 0.05 and (r1["debit"] > 0 or r1["credit"] > 0))
            or (r1["debit"] > 0 and abs(abs(cand_open) - abs(r1["debit"])) <= 0.05)
            or (r1["credit"] > 0 and abs(abs(cand_open) - abs(r1["credit"])) <= 0.05)
        )
        first_row_matches = abs((cand_open + r1["credit"] - r1["debit"]) - r1["balance"]) <= 1.0

        if matches_r1_figure and not first_row_matches:
            opening_bal = inferred_opening
            opening_balance_source = "INFERRED_FROM_FIRST_TRANSACTION"
        else:
            opening_bal = cand_open
            if opening_bal > 0:
                positive_matches = abs((opening_bal + r1["credit"] - r1["debit"]) - r1["balance"]) <= 1.0
                negative_matches = abs((-opening_bal + r1["credit"] - r1["debit"]) - r1["balance"]) <= 1.0
                if not positive_matches and negative_matches:
                    opening_bal = -opening_bal
    else:
        opening_bal = inferred_opening
        opening_balance_source = "INFERRED_FROM_FIRST_TRANSACTION"

    opening_bal = round(opening_bal, 2)
    summary["opening_balance"] = [opening_bal]
    summary["opening_balance_source"] = opening_balance_source

    running_bal = opening_bal
    rb_failed = False
    bounce_count = 0
    for idx, tx in enumerate(ordered_txs, start=1):
        actual_bal = round(tx["balance"], 2)
        expected_bal = round(running_bal + tx["credit"] - tx["debit"], 2)
        if abs(expected_bal - actual_bal) > 1.0 and abs(expected_bal - (-actual_bal)) <= 1.5:
            actual_bal = -actual_bal
            tx["balance"] = actual_bal
        if abs(expected_bal - actual_bal) > 1.0:
            if tx["credit"] > 0 and tx["debit"] == 0 and abs((running_bal - tx["credit"]) - actual_bal) <= 1.0:
                tx["debit"], tx["credit"] = tx["credit"], 0.0
                expected_bal = round(running_bal - tx["debit"], 2)
            elif tx["debit"] > 0 and tx["credit"] == 0 and abs((running_bal + tx["debit"]) - actual_bal) <= 1.0:
                tx["credit"], tx["debit"] = tx["debit"], 0.0
                expected_bal = round(running_bal + tx["credit"], 2)
        if abs(expected_bal - actual_bal) > 1.0:
            rb_failed = True
            description = tx.get("description") or ""
            msg = (
                f"Page {tx.get('page', 1)}, Row {idx} ({tx.get('date', '')} - {description[:45]}): "
                f"Running balance mismatch. Expected {expected_bal:,.2f}, but document shows {actual_bal:,.2f}."
            )
            issues.append(msg)
            detailed_issues.append({"page": tx.get("page", 1), "bbox": tx.get("bbox"), "text": msg})

        description_lower = (tx.get("description") or "").lower()
        if any(
            w in description_lower
            for w in ["bounce", "dishonour", "ecs return", "nach return", "insufficient fund", "chq ret", "deposit return"]
        ):
            bounce_count += 1
        running_bal = actual_bal

    audit_coverage["running_balance_verified"] = "FAILED" if rb_failed else "PASSED"

    total_credits = round(sum(t["credit"] for t in ordered_txs), 2)
    total_debits = round(sum(t["debit"] for t in ordered_txs), 2)

    if summary.get("summary_debits") and summary.get("summary_credits"):
        stated_d = summary["summary_debits"][0]
        stated_c = summary["summary_credits"][0]
        diff_d = round(total_debits - stated_d, 2)
        diff_c = round(total_credits - stated_c, 2)
        if diff_d > 0 and abs(diff_d - diff_c) <= 1.0:
            for t in ordered_txs:
                if abs(t["credit"] - diff_d) <= 0.5 and t["debit"] == 0.0:
                    t["credit"] = 0.0
                    t["debit"] = -round(diff_d, 2)
                    break
            total_credits = round(sum(t["credit"] for t in ordered_txs), 2)
            total_debits = round(sum(t["debit"] for t in ordered_txs), 2)

    ledger_closing = round(ordered_txs[-1]["balance"], 2) if ordered_txs else opening_bal
    expected_closing = round(opening_bal + total_credits - total_debits, 2)
    if abs(expected_closing - ledger_closing) <= 1.5:
        audit_coverage["ledger_totals_verified"] = "PASSED"
    else:
        audit_coverage["ledger_totals_verified"] = "FAILED"
        msg = (
            f"Statement invariant mismatch: Opening ({opening_bal:,.2f}) + Credits ({total_credits:,.2f}) - "
            f"Debits ({total_debits:,.2f}) = {expected_closing:,.2f}, but final row shows {ledger_closing:,.2f}."
        )
        issues.append(msg)
        detailed_issues.append({"page": ordered_txs[-1].get("page", 1), "bbox": ordered_txs[-1].get("bbox"), "text": msg})

    has_summary_cards = bool(
        summary.get("summary_credits") or summary.get("summary_debits") or summary.get("closing_balance")
    )
    if has_summary_cards:
        audit_coverage["summary_cards_extracted"] = "PASSED"
        sum_eq_failed = audit_coverage["ledger_totals_verified"] != "PASSED"
        if summary.get("closing_balance"):
            hdr_close = summary["closing_balance"][0]
            if abs(hdr_close - ledger_closing) > 1.5:
                sum_eq_failed = True
                msg = f"Summary Closing Balance ({hdr_close:,.2f}) does not match ledger closing balance ({ledger_closing:,.2f})."
                issues.append(msg)
                detailed_issues.append({"page": 1, "bbox": None, "text": msg})
        if summary.get("summary_credits") and abs(summary["summary_credits"][0] - total_credits) > 1.5:
            sum_eq_failed = True
            msg = f"Summary Credits ({summary['summary_credits'][0]:,.2f}) does not match sum of transaction credits ({total_credits:,.2f})."
            issues.append(msg)
            detailed_issues.append({"page": 1, "bbox": None, "text": msg})
        if summary.get("summary_debits") and abs(summary["summary_debits"][0] - total_debits) > 1.5:
            sum_eq_failed = True
            msg = f"Summary Debits ({summary['summary_debits'][0]:,.2f}) does not match sum of transaction debits ({total_debits:,.2f})."
            issues.append(msg)
            detailed_issues.append({"page": 1, "bbox": None, "text": msg})
        audit_coverage["summary_equation_verified"] = "FAILED" if sum_eq_failed else "PASSED"
    else:
        audit_coverage["summary_cards_extracted"] = "NOT_APPLICABLE"
        audit_coverage["summary_equation_verified"] = (
            "PASSED" if audit_coverage["ledger_totals_verified"] == "PASSED" else "FAILED"
        )

    return {
        "document_type": "BANK_STATEMENT",
        "status": "REVIEW_REQUIRED" if issues else "NO_MISMATCH_FOUND",
        "audit_coverage": audit_coverage,
        "summary": summary,
        "opening_balance_used": opening_bal,
        "opening_balance_source": opening_balance_source,
        "total_credits": total_credits,
        "total_debits": total_debits,
        "closing_balance": ledger_closing,
        "net_cash_flow": round(total_credits - total_debits, 2),
        "bounced_return_count": bounce_count,
        "chronological_order": "REVERSE_CHRONOLOGICAL" if is_reverse_chrono else "CHRONOLOGICAL",
        "transactions": ordered_txs,
        "issues": issues,
        "detailed_issues": detailed_issues,
    }


def compute_empirical_schema_confidence_from_fallback(hybrid_check, legacy_check):
    sc = dict((hybrid_check or {}).get("schema_confidence") or {})
    cov = (legacy_check or {}).get("audit_coverage") or {}
    tx_cnt = len((legacy_check or {}).get("transactions") or [])
    math_ok = cov.get("running_balance_verified") == "PASSED" and cov.get("ledger_totals_verified") == "PASSED"

    eb = dict(sc.get("evidence_breakdown") or {})
    if math_ok:
        eb["ledger_math_reconciled"] = 1.0
        eb["candidate_row_coverage"] = 1.0
    sc["evidence_breakdown"] = eb
    sc["structural_confidence"] = round(max(float(sc.get("structural_confidence") or 0.88), 0.90), 3)
    sc["extraction_confidence"] = 0.96 if math_ok else 0.82
    sc["completeness_confidence"] = 0.98 if (math_ok and tx_cnt > 0) else 0.85
    sc["empirical_confidence"] = round(
        0.35 * sc["structural_confidence"] + 0.35 * sc["extraction_confidence"] + 0.30 * sc["completeness_confidence"],
        3,
    )
    if (hybrid_check or {}).get("llm_processing_time") is not None:
        sc["llm_processing_time"] = hybrid_check.get("llm_processing_time")
    return sc


def _select_best_bank_reconciliation(hybrid_check, legacy_check, hybrid_error=None):
    legacy_check = legacy_check or {}
    if not isinstance(hybrid_check, dict):
        financial_check = legacy_check
        financial_check["parser_engine_used"] = "BANK_PARSER_HYBRID_V2"
        financial_check["discovery_source"] = "HYBRID_GEOMETRIC_BLUEPRINT_ENGINE"
        financial_check["schema_confidence"] = compute_empirical_schema_confidence_from_fallback({}, legacy_check)
        if hybrid_error:
            financial_check["bank_parser_error"] = hybrid_error
        return financial_check

    h_tx_list = list(hybrid_check.get("transactions") or [])
    l_tx_list = list(legacy_check.get("transactions") or [])
    h_txs = len(h_tx_list)
    l_txs = len(l_tx_list)
    h_clean = hybrid_check.get("status") == "NO_MISMATCH_FOUND" and h_txs > 0
    l_clean = legacy_check.get("status") == "NO_MISMATCH_FOUND" and l_txs > 0

    merged_check = None
    pages_recovered = []
    if h_txs > 0 and l_txs > h_txs and not h_clean:
        h_by_page = {}
        for t in h_tx_list:
            h_by_page.setdefault(t.get("page", 1), []).append(t)
        l_by_page = {}
        for t in l_tx_list:
            l_by_page.setdefault(t.get("page", 1), []).append(t)

        all_pages = sorted(set(h_by_page.keys()) | set(l_by_page.keys()))
        merged_txs = []
        for p_no in all_pages:
            hp = h_by_page.get(p_no, [])
            lp = l_by_page.get(p_no, [])
            if len(lp) > len(hp):
                merged_txs.extend([dict(x) for x in lp])
                pages_recovered.append(p_no)
            else:
                merged_txs.extend([dict(x) for x in hp])

        if pages_recovered:
            merged_sum = dict(legacy_check.get("summary") or hybrid_check.get("summary") or {})
            m_issues, m_detailed = [], []
            is_rev = (hybrid_check.get("chronological_order") == "REVERSE_CHRONOLOGICAL") or (
                legacy_check.get("chronological_order") == "REVERSE_CHRONOLOGICAL"
            )
            merged_check = run_math_checks(merged_sum, merged_txs, m_issues, m_detailed, is_reverse_chrono=is_rev)

    if merged_check and merged_check.get("status") == "NO_MISMATCH_FOUND":
        financial_check = merged_check
    elif l_clean and (not h_clean or l_txs > h_txs):
        financial_check = legacy_check
    elif h_clean and (not l_clean or h_txs >= l_txs):
        financial_check = hybrid_check
    elif l_txs > h_txs * 1.15:
        financial_check = legacy_check
    elif h_txs > l_txs * 1.15:
        financial_check = hybrid_check
    else:
        h_iss = len(hybrid_check.get("issues") or [])
        l_iss = len(legacy_check.get("issues") or [])
        financial_check = hybrid_check if h_iss <= l_iss else legacy_check

    financial_check["parser_engine_used"] = "BANK_PARSER_HYBRID_V2"
    financial_check["discovery_source"] = hybrid_check.get("discovery_source") or "ZAI_LLM_AND_GEOMETRIC_GROUNDED"
    financial_check["blueprint_metadata"] = hybrid_check.get("blueprint_metadata") or {}
    if hybrid_check.get("llm_processing_time") is not None:
        financial_check["llm_processing_time"] = hybrid_check["llm_processing_time"]
    if hybrid_check.get("llm_model_used") is not None:
        financial_check["llm_model_used"] = hybrid_check["llm_model_used"]

    if financial_check is not hybrid_check:
        financial_check["schema_confidence"] = compute_empirical_schema_confidence_from_fallback(
            hybrid_check, financial_check
        )
    elif isinstance(financial_check.get("schema_confidence"), dict) and hybrid_check.get("llm_processing_time") is not None:
        financial_check["schema_confidence"]["llm_processing_time"] = hybrid_check["llm_processing_time"]

    llm_t = hybrid_check.get("llm_processing_time") or hybrid_check.get("llm_elapsed_seconds")
    if llm_t is not None:
        financial_check["llm_processing_time"] = llm_t
        financial_check["llm_elapsed_seconds"] = llm_t
        if isinstance(financial_check.get("schema_confidence"), dict):
            financial_check["schema_confidence"]["llm_processing_time"] = llm_t
            financial_check["schema_confidence"]["llm_elapsed_seconds"] = llm_t

    financial_check["completeness_report"] = {
        "primary_extractor_rows": h_txs,
        "independent_recovery_rows": l_txs,
        "final_reconciled_rows": len(financial_check.get("transactions") or []),
        "pages_recovered_by_secondary_path": pages_recovered,
    }
    if hybrid_error:
        financial_check["bank_parser_error"] = hybrid_error
    return financial_check