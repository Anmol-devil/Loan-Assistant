from core.money_utils import group_into_rows, parse_amount


def reconcile_salary_slip_spans(page_spans, y_tolerance=14.0):
    issues = []
    earnings_items = []
    deductions_items = []
    gross_earnings = None
    total_deductions = None
    net_pay = None

    mid_x = 500.0
    for s in page_spans:
        if "deduction" in s["text"].lower() and s["cx"] > 200:
            mid_x = s["bbox"][0] - 20
            break

    net_anchor = None
    for s in page_spans:
        txt = s["text"].lower()
        if any(k in txt for k in ["net pay", "take home", "net salary"]):
            net_anchor = s
            break

    used_net_span_ids = set()
    if net_anchor:
        used_net_span_ids.add(id(net_anchor))
        net_candidates = []
        for s in page_spans:
            val = parse_amount(s["text"])
            if val is not None:
                dy = s["cy"] - net_anchor["cy"]
                if -20.0 <= dy <= 60.0 and s["cx"] > net_anchor["bbox"][0]:
                    dist = ((s["cx"] - net_anchor["cx"]) ** 2 + dy ** 2) ** 0.5
                    net_candidates.append((dist, val, id(s)))
        if net_candidates:
            net_candidates.sort(key=lambda x: x[0])
            net_pay = net_candidates[0][1]
            used_net_span_ids.add(net_candidates[0][2])

    rows = group_into_rows(page_spans, y_tolerance=y_tolerance)
    for row in rows:
        row_text = " ".join(s["text"].lower() for s in row)
        if "earnings" in row_text and "deductions" in row_text and "gross" not in row_text:
            continue
        if any(k in row_text for k in ["net pay", "take home", "net salary"]):
            continue

        if "gross" in row_text or "total deduction" in row_text:
            for s in row:
                val = parse_amount(s["text"])
                if val is not None:
                    if s["cx"] < mid_x:
                        gross_earnings = val
                    else:
                        total_deductions = val
            continue

        left_spans = [s for s in row if s["cx"] < mid_x and id(s) not in used_net_span_ids]
        right_spans = [s for s in row if s["cx"] >= mid_x and id(s) not in used_net_span_ids]

        left_vals = [parse_amount(s["text"]) for s in left_spans if parse_amount(s["text"]) is not None]
        left_labels = [s["text"] for s in left_spans if parse_amount(s["text"]) is None]
        if left_vals and left_labels:
            earnings_items.append({"name": " ".join(left_labels), "amount": left_vals[-1]})

        right_vals = [parse_amount(s["text"]) for s in right_spans if parse_amount(s["text"]) is not None]
        right_labels = [s["text"] for s in right_spans if parse_amount(s["text"]) is None]
        if right_vals and right_labels:
            deductions_items.append({"name": " ".join(right_labels), "amount": right_vals[-1]})

    if net_pay is None:
        max_y = max(s["cy"] for s in page_spans) if page_spans else 0
        bottom_spans = [s for s in page_spans if s["cy"] > max_y - 120 and parse_amount(s["text"]) is not None]
        if bottom_spans:
            net_pay = parse_amount(bottom_spans[-1]["text"])

    audit_coverage = {
        "earnings_extracted": len(earnings_items) > 0,
        "deductions_extracted": len(deductions_items) > 0,
        "gross_and_net_extracted": (gross_earnings is not None and total_deductions is not None and net_pay is not None),
        "net_pay_equation_verified": False,
    }

    if not audit_coverage["gross_and_net_extracted"]:
        issues.append(
            f"Extraction Warning: Missing salary summary totals "
            f"(Gross: {gross_earnings}, Deductions: {total_deductions}, Net Pay: {net_pay})."
        )
    else:
        calc_earn = round(sum(i["amount"] for i in earnings_items), 2)
        calc_ded = round(sum(i["amount"] for i in deductions_items), 2)

        if earnings_items and abs(calc_earn - gross_earnings) > 0.5:
            issues.append(f"Earnings Breakdown Mismatch: Sum of earnings ({calc_earn}) != Gross Earnings ({gross_earnings}).")

        if deductions_items and abs(calc_ded - total_deductions) > 0.5:
            issues.append(f"Deductions Breakdown Mismatch: Sum of deductions ({calc_ded}) != Total Deductions ({total_deductions}).")

        expected_net = round(gross_earnings - total_deductions, 2)
        if abs(expected_net - net_pay) > 0.5:
            issues.append(
                f"Salary Slip Math Mismatch: Gross ({gross_earnings}) - Deductions ({total_deductions}) "
                f"= {expected_net}, but Net Pay shows {net_pay}."
            )
        else:
            audit_coverage["net_pay_equation_verified"] = True

    status = (
        "REVIEW_REQUIRED"
        if issues
        else ("NO_MISMATCH_FOUND" if all(audit_coverage.values()) else "PARTIAL_CHECK_CLEAN")
    )

    return {
        "document_type": "SALARY_SLIP",
        "status": status,
        "audit_coverage": audit_coverage,
        "gross_earnings": gross_earnings,
        "total_deductions": total_deductions,
        "net_pay": net_pay,
        "earnings_breakdown": earnings_items,
        "deductions_breakdown": deductions_items,
        "issues": issues,
    }