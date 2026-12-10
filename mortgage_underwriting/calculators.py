"""Deterministic underwriting calculators: DTI, LTV, reserves, housing ratio, credit policy, large deposits and total debt."""

from typing import Any, Dict, List
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Utility Tools for Underwriting Calculations
# Plain Python functions with explicit type hints and docstrings.
# Part E registers these directly on the MCP server, which turns the type hints
# into the tools' JSON schemas - so the signature below IS the tool contract.

def calculate_dti_ratio(monthly_debt: float, monthly_income: float) -> str:
    """Calculate the back-end Debt-to-Income ratio (policy 2.6).

    Args:
        monthly_debt: Existing monthly debt obligations PLUS the proposed housing payment
        monthly_income: Qualifying monthly gross income

    Returns:
        Formatted DTI ratio result
    """
    if monthly_income <= 0:
        return "Error: Monthly income must be greater than 0"

    dti = (monthly_debt / monthly_income) * 100
    status = "Acceptable" if dti <= 43 else "High" if dti <= 50 else "Excessive"

    return (f"DTI Ratio: {round(dti, 2)}% ({status}) - "
            f"Debt: ${monthly_debt:,.2f}, Income: ${monthly_income:,.2f}")


def calculate_ltv_ratio(loan_amount: float, property_value: float) -> str:
    """Calculate Loan-to-Value ratio.

    Args:
        loan_amount: The loan amount requested
        property_value: Value the LTV is measured against (the LOWER of purchase
            price and appraised value, which is the basis this notebook uses)

    Returns:
        Formatted LTV ratio result
    """
    if property_value <= 0:
        return "Error: Property value must be greater than 0"

    ltv = (loan_amount / property_value) * 100
    status = ("Excellent" if ltv <= 80 else "Good" if ltv <= 90
              else "High" if ltv <= 97 else "Excessive")

    return (f"LTV Ratio: {round(ltv, 2)}% ({status}) - "
            f"Loan: ${loan_amount:,.2f}, Value: ${property_value:,.2f}")


def calculate_reserves(liquid_assets: float, monthly_payment: float,
                       required_months: int = 2, cash_to_close: float = 0.0) -> str:
    """Calculate POST-CLOSING reserve coverage in months of PITI (policy 3.1).

    Policy 3.1 defines reserves as the liquid assets remaining *after* closing, so the
    cash the borrower must bring to the table (down payment + closing costs) is deducted
    before the coverage is counted. A borrower who cannot fund closing has no reserves at
    all, however large the balance looked beforehand.

    Only checking and savings are counted. Retirement balances are excluded here: policy
    3.5 allows them at 60-70% of value, and this notebook takes the conservative view.

    Args:
        liquid_assets: Verified liquid assets before closing (checking + savings)
        monthly_payment: Monthly PITI payment
        required_months: Months of PITI this risk profile must hold (policy 3.1)
        cash_to_close: Down payment plus closing costs, deducted before counting reserves

    Returns:
        Formatted post-closing reserves analysis
    """
    if monthly_payment <= 0:
        return "Error: Monthly payment must be greater than 0"

    remaining = liquid_assets - cash_to_close
    required_amount = monthly_payment * required_months

    if remaining < 0:
        return (f"Reserves: INSUFFICIENT - borrower cannot fund closing. Liquid assets of "
                f"${liquid_assets:,.2f} fall ${abs(remaining):,.2f} short of the "
                f"${cash_to_close:,.2f} cash required to close, leaving no reserves.")

    months_coverage = remaining / monthly_payment
    status = "Adequate" if months_coverage >= required_months else "Insufficient"
    result = (f"Reserves: {round(months_coverage, 1)} months post-closing coverage ({status}) - "
              f"Liquid: ${liquid_assets:,.2f}, Cash to close: ${cash_to_close:,.2f}, "
              f"Remaining: ${remaining:,.2f}, Required: ${required_amount:,.2f} "
              f"({required_months} months PITI)")
    shortfall = required_amount - remaining
    if shortfall > 0:
        result += f", Shortfall: ${shortfall:,.2f}"
    return result


def calculate_housing_expense_ratio(monthly_payment: float, monthly_income: float) -> str:
    """Calculate housing expense ratio (front-end ratio, policy 2.6).

    Args:
        monthly_payment: Monthly PITI payment
        monthly_income: Qualifying monthly gross income

    Returns:
        Formatted housing expense ratio
    """
    if monthly_income <= 0:
        return "Error: Monthly income must be greater than 0"

    ratio = (monthly_payment / monthly_income) * 100
    status = "Acceptable" if ratio <= 28 else "Elevated" if ratio <= 35 else "High"

    return (f"Housing Ratio: {round(ratio, 2)}% ({status}) - "
            f"Payment: ${monthly_payment:,.2f}, Income: ${monthly_income:,.2f}")


def check_credit_score_policy(credit_score: int) -> str:
    """Check if a credit score meets policy requirements.

    Args:
        credit_score: Borrower's credit score

    Returns:
        Policy compliance result with the applicable tier
    """
    if credit_score >= 740:
        tier, rate_adjustment = "Excellent", "Best rates available"
    elif credit_score >= 700:
        tier, rate_adjustment = "Very Good", "Favorable rates"
    elif credit_score >= 660:
        tier, rate_adjustment = "Good", "Standard rates"
    elif credit_score >= 620:
        tier, rate_adjustment = "Fair", "Higher rates, may require compensating factors"
    else:
        tier, rate_adjustment = "Below Minimum", "Does not meet conventional loan requirements"

    return f"Credit Score: {credit_score} - Tier: {tier} - {rate_adjustment}"


def check_large_deposits(deposits: List[Dict[str, Any]], monthly_income: float) -> str:
    """Identify deposits requiring sourcing documentation (policy 3.3).

    Policy 3.3 sets the threshold at $1,000 OR 25% of monthly income, whichever is LESS,
    and applies it to deposits *exceeding* that amount. It also accepts payroll deposits
    that match the paystubs, so each qualifying deposit is placed in one of three groups
    using its description rather than all being reported as unsourced.

    Args:
        deposits: Recent deposits, e.g.
            [{"amount": 22000.0, "date": "2024-12-15", "description": "Annual bonus"}]
        monthly_income: Qualifying monthly gross income, for the 25% half of the threshold

    Returns:
        Deposits grouped into payroll, explained and unsourced
    """
    threshold = min(1000.0, monthly_income * 0.25)
    payroll_terms = ("salary", "payroll", "wage", "paycheck", "direct deposit")
    explained_terms = ("bonus", "commission", "tax refund", "transfer", "sale of",
                       "gift", "client payment", "dividend")

    payroll: List[str] = []
    explained: List[str] = []
    unsourced: List[str] = []

    for dep in deposits:
        amount = dep.get("amount", 0)
        if amount <= threshold:                       # policy says "exceeding", so > not >=
            continue
        description = str(dep.get("description", "")).strip()
        entry = (f"${amount:,.2f} on {dep.get('date', 'Unknown')} - "
                 f"{description or 'no description provided'}")
        text = description.lower()
        if any(term in text for term in payroll_terms):
            payroll.append(entry)
        elif any(term in text for term in explained_terms):
            explained.append(entry)
        else:
            unsourced.append(entry)

    total = len(payroll) + len(explained) + len(unsourced)
    if total == 0:
        return (f"No deposits exceed the ${threshold:,.2f} threshold (policy 3.3) - "
                "no sourcing documentation required.")

    lines = [f"Found {total} deposit(s) above the ${threshold:,.2f} threshold (policy 3.3); "
             f"{len(unsourced)} still unsourced:"]
    for label, group, note in (
        ("PAYROLL", payroll, "acceptable - verify against paystubs and the employment verification"),
        ("EXPLAINED", explained, "explanation on file - obtain the supporting evidence"),
        ("UNSOURCED", unsourced, "SOURCING DOCUMENTATION REQUIRED before closing"),
    ):
        if group:
            lines.append(f"  {label} ({len(group)}) - {note}:")
            lines.extend(f"    - {item}" for item in group)
    return "\n".join(lines)


def calculate_total_debt_obligations(debts: Dict[str, float], proposed_payment: float) -> str:
    """Calculate total monthly debt obligations including the proposed loan payment.

    Args:
        debts: Monthly payments by debt name, e.g. {"car_loan": 1200.0}
        proposed_payment: Proposed monthly loan payment

    Returns:
        Total debt calculation with a per-debt breakdown
    """
    current_debt = sum(debts.values())
    breakdown = "\n".join(f"  - {k}: ${v:,.2f}" for k, v in debts.items())

    return (f"Total Monthly Obligations: ${current_debt + proposed_payment:,.2f}\n"
            f"Current Debt: ${current_debt:,.2f}\n{breakdown}\n"
            f"Proposed Payment: ${proposed_payment:,.2f}")


# The 7 calculators, in one list. Part E registers exactly this list on the MCP server.
calculator_tools = [
    calculate_dti_ratio,
    calculate_ltv_ratio,
    calculate_reserves,
    calculate_housing_expense_ratio,
    check_credit_score_policy,
    check_large_deposits,
    calculate_total_debt_obligations,
]

# Some records carry a pre-computed summary key alongside the individual debts.
# Summing it with the components would double-count, so it is excluded here.
DEBT_SUMMARY_KEYS = {"total_monthly_debt", "total_debt", "monthly_debt_total"}


def monthly_debt_payments(debts: Dict[str, float]) -> Dict[str, float]:
    """Return only the individual monthly debt payments (no pre-computed totals)."""
    return {k: v for k, v in debts.items() if k not in DEBT_SUMMARY_KEYS}


print("✅ Calculator tools created!")
for fn in calculator_tools:
    print(f"  • {fn.__name__}")


# Report labels, derived from the same bands the calculators above use,
# so a printed verdict can never contradict the number next to it.
def rate_dti(dti_pct: float) -> str:
    return "Within limits" if dti_pct <= 43 else "High" if dti_pct <= 50 else "Excessive"


def rate_ltv(ltv_pct: float) -> str:
    return ("Excellent" if ltv_pct <= 80 else "Good" if ltv_pct <= 90
            else "High" if ltv_pct <= 97 else "Excessive")


def rate_credit(score: int) -> str:
    return ("Excellent" if score >= 740 else "Very Good" if score >= 700
            else "Good" if score >= 660 else "Fair" if score >= 620 else "Below Minimum (620)")


def rate_down_payment(down_payment: float, purchase_price: float) -> str:
    pct = (down_payment / purchase_price * 100) if purchase_price else 0
    return f"{pct:.1f}% - " + ("Strong" if pct >= 20 else "Standard" if pct >= 10 else "Low")


# ---------------------------------------------------------------------------
# One definition of every headline figure
# ---------------------------------------------------------------------------
# The agents, the detailed run cells, the final reports and the evaluation all read
# their numbers from case_metrics(), so no two places in this notebook can print a
# different DTI, LTV or reserve figure for the same application.

def qualifying_monthly_income(app: Dict[str, Any]) -> Dict[str, Any]:
    """Monthly income that may be used to qualify the borrower (policy 2.4).

    Base employment income always counts. Bonus income counts only when it has a
    two-year history AND the employer has confirmed it is likely to continue; a
    declining trend is taken at the lower (most recent) year rather than averaged.

    Returns:
        {"base", "bonus", "total", "note"} - the note explains the bonus treatment
    """
    employment = app.get("employment", {})
    details = employment.get("income_details", {})
    base = float(employment.get("monthly_income", 0) or 0)
    prior_year = float(details.get("bonus_2023", 0) or 0)
    recent_year = float(details.get("bonus_2024", 0) or 0)

    def result(bonus: float, note: str) -> Dict[str, Any]:
        return {"base": base, "bonus": bonus, "total": base + bonus, "note": note}

    if not details:
        return result(0.0, "No variable income on file - base employment income only.")
    if prior_year <= 0 or recent_year <= 0:
        return result(0.0, "Bonus EXCLUDED (policy 2.4): a two-year history of bonus income "
                           "is required and only one year is documented.")
    if not details.get("bonus_stable"):
        return result(0.0, "Bonus EXCLUDED (policy 2.4): the employer has not confirmed the "
                           "bonus is likely to continue.")

    if recent_year < prior_year:                       # declining trend: use the lower year
        annual, basis = recent_year, "most recent year (declining trend)"
    else:
        annual, basis = (prior_year + recent_year) / 2, "2-year average"
    bonus = annual / 12
    return result(bonus, f"Bonus INCLUDED (policy 2.4): {basis} of ${prior_year:,.0f} and "
                         f"${recent_year:,.0f} = ${bonus:,.2f} per month.")


def required_reserve_months(app: Dict[str, Any], back_end_dti: float) -> Dict[str, Any]:
    """Months of PITI reserves this profile must hold (policy 3.1).

    Policy 3.1 sets 2 months for a conventional primary residence and calls for
    additional reserves on higher-risk profiles, so the requirement is derived from
    the file rather than fixed at 2 for every applicant.
    """
    reasons = []
    if app.get("credit_score", 0) < 660:
        reasons.append("credit score below 660")
    if back_end_dti > 43:
        reasons.append("back-end DTI above 43%")
    if "self" in str(app.get("employment", {}).get("type", "")).lower():
        reasons.append("self-employed income")
    if float(app.get("employment", {}).get("years", 0) or 0) < 2:
        reasons.append("under 2 years in the current position")
    return {"months": 6 if reasons else 2, "reasons": reasons}


def dti_compensating_factors(back_end_dti: float, credit_score: int, reserve_months: float,
                             down_payment_pct: float, required: int = 2) -> str:
    """Apply policy 2.6's compensating-factor allowance for DTI between 43% and 50%.

    Policy 2.6 lists the qualifying factors but does not say how many are needed, so
    this notebook states its own rule - at least `required` of them - rather than
    leaving the judgement to the model.
    """
    if back_end_dti <= 43:
        return "Within the 43% conventional back-end limit (policy 2.6)."
    if back_end_dti > 50:
        return (f"{back_end_dti:.1f}% exceeds the 50% maximum in policy 2.6 - no combination "
                "of compensating factors can bring it inside the limit.")

    present = [name for ok, name in (
        (credit_score >= 720, "excellent credit (720+)"),
        (reserve_months >= 12, "12+ months post-closing reserves"),
        (down_payment_pct >= 25, "25%+ down payment"),
    ) if ok]
    verdict = "ALLOWED" if len(present) >= required else "NOT allowed"
    return (f"{back_end_dti:.1f}% sits in the 43-50% compensating-factor band (policy 2.6): "
            f"{len(present)} of {required} required factor(s) present "
            f"{present or '[none]'} - exception {verdict}.")


def case_metrics(app: Dict[str, Any]) -> Dict[str, Any]:
    """Every headline figure for one application, computed once from the record."""
    employment = app.get("employment", {})
    loan = app.get("loan", {})
    prop = app.get("property", {})
    assets = app.get("assets", {})

    income = qualifying_monthly_income(app)
    qualifying_income = income["total"]

    debts = monthly_debt_payments(app.get("debts", {}))
    existing_debt = sum(debts.values())
    piti = float(loan.get("estimated_payment", loan.get("monthly_piti", 0)) or 0)

    back_end_dti = ((existing_debt + piti) / qualifying_income * 100) if qualifying_income else 0.0
    front_end_ratio = (piti / qualifying_income * 100) if qualifying_income else 0.0

    purchase_price = float(prop.get("purchase_price", 0) or 0)
    appraised_value = float(prop.get("appraised_value", 0) or 0)
    # LTV is measured against the LOWER of purchase price and appraised value - the
    # standard basis when an appraisal comes in below contract. Policy 4.3 caps the result.
    candidates = [v for v in (purchase_price, appraised_value) if v > 0]
    ltv_basis = min(candidates) if candidates else 0.0
    loan_amount = float(loan.get("amount", 0) or 0)
    ltv = (loan_amount / ltv_basis * 100) if ltv_basis else 0.0

    down_payment = float(loan.get("down_payment", 0) or 0)
    closing_costs = float(loan.get("closing_costs", 0) or 0)
    cash_to_close = down_payment + closing_costs
    liquid_assets = float(assets.get("checking", 0) or 0) + float(assets.get("savings", 0) or 0)
    post_closing_liquid = liquid_assets - cash_to_close
    reserve_months = (post_closing_liquid / piti) if piti else 0.0
    reserve_requirement = required_reserve_months(app, back_end_dti)
    down_payment_pct = (down_payment / purchase_price * 100) if purchase_price else 0.0

    return {
        "case_id": app.get("case_id"),
        # Income (policy 2.4 / 2.6)
        "base_income": income["base"],
        "bonus_income": income["bonus"],
        "qualifying_income": qualifying_income,
        "income_note": income["note"],
        "monthly_debts": debts,
        "existing_debt": existing_debt,
        "piti": piti,
        "back_end_dti": back_end_dti,
        "front_end_ratio": front_end_ratio,
        "dti_exception": dti_compensating_factors(back_end_dti, app.get("credit_score", 0),
                                                  reserve_months, down_payment_pct),
        # Collateral (policy 4.2 / 4.3)
        "loan_amount": loan_amount,
        "purchase_price": purchase_price,
        "appraised_value": appraised_value,
        "appraisal_gap": appraised_value - purchase_price,
        "ltv_basis": ltv_basis,
        "ltv": ltv,
        "required_repairs": float(prop.get("required_repairs", 0) or 0),
        # Assets (policy 3.1 / 3.3)
        "down_payment": down_payment,
        "down_payment_pct": down_payment_pct,
        "closing_costs": closing_costs,
        "cash_to_close": cash_to_close,
        "liquid_assets": liquid_assets,
        "post_closing_liquid": post_closing_liquid,
        "reserve_months": reserve_months,
        "required_reserve_months": reserve_requirement["months"],
        "reserve_risk_reasons": reserve_requirement["reasons"],
        "reported_reserve_months": assets.get("reserves_months"),
    }


print("✅ Shared metric helpers created!")
print("  • qualifying_monthly_income  - base income plus bonus only where policy 2.4 allows it")
print("  • required_reserve_months    - 2 months, or 6 for a higher-risk profile (policy 3.1)")
print("  • dti_compensating_factors   - the 43-50% exception test (policy 2.6)")
print("  • case_metrics               - one source of truth for DTI, LTV, reserves and cash to close")
