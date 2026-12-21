"""
data/raw/generate_leads.py
--------------------------
Generates a realistic synthetic dataset of MCA debt settlement leads.

Simulates inbound merchants who have taken on MCA debt and are now
seeking relief — the core Qualifier LLC / "Life After Debt" use case.

Key signals modeled:
  - Total MCA debt load (stacked advances)
  - Number of active MCA positions
  - Monthly gross revenue vs. total daily MCA debits
  - Factor rate / effective cost of capital
  - Months in default / delinquency
  - Bank account health (NSFs, reversals, frozen accounts)
  - Business viability (still operating vs. shuttered)
  - Owner FICO + personal liability exposure
  - Prior hardship / negotiation attempts
  - Urgency signals (lawsuit, levy, bank freeze, UCC lien)

Target: enrolled — did merchant enroll in a settlement program?
Synthetic outcomes use the noisy score below.

Run: python data/raw/generate_leads.py
"""
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

np.random.seed(42)
random.seed(42)

N = 3000

# ── Domain constants ─────────────────────────────────────────────────────────

INDUSTRIES = [
    "Restaurant / Food Service",
    "Retail (General)",
    "Construction / Contractor",
    "Auto Repair / Body Shop",
    "Trucking / Transportation",
    "Salon / Beauty",
    "Healthcare / Medical Practice",
    "Wholesale / Distribution",
    "E-commerce / Online Retail",
    "Staffing Agency",
    "Cleaning / Janitorial Services",
    "Landscaping / Lawn Care",
    "Printing / Sign Shop",
    "Clothing / Apparel",
    "Gas Station / Convenience",
]

INDUSTRY_WEIGHTS = [
    0.14, 0.12, 0.11, 0.08, 0.09,
    0.07, 0.06, 0.07, 0.06, 0.05,
    0.04, 0.04, 0.03, 0.03, 0.01,
]

STATES = [
    "FL", "TX", "CA", "NY", "IL", "PA", "OH", "GA", "NC", "MI",
    "NJ", "AZ", "VA", "WA", "CO", "TN", "IN", "MO", "MD", "SC",
]

LEAD_SOURCES = [
    "Google Ads (Search)",
    "Facebook / Meta Ads",
    "Organic / SEO",
    "Radio Spot",
    "Referral (Attorney)",
    "Referral (Accountant / CPA)",
    "Referral (Friend / Business Owner)",
    "Direct Mail / Postcard",
    "YouTube Ad",
    "Affiliate / Lead Vendor",
    "Cold Outreach (Internal)",
]
LEAD_SOURCE_WEIGHTS = [0.22, 0.16, 0.10, 0.07, 0.08, 0.06, 0.07,
                        0.06, 0.05, 0.08, 0.05]

HARDSHIP_TRIGGERS = [
    "Revenue decline / slow season",
    "Lost major client or contract",
    "COVID-19 / pandemic impact",
    "Over-leveraged (too many MCAs)",
    "Partner / employee fraud",
    "Equipment failure / emergency",
    "Medical emergency (owner)",
    "Natural disaster",
    "Rent / lease increase",
    "Supplier / inventory cost spike",
]

PRIOR_RELIEF_ATTEMPTS = [
    "None",
    "Called funders directly",
    "Hired an attorney",
    "Attempted bankruptcy consultation",
    "Used another debt relief company",
    "Tried to refinance / consolidate",
    "Negotiated partial payoff themselves",
]
PRIOR_ATTEMPT_WEIGHTS = [0.38, 0.18, 0.12, 0.08, 0.10, 0.08, 0.06]

MCA_FUNDERS = [
    "Rapid Finance", "Yellowstone Capital", "Pearl Capital",
    "Reliant Funding", "Credibly", "Fundbox",
    "Greenbox Capital", "National Funding", "Forward Financing",
    "NewCo Capital", "Payability", "Kapitus", "Unknown",
]


# ── Simulation helpers ────────────────────────────────────────────────────────

def gen_monthly_revenue(industry: str) -> float:
    base = {
        "Restaurant / Food Service":        42_000,
        "Retail (General)":                 55_000,
        "Construction / Contractor":        80_000,
        "Auto Repair / Body Shop":          38_000,
        "Trucking / Transportation":        65_000,
        "Salon / Beauty":                   22_000,
        "Healthcare / Medical Practice":    75_000,
        "Wholesale / Distribution":         90_000,
        "E-commerce / Online Retail":       48_000,
        "Staffing Agency":                  60_000,
        "Cleaning / Janitorial Services":   28_000,
        "Landscaping / Lawn Care":          32_000,
        "Printing / Sign Shop":             25_000,
        "Clothing / Apparel":               30_000,
        "Gas Station / Convenience":        85_000,
    }.get(industry, 45_000)
    return max(5_000, round(base * np.random.lognormal(0, 0.45), -2))


def gen_mca_stack(monthly_rev: float, n_positions: int) -> tuple:
    """
    Returns (total_mca_balance, list_of_individual_balances, total_daily_debit).
    Simulates realistic stacking — each advance roughly 1-2x monthly revenue,
    with later positions smaller (riskier funders lend less).
    """
    balances = []
    daily_debits = []
    for i in range(n_positions):
        multiplier = np.random.uniform(0.4, 1.8) * max(0.3, 1 - i * 0.2)
        balance = round(monthly_rev * multiplier, -2)
        factor  = np.random.uniform(1.20, 1.55)
        # Daily debit = remaining balance / (remaining days in term ≈ 90-180)
        remaining_days = np.random.randint(30, 180)
        daily_debit = round(balance / remaining_days, 0)
        balances.append(balance)
        daily_debits.append(daily_debit)
    return sum(balances), balances, sum(daily_debits)


def gen_nsf_count(months_delinquent: int, daily_debit: float, monthly_rev: float) -> int:
    """More delinquency + higher debit relative to revenue → more NSFs."""
    stress = min((daily_debit * 22) / max(monthly_rev, 1), 1.5)
    base_nsf = int(np.random.exponential(months_delinquent * stress + 1))
    return int(np.clip(base_nsf, 0, 30))


def gen_owner_fico(months_delinquent: int, has_personal_guarantee: bool) -> int:
    base = int(np.random.normal(595, 75))
    if has_personal_guarantee:
        base -= months_delinquent * 8
    return int(np.clip(base, 380, 790))


def gen_settlement_savings_pct(n_positions: int, months_delinquent: int,
                                 has_lawsuit: bool, funder_names: list) -> float:
    """
    Estimated % reduction achievable in settlement (for qualified leads).
    More positions + more delinquency = more leverage.
    """
    base = 0.35
    base += min(n_positions * 0.04, 0.20)
    base += min(months_delinquent * 0.01, 0.15)
    if has_lawsuit:
        base += 0.05
    return round(np.clip(base + np.random.normal(0, 0.05), 0.20, 0.65), 3)


# ── Main simulation ────────────────────────────────────────────────────────────

def simulate(n: int) -> pd.DataFrame:
    industries   = np.random.choice(INDUSTRIES, n, p=INDUSTRY_WEIGHTS)
    states       = np.random.choice(STATES, n)
    lead_sources = np.random.choice(LEAD_SOURCES, n, p=LEAD_SOURCE_WEIGHTS)
    hardships    = np.random.choice(HARDSHIP_TRIGGERS, n)
    prior_attempts = np.random.choice(PRIOR_RELIEF_ATTEMPTS, n, p=PRIOR_ATTEMPT_WEIGHTS)

    # Number of MCA positions (stacking)
    n_positions = np.random.choice([1, 2, 3, 4, 5], n,
                                    p=[0.30, 0.30, 0.22, 0.12, 0.06])

    monthly_revenues = np.array([gen_monthly_revenue(ind) for ind in industries])
    time_in_business_months = np.clip(
        np.random.exponential(48, n).astype(int), 6, 240
    )

    # MCA stack details
    mca_data = [gen_mca_stack(rev, pos)
                for rev, pos in zip(monthly_revenues, n_positions)]
    total_mca_balance = np.array([d[0] for d in mca_data])
    total_daily_debit = np.array([d[2] for d in mca_data])

    # Delinquency
    months_delinquent = np.clip(
        np.random.exponential(3, n).astype(int), 0, 24
    )
    in_default = (months_delinquent >= 2).astype(int)

    # Personal guarantee exposure
    has_personal_guarantee = np.random.choice([0, 1], n, p=[0.15, 0.85])

    owner_fico = np.array([
        gen_owner_fico(md, bool(pg))
        for md, pg in zip(months_delinquent, has_personal_guarantee)
    ])

    # Bank health
    nsf_count_90d = np.array([
        gen_nsf_count(md, dd, rev)
        for md, dd, rev in zip(months_delinquent, total_daily_debit, monthly_revenues)
    ])
    bank_account_frozen     = ((nsf_count_90d > 8) & (np.random.random(n) > 0.4)).astype(int)
    ach_reversals_90d       = np.clip((nsf_count_90d * 0.4 + np.random.exponential(1, n)).astype(int), 0, 15)
    avg_daily_balance       = np.maximum(
        0,
        monthly_revenues / 30 * np.random.uniform(0.05, 0.60, n) - total_daily_debit * np.random.uniform(0.5, 1.2, n)
    ).round(0)

    # Legal / enforcement actions
    has_lawsuit             = ((months_delinquent >= 3) & (np.random.random(n) > 0.55)).astype(int)
    has_ucc_lien            = (n_positions > 1).astype(int)
    has_judgment            = ((has_lawsuit == 1) & (np.random.random(n) > 0.6)).astype(int)
    has_bank_levy_threatened = ((has_judgment == 1) & (np.random.random(n) > 0.5)).astype(int)
    confessions_of_judgment  = np.minimum(n_positions, np.random.choice([0, 0, 1, 2], n))

    # Financial ratios
    monthly_debt_service    = total_daily_debit * 22  # business days
    debt_to_revenue_ratio   = (total_mca_balance / monthly_revenues.clip(1)).clip(0, 20).round(3)
    payment_to_revenue_ratio = (monthly_debt_service / monthly_revenues.clip(1)).clip(0, 3).round(3)

    # Estimated savings potential
    est_settlement_savings_pct = np.array([
        gen_settlement_savings_pct(pos, md, bool(ls), [])
        for pos, md, ls in zip(n_positions, months_delinquent, has_lawsuit)
    ])
    est_settlement_amount = (total_mca_balance * (1 - est_settlement_savings_pct)).round(-2)

    # Lead engagement
    called_in               = np.random.choice([0, 1], n, p=[0.35, 0.65])
    completed_consultation  = np.random.choice([0, 1], n, p=[0.45, 0.55])
    provided_bank_statements = np.random.choice([0, 1], n, p=[0.40, 0.60])
    urgency_score           = (
        has_lawsuit +
        has_bank_levy_threatened +
        bank_account_frozen +
        (months_delinquent >= 2).astype(int) +
        (payment_to_revenue_ratio > 0.5).astype(int)
    ).clip(0, 5)

    # Assign primary funder name
    primary_funder = np.random.choice(MCA_FUNDERS, n)

    days_since_inquiry = np.random.choice(range(0, 45), n)

    submitted_at = [
        (datetime.now() - timedelta(days=random.randint(1, 180))).strftime("%Y-%m-%d")
        for _ in range(n)
    ]

    # ── Target: enrolled in settlement program ──────────────────────────────
    # Higher enrollment driven by:
    #   - high debt load relative to revenue
    #   - urgency signals (lawsuit, freeze, levy)
    #   - completed consultation + provided docs
    #   - multiple positions (more pain, more motivation)
    #   - months delinquent (past point of no return)
    raw_score = (
        0.18 * np.clip(payment_to_revenue_ratio / 1.5, 0, 1) +
        0.15 * completed_consultation +
        0.12 * provided_bank_statements +
        0.10 * np.clip(urgency_score / 4, 0, 1) +
        0.09 * np.clip(months_delinquent / 6, 0, 1) +
        0.08 * np.clip(n_positions / 4, 0, 1) +
        0.07 * in_default +
        0.06 * called_in +
        0.05 * has_personal_guarantee +
        0.05 * np.clip(debt_to_revenue_ratio / 8, 0, 1) +
        0.05 * (1 - np.clip(owner_fico / 700, 0, 1)) +  # lower fico = more desperate
        np.random.uniform(-0.06, 0.06, n)
    )

    # Hard disqualifiers
    disqualify = (
        (monthly_revenues < 8_000) |
        (total_mca_balance < 10_000) |
        (months_delinquent == 0) & (payment_to_revenue_ratio < 0.15)
    )
    raw_score = np.where(disqualify, raw_score * 0.15, raw_score)
    enrolled = (raw_score > 0.45).astype(int)

    df = pd.DataFrame({
        # Identity
        "lead_id":                      [f"DS{str(i).zfill(5)}" for i in range(1, n+1)],
        "business_name":                [f"Business #{i}" for i in range(1, n+1)],
        "owner_name":                   [f"Owner {i}" for i in range(1, n+1)],
        "contact_email":                [f"owner{i}@biz{i}.com" for i in range(1, n+1)],
        "phone":                        [f"({random.randint(200,999)}) {random.randint(200,999)}-{random.randint(1000,9999)}" for _ in range(n)],
        "state":                        states,
        "industry":                     industries,
        "time_in_business_months":      time_in_business_months,

        # MCA debt profile
        "n_mca_positions":              n_positions,
        "total_mca_balance":            total_mca_balance,
        "total_daily_ach_debit":        total_daily_debit,
        "primary_funder":               primary_funder,
        "has_personal_guarantee":       has_personal_guarantee,
        "confessions_of_judgment":      confessions_of_judgment,
        "has_ucc_lien":                 has_ucc_lien,

        # Business financials
        "monthly_gross_revenue":        monthly_revenues,
        "monthly_debt_service":         monthly_debt_service.round(0),
        "payment_to_revenue_ratio":     payment_to_revenue_ratio,
        "debt_to_revenue_ratio":        debt_to_revenue_ratio,

        # Bank / account health
        "avg_daily_balance":            avg_daily_balance,
        "nsf_count_90d":                nsf_count_90d,
        "ach_reversals_90d":            ach_reversals_90d,
        "bank_account_frozen":          bank_account_frozen,

        # Delinquency / legal
        "months_delinquent":            months_delinquent,
        "in_default":                   in_default,
        "has_active_lawsuit":           has_lawsuit,
        "has_judgment":                 has_judgment,
        "has_bank_levy_threatened":     has_bank_levy_threatened,

        # Owner profile
        "owner_fico":                   owner_fico,

        # Settlement estimates
        "est_settlement_savings_pct":   est_settlement_savings_pct,
        "est_settlement_amount":        est_settlement_amount,

        # Lead behavior / engagement
        "lead_source":                  lead_sources,
        "called_in":                    called_in,
        "completed_consultation":       completed_consultation,
        "provided_bank_statements":     provided_bank_statements,
        "urgency_score":                urgency_score,
        "days_since_inquiry":           days_since_inquiry,
        "hardship_trigger":             hardships,
        "prior_relief_attempt":         prior_attempts,
        "submitted_at":                 submitted_at,

        # Target
        "enrolled":                     enrolled,
    })

    # Fix column reference (use correct variable name)
    df["time_in_business_months"] = time_in_business_months

    # Inject realistic missingness
    df.loc[np.random.choice(n, 100, replace=False), "owner_fico"]          = np.nan
    df.loc[np.random.choice(n, 80,  replace=False), "avg_daily_balance"]   = np.nan
    df.loc[np.random.choice(n, 60,  replace=False), "monthly_gross_revenue"] = np.nan
    df.loc[np.random.choice(n, 40,  replace=False), "months_delinquent"]   = np.nan

    # ~2.5% duplicates (common in multi-source lead pipelines)
    dupes = df.sample(75, random_state=7)
    df = pd.concat([df, dupes], ignore_index=True).reset_index(drop=True)

    return df


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "leads.csv")
    df = simulate(N)
    df.to_csv(out, index=False)
    enrolled = int(df["enrolled"].sum())
    print(f"✓ Generated {len(df):,} MCA debt settlement leads → {out}")
    print(f"  Enrolled: {enrolled:,} ({enrolled/len(df):.1%} rate)")
    print(f"  Avg total MCA balance: ${df['total_mca_balance'].mean():,.0f}")
    print(f"  Avg payment/revenue ratio: {df['payment_to_revenue_ratio'].mean():.2%}")
    print(f"  Avg MCA positions: {df['n_mca_positions'].mean():.1f}")
    print(f"  With active lawsuit: {df['has_active_lawsuit'].sum():,}")
    print(f"  Columns ({len(df.columns)}): {list(df.columns)}")
