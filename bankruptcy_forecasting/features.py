from __future__ import annotations


FEATURE_DESCRIPTIONS = {
    "X1": "Current assets",
    "X2": "Cost of goods sold",
    "X3": "Depreciation and amortization",
    "X4": "EBITDA",
    "X5": "Inventory",
    "X6": "Net Income",
    "X7": "Total Receivables",
    "X8": "Market value",
    "X9": "Net sales",
    "X10": "Total assets",
    "X11": "Total Long-term debt",
    "X12": "EBIT",
    "X13": "Gross Profit",
    "X14": "Total Current Liabilities",
    "X15": "Retained Earnings",
    "X16": "Total Revenue",
    "X17": "Total Liabilities",
    "X18": "Total Operating Expenses",
    "R1": "Working capital to assets",
    "R2": "Current ratio",
    "R3": "Debt to assets",
    "R4": "Long-term debt to assets",
    "R5": "Net income to assets",
    "R6": "EBIT to assets",
    "R7": "EBITDA to assets",
    "R8": "Retained earnings to assets",
    "R9": "Sales to assets",
    "R10": "Gross margin",
    "R11": "Operating expense ratio",
    "R12": "Inventory to assets",
    "R13": "Receivables to sales",
    "R14": "Market value to liabilities",
    "R15": "Net profit margin",
    "R16": "EBIT margin",
    "R17": "Asset turnover",
    "R18": "Current liabilities to total liabilities",
    "R19": "Cost of goods sold to revenue",
    "R20": "Debt to equity proxy",
    "R21": "Liabilities to market value",
    "R22": "Quick ratio",
    "R23": "Return on equity proxy",
    "R24": "Inventory turnover",
    "R25": "Receivables turnover",
}


FEATURE_FULL_DESCRIPTIONS = {
    "X1": "Current assets - All the assets of a company that are expected to be sold or used as a result of standard business operations over the next year.",
    "X2": "Cost of goods sold - The total amount a company paid as a cost directly related to the sale of products.",
    "X3": "Depreciation and amortization - Depreciation refers to the loss of value of a tangible fixed asset over time, such as property, machinery, buildings, and plant. Amortization refers to the loss of value of intangible assets over time.",
    "X4": "EBITDA - Earnings before interest, taxes, depreciation, and amortization. It is a measure of a company's overall financial performance, serving as an alternative to net income.",
    "X5": "Inventory - The accounting of items and raw materials that a company either uses in production or sells.",
    "X6": "Net Income - The overall profitability of a company after all expenses and costs have been deducted from total revenue.",
    "X7": "Total Receivables - The balance of money due to a firm for goods or services delivered or used but not yet paid for by customers.",
    "X8": "Market value - The price of an asset in a marketplace. In this dataset, it refers to the market capitalization since companies are publicly traded in the stock market.",
    "X9": "Net sales - The sum of a company's gross sales minus its returns, allowances, and discounts.",
    "X10": "Total assets - All the assets, or items of value, a business owns.",
    "X11": "Total Long-term debt - A company's loans and other liabilities that will not become due within one year of the balance sheet date.",
    "X12": "EBIT - Earnings before interest and taxes.",
    "X13": "Gross Profit - The profit a business makes after subtracting all the costs that are related to manufacturing and selling its products or services.",
    "X14": "Total Current Liabilities - The sum of accounts payable, accrued liabilities, and taxes such as bonds payable at the end of the year, salaries, and commissions remaining.",
    "X15": "Retained Earnings - The amount of profit a company has left over after paying all its direct costs, indirect costs, income taxes, and its dividends to shareholders.",
    "X16": "Total Revenue - The amount of income that a business has made from all sales before subtracting expenses. It may include interest and dividends from investments.",
    "X17": "Total Liabilities - The combined debts and obligations that the company owes to outside parties.",
    "X18": "Total Operating Expenses - The expenses a business incurs through its normal business operations.",
    "R1": "Working capital to assets - Current assets minus current liabilities divided by total assets.",
    "R2": "Current ratio - Current assets divided by total current liabilities.",
    "R3": "Debt to assets - Total liabilities divided by total assets.",
    "R4": "Long-term debt to assets - Total long-term debt divided by total assets.",
    "R5": "Net income to assets - Net income divided by total assets.",
    "R6": "EBIT to assets - Earnings before interest and taxes divided by total assets.",
    "R7": "EBITDA to assets - Earnings before interest, taxes, depreciation, and amortization divided by total assets.",
    "R8": "Retained earnings to assets - Retained earnings divided by total assets.",
    "R9": "Sales to assets - Net sales divided by total assets.",
    "R10": "Gross margin - Gross profit divided by total revenue.",
    "R11": "Operating expense ratio - Total operating expenses divided by total revenue.",
    "R12": "Inventory to assets - Inventory divided by total assets.",
    "R13": "Receivables to sales - Total receivables divided by net sales.",
    "R14": "Market value to liabilities - Market value divided by total liabilities.",
    "R15": "Net profit margin - Net income divided by total revenue.",
    "R16": "EBIT margin - EBIT divided by total revenue.",
    "R17": "Asset turnover - Total revenue divided by total assets.",
    "R18": "Current liabilities to total liabilities - Total current liabilities divided by total liabilities.",
    "R19": "Cost of goods sold to revenue - Cost of goods sold divided by total revenue.",
    "R20": "Debt to equity proxy - Total liabilities divided by total assets minus total liabilities.",
    "R21": "Liabilities to market value - Total liabilities divided by market value.",
    "R22": "Quick ratio - Current assets minus inventory divided by total current liabilities.",
    "R23": "Return on equity proxy - Net income divided by total assets minus total liabilities.",
    "R24": "Inventory turnover - Cost of goods sold divided by inventory.",
    "R25": "Receivables turnover - Total revenue divided by total receivables.",
}


def readable_feature_name(feature: str) -> str:
    if feature.startswith("cluster_"):
        return feature
    for prefix in ("current", "one_year_delta", "window_delta", "window_mean", "window_std"):
        prefix_text = f"{prefix}_"
        if feature.startswith(prefix_text):
            base = feature.removeprefix(prefix_text)
            description = FEATURE_DESCRIPTIONS.get(base, base)
            return f"{prefix}: {base}: {description}"
    description = FEATURE_DESCRIPTIONS.get(feature)
    return f"{feature}: {description}" if description else feature


def readable_feature_names(features: list[str]) -> list[str]:
    return [readable_feature_name(feature) for feature in features]
