
import os
from datetime import datetime, timezone

import litellm
from litellm.integrations.custom_logger import CustomLogger
import openpyxl
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class ExcelBudgetLogger(CustomLogger):
    """
    LiteLLM success callback that logs cost to an Excel file
    and allows querying cumulative spend.
    """

    def __init__(self, filepath: str = os.path.join(Path(os.getenv("DATA_PATH")),"code-repository/src/api_cost_utils/litellm_spend.xlsx")):
        print(filepath, "filepath used is")
        self.filepath = filepath
        # Initialize workbook if it does not exist
        if not os.path.exists(self.filepath):
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Spend"
            ws.append(
                ["ts", "model", "tokens", "cost_usd", "call_id"]
            )  # header row
            wb.save(self.filepath)
        else:
            print(f"Using existing spend log at {self.filepath}")

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        # Get LiteLLM's computed cost in USD
        cost_usd = float(kwargs.get("response_cost") or 0.0)
        usage = getattr(response_obj, "usage", {}) or {}
        tokens = getattr(usage, "total_tokens", None) or (
            usage.get("total_tokens") if isinstance(usage, dict) else ""
        )

        # Append row
        wb = openpyxl.load_workbook(self.filepath)
        ws = wb["Spend"]
        ws.append(
            [
                datetime.now(timezone.utc).isoformat(),
                kwargs.get("model"),
                tokens,
                cost_usd,
                kwargs.get("litellm_call_id"),
            ]
        )
        wb.save(self.filepath)

    def total_spend_usd(self) -> float:
        """Return cumulative spend in USD."""
        wb = openpyxl.load_workbook(self.filepath, data_only=True)
        ws = wb["Spend"]
        total = 0.0
        for row in ws.iter_rows(min_row=2, values_only=True):  # skip header
            total += float(row[3] or 0.0)
        return total

