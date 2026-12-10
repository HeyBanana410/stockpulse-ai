"""Unified data access and transaction layer for StockPulse AI."""
from __future__ import annotations
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
from collections.abc import Mapping
import json
import os
import re
from pathlib import Path
from urllib.request import urlopen
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

REQUIRED_COLUMNS = {"Date", "Product ID", "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast"}
OPTIONAL_DEFAULTS = {"Weather Condition": "Unknown", "Seasonality": "Unknown", "Holiday/Promotion": 0}
AUDIT_COLUMNS = ["Timestamp", "Simulation Day", "SKU ID", "Action", "Delta",
                 "New Stock", "Source", "Note"]
STOCK_ACTIONS = ("RESTOCK_RECEIVED", "MANUAL_SALE", "SHRINKAGE_ADJUSTMENT", "SET_STOCK")

class DataManager:
    """Manage built-in, uploaded, and Google Sheets inventory data."""
    def __init__(self, mode="kaggle", dataframe=None, sheet_url=None):
        self.mode = mode
        self.dataframe = self.validate_dataframe(dataframe) if dataframe is not None else self._builtin()
        self.sheet_url, self.last_synced_at = sheet_url, datetime.now(timezone.utc).isoformat()
        self.transactions, self.stock_changes = [], {}
        self.public_csv_url = None
        self.replay_local = False

    def snapshot_replay_data(self):
        """Capture the source rows, inventory edits, and session audit log."""
        return {
            "current_inventory": self.dataframe.copy(deep=True),
            "stock_changes": deepcopy(self.stock_changes),
            "transaction_log": deepcopy(self.transactions),
        }

    def restore_replay_data(self, snapshot):
        """Restore a local timeline without rolling back the shared worksheet."""
        self.dataframe = snapshot["current_inventory"].copy(deep=True)
        self.stock_changes = deepcopy(snapshot["stock_changes"])
        self.transactions = deepcopy(snapshot["transaction_log"])
        self.replay_local = self.mode in {"google_sheets", "public_csv"}

    @property
    def transaction_log(self):
        """Return the session audit rows in worksheet column order."""
        return pd.DataFrame(self.transactions, columns=AUDIT_COLUMNS)

    @staticmethod
    def _builtin():
        return DataManager.validate_dataframe(pd.read_csv(ROOT / "data/kaggle_store_s001.csv"))

    def refresh_builtin(self):
        """Reload the built-in dataset while retaining this session's stock changes."""
        frame = self._builtin()
        latest = frame.groupby("Product ID").tail(1)
        for index, sku in latest["Product ID"].items():
            if sku in self.stock_changes:
                frame.loc[index, "Inventory Level"] = self.stock_changes[sku]
        self.dataframe = frame
        self.last_synced_at = datetime.now(timezone.utc).isoformat()

    @staticmethod
    def validate_dataframe(frame):
        frame = frame.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        missing = REQUIRED_COLUMNS - set(frame.columns)
        if missing: raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
        for column in ("Weather Condition", "Seasonality"):
            values = frame.get(column, pd.Series(pd.NA, index=frame.index, dtype="string"))
            frame[column] = values.astype("string").str.strip().replace("", pd.NA).fillna(OPTIONAL_DEFAULTS[column])
        if "Store ID" not in frame: frame["Store ID"] = "CUSTOM"
        if "Category" not in frame: frame["Category"] = "General"
        for column, default in {"Price": 0, "Discount": 0,
                                "Holiday/Promotion": OPTIONAL_DEFAULTS["Holiday/Promotion"]}.items():
            frame[column] = pd.to_numeric(frame.get(column, pd.Series(default, index=frame.index)), errors="coerce").fillna(default)
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
        for column in ["Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast"]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[["Date", "Product ID", "Inventory Level", "Units Sold", "Units Ordered", "Demand Forecast"]].isna().any().any():
            raise ValueError("Required date and numeric fields must contain valid values")
        frame["Product ID"] = frame["Product ID"].astype(str).str.strip()
        if frame.empty or frame["Product ID"].eq("").any() or frame.duplicated(["Product ID", "Date"]).any():
            raise ValueError("Provide a nonempty dataset with one row per SKU and date")
        frame["Demand Forecast"] = frame["Demand Forecast"].clip(lower=0)
        return frame.sort_values(["Product ID", "Date"]).reset_index(drop=True)

    @classmethod
    def from_upload(cls, file):
        name = getattr(file, "name", "").lower()
        return cls("upload", pd.read_excel(file) if name.endswith((".xlsx", ".xls")) else pd.read_csv(file))

    @staticmethod
    def _sheet_id(url):
        match = re.search(r"/spreadsheets/d/([\w-]+)", url)
        return match.group(1) if match else url.strip()

    def _spreadsheet(self, sheet_url):
        credential = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        if not credential:
            try:
                import streamlit as st
                credential = st.secrets.get("GOOGLE_SERVICE_ACCOUNT_JSON")
            except Exception: pass
        if not credential: raise ValueError("GOOGLE_SERVICE_ACCOUNT_JSON is required for private Google Sheets access")
        import gspread
        from google.oauth2.service_account import Credentials
        if isinstance(credential, Mapping):
            info = dict(credential)
        elif credential.lstrip().startswith("{"):
            info = json.loads(credential)
        else:
            with open(credential, encoding="utf-8") as f: info = json.load(f)
        creds = Credentials.from_service_account_info(info, scopes=["https://www.googleapis.com/auth/spreadsheets"])
        client = gspread.authorize(creds)
        client.set_timeout(20)
        return client.open_by_key(self._sheet_id(sheet_url))

    def _sheet_snapshot(self, spreadsheet):
        worksheet = spreadsheet.sheet1
        values = worksheet.get_all_values()
        if not values:
            raise ValueError("The inventory worksheet is empty")
        headers = [value.strip() for value in values[0]]
        rows = pd.DataFrame(values[1:], columns=headers)
        rows.index += 2
        rows = rows.loc[rows.ne("").any(axis=1)]
        return worksheet, headers, self.validate_dataframe(rows.assign(_sheet_row=rows.index))

    def sync_now(self, sheet_url=None, public_csv_url=None):
        if sheet_url is None and public_csv_url is None and (self.replay_local or self.mode in {"upload", "kaggle"}):
            return self.dataframe.copy()
        target = self.sheet_url if sheet_url is None else sheet_url.strip()
        fallback = self.public_csv_url if public_csv_url is None else public_csv_url.strip()
        if target and (self.mode != "public_csv" or sheet_url is not None):
            try:
                spreadsheet = self._spreadsheet(target)
                _, _, frame = self._sheet_snapshot(spreadsheet)
                frame = frame.drop(columns="_sheet_row")
                mode = "google_sheets"
            except Exception:
                if not fallback or (self.mode == "google_sheets" and sheet_url is None):
                    raise
                mode = "public_csv"
        else:
            mode = "public_csv"
        if mode == "public_csv":
            from urllib.parse import urlsplit
            parsed = urlsplit(fallback or "")
            if parsed.scheme != "https" or parsed.netloc != "docs.google.com" or not parsed.path.startswith("/spreadsheets/"):
                raise ValueError("Provide an HTTPS Google Sheets CSV export URL")
            with urlopen(fallback, timeout=20) as response:
                frame = self.validate_dataframe(pd.read_csv(BytesIO(response.read())))
        self.dataframe, self.mode = frame, mode
        self.sheet_url, self.public_csv_url = target, fallback
        self.replay_local = False
        self.last_synced_at = datetime.now(timezone.utc).isoformat()
        return self.dataframe.copy()

    def get_current_inventory(self, sku=None):
        frame = self.dataframe.copy()
        if sku is not None: frame = frame.loc[frame["Product ID"] == str(sku)]
        latest = frame.sort_values("Date").groupby("Product ID", as_index=False).tail(1).copy()
        latest["Inventory Level"] = [self.stock_changes.get(str(r["Product ID"]), float(r["Inventory Level"])) for _, r in latest.iterrows()]
        return latest.reset_index(drop=True)

    def log_transaction(self, sku, quantity, transaction_type="sale", metadata=None):
        """Record a transaction without changing on-hand stock."""
        return self._record(sku, quantity, transaction_type, metadata or {}, change_stock=False)

    def apply_stock_change(self, sku, quantity, transaction_type="adjustment", metadata=None):
        """Apply a signed delta or set an absolute count, then return the audit record."""
        return self._record(sku, quantity, transaction_type, metadata or {}, change_stock=True)

    def _record(self, sku, quantity, action, metadata, *, change_stock):
        if self.mode == "public_csv":
            raise ValueError("The public CSV export is read-only. Connect with a service account that has Editor access.")
        frame = self.dataframe
        spreadsheet = None
        if self.mode == "google_sheets" and not self.replay_local:
            spreadsheet = self._spreadsheet(self.sheet_url)
            worksheet, headers, frame = self._sheet_snapshot(spreadsheet)
        rows = frame.loc[frame["Product ID"] == sku]
        if rows.empty:
            raise ValueError(f"Unknown SKU: {sku}")
        row = rows.iloc[-1]
        current = float(row["Inventory Level"])
        if spreadsheet is None:
            current = self.stock_changes.get(sku, metadata.get("opening_stock", current))
        new_stock = (quantity if action == "SET_STOCK" else current + quantity) if change_stock else current
        if new_stock < 0:
            raise ValueError("This adjustment would make stock negative")
        record = dict(zip(AUDIT_COLUMNS, [
            datetime.now(timezone.utc).isoformat(), metadata.get("simulation_day", 1), sku,
            action, new_stock - current if change_stock else 0, new_stock,
            metadata.get("source", "HUMAN_MANAGER"), metadata.get("note", ""),
        ]))
        if spreadsheet is not None:
            from gspread.exceptions import WorksheetNotFound
            try:
                audit = spreadsheet.worksheet("Transaction_Log")
            except WorksheetNotFound:
                audit = spreadsheet.add_worksheet(title="Transaction_Log", rows=1000, cols=len(AUDIT_COLUMNS))
            audit_headers = audit.row_values(1)
            if audit_headers and audit_headers != AUDIT_COLUMNS:
                raise ValueError("Transaction_Log headers do not match the required audit columns")

            def cells(values):
                return {"values": [{"userEnteredValue": {"stringValue" if isinstance(value, str) else "numberValue": value}}
                                   for value in values]}

            requests = []
            if change_stock:
                requests.append({"updateCells": {
                    "start": {"sheetId": worksheet.id, "rowIndex": int(row["_sheet_row"]) - 1,
                              "columnIndex": headers.index("Inventory Level")},
                    "rows": [cells([new_stock])], "fields": "userEnteredValue",
                }})
            requests.append({"appendCells": {"sheetId": audit.id, "fields": "userEnteredValue",
                                             "rows": ([] if audit_headers else [cells(AUDIT_COLUMNS)]) +
                                                     [cells(record.values())]}})
            spreadsheet.batch_update({"requests": requests})
            self.dataframe = frame.drop(columns="_sheet_row")
            self.last_synced_at = record["Timestamp"]
        if change_stock:
            self.dataframe.loc[row.name, "Inventory Level"] = new_stock
            if spreadsheet is None:
                self.stock_changes[sku] = new_stock
        self.transactions.append(record)
        return record

def get_session_data_manager():
    import streamlit as st
    if "data_manager" not in st.session_state: st.session_state.data_manager = DataManager()
    return st.session_state.data_manager
