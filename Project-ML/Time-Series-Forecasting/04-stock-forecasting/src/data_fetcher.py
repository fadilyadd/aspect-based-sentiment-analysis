"""
data_fetcher.py — Ambil data historis saham dari Yahoo Finance
=============================================================
Mendukung saham Indonesia: BBCA.JK, BBRI.JK, TLKM.JK, UNVR.JK, HMSN.JK
"""

import yfinance as yf
import pandas as pd
from typing import Optional


# ── Database Saham Indonesia ──────────────────────────────────────────────────
INDONESIAN_TICKERS = {
    "BBCA.JK": {
        "nama": "PT Bank Central Asia Tbk",
        "sektor": "Perbankan",
        "deskripsi": "Bank swasta terbesar di Indonesia, bagian dari Grup Djarum.",
    },
    "BBRI.JK": {
        "nama": "PT Bank Rakyat Indonesia (BRI) Tbk",
        "sektor": "Perbankan",
        "deskripsi": "Bank milik negara (BUMN) fokus UMKM, bank mikro terbesar dunia.",
    },
    "TLKM.JK": {
        "nama": "PT Telekomunikasi Indonesia (Telkom) Tbk",
        "sektor": "Telekomunikasi",
        "deskripsi": "Perusahaan telekomunikasi terbesar di Indonesia.",
    },
    "UNVR.JK": {
        "nama": "PT Unilever Indonesia Tbk",
        "sektor": "Barang Konsumsi",
        "deskripsi": "Produsen barang konsumsi terkemuka di Indonesia.",
    },
    "HMSN.JK": {
        "nama": "PT Harum Energy Energy",
        "sektor": "Pertambangan Batu Bara",
        "deskripsi": "⚠️ Saham ini sudah di-delist dari BEI.",
    },
}

DEFAULT_TICKER = "BBCA.JK"


def fetch_stock_data(
    ticker: str,
    period: str = "5y",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Ambil data OHLCV historis dari Yahoo Finance.

    Parameters
    ----------
    ticker : str
        Kode ticker saham (contoh: 'BBCA.JK', 'AAPL', 'MSFT')
    period : str
        Rentang waktu. Salah satu dari: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max
    start : str, optional
        Tanggal mulai format 'YYYY-MM-DD' (override period)
    end : str, optional
        Tanggal akhir format 'YYYY-MM-DD' (override period)

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom: Open, High, Low, Close, Volume, Adj Close
        Index: DatetimeIndex
    """
    try:
        stock = yf.Ticker(ticker)
        if start and end:
            df = stock.history(start=start, end=end)
        else:
            df = stock.history(period=period)

        if df.empty:
            raise ValueError(f"Tidak ada data untuk ticker '{ticker}' dengan period '{period}'")

        # Rename 'Adj Close' → 'Adj_Close' agar konsisten
        if "Adj Close" in df.columns:
            df.rename(columns={"Adj Close": "Adj_Close"}, inplace=True)

        # Parse index ke datetime
        df.index = pd.to_datetime(df.index).tz_localize(None)

        return df.sort_index()

    except Exception as e:
        raise RuntimeError(f"Gagal mengambil data untuk {ticker}: {e}")


def get_stock_info(ticker: str) -> dict:
    """Ambil informasi metadata saham (nama, sector, marketCap, dll)."""
    stock = yf.Ticker(ticker)
    info = stock.info

    # Embed Indonesian company info jika tersedia
    if ticker in INDONESIAN_TICKERS:
        indo_info = INDONESIAN_TICKERS[ticker]
        info["company_name_id"] = indo_info["nama"]
        info["sector_id"] = indo_info["sektor"]
        info["company_description_id"] = indo_info["deskripsi"]

    return info


def get_company_name(ticker: str) -> str:
    """Kembalikan nama perusahaan Indonesia dari ticker."""
    return INDONESIAN_TICKERS.get(ticker, {}).get("nama", ticker)


def get_company_info(ticker: str) -> dict | None:
    """Kembalikan dict {nama, sektor, deskripsi} untuk ticker Indonesia."""
    return INDONESIAN_TICKERS.get(ticker)


def download_batch(tickers: list[str], period: str = "1y") -> dict[str, pd.DataFrame]:
    """Unduh data untuk banyak ticker sekaligus."""
    data = yf.download(tickers, period=period, group_by="ticker", progress=False)
    return data
