"""Fetch daily candles from Mofid and merge them into data/tse/*.csv."""
import asyncio
import csv
import json
import statistics
import sys
from pathlib import Path

DIR = Path("data/tse")
# None = ISIN is looked up by symbol at run time
ISINS = {"عیار": "IRTKMOFD0001", "کارا": "IRT3KARF0001", "فزر": None, "سینرژی": None}
PRICES = ("open_price", "high_price", "low_price", "close_price", "last_price")
COLS = ("symbol", "trading_date", *PRICES, "volume", "value")


def norm(text):
    return text.replace("ي", "ی").replace("ك", "ک").strip()


def to_row(symbol, c):
    # close_price = value / volume (TSETMC-style closing price); last_price = candle close
    close = c["close"]
    if c.get("volume") and c.get("value"):
        vwap = c["value"] / c["volume"]
        if c["low"] * 0.999 <= vwap <= c["high"] * 1.001:
            close = round(vwap, 2)
    return dict(zip(COLS, (symbol, c["time"][:10], c["open"], c["high"], c["low"],
                           close, c["close"], c["volume"], c["value"])))


def merge(path, new):
    old = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            old = {r["trading_date"]: r for r in csv.DictReader(f)}
    fresh = {r["trading_date"]: r for r in new}
    # If the source re-adjusted past prices, rescale the older archive to match
    overlap = sorted(set(old) & set(fresh))[:20]
    if overlap:
        k = statistics.median(fresh[d]["close_price"] / float(old[d]["close_price"]) for d in overlap)
        if abs(k - 1) > 0.005:
            print(f"rescaling archive by {k:.4f}")
            for d in set(old) - set(fresh):
                for p in PRICES:
                    old[d][p] = round(float(old[d][p]) * k, 2)
    old.update(fresh)
    return [old[d] for d in sorted(old)]


async def call(session, tool, args, pick, tries=5):
    """Call an MCP tool and retry until pick(json) returns something."""
    for i in range(1, tries + 1):
        res = await session.call_tool(tool, args)
        text = "".join(getattr(c, "text", "") for c in res.content)
        try:
            out = pick(json.loads(text)["mofid"])
            if out:
                return out
        except (ValueError, KeyError):
            pass
        print(f"try {i}/{tries} {tool}: {text[:200]}")
        if i < tries:
            await asyncio.sleep(10 * i)
    raise RuntimeError(f"{tool} returned nothing for {args}")


async def resolve(session, symbol):
    for kind in ("fund", "stock"):
        args = {"query": symbol, "kind": kind, "source": "mofid", "limit": 50}
        try:
            return await call(
                session, "br_search", args,
                lambda d: next((x["isin"] for x in d["results"] if norm(x["symbol"]) == symbol), None),
                tries=3,
            )
        except RuntimeError:
            continue
    raise RuntimeError(f"ISIN not found for {symbol}")


async def main():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    params = StdioServerParameters(command="iran-brokers-mcp")
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        for symbol, isin in ISINS.items():
            try:
                isin = isin or await resolve(s, symbol)
                args = {"symbol": isin, "source": "mofid", "days": 3650,
                        "limit": 500, "adjusted": True}
                candles = await call(s, "br_history", args, lambda d: d["candles"])
                path = DIR / f"{symbol}.csv"
                rows = merge(path, [to_row(symbol, c) for c in candles])
                with path.open("w", encoding="utf-8", newline="") as f:
                    out = csv.DictWriter(f, COLS)
                    out.writeheader()
                    out.writerows(rows)
                print(symbol, isin, len(rows), rows[0]["trading_date"], "->", rows[-1]["trading_date"])
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {symbol}: {e}")
                failed.append(symbol)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    asyncio.run(main())
