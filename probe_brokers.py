"""Find the fund ISINs for عیار / کارا and print a sample of their daily history."""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def norm(s):
    return s.replace("ي", "ی").replace("ك", "ک").strip()


async def main():
    params = StdioServerParameters(command="iran-brokers-mcp")
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()

        async def call(name, args):
            res = await s.call_tool(name, args)
            return "".join(getattr(c, "text", "") for c in res.content)

        for symbol in ("عیار", "کارا"):
            text = await call("br_search", {"query": symbol, "kind": "fund", "source": "mofid", "limit": 50})
            print(f"\n== SEARCH {symbol}\n{text[:1500]}")
            try:
                rows = json.loads(text)["mofid"]["results"]
            except (ValueError, KeyError):
                continue
            isin = next((x["isin"] for x in rows if norm(x["symbol"]) == symbol), None)
            if not isin:
                print("exact symbol not found")
                continue
            hist = await call("br_history", {"symbol": isin, "days": 3650, "limit": 500, "adjusted": True})
            print(f"== HISTORY {symbol} {isin} len={len(hist)}")
            print("HEAD:", hist[:1200])
            print("TAIL:", hist[-800:])


asyncio.run(main())
