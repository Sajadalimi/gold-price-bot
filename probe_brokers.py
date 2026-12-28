"""Probe عیار / کارا on both brokers, with retries."""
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

        async def call(name, args, tries=4):
            for i in range(1, tries + 1):
                res = await s.call_tool(name, args)
                text = "".join(getattr(c, "text", "") for c in res.content)
                failed = getattr(res, "is_error", getattr(res, "isError", False))
                if not failed and '"error"' not in text[:200]:
                    return text
                print(f"try {i}/{tries} {name} {args['source']}: {text[:200]}")
                if i < tries:
                    await asyncio.sleep(10 * i)
            return None

        for source in ("mofid", "agah"):
            for symbol in ("عیار", "کارا"):
                text = await call("br_search", {"query": symbol, "kind": "fund", "source": source, "limit": 50})
                if text is None:
                    continue
                print(f"\n== SEARCH {source} {symbol}\n{text[:1500]}")
                try:
                    rows = json.loads(text)[source]["results"]
                except (ValueError, KeyError):
                    continue
                hit = next(
                    (x for x in rows if symbol in (norm(x.get("symbol", "")), norm(x.get("name", "")))),
                    None,
                )
                if hit is None:
                    print("exact symbol not found")
                    continue
                key = hit.get("isin") or hit.get("id")
                hist = await call("br_history", {"symbol": key, "source": source, "days": 3650, "limit": 500})
                if hist:
                    print(f"== HISTORY {source} {symbol} {key} len={len(hist)}")
                    print("HEAD:", hist[:1200])
                    print("TAIL:", hist[-800:])


asyncio.run(main())
