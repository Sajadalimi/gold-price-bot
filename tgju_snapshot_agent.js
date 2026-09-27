"use strict";

/**
 * TGJU Snapshot Agent
 * ---------------------
 * Fetches everything dollar-tomans-api returns (currencies, gold/coin,
 * oil, bitcoin, iranstock) and sends it as one simple Telegram message.
 * No filtering, no analysis — just a flat snapshot of all fields.
 *
 * Env vars required: BOT_TOKEN, CHAT_ID
 */

const { fetchAll } = require("dollar-tomans-api");
const https = require("https");

const BOT_TOKEN = process.env.BOT_TOKEN;
const CHAT_ID = process.env.CHAT_ID;

function formatChange(change) {
  if (!change) return "";
  const arrow =
    change.type === "positive" ? "🔺" : change.type === "negative" ? "🔻" : "➖";
  return ` ${arrow} ${change.change}`;
}

function buildMessage(data) {
  const lines = [];
  lines.push("💱 <b>گزارش لحظه‌ای قیمت‌ها (tgju)</b>");
  lines.push("");

  lines.push("<b>ارزها:</b>");
  for (const c of Object.values(data.currency || {})) {
    const symbol = c.symbol ? `${c.symbol} ` : "";
    lines.push(`${symbol}${c.codes}: ${c.price} تومان${formatChange(c.change)}`);
  }

  lines.push("");
  lines.push("<b>طلا و سکه:</b>");
  for (const [key, val] of Object.entries(data.gold || {})) {
    lines.push(`${key}: ${val}`);
  }

  lines.push("");
  lines.push("<b>نفت:</b>");
  for (const [key, val] of Object.entries(data.oil || {})) {
    lines.push(`${key}: ${val}`);
  }

  lines.push("");
  lines.push("<b>سایر:</b>");
  for (const [key, val] of Object.entries(data.other || {})) {
    if (val && typeof val === "object") {
      lines.push(`${key}: ${val.price} ${val.codes || ""}${formatChange(val.change)}`);
    } else {
      lines.push(`${key}: ${val}`);
    }
  }

  lines.push("");
  lines.push(`🕐 ${new Date(data.timestamp || Date.now()).toISOString()}`);

  return lines.join("\n");
}

function sendTelegram(text) {
  return new Promise((resolve, reject) => {
    const payload = JSON.stringify({
      chat_id: CHAT_ID,
      text,
      parse_mode: "HTML",
      disable_web_page_preview: true,
    });

    const req = https.request(
      {
        hostname: "api.telegram.org",
        path: `/bot${BOT_TOKEN}/sendMessage`,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (res) => {
        let body = "";
        res.on("data", (chunk) => (body += chunk));
        res.on("end", () => {
          if (res.statusCode !== 200) {
            reject(new Error(`Telegram API error ${res.statusCode}: ${body}`));
          } else {
            resolve(body);
          }
        });
      }
    );

    req.on("error", reject);
    req.write(payload);
    req.end();
  });
}

async function main() {
  if (!BOT_TOKEN || !CHAT_ID) {
    throw new Error("BOT_TOKEN / CHAT_ID env vars are not set");
  }

  console.log("Fetching data from dollar-tomans-api...");
  const data = await fetchAll();

  const message = buildMessage(data);
  console.log(message);

  await sendTelegram(message);
  console.log("Sent to Telegram successfully.");
}

main().catch((err) => {
  console.error("ERROR:", err);
  process.exit(1);
});
