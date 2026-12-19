#!/usr/bin/env node

const fs = require("fs");
const path = require("path");

function parseArgs(argv) {
  const out = {
    output: "",
    pageUrl: "https://squeezemetrics.com/monitor/dix#gex",
    downloadUrl: "https://squeezemetrics.com/monitor/download/SPX.txt",
    userDataDir: "",
    headless: false,
    timeoutMs: 30000,
    loginWaitMs: 30000,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === "--output" && next) {
      out.output = next;
      i += 1;
    } else if (arg === "--page-url" && next) {
      out.pageUrl = next;
      i += 1;
    } else if (arg === "--download-url" && next) {
      out.downloadUrl = next;
      i += 1;
    } else if (arg === "--user-data-dir" && next) {
      out.userDataDir = next;
      i += 1;
    } else if (arg === "--timeout-ms" && next) {
      out.timeoutMs = Number(next);
      i += 1;
    } else if (arg === "--login-wait-ms" && next) {
      out.loginWaitMs = Number(next);
      i += 1;
    } else if (arg === "--headless") {
      out.headless = true;
    }
  }
  return out;
}

async function loadPlaywright() {
  try {
    return require("playwright");
  } catch (_err) {
    const nodePath = process.env.NODE_PATH || "";
    const roots = nodePath.split(path.delimiter).filter(Boolean);
    for (const root of roots) {
      try {
        return require(path.join(root, "playwright"));
      } catch (_innerErr) {
        // continue
      }
    }
    throw new Error("playwright module not found; set NODE_PATH to global node_modules");
  }
}

async function saveViaFetch(page, downloadUrl, outputPath) {
  const result = await page.evaluate(async (url) => {
    const response = await fetch(url, { credentials: "include" });
    if (!response.ok) {
      throw new Error(`fetch failed: ${response.status}`);
    }
    return await response.text();
  }, downloadUrl);
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, result, "utf8");
  validateExport(outputPath);
}

function validateExport(outputPath) {
  const payload = fs.readFileSync(outputPath, "utf8");
  const sample = payload.slice(0, 4096).toLowerCase();
  const hasRequiredColumns = sample.includes("date") && sample.includes("dix") && sample.includes("gex");
  const looksLikeHtml = sample.includes("<html") || sample.includes("<!doctype") || sample.includes("<body");
  if (!hasRequiredColumns || looksLikeHtml) {
    throw new Error("downloaded payload does not look like a SqueezeMetrics DIX/GEX export");
  }
}

async function captureDownloadFromAction(page, outputPath, timeoutMs, action) {
  const downloadPromise = page.waitForEvent("download", { timeout: timeoutMs });
  // Prevent unhandled rejection if action() throws before downloadPromise is awaited
  downloadPromise.catch(() => {});
  await action();
  const download = await downloadPromise;
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  await download.saveAs(outputPath);
  validateExport(outputPath);
  return true;
}

async function saveViaClick(page, outputPath, timeoutMs) {
  const selectors = [
    '#fileRequest',
    'span.toggle:has-text("CSV")',
    'button:has-text("CSV")',
    'a:has-text("CSV")',
    'a[href*=".csv" i]',
    'a[href*="/download/"]:not([href*=".pdf" i])',
    'a[download]',
    'a[title*="download" i]',
    'a[aria-label*="download" i]',
    'button[aria-label*="download" i]',
    'button[title*="download" i]',
    '[role="button"][aria-label*="download" i]',
    '[role="button"][title*="download" i]',
    '[class*="download" i]',
    '[id*="download" i]',
    'i[class*="download" i]',
    'svg[aria-label*="download" i]',
    'svg[title*="download" i]',
  ];

  for (const selector of selectors) {
    const locator = page.locator(selector).first();
    try {
      const count = await locator.count();
      if (!count) {
        continue;
      }
      const visible = await locator.isVisible().catch(() => false);
      if (!visible) {
        continue;
      }
      await captureDownloadFromAction(page, outputPath, Math.min(timeoutMs, 15000), async () => {
        await locator.click({ timeout: 5000 });
      });
      console.log(`[sqzme] download captured via selector: ${selector}`);
      return true;
    } catch (_err) {
      // continue to next selector
    }
  }
  return false;
}

async function saveViaDomScan(page, outputPath, timeoutMs) {
  const candidates = await page.locator("body").evaluate(() => {
    const keywords = /(csv|filerequest|download|export|save|fa-download|icon-download)/i;
    return Array.from(document.querySelectorAll("*"))
      .map((el, index) => {
        const rect = el.getBoundingClientRect();
        const text = [
          el.textContent,
          el.getAttribute("aria-label"),
          el.getAttribute("title"),
          el.getAttribute("class"),
          el.getAttribute("id"),
          el.getAttribute("href"),
        ]
          .filter(Boolean)
          .join(" ");
        return {
          index,
          tag: el.tagName,
          text,
          x: rect.x,
          y: rect.y,
          width: rect.width,
          height: rect.height,
        };
      })
      .filter((item) => {
        if (!keywords.test(item.text)) return false;
        if (item.width <= 0 || item.height <= 0) return false;
        return item.x >= 0 && item.y >= 0;
      })
      .sort((a, b) => {
        const aScore = a.x + (a.y < 180 ? 5000 : 0);
        const bScore = b.x + (b.y < 180 ? 5000 : 0);
        return bScore - aScore;
      })
      .slice(0, 8);
  });

  for (const candidate of candidates) {
    try {
      await captureDownloadFromAction(page, outputPath, timeoutMs, async () => {
        await page.mouse.click(candidate.x + candidate.width / 2, candidate.y + candidate.height / 2);
      });
      console.log(`[sqzme] download captured via DOM scan: ${candidate.tag} ${candidate.text.slice(0, 80)}`);
      return true;
    } catch (_err) {
      // continue to next candidate
    }
  }

  if (candidates.length) {
    console.log(`[sqzme] DOM scan candidates did not trigger a download: ${candidates.map((c) => c.text.slice(0, 40)).join(" | ")}`);
  }
  return false;
}

async function saveViaTopRightClick(page, outputPath, timeoutMs) {
  const viewport = page.viewportSize() || { width: 1440, height: 980 };
  const points = [
    { x: viewport.width - 28, y: 84 },
    { x: viewport.width - 34, y: 110 },
    { x: viewport.width - 54, y: 84 },
    { x: viewport.width - 54, y: 110 },
  ];

  for (const point of points) {
    try {
      await captureDownloadFromAction(page, outputPath, timeoutMs, async () => {
        await page.mouse.click(point.x, point.y);
      });
      console.log(`[sqzme] download captured via top-right click: ${point.x},${point.y}`);
      return true;
    } catch (_err) {
      // continue to next point
    }
  }
  return false;
}

async function waitForLoginIfNeeded(page, loginWaitMs) {
  const hasPasswordInput = await page.locator('input[type="password"]').count().catch(() => 0);
  if (!hasPasswordInput) {
    return;
  }
  console.log(`[sqzme] login required; waiting up to ${Math.round(loginWaitMs / 1000)}s for the persistent browser profile`);
  await page.waitForFunction(() => !document.querySelector('input[type="password"]'), null, { timeout: loginWaitMs }).catch(() => {});
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.output) {
    throw new Error("--output is required");
  }

  const { chromium } = await loadPlaywright();
  const context = await chromium.launchPersistentContext(
    args.userDataDir || path.join(process.cwd(), ".sqzme-playwright"),
    {
      headless: args.headless,
      acceptDownloads: true,
      viewport: { width: 1440, height: 980 },
    },
  );

  try {
    const page = context.pages()[0] || await context.newPage();
    page.setDefaultTimeout(args.timeoutMs);

    console.log(`[sqzme] opening ${args.pageUrl}`);
    await page.goto(args.pageUrl, { waitUntil: "domcontentloaded" });
    await page.waitForLoadState("networkidle", { timeout: args.timeoutMs }).catch(() => {});

    // Give the user a chance to complete login if the site redirects or needs auth.
    await waitForLoginIfNeeded(page, args.loginWaitMs);
    await page.waitForTimeout(1500);

    let clicked = await saveViaClick(page, args.output, args.timeoutMs);
    if (!clicked) {
      clicked = await saveViaDomScan(page, args.output, args.timeoutMs);
    }
    if (!clicked) {
      clicked = await saveViaTopRightClick(page, args.output, args.timeoutMs);
    }
    if (!clicked) {
      console.log("[sqzme] download click failed; falling back to authenticated fetch");
      await saveViaFetch(page, args.downloadUrl, args.output);
    } else {
      console.log("[sqzme] download captured via page click");
    }
  } finally {
    await context.close();
  }
}

main().catch((err) => {
  console.error(`[sqzme] ${err.message}`);
  process.exit(1);
});
