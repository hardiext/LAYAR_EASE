import { createRequire } from "module";
const require = createRequire(import.meta.url);
const { chromium } = require("C:/VS Code/LAYAR_EASE/apps/web/node_modules/playwright-core");

const browser = await chromium.launch({
  executablePath: "C:/Program Files/Google/Chrome/Application/chrome.exe",
  headless: true,
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage();
  await page.goto(
    "file:///C:/Users/ThinkPad/.gemini/antigravity/brain/39b6a2cf-7193-4699-bffe-c20c1694239b/scratch/Laporan_LAYAR_EASE_05B.html",
    { waitUntil: "networkidle" }
  );
  await page.pdf({
    path: "C:/VS Code/LAYAR_EASE/docs/phase05b/evidence/Laporan_LAYAR_EASE_05B.pdf",
    format: "A4",
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate:
      "<div style=\"font-size:8pt;color:#71717A;width:100%;text-align:right;padding-right:1.5cm;font-family:'Times New Roman',serif;\">LAYAR EASE — Draf Laporan Tugas Kelompok CLO 2 (Revisi 05B)</div>",
    footerTemplate:
      "<div style=\"font-size:8.5pt;color:#52525B;width:100%;text-align:center;font-family:'Times New Roman',serif;\">Halaman <span class='pageNumber'></span> dari <span class='totalPages'></span></div>",
    margin: { top: "2.2cm", bottom: "2.2cm", left: "2.5cm", right: "2.1cm" },
  });
  console.log("Rendered Laporan_LAYAR_EASE_05B.pdf");
} finally {
  await browser.close();
}
