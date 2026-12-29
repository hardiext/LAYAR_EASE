import { chromium } from "playwright-core";
import fs from "node:fs";
import path from "node:path";

const CHROME_CANDIDATES = [
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
];

const executablePath = CHROME_CANDIDATES.find((p) => fs.existsSync(p));
if (!executablePath) {
  throw new Error("No local Chrome or Edge executable found.");
}

const APP_URL = process.env.LAYAR_WEB_URL || "http://localhost:3000";
const OUT_DIR = process.env.LAYAR_SCREENSHOT_DIR
  ? path.resolve(process.env.LAYAR_SCREENSHOT_DIR)
  : path.resolve(process.cwd(), "../../docs/screenshots");
fs.mkdirSync(OUT_DIR, { recursive: true });

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${msg}`);
  }
}

async function checkNoHorizontalOverflow(page, label) {
  const dims = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  assert(
    dims.scrollWidth <= dims.innerWidth,
    `${label}: horizontal overflow detected (scrollWidth=${dims.scrollWidth} > innerWidth=${dims.innerWidth})`
  );
  return dims;
}

async function run() {
  const browser = await chromium.launch({
    executablePath,
    headless: true,
    args: ["--disable-gpu", "--no-sandbox"],
  });

  const consoleErrors = [];
  const report = {
    executablePath,
    appUrl: APP_URL,
    screenshots: {},
    checks: {},
  };

  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 900 },
      locale: "id-ID",
    });
    const page = await context.newPage();

    page.on("console", (msg) => {
      if (msg.type() === "error") {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => {
      consoleErrors.push(err.message);
    });

    // 1. Desktop 1440x900 initial input screen
    await page.goto(APP_URL, { waitUntil: "networkidle" });
    const d1440Overflow = await checkNoHorizontalOverflow(page, "Desktop 1440 initial");

    const inputBox = await page.getByLabel(/ID Pengguna/i).boundingBox();
    const submitBox = await page.getByRole("button", { name: /Tampilkan film/i }).boundingBox();
    assert(inputBox && inputBox.y + inputBox.height <= 900, "Desktop input not above fold");
    assert(submitBox && submitBox.y + submitBox.height <= 900, "Desktop submit button not above fold");
    report.checks.desktopInitialAboveFold = {
      inputBottom: Math.round(inputBox.y + inputBox.height),
      submitBottom: Math.round(submitBox.y + submitBox.height),
      viewportHeight: 900,
      ...d1440Overflow,
    };

    const s1 = path.join(OUT_DIR, "01-desktop-input.png");
    await page.screenshot({ path: s1, fullPage: false });
    report.screenshots.desktopInput = s1;

    // 2. Submit User ID 1 (default limit 10)
    await page.getByRole("button", { name: /Tampilkan film/i }).click();
    await page.getByRole("heading", { name: "Schindler's List" }).waitFor({ timeout: 10000 });

    const heroText1 = await page.getByRole("article", { name: /Rekomendasi utama peringkat 1/i }).innerText();
    assert(heroText1.includes("Schindler's List"), "User 1 hero should be Schindler's List");
    assert(heroText1.includes("0,4767"), "User 1 hero score should be 0,4767");

    const gridItems10 = await page.locator("ol > li").count();
    assert(gridItems10 === 9, `Expected 9 grid items for limit=10 (1 hero + 9), got ${gridItems10}`);

    const getTop5Titles = async () => {
      const heroTitle = await page.locator("article h2").first().innerText();
      const gridTitles = await page.locator("ol > li h3").allInnerTexts();
      return [heroTitle, ...gridTitles].slice(0, 5);
    };

    const top5From10 = await getTop5Titles();

    // Limit 5
    await page.getByRole("button", { name: "5", exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll("ol > li").length === 4, { timeout: 10000 });
    const top5From5 = await getTop5Titles();

    // Limit 20
    await page.getByRole("button", { name: "20", exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll("ol > li").length === 19, { timeout: 10000 });
    await page.waitForTimeout(350);
    const top5From20 = await getTop5Titles();
    const s2b = path.join(OUT_DIR, "02b-desktop-user-1-limit20.png");
    await page.screenshot({ path: s2b, fullPage: true });
    report.screenshots.desktopUser1Limit20 = s2b;

    assert(
      JSON.stringify(top5From5) === JSON.stringify(top5From10) &&
        JSON.stringify(top5From10) === JSON.stringify(top5From20),
      `Top 5 mismatch across limits 5/10/20: ${JSON.stringify({ top5From5, top5From10, top5From20 })}`
    );
    report.checks.limitConsistencyUser1 = {
      top5: top5From5,
      counts: { limit5: 5, limit10: 10, limit20: 20 },
    };

    // Return to limit 10 & capture screenshot
    await page.getByRole("button", { name: "10", exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll("ol > li").length === 9, { timeout: 10000 });
    await checkNoHorizontalOverflow(page, "Desktop User 1");

    const s2 = path.join(OUT_DIR, "02-desktop-user-1.png");
    await page.screenshot({ path: s2, fullPage: true });
    report.screenshots.desktopUser1 = s2;

    // 3. Switch to User ID 42
    const input = page.getByLabel(/ID Pengguna/i);
    await input.fill("42");
    await input.press("Enter");
    await page.getByRole("heading", { name: "The Rock" }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(260);
    const schindlerStillThere = await page.getByRole("heading", { name: "Schindler's List" }).count();
    assert(schindlerStillThere === 0, "Stale Schindler's List remained after switching to User 42");

    const s3 = path.join(OUT_DIR, "03-desktop-user-42.png");
    await page.screenshot({ path: s3, fullPage: false });
    report.screenshots.desktopUser42 = s3;

    // Open explanation modal ("Kenapa film ini?") for User 42 -> The Rock
    const heroBtn = page
      .getByRole("article", { name: /Rekomendasi utama peringkat 1/i })
      .getByRole("button", { name: /Kenapa film ini\?/i });
    await heroBtn.click();
    const dialog = page.getByRole("dialog");
    await dialog.waitFor({ timeout: 10000 });
    await dialog.getByText(/A Time to Kill/i).first().waitFor({ timeout: 10000 });
    const dialogText = await dialog.innerText();
    assert(dialogText.includes("A Time to Kill"), "Explanation modal missing A Time to Kill");
    assert(dialogText.includes("0,0750"), "Explanation modal missing +0,0750");

    const s4 = path.join(OUT_DIR, "04-desktop-explanation-user-42.png");
    await page.screenshot({ path: s4, fullPage: false });
    report.screenshots.desktopExplanation = s4;

    // Close with Escape and verify focus restores to trigger button
    await page.keyboard.press("Escape");
    await dialog.waitFor({ state: "detached", timeout: 5000 });
    await page.waitForTimeout(80);
    const activeAfterEsc = await page.evaluate(() => document.activeElement?.textContent?.trim() || "");
    assert(
      activeAfterEsc.includes("Kenapa film ini?"),
      `Focus did not restore to trigger button after Escape (got: ${activeAfterEsc})`
    );
    report.checks.modalKeyboardAndFocus = { closedByEscape: true, restoredFocusText: activeAfterEsc };

    // 4. Switch to User ID 685 (MostPopular fallback)
    await input.fill("685");
    await input.press("Enter");
    await page.getByRole("heading", { name: "Star Wars" }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(260);
    const body685 = await page.locator('section[aria-label^="Hasil rekomendasi"]').innerText();
    assert(body685.includes("Berdasarkan popularitas"), "User 685 missing Berdasarkan popularitas badge");
    assert(body685.includes("501 pengguna"), "User 685 missing 501 pengguna");
    assert(!body685.includes("The Rock"), "Stale The Rock remained after switching to User 685");

    const s5 = path.join(OUT_DIR, "05-desktop-fallback-user-685.png");
    await page.screenshot({ path: s5, fullPage: false });
    report.screenshots.desktopFallback685 = s5;

    // 5. Switch to invalid ID 9999 -> error & clear old results, then return to ID 1
    await input.fill("9999");
    await input.press("Enter");
    const alertEl = page.locator('main [role="alert"]');
    await alertEl.waitFor({ timeout: 10000 });
    const alertText = await alertEl.innerText();
    assert(alertText.includes("9999"), `Invalid ID alert did not mention 9999 (got: ${alertText})`);
    assert((await page.getByRole("heading", { name: "Star Wars" }).count()) === 0, "Old results not cleared on invalid ID");

    await input.fill("1");
    await input.press("Enter");
    await page.getByRole("heading", { name: "Schindler's List" }).waitFor({ timeout: 10000 });
    report.checks.sequence1_42_685_9999_1 = "PASS";

    // 6. Switch to Evaluasi tab (light editorial report)
    await page.getByRole("button", { name: "Evaluasi", exact: true }).click();
    await page.getByRole("heading", { name: /Hasil pengujian Top-10/i }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(400);
    const evalText = await page.locator("main").innerText();
    for (const token of ["0,2572", "0,2840", "0,3644", "0,8627", "0,1344", "1.586", "1.531", "1.587"]) {
      assert(evalText.includes(token), `Evaluasi view missing expected actual token: ${token}`);
    }
    const evalDesktopOverflow = await checkNoHorizontalOverflow(page, "Desktop Evaluasi");
    report.checks.desktopEvaluasi = evalDesktopOverflow;

    const s6 = path.join(OUT_DIR, "06-desktop-evaluasi.png");
    await page.screenshot({ path: s6, fullPage: true });
    report.screenshots.desktopEvaluasi = s6;

    // 6b. Switch to Riwayat tab (User 1) and test filters
    await page.getByRole("button", { name: "Riwayat", exact: true }).click();
    await page.getByRole("heading", { name: /Riwayat film Pengguna #1/i }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(250);
    const riwayatDesktopOverflow = await checkNoHorizontalOverflow(page, "Desktop Riwayat");
    await page.getByLabel(/Filter Rating/i).selectOption("positive");
    await page.waitForTimeout(150);
    const riwayatText = await page.locator("main").innerText();
    assert(riwayatText.includes("161"), "Desktop Riwayat missing 161 positive count for User 1");
    const s6b = path.join(OUT_DIR, "10-desktop-riwayat.png");
    await page.screenshot({ path: s6b, fullPage: false });
    report.screenshots.desktopRiwayat = s6b;
    report.checks.desktopRiwayat = riwayatDesktopOverflow;

    // 6c. Switch to Profil Selera tab (User 1)
    await page.getByRole("button", { name: "Profil Selera", exact: true }).click();
    await page.getByRole("heading", { name: /Ringkasan riwayat Pengguna #1/i }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(350);
    const profilDesktopOverflow = await checkNoHorizontalOverflow(page, "Desktop Profil Selera");
    const profilText = await page.locator("main").innerText();
    assert(profilText.includes("Distribusi rating 1–5"), "Profil Selera missing rating distribution");
    assert(profilText.includes("Sebaran dekade rilis"), "Profil Selera missing decade distribution");
    const s6c = path.join(OUT_DIR, "11-desktop-profil-selera.png");
    await page.screenshot({ path: s6c, fullPage: true });
    report.screenshots.desktopProfilSelera = s6c;
    report.checks.desktopProfilSelera = profilDesktopOverflow;

    // 7. Mobile 390x844 checks
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole("button", { name: "Temukan", exact: true }).click();
    await page.getByRole("heading", { name: "Schindler's List" }).waitFor({ timeout: 10000 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(250);

    const mobileTemukanOverflow = await checkNoHorizontalOverflow(page, "Mobile 390 Temukan");
    const mInputBox = await page.getByLabel(/ID Pengguna/i).boundingBox();
    const mSubmitBox = await page.getByRole("button", { name: /Tampilkan film/i }).boundingBox();
    assert(mInputBox && mInputBox.y + mInputBox.height <= 844, "Mobile input not visible above fold");
    assert(mSubmitBox && mSubmitBox.y + mSubmitBox.height <= 844, "Mobile submit button not visible above fold");
    report.checks.mobileTemukanAboveFold = {
      inputBottom: Math.round(mInputBox.y + mInputBox.height),
      submitBottom: Math.round(mSubmitBox.y + mSubmitBox.height),
      viewportHeight: 844,
      ...mobileTemukanOverflow,
    };

    const s7 = path.join(OUT_DIR, "07-mobile-390-temukan.png");
    await page.screenshot({ path: s7, fullPage: false });
    report.screenshots.mobileTemukan = s7;

    // Also capture mobile hero + results scrolled down slightly so we inspect card rendering on mobile
    await page.getByRole("heading", { name: "Schindler's List" }).scrollIntoViewIfNeeded();
    await page.waitForTimeout(200);
    const s7b = path.join(OUT_DIR, "08-mobile-390-results.png");
    await page.screenshot({ path: s7b, fullPage: false });
    report.screenshots.mobileResults = s7b;

    // Mobile Evaluasi
    await page.getByRole("button", { name: "Evaluasi", exact: true }).click();
    await page.getByRole("heading", { name: /Hasil pengujian Top-10/i }).waitFor({ timeout: 10000 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(350);
    const mobileEvalOverflow = await checkNoHorizontalOverflow(page, "Mobile 390 Evaluasi");
    report.checks.mobileEvaluasi = mobileEvalOverflow;

    const s8 = path.join(OUT_DIR, "09-mobile-390-evaluasi.png");
    await page.screenshot({ path: s8, fullPage: false });
    report.screenshots.mobileEvaluasi = s8;

    // Mobile Riwayat & Profil Selera overflow checks
    await page.getByRole("button", { name: "Riwayat", exact: true }).click();
    await page.getByRole("heading", { name: /Riwayat film Pengguna #1/i }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(200);
    report.checks.mobileRiwayat = await checkNoHorizontalOverflow(page, "Mobile 390 Riwayat");

    await page.getByRole("button", { name: "Profil Selera", exact: true }).click();
    await page.getByRole("heading", { name: /Ringkasan riwayat Pengguna #1/i }).waitFor({ timeout: 10000 });
    await page.waitForTimeout(250);
    report.checks.mobileProfilSelera = await checkNoHorizontalOverflow(page, "Mobile 390 Profil Selera");
    const s12 = path.join(OUT_DIR, "12-mobile-390-profil-selera.png");
    await page.screenshot({ path: s12, fullPage: false });
    report.screenshots.mobileProfilSelera = s12;

    // Check console errors (note: 404 from invalid user 9999 test is expected browser resource log)
    const unexpectedConsoleErrors = consoleErrors.filter(
      (msg) => !msg.includes("404") && !msg.includes("Failed to load resource")
    );
    assert(
      unexpectedConsoleErrors.length === 0,
      `Unexpected console errors: ${JSON.stringify(unexpectedConsoleErrors)}`
    );
    report.checks.unexpectedConsoleErrors = unexpectedConsoleErrors;
    report.status = "PASS";
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
