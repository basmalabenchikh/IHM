import os

from state import make_issue, log

A = "InteractionAgent"


def run(state):
    url = state.get("url")
    if not url:
        log(state, "[interaction] no URL -> step skipped")
        return state

    from playwright.sync_api import sync_playwright
    new = []
    out_dir = state.get("out_dir", ".")
    os.makedirs(out_dir, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1000, "height": 700})
        try:
            page.goto(url, wait_until="networkidle", timeout=30000)
        except Exception as exc:
            log(state, f"[interaction] page unreachable: {exc}")
            browser.close()
            return state

        # 1) DOM: does every field have an accessible label?
        fields = page.locator(
            "input:not([type=hidden]):not([type=submit]), select, textarea").all()
        for el in fields:
            has_label = el.evaluate(
                "e => !!(e.labels && e.labels.length) "
                "|| e.hasAttribute('aria-label') || e.hasAttribute('aria-labelledby')")
            if not has_label:
                ident = el.get_attribute("name") or el.get_attribute("id") or "?"
                new.append(make_issue(
                    "DOM_NO_LABEL", A, "Field without programmatic label",
                    f"The field '{ident}' is not associated with any <label> "
                    "or aria-label.",
                    "DOM inspection (e.labels empty, no aria-label)",
                    "High", 0.95, measured=True))

        # 2) Task: click Submit on an empty form
        submit = page.locator(
            "button[type=submit], input[type=submit], button:has-text('Submit')").first
        if submit.count():
            before = page.inner_text("body")
            submit.click()
            page.wait_for_timeout(500)
            after = page.inner_text("body")
            invalid = page.locator(":invalid").count()
            aria = page.locator("[aria-invalid=true]").count()
            page.screenshot(path=os.path.join(out_dir, "after_submit.png"))

            if before == after and not aria and not invalid:
                new.append(make_issue(
                    "NO_FEEDBACK", A, "No feedback after empty submit",
                    "Clicking Submit on an empty form produces no feedback.",
                    "Page text identical before/after the click, "
                    "0 :invalid fields, 0 aria-invalid",
                    "High", 0.9, measured=True))
            elif invalid and before == after:
                new.append(make_issue(
                    "NATIVE_ONLY", A, "Validation only via native browser bubble",
                    "Errors are not displayed in the page (no inline message).",
                    f"{invalid} :invalid field(s) but no new text in the DOM",
                    "Medium", 0.8, measured=True))
        browser.close()

    state["issues"] = state.get("issues", []) + new
    log(state, f"[interaction] {len(new)} issues")
    return state