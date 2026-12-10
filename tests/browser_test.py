"""Opens every section of the app in a browser and checks that it works.

Usage:  python tests/browser_test.py http://127.0.0.1:8100/
It exits with an error if any check fails, and saves a screenshot of every section in shots/.
Set CHECK_FORMULAS=1 when the browser has internet access, to check the formulas too.
"""
import asyncio, os, sys, time
from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8100/"
TABS = ["Start · Map of AI", "1 · The one idea", "2 · A model", "3 · Learning", "4 · Deciding", "5 · Neural networks",
        "6 · Generalising", "7 · Language models", "8 · AI agents", "9 · RAG", "10 · Myth or fact?"]
fails, passed = [], 0

def check(ok, label, got=""):
    global passed
    if ok: passed += 1
    else:
        fails.append(label); print("FAIL", label, "| got:", str(got)[:200], flush=True)

async def main():
    os.makedirs("shots", exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1300, "height": 950})
        js_errors = []
        pg.on("pageerror", lambda e: js_errors.append(str(e)))
        await pg.goto(URL); await pg.wait_for_timeout(6000)

        async def idle(extra=500):
            t = time.time(); quiet = time.time()
            while time.time() - quiet < 0.6 and time.time() - t < 45:
                busy = await pg.evaluate("document.documentElement.classList.contains('shiny-busy') || document.querySelectorAll('.tab-pane.active .recalculating').length > 0")
                if busy: quiet = time.time()
                await pg.wait_for_timeout(60)
            await pg.wait_for_timeout(extra)
        async def tab(name):
            await pg.click(f'a.nav-link[data-value="{name}"]'); await pg.wait_for_timeout(800); await idle(1200)
        async def state(label, may_be_empty=()):
            r = await pg.evaluate("""() => ({
              errors: Array.from(document.querySelectorAll('.tab-pane.active .shiny-output-error')).map(e => e.id + ': ' + e.innerText.slice(0, 120)),
              empty: Array.from(document.querySelectorAll('.tab-pane.active .shiny-plot-output')).filter(e => e.offsetParent && !(e.querySelector('img') && e.querySelector('img').naturalWidth > 50)).map(e => e.id),
              plots: Array.from(document.querySelectorAll('.tab-pane.active .shiny-plot-output')).filter(e => e.offsetParent).length })""")
            check(not r["errors"], f"{label}: no output in error", r["errors"]); empty = [e for e in r["empty"] if e not in may_be_empty]; check(not empty, f"{label}: every chart is drawn", empty)
            return r
        async def text(sel): return (await pg.inner_text(sel)).strip()
        async def slide(i, v):
            await pg.evaluate("([i, v]) => { var s = $('#' + i).data('ionRangeSlider'); if (s) s.update({from: v}); Shiny.setInputValue(i, v); }", [i, v]); await idle()
        async def choose(i, v):
            await pg.evaluate("([i, v]) => { var s = $('#' + i)[0].selectize; if (s) s.setValue(v); else { $('#' + i).val(v).trigger('change'); } }", [i, v]); await idle()
        async def play(btn, limit=90):
            await pg.click(btn); await pg.wait_for_timeout(1500); t = time.time()
            while time.time() - t < limit and "Pause" in await pg.inner_text(btn): await pg.wait_for_timeout(400)
            ended = "Play" in await pg.inner_text(btn); await idle(); return ended

        # ---- every section opens, draws its charts and has its summary
        total_plots = 0
        for i, name in enumerate(TABS):
            await tab(name); r = await state(name); total_plots += r["plots"]
            if i > 0: check(await pg.evaluate("Array.from(document.querySelectorAll('.tab-pane.active span')).filter(e => e.textContent == 'SUMMARY OF THIS LESSON').length") == 1, f"{name}: summary box present")
            if os.environ.get("CHECK_FORMULAS") == "1":
                raw = await pg.evaluate(r"Array.from(document.querySelectorAll('.tab-pane.active p, .tab-pane.active div')).filter(e => e.children.length == 0 && /\\\(|\$\$/.test(e.innerText)).length")
                check(raw == 0, f"{name}: formulas are drawn", f"{raw} left as raw symbols")
            await pg.screenshot(path=f"shots/{i:02d}_{name.split(' ·')[0].replace(' ', '_')}.png", full_page=True)
        print("charts seen on first visit:", total_plots, flush=True)

        # ---- Map of AI
        await tab(TABS[0])
        for k, title in enumerate(["Artificial intelligence", "Machine learning", "Deep learning", "Generative AI"], start=1):
            await pg.click(f"#map_pick input[value='{k}']"); await pg.wait_for_timeout(2500); await idle()
            check(title in await text("#map_text h4"), f"map: circle {k} shows its card", await text("#map_text h4")); await state(f"map circle {k}")
        await pg.click("#map_gen"); await idle(); check(len(await text("#map_sentences")) > 40, "map: sentences are written")
        await pg.click("#map_pick input[value='1']"); await pg.wait_for_timeout(2500); await idle(); await slide("rule_links", 3.5); await state("map rule sliders")
        check("classified correctly" in await pg.evaluate("document.querySelector('#map_plot img') ? 'classified correctly' : ''"), "map: rule chart drawn")
        for s in ["Health", "Banking and insurance"]: await choose("map_sector", s); check(len(await text("#map_examples")) > 200, f"map: setting {s}")
        # guided tour
        await pg.click("#tour_start"); await pg.wait_for_timeout(1200); steps = 0
        for _ in range(17):
            vis = await pg.evaluate("getComputedStyle(document.getElementById('tour_box')).display != 'none' && document.getElementById('tour_box').offsetWidth > 40")
            steps += 1 if vis else 0
            await pg.click("#tour_next"); await pg.wait_for_timeout(1100)
        check(steps == 17, "tour: the frame is shown at all 17 steps", steps)
        check(await pg.evaluate("getComputedStyle(document.getElementById('tour_box')).display") == "none", "tour: closed after Finish")

        # ---- Lesson 1
        await tab(TABS[1]); check(await play("#loop_play", 30), "lesson 1: Play runs to the end"); check("Stage 4" in await text("#loop_text"), "lesson 1: ends on stage 4"); await state("lesson 1 after Play")
        # ---- Lesson 2
        await tab(TABS[2]); await pg.click("#best2"); await idle(); t = await text("#loss2"); check("660" in t and "26 thousand" in t, "lesson 2: best line gives loss 660 and typical error 26", t); await state("lesson 2")
        await pg.click("#show_res"); await idle(); await state("lesson 2 without bars")
        # ---- Lesson 3
        await tab(TABS[3]); check(await play("#gd_play", 80), "lesson 3: Play runs to the end"); t = await text("#gd_text")
        check("Step 40" in t and "140.64" in t and "359.85" in t, "lesson 3: step 40 gives w 140.64 and b 359.85", t[:120]); await state("lesson 3 after Play")
        await slide("eta", 1.1); await slide("gd_step", 40); await state("lesson 3 diverging")
        # ---- Lesson 4
        await tab(TABS[4]); await pg.click("#best4"); await idle(); t = await text("#score4"); check("94%" in t, "lesson 4: trained values give 94% accuracy", t); await state("lesson 4")
        for v in (-3, 0, 3): await slide("lw1", v); await state(f"lesson 4 weight {v}")
        # ---- Lesson 5
        await tab(TABS[5])
        for d in ("xor", "moons", "ring"): await choose("nn_data", d); await state(f"lesson 5 data {d}")
        for h in (1, 8, 4): await slide("nn_h", h); await state(f"lesson 5 with {h} neurons")
        await pg.click("#nn_train"); await idle(); check(await play("#nn_play", 120), "lesson 5: Play runs to the end"); await state("lesson 5 after Play")
        # ---- Lesson 6
        await tab(TABS[6]); check(await play("#deg_play", 60), "lesson 6: Play runs to the end"); await state("lesson 6 at degree 12")
        await pg.click("#show_test"); await idle(); await pg.click("#resample"); await idle(); await state("lesson 6 new sample with test points")
        # ---- Lesson 7
        await tab(TABS[7]); await pg.click("#gen10"); await pg.wait_for_timeout(7000); await idle(); n = len((await text("#lm_sentence")).split())
        check(n >= 10, "lesson 7: ten words are written", n); await slide("temp", 0.1); await state("lesson 7 low temperature"); await slide("temp", 3); await state("lesson 7 high temperature")
        # ---- Lesson 8
        await tab(TABS[8]); check(await play("#ag_play", 60), "lesson 8: Play runs to the end"); check("79.20 euros" in await text("#ag_log"), "lesson 8: 3 kettles cost 79.20")
        for ev in range(0, 12): await slide("ag_step", ev)
        await state("lesson 8 every event"); await slide("ag_qty", 8); await slide("ag_step", 5); check("Sorry, only 5" in await text("#ag_log"), "lesson 8: 8 kettles are refused"); await state("lesson 8 short run")
        free = await pg.evaluate("!!document.getElementById('ag_code')")       # which setting of the code panels is this app using?
        print("code panels:", "free editors" if free else "fixed exercises (the safe setting)", flush=True)
        if free:
            code = await pg.input_value("#ag_code"); await pg.fill("#ag_code", code.replace("kettle = 24.90", "kettle = 30")); await pg.wait_for_timeout(2600); await idle()
            check("94.50 euros" in await text("#ag_out"), "lesson 8: the editor follows a change of price", (await text("#ag_out"))[-80:])
            await pg.fill("#ag_code", "while (TRUE) {}"); await pg.wait_for_timeout(8000); await idle(); check("more than 5 seconds" in await text("#ag_out"), "lesson 8: an endless loop is stopped")
            await pg.click("#ag_reset"); await pg.wait_for_timeout(2600); await idle(); check("79.20 euros" in await text("#ag_out"), "lesson 8: Restore brings the original back")
        else:
            check("79.20 euros" in await text("#ag_out"), "lesson 8: the original code gives 79.20")
            expect = {"Section 1: the kettle costs 30 instead of 24.90": "94.50 euros", "Section 5: the customer wants 9 kettles instead of 3": "Sorry, only 5 kettle",
                      "Section 5: the customer wants a toaster": "Sorry, only 0 toaster", "Section 5: a limit of 2 steps": "step limit was reached",
                      "Section 2: remove the get_price tool": "The code stopped", "Section 3: change the wording of the answer": "Good news! 3 kettle"}
            for ex, want in expect.items():
                await choose("ag_ex", ex); check(want in await text("#ag_out"), f"lesson 8 exercise: {ex}", (await text("#ag_out"))[-90:])
                check(await pg.evaluate("document.querySelectorAll('#ag_pre .first-change').length") == 1 and len(await text("#ag_note")) > 60, f"lesson 8 exercise shows its change and its note: {ex}")
            # nothing typed or sent by a visitor is run
            await pg.evaluate("Shiny.setInputValue('ag_code', \"cat('INJECTED-1')\"); Shiny.setInputValue('ag_ex', \"cat('INJECTED-2')\"); Shiny.setInputValue('ag_qty', \"1; cat('INJECTED-3'); 1\"); Shiny.setInputValue('ag_item', \"kettle'); cat('INJECTED-4\")")
            await pg.wait_for_timeout(2500); await idle(); page_text = await pg.evaluate("document.body.innerText")
            check("INJECTED" not in page_text, "lesson 8: text sent by a visitor is never run"); check("79.20 euros" in await text("#ag_out"), "lesson 8: an unknown choice falls back to the original code")
            await state("lesson 8 after hostile input"); await choose("ag_ex", "The original code"); await slide("ag_qty", 3); await choose("ag_item", "kettle")
        # ---- Lesson 9
        await tab(TABS[9])
        for st in range(1, 7):       # the scores chart appears at stage 3, by design
            await slide("rag_stage", st); await state(f"lesson 9 stage {st}", may_be_empty=("rag_bars",) if st < 3 else ())
        check("25 days" in await text("#rag_prompt"), "lesson 9: the holiday question is answered")
        await choose("rag_example", "Who won the football match yesterday?"); await pg.wait_for_timeout(1500); await idle()
        check("cannot answer" in await text("#rag_prompt") and "is not asked" in await text("#rag_msg"), "lesson 9: a question outside the documents is refused"); await state("lesson 9 nothing found")
        await choose("rag_example", "What is the training budget?"); await pg.wait_for_timeout(1500); await idle(); check(await play("#rag_play", 40), "lesson 9: Play runs to the end"); check("1000 euros" in await text("#rag_prompt"), "lesson 9: the training budget is answered")
        check("ANSWER:  Annual leave" in await text("#rag_out"), "lesson 9: the code panel shows its result")
        if not free:
            expect = {"Section 7: ask about the training budget": "1000 euros", "Sections 1 and 7: add a passage about the canteen, then ask about lunch": "Canteen: lunch is served",
                      "Section 7: keep 1 passage instead of 2": "Annual leave", "Section 1: 30 days of holiday instead of 25": "30 days of paid holiday", "Section 7: ask with the word vacation": "cannot answer"}
            for ex, want in expect.items():
                await choose("rag_ex", ex); check(want in await text("#rag_out"), f"lesson 9 exercise: {ex}", (await text("#rag_out"))[-90:])
            await pg.evaluate("Shiny.setInputValue('rag_code', \"cat('INJECTED-5')\"); Shiny.setInputValue('rag_k', \"2; cat('INJECTED-6')\"); Shiny.setInputValue('nn_h', 100000000); Shiny.setInputValue('nn_data', \"x'); cat('INJECTED-7\")")
            await pg.wait_for_timeout(2500); await idle(); check("INJECTED" not in await pg.evaluate("document.body.innerText"), "lesson 9: text sent by a visitor is never run"); await state("lesson 9 after hostile input")
            await choose("rag_ex", "The original code"); await slide("rag_k", 2); await slide("nn_h", 4); await choose("nn_data", "ring")
        # ---- Lesson 10
        await tab(TABS[10])
        for i in range(1, 10): await pg.click(f"#q{i} input[value=Myth]")
        await idle(); check("6 correct out of 9" in await text("#quiz_score"), "lesson 10: score for all Myth is 6 out of 9", await text("#quiz_score"))

        # ---- a phone
        await pg.set_viewport_size({"width": 390, "height": 800}); await pg.wait_for_timeout(2500)
        for i in (8, 9, 5, 0):
            await pg.evaluate("(n) => document.querySelector('a.nav-link[data-value=\"' + n + '\"]').click()", TABS[i]); await pg.wait_for_timeout(1500); await idle(1500); await state(f"phone {TABS[i]}")
            over = await pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth"); check(over <= 2, f"phone {TABS[i]}: no sideways scrolling", over)
            await pg.screenshot(path=f"shots/phone_{i:02d}.png", full_page=True)
        check(await pg.evaluate("document.getElementById('busy_wrap').classList.contains('on')") is False, "the please-wait bar is hidden at the end")
        check(not js_errors, "no JavaScript error on the page", js_errors[:3])
        await b.close()
    print(f"\nPASSED: {passed}   FAILED: {len(fails)}")
    for f in fails: print("  -", f)
    sys.exit(1 if fails else 0)

asyncio.run(main())
