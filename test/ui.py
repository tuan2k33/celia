"""Drives the page with a real mouse (headless Chromium): draw a line, move an end, move the whole line, draw a zone, delete them with the Delete key, the Delete button and the x in the list. Needs web.py running.
    .venv/bin/python test/ui.py [http://127.0.0.1:8000] [path to a chromium binary]"""
import glob, json, os, sys, time, urllib.request

from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
exe = sys.argv[2] if len(sys.argv) > 2 else sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))[-1]
config = lambda: json.load(urllib.request.urlopen(url + "/api/state"))["config"]
before = config()
with sync_playwright() as pw:
    page = pw.chromium.launch(executable_path=exe).new_page(viewport={"width": 1500, "height": 1200})
    page.goto(url + "/#cam1", wait_until="commit")
    page.wait_for_selector("text=Draw line")
    box = page.locator("#canvas").bounding_box()
    at = lambda x, y: (box["x"] + x / 1280 * box["width"], box["y"] + y / 720 * box["height"])  # pipeline pixels -> page

    def drag(a, b):
        page.mouse.move(*at(*a)); page.mouse.down(); page.mouse.move(*at((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)); page.mouse.move(*at(*b)); page.mouse.up(); time.sleep(1.5)

    near = lambda got, want: all(abs(g - w) <= 3 for g, w in zip(got, want))
    page.click("text=Draw line"); drag((200, 200), (600, 200))
    name = next(n for n in config()["lines"][1] if n not in before["lines"][1])
    assert near(config()["lines"][1][name], [200, 200, 600, 200]), config()["lines"][1]
    page.click("text=Draw line")  # tool off
    drag((600, 200), (700, 300))  # an end
    assert near(config()["lines"][1][name], [200, 200, 700, 300]), config()["lines"][1]
    drag((450, 250), (450, 350))  # the body
    assert near(config()["lines"][1][name], [200, 300, 700, 400]), config()["lines"][1]
    page.click("text=Draw zone")
    for p in ((800, 100), (1000, 100), (1000, 250)):
        page.mouse.click(*at(*p))
    page.mouse.dblclick(*at(800, 250)); time.sleep(1.5)
    zone = next(n for n in config()["zones"][1] if n not in before["zones"][1])
    assert near(config()["zones"][1][zone], [800, 100, 1000, 100, 1000, 250, 800, 250]), config()["zones"][1]
    page.click("text=Draw zone")
    page.mouse.click(*at(900, 180)); page.keyboard.press("Delete"); time.sleep(1.5)  # inside the zone
    assert zone not in config()["zones"][1]
    page.mouse.click(*at(450, 350)); page.click(f"text=Delete {name}"); time.sleep(1.5)
    assert name not in config()["lines"][1]
    page.click("text=Draw line"); drag((200, 600), (500, 600))
    name = next(n for n in config()["lines"][1] if n not in before["lines"][1])
    page.screenshot(path="output/ui.png")
    page.click(f'.row:has-text("line {name}") button'); time.sleep(1.5)  # the x in the list
    assert name not in config()["lines"][1]
assert config() == before
print("ok: drew, moved an end, moved the line, drew a zone, deleted them three ways; the config is back as it was")
